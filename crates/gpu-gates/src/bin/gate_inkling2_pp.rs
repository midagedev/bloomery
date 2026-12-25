//! GPU gate for Inkling 2's prompt-pass kernels — the rows forms the batched prompt runs where the
//! step runs one token: the rel-bias attention over a pass's rows (`rel_bias_prefill`, the tensor
//! core walk at the group of three and of six) and the looped core's message controller over a
//! pass's rows (`loop_control::enqueue_rows`, `enqueue_attn_rows`), each against the step entry
//! the decode runs on the same inputs. Seeded at the Mini's shapes (24 query and 8 key heads of
//! 128 values, window 1024, relative extent 1024; hidden 2,304, gate rank 64), and the prompt MoE
//! over the model file's own expert stacks (clauses 8 and 9).
//!
//! 1. `prefill_attn`: a pass of rows over a cached prefix at the group of three, against
//!    `rel_bias::enqueue` at the same rows — windowed rows that cross the window's turnover (live
//!    counts 990 to 1066, a ragged last block) and rows at the sequence head (counts 1 to 40),
//!    global rows whose deep keys sit past the extent (counts 1061 to 1100), the sinks ranging
//!    from `−inf` to 30 above every logit — each within [`PP_BAND`] of the step, which is under
//!    the step gate's own band of the step against its f64 re-dot (`gate_inkling2_attn`'s
//!    `ATTN_BAND`, 2e-4), so the prompt rows meet that bar with room; a rerun bit-identical.
//! 2. `prefill_ring`: the same windowed pass over a ring of the window plus the pass's rows
//!    holding the keys the rows read: the plane's bits.
//! 3. `prefill_group6`: the group of six over the eight key heads equals, bit for bit, the group
//!    of three over the same key planes each listed twice — a head's arithmetic is its own warp's
//!    whatever the group, so the one body serves both files.
//! 4. `prefill_faults` / `prefill_refused`: a live count past `ctx` raises `KeyCount` with NaN
//!    rows; a group of four, a ring that cannot hold the window and the pass, a zero extent and a
//!    short buffer are each refused by name.
//! 5. `control_rows`: the controller's rows form equals the step pair bit for bit — the scratch
//!    and the output — at 512 rows of the Mini's (2,304, 64) and at ragged and off-group shapes.
//! 6. `control_attn_rows`: the three attention modules' rows form equals `enqueue_attn`'s bits.
//! 7. `control_rows_nan`: a NaN row stays NaN with the fault raised in both forms, every other
//!    row the step's bits.
//! 8. `moe_rows`: the prompt route block (route table, the 32-value GEMMs over the file's NVFP4
//!    planes with their per-expert scales or its Q8_0 blocks, SiTU between gate·up and down)
//!    over 512 seeded rows against the step's leg on the same rows, an NVFP4 layer and the Q8_0
//!    coda, within [`MOE_BAND`] (derived at the constant); on a native FP4 build the NVFP4
//!    layer's block also over FP4 rows, both roles' (`full`) within [`MOE_FP4_BAND`] and the
//!    gate·up's alone (`gate-up`) within [`MOE_FP4_GATE_UP_BAND`] (derived at `moe_clauses`).
//! 9. `moe_leg_rows`: the leg over the 512 rows equals the leg over one row, bit for bit.
//! 10. `pass_is_steps`: the whole-card prompt pass (`GpuModel::prompt_pass`, passes of up to 512
//!     rows over every visit) against the step chain over two calls of set `e` under its forced
//!     picks — the second call carries every store across a call boundary and wraps the windowed
//!     visits' rings, under each word of `BLOOMERY_INK2_PASS_ACT` (the rows an NVFP4 layer's
//!     routed GEMMs read: `exact` 8 bits, `full` FP4 in both roles, `gate-up` FP4 in the gate·up).
//!     `exact`: the first visit's stores (keys, values, conv rings) within `FIRST_VISIT_BAND`
//!     (derived at the constant), blocks 0 and 1 within the e2e's forced stage bands, the later
//!     blocks and the kept logits (every 64th row and each call's last) printed. `full` and
//!     `gate-up`: the first two visits within `FULL_VISITS` / `GATE_UP_VISITS` (derived at the
//!     constants), the rest printed. `pass_is_single_rows` (`exact` and `full`): the same calls run
//!     one row a pass equal the 512-row passes, the kept logits and every written store row the
//!     same bits, so the carry across pass, call and ring boundaries is exact.
//! 11. `pass_is_the_oracle`: the pass's taps at the last row under the vendor's picks, under each
//!     word: `exact` within `gate_inkling2_e2e`'s forced bands by block, `full` and `gate-up` the
//!     first two visits' within `FULL_TAPS` / `GATE_UP_TAPS`; and the free pass's greedy id against
//!     every fixture set's `greedy.tsv` under the e2e's pin (σ `SIGMA_FIXTURE`, margins at or past
//!     `MARGIN_FLOOR`).
//! 12. `pass_reserve`: the bytes the pass's buffers take equal the plan's reserve
//!     (`place::pass_bytes` at the pass's rows), which the load refuses past by name.
//! 13. `pass_act_words`: one forced call of set `e` under each word leaves its own stores (the
//!     three pairwise different: each word reaches the role it names), and `exact` again after the
//!     others leaves the first `exact`'s bits (the setter turns the FP4 rows off and on without a
//!     trace).
//! 14. `wide_verify_is_pass`: the wide verify (`GpuModel::step_wide`, 9 to 32 rows walked as one
//!     prompt pass ending in the head over every row in groups of eight) on a load whose conv
//!     rings were built for the widest window, at windows of 9, 24, 31 and 32 rows from the
//!     sequence's start and from five positions under the windowed key rings' turn, under each
//!     pass word: every row's argmax is the host argmax of the row `prompt_pass_scored` keeps
//!     for the same ids, and the written stores are the pass's bit for bit. The premise is held
//!     with it: the ids vary along a window and the second head group's ids are not the first's.
//! 15. `wide_verify_rolls_back`: on loads whose rings were built for a window of 24 and of 32, after
//!     a wide verify of the whole window `rollback` keeping 0, 1, 6, `w - 9` and `w - 1` rows
//!     (the rollback reach is the window) leaves the next two steps equal, token and logits
//!     bits, to a pass of the kept rows followed by those steps; one position below the reach
//!     is refused by name with the model standing, and a window one row past the rings' is
//!     refused by name before any launch.
//! 16. `wide_verify_refused`: on the default load (rings of the captured verify's rows, the lever
//!     off) a wide verify of 9 and of 32 rows is refused by name for the rings, and a count the
//!     entry takes at no load (8 rows, 33 rows) for its range, each leaving the model where it
//!     stood: the next step equals a run that made no call.
//!
//! 17. `wide_windows_leave_the_pass_state`: the served shape of the wide verify, a chain of
//!     windows each taken back to its kept rows ([`CHAIN`]: windows of 9 to 32 rows, one kept
//!     whole, one kept to its anchor, plain steps between) on a load whose rings were built for
//!     the widest window, from the sequence's start and from five positions under the windowed
//!     key rings' turn, under each pass word. A window's rejected rows are fed ids the sequence
//!     does not carry there (a draft that missed), so what they leave in the stores is not what
//!     the kept path writes later. The oracle is the state, not an argmax: a replay
//!     that runs only the kept rows of each window as a prompt pass (and the same plain steps)
//!     leaves the same key and value rows of every position a later window attends, the same
//!     conv ring slots of the last three positions (the ones the next row reads), and the same
//!     token and logits bits for the two steps that follow. A window's rows are the pass's rows
//!     whose argmax the step's arithmetic does not always agree with, so no clause asks the
//!     chain for the step's ids: what a served stream carries from one window to the next is the
//!     pass's own values for the kept rows, and this clause holds that and nothing else.
//!
//! Clauses 8 and 9 read the tier's model file (the fixture's on the fixture tier, the Mini's on
//! the real tier): its expert stacks, nothing else. Clauses 10 to 17 load the whole file; 10, 11,
//! 13, 14, 15, 16 and 17 run on the fixture tier, where the sets are (14, 15 and 17 on loads of
//! their own, built for the window); the real tier runs 12 and the development timing (the pass at
//! `DEV_P` rows and the graph step at `DEV_DEPTH`, printed, no pin).
//!
//! What 14 and 15 cannot see: the fixture fills every mix query with 1, so the head's mix over the
//! banks weighs them alike there, and a wrong bank or query a uniform weight hides turns neither;
//! the ids a window of random ids yields say nothing of text. The real-file check of the round
//! (the probe's tapes through the entry) reads real queries and real rows.
//!
//! [derived] [`PP_BAND`]: the two kernels compute the same f32 rule in two orders — the step's
//! lane dot and segment merge against the tensor core's k16 steps and the tile walk — with the
//! query and the weights carried as two f16 halves to `2⁻²²` of each value. The terms at the
//! seeded magnitudes (logits up to ~12): the dot's f32 sums `√128 · 2⁻²⁴` of the logit
//! (~1e-6), `ex2.approx` 2⁻²² a weight in either walk, the value sums over at most 1,100 keys
//! `√1100 · 2⁻²⁴` (~2e-6 of the largest output); their sum is under 5e-6, and 5e-5 is ten times
//! it. The query's single f16 rounding alone (2⁻¹² of each value, the low half dropped) moves the
//! logits by ~3e-4 and lies outside it.
//!
//! What each clause holds red: a bias distance one past the step's, the query's low half dropped
//! (plain f16 queries miss [`PP_BAND`] on every pass), a window cut one key short or the sink left
//! out turn `prefill_attn`; any change to the controller's order of rounding turns `control_rows`;
//! SwiGLU in SiTU's place in the route block turns `moe_rows`; the conv rings cleared at a pass
//! boundary turn `pass_is_steps`; every visit routed by the first visit's picks turns
//! `pass_is_the_oracle`; a pass buffer one row short turns `pass_reserve`; a head group that
//! reads its rows from the first group's base turns `wide_verify_is_pass` at the ninth row; a
//! conv ring one row short of the window with the lever on turns the whole-window case of
//! `wide_verify_rolls_back` (two short, the one-row case too); a rollback that takes back no
//! more than the captured verify's 7 positions turns `wide_verify_rolls_back` and
//! `wide_windows_leave_the_pass_state` (a rollback refused by name); a rollback that leaves the
//! held position where it was stops the gate at `wide_verify_rolls_back` (the next step is refused
//! by name); a window staged at the written end instead of the held position turns
//! `wide_windows_leave_the_pass_state` alone (the single-window clauses start a window at its
//! own end).
//! A native fill that scales its codes by half turns `moe_rows`' FP4 clauses and the first visits
//! of `full` and `gate-up`; the `exact` word left reading the FP4 rows turns `exact`'s clauses and
//! `pass_act_words`; `gate-up` left running the down GEMM in FP4 turns `pass_act_words`.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2_pp", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::card_leg::{CardLeg, LegBufs, LegRun, LegShape, LegStacks, RouteIo};
    use bloomery_gpu::flash_gqa::window_segments;
    use bloomery_gpu::gemm::{Gemm32Kernels, GemmAct32, GemmKernels, GemmRoute};
    use bloomery_gpu::kquant::Act;
    use bloomery_gpu::loop_control::{
        LoopControlArgs, LoopControlKernels, MAX_MODULES, MAX_N, MAX_RANK, OUT_COLS, scratch_len,
    };
    use bloomery_gpu::rel_bias::{REL, RelBiasArgs, RelBiasKernels};
    use bloomery_gpu::rel_bias_prefill::{RelBiasPrefillKernels, RelPrefillArgs};
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu::{Gpu, GpuError};
    use bloomery_gpu_gates::{GateError, GateRng, bits_equal, checks_failed, max_rel_err, verdict};
    use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};
    use gguf::Split;
    use gguf::quant::{GgmlType, f32_to_f16_bits};
    use model::arch::inkling2::hparams::Hparams;
    use model::placement::CardFormat;
    use model::placement::accepts::{self, LegArms};
    use model::placement::kernels::DownAct;

    /// The Mini's attention shape: heads of 128 values, three query heads a key head.
    const HEAD: usize = 128;
    const N_HEAD: usize = 24;
    const N_KV: usize = 8;
    /// The windowed visits' window and the bias table's extent.
    const WINDOW: usize = 1024;
    const EXTENT: usize = 1024;
    /// [derived] A prompt row against the step's row (module doc).
    const PP_BAND: f32 = 5e-5;
    /// A sink this far above every logit dominates the denominator.
    const SINK_OVER: f32 = 30.0;
    /// The seed of every seeded draw.
    const SEED: u64 = 0x496e_6b32_7070_6174;

    fn scale() -> f32 {
        1.0 / (HEAD as f32).sqrt()
    }

    fn clause(name: &str, pass: bool, detail: &str) -> bool {
        println!("{} {name}: {detail}", verdict(pass));
        pass
    }

    fn banded(name: &str, band: f32, y: &[f32], want: &[f32]) -> bool {
        match max_rel_err(y, want) {
            Ok(rel) => clause(
                name,
                rel <= band,
                &format!("max_rel {rel:.3e} (band {band:.0e})"),
            ),
            Err(e) => clause(name, false, &e.to_string()),
        }
    }

    fn refused(name: &str, r: Result<(), GpuError>) -> bool {
        clause(
            &format!("refusal {name}"),
            matches!(r, Err(GpuError::Shape { .. })),
            &format!("{r:?}"),
        )
    }

    /// The card, its stream and the modules.
    struct Dev {
        gpu: Gpu,
        rel: RelBiasKernels,
        pp: RelBiasPrefillKernels,
        control: LoopControlKernels,
    }

    impl Dev {
        fn stream(&self) -> &CudaStream {
            self.gpu.stream()
        }

        fn up<T: DeviceCopy>(&self, v: &[T]) -> Result<DeviceBuffer<T>, GateError> {
            Ok(DeviceBuffer::from_host(self.stream(), v)?)
        }

        fn read<T: DeviceCopy>(&self, b: &DeviceBuffer<T>) -> Result<Vec<T>, GateError> {
            self.stream().synchronize()?;
            Ok(b.to_host_vec(self.stream())?)
        }

        fn no_fault(&self, name: &str) -> Result<bool, GateError> {
            let f = self.gpu.fault()?;
            Ok(clause(
                &format!("{name} no_fault"),
                f.is_none(),
                &format!("{f:?}"),
            ))
        }
    }

    // -------------------------------------------------- the attention's inputs

    /// One pass's seeded inputs at `n_head` heads: the query rows, `r`, the sinks and the live
    /// counts.
    struct Pass {
        q: Vec<f32>,
        r: Vec<f32>,
        sinks: Vec<f32>,
        n_keys: Vec<u32>,
    }

    impl Pass {
        fn m(&self) -> usize {
            self.n_keys.len()
        }
    }

    /// The bias table: seeded columns, the last column far larger (a distance read one column
    /// off moves the score), the column count the extent.
    fn seeded_bias(rng: &mut GateRng) -> Vec<f32> {
        let mut bias = vec![0.0f32; REL * EXTENT];
        for d in 0..REL {
            for i in 0..EXTENT {
                bias[d * EXTENT + i] = rng.uni(-1.0, 1.0) * (1.0 + d as f32) / 4.0;
            }
            bias[d * EXTENT + EXTENT - 1] = 12.0 * (1.0 + d as f32) / REL as f32;
        }
        bias
    }

    /// A pass of rows at the live counts `n_keys`: a fourth of the heads an all-zero query (the
    /// score is the bias alone), the rest at three magnitudes; the sinks cycling `−inf`, 0, 3 and
    /// [`SINK_OVER`].
    fn seeded_pass(rng: &mut GateRng, n_keys: Vec<u32>, n_head: usize) -> Pass {
        let m = n_keys.len();
        let head_scales = [0.0f32, 0.6, 1.5, 3.0];
        let sink_kinds = [f32::NEG_INFINITY, 0.0, 3.0, SINK_OVER];
        let mut q = vec![0.0f32; m * n_head * HEAD];
        for (i, row) in q.chunks_mut(HEAD).enumerate() {
            let sc = head_scales[i % 4];
            for x in row.iter_mut() {
                *x = rng.uni(-1.0, 1.0) * sc;
            }
        }
        let r = (0..m * n_head * REL).map(|_| rng.uni(-1.0, 1.0)).collect();
        let sinks = (0..m * n_head).map(|i| sink_kinds[(i / 3) % 4]).collect();
        Pass {
            q,
            r,
            sinks,
            n_keys,
        }
    }

    /// The step's launch over the plane: `rel_bias::enqueue` at `m` rows.
    fn step_launch(
        dev: &Dev,
        p: &Pass,
        cache: &DeviceBuffer<u16>,
        bias: &DeviceBuffer<f32>,
        window: usize,
        ctx: usize,
    ) -> Result<Vec<f32>, GateError> {
        let s = dev.stream();
        let m = p.m();
        let segs = window_segments(window);
        let (q, nk, r, sinks) = (
            dev.up(&p.q)?,
            dev.up(&p.n_keys)?,
            dev.up(&p.r)?,
            dev.up(&p.sinks)?,
        );
        let mut part_v = DeviceBuffer::<f32>::zeroed(s, m * N_HEAD * segs * HEAD)?;
        let mut part_ms = DeviceBuffer::<f32>::zeroed(s, m * N_HEAD * segs * 2)?;
        let mut y = DeviceBuffer::<f32>::zeroed(s, m * N_HEAD * HEAD)?;
        dev.rel.enqueue(
            s,
            RelBiasArgs {
                q: &q,
                kc: cache,
                vc: cache,
                n_keys: &nk,
                r: &r,
                bias,
                extent: EXTENT,
                scale: scale(),
                n_kv: N_KV,
                ctx,
                ring_rows: None,
                m,
                window,
                sinks: &sinks,
                part_v: &mut part_v,
                part_ms: &mut part_ms,
                fault: dev.gpu.unlabelled_sink(),
                y: &mut y,
            },
            N_HEAD,
        )?;
        dev.read(&y)
    }

    /// The prompt launch: `rel_bias_prefill::enqueue` at `n_head` heads over `n_kv` key heads.
    #[allow(clippy::too_many_arguments, reason = "one launch helper's flat setup")]
    fn pp_launch(
        dev: &Dev,
        p: &Pass,
        (cache, n_kv, n_head): (&DeviceBuffer<u16>, usize, usize),
        bias: &DeviceBuffer<f32>,
        (window, extent): (usize, usize),
        ctx: usize,
        ring_rows: Option<usize>,
    ) -> Result<Vec<f32>, GateError> {
        let s = dev.stream();
        let m = p.m();
        let (q, nk, r, sinks) = (
            dev.up(&p.q)?,
            dev.up(&p.n_keys)?,
            dev.up(&p.r)?,
            dev.up(&p.sinks)?,
        );
        let mut y = DeviceBuffer::<f32>::zeroed(s, m * n_head * HEAD)?;
        dev.pp.enqueue(
            s,
            RelPrefillArgs {
                q: &q,
                kc: cache,
                vc: cache,
                n_keys: &nk,
                r: &r,
                bias,
                extent,
                scale: scale(),
                n_kv,
                ctx,
                ring_rows,
                m,
                window,
                sinks: &sinks,
                fault: dev.gpu.unlabelled_sink(),
                y: &mut y,
            },
            n_head,
        )?;
        dev.read(&y)
    }

    fn seeded_cache(rng: &mut GateRng, n_kv: usize, rows: usize) -> Vec<u16> {
        (0..n_kv * rows * HEAD)
            .map(|_| f32_to_f16_bits(rng.uni(-1.0, 1.0)))
            .collect()
    }

    fn attention_clauses(dev: &Dev, rng: &mut GateRng) -> Result<Vec<bool>, GateError> {
        const CTX: usize = 2200;
        let host_cache = seeded_cache(rng, N_KV, CTX);
        let cache = dev.up(&host_cache)?;
        let bias = dev.up(&seeded_bias(rng))?;
        let mut ok = Vec::new();
        let passes: [(&str, usize, Vec<u32>); 4] = [
            ("windowed deep", WINDOW, (1990..=2066).collect()),
            ("windowed turnover", WINDOW, (990..=1066).collect()),
            ("windowed head", WINDOW, (1..=40).collect()),
            ("global past the extent", 0, (1061..=1100).collect()),
        ];
        let mut deep = None;
        for (what, window, counts) in passes {
            let p = seeded_pass(rng, counts, N_HEAD);
            let want = step_launch(dev, &p, &cache, &bias, window, CTX)?;
            let got = pp_launch(
                dev,
                &p,
                (&cache, N_KV, N_HEAD),
                &bias,
                (window, EXTENT),
                CTX,
                None,
            )?;
            ok.push(banded(
                &format!("prefill_attn {what} vs the step"),
                PP_BAND,
                &got,
                &want,
            ));
            let again = pp_launch(
                dev,
                &p,
                (&cache, N_KV, N_HEAD),
                &bias,
                (window, EXTENT),
                CTX,
                None,
            )?;
            ok.push(clause(
                &format!("prefill_attn {what} rerun"),
                bits_equal(&got, &again),
                "bit-identical",
            ));
            ok.push(dev.no_fault(&format!("prefill_attn {what}"))?);
            if deep.is_none() {
                deep = Some((p, got));
            }
        }

        // The ring: the window plus the pass's rows and three slots more, each key the rows read
        // at its slot and the three spare slots NaN.
        let (p, plane_bits) = deep.ok_or("the deep pass ran first")?;
        let ring_rows = WINDOW + p.m() - 1 + 3;
        let hi = *p.n_keys.iter().max().ok_or("a pass has rows")? as usize;
        let lo = *p.n_keys.iter().min().ok_or("a pass has rows")? as usize - WINDOW;
        let mut ring = vec![0x7e00u16; N_KV * ring_rows * HEAD];
        for kh in 0..N_KV {
            for key in lo..hi {
                let src = (kh * CTX + key) * HEAD;
                let dst = (kh * ring_rows + key % ring_rows) * HEAD;
                ring[dst..dst + HEAD].copy_from_slice(&host_cache[src..src + HEAD]);
            }
        }
        let ring = dev.up(&ring)?;
        let got = pp_launch(
            dev,
            &p,
            (&ring, N_KV, N_HEAD),
            &bias,
            (WINDOW, EXTENT),
            CTX,
            Some(ring_rows),
        )?;
        ok.push(clause(
            "prefill_ring",
            bits_equal(&got, &plane_bits),
            &format!("a ring of {ring_rows} rows (NaN outside the read keys): the plane's bits"),
        ));

        // The group of six over the eight planes = the group of three over each plane twice.
        let p6 = seeded_pass(rng, (1000..=1040).collect(), 2 * N_HEAD);
        let g6 = pp_launch(
            dev,
            &p6,
            (&cache, N_KV, 2 * N_HEAD),
            &bias,
            (WINDOW, EXTENT),
            CTX,
            None,
        )?;
        let mut twice = Vec::with_capacity(2 * host_cache.len());
        for kh in 0..N_KV {
            let plane = &host_cache[kh * CTX * HEAD..(kh + 1) * CTX * HEAD];
            twice.extend_from_slice(plane);
            twice.extend_from_slice(plane);
        }
        let twice = dev.up(&twice)?;
        let g3 = pp_launch(
            dev,
            &p6,
            (&twice, 2 * N_KV, 2 * N_HEAD),
            &bias,
            (WINDOW, EXTENT),
            CTX,
            None,
        )?;
        ok.push(clause(
            "prefill_group6",
            bits_equal(&g6, &g3),
            "48 heads over 8 = the group of three over the 8 planes each twice, bit for bit",
        ));
        ok.push(dev.no_fault("prefill_group6")?);

        // A live count past ctx: named, NaN rows.
        let bad = seeded_pass(rng, vec![CTX as u32 + 1, 5], N_HEAD);
        let y = pp_launch(
            dev,
            &bad,
            (&cache, N_KV, N_HEAD),
            &bias,
            (WINDOW, EXTENT),
            CTX,
            None,
        )?;
        let f = dev.gpu.fault()?;
        let first_nan = y[..N_HEAD * HEAD].iter().all(|v| v.is_nan());
        let second_fin = y[N_HEAD * HEAD..].iter().all(|v| v.is_finite());
        ok.push(clause(
            "prefill_faults key count",
            f.is_some() && first_nan && second_fin,
            &format!("{f:?}, the refused row NaN, the other finite"),
        ));
        dev.gpu.clear_fault()?;

        // Refusals by name, nothing enqueued.
        let p = seeded_pass(rng, vec![10, 11], N_HEAD);
        let s = dev.stream();
        let (q, nk, r, sinks) = (
            dev.up(&p.q)?,
            dev.up(&p.n_keys)?,
            dev.up(&p.r)?,
            dev.up(&p.sinks)?,
        );
        let mut y = DeviceBuffer::<f32>::zeroed(s, 2 * N_HEAD * HEAD)?;
        let args = |n_kv: usize,
                    extent: usize,
                    ring_rows: Option<usize>,
                    m: usize,
                    y: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            dev.pp.enqueue(
                s,
                RelPrefillArgs {
                    q: &q,
                    kc: &cache,
                    vc: &cache,
                    n_keys: &nk,
                    r: &r,
                    bias: &bias,
                    extent,
                    scale: scale(),
                    n_kv,
                    ctx: CTX,
                    ring_rows,
                    m,
                    window: WINDOW,
                    sinks: &sinks,
                    fault: dev.gpu.unlabelled_sink(),
                    y,
                },
                N_HEAD,
            )
        };
        ok.push(refused("group of four", args(6, EXTENT, None, 2, &mut y)));
        ok.push(refused(
            "ring under the window and the pass",
            args(N_KV, EXTENT, Some(WINDOW), 2, &mut y),
        ));
        ok.push(refused("zero extent", args(N_KV, 0, None, 2, &mut y)));
        let mut short = DeviceBuffer::<f32>::zeroed(s, N_HEAD * HEAD)?;
        ok.push(refused(
            "short output",
            args(N_KV, EXTENT, None, 2, &mut short),
        ));
        Ok(ok)
    }

    // -------------------------------------------------- the loop controller over rows

    /// The Mini's controller width and rank, and its norm's epsilon.
    const CTRL_N: usize = 2304;
    const CTRL_RANK: usize = 64;
    const CTRL_EPS: f32 = 1e-6;

    /// The three modules' seeded inputs at `(n, rank, m)`: rows at five magnitudes, so the two
    /// norms differ row to row; with `nan_at`, module 0's row there carries a NaN.
    struct Control {
        cur: Vec<DeviceBuffer<f32>>,
        msg: Vec<DeviceBuffer<f32>>,
        down: Vec<DeviceBuffer<f32>>,
        gain: Vec<DeviceBuffer<f32>>,
        forget: Vec<DeviceBuffer<f32>>,
        shape: (usize, usize, usize),
    }

    fn seeded_control(
        dev: &Dev,
        rng: &mut GateRng,
        (n, rank, m): (usize, usize, usize),
        nan_at: Option<usize>,
    ) -> Result<Control, GateError> {
        let mut c = Control {
            cur: Vec::new(),
            msg: Vec::new(),
            down: Vec::new(),
            gain: Vec::new(),
            forget: Vec::new(),
            shape: (n, rank, m),
        };
        for mi in 0..MAX_MODULES {
            let rows = |rng: &mut GateRng| -> Vec<f32> {
                (0..m * n)
                    .map(|i| rng.uni(-1.0, 1.0) * (0.25 + ((i / n) % 5) as f32))
                    .collect()
            };
            let mut cur = rows(rng);
            if let (0, Some(t)) = (mi, nan_at) {
                cur[t * n + n / 2] = f32::NAN;
            }
            let msg = rows(rng);
            let mut w =
                |len: usize, s: f32| -> Vec<f32> { (0..len).map(|_| rng.uni(-s, s)).collect() };
            let down = w(rank * 2 * n, 1.0 / (n as f32).sqrt());
            let gain = w(n * rank, 1.0 / (rank as f32).sqrt());
            let forget = w(n * rank, 1.0 / (rank as f32).sqrt());
            c.cur.push(dev.up(&cur)?);
            c.msg.push(dev.up(&msg)?);
            c.down.push(dev.up(&down)?);
            c.gain.push(dev.up(&gain)?);
            c.forget.push(dev.up(&forget)?);
        }
        Ok(c)
    }

    fn control_args<'a>(dev: &Dev, c: &'a Control, mi: usize) -> LoopControlArgs<'a> {
        let (n, rank, m) = c.shape;
        LoopControlArgs {
            cur: &c.cur[mi],
            msg: &c.msg[mi],
            down: &c.down[mi],
            gain: &c.gain[mi],
            forget: &c.forget[mi],
            n,
            rank,
            m,
            eps: CTRL_EPS,
            fault: dev.gpu.unlabelled_sink(),
        }
    }

    /// One module's step pair and rows pair on `c`: the scratch and the output of each.
    fn control_one(dev: &Dev, c: &Control) -> Result<[Vec<f32>; 4], GateError> {
        let s = dev.stream();
        let (n, rank, m) = c.shape;
        let mut out = Vec::new();
        for rows in [false, true] {
            let mut h = DeviceBuffer::<f32>::zeroed(s, scratch_len(1, m, rank))?;
            let mut y = DeviceBuffer::<f32>::zeroed(s, m * n)?;
            if rows {
                dev.control
                    .enqueue_rows(s, control_args(dev, c, 0), &mut h, &mut y)?;
            } else {
                dev.control
                    .enqueue(s, control_args(dev, c, 0), &mut h, &mut y)?;
            }
            out.push(dev.read(&h)?);
            out.push(dev.read(&y)?);
        }
        let [h0, y0, h1, y1]: [Vec<f32>; 4] = out.try_into().map_err(|_| "four buffers read")?;
        Ok([h0, y0, h1, y1])
    }

    /// The three attention modules' step and rows launches on `c`: the scratch and the three
    /// outputs, step first.
    fn control_three(dev: &Dev, c: &Control) -> Result<[Vec<Vec<f32>>; 2], GateError> {
        let s = dev.stream();
        let (n, rank, m) = c.shape;
        let mut out = Vec::new();
        for rows in [false, true] {
            let mut h = DeviceBuffer::<f32>::zeroed(s, scratch_len(MAX_MODULES, m, rank))?;
            let (mut y0, mut y1, mut y2) = (
                DeviceBuffer::<f32>::zeroed(s, m * n)?,
                DeviceBuffer::<f32>::zeroed(s, m * n)?,
                DeviceBuffer::<f32>::zeroed(s, m * n)?,
            );
            let a = [0, 1, 2].map(|mi| control_args(dev, c, mi));
            if rows {
                dev.control
                    .enqueue_attn_rows(s, a, &mut h, [&mut y0, &mut y1, &mut y2])?;
            } else {
                dev.control
                    .enqueue_attn(s, a, &mut h, [&mut y0, &mut y1, &mut y2])?;
            }
            out.push(vec![
                dev.read(&h)?,
                dev.read(&y0)?,
                dev.read(&y1)?,
                dev.read(&y2)?,
            ]);
        }
        let [step, rows]: [Vec<Vec<f32>>; 2] = out.try_into().map_err(|_| "two arms read")?;
        Ok([step, rows])
    }

    /// 5. `control_rows`: the rows form (`enqueue_rows`) equals the step pair (`enqueue`) bit
    ///    for bit — the scratch and the output — at a prompt ubatch of 512 rows at the Mini's
    ///    shape, a ragged pass of 37, a width off the output group and a rank off the warp's
    ///    eight, one output at rank 1 over 33 rows, the widest staging over 9.
    /// 6. `control_attn_rows`: the three attention modules' rows form (`enqueue_attn_rows`)
    ///    equals `enqueue_attn` bit for bit at 100 rows.
    /// 7. `control_rows_nan`: a NaN in one row: that row's output NaN in both forms, the fault
    ///    raised by both, every other row the step's bits.
    fn control_clauses(dev: &Dev, rng: &mut GateRng) -> Result<Vec<bool>, GateError> {
        let mut ok = Vec::new();
        for shape in [
            (CTRL_N, CTRL_RANK, 512usize),
            (CTRL_N, CTRL_RANK, 37),
            (200, 7, 3),
            (OUT_COLS + 1, 1, 33),
            (MAX_N, MAX_RANK, 9),
            (CTRL_N, 63, 40),
        ] {
            let c = seeded_control(dev, rng, shape, None)?;
            let [h0, y0, h1, y1] = control_one(dev, &c)?;
            let (n, rank, m) = shape;
            ok.push(clause(
                &format!("control_rows {n} wide at rank {rank}, {m} rows"),
                bits_equal(&h0, &h1) && bits_equal(&y0, &y1),
                "the scratch and the output = the step's bits",
            ));
            ok.push(dev.no_fault(&format!("control_rows {n}x{rank}x{m}"))?);
        }
        let c = seeded_control(dev, rng, (CTRL_N, CTRL_RANK, 100), None)?;
        let [step, rows] = control_three(dev, &c)?;
        let same = step.iter().zip(&rows).all(|(a, b)| bits_equal(a, b));
        ok.push(clause(
            "control_attn_rows three modules, 100 rows",
            same,
            "the scratch and the three outputs = enqueue_attn's bits",
        ));
        ok.push(dev.no_fault("control_attn_rows")?);

        let nan_row = 5;
        let c = seeded_control(dev, rng, (CTRL_N, CTRL_RANK, 12), Some(nan_row))?;
        let s = dev.stream();
        let (n, rank, m) = c.shape;
        let mut faults = Vec::new();
        let mut ys = Vec::new();
        for rows in [false, true] {
            let mut h = DeviceBuffer::<f32>::zeroed(s, scratch_len(1, m, rank))?;
            let mut y = DeviceBuffer::<f32>::zeroed(s, m * n)?;
            if rows {
                dev.control
                    .enqueue_rows(s, control_args(dev, &c, 0), &mut h, &mut y)?;
            } else {
                dev.control
                    .enqueue(s, control_args(dev, &c, 0), &mut h, &mut y)?;
            }
            ys.push(dev.read(&y)?);
            faults.push(dev.gpu.fault()?);
            dev.gpu.clear_fault()?;
        }
        let row = nan_row * n..(nan_row + 1) * n;
        let nan_both = ys.iter().all(|y| y[row.clone()].iter().all(|v| v.is_nan()));
        let rest_same = bits_equal(&ys[0][..row.start], &ys[1][..row.start])
            && bits_equal(&ys[0][row.end..], &ys[1][row.end..]);
        ok.push(clause(
            "control_rows_nan",
            nan_both && rest_same && faults.iter().all(Option::is_some),
            &format!(
                "row {nan_row} NaN in both forms, the others the step's bits; faults {faults:?}"
            ),
        ));
        Ok(ok)
    }

    // -------------------------------------------------- the prompt MoE over rows

    /// Rows of the MoE pass: a prompt ubatch.
    const MOE_ROWS: usize = 512;
    /// [derived] The prompt route block's down rows against the step leg's, rel-L2 over every
    /// slot (module doc, clause 8).
    const MOE_BAND: f64 = 3e-2;
    /// PIN(2026-11-27): the prompt route block over FP4 rows in both roles (`full`) against the
    /// step leg, rel-L2 over every slot ([`moe_clauses`]' FP4 note).
    const MOE_FP4_BAND: f64 = 2.2e-1;
    /// PIN(2026-11-27): the same with the down rows in 8 bits (`gate-up`), under `full`'s own
    /// reading so a `gate-up` that ran the down GEMM in FP4 is out of it.
    const MOE_FP4_GATE_UP_BAND: f64 = 1.7e-1;
    const RECIPE: &str = "gate-inkling2-pp";

    /// The leg's gate·up and down arms: the family's NVFP4 planes and Q8_0 blocks.
    fn moe_arm(ty: GgmlType) -> bool {
        matches!(ty, GgmlType::NVFP4 | GgmlType::Q8_0)
    }
    const GATE_UP_ROLE: &str = "a resident fused-w13 half of NVFP4 planes or Q8_0 blocks";
    const DOWN_ROLE: &str = "a resident down stack of NVFP4 planes or Q8_0 blocks";

    fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&g, &w) in got.iter().zip(want) {
            num += (f64::from(g) - f64::from(w)).powi(2);
            den += f64::from(w).powi(2);
        }
        if got.len() != want.len() || !num.is_finite() || den == 0.0 {
            return f64::INFINITY;
        }
        (num / den).sqrt()
    }

    /// The first stored layer whose fused w13 stack is NVFP4 and the first whose is Q8_0.
    fn moe_layers(split: &Split, hp: &Hparams) -> Result<[usize; 2], GateError> {
        let (mut nvfp4, mut q8) = (None, None);
        for l in 0..hp.n_layer {
            let name = format!("blk.{l}.ffn_gate_up_exps.weight");
            let (_, tt) = split
                .find(&name)
                .ok_or_else(|| format!("{name} is not in the model file"))?;
            match tt.ty {
                GgmlType::NVFP4 if nvfp4.is_none() => nvfp4 = Some(l),
                GgmlType::Q8_0 if q8.is_none() => q8 = Some(l),
                _ => {}
            }
        }
        match (nvfp4, q8) {
            (Some(a), Some(b)) => Ok([a, b]),
            _ => Err("the model file holds no NVFP4 and Q8_0 pair of expert sets".into()),
        }
    }

    /// 8. `moe_rows`: the prompt route block (`card_leg::RouteBlock::enqueue_rule`: the route
    ///    table, the 32-value gate and up GEMMs over the NVFP4 planes with their per-expert
    ///    scales or the Q8_0 blocks, SiTU at the file's betas into the down's q8 blocks, the
    ///    down GEMM) over 512 seeded rows and seeded picks, against the step's leg (`CardLeg`:
    ///    the `_sel` launches) on the same rows: every slot's down row within [`MOE_BAND`] by
    ///    rel-L2, on an NVFP4 layer and the Q8_0 coda alike, the file's real expert stacks.
    /// 9. `moe_leg_rows`: the leg over the 512 rows equals the leg over one row at the first
    ///    and the last row, bit for bit: the step's leg is the rows' own reference.
    ///
    /// [derived] [`MOE_BAND`]: the two paths read the same weight blocks but quantize the input
    /// rows onto two grids — the leg's gate·up reads q8_1 at one scale a 128 values (`Q8Act`,
    /// `enqueue_quantize_q8_1_cols`), the route block's 32-value GEMMs one a 32 (`GemmAct32`) —
    /// so the gate·up sums carry two independent roundings of the same rows: each
    /// `(amax/rms)/(127·√12)` ≈ 1.7/440 ≈ 3.9e-3 of a seeded uniform row, together √2 · 3.9e-3
    /// ≈ 5.5e-3 of each sum, and the SiTU rows (the gate's and the up's errors independent,
    /// the tanh·sigmoid damping the gate's) 5.5e-3 to 7.8e-3 (the detail prints this stage).
    /// The down's inputs are both q8 blocks of 32, but of rows already apart by that much, so
    /// their roundings add from nothing to √2 · 6.8e-3 (SiTU rows' amax/rms ≈ 3): the down rows
    /// 7.8e-3 to 1.24e-2 by rel-L2. 3e-2 is 2.5 times the top. SiTU equals SwiGLU where both caps
    /// are loose (`|g| ≪ beta`, `|u| ≪ linear_beta`), so SwiGLU in its place moves the rows only
    /// where the gate sums reach the cap: past the band at these rows, not by order 1; the wrong
    /// expert's rows move them by order 1. The f32 order of the block sums (the gemv's lane fold
    /// against the GEMM's k walk, ~√72 · 2⁻²⁴) is three orders under it.
    ///
    /// On a native FP4 build the same block also runs over FP4 rows (an E2M1 code a value, a UE4M3
    /// scale of `amax/6` a block of 16, rounded to nearest), the rows of both roles (`full`) and
    /// of the gate·up alone (`gate-up`), each within its band of the leg's rows.
    /// [derived] [`MOE_FP4_BAND`], [`MOE_FP4_GATE_UP_BAND`]: the format rounds a block of 16 by
    /// 10.1 % of a seeded uniform row and 9.1 % of SiTU rows (amax/rms ≈ 2.7 over a block). A
    /// GEMM's sums keep their input's ratio (a weight's noise projection is the row's), so the gate
    /// and up sums each carry 10.1 %, the SiTU product √2 of it less the tanh·sigmoid's damping:
    /// `gate-up`'s down rows read 14.6 %, `full`'s add the down input's 9.1 % in quadrature, 17.3 %
    /// (a numpy walk of this recipe over random weights; the card reads 14.8 % and 17.4 % on the
    /// fixture, within 1.5 % of it). The format's other rounding rules (the scale exact, rounded
    /// up to the next UE4M3 value, a power of two, one scale a 32) read 17.0 to 20.8 % (`full`) and
    /// 14.2 to 16.4 % (`gate-up`): a quantizer's choice, inside the bands; a truncating round
    /// (48.7 %) and a code scaled by half (88 %) are defects, outside. `full`'s band is the
    /// largest rule's reading with the model's gap on it, 20.8 % · 1.05 = 21.9 %; `gate-up`'s is
    /// the largest of its own, 16.4 % · 1.01 = 16.6 %, which lies under `full`'s reading.
    /// [measured] On the Mini's own expert stacks (the real tier) `full` reads 17.0 % (the worst
    /// slot 22.5 %) and `gate-up` 14.3 % (19.2 %), on the fixture's 17.4 % and 14.8 %: 1.29 and
    /// 1.19 under the bands on the real file, 1.26 and 1.15 on the fixture. `full` on the real
    /// file reads at `gate-up`'s band, so there this clause does not tell the two words apart;
    /// the fixture tier's `pass_act_words` does.
    fn moe_clauses(dev: &Dev, rng: &mut GateRng) -> Result<Vec<bool>, GateError> {
        let path = bloomery_gpu_gates::ref_model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        bloomery_gpu_gates::expect_arch(&split, model::arch::Arch::Inkling2, RECIPE)?;
        let hp = Hparams::read(&split).map_err(|e| format!("{}: {e}", path.display()))?;
        let s = dev.stream();
        let gpu = &dev.gpu;
        let leg = CardLeg::load(gpu)?;
        let gemm = GemmKernels::load(gpu.context())?;
        let g32 = Gemm32Kernels::load(gpu.context())?;
        let rule = Act::Situ {
            beta: hp.situ.gate_beta,
            linear_beta: hp.situ.value_beta,
        };
        let (embd, n_expert, n_used) = (hp.n_embd, hp.n_expert, hp.n_used[0]);
        let t = MOE_ROWS;
        let slots = t * n_used;
        let x_host: Vec<f32> = (0..t * embd)
            .map(|i| rng.uni(-1.0, 1.0) * (0.5 + ((i / embd) % 3) as f32))
            .collect();
        let mut ids_host = Vec::with_capacity(slots);
        for _ in 0..t {
            let mut pool: Vec<u32> = (0..n_expert as u32).collect();
            for k in 0..n_used {
                let j = k + (rng.unit() * (n_expert - k) as f32) as usize % (n_expert - k);
                pool.swap(k, j);
                ids_host.push(pool[k]);
            }
        }
        let (x, ids) = (dev.up(&x_host)?, dev.up(&ids_host)?);
        let mut ok = Vec::new();
        for l in moe_layers(&split, &hp)? {
            let ff = hp.expert_ff[l];
            let (fused, down_name) = (
                format!("blk.{l}.ffn_gate_up_exps.weight"),
                format!("blk.{l}.ffn_down_exps.weight"),
            );
            let scaled = matches!(
                split.find(&fused).map(|(_, tt)| tt.ty),
                Some(GgmlType::NVFP4)
            );
            let mut w = Weights::load(s, &split, l..l + 1, false)?;
            if !scaled {
                // The Q8_0 entries of both paths read the file's blocks.
                w.relayout(s, &split, &fused, CardFormat::KQuant)?;
                w.relayout(s, &split, &down_name, CardFormat::KQuant)?;
            }
            let (gate, up) = w.split_fused_w13(s, &fused, ff)?;
            let stacks = LegStacks::of_arms(
                &w,
                [gate.as_str(), up.as_str(), down_name.as_str()],
                LegArms {
                    gate_up: moe_arm,
                    down: moe_arm,
                    mixed: accepts::one_type,
                },
                (GATE_UP_ROLE, DOWN_ROLE),
            )?;
            let fault = gpu.layer_sink(l)?;

            // The step's leg over the rows, and over one row at the first and the last.
            let leg_rows = |m: usize, x: &DeviceBuffer<f32>, sel: &DeviceBuffer<u32>| {
                let shape = LegShape {
                    cap: m,
                    slots_per_col: n_used,
                    n: embd,
                    ff,
                };
                let mut bufs = LegBufs::for_down(s, shape, DownAct::Q8Blocks32)?;
                let mut down = DeviceBuffer::<f32>::zeroed(s, m * n_used * embd)?;
                leg.enqueue_rows(
                    gpu,
                    &mut bufs,
                    &LegRun {
                        layer: l,
                        stacks: &stacks,
                        normed: x,
                        m,
                        sel,
                        n_card: n_expert,
                        rule,
                    },
                    &mut down,
                )?;
                Ok::<_, GateError>((dev.read(bufs.act_rows())?, dev.read(&down)?))
            };
            let (leg_situ, leg_all) = leg_rows(t, &x, &ids)?;
            let mut one_same = true;
            for row in [0, t - 1] {
                let x1 = dev.up(&x_host[row * embd..(row + 1) * embd])?;
                let ids1 = dev.up(&ids_host[row * n_used..(row + 1) * n_used])?;
                let (_, one) = leg_rows(1, &x1, &ids1)?;
                let span = row * n_used * embd..(row + 1) * n_used * embd;
                one_same &= bits_equal(&one, &leg_all[span]);
            }

            // The prompt route block over the same rows.
            let block = stacks.block(ff, embd)?;
            let mut route = GemmRoute::new(s, slots, n_expert)?;
            gemm.enqueue_route(s, &ids, slots, &mut route, fault)?;
            let mut x32 = GemmAct32::new(s, t, embd)?;
            g32.enqueue_quantize_gemm32(s, &x, t, &mut x32, fault)?;
            let mut g = DeviceBuffer::<f32>::zeroed(s, slots * ff)?;
            let mut u = DeviceBuffer::<f32>::zeroed(s, slots * ff)?;
            let mut h32 = GemmAct32::new(s, slots, ff)?;
            let mut y = DeviceBuffer::<f32>::zeroed(s, slots * embd)?;
            block.enqueue_rule(
                gpu,
                (None, &g32),
                (&route, n_used),
                slots,
                (
                    RouteIo {
                        x128: None,
                        x32: Some(&x32),
                        g: &mut g,
                        u: &mut u,
                        h128: None,
                        h32: Some(&mut h32),
                        y: &mut y,
                    },
                    rule,
                ),
                fault,
            )?;
            let got = dev.read(&y)?;
            let rel = rel_l2(&got, &leg_all);
            // The stage split: the route block's gate and up sums through the host SiTU rule
            // against the leg's SiTU rows (the gate·up stage alone).
            let (gh, uh) = (dev.read(&g)?, dev.read(&u)?);
            let Act::Situ { beta, linear_beta } = rule else {
                return Err("the family's rule is SiTU".into());
            };
            let situ_host: Vec<f32> = gh
                .iter()
                .zip(&uh)
                .map(|(&a, &b)| bloomery_gpu::kquant::act::situ(a, b, beta, linear_beta))
                .collect();
            let situ_rel = rel_l2(&situ_host, &leg_situ);
            let worst = (0..slots)
                .map(|sl| {
                    let span = sl * embd..(sl + 1) * embd;
                    rel_l2(&got[span.clone()], &leg_all[span])
                })
                .fold(0.0f64, f64::max);
            let quant = if scaled { "nvfp4" } else { "q8_0" };
            ok.push(clause(
                &format!("moe_rows l={l} ({quant}) route block vs the step leg"),
                rel <= MOE_BAND,
                &format!(
                    "{t} rows x {n_used} slots, ff {ff}: rel-L2 {rel:.3e} (band {MOE_BAND:.0e}), \
                     the worst slot {worst:.3e}; the gate·up stage (SiTU rows) {situ_rel:.3e}"
                ),
            ));
            // The same block over the native FP4 planes (`BLOOMERY_INK2_PASS_ACT`'s `full`: the
            // rows of both roles in FP4; `gate-up`: the gate·up's alone) against the step's leg.
            if scaled && bloomery_gpu::NATIVE_FP4 {
                for (word, band, down_fp4) in [
                    ("full", MOE_FP4_BAND, true),
                    ("gate-up", MOE_FP4_GATE_UP_BAND, false),
                ] {
                    let mut x32n = GemmAct32::new_routed(s, t, embd)?;
                    g32.enqueue_quantize_gemm32(s, &x, t, &mut x32n, fault)?;
                    let mut h32n = if down_fp4 {
                        GemmAct32::new_routed(s, slots, ff)?
                    } else {
                        GemmAct32::new(s, slots, ff)?
                    };
                    let mut gn = DeviceBuffer::<f32>::zeroed(s, slots * ff)?;
                    let mut un = DeviceBuffer::<f32>::zeroed(s, slots * ff)?;
                    let mut yn = DeviceBuffer::<f32>::zeroed(s, slots * embd)?;
                    block.enqueue_rule(
                        gpu,
                        (None, &g32),
                        (&route, n_used),
                        slots,
                        (
                            RouteIo {
                                x128: None,
                                x32: Some(&x32n),
                                g: &mut gn,
                                u: &mut un,
                                h128: None,
                                h32: Some(&mut h32n),
                                y: &mut yn,
                            },
                            rule,
                        ),
                        fault,
                    )?;
                    let got = dev.read(&yn)?;
                    let rel = rel_l2(&got, &leg_all);
                    let worst = (0..slots)
                        .map(|sl| {
                            let span = sl * embd..(sl + 1) * embd;
                            rel_l2(&got[span.clone()], &leg_all[span])
                        })
                        .fold(0.0f64, f64::max);
                    ok.push(clause(
                        &format!("moe_rows l={l} ({quant}) {word} FP4 rows vs the step leg"),
                        rel <= band,
                        &format!(
                            "{t} rows x {n_used} slots, ff {ff}: rel-L2 {rel:.3e} (band {band:.2e}), \
                             the worst slot {worst:.3e}"
                        ),
                    ));
                }
            }
            ok.push(clause(
                &format!("moe_leg_rows l={l} ({quant})"),
                one_same,
                "the leg over 512 rows = the leg over one row at rows 0 and 511, bit for bit",
            ));
            ok.push(dev.no_fault(&format!("moe l={l}"))?);
        }
        Ok(ok)
    }

    /// The whole-card prompt pass (`Body`'s `prompt_pass`) on the tier's model file: clauses 10 to
    /// 12 and the development timing (module doc).
    mod pass {
        use super::clause;
        use bloomery_gpu::arch::inkling2::{Body, StoreHost, TAP_STAGES};
        use bloomery_gpu::model::StepMode;
        use bloomery_gpu::{Gpu, GpuError, GpuModel};
        use bloomery_gpu_gates::prompts::{MARGIN_FLOOR, std_normal_cdf};
        use bloomery_gpu_gates::rel::rel;
        use bloomery_gpu_gates::tier::{self, Tier};
        use bloomery_gpu_gates::{
            GateError, RefManifest, RowKind, bits_equal, open_split, ref_tensor_logical_in,
            topk_ids_logical_within,
        };
        use bloomery_levers::Ink2PassAct;
        use gguf::quant::half_to_f32;
        use model::arch::Arch;
        use model::arch::inkling2::hparams::Hparams;
        use model::arch::inkling2::place::{Inputs, WIDE_VERIFY_ROWS, WideVerify};
        use refset::arch::{inkling2, prompt_tables};

        const NAME: &str = "gate_inkling2_pp";
        const RECIPE: &str = "gate-inkling2-pp";
        /// The fixture tier's stores: two calls of set `e` (1,038 ids each), so the second call
        /// carries every store across a call boundary and wraps the windowed visits' rings
        /// (1,536 rows under this context).
        const CTX: usize = 4096;
        /// The real tier's stores: the development timing's longest prompt and room past it.
        const CTX_REAL: usize = 8192;
        /// The development timing's prompt lengths.
        const DEV_P: [usize; 2] = [512, 4096];
        /// The development decode timing's depths (the prompt pass's rows before the steps), its
        /// warm steps (the first captures the step) and its timed steps.
        const DEV_DEPTH: [usize; 2] = [6, 4096];
        const DEV_WARM: usize = 4;
        const DEV_STEPS: usize = 64;
        const N_USED: usize = 8;
        const N_EXPERT: u32 = 128;
        /// The kept logits rows: every 64th row of a call and its last.
        const SCORE_EVERY: usize = 64;
        const L_OUT: usize = TAP_STAGES.len() - 1;
        /// `gate_inkling2_e2e`'s forced-chain bands by block (its `FORCED_BANDS` and
        /// `FORCED_STAGE_BANDS`, the visit outputs and the other stages against the vendor's
        /// nodes): clause 11 holds the pass's taps to them.
        const FORCED_BANDS: [f64; 3] = [6.6e-2, 2.0e-1, 4.3e-1];
        const FORCED_STAGE_BANDS: [f64; 2] = [1.2e-1, 3.5e-1];
        /// [derived] The first visit's stores, pass against steps, the worst key or value row
        /// (every head of a position) and the conv ring by relative L2. The first visit's keys and
        /// values are its k and v projections (and taps) of the normed embedding through the
        /// convs and the epilogue: the pass's projections read the row in q8 blocks of 32, the
        /// step's gemv the f32 row, so each output carries one input rounding,
        /// `(amax / rms) / (127 · √12)` of the block, ≈ 2.5 / 440 ≈ 5.7e-3 of a row, plus a
        /// half-ulp of f16 (2⁻¹²) where the two land in different f16 values. The conv ring also
        /// holds the post convs' inputs: the attention output (that rounding through the
        /// projections and the attention, ~1e-2) and the routed sum (the route GEMM's 32-value
        /// grid against the leg's 128-value one, `MOE_BAND`'s ~1.1e-2). 4e-2 is about three
        /// times the worst of these; a ring that forgets its rows at a boundary moves those rows
        /// by order 1.
        const FIRST_VISIT_BAND: f64 = 4e-2;
        /// PIN(2026-11-27): the FP4 arms' first visits (`full`: both roles' rows in FP4;
        /// `gate-up`: the gate·up's), one rel-L2 band a visit of the key/value rows and the conv
        /// ring; the visits past the list are printed ([`Bands::visits`]).
        /// [derived] Visit 0's keys and values are the base's (no routed layer before them), so
        /// its worst figure is the conv ring's, which holds the routed sum: at most the route
        /// block's own FP4 error (`MOE_FP4_BAND`'s derivation: 17.4 % `full`, 14.8 % `gate-up`
        /// on the fixture), less what the ring's other contents dilute; visit 1's keys and values
        /// are the first made of a routed state. Each band is the arm's reading times the model's
        /// largest quantizer rule over the clean one and its gap to the card, 1.20 · 1.05 = 1.26.
        /// Past visit 1 the pass's stores and the steps' decorrelate (the unrelated pair of equal
        /// norm reads 1.41, `full` reads 0.6 to 0.7 at visit 5 and 1.2 at visit 11, where the 8-bit
        /// arm's bands run to visit 11 at 0.1 to 0.26), so a band there holds nothing: printed.
        const FULL_VISITS: [f64; 2] = [1.8e-1, 3.2e-1];
        const GATE_UP_VISITS: [f64; 2] = [1.5e-1, 2.7e-1];
        /// PIN(2026-11-27): the FP4 arms' taps at the last row against the vendor's nodes, the
        /// first [`FP4_TAP_VISITS`] visits' entries within one rel-L2 band, the later printed:
        /// [derived] the same factor 1.26 on the arm's worst reading over those visits.
        const FP4_TAP_VISITS: usize = 2;
        const FULL_TAPS: f64 = 3.3e-1;
        const GATE_UP_TAPS: f64 = 2.9e-1;
        /// `gate_inkling2_e2e`'s `SIGMA_FIXTURE`: the fixture's logit deviation between two
        /// implementations, the σ of the greedy pin ([`greedy_pin`]).
        const SIGMA_FIXTURE: f64 = 1.5;

        /// The disagreements the Gaussian error of two implementations predicts at the margins of
        /// `margins` at or past [`MARGIN_FLOOR`], and the pin that follows: the expected count plus
        /// three standard deviations of it, rounded up (`gate_inkling2_e2e`'s `forced_pin`).
        fn greedy_pin(margins: &[f32], sigma: f64) -> (f64, usize) {
            let pair = sigma * std::f64::consts::SQRT_2;
            let expected: f64 = margins
                .iter()
                .filter(|&&m| m >= MARGIN_FLOOR)
                .map(|&m| std_normal_cdf(-f64::from(m) / pair))
                .sum();
            (expected, (expected + 3.0 * expected.sqrt()).ceil() as usize)
        }

        /// A fixture set's name, its ids, and its first greedy id and margin.
        type GreedySet = (&'static str, Vec<u32>, (u32, f32));

        /// Every fixture set's ids and its first greedy id and margin.
        fn open_greedy() -> Result<Vec<GreedySet>, GateError> {
            let family = &inkling2::fixture::LCPP;
            let sets = [
                inkling2::fixture::A,
                inkling2::fixture::B,
                inkling2::fixture::C,
                inkling2::fixture::D,
                inkling2::fixture::E,
            ];
            sets.iter()
                .map(|&name| {
                    let path = tier::fixture_set("the pass clauses", family, name)?;
                    let man = RefManifest::open(&path, family)?;
                    let g = prompt_tables::greedy(&man)?;
                    let first = g
                        .ids
                        .first()
                        .zip(g.margins.first())
                        .map(|(&id, &m)| (id, m))
                        .ok_or_else(|| format!("{name}: an empty greedy table"))?;
                    Ok((name, prompt_tables::tokens(&man)?.to_vec(), first))
                })
                .collect()
        }

        /// Set `e` of the fixture's family: its ids, the vendor's picks at every position and
        /// every visit's [`TAP_STAGES`] at the last position.
        struct SetE {
            prompt: Vec<u32>,
            picks: (Vec<Vec<u32>>, Vec<Vec<f32>>),
            stages: Vec<Vec<Option<Vec<f32>>>>,
        }

        /// Every occurrence of `name` in order: the prompt's rows.
        fn all_rows(man: &RefManifest, name: &str) -> Result<Vec<f32>, GateError> {
            let mut out = Vec::new();
            let mut occ = 0u32;
            while let Some(row) = man.find(RowKind::Tensor, name, occ) {
                out.extend(ref_tensor_logical_in(&man.dir, row)?);
                occ += 1;
            }
            Ok(out)
        }

        /// The last row of `n` values of node `name`, `None` where the dump names none.
        fn last_row(
            man: &RefManifest,
            name: &str,
            n: usize,
        ) -> Result<Option<Vec<f32>>, GateError> {
            if man.tensor(name, 0).is_err() {
                return Ok(None);
            }
            let mut occ = 0u32;
            while man.tensor(name, occ + 1).is_ok() {
                occ += 1;
            }
            let all = ref_tensor_logical_in(&man.dir, man.tensor(name, occ)?)?;
            if all.len() < n || !all.len().is_multiple_of(n) {
                return Err(format!(
                    "{name} occurrence {occ}: {} values, not rows of {n}",
                    all.len()
                )
                .into());
            }
            Ok(Some(all[all.len() - n..].to_vec()))
        }

        fn open_e(widths: &[usize; TAP_STAGES.len()], visits: usize) -> Result<SetE, GateError> {
            let family = &inkling2::fixture::LCPP;
            let path = tier::fixture_set("the pass clauses", family, inkling2::fixture::E)?;
            let man = RefManifest::open(&path, family)?;
            let prompt: Vec<u32> = prompt_tables::tokens(&man)?.to_vec();
            let p = prompt.len();
            let (mut ids, mut ws) = (Vec::new(), Vec::new());
            for v in 0..visits {
                let topk = format!("ffn_moe_topk-{v}");
                let mut got = Vec::new();
                let mut occ = 0u32;
                while let Some(row) = man.find(RowKind::Tensor, &topk, occ) {
                    got.extend(
                        topk_ids_logical_within(&man, row, N_EXPERT)?
                            .into_iter()
                            .map(|id| id as u32),
                    );
                    occ += 1;
                }
                let w = all_rows(&man, &format!("ffn_moe_weights_scaled-{v}"))?;
                if got.len() != p * N_USED || w.len() != p * N_USED {
                    return Err(format!(
                        "visit {v}: {} picks and {} weights for {p} positions",
                        got.len(),
                        w.len()
                    )
                    .into());
                }
                ids.push(got);
                ws.push(w);
            }
            let stages = (0..visits)
                .map(|v| {
                    TAP_STAGES
                        .iter()
                        .zip(widths)
                        .map(|(stage, &w)| last_row(&man, &format!("{stage}-{v}"), w))
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(SetE {
                prompt,
                picks: (ids, ws),
                stages,
            })
        }

        /// Each visit's block: the block joins at or before it, less one (`gate_inkling2_e2e`'s).
        fn blocks_of(table: &[(u32, u32)], block: usize) -> Vec<usize> {
            let mut joins = 0usize;
            table
                .iter()
                .map(|&(l, _)| {
                    if (l as usize).is_multiple_of(block) {
                        joins += 1;
                    }
                    joins.saturating_sub(1)
                })
                .collect()
        }

        /// The vendor's picks of every visit at `rows` positions from `from` of the set's (the
        /// positions past the set's last taken from its first again), visit-major then
        /// position-major.
        fn picks_at(s: &SetE, from: usize, rows: usize) -> (Vec<u32>, Vec<f32>) {
            let p = s.prompt.len();
            let (mut ids, mut ws) = (Vec::new(), Vec::new());
            for (vi, vw) in s.picks.0.iter().zip(&s.picks.1) {
                for pos in from..from + rows {
                    let at = (pos % p) * N_USED..(pos % p + 1) * N_USED;
                    ids.extend_from_slice(&vi[at.clone()]);
                    ws.extend_from_slice(&vw[at]);
                }
            }
            (ids, ws)
        }

        fn stores(m: &mut GpuModel<Body>) -> Result<Vec<StoreHost>, GateError> {
            let (gpu, _, body) = m.body_parts(NAME)?;
            Ok(body.stores_to_host(gpu.stream())?)
        }

        /// One store pair's distance: the worst key and value row (a position's every head) by
        /// relative L2 over the rows both hold, its row, and the conv rings'.
        fn store_rel(a: &StoreHost, b: &StoreHost, written: usize) -> (f64, usize, f64) {
            let rows = written.min(a.rows);
            let heads = a.k.len() / (a.rows * 128);
            let mut worst = (0.0f64, 0usize);
            for r in 0..rows {
                for (pa, pb) in [(&a.k, &b.k), (&a.v, &b.v)] {
                    let row = |p: &[u16]| -> Vec<f32> {
                        (0..heads)
                            .flat_map(|h| {
                                let at = (h * a.rows + r) * 128;
                                p[at..at + 128].iter().map(|&x| half_to_f32(x))
                            })
                            .collect()
                    };
                    let x = rel(&row(pa), &row(pb));
                    if x > worst.0 || x.is_nan() {
                        worst = (x, r);
                    }
                }
            }
            (worst.0, worst.1, rel(&a.conv, &b.conv))
        }

        /// Whether two stores hold the same bits: the key and value rows of the `written`
        /// positions (the rows past them are unread and hold what an earlier run left) and the
        /// conv rings.
        fn same_stores(a: &[StoreHost], b: &[StoreHost], written: usize) -> bool {
            a.iter().zip(b).all(|(x, y)| {
                let rows = written.min(x.rows);
                let heads = x.k.len() / (x.rows * 128);
                (0..heads).all(|h| {
                    let at = h * x.rows * 128..(h * x.rows + rows) * 128;
                    x.k[at.clone()] == y.k[at.clone()] && x.v[at.clone()] == y.v[at]
                }) && bits_equal(&x.conv, &y.conv)
            })
        }

        /// Clause 12 `pass_reserve`: the pass's buffers are the bytes the plan reserves.
        fn reserve(m: &GpuModel<Body>, planned: u64) -> Result<bool, GateError> {
            let body = m.body(NAME)?;
            let made = body.pass_made_bytes() as u64;
            Ok(clause(
                "pass_reserve",
                made == planned,
                &format!(
                    "the pass allocates {made} B at {} rows; the plan reserves {planned} B \
                     (place::pass_bytes)",
                    body.pass_rows()
                ),
            ))
        }

        /// What one arm of clause 10 leaves: the kept logits rows and the stores after each call.
        struct Arm {
            logits: Vec<Vec<f32>>,
            stores: Vec<Vec<StoreHost>>,
        }

        /// How an arm holds clause 11's taps.
        enum TapsHeld {
            /// Every entry the e2e's bands cover within them times this share.
            Shares(f64),
            /// The entries of the first `.0` visits within one rel-L2 band `.1`; the later visits'
            /// are printed.
            Visits(usize, f64),
        }

        /// What one arm of clauses 10 and 11 holds.
        struct Bands {
            /// Clause 10's first visits: visit `v`'s worst key/value row and conv ring within
            /// `visits[v]` by rel-L2; the later visits are printed.
            visits: &'static [f64],
            /// Clause 10's blocks 0 and 1: every visit's stores within the e2e's stage bands times
            /// this share; `None` prints them.
            blocks: Option<f64>,
            taps: TapsHeld,
            /// Whether the arm also runs one row a call and is held to the 512-row passes' bits:
            /// the kernels of the arm are the same under each word, so one arm per kernel set.
            single_rows: bool,
        }

        /// `exact`'s bands, the 8-bit rows' pins: the first visit by [`FIRST_VISIT_BAND`], every
        /// visit of blocks 0 and 1 and every tap at most its e2e band.
        const EXACT_BANDS: Bands = Bands {
            visits: &[FIRST_VISIT_BAND],
            blocks: Some(1.0),
            taps: TapsHeld::Shares(1.0),
            single_rows: true,
        };

        /// `full`'s bands, the FP4 rows' ([`FULL_VISITS`], [`FULL_TAPS`]).
        const FULL_BANDS: Bands = Bands {
            visits: &FULL_VISITS,
            blocks: None,
            taps: TapsHeld::Visits(FP4_TAP_VISITS, FULL_TAPS),
            single_rows: true,
        };

        /// `gate-up`'s bands: the FP4 gate·up rows beside the 8-bit down rows
        /// ([`GATE_UP_VISITS`], [`GATE_UP_TAPS`]). Its kernels are `full`'s gate·up and `exact`'s
        /// down, each held to the 512-row passes' bits under its own arm.
        const GATE_UP_BANDS: Bands = Bands {
            visits: &GATE_UP_VISITS,
            blocks: None,
            taps: TapsHeld::Visits(FP4_TAP_VISITS, GATE_UP_TAPS),
            single_rows: false,
        };

        /// A clause's name for the arm `act` runs: `exact`'s keep the names its bands had.
        fn arm_name(name: &str, act: Ink2PassAct) -> String {
            if act == Ink2PassAct::Exact {
                name.to_string()
            } else {
                format!("{name} [{act}]")
            }
        }

        /// The kept logits rows of a call of `p` rows: every [`SCORE_EVERY`]th and the last.
        fn scored_rows(p: usize) -> Vec<usize> {
            let mut scored: Vec<usize> = (0..p).step_by(SCORE_EVERY).collect();
            if scored.last() != Some(&(p - 1)) {
                scored.push(p - 1);
            }
            scored
        }

        /// The steps arm of clause 10: the step chain over two calls of set `e` under the
        /// vendor's picks, one step an id. A step reads no prompt-pass rows, so one run serves
        /// every `BLOOMERY_INK2_PASS_ACT` arm.
        fn steps_arm(m: &mut GpuModel<Body>, s: &SetE) -> Result<Arm, GateError> {
            let p = s.prompt.len();
            let scored = scored_rows(p);
            m.set_mode(StepMode::Eager);
            m.reset()?;
            let mut arm = Arm {
                logits: Vec::new(),
                stores: Vec::new(),
            };
            for call in 0..2 {
                for (t, &id) in s.prompt.iter().enumerate() {
                    let (ids, ws) = picks_at(s, call * p + t, 1);
                    {
                        let (gpu, _, body) = m.body_parts(NAME)?;
                        body.force_picks(gpu, (&ids, &ws))?;
                    }
                    m.step(&[id])?;
                    if scored.contains(&t) {
                        arm.logits.push(m.logits()?);
                    }
                }
                arm.stores.push(stores(m)?);
            }
            m.body_parts(NAME)?.2.unforce_picks();
            Ok(arm)
        }

        /// Clause 10 `pass_is_steps` (module doc) under the prompt pass's rows `act` and the arm's
        /// `bands`: the pass, and where the arm holds it the pass one row a call, two calls of set
        /// `e` with the vendor's picks forced, against the steps arm ([`steps_arm`]).
        #[allow(clippy::too_many_lines, reason = "two arms and their comparisons")]
        fn pass_is_steps(
            m: &mut GpuModel<Body>,
            s: &SetE,
            (block, vocab): (usize, usize),
            (act, bands, steps): (Ink2PassAct, &Bands, &Arm),
        ) -> Result<Vec<bool>, GateError> {
            let p = s.prompt.len();
            let scored = scored_rows(p);
            m.set_pass_act(act)?;
            // The pass: each call one forced pass call.
            m.reset()?;
            let mut pass = Arm {
                logits: Vec::new(),
                stores: Vec::new(),
            };
            for call in 0..2 {
                let (ids, ws) = picks_at(s, call * p, p);
                {
                    let (gpu, _, body) = m.body_parts(NAME)?;
                    body.force_pass_picks(gpu, (&ids, &ws), p)?;
                }
                let (_, kept) = m.prompt_pass_scored(&s.prompt, &scored)?;
                pass.logits.extend(kept);
                pass.stores.push(stores(m)?);
            }
            // The pass one row a call, at the same positions.
            let rows = if bands.single_rows {
                m.reset()?;
                let mut rows = Arm {
                    logits: Vec::new(),
                    stores: Vec::new(),
                };
                for call in 0..2 {
                    for (t, &id) in s.prompt.iter().enumerate() {
                        let (ids, ws) = picks_at(s, call * p + t, 1);
                        {
                            let (gpu, _, body) = m.body_parts(NAME)?;
                            body.force_pass_picks(gpu, (&ids, &ws), 1)?;
                        }
                        let keep = scored.contains(&t);
                        let (_, kept) =
                            m.prompt_pass_scored(&[id], if keep { &[0] } else { &[] })?;
                        rows.logits.extend(kept);
                    }
                    rows.stores.push(stores(m)?);
                }
                Some(rows)
            } else {
                None
            };
            m.body_parts(NAME)?.2.unforce_pass_picks();
            let blocks = blocks_of(&m.body(NAME)?.visit_table(), block);
            let mut ok = Vec::new();
            // The pass against the steps: the first visits held, every visit and kept row printed,
            // the blocks of the e2e's stage bands held where the arm holds them.
            let mut first_worst = vec![0.0f64; bands.visits.len()];
            let mut block_worst = (0.0f64, 0usize, 0usize);
            for call in 0..2 {
                let written = (call + 1) * p;
                println!(
                    "  pass_is_steps [{act}] call {call} (positions {}..{written}):",
                    call * p
                );
                for (v, (a, b)) in pass.stores[call]
                    .iter()
                    .zip(&steps.stores[call])
                    .enumerate()
                {
                    let (kv, row, conv) = store_rel(a, b, written);
                    println!(
                        "    visit {v} (block {}): kv {kv:.2e} at row {row}, conv {conv:.2e}",
                        blocks[v]
                    );
                    let worst = if kv.is_nan() || conv.is_nan() {
                        f64::NAN
                    } else {
                        kv.max(conv)
                    };
                    if let Some(w) = first_worst.get_mut(v)
                        && (worst > *w || worst.is_nan())
                    {
                        *w = worst;
                    }
                    if bands.blocks.is_some()
                        && let Some(&band) = FORCED_STAGE_BANDS.get(blocks[v])
                    {
                        let share = worst / band;
                        if share > block_worst.0 || share.is_nan() {
                            block_worst = (share, v, call);
                        }
                    }
                }
            }
            // The unpadded vocabulary: the padded columns are the head's constant in every arm.
            let logit_rels: Vec<f64> = pass
                .logits
                .iter()
                .zip(&steps.logits)
                .map(|(a, b)| rel(&a[..vocab], &b[..vocab]))
                .collect();
            println!(
                "  pass_is_steps [{act}] logits rows {scored:?} x 2 calls, rel-L2 from the steps: {}",
                logit_rels
                    .iter()
                    .map(|x| format!("{x:.2e}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            let first_name = if bands.visits.len() == 1 {
                "pass_is_steps first visit"
            } else {
                "pass_is_steps first visits"
            };
            ok.push(clause(
                &arm_name(first_name, act),
                first_worst.iter().zip(bands.visits).all(|(w, b)| w <= b),
                &format!(
                    "the first visits' worst key/value row and conv ring, visit by visit {} \
                     (bands {}; the order: q8-32 wide GEMMs against the f32 gemv, the prefill \
                     flash's key tiles, the route GEMM's 32-value grid, the routed rows' {act} \
                     form)",
                    sci_list(&first_worst),
                    sci_list(bands.visits)
                ),
            ));
            match bands.blocks {
                Some(share) => ok.push(clause(
                    &arm_name("pass_is_steps blocks", act),
                    block_worst.0 <= share,
                    &format!(
                        "every visit's stores of blocks 0 and 1 within {FORCED_STAGE_BANDS:?} x \
                         {share}: worst share {:.2} at visit {} after call {} (later blocks \
                         printed)",
                        block_worst.0, block_worst.1, block_worst.2
                    ),
                )),
                None => println!(
                    "  pass_is_steps [{act}] the stores past the first visits are printed, held \
                     by no band: the pass's and the steps' decorrelate there"
                ),
            }
            // The pass against itself one row a call: the same kernels, so the same bits.
            if let Some(rows) = &rows {
                let logits_same = pass.logits.len() == rows.logits.len()
                    && pass
                        .logits
                        .iter()
                        .zip(&rows.logits)
                        .all(|(a, b)| bits_equal(a, b));
                let stores_same: Vec<bool> = (0..2)
                    .map(|c| same_stores(&pass.stores[c], &rows.stores[c], (c + 1) * p))
                    .collect();
                let worst_rows = (0..2)
                    .flat_map(|c| {
                        pass.stores[c]
                            .iter()
                            .zip(&rows.stores[c])
                            .enumerate()
                            .map(move |(v, (a, b))| (store_rel(a, b, (c + 1) * p), v, c))
                    })
                    .fold(((0.0f64, 0usize, 0.0f64), 0usize, 0usize), |w, x| {
                        if x.0.0.max(x.0.2) > w.0.0.max(w.0.2) {
                            x
                        } else {
                            w
                        }
                    });
                let worst_logit = pass
                    .logits
                    .iter()
                    .zip(&rows.logits)
                    .map(|(a, b)| rel(a, b))
                    .fold(0.0f64, f64::max);
                ok.push(clause(
                    &arm_name("pass_is_single_rows", act),
                    logits_same && stores_same.iter().all(|&x| x),
                    &format!(
                        "passes of 512 rows against passes of one row a call: logits rows same \
                         bits {logits_same} (worst rel {worst_logit:.2e}), stores same bits \
                         {stores_same:?} (worst kv {:.2e} at row {} / conv {:.2e}, visit {}, \
                         call {})",
                        worst_rows.0.0, worst_rows.0.1, worst_rows.0.2, worst_rows.1, worst_rows.2
                    ),
                ));
            }
            Ok(ok)
        }

        /// `values` as `1.23e-4 5.00e-1 ...`.
        fn sci_list(values: &[f64]) -> String {
            values
                .iter()
                .map(|x| format!("{x:.3e}"))
                .collect::<Vec<_>>()
                .join(" ")
        }

        /// Clause 11 `pass_is_the_oracle` (module doc): the forced pass's taps against the
        /// vendor's nodes in the e2e's bands, and the free pass's greedy id.
        fn pass_is_the_oracle(
            m: &mut GpuModel<Body>,
            s: &SetE,
            block: usize,
            (act, bands): (Ink2PassAct, &Bands),
        ) -> Result<Vec<bool>, GateError> {
            let p = s.prompt.len();
            m.set_pass_act(act)?;
            m.reset()?;
            let (ids, ws) = picks_at(s, 0, p);
            {
                let (gpu, _, body) = m.body_parts(NAME)?;
                body.arm_taps(gpu)?;
                body.force_pass_picks(gpu, (&ids, &ws), p)?;
            }
            m.prompt_pass(&s.prompt)?;
            let (taps, widths, blocks) = {
                let (gpu, _, body) = m.body_parts(NAME)?;
                let out = (
                    body.taps(gpu.stream())?,
                    body.tap_widths(),
                    blocks_of(&body.visit_table(), block),
                );
                body.unforce_pass_picks();
                body.disarm_taps();
                out
            };
            let row: usize = widths.iter().sum();
            let (mut held, mut worst) = (0usize, (0.0f64, 0.0f64, 0usize, ""));
            let mut by_visit = vec![0.0f64; s.stages.len()];
            for (v, theirs) in s.stages.iter().enumerate() {
                let mut at = v * row;
                for (k, (w, t)) in widths.iter().zip(theirs).enumerate() {
                    let ours = &taps[at..at + w];
                    at += w;
                    let Some(t) = t else { continue };
                    let x = rel(ours, t);
                    if x > by_visit[v] || x.is_nan() {
                        by_visit[v] = x;
                    }
                    let e2e: &[f64] = if k == L_OUT {
                        &FORCED_BANDS
                    } else {
                        &FORCED_STAGE_BANDS
                    };
                    let limit = match bands.taps {
                        TapsHeld::Shares(share) => e2e.get(blocks[v]).map(|b| b * share),
                        TapsHeld::Visits(n, band) => (v < n).then_some(band),
                    };
                    if let Some(limit) = limit {
                        held += 1;
                        if x / limit > worst.0 || x.is_nan() {
                            worst = (x / limit, x, v, TAP_STAGES[k]);
                        }
                    }
                }
            }
            println!(
                "  pass_is_the_oracle [{act}] taps at the last row, the worst rel-L2 of each \
                 visit's stages: {}",
                sci_list(&by_visit)
            );
            let how = match bands.taps {
                TapsHeld::Shares(share) => {
                    format!("gate_inkling2_e2e's bands by block x {share}")
                }
                TapsHeld::Visits(n, band) => format!(
                    "the first {n} visits within {band:.2e} by rel-L2, the later visits printed; \
                     worst rel-L2 {:.3e}",
                    worst.1
                ),
            };
            let mut ok = vec![clause(
                &arm_name("pass_is_the_oracle taps", act),
                worst.0 <= 1.0,
                &format!(
                    "the forced pass's taps at the last row against the vendor's nodes: held={held} \
                     worst_share={:.2} at {}-{} ({how})",
                    worst.0, worst.3, worst.2
                ),
            )];
            // The free pass's first greedy id on every fixture set against the vendor's.
            let (mut margins, mut off, mut rows) = (Vec::new(), 0usize, Vec::new());
            for (name, prompt, (want, margin)) in open_greedy()? {
                m.reset()?;
                let id = m.prompt_pass(&prompt)?;
                margins.push(margin);
                if id != want && margin >= MARGIN_FLOOR {
                    off += 1;
                }
                rows.push(format!(
                    "{}: {id}/{want} at {margin:.2}",
                    name.trim_start_matches("fx_ref_inkling2_")
                ));
            }
            let (expected, pin) = greedy_pin(&margins, SIGMA_FIXTURE);
            ok.push(clause(
                &arm_name("pass_is_the_oracle greedy", act),
                off <= pin,
                &format!(
                    "the free pass's first greedy id against the vendor's (ours/theirs at the \
                     vendor's margin): {}; disagreements at or past MARGIN_FLOOR {MARGIN_FLOOR}: \
                     {off}, expected {expected:.2}, pin {pin} (gate_inkling2_e2e's rule at its \
                     fixture σ {SIGMA_FIXTURE})",
                    rows.join(", ")
                ),
            ));
            Ok(ok)
        }

        /// Clause 13 `pass_act_words`: one forced call of set `e` under each word of
        /// `BLOOMERY_INK2_PASS_ACT` leaves its own stores — `full`, `gate-up` and `exact` pairwise
        /// different (each word reaches the role it names) — and `exact` again after the others
        /// leaves the first `exact`'s bits (the setter turns the FP4 rows off and on without a
        /// trace).
        fn pass_act_words(m: &mut GpuModel<Body>, s: &SetE) -> Result<bool, GateError> {
            let p = s.prompt.len();
            let (ids, ws) = picks_at(s, 0, p);
            let mut call = |act: Ink2PassAct| -> Result<Vec<StoreHost>, GateError> {
                m.set_pass_act(act)?;
                m.reset()?;
                {
                    let (gpu, _, body) = m.body_parts(NAME)?;
                    body.force_pass_picks(gpu, (&ids, &ws), p)?;
                }
                m.prompt_pass(&s.prompt)?;
                m.body_parts(NAME)?.2.unforce_pass_picks();
                stores(m)
            };
            let exact = call(Ink2PassAct::Exact)?;
            let full = call(Ink2PassAct::Full)?;
            let gate_up = call(Ink2PassAct::GateUp)?;
            let again = call(Ink2PassAct::Exact)?;
            let same = |a: &[StoreHost], b: &[StoreHost]| same_stores(a, b, p);
            let (reversible, full_moves, gate_up_moves, words_differ) = (
                same(&exact, &again),
                !same(&exact, &full),
                !same(&exact, &gate_up),
                !same(&full, &gate_up),
            );
            Ok(clause(
                "pass_act_words",
                reversible && full_moves && gate_up_moves && words_differ,
                &format!(
                    "one forced call of {p} rows: exact again = exact bit for bit {reversible}; \
                     full differs from exact {full_moves}; gate-up differs from exact \
                     {gate_up_moves}; gate-up differs from full {words_differ}"
                ),
            ))
        }

        /// The development timing on the real tier: the pass's wall at each of [`DEV_P`] rows
        /// from a reset, twice, after a warm pass; then the graph step's wall (refresh, replay,
        /// the id's read) at each of [`DEV_DEPTH`] over [`DEV_STEPS`] greedy steps, twice;
        /// development numbers, no lease.
        fn dev_timing(m: &mut GpuModel<Body>) -> Result<(), GateError> {
            let family = &inkling2::LCPP;
            let man = RefManifest::open(&family.path(inkling2::E), family)?;
            let base: Vec<u32> = prompt_tables::tokens(&man)?.to_vec();
            let ids: Vec<u32> = base.iter().copied().cycle().take(DEV_P[1]).collect();
            m.reset()?;
            m.prompt_pass(&ids[..DEV_P[0]])?;
            for &p in &DEV_P {
                for run in 0..2 {
                    m.reset()?;
                    let t = std::time::Instant::now();
                    m.prompt_pass(&ids[..p])?;
                    let s = t.elapsed().as_secs_f64();
                    println!(
                        "  dev pass P={p} run {run}: {:.1} ms, {:.0} tok/s (development number: no lease)",
                        s * 1e3,
                        p as f64 / s
                    );
                }
            }
            m.set_mode(StepMode::Graph);
            for &depth in &DEV_DEPTH {
                for run in 0..2 {
                    m.reset()?;
                    let mut id = m.prompt_pass(&ids[..depth])?;
                    for _ in 0..DEV_WARM {
                        id = m.step(&[id])?;
                    }
                    let t = std::time::Instant::now();
                    for _ in 0..DEV_STEPS {
                        id = m.step(&[id])?;
                    }
                    let s = t.elapsed().as_secs_f64();
                    println!(
                        "  dev step depth={} run {run}: {:.3} ms a step, {:.1} tok/s over {DEV_STEPS} \
                         graph steps (development number: no lease)",
                        depth + DEV_WARM,
                        s * 1e3 / DEV_STEPS as f64,
                        DEV_STEPS as f64 / s
                    );
                }
            }
            m.set_mode(StepMode::Eager);
            Ok(())
        }

        /// The window widths clauses 14 and 15 run: one past the captured verify's rows, a
        /// multiple of the head's group of eight (24), one under the widest and the widest. At 9
        /// and 31 the last head group is the head's eight rows ending at the window's last row, so
        /// it overlaps the group before it.
        const WIDE_WIDTHS: [usize; 4] = [9, 24, 31, 32];

        /// The ids a wide clause walks: set `e`'s prompt, cycled, `n` of them.
        fn cycled(s: &SetE, n: usize) -> Vec<u32> {
            s.prompt.iter().copied().cycle().take(n).collect()
        }

        /// The first positions of a wide window: the sequence's start, and five positions under
        /// the turn of the windowed visits' key rings (`stores::ring_rows`), so the window crosses
        /// it and its rows land on both ends of the ring.
        fn wide_starts(hp: &Hparams) -> Result<[usize; 2], GateError> {
            let ring = usize::try_from(runtime::stores::ring_rows(hp.swa as u64, CTX as u64))?;
            let start = ring
                .checked_sub(5)
                .filter(|&s| s > 0)
                .ok_or_else(|| format!("{NAME}: a key ring of {ring} rows"))?;
            Ok([0, start])
        }

        /// The first index of the largest value, as the head's argmax breaks ties; a NaN is
        /// refused by name.
        fn host_argmax(row: &[f32]) -> Result<u32, GateError> {
            if row.is_empty() || row.iter().any(|x| x.is_nan()) {
                return Err(
                    format!("{NAME}: a logits row of {} values with a NaN", row.len()).into(),
                );
            }
            let best = row
                .iter()
                .enumerate()
                .fold(0usize, |b, (i, &x)| if x > row[b] { i } else { b });
            Ok(u32::try_from(best)?)
        }

        /// A wide clause's arm opening: the stores reset and the first `start` ids walked as a
        /// pass.
        fn wide_arm(m: &mut GpuModel<Body>, ids: &[u32], start: usize) -> Result<(), GateError> {
            m.reset()?;
            if start > 0 {
                m.prompt_pass(&ids[..start])?;
            }
            Ok(())
        }

        /// Whether `r` is an error whose text holds every one of `phrases`; the text.
        fn names<T>(r: Result<T, GpuError>, phrases: &[&str]) -> (bool, String) {
            match r {
                Ok(_) => (false, "no error".to_string()),
                Err(e) => {
                    let text = e.to_string();
                    (phrases.iter().all(|p| text.contains(p)), text)
                }
            }
        }

        /// Clause 14 `wide_verify_is_pass` (module doc): on `m`, a load whose rings were built for
        /// the widest window, each pass word, each of `starts` and each of [`WIDE_WIDTHS`].
        fn wide_verify_is_pass(
            m: &mut GpuModel<Body>,
            s: &SetE,
            starts: [usize; 2],
        ) -> Result<bool, GateError> {
            m.set_mode(StepMode::Eager);
            let ids = cycled(s, starts[1] + WIDE_VERIFY_ROWS);
            let (mut cases, mut rows, mut miss) = (0usize, 0usize, None::<String>);
            let (mut stores_equal, mut premise) = (true, true);
            let mut refused_after = true;
            for act in [Ink2PassAct::Exact, Ink2PassAct::Full, Ink2PassAct::GateUp] {
                m.set_pass_act(act)?;
                for &start in &starts {
                    for &w in &WIDE_WIDTHS {
                        let window = &ids[start..start + w];
                        let all: Vec<usize> = (0..w).collect();
                        wide_arm(m, &ids, start)?;
                        let (_, kept) = m.prompt_pass_scored(window, &all)?;
                        let want = kept
                            .iter()
                            .map(|r| host_argmax(r))
                            .collect::<Result<Vec<_>, _>>()?;
                        let pass_stores = stores(m)?;
                        wide_arm(m, &ids, start)?;
                        let got = match m.step_wide(window) {
                            Ok(g) => g,
                            Err(e) => {
                                miss.get_or_insert(format!(
                                    "{act} start {start} width {w}: the wide verify refused: {e}"
                                ));
                                continue;
                            }
                        };
                        cases += 1;
                        rows += w;
                        if got.len() != w {
                            miss.get_or_insert(format!(
                                "{act} start {start} width {w}: {} ids for {w} rows",
                                got.len()
                            ));
                        } else if let Some(r) = got.iter().zip(&want).position(|(a, b)| a != b) {
                            miss.get_or_insert(format!(
                                "{act} start {start} width {w}: row {r} is id {} where the pass \
                                 keeps {}",
                                got[r], want[r]
                            ));
                        }
                        stores_equal &= same_stores(&pass_stores, &stores(m)?, start + w);
                        // The premise that makes the comparison read rows: the ids vary along
                        // the window, and a second head group's ids are not the first's.
                        let mut distinct = want.clone();
                        distinct.sort_unstable();
                        distinct.dedup();
                        premise &= distinct.len() >= 3 && (w < 16 || want[..8] != want[8..16]);
                        refused_after &=
                            names(m.logits(), &["wide verify"]).0 && m.pos() as usize == start + w;
                    }
                }
            }
            let pass = miss.is_none() && stores_equal && premise && refused_after && cases > 0;
            Ok(clause(
                "wide_verify_is_pass",
                pass,
                &format!(
                    "{cases} windows of {WIDE_WIDTHS:?} rows from {starts:?} under each pass word \
                     ({rows} rows): every row's argmax = the host argmax of the row \
                     `prompt_pass_scored` keeps, first miss {miss:?}; the written stores bit for \
                     bit the pass's {stores_equal}; premise (at least three distinct ids along \
                     a window, the second head group's rows 8..16 not the first's) {premise}; \
                     the logits readback refused by name after it and the model standing at \
                     `start + width` {refused_after}"
                ),
            ))
        }

        /// Clause 15 `wide_verify_rolls_back` (module doc): on `m`, a load whose rings were built
        /// for a window of `w` rows, the kept rows of [`wide_kept`] at each of `starts`.
        fn wide_verify_rolls_back(
            m: &mut GpuModel<Body>,
            s: &SetE,
            w: usize,
            starts: [usize; 2],
        ) -> Result<bool, GateError> {
            m.set_mode(StepMode::Eager);
            m.set_pass_act(Ink2PassAct::Exact)?;
            let reach = m.body(NAME)?.rollback_reach() as usize;
            let ids = cycled(s, starts[1] + w + 2);
            let (mut cases, mut miss) = (0usize, None::<String>);
            let (mut named, mut stands, mut over) = (true, true, true);
            for &start in &starts {
                for kept in wide_kept(w) {
                    let to = start + kept;
                    // The rolled arm: the window, the rows past `kept` taken back, two steps.
                    wide_arm(m, &ids, start)?;
                    m.step_wide(&ids[start..start + w])?;
                    if let Err(e) = m.rollback(u32::try_from(to)?) {
                        miss.get_or_insert(format!(
                            "start {start} kept {kept}: a rollback to {to} refused: {e}"
                        ));
                        continue;
                    }
                    stands &= m.pos() as usize == to;
                    let mut rolled = Vec::new();
                    for &id in &ids[to..to + 2] {
                        let token = m.step(&[id])?;
                        rolled.push((token, m.logits()?));
                    }
                    // The fresh arm: only the kept rows walked, as a pass, then the same steps.
                    wide_arm(m, &ids, start)?;
                    if kept > 0 {
                        m.prompt_pass(&ids[start..to])?;
                    }
                    for (i, &id) in ids[to..to + 2].iter().enumerate() {
                        let token = m.step(&[id])?;
                        let same = token == rolled[i].0 && bits_equal(&m.logits()?, &rolled[i].1);
                        if !same {
                            miss.get_or_insert(format!(
                                "start {start} kept {kept}: step {i} after the rollback differs \
                                 from the fresh run"
                            ));
                        }
                    }
                    cases += 1;
                }
                // Past the reach: refused by name and the model where it stood.
                if start > 0 {
                    wide_arm(m, &ids, start)?;
                    m.step_wide(&ids[start..start + w])?;
                    let end = start + w;
                    let below = u32::try_from(end - reach - 1)?;
                    let (ok, _) = names(
                        m.rollback(below),
                        &["inkling2::Body::rollback", "conv ring"],
                    );
                    named &= ok;
                    stands &= m.pos() as usize == end;
                }
            }
            // A window one row past the rings' is refused by name, before any launch.
            wide_arm(m, &ids, 0)?;
            let (past_ok, past_text) = names(
                m.step_wide(&cycled(s, w + 1)),
                &[
                    "wide verify",
                    if w < WIDE_VERIFY_ROWS {
                        "conv rings"
                    } else {
                        "at most"
                    },
                ],
            );
            over &= past_ok && m.pos() == 0;
            let pass = cases == 2 * 5 && miss.is_none() && named && stands && over && reach == w;
            Ok(clause(
                "wide_verify_rolls_back",
                pass,
                &format!(
                    "window {w} (reach {reach}): {cases} cases of kept rows {:?} at {starts:?}, \
                     the two steps after `rollback` = the same steps after a pass of the kept \
                     rows (token and logits bits), first miss {miss:?}; one below the reach \
                     refused by name {named}; the model stands where each rollback put it \
                     {stands}; {} rows refused ({past_text}) {over}",
                    wide_kept(w),
                    w + 1
                ),
            ))
        }

        /// One link of clause 17's chain: a window of `rows` rows walked as a wide verify of which
        /// the first `kept` stay (`rows` 1 is a plain step).
        #[derive(Clone, Copy)]
        struct Link {
            rows: usize,
            kept: usize,
        }

        /// Clause 17's chain: windows of 32, 32, 32, 32, 9 and 32 rows kept to 10 rows, 1 row (the
        /// anchor alone), the whole window, 23 rows, 3 rows and 17 rows, and plain steps after the
        /// second and the fourth window and again after the fifth: six windows, five taken back
        /// by 22, 31, 9, 6 and 15 positions, one kept whole.
        const CHAIN: [Link; 9] = [
            Link { rows: 32, kept: 10 },
            Link { rows: 32, kept: 1 },
            Link { rows: 1, kept: 1 },
            Link { rows: 32, kept: 32 },
            Link { rows: 32, kept: 23 },
            Link { rows: 1, kept: 1 },
            Link { rows: 9, kept: 3 },
            Link { rows: 1, kept: 1 },
            Link { rows: 32, kept: 17 },
        ];

        /// The positions the chain keeps, from its start.
        const CHAIN_KEPT: usize = 10 + 1 + 1 + 32 + 23 + 1 + 3 + 1 + 17;

        const _: () = {
            let mut kept = 0;
            let mut i = 0;
            while i < CHAIN.len() {
                assert!(CHAIN[i].kept >= 1 && CHAIN[i].kept <= CHAIN[i].rows);
                assert!(CHAIN[i].rows == 1 || CHAIN[i].rows > 8);
                assert!(CHAIN[i].rows <= WIDE_VERIFY_ROWS);
                kept += CHAIN[i].kept;
                i += 1;
            }
            assert!(kept == CHAIN_KEPT);
        };

        /// An id of set `e`'s prompt other than `id`, picked from `at`: what a draft that missed
        /// feeds a rejected row.
        fn other_than(s: &SetE, id: u32, at: usize) -> u32 {
            let pool = &s.prompt;
            (0..pool.len())
                .map(|k| pool[(at * 7 + k) % pool.len()])
                .find(|&other| other != id)
                .expect("a prompt of more than one distinct id")
        }

        /// What one arm of clause 17 leaves: the stores at the chain's end, and the token and logits
        /// of the two steps after it.
        struct ChainEnd {
            stores: Vec<StoreHost>,
            steps: Vec<(u32, Vec<f32>)>,
            pos: usize,
            stands: bool,
        }

        /// One arm of clause 17 from `start`: with `rolled`, each window walked as a wide verify (its
        /// rejected rows fed other ids than the sequence's own) and taken back to its kept rows;
        /// without, only its kept rows walked as a prompt pass. The plain steps are the same calls
        /// in both. A rollback the body refuses is returned as the error's text.
        fn chain_arm(
            m: &mut GpuModel<Body>,
            (s, ids): (&SetE, &[u32]),
            start: usize,
            rolled: bool,
        ) -> Result<Result<ChainEnd, String>, GateError> {
            wide_arm(m, ids, start)?;
            let (mut pos, mut stands) = (start, true);
            for link in CHAIN {
                if link.rows == 1 {
                    m.step(&[ids[pos]])?;
                } else if rolled {
                    let mut window = ids[pos..pos + link.rows].to_vec();
                    for (j, id) in window.iter_mut().enumerate().skip(link.kept) {
                        *id = other_than(s, *id, pos + j);
                    }
                    m.step_wide(&window)?;
                    if let Err(e) = m.rollback(u32::try_from(pos + link.kept)?) {
                        return Ok(Err(format!(
                            "a rollback to {} from {} refused: {e}",
                            pos + link.kept,
                            pos + link.rows
                        )));
                    }
                } else {
                    m.prompt_pass(&ids[pos..pos + link.kept])?;
                }
                pos += link.kept;
                stands &= m.pos() as usize == pos;
            }
            let held = stores(m)?;
            let mut steps = Vec::with_capacity(2);
            for &id in &ids[pos..pos + 2] {
                let token = m.step(&[id])?;
                steps.push((token, m.logits()?));
            }
            Ok(Ok(ChainEnd {
                stores: held,
                steps,
                pos,
                stands,
            }))
        }

        /// The first difference between two arms' stores at the written end `pos`, as a text: the key
        /// and value rows of every position a later window attends (every position below `pos` on
        /// a full plane, the last `swa` on a ring: an older ring row holds what an earlier window
        /// left, and nothing reads it) and the conv ring's slots of the last three positions, which
        /// the next row's conv reads (`conv_rows` slots a visit; the rest of the ring holds what a
        /// taken-back window left).
        fn state_differs(
            (a, b): (&[StoreHost], &[StoreHost]),
            pos: usize,
            (swa, conv_rows): (usize, usize),
        ) -> Option<String> {
            for (v, (x, y)) in a.iter().zip(b).enumerate() {
                let heads = x.k.len() / (x.rows * 128);
                let from = if x.ring { pos.saturating_sub(swa) } else { 0 };
                for p in from..pos {
                    let slot = if x.ring { p % x.rows } else { p };
                    for h in 0..heads {
                        let at = (h * x.rows + slot) * 128..(h * x.rows + slot + 1) * 128;
                        if x.k[at.clone()] != y.k[at.clone()] {
                            return Some(format!("visit {v} key position {p} head {h}"));
                        }
                        if x.v[at.clone()] != y.v[at] {
                            return Some(format!("visit {v} value position {p} head {h}"));
                        }
                    }
                }
                let ch = x.conv.len() / conv_rows;
                for p in pos - 3..pos {
                    let at = (p % conv_rows) * ch..(p % conv_rows + 1) * ch;
                    if !bits_equal(&x.conv[at.clone()], &y.conv[at]) {
                        return Some(format!("visit {v} conv slot of position {p}"));
                    }
                }
            }
            None
        }

        /// Clause 17 `wide_windows_leave_the_pass_state` (module doc): on `m`, a load whose rings
        /// were built for the widest window, [`CHAIN`] from each of `starts` under each pass word,
        /// the rolled arm against the arm that walks only the kept rows as a pass.
        fn wide_windows_leave_the_pass_state(
            m: &mut GpuModel<Body>,
            s: &SetE,
            starts: [usize; 2],
            swa: usize,
        ) -> Result<bool, GateError> {
            m.set_mode(StepMode::Eager);
            let conv_rows = m.body(NAME)?.rollback_reach() as usize + 3;
            let ids = cycled(s, starts[1] + CHAIN_KEPT + WIDE_VERIFY_ROWS + 2);
            let (mut cases, mut miss) = (0usize, None::<String>);
            let mut stands = true;
            for act in [Ink2PassAct::Exact, Ink2PassAct::Full, Ink2PassAct::GateUp] {
                m.set_pass_act(act)?;
                for &start in &starts {
                    let rolled = match chain_arm(m, (s, &ids), start, true)? {
                        Ok(r) => r,
                        Err(why) => {
                            miss.get_or_insert(format!("{act} start {start}: {why}"));
                            continue;
                        }
                    };
                    let fresh = match chain_arm(m, (s, &ids), start, false)? {
                        Ok(r) => r,
                        Err(why) => {
                            miss.get_or_insert(format!("{act} start {start}: the replay: {why}"));
                            continue;
                        }
                    };
                    cases += 1;
                    stands &= rolled.stands && fresh.stands && rolled.pos == fresh.pos;
                    if let Some(at) = state_differs(
                        (&rolled.stores, &fresh.stores),
                        rolled.pos,
                        (swa, conv_rows),
                    ) {
                        miss.get_or_insert(format!(
                            "{act} start {start}: the chain's stores differ from the replay's at {at}"
                        ));
                    }
                    for (i, (r, f)) in rolled.steps.iter().zip(&fresh.steps).enumerate() {
                        if r.0 != f.0 || !bits_equal(&r.1, &f.1) {
                            miss.get_or_insert(format!(
                                "{act} start {start}: step {i} after the chain differs from the \
                                 replay's"
                            ));
                        }
                    }
                }
            }
            let pass = cases == 2 * 3 && miss.is_none() && stands;
            Ok(clause(
                "wide_windows_leave_the_pass_state",
                pass,
                &format!(
                    "{cases} chains of {} links ({CHAIN_KEPT} positions kept) from {starts:?} \
                     under each pass word: the key and value rows a later window attends, the \
                     conv slots of the last three positions and the two steps after the chain \
                     (token and logits bits) equal a replay of the kept rows as a pass, first miss \
                     {miss:?}; the model stood where each link put it {stands}",
                    CHAIN.len()
                ),
            ))
        }

        /// The kept rows of a rollback clause's window of `w` rows: none (the whole window taken
        /// back, which the reach just holds), the anchor alone, a few, and all but 8 and 1 of
        /// `w`. A ring one row short of the window turns only the first, at a start past the
        /// sequence's.
        fn wide_kept(w: usize) -> [usize; 5] {
            [0, 1, 6, w - 9, w - 1]
        }

        /// Clause 16 `wide_verify_refused` (module doc): on `m`, the load whose rings are the
        /// captured verify's (the lever off).
        fn wide_verify_refused(m: &mut GpuModel<Body>, s: &SetE) -> Result<bool, GateError> {
            m.set_mode(StepMode::Eager);
            let ids = cycled(s, WIDE_VERIFY_ROWS + 2);
            // The next step's logits where no call was refused.
            wide_arm(m, &ids, 5)?;
            m.step(&[ids[5]])?;
            let clean = m.logits()?;
            let (mut all, mut notes) = (true, Vec::new());
            for (rows, phrases) in [
                (
                    9,
                    vec![
                        "wide verify of 9 rows",
                        "BLOOMERY_RECALL_WIDE",
                        "conv rings",
                    ],
                ),
                (WIDE_VERIFY_ROWS, vec!["BLOOMERY_RECALL_WIDE", "conv rings"]),
                (8, vec!["wide verify of 8 rows", "at most"]),
                (
                    WIDE_VERIFY_ROWS + 1,
                    vec!["wide verify of 33 rows", "at most"],
                ),
            ] {
                wide_arm(m, &ids, 5)?;
                let (named, text) = names(m.step_wide(&ids[..rows]), &phrases);
                let stands = m.pos() == 5;
                m.step(&[ids[5]])?;
                let clean_after = bits_equal(&m.logits()?, &clean);
                notes.push(format!(
                    "{rows} rows: named {named}, stands {stands}, the next step = a run with no \
                     call {clean_after} ({text})"
                ));
                all &= named && stands && clean_after;
            }
            Ok(clause(
                "wide_verify_refused",
                all,
                &format!(
                    "the lever off, rings of the captured verify's rows: {}",
                    notes.join("; ")
                ),
            ))
        }

        pub(super) fn clauses() -> Result<Vec<bool>, GateError> {
            let tier = Tier::from_env()?;
            let split = open_split(Arch::Inkling2, RECIPE)?;
            let hp =
                Hparams::read(&split).map_err(|e| format!("{NAME}: the file's header: {e}"))?;
            let ctx = match tier {
                Tier::Fixture => CTX,
                Tier::Real => CTX_REAL,
            };
            let planned = Inputs::describe(&split)
                .and_then(|i| i.pass_reserve(ctx as u64, bloomery_gpu::NATIVE_FP4))
                .map_err(|e| format!("{NAME}: the plan's pass reserve: {e}"))?;
            let n = hp.n_embd;
            let (q, kv, r) = (
                hp.n_head[0] * 128,
                hp.n_head_kv[0] * 128,
                hp.n_head[0] * hp.d_rel,
            );
            let widths = [q, kv, kv, r, q, n, n, n, n, n];
            let visits = model::arch::models::visits(
                hp.n_layer,
                hp.loop_.map(|lp| model::arch::models::LoopSpec {
                    core_start: lp.core_start as u32,
                    core_end: lp.core_end as u32,
                    passes: lp.passes as u32,
                    gate_rank: Some(lp.gate_rank as u32),
                    damp: false,
                    later_window: None,
                }),
            )
            .len();
            let set = match tier {
                Tier::Fixture => Some(open_e(&widths, visits)?),
                Tier::Real => None,
            };
            let mut m = GpuModel::<Body>::open(Gpu::new()?, split, ctx)?;
            let mut ok = vec![reserve(&m, planned)?];
            match &set {
                Some(s) => {
                    let steps = steps_arm(&mut m, s)?;
                    for (act, bands) in [
                        (Ink2PassAct::Exact, &EXACT_BANDS),
                        (Ink2PassAct::Full, &FULL_BANDS),
                        (Ink2PassAct::GateUp, &GATE_UP_BANDS),
                    ] {
                        ok.extend(pass_is_steps(
                            &mut m,
                            s,
                            (hp.block, hp.n_vocab_unpadded),
                            (act, bands, &steps),
                        )?);
                        ok.extend(pass_is_the_oracle(&mut m, s, hp.block, (act, bands))?);
                    }
                    ok.push(pass_act_words(&mut m, s)?);
                    m.set_pass_act(Ink2PassAct::Full)?;
                    ok.push(wide_verify_refused(&mut m, s)?);
                    drop(m);
                    let starts = wide_starts(&hp)?;
                    for w in [24, WIDE_VERIFY_ROWS] {
                        let mut mw = GpuModel::<Body>::open_with(
                            Gpu::new()?,
                            open_split(Arch::Inkling2, RECIPE)?,
                            ctx,
                            Some(WideVerify::new(w)?),
                        )?;
                        if w == WIDE_VERIFY_ROWS {
                            ok.push(wide_verify_is_pass(&mut mw, s, starts)?);
                        }
                        ok.push(wide_verify_rolls_back(&mut mw, s, w, starts)?);
                        if w == WIDE_VERIFY_ROWS {
                            ok.push(wide_windows_leave_the_pass_state(
                                &mut mw, s, starts, hp.swa,
                            )?);
                        }
                    }
                }
                None => dev_timing(&mut m)?,
            }
            Ok(ok)
        }
    }

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        let ctx = gpu.context();
        let dev = Dev {
            rel: RelBiasKernels::load(ctx)?,
            pp: RelBiasPrefillKernels::load(ctx)?,
            control: LoopControlKernels::load(ctx)?,
            gpu,
        };
        println!(
            "gate_inkling2_pp: device {} — heads {N_HEAD}/{N_KV} x {HEAD}, window {WINDOW}, \
             extent {EXTENT}",
            dev.gpu.device_name()?
        );
        let mut rng = GateRng(SEED);
        let mut results = Vec::new();
        results.extend(attention_clauses(&dev, &mut rng)?);
        results.extend(control_clauses(&dev, &mut rng)?);
        results.extend(moe_clauses(&dev, &mut rng)?);
        drop(dev);
        results.extend(pass::clauses()?);
        let failed = results.iter().filter(|p| !**p).count();
        println!(
            "gate_inkling2_pp: {} — {} clauses, {failed} failed",
            verdict(failed == 0),
            results.len()
        );
        if failed == 0 {
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
