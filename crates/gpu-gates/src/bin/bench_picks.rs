//! `bench_picks` — every candidate of a kernel pick, forced on the same shape and timed against its partner.
//!
//! The pairs (docs/research/kernel-picks.md §3.4), each on the shapes the Qwen3.8 files carry:
//!
//! - `mxfp8_<shape>_m<m>`: the MXFP8 gemv at `m` columns. At `m` = 4..8 every way the load-time picker races there
//!   (`autotune::Mcol::racing`, through `enqueue_e4m3_gemv_way`): the engine's walk (the staged walk at 4, the wide stage
//!   past 4), the plain walk, and past 4 the split (four columns staged, then the rest). At `m` = 1..3 the row is the
//!   engine's walk alone (`kcal single`).
//! - `q8_0p_<shape>_t<t>`: the Q8_0-plane GEMM, `gemm_q8_0p` against `gemm_q8_0p_slab` (`enqueue_gemm32_entry`), on the
//!   dense prompt projections, the stacks around the slab entry's wave, and two routed 512-expert stacks.
//! - `f32_<rows>_m<m>`, `bf16_<rows>_m<m>`: the exact tile against `ceil(m / 8)` launches of the gemv.
//! - `fewrow_<type>_<what>_<rows>x<k>`: what one verify pass of a dense MTP model asks of a matrix at one, two, four and
//!   eight columns, every width on the same weights in one row: the engine's walk (`eng_m<m>`: the per-slot `_sel` entries
//!   the dense FFN launches with `n_slots = m`, the `m` one-column launches of the head, the read-once m-column cores
//!   elsewhere) and, where the engine's walk is not a read-once core, that core on the same weights (`mcol_m<m>`). The
//!   `kcal few` row carries each arm's µs a launch and its ratio to the same walk's m = 1 (`<arm>_vs_<m1 arm>`), plus every
//!   arm over `eng_m1`. `--check` holds every width's column c bit-equal to the one-column launch of x column c.
//!
//! - `moerun_<type>_<what>`: a mixture layer's selected experts, sixteen slots a token of a 512-expert stack (1,536 rows of
//!   1,536 values an expert), for runs of one, two, three, four and eight tokens whose picks overlap as a drafted
//!   verify's do (`MOE_FRESH`): the slot-local entry (`sel_m<m>`, a slot's rows read for that slot alone) against the entry
//!   that reads each distinct expert once a run (`cols_m<m>`). A launch reads other experts than the ones before it, so
//!   the rows come from memory. The `kcal moe` row is `kcal few`'s.
//! - `dense_<type>_<shape>`: a dense matrix of Q8_0, Q6_K, Q5_K or Q4_K against one, two, three, four, six and eight rows
//!   at once, the launch a site of the type runs (`eng_m<m>`) and, for Q5_K, the entry that reads the matrix once for
//!   them (`once_m<m>`). The `kcal dense` row is `kcal few`'s.
//! - `beside_<type>_<rows>x<k>`: a dense Q5_K, IQ4_XS, Q4_K or Q6_K matrix of a delta or attention layer against eight rows,
//!   which stand one after another in the launch a site made of them before `bloomery_gpu::cols4` (`after_m8`, without the
//!   copy a row-major type makes behind it) and side by side (`side_m8`), and against four side by side (`four_m4`): what
//!   the second four columns cost. A warp walks one matrix row or two as the engine's launch picks. Its rows are
//!   `kcal dense`.
//! - `ffncols_<type>_<rows>x<k>`: the gate or up (17,408 rows of 5,120 values) and the down (5,120 of 17,408) of a 27B's
//!   dense feed-forward block in IQ3_XXS and IQ2_XS, against one row (`one_m1`, a step's launch) and against two and four:
//!   the columns one after another (`after_m<m>`), side by side (`side_m<m>`, `bloomery_gpu::cols4`) and on the BF16 tile
//!   (`tile_m<m>`, `bloomery_gpu::raw_a16`). Its rows are `kcal dense`, and a type's two shapes give a `kcal ffn` row a
//!   width: a layer's gate, up and down in each form, and the form side by side over one row and over the tile. The tile
//!   rounds its rows otherwise, so it is held to [`TILE_BAND`] of the one-column launches and not to their bits.
//!
//! - `headscan`: a head of 248,320 rows of 2,048 Q6_K values at one and three columns, read in two bits a value by a probe
//!   no engine path launches (`shared/head_scan.rs`): `scan_m<m>`, and `walk4_m<m>` with four rows a warp. `headscan_q6k`
//!   is the engine's exact launch at the same widths. The scan is held to the exact launch over the matrix whose low bits
//!   are at their middle (`SCAN_BAND`), then to its own one-column launch bit for bit.
//! - `hcmix_<model>_m<m>`: one hyper-connection mix, norm to up, at Qwen4-35B-A3B's shapes (`qwen4`: Q8_0, four streams of
//!   2,048, rank 256) and Qwen3.8-Flash-Next's (`fnext`: BF16, 2,560, rank 320), at one to four, six and eight rows, behind
//!   the combine alone (`hc_gated_combine_4`), which lets nothing start under it and costs every arm the same. `behind` is
//!   the launches that start once their norm has ended, `ahead` the ones with their weights on their way before that
//!   (`runtime::hc_gated::MixForm`). The `_warm` rows read one weight copy over and over, out of L2: what a mix costs
//!   without the way from memory. A `kcal hcmix` row gives the µs a mix and a pass that `ahead` saves.
//! - `router_<model>_<part>_u<used>_m<m>`: what is open about the gated router, its pick's two forms, its weight's rows a
//!   block and its early start, as the routing launch alone (`route`) and inside the launch that computes the logits
//!   (`fused`), with inputs of its own a launch. Its instrument, its arms and its rows (`kcal router`, `kcal routed`,
//!   `kcal spread`) are `shared/route_arms.rs`'s.
//!
//! - `hcwide_fnext_m<m>`: one wide mix, norm to up, of Qwen3.8-Flash-Next (BF16, 2,560, rank 320) from one column to a
//!   ubatch's 4,096, in the forms of its down (`bloomery_gpu::hc_gated::DownForm`): the rows cut in the engine's parts, in
//!   blocks of 128 rows by 128 columns (`parts`) and of 32 by 64 (`fine`), and the rows uncut in the smaller blocks
//!   (`uncut`). The differences are the down's and its glue's, the three other launches are the same. `parts` and `fine`
//!   hold one set of bits, and `rule` names the one the engine runs at that width. `uncut` sums the down in another order,
//!   and the up's 320 terms cancel, so its mix may lie a thousandth apart while the sums agree: the arms are compared where
//!   the order acts, before the bottleneck is rounded to BF16. Each form's dots are held one by one to the tensor cores'
//!   own bound (`mma_sums` rows, [`hcwide_sums`]), and `uncut`'s F32 bottleneck to what the two bounds leave of the first's.
//!   On a build with the native products, from the columns a unit reads int8 copies at ([`INT8_FROM`]), the same mix over an
//!   int8 copy of its down and inject (`int8`: the norm writes the int8 columns, the down reads them, the up's mix reads the
//!   streams) and with the copy's write before it, as a prompt of one unit runs it (`int8_made`): their bottlenecks within
//!   what the two roundings leave of the first's ([`int8_band`]).
//!
//! - `qsascore_n<n>`: the selection of a prompt run of 168 rows behind `n` cache rows over a cache of 131,072, four heads
//!   and 512 pools kept (Qwen3.8-Flash-Next's): the score pass over every pool of the cache (`grid`,
//!   `QsaKernels::enqueue_select`) against the heads in a launch of their own and the score pass over the live pools
//!   (`live`, `enqueue_select_live`, the engine's) and that pass on the tensor cores (`mma`, `enqueue_select_mma`), each with
//!   the top-k pass behind it. The heads, scores, lists and lengths of the first two are the same bits; the third adds a
//!   score's products in another order, so its heads and scores are held within `MMA_BAND` of theirs.
//! - `selflash_n<n>`: the attention of a prompt run of 168 rows over the lists of 512 pools and a tail each row keeps of `n`
//!   cache rows, 24 query heads over two key heads, the query norm and the out gate with it (Qwen3.8-Flash-Next's): a block
//!   of whole tiles an SM (`tiles`, `FlashGqaPrefill::enqueue_256_p12_sel_gated_tiles`) against the smaller block an SM holds
//!   two of (`ring`, `enqueue_256_p12_sel_gated`, the engine's).
//! - `placemap_places`, `placemap_route`: what a route of 8,192 rows of ten slots over 512 experts pays to read where its
//!   experts lie, in `ds41_ffn_places` and in `gemm_route_remap`: the places in mapped host memory, where a whole-layer walk
//!   leaves them (`host`), against the same words in the card's (`card`). Every launch reads another row of places.
//! - `cardjoin_m<m>`: the block output of `m` rows of 2,560 values from their ten card slots and the shared expert's gated
//!   row, `card_sum_join`: BF16 down rows at a prompt route's 8,192, F32 ones at a decode step's one. `serial` reads and
//!   multiplies a slot at a time (`shared/serial_join.rs`), `ahead` is the engine's launch, every slot's row read first.
//! - `longroute_s<slots>`: the remapped route table over 512 experts at a prompt walk's slots, in one block (`block`) and
//!   over blocks (`blocks`, the engine's past 40,960 slots). Every launch reads another row of places, all on the card.
//!
//! Every candidate of a configuration gives the same bits (checked on their first launch, a mismatch is a named error, an
//! all-zero result too; a `fewrow` group's arms of unequal widths are held to the one-column oracle, non-finite bits and
//! columns that do not differ being named errors). `--check` stops there and needs no timing lease. `--time` (lead-only, through
//! `tools/ref/bench-picks.sh`, which owns the lease and the witness blocks) then times each candidate's eager burst and
//! graph replay with `shared/bench.rs`'s instrument (`bench op=` rows) and runs [`PAIR_ROUNDS`] rounds in which the
//! candidates and a second capture of the first (the A/A arm, the instrument's own spread) take turns in rotating
//! order; the `kcal pair` row carries each arm's mean and least µs a launch and the ratio of every arm to the first,
//! per round. Weights are cycled through copies up to 512 MiB so a launch reads them from memory.
//!
//!     bench_picks (--check | --time) [--arm PREFIX]
//!
//! `--arm` keeps the arms whose label starts with PREFIX. `tools/ref/kernel-model.py` reads the `kcal` rows.

#[path = "shared/bench.rs"]
mod bench_arm;
#[path = "shared/head_scan.rs"]
mod head_scan;
#[path = "shared/route_arms.rs"]
mod route_arms;
#[path = "shared/serial_join.rs"]
mod serial_join;

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("bench_picks", picks::run())
}

mod picks {
    use crate::bench_arm::{
        GREPS, N, ROUNDS, burst, fill_pattern, fill_pattern_f32, print_arm, replay,
    };
    use crate::head_scan::{self, HeadScan};
    use crate::route_arms;
    use crate::serial_join::{SLOTS, SerialJoin};
    use bloomery_gpu::arch::qwen3moe::experts::{ExpertKernels, GateUpArgs};
    use bloomery_gpu::autotune::Mcol;
    use bloomery_gpu::card_slots::{CardJoin, CardSlotKernels, DownRows, Places, SharedJoin};
    use bloomery_gpu::cols4::{self, Cols4Kernels, Q8Cols};
    use bloomery_gpu::flash_gqa::{CachePlanes, GqaListArgs};
    use bloomery_gpu::flash_gqa_prefill::{FlashGqaPrefill, HEAD_256, QueryNorm};
    use bloomery_gpu::fused::readback_q8act;
    use bloomery_gpu::gemm::{
        GEMM_BN, Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct32, GemmInput, GemmKernels,
        GemmRoute, Int8Arm, Q8_0pEntry, RouteForm, TWIN_SLOTS, ValueRows,
    };
    use bloomery_gpu::hc_gated::{
        Before, DownArgs, DownForm, DownTile, HcGatedKernels, HcMatrix, HcScratch, HcWideKernels,
        HcWideScratch, MixArgs, STREAMS, SiteWeights, Streams, WideMixArgs, down_parts,
    };
    use bloomery_gpu::hc_narrow::{HcNarrowKernels, HcPairs};
    use bloomery_gpu::kquant::{Act, GateUpAct, SelDown};
    use bloomery_gpu::linear::silu;
    use bloomery_gpu::mxfp4_sel::Mxfp4SelKernels;
    use bloomery_gpu::q6k_sel::Q6kSelKernels;
    use bloomery_gpu::q8f32::{
        E4m3GemvArgs, E4m3Scales, E4m3Weight, GemvOut, Q8_0GemvMcolArgs, Q8F32Kernels, e4m3_planes,
    };
    use bloomery_gpu::qsa::{self, QsaKernels, QsaScratch, SelectArgs};
    use bloomery_gpu::quant_sel::QuantSelKernels;
    use bloomery_gpu::raw_a16::{A16Order, RawA16Kernels};
    use bloomery_gpu::{DeviceTensor, Gpu, GpuError, MappedHost, Q8Act, Window, WindowMut, window};
    use bloomery_gpu_gates::rounding::{
        bf16_round, check_mma_sums, int8_runs, int8_sigma, mma_dot_parts,
    };
    use bloomery_gpu_gates::{GateError, GateRng};
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::quant::GgmlType;
    use runtime::hc_gated::{Geometry, MAX_COLS, MixForm};
    use std::cell::RefCell;
    use std::fmt::Write as _;
    use std::time::Instant;

    /// Rounds of the paired timing: every arm takes one launch group a round, in an order that rotates.
    const PAIR_ROUNDS: usize = 9;
    /// Target bytes of weight copies, subject to the per-graph copy cap [`N`].
    const SPAN: u64 = 512 << 20;
    /// Columns one `f32_gemv` or `bf16_gemv` launch takes.
    const GEMV_COLS: usize = 8;
    /// Rows one Q8_0-plane tile covers (`GEMM_BM`).
    const TILE_ROWS: usize = 128;

    /// One enqueue of a candidate: the stream, which weight copy, the output.
    type Enq<'a> =
        Box<dyn Fn(&CudaStream, usize, &mut DeviceBuffer<f32>) -> Result<(), GpuError> + 'a>;

    /// How a candidate lays its outputs out, for the bit comparison.
    #[derive(Clone, Copy)]
    enum Layout {
        /// `y[c * rows + r]`: the GEMM families' slot-major and the gemv's token-major.
        Col,
        /// Launches of [`GEMV_COLS`] columns, each row-major with its own columns a row, back to back.
        Chunked,
    }

    /// Reads a candidate's output back in its own layout when the output is not one buffer `y`.
    type Readback<'a> =
        Box<dyn Fn(&CudaStream, &DeviceBuffer<f32>) -> Result<Vec<f32>, GpuError> + 'a>;

    /// The reference every width of a `fewrow` group is held to: `[column][row]` bits of the one-column launches of the
    /// group's columns.
    type Oracle<'a> = Box<dyn Fn(&CudaStream) -> Result<Vec<u32>, GpuError> + 'a>;

    struct Cand<'a> {
        name: &'static str,
        layout: Layout,
        enq: Enq<'a>,
        /// Columns the candidate writes; 0 is the configuration's `m`.
        cols: usize,
        /// The candidate whose time this one's ratio is also taken against; empty when none.
        base: &'static str,
        readback: Option<Readback<'a>>,
        /// How far its outputs may lie from the reference's, the rms of the distance over the rms of the values; the
        /// reference's bits where `None`.
        within: Option<f64>,
    }

    impl<'a> Cand<'a> {
        fn new(name: &'static str, layout: Layout, enq: Enq<'a>) -> Self {
            Cand {
                name,
                layout,
                enq,
                cols: 0,
                base: "",
                readback: None,
                within: None,
            }
        }
    }

    /// One configuration: the arm's label, the fields every row prints, and what the timing needs of it.
    struct Cfg {
        label: String,
        family: &'static str,
        /// `key=value` words of the shape, in the row.
        fields: String,
        rows: usize,
        m: usize,
        copies: usize,
        bytes: u64,
        /// The candidate the engine's rule takes: its name, `-` when none of the candidates.
        rule: &'static str,
    }

    struct Opts {
        time: bool,
        arm: Option<String>,
    }

    impl Opts {
        fn keeps(&self, label: &str) -> bool {
            self.arm.as_deref().is_none_or(|p| label.starts_with(p))
        }
    }

    fn opts() -> Result<Opts, GateError> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let mut o = Opts {
            time: false,
            arm: None,
        };
        let mut mode = None;
        let mut it = args.iter();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--check" | "--time" if mode.is_none() => {
                    o.time = a == "--time";
                    mode = Some(());
                }
                "--arm" if o.arm.is_none() => {
                    let p = it.next().ok_or("bench_picks: --arm wants a label prefix")?;
                    o.arm = Some(p.clone());
                }
                _ => {
                    return Err(format!(
                        "bench_picks: want one of --check, --time and optionally --arm PREFIX; got {args:?}"
                    )
                    .into());
                }
            }
        }
        if mode.is_none() {
            return Err("bench_picks: want one of --check, --time".into());
        }
        Ok(o)
    }

    /// Copies of a `bytes` weight to reach [`SPAN`], capped at [`N`] launches a graph.
    fn copies(bytes: u64) -> usize {
        (SPAN.div_ceil(bytes) as usize).clamp(1, N)
    }

    fn mean_sd(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0).max(1.0);
        (mean, var.sqrt())
    }

    /// `y` in `[column][row]` order as bits, for the comparison.
    fn canon(layout: Layout, y: &[f32], rows: usize, m: usize) -> Vec<u32> {
        match layout {
            Layout::Col => y.iter().map(|v| v.to_bits()).collect(),
            Layout::Chunked => {
                let mut out = vec![0u32; rows * m];
                let mut c0 = 0;
                while c0 < m {
                    let mj = (m - c0).min(GEMV_COLS);
                    for r in 0..rows {
                        for c in 0..mj {
                            out[(c0 + c) * rows + r] = y[c0 * rows + r * mj + c].to_bits();
                        }
                    }
                    c0 += mj;
                }
                out
            }
        }
    }

    /// The card's facts the model reads, one `kcal card` row.
    fn card(gpu: &Gpu, g32: &Gemm32Kernels) -> Result<(), GateError> {
        let ctx = gpu.context();
        let (major, minor) = ctx.compute_capability()?;
        let l2 = ctx.l2_cache_size_bytes()?;
        let rates = match bloomery_gpu::host::costs::card_rates(ctx) {
            Ok(r) => format!(
                "dram_b_per_us={:.1} int8_ops_per_us={:.1}",
                r.dram_b_per_us, r.int8_ops_per_us
            ),
            Err(e) => format!("rates_unpriced={:?}", e.to_string()),
        };
        println!(
            "kcal card name={:?} cc={major}.{minor} sms={} l2_bytes={l2} {rates} slab_wave={} dense_mma={}",
            gpu.device_name()?,
            ctx.multiprocessor_count()?,
            g32.q8_0p_wave(),
            bloomery_gpu::dense_mma(ctx)?,
        );
        println!(
            "kcal bench n={N} greps={GREPS} rounds={ROUNDS} pair_rounds={PAIR_ROUNDS} span_bytes={SPAN}"
        );
        Ok(())
    }

    /// Check `cands` give one answer and, under `--time`, time them: the `bench op=` rows, then the paired rounds.
    fn run_cfg(gpu: &Gpu, o: &Opts, cfg: &Cfg, cands: &[Cand<'_>]) -> Result<(), GateError> {
        run_cfg_with(gpu, o, cfg, cands, None)?;
        Ok(())
    }

    /// The rms of `got`'s distance from `want` over the rms of `want`, both as bits.
    fn rms_off(want: &[u32], got: &[u32]) -> f64 {
        let (mut off, mut of) = (0f64, 0f64);
        for (&a, &b) in want.iter().zip(got) {
            let (a, b) = (f64::from(f32::from_bits(a)), f64::from(f32::from_bits(b)));
            off += (a - b) * (a - b);
            of += a * a;
        }
        (off / of).sqrt()
    }

    /// [`run_cfg`] with an `oracle` the candidates' columns are held to in place of the first candidate's: each
    /// candidate's `[column][row]` bits must be a prefix of it (or lie [`Cand::within`] of one), and it must be finite
    /// with its columns told apart. The candidates' mean µs a launch over the paired rounds, none under `--check`.
    fn run_cfg_with(
        gpu: &Gpu,
        o: &Opts,
        cfg: &Cfg,
        cands: &[Cand<'_>],
        oracle: Option<&Oracle<'_>>,
    ) -> Result<Vec<f64>, GateError> {
        let stream = gpu.stream();
        let cols_of = |j: usize| match cands[j.min(cands.len() - 1)].cols {
            0 => cfg.m,
            n => n,
        };
        let mut ys = (0..=cands.len())
            .map(|j| {
                DeviceBuffer::<f32>::zeroed(
                    stream,
                    cfg.rows * cols_of(if j < cands.len() { j } else { 0 }),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let reference = match oracle {
            Some(f) => {
                let want = f(stream)?;
                if let Some(i) = want.iter().position(|&b| !f32::from_bits(b).is_finite()) {
                    return Err(format!(
                        "bench_picks: {}: the one-column oracle holds a non-finite value at output {i}",
                        cfg.label
                    )
                    .into());
                }
                if want.len() > cfg.rows && want[..cfg.rows] == want[cfg.rows..2 * cfg.rows] {
                    return Err(format!(
                        "bench_picks: {}: the oracle's first two columns are equal, so a wrong column would pass",
                        cfg.label
                    )
                    .into());
                }
                Some(want)
            }
            None => None,
        };
        let mut first: Option<Vec<u32>> = None;
        for (j, c) in cands.iter().enumerate() {
            (c.enq)(stream, 0, &mut ys[j])?;
            stream.synchronize()?;
            let host = match &c.readback {
                Some(f) => f(stream, &ys[j])?,
                None => ys[j].to_host_vec(stream)?,
            };
            let got = canon(c.layout, &host, cfg.rows, cols_of(j));
            if got.iter().all(|&b| b == 0) {
                return Err(format!(
                    "bench_picks: {}: {} wrote only zero bits, so the launch did not run",
                    cfg.label, c.name
                )
                .into());
            }
            if reference.is_some() && got.iter().any(|&b| !f32::from_bits(b).is_finite()) {
                return Err(format!(
                    "bench_picks: {}: {} wrote a non-finite value",
                    cfg.label, c.name
                )
                .into());
            }
            if reference.is_none() && first.is_none() {
                first = Some(got);
                continue;
            }
            let (want_name, want) = match &reference {
                Some(r) => ("the one-column oracle", r.as_slice()),
                None => (cands[0].name, first.as_deref().unwrap_or_default()),
            };
            if got.len() > want.len() {
                return Err(format!(
                    "bench_picks: {}: {} writes {} values, the reference {want_name} holds {}",
                    cfg.label,
                    c.name,
                    got.len(),
                    want.len()
                )
                .into());
            }
            if let Some(band) = c.within {
                let off = rms_off(&want[..got.len()], &got);
                // A NaN is outside too, so the test is what lies within.
                if off <= band {
                    println!(
                        "kcal within label={} cand={} rms={off:.3e} band={band:.0e}",
                        cfg.label, c.name
                    );
                    continue;
                }
                return Err(format!(
                    "bench_picks: {}: {} lies {off:.3e} (rms) from {want_name}, past {band:.0e}",
                    cfg.label, c.name
                )
                .into());
            }
            if let Some(i) = (0..got.len()).find(|&i| want[i] != got[i]) {
                return Err(format!(
                    "bench_picks: {}: {want_name} and {} differ at output {i}: {:#010x} against {:#010x}",
                    cfg.label, c.name, want[i], got[i]
                )
                .into());
            }
        }
        if !o.time {
            println!(
                "kcal check label={} family={} {} cands={} bits=equal{}{}",
                cfg.label,
                cfg.family,
                cfg.fields,
                cands.iter().map(|c| c.name).collect::<Vec<_>>().join(","),
                if reference.is_some() {
                    " against=one_column_oracle"
                } else {
                    ""
                },
                if cands.iter().any(|c| c.within.is_some()) {
                    " but the kcal within rows'"
                } else {
                    ""
                },
            );
            return Ok(Vec::new());
        }
        // The graphs: one per candidate, and the first again from another copy, the A/A arm.
        let mut graphs = Vec::with_capacity(cands.len() + 1);
        for j in 0..=cands.len() {
            let (c, skew) = if j < cands.len() {
                (&cands[j], 0)
            } else {
                (&cands[0], cfg.copies / 2)
            };
            let y = &mut ys[j];
            let mut at = skew;
            let mut enq = |s: &CudaStream| {
                let r = (c.enq)(s, at % cfg.copies, y);
                at += 1;
                r
            };
            let eager = if j < cands.len() {
                Some(burst(stream, &mut enq)?)
            } else {
                None
            };
            let g = gpu.capture(|s| (0..N).try_for_each(|_| enq(s)))?;
            if let Some(e) = eager {
                let r = replay(stream, &g)?;
                print_arm(
                    &format!("{}_{}", cfg.label, c.name),
                    cfg.rows,
                    cfg.bytes,
                    g.node_count(),
                    e,
                    r,
                );
            }
            graphs.push(g);
        }
        let arms = graphs.len();
        for g in &graphs {
            for _ in 0..2 {
                g.launch(stream)?;
            }
        }
        stream.synchronize()?;
        // Launches of a graph a round: one when a graph is long enough to time by itself.
        let t0 = Instant::now();
        graphs[0].launch(stream)?;
        stream.synchronize()?;
        let reps = if t0.elapsed().as_secs_f64() > 0.02 {
            1
        } else {
            GREPS
        };
        let mut us = vec![Vec::with_capacity(PAIR_ROUNDS); arms];
        for r in 0..PAIR_ROUNDS {
            for j in 0..arms {
                let a = (r + j) % arms;
                let t0 = Instant::now();
                for _ in 0..reps {
                    graphs[a].launch(stream)?;
                }
                stream.synchronize()?;
                us[a].push(t0.elapsed().as_secs_f64() * 1e6 / (N * reps) as f64);
            }
        }
        let least = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        let mut row = String::new();
        for (a, v) in us.iter().enumerate() {
            let name = if a < cands.len() { cands[a].name } else { "aa" };
            let _ = write!(
                row,
                " {name}_us_mean={:.3} {name}_us_min={:.3}",
                mean_sd(v).0,
                least(v)
            );
        }
        // Per round, every arm over the first.
        for (a, v) in us.iter().enumerate().skip(1) {
            let ratios: Vec<f64> = v.iter().zip(&us[0]).map(|(x, y)| x / y).collect();
            let (mean, sd) = mean_sd(&ratios);
            let name = if a < cands.len() { cands[a].name } else { "aa" };
            let _ = write!(
                row,
                " {name}_over_{}={mean:.4} {name}_over_{}_sd={sd:.4}",
                cands[0].name, cands[0].name
            );
        }
        // Each width over the same walk's one-column launch.
        for (a, c) in cands.iter().enumerate().filter(|(_, c)| !c.base.is_empty()) {
            let b = cands.iter().position(|x| x.name == c.base).ok_or_else(|| {
                format!(
                    "bench_picks: {}: {} names no base {}",
                    cfg.label, c.name, c.base
                )
            })?;
            let ratios: Vec<f64> = us[a].iter().zip(&us[b]).map(|(x, y)| x / y).collect();
            let (mean, sd) = mean_sd(&ratios);
            let _ = write!(
                row,
                " {}_vs_{}={mean:.4} {}_vs_{}_sd={sd:.4}",
                c.name, c.base, c.name, c.base
            );
        }
        // A `fewrow` group's row is its own kind: `tools/ref/kernel-model.py` reads `pair` and `single` rows by family.
        let kind = if cfg.family == "fewrow" {
            "few"
        } else if cfg.family == "moerun" {
            "moe"
        } else if cfg.family == "densecols" {
            "dense"
        } else if cfg.family == "hcmix" || cfg.family == "hcwide" {
            "mix"
        } else if cfg.family == "qsascore" {
            "score"
        } else if cfg.family == "placemap" {
            "places"
        } else if cfg.family == "cardjoin" {
            "join"
        } else if cfg.family == "longroute" {
            "route"
        } else if cfg.family == "selflash" {
            "flash"
        } else if cands.len() == 1 {
            "single"
        } else {
            "pair"
        };
        println!(
            "kcal {kind} label={} family={} {} m={} a={} b={} rule={} bytes={} copies={} reps={reps} rounds={PAIR_ROUNDS}{row}",
            cfg.label,
            cfg.family,
            cfg.fields,
            cfg.m,
            cands[0].name,
            cands.get(1).map_or("-", |c| c.name),
            cfg.rule,
            cfg.bytes,
            cfg.copies,
        );
        Ok(us[..cands.len()].iter().map(|v| mean_sd(v).0).collect())
    }

    /// The MXFP8 planes' source bytes: 33 bytes a 32 values, a scale byte of 2^-15..2^9 and values from the 254 finite E4M3 bytes.
    fn mxfp8_bytes(rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut rng = GateRng(seed);
        let values: Vec<u8> = (0..=u8::MAX).filter(|b| b & 0x7F != 0x7F).collect();
        let mut out = Vec::with_capacity(rows * k / 32 * 33);
        for _ in 0..rows * k / 32 {
            out.push(112 + rng.below(25) as u8);
            for _ in 0..32 {
                out.push(values[rng.below(values.len())]);
            }
        }
        out
    }

    /// Qwen3.8's MXFP8 dense verify shapes `(label, rows, k)`: the GDN output, the qkvz, the attention query; then a
    /// latent attention's `attn_q_b` and `attn_output`, the short row and the long row `gate_mxfp8` runs; then Qwen3.8's
    /// other verify sites (the 6,144-row, 640-, 512-, 128- and 96-row projections and the head) and a 1,152-row
    /// projection at `k` 5,120.
    const MXFP8_SHAPES: [(&str, usize, usize); 12] = [
        ("2560x6144", 2560, 6144),
        ("10240x2560", 10_240, 2560),
        ("12288x2560", 12_288, 2560),
        ("16384x1536", 16_384, 1536),
        ("4096x16384", 4096, 16_384),
        ("6144x2560", 6144, 2560),
        ("640x2560", 640, 2560),
        ("512x2560", 512, 2560),
        ("128x2560", 128, 2560),
        ("96x2560", 96, 2560),
        ("248320x2560", 248_320, 2560),
        ("1152x5120", 1152, 5120),
    ];

    /// One MXFP8 weight copy: its value plane and its scale plane.
    type Mxfp8Planes = (DeviceTensor<u32>, DeviceTensor<u32>);

    /// The MXFP8 gemv of `ws[c % ws.len()]` against the `m` columns of `x`, token-major, by `way`: [`Mcol::Rule`] is the
    /// launch as the engine makes it.
    fn mxfp8_enq<'a>(
        q8: &'a Q8F32Kernels,
        ws: &'a [Mxfp8Planes],
        x: &'a DeviceBuffer<f32>,
        m: usize,
        way: Mcol,
    ) -> Enq<'a> {
        Box::new(move |s, c, y| {
            let w = &ws[c % ws.len()];
            q8.enqueue_e4m3_gemv_way(
                s,
                E4m3GemvArgs {
                    w: E4m3Weight {
                        qs: &w.0,
                        e: &w.1,
                        scales: E4m3Scales::Mxfp8,
                    },
                    x,
                    m,
                    out: GemvOut::TokenMajor,
                    y,
                },
                way,
            )
        })
    }

    /// Weight planes of `rows` by `k` MXFP8 values, with the copies a graph cycles through.
    fn mxfp8_planes(
        gpu: &Gpu,
        (rows, k): (usize, usize),
        seed: u64,
    ) -> Result<Vec<Mxfp8Planes>, GateError> {
        let stream = gpu.stream();
        let (qs, e) = e4m3_planes(E4m3Scales::Mxfp8, &mxfp8_bytes(rows, k, seed), rows, k)?;
        (0..copies((rows * k / 32 * 33) as u64))
            .map(|_| {
                Ok((
                    DeviceTensor::upload(stream, &qs, rows, k / 4)?,
                    DeviceTensor::upload(stream, &e, rows, k / 128)?,
                ))
            })
            .collect::<Result<Vec<_>, GpuError>>()
            .map_err(Into::into)
    }

    /// The MXFP8 gemv at one to eight columns, each candidate on the same planes and the same `x` from a 16-byte aligned
    /// base: at four to eight columns every way the picker races there, the engine's walk first; below four the engine's
    /// plain walk alone.
    fn mxfp8(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let stream = gpu.stream();
        let q8 = gpu.q8f32();
        for (i, (shape, rows, k)) in MXFP8_SHAPES.into_iter().enumerate() {
            if !(1..=GEMV_COLS).any(|m| o.keeps(&format!("mxfp8_{shape}_m{m}"))) {
                continue;
            }
            let seed = 0x5eed_0900 + i as u64;
            let bytes = (rows * k / 32 * 33) as u64;
            let ws = mxfp8_planes(gpu, (rows, k), seed)?;
            let x_host = fill_pattern_f32(GEMV_COLS * k);
            for m in 1..=GEMV_COLS {
                let label = format!("mxfp8_{shape}_m{m}");
                if !o.keeps(&label) {
                    continue;
                }
                let x = DeviceBuffer::from_host(stream, &x_host[..m * k])?;
                if !x.cu_deviceptr().is_multiple_of(16) {
                    return Err(format!(
                        "bench_picks: {label}: the arms need an x at a 16-byte aligned base"
                    )
                    .into());
                }
                // The engine's walk at this width: the single-column kernel, the plain walk below four columns, the
                // staged walk at four and the wide stage past.
                let engine = match m {
                    1 => "mxfp8_gemv",
                    2 | 3 => "plain",
                    4 => "staged",
                    _ => "staged_wide",
                };
                let ways = match Mcol::racing(m) {
                    [] => &[Mcol::Rule][..],
                    racing => racing,
                };
                let cands: Vec<Cand<'_>> = ways
                    .iter()
                    .map(|&way| {
                        Cand::new(
                            if way == Mcol::Rule {
                                engine
                            } else {
                                way.word()
                            },
                            Layout::Col,
                            mxfp8_enq(q8, &ws, &x, m, way),
                        )
                    })
                    .collect();
                let cfg = Cfg {
                    label,
                    family: "mxfp8",
                    fields: format!("shape={shape} rows={rows} k={k} experts=1 slots={m}"),
                    rows,
                    m,
                    copies: ws.len(),
                    bytes,
                    rule: engine,
                };
                run_cfg(gpu, o, &cfg, &cands)?;
            }
        }
        Ok(())
    }

    /// One Q8_0-plane stack: `experts` of `rows` rows by `k`, the activations `cols` columns, `top_k` slots a token
    /// (1 for a dense weight), the slots reading one column each or a token's column in common.
    struct Q8Stack<'a> {
        label: &'a str,
        rows: usize,
        k: usize,
        experts: usize,
        top_k: usize,
        tokens: usize,
        per_slot: bool,
    }

    /// Expert ids for `t` tokens of `top_k` distinct experts out of `n_exp`, drawn from a fixed LCG.
    fn route_ids(t: usize, top_k: usize, n_exp: usize) -> Vec<u32> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut ids = Vec::with_capacity(t * top_k);
        for _ in 0..t {
            let mut pick: Vec<u32> = Vec::with_capacity(top_k);
            while pick.len() < top_k {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let e = ((s >> 33) % n_exp as u64) as u32;
                if !pick.contains(&e) {
                    pick.push(e);
                }
            }
            ids.extend(pick);
        }
        ids
    }

    /// The code and scale planes of a Q8_0 stack, one pair a copy.
    type Q8Planes = Vec<(DeviceTensor<u32>, DeviceTensor<u16>)>;

    /// Q8_0-plane planes for `stack` with the copies a graph cycles through.
    fn q8_planes(gpu: &Gpu, rows: usize, k: usize) -> Result<Q8Planes, GateError> {
        let stream = gpu.stream();
        let kb = k / 32;
        let words = fill_pattern(rows * k / 4);
        // Finite f16 scales in [2^-7, 2^-6): the pattern's low bits as the mantissa.
        let d_bits: Vec<u16> = fill_pattern(rows * kb)
            .into_iter()
            .map(|w| 0x2000 | (w & 0x03ff) as u16)
            .collect();
        let bytes = (rows * (k + 2 * kb)) as u64;
        (0..copies(bytes))
            .map(|_| {
                Ok((
                    DeviceTensor::upload(stream, &words, rows, k / 4)?,
                    DeviceTensor::upload(stream, &d_bits, rows, kb)?,
                ))
            })
            .collect::<Result<Vec<_>, GpuError>>()
            .map_err(Into::into)
    }

    fn q8_arm(
        gpu: &Gpu,
        o: &Opts,
        (gk, g32): (&GemmKernels, &Gemm32Kernels),
        s: &Q8Stack<'_>,
        ws: &[(DeviceTensor<u32>, DeviceTensor<u16>)],
    ) -> Result<(), GateError> {
        let stream = gpu.stream();
        let sink = gpu.unlabelled_sink();
        let (rows, k, t) = (s.rows, s.k, s.tokens);
        let n_slots = t * s.top_k;
        let label = format!("q8_0p_{}_t{t}", s.label);
        if !o.keeps(&label) {
            return Ok(());
        }
        let cols = if s.per_slot { n_slots } else { t };
        let xs = DeviceBuffer::<f32>::from_host(stream, &fill_pattern_f32(cols * k))?;
        let mut act = GemmAct32::new(stream, cols, k)?;
        g32.enqueue_quantize_gemm32(stream, &xs, cols, &mut act, sink)?;
        let mut route = GemmRoute::new(stream, n_slots, s.experts)?;
        let input = if s.experts == 1 {
            gk.enqueue_route_dense(stream, n_slots, &mut route, sink)?;
            GemmInput::PerSlot
        } else {
            let ids = DeviceBuffer::<u32>::from_host(stream, &route_ids(t, s.top_k, s.experts))?;
            gk.enqueue_route(stream, &ids, n_slots, &mut route, sink)?;
            if s.per_slot {
                GemmInput::PerSlot
            } else {
                GemmInput::Shared { top_k: s.top_k }
            }
        };
        let grid = rows.div_ceil(TILE_ROWS) * (n_slots / GEMM_BN + s.experts.min(n_slots));
        let slab_rule = g32.q8_0p_slab(grid as u32, n_slots as u32, s.experts as u32);
        let bytes = (s.experts * rows * (k + 2 * (k / 32))) as u64;
        let enq = |force: Q8_0pEntry| -> Enq<'_> {
            let (act, route) = (&act, &route);
            Box::new(
                move |st: &CudaStream, c: usize, y: &mut DeviceBuffer<f32>| {
                    g32.enqueue_gemm32_entry(
                        st,
                        Gemm32Args {
                            w: Gemm32Weight::Q8_0Plane {
                                qs: &ws[c].0,
                                d: &ws[c].1,
                            },
                            rows_per_expert: rows,
                            act,
                            route,
                            input,
                            y,
                        },
                        Some(force),
                    )
                },
            )
        };
        let cands = [
            Cand::new("plain", Layout::Col, enq(Q8_0pEntry::Plain)),
            Cand::new("slab", Layout::Col, enq(Q8_0pEntry::Slab)),
        ];
        let cfg = Cfg {
            label,
            family: "q8_0p",
            fields: format!(
                "shape={} rows={rows} k={k} experts={} slots={n_slots} tokens={t} grid={grid} per_slot={}",
                s.label, s.experts, s.per_slot
            ),
            rows,
            m: n_slots,
            copies: ws.len(),
            bytes,
            rule: if slab_rule { "slab" } else { "plain" },
        };
        run_cfg(gpu, o, &cfg, &cands)
    }

    /// The dense prompt projections of Qwen3.8 `(label, rows, k)`, at the columns of a short unit, a unit past the
    /// rule's 64, and the prompt's ubatches; then the stacks around one wave of the slab entry; then the routed stacks.
    fn q8(gpu: &Gpu, o: &Opts, g32: &Gemm32Kernels) -> Result<(), GateError> {
        let gk = GemmKernels::load(gpu.context())?;
        let wave = usize::try_from(g32.q8_0p_wave())?;
        let wave2 = wave.div_ceil(2);
        let ts = &[16usize, 65, 256, 512, 2048][..];
        let dense: Vec<(String, usize, usize, Vec<usize>)> = [
            ("qkv", 10_240usize, 2560usize),
            ("z", 6144, 2560),
            ("out", 2560, 6144),
            ("q", 12_288, 2560),
            ("kv", 512, 2560),
            ("shgu", 640, 2560),
            ("shdown", 2560, 640),
            ("hcdown", 320, 10_240),
            ("hcup", 10_240, 320),
        ]
        .into_iter()
        .map(|(l, r, k)| (l.to_string(), r, k, ts.to_vec()))
        .chain([
            ("wavem1".to_string(), TILE_ROWS * (wave - 1), 2560, vec![16]),
            ("wave".to_string(), TILE_ROWS * wave, 2560, vec![16]),
            ("wavep1".to_string(), TILE_ROWS * (wave + 1), 2560, vec![16]),
            (
                "wave2m".to_string(),
                TILE_ROWS * (wave2 - 1),
                2560,
                vec![65],
            ),
            ("wave2".to_string(), TILE_ROWS * wave2, 2560, vec![65]),
            (
                "wave2p".to_string(),
                TILE_ROWS * (wave2 + 1),
                2560,
                vec![65],
            ),
        ])
        .collect();
        for (label, rows, k, ts) in &dense {
            if !ts.iter().any(|t| o.keeps(&format!("q8_0p_{label}_t{t}"))) {
                continue;
            }
            let ws = q8_planes(gpu, *rows, *k)?;
            for &tokens in ts {
                let s = Q8Stack {
                    label,
                    rows: *rows,
                    k: *k,
                    experts: 1,
                    top_k: 1,
                    tokens,
                    per_slot: true,
                };
                q8_arm(gpu, o, (&gk, g32), &s, &ws)?;
            }
        }
        // Routed stacks of Qwen3.8's 512 experts, top-10: the down (each slot its own column) and a gate-shaped stack
        // (a token's column in common).
        for (label, rows, k, per_slot) in [
            ("exps_down", 2560usize, 640usize, true),
            ("exps_gate", 640, 2560, false),
        ] {
            let toks = [64usize, 256, 1024, 4096];
            if !toks.iter().any(|t| o.keeps(&format!("q8_0p_{label}_t{t}"))) {
                continue;
            }
            let ws = q8_planes(gpu, 512 * rows, k)?;
            for tokens in toks {
                let s = Q8Stack {
                    label,
                    rows,
                    k,
                    experts: 512,
                    top_k: 10,
                    tokens,
                    per_slot,
                };
                q8_arm(gpu, o, (&gk, g32), &s, &ws)?;
            }
        }
        Ok(())
    }

    /// Whether the F32 (or BF16) wide product is the tile or the gemv repeated: F32 weights `(rows)` of the UD-Q4_K_XL
    /// file (the router and the linear attention's β·α), BF16 weights of the selecting attention's indexer.
    fn wide(gpu: &Gpu, o: &Opts, g32: &Gemm32Kernels) -> Result<(), GateError> {
        let stream = gpu.stream();
        let q8 = gpu.q8f32();
        let k = 2560usize;
        let mma = bloomery_gpu::dense_mma(gpu.context())?;
        for (family, rows_set, ms) in [
            ("f32", &[512usize, 48][..], &[16usize, 64, 512, 2048][..]),
            ("bf16", &[512, 128][..], &[2, 4, 8, 16, 64, 512, 2048][..]),
        ] {
            for &rows in rows_set {
                if !ms.iter().any(|m| o.keeps(&format!("{family}_{rows}_m{m}"))) {
                    continue;
                }
                let is_f32 = family == "f32";
                let vals = fill_pattern_f32(rows * k);
                let bytes = (rows * k * if is_f32 { 4 } else { 2 }) as u64;
                let n_copies = copies(bytes);
                let wf: Vec<DeviceTensor<f32>> = if is_f32 {
                    (0..n_copies)
                        .map(|_| DeviceTensor::upload(stream, &vals, rows, k))
                        .collect::<Result<_, _>>()?
                } else {
                    Vec::new()
                };
                let words: Vec<u32> = vals
                    .chunks(2)
                    .map(|p| (p[0].to_bits() >> 16) | (p[1].to_bits() & 0xFFFF_0000))
                    .collect();
                let wb: Vec<DeviceTensor<u32>> = if is_f32 {
                    Vec::new()
                } else {
                    (0..n_copies)
                        .map(|_| DeviceTensor::upload(stream, &words, rows, k / 2))
                        .collect::<Result<_, _>>()?
                };
                for &m in ms {
                    let label = format!("{family}_{rows}_m{m}");
                    if !o.keeps(&label) {
                        continue;
                    }
                    let x = DeviceBuffer::from_host(stream, &fill_pattern_f32(m * k))?;
                    let (wf, wb, x) = (&wf, &wb, &x);
                    let gemv: Enq<'_> = Box::new(move |st, c, y| {
                        let mut c0 = 0;
                        while c0 < m {
                            let mj = (m - c0).min(GEMV_COLS);
                            let xw = Window::<f32>::of(x, c0 * k * 4, mj * k)?;
                            let mut yw =
                                WindowMut::<f32>::of_mut(&mut *y, c0 * rows * 4, mj * rows)?;
                            if is_f32 {
                                q8.enqueue_f32_gemv(st, &wf[c], &xw, mj, &mut yw)?;
                            } else {
                                q8.enqueue_bf16_gemv(st, &wb[c], &xw, mj, &mut yw)?;
                            }
                            c0 += mj;
                        }
                        Ok(())
                    });
                    let tile: Enq<'_> = Box::new(move |st, c, y| {
                        if is_f32 {
                            g32.enqueue_f32_tile(st, &wf[c], x, m, y)
                        } else {
                            q8.enqueue_bf16_tile(st, &wb[c], x, m, y)
                        }
                    });
                    let cfg = Cfg {
                        label,
                        family: if is_f32 { "f32" } else { "bf16" },
                        fields: format!("shape={rows}x{k} rows={rows} k={k} experts=1 slots={m}"),
                        rows,
                        m,
                        copies: n_copies,
                        bytes,
                        // The tile is the engine's wide product; on a BF16 tensor-core device the prompt takes the MMA
                        // tile, which no candidate here is.
                        rule: match (is_f32, m <= GEMV_COLS, mma) {
                            (_, true, _) => "gemv",
                            (false, false, true) => "-",
                            _ => "tile",
                        },
                    };
                    let cands = [
                        Cand::new("gemv", Layout::Chunked, gemv),
                        Cand::new("tile", Layout::Col, tile),
                    ];
                    run_cfg(gpu, o, &cfg, &cands)?;
                }
            }
        }
        Ok(())
    }

    /// Columns of the activation every `fewrow` arm draws from, and the widths it times.
    const FEW_COLS: usize = 8;
    const FEW_MS: [usize; 4] = [1, 2, 4, 8];
    const ENG: [&str; 4] = ["eng_m1", "eng_m2", "eng_m4", "eng_m8"];
    const MCOL: [&str; 4] = ["mcol_m1", "mcol_m2", "mcol_m4", "mcol_m8"];

    /// What a `fewrow` group's matrix is and which entry the engine launches it with.
    #[derive(Clone, Copy)]
    enum Few {
        /// The dense FFN's Q4_K gate and up: the gate·up·SwiGLU `_sel` entry over one expert, a slot a column.
        GateUp,
        /// The dense FFN's Q4_K down: `q4k_gemv_sel`, a slot a column.
        DownQ4k,
        /// The dense FFN's Q6_K down: `q6k_gemv_sel`, a slot a column.
        DownQ6k,
        /// The Q6_K head: one one-column launch a verify row.
        HeadQ6k,
        /// The delta layers' Q6_K qkv: `q6k_gemv`, one m-column launch.
        QkvQ6k,
        /// A Q8_0 attention projection: `q8_0_gemv`, `q8_0_gemv_mcol` past one column.
        AttnQ8,
    }

    /// The groups `(label, kind, rows, k)`: the Qwen3.8-27B Q4_K_M file's FFN, head and delta qkv, and K-EXAONE's Q8_0
    /// attention query, the largest of their types by bytes a pass.
    const FEW_GROUPS: [(&str, Few, usize, usize); 6] = [
        ("q4k_gateup_17408x5120", Few::GateUp, 17_408, 5120),
        ("q4k_down_5120x17408", Few::DownQ4k, 5120, 17_408),
        ("q6k_down_5120x17408", Few::DownQ6k, 5120, 17_408),
        ("q6k_head_248320x5120", Few::HeadQ6k, 248_320, 5120),
        ("q6k_qkv_10240x5120", Few::QkvQ6k, 10_240, 5120),
        ("q8_0_attnq_8192x6144", Few::AttnQ8, 8192, 6144),
    ];

    /// A finite f16 scale in [2^-7, 2^-6): the pattern's low bits as the mantissa.
    fn f16_scale(w: u32) -> u32 {
        0x2000 | (w & 0x03ff)
    }

    /// `rows` Q4_K rows of `k` values: the pattern with each super-block's `d` and `dmin` finite.
    fn q4k_words(rows: usize, k: usize, salt: u32) -> Vec<u32> {
        let mut w = fill_pattern(rows * 36 * (k / 256));
        for (i, v) in w.iter_mut().enumerate() {
            *v ^= salt;
            if i % 36 == 0 {
                *v = f16_scale(*v) | (f16_scale(*v >> 3) << 16);
            }
        }
        w
    }

    /// `words` words of Q5_K super-blocks: the pattern with each super-block's `d` and `dmin` finite.
    fn q5k_words(words: usize, salt: u32) -> Vec<u32> {
        let mut w = fill_pattern(words);
        for (i, v) in w.iter_mut().enumerate() {
            *v ^= salt;
            if i % 44 == 0 {
                *v = f16_scale(*v) | (f16_scale(*v >> 3) << 16);
            }
        }
        w
    }

    /// `rows` rows of `k` values in super-blocks of `sb` bytes that end in their `d` (Q6_K), whole words in all: the
    /// pattern with each `d` finite.
    fn stream_rows(rows: usize, k: usize, sb: usize, salt: u32) -> Vec<u32> {
        rows_with_d(rows, k, (sb, sb - 2), salt)
    }

    /// [`stream_rows`] of super-blocks of `sb` bytes with their `d` at byte `d_at`.
    fn rows_with_d(rows: usize, k: usize, (sb, d_at): (usize, usize), salt: u32) -> Vec<u32> {
        let n_sb = k / 256;
        let mut w = fill_pattern(rows * sb * n_sb / 4);
        for v in &mut w {
            *v ^= salt;
        }
        for i in 0..rows * n_sb {
            // `sb` and `d_at` are even, so a `d` lies inside a word.
            let at = i * sb + d_at;
            let (i, shift) = (at / 4, (at % 4) * 8);
            w[i] = (w[i] & !(0xFFFF << shift)) | (f16_scale(w[i].rotate_left(7)) << shift);
        }
        w
    }

    /// `rows` MXFP4 rows of `k` values in the file's 17-byte blocks, whole words in all: the pattern with each block's
    /// scale byte in `2^-7 .. 2^0`.
    fn mxfp4_rows(rows: usize, k: usize, salt: u32) -> Vec<u32> {
        let blocks = rows * k / 32;
        let mut w = fill_pattern(17 * blocks / 4);
        for v in &mut w {
            *v ^= salt;
        }
        for at in (0..blocks).map(|b| 17 * b) {
            let (i, shift) = (at / 4, (at % 4) * 8);
            w[i] = (w[i] & !(0xFF << shift)) | ((120 + (w[i].rotate_left(5) & 7)) << shift);
        }
        w
    }

    /// `rows` Q6_K rows of `k` values (`k / 256` even): the pattern with each super-block's `d` finite.
    fn q6k_words(rows: usize, k: usize) -> Vec<u32> {
        stream_rows(rows, k, 210, 0)
    }

    /// The activation's `FEW_COLS` columns on the card, its q8_1 form at each width of [`FEW_MS`] and column by column.
    struct FewIn {
        x: Vec<DeviceBuffer<f32>>,
        by_m: Vec<Q8Act>,
        by_col: Vec<Q8Act>,
    }

    impl FewIn {
        /// Columns of `k` values each: `x[i]` is the first `FEW_MS[i]` columns, `col[c]` column `c`; a K-quant `k` (a
        /// multiple of 256) also gets the quantized forms.
        fn new(
            gpu: &Gpu,
            k: usize,
            quantize: bool,
        ) -> Result<(FewIn, Vec<DeviceBuffer<f32>>), GateError> {
            let stream = gpu.stream();
            let host = fill_pattern_f32(FEW_COLS * k);
            let x = FEW_MS
                .iter()
                .map(|&m| DeviceBuffer::from_host(stream, &host[..m * k]))
                .collect::<Result<Vec<_>, _>>()?;
            let col = (0..FEW_COLS)
                .map(|c| DeviceBuffer::from_host(stream, &host[c * k..(c + 1) * k]))
                .collect::<Result<Vec<_>, _>>()?;
            let (mut by_m, mut by_col) = (Vec::new(), Vec::new());
            if quantize {
                for (&m, xm) in FEW_MS.iter().zip(&x) {
                    let mut a = Q8Act::with_k(stream, m, k)?;
                    gpu.enqueue_quantize_q8_1(xm, &mut a)?;
                    by_m.push(a);
                }
                for xc in &col {
                    let mut a = Q8Act::with_k(stream, 1, k)?;
                    gpu.enqueue_quantize_q8_1(xc, &mut a)?;
                    by_col.push(a);
                }
                stream.synchronize()?;
            }
            Ok((FewIn { x, by_m, by_col }, col))
        }
    }

    /// The oracle of `rows` output rows: `one(stream, c, y)` launches the walk's one-column form on column `c`.
    fn few_oracle<'a>(
        rows: usize,
        one: impl Fn(&CudaStream, usize, &mut DeviceBuffer<f32>) -> Result<(), GpuError> + 'a,
    ) -> Oracle<'a> {
        Box::new(move |s| {
            let mut out = Vec::with_capacity(rows * FEW_COLS);
            for c in 0..FEW_COLS {
                let mut y = DeviceBuffer::<f32>::zeroed(s, rows)?;
                one(s, c, &mut y)?;
                s.synchronize()?;
                out.extend(y.to_host_vec(s)?.iter().map(|v| v.to_bits()));
            }
            Ok(out)
        })
    }

    /// The head's engine arm at `m` columns: `m` one-column launches, each into a buffer of its own as each verify row's
    /// head has, read back as the `m` columns.
    fn few_head_arm<'a>(
        gpu: &'a Gpu,
        ws: &'a [DeviceTensor<u32>],
        cols: &'a [Q8Act],
        (rows, m): (usize, usize),
    ) -> Result<Cand<'a>, GateError> {
        let scratch = std::rc::Rc::new(RefCell::new(
            (0..m)
                .map(|_| DeviceBuffer::<f32>::zeroed(gpu.stream(), rows))
                .collect::<Result<Vec<_>, _>>()?,
        ));
        let (run, read) = (scratch.clone(), scratch);
        let mut cand = Cand::new(
            ENG[FEW_MS.iter().position(|&x| x == m).unwrap_or(0)],
            Layout::Col,
            Box::new(move |s, c, _| {
                let mut ys = run.borrow_mut();
                for (j, y) in ys.iter_mut().enumerate() {
                    gpu.enqueue_gemv_q6k_on(s, &ws[c % ws.len()], &cols[j], y)?;
                }
                Ok(())
            }),
        );
        cand.cols = m;
        cand.readback = Some(Box::new(move |s, _| {
            let mut out = Vec::with_capacity(rows * m);
            for y in read.borrow().iter() {
                out.extend(y.to_host_vec(s)?);
            }
            Ok(out)
        }));
        Ok(cand)
    }

    /// The few-column probe: each group of [`FEW_GROUPS`] on one set of weights at one, two, four and eight columns.
    fn fewrow(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let stream = gpu.stream();
        let sink = gpu.unlabelled_sink();
        for (label, kind, rows, k) in FEW_GROUPS {
            let label = format!("fewrow_{label}");
            if !o.keeps(&label) {
                continue;
            }
            let n_sb = k / 256;
            let (inp, cols) = FewIn::new(gpu, k, !matches!(kind, Few::AttnQ8))?;
            let sel = DeviceBuffer::<u32>::from_host(stream, &[0u32; FEW_COLS])?;
            let upload = |words: &[u32], wpr: usize| -> Result<DeviceTensor<u32>, GpuError> {
                DeviceTensor::upload(stream, words, rows, wpr)
            };
            let (ek, q6) = (
                ExpertKernels::load(gpu.context())?,
                Q6kSelKernels::load(gpu.context(), gpu.fault_word())?,
            );
            let (ek, q6, sel, inp, cols) = (&ek, &q6, &sel, &inp, &cols);
            // The weights are declared before the arms built over them, so they drop after.
            let (gu, q4, q6w, q8w);
            let q8 = gpu.q8f32();
            let mut cands: Vec<Cand<'_>> = Vec::new();
            let (oracle, bytes, copies_n, walk): (Oracle<'_>, u64, usize, &str);
            match kind {
                Few::GateUp => {
                    let b = (2 * rows * 144 * n_sb) as u64;
                    let host = (
                        q4k_words(rows, k, 0x1111_1111),
                        q4k_words(rows, k, 0x2222_2222),
                    );
                    gu = (0..copies(b))
                        .map(|_| Ok((upload(&host.0, 36 * n_sb)?, upload(&host.1, 36 * n_sb)?)))
                        .collect::<Result<Vec<_>, GpuError>>()?;
                    let launch = move |s: &CudaStream,
                                       w: &(DeviceTensor<u32>, DeviceTensor<u32>),
                                       mi: Option<usize>,
                                       c: usize,
                                       y: &mut DeviceBuffer<f32>| {
                        let (act, n_slots) = match mi {
                            Some(i) => (&inp.by_m[i], FEW_MS[i]),
                            None => (&inp.by_col[c], 1),
                        };
                        ek.enqueue_gate_up(
                            s,
                            GateUpArgs {
                                wg: &w.0,
                                wu: &w.1,
                                act,
                                sel,
                                n_slots,
                                rows_per_expert: rows,
                                fault: sink,
                                h: y,
                            },
                        )
                    };
                    let g = &gu;
                    for (i, name) in ENG.into_iter().enumerate() {
                        let mut c = Cand::new(
                            name,
                            Layout::Col,
                            Box::new(move |s, n, y| launch(s, &g[n % g.len()], Some(i), 0, y)),
                        );
                        c.cols = FEW_MS[i];
                        c.base = if i == 0 { "" } else { ENG[0] };
                        cands.push(c);
                    }
                    oracle = few_oracle(rows, move |s, c, y| launch(s, &g[0], None, c, y));
                    (bytes, copies_n, walk) = (b, gu.len(), "sel_gate_up");
                }
                Few::DownQ4k | Few::DownQ6k => {
                    let is4 = matches!(kind, Few::DownQ4k);
                    let b = (rows * if is4 { 144 * n_sb } else { 210 * n_sb }) as u64;
                    if is4 {
                        let host = q4k_words(rows, k, 0x3333_3333);
                        q4 = (0..copies(b))
                            .map(|_| upload(&host, 36 * n_sb))
                            .collect::<Result<Vec<_>, _>>()?;
                        q6w = Vec::new();
                    } else {
                        let host = q6k_words(rows, k);
                        q6w = (0..copies(b))
                            .map(|_| upload(&host, 210 * n_sb / 4))
                            .collect::<Result<Vec<_>, _>>()?;
                        q4 = Vec::new();
                    }
                    let ws = if is4 { &q4 } else { &q6w };
                    // The engine's slot-a-column entry, and the plain m-column gemv beside it.
                    let sel_launch =
                        move |s: &CudaStream,
                              w: &DeviceTensor<u32>,
                              act: &Q8Act,
                              n: usize,
                              y: &mut DeviceBuffer<f32>| {
                            if is4 {
                                gpu.q4k_sel()
                                    .enqueue_gemv_q4k_sel(s, w, act, sel, n, rows, y)
                            } else {
                                q6.enqueue_gemv_q6k_sel(s, w, act, sel, n, rows, y)
                            }
                        };
                    let mcol_launch =
                        move |s: &CudaStream,
                              w: &DeviceTensor<u32>,
                              act: &Q8Act,
                              y: &mut DeviceBuffer<f32>| {
                            if is4 {
                                gpu.enqueue_gemv_q4k_on(s, w, act, y)
                            } else {
                                gpu.enqueue_gemv_q6k_on(s, w, act, y)
                            }
                        };
                    for i in 0..FEW_MS.len() {
                        let m = FEW_MS[i];
                        let mut c = Cand::new(
                            ENG[i],
                            Layout::Col,
                            Box::new(move |s, n, y| {
                                sel_launch(s, &ws[n % ws.len()], &inp.by_m[i], m, y)
                            }),
                        );
                        c.cols = m;
                        c.base = if i == 0 { "" } else { ENG[0] };
                        cands.push(c);
                    }
                    for i in 0..FEW_MS.len() {
                        let mut c = Cand::new(
                            MCOL[i],
                            Layout::Chunked,
                            Box::new(move |s, n, y| {
                                mcol_launch(s, &ws[n % ws.len()], &inp.by_m[i], y)
                            }),
                        );
                        c.cols = FEW_MS[i];
                        c.base = if i == 0 { "" } else { MCOL[0] };
                        cands.push(c);
                    }
                    oracle = few_oracle(rows, move |s, c, y| {
                        mcol_launch(s, &ws[0], &inp.by_col[c], y)
                    });
                    (bytes, copies_n, walk) = (
                        b,
                        ws.len(),
                        if is4 {
                            "sel_q4k_and_mcol"
                        } else {
                            "sel_q6k_and_mcol"
                        },
                    );
                }
                Few::HeadQ6k | Few::QkvQ6k => {
                    let b = (rows * 210 * n_sb) as u64;
                    let host = q6k_words(rows, k);
                    q6w = (0..copies(b))
                        .map(|_| upload(&host, 210 * n_sb / 4))
                        .collect::<Result<Vec<_>, _>>()?;
                    let ws = &q6w;
                    let head = matches!(kind, Few::HeadQ6k);
                    for i in 0..FEW_MS.len() {
                        let m = FEW_MS[i];
                        let mut c = if head {
                            few_head_arm(gpu, ws, &inp.by_col, (rows, m))?
                        } else {
                            let mut c = Cand::new(
                                ENG[i],
                                Layout::Chunked,
                                Box::new(move |s, n, y| {
                                    gpu.enqueue_gemv_q6k_on(s, &ws[n % ws.len()], &inp.by_m[i], y)
                                }),
                            );
                            c.cols = m;
                            c
                        };
                        c.base = if i == 0 { "" } else { ENG[0] };
                        cands.push(c);
                    }
                    if head {
                        for i in 0..FEW_MS.len() {
                            let mut c = Cand::new(
                                MCOL[i],
                                Layout::Chunked,
                                Box::new(move |s, n, y| {
                                    gpu.enqueue_gemv_q6k_on(s, &ws[n % ws.len()], &inp.by_m[i], y)
                                }),
                            );
                            c.cols = FEW_MS[i];
                            c.base = if i == 0 { "" } else { MCOL[0] };
                            cands.push(c);
                        }
                    }
                    oracle = few_oracle(rows, move |s, c, y| {
                        gpu.enqueue_gemv_q6k_on(s, &ws[0], &inp.by_col[c], y)
                    });
                    (bytes, copies_n, walk) = (
                        b,
                        ws.len(),
                        if head {
                            "one_column_launches_and_mcol"
                        } else {
                            "mcol"
                        },
                    );
                }
                Few::AttnQ8 => {
                    q8w = q8_planes(gpu, rows, k)?;
                    let ws = &q8w;
                    let b = (rows * (k + 2 * (k / 32))) as u64;
                    for i in 0..FEW_MS.len() {
                        let m = FEW_MS[i];
                        let mut c = Cand::new(
                            ENG[i],
                            Layout::Chunked,
                            Box::new(move |s, n, y| {
                                let w = &ws[n % ws.len()];
                                q8.enqueue_q8_0_gemv(s, &w.0, &w.1, &inp.x[i], m, y)
                            }),
                        );
                        c.cols = m;
                        c.base = if i == 0 { "" } else { ENG[0] };
                        cands.push(c);
                    }
                    oracle = few_oracle(rows, move |s, c, y| {
                        q8.enqueue_q8_0_gemv(s, &ws[0].0, &ws[0].1, &cols[c], 1, y)
                    });
                    (bytes, copies_n, walk) = (b, ws.len(), "mcol");
                }
            }
            let cfg = Cfg {
                label,
                family: "fewrow",
                fields: format!(
                    "shape={} rows={rows} k={k} experts=1 slots={FEW_COLS} ms=1,2,4,8 walk={walk}",
                    FEW_GROUPS
                        .iter()
                        .find(|g| g.2 == rows
                            && g.3 == k
                            && std::mem::discriminant(&g.1) == std::mem::discriminant(&kind))
                        .map_or("", |g| g.0),
                ),
                rows,
                m: FEW_COLS,
                copies: copies_n,
                bytes,
                rule: "-",
            };
            run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
        }
        Ok(())
    }

    /// The `moerun` stacks: experts, an expert's rows and values, a token's slots.
    const MOE_EXPERTS: usize = 512;
    const MOE_ROWS: usize = 1536;
    const MOE_K: usize = 1536;
    const MOE_SLOTS: usize = 16;
    /// The runs a `moerun` group times, in tokens, and the experts each token of a run picks that no token before it did:
    /// 26, 34, 42 and 66 distinct ones at two, three, four and eight tokens (0.81, 0.71, 0.66 and 0.52 of the slots).
    const MOE_MS: [usize; 5] = [1, 2, 3, 4, 8];
    const MOE_FRESH: [usize; 8] = [16, 10, 8, 8, 6, 6, 6, 6];
    /// Slot tables a graph cycles through, each over other experts.
    const MOE_TABLES: usize = 4;
    const MOE_SEL: [&str; 5] = ["sel_m1", "sel_m2", "sel_m3", "sel_m4", "sel_m8"];
    const MOE_COLS: [&str; 5] = ["cols_m1", "cols_m2", "cols_m3", "cols_m4", "cols_m8"];

    /// What a `moerun` group launches.
    #[derive(Clone, Copy, PartialEq)]
    enum Moe {
        GateUpQ4k,
        GateUpQ5k,
        GateUpMxfp4,
        DownQ4k,
        DownQ6k,
        DownMxfp4,
    }

    impl Moe {
        /// File bytes of a super-block.
        const fn sb(self) -> usize {
            match self {
                Moe::GateUpQ4k | Moe::DownQ4k => 144,
                Moe::GateUpQ5k => 176,
                Moe::GateUpMxfp4 | Moe::DownMxfp4 => 136,
                Moe::DownQ6k => 210,
            }
        }

        const fn is_down(self) -> bool {
            matches!(self, Moe::DownQ4k | Moe::DownQ6k | Moe::DownMxfp4)
        }
    }

    const MOE_GROUPS: [(&str, Moe); 6] = [
        ("q4k_gateup", Moe::GateUpQ4k),
        ("mxfp4_gateup", Moe::GateUpMxfp4),
        ("q5k_gateup", Moe::GateUpQ5k),
        ("q4k_down", Moe::DownQ4k),
        ("q6k_down", Moe::DownQ6k),
        ("mxfp4_down", Moe::DownMxfp4),
    ];

    /// The places of the `table`-th run of the widest of [`MOE_MS`], a token's slots distinct ([`MOE_FRESH`]).
    fn moe_places(table: usize) -> Vec<u32> {
        // 7 is coprime to the expert count, so the first 512 of these are distinct.
        let expert = |i: usize| ((table * MOE_EXPERTS / MOE_TABLES + 7 * i) % MOE_EXPERTS) as u32;
        let (mut out, mut seen) = (Vec::new(), 0usize);
        for fresh in MOE_FRESH {
            out.extend((0..MOE_SLOTS - fresh).map(|j| expert((3 * j) % seen)));
            out.extend((seen..seen + fresh).map(expert));
            seen += fresh;
        }
        out
    }

    /// The mixture layer's runs: each group of [`MOE_GROUPS`] at the widths of [`MOE_MS`].
    fn moerun(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let stream = gpu.stream();
        let sink = gpu.unlabelled_sink();
        let wide = MOE_MS[MOE_MS.len() - 1];
        for (what, kind) in MOE_GROUPS {
            let label = format!("moerun_{what}");
            if !o.keeps(&label) {
                continue;
            }
            let (kq, mx, q6) = (
                QuantSelKernels::load(gpu.context(), gpu.fault_word())?,
                Mxfp4SelKernels::load(gpu.context(), gpu.fault_word())?,
                Q6kSelKernels::load(gpu.context(), gpu.fault_word())?,
            );
            let (n_sb, rows) = (MOE_K / 256, MOE_EXPERTS * MOE_ROWS);
            let row_words = kind.sb() * n_sb / 4;
            let stack = |salt: u32| -> Result<DeviceTensor<u32>, GpuError> {
                let words = match kind {
                    Moe::GateUpQ4k | Moe::DownQ4k => q4k_words(rows, MOE_K, salt),
                    Moe::GateUpQ5k => q5k_words(rows * row_words, salt),
                    Moe::GateUpMxfp4 | Moe::DownMxfp4 => mxfp4_rows(rows, MOE_K, salt),
                    Moe::DownQ6k => stream_rows(rows, MOE_K, kind.sb(), salt),
                };
                DeviceTensor::upload(stream, &words, rows, row_words)
            };
            let wg = stack(0x1111_1111)?;
            let wu = if kind.is_down() {
                None
            } else {
                Some(stack(0x2222_2222)?)
            };
            let sel = (0..MOE_TABLES)
                .map(|t| DeviceBuffer::from_host(stream, &moe_places(t)))
                .collect::<Result<Vec<_>, _>>()?;
            // A gate·up reads a column a token, a down a column a slot.
            let act_cols = if kind.is_down() {
                wide * MOE_SLOTS
            } else {
                wide
            };
            let host = fill_pattern_f32(act_cols * MOE_K);
            let x = DeviceBuffer::from_host(stream, &host)?;
            let mut act = Q8Act::with_tier_cols(stream, act_cols, MOE_K)?;
            gpu.enqueue_quantize_q8_1_cols(&x, &mut act, act_cols, 0)?;
            // The one-token runs of the oracle: token `t`'s places and columns alone.
            let one = (0..wide)
                .map(|t| {
                    let places = &moe_places(0)[t * MOE_SLOTS..(t + 1) * MOE_SLOTS];
                    let per = act_cols / wide;
                    let x = DeviceBuffer::from_host(
                        stream,
                        &host[t * per * MOE_K..(t + 1) * per * MOE_K],
                    )?;
                    let mut a = Q8Act::with_tier_cols(stream, per, MOE_K)?;
                    gpu.enqueue_quantize_q8_1_cols(&x, &mut a, per, 0)?;
                    stream.synchronize()?;
                    Ok((DeviceBuffer::from_host(stream, places)?, a))
                })
                .collect::<Result<Vec<_>, GpuError>>()?;
            let (kq, mx, q6) = (&kq, &mx, &q6);
            let (wg, wu, sel, act) = (&wg, wu.as_ref(), &sel, &act);
            let launch = move |s: &CudaStream,
                               act: &Q8Act,
                               sel: &DeviceBuffer<u32>,
                               m: usize,
                               cols: bool,
                               y: &mut DeviceBuffer<f32>|
                  -> Result<(), GpuError> {
                let n_slots = m * MOE_SLOTS;
                if let Some(wu) = wu {
                    let a = GateUpAct {
                        wg,
                        wu,
                        act,
                        sel,
                        n_slots,
                        rows_per_expert: MOE_ROWS,
                        slots_per_col: MOE_SLOTS,
                        rule: Act::SiluMul,
                    };
                    return match (kind, cols) {
                        (Moe::GateUpQ4k, true) => kq.enqueue_gate_up_q4k_cols(s, &a, sink, y),
                        (Moe::GateUpQ4k, false) => kq.enqueue_gate_up_q4k(s, &a, sink, y),
                        (Moe::GateUpMxfp4, true) => mx.enqueue_gate_up_cols(s, &a, sink, y),
                        (Moe::GateUpMxfp4, false) => mx.enqueue_gate_up(s, &a, sink, y),
                        (_, true) => kq.enqueue_gate_up_q5k_cols(s, &a, sink, y),
                        (_, false) => kq.enqueue_gate_up_q5k(s, &a, sink, y),
                    };
                }
                let d = SelDown {
                    w: wg,
                    act,
                    sel,
                    n_slots,
                    rows_per_expert: MOE_ROWS,
                };
                match (kind, cols) {
                    (Moe::DownMxfp4, true) => mx.enqueue_down_cols(s, &d, sink, y),
                    (Moe::DownMxfp4, false) => mx.enqueue_down(s, &d, sink, y),
                    (Moe::DownQ4k, true) => kq.enqueue_gemv_q4k_cols(s, &d, sink, y),
                    (Moe::DownQ4k, false) => gpu
                        .q4k_sel()
                        .enqueue_gemv_q4k_sel(s, wg, act, sel, n_slots, MOE_ROWS, y),
                    (_, true) => {
                        q6.enqueue_gemv_q6k_sel_cols(s, wg, act, sel, n_slots, MOE_ROWS, y)
                    }
                    (_, false) => q6.enqueue_gemv_q6k_sel(s, wg, act, sel, n_slots, MOE_ROWS, y),
                }
            };
            let mut cands: Vec<Cand<'_>> = Vec::new();
            for (names, cols) in [(MOE_SEL, false), (MOE_COLS, true)] {
                for (i, m) in MOE_MS.into_iter().enumerate() {
                    let mut c = Cand::new(
                        names[i],
                        Layout::Col,
                        Box::new(move |s, n, y| launch(s, act, &sel[n % MOE_TABLES], m, cols, y)),
                    );
                    c.cols = m * MOE_SLOTS;
                    c.base = if i == 0 { "" } else { names[0] };
                    cands.push(c);
                }
            }
            let one = &one;
            let oracle: Oracle<'_> = Box::new(move |s| {
                let mut out = Vec::with_capacity(wide * MOE_SLOTS * MOE_ROWS);
                for (sel, act) in one {
                    let mut y = DeviceBuffer::<f32>::zeroed(s, MOE_SLOTS * MOE_ROWS)?;
                    launch(s, act, sel, 1, false, &mut y)?;
                    s.synchronize()?;
                    out.extend(y.to_host_vec(s)?.iter().map(|v| v.to_bits()));
                }
                Ok(out)
            });
            let halves = if kind.is_down() { 1 } else { 2 };
            let cfg = Cfg {
                label,
                family: "moerun",
                fields: format!(
                    "shape={what} rows={MOE_ROWS} k={MOE_K} experts={MOE_EXPERTS} slots={MOE_SLOTS} ms=1,2,3,4,8 \
                     distinct=16,26,34,42,66"
                ),
                rows: MOE_ROWS,
                m: wide * MOE_SLOTS,
                copies: MOE_TABLES,
                bytes: (halves * MOE_SLOTS * MOE_ROWS * kind.sb() * n_sb) as u64,
                rule: "-",
            };
            run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
        }
        Ok(())
    }

    const DENSE_MS: [usize; 6] = [1, 2, 3, 4, 6, 8];
    const DENSE_ENG: [&str; 6] = ["eng_m1", "eng_m2", "eng_m3", "eng_m4", "eng_m6", "eng_m8"];
    const DENSE_ONCE: [&str; 6] = [
        "once_m1", "once_m2", "once_m3", "once_m4", "once_m6", "once_m8",
    ];
    /// `(shape, rows, k)`: Hy4.1's output gate and output projection of a 64-head layer.
    const DENSE_SHAPES: [(&str, usize, usize); 2] = [("gate", 16_384, 3072), ("out", 3072, 16_384)];
    const DENSE_TYPES: [&str; 4] = ["q8_0", "q6k", "q5k", "q4k"];

    /// A dense matrix against a few rows at once, by type: the engine's launch at each width (`eng_m<m>`: a site's
    /// several-column gemv) and, for Q5_K, the entry that reads the matrix once for all of them (`once_m<m>`; the
    /// engine's is the down over the matrix as one expert, a slot a column).
    fn densecols(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let stream = gpu.stream();
        let (q8, sink) = (gpu.q8f32(), gpu.unlabelled_sink());
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word())?;
        let sel = DeviceBuffer::<u32>::from_host(stream, &[0u32; FEW_COLS])?;
        let (kq, sel) = (&kq, &sel);
        for (shape, rows, k) in DENSE_SHAPES {
            let n_sb = k / 256;
            let host = fill_pattern_f32(FEW_COLS * k);
            let x = DeviceBuffer::from_host(stream, &host)?;
            let (mut by_m, mut by_col, mut cols) = (Vec::new(), Vec::new(), Vec::new());
            for m in DENSE_MS {
                let mut a = Q8Act::with_k(stream, m, k)?;
                gpu.enqueue_quantize_q8_1(&x, &mut a)?;
                by_m.push(a);
            }
            for c in 0..FEW_COLS {
                let xc = DeviceBuffer::from_host(stream, &host[c * k..(c + 1) * k])?;
                let mut a = Q8Act::with_k(stream, 1, k)?;
                gpu.enqueue_quantize_q8_1(&xc, &mut a)?;
                by_col.push(a);
                cols.push(xc);
            }
            stream.synchronize()?;
            let (x, by_m, by_col, cols) = (&x, &by_m, &by_col, &cols);
            for ty in DENSE_TYPES {
                let label = format!("dense_{ty}_{shape}");
                if !o.keeps(&label) {
                    continue;
                }
                let (planes, words, row_bytes) = match ty {
                    "q8_0" => (q8_planes(gpu, rows, k)?, Vec::new(), k + 2 * (k / 32)),
                    _ => {
                        let (host, sb) = match ty {
                            "q6k" => (q6k_words(rows, k), 210),
                            "q5k" => (q5k_words(rows * 44 * n_sb, 0), 176),
                            _ => (q4k_words(rows, k, 0), 144),
                        };
                        let ws = (0..copies((rows * sb * n_sb) as u64))
                            .map(|_| DeviceTensor::upload(stream, &host, rows, sb * n_sb / 4))
                            .collect::<Result<Vec<_>, _>>()?;
                        (Vec::new(), ws, sb * n_sb)
                    }
                };
                let (planes, words) = (&planes, &words);
                let launch = move |s: &CudaStream,
                                   n: usize,
                                   (m, act, x): (usize, &Q8Act, &DeviceBuffer<f32>),
                                   once: bool,
                                   y: &mut DeviceBuffer<f32>|
                      -> Result<(), GpuError> {
                    if ty == "q8_0" {
                        let (qs, d) = &planes[n % planes.len()];
                        if m == 1 {
                            return q8.enqueue_q8_0_gemv(s, qs, d, x, 1, y);
                        }
                        let out = GemvOut::TokenMajor;
                        let a = Q8_0GemvMcolArgs {
                            qs,
                            d,
                            x,
                            m,
                            out,
                            y,
                        };
                        return q8.enqueue_q8_0_gemv_mcol(s, a);
                    }
                    let w = &words[n % words.len()];
                    match ty {
                        "q6k" => gpu.enqueue_gemv_q6k_on(s, w, act, y),
                        "q4k" => gpu.enqueue_gemv_q4k_on(s, w, act, y),
                        _ if once => kq.enqueue_gemv_q5k_mcol(s, w, act, y),
                        _ => {
                            let d = SelDown {
                                w,
                                act,
                                sel,
                                n_slots: m,
                                rows_per_expert: rows,
                            };
                            kq.enqueue_gemv_q5k_sel(s, &d, sink, y)
                        }
                    }
                };
                let layout = match ty {
                    "q6k" | "q4k" => Layout::Chunked,
                    _ => Layout::Col,
                };
                let mut cands: Vec<Cand<'_>> = Vec::new();
                for (names, once) in [(DENSE_ENG, false), (DENSE_ONCE, true)] {
                    if once && ty != "q5k" {
                        continue;
                    }
                    for (i, m) in DENSE_MS.into_iter().enumerate() {
                        let mut c = Cand::new(
                            names[i],
                            layout,
                            Box::new(move |s, n, y| launch(s, n, (m, &by_m[i], x), once, y)),
                        );
                        c.cols = m;
                        c.base = if i == 0 { "" } else { names[0] };
                        cands.push(c);
                    }
                }
                let oracle = few_oracle(rows, move |s, c, y| {
                    launch(s, 0, (1, &by_col[c], &cols[c]), false, y)
                });
                let cfg = Cfg {
                    label,
                    family: "densecols",
                    fields: format!("shape={shape} type={ty} rows={rows} k={k} ms=1,2,3,4,6,8"),
                    rows,
                    m: FEW_COLS,
                    copies: planes.len().max(words.len()),
                    bytes: (rows * row_bytes) as u64,
                    rule: "-",
                };
                run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
            }
        }
        Ok(())
    }

    /// `(rows, k)` of a 35B mixture's dense sites: the delta and attention outputs, the output gates and the joined inputs.
    const BESIDE_SHAPES: [(usize, usize); 3] = [(2048, 4096), (4096, 2048), (8192, 2048)];
    const BESIDE_TYPES: [(&str, GgmlType); 4] = [
        ("q5k", GgmlType::Q5_K),
        ("iq4xs", GgmlType::IQ4_XS),
        ("q4k", GgmlType::Q4_K),
        ("q6k", GgmlType::Q6_K),
    ];

    /// `rows` IQ4_XS rows of `k` values: the pattern with each super-block's `d` finite.
    fn iq4xs_words(rows: usize, k: usize) -> Vec<u32> {
        let mut w = fill_pattern(rows * 34 * (k / 256));
        for v in w.iter_mut().step_by(34) {
            *v = (*v & 0xFFFF_0000) | f16_scale(*v);
        }
        w
    }

    /// A dense matrix against eight rows one after another and side by side, and against four side by side (module doc).
    fn beside(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word())?;
        let sides = Cols4Kernels::load(gpu.context())?;
        let one = DeviceBuffer::<u32>::from_host(stream, &[0u32; FEW_COLS])?;
        let (kq, sides, one) = (&kq, &sides, &one);
        for (rows, k) in BESIDE_SHAPES {
            let host = fill_pattern_f32(FEW_COLS * k);
            let x = DeviceBuffer::from_host(stream, &host)?;
            let mut after = Q8Act::with_k(stream, FEW_COLS, k)?;
            gpu.enqueue_quantize_q8_1(&x, &mut after)?;
            let by_col = (0..FEW_COLS)
                .map(|c| {
                    let xc = DeviceBuffer::from_host(stream, &host[c * k..(c + 1) * k])?;
                    let mut a = Q8Act::with_k(stream, 1, k)?;
                    gpu.enqueue_quantize_q8_1(&xc, &mut a)?;
                    stream.synchronize()?;
                    Ok(a)
                })
                .collect::<Result<Vec<_>, GpuError>>()?;
            let side = |m: usize| {
                let mut a = Q8Cols::new(stream, k, m)?;
                sides.enqueue_quantize(stream, &x, m, &mut a, sink)?;
                Ok::<_, GpuError>(a)
            };
            let (four, eight) = (side(cols4::COLS)?, side(cols4::MOST_COLS)?);
            stream.synchronize()?;
            let (after, by_col, four, eight) = (&after, &by_col, &four, &eight);
            for (name, ty) in BESIDE_TYPES {
                let label = format!("beside_{name}_{rows}x{k}");
                if !o.keeps(&label) {
                    continue;
                }
                let host = match ty {
                    GgmlType::Q5_K => q5k_words(rows * 44 * (k / 256), 0),
                    GgmlType::IQ4_XS => iq4xs_words(rows, k),
                    GgmlType::Q4_K => q4k_words(rows, k, 0),
                    _ => q6k_words(rows, k),
                };
                let bytes = (4 * host.len()) as u64;
                let ws = (0..copies(bytes))
                    .map(|_| DeviceTensor::upload(stream, &host, rows, host.len() / rows))
                    .collect::<Result<Vec<_>, _>>()?;
                let ws = &ws;
                let launch =
                    move |s: &CudaStream, n: usize, act: &Q8Act, y: &mut DeviceBuffer<f32>| {
                        let w = &ws[n % ws.len()];
                        match ty {
                            GgmlType::Q4_K => gpu.enqueue_gemv_q4k_on(s, w, act, y),
                            GgmlType::Q6_K => gpu.enqueue_gemv_q6k_on(s, w, act, y),
                            _ => kq.enqueue_gemv_one_expert(s, ty, (w, act, one), sink, y),
                        }
                    };
                let after_layout = match ty {
                    GgmlType::Q4_K | GgmlType::Q6_K => Layout::Chunked,
                    _ => Layout::Col,
                };
                let mut few = Cand::new(
                    "four_m4",
                    Layout::Col,
                    Box::new(move |s, n, y| sides.enqueue(s, ty, (&ws[n % ws.len()], four), y)),
                );
                few.cols = cols4::COLS;
                let cands = [
                    Cand::new(
                        "after_m8",
                        after_layout,
                        Box::new(move |s, n, y| launch(s, n, after, y)),
                    ),
                    Cand::new(
                        "side_m8",
                        Layout::Col,
                        Box::new(move |s, n, y| {
                            sides.enqueue(s, ty, (&ws[n % ws.len()], eight), y)
                        }),
                    ),
                    few,
                ];
                let oracle = few_oracle(rows, move |s, c, y| launch(s, 0, &by_col[c], y));
                let cfg = Cfg {
                    label,
                    family: "densecols",
                    fields: format!("shape={rows}x{k} type={name} rows={rows} k={k} ms=8,4"),
                    rows,
                    m: FEW_COLS,
                    copies: ws.len(),
                    bytes,
                    rule: "-",
                };
                run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
            }
        }
        Ok(())
    }

    /// `(rows, k)` of a 27B's dense feed-forward block: its gate or its up, and its down.
    const FFN_SHAPES: [(usize, usize); 2] = [(17_408, 5_120), (5_120, 17_408)];
    /// The types, each with its super-block's bytes, which begin with the `d`.
    const FFN_TYPES: [(&str, GgmlType, usize); 2] = [
        ("iq3_xxs", GgmlType::IQ3_XXS, 98),
        ("iq2_xs", GgmlType::IQ2_XS, 74),
    ];
    const FFN_MS: [usize; 2] = [2, 4];
    /// The forms of [`ffncols`] at each width of [`FFN_MS`], in the order its candidates stand behind `one_m1`.
    const FFN_FORMS: [[&str; 3]; 2] = [
        ["after_m2", "side_m2", "tile_m2"],
        ["after_m4", "side_m4", "tile_m4"],
    ];
    /// How far the tile's rows may lie from the q8_1 launches', rms: a q8_1 row of values spread evenly is 0.4 % off its
    /// values and the tile's three BF16 roundings under 0.6 %, where a row read wrong is off by its whole length.
    const TILE_BAND: f64 = 3e-2;

    /// A 27B's feed-forward matrices against one row, and against two and four in each form a pass may read them in
    /// (module doc).
    fn ffncols(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let kq = QuantSelKernels::load(gpu.context(), gpu.fault_word())?;
        let sides = Cols4Kernels::load(gpu.context())?;
        let tile = RawA16Kernels::load(gpu.context())?;
        let one = DeviceBuffer::<u32>::from_host(stream, &[0u32; FEW_COLS])?;
        let (kq, sides, tile, one) = (&kq, &sides, &tile, &one);
        for (name, ty, sb) in FFN_TYPES {
            // A layer's mean µs in each candidate: the gate and the up, then the down.
            let mut layer: Vec<f64> = Vec::new();
            for ((rows, k), a_layer) in FFN_SHAPES.into_iter().zip([2.0, 1.0]) {
                let label = format!("ffncols_{name}_{rows}x{k}");
                if !o.keeps(&label) {
                    continue;
                }
                let host = fill_pattern_f32(FEW_COLS * k);
                let x = DeviceBuffer::from_host(stream, &host)?;
                let form = |m: usize| {
                    let mut after = Q8Act::with_k(stream, m, k)?;
                    gpu.enqueue_quantize_q8_1(&x, &mut after)?;
                    let mut side = Q8Cols::new(stream, k, cols4::COLS)?;
                    sides.enqueue_quantize(stream, &x, m, &mut side, sink)?;
                    let mut pairs = DeviceBuffer::<f32>::zeroed(stream, m * k / 2)?;
                    gpu.elem()
                        .enqueue_to_bf16_pairs(stream, &x, m * k, sink, &mut pairs)?;
                    Ok::<_, GpuError>((after, side, pairs))
                };
                let forms = FFN_MS.map(form);
                let forms = forms.into_iter().collect::<Result<Vec<_>, _>>()?;
                let by_col = (0..FEW_COLS)
                    .map(|c| {
                        let xc = DeviceBuffer::from_host(stream, &host[c * k..(c + 1) * k])?;
                        let mut a = Q8Act::with_k(stream, 1, k)?;
                        gpu.enqueue_quantize_q8_1(&xc, &mut a)?;
                        stream.synchronize()?;
                        Ok(a)
                    })
                    .collect::<Result<Vec<_>, GpuError>>()?;
                stream.synchronize()?;
                let words = rows_with_d(rows, k, (sb, 0), 0);
                let bytes = (4 * words.len()) as u64;
                let ws = (0..copies(bytes))
                    .map(|_| DeviceTensor::upload(stream, &words, rows, words.len() / rows))
                    .collect::<Result<Vec<_>, _>>()?;
                let (ws, by_col) = (&ws, &by_col);
                let after = move |s: &CudaStream, n: usize, act: &Q8Act, y: &mut _| {
                    kq.enqueue_gemv_one_expert(s, ty, (&ws[n % ws.len()], act, one), sink, y)
                };
                let step: Enq<'_> = Box::new(move |s, n, y| after(s, n, &by_col[0], y));
                let mut cands = vec![Cand::new("one_m1", Layout::Col, step)];
                cands[0].cols = 1;
                for ((m, names), (act, side, pairs)) in
                    FFN_MS.into_iter().zip(FFN_FORMS).zip(&forms)
                {
                    let launches: [Enq<'_>; 3] = [
                        Box::new(move |s, n, y| after(s, n, act, y)),
                        Box::new(move |s, n, y| sides.enqueue(s, ty, (&ws[n % ws.len()], side), y)),
                        Box::new(move |s, n, y| {
                            let w = (ty, &ws[n % ws.len()]);
                            tile.enqueue(s, w, pairs, (m, k), A16Order::TokenMajor, y)
                        }),
                    ];
                    for (j, (name, enq)) in names.into_iter().zip(launches).enumerate() {
                        let mut c = Cand::new(name, Layout::Col, enq);
                        c.cols = m;
                        c.base = "one_m1";
                        c.within = (j == 2).then_some(TILE_BAND);
                        cands.push(c);
                    }
                }
                let oracle = few_oracle(rows, move |s, c, y| after(s, 0, &by_col[c], y));
                let cfg = Cfg {
                    label,
                    family: "densecols",
                    fields: format!("shape={rows}x{k} type={name} rows={rows} k={k} ms=1,2,4"),
                    rows,
                    m: FEW_COLS,
                    copies: ws.len(),
                    bytes,
                    rule: "-",
                };
                let us = run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
                layer.resize(us.len(), 0.0);
                for (sum, us) in layer.iter_mut().zip(us) {
                    *sum += a_layer * us;
                }
            }
            // Both shapes timed, or no layer to sum.
            if layer.is_empty()
                || !FFN_SHAPES
                    .iter()
                    .all(|(r, k)| o.keeps(&format!("ffncols_{name}_{r}x{k}")))
            {
                continue;
            }
            for (i, m) in FFN_MS.into_iter().enumerate() {
                let (step, forms) = (layer[0], &layer[1 + 3 * i..4 + 3 * i]);
                let [after, side, tile] = [forms[0], forms[1], forms[2]];
                println!(
                    "kcal ffn type={name} m={m} one_us={step:.2} after_us={after:.2} side_us={side:.2} tile_us={tile:.2} \
                     side_over_one={:.3} side_over_tile={:.3} side_over_after={:.3}",
                    side / step,
                    side / tile,
                    side / after,
                );
            }
        }
        Ok(())
    }

    /// A model's hyper-connection mixes as [`hcmix`] runs them.
    struct MixModel {
        name: &'static str,
        rank: usize,
        hidden: usize,
        /// Q8_0 planes, on the narrow arm; BF16 words, on the f32 one, otherwise.
        q8_0: bool,
        /// Mixes a pass.
        mixes: f64,
    }

    const MIX_MODELS: [MixModel; 2] = [
        MixModel {
            name: "qwen4",
            rank: 256,
            hidden: 2048,
            q8_0: true,
            mixes: 80.0,
        },
        MixModel {
            name: "fnext",
            rank: 320,
            hidden: 2560,
            q8_0: false,
            mixes: 96.0,
        },
    ];
    const MIX_FORMS: [(&str, MixForm); 2] =
        [("behind", MixForm::Behind), ("ahead", MixForm::Ahead)];
    /// Rows of a pass, and whether its mixes read their weights from memory or, one copy over and over, from L2.
    const MIX_ROWS: [(usize, bool); 8] = [
        (1, true),
        (2, true),
        (3, true),
        (4, true),
        (6, true),
        (8, true),
        (2, false),
        (4, false),
    ];

    /// A down or an up on the card.
    enum MixMatrix {
        Q8_0(DeviceTensor<u32>, DeviceTensor<u16>),
        Bf16(DeviceTensor<u32>),
    }

    impl MixMatrix {
        fn of(&self) -> HcMatrix<'_> {
            match self {
                MixMatrix::Q8_0(qs, d) => HcMatrix::Q8_0 { qs, d },
                MixMatrix::Bf16(w) => HcMatrix::Bf16(w),
            }
        }
    }

    /// Two matrices of a mix and its inject rows: one copy of its weights.
    struct MixSite {
        down: MixMatrix,
        up: MixMatrix,
        inject: DeviceTensor<f32>,
    }

    impl MixSite {
        /// The int8 copy of the down and the inject, at place `at` of `arm`: two launches.
        fn write_int8(&self, gpu: &Gpu, arm: &mut Int8Arm, at: usize) -> Result<(), GpuError> {
            let MixMatrix::Bf16(down) = &self.down else {
                return Err(GpuError::state("MixSite::write_int8", "a BF16 down"));
            };
            let of = [ValueRows::Bf16(down), ValueRows::F32(&self.inject)];
            arm.write_values(gpu, at, &of)
        }
    }

    /// What an arm's mixes write, its own: a combine adds to the streams in place.
    struct MixState {
        res: DeviceBuffer<f32>,
        scratch: HcScratch,
        pairs: HcPairs,
        mixed: DeviceBuffer<f32>,
    }

    /// `n` values in -1.0..1.0, another run of them a `salt`.
    fn mix_noise(n: usize, salt: usize) -> Vec<f32> {
        fill_pattern_f32(n + salt).split_off(salt)
    }

    /// The host words of a `rows` by `k` matrix, which a copy of it is uploaded from.
    enum MixWords {
        Q8_0(Vec<u32>, Vec<u16>),
        Bf16(Vec<u32>),
    }

    impl MixWords {
        /// Values whose products leave the silu and the gates off their flat ends: codes at scales of 2^-12 to 2^-10, or BF16
        /// values below 0.05.
        fn new(q8_0: bool, rows: usize, k: usize, salt: usize) -> MixWords {
            if q8_0 {
                let codes = fill_pattern(rows * k / 4 + salt).split_off(salt);
                let scales = fill_pattern(rows * k / 32 + salt).split_off(salt);
                let half = |w: u32| ((3 + w % 3) << 10 | (w >> 8) & 0x3ff) as u16;
                MixWords::Q8_0(codes, scales.into_iter().map(half).collect())
            } else {
                let high = |v: f32| (v * 0.05).to_bits() >> 16;
                let values = mix_noise(rows * k, salt);
                let (pairs, _) = values.as_chunks::<2>();
                MixWords::Bf16(
                    pairs
                        .iter()
                        .map(|p| high(p[0]) | high(p[1]) << 16)
                        .collect(),
                )
            }
        }

        fn upload(&self, s: &CudaStream, rows: usize, k: usize) -> Result<MixMatrix, GpuError> {
            Ok(match self {
                MixWords::Q8_0(qs, d) => MixMatrix::Q8_0(
                    DeviceTensor::upload(s, qs, rows, k / 4)?,
                    DeviceTensor::upload(s, d, rows, k / 32)?,
                ),
                MixWords::Bf16(w) => MixMatrix::Bf16(DeviceTensor::upload(s, w, rows, k / 2)?),
            })
        }
    }

    /// One hyper-connection mix in the engine's form and in the ones whose weights are on their way before the launch ahead
    /// has ended (module doc).
    fn hcmix(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let label = |name: &str, (m, cold): (usize, bool)| {
            format!("hcmix_{name}_m{m}{}", if cold { "" } else { "_warm" })
        };
        let kept = |model: &MixModel| MIX_ROWS.iter().any(|&r| o.keeps(&label(model.name, r)));
        if !MIX_MODELS.iter().any(kept) {
            return Ok(());
        }
        let gated = HcGatedKernels::load(gpu.context())?;
        let narrow = HcNarrowKernels::load(gpu.context())?;
        let (gated, narrow) = (&gated, &narrow);
        for model in MIX_MODELS.iter().filter(|m| kept(m)) {
            let (rank, hidden, wide) = (model.rank, model.hidden, STREAMS * model.hidden);
            let geo = Geometry::new(STREAMS as u32, rank as u32, hidden as u32)
                .map_err(|e| format!("bench_picks: {}: {e}", model.name))?;
            let down = MixWords::new(model.q8_0, rank, wide, 1);
            let up = MixWords::new(model.q8_0, wide, rank, 7);
            let inject: Vec<f32> = (mix_noise(STREAMS * wide, 13).iter())
                .map(|v| v * 0.02)
                .collect();
            let matrix = if model.q8_0 {
                rank * wide + rank * wide / 16
            } else {
                2 * rank * wide
            };
            let bytes = (2 * matrix + 4 * inject.len()) as u64;
            let sites = (0..copies(bytes))
                .map(|_| {
                    Ok(MixSite {
                        down: down.upload(stream, rank, wide)?,
                        up: up.upload(stream, wide, rank)?,
                        inject: DeviceTensor::upload(stream, &inject, STREAMS, wide)?,
                    })
                })
                .collect::<Result<Vec<_>, GpuError>>()?;
            let gains: Vec<f32> = mix_noise(wide, 3).iter().map(|v| 1.0 + 0.1 * v).collect();
            let gamma = DeviceBuffer::from_host(stream, &gains)?;
            // Column `c` on of the streams, the first combine's weights and the sub-layer's output.
            let (starts, firsts, outs) = (
                mix_noise(MAX_COLS * wide, 23),
                mix_noise(MAX_COLS * STREAMS, 29),
                mix_noise(MAX_COLS * hidden, 19),
            );
            let from = |c: usize| -> Result<_, GpuError> {
                let mut scratch = HcScratch::new(stream, geo)?;
                scratch.wgt = DeviceBuffer::from_host(stream, &firsts[c * STREAMS..])?;
                let state = MixState {
                    res: DeviceBuffer::from_host(stream, &starts[c * wide..])?,
                    scratch,
                    pairs: HcPairs::new(stream, geo, MAX_COLS)?,
                    mixed: DeviceBuffer::zeroed(stream, MAX_COLS * hidden / 2)?,
                };
                let out = DeviceBuffer::from_host(stream, &outs[c * hidden..])?;
                Ok((RefCell::new(state), out))
            };
            let (sites, gamma, from) = (&sites, &gamma, &from);
            // The combine alone, then weight copy `n`'s mix over `m` columns in the form `form`.
            let mix = move |s: &CudaStream,
                            form: MixForm,
                            (n, m): (usize, usize),
                            (state, out): &(RefCell<MixState>, DeviceBuffer<f32>),
                            y: &mut DeviceBuffer<f32>| {
                let st = &mut *state.borrow_mut();
                let site = &sites[n % sites.len()];
                gated.enqueue_combine(s, &mut st.res, out, m, sink, &st.scratch)?;
                let a = MixArgs {
                    res: &mut st.res,
                    before: Before::Combine { y: out },
                    w: SiteWeights {
                        gamma,
                        down: site.down.of(),
                        up: site.up.of(),
                        inject: Some(&site.inject),
                    },
                    eps: 1e-6,
                    m,
                    fault: sink,
                    scratch: &mut st.scratch,
                    mixed: y,
                };
                if model.q8_0 {
                    narrow.enqueue_mix_in(s, form, a, &mut st.pairs, &mut st.mixed)
                } else {
                    gated.enqueue_mix_in(s, form, a)
                }
            };
            for (m, cold) in MIX_ROWS {
                let label = label(model.name, (m, cold));
                if !o.keeps(&label) {
                    continue;
                }
                let states = [from(0)?, from(0)?];
                let cands: Vec<Cand<'_>> = (MIX_FORMS.iter().zip(&states))
                    .map(|(&(name, form), state)| {
                        let enq: Enq<'_> = Box::new(move |s, n, y| mix(s, form, (n, m), state, y));
                        Cand::new(name, Layout::Col, enq)
                    })
                    .collect();
                // Each column mixed alone, behind its norm.
                let oracle: Oracle<'_> = Box::new(move |s| {
                    let mut want = Vec::with_capacity(m * hidden);
                    for c in 0..m {
                        let mut y = DeviceBuffer::<f32>::zeroed(s, hidden)?;
                        mix(s, MixForm::Behind, (0, 1), &from(c)?, &mut y)?;
                        s.synchronize()?;
                        want.extend(y.to_host_vec(s)?.iter().map(|v| v.to_bits()));
                    }
                    Ok(want)
                });
                let cfg = Cfg {
                    label,
                    family: "hcmix",
                    fields: format!(
                        "model={} rank={rank} hidden={hidden} type={}",
                        model.name,
                        if model.q8_0 { "q8_0" } else { "bf16" }
                    ),
                    rows: hidden,
                    m,
                    copies: if cold { sites.len() } else { 1 },
                    bytes,
                    rule: "behind",
                };
                let us = run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
                let [behind, ahead] = us[..] else {
                    continue;
                };
                let saved = behind - ahead;
                println!(
                    "kcal hcmix model={} m={m} weights={} behind_us={behind:.2} ahead_saved_us={saved:.2} \
                     ahead_saved_pass_us={:.0}",
                    model.name,
                    if cold { "memory" } else { "l2" },
                    saved * model.mixes
                );
            }
        }
        Ok(())
    }

    /// Columns of the wide mix's arms: a ubatch's, a 39k prompt's last unit, and down to one.
    const WIDE_MIX_COLS: [usize; 11] = [4096, 2107, 1536, 1024, 512, 256, 64, 17, 8, 4, 1];
    /// The `hcwide` arms' names, in [`down_forms`]' order.
    const DOWN_ARMS: [&str; 3] = ["parts", "fine", "uncut"];

    /// The forms of the wide down the `hcwide` arms run: the engine's parts in each tile, and the uncut row.
    fn down_forms(geo: Geometry) -> [DownForm; 3] {
        let parts = down_parts(geo);
        [
            (parts, DownTile::Whole),
            (parts, DownTile::Fine),
            (1, DownTile::Fine),
        ]
        .map(|(parts, tile)| DownForm { parts, tile })
    }

    /// The columns a prompt unit reads int8 copies from (`gemm::TWIN_ROWS`).
    const INT8_FROM: usize = 128;

    /// The largest slope of `silu`.
    const SILU_SLOPE: f64 = 1.1;

    /// Holds the down's dots over the BF16 words a mix left in `scratch`, in each of [`down_forms`], to the bound of its
    /// parts (`rounding::check_mma_sums`) on the first and the last nine of `m` columns, `rows` the host's BF16 values of
    /// the down and the inject. Returns how far the F32 bottlenecks of a cut and an uncut row may then lie apart, the rms of
    /// the distance over
    /// the rms of the values, and behind it how far one of int8 dots may ([`int8_band`]): `lo = silu(dot / 4)`, so a distance of two dots, at most the sum of their bounds, passes on
    /// [`SILU_SLOPE`]` / 4` of itself, beside which the silu's own f32 rounding is nothing.
    fn hcwide_sums(
        stream: &CudaStream,
        hcw: &HcWideKernels,
        scratch: &mut HcWideScratch,
        site: &MixSite,
        rows: &[Vec<f32>],
        (geo, label, m): (Geometry, &str, usize),
    ) -> Result<[f64; 2], GateError> {
        let (wide, n_rows) = (geo.wide(), rows.len());
        let cols: Vec<usize> = (0..m).filter(|&c| c < 9 || c + 9 >= m).collect();
        let words = Window::<u32>::of(&scratch.xn, 0, m * wide / 2)?.to_host_vec(stream)?;
        let xn: Vec<f32> = (cols.iter())
            .flat_map(|&c| &words[c * wide / 2..(c + 1) * wide / 2])
            .flat_map(|&w| [f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000)])
            .collect();
        let MixMatrix::Bf16(down) = &site.down else {
            return Err("bench_picks: hcwide: the down is no BF16 matrix".into());
        };
        for form in down_forms(geo) {
            let DownForm { parts, tile } = form;
            let d = DownArgs {
                down,
                inject: Some(&site.inject),
                m,
                form,
            };
            hcw.enqueue_down(stream, d, scratch)?;
            let cells = m * n_rows;
            let got = Window::<f32>::of(&scratch.g, 0, parts * cells)?.to_host_vec(stream)?;
            // The glue's sum: the parts in their order.
            let dot = |at: usize| (1..parts).fold(got[at], |sum, p| sum + got[p * cells + at]);
            let dots: Vec<f32> = (cols.iter())
                .flat_map(|&c| (c * n_rows..(c + 1) * n_rows).map(dot))
                .collect();
            if !check_mma_sums(label, (&dots, &xn, wide), rows, parts) {
                return Err(format!(
                    "bench_picks: {label}: a dot of the down in {parts} part(s), {tile:?} blocks, lies past its own bound"
                )
                .into());
            }
        }
        let (mut off2, mut lo2) = (0.0f64, 0.0f64);
        for x in xn.chunks_exact(wide) {
            for w in &rows[..geo.r()] {
                let [(dot, a), (_, b)] =
                    [1, down_parts(geo)].map(|parts| mma_dot_parts(w, x, parts));
                off2 += (a + b).powi(2);
                lo2 += f64::from(silu(dot as f32 / STREAMS as f32)).powi(2);
            }
        }
        let cut = SILU_SLOPE / STREAMS as f64 * (off2 / lo2).sqrt();
        Ok([cut, cut + int8_band(rows, &xn, (geo, lo2))])
    }

    /// How far the bottleneck of int8 dots may lie from the exact ones' over the columns `xn`, as [`hcwide_sums`] measures
    /// it, `lo2` the sum of the exact bottlenecks' squares: one and a half times the spread the two roundings give the dots
    /// ([`int8_sigma`]), which [`SILU_SLOPE`]` / 4` of passes.
    fn int8_band(rows: &[Vec<f32>], xn: &[f32], (geo, lo2): (Geometry, f64)) -> f64 {
        let rows: Vec<_> = rows[..geo.r()].iter().map(|w| int8_runs(w)).collect();
        let off2: f64 = (xn.chunks_exact(geo.wide()))
            .map(|x| {
                let x = int8_runs(x);
                rows.iter().map(|w| int8_sigma(w, &x).powi(2)).sum::<f64>()
            })
            .sum();
        1.5 * SILU_SLOPE / STREAMS as f64 * (off2 / lo2).sqrt()
    }

    fn hcwide(gpu: &Gpu, o: &Opts, g32: &Gemm32Kernels) -> Result<(), GateError> {
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let label = |m: usize| format!("hcwide_fnext_m{m}");
        let most = WIDE_MIX_COLS
            .into_iter()
            .filter(|&m| o.keeps(&label(m)))
            .max();
        let Some(most) = most else {
            return Ok(());
        };
        let (rank, hidden) = (320usize, 2560usize);
        let wide = STREAMS * hidden;
        let geo = Geometry::new(STREAMS as u32, rank as u32, hidden as u32)
            .map_err(|e| format!("bench_picks: hcwide: {e}"))?;
        let (hcw, gemm) = (
            HcWideKernels::load(gpu.context())?,
            GemmKernels::load(gpu.context())?,
        );
        let q8f32 = Q8F32Kernels::load(gpu.context(), gpu.fault_word())?;
        if !bloomery_gpu::dense_mma(gpu.context())? {
            println!("kcal skip label=hcwide reason=no-dense-tensor-cores");
            return Ok(());
        }
        let (down, up) = (
            MixWords::new(false, rank, wide, 1),
            MixWords::new(false, wide, rank, 7),
        );
        let inject: Vec<f32> = (mix_noise(STREAMS * wide, 13).iter())
            .map(|v| v * 0.02)
            .collect();
        let bytes = (4 * rank * wide + 4 * inject.len()) as u64;
        let sites = (0..copies(bytes))
            .map(|_| {
                Ok(MixSite {
                    down: down.upload(stream, rank, wide)?,
                    up: up.upload(stream, wide, rank)?,
                    inject: DeviceTensor::upload(stream, &inject, STREAMS, wide)?,
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let gains: Vec<f32> = mix_noise(wide, 3).iter().map(|v| 1.0 + 0.1 * v).collect();
        let gamma = DeviceBuffer::from_host(stream, &gains)?;
        let MixWords::Bf16(words) = &down else {
            return Err("bench_picks: hcwide: the down is no BF16 matrix".into());
        };
        let rows: Vec<Vec<f32>> = (words.chunks_exact(wide / 2))
            .map(|row| {
                (row.iter())
                    .flat_map(|&w| [f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000)])
                    .collect()
            })
            .chain(
                (inject.chunks_exact(wide)).map(|row| row.iter().map(|&v| bf16_round(v)).collect()),
            )
            .collect();
        // The int8 copies of the first sites' downs and injects, written once for `int8` and every launch for `int8_made`.
        let int8 = if bloomery_gpu::NATIVE_FP4 && most >= INT8_FROM {
            let mut arm = Int8Arm::new(gpu, (rank + STREAMS, wide))?;
            for at in 0..TWIN_SLOTS {
                sites[at % sites.len()].write_int8(gpu, &mut arm, at)?;
            }
            Some(RefCell::new(arm))
        } else {
            None
        };
        // One scratch for every arm: a mix writes every word it reads there.
        let scratch = RefCell::new(HcWideScratch::new(stream, geo, most, true)?);
        let starts: Vec<u16> = (mix_noise(most * wide, 23).iter())
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect();
        for m in WIDE_MIX_COLS {
            let label = label(m);
            if !o.keeps(&label) {
                continue;
            }
            let mut route = GemmRoute::new(stream, m, 1)?;
            gemm.enqueue_route_dense(stream, m, &mut route, sink)?;
            let res = RefCell::new(DeviceBuffer::from_host(stream, &starts[..m * wide])?);
            let (hcw, q8f32, route, res) = (&hcw, &q8f32, &route, &res);
            let (sites, gamma, scratch, int8) = (&sites, &gamma, &scratch, &int8);
            // `copy`: the mix over the site's int8 copy, and whether the launch writes the copy first.
            let arm = |name: &'static str, form: DownForm, copy: Option<bool>| {
                let enq: Enq<'_> = Box::new(move |s, n, y| {
                    let at = copy.map_or(n, |_| n % TWIN_SLOTS);
                    let site = &sites[at % sites.len()];
                    let held = int8.as_ref().filter(|_| copy.is_some());
                    if let (Some(held), Some(true)) = (held, copy) {
                        site.write_int8(gpu, &mut held.borrow_mut(), at)?;
                    }
                    let held = held.map(|h| h.borrow());
                    hcw.enqueue_mix_down(
                        s,
                        form,
                        WideMixArgs {
                            res: Streams::Bf16(&mut res.borrow_mut()),
                            before: Before::Plain,
                            w: SiteWeights {
                                gamma,
                                down: site.down.of(),
                                up: site.up.of(),
                                inject: Some(&site.inject),
                            },
                            eps: 1e-6,
                            m,
                            fault: sink,
                            scratch: &mut scratch.borrow_mut(),
                            gemm: g32,
                            q8f32,
                            dense: route,
                            mixed: y,
                            out: None,
                            int8: held.as_ref().map(|h| h.down(at)).transpose()?,
                        },
                    )
                });
                let mut cand = Cand::new(name, Layout::Col, enq);
                // The F32 bottleneck, before anything rounds it to BF16.
                cand.readback = Some(Box::new(move |s, _| {
                    let lo = scratch.borrow().lo.to_host_vec(s)?;
                    Ok(lo[..m * rank].to_vec())
                }));
                cand
            };
            let [cut, fine, uncut] = down_forms(geo);
            let mut cands = vec![
                arm(DOWN_ARMS[0], cut, None),
                arm(DOWN_ARMS[1], fine, None),
                arm(DOWN_ARMS[2], uncut, None),
            ];
            if int8.is_some() && m >= INT8_FROM {
                let form = DownForm::of(geo, m);
                cands.push(arm("int8", form, Some(false)));
                cands.push(arm("int8_made", form, Some(true)));
            }
            let mut mixed = DeviceBuffer::<f32>::zeroed(stream, m * hidden)?;
            (cands[0].enq)(stream, 0, &mut mixed)?;
            let at = (geo, label.as_str(), m);
            let [uncut, int8_off] =
                hcwide_sums(stream, hcw, &mut scratch.borrow_mut(), &sites[0], &rows, at)?;
            cands[2].within = Some(uncut);
            for cand in &mut cands[DOWN_ARMS.len()..] {
                cand.within = Some(int8_off);
            }
            let engine = DownForm::of(geo, m);
            let rule = (DOWN_ARMS.into_iter().zip(down_forms(geo)))
                .find_map(|(name, form)| (form == engine).then_some(name))
                .ok_or_else(|| {
                    format!("bench_picks: {label}: no arm runs the engine's {engine:?}")
                })?;
            let cfg = Cfg {
                label,
                family: "hcwide",
                fields: format!("model=fnext rank={rank} hidden={hidden} type=bf16"),
                rows: hidden,
                m,
                copies: sites.len(),
                bytes,
                rule,
            };
            let us = run_cfg_with(gpu, o, &cfg, &cands, None)?;
            let [parts, fine, uncut, ref copies @ ..] = us[..] else {
                continue;
            };
            println!(
                "kcal hcwide model=fnext m={m} rule={rule} parts_us={parts:.2} fine_us={fine:.2} uncut_us={uncut:.2} \
                 fine_saved_us={:.2} cut_saved_us={:.2}",
                parts - fine,
                uncut - parts.min(fine)
            );
            if let [int8, made] = copies[..] {
                let bf16 = if engine.tile == DownTile::Fine {
                    fine
                } else {
                    parts
                };
                println!(
                    "kcal hcwide model=fnext m={m} bf16_us={bf16:.2} int8_us={int8:.2} int8_made_us={made:.2} \
                     int8_saved_us={:.2} write_us={:.2}",
                    bf16 - int8,
                    made - int8
                );
            }
        }
        Ok(())
    }

    const SCAN_ROWS: usize = 248_320;
    const SCAN_MS: [usize; 2] = [1, 3];
    const SCAN: [&str; 2] = ["scan_m1", "scan_m3"];
    const SCAN_WALK4: [&str; 2] = ["walk4_m1", "walk4_m3"];
    /// How far the scan may lie from the exact launch over its values, over the column's largest: the two add the same
    /// products in another order, each sum of 32 lanes off by a few of its largest partial's ulps.
    const SCAN_BAND: f32 = 1e-5;

    /// A launch of one column, by its place, into its own rows.
    type OneColumn<'a> =
        dyn Fn(&CudaStream, usize, &mut DeviceBuffer<f32>) -> Result<(), GpuError> + 'a;

    /// The head read in two bits a value, and the engine's exact launch beside it (module doc).
    fn headscan(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        const LABEL: &str = "headscan_248320x2048";
        const EXACT: &str = "headscan_q6k_248320x2048";
        let (scans, exacts) = (o.keeps(LABEL), o.keeps(EXACT));
        if !scans && !exacts {
            return Ok(());
        }
        let stream = gpu.stream();
        let wide = SCAN_MS[SCAN_MS.len() - 1];
        let (rows, k) = (SCAN_ROWS, head_scan::K);
        let host = fill_pattern_f32(wide * k);
        let act = |x: &[f32]| -> Result<Q8Act, GateError> {
            let m = x.len() / k;
            let mut a = Q8Act::with_k(stream, m, k)?;
            gpu.enqueue_quantize_q8_1(&DeviceBuffer::from_host(stream, x)?, &mut a)?;
            stream.synchronize()?;
            Ok(a)
        };
        let by_m = SCAN_MS
            .into_iter()
            .map(|m| act(&host[..m * k]))
            .collect::<Result<Vec<_>, _>>()?;
        let by_col = (0..wide)
            .map(|c| act(&host[c * k..(c + 1) * k]))
            .collect::<Result<Vec<_>, _>>()?;
        let words = q6k_words(rows, k);
        // The one-column launches of the columns, the reference of every width.
        let one_by_one = |one: &OneColumn<'_>, s: &CudaStream| {
            let mut out = Vec::with_capacity(rows * wide);
            for c in 0..wide {
                let mut y = DeviceBuffer::<f32>::zeroed(s, rows)?;
                one(s, c, &mut y)?;
                s.synchronize()?;
                out.extend(y.to_host_vec(s)?.iter().map(|v| v.to_bits()));
            }
            Ok(out)
        };
        let cfg = |label: &str, bytes: usize| Cfg {
            label: label.to_owned(),
            family: "headscan",
            fields: format!("rows={rows} k={k} ms=1,3"),
            rows,
            m: wide,
            copies: copies(bytes as u64),
            bytes: bytes as u64,
            rule: "-",
        };

        if exacts {
            let cfg = cfg(EXACT, rows * 210 * (k / 256));
            let ws = (0..cfg.copies)
                .map(|_| DeviceTensor::upload(stream, &words, rows, 210 * (k / 256) / 4))
                .collect::<Result<Vec<_>, _>>()?;
            let (ws, by_m, by_col) = (&ws, &by_m, &by_col);
            let mut cands = Vec::new();
            for (i, m) in SCAN_MS.into_iter().enumerate() {
                let mut c = Cand::new(
                    ["eng_m1", "eng_m3"][i],
                    Layout::Chunked,
                    Box::new(move |s, n, y| gpu.enqueue_gemv_q6k_on(s, &ws[n], &by_m[i], y)),
                );
                (c.cols, c.base) = (m, if i == 0 { "" } else { "eng_m1" });
                cands.push(c);
            }
            let one = move |s: &CudaStream, c: usize, y: &mut DeviceBuffer<f32>| {
                gpu.enqueue_gemv_q6k_on(s, &ws[0], &by_col[c], y)
            };
            let oracle: Oracle<'_> = Box::new(move |s| one_by_one(&one, s));
            run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
        }
        if !scans {
            return Ok(());
        }

        let kernel = &HeadScan::load(gpu)?;
        let form = |a: &Q8Act, m: usize| -> Result<_, GateError> {
            Ok(head_scan::cols(&readback_q8act(stream, a)?, m).upload(stream)?)
        };
        let xs = SCAN_MS
            .into_iter()
            .zip(&by_m)
            .map(|(m, a)| form(a, m))
            .collect::<Result<Vec<_>, _>>()?;
        let singles = by_col
            .iter()
            .map(|a| form(a, 1))
            .collect::<Result<Vec<_>, _>>()?;
        let planes = head_scan::planes(&words);
        scan_is_the_product(gpu, kernel, (&words, &planes), (&by_m[1], &xs[1]))?;

        let cfg = cfg(LABEL, rows * head_scan::ROW_BYTES);
        let ws = (0..cfg.copies)
            .map(|_| planes.upload(stream))
            .collect::<Result<Vec<_>, _>>()?;
        let (ws, xs, singles) = (&ws, &xs, &singles);
        let mut cands = Vec::new();
        for (names, per_warp) in [(SCAN, 1), (SCAN_WALK4, 4)] {
            for (i, m) in SCAN_MS.into_iter().enumerate() {
                let mut c = Cand::new(
                    names[i],
                    Layout::Col,
                    Box::new(move |s, n, y| kernel.enqueue(s, &ws[n], &xs[i], per_warp, y)),
                );
                (c.cols, c.base) = (m, if i == 0 { "" } else { names[0] });
                cands.push(c);
            }
        }
        let one = move |s: &CudaStream, c: usize, y: &mut DeviceBuffer<f32>| {
            kernel.enqueue(s, &ws[0], &singles[c], 1, y)
        };
        let oracle: Oracle<'_> = Box::new(move |s| one_by_one(&one, s));
        run_cfg_with(gpu, o, &cfg, &cands, Some(&oracle))?;
        Ok(())
    }

    /// The scan of `words`' planes against the engine's exact launch over the matrix whose values the scan reads
    /// ([`head_scan::low_bits_at_the_middle`]), every row and column within [`SCAN_BAND`].
    fn scan_is_the_product(
        gpu: &Gpu,
        kernel: &HeadScan,
        (words, planes): (&[u32], &head_scan::Planes<Vec<u32>>),
        (act, x): (&Q8Act, &head_scan::CardCols),
    ) -> Result<(), GateError> {
        let (stream, rows, m) = (gpu.stream(), SCAN_ROWS, x.m);
        let middle = head_scan::low_bits_at_the_middle(words);
        let w = DeviceTensor::upload(stream, &middle, rows, middle.len() / rows)?;
        let mut want = DeviceBuffer::<f32>::zeroed(stream, rows * m)?;
        gpu.enqueue_gemv_q6k_on(stream, &w, act, &mut want)?;
        let mut got = DeviceBuffer::<f32>::zeroed(stream, rows * m)?;
        kernel.enqueue(stream, &planes.upload(stream)?, x, 1, &mut got)?;
        stream.synchronize()?;
        let (want, got) = (want.to_host_vec(stream)?, got.to_host_vec(stream)?);
        for c in 0..m {
            let most = (0..rows).fold(0f32, |a, r| a.max(want[r * m + c].abs()));
            let off = |r: usize| (got[c * rows + r] - want[r * m + c]).abs();
            // A NaN is off too, so the test is what lies within.
            let within = |r: usize| off(r) <= SCAN_BAND * most;
            if most == 0.0 || !(0..rows).all(within) {
                let r = (0..rows).find(|&r| !within(r)).unwrap_or(0);
                return Err(format!(
                    "bench_picks: headscan: row {r} of column {c} scans to {}, the exact product of its values is {} (the \
                     column's largest {most})",
                    got[c * rows + r],
                    want[r * m + c]
                )
                .into());
            }
        }
        println!(
            "kcal scan rows={rows} m={m} product=within {SCAN_BAND:e} of the column's largest"
        );
        Ok(())
    }

    /// The cache, a prompt chunk's rows and the pools kept of Flash-Next's selecting layers, and the cache rows the last of
    /// a chunk's rows sees.
    const SCORE_CTX: usize = 131_072;
    const SCORE_ROWS: usize = 168;
    const SCORE_KEPT: usize = 512;
    const SCORE_DEPTHS: [usize; 3] = [4_096, 20_480, 38_912];
    /// Pooled planes the launches take in turn.
    const SCORE_PLANES: usize = 4;
    /// How far the tensor cores' scores may lie from the others', rms: both forms' additions round within 2^-15 of a score's
    /// products taken without their signs, some seven times a score here, and their rms is some hundredth of that bound;
    /// scores without the heads' second f16 part are off by 1e-4.
    const MMA_BAND: f64 = 1e-5;

    /// The selection of a prompt chunk over the whole cache's pools and over the live ones (module doc).
    fn qsascore(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let label = |n: usize| format!("qsascore_n{n}");
        if !SCORE_DEPTHS.iter().any(|&n| o.keeps(&label(n))) {
            return Ok(());
        }
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let k = QsaKernels::load(gpu.context())?;
        let pools = qsa::pools_for(SCORE_CTX);
        let m = SCORE_ROWS;
        let up = |v: &[f32]| DeviceBuffer::from_host(stream, v);
        let q = up(&mix_noise(m * qsa::HEADS * qsa::DIM, 5))?;
        let gains: Vec<f32> = mix_noise(qsa::DIM, 3)
            .iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect();
        let (gain, table) = (up(&gains)?, up(&mix_noise(SCORE_CTX * qsa::ROT, 11))?);
        // Finite f16 values of 2^-3 to 1 either side of zero.
        let half = |w: u32| ((w & 0x83ff) | (12 + (w >> 20) % 3) << 10) as u16;
        let planes = (0..SCORE_PLANES)
            .map(|p| {
                let words = fill_pattern(pools * qsa::DIM + 7 * p).split_off(7 * p);
                DeviceBuffer::from_host(stream, &words.into_iter().map(half).collect::<Vec<_>>())
            })
            .collect::<Result<Vec<_>, _>>()?;
        for n in SCORE_DEPTHS {
            if !o.keeps(&label(n)) {
                continue;
            }
            let counts: Vec<u32> = (n + 1 - m..=n)
                .map(u32::try_from)
                .collect::<Result<_, _>>()?;
            let counts = DeviceBuffer::from_host(stream, &counts)?;
            let left = (0..3)
                .map(|_| QsaScratch::new(stream, m, SCORE_CTX, SCORE_KEPT).map(RefCell::new))
                .collect::<Result<Vec<_>, _>>()?;
            let cands: Vec<Cand<'_>> = ["grid", "live", "mma"]
                .into_iter()
                .zip(&left)
                .map(|(name, left)| {
                    let (k, q, gain, table) = (&k, &q, &gain, &table);
                    let (planes, n_keys) = (&planes, &counts);
                    let enq: Enq<'_> = Box::new(move |s, c, _| {
                        let a = SelectArgs {
                            q,
                            gain,
                            table,
                            n_keys,
                            pooled: &planes[c],
                            eps: 1e-6,
                            ctx: SCORE_CTX,
                            kept: SCORE_KEPT,
                            m,
                            fault: sink,
                            scratch: &mut left.borrow_mut(),
                        };
                        match name {
                            "grid" => k.enqueue_select(s, a),
                            "live" => k.enqueue_select_live(s, a, n),
                            _ => k.enqueue_select_mma(s, a, n),
                        }
                    });
                    let mut cand = Cand::new(name, Layout::Col, enq);
                    cand.within = (name == "mma").then_some(MMA_BAND);
                    cand.readback = Some(Box::new(move |s, _| {
                        let at = left.borrow();
                        let mut all = at.q_out.to_host_vec(s)?;
                        all.extend(at.scores.to_host_vec(s)?);
                        let words = [at.list.to_host_vec(s)?, at.n_sel.to_host_vec(s)?];
                        all.extend(words.iter().flatten().map(|&w| f32::from_bits(w)));
                        Ok(all)
                    }));
                    cand
                })
                .collect();
            let cfg = Cfg {
                label: label(n),
                family: "qsascore",
                fields: format!("ctx={SCORE_CTX} live_rows={n} kept={SCORE_KEPT}"),
                rows: m,
                m: 1,
                copies: SCORE_PLANES,
                bytes: (n / qsa::POOL * qsa::DIM * 2) as u64,
                rule: "live",
            };
            run_cfg(gpu, o, &cfg, &cands)?;
            if let Some(f) = gpu.take_fault()? {
                return Err(format!("bench_picks: {}: a launch raised {f:?}", cfg.label).into());
            }
        }
        Ok(())
    }

    /// The rows of a prompt's selecting run on the 5090, the query heads and key heads, and the cache rows its last row sees.
    const FLASH_ROWS: usize = 168;
    const FLASH_HEADS: (usize, usize) = (24, 2);
    const FLASH_DEPTHS: [usize; 4] = [4_096, 20_480, 38_912, 129_536];

    /// The cache rows a run's rows keep, `width` a row, and the lists' lengths: of row `t`'s complete pools one of each of
    /// `SCORE_KEPT` equal spans, which one turning with the row, then the tail of its last, incomplete pool.
    fn kept_lists(counts: &[u32], width: usize) -> (Vec<u32>, Vec<u32>) {
        let pool = qsa::POOL as u32;
        let (mut list, mut lens) = (Vec::with_capacity(counts.len() * width), Vec::new());
        for (t, &c) in counts.iter().enumerate() {
            let span = (c / pool) as usize / SCORE_KEPT;
            let from = list.len();
            for i in 0..SCORE_KEPT {
                let at = (i * span + (i * 7 + t * (1 + i % 3)) % span) as u32;
                list.extend((0..pool).map(|k| pool * at + k));
            }
            list.extend(c / pool * pool..c);
            lens.push((list.len() - from) as u32);
            list.resize(from + width, 0);
        }
        (list, lens)
    }

    /// The selecting rows' attention by whole tiles and by the ring of parts (module doc).
    fn selflash(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let label = |n: usize| format!("selflash_n{n}");
        if !FLASH_DEPTHS.iter().any(|&n| o.keeps(&label(n))) {
            return Ok(());
        }
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let k = FlashGqaPrefill::load(gpu.context())?;
        let (m, (n_head, n_kv), ctx) = (FLASH_ROWS, FLASH_HEADS, SCORE_CTX);
        let width = qsa::list_width(SCORE_KEPT);
        let up = |v: &[f32]| DeviceBuffer::from_host(stream, v);
        let qg = up(&mix_noise(m * n_head * 2 * HEAD_256, 5))?;
        let gains: Vec<f32> = mix_noise(HEAD_256, 3)
            .iter()
            .map(|v| 1.0 + 0.1 * v)
            .collect();
        let (gain, table) = (up(&gains)?, up(&mix_noise(ctx * qsa::ROT, 11))?);
        // Finite f16 values of 2^-3 to 1 either side of zero.
        let half = |w: u32| ((w & 0x83ff) | (12 + (w >> 20) % 3) << 10) as u16;
        let plane = |salt: usize| {
            let words = fill_pattern(n_kv * ctx * HEAD_256 + salt).split_off(salt);
            DeviceBuffer::from_host(stream, &words.into_iter().map(half).collect::<Vec<_>>())
        };
        // One layer's planes: a prompt's runs of a layer read them again and again.
        let (kc, vc) = (plane(0)?, plane(13)?);
        for n in FLASH_DEPTHS {
            if !o.keeps(&label(n)) {
                continue;
            }
            let counts: Vec<u32> = (n + 1 - m..=n)
                .map(u32::try_from)
                .collect::<Result<_, _>>()?;
            let (list, lens) = kept_lists(&counts, width);
            let pos: Vec<u32> = counts.iter().map(|c| c - 1).collect();
            let keys: usize = lens.iter().map(|&l| l as usize).sum();
            let list = DeviceBuffer::from_host(stream, &list)?;
            let n_sel = DeviceBuffer::from_host(stream, &lens)?;
            let pos = DeviceBuffer::from_host(stream, &pos)?;
            let cands: Vec<Cand<'_>> = ["tiles", "ring"]
                .into_iter()
                .map(|name| {
                    let (k, qg, gain, table) = (&k, &qg, &gain, &table);
                    let (kc, vc, list, n_sel, pos) = (&kc, &vc, &list, &n_sel, &pos);
                    let enq: Enq<'_> = Box::new(move |s, _, y| {
                        let a = GqaListArgs {
                            q: qg,
                            kv: CachePlanes::F16 { kc, vc },
                            list,
                            n_sel,
                            width,
                            scale: 0.0625,
                            n_kv,
                            ctx,
                            m,
                            fault: sink,
                            y,
                        };
                        let query = QueryNorm {
                            gain,
                            table,
                            pos,
                            eps: 1e-6,
                        };
                        if name == "ring" {
                            k.enqueue_256_p12_sel_gated(s, a, n_head, query)
                        } else {
                            k.enqueue_256_p12_sel_gated_tiles(s, a, n_head, query)
                        }
                    });
                    Cand::new(name, Layout::Col, enq)
                })
                .collect();
            let cfg = Cfg {
                label: label(n),
                family: "selflash",
                fields: format!("ctx={ctx} live_rows={n} run={m} keys={keys}"),
                rows: m * n_head * HEAD_256,
                m: 1,
                copies: 1,
                bytes: (keys * n_kv * 2 * HEAD_256 * 2) as u64,
                rule: "ring",
            };
            run_cfg(gpu, o, &cfg, &cands)?;
            if let Some(f) = gpu.take_fault()? {
                return Err(format!("bench_picks: {}: a launch raised {f:?}", cfg.label).into());
            }
        }
        Ok(())
    }

    /// A long route's rows, its slots a row and the experts of a layer; the rows of places the launches take in turn.
    const MAP_TOKENS: usize = 8_192;
    const MAP_TOP_K: usize = 10;
    const MAP_EXPERTS: usize = 512;
    const MAP_ROWS: usize = N;

    /// A route's two readers of its layer's places, which lie in mapped host memory or on the card (module doc).
    fn placemap(gpu: &Gpu, o: &Opts, g32: &Gemm32Kernels) -> Result<(), GateError> {
        const LABELS: [&str; 2] = ["placemap_places", "placemap_route"];
        if !LABELS.iter().any(|l| o.keeps(l)) {
            return Ok(());
        }
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let slots = MAP_TOKENS * MAP_TOP_K;
        let ids = DeviceBuffer::from_host(stream, &route_ids(MAP_TOKENS, MAP_TOP_K, MAP_EXPERTS))?;
        // Row r holds another order of the layer's places: an odd factor keeps them one to one.
        let words: Vec<u32> = (0..MAP_ROWS * MAP_EXPERTS)
            .map(|i| ((i % MAP_EXPERTS * 167 + i / MAP_EXPERTS * 31) % MAP_EXPERTS) as u32)
            .collect();
        let page = MappedHost::new(
            gpu.context(),
            size_of_val(&words[..]),
            "cuMemHostAlloc (the bench's places)",
        )?;
        // SAFETY: the page holds as many bytes as `words`, and no launch reads it yet.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                page.host_at(0),
                size_of_val(&words[..]),
            );
        }
        let card = DeviceBuffer::from_host(stream, &words)?;
        // SAFETY: both spans hold `MAP_ROWS · MAP_EXPERTS` words the card reaches, and `page` and `card` outlive the
        // candidates' launches and graphs, which `run_cfg` ends before it returns.
        let rows_of = |base| unsafe {
            (0..MAP_ROWS)
                .map(|r| {
                    window::<u32>(
                        base + (r * MAP_EXPERTS * 4) as u64,
                        MAP_EXPERTS,
                        gpu.context(),
                    )
                })
                .collect::<Vec<_>>()
        };
        let sides = [
            ("host", rows_of(page.dev_at(0))),
            ("card", rows_of(card.cu_deviceptr())),
        ];
        let cfg = |label: &str| Cfg {
            label: label.to_owned(),
            family: "placemap",
            fields: format!("tokens={MAP_TOKENS} top_k={MAP_TOP_K} experts={MAP_EXPERTS}"),
            rows: 1,
            m: 1,
            copies: MAP_ROWS,
            bytes: (slots * size_of::<u32>()) as u64,
            rule: "host",
        };
        let ids = &ids;
        if o.keeps(LABELS[0]) {
            let k = CardSlotKernels::load(gpu.context())?;
            let k = &k;
            let mut cands = Vec::new();
            for (name, maps) in &sides {
                let sel =
                    std::rc::Rc::new(RefCell::new(DeviceBuffer::<u32>::zeroed(stream, slots)?));
                let to = std::rc::Rc::clone(&sel);
                let enq: Enq<'_> = Box::new(move |s, c, _| {
                    let p = Places {
                        ids,
                        n: slots,
                        map: &maps[c],
                        row_off: 0,
                        n_expert: MAP_EXPERTS,
                    };
                    k.enqueue_places(s, &p, sink, &mut to.borrow_mut())
                });
                let mut cand = Cand::new(name, Layout::Col, enq);
                cand.readback = Some(Box::new(move |s, _| {
                    let words = sel.borrow().to_host_vec(s)?;
                    Ok(words.into_iter().map(f32::from_bits).collect())
                }));
                cands.push(cand);
            }
            run_cfg(gpu, o, &cfg(LABELS[0]), &cands)?;
        }
        if o.keeps(LABELS[1]) {
            let mut cands = Vec::new();
            for (name, maps) in &sides {
                let route = GemmRoute::new(stream, slots, MAP_EXPERTS)?;
                let route = std::rc::Rc::new(RefCell::new(route));
                let to = std::rc::Rc::clone(&route);
                let enq: Enq<'_> = Box::new(move |s, c, _| {
                    g32.enqueue_route_remap(s, ids, &maps[c], slots, &mut to.borrow_mut(), sink)
                });
                let mut cand = Cand::new(name, Layout::Col, enq);
                cand.readback = Some(Box::new(move |s, _| {
                    let (cols, tiles) = route.borrow().read_back(s)?;
                    let tiles = tiles.iter().flat_map(|t| [t.expert, t.start, t.len]);
                    Ok(cols.into_iter().chain(tiles).map(f32::from_bits).collect())
                }));
                cands.push(cand);
            }
            run_cfg(gpu, o, &cfg(LABELS[1]), &cands)?;
        }
        if let Some(f) = gpu.take_fault()? {
            return Err(format!("bench_picks: placemap: a launch raised {f:?}").into());
        }
        Ok(())
    }

    /// The join's widths: a prompt route's rows, and a decode step's one.
    const JOIN_ROWS: [usize; 2] = [8_192, 1];
    /// Values of a block output, and the experts its slots' places name.
    const JOIN_N: usize = 2_560;
    const JOIN_EXPERTS: usize = 512;

    /// The card sum's join, its slots one after another against all of their reads first (module doc).
    fn cardjoin(gpu: &Gpu, o: &Opts) -> Result<(), GateError> {
        let label = |m: usize| format!("cardjoin_m{m}");
        if !JOIN_ROWS.iter().any(|&m| o.keeps(&label(m))) {
            return Ok(());
        }
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let (k, serial) = (
            CardSlotKernels::load(gpu.context())?,
            SerialJoin::load(gpu)?,
        );
        for m in JOIN_ROWS {
            if !o.keeps(&label(m)) {
                continue;
            }
            let (nm, bf16) = (JOIN_N * m, m > 1);
            // Down cells of [2^-3, 2^-2), and a half of them in BF16 where the engine stores the rows so.
            let cells = fill_pattern(SLOTS * nm / if bf16 { 2 } else { 1 });
            let (wide, half) = if bf16 {
                let bits = |w: u32| [0x3E00 | (w & 0x7F) as u16, 0x3E00 | (w >> 16 & 0x7F) as u16];
                let half: Vec<u16> = cells.into_iter().flat_map(bits).collect();
                (None, Some(DeviceBuffer::from_host(stream, &half)?))
            } else {
                let v: Vec<f32> = cells
                    .into_iter()
                    .map(|w| f32::from_bits(0x3E00_0000 | (w & 0x007F_FFFF)))
                    .collect();
                (Some(DeviceBuffer::from_host(stream, &v)?), None)
            };
            let sel = DeviceBuffer::from_host(stream, &route_ids(m, SLOTS, JOIN_EXPERTS))?;
            let unit = |w: u32| f32::from_bits(0x3E00_0000 | (w & 0x007F_FFFF));
            let weights: Vec<f32> = (fill_pattern((SLOTS + 1) * m).into_iter().map(unit)).collect();
            let shared: Vec<f32> = fill_pattern(nm).into_iter().map(unit).collect();
            let w = DeviceBuffer::from_host(stream, &weights)?;
            let sh = DeviceBuffer::from_host(stream, &shared)?;
            let args = || CardJoin {
                down: match (&wide, &half) {
                    (Some(d), _) => DownRows::F32(d),
                    (None, Some(d)) => DownRows::Bf16(d),
                    (None, None) => unreachable!("one of the two forms is made above"),
                },
                w: &w,
                sel: &sel,
                n: JOIN_N,
                m,
                n_card: JOIN_EXPERTS,
                n_used: SLOTS,
                w_pitch: SLOTS + 1,
                shared: SharedJoin {
                    sh: &sh,
                    gate: Some(SLOTS),
                },
                fault: sink,
            };
            let (k, serial, args) = (&k, &serial, &args);
            let cands = [
                Cand::new(
                    "serial",
                    Layout::Col,
                    Box::new(move |s, _, y| serial.enqueue(s, &args(), y)),
                ),
                Cand::new(
                    "ahead",
                    Layout::Col,
                    Box::new(move |s, _, y| k.enqueue_card_join(s, &args(), y)),
                ),
            ];
            let cfg = Cfg {
                label: label(m),
                family: "cardjoin",
                fields: format!("slots={SLOTS} down={}", if bf16 { "bf16" } else { "f32" }),
                rows: JOIN_N,
                m,
                copies: 1,
                bytes: (nm * (SLOTS * if bf16 { 2 } else { 4 } + 8)) as u64,
                rule: "ahead",
            };
            run_cfg(gpu, o, &cfg, &cands)?;
            if let Some(f) = gpu.take_fault()? {
                return Err(format!("bench_picks: {}: a launch raised {f:?}", cfg.label).into());
            }
        }
        Ok(())
    }

    /// The rows of a walk's route: the prompt the host-map trace was taken at, half of a 38,964-id prompt and a quarter
    /// of a 129,600-id one.
    const ROUTE_ROWS: [usize; 3] = [8_192, 19_482, 32_400];

    /// The remapped route table in one block against the fill over blocks (module doc).
    fn longroute(gpu: &Gpu, o: &Opts, g32: &Gemm32Kernels) -> Result<(), GateError> {
        let label = |rows: usize| format!("longroute_s{}", rows * MAP_TOP_K);
        if !ROUTE_ROWS.iter().any(|&r| o.keeps(&label(r))) {
            return Ok(());
        }
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let maps = (0..MAP_ROWS)
            .map(|r| {
                // An odd factor keeps a row's places one to one.
                let row: Vec<u32> = (0..MAP_EXPERTS)
                    .map(|e| ((e * 167 + r * 31) % MAP_EXPERTS) as u32)
                    .collect();
                DeviceBuffer::from_host(stream, &row)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for rows in ROUTE_ROWS {
            if !o.keeps(&label(rows)) {
                continue;
            }
            let slots = rows * MAP_TOP_K;
            let ids = DeviceBuffer::from_host(stream, &route_ids(rows, MAP_TOP_K, MAP_EXPERTS))?;
            let (ids, maps) = (&ids, &maps);
            let mut cands = Vec::new();
            for (name, form) in [
                ("block", RouteForm::OneBlock),
                ("blocks", RouteForm::Blocks),
            ] {
                let route = GemmRoute::new(stream, slots, MAP_EXPERTS)?;
                let route = std::rc::Rc::new(RefCell::new(route));
                let to = std::rc::Rc::clone(&route);
                let enq: Enq<'_> = Box::new(move |s, c, _| {
                    let to = &mut to.borrow_mut();
                    g32.enqueue_route_remap_by(form, s, ids, &maps[c], slots, to, sink)
                });
                let mut cand = Cand::new(name, Layout::Col, enq);
                cand.readback = Some(Box::new(move |s, _| {
                    let (cols, tiles) = route.borrow().read_back(s)?;
                    let tiles = tiles.iter().flat_map(|t| [t.expert, t.start, t.len]);
                    Ok(cols.into_iter().chain(tiles).map(f32::from_bits).collect())
                }));
                cands.push(cand);
            }
            let cfg = Cfg {
                label: label(rows),
                family: "longroute",
                fields: format!("tokens={rows} top_k={MAP_TOP_K} experts={MAP_EXPERTS}"),
                rows: 1,
                m: 1,
                copies: MAP_ROWS,
                bytes: (slots * size_of::<u32>()) as u64,
                rule: "blocks",
            };
            run_cfg(gpu, o, &cfg, &cands)?;
            if let Some(f) = gpu.take_fault()? {
                return Err(format!("bench_picks: {}: a launch raised {f:?}", cfg.label).into());
            }
        }
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let o = opts()?;
        let gpu = Gpu::new()?;
        let g32 = Gemm32Kernels::load(gpu.context())?;
        card(&gpu, &g32)?;
        mxfp8(&gpu, &o)?;
        q8(&gpu, &o, &g32)?;
        wide(&gpu, &o, &g32)?;
        fewrow(&gpu, &o)?;
        moerun(&gpu, &o)?;
        densecols(&gpu, &o)?;
        beside(&gpu, &o)?;
        ffncols(&gpu, &o)?;
        hcmix(&gpu, &o)?;
        hcwide(&gpu, &o, &g32)?;
        headscan(&gpu, &o)?;
        qsascore(&gpu, &o)?;
        selflash(&gpu, &o)?;
        placemap(&gpu, &o, &g32)?;
        cardjoin(&gpu, &o)?;
        longroute(&gpu, &o, &g32)?;
        route_arms::run(&gpu, o.time, &|label| o.keeps(label))?;
        Ok(())
    }
}
