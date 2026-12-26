//! GPU gate for the kernels Ling 3.3 Flash (`BailingMoeV3`, llama.cpp's `bailingmoe3`) adds, before a
//! body launches them: each at the file's widths on seeded inputs against its host twin bit for bit,
//! and against an f64 rule written from the publisher's `modeling_bailing_moe_v3_3.py` within a derived
//! band. Reads no model file.
//!
//! **Router** (`route_body::sigmoid_grouped_512_8`, `_64_8` for a cut of 64 experts and `_128_4` for
//! the DSpark draft): 8 groups keep 4, the top 8 (the draft's 4) of their experts, scale 2.5.
//! 1. `random`: 61 tokens through the one-token launch and as a batch, ids and weights bit for bit
//!    `model::arch::noaux::Experts::pick`'s on the launch's own scores; those scores within a derived
//!    band of the f64 sigmoid of the f64 dot; a second host rule written apart agrees; the choice
//!    without the groups, with a group's best expert alone, with a whole group's sum, without the bias,
//!    and the weights with it, each differ somewhere.
//! 2. `ties`: planted equal groups and equal experts, and 200 tokens of four logit levels: the lower id
//!    at every tie. The higher-id rule differs. Torch's CUDA `topk` keeps the lower ids at a tie; its
//!    CPU `topk` names no order.
//! 3. `fault`: a NaN bias in a group the choice drops, and a group whose two best sum past f32, write
//!    NaN weights and raise `FaultSite::Router` in their layer alone.
//!
//! 3b. `steered`: the random tokens again with an amount on a seeded share of the experts, in the second
//!    bias the experts are taken by: ids and weights bit for bit `Experts::pick_steered`'s, the batch pair
//!    the one-token launches', a rule written apart agrees; the choice with the amount on the groups too,
//!    the choice without it, and the weights with it each differ somewhere; more of the picks fall on the
//!    experts it is on. An amount that is not finite raises `FaultSite::Router` in its layer alone.
//!
//! **Indexer** (`latent::index_key_raw_append`, `latent::index_pool_ln_rope`,
//! `kpool::kpool_score_roped`, then `qsa::qsa_topk`): 32 heads of 128, pools of 4, 512 kept.
//! 4. `append`: raw key and gate rows into a wrapped ring, the host twin's bits.
//! 5. `pool`: 512 pools, the host twin's bits and the f64 rule's band; six mutants past it.
//! 6. `ring`: a ring of 64 rows marched in launches of 61 equals the dense cache.
//! 7. `leading`: the publisher's chain, whose rope turns the *leading* 64 channels, in f64 on its own
//!    channel order: the card's pool and scores over tensors moved as a load moves them
//!    (`model::arch::ling33::rows::Move`) are within the bands, over tensors left as they are they are not.
//! 8. `score`: six rows about the `c / 4 > kept` edge against the f64 rule; a row whose count is a
//!    multiple of four scores its own pool; slots past `c / 4` stay NaN; four mutants past the band.
//! 9. `neighbours`: under the identity turn the scores are `kpool_score`'s bit for bit, under the turn
//!    `kpool_score_tail`'s on the pools both see.
//! 10. `topk`: the lists over those scores and over planted ties are the rule's: the lower pool.
//! 11. `faults` and `refuse`: each fault site in its layer alone; a refused count scores nothing and lists
//!     nothing; the launchers' refusals by name.
//! 12. `deep`: at a context of 262,144 the 16 pools the last 61 counts complete from a ring of 64 rows (the
//!     host twin's bits, the f64 rule's band) and three rows' scores over up to 65,536 pools (the band, NaN
//!     past `c / 4`); a pool's or a query's turn at its position mod 65,536, and a score taken from the pool
//!     16,384 before, lie past the bands.
//!
//! **KDA** (`linear::kda_sites` with a full-rank forget and gate, through a GGUF this gate writes with
//! `ssm_a` as `+exp(A_log)` in `[1, heads]`, as the released files hold it):
//! 13. `f32`: eight steps over f32 sites within [`kda::BAND`] of the f64 layer; the low-rank halves'
//!     buffers untouched; the f64 layer with `ssm_a` as the file holds it lies past ten bands.
//! 14. `kquant`: the file's 64 heads at width 4,096 with Q6_K sites: eight steps within
//!     [`kda::Q_BAND`], and the eight rows as one pass bit for bit the steps.
//! 15. `sign`: the file read as `−exp(A_log)`, and a file of the other sign read as Ling's, are refused
//!     by the tensor's name.
//!
//! 16. `shape`: the new entries compile with no local depot.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ling33_kernels", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::{Fault, FaultSink, FaultSite, Gpu, GpuError};
    use bloomery_gpu_gates::{GateError, checks_failed, no_local_depot, tier, verdict};

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        println!("gate_ling33_kernels: device {}", gpu.device_name()?);
        gpu.clear_fault()?;
        let mut results = Vec::new();
        tier::sc("1-3 router: 8 groups keep 4, at 512, 64 and the draft's 128 experts")?;
        results.extend(super::router::run(&gpu)?);
        tier::sc("4-12 indexer: the raw append, the LayerNorm pool, the roped score, the lists")?;
        results.extend(super::index::run(&gpu)?);
        tier::sc("13-15 kda: the full-rank forget projection and the rates' sign")?;
        results.extend(super::kda::run(&gpu)?);
        tier::sc("16 shape: the new entries compile with no local depot")?;
        results.push(no_local_depot(&[
            "index_key_raw_append",
            "index_pool_ln_rope",
            "kpool_score_roped",
            "sigmoid_grouped_512_8_router",
            "sigmoid_grouped_512_8_router_pick",
            "sigmoid_grouped_64_8_router",
            "sigmoid_grouped_64_8_router_pick",
            "sigmoid_grouped_128_4_router",
            "sigmoid_grouped_128_4_router_pick",
        ])?);
        let failed = results.iter().filter(|p| !**p).count();
        println!(
            "gate_ling33_kernels: {} clauses, {failed} failed — {}",
            results.len(),
            verdict(failed == 0)
        );
        println!("gate_ling33_kernels: {}", tier::tally_line());
        if failed != 0 {
            return Err(checks_failed());
        }
        Ok(())
    }

    /// The fault word as a clause prints it.
    pub fn fault_text(f: Option<Fault>) -> String {
        f.map_or_else(|| "none".to_owned(), |f| f.to_string())
    }

    /// One planted fault: `launch` with its plant raises `site` in `layer` alone, and without it
    /// nothing, before and after.
    pub fn fault_clause(
        gpu: &Gpu,
        (layer, site, what): (usize, FaultSite, &str),
        launch: impl Fn(FaultSink, bool) -> Result<bool, GateError>,
    ) -> Result<bool, GateError> {
        let sink = gpu.layer_sink(layer)?;
        let clean = launch(sink, false)?;
        let before = gpu.take_fault()?;
        let planted = launch(sink, true)?;
        let word = gpu.take_fault()?;
        let clean = clean && launch(sink, false)?;
        let after = gpu.take_fault()?;
        let want = Fault::at(u32::try_from(layer)?, site);
        let pass = clean && planted && before.is_none() && word == Some(want) && after.is_none();
        println!(
            "fault {what}: word \"{}\" (want \"{want}\"), clean before {} and after {}, outputs as \
             the rule {} {}",
            fault_text(word),
            before.is_none(),
            after.is_none(),
            clean && planted,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Whether `r` is the named shape refusal of `what`; prints the refusal.
    pub fn refused_by(r: &Result<(), GpuError>, what: &str, case: &str) -> bool {
        let pass = matches!(r, Err(GpuError::Shape { what: w, .. }) if *w == what);
        println!(
            "refuse {case}: {} {}",
            match r {
                Ok(()) => "not refused".to_owned(),
                Err(e) => e.to_string(),
            },
            verdict(pass)
        );
        pass
    }
}

#[cfg(feature = "gpu")]
mod router {
    use super::gate::{fault_clause, fault_text};
    use bloomery_gpu::gemm::Gemm32Kernels;
    use bloomery_gpu::route_body::{
        sigmoid_grouped_64_8, sigmoid_grouped_128_4, sigmoid_grouped_512_8,
    };
    use bloomery_gpu::{DeviceTensor, FaultSink, FaultSite, Gpu, GpuError};
    use bloomery_gpu_gates::rounding::{U, gamma};
    use bloomery_gpu_gates::{GateError, GateRng, bits_equal, verdict};
    use cuda_core::{CudaContext, DeviceBuffer};
    use model::arch::models::RouterGroups;
    use model::arch::noaux::Experts;
    use std::sync::Arc;

    /// The router's input width: the model's hidden size.
    const K: usize = 4096;
    /// Tokens of the random clause: seven full tiles of the batch score launch and a partial eighth.
    const TOKENS: usize = 61;
    /// `expert_group_count`, `expert_group_used_count`.
    const GROUPS: RouterGroups = RouterGroups { count: 8, used: 4 };
    /// `expert_weights_scale`.
    const SCALE: f32 = 2.5;
    /// CUDA's `expf` is within 2 ulps, `1 + expf` may fuse into its last step and round once: 5u of
    /// `e^-x`; then the quotient's rounding and its divisor's.
    const SIGMOID_UNITS: f64 = 7.0;
    /// Roundings along one path of the f32 row: a lane's 128 fused terms and five butterfly levels.
    const DOT_ROUNDINGS: usize = K / 32 + 5;

    /// What the launches leave, token-major.
    struct Routed {
        probs: Vec<f32>,
        ids: Vec<u32>,
        weights: Vec<f32>,
        /// The block ticket count is zero after every one-token launch.
        drained: bool,
    }

    impl Routed {
        fn same(&self, o: &Routed) -> bool {
            bits_equal(&self.probs, &o.probs)
                && self.ids == o.ids
                && bits_equal(&self.weights, &o.weights)
        }
    }

    /// One router instance under the gate.
    trait Inst: Sized {
        const NAME: &'static str;
        const E: usize;
        const USED: usize;
        fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError>;
        /// One launch of the one-token entry per token of `x`, over one set of outputs.
        fn steps(&self, gpu: &Gpu, a: &Tokens<'_>, sink: FaultSink) -> Result<Routed, GateError>;
        /// The batch pair over every token of `x`.
        fn batch(&self, gpu: &Gpu, a: &Tokens<'_>, sink: FaultSink) -> Result<Routed, GateError>;
    }

    /// The tokens a clause routes: the router's weight, `x` (`[t][K]`), the selection bias, and the bias
    /// the experts are taken by where it is another.
    struct Tokens<'a> {
        g32: &'a Gemm32Kernels,
        w: &'a DeviceTensor<f32>,
        x: &'a [f32],
        bias: &'a DeviceBuffer<f32>,
        pick: Option<&'a DeviceBuffer<f32>>,
    }

    macro_rules! instance {
        ($ty:ident, $m:ident) => {
            struct $ty($m::RouterKernels);

            impl Inst for $ty {
                const NAME: &'static str = stringify!($m);
                const E: usize = $m::N_EXPERT;
                const USED: usize = $m::N_USED;

                fn load(ctx: &Arc<CudaContext>) -> Result<Self, GpuError> {
                    Ok($ty($m::RouterKernels::load(ctx)?))
                }

                fn steps(
                    &self,
                    gpu: &Gpu,
                    a: &Tokens<'_>,
                    sink: FaultSink,
                ) -> Result<Routed, GateError> {
                    let s = gpu.stream();
                    let mut out = $m::RouterOut::new(s)?;
                    let mut r = Routed {
                        probs: Vec::new(),
                        ids: Vec::new(),
                        weights: Vec::new(),
                        drained: true,
                    };
                    for xt in a.x.as_chunks::<K>().0 {
                        let xd = DeviceBuffer::from_host(s, xt)?;
                        match a.pick {
                            None => self
                                .0
                                .enqueue_router(s, a.w, &xd, a.bias, SCALE, &mut out, sink)?,
                            Some(pick) => self.0.enqueue_router_steered(
                                s,
                                a.w,
                                &xd,
                                (a.bias, pick),
                                SCALE,
                                &mut out,
                                sink,
                            )?,
                        }
                        s.synchronize()?;
                        r.probs.extend(out.probs.to_host_vec(s)?);
                        r.ids.extend(out.ids.to_host_vec(s)?);
                        r.weights.extend(out.weights.to_host_vec(s)?);
                        r.drained &= out.tickets(s)? == 0;
                    }
                    Ok(r)
                }

                fn batch(
                    &self,
                    gpu: &Gpu,
                    a: &Tokens<'_>,
                    sink: FaultSink,
                ) -> Result<Routed, GateError> {
                    let s = gpu.stream();
                    let t = a.x.len() / K;
                    let xd = DeviceBuffer::from_host(s, a.x)?;
                    let mut probs = DeviceBuffer::<f32>::zeroed(s, Self::E * t)?;
                    let mut ids = DeviceBuffer::<u32>::zeroed(s, Self::USED * t)?;
                    let mut weights = DeviceBuffer::<f32>::zeroed(s, Self::USED * t)?;
                    match a.pick {
                        None => self.0.enqueue_router_rows(
                            s,
                            gpu,
                            a.g32,
                            a.w,
                            &xd,
                            a.bias,
                            SCALE,
                            t,
                            &mut probs,
                            &mut ids,
                            &mut weights,
                            sink,
                        )?,
                        Some(pick) => self.0.enqueue_router_rows_steered(
                            s,
                            gpu,
                            a.g32,
                            a.w,
                            &xd,
                            (a.bias, pick),
                            SCALE,
                            t,
                            &mut probs,
                            &mut ids,
                            &mut weights,
                            sink,
                        )?,
                    }
                    s.synchronize()?;
                    Ok(Routed {
                        probs: probs.to_host_vec(s)?,
                        ids: ids.to_host_vec(s)?,
                        weights: weights.to_host_vec(s)?,
                        drained: true,
                    })
                }
            }
        };
    }

    // The file's 512 experts, the cut's 64 and the draft's 128.
    instance!(Full, sigmoid_grouped_512_8);
    instance!(Cut, sigmoid_grouped_64_8);
    instance!(Draft, sigmoid_grouped_128_4);

    /// The host's rule at `e` experts and `used` slots.
    fn experts(e: usize, used: usize) -> Experts {
        Experts {
            n_expert: e,
            n_used: used,
            ff: 1,
            n_shared: 1,
            shared_width: 1,
            weights_scale: SCALE,
            weights_norm: true,
            groups: Some(GROUPS),
        }
    }

    /// The choice again, written apart from [`Experts::pick`]: a group's score is the sum of its
    /// `best` greatest keys, a group stays when fewer than four beat it, an expert is taken in key
    /// order from the groups that stay.
    fn apart(p: &[f32], bias: &[f32], used: usize, best: usize) -> Vec<u32> {
        let keys: Vec<f32> = p.iter().zip(bias).map(|(p, b)| p + b).collect();
        let width = keys.len() / GROUPS.count as usize;
        let sums: Vec<f32> = keys
            .chunks(width)
            .map(|g| {
                let mut g = g.to_vec();
                g.sort_by(|a, b| b.total_cmp(a));
                g[..best.min(width)].iter().sum()
            })
            .collect();
        let stays = |g: usize| {
            let ahead = |o: usize| sums[o] > sums[g] || (sums[o] == sums[g] && o < g);
            (0..sums.len()).filter(|&o| ahead(o)).count() < GROUPS.used as usize
        };
        let mut ids: Vec<usize> = (0..keys.len()).filter(|e| stays(e / width)).collect();
        ids.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]).then(a.cmp(&b)));
        ids[..used].iter().map(|&e| e as u32).collect()
    }

    /// Token `t`'s rows of `r`.
    fn row<I: Inst>(r: &Routed, t: usize) -> (&[f32], &[u32], &[f32]) {
        (
            &r.probs[t * I::E..(t + 1) * I::E],
            &r.ids[t * I::USED..(t + 1) * I::USED],
            &r.weights[t * I::USED..(t + 1) * I::USED],
        )
    }

    /// Tokens of `r` whose ids or weights are not the host twin's on the launch's own scores.
    fn off_twin<I: Inst>(r: &Routed, bias: &[f32]) -> Result<Vec<usize>, GateError> {
        let rule = experts(I::E, I::USED);
        let mut off = Vec::new();
        for t in 0..r.ids.len() / I::USED {
            let (p, ids, weights) = row::<I>(r, t);
            let want = rule.pick(p, bias)?;
            if want.ids != ids || !bits_equal(&want.weights, weights) {
                off.push(t);
            }
        }
        Ok(off)
    }

    /// The worst distance of `r`'s scores from `σ` of the f64 dot over their band: the row's f32
    /// error carried by the sigmoid's slope (at most ¼), then the sigmoid's own roundings.
    fn worst_score<I: Inst>(w: &[f32], x: &[f32], r: &Routed) -> f64 {
        let mut worst = 0.0f64;
        for (t, xt) in x.as_chunks::<K>().0.iter().enumerate() {
            let (p, ..) = row::<I>(r, t);
            for (e, &pe) in p.iter().enumerate() {
                let (mut dot, mut mag) = (0.0f64, 0.0f64);
                for (&a, &b) in w[e * K..(e + 1) * K].iter().zip(xt) {
                    let v = f64::from(a) * f64::from(b);
                    dot += v;
                    mag += v.abs();
                }
                let want = 1.0 / (1.0 + (-dot).exp());
                let band = 0.25 * gamma(DOT_ROUNDINGS) * mag + SIGMOID_UNITS * U * want;
                let d = (f64::from(pe) - want).abs() / band;
                worst = worst.max(if d.is_nan() { f64::INFINITY } else { d });
            }
        }
        worst
    }

    /// Clause 1.
    fn random<I: Inst>(gpu: &Gpu, g32: &Gemm32Kernels, k: &I) -> Result<bool, GateError> {
        let s = gpu.stream();
        let mut r = GateRng(0x726f_7574 + I::E as u64);
        let lim = (3.0 / K as f32).sqrt();
        let w: Vec<f32> = (0..I::E * K).map(|_| r.uni(-lim, lim)).collect();
        let x: Vec<f32> = (0..TOKENS * K).map(|_| r.uni(-2.0, 2.0)).collect();
        let bias: Vec<f32> = (0..I::E).map(|_| r.uni(-0.2, 0.2)).collect();
        let wd = DeviceTensor::upload(s, &w, I::E, K)?;
        let bd = DeviceBuffer::from_host(s, &bias)?;
        let a = Tokens {
            g32,
            w: &wd,
            x: &x,
            bias: &bd,
            pick: None,
        };
        let steps = k.steps(gpu, &a, gpu.unlabelled_sink())?;
        let batch = k.batch(gpu, &a, gpu.unlabelled_sink())?;
        let word = gpu.take_fault()?;
        let off = off_twin::<I>(&steps, &bias)?;
        let worst = worst_score::<I>(&w, &x, &steps);
        let rule = experts(I::E, I::USED);
        let free = Experts {
            groups: None,
            ..rule
        };
        let width = I::E / GROUPS.count as usize;
        let zeros = vec![0.0f32; I::E];
        let mut agree = true;
        // Tokens at which each changed rule leaves the card's pick.
        let mut seen = [0usize; 5];
        for t in 0..TOKENS {
            let (p, ids, weights) = row::<I>(&steps, t);
            agree &= apart(p, &bias, I::USED, 2) == ids;
            let biased: Vec<f32> = p.iter().zip(&bias).map(|(p, b)| p + b).collect();
            for (n, differs) in seen.iter_mut().zip([
                free.pick(p, &bias)?.ids != ids,
                apart(p, &bias, I::USED, 1) != ids,
                apart(p, &bias, I::USED, width) != ids,
                rule.pick(p, &zeros)?.ids != ids,
                !bits_equal(&rule.pick(&biased, &zeros)?.weights, weights),
            ]) {
                *n += usize::from(differs);
            }
        }
        let same = steps.same(&batch);
        let pass = off.is_empty()
            && agree
            && worst <= 1.0
            && same
            && steps.drained
            && word.is_none()
            && seen.iter().all(|&n| n > 0);
        println!(
            "router {} random: {TOKENS} tokens of {K}: ids and weights off the host twin at tokens \
             {off:?}; the rule written apart agrees {agree}; worst |score − f64| / band {worst:.3} \
             (<= 1); the batch pair bit for bit the one-token launches {same}; tickets drained {}; \
             fault={}; tokens a changed rule leaves (no groups, a group's best alone, its whole sum, \
             no bias, biased weights) {seen:?} {}",
            I::NAME,
            steps.drained,
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The router's weight whose logits for the one-hot token `t` are `logits[t · e ..]`: column `t`
    /// of row `e` holds the logit, and every other product is a zero.
    fn planted(logits: &[f32], e: usize) -> (Vec<f32>, Vec<f32>) {
        let t = logits.len() / e;
        let mut w = vec![0.0f32; e * K];
        let mut x = vec![0.0f32; t * K];
        for (i, row) in logits.chunks_exact(e).enumerate() {
            x[i * K + i] = 1.0;
            for (j, &l) in row.iter().enumerate() {
                w[j * K + i] = l;
            }
        }
        (w, x)
    }

    /// The choice with every tie to the higher id: the rule over the experts in reverse order.
    fn higher(rule: &Experts, p: &[f32], bias: &[f32]) -> Result<Vec<u32>, GateError> {
        let rev = |v: &[f32]| v.iter().rev().copied().collect::<Vec<f32>>();
        let ids = rule.pick(&rev(p), &rev(bias))?.ids;
        Ok(ids.iter().map(|&i| p.len() as u32 - 1 - i).collect())
    }

    /// Clause 2.
    fn ties<I: Inst>(gpu: &Gpu, g32: &Gemm32Kernels, k: &I) -> Result<bool, GateError> {
        let width = I::E / GROUPS.count as usize;
        let mut logits: Vec<f32> = Vec::new();
        let mut want: Vec<(usize, Vec<u32>)> = Vec::new();
        let mut plant = |base: f32, set: &[(usize, f32)], ids: Option<Vec<usize>>| {
            let mut row = vec![base; I::E];
            for &(e, l) in set {
                row[e] = l;
            }
            if let Some(ids) = ids {
                // In rank order: a narrower instance keeps the first of them.
                let ids = ids[..I::USED].iter().map(|&e| e as u32).collect();
                want.push((logits.len() / I::E, ids));
            }
            logits.extend(row);
        };
        // Every key equal: the four lower groups, then their eight lowest experts.
        plant(-1.0, &[], Some((0..8).collect()));
        // Groups 0..4 stay by their pairs; the eighth place is a tie of experts in three of them.
        let at = |g: usize, i: usize| g * width + i;
        let seven: Vec<(usize, f32)> = (0..7)
            .map(|i| (at(i % 4, i / 4), 3.0 - i as f32 * 0.25))
            .collect();
        let tied = [(at(3, 5), 0.5), (at(2, 6), 0.5), (at(1, 7), 0.5)];
        let mut ids: Vec<usize> = seven.iter().map(|&(e, _)| e).collect();
        ids.push(at(1, 7));
        plant(-3.0, &[seven, tied.to_vec()].concat(), Some(ids));
        // Groups 1, 3 and 7 stay; groups 4 and 6 hold the same pair and tie for the fourth place.
        let mut set = Vec::new();
        for (n, g) in [1usize, 3, 7].into_iter().enumerate() {
            set.extend([
                (at(g, 2), 4.0 - n as f32 * 0.5),
                (at(g, 4), 3.75 - n as f32 * 0.5),
            ]);
        }
        let mut ids: Vec<usize> = Vec::new();
        for n in 0..3 {
            ids.extend([set[2 * n].0, set[2 * n + 1].0]);
        }
        for g in [6usize, 4] {
            set.extend([(at(g, 1), 1.5), (at(g, 3), 1.25)]);
        }
        ids.extend([at(4, 1), at(4, 3)]);
        plant(-3.0, &set, Some(ids));
        // Random rows of four levels, about 2, 4 and 12 experts on the upper three: ties at every rank
        // and among the groups' sums.
        let mut r = GateRng(0x7469_6573);
        for _ in 0..200 {
            let row: Vec<(usize, f32)> = (0..I::E)
                .map(|e| match r.below(I::E / 2) {
                    0 => (e, 1.0),
                    1..3 => (e, 0.5),
                    3..9 => (e, 0.0),
                    _ => (e, -1.0),
                })
                .collect();
            plant(0.0, &row, None);
        }
        let tokens = logits.len() / I::E;
        let (w, x) = planted(&logits, I::E);
        let s = gpu.stream();
        let bias = vec![0.0f32; I::E];
        let wd = DeviceTensor::upload(s, &w, I::E, K)?;
        let bd = DeviceBuffer::from_host(s, &bias)?;
        let a = Tokens {
            g32,
            w: &wd,
            x: &x,
            bias: &bd,
            pick: None,
        };
        let steps = k.steps(gpu, &a, gpu.unlabelled_sink())?;
        let same = steps.same(&k.batch(gpu, &a, gpu.unlabelled_sink())?);
        let word = gpu.take_fault()?;
        let off = off_twin::<I>(&steps, &bias)?;
        let named = want
            .iter()
            .all(|(t, ids)| row::<I>(&steps, *t).1 == ids.as_slice());
        let rule = experts(I::E, I::USED);
        let mut moved = 0usize;
        for t in 0..tokens {
            let (p, ids, _) = row::<I>(&steps, t);
            moved += usize::from(higher(&rule, p, &bias)? != ids);
        }
        let pass = off.is_empty() && named && same && word.is_none() && moved > tokens / 2;
        println!(
            "router {} ties: {tokens} tokens of planted ties: off the host twin at {off:?}; the \
             three named picks (every key equal, a tie for the eighth place, a tie for the fourth \
             group) are the lower ids {named}; the batch pair the same bits {same}; fault={}; the \
             higher-id rule differs at {moved} {}",
            I::NAME,
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 3.
    fn faults<I: Inst>(gpu: &Gpu, g32: &Gemm32Kernels, k: &I) -> Result<Vec<bool>, GateError> {
        let s = gpu.stream();
        let width = I::E / GROUPS.count as usize;
        // Group 7 is the one every token drops: its logits lie under the others'.
        let mut r = GateRng(0x6661_756c);
        let mut logits: Vec<f32> = (0..3 * I::E).map(|_| r.uni(-1.0, 1.0)).collect();
        for row in logits.chunks_exact_mut(I::E) {
            row[7 * width..].fill(-6.0);
        }
        let (w, x) = planted(&logits, I::E);
        let wd = DeviceTensor::upload(s, &w, I::E, K)?;
        let clean = vec![0.0f32; I::E];
        let mut nan = clean.clone();
        nan[7 * width + 3] = f32::NAN;
        let mut huge = clean.clone();
        huge[7 * width] = f32::MAX;
        huge[7 * width + 1] = f32::MAX;
        let mut out = Vec::new();
        for (layer, what, plant) in [
            (40usize, "a NaN bias in a dropped group", &nan),
            (41, "a group whose pair sums past f32", &huge),
        ] {
            for (at, one) in [("one token", true), ("batch", false)] {
                let what = format!("router {} {at}: {what}", I::NAME);
                let layer = layer + 10 * usize::from(!one);
                out.push(fault_clause(
                    gpu,
                    (layer, FaultSite::Router, &what),
                    |sink, planted| {
                        let bias = if planted { plant } else { &clean };
                        let bd = DeviceBuffer::from_host(s, bias)?;
                        let a = Tokens {
                            g32,
                            w: &wd,
                            x: &x,
                            bias: &bd,
                            pick: None,
                        };
                        let got = if one {
                            k.steps(gpu, &a, sink)?
                        } else {
                            k.batch(gpu, &a, sink)?
                        };
                        Ok(if planted {
                            got.weights.iter().all(|v| v.is_nan())
                                && experts(I::E, I::USED)
                                    .pick(&got.probs[..I::E], bias)
                                    .is_err()
                        } else {
                            off_twin::<I>(&got, bias)?.is_empty()
                        })
                    },
                )?);
            }
        }
        Ok(out)
    }

    /// [`apart`] with a second bias: the groups are the ones [`apart`] takes every expert of when asked
    /// for as many as four groups hold, and the experts of those are taken in the order of `pick`'s keys.
    fn apart_steered(p: &[f32], bias: &[f32], pick: &[f32], used: usize) -> Vec<u32> {
        let width = p.len() / GROUPS.count as usize;
        let stays = {
            let ids = apart(p, bias, GROUPS.used as usize * width, 2);
            let mut stays = [false; GROUPS.count as usize];
            for &e in &ids {
                stays[e as usize / width] = true;
            }
            stays
        };
        let mut ids: Vec<usize> = (0..p.len()).filter(|e| stays[e / width]).collect();
        let key = |e: usize| p[e] + pick[e];
        ids.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        ids[..used].iter().map(|&e| e as u32).collect()
    }

    /// Clause 3b.
    fn steered<I: Inst>(gpu: &Gpu, g32: &Gemm32Kernels, k: &I) -> Result<Vec<bool>, GateError> {
        /// The amount, and the experts of eight it is on.
        const BONUS: f32 = 0.1;
        const HELD: usize = 3;
        let s = gpu.stream();
        let mut r = GateRng(0x7374_6565 + I::E as u64);
        let lim = (3.0 / K as f32).sqrt();
        let w: Vec<f32> = (0..I::E * K).map(|_| r.uni(-lim, lim)).collect();
        let x: Vec<f32> = (0..TOKENS * K).map(|_| r.uni(-2.0, 2.0)).collect();
        let bias: Vec<f32> = (0..I::E).map(|_| r.uni(-0.2, 0.2)).collect();
        let held: Vec<bool> = (0..I::E).map(|_| r.below(8) < HELD).collect();
        let pick: Vec<f32> = bias
            .iter()
            .zip(&held)
            .map(|(b, &h)| if h { b + BONUS } else { *b })
            .collect();
        let wd = DeviceTensor::upload(s, &w, I::E, K)?;
        let bd = DeviceBuffer::from_host(s, &bias)?;
        let pd = DeviceBuffer::from_host(s, &pick)?;
        let a = Tokens {
            g32,
            w: &wd,
            x: &x,
            bias: &bd,
            pick: Some(&pd),
        };
        let steps = k.steps(gpu, &a, gpu.unlabelled_sink())?;
        let same = steps.same(&k.batch(gpu, &a, gpu.unlabelled_sink())?);
        let word = gpu.take_fault()?;
        let rule = experts(I::E, I::USED);
        let (mut off, mut agree) = (Vec::new(), true);
        let mut seen = [0usize; 3];
        let (mut on, mut plain_on) = (0usize, 0usize);
        let count = |ids: &[u32]| ids.iter().filter(|&&e| held[e as usize]).count();
        for t in 0..TOKENS {
            let (p, ids, weights) = row::<I>(&steps, t);
            let want = rule.pick_steered(p, &bias, &pick)?;
            if want.ids != ids || !bits_equal(&want.weights, weights) {
                off.push(t);
            }
            agree &= apart_steered(p, &bias, &pick, I::USED) == ids;
            let plain = rule.pick(p, &bias)?;
            on += count(ids);
            plain_on += count(&plain.ids);
            let sum: f32 = ids.iter().map(|&e| p[e as usize] + pick[e as usize]).sum();
            let carried: Vec<f32> = ids
                .iter()
                .map(|&e| (p[e as usize] + pick[e as usize]) / sum * SCALE)
                .collect();
            for (n, differs) in seen.iter_mut().zip([
                rule.pick(p, &pick)?.ids != ids,
                plain.ids != ids,
                !bits_equal(&carried, weights),
            ]) {
                *n += usize::from(differs);
            }
        }
        let pass = off.is_empty()
            && agree
            && same
            && steps.drained
            && word.is_none()
            && on > plain_on
            && seen.iter().all(|&n| n > 0);
        println!(
            "router {} steered: {TOKENS} tokens, +{BONUS} on {} of {} experts: ids and weights off the \
             host twin at tokens {off:?}; the rule written apart agrees {agree}; the batch pair bit for \
             bit the one-token launches {same}; tickets drained {}; fault={}; picks on those experts \
             {plain_on} -> {on} of {}; tokens a changed rule leaves (the amount on the groups too, no \
             amount, weights that carry it) {seen:?} {}",
            I::NAME,
            held.iter().filter(|&&h| h).count(),
            I::E,
            steps.drained,
            fault_text(word),
            TOKENS * I::USED,
            verdict(pass)
        );
        let mut out = vec![pass];
        // An expert the first token keeps, so its group stays.
        let first = rule.pick(&steps.probs[..I::E], &bias)?.ids[0] as usize;
        let mut open = bias.clone();
        open[first] = f32::NAN;
        for (layer, at, one) in [(42usize, "one token", true), (52, "batch", false)] {
            let what = format!("router {} {at}: a NaN amount in a kept group", I::NAME);
            out.push(fault_clause(
                gpu,
                (layer, FaultSite::Router, &what),
                |sink, planted| {
                    let pd = DeviceBuffer::from_host(s, if planted { &open } else { &bias })?;
                    let a = Tokens {
                        g32,
                        w: &wd,
                        x: &x[..K],
                        bias: &bd,
                        pick: Some(&pd),
                    };
                    let got = if one {
                        k.steps(gpu, &a, sink)?
                    } else {
                        k.batch(gpu, &a, sink)?
                    };
                    // A clean amount is the bias, whose choice is the plain one.
                    Ok(planted || off_twin::<I>(&got, &bias)?.is_empty())
                },
            )?);
        }
        Ok(out)
    }

    fn instance<I: Inst>(gpu: &Gpu, g32: &Gemm32Kernels) -> Result<Vec<bool>, GateError> {
        let k = I::load(gpu.context())?;
        let mut out = vec![random(gpu, g32, &k)?, ties(gpu, g32, &k)?];
        out.extend(faults(gpu, g32, &k)?);
        out.extend(steered(gpu, g32, &k)?);
        Ok(out)
    }

    /// Clauses 1 to 3b at every instance.
    pub fn run(gpu: &Gpu) -> Result<Vec<bool>, GateError> {
        let g32 = Gemm32Kernels::load(gpu.context())?;
        let mut out = instance::<Full>(gpu, &g32)?;
        out.extend(instance::<Cut>(gpu, &g32)?);
        out.extend(instance::<Draft>(gpu, &g32)?);
        Ok(out)
    }
}

#[cfg(feature = "gpu")]
mod index {
    use super::gate::{fault_clause, fault_text, refused_by};
    use bloomery_gpu::kpool::{DIM, KpoolKernels, MAX_HEADS, RopedScoreArgs, ScoreArgs};
    use bloomery_gpu::latent::{
        INDEX_HEAD, INDEX_ROW, IndexKeyRawArgs, IndexPoolLnRopeArgs, LatentKernels, POOL, ROT,
        Rows, index_key_raw_append_host, index_pool_ln_rope_host, pools_for,
    };
    use bloomery_gpu::qsa::{QsaKernels, TopkArgs, list_width, scored};
    use bloomery_gpu::{DeviceTensor, FaultSink, FaultSite, Gpu};
    use bloomery_gpu_gates::index_rule::{
        IndexNorm, Lcg, PoolIn, PoolMut, ScoreIn, ScoreMut, ScoreRef, diff_u16, f16_over_band,
        pool_ref, rope_rows, score_ref, widen,
    };
    use bloomery_gpu_gates::{GateError, NAN_F16, bits_equal, verdict};
    use cuda_core::{CudaStream, DeviceBuffer};
    use model::arch::ling33::rows::Move;
    use runtime::qsa::{Tie, select_pools_by};

    /// `attention.indexer.head_count`.
    const HEADS: usize = 32;
    /// Pools a row keeps: the budget of 512.
    const KEPT: usize = 512;
    const WIDTH: usize = list_width(KEPT);
    /// The score and top-k clauses' cache height.
    const CTX: usize = 16_384;
    /// `rope.freq_base`.
    const BASE: Option<f64> = Some(2e7);
    /// The indexer LayerNorm's epsilon.
    const EPS: f32 = 1e-6;
    /// The head weights' scale: the publisher's scores are the plain weighted sum.
    const SCALE: f32 = 1.0;
    /// What the lists are poisoned with.
    const LIST_POISON: u32 = u32::MAX;
    /// A row's count that sees exactly the kept pools, the last one that does, the first that
    /// selects (its own pool among them), the next, and two long ones.
    const COUNTS: [u32; 6] = [2048, 2051, 2052, 2053, 9000, 16_384];
    /// The deep clause's cache height.
    const DEEP: usize = 262_144;
    /// Its rows' counts: one whose last position is past 65,535 and whose own pool is complete, the
    /// last one whose own pool is unfinished, and the full cache.
    const DEEP_COUNTS: [u32; 3] = [65_540, 262_143, 262_144];
    /// What a load does to every tensor that holds index channels.
    const MOVE: Move = Move::HeadToTail {
        head: INDEX_HEAD,
        rope: ROT,
    };
    const _: () = assert!(HEADS == MAX_HEADS && DIM == INDEX_HEAD);

    struct Cx<'a> {
        gpu: &'a Gpu,
        lk: LatentKernels,
        kk: KpoolKernels,
        qk: QsaKernels,
    }

    /// The indexer's weights past its projections, in the kernels' channel order.
    struct Head {
        ape: Vec<f32>,
        w: Vec<f32>,
        b: Vec<f32>,
    }

    impl Head {
        fn random(r: &mut Lcg) -> Head {
            Head {
                ape: r.fill(POOL * INDEX_HEAD, -1.0, 1.0),
                w: r.fill(INDEX_HEAD, 0.5, 1.5),
                b: r.fill(INDEX_HEAD, -0.5, 0.5),
            }
        }

        /// The pool launch as the f64 rule reads it.
        fn rule<'a>(&'a self, table: &'a [f32], ctx: usize) -> PoolIn<'a> {
            PoolIn {
                ape: &self.ape,
                norm: IndexNorm::Layer {
                    w: &self.w,
                    b: &self.b,
                },
                table,
                eps: EPS,
                ctx,
            }
        }
    }

    /// Where a token's key and gate lie in its row of projections.
    #[derive(Clone, Copy)]
    struct Cols {
        stride: usize,
        k_off: usize,
        g_off: usize,
    }

    /// Which roped entry a score launch runs.
    #[derive(Clone, Copy)]
    enum Pools {
        Complete,
        BeforeTail,
    }

    /// `kpool_score_roped`'s query, weights and table over rows of live counts `counts` in a cache of
    /// `ctx` positions.
    struct Query<'a> {
        q: &'a [f32],
        w: &'a [f32],
        counts: &'a [u32],
        ctx: usize,
        table: &'a [f32],
        plane: &'a [u16],
    }

    impl Cx<'_> {
        fn stream(&self) -> &CudaStream {
            self.gpu.stream()
        }

        fn append(
            &self,
            sink: FaultSink,
            x: &[f32],
            at: Cols,
            pos: &[u32],
            ctx: usize,
            cache: &[u16],
        ) -> Result<Vec<u16>, GateError> {
            let s = self.stream();
            let x = DeviceBuffer::from_host(s, x)?;
            let pb = DeviceBuffer::from_host(s, pos)?;
            let mut c = DeviceTensor::upload(s, cache, cache.len() / INDEX_ROW, INDEX_ROW)?;
            self.lk.enqueue_index_key_raw_append(
                s,
                IndexKeyRawArgs {
                    rows: Rows {
                        x: &x,
                        stride: at.stride,
                        m: pos.len(),
                    },
                    k_off: at.k_off,
                    g_off: at.g_off,
                    pos: &pb,
                    ctx,
                    fault: sink,
                    cache: &mut c,
                },
            )?;
            s.synchronize()?;
            Ok(c.buf().to_host_vec(s)?)
        }

        /// The pools `counts` complete over `cache`, into a plane of NaN.
        fn pool(
            &self,
            sink: FaultSink,
            cache: &[u16],
            h: &Head,
            table: &[f32],
            counts: &[u32],
            ctx: usize,
        ) -> Result<Vec<u16>, GateError> {
            let s = self.stream();
            let pools = pools_for(ctx);
            let cache = DeviceTensor::upload(s, cache, cache.len() / INDEX_ROW, INDEX_ROW)?;
            let ape = DeviceBuffer::from_host(s, &h.ape)?;
            let (w, b) = (
                DeviceBuffer::from_host(s, &h.w)?,
                DeviceBuffer::from_host(s, &h.b)?,
            );
            let table = DeviceBuffer::from_host(s, table)?;
            let n_keys = DeviceBuffer::from_host(s, counts)?;
            let mut pooled =
                DeviceTensor::upload(s, &vec![NAN_F16; pools * INDEX_HEAD], pools, INDEX_HEAD)?;
            self.lk.enqueue_index_pool_ln_rope(
                s,
                IndexPoolLnRopeArgs {
                    cache: &cache,
                    ape: &ape,
                    w: &w,
                    b: &b,
                    table: &table,
                    n_keys: &n_keys,
                    eps: EPS,
                    ctx,
                    m: counts.len(),
                    fault: sink,
                    pooled: &mut pooled,
                },
            )?;
            s.synchronize()?;
            Ok(pooled.buf().to_host_vec(s)?)
        }

        /// The score pass `which` over `a`'s rows into NaN scores.
        fn score(
            &self,
            sink: FaultSink,
            a: &Query<'_>,
            which: Pools,
        ) -> Result<Vec<f32>, GateError> {
            let s = self.stream();
            let q = DeviceBuffer::from_host(s, a.q)?;
            let w = DeviceBuffer::from_host(s, a.w)?;
            let n_keys = DeviceBuffer::from_host(s, a.counts)?;
            let table = DeviceBuffer::from_host(s, a.table)?;
            let pooled = DeviceTensor::upload(s, a.plane, a.plane.len() / DIM, DIM)?;
            let tokens = a.counts.len();
            let mut scores =
                DeviceBuffer::from_host(s, &vec![f32::NAN; tokens * pools_for(a.ctx)])?;
            let keys = a.counts.iter().map(|&c| c as usize).max().unwrap_or(0);
            let args = RopedScoreArgs {
                q: &q,
                w: &w,
                n_keys: &n_keys,
                table: &table,
                pooled: &pooled,
                heads: HEADS,
                tokens,
                ctx: a.ctx,
                keys: keys.clamp(1, a.ctx),
                kept: KEPT,
                scale: SCALE,
                fault: sink,
                scores: &mut scores,
            };
            match which {
                Pools::Complete => self.kk.enqueue_score_roped(s, args)?,
                Pools::BeforeTail => self.kk.enqueue_score_tail(s, args)?,
            }
            s.synchronize()?;
            Ok(scores.to_host_vec(s)?)
        }

        /// GLM-5.3's unturned score pass over the same inputs.
        fn score_plain(&self, a: &Query<'_>) -> Result<Vec<f32>, GateError> {
            let s = self.stream();
            let q = DeviceBuffer::from_host(s, a.q)?;
            let w = DeviceBuffer::from_host(s, a.w)?;
            let n_keys = DeviceBuffer::from_host(s, a.counts)?;
            let pooled = DeviceTensor::upload(s, a.plane, a.plane.len() / DIM, DIM)?;
            let tokens = a.counts.len();
            let mut scores =
                DeviceBuffer::from_host(s, &vec![f32::NAN; tokens * pools_for(a.ctx)])?;
            self.kk.enqueue_score(
                s,
                ScoreArgs {
                    q: &q,
                    w: &w,
                    n_keys: &n_keys,
                    pooled: &pooled,
                    tokens,
                    ctx: a.ctx,
                    kept: KEPT,
                    scale: SCALE,
                    fault: self.gpu.unlabelled_sink(),
                    scores: &mut scores,
                },
            )?;
            s.synchronize()?;
            Ok(scores.to_host_vec(s)?)
        }

        /// The top-k pass over `scores` into poisoned lists: the lists and their lengths.
        fn topk(&self, counts: &[u32], scores: &[f32]) -> Result<(Vec<u32>, Vec<u32>), GateError> {
            let s = self.stream();
            let m = counts.len();
            let n_keys = DeviceBuffer::from_host(s, counts)?;
            let sc = DeviceBuffer::from_host(s, scores)?;
            let mut list = DeviceBuffer::from_host(s, &vec![LIST_POISON; m * WIDTH])?;
            let mut n_sel = DeviceBuffer::from_host(s, &vec![LIST_POISON; m])?;
            self.qk.enqueue_topk(
                s,
                TopkArgs {
                    n_keys: &n_keys,
                    scores: &sc,
                    ctx: CTX,
                    kept: KEPT,
                    width: WIDTH,
                    m,
                    list: &mut list,
                    n_sel: &mut n_sel,
                },
            )?;
            s.synchronize()?;
            Ok((list.to_host_vec(s)?, n_sel.to_host_vec(s)?))
        }
    }

    /// `n` tokens' projection rows: the key uniform on ±3 and the gate on ±6 at `at`'s columns, NaN
    /// in every column no kernel reads.
    fn projections(r: &mut Lcg, n: usize, at: Cols) -> Vec<f32> {
        let mut x = vec![f32::NAN; n * at.stride];
        for row in x.chunks_exact_mut(at.stride) {
            row[at.k_off..][..INDEX_HEAD].copy_from_slice(&r.fill(INDEX_HEAD, -3.0, 3.0));
            row[at.g_off..][..INDEX_HEAD].copy_from_slice(&r.fill(INDEX_HEAD, -6.0, 6.0));
        }
        x
    }

    /// Clause 4: 48 tokens from position 40 of a ring of 64.
    fn append(cx: &Cx<'_>) -> Result<bool, GateError> {
        let mut r = Lcg(0x6170_706e);
        let at = Cols {
            stride: 448,
            k_off: 160,
            g_off: 24,
        };
        let (m, ctx, ring) = (48usize, 2048usize, 64usize);
        let x = projections(&mut r, m, at);
        let pos: Vec<u32> = (0..m).map(|t| (40 + t) as u32).collect();
        let init = vec![NAN_F16; ring * INDEX_ROW];
        let card = cx.append(cx.gpu.unlabelled_sink(), &x, at, &pos, ctx, &init)?;
        let word = cx.gpu.take_fault()?;
        let host = |k_off, g_off| {
            let mut c = init.clone();
            let sites = index_key_raw_append_host(&x, (at.stride, k_off, g_off), &pos, ctx, &mut c);
            (c, sites)
        };
        let (want, sites) = host(at.k_off, at.g_off);
        let differ = diff_u16(&card, &want);
        let swapped = diff_u16(&card, &host(at.g_off, at.k_off).0);
        let untouched = (0..ring)
            .filter(|s| !pos.iter().any(|&p| p as usize % ring == *s))
            .all(|s| card[s * INDEX_ROW..][..INDEX_ROW] == init[..INDEX_ROW]);
        let pass = differ == 0 && sites == 0 && word.is_none() && swapped > 0 && untouched;
        println!(
            "append {m} tokens from position 40 over a ring of {ring}: bits off the host twin \
             {differ}/{} host_sites={sites:#x}; slots no token holds as they were {untouched}; key \
             and gate exchanged differ at {swapped}; fault={} {}",
            card.len(),
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// `rows` raw index rows.
    fn raw_rows(r: &mut Lcg, rows: usize) -> Vec<u16> {
        (0..rows)
            .flat_map(|_| {
                let mut row = r.f16(INDEX_HEAD, -3.0, 3.0);
                row.extend(r.f16(INDEX_HEAD, -6.0, 6.0));
                row
            })
            .collect()
    }

    /// Clause 5.
    fn pool(cx: &Cx<'_>) -> Result<bool, GateError> {
        let rows = 2048usize;
        let mut r = Lcg(0x706f_6f6c);
        let cache = raw_rows(&mut r, rows);
        let h = Head::random(&mut r);
        let table = rope_rows(rows, BASE);
        let counts: Vec<u32> = (1..=rows as u32).collect();
        let card = cx.pool(cx.gpu.unlabelled_sink(), &cache, &h, &table, &counts, rows)?;
        let word = cx.gpu.take_fault()?;
        let mut want = vec![NAN_F16; card.len()];
        let parts = (&h.ape[..], &h.w[..], &h.b[..], &table[..]);
        let sites = index_pool_ln_rope_host(&cache, parts, &counts, EPS, rows, &mut want);
        let differ = diff_u16(&card, &want);
        let muts = [
            PoolMut::NoApe,
            PoolMut::PlainMean,
            PoolMut::TurnLast,
            PoolMut::NoNorm,
            PoolMut::NoCentre,
            PoolMut::NoBias,
        ];
        let mut killed = [false; 6];
        let mut worst = 0.0f64;
        let p = h.rule(&table, rows);
        for (j, got) in card.as_chunks::<INDEX_HEAD>().0.iter().enumerate() {
            let (y, band) = pool_ref(&cache, &p, j, PoolMut::Base);
            for d in 0..INDEX_HEAD {
                worst = worst.max(f16_over_band(got[d], y[d], band[d]));
            }
            for (k, mu) in killed.iter_mut().zip(muts) {
                let (y, _) = pool_ref(&cache, &p, j, mu);
                *k |= (0..INDEX_HEAD).any(|d| f16_over_band(got[d], y[d], band[d]) > 1.0);
            }
        }
        let pass =
            differ == 0 && sites == 0 && word.is_none() && worst <= 1.0 && killed == [true; 6];
        println!(
            "pool {} pools: plane bits off the host twin {differ}/{} host_sites={sites:#x} fault={}; \
             worst |card − f64| / band {worst:.3} (<= 1); mutants past the band (no position bias, \
             plain mean, turn at the last position, no scale, no centre, no bias) {killed:?} {}",
            rows / POOL,
            card.len(),
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 6.
    fn ring(cx: &Cx<'_>) -> Result<bool, GateError> {
        let (n, ring, chunk) = (2048usize, 64usize, 61usize);
        let mut r = Lcg(0x7269_6e67);
        let at = Cols {
            stride: INDEX_ROW,
            k_off: 0,
            g_off: INDEX_HEAD,
        };
        let x = projections(&mut r, n, at);
        let h = Head::random(&mut r);
        let table = rope_rows(n, BASE);
        let all: Vec<u32> = (0..n as u32).collect();
        let sink = cx.gpu.unlabelled_sink();
        let dense = cx.append(sink, &x, at, &all, n, &vec![NAN_F16; n * INDEX_ROW])?;
        let counts: Vec<u32> = (1..=n as u32).collect();
        let want = cx.pool(sink, &dense, &h, &table, &counts, n)?;
        let mut rows = vec![NAN_F16; ring * INDEX_ROW];
        let mut got = vec![NAN_F16; want.len()];
        for p0 in (0..n).step_by(chunk) {
            let m = chunk.min(n - p0);
            let xs = &x[p0 * at.stride..(p0 + m) * at.stride];
            rows = cx.append(sink, xs, at, &all[p0..p0 + m], n, &rows)?;
            let plane = cx.pool(sink, &rows, &h, &table, &counts[p0..p0 + m], n)?;
            for (dst, &v) in got.iter_mut().zip(&plane) {
                if v != NAN_F16 {
                    *dst = v;
                }
            }
        }
        let word = cx.gpu.take_fault()?;
        let differ = diff_u16(&got, &want);
        let pass = differ == 0 && word.is_none() && !want.contains(&NAN_F16);
        println!(
            "ring {n} positions: the march over {ring} rows in launches of {chunk} differs from the \
             dense cache at {differ}/{} plane bits; fault={} {}",
            want.len(),
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// One head turned as the publisher turns it: adjacent pairs of the leading [`ROT`] channels.
    fn turn_leading(v: &mut [f64], cs: &[f32]) {
        for i in 0..ROT / 2 {
            let (a, b) = (v[2 * i], v[2 * i + 1]);
            let (c, s) = (f64::from(cs[2 * i]), f64::from(cs[2 * i + 1]));
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = a * s + b * c;
        }
    }

    /// Clause 7: the publisher's selector on its own channel order.
    fn leading(cx: &Cx<'_>) -> Result<bool, GateError> {
        let n = 64usize;
        let mut r = Lcg(0x6861_6c66);
        let at = Cols {
            stride: INDEX_ROW,
            k_off: 0,
            g_off: INDEX_HEAD,
        };
        // The key and gate rows, the head and the query as the checkpoint orders the channels. An
        // f16 key and gate hold themselves, so the f64 chain and the card read the same rows.
        let x: Vec<f32> = raw_rows(&mut r, n)
            .iter()
            .map(|&b| widen(b) as f32)
            .collect();
        let h = Head::random(&mut r);
        let table = rope_rows(CTX, BASE);
        let own = |at: usize| {
            table[at * ROT..]
                .iter()
                .take(ROT)
                .copied()
                .collect::<Vec<_>>()
        };

        // pool(softmax(gate + ape)) · key, LayerNorm, then the turn at the pool's first position.
        let publisher = |j: usize| -> Vec<f64> {
            let row = |i: usize| &x[(POOL * j + i) * INDEX_ROW..][..INDEX_ROW];
            let mut y: Vec<f64> = (0..INDEX_HEAD)
                .map(|d| {
                    let z = |i: usize| {
                        f64::from(row(i)[INDEX_HEAD + d]) + f64::from(h.ape[i * INDEX_HEAD + d])
                    };
                    let e: Vec<f64> = (0..POOL).map(|i| z(i).exp()).collect();
                    let k = |i: usize| f64::from(row(i)[d]);
                    (0..POOL).map(|i| e[i] * k(i)).sum::<f64>() / e.iter().sum::<f64>()
                })
                .collect();
            let mean = y.iter().sum::<f64>() / INDEX_HEAD as f64;
            let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / INDEX_HEAD as f64;
            for (d, v) in y.iter_mut().enumerate() {
                *v = (*v - mean) / (var + f64::from(EPS)).sqrt() * f64::from(h.w[d])
                    + f64::from(h.b[d]);
            }
            turn_leading(&mut y, &own(POOL * j));
            y
        };
        // Loaded with the index channels moved, or as the file has them.
        let run = |moved: bool| -> Result<(f64, f64), GateError> {
            let load = |v: &[f32]| if moved { MOVE.apply(v, 1) } else { v.to_vec() };
            let head = Head {
                ape: load(&h.ape),
                w: load(&h.w),
                b: load(&h.b),
            };
            let pos: Vec<u32> = (0..n as u32).collect();
            let counts: Vec<u32> = (1..=n as u32).collect();
            let sink = cx.gpu.unlabelled_sink();
            let rows = cx.append(sink, &load(&x), at, &pos, n, &vec![NAN_F16; n * INDEX_ROW])?;
            let plane = cx.pool(sink, &rows, &head, &table[..n * ROT], &counts, n)?;
            let rule = head.rule(&table, n);
            // The card's rows back in the publisher's order, whichever way they were loaded.
            let back = |v: &[u16]| if moved { MOVE.undo(v, 1) } else { v.to_vec() };
            let mut worst_pool = 0.0f64;
            for j in 0..n / POOL {
                let got = back(&plane[j * INDEX_HEAD..][..INDEX_HEAD]);
                let (_, band) = pool_ref(&rows, &rule, j, PoolMut::Base);
                let band = if moved { MOVE.undo(&band, 1) } else { band };
                let want = publisher(j);
                for d in 0..INDEX_HEAD {
                    worst_pool = worst_pool.max(f16_over_band(got[d], want[d], band[d]));
                }
            }

            // Scores of one row over a plane of random keys, the query turned at its own position.
            let mut r = Lcg(0x7175_6572);
            let keys = r.f16(pools_for(CTX) * DIM, -1.0, 1.0);
            let q = r.fill(HEADS * DIM, -1.0, 1.0);
            let w = r.fill(HEADS, -1.0, 1.0);
            let c = 9002usize;
            let (lq, lk) = (
                load(&q),
                if moved {
                    MOVE.apply(&keys, 1)
                } else {
                    keys.clone()
                },
            );
            let query = Query {
                q: &lq,
                w: &w,
                counts: &[c as u32],
                ctx: CTX,
                table: &table,
                plane: &lk,
            };
            let got = cx.score(sink, &query, Pools::Complete)?;
            let base = score_ref(&rule_in(&query), 0, c, c / POOL, ScoreMut::Base);
            let mut turned: Vec<f64> = q.iter().map(|&v| f64::from(v)).collect();
            for head in turned.as_chunks_mut::<DIM>().0 {
                turn_leading(head, &own(c - 1));
            }
            let mut worst_score = 0.0f64;
            for j in 0..c / POOL {
                let k = &keys[j * DIM..][..DIM];
                let want: f64 = turned
                    .as_chunks::<DIM>()
                    .0
                    .iter()
                    .zip(&w)
                    .map(|(q, &w)| {
                        let dot: f64 = q.iter().zip(k).map(|(q, &k)| q * widen(k)).sum();
                        f64::from(w) * dot.max(0.0)
                    })
                    .sum();
                let d = (f64::from(got[j]) - want).abs() / (base.band[j] + 1e-12);
                worst_score = worst_score.max(if d.is_nan() { f64::INFINITY } else { d });
            }
            Ok((worst_pool, worst_score))
        };
        let (pool, score) = run(true)?;
        let (pool_off, score_off) = run(false)?;
        let word = cx.gpu.take_fault()?;
        let pass =
            pool <= 1.0 && score <= 1.0 && pool_off > 10.0 && score_off > 10.0 && word.is_none();
        println!(
            "leading: the publisher's rope of a head's first channels; with them moved at load the \
             worst |card − f64| / band is {pool:.3} over the pools and {score:.3} over the scores (<= \
             1), left as the file has them {pool_off:.1} and {score_off:.1} (> 10); fault={} {}",
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// `a` as the f64 score rule reads it.
    fn rule_in<'a>(a: &Query<'a>) -> ScoreIn<'a> {
        ScoreIn {
            q: a.q,
            w: a.w,
            tokens: a.counts.len(),
            heads: HEADS,
            table: a.table,
            keys: a.plane,
            scale: SCALE,
        }
    }

    /// The pools a row of count `c` scores in a cache of `ctx` positions.
    fn seen(c: u32, ctx: usize) -> usize {
        if scored(c, ctx as u32, KEPT as u32) {
            c as usize / POOL
        } else {
            0
        }
    }

    /// The worst `|card − f64| / band` of the scores `got`, infinite at one the card left NaN.
    fn score_over_band(got: &[f32], want: &[f64], band: &[f64]) -> f64 {
        got.iter()
            .zip(want)
            .zip(band)
            .map(|((&g, w), b)| {
                let d = (f64::from(g) - w).abs() / b;
                if d.is_nan() { f64::INFINITY } else { d }
            })
            .fold(0.0, f64::max)
    }

    /// The seeded inputs of clauses 8 to 10.
    struct Scene {
        q: Vec<f32>,
        w: Vec<f32>,
        table: Vec<f32>,
        plane: Vec<u16>,
    }

    impl Scene {
        fn new() -> Scene {
            let mut r = Lcg(0x7363_6f72);
            let t = COUNTS.len();
            Scene {
                q: r.fill(HEADS * DIM * t, -1.0, 1.0),
                w: r.fill(HEADS * t, -1.0, 1.0),
                table: rope_rows(CTX, BASE),
                plane: r.f16(pools_for(CTX) * DIM, -1.0, 1.0),
            }
        }

        fn query<'a>(&'a self, table: &'a [f32]) -> Query<'a> {
            Query {
                q: &self.q,
                w: &self.w,
                counts: &COUNTS,
                ctx: CTX,
                table,
                plane: &self.plane,
            }
        }
    }

    /// The card's scores and each scored row's f64 rule.
    struct Scored {
        scores: Vec<f32>,
        rules: Vec<Option<ScoreRef>>,
    }

    /// Clause 8.
    fn score(cx: &Cx<'_>, scene: &Scene) -> Result<(bool, Scored), GateError> {
        let pools = pools_for(CTX);
        let a = scene.query(&scene.table);
        let sink = cx.gpu.unlabelled_sink();
        let sc = cx.score(sink, &a, Pools::Complete)?;
        // Each row alone, and a chunk of 160 rows whose blocks walk several tiles a warp.
        let tokens = COUNTS.len();
        let pick = |v: &[f32], values: usize, of: &[usize]| -> Vec<f32> {
            (0..values)
                .flat_map(|i| of.iter().map(move |t| i * tokens + t))
                .map(|at| v[at])
                .collect()
        };
        let mut layouts = true;
        let mut rows: Vec<Vec<usize>> = (0..tokens).map(|t| vec![t]).collect();
        rows.push((0..160).map(|i| i % tokens).collect());
        for of in rows {
            let counts: Vec<u32> = of.iter().map(|&t| COUNTS[t]).collect();
            let some = Query {
                q: &pick(&scene.q, HEADS * DIM, &of),
                w: &pick(&scene.w, HEADS, &of),
                counts: &counts,
                ctx: CTX,
                table: &scene.table,
                plane: &scene.plane,
            };
            let got = cx.score(sink, &some, Pools::Complete)?;
            layouts &= of.iter().enumerate().all(|(i, &t)| {
                bits_equal(
                    &got[i * pools..(i + 1) * pools],
                    &sc[t * pools..(t + 1) * pools],
                )
            });
        }
        let word = cx.gpu.take_fault()?;
        let muts = [
            ScoreMut::NoTurn,
            ScoreMut::Scale128,
            ScoreMut::NextHead,
            ScoreMut::NoRelu,
        ];
        let (mut worst, mut nan_past, mut killed) = (0.0f64, true, [false; 4]);
        let mut rules = Vec::new();
        for (t, &c) in COUNTS.iter().enumerate() {
            let row = &sc[t * pools..(t + 1) * pools];
            let n = seen(c, CTX);
            nan_past &= row[n..].iter().all(|v| v.is_nan());
            if n == 0 {
                rules.push(None);
                continue;
            }
            let want = score_ref(&rule_in(&a), t, c as usize, n, ScoreMut::Base);
            let off = |s: &[f64]| score_over_band(&row[..n], s, &want.band);
            worst = worst.max(off(&want.score));
            for (k, mu) in killed.iter_mut().zip(muts) {
                *k |= off(&score_ref(&rule_in(&a), t, c as usize, n, mu).score) > 1.0;
            }
            rules.push(Some(want));
        }
        let pools_scored = COUNTS.map(|c| seen(c, CTX));
        let own = pools_scored == [0, 0, 513, 513, 2250, 4096];
        let pass =
            worst <= 1.0 && nan_past && layouts && own && word.is_none() && killed == [true; 4];
        println!(
            "score counts {COUNTS:?} at {HEADS} heads, {KEPT} kept: worst |card − f64| / band \
             {worst:.3} (<= 1); pools scored {:?}, a multiple of four its own among them {own}, NaN \
             past them {nan_past}; each row alone and in a chunk of 160 the same bits {layouts}; \
             fault={}; mutants past the band (no turn, scale 1/√128, head h+1's weight, no relu) \
             {killed:?} {}",
            pools_scored,
            fault_text(word),
            verdict(pass)
        );
        Ok((pass, Scored { scores: sc, rules }))
    }

    /// Clause 9.
    fn neighbours(cx: &Cx<'_>, scene: &Scene, scored: &Scored) -> Result<bool, GateError> {
        let pools = pools_for(CTX);
        let ident = rope_rows(CTX, None);
        let plain = scene.query(&ident);
        let ours = cx.score(cx.gpu.unlabelled_sink(), &plain, Pools::Complete)?;
        let glm = cx.score_plain(&plain)?;
        let tail = cx.score(
            cx.gpu.unlabelled_sink(),
            &scene.query(&scene.table),
            Pools::BeforeTail,
        )?;
        let word = cx.gpu.take_fault()?;
        // NaN slots compare by their bits: both passes leave the poison they were given.
        let same_glm = bits_equal(&ours, &glm);
        let (mut same_tail, mut compared, mut own_only) = (true, 0usize, 0usize);
        for (t, &c) in COUNTS.iter().enumerate() {
            let before = (c as usize - 1) / POOL;
            if before <= KEPT {
                continue;
            }
            let at = t * pools;
            same_tail &= bits_equal(&scored.scores[at..at + before], &tail[at..at + before]);
            compared += before;
            own_only += usize::from(
                c as usize / POOL > before
                    && tail[at + before].is_nan()
                    && scored.scores[at + before].is_finite(),
            );
        }
        let pass = same_glm && same_tail && compared > 0 && own_only == 2 && word.is_none();
        println!(
            "neighbours: under the identity turn kpool_score's bits {same_glm}; under the turn \
             kpool_score_tail's bits on {compared} pools {same_tail}, and at {own_only} rows (2) an \
             own pool that pass leaves out; fault={} {}",
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Row `c`'s list by the rule: the tokens of the `kept` best of its `c / 4` pools in pool order,
    /// `tie` at the cut, then the tail `4·(c / 4) .. c`; `0 .. c` for a row that sees at most `kept`.
    fn list_of(c: usize, scores: &[f32], tie: Tie) -> Vec<u32> {
        let n = c / POOL;
        if n <= KEPT {
            return (0..c as u32).collect();
        }
        let mut out: Vec<u32> = select_pools_by(&scores[..n], KEPT, tie)
            .iter()
            .flat_map(|&j| (0..POOL as u32).map(move |i| POOL as u32 * j + i))
            .collect();
        out.extend((POOL * n) as u32..c as u32);
        out
    }

    /// Clause 10.
    fn topk(cx: &Cx<'_>, sc: &Scored) -> Result<bool, GateError> {
        let pools = pools_for(CTX);
        // 293 distinct scores, 136 equal ones and relu zeros of both signs for the rest of 2,048
        // pools: the 512th key is a zero, and the cut takes 83 of the 1,619 tied pools.
        let mut ties = vec![f32::NAN; pools];
        for (j, v) in ties.iter_mut().enumerate().take(2048) {
            *v = if j % 7 == 0 {
                (j as f32).mul_add(1e-3, 0.5)
            } else if j % 13 == 5 {
                0.25
            } else if j % 2 == 1 {
                -0.0
            } else {
                0.0
            };
        }
        let mut counts = COUNTS.to_vec();
        let mut scores = sc.scores.clone();
        for c in [8192u32, 8195] {
            counts.push(c);
            scores.extend(&ties);
        }
        let (list, lens) = cx.topk(&counts, &scores)?;
        let word = cx.gpu.take_fault()?;
        let (mut off, mut higher) = (Vec::new(), 0usize);
        for (t, &c) in counts.iter().enumerate() {
            let row = &scores[t * pools..(t + 1) * pools];
            let want = list_of(c as usize, row, Tie::Lower);
            let got = &list[t * WIDTH..(t + 1) * WIDTH];
            let n = want.len();
            if lens[t] as usize != n
                || got[..n] != want[..]
                || got[n..].iter().any(|&v| v != LIST_POISON)
            {
                off.push(c);
            }
            higher += usize::from(list_of(c as usize, row, Tie::Higher) != want);
        }
        // As a set: each scored row's kept pools against the f64 rule's best.
        let mut sets = true;
        for (t, ru) in sc.rules.iter().enumerate() {
            let Some(ru) = ru else { continue };
            let card: Vec<usize> = (0..KEPT)
                .map(|i| list[t * WIDTH + POOL * i] as usize / POOL)
                .collect();
            let mut order: Vec<usize> = (0..ru.score.len()).collect();
            order.sort_by(|&a, &b| ru.score[b].total_cmp(&ru.score[a]).then(a.cmp(&b)));
            let cut = order[KEPT - 1];
            let near = |j: usize| (ru.score[j] - ru.score[cut]).abs() <= ru.band[j] + ru.band[cut];
            sets &= card.iter().all(|j| order[..KEPT].contains(j) || near(*j));
            sets &= order[..KEPT].iter().all(|j| card.contains(j) || near(*j));
        }
        let pass = off.is_empty() && sets && higher == 2 && word.is_none();
        println!(
            "topk counts {counts:?}: lists, lengths and the slots past them off the rule at {off:?} \
             (the lower pool of a tie); as sets the f64 rule's best within the cut's bands {sets}; \
             the higher-pool rule differs at {higher} rows (the 2 planted); fault={} {}",
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 11: the fault sites.
    fn faults(cx: &Cx<'_>, scene: &Scene) -> Result<Vec<bool>, GateError> {
        let mut r = Lcg(0x6661_756c);
        let (m, ctx) = (8usize, 64usize);
        let at = Cols {
            stride: INDEX_ROW,
            k_off: 0,
            g_off: INDEX_HEAD,
        };
        let x = projections(&mut r, m, at);
        let mut nan_gate = x.clone();
        nan_gate[3 * INDEX_ROW + INDEX_HEAD + 9] = f32::NAN;
        let pos: Vec<u32> = (0..m as u32).collect();
        let mut over_pos = pos.clone();
        over_pos[5] = ctx as u32;
        let init = vec![NAN_F16; ctx * INDEX_ROW];
        let append = |sink, x: &[f32], pos: &[u32]| -> Result<bool, GateError> {
            let mut want = init.clone();
            let cols = (at.stride, at.k_off, at.g_off);
            let _sites = index_key_raw_append_host(x, cols, pos, ctx, &mut want);
            Ok(diff_u16(&cx.append(sink, x, at, pos, ctx, &init)?, &want) == 0)
        };
        let cache = raw_rows(&mut r, ctx);
        let mut nan_cache = cache.clone();
        nan_cache[5 * INDEX_ROW + 7] = NAN_F16;
        let h = Head::random(&mut r);
        let table = rope_rows(ctx, BASE);
        let counts: Vec<u32> = (1..=ctx as u32).collect();
        let pool = |sink, cache: &[u16], counts: &[u32]| -> Result<bool, GateError> {
            cx.pool(sink, cache, &h, &table, counts, ctx).map(|_| true)
        };
        let one: Vec<f32> = (0..HEADS * DIM)
            .map(|i| scene.q[i * COUNTS.len()])
            .collect();
        let w: Vec<f32> = (0..HEADS).map(|i| scene.w[i * COUNTS.len()]).collect();
        let mut nan_q = one.clone();
        nan_q[3] = f32::NAN;
        let score = |sink, q: &[f32], c: u32| -> Result<bool, GateError> {
            let a = Query {
                q,
                w: &w,
                counts: &[c],
                ctx: CTX,
                table: &scene.table,
                plane: &scene.plane,
            };
            cx.score(sink, &a, Pools::Complete).map(|_| true)
        };
        Ok(vec![
            fault_clause(
                cx.gpu,
                (60, FaultSite::CacheValue, "a NaN raw gate"),
                |sink, planted| append(sink, if planted { &nan_gate } else { &x }, &pos),
            )?,
            fault_clause(
                cx.gpu,
                (61, FaultSite::CachePos, "an append position at the context"),
                |sink, planted| append(sink, &x, if planted { &over_pos } else { &pos }),
            )?,
            fault_clause(
                cx.gpu,
                (62, FaultSite::PoolSelect, "a NaN pool member"),
                |sink, planted| pool(sink, if planted { &nan_cache } else { &cache }, &counts),
            )?,
            fault_clause(
                cx.gpu,
                (63, FaultSite::CachePos, "a pool count past the context"),
                |sink, planted| {
                    let over = [ctx as u32 + 1];
                    pool(sink, &cache, if planted { &over } else { &counts })
                },
            )?,
            fault_clause(
                cx.gpu,
                (64, FaultSite::PoolSelect, "a NaN indexer query"),
                |sink, planted| score(sink, if planted { &nan_q } else { &one }, 9001),
            )?,
        ])
    }

    /// Clause 11: a refused count (0, or past the cache) scores no pool and lists no key, which the
    /// attention's merge refuses by name (`qsa`'s module doc); neither pass raises a site for it.
    fn refused_counts(cx: &Cx<'_>, scene: &Scene) -> Result<bool, GateError> {
        let counts = [0u32, CTX as u32 + 1];
        let of = |v: &[f32], values: usize| -> Vec<f32> {
            let tokens = COUNTS.len();
            (0..values)
                .flat_map(|i| [v[i * tokens], v[i * tokens + 1]])
                .collect()
        };
        let a = Query {
            q: &of(&scene.q, HEADS * DIM),
            w: &of(&scene.w, HEADS),
            counts: &counts,
            ctx: CTX,
            table: &scene.table,
            plane: &scene.plane,
        };
        let scores = cx.score(cx.gpu.unlabelled_sink(), &a, Pools::Complete)?;
        let (list, lens) = cx.topk(&counts, &scores)?;
        let word = cx.gpu.take_fault()?;
        let unwritten = scores.iter().all(|v| v.is_nan());
        let empty = lens == [0, 0] && list.iter().all(|&v| v == LIST_POISON);
        let pass = unwritten && empty && word.is_none();
        println!(
            "refused counts {counts:?}: no score written {unwritten}, empty lists {empty}; fault={} {}",
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 11: the refusals.
    fn refusals(cx: &Cx<'_>) -> Result<bool, GateError> {
        let s = cx.stream();
        let sink = cx.gpu.unlabelled_sink();
        let mut pass = true;
        let x = DeviceBuffer::from_host(s, &vec![0.0f32; 80 * INDEX_ROW])?;
        let pos = DeviceBuffer::from_host(s, &vec![0u32; 80])?;
        for (case, m, g_off) in [
            ("a gate past the row", 8usize, INDEX_HEAD + 1),
            ("65 tokens over a ring of 64", 65, INDEX_HEAD),
        ] {
            let mut cache = DeviceTensor::upload(s, &vec![0u16; 64 * INDEX_ROW], 64, INDEX_ROW)?;
            let r = cx.lk.enqueue_index_key_raw_append(
                s,
                IndexKeyRawArgs {
                    rows: Rows {
                        x: &x,
                        stride: INDEX_ROW,
                        m,
                    },
                    k_off: 0,
                    g_off,
                    pos: &pos,
                    ctx: 2048,
                    fault: sink,
                    cache: &mut cache,
                },
            );
            pass &= refused_by(&r, "enqueue_index_key_raw_append", case);
        }
        let table = DeviceBuffer::from_host(s, &rope_rows(2048, BASE))?;
        let cache = DeviceTensor::upload(s, &vec![0u16; 64 * INDEX_ROW], 64, INDEX_ROW)?;
        let ape = DeviceBuffer::from_host(s, &vec![0.0f32; POOL * INDEX_HEAD])?;
        let w = DeviceBuffer::from_host(s, &vec![1.0f32; INDEX_HEAD])?;
        let short = DeviceBuffer::from_host(s, &vec![0.0f32; INDEX_HEAD - 1])?;
        let pools = pools_for(2048);
        let mut plane =
            DeviceTensor::upload(s, &vec![0u16; pools * INDEX_HEAD], pools, INDEX_HEAD)?;
        for (case, m, b) in [
            ("a bias of 127 values", 8usize, &short),
            ("62 counts over a ring of 64", 62, &w),
        ] {
            let r = cx.lk.enqueue_index_pool_ln_rope(
                s,
                IndexPoolLnRopeArgs {
                    cache: &cache,
                    ape: &ape,
                    w: &w,
                    b,
                    table: &table,
                    n_keys: &pos,
                    eps: EPS,
                    ctx: 2048,
                    m,
                    fault: sink,
                    pooled: &mut plane,
                },
            );
            pass &= refused_by(&r, "enqueue_index_pool_ln_rope", case);
        }
        let q = DeviceBuffer::from_host(s, &vec![0.0f32; 40 * DIM])?;
        let mut scores = DeviceBuffer::from_host(s, &vec![0.0f32; pools])?;
        for heads in [12usize, 40] {
            let r = cx.kk.enqueue_score_roped(
                s,
                RopedScoreArgs {
                    q: &q,
                    w: &q,
                    n_keys: &pos,
                    table: &table,
                    pooled: &plane,
                    heads,
                    tokens: 1,
                    ctx: 2048,
                    keys: 2048,
                    kept: 64,
                    scale: SCALE,
                    fault: sink,
                    scores: &mut scores,
                },
            );
            pass &= refused_by(&r, "kpool::enqueue_score_roped", &format!("{heads} heads"));
        }
        let mut list = DeviceBuffer::from_host(s, &vec![0u32; WIDTH])?;
        let mut n_sel = DeviceBuffer::from_host(s, &[0u32])?;
        let r = cx.qk.enqueue_topk(
            s,
            TopkArgs {
                n_keys: &pos,
                scores: &scores,
                ctx: 2048,
                kept: 64,
                width: list_width(64) - 1,
                m: 1,
                list: &mut list,
                n_sel: &mut n_sel,
            },
        );
        pass &= refused_by(&r, "qsa::enqueue_topk", "lists one short");
        s.synchronize()?;
        Ok(pass)
    }

    /// Clause 12: the pools the last counts of a [`DEEP`] cache complete, from a ring of index rows.
    fn deep_pool(cx: &Cx<'_>, table: &[f32]) -> Result<bool, GateError> {
        let (ring, m) = (64usize, 61usize);
        let mut r = Lcg(0x6465_6570);
        let cache = raw_rows(&mut r, ring);
        let h = Head::random(&mut r);
        let counts: Vec<u32> = (DEEP - m + 1..=DEEP).map(|c| c as u32).collect();
        let card = cx.pool(cx.gpu.unlabelled_sink(), &cache, &h, table, &counts, DEEP)?;
        let word = cx.gpu.take_fault()?;
        let mut want = vec![NAN_F16; card.len()];
        let parts = (&h.ape[..], &h.w[..], &h.b[..], table);
        let sites = index_pool_ln_rope_host(&cache, parts, &counts, EPS, DEEP, &mut want);
        let differ = diff_u16(&card, &want);
        let p = h.rule(table, DEEP);
        let (mut worst, mut wrapped) = (0.0f64, f64::INFINITY);
        let done = (DEEP - ring) / POOL..pools_for(DEEP);
        for j in done.clone() {
            let got = &card[j * INDEX_HEAD..][..INDEX_HEAD];
            let (y, band) = pool_ref(&cache, &p, j, PoolMut::Base);
            // The ring holds the same rows for the pool 65,536 positions before.
            let (low, _) = pool_ref(&cache, &p, j % (65_536 / POOL), PoolMut::Base);
            let over = |y: &[f64]| {
                (0..INDEX_HEAD)
                    .map(|d| f16_over_band(got[d], y[d], band[d]))
                    .fold(0.0, f64::max)
            };
            worst = worst.max(over(&y));
            wrapped = wrapped.min(over(&low));
        }
        let pass = differ == 0
            && sites == 0
            && word.is_none()
            && done.len() == 16
            && worst <= 1.0
            && wrapped > 1.0;
        println!(
            "deep pool counts {}..={DEEP} over a ring of {ring}: pools {done:?}, plane bits off the host \
             twin {differ}/{} host_sites={sites:#x} fault={}; worst |card − f64| / band {worst:.3} (<= \
             1); turned at the position mod 65,536 every pool is past it, the least {wrapped:.1} {}",
            counts[0],
            card.len(),
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 12: three rows' scores in a [`DEEP`] cache.
    fn deep_score(cx: &Cx<'_>, table: &[f32]) -> Result<bool, GateError> {
        let pools = pools_for(DEEP);
        let low = 65_536 / POOL;
        let mut r = Lcg(0x6470_7363);
        let t = DEEP_COUNTS.len();
        let (q, w) = (
            r.fill(HEADS * DIM * t, -1.0, 1.0),
            r.fill(HEADS * t, -1.0, 1.0),
        );
        let plane = r.f16(pools * DIM, -1.0, 1.0);
        let a = Query {
            q: &q,
            w: &w,
            counts: &DEEP_COUNTS,
            ctx: DEEP,
            table,
            plane: &plane,
        };
        let sc = cx.score(cx.gpu.unlabelled_sink(), &a, Pools::Complete)?;
        let word = cx.gpu.take_fault()?;
        let (mut worst, mut nan_past) = (0.0f64, true);
        let (mut turn, mut pool) = (f64::INFINITY, f64::INFINITY);
        for (t, &c) in DEEP_COUNTS.iter().enumerate() {
            let row = &sc[t * pools..(t + 1) * pools];
            let (c, n) = (c as usize, seen(c, DEEP));
            nan_past &= row[n..].iter().all(|v| v.is_nan());
            let want = score_ref(&rule_in(&a), t, c, n, ScoreMut::Base);
            worst = worst.max(score_over_band(&row[..n], &want.score, &want.band));
            // The query turned at its position mod 65,536, over the first pools.
            let off = score_ref(&rule_in(&a), t, (c - 1) % 65_536 + 1, low, ScoreMut::Base);
            turn = turn.min(score_over_band(&row[..low], &off.score, &want.band));
            // A pool's score taken from the pool 65,536 positions before.
            pool = pool.min(score_over_band(
                &row[low..n],
                &want.score[..n - low],
                &want.band[low..],
            ));
        }
        let scored = DEEP_COUNTS.map(|c| seen(c, DEEP));
        let pass = worst <= 1.0
            && nan_past
            && scored == [16_385, 65_535, 65_536]
            && turn > 1.0
            && pool > 1.0
            && word.is_none();
        println!(
            "deep score counts {DEEP_COUNTS:?} at {HEADS} heads, {KEPT} kept: worst |card − f64| / band \
             {worst:.3} (<= 1); pools scored {scored:?}, NaN past them {nan_past}; every row is past the \
             band with its query turned at the position mod 65,536 (the least {turn:.1}) and with each \
             pool's score the one 16,384 pools before (the least {pool:.1}); fault={} {}",
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clauses 4 to 12.
    pub fn run(gpu: &Gpu) -> Result<Vec<bool>, GateError> {
        let ctx = gpu.context();
        let cx = Cx {
            gpu,
            lk: LatentKernels::load(ctx)?,
            kk: KpoolKernels::load(ctx)?,
            qk: QsaKernels::load(ctx)?,
        };
        let mut out = vec![append(&cx)?, pool(&cx)?, ring(&cx)?, leading(&cx)?];
        let scene = Scene::new();
        let (pass, scored) = score(&cx, &scene)?;
        out.push(pass);
        out.push(neighbours(&cx, &scene, &scored)?);
        out.push(topk(&cx, &scored)?);
        out.extend(faults(&cx, &scene)?);
        out.push(refused_counts(&cx, &scene)?);
        out.push(refusals(&cx)?);
        let table = rope_rows(DEEP, BASE);
        out.push(deep_pool(&cx, &table)?);
        out.push(deep_score(&cx, &table)?);
        Ok(out)
    }
}

#[cfg(feature = "gpu")]
mod kda {
    use super::gate::fault_text;
    use bloomery_gpu::arch::hybrid::{Acts, GqaCx};
    use bloomery_gpu::arch::rows_kit::{RowKernels, RowsKit, add_row_forms};
    use bloomery_gpu::flash_gqa::FlashGqaKernels;
    use bloomery_gpu::gemm::Gemm32Kernels;
    use bloomery_gpu::linear::kda_sites::{self, KdaNames, KdaSites, Rank};
    use bloomery_gpu::linear::mixer_kda::{KdaBufs, KdaDecay, KdaDims, KdaFile, KdaRule, KdaState};
    use bloomery_gpu::linear::{CONV_TAPS, HEAD, LinearKernels};
    use bloomery_gpu::site::{KGemvKernels, SiteTy};
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu::{Gpu, GpuError};
    use bloomery_gpu_gates::kda_ref::{
        Geo, KdaProjection, KdaVectors, Ref, Warm, fill, matvec, reference, rel_l2, weight,
        worst_token,
    };
    use bloomery_gpu_gates::{
        GateError, GateRng, bits_equal, q8_1_dequant, row_bytes, verdict, write_gguf,
    };
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use gguf::quant::{GgmlType, dequant_row, f32_to_f16_bits};
    use model::arch::kda::{RateSign, full_rank_dims};
    use std::collections::BTreeMap;
    use std::path::Path;

    /// The name the refusals carry.
    const WHAT: &str = "ling33 kda";
    /// `kda.gate_lower_bound`.
    const LB: f32 = -5.0;
    /// `layer_norm_rms_epsilon`.
    const EPS: f32 = 1e-6;
    /// Tokens a clause runs, as steps and as one pass.
    const T: usize = 8;
    /// The first token's position: the three conv inputs before it are the history.
    const P0: usize = 5;
    const LAYER: usize = 3;
    /// The f32 chain against f64, relative L2 of a token's output row or of the state:
    /// `gate_kimi_k3_kda`'s band, whose derivation is at 96 heads and a wider row.
    pub const BAND: f64 = 1e-5;
    /// The same over K-quant sites, whose q8_1 activations the f64 layer rounds from its own row: an
    /// activation within an f32 rounding of a code's edge can take the other code. One code of 4,096 is
    /// 1/127 of its block's largest value, at most 2√3/127 of the row's RMS, so it moves a projection by
    /// 2√3/(127·√4096) = 4.3e-4 of its norm; twice that is held.
    pub const Q_BAND: f64 = 1e-3;
    /// The bands a run missing a clause must lie past.
    const SEP: f64 = 10.0;
    /// The types Ling's projections may hold here.
    const TYPES: &[SiteTy] = &[SiteTy::F32, SiteTy::Q6K];

    /// The layer's tensors: the file's bytes, and every value as f32.
    struct Layer {
        geo: Geo,
        /// The type of q, k, v, the forget, the gate and the output projection.
        ty: GgmlType,
        /// By stem: the values.
        f32s: BTreeMap<&'static str, Vec<f32>>,
        decls: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
        qkv: Vec<f32>,
        taps: [Vec<f32>; 3],
        /// `−exp(A_log)`, what the kernels read; the file holds its negative.
        sa: Vec<f32>,
    }

    /// Random Q6_K rows of `n` values whose projections of a unit row over `k` inputs are of unit scale:
    /// codes uniform over all 64, sub-block scales in ±8, one block scale.
    fn q6k(r: &mut GateRng, n: usize, k: usize) -> Vec<u8> {
        // A code's RMS is 18.5 and a scale's 4.9.
        let d = f32_to_f16_bits(1.0 / (k as f32).sqrt() / (18.5 * 4.9));
        let mut out = Vec::with_capacity(n / 256 * 210);
        for _ in 0..n / 256 {
            out.extend((0..192).map(|_| r.below(256) as u8));
            out.extend((0..16).map(|_| (r.below(17) as i8 - 8) as u8));
            out.extend(d.to_le_bytes());
        }
        out
    }

    fn stem_name(stem: &str) -> String {
        format!("blk.{LAYER}.{stem}")
    }

    impl Layer {
        fn new(geo: Geo, ty: GgmlType, seed: u64) -> Result<Layer, GateError> {
            let mut r = GateRng(seed);
            let (mut f32s, mut decls) = (BTreeMap::new(), Vec::new());
            for (stem, dims) in full_rank_dims(geo.embd, geo.heads, HEAD, CONV_TAPS) {
                // One column of `heads` rows, as the family's files hold it.
                let dims = if stem == "ssm_a" {
                    vec![1, geo.heads as u64]
                } else {
                    dims
                };
                let n = dims.iter().product::<u64>() as usize;
                let k = dims[0] as usize;
                let site = matches!(
                    stem,
                    "attn_q.weight"
                        | "attn_k.weight"
                        | "attn_v.weight"
                        | "attn_output.weight"
                        | "ssm_f_a.weight"
                        | "ssm_g_a.weight"
                );
                let (ty, bytes, values) = if site && ty == GgmlType::Q6_K {
                    let bytes = q6k(&mut r, n, k);
                    let mut v = vec![0.0f32; n];
                    let rb = row_bytes(ty, k)?;
                    for (b, v) in bytes.chunks_exact(rb).zip(v.chunks_exact_mut(k)) {
                        dequant_row(ty, b, v).map_err(|e| format!("{stem}: {e}"))?;
                    }
                    (ty, bytes, v)
                } else {
                    let v: Vec<f32> = match stem {
                        "attn_norm.weight" | "ssm_norm.weight" => {
                            (0..n).map(|_| r.uni(0.5, 1.5)).collect()
                        }
                        // +exp(A_log), as llama.cpp's `bailingmoe3` stores it.
                        "ssm_a" => (0..n)
                            .map(|_| r.uni(0.5f32.ln(), 8.0f32.ln()).exp())
                            .collect(),
                        s if s.starts_with("ssm_conv1d") => fill(&mut r, n, 0.5),
                        "ssm_dt.bias" => fill(&mut r, n, 1.0),
                        _ => weight(&mut r, n, k),
                    };
                    let bytes = v.iter().flat_map(|v| v.to_le_bytes()).collect();
                    (GgmlType::F32, bytes, v)
                };
                decls.push((stem_name(stem), dims, ty, bytes));
                f32s.insert(stem, values);
            }
            let of = |stem: &str| f32s[stem].clone();
            let qkv = ["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(of);
            let taps = [
                "ssm_conv1d_q.weight",
                "ssm_conv1d_k.weight",
                "ssm_conv1d_v.weight",
            ]
            .map(of);
            let sa = f32s["ssm_a"].iter().map(|v| -v).collect();
            Ok(Layer {
                geo,
                ty,
                qkv: qkv.concat(),
                taps,
                sa,
                f32s,
                decls,
            })
        }

        /// The layer's names, its rates read as `sign`.
        fn names(sign: RateSign) -> KdaNames {
            let n = stem_name;
            KdaNames {
                layer: LAYER,
                norm: n("attn_norm.weight"),
                qkv: ["attn_q.weight", "attn_k.weight", "attn_v.weight"].map(n),
                conv: [
                    "ssm_conv1d_q.weight",
                    "ssm_conv1d_k.weight",
                    "ssm_conv1d_v.weight",
                ]
                .map(n),
                forget: Rank::Full(n("ssm_f_a.weight")),
                gate: Rank::Full(n("ssm_g_a.weight")),
                beta: n("ssm_beta.weight"),
                dt_bias: n("ssm_dt.bias"),
                a: n("ssm_a"),
                sign,
                gate_norm: n("ssm_norm.weight"),
                out: n("attn_output.weight"),
            }
        }

        /// The f64 layer over `w` with the rates `sa`.
        fn reference(&self, w: &Warm, sa: &[f32]) -> Ref {
            let v = KdaVectors {
                gain: &self.f32s["attn_norm.weight"],
                taps: &self.taps,
                dt: &self.f32s["ssm_dt.bias"],
                sa,
                onorm: &self.f32s["ssm_norm.weight"],
                eps: EPS,
                lower_bound: LB,
            };
            // A K-quant site reads the row through its q8_1 form.
            let form = |x: &[f64]| -> Vec<f64> {
                if self.ty == GgmlType::F32 {
                    return x.to_vec();
                }
                let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                q8_1_dequant(&x32, x.len(), 1)
                    .into_iter()
                    .map(f64::from)
                    .collect()
            };
            reference(self.geo, &v, w, |p, x| match p {
                KdaProjection::Qkv => matvec(&self.qkv, &form(x)),
                KdaProjection::Forget => matvec(&self.f32s["ssm_f_a.weight"], &form(x)),
                KdaProjection::Beta => matvec(&self.f32s["ssm_beta.weight"], x),
                KdaProjection::Gate => matvec(&self.f32s["ssm_g_a.weight"], &form(x)),
                KdaProjection::Out => matvec(&self.f32s["attn_output.weight"], &form(x)),
            })
        }

        /// The layer as a GGUF at `path`.
        fn write(&self, path: &Path) -> Result<Split, GateError> {
            write_gguf(path, &[], &self.decls)?;
            Ok(Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?)
        }
    }

    /// The kernels a KDA layer over typed sites launches.
    struct Kernels {
        linear: LinearKernels,
        g32: Gemm32Kernels,
        kgemv: KGemvKernels,
        flash: FlashGqaKernels,
        rows: RowKernels,
    }

    /// What a card run leaves.
    struct Run {
        out: Vec<f32>,
        state: Vec<f32>,
        ring: Vec<f32>,
        stamp: Vec<u32>,
        /// The low-rank halves' buffers still hold the NaN they were given.
        halves_kept: bool,
    }

    fn dims(geo: Geo) -> Result<KdaDims, GpuError> {
        KdaDims::of_file(
            WHAT,
            KdaFile {
                embd: geo.embd,
                heads: geo.heads,
                head_dim: HEAD,
                conv_taps: CONV_TAPS,
                rms_eps: EPS,
            },
            KdaRule {
                decay: KdaDecay::Sigmoid { lower_bound: LB },
                beta_scale: 1.0,
                write_gate: false,
            },
        )
    }

    /// `file`'s layer loaded as a body loads it, then the warm tokens as `T` steps and, with `pass`, as
    /// one pass.
    fn card(
        gpu: &Gpu,
        k: &Kernels,
        (file, names): (&Split, &KdaNames),
        geo: Geo,
        w: &Warm,
        pass: bool,
    ) -> Result<(Run, Option<Run>), GateError> {
        let s = gpu.stream();
        let d = dims(geo)?;
        let mut weights = Weights::load_where(s, file, |_| true)?;
        kda_sites::derive(WHAT, (s, file), &mut weights, names, geo.heads)?;
        let sites = KdaSites::load(WHAT, (file, &weights), names, &d, TYPES)?;
        let mut acts = Acts::new(s, sites.sites())?;
        add_row_forms(s, &mut acts, sites.sites())?;
        let mut stage = DeviceBuffer::<f32>::zeroed(s, kda_sites::stage_len(&d))?;
        let cx = GqaCx {
            what: WHAT,
            gpu,
            w: &weights,
            kgemv: &k.kgemv,
            g32: &k.g32,
            flash: &k.flash,
            mma: false,
            out_gate: None,
            hidden: geo.embd,
            eps: EPS,
            n_kv: 1,
            ctx: 64,
        };
        let mut run = |m: usize| -> Result<Run, GateError> {
            let (heads, embd) = (geo.heads, geo.embd);
            let (inner, c) = (geo.inner(), geo.channels());
            let mut state = DeviceBuffer::from_host(s, &w.state)?;
            let mut ring = DeviceBuffer::from_host(s, &w.ring)?;
            let mut stamp = DeviceBuffer::from_host(s, &[P0 as u32])?;
            let lane = DeviceBuffer::from_host(s, &[0u32])?;
            let z = |n: usize| DeviceBuffer::<f32>::zeroed(s, n);
            let nan = vec![f32::NAN; m * HEAD];
            let mut fa = DeviceBuffer::from_host(s, &nan)?;
            let mut ga = DeviceBuffer::from_host(s, &nan)?;
            let mut out_all = Vec::with_capacity(T * embd);
            for t0 in (0..T).step_by(m) {
                let x = DeviceBuffer::from_host(s, &w.x[t0 * embd..(t0 + m) * embd])?;
                let pos: Vec<u32> = (t0..t0 + m).map(|t| (P0 + t) as u32).collect();
                let pos = DeviceBuffer::from_host(s, &pos)?;
                let (mut xn, mut qkv, mut beta_raw) = (z(m * embd)?, z(m * c)?, z(m * heads)?);
                let (mut f, mut zz, mut conv) = (z(m * inner)?, z(m * inner)?, z(m * c)?);
                let (mut beta, mut decay, mut o) = (z(m * heads)?, z(m * inner)?, z(m * inner)?);
                let (mut gated, mut out) = (z(m * inner)?, z(m * embd)?);
                let kit = RowsKit {
                    linear: &k.linear,
                    rows: &k.rows,
                    stage: &mut stage,
                };
                kda_sites::rows(
                    &cx,
                    kit,
                    &mut acts,
                    &sites,
                    (LAYER, &d, m),
                    KdaState {
                        state: &mut state,
                        stamp: &mut stamp,
                        ring: &mut ring,
                        lane: &lane,
                        lanes: 1,
                        each: false,
                        row: 0,
                    },
                    KdaBufs {
                        x: &x,
                        pos: &pos,
                        xn: &mut xn,
                        qkv: &mut qkv,
                        fa: &mut fa,
                        ga: &mut ga,
                        beta_raw: &mut beta_raw,
                        write_raw: None,
                        f: &mut f,
                        z: &mut zz,
                        conv: &mut conv,
                        beta: &mut beta,
                        decay: &mut decay,
                        o: &mut o,
                        gated: &mut gated,
                        out: &mut out,
                    },
                )?;
                s.synchronize()?;
                out_all.extend(out.to_host_vec(s)?);
            }
            Ok(Run {
                out: out_all,
                state: state.to_host_vec(s)?,
                ring: ring.to_host_vec(s)?,
                stamp: stamp.to_host_vec(s)?,
                halves_kept: bits_equal(&fa.to_host_vec(s)?, &nan)
                    && bits_equal(&ga.to_host_vec(s)?, &nan),
            })
        };
        let steps = run(1)?;
        let whole = if pass { Some(run(T)?) } else { None };
        Ok((steps, whole))
    }

    /// Clauses 13 and 14: one layer of `ty` sites at `geo`.
    fn layer(
        gpu: &Gpu,
        k: &Kernels,
        dir: &Path,
        (tag, geo, ty, band): (&str, Geo, GgmlType, f64),
    ) -> Result<bool, GateError> {
        let l = Layer::new(geo, ty, 0x4c69_6e67 + geo.heads as u64)?;
        let w = Warm::new(geo, 0x7761_726d + geo.heads as u64, (P0, T));
        let file = l.write(&dir.join(format!("{tag}.gguf")))?;
        let names = Layer::names(RateSign::Positive);
        let quant = ty != GgmlType::F32;
        let (steps, whole) = card(gpu, k, (&file, &names), geo, &w, quant)?;
        let word = gpu.take_fault()?;
        let want = l.reference(&w, &l.sa);
        let e_out = worst_token(&steps.out, &want.out, geo.embd);
        let e_state = rel_l2(&steps.state, &want.last);
        // The rates as the file holds them.
        let raw: Vec<f32> = l.sa.iter().map(|v| -v).collect();
        let unsigned = l.reference(&w, &raw);
        let e_sign = worst_token(&steps.out, &unsigned.out, geo.embd);
        let same = whole.as_ref().is_none_or(|p| {
            bits_equal(&p.out, &steps.out)
                && bits_equal(&p.state, &steps.state)
                && bits_equal(&p.ring, &steps.ring)
                && p.stamp == steps.stamp
                && p.halves_kept
        });
        let pass = e_out <= band
            && e_state <= band
            && e_sign > SEP * band
            && same
            && steps.halves_kept
            && steps.stamp == [(P0 + T) as u32]
            && word.is_none();
        println!(
            "kda {tag} {}x{HEAD} embd {}: {T} steps vs f64: worst token rel-L2 {e_out:.3e}, final state \
             {e_state:.3e} (band {band:.0e}); the {T} rows as one pass bit for bit the steps {}; the \
             low-rank halves untouched {}; with ssm_a as the file holds it {e_sign:.3e} (past {SEP}x \
             band); fault={} {}",
            geo.heads,
            geo.embd,
            if quant {
                same.to_string()
            } else {
                "not run".to_owned()
            },
            steps.halves_kept,
            fault_text(word),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 15: a layer read with the other sign is refused by the tensor's name.
    fn sign(gpu: &Gpu, dir: &Path) -> Result<bool, GateError> {
        let geo = Geo {
            heads: 2,
            embd: 512,
        };
        let mut l = Layer::new(geo, GgmlType::F32, 0x7369_676e)?;
        let name = stem_name("ssm_a");
        let mut pass = true;
        for (case, held, sign) in [
            ("+exp(A_log)", 1.0f32, RateSign::Negative),
            ("-exp(A_log)", -1.0, RateSign::Positive),
        ] {
            for d in l.decls.iter_mut().filter(|d| d.0 == name) {
                d.3 =
                    l.sa.iter()
                        .flat_map(|v| (-v * held).to_le_bytes())
                        .collect();
            }
            let file = l.write(&dir.join(format!("sign{held}.gguf")))?;
            let mut w = Weights::load_where(gpu.stream(), &file, |_| true)?;
            let r = kda_sites::derive(
                WHAT,
                (gpu.stream(), &file),
                &mut w,
                &Layer::names(sign),
                geo.heads,
            );
            let got = r
                .err()
                .map_or_else(|| "taken".to_owned(), |e| e.to_string());
            let ok = got.contains(WHAT) && got.contains(&name) && got.contains("decay rates are");
            println!(
                "kda sign: a file of {case} read as {sign:?}: {got} {}",
                verdict(ok)
            );
            pass &= ok;
        }
        Ok(pass)
    }

    /// Clauses 13 to 15.
    pub fn run(gpu: &Gpu) -> Result<Vec<bool>, GateError> {
        let ctx = gpu.context();
        let k = Kernels {
            linear: LinearKernels::load(ctx)?,
            g32: Gemm32Kernels::load(ctx)?,
            kgemv: KGemvKernels::load(gpu)?,
            flash: FlashGqaKernels::load(ctx)?,
            rows: RowKernels::load(ctx)?,
        };
        let dir = std::env::temp_dir().join(format!("bloomery-ling33-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let r = clauses(gpu, &k, &dir);
        let removed = std::fs::remove_dir_all(&dir);
        let out = r?;
        removed?;
        Ok(out)
    }

    fn clauses(gpu: &Gpu, k: &Kernels, dir: &Path) -> Result<Vec<bool>, GateError> {
        let small = Geo {
            heads: 8,
            embd: 512,
        };
        let real = Geo {
            heads: 64,
            embd: 4096,
        };
        Ok(vec![
            layer(gpu, k, dir, ("f32", small, GgmlType::F32, BAND))?,
            layer(gpu, k, dir, ("kquant", real, GgmlType::Q6_K, Q_BAND))?,
            sign(gpu, dir)?,
        ])
    }
}
