//! GPU gate for Kimi K3's KDA layer, model-less at the model's geometry (heads of 128, 2 and 96 of them:
//! the fixture's and the real file's), each against the f64 reference of llama.cpp's `build_kda_layer`
//! (`bloomery_gpu_gates::kda_ref`). Inputs are seeded; nothing is read from a model file.
//!
//! K3's layer is `mixer_kda::enqueue` with the rule `Sigmoid { lower_bound: -5 }` at `beta_scale` 1; its
//! three conv tap sets are joined in q, k, v order, and its gate is one full-rank projection that this
//! gate's [`KdaProj`] writes straight into `z`. The projections run on the card over f32 weights
//! (`f32_gemv` at one row, the F32 tile past it). The layer starts from a warm state: a random conv
//! history at positions `P0 - 3 ..`, a random recurrent state, its stamp `P0`.
//!
//! Per geometry:
//! 1. `decode`: one step (`m` = 1) against the reference: the layer's output row and the state after the
//!    step, both within [`BAND`] relative L2.
//! 2. `steps`: eight steps in a row against the reference: the worst token's output and the state
//!    after the eighth, within [`BAND`].
//! 3. `prefill`: the eight tokens as one call (`m` = 8): the worst token's output and the final state
//!    within [`BAND`], and the output, state, conv ring and stamp bit for bit the eight steps'.
//! 4. `gate`: the card run with the gate's projection replaced by +40 (σ = 1, the gate mutated to 1)
//!    lies past [`SEP`] bands of the reference, so the clauses above see the gate.
//!
//! Once: `refused`: the dims a file's numbers make (`KdaDims::of_file`) refuse by name a head width
//! other than 128, a conv of other than 4 taps, no head, a hidden width that is not a multiple of 32, an
//! epsilon that is not a positive finite number and a decay rule no conv-prep entry runs, and take K3's.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_kimi_k3_kda", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::gemm::Gemm32Kernels;
    use bloomery_gpu::linear::mixer_kda::{
        self, KdaBufs, KdaDecay, KdaDims, KdaFile, KdaIn, KdaProj, KdaRule, KdaState, KdaVecs,
    };
    use bloomery_gpu::linear::{CONV_TAPS, HEAD, LinearKernels};
    use bloomery_gpu::{DeviceTensor, Gpu, GpuError};
    use bloomery_gpu_gates::kda_ref::{
        Geo, KdaProjection, KdaVectors, Ref, Warm, fill, matvec, reference, rel_l2, weight,
        worst_token,
    };
    use bloomery_gpu_gates::{GateError, GateRng, bits_equal, checks_failed, verdict};
    use cuda_core::DeviceBuffer;

    /// The name the refusals carry.
    const WHAT: &str = "kimi_k3 kda";
    /// `kda.gate_lower_bound`.
    const LB: f32 = -5.0;
    /// `layer_norm_rms_epsilon`: the norms' and the l2 floor.
    const EPS: f32 = 1e-5;
    /// Tokens of the prompt clause and of the steps clause.
    const T: usize = 8;
    /// The first token's position: the three conv inputs before it are the history.
    const P0: usize = 5;
    /// The layer the launches label their faults with.
    const LAYER: usize = 3;
    /// The f32 chain against f64, relative L2 of a layer's output row or state. The terms at their
    /// worst: a projection's f32 dot of up to 12,288 terms (a lane's 384 terms, then the 32-lane
    /// butterfly) 2.3e-5, the delta step's 128-term dots 1.3e-6 a step over eight steps 1e-5, the
    /// decay's and the gate's `expf` at 2 ulps 1.2e-7, the norms 1e-6: 4e-5 added up. The terms add as
    /// a random walk, and the largest clean error on the A6000 was 8.2e-7; the band is 12 times that.
    const BAND: f64 = 1e-5;
    /// The bands a run missing a clause must lie past.
    const SEP: f64 = 10.0;
    /// The value the mutated gate projection takes: σ(40) is 1 in f32.
    const GATE_ONE: f32 = 40.0;

    /// The fixture's heads and the real file's, each at a hidden width its projections tile (a
    /// multiple of 64): the fixture's is the gate's own, the real file's is K3's 7,168.
    const GEOS: [Geo; 2] = [
        Geo {
            heads: 2,
            embd: 512,
        },
        Geo {
            heads: 96,
            embd: 7168,
        },
    ];

    /// One KDA layer's tensors as the file holds them, f32.
    struct Layer {
        geo: Geo,
        /// `attn_norm`, `[embd]`.
        gain: Vec<f32>,
        /// `attn_q`, `attn_k`, `attn_v` one after another, `[3·d][embd]` row-major.
        qkv: Vec<f32>,
        /// `ssm_conv1d_q`, `_k`, `_v`: each `[d][CONV_TAPS]`, oldest tap first.
        taps: [Vec<f32>; 3],
        /// `ssm_f_a`, `[HEAD][embd]`, and `ssm_f_b`, `[d][HEAD]`.
        f_a: Vec<f32>,
        f_b: Vec<f32>,
        /// `ssm_dt.bias`, `[d]`.
        dt: Vec<f32>,
        /// `ssm_a` = −exp(A_log), `[heads]`.
        sa: Vec<f32>,
        /// `ssm_beta`, `[heads][embd]`.
        beta: Vec<f32>,
        /// `ssm_g`, the full-rank gate, `[d][embd]`.
        g: Vec<f32>,
        /// `ssm_norm`, `[HEAD]`.
        onorm: Vec<f32>,
        /// `attn_output`, `[embd][d]`.
        wo: Vec<f32>,
    }

    impl Layer {
        fn new(geo: Geo, seed: u64) -> Layer {
            let mut r = GateRng(seed);
            let (d, embd, heads) = (geo.inner(), geo.embd, geo.heads);
            let (lo, hi) = (0.5f32.ln(), 8.0f32.ln());
            Layer {
                geo,
                gain: (0..embd).map(|_| r.uni(0.5, 1.5)).collect(),
                qkv: weight(&mut r, 3 * d * embd, embd),
                taps: [
                    fill(&mut r, d * CONV_TAPS, 0.5),
                    fill(&mut r, d * CONV_TAPS, 0.5),
                    fill(&mut r, d * CONV_TAPS, 0.5),
                ],
                f_a: weight(&mut r, HEAD * embd, embd),
                f_b: weight(&mut r, d * HEAD, HEAD),
                dt: fill(&mut r, d, 1.0),
                sa: (0..heads).map(|_| -r.uni(lo, hi).exp()).collect(),
                beta: weight(&mut r, heads * embd, embd),
                g: weight(&mut r, d * embd, embd),
                onorm: (0..HEAD).map(|_| r.uni(0.5, 1.5)).collect(),
                wo: weight(&mut r, embd * d, d),
            }
        }

        /// The layer's vectors as the reference reads them.
        fn vectors(&self) -> KdaVectors<'_> {
            KdaVectors {
                gain: &self.gain,
                taps: &self.taps,
                dt: &self.dt,
                sa: &self.sa,
                onorm: &self.onorm,
                eps: EPS,
                lower_bound: LB,
            }
        }

        /// The layer's projections in f64: the forget one is the pair `f_b · (f_a · x)`.
        fn project(&self, p: KdaProjection, x: &[f64]) -> Vec<f64> {
            match p {
                KdaProjection::Qkv => matvec(&self.qkv, x),
                KdaProjection::Forget => matvec(&self.f_b, &matvec(&self.f_a, x)),
                KdaProjection::Beta => matvec(&self.beta, x),
                KdaProjection::Gate => matvec(&self.g, x),
                KdaProjection::Out => matvec(&self.wo, x),
            }
        }
    }

    // ------------------------------------------------------------------ the card

    /// The layer's weights on the card: the projections as f32 tensors and the f32 vectors the mixer
    /// reads, the three conv tap sets joined in q, k, v order.
    struct Dev {
        qkv: DeviceTensor<f32>,
        f_a: DeviceTensor<f32>,
        f_b: DeviceTensor<f32>,
        beta: DeviceTensor<f32>,
        g: DeviceTensor<f32>,
        wo: DeviceTensor<f32>,
        gain: DeviceBuffer<f32>,
        conv: DeviceBuffer<f32>,
        dt: DeviceBuffer<f32>,
        sa: DeviceBuffer<f32>,
        onorm: DeviceBuffer<f32>,
    }

    impl Dev {
        fn upload(gpu: &Gpu, l: &Layer) -> Result<Dev, GateError> {
            let s = gpu.stream();
            let Geo { heads, embd } = l.geo;
            let (d, c) = (l.geo.inner(), l.geo.channels());
            let joined: Vec<f32> = l.taps.iter().flatten().copied().collect();
            Ok(Dev {
                qkv: DeviceTensor::upload(s, &l.qkv, c, embd)?,
                f_a: DeviceTensor::upload(s, &l.f_a, HEAD, embd)?,
                f_b: DeviceTensor::upload(s, &l.f_b, d, HEAD)?,
                beta: DeviceTensor::upload(s, &l.beta, heads, embd)?,
                g: DeviceTensor::upload(s, &l.g, d, embd)?,
                wo: DeviceTensor::upload(s, &l.wo, embd, d)?,
                gain: DeviceBuffer::from_host(s, &l.gain)?,
                conv: DeviceBuffer::from_host(s, &joined)?,
                dt: DeviceBuffer::from_host(s, &l.dt)?,
                sa: DeviceBuffer::from_host(s, &l.sa)?,
                onorm: DeviceBuffer::from_host(s, &l.onorm)?,
            })
        }
    }

    /// What the gate's projection writes into `z`.
    #[derive(Clone, Copy, PartialEq)]
    enum Gate {
        /// `ssm_g · xn`, the layer's own.
        Live,
        /// [`GATE_ONE`] everywhere: σ(z) = 1.
        One,
    }

    /// K3's projections over f32 weights: one `f32_gemv` at a row, the F32 tile past it, both token-major
    /// and bit for bit each other's on a column.
    struct K3<'a> {
        dev: &'a Dev,
        g32: &'a Gemm32Kernels,
        gate: Gate,
    }

    impl K3<'_> {
        fn project(
            &self,
            gpu: &Gpu,
            w: &DeviceTensor<f32>,
            x: &DeviceBuffer<f32>,
            m: usize,
            y: &mut DeviceBuffer<f32>,
        ) -> Result<(), GpuError> {
            let s = gpu.stream();
            if m == 1 {
                gpu.q8f32().enqueue_f32_gemv(s, w, x, 1, y)
            } else {
                self.g32.enqueue_f32_tile(s, w, x, m, y)
            }
        }
    }

    impl KdaProj for K3<'_> {
        fn input(
            &mut self,
            gpu: &Gpu,
            _l: usize,
            m: usize,
            xn: &DeviceBuffer<f32>,
            y: KdaIn<'_>,
        ) -> Result<(), GpuError> {
            let dev = self.dev;
            self.project(gpu, &dev.qkv, xn, m, y.qkv)?;
            self.project(gpu, &dev.f_a, xn, m, &mut *y.fa)?;
            self.project(gpu, &dev.beta, xn, m, y.beta_raw)?;
            self.project(gpu, &dev.f_b, &*y.fa, m, y.f)?;
            match self.gate {
                Gate::Live => self.project(gpu, &dev.g, xn, m, y.z),
                Gate::One => {
                    Ok(y.z.copy_from_host(gpu.stream(), &vec![GATE_ONE; m * dev.g.rows()])?)
                }
            }
        }

        fn output(
            &mut self,
            gpu: &Gpu,
            _l: usize,
            m: usize,
            gated: &DeviceBuffer<f32>,
            out: &mut DeviceBuffer<f32>,
        ) -> Result<(), GpuError> {
            self.project(gpu, &self.dev.wo, gated, m, out)
        }
    }

    /// K3's rule: the bounded sigmoid decay at the file's bound, β = σ(b), no write gate.
    fn k3_rule() -> KdaRule {
        KdaRule {
            decay: KdaDecay::Sigmoid { lower_bound: LB },
            beta_scale: 1.0,
            write_gate: false,
        }
    }

    fn k3_file(geo: Geo) -> KdaFile {
        KdaFile {
            embd: geo.embd,
            heads: geo.heads,
            head_dim: HEAD,
            conv_taps: CONV_TAPS,
            rms_eps: EPS,
        }
    }

    /// What a card pass leaves.
    struct Pass {
        /// `[T][embd]`.
        out: Vec<f32>,
        /// The state after the first step (a stepped pass only).
        first: Vec<f32>,
        state: Vec<f32>,
        ring: Vec<f32>,
        stamp: Vec<u32>,
    }

    /// The layer over the warm tokens on the card: as `T` one-row steps (`steps`) or as one call of `T`
    /// rows, from the warm ring, state and stamp.
    fn card(
        gpu: &Gpu,
        k: &LinearKernels,
        g32: &Gemm32Kernels,
        (l, dev, w): (&Layer, &Dev, &Warm),
        (steps, gate): (bool, Gate),
    ) -> Result<Pass, GateError> {
        let s = gpu.stream();
        let Geo { heads, embd } = l.geo;
        let (d, c) = (l.geo.inner(), l.geo.channels());
        let dims = KdaDims::of_file(WHAT, k3_file(l.geo), k3_rule())?;
        let mut state = DeviceBuffer::from_host(s, &w.state)?;
        let mut ring = DeviceBuffer::from_host(s, &w.ring)?;
        let mut stamp = DeviceBuffer::from_host(s, &[P0 as u32])?;
        let lane = DeviceBuffer::from_host(s, &[0u32])?;
        let calls: Vec<(usize, usize)> = if steps {
            (0..T).map(|t| (t, 1)).collect()
        } else {
            vec![(0, T)]
        };
        let (mut out_all, mut first) = (Vec::with_capacity(T * embd), Vec::new());
        for (t0, m) in calls {
            let x = DeviceBuffer::from_host(s, &w.x[t0 * embd..(t0 + m) * embd])?;
            let pos: Vec<u32> = (t0..t0 + m).map(|t| (P0 + t) as u32).collect();
            let pos = DeviceBuffer::from_host(s, &pos)?;
            let z = |n: usize| DeviceBuffer::<f32>::zeroed(s, n);
            let (mut xn, mut qkv, mut fa, mut ga) = (z(m * embd)?, z(m * c)?, z(m * HEAD)?, z(1)?);
            let (mut beta_raw, mut f, mut zz) = (z(m * heads)?, z(m * d)?, z(m * d)?);
            let (mut conv, mut beta, mut decay) = (z(m * c)?, z(m * heads)?, z(m * d)?);
            let (mut o, mut gated, mut out) = (z(m * d)?, z(m * d)?, z(m * embd)?);
            mixer_kda::enqueue(
                gpu,
                s,
                k,
                &mut K3 { dev, g32, gate },
                (LAYER, m, &dims),
                &KdaVecs {
                    norm: &dev.gain,
                    conv: &dev.conv,
                    dt_bias: &dev.dt,
                    a: &dev.sa,
                    gate_norm: &dev.onorm,
                },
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
            if steps && t0 == 0 {
                first = state.to_host_vec(s)?;
            }
        }
        Ok(Pass {
            out: out_all,
            first,
            state: state.to_host_vec(s)?,
            ring: ring.to_host_vec(s)?,
            stamp: stamp.to_host_vec(s)?,
        })
    }

    // ----------------------------------------------------------------- clauses

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        let k = LinearKernels::load(gpu.context())?;
        let g32 = Gemm32Kernels::load(gpu.context())?;
        println!(
            "gate_kimi_k3_kda: device {} — KDA heads of {HEAD}, geometries {}, synthetic",
            gpu.device_name()?,
            GEOS.iter()
                .map(|g| format!("{}x{HEAD} embd {}", g.heads, g.embd))
                .collect::<Vec<_>>()
                .join(" and ")
        );
        let mut results = refused_clauses();
        for (i, geo) in GEOS.into_iter().enumerate() {
            let seed = 0x4b33_0001 + i as u64;
            let l = Layer::new(geo, seed);
            let w = Warm::new(geo, seed ^ 0x9e37_79b9, (P0, T));
            let dev = Dev::upload(&gpu, &l)?;
            let want = reference(geo, &l.vectors(), &w, |p, x| l.project(p, x));
            results.extend(geo_clauses(&gpu, &k, &g32, (&l, &dev, &w), &want)?);
        }
        let failed = results.iter().filter(|p| !**p).count();
        println!(
            "gate_kimi_k3_kda: {} — {} clauses, {failed} failed",
            verdict(failed == 0),
            results.len()
        );
        if failed == 0 {
            Ok(())
        } else {
            Err(checks_failed())
        }
    }

    fn geo_clauses(
        gpu: &Gpu,
        k: &LinearKernels,
        g32: &Gemm32Kernels,
        (l, dev, w): (&Layer, &Dev, &Warm),
        want: &Ref,
    ) -> Result<Vec<bool>, GateError> {
        let (heads, embd) = (l.geo.heads, l.geo.embd);
        let tag = format!("{heads}x{HEAD}");
        let mut out = Vec::new();
        let steps = card(gpu, k, g32, (l, dev, w), (true, Gate::Live))?;
        let batch = card(gpu, k, g32, (l, dev, w), (false, Gate::Live))?;
        let clean = gpu.fault()?.is_none();

        let e_out = rel_l2(&steps.out[..embd], &want.out[..embd]);
        let e_state = rel_l2(&steps.first, &want.first);
        let pass = e_out <= BAND && e_state <= BAND && clean;
        println!(
            "  {tag} decode (n=1) vs f64: output row rel-L2 {e_out:.3e}, state rel-L2 {e_state:.3e} \
             (band {BAND:.0e}): {}",
            verdict(pass)
        );
        out.push(pass);

        let e_out = worst_token(&steps.out, &want.out, embd);
        let e_state = rel_l2(&steps.state, &want.last);
        let pass = e_out <= BAND && e_state <= BAND && clean;
        println!(
            "  {tag} {T} steps vs f64: worst token rel-L2 {e_out:.3e}, final state rel-L2 \
             {e_state:.3e} (band {BAND:.0e}): {}",
            verdict(pass)
        );
        out.push(pass);

        let e_out = worst_token(&batch.out, &want.out, embd);
        let e_state = rel_l2(&batch.state, &want.last);
        let same = bits_equal(&batch.out, &steps.out)
            && bits_equal(&batch.state, &steps.state)
            && bits_equal(&batch.ring, &steps.ring)
            && batch.stamp == steps.stamp
            && batch.stamp == [(P0 + T) as u32];
        let pass = e_out <= BAND && e_state <= BAND && same && clean;
        println!(
            "  {tag} prefill ({T} rows in one call) vs f64: worst token rel-L2 {e_out:.3e}, final \
             state rel-L2 {e_state:.3e} (band {BAND:.0e}); output, state, ring and stamp bit for bit \
             the {T} steps' {same}: {}",
            verdict(pass)
        );
        out.push(pass);

        let one = card(gpu, k, g32, (l, dev, w), (false, Gate::One))?;
        let e = worst_token(&one.out, &want.out, embd);
        let pass = e > SEP * BAND && gpu.fault()?.is_none();
        println!(
            "  {tag} gate: the card with the gate projection at {GATE_ONE} vs f64: rel-L2 {e:.3e}, past \
             {SEP}x band: {}",
            verdict(pass)
        );
        out.push(pass);
        Ok(out)
    }

    /// Whether `r` is the refusal of `what`'s file number named by `needle`.
    fn refuses(r: Result<KdaDims, GpuError>, needle: &str) -> bool {
        r.err()
            .is_some_and(|e| e.to_string().starts_with(&format!("{WHAT}: {needle}")))
    }

    fn refused_clauses() -> Vec<bool> {
        let real = GEOS[1];
        let ok = k3_file(real);
        let taken = KdaDims::of_file(WHAT, ok, k3_rule()).is_ok_and(|d| {
            d.embd == real.embd
                && d.shape.n_k == real.heads
                && d.shape.n_v == real.heads
                && d.shape.channels() == real.channels()
                && d.rms_eps == EPS
                && d.rule == k3_rule()
        });
        let bounded = |lower_bound| KdaRule {
            decay: KdaDecay::Sigmoid { lower_bound },
            ..k3_rule()
        };
        let cases = [
            (
                "head_dim 64",
                KdaFile { head_dim: 64, ..ok },
                k3_rule(),
                "kda.head_dim 64",
            ),
            (
                "head_dim 256",
                KdaFile {
                    head_dim: 256,
                    ..ok
                },
                k3_rule(),
                "kda.head_dim 256",
            ),
            (
                "conv 3 taps",
                KdaFile { conv_taps: 3, ..ok },
                k3_rule(),
                "ssm.conv_kernel 3",
            ),
            (
                "no heads",
                KdaFile { heads: 0, ..ok },
                k3_rule(),
                "no KDA head",
            ),
            (
                "embd 7170",
                KdaFile { embd: 7170, ..ok },
                k3_rule(),
                "embedding length 7170",
            ),
            (
                "eps 0",
                KdaFile { rms_eps: 0.0, ..ok },
                k3_rule(),
                "rms epsilon 0",
            ),
            (
                "eps NaN",
                KdaFile {
                    rms_eps: f32::NAN,
                    ..ok
                },
                k3_rule(),
                "rms epsilon NaN",
            ),
            ("bound 0", ok, bounded(0.0), "no conv-prep entry runs"),
        ];
        let mut out = vec![taken];
        println!(
            "  refused: K3's 96x{HEAD} dims taken (n_k = n_v = 96, {} channels, the file's rule): {}",
            real.channels(),
            verdict(taken)
        );
        for (what, file, rule, needle) in cases {
            let pass = refuses(KdaDims::of_file(WHAT, file, rule), needle);
            println!(
                "  refused: {what} named \"{WHAT}: {needle}\": {}",
                verdict(pass)
            );
            out.push(pass);
        }
        out
    }
}
