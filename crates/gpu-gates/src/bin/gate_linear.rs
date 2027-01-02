//! GPU gate for the linear-attention kernels (`bloomery_gpu::linear`), with
//! no model in its default run: synthetic layers and tokens at
//! Qwen3.6-35B-A3B's shapes (16 query/key heads, 32 value heads, 128 wide,
//! 8,192 conv channels, the tiled key-head map), GLM-5.3-Flash's KDA shape and
//! Qwen3.8's, from fixed seeds; the `kda_ik` case reads ik's GLM-5.3-Flash set
//! and the model file. Each kernel's output is held to its host rule bit for
//! bit; every clause draws its inputs from the host, not
//! from another kernel, so a defect turns only its own kernel's lines red.
//!
//! Clauses:
//! 1. `math`: [`expf_ik`] and [`logf_poly`] within [`MATH_ULPS`] of the f64
//!    functions (exp on [−87, 88], log on [1, 1 + e²⁰], the range softplus
//!    passes it).
//! 2. `conv`: the conv and prep of 512, 9, 8, 3, 2 and 1 tokens at position 1,000
//!    over a random conv ring — output, β, decay and the ring after it; the
//!    same with each token's β and α read from one joined projection's rows
//!    (`ba_pitch` 2·n_v), and a pitch below n_v refused by name; 512
//!    one-token launches chained through the ring equal to the 512-token
//!    launch; 8 tokens at the sequence start reading zeros over a random
//!    ring; and a call resuming from the ring at position 20, then a
//!    rollback into that pass, equal to the same tokens fed from position 0.
//! 3. `delta`: on a one-lane state read and written in place, a 512-token
//!    prompt from a zero state (`o` and the state after it), one decode step
//!    from that state, a one-token prompt from a zero state, the grouped
//!    key-head map on 8 tokens, and 512 one-token launches chained through
//!    the state equal to the 512-token launch; and the launcher's refusal of
//!    two lanes and of none.
//! 4. `norm_gate`: 512 and 1 tokens.
//! 5. `graph`: one decode token's conv, delta and norm captured once as a
//!    graph of three nodes and replayed for three successive positions, only
//!    the step's words rewritten between replays, equal to eager launches.
//! 6. `depth`: 4,096 tokens through the conv and the delta step on the card
//!    in launches of 6, 1,018 and 3,072 tokens, the state after the last
//!    equal to the host rule over all 4,096 at once; then (reported, not
//!    judged) how far the f32 state at depths 6, 1,024 and 4,096 sits from
//!    an f64 run of the same recurrence on the same inputs.
//! 7. `fault`: a NaN input and an overflow from finite inputs for each
//!    kernel, a position out of line for the conv and a lane word past the
//!    lanes for the delta step, each launched with a layer's sink: the word
//!    names that layer and the kernel's site, the values the planted input
//!    reaches are not finite, every other value is the clean launch's bit
//!    for bit, and the word is clean before and after.
//! 8. `shape`: the seventeen entries compile with no local depot.
//! 9. `kda` (Kimi Delta Attention at GLM-5.3-Flash's shape: 64 query/key and
//!    64 value heads, ε 1e-5, bound −5): `kda_conv_prep` at 512 and 1 tokens
//!    over a random ring against its host rule; its `y`, β and ring against
//!    `gdn_conv_prep`'s on the same channels, taps and β projection;
//!    `kda_delta` on a 512-token prompt from a zero state and one decode step
//!    after it against its host rule, and with every key at its head's decay
//!    against `gdn_delta`; `gdn_norm_gate_sigmoid` at 512 and 1 tokens; 4,096
//!    tokens through the KDA conv and delta in launches of 6, 1,018 and 3,072
//!    against the host rule over all at once; the launchers' refusals of a
//!    per-head-length decay and of a bound not below 0.
//! 10. `k1` (Qwen3.8's Gated DeltaNet: 16/48 heads, tiled, sigmoid gate): the
//!     GDN conv and delta on 512 tokens and the sigmoid-gated norm at 512 and 1
//!     tokens, each against its host rule.
//! 11. `kda fault`: a NaN forget value in the KDA conv, a NaN key decay in the
//!     KDA delta, a NaN gate in the sigmoid norm, judged as clause 7.
//! 12. `lanes` (`gdn_delta_lanes` at K1's shape over a state of
//!     [`ROW_LANES`] random lanes, the lane word on lane 2): the final mode
//!     of 8 and 1 tokens equal to the one-lane rule on lane 2 — `o`, lane 2
//!     after it, every other lane untouched, lane 2's stamp moved to the
//!     position after the call and the others kept; the row mode of 4 and 3
//!     tokens equal to that many one-token calls chained — `o`, row `j`'s
//!     state in lane `(2 + j) mod 4`, a lane no row wrote untouched, row
//!     `j`'s stamp its position plus one; lane 2's stamp not the call's first
//!     position raising `delta_stamp` with every value the clean launch's
//!     (judged as clause 7); and the launcher's refusal of row mode over more
//!     tokens than lanes.
//! 13. `kda lanes` (`kda_delta_lanes` at GLM-5.3-Flash's KDA shape over a
//!     state of [`KDA_LANES`] random lanes, the lane word on lane 1): row 0
//!     in place over 512 and 1 tokens equal to the one-lane rule on lane 1 —
//!     `o`, lane 1 after it, the other lane untouched, lane 1's stamp moved to
//!     the position after the call and the other kept; a verify of one token
//!     a row, row 0 in place then row 1 at row base 1, each its own launch on
//!     what the one before left, equal to two one-token calls chained — each
//!     row's `o`, row 0's state in lane 1 and row 1's in lane 0, stamps the
//!     positions after them; row 1 launched on a lane 1 stamped one past its
//!     position raising `delta_stamp` with every value the clean launch's
//!     (judged as clause 7); and the launcher's refusals of a row base at the
//!     lanes, a later row in place and row mode past the lanes.
//! 14. `sp2` (Solar-Open2's softplus rule at its shape: 64 query/key and 64
//!     value heads, ε 1e-5, 64 attention heads of 128): `kda_conv_prep_sp2` at 512
//!     and 1 tokens over a random ring against its host rule; its `y` and
//!     ring equal to `kda_conv_prep`'s and its β exactly twice, on the same
//!     inputs; its decay within the f64 `exp(ssm_a·ln(1 + e^(f + dt)))` band;
//!     `attn_out_gate_sigmoid` at 512 and 1 tokens against its host rule; the
//!     launchers' refusals of a per-head-length `f`, of a decay gate and a β scale no
//!     entry runs together, and of a short gate.
//! 15. `sp2 fault`: a NaN and an infinite forget value and an infinite β
//!     projection in `kda_conv_prep_sp2`, a NaN gate and an infinite gate in the out gate,
//!     judged as clause 7.
//! 16. `prompt` (`enqueue_delta_prompt` at K1's shape over clause 12's lanes,
//!     the lane word on lane 2): in place over 16, 1,000 and 4,096 tokens
//!     (the chunked form), and over 4,096 whose keys of a head lie near one
//!     direction with β and the decays near 1 (where the chunk's inverse
//!     cancels hardest), `o` within [`PROMPT_BAND`] of the one-lane rule and
//!     lane 2 within it of the rule at the call's last whole chunk, every
//!     other lane untouched, lane 2's stamp moved to the position after the
//!     call and the others kept, no fault, and a second launch the same bits;
//!     the two calls of 4,096 within the same band of an f64 scan of their rows;
//!     1,000 tokens at Qwen3.6's 32 value heads by the one-lane rule's clause;
//!     1,024 tokens of each of three key sets whose channels are uneven (sparse,
//!     lognormal, one channel 100 times the others and absent from the query)
//!     within a band the f64 scan itself gives ([`Scan::digits`]: the digits'
//!     error follows a column's largest value, so no one number holds them all);
//!     a prompt cut into calls, each on the lanes, stamps and carry the one
//!     before left, the same bits as one call (`o`, every lane, the stamps and
//!     the carry): 16 tokens cut in two halves with every key and query head
//!     e₀, every value 0.1, β 0.5 and the decays 0.99 from zero lanes, and
//!     100 tokens cut at 50 and at 1, 2, 17, 32, 40, 41 and 77; a step after
//!     the last, on the four rows its carry holds, the one-lane rule's bits
//!     over them and its token; a call of 32 that keeps its last chunk, the
//!     call's `o`, the lanes of a call of its first 16 and their 16 rows
//!     carried, then a call on to 100 the one call's bits and a step on that
//!     carry the one-lane rule's; lane 2's stamp one past the call's first
//!     position raising `delta_stamp` and a NaN value raising `linear_delta`
//!     with what it reaches non-finite (its column of `o` from its chunk's
//!     first row on and of lane 2's state, `o` alone where the call leaves that
//!     chunk incomplete) and every other value the clean launch's, judged as
//!     clause 7; a state value that leaves f32 in the update of the call's last
//!     chunk, with every `o` finite, raising `linear_delta` the same way; the
//!     launcher's refusals of a short record buffer, a carry one
//!     short and q·k·v rows one short of the call; and the four delta
//!     launchers' refusals, before launch, of a q·k·v, state or carry window
//!     (the recovery launcher's of a record window too) 4, 8 or 12 bytes past a
//!     16-byte boundary, and the prompt launcher's of a record buffer 4 or 12
//!     past one.
//!
//! 17. `recovery`: a four-row verify records into a buffer of its own and
//!     leaves every state lane untouched, and its replay leaves the chosen
//!     prefix's state and stamp equal to the scalar rule, for zero through
//!     four kept rows, on one lane and on four (a wrapped lane too) and with
//!     a prompt carry, both eager and captured. Invalid row counts, no lane,
//!     a short record and overflowing sizes are refused before launch. `--case recovery` runs this clause alone
//!     with a development kernel bench over 32 stores.
//!
//! The `--case model_scan` case runs alone (`just lab-gpu-delta-scan`): the
//! staged scan against the f64 scan on a real model's own rows, 4,096 tokens
//! of prose through Qwen3.6-35B-A3B's first, middle and last delta layers
//! (`shared/delta_model_rows.rs`), with the one-lane rule's error on the same
//! rows, the error the digits are derived to leave, and how uneven the key
//! channels are.
//!
//! The `--case kda_ik` case runs alone: per KDA layer of
//! the `ref_glm5next` set, the KDA conv and prep on ik's own inputs against
//! ik's convolved, normed q·k·v, β and decay, the KDA delta on ik's own
//! inputs against `attn_output` and `new_state`, and the sigmoid norm on ik's
//! `attn_output` against `final_output`, in bands (its doc names the three
//! known differences). Without the glm5next reference family, or with it and a set,
//! tap or tensor missing, it fails by name.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_linear", gate::run())
}

#[cfg(feature = "gpu")]
#[path = "shared/delta_model_rows.rs"]
mod delta_model_rows;

#[cfg(feature = "gpu")]
mod gate {
    use super::delta_model_rows::{DeltaRows, delta_rows};
    use bloomery_gpu::DeviceBufferRaw;
    use bloomery_gpu::linear::conv::{
        ConvArgs, ConvOut, ConvRows, KdaBetaScale, KdaConvArgs, KdaGateRule, conv_prep_host,
        kda_conv_prep_host,
    };
    use bloomery_gpu::linear::delta::{
        DeltaArgs, DeltaLanesArgs, DeltaOut, KdaLanesArgs, NEVER, RecoveryStore, RecoveryTable,
        delta_host, kda_delta_host, prompt_work_len, recovery_record_len,
    };
    use bloomery_gpu::linear::norm_gate::{GdnGate, NormGateArgs, norm_gate_host};
    use bloomery_gpu::linear::out_gate::{OutGateArgs, out_gate_host};
    use bloomery_gpu::linear::{
        CARRY_ROWS, CHUNK_ROWS, CONV_TAPS, GATE_SIGMOID, GATE_SILU, HEAD, KHeadMap, LinearKernels,
        LinearShape, PASS_ROWS, Q_SCALE, RING_ROWS, expf_ik, logf_poly, sigmoid,
    };
    use bloomery_gpu::{Fault, FaultSink, FaultSite, Gpu, Window, WindowMut};
    use bloomery_gpu_gates::{
        GateError, RefManifest, bits_equal, checks_failed, max_ulps, no_local_depot,
        ref_tensor_logical_in, same_bits, split_f32, verdict,
    };
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::Split;
    use gguf::quant::{bf16_bits_to_f32, fp32_to_bf16_bits};
    use model::arch::models::OutGate;

    /// Qwen3.6-35B-A3B's linear layers.
    const SHAPE: LinearShape = LinearShape {
        n_k: 16,
        n_v: 32,
        map: KHeadMap::Tiled,
    };
    /// The file's `layer_norm_rms_epsilon`, which both norms use.
    const EPS: f32 = 1e-6;
    /// The prompt length of the prefill clauses: one ubatch.
    const PROMPT: usize = 512;
    /// The depths of the drift report, and the launch lengths that reach them.
    const DEPTHS: [usize; 3] = [6, 1024, 4096];
    /// The first position of the conv clauses past the sequence start.
    const P0: usize = 1000;
    /// The graph clause's first position and replays.
    const GRAPH_P0: usize = 40;
    const GRAPH_STEPS: usize = 3;
    /// Band for [`expf_ik`] and [`logf_poly`] against the f64 functions
    /// rounded to f32, in ulps: ik's `v_expf` is ARM's `v_expf` polynomial
    /// (documented 1.45 ulp), Cephes `logf` a relative 7.6e-8 (under one ulp)
    /// before the final two fused steps round.
    const MATH_ULPS: u32 = 2;

    /// A 64-bit LCG (Knuth's MMIX constants); the high 24 bits as a unit
    /// float.
    struct Lcg(u64);

    impl Lcg {
        fn unit(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.unit()
        }
        fn fill(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
            (0..n).map(|_| self.uniform(lo, hi)).collect()
        }
    }

    /// One layer's parameters.
    struct Layer {
        shape: LinearShape,
        eps: f32,
        w: Vec<f32>,
        dt: Vec<f32>,
        sa: Vec<f32>,
        gain: Vec<f32>,
    }

    impl Layer {
        /// [`Layer::with`] at [`SHAPE`].
        fn new(seed: u64) -> Layer {
            Layer::with(seed, SHAPE)
        }

        /// Conv taps in [−0.5, 0.5); `ssm_a = −e^u`, `u` uniform over the
        /// file's range (−72.33 … −0.0186); `dt_bias` in [−1, 1); the norm
        /// gain in [0.5, 1) (the file's 0.52 … 0.96).
        fn with(seed: u64, shape: LinearShape) -> Layer {
            let mut r = Lcg(seed);
            let ch = shape.channels();
            let (lo, hi) = (0.0186f32.ln(), 72.33f32.ln());
            Layer {
                shape,
                eps: EPS,
                w: r.fill(CONV_TAPS * ch, -0.5, 0.5),
                dt: r.fill(shape.n_v, -1.0, 1.0),
                sa: (0..shape.n_v).map(|_| -r.uniform(lo, hi).exp()).collect(),
                gain: r.fill(HEAD, 0.5, 1.0),
            }
        }
    }

    /// `m` tokens of the projections the kernels read.
    struct Tokens {
        shape: LinearShape,
        x: Vec<f32>,
        b: Vec<f32>,
        a: Vec<f32>,
    }

    impl Tokens {
        fn new(m: usize, seed: u64) -> Tokens {
            Tokens::with(m, seed, SHAPE)
        }

        fn with(m: usize, seed: u64, shape: LinearShape) -> Tokens {
            let mut r = Lcg(seed);
            Tokens {
                shape,
                x: r.fill(m * shape.channels(), -1.0, 1.0),
                b: r.fill(m * shape.n_v, -3.0, 3.0),
                a: r.fill(m * shape.n_v, -3.0, 3.0),
            }
        }

        /// Tokens `t0 .. t0 + m`.
        fn slice(&self, t0: usize, m: usize) -> Tokens {
            let (ch, nv) = (self.shape.channels(), self.shape.n_v);
            Tokens {
                shape: self.shape,
                x: self.x[t0 * ch..(t0 + m) * ch].to_vec(),
                b: self.b[t0 * nv..(t0 + m) * nv].to_vec(),
                a: self.a[t0 * nv..(t0 + m) * nv].to_vec(),
            }
        }
    }

    /// The delta step's inputs for `m` tokens: the conv's outputs, `ch`
    /// channels, `nv` β values and `dn` decay values (`n_v`, or `n_v·HEAD`
    /// per key) a token.
    struct Step {
        qkv: Vec<f32>,
        beta: Vec<f32>,
        decay: Vec<f32>,
        ch: usize,
        nv: usize,
        dn: usize,
    }

    impl Step {
        /// The conv's outputs at `shape`, the decay's width read from their
        /// lengths.
        fn of(c: &ConvOut, shape: LinearShape) -> Step {
            let m = c.beta.len() / shape.n_v;
            Step {
                qkv: c.y.clone(),
                beta: c.beta.clone(),
                decay: c.decay.clone(),
                ch: shape.channels(),
                nv: shape.n_v,
                dn: c.decay.len() / m.max(1),
            }
        }

        /// The Gated DeltaNet shape of these rows, its key heads tiled: every
        /// `gdn` lanes launch here runs at it.
        fn tiled(&self) -> LinearShape {
            LinearShape {
                n_k: (self.ch / HEAD - self.nv) / 2,
                n_v: self.nv,
                map: KHeadMap::Tiled,
            }
        }

        /// No tokens yet, at `shape` with `dn` decay values a token.
        fn empty(shape: LinearShape, dn: usize) -> Step {
            Step {
                qkv: Vec::new(),
                beta: Vec::new(),
                decay: Vec::new(),
                ch: shape.channels(),
                nv: shape.n_v,
                dn,
            }
        }

        fn slice(&self, t0: usize, m: usize) -> Step {
            let (ch, nv, dn) = (self.ch, self.nv, self.dn);
            Step {
                qkv: self.qkv[t0 * ch..(t0 + m) * ch].to_vec(),
                beta: self.beta[t0 * nv..(t0 + m) * nv].to_vec(),
                decay: self.decay[t0 * dn..(t0 + m) * dn].to_vec(),
                ch,
                nv,
                dn,
            }
        }

        fn extend(&mut self, st: &Step) {
            self.qkv.extend_from_slice(&st.qkv);
            self.beta.extend_from_slice(&st.beta);
            self.decay.extend_from_slice(&st.decay);
        }
    }

    /// The decay's granularity a delta launch takes: `gdn_delta` or
    /// `kda_delta`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Gran {
        Head,
        Key,
    }

    /// Positions `p0 .. p0 + m`.
    fn positions(p0: usize, m: usize) -> Vec<u32> {
        (p0..p0 + m).map(|p| p as u32).collect()
    }

    /// The single lane of every delta clause.
    const LANES: usize = 1;

    /// Lanes of the lane clauses' states: any count past one, four here.
    const ROW_LANES: usize = 4;

    /// Lanes of the KDA lane clause's state: GLM-5.3-Flash's, a verify of
    /// two rows.
    const KDA_LANES: usize = 2;

    /// A lanes launch's word and mode: the lane word, the call's first
    /// position, row mode.
    #[derive(Clone, Copy)]
    struct LaneCall {
        lane: u32,
        p0: u32,
        each: bool,
    }

    /// How [`Ctx::delta_carried`] runs a call: `gdn_delta_lanes`, or the
    /// prompt form when it has `work`; the recovery record or replay; or the
    /// prompt form keeping its last chunk (`enqueue_delta_prompt`'s `keep`).
    #[derive(Clone, Copy, PartialEq)]
    enum Form {
        Plain,
        Recovery,
        Keep,
    }

    struct Ctx<'a> {
        gpu: &'a Gpu,
        k: &'a LinearKernels,
    }

    impl Ctx<'_> {
        fn stream(&self) -> &CudaStream {
            self.gpu.stream()
        }

        /// One conv launch of `m` tokens at `pos` over a ring holding
        /// `ring`; the outputs and the ring after it.
        fn conv(
            &self,
            fault: FaultSink,
            l: &Layer,
            tk: &Tokens,
            ring: &[f32],
            pos: &[u32],
            m: usize,
        ) -> Result<ConvOut, GateError> {
            let nv = l.shape.n_v;
            Ok(self.conv_held(fault, l, tk, ring, (pos, m), (nv, false))?)
        }

        /// [`Ctx::conv`] with each token's β and α `pitch` values past the
        /// one before (from `2·n_v`, both read from one joined buffer, a
        /// token's β then its α, then NaN up to the next token's), and with
        /// `bf16` the channels held as BF16 words, each value rounded to
        /// nearest even.
        fn conv_held(
            &self,
            fault: FaultSink,
            l: &Layer,
            tk: &Tokens,
            ring: &[f32],
            (pos, m): (&[u32], usize),
            (pitch, bf16): (usize, bool),
        ) -> Result<ConvOut, bloomery_gpu::GpuError> {
            let s = self.stream();
            let (ch, nv) = (l.shape.channels(), l.shape.n_v);
            let x = DeviceBuffer::from_host(s, &tk.x)?;
            let words: Vec<u32> = tk
                .x
                .chunks(2)
                .map(|p| {
                    let half =
                        |i: usize| u32::from(fp32_to_bf16_bits(p.get(i).copied().unwrap_or(0.0)));
                    half(0) | half(1) << 16
                })
                .collect();
            let words = DeviceBuffer::from_host(s, &words)?;
            let (b, a) = if pitch < 2 * nv {
                (
                    DeviceBuffer::from_host(s, &tk.b)?,
                    DeviceBuffer::from_host(s, &tk.a)?,
                )
            } else {
                let mut ba = vec![f32::NAN; m * pitch];
                for t in 0..m {
                    let row = &mut ba[t * pitch..];
                    row[..nv].copy_from_slice(&tk.b[t * nv..][..nv]);
                    row[nv..2 * nv].copy_from_slice(&tk.a[t * nv..][..nv]);
                }
                let tail = (m - 1) * pitch + nv;
                (
                    DeviceBuffer::from_host(s, &ba[..tail])?,
                    DeviceBuffer::from_host(s, &ba[nv..nv + tail])?,
                )
            };
            let w = DeviceBuffer::from_host(s, &l.w)?;
            let dt = DeviceBuffer::from_host(s, &l.dt)?;
            let sa = DeviceBuffer::from_host(s, &l.sa)?;
            let pd = DeviceBuffer::from_host(s, pos)?;
            let mut y = DeviceBuffer::from_host(s, &vec![0.0f32; m * ch])?;
            let mut beta = DeviceBuffer::from_host(s, &vec![0.0f32; m * nv])?;
            let mut decay = DeviceBuffer::from_host(s, &vec![0.0f32; m * nv])?;
            let mut rd = DeviceBuffer::from_host(s, ring)?;
            self.k.conv.enqueue_conv_prep(
                s,
                ConvArgs {
                    x: if bf16 {
                        ConvRows::Bf16(&words)
                    } else {
                        ConvRows::F32(&x)
                    },
                    b_raw: &b,
                    a_raw: &a,
                    ba_pitch: pitch,
                    w: &w,
                    dt_bias: &dt,
                    ssm_a: &sa,
                    pos: &pd,
                    shape: l.shape,
                    eps: l.eps,
                    m,
                    fault,
                    y: &mut y,
                    beta: &mut beta,
                    decay: &mut decay,
                    ring: &mut rd,
                },
            )?;
            s.synchronize()?;
            Ok(ConvOut {
                y: y.to_host_vec(s)?,
                beta: beta.to_host_vec(s)?,
                decay: decay.to_host_vec(s)?,
                ring: rd.to_host_vec(s)?,
            })
        }

        /// One delta launch of `m` tokens on a one-lane state holding
        /// `state`, with lane word `lane`; `o` and the state after it.
        #[allow(
            clippy::too_many_arguments,
            reason = "one launch's inputs, each as the launch names it"
        )]
        fn delta(
            &self,
            fault: FaultSink,
            st: &Step,
            state: &[f32],
            lane: u32,
            shape: LinearShape,
            gran: Gran,
            m: usize,
        ) -> Result<DeltaOut, GateError> {
            let s = self.stream();
            let qkv = DeviceBuffer::from_host(s, &st.qkv)?;
            let beta = DeviceBuffer::from_host(s, &st.beta)?;
            let decay = DeviceBuffer::from_host(s, &st.decay)?;
            let lw = DeviceBuffer::from_host(s, &[0xdead_beef, lane])?;
            let mut o = DeviceBuffer::from_host(s, &vec![0.0f32; m * shape.n_v * HEAD])?;
            let mut sd = DeviceBuffer::from_host(s, state)?;
            let args = DeltaArgs {
                qkv: &qkv,
                beta: &beta,
                decay: &decay,
                lane: &lw,
                lane_at: 1,
                lanes: LANES,
                shape,
                m,
                fault,
                o: &mut o,
                state: &mut sd,
            };
            match gran {
                Gran::Head => self.k.delta.enqueue_delta(s, args)?,
                Gran::Key => self.k.delta.enqueue_kda_delta(s, args)?,
            }
            s.synchronize()?;
            Ok(DeltaOut {
                o: o.to_host_vec(s)?,
                state: sd.to_host_vec(s)?,
            })
        }

        /// One `gdn_delta_lanes` launch of `m` tokens at the rows' shape
        /// ([`Step::tiled`]) on a [`ROW_LANES`]-lane state holding `state`
        /// with `stamp`, or with `work` words an `enqueue_delta_prompt` call
        /// from a zero carry; `o`, the state and the stamps after it.
        fn delta_lanes(
            &self,
            fault: FaultSink,
            st: &Step,
            (state, stamp): (&[f32], &[u32]),
            (call, work): (LaneCall, Option<usize>),
            m: usize,
        ) -> Result<(DeltaOut, Vec<u32>), GateError> {
            let (d, sp, _) = self.delta_carried(
                fault,
                st,
                (state, stamp, None),
                (call, work, Form::Plain),
                m,
            )?;
            Ok((d, sp))
        }

        /// [`Ctx::delta_lanes`] with `carry` beside the state (none for
        /// `gdn_delta_lanes`, a zero one for the prompt form, when `None`);
        /// the carry after it too (empty without one), run as `form` says.
        fn delta_carried(
            &self,
            fault: FaultSink,
            st: &Step,
            (state, stamp, carry): (&[f32], &[u32], Option<&[f32]>),
            (call, work, form): (LaneCall, Option<usize>, Form),
            m: usize,
        ) -> Result<(DeltaOut, Vec<u32>, Vec<f32>), GateError> {
            let (s, shape) = (self.stream(), st.tiled());
            let qkv = DeviceBuffer::from_host(s, &st.qkv)?;
            let beta = DeviceBuffer::from_host(s, &st.beta)?;
            let decay = DeviceBuffer::from_host(s, &st.decay)?;
            let lw = DeviceBuffer::from_host(s, &[0xdead_beef, call.lane])?;
            let pd = DeviceBuffer::from_host(s, &[call.p0])?;
            let mut o = DeviceBuffer::from_host(s, &vec![0.0f32; m * shape.n_v * HEAD])?;
            let mut sd = DeviceBuffer::from_host(s, state)?;
            let mut sp = DeviceBuffer::from_host(s, stamp)?;
            let args = DeltaLanesArgs {
                delta: DeltaArgs {
                    qkv: &qkv,
                    beta: &beta,
                    decay: &decay,
                    lane: &lw,
                    lane_at: 1,
                    lanes: ROW_LANES,
                    shape,
                    m,
                    fault,
                    o: &mut o,
                    state: &mut sd,
                },
                each: call.each,
                pos: &pd,
                stamp: &mut sp,
            };
            let zero = vec![0.0f32; shape.carry_len()];
            let mut cd = match (carry, work) {
                (Some(c), _) => Some(DeviceBuffer::from_host(s, c)?),
                (None, Some(_)) => Some(DeviceBuffer::from_host(s, &zero)?),
                (None, None) => None,
            };
            match (form, work, cd.as_mut()) {
                (Form::Recovery, _, cd) => {
                    let mut record = DeviceBuffer::zeroed(s, recovery_record_len(shape, m))?;
                    self.k
                        .delta
                        .enqueue_delta_recovery(s, args, cd.map(|c| &*c), &mut record)?;
                }
                (form, Some(n), Some(cd)) => {
                    let mut w = DeviceBuffer::from_host(s, &vec![0u32; n])?;
                    let keep = form == Form::Keep;
                    self.k
                        .delta
                        .enqueue_delta_prompt(s, args, cd, &mut w, keep)?;
                }
                (_, _, cd) => self.k.delta.enqueue_delta_lanes(s, args, cd.map(|c| &*c))?,
            }
            s.synchronize()?;
            Ok((
                DeltaOut {
                    o: o.to_host_vec(s)?,
                    state: sd.to_host_vec(s)?,
                },
                sp.to_host_vec(s)?,
                match cd {
                    Some(c) => c.to_host_vec(s)?,
                    None => Vec::new(),
                },
            ))
        }

        /// One `kda_delta_lanes` launch of `m` tokens at the KDA shape on a
        /// [`KDA_LANES`]-lane state holding `state` with `stamp`, from verify
        /// row `row`; `o`, the state and the stamps after it.
        fn kda_lanes(
            &self,
            fault: FaultSink,
            st: &Step,
            (state, stamp): (&[f32], &[u32]),
            (call, row): (LaneCall, usize),
            m: usize,
        ) -> Result<(DeltaOut, Vec<u32>), GateError> {
            let s = self.stream();
            let qkv = DeviceBuffer::from_host(s, &st.qkv)?;
            let beta = DeviceBuffer::from_host(s, &st.beta)?;
            let decay = DeviceBuffer::from_host(s, &st.decay)?;
            let lw = DeviceBuffer::from_host(s, &[0xdead_beef, call.lane])?;
            let pd = DeviceBuffer::from_host(s, &[call.p0])?;
            let mut o = DeviceBuffer::from_host(s, &vec![0.0f32; m * KDA_SHAPE.n_v * HEAD])?;
            let mut sd = DeviceBuffer::from_host(s, state)?;
            let mut sp = DeviceBuffer::from_host(s, stamp)?;
            self.k.delta.enqueue_kda_delta_lanes(
                s,
                KdaLanesArgs {
                    lanes: DeltaLanesArgs {
                        delta: DeltaArgs {
                            qkv: &qkv,
                            beta: &beta,
                            decay: &decay,
                            lane: &lw,
                            lane_at: 1,
                            lanes: KDA_LANES,
                            shape: KDA_SHAPE,
                            m,
                            fault,
                            o: &mut o,
                            state: &mut sd,
                        },
                        each: call.each,
                        pos: &pd,
                        stamp: &mut sp,
                    },
                    row,
                },
            )?;
            s.synchronize()?;
            Ok((
                DeltaOut {
                    o: o.to_host_vec(s)?,
                    state: sd.to_host_vec(s)?,
                },
                sp.to_host_vec(s)?,
            ))
        }

        fn norm(
            &self,
            fault: FaultSink,
            o: &[f32],
            z: &[f32],
            gain: &[f32],
            m: usize,
        ) -> Result<Vec<f32>, GateError> {
            self.norm_act(fault, (o, z, gain), EPS, SHAPE.n_v, GATE_SILU, m)
        }

        /// The gated norm of `m·n_v` heads with the gate `act`
        /// ([`GATE_SILU`] or [`GATE_SIGMOID`]).
        fn norm_act(
            &self,
            fault: FaultSink,
            (o, z, gain): (&[f32], &[f32], &[f32]),
            eps: f32,
            n_v: usize,
            act: u32,
            m: usize,
        ) -> Result<Vec<f32>, GateError> {
            let s = self.stream();
            let od = DeviceBuffer::from_host(s, o)?;
            let zd = DeviceBuffer::from_host(s, z)?;
            let wd = DeviceBuffer::from_host(s, gain)?;
            let mut y = DeviceBuffer::from_host(s, &vec![0.0f32; o.len()])?;
            let args = NormGateArgs {
                o: &od,
                z: &zd,
                w: &wd,
                gate: if act == GATE_SILU {
                    GdnGate::Silu
                } else {
                    GdnGate::Sigmoid
                },
                eps,
                n_v,
                m,
                fault,
                y: &mut y,
            };
            self.k.norm_gate.enqueue_norm_gate(s, args)?;
            s.synchronize()?;
            Ok(y.to_host_vec(s)?)
        }
    }

    /// `same=N/M` and the largest ulp distance between two outputs.
    fn cmp(a: &[f32], b: &[f32]) -> String {
        format!(
            "same={}/{} max_ulp={}",
            same_bits(a, b),
            a.len().max(b.len()),
            max_ulps(a, b)
        )
    }

    pub fn run() -> Result<(), GateError> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args == ["--case", "model_scan"] {
            return model_scan();
        }
        let recovery_only = args == ["--case", "recovery"];
        let ik_only = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
            [] => false,
            ["--case", "kda_ik"] => true,
            ["--case", "recovery"] | ["--bench-prompt"] => false,
            _ => {
                return Err(
                    "usage: gate_linear [--case kda_ik|model_scan|recovery] [--bench-prompt]"
                        .into(),
                );
            }
        };
        let gpu = Gpu::new()?;
        let k = LinearKernels::load(gpu.context())?;
        let cx = Ctx { gpu: &gpu, k: &k };
        if args == ["--bench-prompt"] {
            return prompt_bench(&cx);
        }
        if recovery_only {
            let pass = recovery_clauses(&cx, true)?
                .into_iter()
                .chain(recovery_layers_clauses(&cx, true)?)
                .all(|p| p);
            return if pass { Ok(()) } else { Err(checks_failed()) };
        }
        if ik_only {
            println!("gate_linear --case kda_ik: device {}", gpu.device_name()?);
            let pass = kda_ik_band(&cx)?;
            println!("gate_linear --case kda_ik: {}", verdict(pass));
            return if pass { Ok(()) } else { Err(checks_failed()) };
        }
        println!(
            "gate_linear: device {} — n_k={} n_v={} head={HEAD} channels={} map={:?} \
             ring={RING_ROWS} rows, synthetic",
            gpu.device_name()?,
            SHAPE.n_k,
            SHAPE.n_v,
            SHAPE.channels(),
            SHAPE.map
        );
        let mut failed = 0u32;
        let mut clauses = 0u32;
        let mut tally = |pass: bool| {
            clauses += 1;
            failed += u32::from(!pass);
        };
        tally(math());
        for pass in conv_clauses(&cx)? {
            tally(pass);
        }
        for pass in delta_clauses(&cx)? {
            tally(pass);
        }
        for pass in norm_clauses(&cx)? {
            tally(pass);
        }
        tally(graph(&cx)?);
        tally(depth(&cx)?);
        for pass in fault_clauses(&cx)? {
            tally(pass);
        }
        tally(no_local_depot(&[
            "gdn_conv_prep",
            "gdn_conv_rows",
            "gdn_delta",
            "gdn_norm_gate",
            "kda_conv_prep",
            "kda_delta",
            "gdn_norm_gate_sigmoid",
            "gdn_norm_gate_cols4",
            "gdn_delta_lanes",
            "gdn_delta_recovery",
            "gdn_delta_verify",
            "gdn_chunk_prepare",
            "gdn_delta_staged",
            "gdn_carry_keep",
            "kda_delta_lanes",
            "kda_conv_prep_sp2",
            "attn_out_gate_sigmoid",
        ])?);
        for pass in kda_clauses(&cx)? {
            tally(pass);
        }
        for pass in k1_clauses(&cx)? {
            tally(pass);
        }
        for pass in kda_fault_clauses(&cx)? {
            tally(pass);
        }
        for pass in lanes_clauses(&cx)? {
            tally(pass);
        }
        for pass in recovery_clauses(&cx, false)? {
            tally(pass);
        }
        for pass in recovery_layers_clauses(&cx, false)? {
            tally(pass);
        }
        for pass in kda_lanes_clauses(&cx)? {
            tally(pass);
        }
        for pass in sp2_clauses(&cx)? {
            tally(pass);
        }
        for pass in sp2_fault_clauses(&cx)? {
            tally(pass);
        }
        for pass in prompt_clauses(&cx)? {
            tally(pass);
        }
        let pass = failed == 0;
        println!(
            "gate_linear: {clauses} clauses, {failed} failed — {}",
            verdict(pass)
        );
        if !pass {
            return Err(checks_failed());
        }
        Ok(())
    }

    /// Clause 1.
    fn math() -> bool {
        let mut r = Lcg(0x6d61_7468);
        let xs: Vec<f32> = (0..1 << 20).map(|_| r.uniform(-87.0, 88.0)).collect();
        let e: Vec<f32> = xs.iter().map(|&x| expf_ik(x)).collect();
        let e64: Vec<f32> = xs.iter().map(|&x| f64::from(x).exp() as f32).collect();
        let us: Vec<f32> = (0..1 << 20)
            .map(|_| r.uniform(0.0, 20.0).exp())
            .chain([1.0, 1.0 + f32::EPSILON, 2.0, std::f32::consts::E])
            .collect();
        let l: Vec<f32> = us.iter().map(|&u| logf_poly(u)).collect();
        let l64: Vec<f32> = us.iter().map(|&u| f64::from(u).ln() as f32).collect();
        let (ue, ul) = (max_ulps(&e, &e64), max_ulps(&l, &l64));
        let pass = ue <= MATH_ULPS && ul <= MATH_ULPS;
        println!(
            "math expf_ik max_ulp={ue} over {} points, logf_poly max_ulp={ul} over {} points \
             (band {MATH_ULPS}) {}",
            xs.len(),
            us.len(),
            verdict(pass)
        );
        pass
    }

    /// The host rule's conv outputs for `tk` at `pos` over `ring`.
    fn conv_host(l: &Layer, tk: &Tokens, ring: &[f32], pos: &[u32], m: usize) -> ConvOut {
        conv_prep_host(
            &tk.x, &tk.b, &tk.a, &l.w, &l.dt, &l.sa, pos, ring, l.shape, l.eps, m, false,
        )
    }

    /// Whether every output of two conv runs is bit-identical, and the line
    /// fragment that says so.
    fn conv_same(d: &ConvOut, h: &ConvOut) -> (bool, String) {
        let pass = bits_equal(&d.y, &h.y)
            && bits_equal(&d.beta, &h.beta)
            && bits_equal(&d.decay, &h.decay)
            && bits_equal(&d.ring, &h.ring);
        (
            pass,
            format!(
                "y {} beta {} decay {} ring {}",
                cmp(&d.y, &h.y),
                cmp(&d.beta, &h.beta),
                cmp(&d.decay, &h.decay),
                cmp(&d.ring, &h.ring)
            ),
        )
    }

    /// Clause 2.
    fn conv_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let ch = SHAPE.channels();
        let l = Layer::new(0x636f_6e76);
        let tk = Tokens::new(PROMPT, 0x746f_6b31);
        let dirty = Lcg(0x7330).fill(SHAPE.ring_len(), -1.0, 1.0);
        let zero_ring = vec![0.0f32; SHAPE.ring_len()];
        let mut out = Vec::new();

        // Every token past the sequence start: the first three read the
        // ring, and the last rows of a call past eight tokens overwrite the
        // slots they read. Eight is the longest call of a unit a token.
        for m in [PROMPT, PASS_ROWS + 1, PASS_ROWS, 3, 2, 1] {
            let t = tk.slice(0, m);
            let pos = positions(P0, m);
            let d = cx.conv(unl, &l, &t, &dirty, &pos, m)?;
            let h = conv_host(&l, &t, &dirty, &pos, m);
            let (pass, line) = conv_same(&d, &h);
            println!(
                "conv m={m} at p0={P0} over a random ring: {line} {}",
                verdict(pass)
            );
            out.push(pass);
        }

        // Every token's β and α from one joined projection's rows, `2·n_v`
        // values a token, as the Qwen3.8 walks read them; a pitch below
        // `n_v` is refused by name.
        let nv = SHAPE.n_v;
        for m in [PROMPT, 2, 1] {
            let t = tk.slice(0, m);
            let pos = positions(P0, m);
            let d = cx.conv_held(unl, &l, &t, &dirty, (&pos, m), (2 * nv, false))?;
            let h = conv_host(&l, &t, &dirty, &pos, m);
            let (pass, line) = conv_same(&d, &h);
            println!(
                "conv m={m} at p0={P0}, β·α joined at pitch {}: {line} {}",
                2 * nv,
                verdict(pass)
            );
            out.push(pass);
        }
        let pos = positions(P0, 2);
        let refused = cx.conv_held(unl, &l, &tk.slice(0, 2), &dirty, (&pos, 2), (nv - 1, false));
        let pass = matches!(&refused, Err(e) if e.to_string().contains("ba_pitch"));
        println!(
            "conv at pitch n_v - 1 refused by name: {} {}",
            match &refused {
                Ok(_) => "launched".to_owned(),
                Err(e) => e.to_string(),
            },
            verdict(pass)
        );
        out.push(pass);

        // Channels held as BF16 words, β·α joined as the walk holds them: the
        // conv rule over their widened values on the BF16 entry's lanes, the
        // ring included.
        let widened = Tokens {
            shape: SHAPE,
            x: tk
                .x
                .iter()
                .map(|&v| bf16_bits_to_f32(fp32_to_bf16_bits(v)))
                .collect(),
            b: tk.b.clone(),
            a: tk.a.clone(),
        };
        for m in [PROMPT, 2, 1] {
            let pos = positions(P0, m);
            let d = cx.conv_held(unl, &l, &tk.slice(0, m), &dirty, (&pos, m), (2 * nv, true))?;
            let w = widened.slice(0, m);
            let h = conv_prep_host(
                &w.x, &w.b, &w.a, &l.w, &l.dt, &l.sa, &pos, &dirty, l.shape, l.eps, m, true,
            );
            let (pass, line) = conv_same(&d, &h);
            println!(
                "conv m={m} at p0={P0} over a random ring, channels as BF16 words: {line} {}",
                verdict(pass)
            );
            out.push(pass);
        }

        let pos = positions(P0, PROMPT);
        let whole = cx.conv(unl, &l, &tk, &dirty, &pos, PROMPT)?;
        let mut ring = dirty.clone();
        let (mut y, mut beta, mut decay) = (Vec::new(), Vec::new(), Vec::new());
        for t in 0..PROMPT {
            let d = cx.conv(unl, &l, &tk.slice(t, 1), &ring, &pos[t..=t], 1)?;
            y.extend_from_slice(&d.y);
            beta.extend_from_slice(&d.beta);
            decay.extend_from_slice(&d.decay);
            ring = d.ring;
        }
        let (pass, line) = conv_same(
            &ConvOut {
                y,
                beta,
                decay,
                ring,
            },
            &whole,
        );
        println!(
            "conv chain {PROMPT} one-token launches vs one {PROMPT}-token launch at p0={P0}: {line} {}",
            verdict(pass)
        );
        out.push(pass);

        // The sequence start reads zeros whatever the ring holds.
        let m = PASS_ROWS;
        let t = tk.slice(0, m);
        let pos = positions(0, m);
        let d = cx.conv(unl, &l, &t, &dirty, &pos, m)?;
        let h = conv_host(&l, &t, &dirty, &pos, m);
        let z = cx.conv(unl, &l, &t, &zero_ring, &pos, m)?;
        let (same_h, line) = conv_same(&d, &h);
        let pass = same_h && bits_equal(&d.y, &z.y);
        println!(
            "conv start m={m} at p0=0 over a random ring: {line}; y vs over a zero ring {} {}",
            cmp(&d.y, &z.y),
            verdict(pass)
        );
        out.push(pass);

        // A call that resumes from the ring, then a rollback into a full
        // pass: each equal to the same tokens fed from position 0 in one
        // call. The pass writes PASS_ROWS slots; the rollback to its second
        // position reads the slot of the position three before it, which
        // the call before the pass wrote.
        let (a, b, back) = (20usize, PASS_ROWS, 21usize);
        let fresh = Tokens::new(4, 0x7472_6b32);
        let ta = tk.slice(0, a);
        let tb = tk.slice(a, b);
        let da = cx.conv(unl, &l, &ta, &dirty, &positions(0, a), a)?;
        let db = cx.conv(unl, &l, &tb, &da.ring, &positions(a, b), b)?;
        let dc = cx.conv(unl, &l, &fresh, &db.ring, &positions(back, 4), 4)?;
        let ref_ab = conv_host(
            &l,
            &tk.slice(0, a + b),
            &zero_ring,
            &positions(0, a + b),
            a + b,
        );
        let joined = Tokens {
            shape: SHAPE,
            x: [&tk.x[..back * ch], &fresh.x[..]].concat(),
            b: [&tk.b[..back * SHAPE.n_v], &fresh.b[..]].concat(),
            a: [&tk.a[..back * SHAPE.n_v], &fresh.a[..]].concat(),
        };
        let ref_c = conv_host(&l, &joined, &zero_ring, &positions(0, back + 4), back + 4);
        let (want_b, want_c) = (&ref_ab.y[a * ch..], &ref_c.y[back * ch..]);
        let pass = bits_equal(&db.y, want_b) && bits_equal(&dc.y, want_c);
        println!(
            "conv resume at p0={a} (m={b}) after a {a}-token call: y vs the same tokens fed from 0 \
             {}; rollback to p0={back} (m=4, new tokens) after it: y {} {}",
            cmp(&db.y, want_b),
            cmp(&dc.y, want_c),
            verdict(pass)
        );
        out.push(pass);
        Ok(out)
    }

    /// `m` tokens of delta inputs from the host conv rule at the sequence
    /// start.
    fn host_step(m: usize, seed: u64) -> Step {
        let l = Layer::new(seed);
        let tk = Tokens::new(m, seed ^ 0x5eed);
        let zero = vec![0.0f32; SHAPE.ring_len()];
        Step::of(&conv_host(&l, &tk, &zero, &positions(0, m), m), SHAPE)
    }

    /// The host rule of one delta call on the one-lane state `state`.
    fn delta_ref(st: &Step, state: &[f32], shape: LinearShape, m: usize) -> DeltaOut {
        delta_host(&st.qkv, &st.beta, &st.decay, state, LANES, 0, shape, m)
    }

    fn delta_line(what: &str, d: &DeltaOut, h: &DeltaOut) -> bool {
        let pass = bits_equal(&d.o, &h.o) && bits_equal(&d.state, &h.state);
        println!(
            "delta {what}: o {} state {} {}",
            cmp(&d.o, &h.o),
            cmp(&d.state, &h.state),
            verdict(pass)
        );
        pass
    }

    /// Clause 3.
    fn delta_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let zero = vec![0.0f32; SHAPE.state_len()];
        let st = host_step(PROMPT + 1, 0x6465_6c74);
        let prompt = st.slice(0, PROMPT);
        let mut out = Vec::new();

        let d = cx.delta(unl, &prompt, &zero, 0, SHAPE, Gran::Head, PROMPT)?;
        let h = delta_ref(&prompt, &zero, SHAPE, PROMPT);
        out.push(delta_line(
            &format!("prompt m={PROMPT} from a zero state"),
            &d,
            &h,
        ));

        let step = st.slice(PROMPT, 1);
        let ds = cx.delta(unl, &step, &h.state, 0, SHAPE, Gran::Head, 1)?;
        let hs = delta_ref(&step, &h.state, SHAPE, 1);
        out.push(delta_line(
            &format!("decode step at depth {PROMPT}"),
            &ds,
            &hs,
        ));

        let one = st.slice(0, 1);
        let d1 = cx.delta(unl, &one, &zero, 0, SHAPE, Gran::Head, 1)?;
        let h1 = delta_ref(&one, &zero, SHAPE, 1);
        out.push(delta_line("prompt m=1 from a zero state", &d1, &h1));

        let grouped = LinearShape {
            map: KHeadMap::Grouped,
            ..SHAPE
        };
        let eight = st.slice(0, 8);
        let dg = cx.delta(unl, &eight, &zero, 0, grouped, Gran::Head, 8)?;
        let hg = delta_ref(&eight, &zero, grouped, 8);
        out.push(delta_line("grouped key-head map m=8", &dg, &hg));

        let mut state = zero;
        let mut o = Vec::new();
        for t in 0..PROMPT {
            let dt = cx.delta(unl, &st.slice(t, 1), &state, 0, SHAPE, Gran::Head, 1)?;
            o.extend_from_slice(&dt.o);
            state = dt.state;
        }
        out.push(delta_line(
            &format!("chain {PROMPT} one-token launches vs one {PROMPT}-token launch"),
            &DeltaOut { o, state },
            &d,
        ));

        out.push(lanes_refused(cx, &one)?);
        Ok(out)
    }

    /// The launcher refuses a state of more than one lane, and of none, by
    /// name.
    fn lanes_refused(cx: &Ctx<'_>, st: &Step) -> Result<bool, GateError> {
        let s = cx.stream();
        let unl = cx.gpu.unlabelled_sink();
        let qkv = DeviceBuffer::from_host(s, &st.qkv)?;
        let beta = DeviceBuffer::from_host(s, &st.beta)?;
        let decay = DeviceBuffer::from_host(s, &st.decay)?;
        let lw = DeviceBuffer::from_host(s, &[0u32])?;
        let mut o = DeviceBuffer::from_host(s, &vec![0.0f32; SHAPE.n_v * HEAD])?;
        let mut state = DeviceBuffer::from_host(s, &vec![0.0f32; 2 * SHAPE.state_len()])?;
        let mut said = Vec::new();
        for lanes in [2usize, 0] {
            let r = cx.k.delta.enqueue_delta(
                s,
                DeltaArgs {
                    qkv: &qkv,
                    beta: &beta,
                    decay: &decay,
                    lane: &lw,
                    lane_at: 0,
                    lanes,
                    shape: SHAPE,
                    m: 1,
                    fault: unl,
                    o: &mut o,
                    state: &mut state,
                },
            );
            said.push(match r {
                Ok(()) => (false, format!("lanes={lanes}: launched")),
                Err(e) => {
                    let e = e.to_string();
                    (e.contains(&format!("lanes={lanes}")), e)
                }
            });
        }
        s.synchronize()?;
        let pass = said.iter().all(|(named, _)| *named);
        println!(
            "delta launcher refuses lanes=2: \"{}\" and lanes=0: \"{}\" {}",
            said[0].1,
            said[1].1,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 4.
    fn norm_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let l = Layer::new(0x6e6f_726d);
        let mut r = Lcg(0x6f7a);
        let n = PROMPT * SHAPE.n_v * HEAD;
        let o = r.fill(n, -0.5, 0.5);
        let z = r.fill(n, -4.0, 4.0);
        let mut out = Vec::new();
        for m in [PROMPT, 1] {
            let len = m * SHAPE.n_v * HEAD;
            let d = cx.norm(unl, &o[..len], &z[..len], &l.gain, m)?;
            let h = norm_gate_host::<GATE_SILU>(&o[..len], &z[..len], &l.gain, EPS);
            let pass = bits_equal(&d, &h);
            println!("norm_gate m={m} y {} {}", cmp(&d, &h), verdict(pass));
            out.push(pass);
        }
        Ok(out)
    }

    /// One decode token's device inputs for the graph clause: the step's
    /// words (the token's projections and its position) are rewritten in
    /// place before every launch; the lane word and the layer stay.
    struct TokenIns {
        x: DeviceBuffer<f32>,
        b: DeviceBuffer<f32>,
        a: DeviceBuffer<f32>,
        pos: DeviceBuffer<u32>,
        lane: DeviceBuffer<u32>,
        w: DeviceBuffer<f32>,
        dt: DeviceBuffer<f32>,
        sa: DeviceBuffer<f32>,
        z: DeviceBuffer<f32>,
        gain: DeviceBuffer<f32>,
    }

    /// One chain's state (read and written in place) and what the token's
    /// three launches write.
    struct TokenOuts {
        ring: DeviceBuffer<f32>,
        state: DeviceBuffer<f32>,
        y: DeviceBuffer<f32>,
        beta: DeviceBuffer<f32>,
        decay: DeviceBuffer<f32>,
        o: DeviceBuffer<f32>,
        out: DeviceBuffer<f32>,
    }

    impl TokenOuts {
        fn new(s: &CudaStream, ring: &[f32], state: &[f32]) -> Result<TokenOuts, GateError> {
            let (ch, nv) = (SHAPE.channels(), SHAPE.n_v);
            let z = |n: usize| DeviceBuffer::from_host(s, &vec![0.0f32; n]);
            Ok(TokenOuts {
                ring: DeviceBuffer::from_host(s, ring)?,
                state: DeviceBuffer::from_host(s, state)?,
                y: z(ch)?,
                beta: z(nv)?,
                decay: z(nv)?,
                o: z(nv * HEAD)?,
                out: z(nv * HEAD)?,
            })
        }

        fn read(&self, s: &CudaStream) -> Result<Vec<Vec<f32>>, GateError> {
            Ok(vec![
                self.out.to_host_vec(s)?,
                self.state.to_host_vec(s)?,
                self.ring.to_host_vec(s)?,
            ])
        }
    }

    /// Enqueue one decode token's conv, delta and norm.
    fn enqueue_token(
        k: &LinearKernels,
        st: &CudaStream,
        fault: FaultSink,
        i: &TokenIns,
        o: &mut TokenOuts,
    ) -> Result<(), bloomery_gpu::GpuError> {
        k.conv.enqueue_conv_prep(
            st,
            ConvArgs {
                x: ConvRows::F32(&i.x),
                b_raw: &i.b,
                a_raw: &i.a,
                ba_pitch: SHAPE.n_v,
                w: &i.w,
                dt_bias: &i.dt,
                ssm_a: &i.sa,
                pos: &i.pos,
                shape: SHAPE,
                eps: EPS,
                m: 1,
                fault,
                y: &mut o.y,
                beta: &mut o.beta,
                decay: &mut o.decay,
                ring: &mut o.ring,
            },
        )?;
        k.delta.enqueue_delta(
            st,
            DeltaArgs {
                qkv: &o.y,
                beta: &o.beta,
                decay: &o.decay,
                lane: &i.lane,
                lane_at: 0,
                lanes: LANES,
                shape: SHAPE,
                m: 1,
                fault,
                o: &mut o.o,
                state: &mut o.state,
            },
        )?;
        k.norm_gate.enqueue_norm_gate(
            st,
            NormGateArgs {
                o: &o.o,
                z: &i.z,
                w: &i.gain,
                gate: GdnGate::Silu,
                eps: EPS,
                n_v: SHAPE.n_v,
                m: 1,
                fault,
                y: &mut o.out,
            },
        )
    }

    /// Clause 5: conv, delta and norm of one token captured once as a graph,
    /// then replayed for [`GRAPH_STEPS`] successive tokens with only the
    /// step's words rewritten between replays.
    fn graph(cx: &Ctx<'_>) -> Result<bool, GateError> {
        let s = cx.stream();
        let unl = cx.gpu.unlabelled_sink();
        let l = Layer::new(0x6772_6170);
        let tk = Tokens::new(GRAPH_STEPS, 0x6731);
        let mut r = Lcg(0x6732);
        let ring = r.fill(SHAPE.ring_len(), -1.0, 1.0);
        let state = r.fill(SHAPE.state_len(), -0.1, 0.1);
        let up = |v: &[f32]| DeviceBuffer::from_host(s, v);
        let one = tk.slice(0, 1);
        let mut ins = TokenIns {
            x: up(&one.x)?,
            b: up(&one.b)?,
            a: up(&one.a)?,
            pos: DeviceBuffer::from_host(s, &[0u32])?,
            lane: DeviceBuffer::from_host(s, &[0u32])?,
            w: up(&l.w)?,
            dt: up(&l.dt)?,
            sa: up(&l.sa)?,
            z: up(&r.fill(SHAPE.n_v * HEAD, -4.0, 4.0))?,
            gain: up(&l.gain)?,
        };
        let step = |ins: &mut TokenIns, t: usize| -> Result<(), GateError> {
            let tt = tk.slice(t, 1);
            ins.x.copy_from_host(s, &tt.x)?;
            ins.b.copy_from_host(s, &tt.b)?;
            ins.a.copy_from_host(s, &tt.a)?;
            ins.pos.copy_from_host(s, &[u32::try_from(GRAPH_P0 + t)?])?;
            Ok(())
        };
        let mut eager = TokenOuts::new(s, &ring, &state)?;
        let mut eager_rows = Vec::new();
        for t in 0..GRAPH_STEPS {
            step(&mut ins, t)?;
            enqueue_token(cx.k, s, unl, &ins, &mut eager)?;
            s.synchronize()?;
            eager_rows.push(eager.read(s)?);
        }
        let mut replay = TokenOuts::new(s, &ring, &state)?;
        let g = cx
            .gpu
            .capture(|st| enqueue_token(cx.k, st, unl, &ins, &mut replay))?;
        let mut same = true;
        for (t, want) in eager_rows.iter().enumerate() {
            step(&mut ins, t)?;
            g.launch(s)?;
            s.synchronize()?;
            let got = replay.read(s)?;
            same &= got.iter().zip(want).all(|(x, y)| bits_equal(x, y));
        }
        let nodes = g.node_count();
        let pass = same && nodes == 3;
        println!(
            "graph conv+delta+norm_gate m=1 captured once, replayed at positions {GRAPH_P0}..{}: \
             eager_vs_graph_bit_identical={same} graph_nodes={nodes} {}",
            GRAPH_P0 + GRAPH_STEPS - 1,
            verdict(pass)
        );
        drop(g);
        Ok(pass)
    }

    /// Clause 6.
    fn depth(cx: &Ctx<'_>) -> Result<bool, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let total = DEPTHS[DEPTHS.len() - 1];
        let l = Layer::new(0x6465_7074);
        let tk = Tokens::new(total, 0x6468);
        let mut ring = vec![0.0f32; SHAPE.ring_len()];
        let mut state = vec![0.0f32; SHAPE.state_len()];
        let mut steps = Step::empty(SHAPE, SHAPE.n_v);
        let mut at_depth = Vec::new();
        let mut t0 = 0;
        for &d in &DEPTHS {
            let m = d - t0;
            let c = cx.conv(unl, &l, &tk.slice(t0, m), &ring, &positions(t0, m), m)?;
            ring = c.ring.clone();
            let st = Step::of(&c, SHAPE);
            let dd = cx.delta(unl, &st, &state, 0, SHAPE, Gran::Head, m)?;
            state = dd.state;
            at_depth.push(state.clone());
            steps.extend(&st);
            t0 = d;
        }
        let zero = vec![0.0f32; SHAPE.state_len()];
        let h = delta_ref(&steps, &zero, SHAPE, total);
        let pass = bits_equal(&state, &h.state);
        println!(
            "depth {total} tokens in launches of {:?}: state vs the host rule over all {total} \
             at once {} {}",
            DEPTHS
                .iter()
                .scan(0, |p, &d| {
                    let m = d - *p;
                    *p = d;
                    Some(m)
                })
                .collect::<Vec<_>>(),
            cmp(&state, &h.state),
            verdict(pass)
        );
        let f64_states = f64_run(&steps, &DEPTHS);
        for ((&d, s32), s64) in DEPTHS.iter().zip(&at_depth).zip(&f64_states) {
            let big = s64.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            let (mut worst, mut sq, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in s32.iter().zip(s64) {
                let e = f64::from(a) - b;
                worst = worst.max(e.abs());
                sq += e * e;
                ref_sq += b * b;
            }
            println!(
                "drift depth={d} f32 state vs f64 run: max|d|/max|S|={:.3e} rms(d)/rms(S)={:.3e} \
                 max|S|={big:.3e} (reported, not judged)",
                worst / big,
                (sq / ref_sq).sqrt()
            );
        }
        Ok(pass)
    }

    /// The recurrence in f64 on the f32 inputs, one thread per head; the
    /// state at each depth.
    fn f64_run(st: &Step, depths: &[usize]) -> Vec<Vec<f64>> {
        let (n_k, n_v, ch) = (SHAPE.n_k, SHAPE.n_v, SHAPE.channels());
        let per_head: Vec<Vec<Vec<f64>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..n_v)
                .map(|h| {
                    sc.spawn(move || {
                        let kh = SHAPE.map.k_head(h, n_k, n_v);
                        let mut s = vec![0.0f64; HEAD * HEAD];
                        let mut snaps = Vec::new();
                        let mut t = 0;
                        for &d in depths {
                            while t < d {
                                let row = &st.qkv[t * ch..(t + 1) * ch];
                                let k = &row[(n_k + kh) * HEAD..(n_k + kh + 1) * HEAD];
                                let dc = f64::from(st.decay[t * n_v + h]);
                                let bt = f64::from(st.beta[t * n_v + h]);
                                for (col, sc) in s.chunks_mut(HEAD).enumerate() {
                                    let v = f64::from(row[2 * n_k * HEAD + h * HEAD + col]);
                                    let mut kv = 0.0f64;
                                    for (si, &ki) in sc.iter_mut().zip(k) {
                                        *si *= dc;
                                        kv += *si * f64::from(ki);
                                    }
                                    let u = (v - kv) * bt;
                                    for (si, &ki) in sc.iter_mut().zip(k) {
                                        *si += f64::from(ki) * u;
                                    }
                                }
                                t += 1;
                            }
                            snaps.push(s.clone());
                        }
                        snaps
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("an f64 head thread panicked"))
                .collect()
        });
        (0..depths.len())
            .map(|i| per_head.iter().flat_map(|h| h[i].iter().copied()).collect())
            .collect()
    }

    /// One fault clause's verdict line: the word, which values changed from
    /// the clean launch, and that the word is clean around it.
    struct Planted<'a> {
        what: &'a str,
        want: Fault,
        before: Option<Fault>,
        word: Option<Fault>,
        after: Option<Fault>,
        /// Values that must be non-finite, in each output.
        hit: Vec<Vec<usize>>,
        clean: Vec<Vec<f32>>,
        bad: Vec<Vec<f32>>,
    }

    impl Planted<'_> {
        fn judge(&self) -> bool {
            let mut reach = true;
            let mut rest = true;
            let mut n_hit = 0;
            for ((hit, c), b) in self.hit.iter().zip(&self.clean).zip(&self.bad) {
                reach &= hit.iter().all(|&i| !b[i].is_finite());
                n_hit += hit.len();
                let mut mark = vec![false; b.len()];
                for &i in hit {
                    mark[i] = true;
                }
                rest &= c.len() == b.len()
                    && c.iter()
                        .zip(b)
                        .zip(&mark)
                        .all(|((x, y), &m)| m || x.to_bits() == y.to_bits());
            }
            let pass = self.before.is_none()
                && self.word == Some(self.want)
                && self.after.is_none()
                && reach
                && rest;
            println!(
                "fault {}: word \"{}\" (want \"{}\"), clean before {} and after {}, the {n_hit} \
                 values it reaches non-finite {reach}, every other value the clean launch's {rest} {}",
                self.what,
                self.word
                    .map_or_else(|| "none".to_owned(), |f| f.to_string()),
                self.want,
                self.before.is_none(),
                self.after.is_none(),
                verdict(pass)
            );
            pass
        }
    }

    /// Clause 7.
    fn fault_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let (ch, nv) = (SHAPE.channels(), SHAPE.n_v);
        let unl = cx.gpu.unlabelled_sink();
        let m = 16;
        let mut out = Vec::new();

        // Conv, at p0 = 100 over a random ring: a NaN in channel 100 (query
        // head 0) of token 2, then 1e30 in every channel of key head 3 at
        // token 3 — finite, but its squares overflow the norm; both below
        // the rows the call writes into the ring. Then token 1's position
        // one past p0 + 1.
        let l = Layer::new(0x6661_756c);
        let tk = Tokens::new(m, 0x6674);
        let ring = Lcg(0x6672).fill(SHAPE.ring_len(), -1.0, 1.0);
        let pos = positions(100, m);
        let clean = cx.conv(unl, &l, &tk, &ring, &pos, m)?;
        let conv_outs =
            |c: &ConvOut| vec![c.y.clone(), c.beta.clone(), c.decay.clone(), c.ring.clone()];
        let head_rows = |hp: usize, t0: usize| -> Vec<usize> {
            (t0..t0 + CONV_TAPS)
                .flat_map(|t| (0..HEAD).map(move |d| t * ch + hp * HEAD + d))
                .collect()
        };
        for (layer, what, plant, hp, t0) in [
            (21usize, "conv NaN input", 0usize, 0usize, 2usize),
            (
                22,
                "conv norm overflow from finite inputs",
                1,
                SHAPE.n_k + 3,
                3,
            ),
            (27, "conv position not p0 + t", 2, 0, 1),
        ] {
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            let mut bad_tk = tk.slice(0, m);
            let mut bad_pos = pos.clone();
            let hit = match plant {
                0 => {
                    bad_tk.x[t0 * ch + 100] = f32::NAN;
                    head_rows(hp, t0)
                }
                1 => {
                    for d in 0..HEAD {
                        bad_tk.x[t0 * ch + hp * HEAD + d] = 1e30;
                    }
                    head_rows(hp, t0)
                }
                _ => {
                    bad_pos[t0] += 1;
                    (t0 * ch..(t0 + 1) * ch).collect()
                }
            };
            let bad = cx.conv(sink, &l, &bad_tk, &ring, &bad_pos, m)?;
            let word = cx.gpu.take_fault()?;
            let _ = cx.conv(sink, &l, &tk, &ring, &pos, m)?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, FaultSite::LinearConv),
                    before,
                    word,
                    after,
                    hit: vec![hit, vec![], vec![], vec![]],
                    clean: conv_outs(&clean),
                    bad: conv_outs(&bad),
                }
                .judge(),
            );
        }

        // Delta: a NaN value (head 4, column 17, token 9); then a state
        // column (head 2, column 5) of 3e38 whose S'ᵀk overflows at token 0
        // (decay and β 1, the key all 1/√128); then the lane word 1 of a
        // one-lane state, which reads lane 0 and changes nothing else.
        let mut st = host_step(m, 0x6664);
        let zero = vec![0.0f32; SHAPE.state_len()];
        let (h_nan, c_nan, t_nan) = (4usize, 17usize, 9usize);
        let (h_big, c_big) = (2usize, 5usize);
        let kh = SHAPE.map.k_head(h_big, SHAPE.n_k, nv);
        for d in 0..HEAD {
            st.qkv[(SHAPE.n_k + kh) * HEAD + d] = 1.0 / (HEAD as f32).sqrt();
        }
        st.decay[h_big] = 1.0;
        st.beta[h_big] = 1.0;
        let clean = cx.delta(unl, &st, &zero, 0, SHAPE, Gran::Head, m)?;
        let column = |h: usize, c: usize, t0: usize| -> (Vec<usize>, Vec<usize>) {
            (
                (t0..m).map(|t| (t * nv + h) * HEAD + c).collect(),
                (0..HEAD).map(|i| (h * HEAD + c) * HEAD + i).collect(),
            )
        };
        for (layer, what, plant, site) in [
            (23usize, "delta NaN value", 0usize, FaultSite::LinearDelta),
            (
                24,
                "delta state overflow from finite inputs",
                1,
                FaultSite::LinearDelta,
            ),
            (
                28,
                "delta lane word 1 of a one-lane state",
                2,
                FaultSite::DeltaLane,
            ),
        ] {
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            let mut bst = st.slice(0, m);
            let mut si = zero.clone();
            let mut lane = 0;
            let (ho, hs) = match plant {
                0 => {
                    bst.qkv[t_nan * ch + 2 * SHAPE.n_k * HEAD + h_nan * HEAD + c_nan] = f32::NAN;
                    column(h_nan, c_nan, t_nan)
                }
                1 => {
                    for i in 0..HEAD {
                        si[(h_big * HEAD + c_big) * HEAD + i] = 3e38;
                    }
                    column(h_big, c_big, 0)
                }
                _ => {
                    lane = 1;
                    (vec![], vec![])
                }
            };
            let bad = cx.delta(sink, &bst, &si, lane, SHAPE, Gran::Head, m)?;
            let word = cx.gpu.take_fault()?;
            let _ = cx.delta(sink, &st, &zero, 0, SHAPE, Gran::Head, m)?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, site),
                    before,
                    word,
                    after,
                    hit: vec![ho, hs],
                    clean: vec![clean.o.clone(), clean.state.clone()],
                    bad: vec![bad.o, bad.state],
                }
                .judge(),
            );
        }

        // Norm: a NaN gate value (token 3, head 7, value 40); then a head
        // (token 2, head 5) of 1e30, whose squares overflow the mean.
        let l = Layer::new(0x6667);
        let mut r = Lcg(0x6668);
        let n = m * nv * HEAD;
        let o = r.fill(n, -0.5, 0.5);
        let z = r.fill(n, -4.0, 4.0);
        let clean = cx.norm(unl, &o, &z, &l.gain, m)?;
        for (layer, what, big) in [
            (25usize, "norm_gate NaN gate", false),
            (26, "norm_gate mean overflow from finite inputs", true),
        ] {
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            let (mut bo, mut bz) = (o.clone(), z.clone());
            let hit: Vec<usize> = if big {
                let at = (2 * nv + 5) * HEAD;
                bo[at..at + HEAD].fill(1e30);
                (at..at + HEAD).collect()
            } else {
                let at = (3 * nv + 7) * HEAD + 40;
                bz[at] = f32::NAN;
                vec![at]
            };
            let bad = cx.norm(sink, &bo, &bz, &l.gain, m)?;
            let word = cx.gpu.take_fault()?;
            let _ = cx.norm(sink, &o, &z, &l.gain, m)?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, FaultSite::LinearGate),
                    before,
                    word,
                    after,
                    hit: vec![hit],
                    clean: vec![clean.clone()],
                    bad: vec![bad],
                }
                .judge(),
            );
        }
        Ok(out)
    }

    /// GLM-5.3-Flash's KDA layers: 64 query/key and 64 value heads.
    const KDA_SHAPE: LinearShape = LinearShape {
        n_k: 64,
        n_v: 64,
        map: KHeadMap::Tiled,
    };
    /// GLM-5.3-Flash's `layer_norm_rms_epsilon`: the KDA layers' L2 norm and
    /// gated norm.
    const KDA_EPS: f32 = 1e-5;
    /// GLM-5.3-Flash's `kda.gate_lower_bound`.
    const KDA_LB: f32 = -5.0;
    /// Qwen3.8-Flash-Next's linear layers (K1): 16 query/key heads, 48 value
    /// heads, the tiled map.
    const K1_SHAPE: LinearShape = LinearShape {
        n_k: 16,
        n_v: 48,
        map: KHeadMap::Tiled,
    };
    /// The ik band's bounds, `‖ours − ik‖ / ‖ik‖` over a tap, teacher-forced
    /// on ik's own inputs of one layer over the batch set's 5 tokens from a
    /// zero state.
    // PIN(2026-09-27): per token the known differences (a 128-term dot in two
    // orders, ~√128·2⁻²⁴ ≈ 7e-7 relative; libm expf against expf_ik, ≤ 2 ulp
    // on β and each decay; q scaled before against the output after) are
    // ~1e-6; the recurrence contracts (decay ≤ 1, ‖k‖ = 1, β < 1), so over the
    // set's 5 tokens the error adds at most linearly, ≤ 5 × 1e-6 = 5e-6
    // [derived]; 1e-4 is 20× that, a loose band. The gated norm takes ik's
    // own attn_output: one f64 mean and one sigmoid apart, ~3e-7 [derived],
    // 1e-5.
    const IK_BAND_DELTA: f64 = 1e-4;
    const IK_BAND_NORM: f64 = 1e-5;

    /// One KDA layer's parameters: conv taps, the per-key `dt_bias`
    /// (`[n_v·HEAD]`), `ssm_a = −e^A_log` per head and the norm gain.
    struct KdaLayer {
        w: Vec<f32>,
        dt: Vec<f32>,
        sa: Vec<f32>,
        gain: Vec<f32>,
    }

    impl KdaLayer {
        /// Taps in [−0.5, 0.5); `dt_bias` in [−1, 1); `e^A_log` log-uniform
        /// on [0.02, 20]; the gain in [0.5, 1).
        fn new(seed: u64) -> KdaLayer {
            let mut r = Lcg(seed);
            let (ch, nv) = (KDA_SHAPE.channels(), KDA_SHAPE.n_v);
            let (lo, hi) = (0.02f32.ln(), 20.0f32.ln());
            KdaLayer {
                w: r.fill(CONV_TAPS * ch, -0.5, 0.5),
                dt: r.fill(nv * HEAD, -1.0, 1.0),
                sa: (0..nv).map(|_| -r.uniform(lo, hi).exp()).collect(),
                gain: r.fill(HEAD, 0.5, 1.0),
            }
        }
    }

    /// `m` tokens of a KDA layer's projections: the channels, β's raw
    /// projection and the low-rank forget projection `f` (`[m][n_v·HEAD]`).
    struct KdaTokens {
        x: Vec<f32>,
        b: Vec<f32>,
        f: Vec<f32>,
    }

    impl KdaTokens {
        fn new(m: usize, seed: u64) -> KdaTokens {
            let mut r = Lcg(seed);
            let (ch, nv) = (KDA_SHAPE.channels(), KDA_SHAPE.n_v);
            KdaTokens {
                x: r.fill(m * ch, -1.0, 1.0),
                b: r.fill(m * nv, -3.0, 3.0),
                f: r.fill(m * nv * HEAD, -3.0, 3.0),
            }
        }

        fn slice(&self, t0: usize, m: usize) -> KdaTokens {
            let (ch, nv) = (KDA_SHAPE.channels(), KDA_SHAPE.n_v);
            KdaTokens {
                x: self.x[t0 * ch..(t0 + m) * ch].to_vec(),
                b: self.b[t0 * nv..(t0 + m) * nv].to_vec(),
                f: self.f[t0 * nv * HEAD..(t0 + m) * nv * HEAD].to_vec(),
            }
        }
    }

    /// The decay rule and the β scale a gate launch names.
    type KdaRule = (KdaGateRule, KdaBetaScale);

    /// GLM-5.3-Flash's rule with the decay's bound `lb` (`kda_conv_prep`).
    const fn bounded(lb: f32) -> KdaRule {
        (KdaGateRule::Sigmoid { lower_bound: lb }, KdaBetaScale::X1)
    }

    /// Solar-Open2's rule (`kda_conv_prep_sp2`).
    const SP2: KdaRule = (KdaGateRule::Softplus, KdaBetaScale::X2);

    impl Ctx<'_> {
        /// One KDA conv launch of `m` tokens at `pos` over a ring holding
        /// `ring`, with the decay's bound `lb`; the outputs and the ring.
        #[allow(
            clippy::too_many_arguments,
            reason = "one launch's inputs, each as the launch names it"
        )]
        fn kda_conv(
            &self,
            fault: FaultSink,
            l: &KdaLayer,
            tk: &KdaTokens,
            ring: &[f32],
            pos: &[u32],
            lb: f32,
            m: usize,
        ) -> Result<ConvOut, GateError> {
            self.kda_prep(bounded(lb), fault, l, tk, ring, pos, m)
        }

        /// [`Ctx::kda_conv`] under Solar-Open2's rule (`kda_conv_prep_sp2`).
        fn kda_conv_sp2(
            &self,
            fault: FaultSink,
            l: &KdaLayer,
            tk: &KdaTokens,
            ring: &[f32],
            pos: &[u32],
            m: usize,
        ) -> Result<ConvOut, GateError> {
            self.kda_prep(SP2, fault, l, tk, ring, pos, m)
        }

        /// One KDA conv launch under `rule`.
        #[allow(
            clippy::too_many_arguments,
            reason = "one launch's inputs, each as the launch names it"
        )]
        fn kda_prep(
            &self,
            rule: KdaRule,
            fault: FaultSink,
            l: &KdaLayer,
            tk: &KdaTokens,
            ring: &[f32],
            pos: &[u32],
            m: usize,
        ) -> Result<ConvOut, GateError> {
            let s = self.stream();
            let (ch, nv) = (KDA_SHAPE.channels(), KDA_SHAPE.n_v);
            let up = |v: &[f32]| DeviceBuffer::from_host(s, v);
            let (x, b, f) = (up(&tk.x)?, up(&tk.b)?, up(&tk.f)?);
            let (w, dt, sa) = (up(&l.w)?, up(&l.dt)?, up(&l.sa)?);
            let pd = DeviceBuffer::from_host(s, pos)?;
            let mut y = up(&vec![0.0f32; m * ch])?;
            let mut beta = up(&vec![0.0f32; m * nv])?;
            let mut decay = up(&vec![0.0f32; m * nv * HEAD])?;
            let mut rd = up(ring)?;
            let (gate, beta_scale) = rule;
            self.k.conv.enqueue_kda_conv_prep(
                s,
                KdaConvArgs {
                    x: &x,
                    b_raw: &b,
                    f: &f,
                    w: &w,
                    dt_bias: &dt,
                    ssm_a: &sa,
                    pos: &pd,
                    shape: KDA_SHAPE,
                    gate,
                    beta_scale,
                    eps: KDA_EPS,
                    m,
                    fault,
                    y: &mut y,
                    beta: &mut beta,
                    decay: &mut decay,
                    ring: &mut rd,
                },
            )?;
            s.synchronize()?;
            Ok(ConvOut {
                y: y.to_host_vec(s)?,
                beta: beta.to_host_vec(s)?,
                decay: decay.to_host_vec(s)?,
                ring: rd.to_host_vec(s)?,
            })
        }

        /// One out-gate launch over `m` tokens of `n_head` heads.
        fn out_gate(
            &self,
            fault: FaultSink,
            (attn, gate): (&[f32], &[f32]),
            n_head: usize,
            m: usize,
        ) -> Result<Vec<f32>, GateError> {
            let s = self.stream();
            let ad = DeviceBuffer::from_host(s, attn)?;
            let gd = DeviceBuffer::from_host(s, gate)?;
            let mut y = DeviceBuffer::from_host(s, &vec![0.0f32; attn.len()])?;
            self.k.out_gate.enqueue_out_gate(
                s,
                OutGateArgs {
                    kind: OutGate::Proj,
                    attn: &ad,
                    gate: &gd,
                    n_head,
                    m,
                    fault,
                    y: &mut y,
                },
            )?;
            s.synchronize()?;
            Ok(y.to_host_vec(s)?)
        }
    }

    /// The host rule's KDA conv outputs for `tk` at `pos` over `ring` under `rule`.
    fn kda_conv_host_under(
        rule: KdaRule,
        l: &KdaLayer,
        tk: &KdaTokens,
        ring: &[f32],
        pos: &[u32],
        m: usize,
    ) -> ConvOut {
        let (gate, beta_scale) = rule;
        kda_conv_prep_host(
            &tk.x, &tk.b, &tk.f, &l.w, &l.dt, &l.sa, pos, ring, KDA_SHAPE, gate, beta_scale,
            KDA_EPS, m,
        )
    }

    /// [`kda_conv_host_under`] GLM-5.3-Flash's rule.
    fn kda_conv_host(l: &KdaLayer, tk: &KdaTokens, ring: &[f32], pos: &[u32], m: usize) -> ConvOut {
        kda_conv_host_under(bounded(KDA_LB), l, tk, ring, pos, m)
    }

    /// `m` tokens of KDA delta inputs from the host conv rule at the
    /// sequence start.
    fn kda_host_step(m: usize, seed: u64) -> Step {
        let l = KdaLayer::new(seed);
        let tk = KdaTokens::new(m, seed ^ 0x5eed);
        let zero = vec![0.0f32; KDA_SHAPE.ring_len()];
        Step::of(
            &kda_conv_host(&l, &tk, &zero, &positions(0, m), m),
            KDA_SHAPE,
        )
    }

    /// The host rule of one KDA delta call on the one-lane state `state`.
    fn kda_delta_ref(st: &Step, state: &[f32], m: usize) -> DeltaOut {
        kda_delta_host(&st.qkv, &st.beta, &st.decay, state, LANES, 0, KDA_SHAPE, m)
    }

    /// Clause 9 (KDA, GLM-5.3-Flash's shape): each entry against its host
    /// rule bit for bit, the shared parts against the GDN entries, the
    /// launchers' refusals.
    fn kda_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let nv = KDA_SHAPE.n_v;
        let l = KdaLayer::new(0x6b64_616c);
        let tk = KdaTokens::new(PROMPT, 0x6b74_6f6b);
        let dirty = Lcg(0x6b72).fill(KDA_SHAPE.ring_len(), -1.0, 1.0);
        let mut out = Vec::new();

        for m in [PROMPT, 1] {
            let t = tk.slice(0, m);
            let pos = positions(P0, m);
            let d = cx.kda_conv(unl, &l, &t, &dirty, &pos, KDA_LB, m)?;
            let h = kda_conv_host(&l, &t, &dirty, &pos, m);
            let (pass, line) = conv_same(&d, &h);
            println!(
                "kda conv m={m} at p0={P0} over a random ring: {line} {}",
                verdict(pass)
            );
            out.push(pass);
        }

        // The conv, the norm, β and the ring are gdn_conv_prep's: the same
        // channels, taps and β projection through both entries.
        let pos = positions(P0, PROMPT);
        let kd = cx.kda_conv(unl, &l, &tk, &dirty, &pos, KDA_LB, PROMPT)?;
        let gl = Layer {
            shape: KDA_SHAPE,
            eps: KDA_EPS,
            w: l.w.clone(),
            dt: l.dt[..nv].to_vec(),
            sa: l.sa.clone(),
            gain: l.gain.clone(),
        };
        let gt = Tokens {
            shape: KDA_SHAPE,
            x: tk.x.clone(),
            b: tk.b.clone(),
            a: Lcg(0x6b61).fill(PROMPT * nv, -3.0, 3.0),
        };
        let gd = cx.conv(unl, &gl, &gt, &dirty, &pos, PROMPT)?;
        let pass = bits_equal(&kd.y, &gd.y)
            && bits_equal(&kd.beta, &gd.beta)
            && bits_equal(&kd.ring, &gd.ring);
        println!(
            "kda conv m={PROMPT} vs gdn_conv_prep on the same channels, taps and b: y {} beta {} \
             ring {} {}",
            cmp(&kd.y, &gd.y),
            cmp(&kd.beta, &gd.beta),
            cmp(&kd.ring, &gd.ring),
            verdict(pass)
        );
        out.push(pass);

        let zero = vec![0.0f32; KDA_SHAPE.state_len()];
        let st = kda_host_step(PROMPT + 1, 0x6b64_6574);
        let prompt = st.slice(0, PROMPT);
        let d = cx.delta(unl, &prompt, &zero, 0, KDA_SHAPE, Gran::Key, PROMPT)?;
        let h = kda_delta_ref(&prompt, &zero, PROMPT);
        out.push(delta_line(
            &format!("kda prompt m={PROMPT} from a zero state"),
            &d,
            &h,
        ));
        let step = st.slice(PROMPT, 1);
        let ds = cx.delta(unl, &step, &h.state, 0, KDA_SHAPE, Gran::Key, 1)?;
        let hs = kda_delta_ref(&step, &h.state, 1);
        out.push(delta_line(
            &format!("kda decode step at depth {PROMPT}"),
            &ds,
            &hs,
        ));

        // kda_delta with every key given its head's decay is gdn_delta.
        let m = 64;
        let mut heads = st.slice(0, m);
        heads.decay = Lcg(0x6864).fill(m * nv, 0.5, 1.0);
        heads.dn = nv;
        let mut keys = st.slice(0, m);
        keys.decay = heads
            .decay
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, HEAD))
            .collect();
        let dh = cx.delta(unl, &heads, &zero, 0, KDA_SHAPE, Gran::Head, m)?;
        let dk = cx.delta(unl, &keys, &zero, 0, KDA_SHAPE, Gran::Key, m)?;
        out.push(delta_line(
            &format!("kda_delta m={m} with each key at its head's decay vs gdn_delta"),
            &dk,
            &dh,
        ));

        let mut r = Lcg(0x6b6e);
        let n = PROMPT * nv * HEAD;
        let o = r.fill(n, -0.5, 0.5);
        let z = r.fill(n, -4.0, 4.0);
        for m in [PROMPT, 1] {
            let len = m * nv * HEAD;
            let (o, z) = (&o[..len], &z[..len]);
            let d = cx.norm_act(unl, (o, z, &l.gain), KDA_EPS, nv, GATE_SIGMOID, m)?;
            let h = norm_gate_host::<GATE_SIGMOID>(o, z, &l.gain, KDA_EPS);
            let pass = bits_equal(&d, &h);
            println!(
                "kda norm_gate sigmoid n_v={nv} m={m} y {} {}",
                cmp(&d, &h),
                verdict(pass)
            );
            out.push(pass);
        }

        out.push(kda_depth(cx)?);
        out.push(kda_refusals(cx, &l, &tk, &st)?);
        Ok(out)
    }

    /// 4,096 tokens through the KDA conv and delta on the card in launches of
    /// 6, 1,018 and 3,072, the state after the last against the host rule
    /// over all 4,096 at once.
    fn kda_depth(cx: &Ctx<'_>) -> Result<bool, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let total = DEPTHS[DEPTHS.len() - 1];
        let l = KdaLayer::new(0x6b64_6570);
        let tk = KdaTokens::new(total, 0x6b68);
        let mut ring = vec![0.0f32; KDA_SHAPE.ring_len()];
        let mut state = vec![0.0f32; KDA_SHAPE.state_len()];
        let mut steps = Step::empty(KDA_SHAPE, KDA_SHAPE.n_v * HEAD);
        let mut t0 = 0;
        for &d in &DEPTHS {
            let m = d - t0;
            let c = cx.kda_conv(
                unl,
                &l,
                &tk.slice(t0, m),
                &ring,
                &positions(t0, m),
                KDA_LB,
                m,
            )?;
            ring = c.ring.clone();
            let st = Step::of(&c, KDA_SHAPE);
            state = cx
                .delta(unl, &st, &state, 0, KDA_SHAPE, Gran::Key, m)?
                .state;
            steps.extend(&st);
            t0 = d;
        }
        let zero = vec![0.0f32; KDA_SHAPE.state_len()];
        let h = kda_delta_ref(&steps, &zero, total);
        let pass = bits_equal(&state, &h.state);
        println!(
            "kda depth {total} tokens in launches of 6, 1018, 3072: state vs the host rule over \
             all {total} at once {} {}",
            cmp(&state, &h.state),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The KDA launchers refuse by name a decay of the per-head length and
    /// a bound that is not below 0.
    fn kda_refusals(
        cx: &Ctx<'_>,
        l: &KdaLayer,
        tk: &KdaTokens,
        st: &Step,
    ) -> Result<bool, GateError> {
        let s = cx.stream();
        let unl = cx.gpu.unlabelled_sink();
        let nv = KDA_SHAPE.n_v;
        let one = st.slice(0, 1);
        let qkv = DeviceBuffer::from_host(s, &one.qkv)?;
        let beta = DeviceBuffer::from_host(s, &one.beta)?;
        let short = DeviceBuffer::from_host(s, &one.decay[..nv])?;
        let lw = DeviceBuffer::from_host(s, &[0u32])?;
        let mut o = DeviceBuffer::from_host(s, &vec![0.0f32; nv * HEAD])?;
        let mut state = DeviceBuffer::from_host(s, &vec![0.0f32; KDA_SHAPE.state_len()])?;
        let decay_said = match cx.k.delta.enqueue_kda_delta(
            s,
            DeltaArgs {
                qkv: &qkv,
                beta: &beta,
                decay: &short,
                lane: &lw,
                lane_at: 0,
                lanes: LANES,
                shape: KDA_SHAPE,
                m: 1,
                fault: unl,
                o: &mut o,
                state: &mut state,
            },
        ) {
            Ok(()) => (false, "launched".to_owned()),
            Err(e) => {
                let e = e.to_string();
                (e.contains(&format!("decay.len() {nv} < {}", nv * HEAD)), e)
            }
        };
        let lb_said = match cx.kda_conv(
            unl,
            l,
            &tk.slice(0, 1),
            &vec![0.0; KDA_SHAPE.ring_len()],
            &[0],
            0.0,
            1,
        ) {
            Ok(_) => (false, "launched".to_owned()),
            Err(e) => {
                let e = e.to_string();
                (e.contains("lb=0"), e)
            }
        };
        s.synchronize()?;
        let pass = decay_said.0 && lb_said.0;
        println!(
            "kda launchers refuse a per-head decay: \"{}\" and lb=0: \"{}\" {}",
            decay_said.1,
            lb_said.1,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 10 (K1, Qwen3.8's shape): the GDN conv and delta at 16/48
    /// tiled and the sigmoid-gated norm at n_v 48, each against its host
    /// rule bit for bit.
    fn k1_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let nv = K1_SHAPE.n_v;
        let l = Layer::with(0x006b_316c, K1_SHAPE);
        let tk = Tokens::with(PROMPT, 0x6b31_746b, K1_SHAPE);
        let dirty = Lcg(0x006b_3172).fill(K1_SHAPE.ring_len(), -1.0, 1.0);
        let mut out = Vec::new();

        let pos = positions(P0, PROMPT);
        let d = cx.conv(unl, &l, &tk, &dirty, &pos, PROMPT)?;
        let h = conv_host(&l, &tk, &dirty, &pos, PROMPT);
        let (pass, line) = conv_same(&d, &h);
        println!(
            "k1 conv n_k=16 n_v={nv} m={PROMPT} at p0={P0} over a random ring: {line} {}",
            verdict(pass)
        );
        out.push(pass);

        let zero_ring = vec![0.0f32; K1_SHAPE.ring_len()];
        let st = Step::of(
            &conv_host(&l, &tk, &zero_ring, &positions(0, PROMPT), PROMPT),
            K1_SHAPE,
        );
        let zero = vec![0.0f32; K1_SHAPE.state_len()];
        let d = cx.delta(unl, &st, &zero, 0, K1_SHAPE, Gran::Head, PROMPT)?;
        let h = delta_host(
            &st.qkv, &st.beta, &st.decay, &zero, LANES, 0, K1_SHAPE, PROMPT,
        );
        out.push(delta_line(
            &format!("k1 n_k=16 n_v={nv} tiled prompt m={PROMPT} from a zero state"),
            &d,
            &h,
        ));

        let mut r = Lcg(0x006b_316e);
        let n = PROMPT * nv * HEAD;
        let o = r.fill(n, -0.5, 0.5);
        let z = r.fill(n, -4.0, 4.0);
        for m in [PROMPT, 1] {
            let len = m * nv * HEAD;
            let (o, z) = (&o[..len], &z[..len]);
            let d = cx.norm_act(unl, (o, z, &l.gain), EPS, nv, GATE_SIGMOID, m)?;
            let h = norm_gate_host::<GATE_SIGMOID>(o, z, &l.gain, EPS);
            let pass = bits_equal(&d, &h);
            println!(
                "k1 norm_gate sigmoid n_v={nv} m={m} y {} {}",
                cmp(&d, &h),
                verdict(pass)
            );
            out.push(pass);
        }
        Ok(out)
    }

    /// Clause 11: the three new entries' fault sites, as clause 7.
    fn kda_fault_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let nv = KDA_SHAPE.n_v;
        let unl = cx.gpu.unlabelled_sink();
        let m = 16;
        let mut out = Vec::new();

        // KDA conv: a NaN forget value (token 3, head 5, key 40) reaches that
        // decay alone.
        let l = KdaLayer::new(0x006b_666c);
        let tk = KdaTokens::new(m, 0x006b_6674);
        let ring = Lcg(0x006b_6672).fill(KDA_SHAPE.ring_len(), -1.0, 1.0);
        let pos = positions(100, m);
        let clean = cx.kda_conv(unl, &l, &tk, &ring, &pos, KDA_LB, m)?;
        let layer = 30usize;
        let sink = cx.gpu.layer_sink(layer)?;
        let before = cx.gpu.fault()?;
        let mut bad_tk = tk.slice(0, m);
        let at = (3 * nv + 5) * HEAD + 40;
        bad_tk.f[at] = f32::NAN;
        let bad = cx.kda_conv(sink, &l, &bad_tk, &ring, &pos, KDA_LB, m)?;
        let word = cx.gpu.take_fault()?;
        let _ = cx.kda_conv(sink, &l, &tk, &ring, &pos, KDA_LB, m)?;
        let after = cx.gpu.fault()?;
        let outs = |c: &ConvOut| vec![c.y.clone(), c.beta.clone(), c.decay.clone(), c.ring.clone()];
        out.push(
            Planted {
                what: "kda conv NaN forget value",
                want: Fault::at(u32::try_from(layer)?, FaultSite::LinearConv),
                before,
                word,
                after,
                hit: vec![vec![], vec![], vec![at], vec![]],
                clean: outs(&clean),
                bad: outs(&bad),
            }
            .judge(),
        );

        // KDA delta: a NaN decay (token 9, head 4, key 17) reaches every
        // column of head 4 from token 9, and the head's whole state.
        let st = kda_host_step(m, 0x006b_6664);
        let zero = vec![0.0f32; KDA_SHAPE.state_len()];
        let clean = cx.delta(unl, &st, &zero, 0, KDA_SHAPE, Gran::Key, m)?;
        let layer = 31usize;
        let sink = cx.gpu.layer_sink(layer)?;
        let before = cx.gpu.fault()?;
        let mut bst = st.slice(0, m);
        let (h_nan, t_nan) = (4usize, 9usize);
        bst.decay[(t_nan * nv + h_nan) * HEAD + 17] = f32::NAN;
        let bad = cx.delta(sink, &bst, &zero, 0, KDA_SHAPE, Gran::Key, m)?;
        let word = cx.gpu.take_fault()?;
        let _ = cx.delta(sink, &st, &zero, 0, KDA_SHAPE, Gran::Key, m)?;
        let after = cx.gpu.fault()?;
        let ho: Vec<usize> = (t_nan..m)
            .flat_map(|t| (0..HEAD).map(move |c| (t * nv + h_nan) * HEAD + c))
            .collect();
        let hs: Vec<usize> = (h_nan * HEAD * HEAD..(h_nan + 1) * HEAD * HEAD).collect();
        out.push(
            Planted {
                what: "kda delta NaN key decay",
                want: Fault::at(u32::try_from(layer)?, FaultSite::LinearDelta),
                before,
                word,
                after,
                hit: vec![ho, hs],
                clean: vec![clean.o, clean.state],
                bad: vec![bad.o, bad.state],
            }
            .judge(),
        );

        // Sigmoid-gated norm: a NaN gate value (token 3, head 7, value 40).
        let mut r = Lcg(0x006b_666e);
        let n = m * nv * HEAD;
        let o = r.fill(n, -0.5, 0.5);
        let z = r.fill(n, -4.0, 4.0);
        let clean = cx.norm_act(unl, (&o, &z, &l.gain), KDA_EPS, nv, GATE_SIGMOID, m)?;
        let layer = 32usize;
        let sink = cx.gpu.layer_sink(layer)?;
        let before = cx.gpu.fault()?;
        let mut bz = z.clone();
        let at = (3 * nv + 7) * HEAD + 40;
        bz[at] = f32::NAN;
        let bad = cx.norm_act(sink, (&o, &bz, &l.gain), KDA_EPS, nv, GATE_SIGMOID, m)?;
        let word = cx.gpu.take_fault()?;
        let _ = cx.norm_act(sink, (&o, &z, &l.gain), KDA_EPS, nv, GATE_SIGMOID, m)?;
        let after = cx.gpu.fault()?;
        out.push(
            Planted {
                what: "norm_gate sigmoid NaN gate",
                want: Fault::at(u32::try_from(layer)?, FaultSite::LinearGate),
                before,
                word,
                after,
                hit: vec![vec![at]],
                clean: vec![clean],
                bad: vec![bad],
            }
            .judge(),
        );
        Ok(out)
    }

    /// The out gate clauses' attention heads (Solar-Open2's 64), each [`HEAD`] wide.
    const GATE_N_HEAD: usize = 64;

    /// [`kda_conv_host_under`] Solar-Open2's rule.
    fn sp2_conv_host(l: &KdaLayer, tk: &KdaTokens, ring: &[f32], pos: &[u32], m: usize) -> ConvOut {
        kda_conv_host_under(SP2, l, tk, ring, pos, m)
    }

    /// Clause 14 (Solar-Open2's rule): the softplus KDA prep and the out gate against
    /// their host rules bit for bit, the prep against `kda_conv_prep` and the
    /// f64 decay, the launchers' refusals.
    fn sp2_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let nv = KDA_SHAPE.n_v;
        let l = KdaLayer::new(0x7370_326c);
        let tk = KdaTokens::new(PROMPT, 0x7370_746b);
        let dirty = Lcg(0x7370_7269).fill(KDA_SHAPE.ring_len(), -1.0, 1.0);
        let mut out = Vec::new();

        for m in [PROMPT, 1] {
            let t = tk.slice(0, m);
            let pos = positions(P0, m);
            let d = cx.kda_conv_sp2(unl, &l, &t, &dirty, &pos, m)?;
            let h = sp2_conv_host(&l, &t, &dirty, &pos, m);
            let (pass, line) = conv_same(&d, &h);
            println!(
                "sp2 conv m={m} at p0={P0} over a random ring: {line} {}",
                verdict(pass)
            );
            out.push(pass);
        }

        // The conv, the norm and the ring are kda_conv_prep's, β is twice its
        // β: both entries on the same channels, taps, projections and ring.
        let pos = positions(P0, PROMPT);
        let sp = cx.kda_conv_sp2(unl, &l, &tk, &dirty, &pos, PROMPT)?;
        let gl = cx.kda_conv(unl, &l, &tk, &dirty, &pos, KDA_LB, PROMPT)?;
        let twice: Vec<f32> = gl.beta.iter().map(|v| 2.0 * v).collect();
        let pass = bits_equal(&sp.y, &gl.y)
            && bits_equal(&sp.ring, &gl.ring)
            && bits_equal(&sp.beta, &twice);
        println!(
            "sp2 conv m={PROMPT} vs kda_conv_prep on the same inputs: y {} ring {} beta vs twice \
             its beta {} {}",
            cmp(&sp.y, &gl.y),
            cmp(&sp.ring, &gl.ring),
            cmp(&sp.beta, &twice),
            verdict(pass)
        );
        out.push(pass);

        // The decay against exp(ssm_a·ln(1 + e^(f + dt))) in f64 on the same
        // f32 inputs, g the exponent. Band: 4e-7 for the exp polynomial and
        // the final rounding, 1e-7·|ssm_a| for the rounded `1 + e^x` before the
        // log (half an ulp) and ggml's zero below x ≈ −17, and |g|·8e-7 for
        // the rounded sum, the log polynomial and the product.
        let mut worst = 0.0f64;
        let mut inside = true;
        for t in 0..PROMPT {
            for h in 0..nv {
                for k in 0..HEAD {
                    let at = (t * nv + h) * HEAD + k;
                    let x = f64::from(tk.f[at]) + f64::from(l.dt[h * HEAD + k]);
                    let g = f64::from(l.sa[h]) * x.exp().ln_1p();
                    let want = g.exp();
                    let rel = (f64::from(sp.decay[at]) - want).abs() / want;
                    let band = 4e-7 + 1e-7 * f64::from(l.sa[h]).abs() + 8e-7 * g.abs();
                    worst = worst.max(rel / band);
                    inside &= rel <= band && (0.0..=1.0).contains(&sp.decay[at]);
                }
            }
        }
        println!(
            "sp2 conv m={PROMPT} decay vs the f64 softplus rule: worst error {worst:.3} of the \
             band, inside [0, 1] {}",
            verdict(inside)
        );
        out.push(inside);

        let mut r = Lcg(0x7367);
        let n = PROMPT * GATE_N_HEAD * HEAD;
        let attn = r.fill(n, -2.0, 2.0);
        let gate = r.fill(n, -6.0, 6.0);
        for m in [PROMPT, 1] {
            let len = m * GATE_N_HEAD * HEAD;
            let (a, g) = (&attn[..len], &gate[..len]);
            let d = cx.out_gate(unl, (a, g), GATE_N_HEAD, m)?;
            let h = out_gate_host(a, g);
            let pass = bits_equal(&d, &h);
            println!(
                "out_gate n_head={GATE_N_HEAD} m={m} y {} {}",
                cmp(&d, &h),
                verdict(pass)
            );
            out.push(pass);
        }

        out.push(sp2_refusals(cx, &l, &tk)?);
        Ok(out)
    }

    /// The KDA and out gate launchers refuse by name: a per-head-length `f` to the
    /// softplus prep, a gate and a β scale no entry runs together, a short gate to
    /// the out gate.
    fn sp2_refusals(cx: &Ctx<'_>, l: &KdaLayer, tk: &KdaTokens) -> Result<bool, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let nv = KDA_SHAPE.n_v;
        let mut short = tk.slice(0, 1);
        short.f.truncate(nv);
        let f_said =
            match cx.kda_conv_sp2(unl, l, &short, &vec![0.0; KDA_SHAPE.ring_len()], &[0], 1) {
                Ok(_) => (false, "launched".to_owned()),
                Err(e) => {
                    let e = e.to_string();
                    (e.contains(&format!("f.len() {nv} < {}", nv * HEAD)), e)
                }
            };
        let ring = vec![0.0; KDA_SHAPE.ring_len()];
        let mixes = [
            (bounded(KDA_LB).0, KdaBetaScale::X2),
            (KdaGateRule::Softplus, KdaBetaScale::X1),
        ];
        let mut mix_said = (true, String::new());
        for rule in mixes {
            match cx.kda_prep(rule, unl, l, &tk.slice(0, 1), &ring, &[0], 1) {
                Ok(_) => mix_said = (false, "launched".to_owned()),
                Err(e) => {
                    let e = e.to_string();
                    mix_said.0 &= e.contains("no KDA entry runs");
                    mix_said.1 = e;
                }
            }
        }
        let n = GATE_N_HEAD * HEAD;
        let a = vec![0.5f32; n];
        let gate_said = match cx.out_gate(unl, (&a, &a[..n - 1]), GATE_N_HEAD, 1) {
            Ok(_) => (false, "launched".to_owned()),
            Err(e) => {
                let e = e.to_string();
                (e.contains(&format!("gate.len() {} < {n}", n - 1)), e)
            }
        };
        let pass = f_said.0 && mix_said.0 && gate_said.0;
        println!(
            "sp2 launchers refuse a per-head f: \"{}\", a mixed gate and scale: \"{}\" and a short gate: \"{}\" {}",
            f_said.1,
            mix_said.1,
            gate_said.1,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 15 (Solar-Open2's rule): a NaN forget value and an infinite β
    /// projection in the softplus KDA prep, a NaN gate and an infinite gate
    /// (finite `attn`) in the out gate, each judged as clause 7.
    fn sp2_fault_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let nv = KDA_SHAPE.n_v;
        let unl = cx.gpu.unlabelled_sink();
        let m = 16;
        let mut out = Vec::new();

        let l = KdaLayer::new(0x0073_7066);
        let tk = KdaTokens::new(m, 0x0073_7074);
        let ring = Lcg(0x0073_7072).fill(KDA_SHAPE.ring_len(), -1.0, 1.0);
        let pos = positions(100, m);
        let clean = cx.kda_conv_sp2(unl, &l, &tk, &ring, &pos, m)?;
        let outs = |c: &ConvOut| vec![c.y.clone(), c.beta.clone(), c.decay.clone(), c.ring.clone()];

        // A NaN forget value (token 3, head 5, key 40), then an infinite one
        // (token 5, head 2, key 77), each reaches that decay alone: softplus(inf)
        // times a negative `ssm_a` is −inf and its exponential the finite 0,
        // which must not be written.
        for (layer, what, at, bad_value) in [
            (
                33usize,
                "sp2 conv NaN forget value",
                (3 * nv + 5) * HEAD + 40,
                f32::NAN,
            ),
            (
                37usize,
                "sp2 conv infinite forget value",
                (5 * nv + 2) * HEAD + 77,
                f32::INFINITY,
            ),
        ] {
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            let mut bad_tk = tk.slice(0, m);
            bad_tk.f[at] = bad_value;
            let bad = cx.kda_conv_sp2(sink, &l, &bad_tk, &ring, &pos, m)?;
            let word = cx.gpu.take_fault()?;
            let _ = cx.kda_conv_sp2(sink, &l, &tk, &ring, &pos, m)?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, FaultSite::LinearConv),
                    before,
                    word,
                    after,
                    hit: vec![vec![], vec![], vec![at], vec![]],
                    clean: outs(&clean),
                    bad: outs(&bad),
                }
                .judge(),
            );
        }

        // An infinite β projection (token 7, head 9): sigmoid(inf) is 1, so
        // β = 2 would be finite; it must be NaN and raise.
        let layer = 34usize;
        let sink = cx.gpu.layer_sink(layer)?;
        let before = cx.gpu.fault()?;
        let mut bad_tk = tk.slice(0, m);
        let at = 7 * nv + 9;
        bad_tk.b[at] = f32::INFINITY;
        let bad = cx.kda_conv_sp2(sink, &l, &bad_tk, &ring, &pos, m)?;
        let word = cx.gpu.take_fault()?;
        let _ = cx.kda_conv_sp2(sink, &l, &tk, &ring, &pos, m)?;
        let after = cx.gpu.fault()?;
        out.push(
            Planted {
                what: "sp2 conv infinite beta projection",
                want: Fault::at(u32::try_from(layer)?, FaultSite::LinearConv),
                before,
                word,
                after,
                hit: vec![vec![], vec![at], vec![], vec![]],
                clean: outs(&clean),
                bad: outs(&bad),
            }
            .judge(),
        );

        // Out gate: a NaN gate (token 3, head 7, value 40), then an infinite
        // gate at another value, whose sigmoid is 1 and would pass `attn`.
        let mut r = Lcg(0x0073_6766);
        let n = m * GATE_N_HEAD * HEAD;
        let attn = r.fill(n, -2.0, 2.0);
        let gate = r.fill(n, -6.0, 6.0);
        let clean = cx.out_gate(unl, (&attn, &gate), GATE_N_HEAD, m)?;
        for (layer, what, at, bad_value) in [
            (
                35usize,
                "out_gate NaN gate",
                (3 * GATE_N_HEAD + 7) * HEAD + 40,
                f32::NAN,
            ),
            (
                36usize,
                "out_gate infinite gate",
                (5 * GATE_N_HEAD + 2) * HEAD + 99,
                f32::INFINITY,
            ),
        ] {
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            let mut bg = gate.clone();
            bg[at] = bad_value;
            let bad = cx.out_gate(sink, (&attn, &bg), GATE_N_HEAD, m)?;
            let word = cx.gpu.take_fault()?;
            let _ = cx.out_gate(sink, (&attn, &gate), GATE_N_HEAD, m)?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, FaultSite::F32Product),
                    before,
                    word,
                    after,
                    hit: vec![vec![at]],
                    clean: vec![clean.clone()],
                    bad: vec![bad],
                }
                .judge(),
            );
        }
        Ok(out)
    }

    /// Recovery preserves a verify's base and commits exactly its chosen
    /// prefix, on one lane (Qwen3.8's store) and on [`ROW_LANES`].
    fn recovery_clauses(cx: &Ctx<'_>, bench: bool) -> Result<Vec<bool>, GateError> {
        let s = cx.stream();
        let m = ROW_LANES;
        let len = K1_SHAPE.state_len();
        let l = Layer::with(0x7265_636f, K1_SHAPE);
        let tk = Tokens::with(m, 0x7265_6374, K1_SHAPE);
        let st = Step::of(
            &conv_host(
                &l,
                &tk,
                &vec![0.0; K1_SHAPE.ring_len()],
                &positions(0, m),
                m,
            ),
            K1_SHAPE,
        );
        let qkv = DeviceBuffer::from_host(s, &st.qkv)?;
        let beta = DeviceBuffer::from_host(s, &st.beta)?;
        let decay = DeviceBuffer::from_host(s, &st.decay)?;
        let pd = DeviceBuffer::from_host(s, &[40u32])?;
        // A parked slot can commit after another slot rewrites the parameter word.
        let commit_pos = DeviceBuffer::from_host(s, &[999u32])?;
        let lanes4 = Lcg(0x7265_6373).fill(ROW_LANES * len, -0.1, 0.1);
        let record_len = recovery_record_len(K1_SHAPE, m);
        let mut out = Vec::new();
        for (lanes, c) in [(1, 0), (ROW_LANES, 0), (ROW_LANES, ROW_LANES - 1)] {
            for carried in [false, true] {
                let lw = DeviceBuffer::from_host(s, &[c as u32])?;
                let mut stamps = vec![NEVER; lanes];
                stamps[c] = 40;
                let initial = lanes4[..lanes * len].to_vec();
                let (initial, stamps, carry) = if carried {
                    // The prompt call runs on a state of ROW_LANES lanes; the
                    // first `lanes` of it are the store's.
                    let mut before_stamps = vec![NEVER; ROW_LANES];
                    before_stamps[c] = 37;
                    let mut wide = initial.clone();
                    wide.resize(ROW_LANES * len, 0.0);
                    let (mut d, mut sp, carry) = cx.delta_carried(
                        cx.gpu.unlabelled_sink(),
                        &st.slice(0, 3),
                        (&wide, &before_stamps, None),
                        (
                            LaneCall {
                                lane: c as u32,
                                p0: 37,
                                each: false,
                            },
                            Some(prompt_work_len(K1_SHAPE, 3)),
                            Form::Plain,
                        ),
                        3,
                    )?;
                    d.state.truncate(lanes * len);
                    sp.truncate(lanes);
                    (d.state, sp, Some(carry))
                } else {
                    (initial, stamps, None)
                };
                let cd = carry
                    .as_ref()
                    .map(|c| DeviceBuffer::from_host(s, c))
                    .transpose()?;
                let state0 = match &carry {
                    Some(carry) => bloomery_gpu::linear::delta::carry_fold_host(
                        carry,
                        &initial[c * len..(c + 1) * len],
                        40,
                        K1_SHAPE,
                    ),
                    None => initial[c * len..(c + 1) * len].to_vec(),
                };
                let enqueue = |stream: &CudaStream,
                               (recovery, each, rows): (bool, bool, usize),
                               (state, stamp, record): (
                    &mut DeviceBuffer<f32>,
                    &mut DeviceBuffer<u32>,
                    &mut DeviceBuffer<f32>,
                ),
                               o: &mut DeviceBuffer<f32>| {
                    let args = DeltaLanesArgs {
                        delta: DeltaArgs {
                            qkv: &qkv,
                            beta: &beta,
                            decay: &decay,
                            lane: &lw,
                            lane_at: 0,
                            lanes,
                            shape: K1_SHAPE,
                            m: rows,
                            fault: cx.gpu.unlabelled_sink(),
                            o,
                            state,
                        },
                        each,
                        pos: if recovery && !each { &commit_pos } else { &pd },
                        stamp,
                    };
                    if recovery {
                        cx.k.delta
                            .enqueue_delta_recovery(stream, args, cd.as_ref(), record)
                    } else {
                        cx.k.delta.enqueue_delta_lanes(stream, args, cd.as_ref())
                    }
                };
                if lanes == ROW_LANES && c == 0 && !carried {
                    let mut state = DeviceBuffer::from_host(s, &initial)?;
                    let mut stamp = DeviceBuffer::from_host(s, &stamps)?;
                    let mut record = DeviceBuffer::zeroed(s, record_len)?;
                    let mut o = DeviceBuffer::zeroed(s, m * K1_SHAPE.n_v * HEAD)?;
                    for (rows, lanes, lane_at, shape, named) in [
                        (0, ROW_LANES, 0, K1_SHAPE, "m=0"),
                        (1, 0, 0, K1_SHAPE, "over 0 lanes"),
                        (m + 1, ROW_LANES, 0, K1_SHAPE, "record.len()"),
                        (1, ROW_LANES, usize::MAX, K1_SHAPE, "overflows"),
                        (
                            1,
                            ROW_LANES,
                            0,
                            LinearShape {
                                n_k: usize::MAX,
                                n_v: usize::MAX,
                                ..K1_SHAPE
                            },
                            "overflows",
                        ),
                    ] {
                        let args = DeltaLanesArgs {
                            delta: DeltaArgs {
                                qkv: &qkv,
                                beta: &beta,
                                decay: &decay,
                                lane: &lw,
                                lane_at,
                                lanes,
                                shape,
                                m: rows,
                                fault: cx.gpu.unlabelled_sink(),
                                o: &mut o,
                                state: &mut state,
                            },
                            each: true,
                            pos: &pd,
                            stamp: &mut stamp,
                        };
                        let got =
                            cx.k.delta
                                .enqueue_delta_recovery(s, args, None, &mut record);
                        let pass = matches!(&got, Err(e) if e.to_string().contains(named));
                        println!(
                            "recovery refuses rows={rows} lanes={lanes} lane_at={lane_at}: {got:?} {}",
                            verdict(pass)
                        );
                        out.push(pass);
                    }
                }
                let want = delta_host(&st.qkv, &st.beta, &st.decay, &state0, 1, 0, K1_SHAPE, m);
                for kept in 0..=m {
                    for graph in [false, true] {
                        let mut state = DeviceBuffer::from_host(s, &initial)?;
                        let mut stamp = DeviceBuffer::from_host(s, &stamps)?;
                        let mut record = DeviceBuffer::zeroed(s, record_len)?;
                        let mut o = DeviceBuffer::zeroed(s, m * K1_SHAPE.n_v * HEAD)?;
                        let launch = |stream: &CudaStream| {
                            enqueue(
                                stream,
                                (true, true, m),
                                (&mut state, &mut stamp, &mut record),
                                &mut o,
                            )
                        };
                        if graph {
                            let g = cx.gpu.capture(launch)?;
                            g.launch(s)?;
                        } else {
                            let mut launch = launch;
                            launch(s)?;
                        }
                        let verified = o.to_host_vec(s)?;
                        let before = state.to_host_vec(s)?;
                        let unchanged = bits_equal(&before, &initial);
                        if kept != 0 {
                            let replay = |stream: &CudaStream| {
                                enqueue(
                                    stream,
                                    (true, false, kept),
                                    (&mut state, &mut stamp, &mut record),
                                    &mut o,
                                )
                            };
                            if graph {
                                cx.gpu.capture(replay)?.launch(s)?;
                            } else {
                                let mut replay = replay;
                                replay(s)?;
                            }
                        }
                        let got = state.to_host_vec(s)?;
                        let committed = if kept == 0 {
                            initial[c * len..(c + 1) * len].to_vec()
                        } else {
                            delta_host(&st.qkv, &st.beta, &st.decay, &state0, 1, 0, K1_SHAPE, kept)
                                .state
                        };
                        let sp = stamp.to_host_vec(s)?;
                        let target = if kept == 0 { c } else { (c + kept - 1) % lanes };
                        let pass = unchanged
                            && bits_equal(&verified, &want.o)
                            && bits_equal(&got[target * len..(target + 1) * len], &committed)
                            && sp[target] == 40 + kept as u32;
                        println!(
                            "recovery lanes={lanes} lane={c} kept={kept}/{m} graph={graph} carry={carried} base_unchanged={unchanged} {}",
                            verdict(pass)
                        );
                        out.push(pass);
                    }
                }
                if bench && lanes == 1 && !carried {
                    let mut stores = (0..32)
                        .map(|_| {
                            Ok((
                                DeviceBuffer::zeroed(s, lanes * len)?,
                                DeviceBuffer::from_host(s, &stamps)?,
                                DeviceBuffer::zeroed(s, record_len)?,
                            ))
                        })
                        .collect::<Result<Vec<_>, GateError>>()?;
                    let mut o = DeviceBuffer::zeroed(s, m * K1_SHAPE.n_v * HEAD)?;
                    let timed = Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
                    let start = cx.gpu.context().new_event_with_flags(timed)?;
                    let end = cx.gpu.context().new_event_with_flags(timed)?;
                    for round in 0..4 {
                        for recovery in if round % 2 == 0 {
                            [false, true]
                        } else {
                            [true, false]
                        } {
                            for (state, stamp, _) in &mut stores {
                                state.zero_raw(s)?;
                                stamp.copy_from_host(s, &stamps)?;
                            }
                            s.synchronize()?;
                            start.record(s)?;
                            for (state, stamp, record) in &mut stores {
                                enqueue(
                                    s,
                                    (recovery, recovery, m),
                                    (state, stamp, record),
                                    &mut o,
                                )?;
                            }
                            if recovery {
                                for (state, stamp, record) in &mut stores {
                                    enqueue(s, (true, false, m), (state, stamp, record), &mut o)?;
                                }
                            }
                            end.record(s)?;
                            end.synchronize()?;
                            println!(
                                "recovery bench layers=32 rows={m} kept={m} round={round} recovery={recovery} ms={}",
                                start.elapsed_ms(&end)?
                            );
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// One replay launch over several stores
    /// (`enqueue_delta_recovery_layers`) leaves every store's lanes and
    /// stamps bit for bit as that store's own replay call does, at each kept
    /// count, eager and captured, for stores with and without a carry; a
    /// stamp planted wrong in one store raises the fault its own call raises,
    /// under its layer. A table whose state or stamp bytes overlap another
    /// state's, stamp's, record's or carry's, or whose record overlaps a
    /// state or a stamp, is refused by name, windows at different addresses
    /// included. With `bench`, both replays of 32 stores are timed.
    fn recovery_layers_clauses(cx: &Ctx<'_>, bench: bool) -> Result<Vec<bool>, GateError> {
        const LAYERS: [usize; 3] = [3, 7, 30];
        type Store = (DeviceBuffer<f32>, DeviceBuffer<u32>, DeviceBuffer<f32>);
        type HostStore = (Vec<f32>, Vec<u32>);
        type Row<'b> = (
            &'b DeviceBuffer<f32>,
            &'b DeviceBuffer<u32>,
            Option<&'b DeviceBuffer<f32>>,
            &'b DeviceBuffer<f32>,
        );
        let s = cx.stream();
        let m = ROW_LANES;
        let len = K1_SHAPE.state_len();
        let l = Layer::with(0x6c79_7273, K1_SHAPE);
        let tk = Tokens::with(m, 0x6c79_7274, K1_SHAPE);
        let st = Step::of(
            &conv_host(
                &l,
                &tk,
                &vec![0.0; K1_SHAPE.ring_len()],
                &positions(0, m),
                m,
            ),
            K1_SHAPE,
        );
        let qkv = DeviceBuffer::from_host(s, &st.qkv)?;
        let beta = DeviceBuffer::from_host(s, &st.beta)?;
        let decay = DeviceBuffer::from_host(s, &st.decay)?;
        let pd = DeviceBuffer::from_host(s, &[40u32])?;
        // A replay reads its position from the record, not the call's word.
        let commit_pos = DeviceBuffer::from_host(s, &[999u32])?;
        let c = 1usize;
        let lw = DeviceBuffer::from_host(s, &[c as u32])?;
        // Each store recorded by its own verify of m rows from position 40:
        // store 0 without a carry, the others with the prompt form's carry.
        let mut recorded = Vec::new();
        for (i, &layer) in LAYERS.iter().enumerate() {
            let initial = Lcg(0x6c79_7273 + i as u64).fill(ROW_LANES * len, -0.1, 0.1);
            let mut stamps = vec![NEVER; ROW_LANES];
            stamps[c] = 40;
            let (initial, stamps, carry) = if i == 0 {
                (initial, stamps, None)
            } else {
                let mut before = stamps.clone();
                before[c] = 37;
                let (d, sp, carry) = cx.delta_carried(
                    cx.gpu.unlabelled_sink(),
                    &st.slice(0, 3),
                    (&initial, &before, None),
                    (
                        LaneCall {
                            lane: c as u32,
                            p0: 37,
                            each: false,
                        },
                        Some(prompt_work_len(K1_SHAPE, 3)),
                        Form::Plain,
                    ),
                    3,
                )?;
                (d.state, sp, Some(carry))
            };
            let mut state = DeviceBuffer::from_host(s, &initial)?;
            let mut stamp = DeviceBuffer::from_host(s, &stamps)?;
            let mut record = DeviceBuffer::zeroed(s, recovery_record_len(K1_SHAPE, m))?;
            let carry = carry.map(|c| DeviceBuffer::from_host(s, &c)).transpose()?;
            let mut o = DeviceBuffer::zeroed(s, m * K1_SHAPE.n_v * HEAD)?;
            cx.k.delta.enqueue_delta_recovery(
                s,
                DeltaLanesArgs {
                    delta: DeltaArgs {
                        qkv: &qkv,
                        beta: &beta,
                        decay: &decay,
                        lane: &lw,
                        lane_at: 0,
                        lanes: ROW_LANES,
                        shape: K1_SHAPE,
                        m,
                        fault: cx.gpu.layer_sink(layer)?,
                        o: &mut o,
                        state: &mut state,
                    },
                    each: true,
                    pos: &pd,
                    stamp: &mut stamp,
                },
                carry.as_ref(),
                &mut record,
            )?;
            recorded.push((
                layer,
                (state.to_host_vec(s)?, stamp.to_host_vec(s)?),
                record.to_host_vec(s)?,
                carry,
            ));
        }
        let clean = cx.gpu.take_fault()?.is_none();
        let upload = |planted: bool| -> Result<Vec<Store>, GateError> {
            recorded
                .iter()
                .enumerate()
                .map(|(i, (_, (state, stamps), record, _))| {
                    let mut stamps = stamps.clone();
                    if planted && i == 1 {
                        stamps[c] = 41;
                    }
                    Ok((
                        DeviceBuffer::from_host(s, state)?,
                        DeviceBuffer::from_host(s, &stamps)?,
                        DeviceBuffer::from_host(s, record)?,
                    ))
                })
                .collect()
        };
        let table_of = |bufs: &[Store]| {
            let rows: Vec<RecoveryStore<'_>> = bufs
                .iter()
                .zip(&recorded)
                .map(
                    |((state, stamp, record), (layer, _, _, carry))| RecoveryStore {
                        layer: *layer,
                        state,
                        stamp,
                        carry: carry.as_ref(),
                        record,
                    },
                )
                .collect();
            // SAFETY: the buffers outlive every launch of the table, which
            // runs before they drop, and nothing else writes them meanwhile.
            unsafe { RecoveryTable::new(s, K1_SHAPE, (ROW_LANES, m), &rows) }
        };
        let host = |bufs: &[Store]| -> Result<Vec<HostStore>, GateError> {
            bufs.iter()
                .map(|(state, stamp, _)| Ok((state.to_host_vec(s)?, stamp.to_host_vec(s)?)))
                .collect()
        };
        let mut out = vec![clean];
        println!(
            "recovery layers record stores={} clean={clean} {}",
            LAYERS.len(),
            verdict(clean)
        );
        // Refused by name: a state or stamp whose bytes overlap another
        // state's, stamp's or carry's, shared or as windows at different
        // addresses, a record over a state, and a kept count outside
        // 1..=rows. Accepted: stamps that only abut, and a carry or a record
        // two stores read.
        let bufs = upload(false)?;
        let ((s0, t0, r0), (s1, t1, r1)) = (&bufs[0], &bufs[1]);
        let pair = |a: Row<'_>, b: Row<'_>| {
            let rows =
                [(LAYERS[0], a), (LAYERS[1], b)].map(|(layer, (state, stamp, carry, record))| {
                    RecoveryStore {
                        layer,
                        state,
                        stamp,
                        carry,
                        record,
                    }
                });
            // SAFETY: the buffers outlive the table, which is never launched.
            unsafe { RecoveryTable::new(s, K1_SHAPE, (ROW_LANES, m), &rows) }.map(drop)
        };
        let total = ROW_LANES * len;
        let carry_len = K1_SHAPE.carry_len();
        let words = DeviceBuffer::<u32>::zeroed(s, 2 * ROW_LANES)?;
        let stamp_at = |byte| Window::<u32>::of(&words, byte, ROW_LANES);
        let (tw0, tw1, tw_next) = (stamp_at(0)?, stamp_at(4)?, stamp_at(4 * ROW_LANES)?);
        let wide = DeviceBuffer::<f32>::zeroed(s, total + carry_len)?;
        let (sw0, sw16) = (
            Window::<f32>::of(&wide, 0, total)?,
            Window::<f32>::of(&wide, 16, total)?,
        );
        let cw16 = Window::<f32>::of(&wide, 16, carry_len)?;
        let rw16 = Window::<f32>::of(&wide, 16, recovery_record_len(K1_SHAPE, m))?;
        let tin = Window::<u32>::of(s0, 0, ROW_LANES)?;
        let shared = recorded[1].3.as_ref();
        let table = table_of(&bufs)?;
        let launch = |kept| {
            cx.k.delta.enqueue_delta_recovery_layers(
                s,
                (&lw, 0),
                kept,
                &table,
                cx.gpu.unlabelled_sink(),
            )
        };
        for (what, got, want) in [
            (
                "shared stamp",
                pair((s0, t0, None, r0), (s1, t0, None, r1)),
                Some("store 1: its stamp overlaps store 0's stamp"),
            ),
            (
                "shared state",
                pair((s0, t0, None, r0), (s0, t1, None, r1)),
                Some("store 1: its state overlaps store 0's state"),
            ),
            (
                "stamps 4 bytes apart",
                pair((s0, &tw0, None, r0), (s1, &tw1, None, r1)),
                Some("store 1: its stamp overlaps store 0's stamp"),
            ),
            (
                "states 16 bytes apart",
                pair((&sw0, t0, None, r0), (&sw16, t1, None, r1)),
                Some("store 1: its state overlaps store 0's state"),
            ),
            (
                "stamp inside a state",
                pair((s0, t0, None, r0), (s1, &tin, None, r1)),
                Some("store 1: its stamp overlaps store 0's state"),
            ),
            (
                "carry over another state",
                pair((&sw0, t0, None, r0), (s1, t1, Some(&cw16), r1)),
                Some("store 1: its carry overlaps store 0's state"),
            ),
            (
                "carry over its own state",
                pair((s0, t0, None, r0), (&sw0, t1, Some(&cw16), r1)),
                Some("store 1: its carry overlaps store 1's state"),
            ),
            (
                "abutting stamps",
                pair((s0, &tw0, None, r0), (s1, &tw_next, None, r1)),
                None,
            ),
            (
                "record over another state",
                pair((&sw0, t0, None, r0), (s1, t1, None, &rw16)),
                Some("store 1: its record overlaps store 0's state"),
            ),
            (
                "record over its own state",
                pair((s0, t0, None, r0), (&sw0, t1, None, &rw16)),
                Some("store 1: its record overlaps store 1's state"),
            ),
            (
                "shared carry",
                pair((s0, t0, shared, r0), (s1, t1, shared, r0)),
                None,
            ),
            (
                "lane inside a stamp",
                cx.k.delta.enqueue_delta_recovery_layers(
                    s,
                    (t0, c),
                    1,
                    &table,
                    cx.gpu.unlabelled_sink(),
                ),
                Some("lane word overlaps replay state or stamps"),
            ),
            (
                "lane inside a state",
                cx.k.delta.enqueue_delta_recovery_layers(
                    s,
                    (&tin, 0),
                    1,
                    &table,
                    cx.gpu.unlabelled_sink(),
                ),
                Some("lane word overlaps replay state or stamps"),
            ),
            (
                "lane at the last stamp",
                cx.k.delta.enqueue_delta_recovery_layers(
                    s,
                    (t0, ROW_LANES - 1),
                    1,
                    &table,
                    cx.gpu.unlabelled_sink(),
                ),
                Some("lane word overlaps replay state or stamps"),
            ),
            (
                "lane past its buffer",
                cx.k.delta.enqueue_delta_recovery_layers(
                    s,
                    (&lw, 1),
                    1,
                    &table,
                    cx.gpu.unlabelled_sink(),
                ),
                Some("lane.len()"),
            ),
            ("kept=0", launch(0), Some("need rows in")),
            ("kept=rows+1", launch(m + 1), Some("need rows in")),
        ] {
            let (named, got) = match (got, want) {
                (Ok(()), want) => (want.is_none(), "accepted".to_string()),
                (Err(e), Some(want)) => (e.to_string().contains(want), e.to_string()),
                (Err(e), None) => (false, e.to_string()),
            };
            println!(
                "recovery layers refusal {what} want={want:?} got={got:?} {}",
                verdict(named)
            );
            out.push(named);
        }
        let mut o = DeviceBuffer::zeroed(s, m * K1_SHAPE.n_v * HEAD)?;
        for kept in 1..=m {
            for planted in [false, true] {
                let mut each = upload(planted)?;
                for ((state, stamp, record), (layer, _, _, carry)) in each.iter_mut().zip(&recorded)
                {
                    cx.k.delta.enqueue_delta_recovery(
                        s,
                        DeltaLanesArgs {
                            delta: DeltaArgs {
                                qkv: &qkv,
                                beta: &beta,
                                decay: &decay,
                                lane: &lw,
                                lane_at: 0,
                                lanes: ROW_LANES,
                                shape: K1_SHAPE,
                                m: kept,
                                fault: cx.gpu.layer_sink(*layer)?,
                                o: &mut o,
                                state,
                            },
                            each: false,
                            pos: &commit_pos,
                            stamp,
                        },
                        carry.as_ref(),
                        record,
                    )?;
                }
                let want_fault = cx.gpu.take_fault()?;
                let want = host(&each)?;
                for graph in [false, true] {
                    let one = upload(planted)?;
                    let table = table_of(&one)?;
                    let launch = |stream: &CudaStream| {
                        cx.k.delta.enqueue_delta_recovery_layers(
                            stream,
                            (&lw, 0),
                            kept,
                            &table,
                            cx.gpu.unlabelled_sink(),
                        )
                    };
                    if graph {
                        cx.gpu.capture(launch)?.launch(s)?;
                    } else {
                        launch(s)?;
                    }
                    let fault = cx.gpu.take_fault()?;
                    let got = host(&one)?;
                    let same = got
                        .iter()
                        .zip(&want)
                        .all(|((a, sa), (b, sb))| bits_equal(a, b) && sa == sb);
                    let named = if planted {
                        want_fault
                            == Some(Fault::at(u32::try_from(LAYERS[1])?, FaultSite::DeltaStamp))
                    } else {
                        want_fault.is_none()
                    };
                    let pass = same && fault == want_fault && named;
                    println!(
                        "recovery layers stores={} kept={kept}/{m} graph={graph} planted={planted} bits={same} fault={fault:?} want={want_fault:?} {}",
                        LAYERS.len(),
                        verdict(pass)
                    );
                    out.push(pass);
                }
            }
        }
        if bench {
            // 32 copies of store 0's record (no carry), replayed again and
            // again: a replay reads lane c and the record and writes another
            // lane and its stamp, so every repeat does the same work.
            let (_, (state0, stamps0), record0, _) = &recorded[0];
            let mut stores = (0..32)
                .map(|_| {
                    Ok((
                        DeviceBuffer::from_host(s, state0)?,
                        DeviceBuffer::from_host(s, stamps0)?,
                        DeviceBuffer::from_host(s, record0)?,
                    ))
                })
                .collect::<Result<Vec<_>, GateError>>()?;
            let rows: Vec<RecoveryStore<'_>> = stores
                .iter()
                .enumerate()
                .map(|(layer, (state, stamp, record))| RecoveryStore {
                    layer,
                    state,
                    stamp,
                    carry: None,
                    record,
                })
                .collect();
            // SAFETY: the stores outlive every launch of the table, which
            // runs before they drop, and nothing else touches them meanwhile.
            let table = unsafe { RecoveryTable::new(s, K1_SHAPE, (ROW_LANES, m), &rows) }?;
            drop(rows);
            let timed = Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
            let start = cx.gpu.context().new_event_with_flags(timed)?;
            let end = cx.gpu.context().new_event_with_flags(timed)?;
            for round in 0..4 {
                for fused in if round % 2 == 0 {
                    [false, true]
                } else {
                    [true, false]
                } {
                    s.synchronize()?;
                    start.record(s)?;
                    if fused {
                        cx.k.delta.enqueue_delta_recovery_layers(
                            s,
                            (&lw, 0),
                            m,
                            &table,
                            cx.gpu.unlabelled_sink(),
                        )?;
                    } else {
                        for (state, stamp, record) in &mut stores {
                            cx.k.delta.enqueue_delta_recovery(
                                s,
                                DeltaLanesArgs {
                                    delta: DeltaArgs {
                                        qkv: &qkv,
                                        beta: &beta,
                                        decay: &decay,
                                        lane: &lw,
                                        lane_at: 0,
                                        lanes: ROW_LANES,
                                        shape: K1_SHAPE,
                                        m,
                                        fault: cx.gpu.unlabelled_sink(),
                                        o: &mut o,
                                        state,
                                    },
                                    each: false,
                                    pos: &commit_pos,
                                    stamp,
                                },
                                None,
                                record,
                            )?;
                        }
                    }
                    end.record(s)?;
                    end.synchronize()?;
                    println!(
                        "recovery layers bench stores=32 kept={m} round={round} fused={fused} ms={}",
                        start.elapsed_ms(&end)?
                    );
                }
            }
            if let Some(f) = cx.gpu.take_fault()? {
                println!("recovery layers bench fault={f:?} {}", verdict(false));
                out.push(false);
            }
        }
        Ok(out)
    }

    /// Clause 12: `gdn_delta_lanes` against the one-lane rule.
    fn lanes_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let len = K1_SHAPE.state_len();
        let rule = |st: &Step, state: &[f32], m: usize| {
            delta_host(&st.qkv, &st.beta, &st.decay, state, LANES, 0, K1_SHAPE, m)
        };
        let l = Layer::with(0x006c_616e, K1_SHAPE);
        let tk = Tokens::with(PASS_ROWS, 0x6c61_6e74, K1_SHAPE);
        let zero_ring = vec![0.0f32; K1_SHAPE.ring_len()];
        let st = Step::of(
            &conv_host(&l, &tk, &zero_ring, &positions(0, PASS_ROWS), PASS_ROWS),
            K1_SHAPE,
        );
        let lanes = Lcg(0x6c61_6e73).fill(ROW_LANES * len, -0.1, 0.1);
        let (c, p0) = (2usize, 40u32);
        let stamps = [7, 9, p0, 11];
        let lane_of = |v: &[f32], i: usize| v[i * len..(i + 1) * len].to_vec();
        let mut out = Vec::new();

        for m in [PASS_ROWS, 1] {
            let t = st.slice(0, m);
            let call = LaneCall {
                lane: c as u32,
                p0,
                each: false,
            };
            let (d, sp) = cx.delta_lanes(unl, &t, (&lanes, &stamps), (call, None), m)?;
            let h = rule(&t, &lane_of(&lanes, c), m);
            let lane_c = lane_of(&d.state, c);
            let others = (0..ROW_LANES)
                .filter(|&i| i != c)
                .all(|i| bits_equal(&lane_of(&d.state, i), &lane_of(&lanes, i)));
            let mut want = stamps;
            want[c] = p0 + m as u32;
            let pass =
                bits_equal(&d.o, &h.o) && bits_equal(&lane_c, &h.state) && others && sp == want;
            println!(
                "lanes final m={m} on lane {c} of {ROW_LANES}: o {} lane {c} {} other lanes untouched \
                 {others}, stamps {sp:?} (want {want:?}) {}",
                cmp(&d.o, &h.o),
                cmp(&lane_c, &h.state),
                verdict(pass)
            );
            out.push(pass);
        }

        for m in [ROW_LANES, ROW_LANES - 1] {
            let t = st.slice(0, m);
            let call = LaneCall {
                lane: c as u32,
                p0,
                each: true,
            };
            let (d, sp) = cx.delta_lanes(unl, &t, (&lanes, &stamps), (call, None), m)?;
            let (mut state, mut o) = (lane_of(&lanes, c), Vec::new());
            let (mut rows_same, mut want_state, mut want) = (true, lanes.clone(), stamps);
            for j in 0..m {
                let h = rule(&st.slice(j, 1), &state, 1);
                let at = (c + j) % ROW_LANES;
                rows_same &= bits_equal(&lane_of(&d.state, at), &h.state);
                want_state[at * len..(at + 1) * len].copy_from_slice(&h.state);
                want[at] = p0 + j as u32 + 1;
                o.extend_from_slice(&h.o);
                state = h.state;
            }
            let whole = bits_equal(&d.state, &want_state);
            let pass = bits_equal(&d.o, &o) && rows_same && whole && sp == want;
            println!(
                "lanes rows m={m} from lane {c} of {ROW_LANES}: o vs {m} one-token calls {}; row j's \
                 state in lane (c + j) mod {ROW_LANES} {rows_same}, the whole state (a lane no row \
                 wrote untouched) {whole}; stamps {sp:?} (want {want:?}) {}",
                cmp(&d.o, &o),
                verdict(pass)
            );
            out.push(pass);
        }

        // Lane 2's stamp one past the call's first position: the word names
        // the layer and `delta_stamp`; every value is the clean launch's.
        let m = 1;
        let t = st.slice(0, m);
        let call = LaneCall {
            lane: c as u32,
            p0,
            each: false,
        };
        let (clean, _) = cx.delta_lanes(unl, &t, (&lanes, &stamps), (call, None), m)?;
        let layer = 32usize;
        let sink = cx.gpu.layer_sink(layer)?;
        let before = cx.gpu.fault()?;
        let mut stale = stamps;
        stale[c] = p0 + 1;
        let (bad, _) = cx.delta_lanes(sink, &t, (&lanes, &stale), (call, None), m)?;
        let word = cx.gpu.take_fault()?;
        let _ = cx.delta_lanes(sink, &t, (&lanes, &stamps), (call, None), m)?;
        let after = cx.gpu.fault()?;
        out.push(
            Planted {
                what: "lanes stamp of lane 2 one past the call's position",
                want: Fault::at(u32::try_from(layer)?, FaultSite::DeltaStamp),
                before,
                word,
                after,
                hit: vec![vec![], vec![]],
                clean: vec![clean.o, clean.state],
                bad: vec![bad.o, bad.state],
            }
            .judge(),
        );

        // Row mode over more tokens than lanes is refused by name.
        let t = st.slice(0, ROW_LANES + 1);
        let call = LaneCall {
            lane: c as u32,
            p0,
            each: true,
        };
        let got = cx.delta_lanes(unl, &t, (&lanes, &stamps), (call, None), ROW_LANES + 1);
        let named = matches!(&got, Err(e) if e.to_string().contains("row mode"));
        println!(
            "lanes launcher refuses row mode m={} over {ROW_LANES} lanes: \"{}\" {}",
            ROW_LANES + 1,
            match &got {
                Ok(_) => "launched".to_owned(),
                Err(e) => e.to_string(),
            },
            verdict(named)
        );
        out.push(named);
        Ok(out)
    }

    /// The prompt clause's band on `‖ours − rule‖ / ‖rule‖` for `o` and the
    /// state, the rule the one-lane recurrence in f32 or its f64 scan. The
    /// products with the state are summed in integers, each sum rounded to
    /// nearest as it is scaled to one i32 and again as it becomes an f32. What
    /// is left is that, their operands' rounding to three 8-bit digits, the
    /// digit products of least weight, which those sums leave out, and the f32
    /// sum order of the chunk's own products, whose operands are three BF16
    /// parts holding all of an f32's bits.
    // PIN(2026-11-03): 2e-6, when all products took BF16 parts: 1.1e-6 was the
    // worst measured on the RTX 5090 (4,096, keys near one direction). All six
    // terms on the `D·S` seed read 3.2e-6 (RTX 5090) and 4.2e-6 (RTX 3090)
    // there, two BF16 parts 6.6e-6 and 2.2e-5 for `o` on GB10 and on the RTX
    // 5090, and products that leave out one of the terms of order 2⁻¹⁶ read
    // 3e-6 to 5e-6 in a host model of the chunked form [derived].
    // PIN(2027-01-02): kept for the digits, measured on the RTX 5090. Against
    // the one-lane rule `o` reads 4.4e-7 (16 rows), 6.8e-7 (1,000), 6.9e-7
    // (4,096) and 1.2e-6 (keys near one direction), the lane 2.1e-7 to 8.1e-7;
    // against the f64 scan `o` 6.8e-7 and 1.1e-6, the lane 2.7e-7 and 6.5e-7.
    // In an emulation of the kernel's body on a host, a projection without its
    // least digit product reads 1.2e-2 for `o` over 100 rows. Those card
    // readings are of state columns two bits coarser at most and of sums and
    // decay products that leaned; the emulation reads 2.4e-7 and 5.7e-7 for `o`
    // now where it read 3.9e-7 and 7.5e-7 for that form (1,024 rows).
    const PROMPT_BAND: f64 = 2e-6;

    /// What the recurrence in f64 gives for a call ([`f64_scan`]).
    struct Scan {
        o: Vec<f64>,
        state: Vec<f64>,
        /// The error [`DigitError`] derives for the walk's digits, of `o` and
        /// of the state, each relative to its norm.
        digits: (f64, f64),
    }

    /// The error the walk's digits leave in one value head [derived], followed
    /// beside the f64 recurrence and from its values alone: no launch is read.
    ///
    /// Each operand of a product with the state is an integer times a unit,
    /// the largest value of its vector over 8,323,072: a state column at the
    /// chunk's start (`δS`), a key or query row (`δx`), a column of the
    /// chunk's update (`δu`). What is lost, each part taken as uniform and
    /// independent of the others:
    /// - a projection `s·x` leaves out two digit products of weight 2⁸ for
    ///   each of 128 keys, a digit uniform over 256 values: variance
    ///   `(DROPPED·δS·δx)²`; and it rounds both operands, the state's to even
    ///   integers, `(2·δS)²·|x|²/12 + δx²·|s|²/12`. All of it enters `o` or
    ///   `u` times `Dₜ`.
    /// - `u` takes β times the key projection's error, and the state `u`'s
    ///   times the key: `|k|²` of it over the column. The update rounds its
    ///   own operands, `u²·128·δk²/12 + δu²·|k|²/12` a row.
    /// - `o` takes the error its chunk started with, spread evenly over the
    ///   column: `|q|²/128` of it.
    /// - In f32, a chunk leaves each state value the roundings of `D·S` and of
    ///   the sum and the one of `D` they share ([`DigitError::HELD`]), and `o`
    ///   and `u` those of their own products ([`DigitError::OWN`]).
    ///
    /// The sums' own units, 2²²·δS·δx and 2¹⁹·δu·δk, are rounded to nearest and
    /// stay under 1 % of the other parts; a sum that leaned by half a unit
    /// would add up over the chunks and is no part of this.
    ///
    /// The later projections, which shrink an error the state holds, are not
    /// followed, which errs upward; the parts' independence is taken, not
    /// shown. An emulation of the kernel's body on a host reads 0.81 to 0.94
    /// of this for `o` and 0.68 to 0.87 for the state over the four kinds of
    /// rows of [`uneven_clauses`], whose band is [`DigitError::ROOM`] times it.
    struct DigitError {
        /// `δS²` and `|s|²` of each column at the chunk's start.
        start: Vec<[f64; 2]>,
        /// The state's error energy at the chunk's start, a column.
        held: Vec<f64>,
        /// The same with the chunk's rows so far, decayed to the last of them,
        /// and the column's largest `|u|`, decayed alike.
        next: Vec<[f64; 2]>,
        /// `Dₜ` and `Σ|kₜ|²` over the chunk's rows so far.
        decay: f64,
        keys: f64,
        /// `o`'s error energy over every row.
        o: f64,
    }

    impl DigitError {
        /// `√(2·128)·2⁸·(256²/12)`.
        const DROPPED: f64 = 16.0 * 256.0 * 65536.0 / 12.0;
        /// `(ulp/x)²` of an f32 `x`, its mean over mantissas of even logarithm:
        /// `2⁻⁴⁶·3/(8·ln 2)`.
        const ULP: f64 = 0.541 / (1u64 << 46) as f64;
        /// The variance a chunk's f32 steps leave of a state value, relative to
        /// it: a rounding of `D·S` and one of the sum, an ulp²/12 each, and the
        /// one of `D`, which is just under 1, where an ulp is 2⁻²⁴.
        const HELD: f64 = Self::ULP / 6.0 + 1.0 / 12.0 / (1u64 << 48) as f64;
        /// The same of `o` and of `u`: the two sums of full size a product of
        /// BF16 parts ends in, which the tensor cores cut by up to an ulp, and
        /// two scales (a row's, a column's) whose product with the scale back
        /// is one to within an ulp, an ulp²/3 each.
        const OWN: f64 = Self::ULP * 4.0 / 3.0;
        /// What a band leaves over the derived error, an rms: a quarter,
        /// chosen, not derived.
        const ROOM: f64 = 1.25;
        /// The integer a vector's largest value takes.
        const TOP: f64 = 8_323_072.0;

        fn new() -> DigitError {
            DigitError {
                start: vec![[0.0; 2]; HEAD],
                held: vec![0.0; HEAD],
                next: vec![[0.0; 2]; HEAD],
                decay: 1.0,
                keys: 0.0,
                o: 0.0,
            }
        }

        /// A chunk opens on the columns of `s`.
        fn open(&mut self, s: &[f64]) {
            for (at, col) in self.start.iter_mut().zip(s.chunks(HEAD)) {
                let top = col.iter().fold(0.0f64, |m, x| m.max(x.abs()));
                *at = [(top / Self::TOP).powi(2), col.iter().map(|x| x * x).sum()];
            }
            for (next, &held) in self.next.iter_mut().zip(&self.held) {
                *next = [held, 0.0];
            }
            (self.decay, self.keys) = (1.0, 0.0);
        }

        /// A row of a call: its decay and β, its query and its key as `(δx²,
        /// |x|²)` ([`DigitError::row`]), and each column's `u` and `o`.
        fn take(
            &mut self,
            (dc, bt): (f64, f64),
            q: [f64; 2],
            k: [f64; 2],
            (u, o): (&[f64], &[f64]),
        ) {
            self.decay *= dc;
            self.keys += k[1];
            let d2 = self.decay * self.decay;
            let lost = |[ds, ss]: [f64; 2], [dx, xx]: [f64; 2]| {
                d2 * (Self::DROPPED.powi(2) * ds * dx + ds * xx / 3.0 + dx * ss / 12.0)
            };
            for (((&at, &held), next), (&u, &o)) in self
                .start
                .iter()
                .zip(&self.held)
                .zip(&mut self.next)
                .zip(u.iter().zip(o))
            {
                self.o += lost(at, q) + held * d2 * q[1] / HEAD as f64 + Self::OWN * o * o;
                next[0] = next[0] * dc * dc
                    + bt * bt * lost(at, k) * k[1]
                    + u * u * (HEAD as f64 * k[0] / 12.0 + Self::OWN * k[1]);
                next[1] = (next[1] * dc).max(u.abs());
            }
        }

        /// The chunk closes on the columns of `s`.
        fn close(&mut self, s: &[f64]) {
            for ((held, next), col) in self.held.iter_mut().zip(&self.next).zip(s.chunks(HEAD)) {
                let du = next[1] / Self::TOP;
                let f32s = col.iter().map(|x| x * x).sum::<f64>() * Self::HELD;
                *held = next[0] + du * du * self.keys / 12.0 + f32s;
            }
        }

        /// A key or query row's `(δx², |x|²)`.
        fn row(x: &[f32]) -> [f64; 2] {
            let top = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            [
                (f64::from(top) / Self::TOP).powi(2),
                x.iter().map(|&v| f64::from(v).powi(2)).sum(),
            ]
        }
    }

    /// The recurrence in f64 over every row of `st` from `state`, one thread
    /// a value head: `o`, the state after it and what the digits of a call of
    /// whole chunks are derived to lose on them.
    fn f64_scan(st: &Step, state: &[f32], shape: LinearShape) -> Scan {
        let (n_k, n_v, ch) = (shape.n_k, shape.n_v, shape.channels());
        let m = st.beta.len() / n_v;
        let heads: Vec<(Vec<f64>, Vec<f64>, DigitError)> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..n_v)
                .map(|h| {
                    sc.spawn(move || {
                        let kh = shape.map.k_head(h, n_k, n_v);
                        let mut s: Vec<f64> = state[h * HEAD * HEAD..(h + 1) * HEAD * HEAD]
                            .iter()
                            .map(|&x| f64::from(x))
                            .collect();
                        let mut o = Vec::with_capacity(m * HEAD);
                        let mut us = vec![0.0f64; HEAD];
                        let mut digits = DigitError::new();
                        for t in 0..m {
                            let row = &st.qkv[t * ch..(t + 1) * ch];
                            let head = |at: usize| &row[at * HEAD..(at + 1) * HEAD];
                            let (qr, k, v) = (head(kh), head(n_k + kh), head(2 * n_k + h));
                            let dc = f64::from(st.decay[t * n_v + h]);
                            let bt = f64::from(st.beta[t * n_v + h]);
                            if t % CHUNK_ROWS == 0 {
                                digits.open(&s);
                            }
                            for ((col, &v), us) in s.chunks_mut(HEAD).zip(v).zip(&mut us) {
                                let dot = |a: &[f64], b: &[f32]| -> f64 {
                                    a.iter().zip(b).map(|(x, &y)| x * f64::from(y)).sum()
                                };
                                for x in col.iter_mut() {
                                    *x *= dc;
                                }
                                let u = (f64::from(v) - dot(col, k)) * bt;
                                for (x, &y) in col.iter_mut().zip(k) {
                                    *x += f64::from(y) * u;
                                }
                                o.push(dot(col, qr));
                                *us = u;
                            }
                            digits.take(
                                (dc, bt),
                                DigitError::row(qr),
                                DigitError::row(k),
                                (&us, &o[t * HEAD..]),
                            );
                            if t % CHUNK_ROWS == CHUNK_ROWS - 1 {
                                digits.close(&s);
                            }
                        }
                        (o, s, digits)
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("an f64 head thread panicked"))
                .collect()
        });
        let o: Vec<f64> = (0..m)
            .flat_map(|t| {
                heads
                    .iter()
                    .flat_map(move |(o, _, _)| &o[t * HEAD..(t + 1) * HEAD])
            })
            .copied()
            .collect();
        let state: Vec<f64> = heads.iter().flat_map(|(_, s, _)| s).copied().collect();
        let relative =
            |lost: f64, of: &[f64]| (lost / of.iter().map(|x| x * x).sum::<f64>()).sqrt();
        let digits = (
            relative(heads.iter().map(|(_, _, d)| d.o).sum(), &o),
            relative(heads.iter().flat_map(|(_, _, d)| &d.held).sum(), &state),
        );
        Scan { o, state, digits }
    }

    /// `‖ours − want‖ / ‖want‖`.
    fn rel_f64(ours: &[f32], want: &[f64]) -> f64 {
        let (mut e, mut n) = (0.0f64, 0.0f64);
        for (&a, &b) in ours.iter().zip(want) {
            e += (f64::from(a) - b).powi(2);
            n += b * b;
        }
        (e / n).sqrt()
    }

    /// Clause 16's calls against the recurrence in f64: each of `calls`'s rows
    /// on lane 2, from `first` in every lane, `o` and the lane within
    /// [`PROMPT_BAND`] of [`f64_scan`]. Each call is whole chunks, so its lane
    /// stands at its end.
    fn scan_clauses(
        cx: &Ctx<'_>,
        calls: &[(&str, &Step)],
        first: &[f32],
    ) -> Result<Vec<bool>, GateError> {
        let (len, unl) = (first.len(), cx.gpu.unlabelled_sink());
        let lanes = first.repeat(ROW_LANES);
        let (c, p0) = (2usize, 40u32);
        let call = LaneCall {
            lane: c as u32,
            p0,
            each: false,
        };
        let mut out = Vec::new();
        for &(what, rows) in calls {
            let m = rows.beta.len() / K1_SHAPE.n_v;
            let scan = f64_scan(rows, first, K1_SHAPE);
            let work = Some(prompt_work_len(K1_SHAPE, m));
            let (d, _) = cx.delta_lanes(unl, rows, (&lanes, &[7, 9, p0, 11]), (call, work), m)?;
            let (ro, rs) = (
                rel_f64(&d.o, &scan.o),
                rel_f64(&d.state[c * len..(c + 1) * len], &scan.state),
            );
            let pass = ro <= PROMPT_BAND && rs <= PROMPT_BAND;
            println!(
                "prompt m={m}{what} from the f64 scan: o rel_l2 {ro:.3e}, state rel_l2 {rs:.3e} \
                 (band {PROMPT_BAND:.0e}) {}",
                verdict(pass)
            );
            out.push(pass);
        }
        Ok(out)
    }

    /// The kind of [`uneven_rows`] that remembers the whole call.
    const HELD_KEYS: &str = "uneven and long held";

    /// Rows of `st` with every key head's channels uneven, the kinds
    /// [`uneven_clauses`] runs: `q` and `k` replaced, β in [0.5, 1) and the
    /// decays in [0.99, 1), or for the kind that remembers the whole call β in
    /// [0, 0.3) and the decays in [0.9998, 1).
    fn uneven_rows(st: &Step, kind: &str, r: &mut Lcg) -> Result<Step, GateError> {
        let n_k = st.tiled().n_k;
        let mut out = st.slice(0, st.beta.len() / st.nv);
        // Box and Muller's normal pair, one of it.
        fn normal(r: &mut Lcg) -> f32 {
            let radius = (-2.0 * (1.0 - r.unit()).ln()).sqrt();
            radius * (std::f32::consts::TAU * r.unit()).cos()
        }
        // A size a channel that every row shares, the keys' spread wider than
        // the queries'.
        let held = kind == HELD_KEYS;
        let sizes: Vec<f32> = (0..if held { 2 * n_k * HEAD } else { 0 })
            .map(|at| (if at < n_k * HEAD { 0.9 } else { 1.3 } * normal(r)).exp())
            .collect();
        for row in out.qkv.chunks_mut(st.ch) {
            for (at, head) in row[..2 * n_k * HEAD].chunks_mut(HEAD).enumerate() {
                let query = at < n_k;
                for (i, x) in head.iter_mut().enumerate() {
                    *x = match kind {
                        HELD_KEYS => {
                            let g = 1.8 * normal(r) - 3.5;
                            sizes[at * HEAD + i] * g * sigmoid(g)
                        }
                        "sparse" => {
                            let g = 3.0 * normal(r) - 3.0;
                            g * sigmoid(g)
                        }
                        "lognormal" => normal(r) * (2.0 * normal(r)).exp(),
                        "one channel" if i > 0 => normal(r),
                        "one channel" if query => 0.0,
                        "one channel" => 100.0 * (1.0 + 0.1 * normal(r)),
                        _ => return Err(format!("no kind of rows named {kind:?}").into()),
                    };
                }
                let norm = head.iter().map(|x| x * x).sum::<f32>().sqrt();
                let to = if query { Q_SCALE } else { 1.0 };
                for x in head.iter_mut() {
                    *x *= to / norm;
                }
            }
        }
        let (beta, decay) = if held {
            ((0.0, 0.3), (0.9998, 1.0))
        } else {
            ((0.5, 1.0), (0.99, 1.0))
        };
        out.beta = r.fill(out.beta.len(), beta.0, beta.1);
        out.decay = r.fill(out.decay.len(), decay.0, decay.1);
        Ok(out)
    }

    /// Clause 16's uneven keys: rows of each kind on lane 2, from `first` in
    /// every lane, against the recurrence in f64. The kinds are a SiLU's
    /// outputs (`silu(3g − 3)`: a few channels of a row hold most of it), a
    /// lognormal spread of sizes (`g·e^{2g'}`), keys whose channel 0 is a
    /// hundred times the others and which the queries do not hold (a state
    /// column's largest value is then one `o` never reads), and over 256 chunks
    /// a SiLU's outputs times a size a channel keeps, which decays near one
    /// never let go ([`HELD_KEYS`]). A real model's own rows are
    /// `just lab-gpu-delta-scan`'s; its layer 38 reads more than these do.
    ///
    /// The digits' error follows a column's and a row's largest value, so
    /// these rows lose more than [`PROMPT_BAND`]'s even ones, each kind by its
    /// own amount. The band is [`DigitError::ROOM`] times [`Scan::digits`], the
    /// error [`DigitError`] derives from the scan's values, never a launch's.
    /// In an emulation of the kernel's body on a host, over these rows at four
    /// value heads, `o` reads 7.1e-7, 8.8e-7, 3.2e-6 and 1.1e-6 against bands
    /// of 9.4e-7, 1.2e-6, 4.7e-6 and 1.8e-6, and the state 4.5e-7, 5.6e-7,
    /// 2.8e-6 and 1.0e-6 against 6.7e-7, 8.9e-7, 4.1e-6 and 1.8e-6.
    ///
    /// The last kind is the one that sees an error of one sign, or one every
    /// cell shares: there sums cut toward `−∞` instead of rounded read 2.4e-6
    /// for `o`, and decays multiplied with a rounding each 2.8e-6 for the
    /// state, where the other kinds and even rows pass both. A state column
    /// of one bit less reads 1.2e-6 and 1.5e-6 for `o` on the first two.
    fn uneven_clauses(cx: &Ctx<'_>, st: &Step, first: &[f32]) -> Result<Vec<bool>, GateError> {
        let (len, unl) = (first.len(), cx.gpu.unlabelled_sink());
        let lanes = first.repeat(ROW_LANES);
        let (c, p0) = (2usize, 40u32);
        let call = LaneCall {
            lane: c as u32,
            p0,
            each: false,
        };
        let mut r = Lcg(0x756e_6576);
        let mut out = Vec::new();
        for (kind, m) in [
            ("sparse", 1024),
            ("lognormal", 1024),
            ("one channel", 1024),
            (HELD_KEYS, 4096),
        ] {
            let rows = uneven_rows(&st.slice(0, m), kind, &mut r)?;
            let scan = f64_scan(&rows, first, K1_SHAPE);
            let work = Some(prompt_work_len(K1_SHAPE, m));
            let (d, _) = cx.delta_lanes(unl, &rows, (&lanes, &[7, 9, p0, 11]), (call, work), m)?;
            let word = cx.gpu.take_fault()?;
            let (ro, rs) = (
                rel_f64(&d.o, &scan.o),
                rel_f64(&d.state[c * len..(c + 1) * len], &scan.state),
            );
            let (bo, bs) = (
                scan.digits.0 * DigitError::ROOM,
                scan.digits.1 * DigitError::ROOM,
            );
            let pass = ro <= bo && rs <= bs && word.is_none();
            println!(
                "prompt m={m}, {kind} keys from the f64 scan: o rel_l2 {ro:.3e} (band, {} times \
                 the digits' derived: {bo:.3e}), state rel_l2 {rs:.3e} (band {bs:.3e}), no fault \
                 {} {}",
                DigitError::ROOM,
                word.is_none(),
                verdict(pass)
            );
            out.push(pass);
        }
        Ok(out)
    }

    /// Clause 16's calls against the one-lane rule: `t` on lane `call` names,
    /// `o` within [`PROMPT_BAND`] of [`delta_host`]'s and the lane, which
    /// stands at the call's last whole chunk while the carry holds the rows
    /// past it, within it of the rule there; the other lanes, the stamps, the
    /// fault word and a second launch's bits.
    fn rule_clause(
        cx: &Ctx<'_>,
        (what, t): (&str, &Step),
        (lanes, stamps): (&[f32], [u32; ROW_LANES]),
        call: LaneCall,
    ) -> Result<bool, GateError> {
        let (shape, unl) = (t.tiled(), cx.gpu.unlabelled_sink());
        let (len, c) = (shape.state_len(), call.lane as usize);
        let lane_of = |v: &[f32], i: usize| v[i * len..(i + 1) * len].to_vec();
        let m = t.beta.len() / t.nv;
        let form = (call, Some(prompt_work_len(shape, m)));
        let (d, sp) = cx.delta_lanes(unl, t, (lanes, &stamps), form, m)?;
        let (again, _) = cx.delta_lanes(unl, t, (lanes, &stamps), form, m)?;
        let word = cx.gpu.fault()?;
        let rule = |m: usize| {
            delta_host(
                &t.qkv,
                &t.beta,
                &t.decay,
                &lane_of(lanes, c),
                LANES,
                0,
                shape,
                m,
            )
        };
        let (h, whole) = (rule(m), rule(m / CHUNK_ROWS * CHUNK_ROWS));
        let lane_c = lane_of(&d.state, c);
        let (ro, rs) = (rel_l2(&d.o, &h.o), rel_l2(&lane_c, &whole.state));
        let others = (0..ROW_LANES)
            .filter(|&i| i != c)
            .all(|i| bits_equal(&lane_of(&d.state, i), &lane_of(lanes, i)));
        let mut want = stamps;
        want[c] = call.p0 + u32::try_from(m)?;
        let same = bits_equal(&d.o, &again.o) && bits_equal(&d.state, &again.state);
        let pass = ro <= PROMPT_BAND
            && rs <= PROMPT_BAND
            && others
            && sp == want
            && word.is_none()
            && same;
        println!(
            "prompt m={m}{what} on lane {c} of {ROW_LANES}: o rel_l2 {ro:.3e}, lane {c} at its \
             last whole chunk rel_l2 {rs:.3e} (band {PROMPT_BAND:.0e}), other lanes untouched \
             {others}, stamps {sp:?} (want {want:?}), no fault {}, a second launch the same \
             bits {same} {}",
            word.is_none(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause 16's state alone past f32: two chunks whose last update takes
    /// one column of value head 5 to 3.75e38 in key channel 0, which no query
    /// of that chunk holds. Every key head's row 16 is `e₀` and row 17
    /// `0.5·e₀`, β 1 on both and 0 on the rows after, the decays 1, and the
    /// column's value 3e38 on both: `u` is 3e38 then 1.5e38, `o` the clean
    /// launch's. Only the state's own fold into the fault word sees it.
    fn state_overflow_clause(
        cx: &Ctx<'_>,
        st: &Step,
        (lanes, stamps): (&[f32], [u32; ROW_LANES]),
        call: LaneCall,
    ) -> Result<bool, GateError> {
        const M: usize = 2 * CHUNK_ROWS;
        const LAYER: usize = 43;
        let (h, col) = (5usize, 70usize);
        let (nk, nv, ch) = (K1_SHAPE.n_k, K1_SHAPE.n_v, K1_SHAPE.channels());
        let (len, c) = (K1_SHAPE.state_len(), call.lane as usize);
        let mut t = st.slice(0, M);
        for (at, row) in t.qkv.chunks_mut(ch).enumerate().skip(CHUNK_ROWS) {
            for kh in 0..nk {
                row[kh * HEAD] = 0.0;
                if let Some(&x) = [1.0f32, 0.5].get(at - CHUNK_ROWS) {
                    let key = &mut row[(nk + kh) * HEAD..(nk + kh + 1) * HEAD];
                    key.fill(0.0);
                    key[0] = x;
                }
            }
        }
        t.decay[CHUNK_ROWS * nv..].fill(1.0);
        t.beta[CHUNK_ROWS * nv..(CHUNK_ROWS + 2) * nv].fill(1.0);
        t.beta[(CHUNK_ROWS + 2) * nv..].fill(0.0);
        let mut over = t.slice(0, M);
        for at in [CHUNK_ROWS, CHUNK_ROWS + 1] {
            over.qkv[at * ch + (2 * nk + h) * HEAD + col] = 3e38;
        }
        let form = (call, Some(prompt_work_len(K1_SHAPE, M)));
        let sink = cx.gpu.layer_sink(LAYER)?;
        let (clean, _) = cx.delta_lanes(sink, &t, (lanes, &stamps), form, M)?;
        let before = cx.gpu.fault()?;
        let (bad, _) = cx.delta_lanes(sink, &over, (lanes, &stamps), form, M)?;
        let word = cx.gpu.take_fault()?;
        cx.delta_lanes(sink, &t, (lanes, &stamps), form, M)?;
        let after = cx.gpu.fault()?;
        Ok(Planted {
            what: "prompt update taking the state alone past f32 in the call's last chunk",
            want: Fault::at(u32::try_from(LAYER)?, FaultSite::LinearDelta),
            before,
            word,
            after,
            hit: vec![vec![], vec![c * len + (h * HEAD + col) * HEAD]],
            clean: vec![clean.o, clean.state],
            bad: vec![bad.o, bad.state],
        }
        .judge())
    }

    /// `--case model_scan`: the staged scan against the recurrence in f64 on
    /// a real model's own rows, from a zero state, the first, the middle and
    /// the last delta layer of `BLOOMERY_REF_MODEL` over 4,096 tokens of
    /// prose. Beside it the one-lane rule's error on the same rows, what the
    /// digits are derived to lose ([`DigitError`]), and each key head's
    /// spread: its largest channel maximum over its median one.
    ///
    /// Red on a fault, and on an error over [`PROMPT_BAND`]. What the digits
    /// are derived to cost beside it says whether a red is theirs: rows past
    /// the band by the derivation too need a finer form, rows past it alone
    /// have a cause the derivation does not hold.
    fn model_scan() -> Result<(), GateError> {
        const M: usize = 4096;
        let (layers, of) = delta_rows(M)?;
        let gpu = Gpu::new()?;
        let k = LinearKernels::load(gpu.context())?;
        let cx = Ctx { gpu: &gpu, k: &k };
        println!(
            "gate_linear --case model_scan: device {}, {} of {of} delta layers, {M} rows each",
            gpu.device_name()?,
            layers.len()
        );
        let unl = gpu.unlabelled_sink();
        let (len, nk, ch) = (SHAPE.state_len(), SHAPE.n_k, SHAPE.channels());
        let call = LaneCall {
            lane: 0,
            p0: 0,
            each: false,
        };
        let lanes = vec![0.0f32; ROW_LANES * len];
        let mut pass = true;
        for DeltaRows {
            layer,
            qkv,
            beta,
            decay,
        } in layers
        {
            let want = [M * ch, M * SHAPE.n_v, M * SHAPE.n_v];
            if [qkv.len(), beta.len(), decay.len()] != want {
                return Err(format!(
                    "layer {layer}: {} channels, {} β and {} decays, want {want:?}",
                    qkv.len(),
                    beta.len(),
                    decay.len()
                )
                .into());
            }
            let st = Step {
                qkv,
                beta,
                decay,
                ch,
                nv: SHAPE.n_v,
                dn: SHAPE.n_v,
            };
            let mut spread: Vec<f32> = (0..nk)
                .map(|kh| {
                    let mut top = [0.0f32; HEAD];
                    for row in st.qkv.chunks(ch) {
                        for (t, x) in top.iter_mut().zip(&row[(nk + kh) * HEAD..]) {
                            *t = t.max(x.abs());
                        }
                    }
                    top.sort_by(f32::total_cmp);
                    top[HEAD - 1] / top[HEAD / 2]
                })
                .collect();
            spread.sort_by(f32::total_cmp);
            let scan = f64_scan(&st, &lanes[..len], SHAPE);
            let run = |work: Option<usize>| -> Result<(f64, f64), GateError> {
                let (d, _) =
                    cx.delta_lanes(unl, &st, (&lanes, &[0; ROW_LANES]), (call, work), M)?;
                Ok((
                    rel_f64(&d.o, &scan.o),
                    rel_f64(&d.state[..len], &scan.state),
                ))
            };
            let staged = run(Some(prompt_work_len(SHAPE, M)))?;
            let word = gpu.take_fault()?;
            let rule = run(None)?;
            let other = gpu.take_fault()?;
            let held = staged.0 <= PROMPT_BAND
                && staged.1 <= PROMPT_BAND
                && word.is_none()
                && other.is_none();
            println!(
                "model scan layer {layer}: staged o rel_l2 {:.3e} state {:.3e}; one-lane rule o \
                 {:.3e} state {:.3e}; the digits' derived o {:.3e} state {:.3e}; key channels' \
                 largest over median maximum: worst head {:.1}, median head {:.1}; within \
                 {PROMPT_BAND:.0e}: o {} state {}; no fault {} {}",
                staged.0,
                staged.1,
                rule.0,
                rule.1,
                scan.digits.0,
                scan.digits.1,
                spread[nk - 1],
                spread[nk / 2],
                staged.0 <= PROMPT_BAND,
                staged.1 <= PROMPT_BAND,
                word.is_none() && other.is_none(),
                verdict(held)
            );
            pass &= held;
        }
        println!("gate_linear --case model_scan: {}", verdict(pass));
        if pass { Ok(()) } else { Err(checks_failed()) }
    }

    /// `--bench-prompt`: the prompt form's time a call, its three launches, over
    /// 4,096, 2,048 and 60 rows at K1's shape: eight calls in a row on one lane
    /// between two card events, nine rounds of it with the first dropped. Under
    /// the lease (`just bench-gpu-delta-prompt`); it judges nothing but a fault.
    fn prompt_bench(cx: &Ctx<'_>) -> Result<(), GateError> {
        const MOST: usize = 4096;
        const CALLS: usize = 8;
        const ROUNDS: usize = 8;
        let s = cx.stream();
        let unl = cx.gpu.unlabelled_sink();
        println!(
            "prompt bench: device {}, n_k={} n_v={}",
            cx.gpu.device_name()?,
            K1_SHAPE.n_k,
            K1_SHAPE.n_v
        );
        let l = Layer::with(0x7072_6f6d, K1_SHAPE);
        let tk = Tokens::with(MOST, 0x7072_6f74, K1_SHAPE);
        let zero_ring = vec![0.0f32; K1_SHAPE.ring_len()];
        let st = Step::of(
            &conv_host(&l, &tk, &zero_ring, &positions(0, MOST), MOST),
            K1_SHAPE,
        );
        let first = Lcg(0x7072_6f6c).fill(K1_SHAPE.state_len(), -0.1, 0.1);
        let timed = Some(cuda_core::sys::CUevent_flags_enum_CU_EVENT_DEFAULT);
        let start = cx.gpu.context().new_event_with_flags(timed)?;
        let end = cx.gpu.context().new_event_with_flags(timed)?;
        for m in [MOST, 2048, 60] {
            let rows = st.slice(0, m);
            let qkv = DeviceBuffer::from_host(s, &rows.qkv)?;
            let beta = DeviceBuffer::from_host(s, &rows.beta)?;
            let decay = DeviceBuffer::from_host(s, &rows.decay)?;
            let lane = DeviceBuffer::from_host(s, &[0u32])?;
            let pos = (0..CALLS)
                .map(|i| DeviceBuffer::from_host(s, &[u32::try_from(i * m)?]).map_err(Into::into))
                .collect::<Result<Vec<_>, GateError>>()?;
            let mut o = DeviceBuffer::zeroed(s, m * K1_SHAPE.n_v * HEAD)?;
            let mut work = DeviceBuffer::zeroed(s, prompt_work_len(K1_SHAPE, m))?;
            let mut us = Vec::new();
            for round in 0..=ROUNDS {
                let mut state = DeviceBuffer::from_host(s, &first)?;
                let mut stamp = DeviceBuffer::from_host(s, &[0u32])?;
                let mut carry = DeviceBuffer::zeroed(s, K1_SHAPE.carry_len())?;
                s.synchronize()?;
                start.record(s)?;
                for pos in &pos {
                    let args = DeltaLanesArgs {
                        delta: DeltaArgs {
                            qkv: &qkv,
                            beta: &beta,
                            decay: &decay,
                            lane: &lane,
                            lane_at: 0,
                            lanes: 1,
                            shape: K1_SHAPE,
                            m,
                            fault: unl,
                            o: &mut o,
                            state: &mut state,
                        },
                        each: false,
                        pos,
                        stamp: &mut stamp,
                    };
                    cx.k.delta
                        .enqueue_delta_prompt(s, args, &mut carry, &mut work, false)?;
                }
                end.record(s)?;
                end.synchronize()?;
                if round > 0 {
                    us.push(1e3 * f64::from(start.elapsed_ms(&end)?) / CALLS as f64);
                }
            }
            if let Some(word) = cx.gpu.take_fault()? {
                return Err(format!("prompt bench m={m}: fault {word:?}").into());
            }
            us.sort_by(f64::total_cmp);
            println!(
                "prompt bench m={m}: us a call mean {:.1} (least {:.1}, most {:.1}, {ROUNDS} \
                 rounds of {CALLS})",
                us.iter().sum::<f64>() / us.len() as f64,
                us[0],
                us[us.len() - 1]
            );
        }
        Ok(())
    }

    /// Clause 16: `enqueue_delta_prompt` against the one-lane rule and an f64
    /// scan.
    fn prompt_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        const MOST: usize = 4096;
        let unl = cx.gpu.unlabelled_sink();
        let (len, ch, nv) = (K1_SHAPE.state_len(), K1_SHAPE.channels(), K1_SHAPE.n_v);
        let l = Layer::with(0x7072_6f6d, K1_SHAPE);
        let tk = Tokens::with(MOST, 0x7072_6f74, K1_SHAPE);
        let zero_ring = vec![0.0f32; K1_SHAPE.ring_len()];
        let st = Step::of(
            &conv_host(&l, &tk, &zero_ring, &positions(0, MOST), MOST),
            K1_SHAPE,
        );
        let lanes = Lcg(0x7072_6f6c).fill(ROW_LANES * len, -0.1, 0.1);
        let (c, p0) = (2usize, 40u32);
        let stamps = [7, 9, p0, 11];
        let lane_of = |v: &[f32], i: usize| v[i * len..(i + 1) * len].to_vec();
        let call = LaneCall {
            lane: c as u32,
            p0,
            each: false,
        };
        // The least work a call of `m` tokens takes.
        let prompt = |m: usize| (call, Some(prompt_work_len(K1_SHAPE, m)));
        // Each key head's keys near one direction, β and the decays near 1:
        // the chunk's inverse cancels hard.
        let mut near = st.slice(0, MOST);
        let mut r = Lcg(0x7072_6f6b);
        let dir = r.fill(K1_SHAPE.n_k * HEAD, -1.0, 1.0);
        for row in near.qkv.chunks_mut(ch) {
            for (kh, key) in row[K1_SHAPE.n_k * HEAD..2 * K1_SHAPE.n_k * HEAD]
                .chunks_mut(HEAD)
                .enumerate()
            {
                for (x, &d) in key.iter_mut().zip(&dir[kh * HEAD..(kh + 1) * HEAD]) {
                    *x = 0.85 * d + 0.15 * r.uniform(-1.0, 1.0);
                }
                let n = key.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in key.iter_mut() {
                    *x /= n;
                }
            }
        }
        near.beta = r.fill(MOST * nv, 0.9, 1.0);
        near.decay = r.fill(MOST * nv, 0.995, 1.0);
        // From lane 0's values: the start the scan's readings were taken from.
        let mut out = scan_clauses(
            cx,
            &[("", &st), (", keys near one direction", &near)],
            &lane_of(&lanes, 0),
        )?;
        out.extend(uneven_clauses(cx, &st, &lane_of(&lanes, 0))?);

        for (what, t) in [
            ("", st.slice(0, CHUNK_ROWS)),
            ("", st.slice(0, 1000)),
            ("", st.slice(0, MOST)),
            (", keys near one direction", near),
        ] {
            out.push(rule_clause(cx, (what, &t), (&lanes, stamps), call)?);
        }
        // Qwen3.6's 32 value heads: another grid, another head-to-key map and
        // another row width for the same walk.
        let narrow = Step::of(
            &conv_host(
                &Layer::with(0x7072_6f70, SHAPE),
                &Tokens::with(1000, 0x7072_6f71, SHAPE),
                &vec![0.0f32; SHAPE.ring_len()],
                &positions(0, 1000),
                1000,
            ),
            SHAPE,
        );
        out.push(rule_clause(
            cx,
            (", 32 value heads", &narrow),
            (
                &Lcg(0x7072_6f72).fill(ROW_LANES * SHAPE.state_len(), -0.1, 0.1),
                stamps,
            ),
            call,
        )?);

        // A fixed point of the delta rule must retain the state between BF16 values.
        let mut fixed = st.slice(0, CHUNK_ROWS);
        fixed.qkv.fill(0.0);
        fixed.beta.fill(1.0);
        fixed.decay.fill(1.0);
        let value = 1.003_906_3f32;
        let mut fixed_lanes = vec![0.0; ROW_LANES * len];
        for row in fixed.qkv.chunks_mut(ch) {
            for kh in 0..K1_SHAPE.n_k {
                row[kh * HEAD] = 1.0;
                row[(K1_SHAPE.n_k + kh) * HEAD] = 1.0;
            }
            row[2 * K1_SHAPE.n_k * HEAD..].fill(value);
        }
        for column in fixed_lanes[c * len..(c + 1) * len].chunks_mut(HEAD) {
            column[0] = value;
        }
        let want = lane_of(&fixed_lanes, c);
        for from in [value, 0.0] {
            if from == 0.0 {
                fixed_lanes.fill(0.0);
            }
            let (d, _) = cx.delta_lanes(
                unl,
                &fixed,
                (&fixed_lanes, &stamps),
                prompt(CHUNK_ROWS),
                CHUNK_ROWS,
            )?;
            let error = rel_l2(&lane_of(&d.state, c), &want);
            let pass = error < 1e-5;
            println!(
                "prompt fixed point between BF16 values from {from}: state rel_l2 {error:.3e} {}",
                verdict(pass)
            );
            out.push(pass);
        }

        // Updates that cancel against the decayed state: column 0 of each
        // value head from S = (-1e38, 0) over four keys alternating
        // (.5, .5) and (.5, -.5), the fourth row's query (1, 0). The rule's
        // state and `o` peak near 3e38, while the chunk's corrections reach
        // 4e38 unless they start from D·S and Dₜ·Sᵀqₜ.
        let mut edge = st.slice(0, CHUNK_ROWS);
        edge.qkv.fill(0.0);
        edge.beta.fill(0.0);
        edge.decay.fill(1.0);
        let mut edge_lanes = vec![0.0; ROW_LANES * len];
        for (t, row) in edge.qkv.chunks_mut(ch).take(4).enumerate() {
            for kh in 0..K1_SHAPE.n_k {
                let key = (K1_SHAPE.n_k + kh) * HEAD;
                row[key] = 0.5;
                row[key + 1] = if t % 2 == 0 { 0.5 } else { -0.5 };
                if t == 3 {
                    row[kh * HEAD] = 1.0;
                }
            }
            for column in row[2 * K1_SHAPE.n_k * HEAD..].chunks_mut(HEAD) {
                column[0] = if t < 2 { 1.5e38 } else { 2.5e38 };
            }
        }
        edge.beta[..4 * nv].fill(1.0);
        for head in edge_lanes[c * len..(c + 1) * len].chunks_mut(HEAD * HEAD) {
            head[0] = -1e38;
        }
        let (d, _) = cx.delta_lanes(
            unl,
            &edge,
            (&edge_lanes, &stamps),
            prompt(CHUNK_ROWS),
            CHUNK_ROWS,
        )?;
        let word = cx.gpu.take_fault()?;
        let finite =
            d.o.iter()
                .chain(&lane_of(&d.state, c))
                .all(|x| x.is_finite());
        let pass = finite && word.is_none();
        println!(
            "prompt updates cancelling a state near f32's limit: o and state finite {finite}, no \
             fault {} {}",
            word.is_none(),
            verdict(pass)
        );
        out.push(pass);

        out.extend(cut_clauses(cx, &st, (&lanes, stamps), call)?);
        out.push(state_overflow_clause(cx, &st, (&lanes, stamps), call)?);

        // Lane 2's stamp one past the call's position, then a NaN value of
        // head 5, column 70, token 37 (chunk 2, rows 32 on): what the word
        // names and what the value reaches; the same value in a call of 40,
        // which leaves chunk 2 out of the state, so only `o` shows it.
        let m = 80;
        let t = st.slice(0, m);
        let (h_nan, c_nan, t_nan) = (5usize, 70usize, 37usize);
        let mut bad_v = t.slice(0, m);
        bad_v.qkv[t_nan * ch + 2 * K1_SHAPE.n_k * HEAD + h_nan * HEAD + c_nan] = f32::NAN;
        let mut stale = stamps;
        stale[c] = p0 + 1;
        let o_hit = |m: usize| -> Vec<usize> {
            (t_nan / 16 * 16..m)
                .map(|r| (r * nv + h_nan) * HEAD + c_nan)
                .collect()
        };
        let s_hit: Vec<usize> = (0..HEAD)
            .map(|i| c * len + (h_nan * HEAD + c_nan) * HEAD + i)
            .collect();
        for (layer, what, plant, m) in [
            (
                38usize,
                "prompt stamp of lane 2 one past the call's position",
                FaultSite::DeltaStamp,
                m,
            ),
            (39, "prompt NaN value", FaultSite::LinearDelta, m),
            (
                39,
                "prompt NaN value in a chunk the call leaves incomplete",
                FaultSite::LinearDelta,
                40,
            ),
        ] {
            let (t, bad_v) = (t.slice(0, m), bad_v.slice(0, m));
            let (clean, _) = cx.delta_lanes(unl, &t, (&lanes, &stamps), prompt(m), m)?;
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            let (input, stamp, hit) = if plant == FaultSite::DeltaStamp {
                (&t, &stale, vec![vec![], vec![]])
            } else {
                let whole = m >= (t_nan / 16 + 1) * 16;
                let s_hit = if whole { s_hit.clone() } else { vec![] };
                (&bad_v, &stamps, vec![o_hit(m), s_hit])
            };
            let (bad, _) = cx.delta_lanes(sink, input, (&lanes, stamp), prompt(m), m)?;
            let word = cx.gpu.take_fault()?;
            cx.delta_lanes(sink, &t, (&lanes, &stamps), prompt(m), m)?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, plant),
                    before,
                    word,
                    after,
                    hit,
                    clean: vec![clean.o.clone(), clean.state.clone()],
                    bad: vec![bad.o, bad.state],
                }
                .judge(),
            );
        }

        let mut invalid = vec![0.0f32; K1_SHAPE.carry_len()];
        invalid[0] = f32::from_bits((CARRY_ROWS + 1) as u32);
        invalid[1] = f32::from_bits(p0);
        for (layer, what, work, recovery) in [
            (40usize, "prompt carry count 17", prompt(1).1, Form::Plain),
            (41, "lane carry count 17", None, Form::Plain),
            (42, "recovery carry count 17", None, Form::Recovery),
        ] {
            let call = LaneCall {
                each: recovery == Form::Recovery,
                ..call
            };
            let sink = cx.gpu.layer_sink(layer)?;
            let before = cx.gpu.fault()?;
            cx.delta_carried(
                sink,
                &st.slice(0, 1),
                (&lanes, &stamps, Some(&invalid)),
                (call, work, recovery),
                1,
            )?;
            let word = cx.gpu.take_fault()?;
            cx.delta_carried(
                sink,
                &st.slice(0, 1),
                (&lanes, &stamps, None),
                (call, work, recovery),
                1,
            )?;
            let after = cx.gpu.fault()?;
            out.push(
                Planted {
                    what,
                    want: Fault::at(u32::try_from(layer)?, FaultSite::LinearDelta),
                    before,
                    word,
                    after,
                    hit: vec![],
                    clean: vec![],
                    bad: vec![],
                }
                .judge(),
            );
        }

        // A record buffer shorter than the chunked form writes, a carry one
        // short and q·k·v rows short of the call (the shared lane checks) are
        // refused by name.
        let m = CHUNK_ROWS;
        let short = vec![0.0f32; K1_SHAPE.carry_len() - 1];
        let work = prompt_work_len(K1_SHAPE, m);
        for (what, rows, (work, carry), want) in [
            ("a one-word record buffer", m, (1, None), "work.len() 1 <"),
            (
                "a carry one short",
                m,
                (work, Some(&short[..])),
                "enqueue_delta_prompt: carry.len() ",
            ),
            (
                "q·k·v rows one short",
                m - 1,
                (work, None),
                "enqueue_delta_prompt: qkv.len() ",
            ),
        ] {
            let got = cx.delta_carried(
                unl,
                &st.slice(0, rows),
                (&lanes, &stamps, carry),
                (call, Some(work), Form::Plain),
                m,
            );
            let named = matches!(&got, Err(e) if e.to_string().contains(want));
            println!(
                "prompt launcher refuses {what} at m={m}: \"{}\" {}",
                match &got {
                    Ok(_) => "launched".to_owned(),
                    Err(e) => e.to_string(),
                },
                verdict(named)
            );
            out.push(named);
        }
        out.push(misaligned_refused(cx, &st, (&lanes, &stamps), call)?);
        Ok(out)
    }

    /// Clause 16's alignment refusals: `enqueue_delta`, `enqueue_delta_lanes`,
    /// `enqueue_delta_recovery` and `enqueue_delta_prompt` refuse by name a
    /// q·k·v, state or carry window (and the recovery launcher a record
    /// window) 4, 8 or 12 bytes past a 16-byte boundary, each other buffer
    /// aligned, before launch: the kernels read the three
    /// as 128-bit vectors. The prompt launcher refuses a `work` window 4 or 12
    /// past one too: the walk reads the chunks' records two words at a time.
    /// The state and `o` are left as they were.
    fn misaligned_refused(
        cx: &Ctx<'_>,
        st: &Step,
        (state, stamp): (&[f32], &[u32]),
        call: LaneCall,
    ) -> Result<bool, GateError> {
        const M: usize = 4;
        let s = cx.stream();
        let unl = cx.gpu.unlabelled_sink();
        let st = st.slice(0, M);
        // Three floats past each buffer's own length, room for any window start below 16 bytes.
        let padded = |v: &[f32]| {
            let mut p = v.to_vec();
            p.extend([0.0; 3]);
            DeviceBuffer::from_host(s, &p)
        };
        let carry_len = K1_SHAPE.carry_len();
        let o_host = vec![0.0f32; M * K1_SHAPE.n_v * HEAD];
        let qkv = padded(&st.qkv)?;
        let mut sd = padded(state)?;
        let mut cd = padded(&vec![0.0f32; carry_len])?;
        let record_len = recovery_record_len(K1_SHAPE, M);
        let mut rd = padded(&vec![0.0f32; record_len])?;
        let beta = DeviceBuffer::from_host(s, &st.beta)?;
        let decay = DeviceBuffer::from_host(s, &st.decay)?;
        let lw = DeviceBuffer::from_host(s, &[0xdead_beef, call.lane])?;
        let pd = DeviceBuffer::from_host(s, &[call.p0])?;
        let mut o = DeviceBuffer::from_host(s, &o_host)?;
        let mut sp = DeviceBuffer::from_host(s, stamp)?;
        let work_len = prompt_work_len(K1_SHAPE, M);
        let mut wd = DeviceBuffer::from_host(s, &vec![0u32; work_len + 3])?;
        let mut pass = true;
        for off in [4usize, 8, 12] {
            for name in ["qkv", "state", "carry", "record", "work"] {
                let align = if name == "work" { 8 } else { 16 };
                if off % align == 0 {
                    continue;
                }
                let at = |n: &str| if n == name { off } else { 0 };
                for launcher in ["delta", "lanes", "recovery", "prompt"] {
                    if (launcher == "delta" && name == "carry")
                        || (launcher != "recovery" && name == "record")
                        || (launcher != "prompt" && name == "work")
                    {
                        continue;
                    }
                    let q = Window::<f32>::of(&qkv, at("qkv"), st.qkv.len())?;
                    let mut sw = WindowMut::<f32>::of_mut(&mut sd, at("state"), state.len())?;
                    let mut c = WindowMut::<f32>::of_mut(&mut cd, at("carry"), carry_len)?;
                    let mut r = WindowMut::<f32>::of_mut(&mut rd, at("record"), record_len)?;
                    let mut w = WindowMut::<u32>::of_mut(&mut wd, at("work"), work_len)?;
                    let delta = DeltaArgs {
                        qkv: &q,
                        beta: &beta,
                        decay: &decay,
                        lane: &lw,
                        lane_at: 1,
                        lanes: if launcher == "delta" { 1 } else { ROW_LANES },
                        shape: K1_SHAPE,
                        m: M,
                        fault: unl,
                        o: &mut o,
                        state: &mut sw,
                    };
                    let got = if launcher == "delta" {
                        cx.k.delta.enqueue_delta(s, delta)
                    } else {
                        let args = DeltaLanesArgs {
                            delta,
                            each: false,
                            pos: &pd,
                            stamp: &mut sp,
                        };
                        match launcher {
                            "lanes" => cx.k.delta.enqueue_delta_lanes(s, args, Some(&*c)),
                            "recovery" => {
                                cx.k.delta
                                    .enqueue_delta_recovery(s, args, Some(&*c), &mut r)
                            }
                            _ => {
                                cx.k.delta
                                    .enqueue_delta_prompt(s, args, &mut c, &mut w, false)
                            }
                        }
                    };
                    let named = matches!(&got, Err(e) if e.to_string().contains(&format!("{name} at "))
                        && e.to_string().contains(&format!("is not {align}-byte aligned")));
                    println!(
                        "{launcher} launcher refuses {name} {off} bytes past 16: \"{}\" {}",
                        match &got {
                            Ok(()) => "launched".to_owned(),
                            Err(e) => e.to_string(),
                        },
                        verdict(named)
                    );
                    pass &= named;
                }
            }
        }
        s.synchronize()?;
        let mut held = state.to_vec();
        held.extend([0.0; 3]);
        let untouched = sd.to_host_vec(s)? == held && o.to_host_vec(s)? == o_host;
        println!(
            "the refused launches leave the state and o as they were {}",
            verdict(untouched)
        );
        Ok(pass && untouched)
    }

    /// Clause 16's cuts: a prompt run as calls cut at chosen rows (the
    /// prompt form each, a call on the lanes, stamps and carry the call
    /// before it left) against the same prompt as one call, bit for bit: `o`,
    /// every lane, the stamps and the carry. Then a step after a cut prompt
    /// that ends inside a chunk, on its carry, against the one-lane rule over
    /// the carried rows and the step's token from the lane the prompt left.
    fn cut_clauses(
        cx: &Ctx<'_>,
        st: &Step,
        (lanes, stamps): (&[f32], [u32; ROW_LANES]),
        call: LaneCall,
    ) -> Result<Vec<bool>, GateError> {
        type Left = (Vec<f32>, Vec<f32>, Vec<u32>, Vec<f32>);
        const M: usize = 100;
        let unl = cx.gpu.unlabelled_sink();
        let (len, ch, nv, nk) = (
            K1_SHAPE.state_len(),
            K1_SHAPE.channels(),
            K1_SHAPE.n_v,
            K1_SHAPE.n_k,
        );
        let c = call.lane as usize;
        let lane_of = |v: &[f32], i: usize| v[i * len..(i + 1) * len].to_vec();
        // `t` from `lanes` and a zero carry in calls cut at `cuts`: every
        // call's `o`, then the lanes, stamps and carry the last one leaves.
        let run = |t: &Step, lanes: &[f32], cuts: &[usize]| -> Result<Left, GateError> {
            let m = t.beta.len() / nv;
            let mut left: Left = (
                Vec::new(),
                lanes.to_vec(),
                stamps.to_vec(),
                vec![0.0; K1_SHAPE.carry_len()],
            );
            let mut at = 0;
            for end in cuts.iter().copied().chain([m]) {
                let n = end - at;
                let call = LaneCall {
                    p0: call.p0 + u32::try_from(at)?,
                    ..call
                };
                let (d, sp, carry) = cx.delta_carried(
                    unl,
                    &t.slice(at, n),
                    (&left.1, &left.2, Some(&left.3)),
                    (call, Some(prompt_work_len(K1_SHAPE, n)), Form::Plain),
                    n,
                )?;
                left.0.extend(d.o);
                (left.1, left.2, left.3) = (d.state, sp, carry);
                at = end;
            }
            Ok(left)
        };
        // The scalar case a split into two units of eight once moved: every
        // key and query head e₀, every value 0.1, β 0.5 and the decays 0.99,
        // from zero lanes.
        let mut row = vec![0.0f32; ch];
        for kh in 0..nk {
            row[kh * HEAD] = 1.0;
            row[(nk + kh) * HEAD] = 1.0;
        }
        row[2 * nk * HEAD..].fill(0.1);
        let scalar = Step {
            qkv: row.repeat(CHUNK_ROWS),
            beta: vec![0.5; CHUNK_ROWS * nv],
            decay: vec![0.99; CHUNK_ROWS * nv],
            ch,
            nv,
            dn: nv,
        };
        let zero = vec![0.0f32; ROW_LANES * len];
        // Every unit width from one row to more than two chunks, cuts inside
        // a chunk and on its edge, and a unit inside one chunk.
        let ragged = [1, 2, 17, 32, 40, 41, 77];
        let mut out = Vec::new();
        for (what, t, from, cuts) in [
            (", the scalar case", &scalar, &zero[..], &[8][..]),
            ("", &st.slice(0, M), lanes, &[50][..]),
            ("", &st.slice(0, M), lanes, &ragged[..]),
        ] {
            let one = run(t, from, &[])?;
            let cut = run(t, from, cuts)?;
            let pass = bits_equal(&cut.0, &one.0)
                && bits_equal(&cut.1, &one.1)
                && cut.2 == one.2
                && bits_equal(&cut.3, &one.3);
            println!(
                "prompt of {} cut at {cuts:?} vs one call{what}: o {} lanes {} stamps {} carry {} {}",
                t.beta.len() / nv,
                cmp(&cut.0, &one.0),
                cmp(&cut.1, &one.1),
                cut.2 == one.2,
                cmp(&cut.3, &one.3),
                verdict(pass)
            );
            out.push(pass);
        }
        // M ends four rows into a chunk: the step takes them first.
        let (_, state, stamp, carry) = run(&st.slice(0, M), lanes, &ragged)?;
        let step = LaneCall {
            p0: call.p0 + u32::try_from(M)?,
            ..call
        };
        let (d, sp, _) = cx.delta_carried(
            unl,
            &st.slice(M, 1),
            (&state, &stamp, Some(&carry)),
            (step, None, Form::Plain),
            1,
        )?;
        let held = M % CHUNK_ROWS;
        let t = st.slice(M - held, held + 1);
        let h = delta_host(
            &t.qkv,
            &t.beta,
            &t.decay,
            &lane_of(&state, c),
            LANES,
            0,
            K1_SHAPE,
            held + 1,
        );
        let lane_c = lane_of(&d.state, c);
        let o_last = &h.o[held * nv * HEAD..];
        let mut want = stamp;
        want[c] = step.p0 + 1;
        let pass = bits_equal(&d.o, o_last) && bits_equal(&lane_c, &h.state) && sp == want;
        println!(
            "a step after the prompt of {M} cut at {ragged:?}, on its carry of {held} rows: o {} \
             lane {c} {} (the one-lane rule over the carried rows and the token), stamps {sp:?} \
             (want {want:?}) {}",
            cmp(&d.o, o_last),
            cmp(&lane_c, &h.state),
            verdict(pass)
        );
        out.push(pass);
        out.extend(keep_clauses(cx, st, (lanes, stamps), call)?);
        Ok(out)
    }

    /// Clause 16's kept chunk: a call of two chunks that keeps its last
    /// (`enqueue_delta_prompt`'s `keep`) gives the one call's `o`, leaves the
    /// lanes the call of its first chunk leaves and its last chunk's sixteen
    /// rows carried; a call on from there gives the one call's bits (`o`,
    /// every lane, the stamps and the carry), and a step on the carry the
    /// one-lane rule's over the carried rows and its token.
    fn keep_clauses(
        cx: &Ctx<'_>,
        st: &Step,
        (lanes, stamps): (&[f32], [u32; ROW_LANES]),
        call: LaneCall,
    ) -> Result<Vec<bool>, GateError> {
        const K: usize = 2 * CHUNK_ROWS;
        const M: usize = 100;
        let unl = cx.gpu.unlabelled_sink();
        let (len, nv) = (K1_SHAPE.state_len(), K1_SHAPE.n_v);
        let c = call.lane as usize;
        let zero = vec![0.0f32; K1_SHAPE.carry_len()];
        // `n` rows of `st` from row `at`, on `left`'s lanes, stamps and carry.
        type Ran = Result<(DeltaOut, Vec<u32>, Vec<f32>), GateError>;
        let on = |(at, n): (usize, usize), left: (&[f32], &[u32], &[f32]), form: Form| -> Ran {
            let call = LaneCall {
                p0: call.p0 + u32::try_from(at)?,
                ..call
            };
            let work = (form != Form::Plain || n > 1).then(|| prompt_work_len(K1_SHAPE, n));
            cx.delta_carried(
                unl,
                &st.slice(at, n),
                (left.0, left.1, Some(left.2)),
                (call, work, form),
                n,
            )
        };
        let start = (lanes, &stamps[..], &zero[..]);
        let (kept, ksp, kc) = on((0, K), start, Form::Keep)?;
        let (first, _, _) = on((0, CHUNK_ROWS), start, Form::Plain)?;
        let (both, bsp, _) = on((0, K), start, Form::Plain)?;
        let (one, osp, oc) = on((0, M), start, Form::Plain)?;
        let (held, at) = (kc[0].to_bits() as usize, kc[1].to_bits());
        let at_want = call.p0 + u32::try_from(K)?;
        let pass = bits_equal(&kept.o, &both.o)
            && bits_equal(&kept.state, &first.state)
            && ksp == bsp
            && (held, at) == (CHUNK_ROWS, at_want);
        println!(
            "a prompt of {K} keeping its last chunk: o {} (the call's), lanes {} (the call of its \
             first chunk's), stamps {}, carry {held} rows at {at} (want {CHUNK_ROWS} at {at_want}) {}",
            cmp(&kept.o, &both.o),
            cmp(&kept.state, &first.state),
            ksp == bsp,
            verdict(pass)
        );
        let mut out = vec![pass];
        let (rest, rsp, rc) = on(
            (K, M - K),
            (&kept.state[..], &ksp[..], &kc[..]),
            Form::Plain,
        )?;
        let o = [kept.o, rest.o].concat();
        let pass = bits_equal(&o, &one.o)
            && bits_equal(&rest.state, &one.state)
            && rsp == osp
            && bits_equal(&rc, &oc);
        println!(
            "the prompt of {M} as that call then {} more vs one call: o {} lanes {} stamps {} \
             carry {} {}",
            M - K,
            cmp(&o, &one.o),
            cmp(&rest.state, &one.state),
            rsp == osp,
            cmp(&rc, &oc),
            verdict(pass)
        );
        out.push(pass);
        let (d, sp, _) = on((K, 1), (&kept.state[..], &ksp[..], &kc[..]), Form::Plain)?;
        let t = st.slice(CHUNK_ROWS, CHUNK_ROWS + 1);
        let lane_of = |v: &[f32]| v[c * len..(c + 1) * len].to_vec();
        let h = delta_host(
            &t.qkv,
            &t.beta,
            &t.decay,
            &lane_of(&kept.state),
            LANES,
            0,
            K1_SHAPE,
            CHUNK_ROWS + 1,
        );
        let o_last = &h.o[CHUNK_ROWS * nv * HEAD..];
        let lane_c = lane_of(&d.state);
        let mut want = ksp;
        want[c] = at_want + 1;
        let pass = bits_equal(&d.o, o_last) && bits_equal(&lane_c, &h.state) && sp == want;
        println!(
            "a step on the kept carry of {CHUNK_ROWS} rows: o {} lane {c} {} (the one-lane rule \
             over the carried rows and the token), stamps {sp:?} (want {want:?}) {}",
            cmp(&d.o, o_last),
            cmp(&lane_c, &h.state),
            verdict(pass)
        );
        out.push(pass);
        Ok(out)
    }

    /// Clause 13: `kda_delta_lanes` against the one-lane rule, a verify of
    /// one token a row against two one-token calls chained.
    fn kda_lanes_clauses(cx: &Ctx<'_>) -> Result<Vec<bool>, GateError> {
        let unl = cx.gpu.unlabelled_sink();
        let len = KDA_SHAPE.state_len();
        let st = kda_host_step(PROMPT, 0x6b6c_616e);
        let lanes = Lcg(0x6b6c_6e73).fill(KDA_LANES * len, -0.1, 0.1);
        let (c, p0) = (1usize, 40u32);
        let stamps = [7, p0];
        let lane_of = |v: &[f32], i: usize| v[i * len..(i + 1) * len].to_vec();
        let mut out = Vec::new();
        let at_c = LaneCall {
            lane: c as u32,
            p0,
            each: false,
        };

        for m in [PROMPT, 1] {
            let t = st.slice(0, m);
            let (d, sp) = cx.kda_lanes(unl, &t, (&lanes, &stamps), (at_c, 0), m)?;
            let h = kda_delta_ref(&t, &lane_of(&lanes, c), m);
            let lane_c = lane_of(&d.state, c);
            let other = bits_equal(&lane_of(&d.state, 1 - c), &lane_of(&lanes, 1 - c));
            let mut want = stamps;
            want[c] = p0 + m as u32;
            let pass =
                bits_equal(&d.o, &h.o) && bits_equal(&lane_c, &h.state) && other && sp == want;
            println!(
                "kda lanes row 0 in place m={m} on lane {c} of {KDA_LANES}: o {} lane {c} {} the \
                 other lane untouched {other}, stamps {sp:?} (want {want:?}) {}",
                cmp(&d.o, &h.o),
                cmp(&lane_c, &h.state),
                verdict(pass)
            );
            out.push(pass);
        }

        // A verify of one token a row: row 0 in place, then row 1 at row
        // base 1 on what row 0 left, against two one-token calls chained.
        let (t0, t1) = (st.slice(0, 1), st.slice(1, 1));
        let (d0, sp0) = cx.kda_lanes(unl, &t0, (&lanes, &stamps), (at_c, 0), 1)?;
        let row1 = LaneCall {
            lane: c as u32,
            p0: p0 + 1,
            each: true,
        };
        let (d1, sp1) = cx.kda_lanes(unl, &t1, (&d0.state, &sp0), (row1, 1), 1)?;
        let h0 = kda_delta_ref(&t0, &lane_of(&lanes, c), 1);
        let h1 = kda_delta_ref(&t1, &h0.state, 1);
        let (w0, w1) = (c, (c + 1) % KDA_LANES);
        let rows = bits_equal(&d0.o, &h0.o)
            && bits_equal(&d1.o, &h1.o)
            && bits_equal(&lane_of(&d1.state, w0), &h0.state)
            && bits_equal(&lane_of(&d1.state, w1), &h1.state);
        let mut want = [0u32; KDA_LANES];
        want[w0] = p0 + 1;
        want[w1] = p0 + 2;
        let pass = rows && sp1 == want;
        println!(
            "kda lanes verify of 2 rows from lane {c}: row 0 in place, row 1 at base 1: o and row \
             j's state in lane (c + j) mod {KDA_LANES} vs two one-token calls chained {rows}; \
             stamps {sp1:?} (want {want:?}) {}",
            verdict(pass)
        );
        out.push(pass);

        // Row 1 on a lane 1 stamped one past its position: the word names
        // the layer and `delta_stamp`; every value is the clean launch's.
        let layer = 33usize;
        let (clean, _) = cx.kda_lanes(unl, &t1, (&d0.state, &sp0), (row1, 1), 1)?;
        let sink = cx.gpu.layer_sink(layer)?;
        let before = cx.gpu.fault()?;
        let mut stale = sp0.clone();
        stale[c] = p0 + 2;
        let (bad, _) = cx.kda_lanes(sink, &t1, (&d0.state, &stale), (row1, 1), 1)?;
        let word = cx.gpu.take_fault()?;
        let _ = cx.kda_lanes(sink, &t1, (&d0.state, &sp0), (row1, 1), 1)?;
        let after = cx.gpu.fault()?;
        out.push(
            Planted {
                what: "kda lanes stamp of lane 1 one past row 1's position",
                want: Fault::at(u32::try_from(layer)?, FaultSite::DeltaStamp),
                before,
                word,
                after,
                hit: vec![vec![], vec![]],
                clean: vec![clean.o, clean.state],
                bad: vec![bad.o, bad.state],
            }
            .judge(),
        );

        // The launcher's refusals, each by name before any launch.
        for (call, row, m, says) in [
            (row1, KDA_LANES, 1, "over 2 lanes"),
            (at_c, 1, 1, "only row 0"),
            (row1, 1, 2, "rows 1..3"),
        ] {
            let t = st.slice(0, m);
            let got = cx.kda_lanes(unl, &t, (&lanes, &stamps), (call, row), m);
            let named = matches!(&got, Err(e) if e.to_string().contains(says));
            println!(
                "kda lanes launcher refuses row {row} m={m} (row mode {}): \"{}\" {}",
                call.each,
                match &got {
                    Ok(_) => "launched".to_owned(),
                    Err(e) => e.to_string(),
                },
                verdict(named)
            );
            out.push(named);
        }
        Ok(out)
    }

    /// The node a set dumps as `name`, or when that row only relabels
    /// another (a permute, reshape, view or copy), the node it relabels,
    /// through its `src0`, with that row's `ne`.
    fn tap_or_src(man: &RefManifest, name: &str) -> Result<(Vec<f32>, [u64; 4]), GateError> {
        const RELABEL: [&str; 5] = ["PERMUTE", "RESHAPE", "VIEW", "CONT", "TRANSPOSE"];
        let (mut at, mut row) = man.tensor_at(name, 0)?;
        for _ in 0..4 {
            if !RELABEL.contains(&row.op.as_str()) {
                return Ok((ref_tensor_logical_in(&man.dir, row)?, row.ne));
            }
            (at, row) = man.last_before(at, row.src0.as_deref())?;
        }
        Err(format!("{name}: four relabelling rows and no node under them").into())
    }

    /// A set's tap `name` in its logical order.
    fn tap(man: &RefManifest, name: &str) -> Result<Vec<f32>, GateError> {
        Ok(ref_tensor_logical_in(&man.dir, man.tensor(name, 0)?)?)
    }

    /// A per-head tap of `t_n` tokens, `h_n` heads of `d_n` values, in our
    /// `[t][h][d]` order times `scale`: ik's is `[h][t][d]` (head-major, a
    /// batch's permuted norm) or `[t][h][d]`.
    fn heads_of(
        ik: &[f32],
        ne: [u64; 4],
        (t_n, h_n, d_n): (usize, usize, usize),
        scale: f32,
    ) -> Result<Vec<f32>, GateError> {
        let ne = [ne[0] as usize, ne[1] as usize, ne[2] as usize];
        let head_major = ne == [d_n, t_n, h_n] && t_n > 1;
        if !(head_major || ne == [d_n, h_n, t_n]) || ik.len() != t_n * h_n * d_n {
            return Err(format!("a head tap of ne {ne:?} for {t_n} x {h_n} x {d_n}").into());
        }
        let mut want = vec![0.0f32; t_n * h_n * d_n];
        for t in 0..t_n {
            for h in 0..h_n {
                for d in 0..d_n {
                    let src = if head_major {
                        (h * t_n + t) * d_n + d
                    } else {
                        (t * h_n + h) * d_n + d
                    };
                    want[(t * h_n + h) * d_n + d] = ik[src] * scale;
                }
            }
        }
        Ok(want)
    }

    /// `[h][a][b]` to `[h][b][a]` over `HEAD × HEAD` blocks: ik's state
    /// (`[k][v]` per head) to ours (`[v][k]`) and back.
    fn transpose_heads(x: &[f32]) -> Vec<f32> {
        let mut t = vec![0.0f32; x.len()];
        for (h, blk) in x.chunks(HEAD * HEAD).enumerate() {
            for a in 0..HEAD {
                for b in 0..HEAD {
                    t[h * HEAD * HEAD + b * HEAD + a] = blk[a * HEAD + b];
                }
            }
        }
        t
    }

    /// `‖ours − ik‖ / ‖ik‖` in f64; infinite on a length mismatch or a NaN.
    fn rel_l2(ours: &[f32], ik: &[f32]) -> f64 {
        if ours.len() != ik.len() {
            return f64::INFINITY;
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (&a, &b) in ours.iter().zip(ik) {
            num += (f64::from(a) - f64::from(b)).powi(2);
            den += f64::from(b).powi(2);
        }
        let r = (num / den.max(f64::MIN_POSITIVE)).sqrt();
        if r.is_nan() { f64::INFINITY } else { r }
    }

    /// The batch set every KDA ik clause reads.
    const IK_KDA_SET: &str = "ref_glm5next";

    /// PIN(2026-09-28): the band of `kda_conv_prep` on ik's inputs, each
    /// output's `‖ours − ik‖ / ‖ik‖`. No recurrence carries an error from one
    /// token to the next; per value the known differences are the 4-tap
    /// conv's FMA chain against ik's products and sums (≤ 2 ulp), the q and
    /// k L2 norms' f64 sums in two orders (~√128·2⁻²⁴ ≈ 7e-7), our sigmoid
    /// and `expf_ik` against ik's graph ops, the decay's argument up to 5 in
    /// magnitude so its exp carries ≤ 5 × its rounding (≈ 6e-7): ~1e-6
    /// [derived]; 1e-5 is that with a 10× margin.
    const IK_BAND_PREP: f64 = 1e-5;

    /// `kda_conv_prep` for layer `l` on ik's own inputs of the batch set from
    /// a zero ring — the mixed q·k·v (`qkv_mixed`), β's raw projection
    /// (`beta_in`), the forget projection (`decay_raw`) and the file's conv
    /// taps, `dt_bias` and `ssm_a` — against ik: the v channels against
    /// `conv_output_silu`'s, q and k against `q_fused` and `k_fused` (ours ×
    /// `Q_SCALE` on q, as `ik_q` holds it), β against `sigmoid(beta_in)` and
    /// the decay against `expf_ik(g_in)`, each within [`IK_BAND_PREP`]. ik's
    /// `conv_states` of the set must be zero, as the set starts a sequence;
    /// another ring is refused by name.
    fn kda_prep_ik(
        cx: &Ctx<'_>,
        (man, split, l): (&RefManifest, &Split, usize),
        (ik_q, ik_k, ik_silu): (&[f32], &[f32], &[f32]),
        (ik_beta, ik_decay): (&[f32], &[f32]),
    ) -> Result<bool, GateError> {
        let (nk, nv) = (KDA_SHAPE.n_k, KDA_SHAPE.n_v);
        let ch = KDA_SHAPE.channels();
        let x = tap(man, &format!("qkv_mixed-{l}"))?;
        let t_n = x.len() / ch;
        let conv_states = tap(man, &format!("conv_states-{l}"))?;
        if conv_states.iter().any(|&v| v != 0.0) {
            return Err(format!(
                "layer {l}: {IK_KDA_SET}'s conv_states are not zero; the prep clause starts a \
                 sequence from a zero ring"
            )
            .into());
        }
        let tk = KdaTokens {
            x,
            b: tap(man, &format!("beta_in-{l}"))?,
            f: tap(man, &format!("decay_raw-{l}"))?,
        };
        let mut w = Vec::with_capacity(CONV_TAPS * ch);
        for part in ['q', 'k', 'v'] {
            let name = format!("blk.{l}.ssm_conv1d_{part}.weight");
            w.extend(split_f32(split, &name, CONV_TAPS * nk * HEAD)?);
        }
        let layer = KdaLayer {
            w,
            dt: split_f32(split, &format!("blk.{l}.ssm_dt.bias"), nv * HEAD)?,
            sa: split_f32(split, &format!("blk.{l}.ssm_a"), nv)?,
            gain: Vec::new(),
        };
        if tk.x.len() != t_n * ch || tk.b.len() != t_n * nv || tk.f.len() != t_n * nv * HEAD {
            return Err(format!(
                "layer {l}: qkv_mixed {}, beta_in {} and decay_raw {} values, want {t_n} x {ch}, \
                 {nv} and {}",
                tk.x.len(),
                tk.b.len(),
                tk.f.len(),
                nv * HEAD
            )
            .into());
        }
        let zero = vec![0.0f32; KDA_SHAPE.ring_len()];
        let pos = positions(0, t_n);
        let d = cx.kda_conv(
            cx.gpu.unlabelled_sink(),
            &layer,
            &tk,
            &zero,
            &pos,
            KDA_LB,
            t_n,
        )?;
        let part = |y: &[f32], from: usize, to: usize| -> Vec<f32> {
            (0..t_n)
                .flat_map(|t| y[t * ch + from..t * ch + to].to_vec())
                .collect()
        };
        let q_end = nk * HEAD;
        let k_end = 2 * nk * HEAD;
        let rels = [
            ("q", rel_l2(&part(&d.y, 0, q_end), ik_q)),
            ("k", rel_l2(&part(&d.y, q_end, k_end), ik_k)),
            (
                "v",
                rel_l2(&part(&d.y, k_end, ch), &part(ik_silu, k_end, ch)),
            ),
            ("beta", rel_l2(&d.beta, ik_beta)),
            ("decay", rel_l2(&d.decay, ik_decay)),
        ];
        let ok = rels.iter().all(|&(_, e)| e <= IK_BAND_PREP);
        println!(
            "kda ik prep layer {l} ({t_n} tokens of {IK_KDA_SET}): {} (band {IK_BAND_PREP:.0e}) {}",
            rels.iter()
                .map(|(n, e)| format!("{n} rel={e:.3e}"))
                .collect::<Vec<_>>()
                .join(" "),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The `kda_ik` case (KDA against ik): per KDA layer of the `ref_glm5next` set,
    /// `kda_conv_prep` on ik's own inputs ([`kda_prep_ik`]), `kda_delta` on ik's own inputs (`q_fused` ×[`Q_SCALE`], `k_fused`, the
    /// v channels of `conv_output_silu`, `sigmoid(beta_in)`, `expf_ik(g_in)`,
    /// `state_in` transposed) against `attn_output` and `new_state`
    /// (transposed) within [`IK_BAND_DELTA`], and the sigmoid-gated norm on
    /// ik's `attn_output` and `z` with the file's `ssm_norm` against
    /// `final_output` within [`IK_BAND_NORM`]. Three known differences,
    /// named, not banded away: ik sums `Σ_col S·(k·d)` in order where we
    /// round `d·S` and split the dot over lanes; ik's β and decay take libm
    /// `expf`, ours [`expf_ik`]; ik clamps the state to ±1e6 every step, ours
    /// raises the fault word instead — an ik state value at ±1e6 fails the
    /// clause by name. The case `kda_ik`, run only when named: without the
    /// glm5next family, or with it and a set, tap or tensor missing, it is an
    /// error by name, never a pass.
    fn kda_ik_band(cx: &Ctx<'_>) -> Result<bool, GateError> {
        let fam = refset::arch::node_dumps("glm5next").ok_or(
            "kda ik band (attn_output, new_state, final_output against ref_glm5next): \
             glm5next refset family not in this tree",
        )?;
        let set = fam
            .sets
            .iter()
            .find(|s| **s == IK_KDA_SET)
            .ok_or_else(|| format!("family {} has no set {IK_KDA_SET}", fam.name))?;
        let man = RefManifest::open(&fam.path(set), fam)?;
        let model = fam.runs()?;
        let split = Split::open(&model).map_err(|e| format!("open {model}: {e}"))?;
        let n_layer = split
            .arch_get_u64("block_count")
            .ok_or_else(|| format!("{model}: no block_count"))? as usize;
        let (nk, nv) = (KDA_SHAPE.n_k, KDA_SHAPE.n_v);
        let ch = KDA_SHAPE.channels();
        let unl = cx.gpu.unlabelled_sink();
        let mut pass = true;
        let mut layers = 0usize;
        for l in 0..n_layer {
            if man.tensor(&format!("new_state-{l}"), 0).is_err() {
                continue;
            }
            layers += 1;
            let (q, q_ne) = tap_or_src(&man, &format!("q_fused-{l}"))?;
            let t_n = q.len() / (nk * HEAD);
            let q = heads_of(&q, q_ne, (t_n, nk, HEAD), Q_SCALE)?;
            let (k, k_ne) = tap_or_src(&man, &format!("k_fused-{l}"))?;
            let k = heads_of(&k, k_ne, (t_n, nk, HEAD), 1.0)?;
            let silu = tap(&man, &format!("conv_output_silu-{l}"))?;
            if silu.len() != t_n * ch {
                return Err(format!(
                    "layer {l}: conv_output_silu holds {} values, want {t_n} x {ch}",
                    silu.len()
                )
                .into());
            }
            let mut qkv = vec![0.0f32; t_n * ch];
            for t in 0..t_n {
                let row = &mut qkv[t * ch..(t + 1) * ch];
                row[..nk * HEAD].copy_from_slice(&q[t * nk * HEAD..(t + 1) * nk * HEAD]);
                row[nk * HEAD..2 * nk * HEAD]
                    .copy_from_slice(&k[t * nk * HEAD..(t + 1) * nk * HEAD]);
                row[2 * nk * HEAD..].copy_from_slice(&silu[t * ch + 2 * nk * HEAD..(t + 1) * ch]);
            }
            let beta: Vec<f32> = tap(&man, &format!("beta_in-{l}"))?
                .iter()
                .map(|&b| sigmoid(b))
                .collect();
            let decay: Vec<f32> = tap(&man, &format!("g_in-{l}"))?
                .iter()
                .map(|&g| expf_ik(g))
                .collect();
            let state_in = tap(&man, &format!("state_in-{l}"))?;
            if beta.len() != t_n * nv
                || decay.len() != t_n * nv * HEAD
                || state_in.len() != KDA_SHAPE.state_len()
            {
                return Err(format!(
                    "layer {l}: beta_in {}, g_in {} and state_in {} values, want {}, {} and {}",
                    beta.len(),
                    decay.len(),
                    state_in.len(),
                    t_n * nv,
                    t_n * nv * HEAD,
                    KDA_SHAPE.state_len()
                )
                .into());
            }
            let prep_ok = kda_prep_ik(cx, (&man, &split, l), (&q, &k, &silu), (&beta, &decay))?;
            let st = Step {
                qkv,
                beta,
                decay,
                ch,
                nv,
                dn: nv * HEAD,
            };
            let d = cx.delta(
                unl,
                &st,
                &transpose_heads(&state_in),
                0,
                KDA_SHAPE,
                Gran::Key,
                t_n,
            )?;
            let ik_o = tap(&man, &format!("attn_output-{l}"))?;
            let ik_state = tap(&man, &format!("new_state-{l}"))?;
            let clamped = ik_state.iter().filter(|v| v.abs() >= 1e6).count();
            let e_o = rel_l2(&d.o, &ik_o);
            let e_s = rel_l2(&d.state, &transpose_heads(&ik_state));
            let z = tap(&man, &format!("z-{l}"))?;
            let gain = split_f32(&split, &format!("blk.{l}.ssm_norm.weight"), HEAD)?;
            let y = cx.norm_act(unl, (&ik_o, &z, &gain), KDA_EPS, nv, GATE_SIGMOID, t_n)?;
            let e_y = rel_l2(&y, &tap(&man, &format!("final_output-{l}"))?);
            let ok = prep_ok
                && clamped == 0
                && e_o <= IK_BAND_DELTA
                && e_s <= IK_BAND_DELTA
                && e_y <= IK_BAND_NORM;
            pass &= ok;
            println!(
                "kda ik band layer {l} ({t_n} tokens of {IK_KDA_SET}): attn_output rel={e_o:.3e} \
                 new_state rel={e_s:.3e} (band {IK_BAND_DELTA:.0e}) final_output rel={e_y:.3e} \
                 (band {IK_BAND_NORM:.0e}) ik state values at the ±1e6 clamp {clamped} {}",
                verdict(ok)
            );
        }
        if layers == 0 {
            return Err(format!("kda ik band: {IK_KDA_SET} holds no new_state row").into());
        }
        Ok(pass)
    }
}
