//! GPU gate for the Gated DeltaProduct kernels (`bloomery_gpu_mistral5::gdp`) at Mistral 5 Nano's
//! `M` layer shape (dim 3,072, 24 heads, queries and keys 128 wide, values 64, three Householder
//! updates a token, four conv taps), with no model file: one synthetic layer from fixed seeds,
//! every weight a BF16 value, held to the host reference `model::arch::mistral5::gdp` (the f32
//! transcription of the Mistral vLLM fork's GDP, itself held to the fork's own functions by its
//! fixture). One sequence of 300 tokens feeds every clause; the reference runs it once, its taps
//! and states kept at every call boundary the clauses use (a reference pass of `m` tokens is `m`
//! steps bit for bit).
//!
//! Clauses:
//! 1. `pass m=1|4|64|300`: from a zero state at position 0, the joined in-projection rows the
//!    reference computes (`x·Wᵀ`, exact products summed in f64 and rounded once, its own rule) fed
//!    to the two launches; each tap — q and k (the reference's L2 norm and q scale applied to its
//!    conv taps), v, β, the decay (against `e^g`), the delta rule's `o` and the gated norm's `y`
//!    (`W_o`'s input) — and the recurrent state and conv state after the call within the band of
//!    the reference's ([`STAGE_BAND`], [`DELTA_BAND`], [`NORMED_BAND`]).
//! 2. `split 7+100+1+192`: the 300 tokens as four calls chained through the ring and the state,
//!    each call's taps and states against the reference's at that point, as clause 1; and every
//!    output, the final state and the final ring bit for bit the one 300-token call's (the token
//!    loop is per token and the ring holds the inputs themselves, so a call boundary moves no
//!    bit). `short`: the 300 tokens as fifteen calls of twenty, which `gdp_delta` runs where the
//!    300-token call runs `gdp_bulk`'s two launches: `o`, `y` and the final state bit for bit the
//!    long call's. `steps`: four one-token calls chained, bit for bit the 4-token call. `rows`: the
//!    4-token call keeping three row states (a draft's verify) stores, as row `t`, the state of
//!    the chain after its call `t` bit for bit, and its outputs and final state are the plain
//!    call's bit for bit.
//! 3. `sublayer`: the engine's BF16 dense site (`site::gemv`) for the joined in-projection (one
//!    weight of `GdpShape::row_width` rows: wq, wk, wv, wo_gate, w_beta, w_decay) and for `W_o`
//!    around the two launches, all on the card: eight one-token steps, then a 4-token pass, each
//!    call's layer output against the reference's `y` within [`SUBLAYER_BAND`].
//! 4. `fault`: with layer 7's sink, a NaN decay logit raises `linear_conv` and writes that decay
//!    NaN, and reaches the delta (`linear_delta`) and the gate (`linear_gate`) through it; a NaN
//!    `z` raises `linear_gate` alone and writes its head of `y` non-finite; a lane word past the
//!    lanes raises `delta_lane` alone. The word is clean before and after each. In a launch of 4
//!    tokens and in one of 40, whose delta and gate are the batch's kernels
//!    (`gdp_delta_bulk`, `gdp_norm_bulk`).
//!    Clauses 1 to 4 run again at the Flash's shape (dim 5,632, 40 heads, a floor of -20 that binds on part of the
//!    rows: `gdp-floor`).
//! 5. `refusal`: a value head 128 wide, two lanes, a pitch short of the row, a floor above zero,
//!    a zero-token call and a call keeping as many row states as it has tokens, each refused by
//!    name before any launch.
//! 6. `shape`: the entries compile with no local depot.
//!
//! The deviation of a tap is `max|card − reference| / max(1, max|reference|)`, in units of
//! `U = 2^-24`, printed for every tap (`gdp-dev` lines) whatever the verdict.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_mistral5_gdp", gate::run())
}

mod gate {
    use bloomery_gpu::gemm::Gemm32Kernels;
    use bloomery_gpu::linear::RING_ROWS;
    use bloomery_gpu::site::{self, SiteTy};
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu::{Fault, FaultSite, Gpu};
    use bloomery_gpu_gates::{
        GateError, GateRng, checks_failed, no_local_depot, par_map, verdict, write_gguf,
    };
    use bloomery_gpu_mistral5::gdp::{
        GDP_V, GdpConvArgs, GdpDeltaArgs, GdpKernels, GdpShape, L2_EPS,
    };
    use bloomery_gpu_mistral5::gdp_bulk;
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use gguf::quant::GgmlType;
    use model::arch::mistral5::gdp::{self, Geom, Layer, State, Taps};
    use model::placement::{self, ModelTensor, ModelTensors, Role};
    use std::path::Path;

    const WHAT: &str = "gate_mistral5_gdp";

    /// Float32 unit roundoff.
    const U: f64 = 1.0 / 16_777_216.0;

    /// A release's `M` layer: the reference's geometry, the card's shape of it, and the top of the `e^A_log` its seeded
    /// weights draw.
    trait Arm {
        const NAME: &'static str;
        const GEOM: Geom;
        const SHAPE: GdpShape = GdpShape {
            heads: Self::GEOM.heads,
            v_dim: GDP_V,
            steps: 3,
        };
        const DIM: usize = Self::GEOM.dim;
        const A_MAX: f32;
    }

    struct Nano;
    impl Arm for Nano {
        const NAME: &'static str = "nano";
        const GEOM: Geom = Geom::MISTRAL5_NANO;
        const A_MAX: f32 = 8.0;
    }

    /// The Flash's: 5,632 wide, 40 heads, a decay floor of -20. `e^A_log` reaches 200, so the floor binds on part of the
    /// rows.
    struct Flash;
    impl Arm for Flash {
        const NAME: &'static str = "flash";
        const GEOM: Geom = Geom {
            dim: 5632,
            heads: 40,
            decay_floor: Some(-20.0),
            ..Geom::MISTRAL5_NANO
        };
        const A_MAX: f32 = 200.0;
    }

    const TOKENS: usize = 300;

    /// The call boundaries every clause compares at: the reference's taps run once over the
    /// sequence and its states are kept here.
    const MARKS: [usize; 10] = [0, 1, 4, 7, 8, 12, 64, 107, 108, 300];

    /// The joined in-projection and `W_o` as the placed file names them.
    const W_IN: &str = "blk.3.gdp_in.weight";
    const W_OUT: &str = "blk.3.gdp_out.weight";

    // The bands, in units of U, of `max|card − reference| / max(1, max|reference|)`. Set
    // 2026-12-18, derived before the first run from the card's rounding points; every run prints
    // the measured values (`gdp-dev`). Measured on the RTX 5090 (sm_120a), the largest over every
    // call of clauses 1-3: q 0.2, k 3.0, v 3.7, β 2.0, decay 8.0, conv state 0 (the ring holds the
    // inputs themselves), o 0.4, state 6.0, y 7.7, the sublayer's y 5.9. The derivations below are
    // worst cases (aligned roundings), so the recurrence's bands sit two to three orders above the
    // noise; the three FAIL-first mutants (two steps, the norm before the gate, the decay at every
    // step) land at 9e4 U and more.
    //
    // Stage taps (q, k, v, β, decay, the conv state). The conv is one product and three fused
    // multiply-adds in f32 where the reference sums the same four products (4 roundings, each
    // U of |acc| <= Σ|x w|); SiLU, sigmoid and the exponentials are `expf_ik` and `logf_poly`
    // (ik's polynomials, 1-2 ulp) against libm; the L2 norm squares in f32 and sums in f64 as the
    // reference does. The decay's softplus rounds `1 + e^x` before the logarithm (ggml's form):
    // an absolute error of U in the softplus, times |ssm_a| <= 8 in g, is <= 8 U of the decay
    // (whose scale is 1). So a stage tap is <= ~16 U of its scale; the band holds 4x that.
    const STAGE_BAND: f64 = 64.0 * U;
    /// The decay's band at an arm's largest `|ssm_a|`, [`Arm::A_MAX`]: the softplus' U times it and the 8 U of the other
    /// roundings, times four, which at the Nano's 8 is [`STAGE_BAND`]. The Flash arm's 200 gives 832 U [derived]; measured
    /// on the RTX 5090: 139 U.
    const fn decay_band(a_max: f32) -> f64 {
        4.0 * (a_max as f64 + 8.0) * U
    }
    const _: () = assert!(decay_band(Nano::A_MAX) == STAGE_BAND);
    // The recurrence (o, the state). Each token injects into a column's state row at most one
    // rounding of the decay and, per step, the dot's (a lane's fma chain of four, its four
    // partials summed, the 8-lane butterfly: 9 roundings of Σ|S_i k_i| <= |S_row|, as |k| = 1)
    // plus the update's fused rounding: <= (1 + 3·10) U |S_row| = 31 U |S_row| a token. Each
    // token's map (a decay <= 1, then three `I − β k kᵀ` with β in (0, 1), |k| = 1) does not
    // expand an error, so after N tokens the error is at most 31 N U |S_row|: 9,300 U at N = 300.
    // That is the worst case of aligned roundings; the rms is 31 U · √N = 540 U. The read `o =
    // Sᵀq` scales the row's error by |q| = 1/√128. With |S_row| up to a few (the values are O(1)),
    // o and the state are bounded by 2,048 U of their scales, the rms bound times about four.
    const DELTA_BAND: f64 = 2048.0 * U;
    // The gated norm divides `o ⊙ silu(z)` by its head's rms: an o error becomes a y error
    // times `1 / rms`, about 1/0.05 = 20 for this layer's small o (|S q| with |q| = 1/√128),
    // on top of the norm's own few roundings: 2,048 U · 4 = 8,192 U of y's scale (y's values
    // are O(1) after the norm).
    const NORMED_BAND: f64 = 8192.0 * U;
    // The layer output through the card's own projections: the BF16 site's f32 dot over 3,072
    // products (in) rounds about √3072 ≈ 55 U of Σ|w x| ≈ 1.5 |proj| per output where the
    // reference rounds once, ~80 U at the conv's input; that reaches y as an o error does (times
    // the norm's ≤ 20), and `W_o`'s own dot over 1,536 adds √1536 ≈ 40 U of Σ|w y|: about 2,000
    // U, held at four times that.
    const SUBLAYER_BAND: f64 = 8192.0 * U;

    /// One synthetic layer: every weight a BF16 value, as f32 for the reference and as BF16 bits
    /// for the card's dense site.
    struct Synth {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo_gate: Vec<f32>,
        wo: Vec<f32>,
        w_decay: Vec<f32>,
        w_beta: Vec<f32>,
        q_conv: Vec<f32>,
        k_conv: Vec<f32>,
        v_conv: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        o_norm: Vec<f32>,
        /// The token inputs, `[TOKENS][A::DIM]`.
        x: Vec<f32>,
    }

    /// `f` rounded to the nearest BF16, ties to even.
    fn bf16(f: f32) -> f32 {
        let b = f.to_bits();
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }

    fn draw(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mut rng = GateRng(seed);
        (0..n).map(|_| bf16(rng.uni(lo, hi))).collect()
    }

    impl Synth {
        /// The layer of this gate. Projections of unit variance (`x` uniform on ±1, rows uniform
        /// on ±√(9/k)), conv taps on ±0.5, `e^A_log` on 0.05 to [`Arm::A_MAX`] (the Nano's 8) and `dt_bias` on −4 to −1 (so
        /// the slowest head keeps ~0.999 of its state a token and the fastest ~0.3), gains on 0.5
        /// to 1.5.
        fn new<A: Arm>() -> Synth {
            let g = A::GEOM;
            let (q, k, v, out) = (
                g.heads * g.qk_dim,
                g.heads * g.steps * g.qk_dim,
                g.heads * g.steps * g.v_dim,
                g.heads * g.v_dim,
            );
            let s_in = (9.0f32 / A::DIM as f32).sqrt();
            let s_out = (9.0f32 / out as f32).sqrt();
            let a_log = draw(0x5eed_0d0a, g.heads, 0.05, A::A_MAX)
                .into_iter()
                .map(|e| bf16(e.ln()))
                .collect();
            Synth {
                wq: draw(0x5eed_0d01, q * A::DIM, -s_in, s_in),
                wk: draw(0x5eed_0d02, k * A::DIM, -s_in, s_in),
                wv: draw(0x5eed_0d03, v * A::DIM, -s_in, s_in),
                wo_gate: draw(0x5eed_0d04, out * A::DIM, -s_in, s_in),
                wo: draw(0x5eed_0d05, A::DIM * out, -s_out, s_out),
                w_decay: draw(0x5eed_0d06, g.heads * A::DIM, -s_in, s_in),
                w_beta: draw(0x5eed_0d07, g.heads * g.steps * A::DIM, -s_in, s_in),
                q_conv: draw(0x5eed_0d08, q * g.conv_taps, -0.5, 0.5),
                k_conv: draw(0x5eed_0d09, k * g.conv_taps, -0.5, 0.5),
                v_conv: draw(0x5eed_0d0b, v * g.conv_taps, -0.5, 0.5),
                a_log,
                dt_bias: draw(0x5eed_0d0c, g.heads, -4.0, -1.0),
                o_norm: draw(0x5eed_0d0d, out, 0.5, 1.5),
                x: draw(0x5eed_0d0e, TOKENS * A::DIM, -1.0, 1.0),
            }
        }

        fn weights(&self) -> gdp::Weights<'_> {
            gdp::Weights {
                wq: &self.wq,
                wk: &self.wk,
                wv: &self.wv,
                wo_gate: &self.wo_gate,
                wo: &self.wo,
                w_decay: &self.w_decay,
                w_beta: &self.w_beta,
                q_conv: &self.q_conv,
                k_conv: &self.k_conv,
                v_conv: &self.v_conv,
                a_log: &self.a_log,
                dt_bias: &self.dt_bias,
                o_norm: &self.o_norm,
            }
        }

        /// The joined in-projection's rows in the card's row order (module doc of
        /// `linear::gdp`): wq, wk, wv, wo_gate, w_beta, w_decay.
        fn joined_rows<A: Arm>(&self) -> Vec<&[f32]> {
            [
                &self.wq,
                &self.wk,
                &self.wv,
                &self.wo_gate,
                &self.w_beta,
                &self.w_decay,
            ]
            .into_iter()
            .flat_map(|w| w.chunks_exact(A::DIM))
            .collect()
        }

        /// The conv weights `[C][4]`: q, k, then v channels.
        fn conv_w(&self) -> Vec<f32> {
            [&self.q_conv, &self.k_conv, &self.v_conv]
                .into_iter()
                .flatten()
                .copied()
                .collect()
        }

        /// `ssm_a = −e^A_log`, as the reference forms it and a loader resolves it.
        fn ssm_a(&self) -> Vec<f32> {
            self.a_log.iter().map(|a| -a.exp()).collect()
        }
    }

    /// The reference's projection rule: `Σ x·w` of exact f64 products, left to right, rounded once.
    fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum::<f64>() as f32
    }

    /// The joined in-projection of every token, `[TOKENS][row_width]`.
    fn joined_projection<A: Arm>(s: &Synth) -> Vec<f32> {
        let rows = s.joined_rows::<A>();
        let width = rows.len();
        let cols: Vec<Vec<f32>> = par_map(width, |r| {
            s.x.chunks_exact(A::DIM)
                .map(|x| dot_f64(x, rows[r]))
                .collect()
        });
        let mut out = vec![0.0f32; TOKENS * width];
        for (r, col) in cols.iter().enumerate() {
            for (t, &v) in col.iter().enumerate() {
                out[t * width + r] = v;
            }
        }
        out
    }

    /// The reference's run over the sequence: every tap of every token, and the recurrent and
    /// conv states at each of [`MARKS`].
    struct Reference {
        taps: Taps,
        states: Vec<(usize, Vec<f32>, Vec<f32>)>,
    }

    impl Reference {
        fn run(layer: &Layer<'_>, x: &[f32]) -> Result<Reference, GateError> {
            let mut state = State::new(layer.geom());
            let mut taps: Option<Taps> = None;
            let mut states = vec![(0, state.delta().to_vec(), state.conv().to_vec())];
            for w in MARKS.windows(2) {
                let t = layer.pass_with_taps(&mut state, rows(x, x.len() / TOKENS, w[0], w[1]))?;
                taps = Some(match taps {
                    None => t,
                    Some(mut all) => {
                        for (a, b) in [
                            (&mut all.q, t.q),
                            (&mut all.k, t.k),
                            (&mut all.v, t.v),
                            (&mut all.log_decay, t.log_decay),
                            (&mut all.beta, t.beta),
                            (&mut all.o_delta, t.o_delta),
                            (&mut all.o_normed, t.o_normed),
                            (&mut all.y, t.y),
                        ] {
                            a.extend(b);
                        }
                        all
                    }
                });
                states.push((w[1], state.delta().to_vec(), state.conv().to_vec()));
            }
            Ok(Reference {
                taps: taps.ok_or("no reference pass")?,
                states,
            })
        }

        fn state_at(&self, t: usize) -> Result<(&[f32], &[f32]), GateError> {
            self.states
                .iter()
                .find(|s| s.0 == t)
                .map(|s| (&s.1[..], &s.2[..]))
                .ok_or_else(|| format!("no reference state kept at {t}").into())
        }
    }

    /// The reference's FLA L2 norm (`l2_scaled_into`): `inv = 1 / √(Σx² as f32 + 1e-6)` in f32,
    /// then `x·inv·scale`.
    fn l2_rows(src: &[f32], width: usize, scale: f32) -> Vec<f32> {
        src.chunks_exact(width)
            .flat_map(|row| {
                let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                let inv = 1.0 / (ss as f32 + L2_EPS).sqrt();
                row.iter()
                    .map(move |&v| v * inv * scale)
                    .collect::<Vec<f32>>()
            })
            .collect()
    }

    fn dev(got: &[f32], want: &[f32]) -> f64 {
        if got.len() != want.len() {
            return f64::INFINITY;
        }
        let scale = want.iter().fold(1.0f64, |a, &w| a.max(f64::from(w).abs()));
        let worst = got.iter().zip(want).fold(0.0f64, |a, (&g, &w)| {
            let d = (f64::from(g) - f64::from(w)).abs();
            if d.is_nan() { f64::INFINITY } else { a.max(d) }
        });
        worst / scale
    }

    /// Print one tap's deviation and whether it holds its band.
    fn judge(tag: &str, got: &[f32], want: &[f32], band: f64) -> bool {
        let d = dev(got, want);
        let ok = d <= band;
        println!(
            "gdp-dev {tag}: {:.1} U (band {:.0} U) {}",
            d / U,
            band / U,
            verdict(ok)
        );
        ok
    }

    /// The card's buffers of one sequence: the ring, the state and the lane word, carried from
    /// call to call.
    struct Seq {
        ring: DeviceBuffer<f32>,
        state: DeviceBuffer<f32>,
        lane: DeviceBuffer<u32>,
    }

    impl Seq {
        fn new<A: Arm>(gpu: &Gpu) -> Result<Seq, GateError> {
            let s = gpu.stream();
            Ok(Seq {
                ring: DeviceBuffer::from_host(s, &vec![0.0f32; A::SHAPE.ring_len()])?,
                state: DeviceBuffer::from_host(s, &vec![0.0f32; A::SHAPE.state_len()])?,
                lane: DeviceBuffer::from_host(s, &[0u32])?,
            })
        }

        /// The conv state as the reference keeps it after a call that ended at position `end`:
        /// channel `c`'s last three inputs, oldest first, `age + 3·c`.
        fn conv_state<A: Arm>(&self, gpu: &Gpu, end: usize) -> Result<Vec<f32>, GateError> {
            let ring = self.ring.to_host_vec(gpu.stream())?;
            let ch = A::SHAPE.channels();
            let mut out = vec![0.0f32; ch * 3];
            for c in 0..ch {
                for age in 0..3 {
                    let p = (end + age).checked_sub(3);
                    out[age + 3 * c] = p.map_or(0.0, |p| ring[(p % RING_ROWS) * ch + c]);
                }
            }
            Ok(out)
        }
    }

    /// One call's outputs, read back.
    struct Outs {
        qkv: Vec<f32>,
        beta: Vec<f32>,
        decay: Vec<f32>,
        o: Vec<f32>,
        y: Vec<f32>,
        /// The row states of the call's first `keep` tokens (none at `keep` 0).
        rows: Vec<f32>,
    }

    /// The layer's constant inputs on the card.
    struct Card {
        k: GdpKernels,
        conv_w: DeviceBuffer<f32>,
        dt_bias: DeviceBuffer<f32>,
        ssm_a: DeviceBuffer<f32>,
        gain: DeviceBuffer<f32>,
    }

    /// The two launches over `m` joined rows `x_dev` from position `p0`, on `seq`, with `sink`,
    /// keeping the first `keep` tokens' row states.
    fn launch<A: Arm>(
        gpu: &Gpu,
        card: &Card,
        seq: &mut Seq,
        (x_dev, p0, m, keep): (&DeviceBuffer<f32>, usize, usize, usize),
        sink: bloomery_gpu::FaultSink,
    ) -> Result<Outs, GateError> {
        let s = gpu.stream();
        let pos: Vec<u32> = (p0..p0 + m).map(|p| p as u32).collect();
        let pos = DeviceBuffer::from_host(s, &pos)?;
        let nan = |n: usize| DeviceBuffer::from_host(s, &vec![f32::NAN; n]);
        let (mut qkv, mut beta, mut decay) = (
            nan(m * A::SHAPE.channels())?,
            nan(m * A::SHAPE.betas())?,
            nan(m * A::SHAPE.heads)?,
        );
        let (mut o, mut y) = (
            nan(m * A::SHAPE.out_width())?,
            nan(m * A::SHAPE.out_width())?,
        );
        let mut rows_dev = nan(keep.max(1) * A::SHAPE.state_len())?;
        card.k.enqueue_conv_prep(
            s,
            GdpConvArgs {
                shape: A::SHAPE,
                m,
                x: x_dev,
                pitch: A::SHAPE.row_width(),
                conv_w: &card.conv_w,
                dt_bias: &card.dt_bias,
                ssm_a: &card.ssm_a,
                floor: A::GEOM.decay_floor,
                pos: &pos,
                fault: sink,
                qkv: &mut qkv,
                beta: &mut beta,
                decay: &mut decay,
                ring: &mut seq.ring,
            },
        )?;
        card.k.enqueue_delta(
            s,
            GdpDeltaArgs {
                shape: A::SHAPE,
                m,
                qkv: &qkv,
                beta: &beta,
                decay: &decay,
                x: x_dev,
                pitch: A::SHAPE.row_width(),
                gain: &card.gain,
                eps: A::GEOM.norm_eps,
                lane: &seq.lane,
                lane_at: 0,
                lanes: 1,
                fault: sink,
                o: &mut o,
                y: &mut y,
                state: &mut seq.state,
                keep,
                rows: &mut rows_dev,
            },
        )?;
        s.synchronize()?;
        let mut rows_host = rows_dev.to_host_vec(s)?;
        rows_host.truncate(keep * A::SHAPE.state_len());
        Ok(Outs {
            qkv: qkv.to_host_vec(s)?,
            beta: beta.to_host_vec(s)?,
            decay: decay.to_host_vec(s)?,
            o: o.to_host_vec(s)?,
            y: y.to_host_vec(s)?,
            rows: rows_host,
        })
    }

    /// Rows `t0 .. t1` of a token-major buffer of `width` values a row.
    fn rows(v: &[f32], width: usize, t0: usize, t1: usize) -> &[f32] {
        &v[t0 * width..t1 * width]
    }

    /// Clause 1's comparison of one call over tokens `t0 .. t1` (module doc).
    fn compare<A: Arm>(
        gpu: &Gpu,
        tag: &str,
        (r, seq): (&Reference, &Seq),
        out: &Outs,
        (t0, t1): (usize, usize),
    ) -> Result<bool, GateError> {
        let (heads, steps) = (A::SHAPE.heads, A::SHAPE.steps);
        let (ch, qw, kw) = (A::SHAPE.channels(), heads * 128, heads * steps * 128);
        let m = t1 - t0;
        let pick = |from: usize, width: usize| -> Vec<f32> {
            out.qkv
                .chunks_exact(ch)
                .flat_map(|row| row[from..from + width].iter().copied())
                .collect()
        };
        let q_scale = (128f64).powf(-0.5) as f32;
        let tp = &r.taps;
        let want_q = l2_rows(rows(&tp.q, qw, t0, t1), 128, q_scale);
        let want_k = l2_rows(rows(&tp.k, kw, t0, t1), 128, 1.0);
        let want_decay: Vec<f32> = rows(&tp.log_decay, heads, t0, t1)
            .iter()
            .map(|&g| f64::from(g).exp() as f32)
            .collect();
        // A floored decay is `exp(floor)`, 2e-9 at -20: under every absolute band, so it is held relative to itself.
        let mut floored = 0usize;
        let mut off = 0usize;
        if let Some(floor) = A::GEOM.decay_floor {
            let want = f64::from(floor).exp();
            let g = rows(&tp.log_decay, heads, t0, t1);
            for (_, d) in g.iter().zip(&out.decay).filter(|(g, _)| **g <= floor) {
                floored += 1;
                off += usize::from((f64::from(*d) / want - 1.0).abs() > 1e-5);
            }
        }
        let vw = ch - qw - kw;
        let ow = A::SHAPE.out_width();
        let mut ok = true;
        if A::GEOM.decay_floor.is_some() && t1 - t0 >= 64 {
            ok &= off == 0 && floored > 0;
            println!(
                "gdp-floor [{t0}, {t1}): {floored} of {} decays at the floor, {off} not exp(floor) {}",
                heads * (t1 - t0),
                verdict(off == 0 && floored > 0)
            );
        }
        for (name, got, want, band) in [
            ("q", pick(0, qw), want_q, STAGE_BAND),
            ("k", pick(qw, kw), want_k, STAGE_BAND),
            (
                "v",
                pick(qw + kw, vw),
                rows(&tp.v, vw, t0, t1).to_vec(),
                STAGE_BAND,
            ),
            (
                "beta",
                out.beta.clone(),
                rows(&tp.beta, heads * steps, t0, t1).to_vec(),
                STAGE_BAND,
            ),
            ("decay", out.decay.clone(), want_decay, decay_band(A::A_MAX)),
            (
                "o",
                out.o.clone(),
                rows(&tp.o_delta, ow, t0, t1).to_vec(),
                DELTA_BAND,
            ),
            (
                "y",
                out.y.clone(),
                rows(&tp.o_normed, ow, t0, t1).to_vec(),
                NORMED_BAND,
            ),
        ] {
            ok &= judge(&format!("{tag}.{name} m={m}"), &got, &want, band);
        }
        let (delta, conv) = r.state_at(t1)?;
        let s = seq.state.to_host_vec(gpu.stream())?;
        ok &= judge(&format!("{tag}.state m={m}"), &s, delta, DELTA_BAND);
        let c = seq.conv_state::<A>(gpu, t1)?;
        ok &= judge(&format!("{tag}.conv_state m={m}"), &c, conv, STAGE_BAND);
        Ok(ok)
    }

    /// `a` and `b` bit for bit, printed as one line.
    fn bits(tag: &str, a: &[f32], b: &[f32]) -> bool {
        let differ = a.len() != b.len() || a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits());
        let ok = !differ;
        println!("gdp-bits {tag}: {}", verdict(ok));
        ok
    }

    /// Clauses 1 and 2.
    fn passes<A: Arm>(
        gpu: &Gpu,
        card: &Card,
        r: &Reference,
        proj: &[f32],
    ) -> Result<bool, GateError> {
        let width = A::SHAPE.row_width();
        let upload =
            |t0: usize, t1: usize| DeviceBuffer::from_host(gpu.stream(), rows(proj, width, t0, t1));
        let unl = gpu.unlabelled_sink();
        let mut ok = true;
        let mut whole: Option<(Outs, Vec<f32>, Vec<f32>)> = None;
        for m in [1usize, 4, 64, TOKENS] {
            let mut seq = Seq::new::<A>(gpu)?;
            let x = upload(0, m)?;
            let out = launch::<A>(gpu, card, &mut seq, (&x, 0, m, 0), unl)?;
            ok &= compare::<A>(gpu, "pass", (r, &seq), &out, (0, m))?;
            if m == TOKENS {
                let s = gpu.stream();
                whole = Some((out, seq.state.to_host_vec(s)?, seq.ring.to_host_vec(s)?));
            } else if m == 4 {
                // Four one-token calls chained: the 4-token call bit for bit.
                let mut one = Seq::new::<A>(gpu)?;
                let mut cat = Outs {
                    qkv: vec![],
                    beta: vec![],
                    decay: vec![],
                    o: vec![],
                    y: vec![],
                    rows: vec![],
                };
                let s = gpu.stream();
                // The chain's state after each call: the row states a keeping call must store.
                let mut chain = Vec::new();
                for t in 0..4 {
                    let xt = upload(t, t + 1)?;
                    let o1 = launch::<A>(gpu, card, &mut one, (&xt, t, 1, 0), unl)?;
                    cat.o.extend(o1.o);
                    cat.y.extend(o1.y);
                    chain.extend(one.state.to_host_vec(s)?);
                }
                ok &= bits("steps o", &cat.o, &out.o);
                ok &= bits("steps y", &cat.y, &out.y);
                ok &= bits(
                    "steps state",
                    &one.state.to_host_vec(s)?,
                    &seq.state.to_host_vec(s)?,
                );
                // The same call keeping three row states (a verify of four rows).
                let mut kept = Seq::new::<A>(gpu)?;
                let ko = launch::<A>(gpu, card, &mut kept, (&x, 0, m, 3), unl)?;
                ok &= bits(
                    "rows row states",
                    &ko.rows,
                    &chain[..3 * A::SHAPE.state_len()],
                );
                ok &= bits("rows o", &ko.o, &out.o);
                ok &= bits("rows y", &ko.y, &out.y);
                ok &= bits(
                    "rows state",
                    &kept.state.to_host_vec(s)?,
                    &seq.state.to_host_vec(s)?,
                );
            }
        }
        let (whole, state300, ring300) = whole.ok_or("no 300-token call")?;
        let mut seq = Seq::new::<A>(gpu)?;
        let mut cat = Outs {
            qkv: vec![],
            beta: vec![],
            decay: vec![],
            o: vec![],
            y: vec![],
            rows: vec![],
        };
        let mut t0 = 0;
        for m in [7usize, 100, 1, 192] {
            let x = upload(t0, t0 + m)?;
            let out = launch::<A>(gpu, card, &mut seq, (&x, t0, m, 0), unl)?;
            ok &= compare::<A>(gpu, "split", (r, &seq), &out, (t0, t0 + m))?;
            cat.qkv.extend(out.qkv);
            cat.beta.extend(out.beta);
            cat.decay.extend(out.decay);
            cat.o.extend(out.o);
            cat.y.extend(out.y);
            t0 += m;
        }
        let s = gpu.stream();
        for (name, a, b) in [
            ("qkv", &cat.qkv, &whole.qkv),
            ("beta", &cat.beta, &whole.beta),
            ("decay", &cat.decay, &whole.decay),
            ("o", &cat.o, &whole.o),
            ("y", &cat.y, &whole.y),
        ] {
            ok &= bits(&format!("split {name}"), a, b);
        }
        ok &= bits("split state", &seq.state.to_host_vec(s)?, &state300);
        ok &= bits("split ring", &seq.ring.to_host_vec(s)?, &ring300);
        // Calls too short for the staged recurrence: `gdp_delta` over every token.
        const SHORT: usize = 20;
        const { assert!(SHORT < gdp_bulk::MIN_TOKENS && TOKENS.is_multiple_of(SHORT)) };
        let mut seq = Seq::new::<A>(gpu)?;
        let (mut o, mut y) = (vec![], vec![]);
        for t0 in (0..TOKENS).step_by(SHORT) {
            let x = upload(t0, t0 + SHORT)?;
            let out = launch::<A>(gpu, card, &mut seq, (&x, t0, SHORT, 0), unl)?;
            o.extend(out.o);
            y.extend(out.y);
        }
        ok &= bits("short o", &o, &whole.o);
        ok &= bits("short y", &y, &whole.y);
        ok &= bits("short state", &seq.state.to_host_vec(s)?, &state300);
        Ok(ok)
    }

    /// The tensors of `split` that `keep` names, each whole on card 0 in its BF16 words (the
    /// placed load of `gate_bf16`).
    fn load_placed(gpu: &Gpu, split: &Split) -> Result<Weights, GateError> {
        let model = ModelTensors {
            tensors: split
                .iter_tensors()
                .map(|(_, t)| ModelTensor {
                    name: t.name.clone(),
                    shard: 0,
                    layer: Some(3),
                    role: Role::Attention,
                    ty: t.ty,
                    dims: t.dims.clone(),
                    file_bytes: t.nbytes,
                    gathered_rows: None,
                })
                .collect(),
            layers: 4,
            experts: 0,
            experts_used: 0,
            bf16_words: |_| true,
        };
        let rows = model
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| placement::whole_on_card(i, t, 0, &model))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("rows: {e}"))?;
        Ok(Weights::load_rows(gpu.stream(), split, &model, &rows, 0)?)
    }

    fn bf16_bytes(rows: &[&[f32]]) -> Vec<u8> {
        rows.iter()
            .flat_map(|r| r.iter())
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    /// Clause 3: the layer through the card's own projections (module doc).
    fn sublayer<A: Arm>(
        gpu: &Gpu,
        card: &Card,
        (s, r): (&Synth, &Reference),
        dir: &Path,
    ) -> Result<bool, GateError> {
        let width = A::SHAPE.row_width();
        let out_w = A::SHAPE.out_width();
        let joined = s.joined_rows::<A>();
        let wo_rows: Vec<&[f32]> = s.wo.chunks_exact(out_w).collect();
        let decls = vec![
            (
                W_IN.to_string(),
                vec![A::DIM as u64, width as u64],
                GgmlType::BF16,
                bf16_bytes(&joined),
            ),
            (
                W_OUT.to_string(),
                vec![out_w as u64, A::DIM as u64],
                GgmlType::BF16,
                bf16_bytes(&wo_rows),
            ),
        ];
        let path = dir.join("gdp.gguf");
        write_gguf(&path, &[], &decls)?;
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let w = load_placed(gpu, &split)?;
        site::site(&w, WHAT, W_IN, (width, A::DIM), SiteTy::Bf16)?;
        site::site(&w, WHAT, W_OUT, (A::DIM, out_w), SiteTy::Bf16)?;
        let g32 = Gemm32Kernels::load(gpu.context())?;
        let stream = gpu.stream();
        let unl = gpu.unlabelled_sink();
        let mut seq = Seq::new::<A>(gpu)?;
        let mut got: Vec<f32> = Vec::new();
        let mut t0 = 0;
        for m in [1usize, 1, 1, 1, 1, 1, 1, 1, 4] {
            let x = DeviceBuffer::from_host(stream, rows(&s.x, A::DIM, t0, t0 + m))?;
            let mut proj = DeviceBuffer::from_host(stream, &vec![f32::NAN; m * width])?;
            site::gemv(gpu, &g32, (SiteTy::Bf16, &w, W_IN), &x, m, &mut proj)?;
            let out = launch::<A>(gpu, card, &mut seq, (&proj, t0, m, 0), unl)?;
            let yn = DeviceBuffer::from_host(stream, &out.y)?;
            let mut y = DeviceBuffer::from_host(stream, &vec![f32::NAN; m * A::DIM])?;
            site::gemv(gpu, &g32, (SiteTy::Bf16, &w, W_OUT), &yn, m, &mut y)?;
            stream.synchronize()?;
            got.extend(y.to_host_vec(stream)?);
            t0 += m;
        }
        Ok(judge(
            "sublayer.y 8 steps + 4",
            &got,
            rows(&r.taps.y, A::DIM, 0, t0),
            SUBLAYER_BAND,
        ))
    }

    /// Clause 4: a planted fault, with layer 7's sink (module doc), in a launch of `m` tokens.
    fn faults<A: Arm>(gpu: &Gpu, card: &Card, proj: &[f32], m: usize) -> Result<bool, GateError> {
        const LAYER: u32 = 7;
        let width = A::SHAPE.row_width();
        let sink = gpu.layer_sink(LAYER as usize)?;
        let stream = gpu.stream();
        let (t_bad, h_bad) = (m - 2, 5usize);
        let mut ok = true;
        let gates = A::SHAPE.channels() + A::SHAPE.out_width();
        // The sites each planted value reaches: a NaN decay is the conv's input, its decay the
        // delta's (that head's o from the token on) and that o the gate's mean, so all three
        // raise, the conv's first.
        let reach_decay = [
            FaultSite::LinearConv,
            FaultSite::LinearDelta,
            FaultSite::LinearGate,
        ];
        for (what, at, sites) in [
            (
                "nan decay logit",
                t_bad * width + gates + A::SHAPE.betas() + h_bad,
                &reach_decay[..],
            ),
            (
                "nan z",
                t_bad * width + A::SHAPE.channels() + h_bad * GDP_V + 9,
                &[FaultSite::LinearGate][..],
            ),
            (
                "lane word past the lanes",
                usize::MAX,
                &[FaultSite::DeltaLane][..],
            ),
        ] {
            let before = gpu.take_fault()?;
            let mut x = rows(proj, width, 0, m).to_vec();
            let mut seq = Seq::new::<A>(gpu)?;
            if at == usize::MAX {
                seq.lane = DeviceBuffer::from_host(stream, &[1u32])?;
            } else {
                x[at] = f32::NAN;
            }
            let x_dev = DeviceBuffer::from_host(stream, &x)?;
            let out = launch::<A>(gpu, card, &mut seq, (&x_dev, 0, m, 0), sink)?;
            let word = gpu.take_fault()?;
            let after = gpu.fault()?;
            let hit = match sites[0] {
                FaultSite::LinearConv => out.decay[t_bad * A::SHAPE.heads + h_bad].is_nan(),
                FaultSite::LinearGate => {
                    let row = t_bad * A::SHAPE.out_width() + h_bad * GDP_V;
                    out.y[row..row + GDP_V].iter().all(|v| !v.is_finite())
                }
                _ => true,
            };
            let want = Fault::of_sites(LAYER, sites);
            let pass = before.is_none() && word == Some(want) && after.is_none() && hit;
            println!(
                "gdp-fault m={m} {what}: word {word:?} (want {want:?}), before {before:?}, after {after:?}, \
                 planted value reached {hit} {}",
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// Clause 5: each launcher refusal by name (module doc).
    fn refusals<A: Arm>(gpu: &Gpu, card: &Card, proj: &[f32]) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let width = A::SHAPE.row_width();
        let x = DeviceBuffer::from_host(stream, rows(proj, width, 0, 1))?;
        let mut ok = true;
        let wide = GdpShape {
            v_dim: 128,
            ..A::SHAPE
        };
        // Which launcher owns the check. Only the owners are called, so a refused call launches
        // nothing and leaves the fault word clean.
        #[derive(Clone, Copy, PartialEq)]
        enum Owner {
            Conv,
            Delta,
            Both,
        }
        #[derive(Clone, Copy)]
        struct Refusal {
            what: &'static str,
            shape: GdpShape,
            pitch: usize,
            lanes: usize,
            floor: Option<f32>,
            m: usize,
            keep: usize,
            needle: &'static str,
            owner: Owner,
        }
        // One field differs from a call the launchers take, and that launcher refuses by name.
        let ok_call = Refusal {
            what: "",
            shape: A::SHAPE,
            pitch: width,
            lanes: 1,
            floor: None,
            m: 1,
            keep: 0,
            needle: "",
            owner: Owner::Both,
        };
        let cases = [
            Refusal {
                what: "v_dim 128",
                shape: wide,
                needle: "v_dim=128",
                ..ok_call
            },
            Refusal {
                what: "two lanes",
                lanes: 2,
                needle: "lanes=2",
                owner: Owner::Delta,
                ..ok_call
            },
            Refusal {
                what: "short pitch",
                pitch: width - 1,
                needle: "pitch",
                ..ok_call
            },
            Refusal {
                what: "floor above zero",
                floor: Some(0.5),
                needle: "floor",
                owner: Owner::Conv,
                ..ok_call
            },
            Refusal {
                what: "no token",
                m: 0,
                needle: "m >= 1",
                ..ok_call
            },
            Refusal {
                what: "keep every token",
                keep: 1,
                needle: "keep < m",
                owner: Owner::Delta,
                ..ok_call
            },
        ];
        let before = gpu.take_fault()?;
        for Refusal {
            what,
            shape,
            pitch,
            lanes,
            floor,
            m,
            keep,
            needle,
            owner,
        } in cases
        {
            let mut seq = Seq::new::<A>(gpu)?;
            let nan = |n: usize| DeviceBuffer::from_host(stream, &vec![f32::NAN; n.max(1)]);
            let (mut qkv, mut beta, mut decay) = (
                nan(A::SHAPE.channels())?,
                nan(A::SHAPE.betas())?,
                nan(A::SHAPE.heads)?,
            );
            let (mut o, mut y) = (nan(A::SHAPE.out_width())?, nan(A::SHAPE.out_width())?);
            let mut rows_dev = nan(keep * A::SHAPE.state_len())?;
            let pos = DeviceBuffer::from_host(stream, &[0u32])?;
            let conv = (owner != Owner::Delta).then(|| {
                card.k.enqueue_conv_prep(
                    stream,
                    GdpConvArgs {
                        shape,
                        m,
                        x: &x,
                        pitch,
                        conv_w: &card.conv_w,
                        dt_bias: &card.dt_bias,
                        ssm_a: &card.ssm_a,
                        floor,
                        pos: &pos,
                        fault: gpu.unlabelled_sink(),
                        qkv: &mut qkv,
                        beta: &mut beta,
                        decay: &mut decay,
                        ring: &mut seq.ring,
                    },
                )
            });
            let delta = (owner != Owner::Conv).then(|| {
                card.k.enqueue_delta(
                    stream,
                    GdpDeltaArgs {
                        shape,
                        m,
                        qkv: &qkv,
                        beta: &beta,
                        decay: &decay,
                        x: &x,
                        pitch,
                        gain: &card.gain,
                        eps: A::GEOM.norm_eps,
                        lane: &seq.lane,
                        lane_at: 0,
                        lanes,
                        fault: gpu.unlabelled_sink(),
                        o: &mut o,
                        y: &mut y,
                        state: &mut seq.state,
                        keep,
                        rows: &mut rows_dev,
                    },
                )
            });
            // Every owner called must refuse by name.
            let errs: Vec<String> = [conv, delta]
                .into_iter()
                .flatten()
                .map(|r| r.err().map_or("accepted".to_owned(), |e| e.to_string()))
                .collect();
            let named = errs.iter().all(|e| e.contains(needle));
            println!(
                "gdp-refusal {what}: {} {}",
                errs.join(" | "),
                verdict(named)
            );
            ok &= named;
        }
        stream.synchronize()?;
        let after = gpu.take_fault()?;
        let clean = before.is_none() && after.is_none();
        println!("gdp-refusal fault word clean: {}", verdict(clean));
        Ok(ok && clean)
    }

    /// The passes and the placed sublayer of one release's shape; the Nano's also runs the faults and the refusals, which
    /// no width enters.
    fn arm<A: Arm>(gpu: &Gpu, nano: bool) -> Result<bool, GateError> {
        println!("gdp arm={}", A::NAME);
        let synth = Synth::new::<A>();
        let layer = Layer::new(gdp::check(A::GEOM)?, synth.weights())?;
        let reference = Reference::run(&layer, &synth.x)?;
        let proj = joined_projection::<A>(&synth);
        let stream = gpu.stream();
        let card = Card {
            k: GdpKernels::load(gpu.context())?,
            conv_w: DeviceBuffer::from_host(stream, &synth.conv_w())?,
            dt_bias: DeviceBuffer::from_host(stream, &synth.dt_bias)?,
            ssm_a: DeviceBuffer::from_host(stream, &synth.ssm_a())?,
            gain: DeviceBuffer::from_host(stream, &synth.o_norm)?,
        };
        let mut ok = passes::<A>(gpu, &card, &reference, &proj)?;
        let dir =
            std::env::temp_dir().join(format!("bloomery-gdp-{}-{}", A::NAME, std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let sub = sublayer::<A>(gpu, &card, (&synth, &reference), &dir);
        let cleanup = std::fs::remove_dir_all(&dir).map_err(|e| format!("cleanup: {e}"));
        ok &= sub?;
        cleanup?;
        if nano {
            // The token-major kernels, and the batch's own (`gdp_delta_bulk`, `gdp_norm_bulk`).
            for m in [4, 40] {
                ok &= faults::<A>(gpu, &card, &proj, m)?;
            }
            ok &= refusals::<A>(gpu, &card, &proj)?;
        }
        println!("gdp arm={} {}", A::NAME, verdict(ok));
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        bloomery_levers::at_main(&[])?;
        let gpu = Gpu::new()?;
        println!("gdp device={}", gpu.device_name()?);
        let mut ok = arm::<Nano>(&gpu, true)?;
        ok &= arm::<Flash>(&gpu, false)?;
        ok &= no_local_depot(&[
            "gdp_conv_prep",
            "gdp_delta",
            "gdp_delta_bulk",
            "gdp_norm_bulk",
        ])?;
        println!("gate_mistral5_gdp {}", verdict(ok));
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
}
