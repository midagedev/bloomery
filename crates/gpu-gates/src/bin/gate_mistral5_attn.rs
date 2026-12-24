//! GPU gate for Mistral 5 Nano's `*` sublayer on the card: the 4-head FP8 indexer (`m5_index_key_append`,
//! `m5_indexer_score`, the one `ds41_indexer_topk`) and the sparse MQA attention over the listed rows (16 query heads of 256,
//! one shared K/V head, NoPE, `gqa_flash_seg_mma_256_p16_sel[_q8]`, `gqa_kv_append_256_q8`), at Nano's shapes with the hidden
//! size cut to 64 (the host reference's fixture), nothing read from a model file.
//!
//! The reference is `model::arch::mistral5::attn`, the host layer, run live over the same seeded rows
//! (`attn_fixture`: SplitMix64 weights and inputs, shared with the oracle's fixture `tools/ref/mistral5/attn_fixture.bin`);
//! the oracle's own bytes are read where they pin the card: the index-key rows' digest, the e4m3 codec and the scale table.
//! The card's cache is the engine's default (q8_0 planes, 544 B a position), the host's the exact rows; the host's FP8
//! K/V form (528 B a position, the reference's) is read beside it and printed.
//!
//! Two input modes. `iso`: the projections of every row (`wk`, `wv`, `wq`, the indexer's `wk`, `wq_b` after its LayerNorm,
//! `weights_proj`) are the host's, bit for bit, uploaded as the kernels' inputs, so a score or an output off by more than
//! a rounding point is the new kernels'. `e2e`: the current token's projections run on the card (`ln_rows`, `f32_gemv_mcol`
//! at `wq_b`, `weights_proj`, `wq`, `wo`), the cache rows still the host's projections.
//!
//! 1. `codec`: the card's e4m3 encoder is the oracle's table byte for byte, and its power-of-two scale the oracle's table bit
//!    for bit (through the query path: a head's codes and the folded head weight).
//! 2. `keys`: the index-key rows the card wrote are the host's FP8 rows byte for byte (the fixture's FNV-1a digest, and the
//!    host layer's own), at 1, 64, 2,048 and 3,000 positions.
//! 3. `planes`: every K/V value in the q8_0 planes is within its block's half step of the host value.
//! 4. `step`: one token a launch at the fixture's rows over the full cache (the rule for the attention is the f64 softmax over
//!    the card's own q8_0 rows, f16-staged, on the card's list; the host's exact-K/V and FP8-K/V rows are read beside it). Below the cut (`n_vis <= top_k`) the score pass
//!    writes nothing and the list is every row; above it the scores are the host's within [`SCORE_BAND`], the list a top-k of
//!    the card's own scores (`is_valid_top_k`, exact) and of the host's within the band, on the tie cases the oracle's list
//!    (ties to the lower row); the attention and the output `y` the host's within [`ATTN_BAND`].
//! 5. `pass`: the prompt pass, 256 tokens a launch over the whole case, every compared row's scores, list and attention the
//!    step's bits.
//! 6. `e2e`: the same rows with the token's projections on the card.
//! 7. `faults`: a NaN query raises `PoolSelect`, a NaN key `CacheValue`, a position past the cache `CachePos` (both appends).
//! 8. `f16 planes`: the f16 planes' entry over the same lists (K and V through the f16 cache's append), against the same rule.
//! 9. `flash ...`: clauses 2 to 6 at the Flash's heads (32 query heads, 8 index heads) through
//!    `gqa_flash_seg_mma_256_p16x2_sel_q8` and `m5_indexer_score_h8`.
//! 10. `shape`: the new entries compile with no local depot.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_mistral5_attn", gate::run())
}

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::elem::ElemKernels;
    use bloomery_gpu::flash::FlashKernels;
    use bloomery_gpu::flash_gqa::{
        CachePlanes, FlashGqaKernels, GqaListArgs, GqaSelArgs, HEAD_256, KvAppendQ8Args,
        listed_partials_ms_len, listed_partials_v_len_256,
    };
    use bloomery_gpu::indexer::TopkArgs;
    use bloomery_gpu::indexer_fp8::{
        HEADS_M5, IndexerFp8Kernels, IndexerFp8Scratch, KEY_WORDS_M5, KeyAppendFp8Args,
        ScoreFp8Args,
    };
    use bloomery_gpu::q8f32::{F32GemvMcolArgs, GemvOut, Q8F32Kernels};
    use bloomery_gpu::rope_neox::q8_plane_lens;
    use bloomery_gpu::{DeviceTensor, FaultSite, Gpu};
    use bloomery_gpu_gates::{GateError, checks_failed, no_local_depot, par_map, verdict};
    use cuda_core::DeviceBuffer;
    use gguf::quant::{f32_to_f16_bits, half_to_f32};
    use model::arch::mistral5::attn::{Layer, Row, Shape, is_valid_top_k};
    use model::arch::mistral5::attn_fixture::{
        FxCase, HIDDEN, Owned, SHAPE, SHAPE_FLASH, fixture, gen_x, precision_of,
    };

    const N_HEAD: usize = 16;
    const HD: usize = HEAD_256;
    const NIH: usize = HEADS_M5;
    const NID: usize = 128;
    /// `1 / sqrt(256)`, the attention scale.
    const ATTN_SCALE: f32 = 0.0625;
    /// Tokens a prompt-pass launch carries.
    const CHUNK: usize = 256;
    /// What a buffer the card must not write holds: a NaN with a payload.
    const SENTINEL: u32 = 0x7FC0_DEAD;

    /// The band of an indexer score against the host's, relative to the row's largest score: 2^-20.
    ///
    /// Derived, not fitted. The host forms a head's dot in f64 over exact products and rounds it once; the card's `mma`
    /// accumulates the same exact products (f16 holds every e4m3 code) in f32 over eight k-steps, each step's partial sum
    /// added to the accumulator with the tensor core's alignment truncation: at most 8 · 2^-23 of the largest partial sum, and
    /// the partial sums of a head's dot stay within the dot's own scale on these inputs (a head's 128 products have random
    /// signs). The score is then four products and three adds in f32 against the host's f64: 4 · 2^-24 more. The key scale
    /// and the head weights are powers of two and the same f32 values on both sides. 8 · 2^-23 + 4 · 2^-24 = 1.2e-6 is the
    /// worst case; the typical error is the square root of the count of roundings. 2^-20 = 9.5e-7 is the host oracle's own
    /// score band. A wrong relu, head weight or scale moves a score by 0.1 or more.
    const SCORE_BAND: f64 = 1.0 / 1_048_576.0;
    /// [derived] The band of the attention `[16 · 256]` and of the output `y = wo · attention` against an f64 rule over the
    /// card's own cache rows (the q8_0 planes read back and dequantized, rounded to f16 as the flash stages them, the query
    /// rounded to f16 likewise, the card's list), relative to the row's largest value: 2e-4. What is left between the rule and
    /// the card is the f32 logit and value sums and `ex2.approx` under the f16 staging: the derivation of `gate_hy4_attn`'s and
    /// `gate_ernie55_mla`'s `BAND` (2e-4), the same listed flash body at the same head width: its worst case, the logit's
    /// f32 accumulation (16 `mma` k-steps, each within 2^-23 of the partial sum) on a weight, times the ratio of the
    /// largest value to the output's largest. The measured maxima are three orders under it (attention 5.9e-7, `y` 3.8e-7 in
    /// the `iso` mode, 6.4e-6 and 1.8e-6 with the card's own projections), because the errors of the listed rows average;
    /// the smallest defect this gate must see, one listed row dropped or wrong, moves the output by about 5e-3 (a row's
    /// weight 1/2048 over the output's largest, measured by the `n_sel - 1` FAIL-first). The q8_0 rounding itself is the
    /// `planes` clause's (every value within its block's half step), not this band's. A wrong scale (1/8 for 1/16), a wrong
    /// list or a wrong plane moves the output by 1e-2 or more.
    const ATTN_BAND: f64 = 2e-4;
    /// [measured, then bounded] The net under the card's attention against the host's exact-K/V rows (the engine's q8_0 cache
    /// against the reference's unrounded one): 2^-5. A value is off by at most 4.4e-3 of its block's largest (the half step
    /// of `d = f16(amax / 127)` and the f16 scale's rounding times a code of at most 127: the `planes` clause), the softmax
    /// weights move by the logits' rounding on top, and an output of few rows (no averaging below 64 rows) takes both whole:
    /// the measured worst is 9.1e-3 on attention and 1.4e-2 on `y` at 2 to 64 rows. This catches a gross error (a wrong
    /// list, scale or plane is 0.1 or more); the tight check is [`ATTN_BAND`].
    const EXACT_NET: f64 = 1.0 / 32.0;

    fn clause(name: &str, pass: bool, detail: &str) -> bool {
        println!("{} {name}: {detail}", verdict(pass));
        pass
    }

    // ---------------------------------------------------------------- the host's pieces

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter()
            .zip(b)
            .fold(0.0, |acc, (x, y)| acc + f64::from(*x) * f64::from(*y))
    }

    /// `attn::project`'s rule (a replica: that function is private): f64 accumulate, rounded once.
    fn project(w: &[f32], x: &[f32], out: &mut [f32]) {
        for (o, row) in out.iter_mut().zip(w.chunks_exact(x.len())) {
            *o = dot(row, x) as f32;
        }
    }

    /// `attn::layer_norm`'s rule (a replica): f64 inside, f32 out.
    fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
        let n = x.len() as f64;
        let mean = x.iter().fold(0.0f64, |a, &v| a + f64::from(v)) / n;
        let var = x
            .iter()
            .fold(0.0f64, |a, &v| a + (f64::from(v) - mean).powi(2))
            / n;
        let rstd = 1.0 / (var + f64::from(eps)).sqrt();
        for (((o, &v), &w), &b) in out.iter_mut().zip(x).zip(weight).zip(bias) {
            *o = ((f64::from(v) - mean) * rstd * f64::from(w) + f64::from(b)) as f32;
        }
    }

    fn fnv1a64(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// `max|got - want| / max|want|` (`max|got - want|` where the reference is all zero).
    fn max_rel(got: &[f32], want: &[f32]) -> f64 {
        let scale = want.iter().fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
        // `f64::max` drops a NaN, so a value with no distance is infinitely far.
        let diff = got.iter().zip(want).fold(0.0f64, |m, (g, w)| {
            let d = (f64::from(*g) - f64::from(*w)).abs();
            if d.is_nan() { f64::INFINITY } else { m.max(d) }
        });
        if scale == 0.0 { diff } else { diff / scale }
    }

    /// One case's seeded rows and the host's projections of each at `shape`'s heads, `[n][..]` row-major.
    struct Data {
        shape: Shape,
        n: usize,
        x: Vec<f32>,
        owned: Owned,
        ikey: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        qi: Vec<f32>,
        wi: Vec<f32>,
        qa: Vec<f32>,
    }

    fn build(case: &FxCase, shape: Shape) -> Data {
        let x = gen_x(case.kind, case.n, case.period);
        let owned = Owned::generate_at(shape, case.kind == 2);
        let eps = SHAPE.index_norm_eps;
        let per = par_map(case.n, |t| {
            let xr = &x[t * HIDDEN..(t + 1) * HIDDEN];
            let mut ikey = vec![0.0f32; NID];
            project(&owned.iwk, xr, &mut ikey);
            let mut k = vec![0.0f32; HD];
            project(&owned.wk, xr, &mut k);
            let mut v = vec![0.0f32; HD];
            project(&owned.wv, xr, &mut v);
            let mut q_in = vec![0.0f32; HIDDEN];
            layer_norm(xr, &owned.q_nw, &owned.q_nb, eps, &mut q_in);
            let mut qi = vec![0.0f32; shape.index_heads * NID];
            project(&owned.wq_b, &q_in, &mut qi);
            let mut wi = vec![0.0f32; shape.index_heads];
            project(&owned.wp, xr, &mut wi);
            let mut qa = vec![0.0f32; shape.n_heads * HD];
            project(&owned.wq, xr, &mut qa);
            (ikey, k, v, qi, wi, qa)
        });
        let mut d = Data {
            shape,
            n: case.n,
            x,
            owned,
            ikey: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            qi: Vec::new(),
            wi: Vec::new(),
            qa: Vec::new(),
        };
        for (ikey, k, v, qi, wi, qa) in per {
            d.ikey.extend(ikey);
            d.k.extend(k);
            d.v.extend(v);
            d.qi.extend(qi);
            d.wi.extend(wi);
            d.qa.extend(qa);
        }
        d
    }

    // ---------------------------------------------------------------- the card's pieces

    struct Kern {
        /// The heads the indexer's kernels were loaded for, and the attention's.
        shape: Shape,
        ix: IndexerFp8Kernels,
        fl: FlashGqaKernels,
        q8: Q8F32Kernels,
        elem: ElemKernels,
        /// The f16 cache's append (`kv_append`).
        f16: FlashKernels,
    }

    impl Kern {
        fn load(gpu: &Gpu, shape: Shape) -> Result<Kern, GateError> {
            Ok(Kern {
                shape,
                ix: IndexerFp8Kernels::load(gpu.context(), shape.index_heads, NID)?,
                fl: FlashGqaKernels::load(gpu.context())?,
                q8: Q8F32Kernels::load(gpu.context(), gpu.fault_word())?,
                elem: ElemKernels::load(gpu.context(), gpu.fault_word())?,
                f16: FlashKernels::load(gpu.context())?,
            })
        }

        /// What the clauses of this shape's cases are named under: nothing at the Nano's.
        fn arm(&self) -> &'static str {
            if self.shape == SHAPE { "" } else { "flash " }
        }
    }

    /// One layer's cache on the card for `ctx` rows.
    struct State {
        ctx: usize,
        keys: DeviceBuffer<u32>,
        kq: DeviceBuffer<u32>,
        kd: DeviceBuffer<u16>,
        vq: DeviceBuffer<u32>,
        vd: DeviceBuffer<u16>,
        /// The cache's K and V rows `[ctx][256]` as the flash stages them (q8_0 dequantized, rounded to f16), filled by
        /// [`cache_rows`] from the planes read back.
        kdq: Vec<f32>,
        vdq: Vec<f32>,
    }

    impl State {
        fn new(gpu: &Gpu, ctx: usize) -> Result<State, GateError> {
            let stream = gpu.stream();
            let (q_len, d_len) = q8_plane_lens(HD, 1, ctx);
            Ok(State {
                ctx,
                keys: DeviceBuffer::zeroed(stream, ctx * KEY_WORDS_M5)?,
                kq: DeviceBuffer::zeroed(stream, q_len)?,
                kd: DeviceBuffer::zeroed(stream, d_len)?,
                vq: DeviceBuffer::zeroed(stream, q_len)?,
                vd: DeviceBuffer::zeroed(stream, d_len)?,
                kdq: Vec::new(),
                vdq: Vec::new(),
            })
        }
    }

    /// Append rows `t0 .. t0 + m` of `d` (index keys, K and V), one launch each.
    fn append(
        gpu: &Gpu,
        kn: &Kern,
        st: &mut State,
        d: &Data,
        t0: usize,
        m: usize,
    ) -> Result<(), GateError> {
        let stream = gpu.stream();
        let p = precision_of(true, false);
        let ikey = DeviceBuffer::from_host(stream, &d.ikey[t0 * NID..(t0 + m) * NID])?;
        let gain = DeviceBuffer::from_host(stream, &d.owned.k_nw)?;
        let bias = DeviceBuffer::from_host(stream, &d.owned.k_nb)?;
        let pos: Vec<u32> = (t0..t0 + m).map(|t| t as u32).collect();
        let pos = DeviceBuffer::from_host(stream, &pos)?;
        kn.ix.enqueue_key_append(
            stream,
            KeyAppendFp8Args {
                x: &ikey,
                gain: &gain,
                bias: &bias,
                pos: &pos,
                eps: SHAPE.index_norm_eps,
                amax_floor: p.floors.index_k_amax,
                ctx: st.ctx,
                m,
                fault: gpu.unlabelled_sink(),
                rows: &mut st.keys,
            },
        )?;
        let k = DeviceBuffer::from_host(stream, &d.k[t0 * HD..(t0 + m) * HD])?;
        let v = DeviceBuffer::from_host(stream, &d.v[t0 * HD..(t0 + m) * HD])?;
        kn.fl.enqueue_kv_append_256_q8(
            stream,
            KvAppendQ8Args {
                k: &k,
                v: &v,
                pos: &pos,
                ctx: st.ctx,
                m,
                fault: gpu.unlabelled_sink(),
                kq: &mut st.kq,
                kd: &mut st.kd,
                vq: &mut st.vq,
                vd: &mut st.vd,
            },
        )?;
        stream.synchronize()?;
        Ok(())
    }

    /// The projections a launch reads, on the card: the indexer's query `[m][4][128]`, its head weights `[m][4]` and the
    /// attention's query `[m][16][256]`.
    struct Inputs {
        q: DeviceBuffer<f32>,
        w: DeviceBuffer<f32>,
        qa: DeviceBuffer<f32>,
    }

    fn host_inputs(gpu: &Gpu, d: &Data, t0: usize, m: usize) -> Result<Inputs, GateError> {
        let stream = gpu.stream();
        let (nh, nih) = (d.shape.n_heads, d.shape.index_heads);
        Ok(Inputs {
            q: DeviceBuffer::from_host(stream, &d.qi[t0 * nih * NID..(t0 + m) * nih * NID])?,
            w: DeviceBuffer::from_host(stream, &d.wi[t0 * nih..(t0 + m) * nih])?,
            qa: DeviceBuffer::from_host(stream, &d.qa[t0 * nh * HD..(t0 + m) * nh * HD])?,
        })
    }

    /// The cache planes a launch reads: the engine's q8_0 planes of the state, or f16 rows `[ctx][256]` (K, V).
    #[derive(Clone, Copy)]
    enum Planes<'a> {
        Q8,
        F16(&'a DeviceBuffer<u16>, &'a DeviceBuffer<u16>),
    }

    /// What a launch gave, read back: `m` tokens' scores `[m][ctx]`, lists `[m][width]` and attention `[m][16 · 256]`.
    struct Run {
        width: usize,
        /// The histogram is zero again after the score and top-k pair.
        hist_zero: bool,
        scores: Vec<f32>,
        list: Vec<u32>,
        attn: Vec<f32>,
    }

    /// The score, top-k and attention passes for tokens `t0 .. t0 + m` (token `t` sees `t + 1` rows) at `top_k`, the scale
    /// `scale` (the gate's FAIL-first lever), on an indexer scratch of `m + spare` tokens (a body's scratch is sized for its
    /// longest pass and serves every shorter one).
    #[allow(
        clippy::too_many_arguments,
        reason = "gate helper: one argument per launch parameter (rust-quality R8)"
    )]
    fn launch(
        gpu: &Gpu,
        kn: &Kern,
        st: &State,
        inp: &Inputs,
        t0: usize,
        m: usize,
        top_k: usize,
        scale: f32,
        planes: Planes<'_>,
        spare: usize,
    ) -> Result<Run, GateError> {
        let stream = gpu.stream();
        let n = st.ctx;
        let width = top_k.next_multiple_of(64);
        let mut ints: Vec<u32> = (0..m).map(|i| (t0 + i + 1) as u32).collect();
        let n_sel: Vec<u32> = ints.iter().map(|&v| v.min(top_k as u32)).collect();
        ints.push(top_k as u32);
        let ints = DeviceBuffer::from_host(stream, &ints)?;
        let n_sel = DeviceBuffer::from_host(stream, &n_sel)?;
        let mut scratch = IndexerFp8Scratch::new(stream, kn.shape.index_heads, m + spare, n)?;
        scratch.scores =
            DeviceBuffer::from_host(stream, &vec![f32::from_bits(SENTINEL); (m + spare) * n])?;
        kn.ix.enqueue_score(
            stream,
            ScoreFp8Args {
                q: &inp.q,
                w: &inp.w,
                ints: &ints,
                n_vis_at: 0,
                top_k_at: m,
                keys: &st.keys,
                rows: n,
                tokens: m,
                q_amax_floor: precision_of(true, false).floors.index_q_amax,
                stride: width,
                fault: gpu.unlabelled_sink(),
                scratch: &mut scratch,
            },
        )?;
        let mut list = DeviceBuffer::from_host(stream, &vec![u32::MAX; m * width])?;
        kn.ix.enqueue_topk(
            stream,
            TopkArgs {
                ints: &ints,
                n_vis_at: 0,
                top_k_at: m,
                scores: &scratch.scores,
                tokens: m,
                rows: n,
                stride: width,
                hist: &mut scratch.hist,
                list: &mut list,
            },
        )?;
        let mut y = DeviceBuffer::<f32>::zeroed(stream, m * kn.shape.n_heads * HD)?;
        let mut part_v = DeviceBuffer::<f32>::zeroed(
            stream,
            listed_partials_v_len_256(m, kn.shape.n_heads, width),
        )?;
        let mut part_ms = DeviceBuffer::<f32>::zeroed(
            stream,
            listed_partials_ms_len(m, kn.shape.n_heads, width),
        )?;
        kn.fl.enqueue_pass_256_p16_sel(
            stream,
            GqaSelArgs {
                attn: GqaListArgs {
                    q: &inp.qa,
                    kv: match planes {
                        Planes::Q8 => CachePlanes::Q8 {
                            kq: &st.kq,
                            kd: &st.kd,
                            vq: &st.vq,
                            vd: &st.vd,
                        },
                        Planes::F16(kc, vc) => CachePlanes::F16 { kc, vc },
                    },
                    list: &list,
                    n_sel: &n_sel,
                    width,
                    scale,
                    n_kv: 1,
                    ctx: n,
                    m,
                    fault: gpu.unlabelled_sink(),
                    y: &mut y,
                },
                part_v: &mut part_v,
                part_ms: &mut part_ms,
                gate: None,
            },
            kn.shape.n_heads,
        )?;
        stream.synchronize()?;
        let hist_zero = scratch.hist.to_host_vec(stream)?.iter().all(|&h| h == 0);
        Ok(Run {
            width,
            hist_zero,
            scores: scratch.scores.to_host_vec(stream)?,
            list: list.to_host_vec(stream)?,
            attn: y.to_host_vec(stream)?,
        })
    }

    fn fault_clean(gpu: &Gpu, what: &str) -> Result<bool, GateError> {
        let f = gpu.take_fault()?;
        Ok(clause(
            &format!("{what} no_fault"),
            f.is_none(),
            &format!("{f:?}"),
        ))
    }

    // ---------------------------------------------------------------- the comparisons

    #[derive(Default)]
    struct Stats {
        score: f64,
        attn: f64,
        y: f64,
        fp8_kv: f64,
        exact: f64,
        same_list: usize,
        rows: usize,
    }

    /// Rows `list` is a top-`k` of `host_scores` within `tol`: every listed row's score at least the k-th largest minus
    /// `tol`, every other row's at most the k-th plus `tol`, strictly ascending and inside `0 .. n_vis`.
    fn list_vs_host(list: &[u32], host_scores: &[f32], k: usize, tol: f64) -> Result<(), String> {
        if list.len() != k {
            return Err(format!("{} entries, want {k}", list.len()));
        }
        if !list.windows(2).all(|w| w[0] < w[1]) {
            return Err("not strictly ascending".into());
        }
        if list
            .last()
            .is_some_and(|&r| r as usize >= host_scores.len())
        {
            return Err("a row past the visible".into());
        }
        let mut sorted: Vec<f32> = host_scores.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let kth = f64::from(sorted[k - 1]);
        let mut picked = vec![false; host_scores.len()];
        for &r in list {
            picked[r as usize] = true;
        }
        for (r, &s) in host_scores.iter().enumerate() {
            let s = f64::from(s);
            if picked[r] && s < kth - tol {
                return Err(format!(
                    "row {r} listed with host score {s:e}, k-th {kth:e}"
                ));
            }
            if !picked[r] && s > kth + tol {
                return Err(format!(
                    "row {r} missing with host score {s:e}, k-th {kth:e}"
                ));
            }
        }
        Ok(())
    }

    /// `x` rounded to f16 and back: a value as the flash stages it.
    fn f16r(x: f32) -> f32 {
        half_to_f32(f32_to_f16_bits(x))
    }

    /// The attention of the 16 heads of `q` (f16-rounded, as the flash stages the query) over the cache rows `list` of
    /// `k` and `v` (`[rows][256]`, the card's staged values), scale 1/16, in f64: softmax over the listed rows, then the
    /// weighted sum of V.
    fn attend_ref(q: &[f32], list: &[u32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; q.len()];
        let mut p = vec![0.0f64; list.len()];
        let mut acc = vec![0.0f64; HD];
        for h in 0..q.len() / HD {
            let qh: Vec<f64> = q[h * HD..(h + 1) * HD]
                .iter()
                .map(|&e| f64::from(f16r(e)))
                .collect();
            for (pj, &j) in p.iter_mut().zip(list) {
                let kr = &k[j as usize * HD..(j as usize + 1) * HD];
                *pj = qh
                    .iter()
                    .zip(kr)
                    .fold(0.0, |a, (x, y)| a + x * f64::from(*y))
                    * 0.0625; // 1/16, written out: the kernel's scale is the gate's FAIL-first lever
            }
            let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for pj in &mut p {
                *pj = (*pj - max).exp();
                sum += *pj;
            }
            acc.fill(0.0);
            for (pj, &j) in p.iter().zip(list) {
                let vr = &v[j as usize * HD..(j as usize + 1) * HD];
                for (a, x) in acc.iter_mut().zip(vr) {
                    *a += pj * f64::from(*x);
                }
            }
            for (o, a) in out[h * HD..(h + 1) * HD].iter_mut().zip(&acc) {
                *o = (a / sum) as f32;
            }
        }
        out
    }

    /// What `check_row` compares a token against besides the host's rows.
    struct Refs<'a> {
        /// The host layer with exact K/V, and with the reference's FP8 K/V rows.
        exact: &'a Row,
        fp8_kv: &'a Row,
        /// The oracle's list where the fixture holds one for this row and rounding (a tie case at the production cut).
        oracle: Option<&'a [u32]>,
        /// A tie case: the card's list is the host's, ties to the lower row.
        ties: bool,
    }

    /// One token's card result against the host's row. `scored` is whether this token's `n_vis` is past `top_k`.
    #[allow(
        clippy::too_many_arguments,
        reason = "gate helper: one argument per launch parameter (rust-quality R8)"
    )]
    fn check_row(
        tag: &str,
        top_k: usize,
        pos: usize,
        n: usize,
        r: &Run,
        i: usize,
        refs: &Refs<'_>,
        d: &Data,
        state: &State,
        st: &mut Stats,
    ) -> bool {
        let host = refs.exact;
        let n_vis = pos + 1;
        let mut ok = clause(
            &format!("{tag} pos {pos} histogram"),
            r.hist_zero,
            "zero again after the score and top-k pair",
        );
        let scores = &r.scores[i * n..(i + 1) * n];
        let list = &r.list[i * r.width..(i + 1) * r.width];
        let scored = n_vis > top_k;
        if scored {
            let card = &scores[..n_vis];
            let rel = max_rel(card, &host.scores);
            st.score = st.score.max(rel);
            ok &= clause(
                &format!("{tag} pos {pos} scores"),
                rel <= SCORE_BAND && card.iter().all(|s| s.is_finite()),
                &format!("max_rel {rel:.3e} (band {SCORE_BAND:.1e})"),
            );
            let picked = &list[..top_k];
            let own = is_valid_top_k(card, picked, top_k);
            let tol = SCORE_BAND
                * host
                    .scores
                    .iter()
                    .fold(0.0f64, |m, v| m.max(f64::from(v.abs())));
            let vs_host = list_vs_host(picked, &host.scores, top_k, tol);
            ok &= clause(
                &format!("{tag} pos {pos} list"),
                own && vs_host.is_ok(),
                &format!(
                    "valid top-{top_k} of the card's scores {own}, of the host's within {tol:.1e}: {:?}",
                    vs_host.err()
                ),
            );
            if picked == host.list.as_slice() {
                st.same_list += 1;
            }
            if refs.ties {
                ok &= clause(
                    &format!("{tag} pos {pos} list ties"),
                    picked == host.list.as_slice() && refs.oracle.is_none_or(|w| picked == w),
                    "the host's list, ties to the lower row, and the oracle's where it has one",
                );
            }
        } else {
            let untouched = scores.iter().all(|s| s.to_bits() == SENTINEL);
            let ident = list[..n_vis]
                .iter()
                .enumerate()
                .all(|(j, &r)| r as usize == j);
            ok &= clause(
                &format!("{tag} pos {pos} below the cut"),
                untouched && ident && host.list.len() == n_vis,
                &format!("scores untouched {untouched}, list the identity {ident}"),
            );
            st.same_list += 1;
        }
        st.rows += 1;
        let attn = &r.attn[i * d.shape.n_heads * HD..(i + 1) * d.shape.n_heads * HD];
        let k = top_k.min(n_vis);
        let card_list = &list[..k];
        let want = attend_ref(
            &d.qa[pos * d.shape.n_heads * HD..(pos + 1) * d.shape.n_heads * HD],
            card_list,
            &state.kdq,
            &state.vdq,
        );
        let rel = max_rel(attn, &want);
        st.attn = st.attn.max(rel);
        ok &= clause(
            &format!("{tag} pos {pos} attention"),
            rel <= ATTN_BAND && attn.iter().all(|v| v.is_finite()),
            &format!("max_rel {rel:.3e} (band {ATTN_BAND:.1e})"),
        );
        let (mut y, mut y_want) = (vec![0.0f32; HIDDEN], vec![0.0f32; HIDDEN]);
        project(&d.owned.wo, attn, &mut y);
        project(&d.owned.wo, &want, &mut y_want);
        let rel_y = max_rel(&y, &y_want);
        st.y = st.y.max(rel_y);
        ok &= clause(
            &format!("{tag} pos {pos} y"),
            rel_y <= ATTN_BAND,
            &format!("max_rel {rel_y:.3e} (band {ATTN_BAND:.1e})"),
        );
        let (net_a, net_y) = (max_rel(attn, &host.attention), max_rel(&y, &host.y));
        st.exact = st.exact.max(net_a).max(net_y);
        ok &= clause(
            &format!("{tag} pos {pos} vs exact K/V"),
            net_a <= EXACT_NET && net_y <= EXACT_NET,
            &format!("attention {net_a:.3e}, y {net_y:.3e} (net {EXACT_NET:.1e})"),
        );
        st.fp8_kv = st.fp8_kv.max(max_rel(attn, &refs.fp8_kv.attention));
        ok
    }

    // ---------------------------------------------------------------- the clauses

    /// Clause 1: the e4m3 encoder and the scale rule, through the query path.
    fn codec(gpu: &Gpu, kn: &Kern) -> Result<bool, GateError> {
        let fx = fixture();
        let pairs: Vec<(f32, u8)> = fx
            .codec
            .iter()
            .copied()
            .filter(|(v, _)| v.is_finite() && v.abs() <= 448.0)
            .collect();
        let mut ok = true;
        // Heads of one 448 (scale 1) and 127 table values.
        let heads = pairs.len().div_ceil(127);
        let tokens = heads.div_ceil(NIH);
        let mut q = vec![0.0f32; tokens * NIH * NID];
        for (h, chunk) in pairs.chunks(127).enumerate() {
            q[h * NID] = 448.0;
            for (j, (v, _)) in chunk.iter().enumerate() {
                q[h * NID + 1 + j] = *v;
            }
        }
        let ws = kn.ix.scale();
        let (codes, _) = score_heads(gpu, kn, &q, tokens)?;
        let mut bad = 0usize;
        for (h, chunk) in pairs.chunks(127).enumerate() {
            let head = &codes[h * 32..(h + 1) * 32];
            let byte = |dim: usize| (head[dim / 4] >> (8 * (dim % 4))) as u8;
            if byte(0) != 0x7E {
                bad += 1;
            }
            for (j, (v, c)) in chunk.iter().enumerate() {
                if byte(1 + j) != *c {
                    bad += 1;
                    if bad <= 4 {
                        println!("  value {v:e}: card {:#04x}, oracle {c:#04x}", byte(1 + j));
                    }
                }
            }
        }
        ok &= clause(
            "codec e4m3",
            bad == 0,
            &format!("{} oracle pairs, {bad} codes differ", pairs.len()),
        );
        // The scale: a head holding one value `amax`, weight 1: the folded weight is `(1 · scale) · weights_scale`.
        let scales: Vec<(f32, f32)> = fx
            .scales
            .iter()
            .copied()
            .filter(|(a, _)| a.is_finite())
            .collect();
        let tokens = scales.len().div_ceil(NIH);
        let mut q = vec![0.0f32; tokens * NIH * NID];
        for (h, (amax, _)) in scales.iter().enumerate() {
            q[h * NID] = *amax;
        }
        let (_, w_out_s) = score_heads(gpu, kn, &q, tokens)?;
        let wrong = scales
            .iter()
            .enumerate()
            .filter(|(h, (_, s))| w_out_s[*h].to_bits() != ((1.0f32 * *s) * ws).to_bits())
            .count();
        ok &= clause(
            "codec scale",
            wrong == 0,
            &format!("{} oracle pairs, {wrong} scales differ", scales.len()),
        );
        ok &= fault_clean(gpu, "codec")?;
        Ok(ok)
    }

    /// Run the score pass over `tokens` tokens of query `q` (`[tokens][4][128]`), head weights 1, two keys of scale 0 and
    /// `top_k` 1 (so every token scores): the query codes `[tokens · 4][32]` and the folded head weights.
    fn score_heads(
        gpu: &Gpu,
        kn: &Kern,
        q: &[f32],
        tokens: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), GateError> {
        let stream = gpu.stream();
        let q = DeviceBuffer::from_host(stream, q)?;
        let w = DeviceBuffer::from_host(stream, &vec![1.0f32; tokens * NIH])?;
        let mut ints = vec![2u32; tokens];
        ints.push(1);
        let ints = DeviceBuffer::from_host(stream, &ints)?;
        let keys = DeviceBuffer::<u32>::zeroed(stream, 2 * KEY_WORDS_M5)?;
        let mut scratch = IndexerFp8Scratch::new(stream, NIH, tokens, 2)?;
        kn.ix.enqueue_score(
            stream,
            ScoreFp8Args {
                q: &q,
                w: &w,
                ints: &ints,
                n_vis_at: 0,
                top_k_at: tokens,
                keys: &keys,
                rows: 2,
                tokens,
                q_amax_floor: 0.0,
                stride: 64,
                fault: gpu.unlabelled_sink(),
                scratch: &mut scratch,
            },
        )?;
        stream.synchronize()?;
        Ok((
            scratch.q_codes.to_host_vec(stream)?,
            scratch.w.to_host_vec(stream)?,
        ))
    }

    /// Clause 2 and 3: the cache the card wrote against the host's.
    fn cache_rows(
        gpu: &Gpu,
        st: &mut State,
        d: &Data,
        case: &FxCase,
        host_digest: Option<u64>,
        tag: &str,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        let words = st.keys.to_host_vec(stream)?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let digest = fnv1a64(&bytes[..d.n * 4 * KEY_WORDS_M5]);
        let want = case
            .combos
            .iter()
            .find(|c| c.indexer_fp8)
            .map(|c| c.index_digest);
        ok &= clause(
            &format!("{tag} keys digest"),
            host_digest == Some(digest) && want.is_none_or(|w| w == digest),
            &format!("card {digest:#018x}, host {host_digest:x?}, oracle {want:x?}"),
        );
        let kq = st.kq.to_host_vec(stream)?;
        let kd = st.kd.to_host_vec(stream)?;
        let vq = st.vq.to_host_vec(stream)?;
        let vd = st.vd.to_host_vec(stream)?;
        let mut worst = 0.0f64;
        let mut bad = 0usize;
        let mut staged = [vec![0.0f32; d.n * HD], vec![0.0f32; d.n * HD]];
        for (side, (src, q, dd)) in [(&d.k, &kq, &kd), (&d.v, &vq, &vd)].into_iter().enumerate() {
            for row in 0..d.n {
                for b in 0..HD / 32 {
                    let vals = &src[row * HD + b * 32..row * HD + (b + 1) * 32];
                    let amax = vals.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let scale = half_to_f32(dd[row * (HD / 32) + b]);
                    let bound = f64::from(amax) * (1.0 / 254.0 + 1.0 / 2048.0) * 1.0001;
                    for (j, &x) in vals.iter().enumerate() {
                        let at = row * HD + b * 32 + j;
                        let code = (q[at / 4] >> (8 * (at % 4))) as u8 as i8;
                        let err = (f64::from(x) - f64::from(code) * f64::from(scale)).abs();
                        staged[side][at] = f16r(f32::from(code) * scale);
                        if amax > 0.0 {
                            worst = worst.max(err / f64::from(amax));
                        }
                        if err > bound {
                            bad += 1;
                        }
                    }
                }
            }
        }
        let [kdq, vdq] = staged;
        (st.kdq, st.vdq) = (kdq, vdq);
        ok &= clause(
            &format!("{tag} planes"),
            bad == 0,
            &format!(
                "{bad} values past their block's half step, worst {worst:.3e} of the block's largest"
            ),
        );
        Ok(ok)
    }

    /// The compared positions of a case at `top_k`: the fixture's rows (every row of a case of at most 64).
    fn positions(case: &FxCase) -> Vec<usize> {
        if case.n <= 64 {
            return (0..case.n).collect();
        }
        // The rows are the same in every rounding of a case; one without an FP8 indexer (zero3000) has only the other.
        let combo = case
            .combos
            .iter()
            .find(|c| c.indexer_fp8)
            .or(case.combos.first());
        combo
            .map(|c| c.rows.iter().map(|r| r.pos).collect())
            .unwrap_or_default()
    }

    /// Clauses 4, 5 and 6 for one case: the variants of `top_k`.
    fn case_clauses(
        gpu: &Gpu,
        kn: &Kern,
        case: &FxCase,
        top_ks: &[usize],
        st_total: &mut Stats,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        let d = build(case, kn.shape);
        let n = d.n;
        let mut state = State::new(gpu, n)?;
        for t0 in (0..n).step_by(1024) {
            append(gpu, kn, &mut state, &d, t0, 1024.min(n - t0))?;
        }
        ok &= fault_clean(gpu, &format!("{}{} append", kn.arm(), case.name))?;
        let host_digest = {
            let layer = Layer::full(
                kn.shape,
                d.owned.weights(),
                d.owned.indexer(),
                precision_of(true, false),
            )?;
            let mut cache = layer.new_cache();
            layer.append(&mut cache, &d.x)?;
            cache.index_digest()
        };
        ok &= cache_rows(
            gpu,
            &mut state,
            &d,
            case,
            host_digest,
            &format!("{}{}", kn.arm(), case.name),
        )?;
        let pos = positions(case);
        let exact: Vec<(usize, Vec<u32>)> = case
            .combos
            .iter()
            .find(|c| c.indexer_fp8)
            .map(|c| {
                c.rows
                    .iter()
                    .filter(|r| !r.list.is_empty() && case.kind != 0)
                    .map(|r| (r.pos, r.list.clone()))
                    .collect()
            })
            .unwrap_or_default();
        for &top_k in top_ks {
            let tag = format!("{}{}/k{top_k}", kn.arm(), case.name);
            let shape = Shape { top_k, ..kn.shape };
            let build_layer = |fp8_kv: bool| {
                Layer::full(
                    shape,
                    d.owned.weights(),
                    d.owned.indexer(),
                    precision_of(true, fp8_kv),
                )
            };
            let (l_exact, l_fp8) = (build_layer(false)?, build_layer(true)?);
            let (mut c_exact, mut c_fp8) = (l_exact.new_cache(), l_fp8.new_cache());
            l_exact.append(&mut c_exact, &d.x)?;
            l_fp8.append(&mut c_fp8, &d.x)?;
            let host: Vec<(Row, Row)> = pos
                .iter()
                .map(|&p| -> Result<(Row, Row), GateError> {
                    let xr = &d.x[p * HIDDEN..(p + 1) * HIDDEN];
                    Ok((
                        l_exact.row(&c_exact, p, xr, None)?,
                        l_fp8.row(&c_fp8, p, xr, None)?,
                    ))
                })
                .collect::<Result<Vec<_>, GateError>>()?;
            // The step form: one token a launch.
            let mut step = Vec::new();
            let mut stats = Stats::default();
            for (i, &p) in pos.iter().enumerate() {
                let inp = host_inputs(gpu, &d, p, 1)?;
                let r = launch(
                    gpu,
                    kn,
                    &state,
                    &inp,
                    p,
                    1,
                    top_k,
                    ATTN_SCALE,
                    Planes::Q8,
                    0,
                )?;
                let oracle = exact
                    .iter()
                    .find(|(q, _)| *q == p && top_k == SHAPE.top_k && kn.shape == SHAPE)
                    .map(|(_, l)| l.as_slice());
                let refs = Refs {
                    exact: &host[i].0,
                    fp8_kv: &host[i].1,
                    oracle,
                    ties: case.kind != 0,
                };
                ok &= check_row(
                    &format!("{tag} step"),
                    top_k,
                    p,
                    n,
                    &r,
                    0,
                    &refs,
                    &d,
                    &state,
                    &mut stats,
                );
                step.push(r);
            }
            ok &= fault_clean(gpu, &format!("{tag} step"))?;
            println!(
                "info {tag} step: max scores {:.3e}, attention {:.3e}, y {:.3e}; vs the host's exact K/V {:.3e} and FP8 K/V rows {:.3e}; lists equal to the host's {}/{}",
                stats.score,
                stats.attn,
                stats.y,
                stats.exact,
                stats.fp8_kv,
                stats.same_list,
                stats.rows
            );
            st_total.score = st_total.score.max(stats.score);
            st_total.attn = st_total.attn.max(stats.attn);
            st_total.y = st_total.y.max(stats.y);
            st_total.fp8_kv = st_total.fp8_kv.max(stats.fp8_kv);
            st_total.exact = st_total.exact.max(stats.exact);
            // The prompt pass: CHUNK tokens a launch over the whole case.
            let mut same = true;
            let mut bound_seen = false;
            for c0 in (0..n).step_by(CHUNK) {
                let m = CHUNK.min(n - c0);
                if !pos.iter().any(|&p| (c0..c0 + m).contains(&p)) {
                    continue;
                }
                let inp = host_inputs(gpu, &d, c0, m)?;
                let r = launch(
                    gpu,
                    kn,
                    &state,
                    &inp,
                    c0,
                    m,
                    top_k,
                    ATTN_SCALE,
                    Planes::Q8,
                    0,
                )?;
                same &= r.hist_zero;
                if c0 + m > top_k && !bound_seen {
                    bound_seen = true;
                    ok &= bound_clauses(gpu, kn, (&state, &inp), (c0, m, top_k), &r, &tag)?;
                }
                for (i, &p) in pos.iter().enumerate() {
                    if !(c0..c0 + m).contains(&p) {
                        continue;
                    }
                    let (a, s) = (&r, &step[i]);
                    let row = p - c0;
                    let k = top_k.min(p + 1);
                    same &= a.attn[row * kn.shape.n_heads * HD..(row + 1) * kn.shape.n_heads * HD]
                        == s.attn[..kn.shape.n_heads * HD]
                        && a.list[row * a.width..row * a.width + k] == s.list[..k]
                        && a.scores[row * n..row * n + p + 1]
                            .iter()
                            .zip(&s.scores[..p + 1])
                            .all(|(x, y)| x.to_bits() == y.to_bits());
                }
            }
            ok &= clause(
                &format!("{tag} pass"),
                same,
                "every compared row's scores, list and attention are the step's bits",
            );
            ok &= fault_clean(gpu, &format!("{tag} pass"))?;
        }
        Ok(ok)
    }

    /// Clause 6: the token's own projections on the card, at the fixture's rows of a case past the cut.
    fn e2e(gpu: &Gpu, kn: &Kern, case: &FxCase) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        let d = build(case, kn.shape);
        let n = d.n;
        let mut state = State::new(gpu, n)?;
        for t0 in (0..n).step_by(1024) {
            append(gpu, kn, &mut state, &d, t0, 1024.min(n - t0))?;
        }
        let top_k = kn.shape.top_k;
        let layer = Layer::full(
            kn.shape,
            d.owned.weights(),
            d.owned.indexer(),
            precision_of(true, false),
        )?;
        let mut cache = layer.new_cache();
        layer.append(&mut cache, &d.x)?;
        ok &= cache_rows(
            gpu,
            &mut state,
            &d,
            case,
            cache.index_digest(),
            &format!("{}{} e2e", kn.arm(), case.name),
        )?;
        let w = &d.owned;
        let up =
            |data: &[f32], rows: usize, cols: usize| DeviceTensor::upload(stream, data, rows, cols);
        let (wq_b, wp, wq, wo) = (
            up(&w.wq_b, kn.shape.index_heads * NID, HIDDEN)?,
            up(&w.wp, kn.shape.index_heads, HIDDEN)?,
            up(&w.wq, kn.shape.n_heads * HD, HIDDEN)?,
            up(&w.wo, HIDDEN, kn.shape.n_heads * HD)?,
        );
        let (qn_w, qn_b) = (
            DeviceBuffer::from_host(stream, &w.q_nw)?,
            DeviceBuffer::from_host(stream, &w.q_nb)?,
        );
        let mut stats = Stats::default();
        let mut y_worst = 0.0f64;
        for p in positions(case) {
            let x = DeviceBuffer::from_host(stream, &d.x[p * HIDDEN..(p + 1) * HIDDEN])?;
            let mut q_in = DeviceBuffer::<f32>::zeroed(stream, HIDDEN)?;
            kn.elem.enqueue_ln_rows(
                stream,
                &x,
                &qn_w,
                &qn_b,
                kn.shape.index_norm_eps,
                HIDDEN,
                1,
                gpu.unlabelled_sink(),
                &mut q_in,
            )?;
            let mut inp = Inputs {
                q: DeviceBuffer::zeroed(stream, kn.shape.index_heads * NID)?,
                w: DeviceBuffer::zeroed(stream, kn.shape.index_heads)?,
                qa: DeviceBuffer::zeroed(stream, kn.shape.n_heads * HD)?,
            };
            for (wt, xin, y) in [
                (&wq_b, &q_in, &mut inp.q),
                (&wp, &x, &mut inp.w),
                (&wq, &x, &mut inp.qa),
            ] {
                kn.q8.enqueue_f32_gemv_mcol(
                    stream,
                    F32GemvMcolArgs {
                        w: wt,
                        x: xin,
                        m: 1,
                        out: GemvOut::TokenMajor,
                        y,
                    },
                )?;
            }
            let r = launch(
                gpu,
                kn,
                &state,
                &inp,
                p,
                1,
                top_k,
                ATTN_SCALE,
                Planes::Q8,
                0,
            )?;
            let host = layer.row(&cache, p, &d.x[p * HIDDEN..(p + 1) * HIDDEN], None)?;
            let n_vis = p + 1;
            let attn = &r.attn[..kn.shape.n_heads * HD];
            let want = attend_ref(
                &d.qa[p * kn.shape.n_heads * HD..(p + 1) * kn.shape.n_heads * HD],
                &r.list[..top_k.min(n_vis)],
                &state.kdq,
                &state.vdq,
            );
            let rel = max_rel(attn, &want);
            stats.attn = stats.attn.max(rel);
            let attn_dev = DeviceBuffer::from_host(stream, attn)?;
            let mut y = DeviceBuffer::<f32>::zeroed(stream, HIDDEN)?;
            kn.q8.enqueue_f32_gemv_mcol(
                stream,
                F32GemvMcolArgs {
                    w: &wo,
                    x: &attn_dev,
                    m: 1,
                    out: GemvOut::TokenMajor,
                    y: &mut y,
                },
            )?;
            stream.synchronize()?;
            let y = y.to_host_vec(stream)?;
            let mut y_want = vec![0.0f32; HIDDEN];
            project(&w.wo, &want, &mut y_want);
            let rel_y = max_rel(&y, &y_want);
            y_worst = y_worst.max(rel_y);
            let net = max_rel(attn, &host.attention).max(max_rel(&y, &host.y));
            stats.exact = stats.exact.max(net);
            let mut line =
                format!("pos {p}: attention {rel:.3e}, y {rel_y:.3e}, vs exact K/V {net:.3e}");
            let mut pass = rel <= ATTN_BAND && rel_y <= ATTN_BAND && net <= EXACT_NET;
            if n_vis > top_k {
                let card = &r.scores[..n_vis];
                let s_rel = max_rel(card, &host.scores);
                stats.score = stats.score.max(s_rel);
                let own = is_valid_top_k(card, &r.list[..top_k], top_k);
                let same = r.list[..top_k] == host.list[..];
                line.push_str(&format!(
                    ", scores {s_rel:.3e}, own top-k {own}, host's list {same}"
                ));
                pass &= own;
            }
            ok &= clause(&format!("{}{} e2e {line}", kn.arm(), case.name), pass, "");
        }
        println!(
            "info {}{} e2e: max attention {:.3e}, y {:.3e}, vs exact K/V {:.3e}, scores {:.3e}",
            kn.arm(),
            case.name,
            stats.attn,
            y_worst,
            stats.exact,
            stats.score
        );
        ok &= fault_clean(gpu, &format!("{}{} e2e", kn.arm(), case.name))?;
        Ok(ok)
    }

    /// Clause 8: the f16 planes' entry (`gqa_flash_seg_mma_256_p16_sel`) over the same lists: K and V appended by the f16
    /// cache's append, the attention against the f64 rule over the f16 rows, within [`ATTN_BAND`].
    /// Two clauses on the first prompt-pass launch whose last rows see more rows than `top_k` (the cut binds): the launch on
    /// an indexer scratch of more tokens than it runs (`IndexerFp8Kernels::enqueue_score` takes one: a body sizes its scratch
    /// for its longest pass) gives the exact-size launch's scores, list and attention bit for bit, and the histogram zero
    /// again; and the FAIL-first of an off-by-one top-k: the same launch at `top_k - 1`, judged at `top_k` as the step
    /// clauses judge it (`is_valid_top_k` over the card's own scores), is not a valid list at the last row.
    fn bound_clauses(
        gpu: &Gpu,
        kn: &Kern,
        (state, inp): (&State, &Inputs),
        (c0, m, top_k): (usize, usize, usize),
        exact: &Run,
        tag: &str,
    ) -> Result<bool, GateError> {
        let n = state.ctx;
        let wide = launch(gpu, kn, state, inp, c0, m, top_k, ATTN_SCALE, Planes::Q8, 5)?;
        let same = wide.hist_zero
            && wide.list == exact.list
            && wide.attn == exact.attn
            && wide.scores[..m * n]
                .iter()
                .zip(&exact.scores)
                .all(|(x, y)| x.to_bits() == y.to_bits());
        let mut ok = clause(
            &format!("{tag} oversized scratch"),
            same,
            &format!(
                "{m} tokens on a scratch of {}: the exact scratch's bits",
                m + 5
            ),
        );
        let short = launch(
            gpu,
            kn,
            state,
            inp,
            c0,
            m,
            top_k - 1,
            ATTN_SCALE,
            Planes::Q8,
            0,
        )?;
        let row = m - 1;
        let n_vis = c0 + row + 1;
        let card = &short.scores[row * n..row * n + n_vis];
        let picked = &short.list[row * short.width..row * short.width + top_k];
        let valid = is_valid_top_k(card, picked, top_k);
        ok &= clause(
            &format!("{tag} failfirst top-k off by one"),
            !valid,
            &format!(
                "a launch at top_k {} judged at {top_k} over {n_vis} rows: valid {valid} (must be red)",
                top_k - 1
            ),
        );
        ok &= fault_clean(gpu, &format!("{tag} bound clauses"))?;
        Ok(ok)
    }

    fn f16_planes(gpu: &Gpu, kn: &Kern, case: &FxCase, top_k: usize) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        let d = build(case, SHAPE);
        let n = d.n;
        let mut state = State::new(gpu, n)?;
        for t0 in (0..n).step_by(1024) {
            append(gpu, kn, &mut state, &d, t0, 1024.min(n - t0))?;
        }
        let mut cache = [
            DeviceTensor::<u16>::zeroed(stream, n, HD)?,
            DeviceTensor::<u16>::zeroed(stream, n, HD)?,
        ];
        for (src, c) in [&d.k, &d.v].into_iter().zip(cache.iter_mut()) {
            for t0 in (0..n).step_by(1024) {
                let m = 1024.min(n - t0);
                let rows = DeviceBuffer::from_host(stream, &src[t0 * HD..(t0 + m) * HD])?;
                kn.f16.enqueue_kv_append(stream, &rows, c, m, t0 as u32)?;
            }
        }
        stream.synchronize()?;
        let (k16, v16): (Vec<f32>, Vec<f32>) = (
            d.k.iter().map(|&x| f16r(x)).collect(),
            d.v.iter().map(|&x| f16r(x)).collect(),
        );
        let mut worst = 0.0f64;
        for p in positions(case) {
            let inp = host_inputs(gpu, &d, p, 1)?;
            let r = launch(
                gpu,
                kn,
                &state,
                &inp,
                p,
                1,
                top_k,
                ATTN_SCALE,
                Planes::F16(cache[0].buf(), cache[1].buf()),
                0,
            )?;
            let k = top_k.min(p + 1);
            let want = attend_ref(
                &d.qa[p * N_HEAD * HD..(p + 1) * N_HEAD * HD],
                &r.list[..k],
                &k16,
                &v16,
            );
            let rel = max_rel(&r.attn[..N_HEAD * HD], &want);
            worst = worst.max(rel);
            ok &= clause(
                &format!("{}/k{top_k} f16 planes pos {p} attention", case.name),
                rel <= ATTN_BAND && r.hist_zero,
                &format!("max_rel {rel:.3e} (band {ATTN_BAND:.1e})"),
            );
        }
        println!(
            "info {}/k{top_k} f16 planes: max attention {worst:.3e}",
            case.name
        );
        ok &= fault_clean(gpu, &format!("{} f16 planes", case.name))?;
        Ok(ok)
    }

    /// Clause 7: the faults.
    fn faults(gpu: &Gpu, kn: &Kern) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = true;
        let case = fixture().case("n64");
        let d = build(case, SHAPE);
        let mut state = State::new(gpu, d.n)?;
        append(gpu, kn, &mut state, &d, 0, d.n)?;
        ok &= fault_clean(gpu, "faults setup")?;
        // A NaN in the query: PoolSelect.
        let mut inp = host_inputs(gpu, &d, 40, 1)?;
        let mut q = d.qi[40 * NIH * NID..41 * NIH * NID].to_vec();
        q[3] = f32::NAN;
        inp.q = DeviceBuffer::from_host(stream, &q)?;
        launch(gpu, kn, &state, &inp, 40, 1, 16, ATTN_SCALE, Planes::Q8, 0)?;
        let f = gpu.take_fault()?;
        ok &= clause(
            "fault NaN query",
            f.as_ref()
                .is_some_and(|f| f.sites & (1 << FaultSite::PoolSelect as u32) != 0),
            &format!("{f:?}"),
        );
        // A NaN in the index key: CacheValue (the row is stored as NaN-scaled zeros).
        let mut ikey = d.ikey[..NID].to_vec();
        ikey[7] = f32::NAN;
        let (xk, gain, bias, pos) = (
            DeviceBuffer::from_host(stream, &ikey)?,
            DeviceBuffer::from_host(stream, &d.owned.k_nw)?,
            DeviceBuffer::from_host(stream, &d.owned.k_nb)?,
            DeviceBuffer::from_host(stream, &[5u32])?,
        );
        let mut scratch_keys = DeviceBuffer::<u32>::zeroed(stream, d.n * KEY_WORDS_M5)?;
        let args =
            |x: &DeviceBuffer<f32>, pos: &DeviceBuffer<u32>, rows: &mut DeviceBuffer<u32>| {
                kn.ix.enqueue_key_append(
                    stream,
                    KeyAppendFp8Args {
                        x,
                        gain: &gain,
                        bias: &bias,
                        pos,
                        eps: SHAPE.index_norm_eps,
                        amax_floor: 0.0,
                        ctx: d.n,
                        m: 1,
                        fault: gpu.unlabelled_sink(),
                        rows,
                    },
                )
            };
        args(&xk, &pos, &mut scratch_keys)?;
        stream.synchronize()?;
        let f = gpu.take_fault()?;
        ok &= clause(
            "fault NaN key",
            f.as_ref()
                .is_some_and(|f| f.sites & (1 << FaultSite::CacheValue as u32) != 0),
            &format!("{f:?}"),
        );
        // A position past the cache: CachePos from the index key and the K/V appends.
        let past = DeviceBuffer::from_host(stream, &[d.n as u32])?;
        args(&xk, &past, &mut scratch_keys)?;
        stream.synchronize()?;
        let f = gpu.take_fault()?;
        ok &= clause(
            "fault key past the cache",
            f.as_ref()
                .is_some_and(|f| f.sites & (1 << FaultSite::CachePos as u32) != 0),
            &format!("{f:?}"),
        );
        let (k, v) = (
            DeviceBuffer::from_host(stream, &d.k[..HD])?,
            DeviceBuffer::from_host(stream, &d.v[..HD])?,
        );
        kn.fl.enqueue_kv_append_256_q8(
            stream,
            KvAppendQ8Args {
                k: &k,
                v: &v,
                pos: &past,
                ctx: d.n,
                m: 1,
                fault: gpu.unlabelled_sink(),
                kq: &mut state.kq,
                kd: &mut state.kd,
                vq: &mut state.vq,
                vd: &mut state.vd,
            },
        )?;
        stream.synchronize()?;
        let f = gpu.take_fault()?;
        ok &= clause(
            "fault K/V past the cache",
            f.as_ref()
                .is_some_and(|f| f.sites & (1 << FaultSite::CachePos as u32) != 0),
            &format!("{f:?}"),
        );
        Ok(ok)
    }

    pub fn run_gate() -> Result<bool, GateError> {
        let gpu = Gpu::new()?;
        let kn = Kern::load(&gpu, SHAPE)?;
        let fx = fixture();
        let mut ok = true;
        ok &= codec(&gpu, &kn)?;
        let mut total = Stats::default();
        // Below the cut with the production `top_k`, and past it with a cut the case's size reaches.
        for (name, top_ks) in [
            ("n1", vec![2048usize]),
            ("n64", vec![2048, 16]),
            ("n2048", vec![2048, 1024]),
            ("n3000", vec![2048]),
            ("dup3000", vec![2048]),
            ("zero3000", vec![2048]),
        ] {
            ok &= case_clauses(&gpu, &kn, fx.case(name), &top_ks, &mut total)?;
        }
        println!(
            "info measured maxima: scores {:.3e} (band {SCORE_BAND:.1e}), attention {:.3e}, y {:.3e} (band {ATTN_BAND:.1e}); against the host's exact K/V {:.3e} (net {EXACT_NET:.1e}), FP8 K/V rows {:.3e}",
            total.score, total.attn, total.y, total.exact, total.fp8_kv
        );
        ok &= e2e(&gpu, &kn, fx.case("n3000"))?;
        ok &= f16_planes(&gpu, &kn, fx.case("n64"), 16)?;
        ok &= f16_planes(&gpu, &kn, fx.case("n3000"), SHAPE.top_k)?;
        ok &= faults(&gpu, &kn)?;
        // The Flash's heads (32 of 256, 8 index heads) over the same rows: two packs a key head, and the B tile's
        // eight columns live. The oracle's fixture lists are the Nano's, so its lists are held to the host's scores.
        let flash = Kern::load(&gpu, SHAPE_FLASH)?;
        let mut total = Stats::default();
        for (name, top_ks) in [
            ("n64", vec![2048usize, 16]),
            ("n3000", vec![2048]),
            ("zero3000", vec![2048]),
        ] {
            ok &= case_clauses(&gpu, &flash, fx.case(name), &top_ks, &mut total)?;
        }
        println!(
            "info flash measured maxima: scores {:.3e}, attention {:.3e}, y {:.3e}; against the host's exact K/V {:.3e}",
            total.score, total.attn, total.y, total.exact
        );
        ok &= e2e(&gpu, &flash, fx.case("n3000"))?;
        ok &= no_local_depot(&[
            "m5_index_key_append",
            "m5_indexer_score",
            "m5_indexer_score_h8",
            "gqa_flash_seg_mma_256_p16_sel",
            "gqa_flash_seg_mma_256_p16_sel_q8",
            "gqa_flash_seg_mma_256_p16x2_sel_q8",
            "gqa_kv_append_256_q8",
        ])?;
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        if run_gate()? {
            Ok(())
        } else {
            Err(checks_failed())
        }
    }
}
