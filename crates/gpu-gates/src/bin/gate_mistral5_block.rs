//! GPU gate for Mistral 5's card blocks (`crates/gpu-mistral5`) against the host reference
//! (`model::arch::mistral5`): the wide residual's boundaries, the keyed sigmoid router at 512
//! experts and the top 10 (`route_body::sigmoid_keyed_512_10`), the latent routed experts through
//! the common relu² card leg with the clamped square (`card_leg::Relu2Leg::enqueue_clamped`), the
//! slots' join with the routed norm, the shared expert and the dense sublayer, around a stand-in
//! mixer (an F32 projection by name).
//!
//! The weights are seeded here and written to a temporary GGUF of ~19 MB (removed once resident):
//! a three-block stack — block 0 dense (`-`), block 1 latent MoE (`E`), block 2 no FFN — at
//! card-legal widths shaped like Nano's (dim 512, latent 128, expert width 256, shared 256, dense
//! 512; 512 experts and the top 10, the router instance's), the experts MXFP4 in the file's blocks,
//! the shared expert and the dense FFN MXFP8, the latent projections and the mixers BF16 (resident
//! widened to F32), the router F32. The experts' and the FFNs' first projections are scaled so their
//! hidden rows reach the clamp (rms ~8 against the scale 16), or a missing clamp would hide under
//! the bands. Two configurations: Nano's (bf16 streams, the bias in score space) and Flash's (f32
//! streams, the bias in logit space); passes of m = 1, 4 and 64 tokens each.
//!
//! Every stage is checked on the card's own input to it (teacher-forced), so each clause holds one
//! launch's rounding points:
//! - `front_streams`, `mixer_in`, `shortcut`, `back_streams`, `ffn_in`, `readout_streams`,
//!   `readout`: the wide boundary against `WideSpec::write` and `read_normed`, BIT FOR BIT (the
//!   factors are resolved on the host by the reference's own arithmetic, every step after them
//!   is correctly rounded on both sides; only the f64 sum order of the norm differs, which the
//!   narrowing to f32 absorbs except on an exact tie);
//! - `router_logits`, `latent`, `mixer`, `routed`: F32 products against f64 dots ([`F32_SITE`]);
//! - `picks`: the card's ids EQUAL `moe::route` on the card's own logits, weights within
//!   [`W_BAND`]; a row whose keys tie within [`TIE_SIG`] is named and counted (at most
//!   [`MAX_TIES`] a pass);
//! - `experts`: every slot's down row against `w2 · clamped_relu2(w1 · latent)` within [`EXPERTS`]
//!   (the leg's two q8 activations);
//! - `join_sum`, `join_norm`: the slots' weighted sum and the routed norm, BIT FOR BIT;
//! - `shared`, `dense`: the clamped FFNs within [`GEMV_SITE`] up to eight tokens and [`MMA_SITE`]
//!   past them (the E4M3 MMA's activation operands);
//! - `block_*`: `block::block_step` from the card's block-start streams, the whole block in f64
//!   with its own picks, against the card's streams after the block's last write and its routed,
//!   shared and dense rows ([`BLOCK`]); the host's picks EQUAL the card's except on rows whose
//!   host keys tie within twice the row's own key difference between the sides (named, counted,
//!   at most [`MAX_TIES`] a pass, excluded from the block clauses);
//! - `step_is_batch`: every tap of token 0 in the m = 1 pass equals the m = 4 pass's, bit for bit;
//! - `handoff`: the routed branch's inputs are complete after the front — the latent rows, the ids
//!   and the weights read right after it equal what the join reads, and a second m = 4 pass whose
//!   `E` block runs another mixer leaves them and the routed output bit for bit unchanged while
//!   its shared expert's output moves;
//! - `flash_noshortcut_m<rows>_*`: block 1 without its shortcut (the Flash's next-token block): its routed inputs refused before
//!   the back, and read off the FFN's normed row after it; the block-start row must be red against them;
//! - `wide_<dim>_m<rows>_<precision>`: the boundary at Nano's and Flash's widths (3072, 5632) with
//!   three streams, a write with the extra update and two reads, bit for bit; at 3072 up to eight
//!   rows run a lane form (`wide::LANE_ROWS`) and twelve the 256-thread form. `_noextra` writes the one
//!   update, `_noreadb` takes the one read and must leave the second's rows as they were, `_neither`
//!   both, and `_start` starts every stream from its token's row; `wide_3072_s1_…` is the draft
//!   block's one stream: the blocks above are 512 wide, so these are the lane forms' clauses;
//! - `hosted_join_m<rows>`: the placed join at Nano's latent width (768) over a mix of card and host
//!   slots, the sum and the normed row bit for bit, in its lane form (four rows) and its 256-thread
//!   form (twelve); `card_join_m<rows>` the same of a join with every slot on the card;
//! - `draft_pack_m<rows>`: the draft's input pack in lanes (`wide::WideKernels::enqueue_pack`): both
//!   rows' norms bit for bit, over rows of unlike sizes so that neither half's scale serves the other;
//! - `step_router_<space>_<draw>`: the step's router (`route::RouteKernels`) against the common entry's
//!   one-token launch, logits, scores, ids and weights bit for bit, on routers with equal rows (the
//!   tie rule decides ids at the tenth place), and its refusal of a key that is not finite;
//! - `clamp_rows_flush`: the clamped square's rows entry stores no subnormal (a square below
//!   `2^-126` is 0, the prompt GEMM replays a column holding one on its exact owner) and every
//!   other value the engine's rule, bit for bit.
//!
//! Every band below states its derivation; the measured maxima are printed per class at the end.

#[cfg(feature = "mistral5")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(feature = "mistral5")]
mod gate {
    use bloomery_gpu::joined::Joins;
    use bloomery_gpu::route_body::sigmoid_keyed_512_10::BiasSpace as CardSpace;
    use bloomery_gpu::weights::Weights;
    use bloomery_gpu::{DeviceTensor, Gpu};
    use bloomery_gpu_gates::{GateError, GateRng, checks_failed, verdict};
    use bloomery_gpu_mistral5::block::{
        BlockIn, FfnIn, FfnSites, MixCx, Mixer, MoeSites, Program, ReaderIn, WriterIn,
    };
    use bloomery_gpu_mistral5::moe::{MoeSpec as CardMoe, N_EXPERT, N_USED};
    use bloomery_gpu_mistral5::wide::{Coef, Read, WideKernels, WideSpec as CardWide, Write};
    use cuda_core::DeviceBuffer;
    use gguf::quant::{bf16_bits_to_f32, dequant_row, fp32_to_bf16_bits};
    use gguf::write::{Layout, TensorDecl, Writer as GgufWriter};
    use gguf::{GgmlType, Split, TensorInfo};
    use model::arch::mistral5::block::{
        BlockSpec, BlockWeights, FfnKind, FfnPart, MoeFfn, block_step,
    };
    use model::arch::mistral5::moe::{
        BiasSpace, FfnWeights, MoeSpec, Picks, RoutedWeights, clamped_relu2, ffn, route,
    };
    use model::arch::mistral5::wide::{
        Precision, Reader, WideSpec, Writer, keep_factor, read_factor, write_factor,
    };
    use model::placement::accepts;
    use std::collections::BTreeMap;

    pub const NAME: &str = "gate_mistral5_block";

    /// The stack's widths (module doc).
    const D: usize = 512;
    const S: usize = 3;
    const L: usize = 128;
    const F: usize = 256;
    const SH: usize = 256;
    const R: usize = 512;
    const CAP: usize = 64;
    const PASSES: [usize; 3] = [1, 4, 64];
    const ROUTED_SCALE: f32 = 3.16;
    const CLAMP: f32 = 16.0;
    const EPS: f32 = 1e-5;
    const MAX_FORGET: f32 = 0.1;

    /// An F32 product against the f64 dot: f32_gemv's lane sums of `k / 32` FMAs and a 5-level
    /// tree bound the error by `γ_(k/32+5) · Σ|w·x|` with `γ_n ≈ n · 2^-24`; at k = 512 that is
    /// 21 · 6e-8 · Σ|w·x|, and for these random rows `Σ|w·x| / max|y|` stays under ~20, so 2.5e-5
    /// [derived]. Normalized error: `max|card - host| / max|host|` over the clause's rows.
    /// Measured on the 5090 (2026-12-18): 1.47e-7 at most.
    const F32_SITE: f32 = 3e-5;
    /// The router's weights: the card's sigmoid and the f64-guarded sum against the host's f32 sum,
    /// a few ulps each [derived: ≤ 8 ulps of 2^-24 relative = 5e-7], relative per weight.
    /// Measured on the 5090 (2026-12-18): 1.97e-7 at most.
    const W_BAND: f32 = 2e-6;
    /// Keys closer than this may order differently between the card's sigmoid and the host's
    /// (≤ 2 ulps at values ≤ 1.5 = 3.6e-7 each) [derived].
    const TIE_SIG: f32 = 1e-6;
    /// Tie rows a pass may name before the picks clause is red.
    const MAX_TIES: usize = 3;
    /// The expert leg: the latent and the clamped square each quantized to q8 in 32-value blocks
    /// (a step of `amax / 127`, uniform error of `step / √12`): ~0.6 % of a row's rms per stage
    /// for Gaussian blocks (`amax / rms` ≈ 2.5), ~1.2 % for the skewed squares (≈ 5); through the
    /// dots and the square ~1.6 % rms, ~4σ at the maximum over 64 · 10 · 128 values, over
    /// `max / rms` ≈ 3.5: ~2 % [derived]. Measured on the 5090 (2026-12-18): 9.02e-3 at most.
    const EXPERTS: f32 = 4e-2;
    /// An MXFP8 site up to eight tokens: E4M3 weights against f32 activations, f32 sums (the
    /// [`F32_SITE`] bound) and the card's tanh against the host's (≤ 2 ulps), squared: 1e-5 [derived].
    /// Measured on the 5090 (2026-12-18): 2.25e-7 at most.
    const GEMV_SITE: f32 = 1e-4;
    /// An MXFP8 site past eight tokens: the E4M3 MMA reads its activations as 16-bit operands
    /// (2^-9 relative each), twice, the square doubling the first: ~3e-3 rms, ~4σ at the maximum
    /// over 64 · 512 values over `max / rms` ≈ 3.5: ~4e-3 [derived]. Measured on the 5090
    /// (2026-12-18): 2.89e-3 at most.
    const MMA_SITE: f32 = 1.5e-2;
    /// A whole block from its start: the largest stage band it holds (the experts' through the
    /// write's factor ≤ 2 into streams of at least the update's size) [derived: 2 · EXPERTS].
    /// Measured on the 5090 (2026-12-18): 1.02e-2 at most (the block clauses, both precisions).
    const BLOCK: f32 = 8e-2;
    /// The bf16 streams' floor: a stage difference may flip one rounding, one bf16 ulp (2^-8 of
    /// the value, at most of the maximum) [derived].
    const BF16_FLOOR: f32 = 1.0 / 128.0;

    /// The tensors of the stack, by name.
    fn mix_name(b: usize) -> String {
        format!("blk.{b}.mix")
    }
    const MIX_B: &str = "blk.1.mix_b";
    const DENSE: [&str; 2] = ["blk.0.ffn_w1", "blk.0.ffn_w2"];
    const GATE: &str = "blk.1.gate";
    const DOWN_PROJ: &str = "blk.1.down_proj";
    const EXPS: [&str; 2] = ["blk.1.ffn_up_exps", "blk.1.ffn_down_exps"];
    const UP_PROJ: &str = "blk.1.up_proj";
    const SHARED: [&str; 2] = ["blk.1.shexp_w1", "blk.1.shexp_w2"];

    /// One block's small vectors (every block carries all; the stack's shape picks the used).
    struct Vecs {
        attn_read: Vec<f32>,
        attn_norm: Vec<f32>,
        attn_write: Vec<f32>,
        attn_keep: Vec<f32>,
        ffn_read: Vec<f32>,
        ffn_norm: Vec<f32>,
        ffn_write: Vec<f32>,
        ffn_keep: Vec<f32>,
        short_read: Vec<f32>,
        short_norm: Vec<f32>,
    }

    /// The host's f32 copies of every seeded value.
    struct Host {
        mix: Vec<Vec<f32>>,
        mix_b: Vec<f32>,
        dense: [Vec<f32>; 2],
        gate: Vec<f32>,
        bias: Vec<f32>,
        down_proj: Vec<f32>,
        w1: Vec<f32>,
        w2: Vec<f32>,
        rnorm: Vec<f32>,
        up_proj: Vec<f32>,
        shared: [Vec<f32>; 2],
        vecs: Vec<Vecs>,
        readout: Vec<f32>,
        final_norm: Vec<f32>,
        embed: Vec<f32>,
    }

    /// A seeded tensor: its header entry, its bytes, the host's values.
    struct Seeded {
        decl: TensorDecl,
        bytes: Vec<u8>,
    }

    fn decl(name: &str, ty: GgmlType, dims: &[usize], bytes: &[u8]) -> TensorDecl {
        TensorDecl {
            name: name.to_owned(),
            dims: dims.iter().map(|&d| d as u64).collect(),
            type_id: ty.as_u32(),
            nbytes: bytes.len() as u64,
        }
    }

    fn uni(rng: &mut GateRng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| rng.uni(lo, hi)).collect()
    }

    fn bf16(v: f32) -> f32 {
        bf16_bits_to_f32(fp32_to_bf16_bits(v))
    }

    /// `n` values in `±amp`, bf16-representable: the bytes and the values.
    fn bf16_tensor(rng: &mut GateRng, n: usize, amp: f32) -> (Vec<u8>, Vec<f32>) {
        let bits: Vec<u16> = (0..n)
            .map(|_| fp32_to_bf16_bits(rng.uni(-amp, amp)))
            .collect();
        let bytes = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        (bytes, bits.into_iter().map(bf16_bits_to_f32).collect())
    }

    /// `n` (a multiple of 32) MXFP8 values: each block the scale `2^(e - 127)` and E4M3 codes of
    /// exponent field 5..=8 (magnitudes 0.25 to 3.75), random signs and mantissas.
    fn mxfp8_tensor(rng: &mut GateRng, n: usize, e: u8) -> Result<(Vec<u8>, Vec<f32>), GateError> {
        let mut bytes = Vec::with_capacity(n / 32 * 33);
        for _ in 0..n / 32 {
            bytes.push(e);
            for _ in 0..32 {
                let sign = (rng.below(2) as u8) << 7;
                let exp = (5 + rng.below(4) as u8) << 3;
                bytes.push(sign | exp | rng.below(8) as u8);
            }
        }
        let mut vals = vec![0f32; n];
        dequant_row(GgmlType::MXFP8, &bytes, &mut vals)?;
        Ok((bytes, vals))
    }

    /// `n` (a multiple of 32) MXFP4 values: each block the scale byte `e` and random codes.
    fn mxfp4_tensor(rng: &mut GateRng, n: usize, e: u8) -> Result<(Vec<u8>, Vec<f32>), GateError> {
        let mut bytes = Vec::with_capacity(n / 32 * 17);
        for _ in 0..n / 32 {
            bytes.push(e);
            for _ in 0..16 {
                bytes.push(rng.below(256) as u8);
            }
        }
        let mut vals = vec![0f32; n];
        dequant_row(GgmlType::MXFP4, &bytes, &mut vals)?;
        Ok((bytes, vals))
    }

    /// The seeded stack: the host's values and the file's tensors.
    fn seed() -> Result<(Host, Vec<Seeded>), GateError> {
        let mut rng = GateRng(0x6d69_7374_7261_6c35);
        let mut file = Vec::new();
        let mut put = |name: &str, ty: GgmlType, dims: &[usize], bytes: Vec<u8>| {
            file.push(Seeded {
                decl: decl(name, ty, dims, &bytes),
                bytes,
            });
        };
        let amp = |k: usize| (3.0 / k as f32).sqrt();
        let mut mix = Vec::new();
        for b in 0..3 {
            let (bytes, vals) = bf16_tensor(&mut rng, D * D, amp(D));
            put(&mix_name(b), GgmlType::BF16, &[D, D], bytes);
            mix.push(vals);
        }
        let (bytes, mix_b) = bf16_tensor(&mut rng, D * D, amp(D));
        put(MIX_B, GgmlType::BF16, &[D, D], bytes);
        // The FFNs' first projections: E4M3 rms ~1.3 at 2^-2 over k = 512 makes rms ~8 rows.
        let (bytes, d1) = mxfp8_tensor(&mut rng, R * D, 125)?;
        put(DENSE[0], GgmlType::MXFP8, &[D, R], bytes);
        // The second: the clamped squares' rms ~78 over k = 512 at 2^-11 makes rms ~1 rows.
        let (bytes, d2) = mxfp8_tensor(&mut rng, D * R, 116)?;
        put(DENSE[1], GgmlType::MXFP8, &[R, D], bytes);
        // The router: logits of rms ~3 from normed rows.
        let gate = uni(&mut rng, N_EXPERT * D, -3.0 * amp(D), 3.0 * amp(D));
        put(
            GATE,
            GgmlType::F32,
            &[D, N_EXPERT],
            gate.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        let bias = uni(&mut rng, N_EXPERT, -0.3, 0.3);
        let (bytes, down_proj) = bf16_tensor(&mut rng, L * D, amp(D));
        put(DOWN_PROJ, GgmlType::BF16, &[D, L], bytes);
        // The experts' w1: codes rms 2.93 at 2^-2 over k = 128 makes rms ~8 hidden rows.
        let (bytes, w1) = mxfp4_tensor(&mut rng, N_EXPERT * F * L, 125)?;
        put(EXPS[0], GgmlType::MXFP4, &[L, F, N_EXPERT], bytes);
        // w2: the clamped squares' rms ~78 over k = 256 at 2^-12 makes rms ~1 rows.
        let (bytes, w2) = mxfp4_tensor(&mut rng, N_EXPERT * L * F, 115)?;
        put(EXPS[1], GgmlType::MXFP4, &[F, L, N_EXPERT], bytes);
        let rnorm: Vec<f32> = uni(&mut rng, L, 0.5, 1.5).into_iter().map(bf16).collect();
        let (bytes, up_proj) = bf16_tensor(&mut rng, D * L, amp(L));
        put(UP_PROJ, GgmlType::BF16, &[L, D], bytes);
        let (bytes, s1) = mxfp8_tensor(&mut rng, SH * D, 125)?;
        put(SHARED[0], GgmlType::MXFP8, &[D, SH], bytes);
        let (bytes, s2) = mxfp8_tensor(&mut rng, D * SH, 116)?;
        put(SHARED[1], GgmlType::MXFP8, &[SH, D], bytes);
        let mut small = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
            uni(&mut rng, n, lo, hi).into_iter().map(bf16).collect()
        };
        // The logits a checkpoint trains, as the factors a header holds.
        let factors = |logits: Vec<f32>, of: fn(f32) -> f32| -> Vec<f32> {
            logits.into_iter().map(of).collect()
        };
        let keep = |l: f32| keep_factor(l, MAX_FORGET);
        let vecs = (0..3)
            .map(|_| Vecs {
                attn_read: factors(small(S, -2.0, 2.0), read_factor),
                attn_norm: small(D, 0.5, 1.5),
                attn_write: factors(small(S, -2.0, 2.0), write_factor),
                attn_keep: factors(small(S, -2.0, 2.0), keep),
                ffn_read: factors(small(S, -2.0, 2.0), read_factor),
                ffn_norm: small(D, 0.5, 1.5),
                ffn_write: factors(small(S, -2.0, 2.0), write_factor),
                ffn_keep: factors(small(S, -2.0, 2.0), keep),
                short_read: factors(small(S, -2.0, 2.0), read_factor),
                short_norm: small(D, 0.5, 1.5),
            })
            .collect();
        let readout = factors(small(S, -2.0, 2.0), read_factor);
        let final_norm = small(D, 0.5, 1.5);
        let embed = small(CAP * D, -1.0, 1.0);
        let host = Host {
            mix,
            mix_b,
            dense: [d1, d2],
            gate,
            bias,
            down_proj,
            w1,
            w2,
            rnorm,
            up_proj,
            shared: [s1, s2],
            vecs,
            readout,
            final_norm,
            embed,
        };
        Ok((host, file))
    }

    /// Write `file` to a temporary GGUF, load every tensor resident (the expert stacks in the
    /// card leg's format), and remove the file.
    fn load(gpu: &Gpu, file: &[Seeded]) -> Result<Weights, GateError> {
        let dir =
            std::env::temp_dir().join(format!("bloomery-mistral5-block-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("stack.gguf");
        let decls: Vec<TensorDecl> = file.iter().map(|s| s.decl.clone()).collect();
        let layout = Layout::new(&[], decls)?;
        let out = std::io::BufWriter::new(std::fs::File::create(&path)?);
        let mut w = GgufWriter::new(out, layout)?;
        for s in file {
            w.tensor(&s.decl.name, &s.bytes)?;
        }
        w.finish()?;
        let weights = {
            let split = Split::open(&path)?;
            let card = |t: &TensorInfo| {
                EXPS.contains(&t.name.as_str())
                    .then(|| accepts::leg_card_format(t.ty))
            };
            Weights::load_where_as(gpu.stream(), &split, |_| true, &card)?
        };
        std::fs::remove_dir_all(&dir)?;
        Ok(weights)
    }

    /// One configuration: the residual's precision and the router's bias space.
    #[derive(Clone, Copy)]
    struct Config {
        name: &'static str,
        bf16: bool,
        space: CardSpace,
    }

    const CONFIGS: [Config; 2] = [
        Config {
            name: "nano",
            bf16: true,
            space: CardSpace::Score,
        },
        Config {
            name: "flash",
            bf16: false,
            space: CardSpace::Logit,
        },
    ];

    fn host_wide(c: Config) -> WideSpec {
        WideSpec {
            dim: D,
            streams: S,
            norm_eps: EPS,
            precision: if c.bf16 {
                Precision::Bf16Served
            } else {
                Precision::F32
            },
        }
    }

    fn host_moe(c: Config) -> MoeSpec {
        MoeSpec {
            dim: D,
            latent: L,
            n_experts: N_EXPERT,
            n_used: N_USED,
            expert_ff: F,
            routed_scale: ROUTED_SCALE,
            clamp_scale: CLAMP,
            norm_eps: EPS,
            bias_space: match c.space {
                CardSpace::Score => BiasSpace::Score,
                CardSpace::Logit => BiasSpace::Logit,
            },
        }
    }

    /// The host's routed weights.
    fn routed(h: &Host) -> RoutedWeights<'_> {
        RoutedWeights {
            gate: &h.gate,
            biases: Some(&h.bias),
            down_proj: &h.down_proj,
            w1: &h.w1,
            w2: &h.w2,
            norm: &h.rnorm,
            up_proj: &h.up_proj,
        }
    }

    /// Block `b`'s host weights.
    fn host_block(h: &Host, b: usize) -> BlockWeights<'_> {
        let v = &h.vecs[b];
        let part = |kind| FfnPart {
            reader: Reader { read: &v.ffn_read },
            writer: Writer {
                write: &v.ffn_write,
                keep: &v.ffn_keep,
            },
            norm: &v.ffn_norm,
            kind,
        };
        BlockWeights {
            attn_reader: Reader { read: &v.attn_read },
            attn_writer: Writer {
                write: &v.attn_write,
                keep: &v.attn_keep,
            },
            attn_norm: &v.attn_norm,
            ffn: match b {
                0 => Some(part(FfnKind::Dense(FfnWeights {
                    w1: &h.dense[0],
                    w2: &h.dense[1],
                }))),
                1 => Some(part(FfnKind::Moe(MoeFfn {
                    shortcut_reader: Reader {
                        read: &v.short_read,
                    },
                    shortcut_norm: &v.short_norm,
                    routed: routed(h),
                    shared: FfnWeights {
                        w1: &h.shared[0],
                        w2: &h.shared[1],
                    },
                }))),
                _ => None,
            },
        }
    }

    /// The card program's blocks.
    fn card_blocks(h: &Host) -> Vec<BlockIn<'_>> {
        (0..3)
            .map(|b| {
                let v = &h.vecs[b];
                let ffn = |sites| FfnIn {
                    reader: ReaderIn {
                        read: &v.ffn_read,
                        norm: &v.ffn_norm,
                    },
                    writer: WriterIn {
                        write: &v.ffn_write,
                        keep: &v.ffn_keep,
                    },
                    sites,
                };
                BlockIn {
                    attn_reader: ReaderIn {
                        read: &v.attn_read,
                        norm: &v.attn_norm,
                    },
                    attn_writer: WriterIn {
                        write: &v.attn_write,
                        keep: &v.attn_keep,
                    },
                    ffn: match b {
                        0 => Some(ffn(FfnSites::Dense { w: DENSE, ff: R })),
                        1 => Some(ffn(FfnSites::Moe(MoeSites {
                            shortcut: Some(ReaderIn {
                                read: &v.short_read,
                                norm: &v.short_norm,
                            }),
                            gate: GATE,
                            bias: &h.bias,
                            down_proj: DOWN_PROJ,
                            experts: EXPS,
                            n_card: bloomery_gpu_mistral5::moe::N_EXPERT,
                            norm: &h.rnorm,
                            up_proj: UP_PROJ,
                            shared: SHARED,
                        }))),
                        _ => None,
                    },
                }
            })
            .collect()
    }

    /// The stand-in mixer: block `b`'s F32 projection by name, block 1's the B weight under `b1`.
    struct StandIn<'w> {
        w: &'w Weights,
        b1: bool,
    }

    impl Mixer for StandIn<'_> {
        fn enqueue(
            &mut self,
            cx: &MixCx<'_>,
            x: &DeviceBuffer<f32>,
            y: &mut DeviceBuffer<f32>,
        ) -> Result<(), bloomery_gpu::GpuError> {
            let name = if cx.block == 1 && self.b1 {
                MIX_B.to_owned()
            } else {
                mix_name(cx.block)
            };
            let fault = cx.gpu.layer_sink(cx.block)?;
            cx.lin.enqueue(cx.gpu, (self.w, &name), fault, x, cx.m, y)
        }
    }

    /// `W x` for a row-major `W[rows][cols]`, each dot in f64 (the host reference's `matvec`).
    fn matvec(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
        w.chunks_exact(cols)
            .map(|row| {
                row.iter()
                    .zip(x)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    /// [`matvec`] over token-major rows of `cols`.
    fn matvec_rows(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
        x.chunks_exact(cols)
            .flat_map(|r| matvec(w, cols, r))
            .collect()
    }

    /// The host reference's RMS norm (`wide::rms_norm_row`): f32 squares summed in f64.
    fn rms_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
        let sum: f64 = x.iter().map(|&v| f64::from(v * v)).sum();
        let mean = (sum / x.len() as f64) as f32;
        let scale = 1.0 / (mean + EPS).sqrt();
        x.iter().zip(w).map(|(&v, &g)| v * scale * g).collect()
    }

    /// `max|card - host| / max|host|` (`max|card - host|` where the host is all zero); a
    /// non-finite card value is infinite.
    fn nerr(card: &[f32], host: &[f32]) -> f32 {
        let mut num = 0f32;
        let mut den = 0f32;
        for (&c, &h) in card.iter().zip(host) {
            if !c.is_finite() {
                return f32::INFINITY;
            }
            num = num.max((c - h).abs());
            den = den.max(h.abs());
        }
        if card.len() != host.len() {
            return f32::INFINITY;
        }
        if den > 0.0 { num / den } else { num }
    }

    /// The clause ledger: failures and the measured maximum of every band class.
    #[derive(Default)]
    struct Checks {
        failed: usize,
        clauses: usize,
        maxima: BTreeMap<&'static str, f32>,
    }

    impl Checks {
        fn line(&mut self, name: &str, pass: bool, detail: &str) {
            self.clauses += 1;
            if !pass {
                self.failed += 1;
            }
            println!("{name}: {detail} {}", verdict(pass));
        }

        /// A banded clause of class `class`.
        fn band(&mut self, name: &str, class: &'static str, card: &[f32], host: &[f32], band: f32) {
            let e = nerr(card, host);
            let m = self.maxima.entry(class).or_insert(0.0);
            *m = m.max(e);
            self.line(name, e <= band, &format!("nerr {e:.3e} (band {band:.1e})"));
        }

        /// A bit-for-bit clause.
        fn exact(&mut self, name: &str, card: &[f32], host: &[f32]) {
            let diff = card
                .iter()
                .zip(host)
                .filter(|(c, h)| c.to_bits() != h.to_bits())
                .count()
                + card.len().abs_diff(host.len());
            let e = nerr(card, host);
            self.line(
                name,
                diff == 0,
                &format!(
                    "{diff} of {} values differ (nerr {e:.1e}), bit for bit",
                    card.len()
                ),
            );
        }
    }

    /// Indices of the `n_used + 1` largest keys, the host's order (ties to the lower index), and
    /// whether two adjacent ones among them sit closer than `gap`.
    fn ties(keys: &[f32], gap: f32) -> bool {
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|&a, &b| keys[b].total_cmp(&keys[a]).then(a.cmp(&b)));
        order[..=N_USED]
            .windows(2)
            .any(|p| keys[p[0]] - keys[p[1]] < gap)
    }

    /// A token's selection keys from its logits, in the configuration's space, by the host's
    /// sigmoid.
    fn keys(c: Config, logits: &[f32], bias: &[f32]) -> Vec<f32> {
        logits
            .iter()
            .zip(bias)
            .map(|(&l, &b)| match c.space {
                CardSpace::Score => model::arch::mistral5::wide::sigmoid(l) + b,
                CardSpace::Logit => l + b,
            })
            .collect()
    }

    /// What a pass leaves for the cross-pass clauses: token 0's taps (bits), and the `E` block's
    /// routed inputs after its front and at its join, its routed and shared outputs.
    #[derive(Default)]
    struct PassOut {
        trace: Vec<(String, Vec<u32>)>,
        front_inputs: Vec<u32>,
        join_inputs: Vec<u32>,
        routed: Vec<u32>,
        shared: Vec<u32>,
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The card's first `n` values of `buf`.
    fn rd<T: cuda_core::DeviceCopy>(
        gpu: &Gpu,
        buf: &DeviceBuffer<T>,
        n: usize,
    ) -> Result<Vec<T>, GateError> {
        let v = buf.to_host_vec(gpu.stream())?;
        if v.len() < n {
            return Err(format!("a tap of {} values read for {n}", v.len()).into());
        }
        Ok(v[..n].to_vec())
    }

    /// One pass of `m` tokens through the stack in configuration `c`, every stage checked.
    #[allow(
        clippy::too_many_lines,
        reason = "one pass's stages in order, each with its clauses beside it"
    )]
    fn pass(
        (gpu, w, prog): (&Gpu, &Weights, &mut Program),
        h: &Host,
        c: Config,
        m: usize,
        b1: bool,
        ck: &mut Checks,
    ) -> Result<PassOut, GateError> {
        let hw = host_wide(c);
        let hm = host_moe(c);
        let spec = BlockSpec { wide: hw, moe: hm };
        let row = S * D;
        let tag0 = format!("{}_m{m}{}", c.name, if b1 { "_mixb" } else { "" });
        let mut out = PassOut::default();
        let mut trace = |name: &str, v: &[f32], per: usize| {
            out.trace.push((name.to_owned(), bits(&v[..per])));
        };
        let embed = DeviceBuffer::from_host(gpu.stream(), &h.embed[..m * D])?;
        let mut mixer = StandIn { w, b1 };
        prog.begin(gpu, m)?;
        // The host's end streams of the block before, its tie rows excluded from the block clause.
        let mut block_end: Option<(String, Vec<f32>, Vec<bool>)> = None;
        let mut s_prev: Vec<f32> = Vec::new();
        for b in 0..3 {
            let tag = format!("{tag0}_b{b}");
            let v = &h.vecs[b];
            prog.enqueue_front(gpu, w, b, (b == 0).then_some(&embed))?;
            let t = prog.taps();
            let s1 = rd(gpu, t.streams, m * row)?;
            // The boundary's write: the embedding rows, or the block before's pending rows.
            let mut hs1 = if b == 0 {
                Vec::with_capacity(m * row)
            } else {
                s_prev.clone()
            };
            match b {
                0 => {
                    for e in h.embed[..m * D].as_chunks::<D>().0 {
                        hs1.extend(hw.embed(e)?);
                    }
                }
                1 => {
                    let upd = rd(gpu, t.upd, m * D)?;
                    let pv = &h.vecs[0];
                    for (x, u) in hs1.chunks_exact_mut(row).zip(upd.as_chunks::<D>().0) {
                        hw.write(x, writer(&pv.ffn_write, &pv.ffn_keep), u, None)?;
                    }
                }
                _ => {
                    let upd = rd(gpu, t.upd, m * D)?;
                    let extra = rd(gpu, t.extra, m * D)?;
                    let pv = &h.vecs[1];
                    for ((x, u), e) in hs1
                        .chunks_exact_mut(row)
                        .zip(upd.as_chunks::<D>().0)
                        .zip(extra.as_chunks::<D>().0)
                    {
                        hw.write(x, writer(&pv.ffn_write, &pv.ffn_keep), u, Some(&e[..]))?;
                    }
                }
            }
            ck.exact(&format!("{tag}_front_streams"), &s1, &hs1);
            trace(&format!("b{b}_front_streams"), &s1, row);
            if let Some((name, end, tied)) = block_end.take() {
                block_streams(ck, &name, &s1, &end, &tied, c);
            }
            let mixer_in = rd(gpu, t.mixer_in, m * D)?;
            let hmi = read_rows(&hw, &s1, &v.attn_read, &v.attn_norm)?;
            ck.exact(&format!("{tag}_mixer_in"), &mixer_in, &hmi);
            trace(&format!("b{b}_mixer_in"), &mixer_in, D);
            let moe = b == 1;
            let mut card_ids = Vec::new();
            let mut card_w = Vec::new();
            let mut card_logits = Vec::new();
            let mut latent = Vec::new();
            if moe {
                let shortcut = rd(gpu, t.shortcut, m * D)?;
                let hsc = read_rows(&hw, &s1, &v.short_read, &v.short_norm)?;
                ck.exact(&format!("{tag}_shortcut"), &shortcut, &hsc);
                trace("b1_shortcut", &shortcut, D);
                let logits = rd(gpu, t.logits, m * N_EXPERT)?;
                ck.band(
                    &format!("{tag}_router_logits"),
                    "f32_site",
                    &logits,
                    &matvec_rows(&h.gate, D, &shortcut),
                    F32_SITE,
                );
                trace("b1_logits", &logits, N_EXPERT);
                card_logits.clone_from(&logits);
                card_ids = rd(gpu, t.ids, m * N_USED)?;
                card_w = rd(gpu, t.weights, m * N_USED)?;
                picks_clause(ck, &tag, c, &hm, &h.bias, &logits, &card_ids, &card_w)?;
                trace(
                    "b1_ids",
                    &card_ids
                        .iter()
                        .map(|&i| f32::from_bits(i))
                        .collect::<Vec<_>>(),
                    N_USED,
                );
                trace("b1_weights", &card_w, N_USED);
                latent = rd(gpu, t.latent, m * L)?;
                ck.band(
                    &format!("{tag}_latent"),
                    "f32_site",
                    &latent,
                    &matvec_rows(&h.down_proj, D, &shortcut),
                    F32_SITE,
                );
                trace("b1_latent", &latent, L);
                if m == 4 {
                    let mut f = bits(&latent);
                    f.extend(&card_ids);
                    f.extend(bits(&card_w));
                    out.front_inputs = f;
                }
                prog.enqueue_card_experts(gpu, w, b, N_EXPERT)?;
                let slots = rd(gpu, prog.taps().slots, m * N_USED * L)?;
                let mut hslots = Vec::with_capacity(m * N_USED * L);
                for (tok, ids) in card_ids.as_chunks::<N_USED>().0.iter().enumerate() {
                    let x = &latent[tok * L..(tok + 1) * L];
                    for &e in ids {
                        let e = e as usize;
                        let hid: Vec<f32> = matvec(&h.w1[e * F * L..(e + 1) * F * L], L, x)
                            .into_iter()
                            .map(|v| clamped_relu2(v, CLAMP))
                            .collect();
                        hslots.extend(matvec(&h.w2[e * L * F..(e + 1) * L * F], F, &hid));
                    }
                }
                ck.band(
                    &format!("{tag}_experts"),
                    "experts",
                    &slots,
                    &hslots,
                    EXPERTS,
                );
                trace("b1_slots", &slots, N_USED * L);
            }
            prog.enqueue_mixer(gpu, b, &mut mixer)?;
            let t = prog.taps();
            let mixer_out = rd(gpu, t.mixer_out, m * D)?;
            let mix_w = if b == 1 && b1 { &h.mix_b } else { &h.mix[b] };
            ck.band(
                &format!("{tag}_mixer"),
                "f32_site",
                &mixer_out,
                &matvec_rows(mix_w, D, &mixer_in),
                F32_SITE,
            );
            trace(&format!("b{b}_mixer_out"), &mixer_out, D);
            // The whole block from its start streams, on the host.
            let mut hend = s1.clone();
            let tap = block_step(&spec, &host_block(h, b), &mut hend, m, |x: &[f32]| {
                Ok::<_, String>(matvec_rows(mix_w, D, x))
            })
            .map_err(|e| e.to_string())?;
            let mut tied = vec![false; m];
            if b == 2 {
                s_prev = s1;
                block_end = Some((format!("{tag}_block_streams"), hend, tied));
                continue;
            }
            prog.enqueue_back(gpu, w, b)?;
            let t = prog.taps();
            let s2 = rd(gpu, t.streams, m * row)?;
            let mut hs2 = s1.clone();
            for (x, u) in hs2.chunks_exact_mut(row).zip(mixer_out.as_chunks::<D>().0) {
                hw.write(x, writer(&v.attn_write, &v.attn_keep), u, None)?;
            }
            ck.exact(&format!("{tag}_back_streams"), &s2, &hs2);
            trace(&format!("b{b}_back_streams"), &s2, row);
            let ffn_in = rd(gpu, t.ffn_in, m * D)?;
            ck.exact(
                &format!("{tag}_ffn_in"),
                &ffn_in,
                &read_rows(&hw, &s2, &v.ffn_read, &v.ffn_norm)?,
            );
            trace(&format!("b{b}_ffn_in"), &ffn_in, D);
            let (site, site_band) = if m <= 8 {
                ("gemv_site", GEMV_SITE)
            } else {
                ("mma_site", MMA_SITE)
            };
            let (fw, fout, fname) = if moe {
                (&h.shared, rd(gpu, t.extra, m * D)?, "shared")
            } else {
                (&h.dense, rd(gpu, t.upd, m * D)?, "dense")
            };
            let mut hf = Vec::with_capacity(m * D);
            for x in ffn_in.as_chunks::<D>().0 {
                hf.extend(ffn(
                    D,
                    CLAMP,
                    FfnWeights {
                        w1: &fw[0],
                        w2: &fw[1],
                    },
                    x,
                )?);
            }
            ck.band(&format!("{tag}_{fname}"), site, &fout, &hf, site_band);
            trace(&format!("b{b}_{fname}"), &fout, D);
            let block_band = |band: f32| if c.bf16 { band.max(BF16_FLOOR) } else { band };
            if moe {
                prog.enqueue_join(gpu, w, b, None, N_EXPERT)?;
                let t = prog.taps();
                let slots = rd(gpu, t.slots, m * N_USED * L)?;
                let sum = rd(gpu, t.latent_sum, m * L)?;
                let mut hsum = vec![0f32; m * L];
                for (tok, acc) in hsum.as_chunks_mut::<L>().0.iter_mut().enumerate() {
                    for s in 0..N_USED {
                        let slot = tok * N_USED + s;
                        let wgt = card_w[slot];
                        for (a, &o) in acc.iter_mut().zip(&slots[slot * L..(slot + 1) * L]) {
                            *a += wgt * o;
                        }
                    }
                }
                ck.exact(&format!("{tag}_join_sum"), &sum, &hsum);
                trace("b1_latent_sum", &sum, L);
                let normed = rd(gpu, t.latent_normed, m * L)?;
                let hnormed: Vec<f32> = sum
                    .as_chunks::<L>()
                    .0
                    .iter()
                    .flat_map(|r| rms_norm(r, &h.rnorm))
                    .collect();
                ck.exact(&format!("{tag}_join_norm"), &normed, &hnormed);
                let routed_out = rd(gpu, t.upd, m * D)?;
                ck.band(
                    &format!("{tag}_routed"),
                    "f32_site",
                    &routed_out,
                    &matvec_rows(&h.up_proj, L, &normed),
                    F32_SITE,
                );
                trace("b1_routed", &routed_out, D);
                // The block clauses: the host's picks from its own logits. Two keys of a row
                // can order differently on the two sides only when they sit closer than twice the
                // row's own key difference: the logits' largest difference times the key's slope
                // in them (a sigmoid's ≤ 1/4, the logit's 1), plus the sigmoids' (TIE_SIG). Such
                // rows are named, counted and excluded.
                let slope = match c.space {
                    CardSpace::Score => 0.25,
                    CardSpace::Logit => 1.0,
                };
                let mut miss = 0;
                let mut gap_max = 0f32;
                for (tok, hp) in tap.picks.iter().enumerate() {
                    let at = tok * N_EXPERT..(tok + 1) * N_EXPERT;
                    let lg = &tap.router_logits[at.clone()];
                    let diff = lg
                        .iter()
                        .zip(&card_logits[at])
                        .fold(0f32, |a, (h, c)| a.max((h - c).abs()));
                    let gap = 2.0 * slope * diff + TIE_SIG;
                    gap_max = gap_max.max(gap);
                    tied[tok] = ties(&keys(c, lg, &h.bias), gap);
                    if tied[tok] {
                        println!(
                            "{tag}_block_picks: token {tok}: host keys tie within {gap:.1e}, named"
                        );
                    } else if hp.ids[..] != card_ids[tok * N_USED..(tok + 1) * N_USED] {
                        miss += 1;
                    }
                }
                let n_tied = tied.iter().filter(|&&t| t).count();
                ck.line(
                    &format!("{tag}_block_picks"),
                    miss == 0 && n_tied <= MAX_TIES,
                    &format!(
                        "{miss} untied rows of {m} pick other ids than the host's own; {n_tied} \
                         tie rows (gaps up to {gap_max:.1e}) named and excluded"
                    ),
                );
                let (rc, rh) = untied(&routed_out, &tap.routed, &tied, D);
                ck.band(
                    &format!("{tag}_block_routed"),
                    "block",
                    &rc,
                    &rh,
                    block_band(BLOCK),
                );
                let (sc, sh) = untied(&fout, &tap.shared, &tied, D);
                ck.band(
                    &format!("{tag}_block_shared"),
                    "block",
                    &sc,
                    &sh,
                    block_band(site_band),
                );
                if m == 4 {
                    let mut f = bits(&latent);
                    f.extend(rd(gpu, t.ids, m * N_USED)?);
                    f.extend(bits(&rd(gpu, t.weights, m * N_USED)?));
                    out.join_inputs = f;
                    out.routed = bits(&routed_out);
                    out.shared = bits(&fout);
                }
            } else {
                ck.band(
                    &format!("{tag}_block_dense"),
                    "block",
                    &fout,
                    &tap.dense,
                    block_band(site_band),
                );
            }
            s_prev = s2;
            block_end = Some((format!("{tag}_block_streams"), hend, tied));
        }
        prog.enqueue_readout(gpu)?;
        let t = prog.taps();
        let s_end = rd(gpu, t.streams, m * row)?;
        let mixer_out = rd(gpu, t.mixer_out, m * D)?;
        let v = &h.vecs[2];
        let mut hs = s_prev;
        for (x, u) in hs.chunks_exact_mut(row).zip(mixer_out.as_chunks::<D>().0) {
            hw.write(x, writer(&v.attn_write, &v.attn_keep), u, None)?;
        }
        ck.exact(&format!("{tag0}_readout_streams"), &s_end, &hs);
        if let Some((name, end, tied)) = block_end.take() {
            block_streams(ck, &name, &s_end, &end, &tied, c);
        }
        let readout = rd(gpu, t.readout, m * D)?;
        ck.exact(
            &format!("{tag0}_readout"),
            &readout,
            &read_rows(&hw, &s_end, &h.readout, &h.final_norm)?,
        );
        trace("readout", &readout, D);
        if let Some(f) = gpu.take_fault()? {
            ck.line(
                &format!("{tag0}_fault"),
                false,
                &format!("the pass raised {f:?}"),
            );
        }
        Ok(out)
    }

    fn writer<'a>(write: &'a [f32], keep: &'a [f32]) -> Writer<'a> {
        Writer { write, keep }
    }

    /// Every token's `read_normed` of `streams`.
    fn read_rows(
        hw: &WideSpec,
        streams: &[f32],
        read: &[f32],
        norm: &[f32],
    ) -> Result<Vec<f32>, GateError> {
        let mut out = Vec::with_capacity(streams.len() / S);
        for x in streams.as_chunks::<{ S * D }>().0 {
            out.extend(hw.read_normed(x, Reader { read }, norm)?);
        }
        Ok(out)
    }

    /// The rows of `card` and `host` (`per` values a token) of the untied tokens.
    fn untied(card: &[f32], host: &[f32], tied: &[bool], per: usize) -> (Vec<f32>, Vec<f32>) {
        let mut c = Vec::new();
        let mut h = Vec::new();
        for (tok, &t) in tied.iter().enumerate() {
            if !t {
                c.extend(&card[tok * per..(tok + 1) * per]);
                h.extend(&host[tok * per..(tok + 1) * per]);
            }
        }
        (c, h)
    }

    /// The block clause on the streams after a block's last write.
    fn block_streams(
        ck: &mut Checks,
        name: &str,
        card: &[f32],
        host: &[f32],
        tied: &[bool],
        c: Config,
    ) {
        let (cs, hs) = untied(card, host, tied, S * D);
        let band = if c.bf16 { BLOCK.max(BF16_FLOOR) } else { BLOCK };
        ck.band(name, "block", &cs, &hs, band);
    }

    /// The card's ids EQUAL `moe::route` on the card's logits, its weights within [`W_BAND`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the clause's ledger, name, configuration, spec, bias and the card's three taps"
    )]
    fn picks_clause(
        ck: &mut Checks,
        tag: &str,
        c: Config,
        hm: &MoeSpec,
        bias: &[f32],
        logits: &[f32],
        ids: &[u32],
        weights: &[f32],
    ) -> Result<(), GateError> {
        let mut ties_n = 0;
        let mut bad = 0;
        let mut werr = 0f32;
        for (tok, lg) in logits.as_chunks::<N_EXPERT>().0.iter().enumerate() {
            if ties(&keys(c, lg, bias), TIE_SIG) {
                ties_n += 1;
                println!("{tag}_picks: token {tok}: keys tie within {TIE_SIG:.0e}, named");
                continue;
            }
            let Picks {
                ids: hi,
                weights: hwts,
            } = route(hm, lg, Some(bias))?;
            let ci = &ids[tok * N_USED..(tok + 1) * N_USED];
            let cw = &weights[tok * N_USED..(tok + 1) * N_USED];
            if hi[..] != ci[..] {
                bad += 1;
                println!("{tag}_picks: token {tok}: card {ci:?}, host {hi:?}");
            }
            for (&a, &b) in cw.iter().zip(&hwts) {
                let e = (a - b).abs() / b.abs().max(f32::MIN_POSITIVE);
                // `f32::max` drops a NaN, and a NaN weight is wrong.
                werr = if e.is_nan() {
                    f32::INFINITY
                } else {
                    werr.max(e)
                };
            }
        }
        let m = ck.maxima.entry("weights").or_insert(0.0);
        *m = m.max(werr);
        ck.line(
            &format!("{tag}_picks"),
            bad == 0 && werr <= W_BAND && ties_n <= MAX_TIES,
            &format!(
                "{bad} rows pick other ids than route() on the card's logits, weights rel {werr:.2e} \
                 (band {W_BAND:.0e}), {ties_n} tie rows"
            ),
        );
        Ok(())
    }

    /// The wide boundary at a real width: a write with and without the extra update and the streams'
    /// start, with one read and with two, over random streams, against the host's write and reads,
    /// bit for bit.
    fn wide_dims(gpu: &Gpu, k: &WideKernels, ck: &mut Checks) -> Result<(), GateError> {
        /// What the second read's rows hold before a boundary that takes one read.
        const LEFT: f32 = -7.25;
        /// Whether the boundary writes an update (or starts the streams from its rows), its second
        /// update and second read, and the clause's suffix.
        const FORMS: [(bool, bool, bool, &str); 6] = [
            (true, true, true, ""),
            (true, false, true, "_noextra"),
            (true, true, false, "_noreadb"),
            (true, false, false, "_neither"),
            (false, false, true, "_start"),
            (false, false, false, "_start_noreadb"),
        ];
        let mut rng = GateRng(0x7769_6465);
        for (dim, m, ns) in [
            (3072usize, 4usize, S),
            (3072, 12, S),
            (5632, 4, S),
            (3072, 1, 1usize),
            (3072, 4, 1),
            (3072, 12, 1),
        ] {
            for (bf, (update, two, both, form)) in [true, false]
                .into_iter()
                .flat_map(|bf| FORMS.map(|f| (bf, f)))
            {
                let c = CardWide {
                    dim,
                    streams: ns,
                    eps: EPS,
                    bf16: bf,
                };
                let hw = WideSpec {
                    dim,
                    streams: ns,
                    norm_eps: EPS,
                    precision: if bf {
                        Precision::Bf16Served
                    } else {
                        Precision::F32
                    },
                };
                let r = |v: Vec<f32>| -> Vec<f32> {
                    if bf {
                        v.into_iter().map(bf16).collect()
                    } else {
                        v
                    }
                };
                let streams = r(uni(&mut rng, m * ns * dim, -2.0, 2.0));
                let upd = uni(&mut rng, m * dim, -2.0, 2.0);
                // A start's rows are the embedding's, in the streams' own precision.
                let upd = if update { upd } else { r(upd) };
                let extra = uni(&mut rng, m * dim, -2.0, 2.0);
                let mut factors = |of: fn(f32) -> f32| -> Vec<f32> {
                    uni(&mut rng, ns, -2.0, 2.0).into_iter().map(of).collect()
                };
                let write = factors(write_factor);
                let keep = factors(|l| keep_factor(l, MAX_FORGET));
                let (ra, rb) = (factors(read_factor), factors(read_factor));
                let na = r(uni(&mut rng, dim, 0.5, 1.5));
                let nb = r(uni(&mut rng, dim, 0.5, 1.5));
                let mut coef = Coef::writer(&c, &write, &keep)?;
                let a_at = coef.len();
                coef.extend(Coef::reader(&c, &ra)?);
                let b_at = coef.len();
                coef.extend(Coef::reader(&c, &rb)?);
                let st = gpu.stream();
                let up = |v: &[f32]| DeviceBuffer::from_host(st, v);
                let (d_coef, d_upd, d_extra, d_na, d_nb) =
                    (up(&coef)?, up(&upd)?, up(&extra)?, up(&na)?, up(&nb)?);
                let mut d_streams = up(&streams)?;
                let mut out_a = DeviceBuffer::<f32>::zeroed(st, m * dim)?;
                let mut out_b = up(&vec![LEFT; m * dim])?;
                k.enqueue(
                    st,
                    &c,
                    (m, &d_coef),
                    if update {
                        Write::Update {
                            upd: &d_upd,
                            extra: two.then_some(&d_extra),
                            at: 0,
                        }
                    } else {
                        Write::Init(&d_upd)
                    },
                    &mut d_streams,
                    (
                        Read {
                            at: a_at,
                            norm: &d_na,
                        },
                        &mut out_a,
                    ),
                    (
                        both.then_some(Read {
                            at: b_at,
                            norm: &d_nb,
                        }),
                        &mut out_b,
                    ),
                    gpu.layer_sink(0)?,
                )?;
                let mut hs = streams.clone();
                let row = ns * dim;
                for ((x, u), e) in hs
                    .chunks_exact_mut(row)
                    .zip(upd.chunks_exact(dim))
                    .zip(extra.chunks_exact(dim))
                {
                    if update {
                        hw.write(x, writer(&write, &keep), u, two.then_some(e))?;
                    } else {
                        x.copy_from_slice(&hw.embed(u)?);
                    }
                }
                let mut ha = Vec::new();
                let mut hb = Vec::new();
                for x in hs.chunks_exact(row) {
                    ha.extend(hw.read_normed(x, Reader { read: &ra }, &na)?);
                    if both {
                        hb.extend(hw.read_normed(x, Reader { read: &rb }, &nb)?);
                    } else {
                        hb.extend(std::iter::repeat_n(LEFT, dim));
                    }
                }
                let one = if ns == 1 { "_s1" } else { "" };
                let tag = format!(
                    "wide_{dim}{one}_m{m}_{}{form}",
                    if bf { "bf16" } else { "f32" }
                );
                ck.exact(&format!("{tag}_streams"), &d_streams.to_host_vec(st)?, &hs);
                ck.exact(&format!("{tag}_read_a"), &out_a.to_host_vec(st)?, &ha);
                ck.exact(&format!("{tag}_read_b"), &out_b.to_host_vec(st)?, &hb);
            }
        }
        if let Some(f) = gpu.take_fault()? {
            ck.line(
                "wide_fault",
                false,
                &format!("the wide clauses raised {f:?}"),
            );
        }
        Ok(())
    }

    /// The placed join at Nano's latent width: random card rows, host sums, weights and places on both
    /// sides of the card count (its last card place and its first host place among them), against the
    /// host's sum in slot order and its norm, bit for bit.
    fn hosted_join(gpu: &Gpu, ck: &mut Checks) -> Result<(), GateError> {
        use bloomery_gpu_mistral5::moe::{Join, JoinHosted, JoinKernels};
        const LAT: usize = 768;
        const N_CARD: u32 = 283;
        let k = JoinKernels::load(gpu.context(), gpu.stream())?;
        let st = gpu.stream();
        let mut rng = GateRng(0x6a6f_696e);
        for m in [4usize, 12] {
            let card = uni(&mut rng, m * N_USED * LAT, -2.0, 2.0);
            let hsum = uni(&mut rng, m * LAT, -2.0, 2.0);
            let w = uni(&mut rng, m * N_USED, 0.0, 1.0);
            let gain = uni(&mut rng, LAT, 0.5, 1.5);
            let sel: Vec<u32> = (0..m * N_USED)
                .map(|i| match i % 5 {
                    0 => 0,
                    1 => N_CARD - 1,
                    2 => N_CARD,
                    3 => u32::MAX,
                    _ => 17,
                })
                .collect();
            let (d_card, d_hsum, d_w, d_gain, d_sel) = (
                DeviceBuffer::from_host(st, &card)?,
                DeviceBuffer::from_host(st, &hsum)?,
                DeviceBuffer::from_host(st, &w)?,
                DeviceBuffer::from_host(st, &gain)?,
                DeviceBuffer::from_host(st, &sel)?,
            );
            let mut d_sum = DeviceBuffer::<f32>::zeroed(st, m * LAT)?;
            let mut d_out = DeviceBuffer::<f32>::zeroed(st, m * LAT)?;
            let j = JoinHosted {
                card: &d_card,
                hsum: &d_hsum,
                sel: &d_sel,
                weights: &d_w,
                gain: &d_gain,
                n_card: N_CARD as usize,
                latent: LAT,
                m,
                eps: EPS,
            };
            k.enqueue_hosted(st, &j, &mut d_sum, &mut d_out, gpu.layer_sink(0)?)?;
            let mut want = hsum.clone();
            for (t, row) in want.as_chunks_mut::<LAT>().0.iter_mut().enumerate() {
                for s in (0..N_USED).filter(|s| sel[t * N_USED + s] < N_CARD) {
                    let at = t * N_USED + s;
                    for (a, c) in row.iter_mut().zip(&card[at * LAT..(at + 1) * LAT]) {
                        *a += w[at] * c;
                    }
                }
            }
            let normed: Vec<f32> = want
                .as_chunks::<LAT>()
                .0
                .iter()
                .flat_map(|r| rms_norm(r, &gain))
                .collect();
            let tag = format!("hosted_join_m{m}");
            ck.exact(&format!("{tag}_sum"), &d_sum.to_host_vec(st)?, &want);
            ck.exact(&format!("{tag}_normed"), &d_out.to_host_vec(st)?, &normed);
            // Every slot on the card: the chain starts from 0.
            let sel: Vec<u32> = (0..m * N_USED).map(|i| (i % N_USED) as u32).collect();
            let j = Join {
                card: &d_card,
                host: None,
                sel: &DeviceBuffer::from_host(st, &sel)?,
                weights: &d_w,
                gain: &d_gain,
                n_card: N_USED,
                latent: LAT,
                m,
                eps: EPS,
            };
            k.enqueue(st, &j, &mut d_sum, &mut d_out, gpu.layer_sink(0)?)?;
            let mut want = vec![0.0f32; m * LAT];
            for (at, c) in card.as_chunks::<LAT>().0.iter().enumerate() {
                let t = at / N_USED;
                for (a, c) in want[t * LAT..].iter_mut().zip(c) {
                    *a += w[at] * c;
                }
            }
            let normed: Vec<f32> = want
                .as_chunks::<LAT>()
                .0
                .iter()
                .flat_map(|r| rms_norm(r, &gain))
                .collect();
            let tag = format!("card_join_m{m}");
            ck.exact(&format!("{tag}_sum"), &d_sum.to_host_vec(st)?, &want);
            ck.exact(&format!("{tag}_normed"), &d_out.to_host_vec(st)?, &normed);
        }
        if let Some(f) = gpu.take_fault()? {
            ck.line(
                "hosted_join_fault",
                false,
                &format!("the hosted join clauses raised {f:?}"),
            );
        }
        Ok(())
    }

    /// The draft's input pack in lanes: random rows and gains against the host's two norms, bit for bit.
    /// The hidden rows are eight times the embedding's, and each token's rows have a size of their own.
    fn draft_pack(gpu: &Gpu, k: &WideKernels, ck: &mut Checks) -> Result<(), GateError> {
        use bloomery_gpu_mistral5::wide::{LANE_ROWS, Pack};
        const W: usize = 3072;
        let st = gpu.stream();
        let mut rng = GateRng(0x7061_636b);
        for m in [1usize, 2, LANE_ROWS] {
            let mut rows = |size: f32| -> Vec<f32> {
                (0..m)
                    .flat_map(|t| uni(&mut rng, W, -size, size * (1 + t) as f32))
                    .collect()
            };
            let (e, h) = (rows(0.5), rows(4.0));
            let (en, hn) = (uni(&mut rng, W, 0.5, 1.5), uni(&mut rng, W, 0.5, 1.5));
            let (d_e, d_h, d_en, d_hn) = (
                DeviceBuffer::from_host(st, &e)?,
                DeviceBuffer::from_host(st, &h)?,
                DeviceBuffer::from_host(st, &en)?,
                DeviceBuffer::from_host(st, &hn)?,
            );
            let mut out = DeviceBuffer::<f32>::zeroed(st, m * 2 * W)?;
            let p = Pack {
                e: &d_e,
                h: &d_h,
                enorm: &d_en,
                hnorm: &d_hn,
                m,
                eps: EPS,
            };
            k.enqueue_pack(st, &p, &mut out, gpu.layer_sink(0)?)?;
            let want: Vec<f32> = e
                .as_chunks::<W>()
                .0
                .iter()
                .zip(h.as_chunks::<W>().0)
                .flat_map(|(e, h)| [rms_norm(e, &en), rms_norm(h, &hn)].concat())
                .collect();
            ck.exact(&format!("draft_pack_m{m}"), &out.to_host_vec(st)?, &want);
        }
        if let Some(f) = gpu.take_fault()? {
            ck.line(
                "draft_pack_fault",
                false,
                &format!("the input pack's clauses raised {f:?}"),
            );
        }
        Ok(())
    }

    /// One launch of a router on the host, a row a token.
    #[derive(Default)]
    struct Routed {
        logits: Vec<f32>,
        probs: Vec<f32>,
        ids: Vec<u32>,
        weights: Vec<f32>,
    }

    /// The step's router ([`bloomery_gpu_mistral5::route`]) against the common entry it stands in for
    /// (`sigmoid_keyed_512_10`'s one-token launch) on the same rows, bit for bit: logits, scores, ids and
    /// weights, in both key spaces. The rows of the router come in groups of equal ones, so equal
    /// keys cross the tenth place and the tie rule decides ids; every group holds rows of several lanes
    /// and of one lane. Two launches of one module run back to back, so a ticket count left standing
    /// shows. A verify's widths go through one launch and must give each row the one-token launch's
    /// bits. A bias that is not finite must raise the router's fault and leave NaN weights.
    fn step_router(gpu: &Gpu, ck: &mut Checks) -> Result<(), GateError> {
        use bloomery_gpu::route_body::sigmoid_keyed_512_10::{RouterKernels, RouterOut};
        use bloomery_gpu_mistral5::route::{ROUTE_ROWS, RouteKernels, RouteOut};
        let st = gpu.stream();
        let common = RouterKernels::load(gpu.context())?;
        let mut step = RouteKernels::load(gpu.context(), st)?;
        let mut rng = GateRng(0x726f_7574);
        let mut w = uni(&mut rng, N_EXPERT * D, -0.1, 0.1);
        for e in 0..N_EXPERT {
            // Rows e and e + 1 (two lanes), and e and e + 256 (one lane), of every fourth group.
            let of = match e % 256 {
                r if r % 4 == 1 => r - 1,
                r if r % 4 == 0 => r,
                _ => e,
            };
            if of != e {
                w.copy_within(of * D..(of + 1) * D, e * D);
            }
        }
        let gate = DeviceTensor::upload(st, &w, N_EXPERT, D)?;
        let scale = 3.16f32;
        // The step's launch over `m` rows into fresh buffers.
        let route = |step: &mut RouteKernels,
                     (x, m): (&DeviceBuffer<f32>, usize),
                     bias: (&DeviceBuffer<f32>, CardSpace)|
         -> Result<Routed, GateError> {
            let mut logits = DeviceBuffer::<f32>::zeroed(st, m * N_EXPERT)?;
            let mut ids = DeviceBuffer::<u32>::zeroed(st, m * N_USED)?;
            let mut weights = DeviceBuffer::<f32>::zeroed(st, m * N_USED)?;
            let out = RouteOut {
                logits: &mut logits,
                ids: &mut ids,
                weights: &mut weights,
            };
            step.enqueue(st, &gate, (x, m), bias, scale, out, gpu.layer_sink(0)?)?;
            Ok(Routed {
                logits: logits.to_host_vec(st)?,
                probs: step.probs().to_host_vec(st)?[..m * N_EXPERT].to_vec(),
                ids: ids.to_host_vec(st)?,
                weights: weights.to_host_vec(st)?,
            })
        };
        for (tag, space) in [("score", CardSpace::Score), ("logit", CardSpace::Logit)] {
            let mut ties = 0usize;
            for draw in 0..8 {
                let x = uni(&mut rng, D, -2.0, 2.0);
                let mut bias = uni(&mut rng, N_EXPERT, -0.05, 0.05);
                for e in 0..N_EXPERT {
                    let r = e % 256;
                    if r % 4 < 2 {
                        bias[e] = bias[r - r % 4];
                    }
                }
                let (dx, db) = (
                    DeviceBuffer::from_host(st, &x)?,
                    DeviceBuffer::from_host(st, &bias)?,
                );
                let mut a = RouterOut::new(st)?;
                let sink = gpu.layer_sink(0)?;
                common.enqueue_router(st, &gate, &dx, (&db, space), scale, &mut a, sink)?;
                let b = route(&mut step, (&dx, 1), (&db, space))?;
                let t = format!("step_router_{tag}_{draw}");
                let ids = a.ids.to_host_vec(st)?;
                ck.exact(
                    &format!("{t}_logits"),
                    &b.logits,
                    &a.logits.to_host_vec(st)?,
                );
                ck.exact(&format!("{t}_scores"), &b.probs, &a.probs.to_host_vec(st)?);
                ck.exact(
                    &format!("{t}_weights"),
                    &b.weights,
                    &a.weights.to_host_vec(st)?,
                );
                ck.line(
                    &format!("{t}_ids"),
                    b.ids == ids,
                    &format!("{:?}, the common entry's {ids:?}", b.ids),
                );
                // The tenth pick's equals: a draw counts when one of them was left out.
                let last = ids[N_USED - 1] as usize % 256;
                let of = last - last % 4;
                let equals = [of, of + 1, of + 256, of + 257].map(|e| e as u32);
                ties += usize::from(last % 4 < 2 && equals.iter().any(|e| !ids.contains(e)));
            }
            ck.line(
                &format!("step_router_{tag}_ties"),
                ties > 0,
                &format!("{ties} of 8 draws leave out an equal of their tenth pick"),
            );
            // A verify's rows in one launch: each the common entry's launch of that row by itself.
            for m in [2, 3, ROUTE_ROWS] {
                let x = uni(&mut rng, m * D, -2.0, 2.0);
                let bias = uni(&mut rng, N_EXPERT, -0.05, 0.05);
                let db = DeviceBuffer::from_host(st, &bias)?;
                let mut want = Routed::default();
                for row in x.chunks(D) {
                    let mut a = RouterOut::new(st)?;
                    common.enqueue_router(
                        st,
                        &gate,
                        &DeviceBuffer::from_host(st, row)?,
                        (&db, space),
                        scale,
                        &mut a,
                        gpu.layer_sink(0)?,
                    )?;
                    want.logits.extend(a.logits.to_host_vec(st)?);
                    want.probs.extend(a.probs.to_host_vec(st)?);
                    want.ids.extend(a.ids.to_host_vec(st)?);
                    want.weights.extend(a.weights.to_host_vec(st)?);
                }
                let got = route(
                    &mut step,
                    (&DeviceBuffer::from_host(st, &x)?, m),
                    (&db, space),
                )?;
                let t = format!("verify_router_{tag}_m{m}");
                ck.exact(&format!("{t}_logits"), &got.logits, &want.logits);
                ck.exact(&format!("{t}_scores"), &got.probs, &want.probs);
                ck.exact(&format!("{t}_weights"), &got.weights, &want.weights);
                let first = &want.ids[..N_USED];
                ck.line(
                    &format!("{t}_ids"),
                    got.ids == want.ids && want.ids.chunks(N_USED).any(|r| r != first),
                    &format!("{:?}, row by row {:?}", got.ids, want.ids),
                );
            }
        }
        let tickets = step.tickets(st)?;
        ck.line(
            "step_router_tickets",
            tickets.iter().all(|&t| t == 0),
            &format!("{tickets:?} after the launches, all zero"),
        );
        if let Some(f) = gpu.take_fault()? {
            ck.line(
                "step_router_fault",
                false,
                &format!("the step router clauses raised {f:?}"),
            );
        }
        for (tag, bad) in [("nan", f32::NAN), ("inf", f32::INFINITY)] {
            let mut bias = vec![0.0f32; N_EXPERT];
            bias[300] = bad;
            let (dx, db) = (
                DeviceBuffer::from_host(st, &uni(&mut rng, D, -2.0, 2.0))?,
                DeviceBuffer::from_host(st, &bias)?,
            );
            let wt = route(&mut step, (&dx, 1), (&db, CardSpace::Score))?.weights;
            let raised = gpu.take_fault()?;
            ck.line(
                &format!("step_router_refuses_{tag}"),
                raised.is_some() && wt.iter().all(|v| v.is_nan()),
                &format!("fault {raised:?}, weights {wt:?}"),
            );
        }
        Ok(())
    }

    /// The clamped square's rows entry stores no subnormal: a square below `2^-126` is 0, every
    /// other value the engine's rule (`relu2_clamp::clamped_relu2`) bit for bit. The prompt
    /// GEMM that reads these rows replays every column holding a subnormal on its exact owner
    /// (`mma_fits`), measured 27x slower for Nano's shared-expert down (2026-12-18). Inputs below
    /// `2^-12 · 16` keep `tanh` exact on both sides.
    fn clamp_flush(gpu: &Gpu, ck: &mut Checks) -> Result<(), GateError> {
        use bloomery_gpu::relu2_clamp::{Relu2ClampKernels, clamped_relu2 as card_rule};
        let x: [f32; 10] = [
            1e-20, -1e-20, 5e-20, 1e-19, 1.08e-19, 1.1e-19, 2e-19, 1e-10, 1e-4, 0.0,
        ];
        let st = gpu.stream();
        let k = Relu2ClampKernels::load(gpu.context())?;
        let d_x = DeviceBuffer::from_host(st, &x)?;
        let mut d_y = DeviceBuffer::<f32>::zeroed(st, x.len())?;
        k.enqueue_rows(st, &d_x, x.len(), CLAMP, gpu.layer_sink(0)?, &mut d_y)?;
        let y = d_y.to_host_vec(st)?;
        let want: Vec<f32> = x
            .iter()
            .map(|&v| {
                let r = card_rule(v, CLAMP);
                if r < f32::MIN_POSITIVE { 0.0 } else { r }
            })
            .collect();
        let subnormal = y.iter().filter(|v| v.is_subnormal()).count();
        let flushed = x
            .iter()
            .filter(|&&v| card_rule(v, CLAMP).is_subnormal())
            .count();
        let diff = y
            .iter()
            .zip(&want)
            .filter(|(c, h)| c.to_bits() != h.to_bits())
            .count();
        ck.line(
            "clamp_rows_flush",
            subnormal == 0 && diff == 0 && flushed >= 3,
            &format!(
                "{subnormal} subnormal outputs, {diff} of {} differ from the rule with the flush \
                 ({flushed} inputs square below 2^-126)",
                x.len()
            ),
        );
        Ok(())
    }

    /// The stack with block 1's shortcut taken away (the Flash's next-token block): the routed inputs are refused before the
    /// block's back, and after it the router's logits, picks and the latent rows are those of the FFN's normed row, not of the
    /// block-start row; [`Program::enqueue_block`] runs the same order.
    fn no_shortcut(
        (gpu, w): (&Gpu, &Weights),
        h: &Host,
        c: Config,
        (wide, moe): (CardWide, CardMoe),
        ck: &mut Checks,
    ) -> Result<(), GateError> {
        let hm = host_moe(c);
        let mut blocks = card_blocks(h);
        if let Some(FfnIn {
            sites: FfnSites::Moe(sites),
            ..
        }) = blocks[1].ffn.as_mut()
        {
            sites.shortcut = None;
        }
        let readout = ReaderIn {
            read: &h.readout,
            norm: &h.final_norm,
        };
        let mut prog = Program::load(
            gpu,
            w,
            (wide, moe),
            &blocks,
            readout,
            (CAP, Joins::default()),
        )?;
        let mut mixer = StandIn { w, b1: false };
        for m in PASSES {
            let tag = format!("{}_noshortcut_m{m}", c.name);
            let embed = DeviceBuffer::from_host(gpu.stream(), &h.embed[..m * D])?;
            prog.begin(gpu, m)?;
            prog.enqueue_block(gpu, w, 0, Some(&embed), &mut mixer)?;
            prog.enqueue_boundary(gpu, 1, None)?;
            let early = prog.enqueue_route(gpu, w, 1);
            ck.line(
                &format!("{tag}_route_before_back"),
                early
                    .as_ref()
                    .is_err_and(|e| e.to_string().contains("after its back")),
                &format!("{early:?}"),
            );
            let start = rd(gpu, prog.taps().streams, m * S * D)?;
            prog.enqueue_mixer(gpu, 1, &mut mixer)?;
            prog.enqueue_back(gpu, w, 1)?;
            prog.enqueue_route(gpu, w, 1)?;
            let t = prog.taps();
            let ffn_in = rd(gpu, t.ffn_in, m * D)?;
            let logits = rd(gpu, t.logits, m * N_EXPERT)?;
            let want = matvec_rows(&h.gate, D, &ffn_in);
            ck.band(
                &format!("{tag}_router_logits"),
                "f32_site",
                &logits,
                &want,
                F32_SITE,
            );
            let (ids, weights) = (rd(gpu, t.ids, m * N_USED)?, rd(gpu, t.weights, m * N_USED)?);
            picks_clause(ck, &tag, c, &hm, &h.bias, &logits, &ids, &weights)?;
            let latent = rd(gpu, t.latent, m * L)?;
            ck.band(
                &format!("{tag}_latent"),
                "f32_site",
                &latent,
                &matvec_rows(&h.down_proj, D, &ffn_in),
                F32_SITE,
            );
            // FAIL-first: the block-start row through the shortcut's norm is another row.
            let v = &h.vecs[1];
            let row = read_rows(&host_wide(c), &start, &v.short_read, &v.short_norm)?;
            let off = nerr(&logits, &matvec_rows(&h.gate, D, &row));
            ck.line(
                &format!("failfirst_{tag}_shortcut_row"),
                off > F32_SITE,
                &format!("the router over the shortcut row: {off:.2e} red"),
            );
            prog.enqueue_card_experts(gpu, w, 1, N_EXPERT)?;
            prog.enqueue_join(gpu, w, 1, None, N_EXPERT)?;
            prog.enqueue_block(gpu, w, 2, None, &mut mixer)?;
            prog.enqueue_readout(gpu)?;
            let staged = bits(&rd(gpu, prog.taps().readout, m * D)?);
            prog.begin(gpu, m)?;
            for b in 0..3 {
                prog.enqueue_block(gpu, w, b, (b == 0).then_some(&embed), &mut mixer)?;
            }
            prog.enqueue_readout(gpu)?;
            ck.line(
                &format!("{tag}_whole_block"),
                staged == bits(&rd(gpu, prog.taps().readout, m * D)?),
                "enqueue_block's readout bit for bit the staged order's",
            );
        }
        if let Some(f) = gpu.take_fault()? {
            ck.line(
                &format!("{}_noshortcut_fault", c.name),
                false,
                &format!("raised {f:?}"),
            );
        }
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        let (host, file) = seed()?;
        let w = load(&gpu, &file)?;
        drop(file);
        let mut ck = Checks::default();
        let wide = WideKernels::load(gpu.context())?;
        wide_dims(&gpu, &wide, &mut ck)?;
        draft_pack(&gpu, &wide, &mut ck)?;
        hosted_join(&gpu, &mut ck)?;
        step_router(&gpu, &mut ck)?;
        clamp_flush(&gpu, &mut ck)?;
        for c in CONFIGS {
            let card_wide = CardWide {
                dim: D,
                streams: S,
                eps: EPS,
                bf16: c.bf16,
            };
            let card_moe = CardMoe {
                latent: L,
                expert_ff: F,
                shared_ff: SH,
                routed_scale: ROUTED_SCALE,
                clamp_scale: CLAMP,
                eps: EPS,
                space: c.space,
            };
            if c.space == CardSpace::Logit {
                no_shortcut((&gpu, &w), &host, c, (card_wide, card_moe), &mut ck)?;
            }
            let blocks = card_blocks(&host);
            let readout = ReaderIn {
                read: &host.readout,
                norm: &host.final_norm,
            };
            let mut prog = Program::load(
                &gpu,
                &w,
                (card_wide, card_moe),
                &blocks,
                readout,
                (CAP, Joins::default()),
            )?;
            println!(
                "{}: program of {} blocks, {} bytes of rows and factors for {CAP} tokens",
                c.name,
                prog.blocks(),
                prog.bytes()
            );
            let mut outs = BTreeMap::new();
            for m in PASSES {
                outs.insert(m, pass((&gpu, &w, &mut prog), &host, c, m, false, &mut ck)?);
            }
            let b = pass((&gpu, &w, &mut prog), &host, c, 4, true, &mut ck)?;
            // The step is the batch: token 0's taps bit for bit.
            let (one, four) = (&outs[&1], &outs[&4]);
            let mut differ = Vec::new();
            for ((n1, v1), (n4, v4)) in one.trace.iter().zip(&four.trace) {
                if n1 != n4 || v1 != v4 {
                    differ.push(n1.clone());
                }
            }
            ck.line(
                &format!("{}_step_is_batch", c.name),
                differ.is_empty() && one.trace.len() == four.trace.len(),
                &format!(
                    "{} of {} taps of token 0 differ between m = 1 and m = 4 {differ:?}",
                    differ.len(),
                    one.trace.len()
                ),
            );
            // The early hand-off: the routed inputs are whole after the front.
            let a = &outs[&4];
            ck.line(
                &format!("{}_handoff_inputs_final", c.name),
                !a.front_inputs.is_empty() && a.front_inputs == a.join_inputs,
                "the latent rows, ids and weights after the front equal the join's, bit for bit",
            );
            let moved = a.shared != b.shared;
            ck.line(
                &format!("{}_handoff_mixer_free", c.name),
                a.front_inputs == b.front_inputs && a.routed == b.routed && moved,
                &format!(
                    "another mixer in the E block: routed inputs equal {}, routed output equal \
                     {}, shared output moved {moved}",
                    a.front_inputs == b.front_inputs,
                    a.routed == b.routed
                ),
            );
        }
        println!("measured maxima (normalized error) by class:");
        for (class, v) in &ck.maxima {
            println!("  {class}: {v:.3e}");
        }
        println!("{} clauses, {} failed", ck.clauses, ck.failed);
        if ck.failed > 0 {
            return Err(checks_failed());
        }
        println!("{NAME}: PASS");
        Ok(())
    }
}
