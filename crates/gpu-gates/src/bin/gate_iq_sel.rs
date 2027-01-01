//! GPU gate for the i-quant expert-select entries over raw blocks
//! (`bloomery_gpu::iq_sel`) on one card: the IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S,
//! IQ1_M, IQ3_XXS, IQ3_S, IQ4_XS, Q1_0, Q2_K and Q2_0 (clause 17)
//! gate·ups (IQ2_XXS's through its shared table, Muse Spark's gated
//! experts), the IQ4_NL down `_sel32` (Qwen3.8 UD-Q3_K_XL's card-leg formats),
//! the IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ3_XXS, IQ3_S, IQ4_XS, Q1_0 and Q2_K downs over `Q8Act`
//! (GLM-5.3-Flash UD-Q2_K_XL's and UD-IQ4_XS's, the V4.1 sets' IQ1_M and
//! Unsloth's UD-IQ1_S / UD-IQ2_M), IQ2_XXS's one-stack
//! entry, Nemotron 3.5 Bolt's routed up and down (clauses 10, 12 and 13), and
//! the same entries over one expert, a dense projection's gemv (clause 16).
//!
//! IQ3_S, IQ2_S, IQ1_S, IQ1_M and Q1_0 have no plane kernels
//! (`IqFormat::has_planes`), so clause 2 and the plane half of clause 10 do not
//! apply to them. Their rule is held by clause 1 (`iq.rs`'s host rule, written
//! from the layout: for IQ3_S index, high bit, raw sign byte and scale nibble;
//! for IQ2_S the same with a 10-bit index; for IQ1_S and IQ1_M the `qh`
//! halfword's index bits, delta bit and scale bits, and IQ1_M's `d` spread over
//! the scale halfwords; for Q1_0 a sign bit a value and a `d` each 128), clause 3 (`bloomery_gpu_gates::iq_rows::ref_dequant`:
//! `gguf::dequant_row` for IQ3_S and Q1_0, ggml's decode, and for IQ2_S, IQ1_S and IQ1_M
//! the gate's own port of ggml's `dequantize_row_*`, which `dequant_row` does
//! not have) and the rest, each at K = 4,096 and 2,304.
//!
//! Weights. The gate·up formats take the synthetic rows `dequant_ref
//! --synthetic` writes (`$BLOOMERY_DATA/ref-synth/<type>.blocks`: 64 rows
//! ggml-quantized then 16 rows of random codes, 4096 values each; IQ2_XXS,
//! which the harness does not write, and IQ2_S, IQ1_S, IQ1_M and Q1_0 likewise, 80
//! rows of seeded blocks:
//! `bloomery_gpu_gates::iq_rows`) cut to ten
//! super-blocks (K = 2,560, Qwen3.8's gate width) and to nine (K = 2,304, a
//! partial last lane iteration), cycled into stacks of 4 experts × 80 rows
//! with a per-expert row phase (so two experts never share a row's bytes)
//! and one case of 2 experts × 640 rows. IQ4_NL has no synthetic set
//! (`tools/ref/dequant_ref.cpp` writes none), so its stacks are seeded
//! random blocks (random nibbles, finite f16 `d` in ±[2^-10, 2^-2]) at K =
//! 640 and K = 608 (19 blocks, an odd count that puts every other row at 2
//! mod 4), 3 experts × 2,560 rows. Every stack is uploaded as the KQuant
//! word stream (`runtime::words::stream_words`), the layout the entries
//! read. Activations are seeded columns uniform on ±2, quantized on the
//! device by the engine's own quantizers (`Gpu::enqueue_quantize_q8_1_cols`
//! into a `Q8Act` for the gate·ups, the plain 32-value quantizer into a
//! `Q8Blocks32` for the down) and read back for the host rules.
//!
//! Clauses, each with at least two assertions:
//! 1. **Host rule, bits.** Every `h` and `y` output equals the host
//!    transcription bit for bit — `lane_partial_host` per lane plus the
//!    butterfly, then `act::apply` with `Act::SwigluClamp { limit: 0.0 }`
//!    (which rounds the same on host and device); the down
//!    `iq4_nl_row_dot32_host` per lane plus the butterfly — at m ∈ {1, 2, 4,
//!    8} columns × 10 slots a column, ids repeating an expert inside a
//!    column and across columns, `HOST` included. `HOST` rows stay at the
//!    sentinel; a rerun is bit-identical; the down over an activation of twice
//!    the slots' columns (the first the exact-width one's) writes the same
//!    bits.
//! 2. **Cross-layout, bits.** Under the same rule at m = 8, `h` equals
//!    `act::apply` of `iq3_xxs_rows` / `iq4_xs_rows` over `IqFormat::repack`
//!    of the same gate and up rows (the plane kernels, one launch an expert
//!    over all columns), bit for bit.
//! 3. **f64 band.** Against `ref_dequant` (`gguf::dequant_row` for the formats it
//!    decodes) × the f32 activations,
//!    summed in f64, within `gate_iq.rs`'s bound derivation (below),
//!    composed through the clamp rule for `h`: `1.1·Eg·|u| + |silu(g64)|·Eu
//!    + 16u·max(|g64·u64|, |h|)` (silu' ≤ 1.1; the gate·ups over every row,
//!    the down over every 128th row of its stacks, its 2,560-row experts
//!    beside the dots the m-sweep reads). A `PIN(2026-10-06):` per format
//!    and K ratchets `max|ours − ref| / max|ref|`.
//! 4. **`Act::SiluMul`**, Qwen3.8's rule: within `1e-6` relative of the
//!    host `silu(g)·u` in f64 over the clause-1 `g`, `u` (the host rule's
//!    bits): the device `silu_mul` is `g/(1 + expf(−g))·u` in f32, its
//!    `expf` at most ~2 ulp from the f64 exponential, and the `1 +`, the
//!    division and the product round once each — under `4·u + 3·u ≈ 4e-7`
//!    of the result. A rerun is bit-identical.
//! 5. **Ids.** `HOST` rows stay at the sentinel and raise nothing; an id
//!    past the stack raises `ExpertId`, read back as `GpuError::Fault`
//!    naming the site, with the gate·up's rows NaN and the down's at the
//!    sentinel; every other slot is the clean launch's. The next clean run
//!    after `Gpu::take_fault` raises nothing.
//! 6. **NaN `d`.** A NaN `d` block and an inf-`d` row (two super-blocks of
//!    one row with identical bytes and opposite `d` signs: the row's inf
//!    terms cancel into NaN) make exactly their rows NaN in both entries,
//!    every other row bit-equal to the clean stack's. Gate-ups raise
//!    `F32Product`; the down leaves the fault word clear.
//! 7. **Capture.** The three entries captured in one graph replay as three
//!    nodes, bit-identical to the eager launches; a second eager launch
//!    equals the first.
//! 8. **Refusals by name.** A wrong type, short words, `k` off the block,
//!    short `sel` or `y`, a down's activation with fewer columns than slots:
//!    each an `Err(Shape)` of its launcher naming the case.
//! 10. **`Q8Act` downs** (`iq2_xxs_gemv_sel`, `iq2_xs_gemv_sel`,
//!     `iq3_xxs_gemv_sel`, `iq3_s_gemv_sel`, `iq4_xs_gemv_sel`, `q1_0_gemv_sel`, `q2_k_gemv_sel`) at K = 2,048 (GLM's down width) and K = 2,304 (a
//!     partial last lane iteration), 8 slots with one column a slot: the rows
//!     equal the host rule bit for bit (`lane_partial_host` per lane plus the
//!     butterfly), the plane entry over `IqFormat::repack` of the same rows,
//!     and a launch over a wider activation (12 columns, the leg's cap-sized
//!     one) the exact-width launch; `HOST` rows stay at the sentinel, a rerun is
//!     bit-identical. An id past the stack raises `ExpertId` and leaves its
//!     rows at the sentinel; a NaN `d` block and an inf-`d` row make exactly
//!     their rows NaN. One 2 × 4,096-row case (GLM's down rows) carries the
//!     host-rule bits. At K = 512, where a warp takes two rows, experts of 82
//!     rows (the last block part full) and of 81 (a warp a row) carry the first
//!     sentence's checks. The IQ2_XS gate·up carries clauses 1-6 at K = 4,096 (GLM's
//!     gate width) and K = 2,304, and IQ3_XXS at K = 4,096 too.
//! 11. (removed) **Wide activation, gate·up.**
//!     PIN(2026-10-11): removed. The clause held a launch over a 16-column
//!     activation of which two columns are quantized equal to the 2-column
//!     launch, bit for bit, the three formats at K = 2,560 over real rows.
//!     `bloomery_gpu::card_leg`'s `hw_the_leg_writes_each_slots_one_token_rows_at_any_m`
//!     holds that fact through the leg for those formats, the K-quant and the
//!     MXFP4 gate·ups at K = 2,560: its run of one token reads a 40-column
//!     activation of which one column is quantized and equals the same token's
//!     run in one-column buffers, and its runs of 9 and 40 tokens read every
//!     column past the eighth. The clause's rows were ggml-quantized and random
//!     blocks; the leg test's are random blocks, which reach every code of
//!     the three formats.
//! 12. **Capture, `Q8Act` entries.** The IQ2_XS and IQ3_S gate·ups and the
//!     five downs captured in one graph replay as seven nodes, bit-identical
//!     to the eager launches.
//! 13. **IQ2_XXS at Bolt's shapes** (`iq2_xxs_gemv_sel` through
//!     `enqueue_gemv_sel_cols`), seeded stacks at four of the file's
//!     (expert count, width) pairs — (240, 1,536), (304, 2,048), (432, 2,304),
//!     (496, 2,560): every width, the smallest and the largest count. The
//!     routed up: `n` experts of `w` rows at K = 1,024, two tokens of nine
//!     slots each on its token's column (`slots_per_col` 9); the routed down:
//!     `n` experts of 1,024 rows at K = `w`, one token's nine slots a column
//!     each. Per leg: the host rule (bits), a rerun and a wider activation
//!     (bits), the plane kernel `iq2_xxs_rows` over `IqFormat::repack` of the
//!     slots' experts (bits), every output finite and written and `HOST` rows
//!     at the sentinel, and every row of every slot within `dot_ref`'s f64
//!     band (`iq_rows`; the dot bound below), a `PIN(2026-10-16):` per leg
//!     ratcheting `max|ours − ref| / max|ref|`. An id at the layer's own count
//!     raises `ExpertId` and leaves its rows at the sentinel, every other slot
//!     the clean launch's; the down through `enqueue_gemv_sel` equals it
//!     through `enqueue_gemv_sel_cols` at 1, bit for bit. Refused by name: a
//!     `slots_per_col` of 0, nine on another format's down, one column for
//!     two runs, short ids.
//!
//! 14. **IQ4_NL at Lightning's shapes, rows repeated.** `iq4_nl_gemv_sel32` as
//!     the relu² expert's up (rows 1,856 of K = 2,688: 84 blocks, three q
//!     windows, the last partial) and down (2,688 rows of K = 1,856: 58 blocks,
//!     two windows) over columns that repeat a token's row once per slot (ten
//!     slots a token, the form `q5_quantize_q8_rep` writes): clauses 1 and 3 on
//!     those stacks, host-rule bits, rerun, host slots at the sentinel, a wider
//!     activation, the f64 band and its `PIN(2026-10-18)` ratchet.
//!
//! 15. **Q2_0 down** (`q2_0_gemv_sel32`, the Qwen3.8 V3.1 low-bit files' card
//!     down), seeded random `block_q2_0` stacks of 3 experts at K = 640, 2,304
//!     (two lane passes) and 64: clause 1 (the host rule `q2_0_row_dot32_host`
//!     per lane plus the butterfly, bit for bit, at m ∈ {1, 2, 4, 8}, ids
//!     repeating inside a column and across columns, `HOST` included; a rerun
//!     and a wider activation bit-identical) and clause 3's f64 band against
//!     `gguf::dequant_row`'s row (ggml's `dequantize_row_q2_0`), the down
//!     bound below; an id past the stack raises `ExpertId` with its rows left
//!     at the sentinel; a NaN `d` makes exactly one row NaN; a K that is not a
//!     multiple of 64 and another row width are refused by name.
//!
//! 16. **One expert, a dense projection**
//!     (`QuantSelKernels::enqueue_gemv_one_expert`, `site::kgemv`'s and the
//!     head's launch): one stack of 643 rows (a last block of three warps) at K =
//!     2,304 and 2,560 for every raw-block type a dense site takes (the nine of
//!     clause 10 and Q2_0, whose `q2_0_gemv_sel` reads the 128-value
//!     activation), over one column and over three, column `c`'s rows at
//!     `y[c · rows ..]`: the host rule bit for bit (`dot_host`;
//!     [`dot_host_q2_0`] for Q2_0), a rerun bit-identical, every output within
//!     clause 3's gate·up bound of the f64 dot of `gguf::dequant_row`'s row
//!     (itself `iq_rows::ref_dequant`'s bit for bit, for the nine),
//!     and a NaN `d` in row 5 making exactly that row NaN in every column. At
//!     one column an id past the one expert raises `ExpertId` and leaves its
//!     column at the sentinel, and at three too for a type outside
//!     `narrow::INTERLEAVED` (Q1_0); a type on that list is read once for all
//!     three (`cols4.rs`), no id is read and the rows stand. A type with no such
//!     launch (Q4_K) is refused.
//!
//! 17. **The Q2_0 gate·up** (`q2_0_gate_up_sel`, Qwen3.8 and Qwen4 files' low-bit layers) over the
//!     128-value activation the other gate·ups read: 3 experts of 80 rows at K = 2,560 and 2,304, m
//!     ∈ {1, 8} columns × 10 slots with clause 1's ids. The rows equal `act::apply` of the host
//!     rule's two dots ([`dot_host_q2_0`]) bit for bit, a rerun is bit-identical, `HOST` rows stay
//!     at the sentinel, every row lies in clause 3's composed band of the f64 reference, and an id
//!     past the stack raises `ExpertId` with its rows NaN and every other slot the clean launch's.
//!
//! `--bench-kernels [--bench-arm <op>|iq2xxs]` runs no clause: it prices the
//! IQ2_XXS launches at Bolt's shapes (the `bench` module below), lead-only
//! under `tools/ref/time-gate.sh`'s lease.
//! 9. **Route vs host dot, a real file** (`--model <path>`): the Qwen3.8
//!    UD-Q3_K_XL first shard's own stacks, four experts a layer of layers 0
//!    (IQ3_XXS/IQ4_NL), 4 (IQ3_XXS/Q8_0) and 2 (IQ4_XS/Q8_0), read from the
//!    split and uploaded as the plan's word streams. The card entries
//!    (`iq_sel`'s, and `q8_0_gemv_sel32` for the Q8_0 downs) and
//!    `qdot::dot_row` on the same rows, each side through its own activation
//!    quantizer (the device's q8_1 of 128 values the gate·ups and 32 the
//!    downs, qdot's own column for the host), rule-composed for the gate·ups
//!    — per output `|card − host| ≤ bound_card + bound_host`, each side
//!    within its own bound of the f64 reference. `bound_card` is clause 3's
//!    derivation; `bound_host` the same activation term at qdot's block size
//!    (256 the K-quants, 32 the others) with the host kernel's arithmetic
//!    band `γ_n·Σ|leaves|`, `n` and the leaf bound `qwen4exp_host`'s
//!    over-count (`4·k/256 + 12` and `k/32 + 12`, a leaf at most
//!    `127·d_B·Σ_{i∈B}|w_i|`), and for IQ4_XS beside those the kernel's
//!    `maddubs` saturation term ([`iq4xs_saturation`]): its pairs of
//!    `(kv + 128)·q` products saturate the i16 lane on real weights, a
//!    deviation from the dequant reference the term counts exactly — qdot's
//!    iq kernels are ik's rule, which saturates, and the card entries
//!    ggml's, which does not.
//!
//! The bound of clause 3 (gate_iq.rs's derivation). A value `x` of a
//! 128-value q8_1 block with scale `d = amax/127` is stored as `q·d` with
//! `|q·d − x| ≤ (d/2)(1 + 256u)`; with exact weights `w` a dot errs by at
//! most `Σ_B (d_B/2)(1 + 256u) Σ_{i∈B} |w_i|` from the activations (32-value
//! blocks for the down, summed the same way). The rule's integer sums are
//! exact, so the arithmetic adds one rounding per scale product and one per
//! fused multiply-add on a lane (two roundings a block for the down's
//! `(A·d)·e` and its add) and five butterfly adds: at most `γ(2·n_it +
//! 6)·Σ_k |t_k|` for the gate·ups and `γ(3·n_it + 6)·Σ_k |t_k|` for the
//! down, `t_k` the lane terms and `n_it` a lane's sub-blocks or blocks. That
//! is the worst case; the expected error is the random-rounding one, `≈
//! (d/√12)·‖w‖` against a dot of size `≈ rms(x)·‖w‖` — for x uniform on ±2
//! about 0.4 % of a typical dot whatever the format, since the weights
//! enter both sides alike.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_iq_sel", gate::run())
}

#[cfg(feature = "gpu")]
#[path = "shared/bench.rs"]
mod bench_arm;

#[cfg(feature = "gpu")]
mod gate {
    use bloomery_gpu::Gpu;
    use bloomery_gpu::GpuError;
    use bloomery_gpu::fault::{Fault, FaultSite, LAYER_NONE};
    use bloomery_gpu::iq::{IqFormat, IqKernels, IqRows};
    use bloomery_gpu::iq_sel::{
        IQ4_NL_BLOCK_BYTES, IqDown, IqGateUp, Q2_0_BLOCK_BYTES, Q20Down, iq4_nl_row_dot32_host,
        q2_0_row_dot32_host,
    };
    use bloomery_gpu::kquant::act::{self, Act};
    use bloomery_gpu::kquant::{SelDown, walk_a_planes};
    use bloomery_gpu::q5::Q8Blocks32;
    use bloomery_gpu::q8_0_sel32::{Q80SelDown, Q80SelKernels};
    use bloomery_gpu::quant_sel::QuantSelKernels;
    use bloomery_gpu::{DeviceTensor, Q8Act};
    use bloomery_gpu_gates::iq_rows::{
        Col, SYNTH_K, dot_host, dot_ref, ref_dequant, seeded_blocks, set_d, synth_rows as synth_all,
    };
    use bloomery_gpu_gates::rounding::{U, butterfly, gamma};
    use bloomery_gpu_gates::{GateError, bits_equal, checks_failed, verdict};
    use cuda_core::{CudaStream, DeviceBuffer};
    use gguf::Split;
    use gguf::iq_tables::KVALUES_IQ4NL;
    use gguf::quant::{GgmlType, dequant_row, half_to_f32};
    use model::placement::kernels::narrow;
    use runtime::words::stream_words;

    /// Slots a column: a token's run (Qwen3.8 routes ten).
    const SLOTS: usize = 10;
    /// The m sweep of clauses 1 and 3.
    const MS: [usize; 4] = [1, 2, 4, 8];
    /// The cut geometries: ten and nine super-blocks.
    const KS: [usize; 2] = [2560, 2304];
    /// What `h` and `y` hold before a launch, so an output a kernel skips
    /// reads back as these bits.
    const SENT: f32 = 1.0e30;
    /// The bit rule of clauses 1, 2 and 5.
    const CLAMP0: Act = Act::SwigluClamp { limit: 0.0 };
    /// GLM's slots a token: the `Q8Act` downs' slot count (one column a slot).
    const SLOTS_DOWN: usize = 8;
    /// The `Q8Act` downs' widths: GLM's down K and a partial last lane
    /// iteration (nine super-blocks).
    const KS_DOWN: [usize; 2] = [2048, 2304];
    /// The down width at which a warp takes two rows (`iq_sel`'s `down_warp_rows`:
    /// two super-blocks a row).
    const K_PAIRS: usize = 512;
    /// The formats of the gate·ups.
    const GU_FMTS: [IqFormat; 10] = [
        IqFormat::Iq2Xxs,
        IqFormat::Iq2Xs,
        IqFormat::Iq2S,
        IqFormat::Iq1S,
        IqFormat::Iq1M,
        IqFormat::Q1_0,
        IqFormat::Q2K,
        IqFormat::Iq3Xxs,
        IqFormat::Iq3S,
        IqFormat::Iq4Xs,
    ];
    /// The formats of the `Q8Act` downs.
    const Q8_FMTS: [IqFormat; 10] = [
        IqFormat::Iq2Xxs,
        IqFormat::Iq2Xs,
        IqFormat::Iq2S,
        IqFormat::Iq1S,
        IqFormat::Iq1M,
        IqFormat::Q1_0,
        IqFormat::Iq3Xxs,
        IqFormat::Iq3S,
        IqFormat::Iq4Xs,
        IqFormat::Q2K,
    ];
    /// The down's clause-3 row sampling (every 128th row of its stacks).
    const NL_BAND_STRIDE: usize = 128;

    /// PIN(2026-10-06): per format and K, the larger `max|ours − f64 ref| /
    /// max|ref|` of the m-sweep, rounded up. The pins sit above the
    /// derivation's 0.4 % dot class because the reference divides by
    /// `silu(g64)·u64`, small on negative-g rows while the error enters
    /// through `1.1·Eg·|u|`; every row is inside that composed bound (the
    /// `f64_band` column), which is the assertion, the pin the ratchet.
    /// PIN(2026-10-11): the three rows added with GLM's widths (IQ2_XS at K =
    /// 4,096 and 2,304, IQ3_XXS at 4,096), the first run's larger-of-sweep
    /// values 1.43e-2, 1.13e-2 and 1.14e-2 rounded up the way the rows above
    /// were; the assertion is the composed bound, as for them.
    /// PIN(2026-10-12): the two IQ3_S rows (K = 4,096 and 2,304), the first
    /// run's larger-of-sweep values 1.2379e-2 and 7.5603e-3 rounded up as the
    /// rows above (to 1.5e-2 and 9.0e-3); the assertion is the composed bound.
    /// PIN(2026-10-23): the two IQ2_XXS rows (K = 4,096 and 2,304) are
    /// DERIVED, not measured — IQ2_XS's dot class at the same widths (same
    /// grid table, same eight-value sub-block count a row); the assertion is
    /// the composed bound either way. Re-pin from the first run's printed
    /// larger-of-sweep if it exceeds these.
    /// PIN(2026-10-25): the six IQ2_S, IQ1_S and IQ1_M rows (K = 4,096 and
    /// 2,304), the first run's larger-of-sweep values 7.4762e-3 and 7.8782e-3
    /// (IQ2_S), 1.1811e-2 and 8.7798e-3 (IQ1_S), 7.5881e-3 and 7.2450e-3
    /// (IQ1_M) rounded up the way the rows above were; the assertion is the
    /// composed bound.
    /// PIN(2026-12-31): the two Q1_0 rows are DERIVED off the card from this
    /// gate's own rows, columns and ids by the module rule in f64: 5.698e-3 (K =
    /// 4,096) and 6.829e-3 (2,304), rounded up. The two Q2_K rows are DERIVED
    /// from rows of the harness's kinds (64 quantized, 16 of random codes) of
    /// three seeds, 5.9e-3 to 1.10e-2 over both K, rounded up.
    /// PIN(2026-12-31): Q2_K at K = 2,304, from the first run on the harness's own
    /// rows: 1.6005e-2 against the 1.3e-2 the three seeds gave, which did not hold
    /// those rows. The card's values equal the module rule's on the host bit for bit
    /// (`host_rule_bits`) and lie in the f64 band, so the value is the rule's on these
    /// rows, not the kernel's error; rounded up. The assertion is the composed bound.
    const REL_PIN_GU: [(IqFormat, usize, f64); 21] = [
        (IqFormat::Iq3Xxs, 2560, 1.2e-2),
        (IqFormat::Iq3Xxs, 2304, 2.0e-2),
        (IqFormat::Iq3Xxs, 4096, 1.4e-2),
        (IqFormat::Iq4Xs, 2560, 8.0e-3),
        (IqFormat::Iq4Xs, 2304, 1.1e-2),
        (IqFormat::Iq2Xs, 4096, 1.7e-2),
        (IqFormat::Iq2Xs, 2304, 1.4e-2),
        (IqFormat::Iq3S, 4096, 1.5e-2),
        (IqFormat::Iq3S, 2304, 9.0e-3),
        (IqFormat::Iq2Xxs, 4096, 1.7e-2),
        (IqFormat::Iq2Xxs, 2304, 1.4e-2),
        (IqFormat::Iq2S, 4096, 8.0e-3),
        (IqFormat::Iq2S, 2304, 8.5e-3),
        (IqFormat::Iq1S, 4096, 1.3e-2),
        (IqFormat::Iq1S, 2304, 9.5e-3),
        (IqFormat::Iq1M, 4096, 8.0e-3),
        (IqFormat::Iq1M, 2304, 8.0e-3),
        (IqFormat::Q1_0, 4096, 7.0e-3),
        (IqFormat::Q1_0, 2304, 8.0e-3),
        (IqFormat::Q2K, 4096, 1.3e-2),
        (IqFormat::Q2K, 2304, 1.7e-2),
    ];
    /// PIN(2026-10-06): the down's, both K, the dot-level 0.4 % class
    /// widened by the sampled rows' spread.
    /// PIN(2026-10-18): the two Lightning geometries (K = 2,688 and 1,856),
    /// the first run's larger-of-sweep values 6.7653e-3 and 4.3442e-3 rounded
    /// up the way the rows above were; the assertion is the composed bound.
    const REL_PIN_NL: [(usize, f64); 4] =
        [(640, 8.0e-3), (608, 6.5e-3), (2688, 7.5e-3), (1856, 5.0e-3)];

    /// Values seeded by an LCG (Numerical Recipes' constants), uniform on
    /// `lo .. lo + span`.
    fn seeded(n: usize, seed: u32, lo: f32, span: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                lo + ((s >> 8) as f32 / (1u32 << 24) as f32) * span
            })
            .collect()
    }

    /// A byte stream as the card holds it: little-endian words, zero-padded
    /// to the whole words `stream_words` gives.
    fn stream_words_of(bytes: &[u8], rows: usize) -> Result<Vec<u32>, GateError> {
        let total = stream_words(bytes.len() as u64, rows as u64)
            .ok_or("gate_iq_sel: a stack of no rows")? as usize;
        let mut w = vec![0u32; total];
        for (i, c) in bytes.chunks(4).enumerate() {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            w[i] = u32::from_le_bytes(b);
        }
        Ok(w)
    }

    /// One gate·up geometry's stacks: the format's synthetic rows cut to `k`
    /// and cycled into `experts · rpe` rows with a per-expert phase.
    struct GuStack {
        fmt: IqFormat,
        g: Vec<u8>,
        u: Vec<u8>,
        experts: usize,
        rpe: usize,
        k: usize,
    }

    impl GuStack {
        fn row_bytes(&self) -> usize {
            self.k / 256 * self.fmt.block_bytes()
        }

        /// Absolute row `ra`'s file bytes of one stack.
        fn row(&self, up: bool, ra: usize) -> &[u8] {
            let rb = self.row_bytes();
            let bytes = if up { &self.u } else { &self.g };
            &bytes[ra * rb..(ra + 1) * rb]
        }

        /// One stack's words, uploaded.
        fn upload(&self, s: &CudaStream, up: bool) -> Result<DeviceTensor<u32>, GateError> {
            let bytes = if up { &self.u } else { &self.g };
            let rows = self.experts * self.rpe;
            let w = stream_words_of(bytes, rows)?;
            let cols = w.len() / rows;
            Ok(DeviceTensor::upload(s, &w, rows, cols)?)
        }
    }

    /// The synthetic rows of `fmt` (`iq_rows::synth_rows`) cut to `n_sb`
    /// super-blocks, or the error.
    fn synth_rows(fmt: IqFormat, n_sb: usize) -> Result<Vec<Vec<u8>>, GateError> {
        let all = synth_all(fmt)?;
        let bb = fmt.block_bytes();
        let keep = n_sb * bb;
        Ok(all
            .chunks(SYNTH_K / 256 * bb)
            .map(|r| r[..keep].to_vec())
            .collect())
    }

    /// A gate·up stack of `experts · rpe` rows over the format's synthetic
    /// rows, expert `e`'s row `i` the synth row `(17·e + i) % 80` (so two
    /// experts never share a row's bytes), the up stack a phase apart (so a
    /// gate/up mixup shows in the bits, not as a pass).
    fn gu_stack(fmt: IqFormat, k: usize, experts: usize, rpe: usize) -> Result<GuStack, GateError> {
        let rows = synth_rows(fmt, k / 256)?;
        let n = rows.len();
        let mut g = Vec::with_capacity(experts * rpe * k / 256 * fmt.block_bytes());
        let mut u = Vec::new();
        for e in 0..experts {
            for i in 0..rpe {
                g.extend_from_slice(&rows[(17 * e + i) % n]);
                u.extend_from_slice(&rows[(17 * e + i + 29) % n]);
            }
        }
        Ok(GuStack {
            fmt,
            g,
            u,
            experts,
            rpe,
            k,
        })
    }

    /// One IQ4_NL stack: seeded random blocks, finite f16 `d` in ±[2^-10,
    /// 2^-2] (exponent field 5..=13), random nibbles.
    struct NlStack {
        bytes: Vec<u8>,
        experts: usize,
        rpe: usize,
        k_blocks: usize,
    }

    impl NlStack {
        fn k(&self) -> usize {
            32 * self.k_blocks
        }

        fn upload(&self, s: &CudaStream) -> Result<DeviceTensor<u32>, GateError> {
            let rows = self.experts * self.rpe;
            let w = stream_words_of(&self.bytes, rows)?;
            let cols = w.len() / rows;
            Ok(DeviceTensor::upload(s, &w, rows, cols)?)
        }
    }

    fn nl_stack(k_blocks: usize, experts: usize, rpe: usize, seed: u64) -> NlStack {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut bytes = Vec::with_capacity(experts * rpe * k_blocks * IQ4_NL_BLOCK_BYTES);
        for _ in 0..experts * rpe * k_blocks {
            let e = 5 + (next() % 9) as u16;
            let d = ((next() as u16 & 0x8000) | (e << 10) | (next() as u16 & 0x3ff)).to_le_bytes();
            bytes.extend_from_slice(&d);
            for _ in 0..16 {
                bytes.push((next() >> 32) as u8);
            }
        }
        NlStack {
            bytes,
            experts,
            rpe,
            k_blocks,
        }
    }

    /// The q8_1 quantizer's Q4_K slot of value-order word `v` (gate_iq's).
    fn q4_slot(v: usize) -> usize {
        256 * (v >> 8) + 32 * (v & 7) + 8 * ((v >> 6) & 3) + ((v >> 3) & 7)
    }

    /// A `Q8Act`'s device-quantized columns read back through
    /// `walk_a_planes`: value-order codes and block scales a column.
    fn act_cols(act: &Q8Act, s: &CudaStream) -> Result<Vec<Col>, GateError> {
        let (q4, _s8, d8) = walk_a_planes(act);
        let (q4, d8) = (q4.to_host_vec(s)?, d8.to_host_vec(s)?);
        let (m, k) = (act.m(), 256 * act.n_sb());
        let col_words = 256 * (k / 256).div_ceil(4);
        let mut cols = Vec::with_capacity(m);
        for c in 0..m {
            let mut xq = vec![0i8; k];
            for v in 0..k / 4 {
                let b = q4[c * col_words + q4_slot(v)].to_le_bytes();
                for i in 0..4 {
                    xq[4 * v + i] = b[i] as i8;
                }
            }
            cols.push((xq, d8[c * k / 128..(c + 1) * k / 128].to_vec()));
        }
        Ok(cols)
    }

    /// `cols` columns of `k` values quantized by the engine's plain 32-value
    /// q8_1 quantizer and read back: the activation and its value-order
    /// codes and block scales a column.
    fn blocks32_cols(
        gpu: &Gpu,
        x: &[f32],
        k: usize,
        cols: usize,
    ) -> Result<(Q8Blocks32, Vec<Col>), GateError> {
        let s = gpu.stream();
        let xd = DeviceBuffer::from_host(s, &x[..cols * k])?;
        let mut act = Q8Blocks32::with_slots(s, k, cols)?;
        gpu.q5()
            .enqueue_quantize_q8(s, &xd, &mut act, gpu.unlabelled_sink())?;
        s.synchronize()?;
        let h = act.readback(s)?;
        let out = (0..cols).map(|c| h.column(c, k, cols)).collect();
        Ok((act, out))
    }

    /// The gate·up entry's output for `sel` into a SENT-filled buffer,
    /// synchronized: the rows and the fault word.
    fn gate_up(
        c: &Ctx,
        st: &GuStack,
        wg: &DeviceTensor<u32>,
        wu: &DeviceTensor<u32>,
        act: &Q8Act,
        sel: &[u32],
        rule: Act,
    ) -> Result<(Vec<f32>, Option<Fault>), GateError> {
        let stream = c.gpu.stream();
        let sel_dev = DeviceBuffer::from_host(stream, sel)?;
        let mut h = DeviceBuffer::from_host(stream, &vec![SENT; sel.len() * st.rpe])?;
        c.iqsel.enqueue_gate_up(
            stream,
            &IqGateUp {
                ty: st.fmt.ggml(),
                wg,
                wu,
                act,
                sel: &sel_dev,
                n_slots: sel.len(),
                rows_per_expert: st.rpe,
                slots_per_col: SLOTS,
                rule,
            },
            c.gpu.unlabelled_sink(),
            &mut h,
        )?;
        stream.synchronize()?;
        Ok((h.to_host_vec(stream)?, c.gpu.take_fault()?))
    }

    /// The down entry's output for `sel` into a SENT-filled buffer,
    /// synchronized: the rows and the fault word.
    fn down(
        c: &Ctx,
        st: &NlStack,
        w: &DeviceTensor<u32>,
        act: &Q8Blocks32,
        sel: &[u32],
    ) -> Result<(Vec<f32>, Option<Fault>), GateError> {
        let stream = c.gpu.stream();
        let sel_dev = DeviceBuffer::from_host(stream, sel)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; sel.len() * st.rpe])?;
        c.iqsel.enqueue_down(
            stream,
            &IqDown {
                w,
                act,
                sel: &sel_dev,
                n_slots: sel.len(),
                rows_per_expert: st.rpe,
            },
            c.gpu.unlabelled_sink(),
            &mut y,
        )?;
        stream.synchronize()?;
        Ok((y.to_host_vec(stream)?, c.gpu.take_fault()?))
    }

    /// The clause-1 ids of m columns: repeats inside a column and across
    /// columns (the last slot cycles with the column), `HOST` at slot 8 of
    /// every column.
    fn sel_of(m: usize, experts: usize) -> Vec<u32> {
        let fold = |v: u32| {
            if v == u32::MAX || experts >= 4 {
                v
            } else {
                v % experts as u32
            }
        };
        (0..m)
            .flat_map(|c| {
                [0u32, 1, 2, 3, 2, 1, 0, u32::MAX, (c % experts) as u32, 2]
                    .iter()
                    .map(|&v| fold(v))
                    .collect::<Vec<u32>>()
            })
            .collect()
    }

    /// The gate·up's host rule over `sel`: `SENT` for `HOST` slots and ids
    /// past the stack, `act::apply` of the two host-rule dots elsewhere.
    fn gu_host(st: &GuStack, cols: &[Col], sel: &[u32], rule: Act) -> Vec<f32> {
        let (act, limit) = rule.code("gate_iq_sel").expect("a rule the device runs");
        let mut h = vec![SENT; sel.len() * st.rpe];
        for (s, &id) in sel.iter().enumerate() {
            if id == u32::MAX || id as usize >= st.experts {
                continue;
            }
            let col = &cols[s / SLOTS];
            for r in 0..st.rpe {
                let ra = id as usize * st.rpe + r;
                let g = dot_host(st.fmt, st.row(false, ra), col);
                let u = dot_host(st.fmt, st.row(true, ra), col);
                h[s * st.rpe + r] = act::apply(act, limit, g, u);
            }
        }
        h
    }

    /// The down's host rule over `sel`: `SENT` for `HOST` slots and ids
    /// past the stack.
    fn down_host(st: &NlStack, w: &[u32], cols: &[Col], sel: &[u32]) -> Vec<f32> {
        let mut y = vec![SENT; sel.len() * st.rpe];
        for (s, &id) in sel.iter().enumerate() {
            if id == u32::MAX || id as usize >= st.experts {
                continue;
            }
            let col = &cols[s];
            for r in 0..st.rpe {
                let ra = id as usize * st.rpe + r;
                y[s * st.rpe + r] = butterfly(std::array::from_fn(|lane| {
                    iq4_nl_row_dot32_host(w, &col.0, &col.1, st.k_blocks, ra, lane)
                }));
            }
        }
        y
    }

    /// `silu` in f64 (the clause-3 and clause-4 references).
    fn silu64(g: f64) -> f64 {
        g / (1.0 + (-g).exp())
    }

    /// The first index two f32 vectors differ at, printed for a failed bits
    /// check.
    fn mismatch(what: &str, a: &[f32], b: &[f32]) -> String {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x.to_bits() != y.to_bits() {
                return format!(
                    " {what}[{i}]: {x:e} ({:#010x}) vs {y:e} ({:#010x})",
                    x.to_bits(),
                    y.to_bits()
                );
            }
        }
        String::new()
    }

    /// A fault as the gate prints it.
    fn shown(f: &Option<Fault>) -> String {
        match f {
            None => "none".to_string(),
            Some(f) => format!("{f:#}"),
        }
    }

    /// `true` when every `HOST` slot's rows still hold the sentinel.
    fn host_slots_sent(sel: &[u32], out: &[f32], rpe: usize) -> bool {
        sel.iter()
            .enumerate()
            .filter(|&(_, &id)| id == u32::MAX)
            .all(|(si, _)| {
                out[si * rpe..(si + 1) * rpe]
                    .iter()
                    .all(|&v| v.to_bits() == SENT.to_bits())
            })
    }

    struct Ctx {
        gpu: Gpu,
        iqsel: QuantSelKernels,
        iq: IqKernels,
        q80: Q80SelKernels,
    }

    /// One side's dot band of a dequantized row `w` with an activation
    /// column `x` quantized in `block`-value blocks of scale `amax/127`: the
    /// activation term `Σ_B (d_B/2)(1+256u)·Σ_{i∈B}|w_i|` plus the kernel's
    /// arithmetic band `γ_n·Σ|leaves|`, `n` over-counted as
    /// `qwen4exp_host`'s (`4·k/256 + 12` at 256, `k/32 + 12` at 32). The
    /// iq and K-quant kernels sum each block's `ŵ·x̂` in exact integers
    /// under one scale product a term pair (the value sum and the min
    /// term's block sums, `dot_iq4xs_q8k_emul`), so a leaf's magnitude is
    /// the block's real value: at most `max|x̂|·Σ_{i∈B}|w_i|`, and
    /// `|x̂| ≤ 127·d_B` (clause 9).
    fn host_dot_band(w: &[f32], x: &[f32], block: usize) -> f64 {
        let n = if block == 256 {
            4 * w.len() / 256 + 12
        } else {
            w.len() / 32 + 12
        };
        let (mut act_t, mut leaf_t) = (0.0f64, 0.0f64);
        for (wb, xb) in w.chunks(block).zip(x.chunks(block)) {
            let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let d = f64::from(amax / 127.0);
            let sw: f64 = wb.iter().map(|&v| f64::from(v.abs())).sum();
            act_t += d / 2.0 * (1.0 + 256.0 * U) * sw;
            leaf_t += 127.0 * d * sw;
        }
        act_t + gamma(n) * leaf_t
    }

    /// The IQ4_XS host dot's saturation term (clause 9): qdot's kernel sums
    /// each pair of `(kv + 128)·q` products in one i16 `maddubs` lane, which
    /// saturates at 32,767 — `kv`'s largest entry is 113, a code at most
    /// 127, a pair at most `2·241·127 = 61,214` — and a pair that passes it
    /// loses its excess to the clamp, `dot_iq4xs_q8k_emul`'s own mirror of
    /// the instruction. The excess is an exact integer over the row's codes
    /// and the column's codes (`quantize_col_scalar`, the bit-identical
    /// twin the crate documents); each pair's weight in the dot is
    /// `d·dy·sc`, so this returns the lost excess times that scale, block
    /// by block. IQ3_XXS cannot saturate (`|kv + 64| ≤ 71`, a pair at most
    /// `2·71·127 = 18,034`), and the 32-value cells fold the weight's sign
    /// into the activation with `|w| ≤ 128` (`2·128·127 = 32,512`), so the
    /// downs need no term.
    fn iq4xs_saturation(row: &[u8], x: &[f32]) -> f64 {
        let kb = x.len() / 256;
        let mut cb = vec![0u8; qdot::col_bytes(GgmlType::IQ4_XS, x.len())];
        qdot::quantize_col_scalar(GgmlType::IQ4_XS, x, &mut cb);
        const KV: [i32; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let mut out = 0.0f64;
        for i in 0..kb {
            let blk = &row[136 * i..136 * (i + 1)];
            let d = f64::from(half_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
            let dy = f64::from(f32::from_le_bytes(
                cb[296 * i..296 * i + 4]
                    .try_into()
                    .expect("the block's scale"),
            ));
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let sc = |b: usize| {
                let lo = (scales_l[b / 2] >> (4 * (b % 2))) & 0x0f;
                let hi = ((scales_h >> (2 * b)) & 3) as u8;
                i32::from(lo | (hi << 4)) - 32
            };
            for b in 0..8 {
                let qs = &blk[8 + 16 * b..8 + 16 * b + 16];
                let qc = |n: usize| i32::from(cb[296 * i + 8 + 32 * b + n] as i8);
                for p in 0..16 {
                    let mut v = 0i64;
                    for j in [2 * p, 2 * p + 1] {
                        let kv = if j < 16 {
                            KV[usize::from(qs[j] & 0x0f)]
                        } else {
                            KV[usize::from(qs[j - 16] >> 4)]
                        };
                        v += i64::from(kv + 128) * i64::from(qc(j));
                    }
                    let excess = v.unsigned_abs().saturating_sub(32_767);
                    out += f64::from(u32::try_from(excess).unwrap_or(0))
                        * (d * dy * f64::from(sc(b))).abs();
                }
            }
        }
        out
    }

    /// One stack of the real file over four experts, as the plan uploads it:
    /// their file bytes in id order, the word stream, and the per-row byte
    /// width of its type.
    struct FileStack {
        ty: GgmlType,
        k: usize,
        rows_per: usize,
        words: Vec<u32>,
        bytes: Vec<u8>,
        per: usize,
        row_bytes: usize,
    }

    /// Layer `l`'s stack `name` of `ty` over `ids`, read from `split`.
    fn file_stack(
        inputs: &model::arch::qwen35moe::place::PlanInputs,
        split: &Split,
        name: &str,
        ty: GgmlType,
        ids: &[u32],
    ) -> Result<FileStack, GateError> {
        let t = inputs
            .model
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| format!("the file holds no {name}"))?;
        if t.ty != ty {
            return Err(format!("{name} is {}, the clause reads a {ty} stack", t.ty).into());
        }
        let experts = inputs.model.experts;
        let per = usize::try_from(t.file_bytes / experts).unwrap_or(0);
        let (s, info) = split
            .find(name)
            .ok_or_else(|| format!("the split holds no {name}"))?;
        let whole = split
            .shard(s)
            .ok_or_else(|| format!("shard {s}"))?
            .data(info)
            .map_err(|e| format!("{name}: {e}"))?;
        let mut bytes = Vec::with_capacity(per * ids.len());
        for &id in ids {
            let at = id as usize * per;
            bytes.extend_from_slice(
                whole
                    .get(at..at + per)
                    .ok_or_else(|| format!("{name}: expert {id} past its bytes"))?,
            );
        }
        let (k, rows_per) = (
            usize::try_from(t.dims[0]).unwrap_or(0),
            usize::try_from(t.dims[1]).unwrap_or(0),
        );
        let row_bytes =
            (k as u64 / ty.blck_size().unwrap_or(1) * ty.type_size().unwrap_or(1)) as usize;
        let rows = rows_per * ids.len();
        let words = stream_words_of(&bytes, rows)?;
        Ok(FileStack {
            ty,
            k,
            rows_per,
            words,
            bytes,
            per,
            row_bytes,
        })
    }

    impl FileStack {
        /// Expert `e`'s row `r`, its file bytes and its dequantized values.
        fn row(&self, e: usize, r: usize) -> &[u8] {
            &self.bytes[self.per * e + r * self.row_bytes..][..self.row_bytes]
        }

        fn dequant(&self, e: usize, r: usize, out: &mut [f32]) -> Result<(), GateError> {
            dequant_row(self.ty, self.row(e, r), out).map_err(|e| e.to_string().into())
        }

        /// The device upload of the four experts' rows.
        fn upload(&self, s: &CudaStream) -> Result<DeviceTensor<u32>, GateError> {
            let rows = self.rows_per * 4;
            Ok(DeviceTensor::upload(
                s,
                &self.words,
                rows,
                self.words.len() / rows,
            )?)
        }
    }

    /// The rule-composed band of one side's `h` against the f64 reference
    /// (clause 3's composition, `silu' ≤ 1.1`): `1.1·Eg·|u| + |silu(g)|·Eu`
    /// over that side's own two dot bands.
    fn silu_band(eg: f64, g64: f64, eu: f64, u64v: f64) -> f64 {
        1.1 * eg * u64v.abs() + silu64(g64).abs() * eu
    }

    /// Clause 9 (module doc): the route-vs-host dots over the real file's
    /// own stacks. Returns whether every assertion held.
    fn check_real_file(c: &Ctx, path: &str) -> Result<bool, GateError> {
        let split = Split::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let inputs = model::arch::qwen35moe::place::PlanInputs::describe(&split)
            .map_err(|e| format!("describe {path}: {e}"))?;
        let ids: [u32; 4] = [0, 1, 17, 299];
        // The layer, its gate·up type and its down type, as the design
        // table reads the file.
        let layers: [(usize, GgmlType, GgmlType); 3] = [
            (0, GgmlType::IQ3_XXS, GgmlType::IQ4_NL),
            (4, GgmlType::IQ3_XXS, GgmlType::Q8_0),
            (2, GgmlType::IQ4_XS, GgmlType::Q8_0),
        ];
        let s = c.gpu.stream();
        let mut ok = true;
        for (l, gu_ty, down_ty) in layers {
            let [gn, un, dn] = [
                model::arch::qwen35moe::names::ffn_gate_exps(l),
                model::arch::qwen35moe::names::ffn_up_exps(l),
                model::arch::qwen35moe::names::ffn_down_exps(l),
            ];
            let (g, u, d) = (
                file_stack(&inputs, &split, &gn, gu_ty, &ids)?,
                file_stack(&inputs, &split, &un, gu_ty, &ids)?,
                file_stack(&inputs, &split, &dn, down_ty, &ids)?,
            );
            let (mut card_max, mut host_max, mut cross_max, mut ref_max) =
                (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            let (mut card_ok, mut host_ok, mut cross_ok) = (true, true, true);
            let (mut worst_si, mut worst_r, mut worst) = (0usize, 0usize, f64::NEG_INFINITY);
            let (mut worst_part, mut worst_vals) = (String::new(), String::new());

            // The gate·ups: four columns of ten slots, every slot one of the
            // four experts, the card leg's own rule composing the dots.
            let m = 4usize;
            let fmt = match gu_ty {
                GgmlType::IQ3_XXS => IqFormat::Iq3Xxs,
                _ => IqFormat::Iq4Xs,
            };
            let x = seeded(m * g.k, 5101 + l as u32, -2.0, 4.0);
            let xd = DeviceBuffer::from_host(s, &x)?;
            let mut act = Q8Act::with_k(s, m, g.k)?;
            c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
            s.synchronize()?;
            let cols = act_cols(&act, s)?;
            let sel: Vec<u32> = (0..m)
                .flat_map(|_| [0u32, 1, 2, 3, 0, 1, 2, 3, 0, 1])
                .collect();
            let sel_dev = DeviceBuffer::from_host(s, &sel)?;
            let (wg, wu) = (g.upload(s)?, u.upload(s)?);
            let mut h = DeviceBuffer::from_host(s, &vec![SENT; sel.len() * g.rows_per])?;
            c.iqsel.enqueue_gate_up(
                s,
                &IqGateUp {
                    ty: gu_ty,
                    wg: &wg,
                    wu: &wu,
                    act: &act,
                    sel: &sel_dev,
                    n_slots: sel.len(),
                    rows_per_expert: g.rows_per,
                    slots_per_col: SLOTS,
                    rule: Act::SiluMul,
                },
                c.gpu.unlabelled_sink(),
                &mut h,
            )?;
            s.synchronize()?;
            let h_card = h.to_host_vec(s)?;
            // The host's own columns, qdot's quantizer a token.
            let host_cols: Vec<Vec<u8>> = (0..m)
                .map(|col| {
                    let mut cb = vec![0u8; qdot::col_bytes(gu_ty, g.k)];
                    qdot::quantize_col(gu_ty, &x[col * g.k..][..g.k], &mut cb);
                    cb
                })
                .collect();
            let mut w_f32 = vec![0.0f32; g.k];
            let mut w_up = vec![0.0f32; u.k];
            for (si, &e) in sel.iter().enumerate() {
                let col = si / SLOTS;
                for r in 0..g.rows_per {
                    // The f64 reference and the card's band: clause 3's
                    // machinery over the same rows.
                    g.dequant(e as usize, r, &mut w_f32)?;
                    let (g64, eg) = dot_ref(
                        fmt,
                        g.row(e as usize, r),
                        &w_f32,
                        &x[col * g.k..],
                        &cols[col],
                    );
                    u.dequant(e as usize, r, &mut w_up)?;
                    let (u64v, eu) = dot_ref(
                        fmt,
                        u.row(e as usize, r),
                        &w_up,
                        &x[col * g.k..],
                        &cols[col],
                    );
                    let hv = f64::from(h_card[si * g.rows_per + r]);
                    let reference = silu64(g64) * u64v;
                    let bound_card = 1.1 * eg * u64v.abs()
                        + silu64(g64).abs() * eu
                        + 16.0 * U * (g64 * u64v).abs().max(hv.abs());
                    // The host's dots and their band over its own columns.
                    let (gh, uh) = (
                        f64::from(
                            qdot::dot_row(g.ty, g.row(e as usize, r), &host_cols[col], g.k)
                                .expect("a fused dot"),
                        ),
                        f64::from(
                            qdot::dot_row(u.ty, u.row(e as usize, r), &host_cols[col], u.k)
                                .expect("a fused dot"),
                        ),
                    );
                    let (ehg, ehu) = (
                        host_dot_band(&w_f32, &x[col * g.k..], 256)
                            + if gu_ty == GgmlType::IQ4_XS {
                                iq4xs_saturation(
                                    g.row(e as usize, r),
                                    &x[col * g.k..(col + 1) * g.k],
                                )
                            } else {
                                0.0
                            },
                        host_dot_band(&w_up, &x[col * u.k..], 256)
                            + if gu_ty == GgmlType::IQ4_XS {
                                iq4xs_saturation(
                                    u.row(e as usize, r),
                                    &x[col * u.k..(col + 1) * u.k],
                                )
                            } else {
                                0.0
                            },
                    );
                    let host_h = silu64(gh) * uh;
                    let bound_host = silu_band(ehg, gh, ehu, uh);
                    let host_err = (host_h - reference).abs();
                    if host_err - bound_host > worst {
                        (worst_si, worst_r, worst) = (si, r, host_err - bound_host);
                        worst_part = "gu".to_string();
                        worst_vals = format!(
                            "g64 {g64:.4} u64 {u64v:.4} gh {gh:.4} eg {eg:.3e} uh {uh:.4} eu \
                             {eu:.3e} host {host_h:.4} ref {reference:.4} band {bound_host:.3e} \
                             row_u {row_u:02x?} x {xv:?} w_up {wu:?} w_tail {wt:?} x_tail {xt:?}",
                            row_u = &u.row(e as usize, r)[..16],
                            xv = &x[col * g.k..][..4],
                            wu = &w_up[..2],
                            wt = &w_up[1000..1004],
                            xt = &x[col * g.k + 1000..][..4],
                        );
                    }
                    card_ok &= (hv - reference).abs() <= bound_card;
                    host_ok &= host_err <= bound_host;
                    cross_ok &= (hv - host_h).abs() <= bound_card + bound_host;
                    card_max = card_max.max((hv - reference).abs());
                    host_max = host_max.max(host_err);
                    cross_max = cross_max.max((hv - host_h).abs());
                    ref_max = ref_max.max(reference.abs());
                }
            }

            // The downs: one column a slot, the IQ4_NL entry or the Q8_0
            // one against qdot's own column.
            let n_slots = sel.len();
            let x = seeded(n_slots * d.k, 5201 + l as u32, -2.0, 4.0);
            let (act_d, cols_d) = blocks32_cols(&c.gpu, &x, d.k, n_slots)?;
            let wd = d.upload(s)?;
            let mut y = DeviceBuffer::from_host(s, &vec![SENT; n_slots * d.rows_per])?;
            match down_ty {
                GgmlType::IQ4_NL => {
                    c.iqsel.enqueue_down(
                        s,
                        &IqDown {
                            w: &wd,
                            act: &act_d,
                            sel: &sel_dev,
                            n_slots,
                            rows_per_expert: d.rows_per,
                        },
                        c.gpu.unlabelled_sink(),
                        &mut y,
                    )?;
                }
                GgmlType::Q8_0 => {
                    c.q80.enqueue_gemv_q8_0_sel32(
                        s,
                        &Q80SelDown {
                            w: &wd,
                            act: &act_d,
                            sel: &sel_dev,
                            n_slots,
                            rows_per_expert: d.rows_per,
                        },
                        c.gpu.unlabelled_sink(),
                        &mut y,
                    )?;
                }
                other => panic!("the down clause reads IQ4_NL or Q8_0, not {other}"),
            }
            s.synchronize()?;
            let y_card = y.to_host_vec(s)?;
            let host_cols: Vec<Vec<u8>> = (0..n_slots)
                .map(|si| {
                    let mut cb = vec![0u8; qdot::col_bytes(down_ty, d.k)];
                    qdot::quantize_col(down_ty, &x[si * d.k..][..d.k], &mut cb);
                    cb
                })
                .collect();
            let mut w_d = vec![0.0f32; d.k];
            for (si, &e) in sel.iter().enumerate() {
                for r in 0..d.rows_per {
                    d.dequant(e as usize, r, &mut w_d)?;
                    let mut reference = 0.0f64;
                    for (wi, xi) in w_d.iter().zip(&x[si * d.k..][..d.k]) {
                        reference += f64::from(*wi) * f64::from(*xi);
                    }
                    let yv = f64::from(y_card[si * d.rows_per + r]);
                    let yh = f64::from(
                        qdot::dot_row(d.ty, d.row(e as usize, r), &host_cols[si], d.k)
                            .expect("a fused dot"),
                    );
                    // The card's band over the read-back column: the
                    // activation term of its 32-value blocks and its
                    // `(A·d_w)·e` terms bounded by `127·|e_B|·Σ|w|`, the
                    // arithmetic `γ(3·n_it + 6)` (check_nl's derivation).
                    let kb = d.k / 32;
                    let (mut act_t, mut mag) = (0.0f64, 0.0f64);
                    for b in 0..kb {
                        let e_b = f64::from(cols_d[si].1[b]);
                        let sw: f64 = w_d[32 * b..32 * b + 32]
                            .iter()
                            .map(|&v| f64::from(v.abs()))
                            .sum();
                        act_t += e_b / 2.0 * (1.0 + 256.0 * U) * sw;
                        mag += 127.0 * e_b * sw;
                    }
                    let n_it = kb.div_ceil(32);
                    let bound_card = act_t + gamma(3 * n_it + 6) * mag;
                    let bound_host =
                        host_dot_band(&w_d, &x[si * d.k..][..d.k], qdot::k_granularity(down_ty));
                    let host_err = (yh - reference).abs();
                    if host_err - bound_host > worst {
                        (worst_si, worst_r, worst) = (si, r, host_err - bound_host);
                        worst_part = "down".to_string();
                        worst_vals = format!(
                            "yh {yh:.4} ref {reference:.4} band {bound_host:.3e} card {yv:.4}"
                        );
                    }
                    card_ok &= (yv - reference).abs() <= bound_card;
                    host_ok &= host_err <= bound_host;
                    cross_ok &= (yv - yh).abs() <= bound_card + bound_host;
                    card_max = card_max.max((yv - reference).abs());
                    host_max = host_max.max(host_err);
                    cross_max = cross_max.max((yv - yh).abs());
                    ref_max = ref_max.max(reference.abs());
                }
            }
            let no_fault = c.gpu.take_fault()?.is_none();
            ok &= card_ok && host_ok && cross_ok && no_fault;
            if !host_ok {
                println!(
                    "real[l={l}] worst host offender ({worst_part}): slot {worst_si} row \
                     {worst_r}, over its band by {worst:.3e}: {worst_vals}",
                );
            }
            println!(
                "real[l={l} gu={gu_ty} down={down_ty}] card_band={} host_band={} cross_band={}                  fault=none {}",
                verdict(card_ok),
                verdict(host_ok),
                verdict(cross_ok),
                verdict(card_ok && host_ok && cross_ok && no_fault),
            );
            println!(
                "real[l={l}] max errs card {card_max:.3e} host {host_max:.3e} cross                  {cross_max:.3e} against |ref| {ref_max:.3e}",
            );
        }
        Ok(ok)
    }

    /// for the 640-row case, whose rows the 4 × 80 geometries already
    /// cover), and the geometry's largest relative error for clause 3's pin.
    fn check_gu(
        c: &Ctx,
        st: &GuStack,
        wg: &DeviceTensor<u32>,
        wu: &DeviceTensor<u32>,
        cross: bool,
        band: bool,
    ) -> Result<(bool, f64), GateError> {
        let s = c.gpu.stream();
        let (mut ok, mut rel) = (true, 0.0f64);
        for &m in MS.iter() {
            let x = seeded(m * st.k, 7001 + st.k as u32 + m as u32, -2.0, 4.0);
            let xd = DeviceBuffer::from_host(s, &x)?;
            let mut act = Q8Act::with_k(s, m, st.k)?;
            c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
            s.synchronize()?;
            let cols = act_cols(&act, s)?;
            let sel = sel_of(m, st.experts);
            let (h, fault) = gate_up(c, st, wg, wu, &act, &sel, CLAMP0)?;
            let (again, fault2) = gate_up(c, st, wg, wu, &act, &sel, CLAMP0)?;
            let host = gu_host(st, &cols, &sel, CLAMP0);
            let bits = bits_equal(&h, &host);
            let rerun = bits_equal(&h, &again);
            let sentinel = host_slots_sent(&sel, &h, st.rpe);
            let no_fault = fault.is_none() && fault2.is_none();
            ok &= bits && rerun && sentinel && no_fault;

            // Clause 2: the plane kernels over repack of the same rows, m
            // columns, one launch an expert; the _sel h must equal apply of
            // their dots.
            let mut cross_bits = true;
            let mut cross_want = None;
            if cross && m == MS[3] {
                let (q4, _s8, d8) = walk_a_planes(&act);
                let (qd, d8d) = (
                    DeviceBuffer::from_host(s, &q4.to_host_vec(s)?)?,
                    DeviceBuffer::from_host(s, &d8.to_host_vec(s)?)?,
                );
                let mut expert_y = Vec::with_capacity(st.experts);
                let rb = st.row_bytes();
                for e in 0..st.experts {
                    let rg = IqRows::upload(
                        s,
                        st.fmt,
                        &st.g[e * st.rpe * rb..][..st.rpe * rb],
                        st.rpe,
                        st.k,
                    )?;
                    let ru = IqRows::upload(
                        s,
                        st.fmt,
                        &st.u[e * st.rpe * rb..][..st.rpe * rb],
                        st.rpe,
                        st.k,
                    )?;
                    let mut yg = DeviceBuffer::from_host(s, &vec![0.0f32; m * st.rpe])?;
                    let mut yu = DeviceBuffer::from_host(s, &vec![0.0f32; m * st.rpe])?;
                    c.iq.enqueue_rows(s, &rg, &qd, &d8d, m, &mut yg)?;
                    c.iq.enqueue_rows(s, &ru, &qd, &d8d, m, &mut yu)?;
                    expert_y.push((yg.to_host_vec(s)?, yu.to_host_vec(s)?));
                }
                let mut want = vec![SENT; h.len()];
                for (si, &id) in sel.iter().enumerate() {
                    if id == u32::MAX {
                        continue;
                    }
                    let (yg, yu) = &expert_y[id as usize];
                    let col = si / SLOTS;
                    for r in 0..st.rpe {
                        want[si * st.rpe + r] = act::apply(
                            CLAMP0
                                .code("gate_iq_sel")
                                .expect("a rule the device runs")
                                .0,
                            0.0,
                            yg[col * st.rpe + r],
                            yu[col * st.rpe + r],
                        );
                    }
                }
                cross_bits = bits_equal(&h, &want);
                cross_want = Some(want);
                ok &= cross_bits;
            }

            // Clause 3: the f64 band over every slot's row and its column.
            let (mut err_max, mut ref_max, mut in_bound) = (0.0f64, 0.0f64, true);
            if band {
                let mut w_f32 = vec![0.0f32; st.k];
                for (si, &id) in sel.iter().enumerate() {
                    if id == u32::MAX {
                        continue;
                    }
                    let col = si / SLOTS;
                    for r in 0..st.rpe {
                        let ra = id as usize * st.rpe + r;
                        let (gbytes, ubytes) = (st.row(false, ra), st.row(true, ra));
                        ref_dequant(st.fmt, gbytes, &mut w_f32)?;
                        let (g64, eg) =
                            dot_ref(st.fmt, gbytes, &w_f32, &x[col * st.k..], &cols[col]);
                        ref_dequant(st.fmt, ubytes, &mut w_f32)?;
                        let (u64v, eu) =
                            dot_ref(st.fmt, ubytes, &w_f32, &x[col * st.k..], &cols[col]);
                        let hv = f64::from(h[si * st.rpe + r]);
                        let reference = silu64(g64) * u64v;
                        let bound = 1.1 * eg * u64v.abs()
                            + silu64(g64).abs() * eu
                            + 16.0 * U * (g64 * u64v).abs().max(hv.abs());
                        let err = (hv - reference).abs();
                        in_bound &= err <= bound;
                        err_max = err_max.max(err);
                        ref_max = ref_max.max(reference.abs());
                    }
                }
                ok &= in_bound;
                rel = (err_max / ref_max).max(rel);
            }
            let name = st.fmt.ggml().name().unwrap_or("?");
            println!(
                "gu[{name} k={} experts={} rpe={} m={m}] host_rule_bits={} rerun={} \
                 host_slots_sentinel={} cross_layout={} f64_band={} fault=\"{}\" {}{}",
                st.k,
                st.experts,
                st.rpe,
                verdict(bits),
                verdict(rerun),
                verdict(sentinel),
                if cross && m == MS[3] {
                    verdict(cross_bits)
                } else {
                    "n/a"
                },
                verdict(in_bound),
                shown(&fault),
                mismatch("host_rule", &h, &host),
                cross_want
                    .as_ref()
                    .map_or(String::new(), |w| mismatch("cross", &h, w)),
            );
        }
        Ok((ok, rel))
    }

    /// Clause 4: `Act::SiluMul` within its band of the host `silu(g)·u`.
    fn check_silu(
        c: &Ctx,
        st: &GuStack,
        wg: &DeviceTensor<u32>,
        wu: &DeviceTensor<u32>,
    ) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let m = 4usize;
        let x = seeded(m * st.k, 8801 + st.k as u32, -2.0, 4.0);
        let xd = DeviceBuffer::from_host(s, &x)?;
        let mut act = Q8Act::with_k(s, m, st.k)?;
        c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
        s.synchronize()?;
        let cols = act_cols(&act, s)?;
        let sel = sel_of(m, st.experts);
        let (h, fault) = gate_up(c, st, wg, wu, &act, &sel, Act::SiluMul)?;
        let (again, _) = gate_up(c, st, wg, wu, &act, &sel, Act::SiluMul)?;
        let (mut err_max, mut ref_max) = (0.0f64, 0.0f64);
        for (si, &id) in sel.iter().enumerate() {
            if id == u32::MAX {
                continue;
            }
            let col = &cols[si / SLOTS];
            for r in 0..st.rpe {
                let ra = id as usize * st.rpe + r;
                let g = f64::from(dot_host(st.fmt, st.row(false, ra), col));
                let u = f64::from(dot_host(st.fmt, st.row(true, ra), col));
                let reference = silu64(g) * u;
                err_max = err_max.max((f64::from(h[si * st.rpe + r]) - reference).abs());
                ref_max = ref_max.max(reference.abs());
            }
        }
        let rel = err_max / ref_max;
        let in_band = rel <= 1.0e-6;
        let rerun = bits_equal(&h, &again);
        let name = st.fmt.ggml().name().unwrap_or("?");
        let pass = in_band && rerun && fault.is_none();
        println!(
            "silu[{name} k={} m={m}] rel={rel:.3e} band=1e-6 {} rerun={} fault=\"{}\" {}",
            st.k,
            verdict(in_band),
            verdict(rerun),
            shown(&fault),
            verdict(pass),
        );
        Ok(pass)
    }

    /// Clauses 1 and 3 over one IQ4_NL geometry (the band on every
    /// `NL_BAND_STRIDE`-th row, module doc).
    fn check_nl(
        c: &Ctx,
        st: &NlStack,
        w: &DeviceTensor<u32>,
        rep: usize,
    ) -> Result<(bool, f64), GateError> {
        let w_host = stream_words_of(&st.bytes, st.experts * st.rpe)?;
        let (mut ok, mut rel) = (true, 0.0f64);
        for &m in MS.iter() {
            let n_slots = SLOTS * m;
            // Column `s` is row `s / rep` of the sweep's rows: `rep` slots of a
            // token share its row, as `q5_quantize_q8_rep` writes them.
            let rows = seeded(
                n_slots.div_ceil(rep) * st.k(),
                9101 + st.k() as u32 + m as u32,
                -2.0,
                4.0,
            );
            let x: Vec<f32> = (0..n_slots)
                .flat_map(|s| rows[(s / rep) * st.k()..][..st.k()].to_vec())
                .collect();
            let (act, cols) = blocks32_cols(&c.gpu, &x, st.k(), n_slots)?;
            let sel = sel_of(m, st.experts);
            let (y, fault) = down(c, st, w, &act, &sel)?;
            let (again, fault2) = down(c, st, w, &act, &sel)?;
            let host = down_host(st, &w_host, &cols, &sel);
            let bits = bits_equal(&y, &host);
            let rerun = bits_equal(&y, &again);
            let sentinel = host_slots_sent(&sel, &y, st.rpe);
            // An activation of more columns than slots serves the launch.
            let mut x_wide = x.clone();
            x_wide.extend(seeded(n_slots * st.k(), 9301 + m as u32, -2.0, 4.0));
            let (act_wide, _) = blocks32_cols(&c.gpu, &x_wide, st.k(), 2 * n_slots)?;
            let (y_wide, fault_wide) = down(c, st, w, &act_wide, &sel)?;
            let wide = bits_equal(&y_wide, &y) && fault_wide.is_none();
            ok &= bits && rerun && sentinel && wide && fault.is_none() && fault2.is_none();

            // Clause 3: the f64 dot of dequant_row's row with the f32
            // column, the module doc's bound, over the sampled rows.
            let kv = |c: u8| i64::from(KVALUES_IQ4NL[usize::from(c)]);
            let (mut err_max, mut ref_max, mut in_bound) = (0.0f64, 0.0f64, true);
            let mut w_f32 = vec![0.0f32; st.k()];
            let rb = st.k_blocks * IQ4_NL_BLOCK_BYTES;
            for (si, &id) in sel.iter().enumerate() {
                if id == u32::MAX {
                    continue;
                }
                let col = &cols[si];
                let xc = &x[si * st.k()..][..st.k()];
                for r in (0..st.rpe).step_by(NL_BAND_STRIDE) {
                    let ra = id as usize * st.rpe + r;
                    let bytes = &st.bytes[ra * rb..][..rb];
                    dequant_row(GgmlType::IQ4_NL, bytes, &mut w_f32)?;
                    let (mut exact, mut quant, mut mag) = (0.0f64, 0.0f64, 0.0f64);
                    for b in 0..st.k_blocks {
                        let e = f64::from(col.1[b]);
                        let dw = f64::from(half_to_f32(u16::from_le_bytes([
                            bytes[b * IQ4_NL_BLOCK_BYTES],
                            bytes[b * IQ4_NL_BLOCK_BYTES + 1],
                        ])));
                        let mut sw = 0.0f64;
                        let mut a = 0i64;
                        for j in 0..16 {
                            let byte = bytes[b * IQ4_NL_BLOCK_BYTES + 2 + j];
                            let lo = f64::from(w_f32[32 * b + j]);
                            let hi = f64::from(w_f32[32 * b + 16 + j]);
                            exact += lo * f64::from(xc[32 * b + j]);
                            exact += hi * f64::from(xc[32 * b + 16 + j]);
                            sw += lo.abs() + hi.abs();
                            a += kv(byte & 15) * i64::from(col.0[32 * b + j]);
                            a += kv(byte >> 4) * i64::from(col.0[32 * b + 16 + j]);
                        }
                        quant += e / 2.0 * (1.0 + 256.0 * U) * sw;
                        mag += (a as f64 * dw).abs() * e;
                    }
                    let n_it = st.k_blocks.div_ceil(32);
                    let bound = quant + gamma(3 * n_it + 6) * mag;
                    let err = (f64::from(y[si * st.rpe + r]) - exact).abs();
                    in_bound &= err <= bound;
                    err_max = err_max.max(err);
                    ref_max = ref_max.max(exact.abs());
                }
            }
            ok &= in_bound;
            rel = (err_max / ref_max).max(rel);
            println!(
                "nl[k={} experts={} rpe={} slots={n_slots} rep={rep}] host_rule_bits={} rerun={} \
                 host_slots_sentinel={} wide_act={} f64_band={} fault=\"{}\" {}{}",
                st.k(),
                st.experts,
                st.rpe,
                verdict(bits),
                verdict(rerun),
                verdict(sentinel),
                verdict(wide),
                verdict(in_bound),
                shown(&fault),
                mismatch("host_rule", &y, &host),
                mismatch("rerun", &y, &again),
            );
        }
        Ok((ok, rel))
    }

    /// One Q2_0 stack for clause 15, in [`NlStack`]'s container: seeded random
    /// `block_q2_0`s (finite f16 `d` in ±[2^-10, 2^-2], random codes),
    /// `k_blocks` counting the 32-value blocks a row holds (an even number, two
    /// to a Q2_0 block).
    fn q2_0_stack(k_blocks: usize, experts: usize, rpe: usize, seed: u64) -> NlStack {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let blocks = experts * rpe * (k_blocks / 2);
        let mut bytes = Vec::with_capacity(blocks * Q2_0_BLOCK_BYTES);
        for _ in 0..blocks {
            let e = 5 + (next() % 9) as u16;
            let d = ((next() as u16 & 0x8000) | (e << 10) | (next() as u16 & 0x3ff)).to_le_bytes();
            bytes.extend_from_slice(&d);
            for _ in 0..16 {
                bytes.push((next() >> 32) as u8);
            }
        }
        NlStack {
            bytes,
            experts,
            rpe,
            k_blocks,
        }
    }

    /// [`down`] for the Q2_0 entry.
    fn down_q2_0(
        c: &Ctx,
        st: &NlStack,
        w: &DeviceTensor<u32>,
        act: &Q8Blocks32,
        sel: &[u32],
    ) -> Result<(Vec<f32>, Option<Fault>), GateError> {
        let stream = c.gpu.stream();
        let sel_dev = DeviceBuffer::from_host(stream, sel)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; sel.len() * st.rpe])?;
        c.iqsel.enqueue_down_q2_0(
            stream,
            &Q20Down {
                w,
                act,
                sel: &sel_dev,
                n_slots: sel.len(),
                rows_per_expert: st.rpe,
            },
            c.gpu.unlabelled_sink(),
            &mut y,
        )?;
        stream.synchronize()?;
        Ok((y.to_host_vec(stream)?, c.gpu.take_fault()?))
    }

    /// [`down_host`] for the Q2_0 entry.
    fn down_host_q2_0(st: &NlStack, w: &[u32], cols: &[Col], sel: &[u32]) -> Vec<f32> {
        let mut y = vec![SENT; sel.len() * st.rpe];
        for (s, &id) in sel.iter().enumerate() {
            if id == u32::MAX || id as usize >= st.experts {
                continue;
            }
            let col = &cols[s];
            for r in 0..st.rpe {
                let ra = id as usize * st.rpe + r;
                y[s * st.rpe + r] = butterfly(std::array::from_fn(|lane| {
                    q2_0_row_dot32_host(w, &col.0, &col.1, st.k_blocks, ra, lane)
                }));
            }
        }
        y
    }

    /// Clause 15 (module doc): [`check_nl`]'s clauses 1 and 3 over a Q2_0
    /// stack — the host rule bit for bit (`q2_0_row_dot32_host` per lane plus
    /// the butterfly) at m ∈ {1, 2, 4, 8} columns × 10 slots with `HOST` and
    /// repeated ids, a rerun and a wider activation bit-identical, `HOST` rows
    /// at the sentinel, and the f64 band against `dequant_row`'s row.
    fn check_q2_0(c: &Ctx, st: &NlStack, w: &DeviceTensor<u32>) -> Result<bool, GateError> {
        let w_host = stream_words_of(&st.bytes, st.experts * st.rpe)?;
        let rb = st.k_blocks / 2 * Q2_0_BLOCK_BYTES;
        let mut ok = true;
        for &m in MS.iter() {
            let n_slots = SLOTS * m;
            let x = seeded(n_slots * st.k(), 9401 + st.k() as u32 + m as u32, -2.0, 4.0);
            let (act, cols) = blocks32_cols(&c.gpu, &x, st.k(), n_slots)?;
            let sel = sel_of(m, st.experts);
            let (y, fault) = down_q2_0(c, st, w, &act, &sel)?;
            let (again, fault2) = down_q2_0(c, st, w, &act, &sel)?;
            let host = down_host_q2_0(st, &w_host, &cols, &sel);
            let bits = bits_equal(&y, &host);
            let rerun = bits_equal(&y, &again);
            let sentinel = host_slots_sent(&sel, &y, st.rpe);
            let mut x_wide = x.clone();
            x_wide.extend(seeded(n_slots * st.k(), 9501 + m as u32, -2.0, 4.0));
            let (act_wide, _) = blocks32_cols(&c.gpu, &x_wide, st.k(), 2 * n_slots)?;
            let (y_wide, fault_wide) = down_q2_0(c, st, w, &act_wide, &sel)?;
            let wide = bits_equal(&y_wide, &y) && fault_wide.is_none();
            ok &= bits && rerun && sentinel && wide && fault.is_none() && fault2.is_none();

            // Clause 3: the f64 dot of dequant_row's row with the f32 column,
            // the module doc's bound, over the sampled rows.
            let (mut in_bound, mut err_max, mut ref_max) = (true, 0.0f64, 0.0f64);
            let mut w_f32 = vec![0.0f32; st.k()];
            for (si, &id) in sel.iter().enumerate() {
                if id == u32::MAX {
                    continue;
                }
                let col = &cols[si];
                let xc = &x[si * st.k()..][..st.k()];
                for r in (0..st.rpe).step_by(NL_BAND_STRIDE) {
                    let ra = id as usize * st.rpe + r;
                    let bytes = &st.bytes[ra * rb..][..rb];
                    dequant_row(GgmlType::Q2_0, bytes, &mut w_f32)?;
                    let (mut exact, mut quant, mut mag) = (0.0f64, 0.0f64, 0.0f64);
                    for b in 0..st.k_blocks {
                        let blk = &bytes[(b / 2) * Q2_0_BLOCK_BYTES..][..Q2_0_BLOCK_BYTES];
                        let e = f64::from(col.1[b]);
                        let dw = f64::from(half_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                        let (mut sw, mut a) = (0.0f64, 0i64);
                        for j in 0..32 {
                            let code =
                                i64::from((blk[2 + 8 * (b % 2) + j / 4] >> (2 * (j % 4))) & 3) - 1;
                            let wv = f64::from(w_f32[32 * b + j]);
                            exact += wv * f64::from(xc[32 * b + j]);
                            sw += wv.abs();
                            a += code * i64::from(col.0[32 * b + j]);
                        }
                        quant += e / 2.0 * (1.0 + 256.0 * U) * sw;
                        mag += (a as f64 * dw).abs() * e;
                    }
                    let n_it = st.k_blocks.div_ceil(32);
                    let bound = quant + gamma(3 * n_it + 6) * mag;
                    let err = (f64::from(y[si * st.rpe + r]) - exact).abs();
                    in_bound &= err <= bound;
                    err_max = err_max.max(err);
                    ref_max = ref_max.max(exact.abs());
                }
            }
            ok &= in_bound;
            println!(
                "q2_0[k={} experts={} rpe={} slots={n_slots}] host_rule_bits={} rerun={} \
                 host_slots_sentinel={} wide_act={} f64_band={} max|rel|={:.4e} fault=\"{}\" {}{}",
                st.k(),
                st.experts,
                st.rpe,
                verdict(bits),
                verdict(rerun),
                verdict(sentinel),
                verdict(wide),
                verdict(in_bound),
                err_max / ref_max,
                shown(&fault),
                mismatch("host_rule", &y, &host),
                mismatch("rerun", &y, &again),
            );
        }
        Ok(ok)
    }

    /// Clause 15's ids, NaN and refusals over the Q2_0 entry: an id past the
    /// stack raises `ExpertId` and leaves its rows at the sentinel, every
    /// other slot the host rule's; a NaN `d` makes exactly the 64 values of
    /// its block's row NaN (and no other row); a K that is not a multiple of
    /// 64 and a stack of another row width are refused by name.
    fn check_q2_0_ids_nan_refusals(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let st = q2_0_stack(20, 3, 64, 0x51ce_0031);
        let w = st.upload(s)?;
        let x = seeded(SLOTS * st.k(), 6901, -2.0, 4.0);
        let (act, cols) = blocks32_cols(&c.gpu, &x, st.k(), SLOTS)?;
        let mut sel = sel_of(1, st.experts);
        sel[5] = 99;
        let (y, fault) = down_q2_0(c, &st, &w, &act, &sel)?;
        let bad_sent = y[5 * st.rpe..6 * st.rpe]
            .iter()
            .all(|&v| v.to_bits() == SENT.to_bits());
        let named = fault.as_ref().is_some_and(|f| {
            GpuError::fault("gate_iq_sel", *f)
                .to_string()
                .contains("expert_id")
        });
        let w_host = stream_words_of(&st.bytes, st.experts * st.rpe)?;
        let host = down_host_q2_0(&st, &w_host, &cols, &sel);
        let others_same = host
            .iter()
            .zip(&y)
            .enumerate()
            .all(|(i, (a, b))| i / st.rpe == 5 || a.to_bits() == b.to_bits());
        let ids_ok = bad_sent && named && others_same;
        println!(
            "ids_q2_0[k={}] past_stack_sentinel={} fault_names_expert_id={} others_are_host_rule={} \
             fault=\"{}\" {}",
            st.k(),
            verdict(bad_sent),
            verdict(named),
            verdict(others_same),
            shown(&fault),
            verdict(ids_ok),
        );
        // A NaN `d` in the second block of expert 1's row 3 (blocks 2 and 3
        // of 32 values, the row's values 64..128): that row only.
        let mut nan = st.bytes.clone();
        let rb = st.k_blocks / 2 * Q2_0_BLOCK_BYTES;
        nan[(st.rpe + 3) * rb + Q2_0_BLOCK_BYTES..][..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        let bad = NlStack {
            bytes: nan,
            experts: st.experts,
            rpe: st.rpe,
            k_blocks: st.k_blocks,
        };
        let wb = bad.upload(s)?;
        let sel = sel_of(1, st.experts);
        let (yn, fault_nan) = down_q2_0(c, &bad, &wb, &act, &sel)?;
        let (clean, _) = down_q2_0(c, &st, &w, &act, &sel)?;
        let poisoned = |id: u32, r: usize| id == 1 && r == 3;
        let nan_ok = sel.iter().enumerate().all(|(si, &id)| {
            id == u32::MAX || (0..st.rpe).all(|r| yn[si * st.rpe + r].is_nan() == poisoned(id, r))
        });
        let others_clean = clean.iter().zip(&yn).enumerate().all(|(i, (a, b))| {
            let (si, r) = (i / st.rpe, i % st.rpe);
            poisoned(sel[si], r) || a.to_bits() == b.to_bits()
        });
        let nan_pass = nan_ok && others_clean && fault_nan.is_none();
        println!(
            "nan_q2_0 exactly_poisoned_row_nan={} others_are_clean={} fault=\"{}\" {}",
            verdict(nan_ok),
            verdict(others_clean),
            shown(&fault_nan),
            verdict(nan_pass),
        );
        // Refusals by name: K = 96 is not a multiple of 64; the K = 640
        // stack's words under a K = 704 activation are another row width.
        let refuse = |act: &Q8Blocks32, w: &DeviceTensor<u32>, rpe: usize, what: &str| {
            let sel_dev = DeviceBuffer::from_host(s, &[0u32; 2])?;
            let mut y = DeviceBuffer::from_host(s, &vec![SENT; 2 * rpe])?;
            let r = c.iqsel.enqueue_down_q2_0(
                s,
                &Q20Down {
                    w,
                    act,
                    sel: &sel_dev,
                    n_slots: 2,
                    rows_per_expert: rpe,
                },
                c.gpu.unlabelled_sink(),
                &mut y,
            );
            Ok::<bool, GateError>(r.is_err_and(|e| e.to_string().contains(what)))
        };
        let (act96, _) = blocks32_cols(&c.gpu, &seeded(2 * 96, 7001, -2.0, 4.0), 96, 2)?;
        let k96 = refuse(&act96, &w, st.rpe, "multiple of 64")?;
        let (act704, _) = blocks32_cols(&c.gpu, &seeded(2 * 704, 7002, -2.0, 4.0), 704, 2)?;
        let k704 = refuse(&act704, &w, st.rpe, "Q2_0 rows of k = 704")?;
        let refused = k96 && k704;
        println!(
            "refusals_q2_0 k96_not_multiple_of_64={} other_row_width={} {}",
            verdict(k96),
            verdict(k704),
            verdict(refused),
        );
        Ok(ids_ok && nan_pass && refused)
    }

    /// Clauses 5 and 6 (module doc).
    fn check_ids_and_nan(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let mut ok = true;
        for fmt in GU_FMTS {
            // Clause 5, gate·up: an id past the stack and HOST slots.
            let st = gu_stack(fmt, KS[0], 4, 80)?;
            let (wg, wu) = (st.upload(s, false)?, st.upload(s, true)?);
            let m = 2usize;
            let xd = DeviceBuffer::from_host(s, &seeded(m * st.k, 6601, -2.0, 4.0))?;
            let mut act = Q8Act::with_k(s, m, st.k)?;
            c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
            s.synchronize()?;
            let mut sel = sel_of(m, st.experts);
            sel[3] = u32::MAX - 1;
            let (h, fault) = gate_up(c, &st, &wg, &wu, &act, &sel, CLAMP0)?;
            let bad_nan = h[3 * st.rpe..4 * st.rpe].iter().all(|&v| v.is_nan());
            let sentinel = host_slots_sent(&sel, &h, st.rpe);
            let named = match &fault {
                Some(f) => GpuError::fault("gate_iq_sel", *f)
                    .to_string()
                    .contains("expert_id"),
                None => false,
            };
            let mut clean_sel = sel.clone();
            clean_sel[3] = 0;
            let (clean, _) = gate_up(c, &st, &wg, &wu, &act, &clean_sel, CLAMP0)?;
            let others_same = clean
                .iter()
                .zip(&h)
                .enumerate()
                .all(|(i, (a, b))| i / st.rpe == 3 || a.to_bits() == b.to_bits());
            let (_, clean_fault) = gate_up(c, &st, &wg, &wu, &act, &clean_sel, CLAMP0)?;
            let pass = bad_nan && sentinel && named && others_same && clean_fault.is_none();
            ok &= pass;
            println!(
                "ids_gu[{}] past_stack_nan={} fault_names_expert_id={} host_slots_sentinel={} \
                 others_are_clean={} next_clean_clean={} fault=\"{}\" {}",
                fmt.ggml().name().unwrap_or("?"),
                verdict(bad_nan),
                verdict(named),
                verdict(sentinel),
                verdict(others_same),
                verdict(clean_fault.is_none()),
                shown(&fault),
                verdict(pass),
            );
        }
        // Clause 5, down: an id past the stack leaves its rows at the
        // sentinel.
        {
            let st = nl_stack(20, 3, 64, 0x51ce_0001);
            let w = st.upload(s)?;
            let n_slots = SLOTS;
            let x = seeded(n_slots * st.k(), 6701, -2.0, 4.0);
            let (act, cols) = blocks32_cols(&c.gpu, &x, st.k(), n_slots)?;
            let mut sel = sel_of(1, st.experts);
            sel[5] = 99;
            let (y, fault) = down(c, &st, &w, &act, &sel)?;
            let bad_sent = y[5 * st.rpe..6 * st.rpe]
                .iter()
                .all(|&v| v.to_bits() == SENT.to_bits());
            let sentinel = host_slots_sent(&sel, &y, st.rpe);
            let named = match &fault {
                Some(f) => GpuError::fault("gate_iq_sel", *f)
                    .to_string()
                    .contains("expert_id"),
                None => false,
            };
            let w_host = stream_words_of(&st.bytes, st.experts * st.rpe)?;
            let host = down_host(&st, &w_host, &cols, &sel);
            let others_same = host
                .iter()
                .zip(&y)
                .enumerate()
                .all(|(i, (a, b))| i / st.rpe == 5 || a.to_bits() == b.to_bits());
            let pass = bad_sent && sentinel && named && others_same;
            ok &= pass;
            println!(
                "ids_nl[k={}] past_stack_sentinel={} fault_names_expert_id={} \
                 host_slots_sentinel={} others_are_host_rule={} fault=\"{}\" {}",
                st.k(),
                verdict(bad_sent),
                verdict(named),
                verdict(sentinel),
                verdict(others_same),
                shown(&fault),
                verdict(pass),
            );
        }
        // Clause 6: a NaN `d` block and an inf-`d` row (two super-blocks,
        // one row, identical bytes, opposite `d`) in every gate·up entry.
        for fmt in GU_FMTS {
            let st = gu_stack(fmt, KS[0], 4, 80)?;
            let (mut gb, mut ub) = (st.g.clone(), st.u.clone());
            let (rb, bb) = (st.row_bytes(), fmt.block_bytes());
            // Expert 1, row 3, super-block 2 of the gate stack: a NaN d.
            set_d(fmt, &mut gb[(80 + 3) * rb + 2 * bb..][..bb], 0x7e00);
            // Expert 2, row 5, super-blocks 1 and 4 of the up stack: the
            // same bytes with +inf and −inf d.
            let src = ub[(2 * 80 + 5) * rb + bb..][..bb].to_vec();
            ub[(2 * 80 + 5) * rb + 4 * bb..][..bb].copy_from_slice(&src);
            set_d(fmt, &mut ub[(2 * 80 + 5) * rb + bb..][..bb], 0x7c00);
            set_d(fmt, &mut ub[(2 * 80 + 5) * rb + 4 * bb..][..bb], 0xfc00);
            let bad = GuStack {
                fmt,
                g: gb,
                u: ub,
                experts: st.experts,
                rpe: st.rpe,
                k: st.k,
            };
            let (wg, wu) = (bad.upload(s, false)?, bad.upload(s, true)?);
            let (wg0, wu0) = (st.upload(s, false)?, st.upload(s, true)?);
            let m = 2usize;
            let xd = DeviceBuffer::from_host(s, &seeded(m * st.k, 6801, -2.0, 4.0))?;
            let mut act = Q8Act::with_k(s, m, st.k)?;
            c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
            s.synchronize()?;
            let sel = sel_of(m, st.experts);
            let (h, fault) = gate_up(c, &bad, &wg, &wu, &act, &sel, CLAMP0)?;
            let (clean, _) = gate_up(c, &st, &wg0, &wu0, &act, &sel, CLAMP0)?;
            let poisoned =
                |id: u32, r: usize| id != u32::MAX && ((id == 1 && r == 3) || (id == 2 && r == 5));
            let nan_ok = sel.iter().enumerate().all(|(si, &id)| {
                (0..st.rpe).all(|r| h[si * st.rpe + r].is_nan() == poisoned(id, r))
            });
            let others_same = clean.iter().zip(&h).enumerate().all(|(i, (a, b))| {
                let (si, r) = (i / st.rpe, i % st.rpe);
                poisoned(sel[si], r) || a.to_bits() == b.to_bits()
            });
            let pass = nan_ok
                && others_same
                && fault == Some(Fault::at(LAYER_NONE, FaultSite::F32Product));
            ok &= pass;
            println!(
                "nan_gu[{}] exactly_poisoned_rows_nan={} others_are_clean={} fault=\"{}\" {}",
                fmt.ggml().name().unwrap_or("?"),
                verdict(nan_ok),
                verdict(others_same),
                shown(&fault),
                verdict(pass),
            );
        }
        {
            let st = nl_stack(20, 3, 64, 0x51ce_0002);
            let mut bytes = st.bytes.clone();
            let rb = 20 * IQ4_NL_BLOCK_BYTES;
            // Expert 1, row 7, block 3: a NaN d.
            bytes[(64 + 7) * rb + 3 * IQ4_NL_BLOCK_BYTES..][..2]
                .copy_from_slice(&0x7e00u16.to_le_bytes());
            // Expert 2, row 9, blocks 5 and 11: identical bytes, the d signs
            // picked against the one slot's column that reads expert 2 so
            // the row's two inf terms oppose whatever the data says.
            let x = seeded(SLOTS * st.k(), 6901, -2.0, 4.0);
            let (act, cols) = blocks32_cols(&c.gpu, &x, st.k(), SLOTS)?;
            let sel = [0u32, 1, 2, 0, 1, 0, 1, u32::MAX, 0, 1];
            let col = &cols[2];
            let a_of = |b: usize, blk: &[u8]| -> i64 {
                (0..16)
                    .map(|j| {
                        let byte = blk[2 + j];
                        i64::from(KVALUES_IQ4NL[usize::from(byte & 15)])
                            * i64::from(col.0[32 * b + j])
                            + i64::from(KVALUES_IQ4NL[usize::from(byte >> 4)])
                                * i64::from(col.0[32 * b + 16 + j])
                    })
                    .sum()
            };
            let src =
                bytes[(2 * 64 + 9) * rb + 5 * IQ4_NL_BLOCK_BYTES..][..IQ4_NL_BLOCK_BYTES].to_vec();
            let a5 = a_of(
                5,
                &bytes[(2 * 64 + 9) * rb + 5 * IQ4_NL_BLOCK_BYTES..][..IQ4_NL_BLOCK_BYTES],
            );
            bytes[(2 * 64 + 9) * rb + 11 * IQ4_NL_BLOCK_BYTES..][..IQ4_NL_BLOCK_BYTES]
                .copy_from_slice(&src);
            // A zero dot makes its term NaN at either sign; else the signs
            // oppose: the first block's term +inf, the second's −inf.
            let a11 = a_of(11, &src);
            let d5 = if a5 < 0 { 0xfc00u16 } else { 0x7c00 };
            let d11 = if a11 < 0 { 0x7c00u16 } else { 0xfc00 };
            bytes[(2 * 64 + 9) * rb + 5 * IQ4_NL_BLOCK_BYTES..][..2]
                .copy_from_slice(&d5.to_le_bytes());
            bytes[(2 * 64 + 9) * rb + 11 * IQ4_NL_BLOCK_BYTES..][..2]
                .copy_from_slice(&d11.to_le_bytes());
            let bad = NlStack {
                bytes,
                experts: st.experts,
                rpe: st.rpe,
                k_blocks: st.k_blocks,
            };
            let (w, w0) = (bad.upload(s)?, st.upload(s)?);
            let (y, fault) = down(c, &bad, &w, &act, &sel)?;
            let (clean, _) = down(c, &st, &w0, &act, &sel)?;
            let poisoned =
                |id: u32, r: usize| id != u32::MAX && ((id == 1 && r == 7) || (id == 2 && r == 9));
            let nan_ok = sel.iter().enumerate().all(|(si, &id)| {
                (0..st.rpe).all(|r| y[si * st.rpe + r].is_nan() == poisoned(id, r))
            });
            let others_same = clean.iter().zip(&y).enumerate().all(|(i, (a, b))| {
                let (si, r) = (i / st.rpe, i % st.rpe);
                poisoned(sel[si], r) || a.to_bits() == b.to_bits()
            });
            let pass = nan_ok && others_same && fault.is_none();
            ok &= pass;
            println!(
                "nan_nl[k={}] exactly_poisoned_rows_nan={} others_are_clean={} fault=\"{}\" {}",
                st.k(),
                verdict(nan_ok),
                verdict(others_same),
                shown(&fault),
                verdict(pass),
            );
        }
        Ok(ok)
    }

    /// Clause 7: the three entries in one graph (module doc).
    fn check_capture(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let st3 = gu_stack(IqFormat::Iq3Xxs, KS[0], 4, 80)?;
        let st4 = gu_stack(IqFormat::Iq4Xs, KS[0], 4, 80)?;
        let (wg3, wu3) = (st3.upload(s, false)?, st3.upload(s, true)?);
        let (wg4, wu4) = (st4.upload(s, false)?, st4.upload(s, true)?);
        let m = 2usize;
        let xd = DeviceBuffer::from_host(s, &seeded(m * st3.k, 7501, -2.0, 4.0))?;
        let mut act = Q8Act::with_k(s, m, st3.k)?;
        c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
        s.synchronize()?;
        let sel = sel_of(m, 4);
        let sel_dev = DeviceBuffer::from_host(s, &sel)?;
        let nl = nl_stack(20, 3, 64, 0x51ce_0003);
        let wn = nl.upload(s)?;
        let (act_nl, _) = blocks32_cols(
            &c.gpu,
            &seeded(SLOTS * nl.k(), 7601, -2.0, 4.0),
            nl.k(),
            SLOTS,
        )?;
        let sel_nl = sel_of(1, 3);
        let sel_nl_dev = DeviceBuffer::from_host(s, &sel_nl)?;
        let sink = c.gpu.unlabelled_sink();
        let eager = |st: &CudaStream,
                     h3: &mut DeviceBuffer<f32>,
                     h4: &mut DeviceBuffer<f32>,
                     y: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            c.iqsel.enqueue_gate_up(
                st,
                &IqGateUp {
                    ty: GgmlType::IQ3_XXS,
                    wg: &wg3,
                    wu: &wu3,
                    act: &act,
                    sel: &sel_dev,
                    n_slots: sel.len(),
                    rows_per_expert: st3.rpe,
                    slots_per_col: SLOTS,
                    rule: CLAMP0,
                },
                sink,
                h3,
            )?;
            c.iqsel.enqueue_gate_up(
                st,
                &IqGateUp {
                    ty: GgmlType::IQ4_XS,
                    wg: &wg4,
                    wu: &wu4,
                    act: &act,
                    sel: &sel_dev,
                    n_slots: sel.len(),
                    rows_per_expert: st4.rpe,
                    slots_per_col: SLOTS,
                    rule: CLAMP0,
                },
                sink,
                h4,
            )?;
            c.iqsel.enqueue_down(
                st,
                &IqDown {
                    w: &wn,
                    act: &act_nl,
                    sel: &sel_nl_dev,
                    n_slots: sel_nl.len(),
                    rows_per_expert: nl.rpe,
                },
                sink,
                y,
            )
        };
        let bufs = |s: &CudaStream| {
            Ok::<_, GateError>((
                DeviceBuffer::from_host(s, &vec![SENT; sel.len() * st3.rpe])?,
                DeviceBuffer::from_host(s, &vec![SENT; sel.len() * st4.rpe])?,
                DeviceBuffer::from_host(s, &vec![SENT; sel_nl.len() * nl.rpe])?,
            ))
        };
        // Two eager launches, then the capture's replay, all bit-compared.
        let (mut e3, mut e4, mut ey) = bufs(s)?;
        eager(s, &mut e3, &mut e4, &mut ey)?;
        s.synchronize()?;
        let (e3v, e4v, eyv) = (e3.to_host_vec(s)?, e4.to_host_vec(s)?, ey.to_host_vec(s)?);
        let (mut f3, mut f4, mut fy) = bufs(s)?;
        eager(s, &mut f3, &mut f4, &mut fy)?;
        s.synchronize()?;
        let second = (
            bits_equal(&e3v, &f3.to_host_vec(s)?),
            bits_equal(&e4v, &f4.to_host_vec(s)?),
            bits_equal(&eyv, &fy.to_host_vec(s)?),
        );
        let (mut h3, mut h4, mut y) = bufs(s)?;
        let graph = c.gpu.capture(|cap| eager(cap, &mut h3, &mut h4, &mut y))?;
        let nodes = graph.node_count();
        graph.launch(s)?;
        s.synchronize()?;
        let replay = (
            bits_equal(&h3.to_host_vec(s)?, &e3v),
            bits_equal(&h4.to_host_vec(s)?, &e4v),
            bits_equal(&y.to_host_vec(s)?, &eyv),
        );
        drop(graph);
        let no_fault = c.gpu.take_fault()?.is_none();
        let pass = nodes == 3
            && replay.0
            && replay.1
            && replay.2
            && second.0
            && second.1
            && second.2
            && no_fault;
        println!(
            "capture graph_nodes={nodes} (want 3) replay_bits={},{},{} second_eager_bits={},{},{} \
             fault=none {}",
            verdict(replay.0),
            verdict(replay.1),
            verdict(replay.2),
            verdict(second.0),
            verdict(second.1),
            verdict(second.2),
            verdict(pass),
        );
        Ok(pass)
    }

    /// Clause 8: the launchers' refusals, each an `Err(Shape)` of its own
    /// (module doc).
    fn check_refusals(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let st = gu_stack(IqFormat::Iq3Xxs, KS[0], 4, 80)?;
        let (wg, wu) = (st.upload(s, false)?, st.upload(s, true)?);
        let mut act = Q8Act::with_k(s, 1, st.k)?;
        let xd = DeviceBuffer::from_host(s, &seeded(st.k, 1, -2.0, 4.0))?;
        c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, 1, 0)?;
        let act_k = Q8Act::with_k(s, 1, KS[1])?;
        let sel = DeviceBuffer::from_host(s, &[0u32; SLOTS])?;
        let sel_short = DeviceBuffer::from_host(s, &[0u32; 3])?;
        let mut h = DeviceBuffer::from_host(s, &vec![SENT; SLOTS * st.rpe])?;
        let sink = c.gpu.unlabelled_sink();
        // A stack one word a row short.
        let rows = st.experts * st.rpe;
        let words = stream_words_of(&st.g, rows)?;
        let short = DeviceTensor::upload(
            s,
            &words[..words.len() - rows],
            rows,
            words.len() / rows - 1,
        )?;
        let launch = |ty: GgmlType,
                      wg: &DeviceTensor<u32>,
                      act: &Q8Act,
                      sel: &DeviceBuffer<u32>,
                      h: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            c.iqsel.enqueue_gate_up(
                s,
                &IqGateUp {
                    ty,
                    wg,
                    wu: &wu,
                    act,
                    sel,
                    n_slots: SLOTS,
                    rows_per_expert: st.rpe,
                    slots_per_col: SLOTS,
                    rule: CLAMP0,
                },
                sink,
                h,
            )
        };
        let mut h_short = DeviceBuffer::from_host(s, &[SENT; 8])?;
        let cases: [(&str, GpuError); 5] = [
            (
                "wrong_type_q4_k",
                launch(GgmlType::Q4_K, &wg, &act, &sel, &mut h)
                    .err()
                    .ok_or("accepted a Q4_K stack")?,
            ),
            (
                "short_words",
                launch(GgmlType::IQ3_XXS, &short, &act, &sel, &mut h)
                    .err()
                    .ok_or("accepted a short stack")?,
            ),
            (
                "k_off_the_block",
                launch(GgmlType::IQ3_XXS, &wg, &act_k, &sel, &mut h)
                    .err()
                    .ok_or("accepted k = 2304 on a k = 2560 stack")?,
            ),
            (
                "short_sel",
                launch(GgmlType::IQ3_XXS, &wg, &act, &sel_short, &mut h)
                    .err()
                    .ok_or("accepted three ids for ten slots")?,
            ),
            (
                "short_h",
                launch(GgmlType::IQ3_XXS, &wg, &act, &sel, &mut h_short)
                    .err()
                    .ok_or("accepted an eight-value h")?,
            ),
        ];
        let mut ok = true;
        for (case, e) in cases {
            let pass = matches!(
                &e,
                GpuError::Shape {
                    what: "QuantSelKernels::enqueue_gate_up",
                    ..
                }
            );
            println!(
                "refuse_gu[{case}] want=Err(Shape enqueue_gate_up) got=\"{e}\" {}",
                verdict(pass)
            );
            ok &= pass;
        }
        // The down's: a Q8_0-width stack (34 B a block), a non-dividing
        // expert size, a column count other than the slots, a short y.
        let nl = nl_stack(20, 3, 64, 0x51ce_0004);
        let w = nl.upload(s)?;
        let q80_rows = 3 * 64;
        let q80_words = stream_words_of(&vec![0u8; 34 * 20 * q80_rows], q80_rows)?;
        let wq80 = DeviceTensor::upload(s, &q80_words, q80_rows, q80_words.len() / q80_rows)?;
        let (act_nl, _) = blocks32_cols(&c.gpu, &seeded(2 * nl.k(), 2, -2.0, 4.0), nl.k(), 2)?;
        let sel_nl = DeviceBuffer::from_host(s, &[0u32; SLOTS])?;
        let mut y = DeviceBuffer::from_host(s, &vec![SENT; SLOTS * nl.rpe])?;
        let launch_nl = |w: &DeviceTensor<u32>,
                         act: &Q8Blocks32,
                         rpe: usize,
                         y: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            c.iqsel.enqueue_down(
                s,
                &IqDown {
                    w,
                    act,
                    sel: &sel_nl,
                    n_slots: SLOTS,
                    rows_per_expert: rpe,
                },
                sink,
                y,
            )
        };
        let mut y_short = DeviceBuffer::from_host(s, &[SENT; 9])?;
        let dcases: [(&str, GpuError); 4] = [
            (
                "q8_0_row_width",
                launch_nl(&wq80, &act_nl, nl.rpe, &mut y)
                    .err()
                    .ok_or("accepted a 34-byte-block stack")?,
            ),
            (
                "rows_per_expert_50_of_192",
                launch_nl(&w, &act_nl, 50, &mut y)
                    .err()
                    .ok_or("accepted 50 of 192 rows")?,
            ),
            (
                "two_columns_for_ten_slots",
                launch_nl(&w, &act_nl, nl.rpe, &mut y)
                    .err()
                    .ok_or("accepted two columns for ten slots")?,
            ),
            (
                "short_y",
                launch_nl(&w, &act_nl, nl.rpe, &mut y_short)
                    .err()
                    .ok_or("accepted a nine-value y")?,
            ),
        ];
        for (case, e) in dcases {
            let pass = matches!(
                &e,
                GpuError::Shape {
                    what: "QuantSelKernels::enqueue_down",
                    ..
                }
            );
            println!(
                "refuse_nl[{case}] want=Err(Shape enqueue_down) got=\"{e}\" {}",
                verdict(pass)
            );
            ok &= pass;
        }
        // The `Q8Act` downs': a wrong type, a stack of another row width, a
        // non-dividing expert size, fewer columns than slots, short ids and a
        // short y.
        let q8st = gu_stack(IqFormat::Iq3Xxs, KS_DOWN[0], 4, 80)?;
        let w3 = q8st.upload(s, false)?;
        let rows3 = 4 * 80;
        let (act8, _) = slot_act(c, &seeded(8 * q8st.k, 3, -2.0, 4.0), q8st.k, 8, 8)?;
        let (act4, _) = slot_act(c, &seeded(4 * q8st.k, 4, -2.0, 4.0), q8st.k, 4, 4)?;
        let sel8 = DeviceBuffer::from_host(s, &[0u32; SLOTS_DOWN])?;
        let sel3 = DeviceBuffer::from_host(s, &[0u32; 3])?;
        let mut y8 = DeviceBuffer::from_host(s, &vec![SENT; SLOTS_DOWN * 80])?;
        let mut y_short8 = DeviceBuffer::from_host(s, &[SENT; 9])?;
        let launch_q8 = |ty: GgmlType,
                         act: &Q8Act,
                         sel: &DeviceBuffer<u32>,
                         rpe: usize,
                         y: &mut DeviceBuffer<f32>|
         -> Result<(), GpuError> {
            c.iqsel.enqueue_gemv_sel(
                s,
                ty,
                &SelDown {
                    w: &w3,
                    act,
                    sel,
                    n_slots: SLOTS_DOWN,
                    rows_per_expert: rpe,
                },
                sink,
                y,
            )
        };
        let qcases: [(&str, GpuError); 6] = [
            (
                "wrong_type_q4_k",
                launch_q8(GgmlType::Q4_K, &act8, &sel8, 80, &mut y8)
                    .err()
                    .ok_or("accepted a Q4_K stack")?,
            ),
            (
                "iq4_xs_width_on_an_iq3_xxs_stack",
                launch_q8(GgmlType::IQ4_XS, &act8, &sel8, 80, &mut y8)
                    .err()
                    .ok_or("accepted 136-byte blocks over a 98-byte stack")?,
            ),
            (
                "rows_per_expert_50_of_320",
                launch_q8(GgmlType::IQ3_XXS, &act8, &sel8, 50, &mut y8)
                    .err()
                    .ok_or_else(|| format!("accepted 50 of {rows3} rows"))?,
            ),
            (
                "four_columns_for_eight_slots",
                launch_q8(GgmlType::IQ3_XXS, &act4, &sel8, 80, &mut y8)
                    .err()
                    .ok_or("accepted four columns for eight slots")?,
            ),
            (
                "short_sel",
                launch_q8(GgmlType::IQ3_XXS, &act8, &sel3, 80, &mut y8)
                    .err()
                    .ok_or("accepted three ids for eight slots")?,
            ),
            (
                "short_y",
                launch_q8(GgmlType::IQ3_XXS, &act8, &sel8, 80, &mut y_short8)
                    .err()
                    .ok_or("accepted a nine-value y")?,
            ),
        ];
        for (case, e) in qcases {
            let pass = matches!(
                &e,
                GpuError::Shape {
                    what: "QuantSelKernels::enqueue_gemv_sel",
                    ..
                }
            );
            println!(
                "refuse_q8[{case}] want=Err(Shape enqueue_gemv_sel) got=\"{e}\" {}",
                verdict(pass)
            );
            ok &= pass;
        }
        s.synchronize()?;
        Ok(ok && c.gpu.take_fault()?.is_none())
    }

    /// The gate·up geometries of `fmt`: Qwen3.8's [`KS`] for the formats its
    /// card leg runs, and GLM's gate width (4,096) where the format is a GLM
    /// gate·up; IQ2_XS takes GLM's width and the partial-lane one.
    fn gu_ks(fmt: IqFormat) -> &'static [usize] {
        match fmt {
            // Muse's gate width and the partial-lane tail; Bolt's gate-less
            // IQ2_XXS stacks stay clause 13's.
            IqFormat::Iq2Xxs => &[4096, 2304],
            IqFormat::Iq2Xs
            | IqFormat::Iq2S
            | IqFormat::Iq1S
            | IqFormat::Iq1M
            | IqFormat::Q1_0
            | IqFormat::Q2K => &[4096, 2304],
            IqFormat::Iq3Xxs => &[2560, 2304, 4096],
            IqFormat::Iq3S => &[4096, 2304],
            IqFormat::Iq4Xs => &KS,
        }
    }

    /// The ids of the `Q8Act` downs' slots: repeats, an expert in two
    /// columns, and `HOST` at slot 6.
    fn sel_down(experts: usize) -> Vec<u32> {
        [0u32, 1, 2, 3, 2, 1, u32::MAX, 0]
            .iter()
            .map(|&v| {
                if v == u32::MAX || experts >= 4 {
                    v
                } else {
                    v % experts as u32
                }
            })
            .collect()
    }

    /// `cols` columns of `k` values of `x` quantized into a `Q8Act` of `cap`
    /// columns (one a slot) by the engine's quantizer, and the quantized
    /// columns read back.
    fn slot_act(
        c: &Ctx,
        x: &[f32],
        k: usize,
        cols: usize,
        cap: usize,
    ) -> Result<(Q8Act, Vec<Col>), GateError> {
        let s = c.gpu.stream();
        let xd = DeviceBuffer::from_host(s, &x[..cols * k])?;
        let mut act = Q8Act::with_slots(s, cap, k)?;
        c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, cols, 0)?;
        s.synchronize()?;
        let mut read = act_cols(&act, s)?;
        read.truncate(cols);
        Ok((act, read))
    }

    /// The `Q8Act` down entry's output for `sel` into a SENT-filled buffer,
    /// synchronized: the rows and the fault word.
    fn down_q8(
        c: &Ctx,
        ty: GgmlType,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        sel: &[u32],
        rpe: usize,
    ) -> Result<(Vec<f32>, Option<Fault>), GateError> {
        let stream = c.gpu.stream();
        let sel_dev = DeviceBuffer::from_host(stream, sel)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; sel.len() * rpe])?;
        c.iqsel.enqueue_gemv_sel(
            stream,
            ty,
            &SelDown {
                w,
                act,
                sel: &sel_dev,
                n_slots: sel.len(),
                rows_per_expert: rpe,
            },
            c.gpu.unlabelled_sink(),
            &mut y,
        )?;
        stream.synchronize()?;
        Ok((y.to_host_vec(stream)?, c.gpu.take_fault()?))
    }

    /// The `Q8Act` down's host rule over `sel`: `SENT` for `HOST` slots and
    /// ids past the stack, the host-rule dot of the stack's gate bytes with
    /// column `s` elsewhere.
    fn down_q8_host(st: &GuStack, cols: &[Col], sel: &[u32]) -> Vec<f32> {
        let mut y = vec![SENT; sel.len() * st.rpe];
        for (s, &id) in sel.iter().enumerate() {
            if id == u32::MAX || id as usize >= st.experts {
                continue;
            }
            for r in 0..st.rpe {
                let ra = id as usize * st.rpe + r;
                y[s * st.rpe + r] = dot_host(st.fmt, st.row(false, ra), &cols[s]);
            }
        }
        y
    }

    /// Clause 10 over one down geometry: `st`'s gate bytes (`w`) as the down
    /// stack, eight slots, one column each — host-rule bits, the rerun, the
    /// `HOST` sentinel, the plane entries (`cross`) and the wide-activation
    /// launch.
    fn check_q8_down(
        c: &Ctx,
        st: &GuStack,
        w: &DeviceTensor<u32>,
        cross: bool,
    ) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let n = SLOTS_DOWN;
        let x = seeded(n * st.k, 8101 + st.k as u32, -2.0, 4.0);
        let (act, cols) = slot_act(c, &x, st.k, n, n)?;
        let (wide, _) = slot_act(c, &x, st.k, n, 12)?;
        let sel = sel_down(st.experts);
        let ty = st.fmt.ggml();
        let (y, fault) = down_q8(c, ty, w, &act, &sel, st.rpe)?;
        let (again, fault2) = down_q8(c, ty, w, &act, &sel, st.rpe)?;
        let (y_wide, fault3) = down_q8(c, ty, w, &wide, &sel, st.rpe)?;
        let host = down_q8_host(st, &cols, &sel);
        let bits = bits_equal(&y, &host);
        let rerun = bits_equal(&y, &again);
        let sentinel = host_slots_sent(&sel, &y, st.rpe);
        let wide_bits = bits_equal(&y, &y_wide);
        let no_fault = fault.is_none() && fault2.is_none() && fault3.is_none();
        // The plane kernels over repack of the same rows, n columns, one
        // launch an expert; slot s reads column s.
        let mut cross_bits = true;
        let mut cross_want = None;
        if cross {
            let (q4, _s8, d8) = walk_a_planes(&act);
            let (qd, d8d) = (
                DeviceBuffer::from_host(s, &q4.to_host_vec(s)?)?,
                DeviceBuffer::from_host(s, &d8.to_host_vec(s)?)?,
            );
            let rb = st.row_bytes();
            let mut expert_y = Vec::with_capacity(st.experts);
            for e in 0..st.experts {
                let rows = IqRows::upload(
                    s,
                    st.fmt,
                    &st.g[e * st.rpe * rb..][..st.rpe * rb],
                    st.rpe,
                    st.k,
                )?;
                let mut yg = DeviceBuffer::from_host(s, &vec![0.0f32; n * st.rpe])?;
                c.iq.enqueue_rows(s, &rows, &qd, &d8d, n, &mut yg)?;
                expert_y.push(yg.to_host_vec(s)?);
            }
            let mut want = vec![SENT; y.len()];
            for (si, &id) in sel.iter().enumerate() {
                if id == u32::MAX {
                    continue;
                }
                want[si * st.rpe..(si + 1) * st.rpe]
                    .copy_from_slice(&expert_y[id as usize][si * st.rpe..(si + 1) * st.rpe]);
            }
            cross_bits = bits_equal(&y, &want);
            cross_want = Some(want);
        }
        let pass = bits && rerun && sentinel && wide_bits && cross_bits && no_fault;
        println!(
            "down[{} k={} experts={} rpe={}] host_rule_bits={} rerun={} host_slots_sentinel={} \
             cross_layout={} wide_act={} fault=\"{}\" {}{}",
            ty.name().unwrap_or("?"),
            st.k,
            st.experts,
            st.rpe,
            verdict(bits),
            verdict(rerun),
            verdict(sentinel),
            if cross { verdict(cross_bits) } else { "n/a" },
            verdict(wide_bits),
            shown(&fault),
            mismatch("host_rule", &y, &host),
            cross_want
                .as_ref()
                .map_or(String::new(), |w| mismatch("cross", &y, w)),
        );
        Ok(pass)
    }

    /// Clause 10's ids and NaN `d`: per format, an id past the stack leaves
    /// its rows at the sentinel and raises `ExpertId`, every other slot is the
    /// clean launch's; a NaN `d` block and an inf-`d` row make exactly their
    /// rows NaN.
    fn check_q8_down_ids_nan(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let mut ok = true;
        for fmt in Q8_FMTS {
            let ty = fmt.ggml();
            let st = gu_stack(fmt, KS_DOWN[0], 4, 80)?;
            let w = st.upload(s, false)?;
            let n = SLOTS_DOWN;
            let x = seeded(n * st.k, 8201, -2.0, 4.0);
            let (act, _) = slot_act(c, &x, st.k, n, n)?;
            let clean_sel = sel_down(st.experts);
            let (clean, clean_fault) = down_q8(c, ty, &w, &act, &clean_sel, st.rpe)?;
            let mut sel = clean_sel.clone();
            sel[3] = u32::MAX - 1;
            let (y, fault) = down_q8(c, ty, &w, &act, &sel, st.rpe)?;
            let bad_sent = y[3 * st.rpe..4 * st.rpe]
                .iter()
                .all(|&v| v.to_bits() == SENT.to_bits());
            let sentinel = host_slots_sent(&sel, &y, st.rpe);
            let named = match &fault {
                Some(f) => GpuError::fault("gate_iq_sel", *f)
                    .to_string()
                    .contains("expert_id"),
                None => false,
            };
            let others_same = clean
                .iter()
                .zip(&y)
                .enumerate()
                .all(|(i, (a, b))| i / st.rpe == 3 || a.to_bits() == b.to_bits());
            let (_, next_fault) = down_q8(c, ty, &w, &act, &clean_sel, st.rpe)?;
            let ids_pass = bad_sent
                && sentinel
                && named
                && others_same
                && clean_fault.is_none()
                && next_fault.is_none();
            ok &= ids_pass;
            println!(
                "ids_down[{} k={}] past_stack_sentinel={} fault_names_expert_id={} \
                 host_slots_sentinel={} others_are_clean={} next_clean_clean={} fault=\"{}\" {}",
                ty.name().unwrap_or("?"),
                st.k,
                verdict(bad_sent),
                verdict(named),
                verdict(sentinel),
                verdict(others_same),
                verdict(next_fault.is_none()),
                shown(&fault),
                verdict(ids_pass),
            );
            // NaN d: expert 1 row 3 super-block 2; inf-d cancel: expert 2 row
            // 5 super-blocks 1 and 4 (identical bytes, opposite d).
            let mut gb = st.g.clone();
            let (rb, bb) = (st.row_bytes(), fmt.block_bytes());
            set_d(fmt, &mut gb[(80 + 3) * rb + 2 * bb..][..bb], 0x7e00);
            let src = gb[(2 * 80 + 5) * rb + bb..][..bb].to_vec();
            gb[(2 * 80 + 5) * rb + 4 * bb..][..bb].copy_from_slice(&src);
            set_d(fmt, &mut gb[(2 * 80 + 5) * rb + bb..][..bb], 0x7c00);
            set_d(fmt, &mut gb[(2 * 80 + 5) * rb + 4 * bb..][..bb], 0xfc00);
            let bad = GuStack {
                fmt,
                g: gb,
                u: Vec::new(),
                experts: st.experts,
                rpe: st.rpe,
                k: st.k,
            };
            let wb = bad.upload(s, false)?;
            let (yb, fault_b) = down_q8(c, ty, &wb, &act, &clean_sel, st.rpe)?;
            let poisoned = |si: usize, r: usize| {
                let id = clean_sel[si];
                id != u32::MAX && ((id == 1 && r == 3) || (id == 2 && r == 5))
            };
            let mut nan_rows = true;
            let mut rest_same = true;
            for (si, _) in clean_sel.iter().enumerate() {
                for r in 0..st.rpe {
                    let (a, b) = (clean[si * st.rpe + r], yb[si * st.rpe + r]);
                    if poisoned(si, r) {
                        nan_rows &= b.is_nan();
                    } else {
                        rest_same &= a.to_bits() == b.to_bits();
                    }
                }
            }
            let nan_pass = nan_rows && rest_same && fault_b.is_none();
            ok &= nan_pass;
            println!(
                "nan_d_down[{} k={}] poisoned_rows_nan={} others_bit_equal={} fault=\"{}\" {}",
                ty.name().unwrap_or("?"),
                st.k,
                verdict(nan_rows),
                verdict(rest_same),
                shown(&fault_b),
                verdict(nan_pass),
            );
        }
        Ok(ok)
    }

    /// Clause 12: the IQ2_XS and IQ3_S gate·ups and the `Q8Act` downs in one graph.
    fn check_q8_capture(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let gu = gu_stack(IqFormat::Iq2Xs, 4096, 4, 80)?;
        let (wg, wu) = (gu.upload(s, false)?, gu.upload(s, true)?);
        let gu3 = gu_stack(IqFormat::Iq3S, 4096, 4, 80)?;
        let (wg3, wu3) = (gu3.upload(s, false)?, gu3.upload(s, true)?);
        let m = 2usize;
        let xd = DeviceBuffer::from_host(s, &seeded(m * gu.k, 9201, -2.0, 4.0))?;
        let mut act = Q8Act::with_k(s, m, gu.k)?;
        c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
        let sel = sel_of(m, 4);
        let sel_dev = DeviceBuffer::from_host(s, &sel)?;
        let n = SLOTS_DOWN;
        let sel_d = sel_down(4);
        let sel_d_dev = DeviceBuffer::from_host(s, &sel_d)?;
        let mut downs = Vec::new();
        for fmt in Q8_FMTS {
            let st = gu_stack(fmt, KS_DOWN[0], 4, 80)?;
            let w = st.upload(s, false)?;
            let (a, _) = slot_act(c, &seeded(n * st.k, 9301, -2.0, 4.0), st.k, n, n)?;
            downs.push((fmt.ggml(), st.rpe, w, a));
        }
        s.synchronize()?;
        let sink = c.gpu.unlabelled_sink();
        let eager = |st: &CudaStream,
                     h: &mut DeviceBuffer<f32>,
                     h3: &mut DeviceBuffer<f32>,
                     ys: &mut [DeviceBuffer<f32>]|
         -> Result<(), GpuError> {
            c.iqsel.enqueue_gate_up(
                st,
                &IqGateUp {
                    ty: GgmlType::IQ2_XS,
                    wg: &wg,
                    wu: &wu,
                    act: &act,
                    sel: &sel_dev,
                    n_slots: sel.len(),
                    rows_per_expert: gu.rpe,
                    slots_per_col: SLOTS,
                    rule: CLAMP0,
                },
                sink,
                h,
            )?;
            c.iqsel.enqueue_gate_up(
                st,
                &IqGateUp {
                    ty: GgmlType::IQ3_S,
                    wg: &wg3,
                    wu: &wu3,
                    act: &act,
                    sel: &sel_dev,
                    n_slots: sel.len(),
                    rows_per_expert: gu3.rpe,
                    slots_per_col: SLOTS,
                    rule: CLAMP0,
                },
                sink,
                h3,
            )?;
            for ((ty, rpe, w, a), y) in downs.iter().zip(ys.iter_mut()) {
                c.iqsel.enqueue_gemv_sel(
                    st,
                    *ty,
                    &SelDown {
                        w,
                        act: a,
                        sel: &sel_d_dev,
                        n_slots: n,
                        rows_per_expert: *rpe,
                    },
                    sink,
                    y,
                )?;
            }
            Ok(())
        };
        let bufs = |s: &CudaStream| {
            Ok::<_, GateError>((
                DeviceBuffer::from_host(s, &vec![SENT; sel.len() * gu.rpe])?,
                DeviceBuffer::from_host(s, &vec![SENT; sel.len() * gu3.rpe])?,
                (0..downs.len())
                    .map(|_| DeviceBuffer::from_host(s, &vec![SENT; n * 80]))
                    .collect::<Result<Vec<_>, _>>()?,
            ))
        };
        let read = |h: &DeviceBuffer<f32>, h3: &DeviceBuffer<f32>, ys: &[DeviceBuffer<f32>]| {
            let mut all = vec![h.to_host_vec(s)?, h3.to_host_vec(s)?];
            for y in ys {
                all.push(y.to_host_vec(s)?);
            }
            Ok::<_, GateError>(all)
        };
        let (mut eh, mut eh3, mut eys) = bufs(s)?;
        eager(s, &mut eh, &mut eh3, &mut eys)?;
        s.synchronize()?;
        let first = read(&eh, &eh3, &eys)?;
        let (mut fh, mut fh3, mut fys) = bufs(s)?;
        eager(s, &mut fh, &mut fh3, &mut fys)?;
        s.synchronize()?;
        let second = read(&fh, &fh3, &fys)?;
        let (mut gh, mut gh3, mut gys) = bufs(s)?;
        let graph = c
            .gpu
            .capture(|cap| eager(cap, &mut gh, &mut gh3, &mut gys))?;
        let nodes = graph.node_count();
        graph.launch(s)?;
        s.synchronize()?;
        let replayed = read(&gh, &gh3, &gys)?;
        drop(graph);
        let same = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().zip(b).all(|(x, y)| bits_equal(x, y));
        let (second_ok, replay_ok) = (same(&first, &second), same(&first, &replayed));
        let no_fault = c.gpu.take_fault()?.is_none();
        let want = 2 + Q8_FMTS.len();
        let pass = nodes == want && second_ok && replay_ok && no_fault;
        println!(
            "capture_q8 graph_nodes={nodes} (want {want}) replay_bits={} second_eager_bits={} \
             fault=none {}",
            verdict(replay_ok),
            verdict(second_ok),
            verdict(pass),
        );
        Ok(pass)
    }

    /// Rows of clause 16's matrix: past a whole count of the entries' eight-row
    /// blocks.
    const DENSE_ROWS: usize = 643;
    /// Clause 16's widths: a partial last lane iteration, and ten super-blocks.
    const KS_DENSE: [usize; 2] = [2304, 2560];

    /// One Q2_0 row's dot with a 128-value q8_1 column by the entry's rule: a
    /// lane's term a 32-value half block, `fma(d·d_x, Σ (code − 1)·q, f)`, then
    /// the butterfly.
    fn dot_host_q2_0(row: &[u8], col: &Col) -> f32 {
        butterfly(std::array::from_fn(|lane| {
            let mut f = 0.0f32;
            for b in (lane..col.0.len() / 32).step_by(32) {
                let (d, i) = q2_0_half_sum(row, b, &col.0);
                f = (d * col.1[b / 4]).mul_add(i as f32, f);
            }
            f
        }))
    }

    /// Half block `b` (32 values) of a Q2_0 row: its `d` and the exact sum of
    /// its values `code − 1` times the column's codes.
    fn q2_0_half_sum(row: &[u8], b: usize, xq: &[i8]) -> (f32, i32) {
        let blk = &row[b / 2 * Q2_0_BLOCK_BYTES..][..Q2_0_BLOCK_BYTES];
        let i = (0..32)
            .map(|j| {
                let code = i32::from((blk[2 + 8 * (b % 2) + j / 4] >> (2 * (j % 4))) & 3) - 1;
                code * i32::from(xq[32 * b + j])
            })
            .sum();
        (half_to_f32(u16::from_le_bytes([blk[0], blk[1]])), i)
    }

    /// Clause 16's reference for one Q2_0 row: the f64 dot of the dequantized
    /// row `w` with `x` and [`dot_ref`]'s bound over the rule's own lane terms.
    fn dot_ref_q2_0(row: &[u8], w: &[f32], x: &[f32], col: &Col) -> (f64, f64) {
        let (mut exact, mut quant, mut mag) = (0.0f64, 0.0f64, 0.0f64);
        for (b, (wb, xb)) in w.chunks(128).zip(x.chunks(128)).enumerate() {
            let sw: f64 = wb.iter().map(|&v| f64::from(v).abs()).sum();
            exact += wb
                .iter()
                .zip(xb)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            quant += f64::from(col.1[b]) / 2.0 * (1.0 + 256.0 * U) * sw;
        }
        let halves = w.len() / 32;
        for b in 0..halves {
            let (d, i) = q2_0_half_sum(row, b, &col.0);
            mag += (f64::from(d) * f64::from(col.1[b / 4]) * f64::from(i)).abs();
        }
        (exact, quant + gamma(2 * halves.div_ceil(32) + 6) * mag)
    }

    /// Clause 16 (module doc) for the type of `fmt`, `None` Q2_0, at width `k`.
    fn check_dense(c: &Ctx, fmt: Option<IqFormat>, k: usize) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let ty = fmt.map_or(GgmlType::Q2_0, IqFormat::ggml);
        let bytes = match fmt {
            Some(f) => gu_stack(f, k, 1, DENSE_ROWS)?.g,
            None => q2_0_stack(k / 32, 1, DENSE_ROWS, 0x51ce_0031 + k as u64).bytes,
        };
        let rb = bytes.len() / DENSE_ROWS;
        let upload = |bytes: &[u8]| -> Result<DeviceTensor<u32>, GateError> {
            let words = stream_words_of(bytes, DENSE_ROWS)?;
            let cols = words.len() / DENSE_ROWS;
            Ok(DeviceTensor::upload(s, &words, DENSE_ROWS, cols)?)
        };
        let launch = |ty: GgmlType,
                      w: &DeviceTensor<u32>,
                      act: &Q8Act,
                      one: &[u32]|
         -> Result<(Vec<f32>, Option<Fault>), GateError> {
            let one = DeviceBuffer::from_host(s, one)?;
            let mut y = DeviceBuffer::from_host(s, &vec![SENT; act.m() * DENSE_ROWS])?;
            let sink = c.gpu.unlabelled_sink();
            c.iqsel
                .enqueue_gemv_one_expert(s, ty, (w, act, &one), sink, &mut y)?;
            s.synchronize()?;
            Ok((y.to_host_vec(s)?, c.gpu.take_fault()?))
        };
        let w = upload(&bytes)?;
        // The poisoned copy: row 5's super-block 1 (Q2_0: block 1).
        const POISONED: usize = 5;
        let mut bad = bytes.clone();
        match fmt {
            Some(f) => set_d(
                f,
                &mut bad[POISONED * rb + f.block_bytes()..][..f.block_bytes()],
                0x7e00,
            ),
            None => bad[POISONED * rb + Q2_0_BLOCK_BYTES..][..2]
                .copy_from_slice(&0x7e00u16.to_le_bytes()),
        }
        let w_bad = upload(&bad)?;
        let mut ok = true;
        for m in [1usize, 3] {
            let x = seeded(m * k, 9601 + (k + m) as u32, -2.0, 4.0);
            let xd = DeviceBuffer::from_host(s, &x)?;
            let mut act = Q8Act::with_k(s, m, k)?;
            c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
            s.synchronize()?;
            let cols = act_cols(&act, s)?;
            let one = vec![0u32; m];
            let (y, fault) = launch(ty, &w, &act, &one)?;
            let (again, fault2) = launch(ty, &w, &act, &one)?;
            let mut host = vec![0.0f32; m * DENSE_ROWS];
            let (mut out_of_band, mut worst) = (0usize, 0.0f64);
            let (mut wv, mut port) = (vec![0.0f32; k], vec![0.0f32; k]);
            let mut decode = true;
            for r in 0..DENSE_ROWS {
                let row = &bytes[r * rb..][..rb];
                dequant_row(ty, row, &mut wv)?;
                if let Some(f) = fmt {
                    ref_dequant(f, row, &mut port)?;
                    decode &= bits_equal(&wv, &port);
                }
                for (col, xc) in x.chunks(k).enumerate() {
                    let at = col * DENSE_ROWS + r;
                    let (bits, (exact, bound)) = match fmt {
                        Some(f) => (
                            dot_host(f, row, &cols[col]),
                            dot_ref(f, row, &wv, xc, &cols[col]),
                        ),
                        None => (
                            dot_host_q2_0(row, &cols[col]),
                            dot_ref_q2_0(row, &wv, xc, &cols[col]),
                        ),
                    };
                    host[at] = bits;
                    let err = (f64::from(y[at]) - exact).abs();
                    // A NaN output is out of the band, not beside it.
                    if !y[at].is_finite() || err > bound {
                        out_of_band += 1;
                    }
                    worst = worst.max(err / bound);
                }
            }
            let bits = bits_equal(&y, &host);
            let rerun = bits_equal(&y, &again);
            let (y_bad, fault3) = launch(ty, &w_bad, &act, &one)?;
            let nan = y_bad.iter().zip(&y).enumerate().all(|(i, (b, a))| {
                if i % DENSE_ROWS == POISONED {
                    b.is_nan()
                } else {
                    a.to_bits() == b.to_bits()
                }
            });
            let clean = fault.is_none() && fault2.is_none() && fault3.is_none();
            // An id past the one expert in the last column: the `_sel` launch names it. A type of the
            // interleaved list past one column is read once for all of them and no id is read, so the rows
            // stand.
            let mut past = one.clone();
            past[m - 1] = 1;
            let (y_past, fault4) = launch(ty, &w, &act, &past)?;
            let split = (m - 1) * DENSE_ROWS;
            let named = fault4.as_ref().is_some_and(|f| {
                GpuError::fault("gate_iq_sel", *f)
                    .to_string()
                    .contains("expert_id")
            });
            let ids = if m == 1 || !narrow::INTERLEAVED.contains(&ty) {
                named
                    && y_past[split..]
                        .iter()
                        .all(|v| v.to_bits() == SENT.to_bits())
            } else {
                fault4.is_none() && bits_equal(&y_past, &y)
            };
            let pass = decode && bits && rerun && out_of_band == 0 && nan && clean && ids;
            ok &= pass;
            println!(
                "dense[{} k={k} rows={DENSE_ROWS} m={m}] dequant_is_port={} host_rule_bits={} rerun={} f64_band={} \
                 worst_err_over_band={worst:.3} nan_d_row_only={} past_expert_rule={} fault=\"{}\" {}{}",
                ty.name().unwrap_or("?"),
                verdict(decode),
                verdict(bits),
                verdict(rerun),
                verdict(out_of_band == 0),
                verdict(nan),
                verdict(ids),
                shown(&fault),
                verdict(pass),
                mismatch(" host_rule", &y, &host),
            );
        }
        let xd = DeviceBuffer::from_host(s, &seeded(k, 9701, -2.0, 4.0))?;
        let mut act = Q8Act::with_k(s, 1, k)?;
        c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, 1, 0)?;
        let refused = launch(GgmlType::Q4_K, &w, &act, &[0]).is_err();
        println!(
            "dense[{} k={k}] q4_k_refused={}",
            ty.name().unwrap_or("?"),
            verdict(refused)
        );
        Ok(ok && refused)
    }

    /// Clause 17 (module doc) at width `k`.
    fn check_gu_q2_0(c: &Ctx, k: usize) -> Result<bool, GateError> {
        const EXPERTS: usize = 3;
        const RPE: usize = 80;
        let s = c.gpu.stream();
        let [g, u] = [0x51ce_0041u64, 0x51ce_0042]
            .map(|seed| q2_0_stack(k / 32, EXPERTS, RPE, seed + k as u64));
        let (wg, wu) = (g.upload(s)?, u.upload(s)?);
        let rb = g.bytes.len() / (EXPERTS * RPE);
        let (code, limit) = CLAMP0.code("gate_iq_sel")?;
        let mut ok = true;
        for m in [1usize, 8] {
            let x = seeded(m * k, 9801 + (k + m) as u32, -2.0, 4.0);
            let xd = DeviceBuffer::from_host(s, &x)?;
            let mut act = Q8Act::with_k(s, m, k)?;
            c.gpu.enqueue_quantize_q8_1_cols(&xd, &mut act, m, 0)?;
            s.synchronize()?;
            let cols = act_cols(&act, s)?;
            let launch = |sel: &[u32]| -> Result<(Vec<f32>, Option<Fault>), GateError> {
                let sel_dev = DeviceBuffer::from_host(s, sel)?;
                let mut h = DeviceBuffer::from_host(s, &vec![SENT; sel.len() * RPE])?;
                c.iqsel.enqueue_gate_up(
                    s,
                    &IqGateUp {
                        ty: GgmlType::Q2_0,
                        wg: &wg,
                        wu: &wu,
                        act: &act,
                        sel: &sel_dev,
                        n_slots: sel.len(),
                        rows_per_expert: RPE,
                        slots_per_col: SLOTS,
                        rule: CLAMP0,
                    },
                    c.gpu.unlabelled_sink(),
                    &mut h,
                )?;
                s.synchronize()?;
                Ok((h.to_host_vec(s)?, c.gpu.take_fault()?))
            };
            let sel = sel_of(m, EXPERTS);
            let (h, fault) = launch(&sel)?;
            let (again, fault2) = launch(&sel)?;
            let mut host = vec![SENT; h.len()];
            let (mut out_of_band, mut worst) = (0usize, 0.0f64);
            let mut w = vec![0.0f32; k];
            for (si, &id) in sel.iter().enumerate().filter(|&(_, &id)| id != u32::MAX) {
                let col = si / SLOTS;
                for r in 0..RPE {
                    let at = (id as usize * RPE + r) * rb;
                    let mut dot = |st: &NlStack| -> Result<(f32, (f64, f64)), GateError> {
                        let row = &st.bytes[at..][..rb];
                        dequant_row(GgmlType::Q2_0, row, &mut w)?;
                        let exact = dot_ref_q2_0(row, &w, &x[col * k..][..k], &cols[col]);
                        Ok((dot_host_q2_0(row, &cols[col]), exact))
                    };
                    let (gh, (g64, eg)) = dot(&g)?;
                    let (uh, (u64v, eu)) = dot(&u)?;
                    host[si * RPE + r] = act::apply(code, limit, gh, uh);
                    let hv = f64::from(h[si * RPE + r]);
                    let bound = 1.1 * eg * u64v.abs()
                        + silu64(g64).abs() * eu
                        + 16.0 * U * (g64 * u64v).abs().max(hv.abs());
                    let err = (hv - silu64(g64) * u64v).abs();
                    // A NaN output is out of the band, not beside it.
                    if !hv.is_finite() || err > bound {
                        out_of_band += 1;
                    }
                    worst = worst.max(err / bound);
                }
            }
            let bits = bits_equal(&h, &host);
            let rerun = bits_equal(&h, &again);
            let sentinel = host_slots_sent(&sel, &h, RPE);
            const STRAY: usize = 3;
            let mut past = sel.clone();
            past[STRAY] = EXPERTS as u32;
            let (h_past, fault3) = launch(&past)?;
            let ids = fault3.as_ref().is_some_and(|f| {
                GpuError::fault("gate_iq_sel", *f)
                    .to_string()
                    .contains("expert_id")
            }) && h_past.iter().zip(&h).enumerate().all(|(i, (b, a))| {
                if i / RPE == STRAY {
                    b.is_nan()
                } else {
                    a.to_bits() == b.to_bits()
                }
            });
            let clean = fault.is_none() && fault2.is_none();
            let pass = bits && rerun && sentinel && out_of_band == 0 && ids && clean;
            ok &= pass;
            println!(
                "gu[q2_0 k={k} experts={EXPERTS} rpe={RPE} m={m}] host_rule_bits={} rerun={} \
                 host_slots_sentinel={} f64_band={} worst_err_over_band={worst:.3} \
                 past_stack_nan_named={} fault=\"{}\" {}{}",
                verdict(bits),
                verdict(rerun),
                verdict(sentinel),
                verdict(out_of_band == 0),
                verdict(ids),
                shown(&fault),
                verdict(pass),
                mismatch(" host_rule", &h, &host),
            );
        }
        Ok(ok)
    }

    /// Bolt's routed (expert count, width) pairs clause 13 runs: every width
    /// of the file, at its smallest and largest layer counts and two between
    /// (`bolt-arch.md`'s R0 section lists the twelve).
    const BOLT_PAIRS: [(usize, usize); 4] = [(240, 1536), (304, 2048), (432, 2304), (496, 2560)];
    /// Bolt's latent width: the routed up's K and the down's rows an expert.
    const BOLT_LATENT: usize = 1024;
    /// Bolt's routed slots a token.
    const BOLT_TOP: usize = 9;
    /// Tokens of the up's launches: two runs of [`BOLT_TOP`] slots.
    const BOLT_TOKENS: usize = 2;
    /// PIN(2026-10-16): clause 13's `max|ours − f64 ref| / max|ref|`, the
    /// larger over the four pairs, per leg, rounded up: 4.952e-3 (up, 496 ×
    /// 2,560) and 5.725e-3 (down, 240 × 1,536) — the dot class's 0.4 % with
    /// the spread of 18 and 9 slots' rows.
    const REL_PIN_BOLT: [(&str, f64); 2] = [("up", 5.0e-3), ("down", 5.8e-3)];

    /// A seeded IQ2_XXS stack of `experts · rpe` rows of `k` values
    /// (`iq_rows::seeded_blocks`), in the gate·up stack's shape with no up.
    fn bolt_stack(experts: usize, rpe: usize, k: usize, seed: u64) -> GuStack {
        GuStack {
            fmt: IqFormat::Iq2Xxs,
            g: seeded_blocks(IqFormat::Iq2Xxs, experts * rpe * k / 256, seed),
            u: Vec::new(),
            experts,
            rpe,
            k,
        }
    }

    /// Clause 13's ids, [`BOLT_TOP`] a token for `tokens` tokens of a layer
    /// of `n` experts: the first and the last expert, an expert twice in a
    /// token and in both, `HOST` at slot 6.
    fn bolt_sel(tokens: usize, n: usize) -> Vec<u32> {
        let n = n as u32;
        (0..tokens as u32)
            .flat_map(|t| {
                [
                    0,
                    n - 1,
                    17 * t + 5,
                    n / 2,
                    3,
                    n - 2 - t,
                    u32::MAX,
                    1 + t,
                    0,
                ]
            })
            .collect()
    }

    /// The one-stack `_sel` (`enqueue_gemv_sel_cols`, slot `s` on column `s /
    /// spc`) into a SENT-filled buffer, synchronized: the rows and the fault.
    fn sel_cols(
        c: &Ctx,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        sel: &[u32],
        rpe: usize,
        spc: usize,
    ) -> Result<(Vec<f32>, Option<Fault>), GateError> {
        let stream = c.gpu.stream();
        let sel_dev = DeviceBuffer::from_host(stream, sel)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; sel.len() * rpe])?;
        c.iqsel.enqueue_gemv_sel_cols(
            stream,
            GgmlType::IQ2_XXS,
            &SelDown {
                w,
                act,
                sel: &sel_dev,
                n_slots: sel.len(),
                rows_per_expert: rpe,
            },
            spc,
            c.gpu.unlabelled_sink(),
            &mut y,
        )?;
        stream.synchronize()?;
        Ok((y.to_host_vec(stream)?, c.gpu.take_fault()?))
    }

    /// The host rule of [`sel_cols`]: `SENT` for `HOST` and ids past the
    /// stack, the host-rule dot with column `s / spc` elsewhere.
    fn sel_cols_host(st: &GuStack, cols: &[Col], sel: &[u32], spc: usize) -> Vec<f32> {
        let mut y = vec![SENT; sel.len() * st.rpe];
        for (s, &id) in sel.iter().enumerate() {
            if id as usize >= st.experts {
                continue;
            }
            for r in 0..st.rpe {
                let ra = id as usize * st.rpe + r;
                y[s * st.rpe + r] = dot_host(st.fmt, st.row(false, ra), &cols[s / spc]);
            }
        }
        y
    }

    /// The plane kernel's rows for the same slots: per slot, `iq2_xxs_rows`
    /// over `IqFormat::repack` of its expert's rows against the one column
    /// the slot reads (`s / spc`, copied out of `act`).
    fn sel_cols_planes(
        c: &Ctx,
        st: &GuStack,
        act: &Q8Act,
        sel: &[u32],
        spc: usize,
    ) -> Result<Vec<f32>, GateError> {
        let s = c.gpu.stream();
        let (q4, _s8, d8) = walk_a_planes(act);
        let (q4, d8) = (q4.to_host_vec(s)?, d8.to_host_vec(s)?);
        let n_sb = st.k / 256;
        let (cw, cd) = (256 * n_sb.div_ceil(4), 2 * n_sb);
        let rb = st.row_bytes();
        let mut want = vec![SENT; sel.len() * st.rpe];
        for (si, &id) in sel.iter().enumerate() {
            let e = id as usize;
            if e >= st.experts {
                continue;
            }
            let col = si / spc;
            let rows = IqRows::upload(
                s,
                st.fmt,
                &st.g[e * st.rpe * rb..][..st.rpe * rb],
                st.rpe,
                st.k,
            )?;
            let qd = DeviceBuffer::from_host(s, &q4[col * cw..(col + 1) * cw])?;
            let d8d = DeviceBuffer::from_host(s, &d8[col * cd..(col + 1) * cd])?;
            let mut ye = DeviceBuffer::from_host(s, &vec![0.0f32; st.rpe])?;
            c.iq.enqueue_rows(s, &rows, &qd, &d8d, 1, &mut ye)?;
            want[si * st.rpe..(si + 1) * st.rpe].copy_from_slice(&ye.to_host_vec(s)?);
        }
        Ok(want)
    }

    /// Clause 13 over one leg (the up or the down of one pair): the slots'
    /// rows against the host rule (bits), a rerun, a wider activation, the
    /// plane kernel (bits), every output finite and written and `HOST` rows
    /// at the sentinel, and the f64 band of `dot_ref` over every row of
    /// every slot; the leg's `max|ours − ref| / max|ref|`.
    #[allow(
        clippy::too_many_arguments,
        reason = "one leg's stack, its activation in three forms and the slots' ids and column rule"
    )]
    fn check_bolt_leg(
        c: &Ctx,
        leg: &str,
        st: &GuStack,
        w: &DeviceTensor<u32>,
        x: &[f32],
        (act, cols, wide): (&Q8Act, &[Col], &Q8Act),
        sel: &[u32],
        spc: usize,
    ) -> Result<(bool, f64), GateError> {
        let (y, fault) = sel_cols(c, w, act, sel, st.rpe, spc)?;
        let (again, fault2) = sel_cols(c, w, act, sel, st.rpe, spc)?;
        let (y_wide, fault3) = sel_cols(c, w, wide, sel, st.rpe, spc)?;
        let host = sel_cols_host(st, cols, sel, spc);
        let planes = sel_cols_planes(c, st, act, sel, spc)?;
        let bits = bits_equal(&y, &host);
        let rerun = bits_equal(&y, &again);
        let wide_bits = bits_equal(&y, &y_wide);
        let cross = bits_equal(&y, &planes);
        let sentinel = host_slots_sent(sel, &y, st.rpe);
        let written = sel.iter().enumerate().all(|(si, &id)| {
            id == u32::MAX
                || y[si * st.rpe..(si + 1) * st.rpe]
                    .iter()
                    .all(|v| v.is_finite() && v.to_bits() != SENT.to_bits())
        });
        let no_fault = fault.is_none() && fault2.is_none() && fault3.is_none();
        let (mut err_max, mut ref_max, mut ratio_max) = (0.0f64, 0.0f64, 0.0f64);
        let mut w_f32 = vec![0.0f32; st.k];
        for (si, &id) in sel.iter().enumerate() {
            if id == u32::MAX {
                continue;
            }
            let col = si / spc;
            for r in 0..st.rpe {
                let rb = st.row(false, id as usize * st.rpe + r);
                dequant_row(GgmlType::IQ2_XXS, rb, &mut w_f32)?;
                let (exact, bound) = dot_ref(
                    st.fmt,
                    rb,
                    &w_f32,
                    &x[col * st.k..(col + 1) * st.k],
                    &cols[col],
                );
                let err = (f64::from(y[si * st.rpe + r]) - exact).abs();
                err_max = err_max.max(err);
                ref_max = ref_max.max(exact.abs());
                ratio_max = ratio_max.max(err / bound);
            }
        }
        let in_band = ratio_max <= 1.0;
        let rel = err_max / ref_max;
        let pass =
            bits && rerun && wide_bits && cross && sentinel && written && in_band && no_fault;
        println!(
            "bolt_{leg}[IQ2_XXS experts={} rpe={} k={} slots={} slots_per_col={spc}] host_rule_bits={} \
             rerun={} wide_act={} cross_layout={} host_slots_sentinel={} finite_and_written={} \
             f64_band={} (worst err/bound {ratio_max:.3e}) rel={rel:.4e} fault=\"{}\" {}{}{}",
            st.experts,
            st.rpe,
            st.k,
            sel.len(),
            verdict(bits),
            verdict(rerun),
            verdict(wide_bits),
            verdict(cross),
            verdict(sentinel),
            verdict(written),
            verdict(in_band),
            shown(&fault),
            verdict(pass),
            mismatch("host_rule", &y, &host),
            mismatch("cross", &y, &planes),
        );
        Ok((pass, rel))
    }

    /// Clause 13 at one (expert count, width) pair: the routed up (K =
    /// [`BOLT_LATENT`], `w` rows an expert, [`BOLT_TOKENS`] tokens of
    /// [`BOLT_TOP`] slots on their token's column) and the routed down (K =
    /// `w`, [`BOLT_LATENT`] rows an expert, one token's slots a column each,
    /// through both launchers), then an id at the layer's count, which the
    /// launch refuses on the card: `ExpertId`, its rows at the sentinel,
    /// every other slot the clean launch's. The two legs' `rel`.
    fn check_bolt(c: &Ctx, n: usize, w: usize) -> Result<(bool, f64, f64), GateError> {
        let s = c.gpu.stream();
        let seed = 0xb017_0000_0000_u64 ^ ((n as u64) << 16) ^ w as u64;
        let mut ok = true;

        let up = bolt_stack(n, w, BOLT_LATENT, seed);
        let wu = up.upload(s, false)?;
        let t = BOLT_TOKENS;
        let xu = seeded(t * BOLT_LATENT, 9401 + w as u32, -2.0, 4.0);
        let (act_u, cols_u) = slot_act(c, &xu, BOLT_LATENT, t, t)?;
        let (wide_u, _) = slot_act(c, &xu, BOLT_LATENT, t, t + 2)?;
        let sel_u = bolt_sel(t, n);
        let (pass, rel_up) = check_bolt_leg(
            c,
            "up",
            &up,
            &wu,
            &xu,
            (&act_u, &cols_u, &wide_u),
            &sel_u,
            BOLT_TOP,
        )?;
        ok &= pass;

        // The layer's own count: id n is a slot of a larger layer, past this one.
        let (clean, _) = sel_cols(c, &wu, &act_u, &sel_u, w, BOLT_TOP)?;
        let mut bad = sel_u.clone();
        bad[2] = n as u32;
        let (yb, fault) = sel_cols(c, &wu, &act_u, &bad, w, BOLT_TOP)?;
        let bad_sent = yb[2 * w..3 * w]
            .iter()
            .all(|&v| v.to_bits() == SENT.to_bits());
        let named = fault.is_some_and(|f| {
            GpuError::fault("gate_iq_sel", f)
                .to_string()
                .contains("expert_id")
        });
        let others_same = clean
            .iter()
            .zip(&yb)
            .enumerate()
            .all(|(i, (a, b))| i / w == 2 || a.to_bits() == b.to_bits());
        let (_, next_fault) = sel_cols(c, &wu, &act_u, &sel_u, w, BOLT_TOP)?;
        let ids_pass = bad_sent && named && others_same && next_fault.is_none();
        ok &= ids_pass;
        println!(
            "bolt_ids[IQ2_XXS experts={n} rpe={w}] id_{n}_sentinel={} fault_names_expert_id={} \
             others_are_clean={} next_clean_clean={} fault=\"{}\" {}",
            verdict(bad_sent),
            verdict(named),
            verdict(others_same),
            verdict(next_fault.is_none()),
            shown(&fault),
            verdict(ids_pass),
        );
        drop((up, wu));

        let down = bolt_stack(n, BOLT_LATENT, w, seed ^ (1 << 40));
        let wd = down.upload(s, false)?;
        let xd = seeded(BOLT_TOP * w, 9501 + w as u32, -2.0, 4.0);
        let (act_d, cols_d) = slot_act(c, &xd, w, BOLT_TOP, BOLT_TOP)?;
        let (wide_d, _) = slot_act(c, &xd, w, BOLT_TOP, BOLT_TOP + 3)?;
        let sel_d = bolt_sel(1, n);
        let (pass, rel_down) = check_bolt_leg(
            c,
            "down",
            &down,
            &wd,
            &xd,
            (&act_d, &cols_d, &wide_d),
            &sel_d,
            1,
        )?;
        ok &= pass;
        let (y1, f1) = sel_cols(c, &wd, &act_d, &sel_d, BOLT_LATENT, 1)?;
        let (y2, f2) = down_q8(c, GgmlType::IQ2_XXS, &wd, &act_d, &sel_d, BOLT_LATENT)?;
        let same = bits_equal(&y1, &y2) && f1.is_none() && f2.is_none();
        ok &= same;
        println!(
            "bolt_down_launchers[IQ2_XXS experts={n} k={w}] gemv_sel_eq_gemv_sel_cols_1={} {}",
            verdict(same),
            verdict(same),
        );
        Ok((ok, rel_up, rel_down))
    }

    /// Clause 13's refusals of `enqueue_gemv_sel_cols` by name: a
    /// `slots_per_col` of 0, a run of slots on another format's entry, an
    /// activation of fewer columns than the runs, short ids.
    fn check_bolt_refusals(c: &Ctx) -> Result<bool, GateError> {
        let s = c.gpu.stream();
        let st = bolt_stack(4, 64, BOLT_LATENT, 0xb017_4ef5);
        let w = st.upload(s, false)?;
        let x = seeded(2 * BOLT_LATENT, 9601, -2.0, 4.0);
        let (act1, _) = slot_act(c, &x, BOLT_LATENT, 1, 1)?;
        let (act2, _) = slot_act(c, &x, BOLT_LATENT, 2, 2)?;
        let sel18 = DeviceBuffer::from_host(s, &[0u32; 2 * BOLT_TOP])?;
        let sel3 = DeviceBuffer::from_host(s, &[0u32; 3])?;
        let mut y = DeviceBuffer::from_host(s, &vec![SENT; 2 * BOLT_TOP * 64])?;
        let sink = c.gpu.unlabelled_sink();
        let mut launch = |ty: GgmlType, act: &Q8Act, sel: &DeviceBuffer<u32>, spc: usize| {
            c.iqsel
                .enqueue_gemv_sel_cols(
                    s,
                    ty,
                    &SelDown {
                        w: &w,
                        act,
                        sel,
                        n_slots: 2 * BOLT_TOP,
                        rows_per_expert: 64,
                    },
                    spc,
                    sink,
                    &mut y,
                )
                .err()
        };
        let cases = [
            (
                "slots_per_col_0",
                launch(GgmlType::IQ2_XXS, &act2, &sel18, 0),
            ),
            (
                "iq2_xs_slots_per_col_9",
                launch(GgmlType::IQ2_XS, &act2, &sel18, BOLT_TOP),
            ),
            (
                "one_column_for_two_runs",
                launch(GgmlType::IQ2_XXS, &act1, &sel18, BOLT_TOP),
            ),
            (
                "short_sel",
                launch(GgmlType::IQ2_XXS, &act2, &sel3, BOLT_TOP),
            ),
        ];
        let mut ok = true;
        for (case, e) in cases {
            // The IQ2_XS case pins the refusal's own message: a stack-width error from
            // stack_experts carries the same `what` and would otherwise pass this clause.
            let pass = matches!(
                &e,
                Some(GpuError::Shape {
                    what: "QuantSelKernels::enqueue_gemv_sel_cols",
                    ..
                }) if case != "iq2_xs_slots_per_col_9"
                    || e.as_ref().is_some_and(|err| {
                        err.to_string().contains("IQ2_XS reads 9 slots a column")
                    })
            );
            let want = if case == "iq2_xs_slots_per_col_9" {
                "Err(Shape enqueue_gemv_sel_cols: IQ2_XS reads 9 slots a column)"
            } else {
                "Err(Shape enqueue_gemv_sel_cols)"
            };
            println!(
                "refuse_cols[{case}] want={want} got=\"{}\" {}",
                e.map_or_else(|| "Ok".to_string(), |e| e.to_string()),
                verdict(pass)
            );
            ok &= pass;
        }
        s.synchronize()?;
        Ok(ok && c.gpu.take_fault()?.is_none())
    }

    pub fn run() -> Result<(), GateError> {
        let gpu = Gpu::new()?;
        if std::env::args().any(|a| a == "--bench-kernels") {
            return bench::run(&gpu);
        }
        let c = Ctx {
            iqsel: QuantSelKernels::load(gpu.context(), gpu.fault_word())?,
            iq: IqKernels::load(gpu.context())?,
            q80: Q80SelKernels::load(gpu.context(), gpu.fault_word())?,
            gpu,
        };
        let s = c.gpu.stream();
        let mut ok = true;
        let mut rels: Vec<(IqFormat, usize, f64)> = Vec::new();
        for fmt in GU_FMTS {
            for &k in gu_ks(fmt) {
                let st = gu_stack(fmt, k, 4, 80)?;
                let (wg, wu) = (st.upload(s, false)?, st.upload(s, true)?);
                let (pass, rel) = check_gu(&c, &st, &wg, &wu, fmt.has_planes(), true)?;
                ok &= pass;
                rels.push((fmt, k, rel));
            }
            // The 2 experts × 640 rows case, cycled rows: clause 1.
            let st = gu_stack(fmt, KS[0], 2, 640)?;
            let (wg, wu) = (st.upload(s, false)?, st.upload(s, true)?);
            let (pass, _) = check_gu(&c, &st, &wg, &wu, false, false)?;
            ok &= pass;
            // Clause 4 on the first geometry.
            let st4 = gu_stack(fmt, KS[0], 4, 80)?;
            let (wg4, wu4) = (st4.upload(s, false)?, st4.upload(s, true)?);
            ok &= check_silu(&c, &st4, &wg4, &wu4)?;
        }
        for (fmt, k, rel) in &rels {
            let pin = REL_PIN_GU
                .iter()
                .find(|(f, kp, _)| f == fmt && kp == k)
                .map(|&(_, _, p)| p)
                .ok_or("every gate·up geometry has a pin")?;
            let under = *rel <= pin;
            ok &= under;
            println!(
                "{:8} k={k} max|rel|, the larger of the m-sweep: {rel:.4e} (pin {pin:.1e}) {}",
                fmt.ggml().name().unwrap_or("?"),
                verdict(under),
            );
        }
        let mut nl_rels = Vec::new();
        // Clause 14 beside the first two: Lightning's up (84 blocks a row, 1,856
        // rows) and down (58 blocks, 2,688 rows) with a token's row repeated
        // over its ten slots.
        for (kb, rpe, seed, rep) in [
            (20usize, 2560usize, 0x51ce_0011u64, 1usize),
            (19, 2560, 0x51ce_0012, 1),
            (84, 1856, 0x51ce_0013, SLOTS),
            (58, 2688, 0x51ce_0014, SLOTS),
        ] {
            let st = nl_stack(kb, 3, rpe, seed);
            let w = st.upload(s)?;
            let (pass, rel) = check_nl(&c, &st, &w, rep)?;
            ok &= pass;
            nl_rels.push((st.k(), rel));
        }
        for (k, rel) in &nl_rels {
            let pin = REL_PIN_NL
                .iter()
                .find(|(kp, _)| kp == k)
                .map(|&(_, p)| p)
                .ok_or("every down geometry has a pin")?;
            let under = *rel <= pin;
            ok &= under;
            println!(
                "IQ4_NL   k={k} max|rel|, the larger of the m-sweep: {rel:.4e} (pin {pin:.1e}) {}",
                verdict(under),
            );
        }
        // Clause 15: the Q2_0 down at the Qwen3.8 down's K (640: 10 blocks of
        // 64, every other one at 2 mod 4), at K = 2,304 (two passes of a lane)
        // and at the one-block geometry.
        for (kb, rpe, seed) in [
            (20usize, 2560usize, 0x51ce_0021u64),
            (72, 512, 0x51ce_0022),
            (2, 64, 0x51ce_0023),
        ] {
            let st = q2_0_stack(kb, 3, rpe, seed);
            let w = st.upload(s)?;
            ok &= check_q2_0(&c, &st, &w)?;
        }
        ok &= check_q2_0_ids_nan_refusals(&c)?;
        for fmt in Q8_FMTS {
            for &k in &KS_DOWN {
                let st = gu_stack(fmt, k, 4, 80)?;
                let w = st.upload(s, false)?;
                ok &= check_q8_down(&c, &st, &w, fmt.has_planes())?;
            }
            // Two rows a warp, the last block part full, and an odd expert, whose
            // rows keep a warp each.
            for rpe in [82, 81] {
                let st = gu_stack(fmt, K_PAIRS, 4, rpe)?;
                let w = st.upload(s, false)?;
                ok &= check_q8_down(&c, &st, &w, fmt.has_planes())?;
            }
            // GLM's down rows (4,096 an expert) beside the dots above.
            let st = gu_stack(fmt, KS_DOWN[0], 2, 4096)?;
            let w = st.upload(s, false)?;
            ok &= check_q8_down(&c, &st, &w, false)?;
        }
        for fmt in Q8_FMTS.into_iter().map(Some).chain([None]) {
            for k in KS_DENSE {
                ok &= check_dense(&c, fmt, k)?;
            }
        }
        for k in KS {
            ok &= check_gu_q2_0(&c, k)?;
        }
        let mut bolt_rel = [0.0f64; 2];
        for (n, w) in BOLT_PAIRS {
            let (pass, up, down) = check_bolt(&c, n, w)?;
            ok &= pass;
            bolt_rel = [bolt_rel[0].max(up), bolt_rel[1].max(down)];
        }
        for ((leg, pin), rel) in REL_PIN_BOLT.iter().zip(bolt_rel) {
            let under = rel <= *pin;
            ok &= under;
            println!(
                "IQ2_XXS  bolt {leg} max|rel|, the larger of the four pairs: {rel:.4e} (pin {pin:.1e}) {}",
                verdict(under),
            );
        }
        ok &= check_bolt_refusals(&c)?;
        ok &= check_ids_and_nan(&c)?;
        ok &= check_q8_down_ids_nan(&c)?;
        ok &= check_capture(&c)?;
        ok &= check_q8_capture(&c)?;
        ok &= check_refusals(&c)?;
        let args: Vec<String> = std::env::args().collect();
        if let Some(p) = args
            .iter()
            .position(|a| a == "--model")
            .and_then(|i| args.get(i + 1))
        {
            ok &= check_real_file(&c, p)?;
        }
        println!("gate_iq_sel: {}", verdict(ok));
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
    /// `--bench-kernels`: the IQ2_XXS launches of Nemotron 3.5 Bolt at its
    /// shapes, the eager burst and the graph replay of each (`bench op=`
    /// rows), timed by `tools/ref/time-gate.sh` under the machine lease; no
    /// case runs and nothing asserts. The arms:
    /// - `iq2xxs_5376`, `iq2xxs_4096`: the shared expert's up (5,376 rows of K
    ///   = 4,096) and down (4,096 rows of K = 5,376), `iq2_xxs_rows` at one
    ///   column over seeded blocks (`IqRows` refuses a non-finite `d`);
    /// - `iq2xxs_moe_up_<n>x<w>`, `iq2xxs_moe_down_<n>x<w>`: one token's nine
    ///   routed slots of a layer of `n` experts of width `w`
    ///   (`iq2_xxs_gemv_sel`: the up K = 1,024 on the token's column, the down
    ///   K = `w` a column a slot), nine distinct experts spread over the
    ///   stack, its words [`fill_pattern`](crate::bench_arm::fill_pattern), as
    ///   `gate_gemm`'s arms.
    ///
    /// `bytes` is the weight rows the launch reads plus its activation words
    /// and outputs. `--bench-arm <op>` runs the arm of that name, and
    /// `--bench-arm iq2xxs` every arm above; a name no arm carries is a named
    /// error.
    mod bench {
        use super::{BOLT_LATENT, BOLT_PAIRS, BOLT_TOP};
        use crate::bench_arm::{
            GREPS, N, ROUNDS, burst, fill_pattern, fill_pattern_f32, print_arm, replay,
        };
        use bloomery_gpu::iq::{IqFormat, IqKernels, IqRows};
        use bloomery_gpu::kquant::{SelDown, walk_a_planes};
        use bloomery_gpu::quant_sel::QuantSelKernels;
        use bloomery_gpu::{DeviceTensor, Gpu, Q8Act};
        use bloomery_gpu_gates::GateError;
        use bloomery_gpu_gates::iq_rows::{BOLT_SHARED, seeded_blocks};
        use cuda_core::{CudaStream, DeviceBuffer};
        use gguf::quant::GgmlType;

        /// Whether `op` runs under `only` (an exact arm name, or `iq2xxs` for
        /// every arm).
        fn wanted(only: Option<&str>, op: &str) -> bool {
            only.is_none_or(|o| o == op || o == "iq2xxs")
        }

        /// `x` (`m` columns of `k` values) quantized into a fresh `Q8Act`.
        fn act(gpu: &Gpu, m: usize, k: usize) -> Result<Q8Act, GateError> {
            let s = gpu.stream();
            let x = DeviceBuffer::from_host(s, &fill_pattern_f32(m * k))?;
            let mut a = Q8Act::with_slots(s, m, k)?;
            gpu.enqueue_quantize_q8_1_cols(&x, &mut a, m, 0)?;
            s.synchronize()?;
            Ok(a)
        }

        /// One arm: its burst, its graph replay, its row.
        fn arm(
            gpu: &Gpu,
            op: &str,
            rows: usize,
            bytes: u64,
            enq: &mut dyn FnMut(&CudaStream) -> Result<(), bloomery_gpu::GpuError>,
        ) -> Result<(), GateError> {
            let s = gpu.stream();
            let e = burst(s, enq)?;
            let g = gpu.capture(|cs| (0..N).try_for_each(|_| enq(cs)))?;
            let r = replay(s, &g)?;
            print_arm(op, rows, bytes, g.node_count(), e, r);
            Ok(())
        }

        pub fn run(gpu: &Gpu) -> Result<(), GateError> {
            println!("bench n_per_burst={N} rounds={ROUNDS} graph_launches_per_round={GREPS}");
            let only = {
                let mut args = std::env::args().skip_while(|a| a != "--bench-arm");
                match args.next() {
                    None => None,
                    Some(_) => Some(args.next().ok_or(
                        "gate_iq_sel: --bench-arm wants an arm name (a `bench op=` value, or iq2xxs)",
                    )?),
                }
            };
            let only = only.as_deref();
            let s = gpu.stream();
            let sink = gpu.unlabelled_sink();
            let mut ran = false;

            let iq = IqKernels::load(gpu.context())?;
            let (hidden, width) = BOLT_SHARED;
            for (op, rows, k) in [
                ("iq2xxs_5376", width, hidden),
                ("iq2xxs_4096", hidden, width),
            ] {
                if !wanted(only, op) {
                    continue;
                }
                ran = true;
                let fmt = IqFormat::Iq2Xxs;
                let w =
                    IqRows::upload(s, fmt, &seeded_blocks(fmt, rows * k / 256, 0xbe0c), rows, k)?;
                let a = act(gpu, 1, k)?;
                let (q4, _s8, d8) = walk_a_planes(&a);
                let mut y = DeviceBuffer::<f32>::zeroed(s, rows)?;
                let bytes = (rows * k / 256 * IqFormat::Iq2Xxs.block_bytes()
                    + q4.len() * 4
                    + d8.len() * 4
                    + rows * 4) as u64;
                arm(gpu, op, rows, bytes, &mut |cs| {
                    iq.enqueue_rows(cs, &w, q4, d8, 1, &mut y)
                })?;
            }

            let iqsel = QuantSelKernels::load(gpu.context(), gpu.fault_word())?;
            for (n, wd) in BOLT_PAIRS {
                // The up: w rows an expert of K = 1,024, the nine slots on one
                // column; the down: 1,024 rows of K = w, a column a slot.
                for (leg, rpe, k, cols, spc) in [
                    ("up", wd, BOLT_LATENT, 1, BOLT_TOP),
                    ("down", BOLT_LATENT, wd, BOLT_TOP, 1),
                ] {
                    let op = format!("iq2xxs_moe_{leg}_{n}x{wd}");
                    if !wanted(only, &op) {
                        continue;
                    }
                    ran = true;
                    let n_rows = n * rpe;
                    let words = runtime::words::stream_words(
                        (n_rows * k / 256 * IqFormat::Iq2Xxs.block_bytes()) as u64,
                        n_rows as u64,
                    )
                    .ok_or("gate_iq_sel: a stack of no rows")?
                        as usize;
                    let w = DeviceTensor::<u32>::upload(
                        s,
                        &fill_pattern(words),
                        n_rows,
                        words / n_rows,
                    )?;
                    let a = act(gpu, cols, k)?;
                    let ids: Vec<u32> = (0..BOLT_TOP).map(|i| (i * n / BOLT_TOP) as u32).collect();
                    let sel = DeviceBuffer::from_host(s, &ids)?;
                    let mut y = DeviceBuffer::<f32>::zeroed(s, BOLT_TOP * rpe)?;
                    let (q4, _s8, d8) = walk_a_planes(&a);
                    let bytes = (BOLT_TOP * rpe * k / 256 * IqFormat::Iq2Xxs.block_bytes()
                        + q4.len() * 4
                        + d8.len() * 4
                        + BOLT_TOP * rpe * 4) as u64;
                    arm(gpu, &op, BOLT_TOP * rpe, bytes, &mut |cs| {
                        iqsel.enqueue_gemv_sel_cols(
                            cs,
                            GgmlType::IQ2_XXS,
                            &SelDown {
                                w: &w,
                                act: &a,
                                sel: &sel,
                                n_slots: BOLT_TOP,
                                rows_per_expert: rpe,
                            },
                            spc,
                            sink,
                            &mut y,
                        )
                    })?;
                }
            }
            s.synchronize()?;
            if gpu.take_fault()?.is_some() {
                return Err("gate_iq_sel: a bench arm raised the fault word".into());
            }
            match only {
                Some(o) if !ran => Err(format!("gate_iq_sel: --bench-arm {o} names no arm").into()),
                _ => Ok(()),
            }
        }
    }
}
