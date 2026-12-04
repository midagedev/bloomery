//! The M-row mat-vec clauses: every M-row launch's activation row is the
//! 1-row kernel's bits on that row's input alone — the contract the verify's
//! "verify ids == plain ids" clause stands on — a row whose input is not
//! finite stays in its own rows, and the launches refuse an M they hold no
//! entry of and a window the M rows do not fit, by name. The readers that norm
//! their input take it scaled, as the step's readers do: M rows of the stream
//! times the reader's gain and M scale words, which the hand-on over M rows
//! writes; the pair and the head take it no other way, and the segmented
//! mat-vec takes it on the load too (the first layer's, which reads the
//! embed). The scaled clauses feed them the rows the 1-row hand-on writes row
//! by row and hold them to the 1-row norm-on-load launch's bits (the bits the
//! 1-row scaled launch stores), and the hand-on's own clause holds each row of
//! its output to the 1-row hand-on's. The delta out projection's entry holds
//! each row to the 1-row head-normed launch's bits on that row's own gated
//! numerator and partial sums.
//!
//! The bit contract itself has a clause of its own ([`bits`]): random weights
//! and activations at row and column counts a seed draws per cell, where the
//! plain and the norm-on-load M-row launches' rows are held to the 1-row
//! launches' bits.
//!
//! The M-row family holds A4 and A8 (the kinds an MLX 4-bit and 8-bit folder of
//! a Bf16 scale pair opens as) and GGUF's Q8_0, each at M = 2 to 8 rows, and
//! every clause runs each (quant, M) cell: a cell is its own kernel instance. A
//! clause launches
//! synthetic weights ([`synthetic::matrix`], its groups' biases made live) at
//! the dense Qwen3.8-27B decode shapes the probe `metal_matvec_time --only
//! mrow` times: the two P1 segment groups, the attention out and the FFN down,
//! and the head's whole vocabulary. The pair runs at the instance's own
//! experts (the width and slots its geometry names), the one shape the launch
//! checks against the instance. A NaN clause poisons the first, a middle and
//! the last activation row in turn.

use bloomery_device::conformance::{Clause, Verdict, why};
use bloomery_device::fault::FaultSite;
use bloomery_device::{Buffer, Device, DeviceError, Elems};
use bloomery_metal::buffer::MetalBuffer;
use bloomery_metal::kernels::{
    FEW_FRAGMENT, FEW_MAX, FEW_MIN, HEAD_SIMD_GROUPS, HeadMParams, HeadNormMParams, HeadParams,
    LoadNorm, M_MIN, MROWS, MatvecFewParams, MatvecMParams, NormNextMParams, NormNextParams,
    PARTIALS_PER_HEAD, PairMParams, Quant, SegMParams, Segment, few_path_ops,
};

use super::clauses_experts::{
    N_EXPERTS, PAIR_COLS, PairIn, PairWeights, launch_pair, synthetic_norm, synthetic_pair_for,
};
use super::clauses_rows::same_bits;
use super::clauses_synth::gain;
use super::common::{self, BadArg, LAYER};
use super::oracle::{self, Rng};
use super::synthetic;
use super::{
    ACT_PAD, Harness, HeadNormLaunch, Launch, ModeSpec, OUT_GUARD, SENTINEL_BITS, SegLaunch,
    VALUE_PAD, WEIGHT_TAIL, check_guards, padded, weight_pad,
};

/// The epsilon every M-row norm takes.
const EPS: f32 = 1e-6;

/// The 27B's residual width, dense FFN width and vocabulary.
const HIDDEN: usize = 5120;
const FF: usize = 17_408;
const VOCAB: usize = 248_320;

/// The delta layer's P1 segments and the attention layer's, the 27B step's
/// two segment groups.
const DELTA_SEGMENTS: [usize; 4] = [10_240, 6144, 48, 48];
const ATTN_SEGMENTS: [usize; 3] = [12_288, 1024, 1024];

/// The attention out projection's columns: 24 heads of 256.
const OUT_COLS: usize = 6144;

/// Output rows of the tail shape: an odd count, so no SIMD group's rows divide
/// it.
const TAIL_ROWS: usize = 1531;

/// The type the refusal cases launch: the family holds A4, A8 and Q8_0, and a
/// refusal is the same whichever it is.
const QUANT: Quant = Quant::A4;

/// The family's quants, in the order the gate walks them.
const QUANTS: [Quant; 3] = [Quant::A4, Quant::A8, Quant::Q8_0];

/// One cell of the family's grid: a weight type at a row count. Every
/// launch's clause runs on each, since each is its own kernel instance.
#[derive(Clone, Copy)]
struct Cell {
    quant: Quant,
    m: usize,
}

impl core::fmt::Display for Cell {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{} at M = {}", self.quant.name(), self.m)
    }
}

/// Every cell: A4, A8 and Q8_0, each at M = 2 to [`MROWS`].
fn cells() -> impl Iterator<Item = Cell> {
    QUANTS
        .into_iter()
        .flat_map(|quant| (M_MIN..=MROWS).map(move |m| Cell { quant, m }))
}

/// The activation rows a NaN clause poisons in turn: the first, the last and
/// one between (when there is one), since a row's isolation is the same
/// argument at every row and each takes a 1-row launch of the others.
fn nan_rows(m: usize) -> Vec<usize> {
    let mut rows = vec![0, m / 2, m - 1];
    rows.dedup();
    rows
}

/// A clause run over every cell: the first cell that fails names itself in
/// the failure, and the passing note is the last cell's with the cell count.
fn every_cell(h: &Harness<'_>, run: fn(&Harness<'_>, Cell) -> Clause) -> Clause {
    let mut count = 0usize;
    let mut note = String::new();
    for c in cells() {
        match run(h, c).map_err(|e| format!("{c}: {e}"))? {
            Verdict::Noted(n) => note = n,
            Verdict::Pass => {}
            skip @ Verdict::Skip(_) => return Ok(skip),
        }
        count += 1;
    }
    Ok(Verdict::Noted(format!(
        "{count} cells (A4, A8 and Q8_0 at M = {M_MIN} to {MROWS}): {note}"
    )))
}

/// One plain M-row launch of a clause: `M` rows of `rows` outputs over `cols`
/// columns, `x` holding the input rows and `y0` the output's own rows, which
/// the launch adds into.
struct MatvecCase<'a> {
    cell: Cell,
    rows: usize,
    cols: usize,
    weights: &'a [u8],
    x: &'a [f32],
    y0: &'a [f32],
}

impl MatvecCase<'_> {
    /// The launch's outputs read back, the window's guards checked.
    fn run(&self, h: &Harness<'_>) -> Result<Vec<f32>, String> {
        let c = self.cell;
        let (device, stream) = (h.device, h.stream);
        let (m, rows, cols) = (c.m, self.rows, self.cols);
        let sentinel = f32::from_bits(SENTINEL_BITS);
        let pad = weight_pad(c.quant);
        let weights_buf = device
            .upload(stream, &padded(0xFFu8, pad, self.weights, WEIGHT_TAIL))
            .map_err(why)?;
        let x_buf = device
            .upload(stream, &padded(sentinel, ACT_PAD, self.x, 1))
            .map_err(why)?;
        let mut y = device
            .upload(stream, &padded(sentinel, OUT_GUARD, self.y0, OUT_GUARD))
            .map_err(why)?;
        h.encode(|encoder| {
            h.kernels.matvec_m(
                encoder,
                MatvecMParams {
                    quant: c.quant,
                    m,
                    rows,
                    cols,
                    weights: weights_buf.window(Elems(pad), Elems(self.weights.len()))?,
                    x: x_buf.window(Elems(ACT_PAD), Elems(m * cols))?,
                    y: y.window_mut(Elems(OUT_GUARD), Elems(m * rows))?,
                },
            )
        })?;
        read_guards(h, &y, m * rows)
    }
}

/// What an M-row reader takes as its input: the raw rows with the norm's gain
/// (the norm on the load), or the rows a hand-on wrote and their scale words
/// (`xn`: `m` rows of the reader's columns, then `m` words).
#[derive(Clone, Copy)]
enum Feed<'a> {
    Gain { x: &'a [f32], gain: &'a [f32] },
    Scaled { xn: &'a [f32] },
}

impl Feed<'_> {
    /// The buffer's words: the input rows, and for the scaled feed the scale
    /// words after them.
    fn words(&self) -> &[f32] {
        match self {
            Self::Gain { x, .. } => x,
            Self::Scaled { xn } => xn,
        }
    }

    /// The gain's words, empty for the scaled feed.
    fn gain(&self) -> &[f32] {
        match self {
            Self::Gain { gain, .. } => gain,
            Self::Scaled { .. } => &[],
        }
    }

    /// The norm over `x_buf` (the input's buffer, at `x_at`) and `gain_buf`
    /// (at `gain_at`): `m` rows of `cols`.
    fn norm<'b>(
        &self,
        x_buf: &'b MetalBuffer<f32>,
        x_at: usize,
        gain_buf: &'b MetalBuffer<f32>,
        gain_at: usize,
        m: usize,
        cols: usize,
    ) -> Result<LoadNorm<'b>, DeviceError> {
        Ok(match self {
            Self::Gain { .. } => LoadNorm::Gain {
                gain: gain_buf.window(Elems(gain_at), Elems(cols))?,
                eps: EPS,
            },
            Self::Scaled { .. } => LoadNorm::Scaled {
                scale: x_buf.window(Elems(x_at + m * cols), Elems(m))?,
            },
        })
    }
}

/// The M-row segmented mat-vec over the segments' weights: the outputs read
/// back, the window's guards checked.
fn seg_m(
    h: &Harness<'_>,
    c: Cell,
    segments: &[(usize, &[u8])],
    cols: usize,
    feed: Feed<'_>,
) -> Result<Vec<f32>, String> {
    let m = c.m;
    let (device, stream) = (h.device, h.stream);
    let sentinel = f32::from_bits(SENTINEL_BITS);
    let block = c.quant.block_bytes();
    let mut weights: Vec<u8> = Vec::new();
    let mut segs: Vec<Segment> = Vec::new();
    let mut out_offset = 0usize;
    for (rows, bytes) in segments {
        segs.push(Segment {
            cols,
            rows: *rows,
            weight_blocks: weights.len() / block,
            out_offset,
        });
        weights.extend_from_slice(bytes);
        out_offset += rows;
    }
    let pad = weight_pad(c.quant);
    let weights_buf = device
        .upload(stream, &padded(0xFFu8, pad, &weights, WEIGHT_TAIL))
        .map_err(why)?;
    let x_buf = device
        .upload(stream, &padded(sentinel, ACT_PAD, feed.words(), 1))
        .map_err(why)?;
    let gain_buf = device
        .upload(stream, &padded(sentinel, ACT_PAD, feed.gain(), 1))
        .map_err(why)?;
    let y_words = padded(
        sentinel,
        OUT_GUARD,
        &common::sentinel_rows(m * out_offset),
        OUT_GUARD,
    );
    let mut y = device.upload(stream, &y_words).map_err(why)?;
    h.encode(|encoder| {
        h.kernels.matvec_seg_m(
            encoder,
            SegMParams {
                quant: c.quant,
                m,
                segments: &segs,
                weights: weights_buf.window(Elems(pad), Elems(weights.len()))?,
                x: x_buf.window(Elems(ACT_PAD), Elems(m * cols))?,
                y: y.window_mut(Elems(OUT_GUARD), Elems(m * out_offset))?,
                norm: feed.norm(&x_buf, ACT_PAD, &gain_buf, ACT_PAD, m, cols)?,
                fault: device.fault_word(),
                layer: LAYER,
            },
        )
    })?;
    read_guards(h, &y, m * out_offset)
}

/// The M-row pair over the stacks and picks `launch` names, its buffers the
/// 1-row pair's own, reading the hand-on's rows `xn` (`M` rows, then `M` scale
/// words): the outputs read back, the window's guards checked.
fn pair_m(h: &Harness<'_>, c: Cell, launch: &PairIn<'_>, xn: &[f32]) -> Result<Vec<f32>, String> {
    let m = c.m;
    let e = h.geom().experts;
    let (device, stream) = (h.device, h.stream);
    let sentinel = f32::from_bits(SENTINEL_BITS);
    let pad = weight_pad(launch.quant);
    let gate = device
        .upload(stream, &padded(0xFFu8, pad, launch.gate, WEIGHT_TAIL))
        .map_err(why)?;
    let up = device
        .upload(stream, &padded(0xFFu8, pad, launch.up, WEIGHT_TAIL))
        .map_err(why)?;
    let shared_gate = device
        .upload(
            stream,
            &padded(0xFFu8, pad, launch.shared_gate, WEIGHT_TAIL),
        )
        .map_err(why)?;
    let shared_up = device
        .upload(stream, &padded(0xFFu8, pad, launch.shared_up, WEIGHT_TAIL))
        .map_err(why)?;
    let x_buf = device
        .upload(stream, &padded(sentinel, ACT_PAD, xn, 1))
        .map_err(why)?;
    let ids = device
        .upload(stream, &padded(-1, VALUE_PAD, launch.ids, 1))
        .map_err(why)?;
    let cols = launch.norm.gain.len();
    let y_len = m * e.slots * e.k;
    let mut y = device
        .upload(
            stream,
            &padded(
                sentinel,
                OUT_GUARD,
                &common::sentinel_rows(y_len),
                OUT_GUARD,
            ),
        )
        .map_err(why)?;
    let n_experts = launch.n_experts;
    let quant = launch.quant;
    h.encode(|encoder| {
        h.kernels.pair_m(
            encoder,
            PairMParams {
                quant,
                shared_quant: quant,
                m,
                slots: e.slots,
                k: e.k,
                cols,
                n_experts,
                ids: ids.window(Elems(VALUE_PAD), Elems(launch.ids.len()))?,
                gate: gate.window(Elems(pad), Elems(launch.gate.len()))?,
                up: up.window(Elems(pad), Elems(launch.up.len()))?,
                shared_gate: e
                    .has_shared
                    .then(|| shared_gate.window(Elems(pad), Elems(launch.shared_gate.len())))
                    .transpose()?,
                shared_up: e
                    .has_shared
                    .then(|| shared_up.window(Elems(pad), Elems(launch.shared_up.len())))
                    .transpose()?,
                x: x_buf.window(Elems(ACT_PAD), Elems(m * cols))?,
                scale: x_buf.window(Elems(ACT_PAD + m * cols), Elems(m))?,
                y: y.window_mut(Elems(OUT_GUARD), Elems(y_len))?,
                out_stride: e.k,
                fault: device.fault_word(),
                layer: LAYER,
            },
        )
    })?;
    read_guards(h, &y, y_len)
}

/// The head's own uploaded buffers, shared by its M-row launch and the 1-row
/// references: the weights are the vocabulary's whole width.
struct HeadBufs {
    cell: Cell,
    weights: MetalBuffer<u8>,
    x: MetalBuffer<f32>,
    gain: MetalBuffer<f32>,
    /// `m` rows of logits, one row a pick.
    logits: MetalBuffer<f32>,
    picks: MetalBuffer<u32>,
}

impl HeadBufs {
    /// One M-row head launch, the logits and the picks read back. `handed`:
    /// the hand-on's rows and their scale words, which the launch reads.
    fn run_m(
        &mut self,
        h: &Harness<'_>,
        handed: &MetalBuffer<f32>,
    ) -> Result<(Vec<f32>, Vec<u32>), String> {
        let c = self.cell;
        let m = c.m;
        h.encode(|encoder| {
            h.kernels.head_m(
                encoder,
                HeadMParams {
                    quant: c.quant,
                    m,
                    rows: VOCAB,
                    k: HIDDEN,
                    simdgroups: HEAD_SIMD_GROUPS,
                    weights: self
                        .weights
                        .window(Elems(0), Elems(self.weights.len().get()))?,
                    x: handed.window(Elems(0), Elems(m * HIDDEN))?,
                    scale: handed.window(Elems(m * HIDDEN), Elems(m))?,
                    logits: self.logits.window_mut(Elems(0), Elems(m * VOCAB))?,
                    step_ids: self.picks.window_mut(Elems(0), Elems(m))?,
                    fault: h.device.fault_word(),
                    layer: LAYER,
                },
            )
        })?;
        self.read(h, m)
    }

    /// The 1-row head over activation row `at`, into that row's own logits
    /// and pick of the shared buffers.
    fn run_one(&mut self, h: &Harness<'_>, at: usize) -> Result<(Vec<f32>, u32), String> {
        let c = self.cell;
        h.encode(|encoder| {
            h.kernels.head(
                encoder,
                HeadParams {
                    quant: c.quant,
                    rows: VOCAB,
                    k: HIDDEN,
                    simdgroups: HEAD_SIMD_GROUPS,
                    weights: self
                        .weights
                        .window(Elems(0), Elems(self.weights.len().get()))?,
                    x: self.x.window(Elems(at * HIDDEN), Elems(HIDDEN))?,
                    norm: LoadNorm::Gain {
                        gain: self.gain.window(Elems(0), Elems(HIDDEN))?,
                        eps: EPS,
                    },
                    logits: self.logits.window_mut(Elems(at * VOCAB), Elems(VOCAB))?,
                    step_id: self.picks.window_mut(Elems(at), Elems(1))?,
                    fault: h.device.fault_word(),
                    layer: LAYER,
                },
            )
        })?;
        let (logits, picks) = self.read(h, at + 1)?;
        Ok((logits[at * VOCAB..(at + 1) * VOCAB].to_vec(), picks[at]))
    }

    /// The first `rows` logits rows and picks read back.
    fn read(&self, h: &Harness<'_>, rows: usize) -> Result<(Vec<f32>, Vec<u32>), String> {
        let mut logits = vec![0f32; rows * VOCAB];
        let mut picks = vec![0u32; rows];
        h.device
            .read(
                h.stream,
                self.logits
                    .window(Elems(0), Elems(rows * VOCAB))
                    .map_err(why)?,
                &mut logits,
            )
            .map_err(why)?;
        h.device
            .read(
                h.stream,
                self.picks.window(Elems(0), Elems(rows)).map_err(why)?,
                &mut picks,
            )
            .map_err(why)?;
        Ok((logits, picks))
    }
}

/// The outputs read back with their guards checked.
fn read_guards(h: &Harness<'_>, y: &MetalBuffer<f32>, words: usize) -> Result<Vec<f32>, String> {
    let mut back = vec![0f32; words + 2 * OUT_GUARD];
    h.device
        .read(h.stream, y.whole().map_err(why)?, &mut back)
        .map_err(why)?;
    check_guards(&back, words)?;
    Ok(back[OUT_GUARD..OUT_GUARD + words].to_vec())
}

/// `rows` activation rows of `cols`, each its own seed and scale.
fn x_rows(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * cols);
    for m in 0..rows {
        out.extend(oracle::activations(
            cols,
            seed + m as u64,
            1.0 + 0.25 * m as f32,
        ));
    }
    out
}

/// Activation row `at`'s outputs against the 1-row kernel's on that row's
/// input alone: every word the same bits.
fn row_diff(got: &[f32], want: &[f32], at: usize) -> Result<(), String> {
    same_bits(&format!("row {at} against the 1-row kernel"), got, want)
}

/// Affine weights whose biases are live. `synthetic::matrix` leaves every
/// group's bias zero, which would hide a defect in how the bias term takes its
/// input row's sum; each group here gets a small BF16 bias of a sign and size
/// drawn by its index. A group's bias is its block's last two bytes, after the
/// codes and the 2-byte scale, at A4 and at A8. A GGUF block's last bytes are
/// codes (Q8_0's two-byte scale sits in front): its weights come back as they
/// are.
fn biased(quant: Quant, mut weights: Vec<u8>) -> Vec<u8> {
    if quant == Quant::Q8_0 {
        return weights;
    }
    let block_bytes = quant.block_bytes();
    for (i, block) in weights.chunks_exact_mut(block_bytes).enumerate() {
        let steps = ((i * 7 + 3) % 17) as f32 - 8.0;
        block[block_bytes - 2..]
            .copy_from_slice(&gguf::quant::fp32_to_bf16_bits(steps * 2.5e-4).to_le_bytes());
    }
    weights
}

/// A matrix of `synthetic::matrix`'s random groups with live biases.
fn matrix(quant: Quant, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    biased(quant, synthetic::matrix(quant, rows, cols, seed))
}

/// The plain M-row residual mat-vec at the 27B's attention out and FFN down
/// shapes and at row counts a SIMD group's rows do not divide, every row the
/// 1-row kernel's bits on that row's input and residual.
fn matvec_at(h: &Harness<'_>, c: Cell) -> Clause {
    for (name, rows, cols) in [
        ("attn_out", HIDDEN, OUT_COLS),
        ("down", HIDDEN, FF),
        // A row count a SIMD group's rows do not divide: the last group's
        // dead rows are never stored.
        ("tail_resid", TAIL_ROWS, OUT_COLS),
    ] {
        let weights = matrix(c.quant, rows, cols, 0x4D31 + c.m as u64);
        let x = x_rows(c.m, cols, 0x4D40 + c.m as u64);
        let y0 = x_rows(c.m, rows, 0x4D50 + c.m as u64);
        h.clear_fault()?;
        let got = MatvecCase {
            cell: c,
            rows,
            cols,
            weights: &weights,
            x: &x,
            y0: &y0,
        }
        .run(h)
        .map_err(|e| format!("{name} {rows}x{cols}: {e}"))?;
        common::expect_clean(h, "the M-row mat-vec")?;
        for row in 0..c.m {
            let alone = h
                .matvec(&Launch {
                    quant: c.quant,
                    rows,
                    cols,
                    weights: &weights,
                    x: &x[row * cols..(row + 1) * cols],
                    y0: &y0[row * rows..(row + 1) * rows],
                    mode: ModeSpec::Residual,
                })
                .map_err(|e| format!("{name}: {e}"))?;
            let at = row * rows;
            row_diff(&got[at..at + rows], &alone, row)
                .map_err(|e| format!("{name} {rows}x{cols}: {e}"))?;
        }
    }
    // One row's NaN input, each row in turn: that row's every output is NaN,
    // the other row's the 1-row kernel's bits on its own input and residual.
    let (rows, cols) = (HIDDEN, OUT_COLS);
    let weights = matrix(c.quant, rows, cols, 0x4D61);
    let y0 = x_rows(c.m, rows, 0x4D63);
    for nan_row in nan_rows(c.m) {
        let mut bad = x_rows(c.m, cols, 0x4D62);
        bad[nan_row * cols + 17] = f32::NAN;
        let got = MatvecCase {
            cell: c,
            rows,
            cols,
            weights: &weights,
            x: &bad,
            y0: &y0,
        }
        .run(h)
        .map_err(|e| format!("a NaN input row {nan_row}: {e}"))?;
        for row in 0..c.m {
            let mine = &got[row * rows..(row + 1) * rows];
            if row == nan_row {
                if let Some(r) = mine.iter().position(|v| !v.is_nan()) {
                    return Err(format!("the NaN row kept output {r} finite: {:?}", mine[r]));
                }
                continue;
            }
            let alone = h
                .matvec(&Launch {
                    quant: c.quant,
                    rows,
                    cols,
                    weights: &weights,
                    x: &bad[row * cols..(row + 1) * cols],
                    y0: &y0[row * rows..(row + 1) * rows],
                    mode: ModeSpec::Residual,
                })
                .map_err(|e| format!("a NaN input row {nan_row}: {e}"))?;
            row_diff(mine, &alone, row).map_err(|e| format!("a NaN input row {nan_row}: {e}"))?;
        }
    }
    Ok(Verdict::Noted(
        "residual at the out, down and row-tail shapes: every row is the 1-row kernel's \
         bits; a NaN input row is NaN in its own row only"
            .to_string(),
    ))
}

/// One M-row head-normed residual mat-vec launch of a clause: `M` rows of
/// `rows` outputs over the delta geometry's `cols` columns, `g` holding the
/// numerators, `partials` the partial sums and `y0` the output's own rows,
/// which the launch adds into.
struct HeadNormCase<'a> {
    cell: Cell,
    rows: usize,
    cols: usize,
    weights: &'a [u8],
    g: &'a [f32],
    partials: &'a [f32],
    y0: &'a [f32],
}

impl HeadNormCase<'_> {
    /// The launch's outputs read back, the window's guards checked.
    fn run(&self, h: &Harness<'_>) -> Result<Vec<f32>, String> {
        let c = self.cell;
        let (device, stream) = (h.device, h.stream);
        let (m, rows, cols) = (c.m, self.rows, self.cols);
        let partials_len = h.geom().delta.partials_stride;
        let sentinel = f32::from_bits(SENTINEL_BITS);
        let pad = weight_pad(c.quant);
        let weights_buf = device
            .upload(stream, &padded(0xFFu8, pad, self.weights, WEIGHT_TAIL))
            .map_err(why)?;
        let g_buf = device
            .upload(stream, &padded(sentinel, ACT_PAD, self.g, 1))
            .map_err(why)?;
        let partials_buf = device
            .upload(stream, &padded(sentinel, VALUE_PAD, self.partials, 1))
            .map_err(why)?;
        let mut y = device
            .upload(stream, &padded(sentinel, OUT_GUARD, self.y0, OUT_GUARD))
            .map_err(why)?;
        h.encode(|encoder| {
            h.kernels.headnorm_m(
                encoder,
                HeadNormMParams {
                    quant: c.quant,
                    m,
                    rows,
                    cols,
                    weights: weights_buf.window(Elems(pad), Elems(self.weights.len()))?,
                    g: g_buf.window(Elems(ACT_PAD), Elems(m * cols))?,
                    partials: partials_buf.window(Elems(VALUE_PAD), Elems(m * partials_len))?,
                    y: y.window_mut(Elems(OUT_GUARD), Elems(m * rows))?,
                    out_stride: rows,
                    eps: EPS,
                    fault: device.fault_word(),
                    layer: LAYER,
                },
            )
        })?;
        read_guards(h, &y, m * rows)
    }
}

/// The M-row head-normed residual mat-vec at the delta out projection's shape
/// — the 27B's residual width over the instance's delta heads, the weights'
/// biases live so the bias fold is held too: every row is the 1-row
/// head-normed launch's bits on that row's own numerator, partials and
/// residual; a row whose one head's partials are not finite raises the gate
/// site and is NaN in its own row only, the other row its exact bits.
fn headnorm_at(h: &Harness<'_>, c: Cell) -> Clause {
    let delta = &h.geom().delta;
    let cols = delta.head_cols * delta.value_heads;
    let partials_len = delta.partials_stride;
    let weights = matrix(c.quant, HIDDEN, cols, 0x5310);
    // The rows carry different numerators and different partials, so a row
    // reading the other's is a defect the bits catch.
    let g = x_rows(c.m, cols, 0x5320 + c.m as u64);
    // Partials are sums of squares: positive, as the 1-row clauses draw them,
    // and each row scaled apart so its head scales are its own.
    let partials: Vec<f32> = (0..c.m)
        .flat_map(|m| {
            super::clauses_norm::head_partials(delta)
                .into_iter()
                .map(move |v| v * (1.0 + 0.5 * m as f32))
        })
        .collect();
    // The residual is drawn non-zero, so the launch that overwrites instead
    // of adding leaves its own bits.
    let y0 = x_rows(c.m, HIDDEN, 0x5340 + c.m as u64);
    let alone = |g: &[f32], partials: &[f32], row: usize| -> Result<Vec<f32>, String> {
        h.headnorm(&HeadNormLaunch {
            quant: c.quant,
            rows: HIDDEN,
            cols,
            weights: &weights,
            g: &g[row * cols..(row + 1) * cols],
            partials: &partials[row * partials_len..(row + 1) * partials_len],
            y0: &y0[row * HIDDEN..(row + 1) * HIDDEN],
            eps: EPS,
            layer: LAYER,
        })
    };
    let run_case = |g: &[f32], partials: &[f32]| -> Result<Vec<f32>, String> {
        HeadNormCase {
            cell: c,
            rows: HIDDEN,
            cols,
            weights: &weights,
            g,
            partials,
            y0: &y0,
        }
        .run(h)
    };
    h.clear_fault()?;
    let got =
        run_case(&g, &partials).map_err(|e| format!("the delta out shape {HIDDEN}x{cols}: {e}"))?;
    common::expect_clean(h, "the M-row head-normed mat-vec")?;
    for row in 0..c.m {
        let want = alone(&g, &partials, row)
            .map_err(|e| format!("the delta out shape {HIDDEN}x{cols}: row {row}: {e}"))?;
        row_diff(&got[row * HIDDEN..(row + 1) * HIDDEN], &want, row)
            .map_err(|e| format!("the delta out shape {HIDDEN}x{cols}: {e}"))?;
    }
    // One row's head whose partials are not finite, each row in turn: the
    // gate site raised, that row NaN where the 1-row kernel's are, the other
    // row the clean 1-row bits.
    for nan_row in nan_rows(c.m) {
        let mut bad = partials.clone();
        bad[nan_row * partials_len + 3 * PARTIALS_PER_HEAD + 1] = f32::NAN;
        h.clear_fault()?;
        let got = run_case(&g, &bad).map_err(|e| format!("a NaN partials row {nan_row}: {e}"))?;
        common::expect_fault(h, "a NaN partials row", FaultSite::LinearGate)?;
        for row in 0..c.m {
            let mine = &got[row * HIDDEN..(row + 1) * HIDDEN];
            if row == nan_row {
                h.clear_fault()?;
                let want = alone(&g, &bad, row)
                    .map_err(|e| format!("a NaN partials row {nan_row}: {e}"))?;
                common::expect_fault(
                    h,
                    "the 1-row launch of a NaN partials row",
                    FaultSite::LinearGate,
                )?;
                for (r, (a, b)) in mine.iter().zip(&want).enumerate() {
                    if a.is_nan() != b.is_nan() {
                        return Err(format!(
                            "the NaN row {nan_row} kept output {r} {:?}, the 1-row kernel's {b:?}",
                            mine[r]
                        ));
                    }
                    if !a.is_nan() && a.to_bits() != b.to_bits() {
                        return Err(format!(
                            "the NaN row {nan_row}'s finite output {r} is {a:?}, the 1-row \
                             kernel's {b:?}"
                        ));
                    }
                }
                continue;
            }
            let want =
                alone(&g, &bad, row).map_err(|e| format!("a NaN partials row {nan_row}: {e}"))?;
            row_diff(mine, &want, row).map_err(|e| format!("a NaN partials row {nan_row}: {e}"))?;
        }
        h.clear_fault()?;
    }
    Ok(Verdict::Noted(format!(
        "{HIDDEN}x{cols} over {} heads: every row is the 1-row head-normed launch's \
         bits on its own numerator, partials and residual; a NaN partials row raised linear_gate \
         and stayed NaN in its own row",
        delta.value_heads
    )))
}

/// The segmented M-row mat-vec at the 27B's two P1 segment groups, every row
/// the 1-row segmented launch's bits; one row's NaN input raises the norm
/// site and is NaN in its own row only.
fn seg_at(h: &Harness<'_>, c: Cell) -> Clause {
    let groups: [(&str, &[usize]); 2] =
        [("delta_p1", &DELTA_SEGMENTS), ("attn_p1", &ATTN_SEGMENTS)];
    for (gi, (name, rows_of)) in groups.iter().enumerate() {
        let owned: Vec<Vec<u8>> = rows_of
            .iter()
            .enumerate()
            .map(|(j, n)| matrix(c.quant, *n, HIDDEN, 0x4E10 + (8 * gi + j) as u64))
            .collect();
        let segments: Vec<(usize, &[u8])> = rows_of
            .iter()
            .zip(&owned)
            .map(|(n, w)| (*n, w.as_slice()))
            .collect();
        let g = gain(HIDDEN, 0x4E30 + gi as u64);
        let rows: usize = rows_of.iter().sum();
        let alone = |x: &[f32], row: usize| -> Result<Vec<f32>, String> {
            h.seg(&SegLaunch {
                quant: c.quant,
                cols: HIDDEN,
                segments: segments.clone(),
                x: &x[row * HIDDEN..(row + 1) * HIDDEN],
                y0: &common::sentinel_rows(rows),
                gain: &g,
                eps: EPS,
                layer: LAYER,
            })
        };
        let x = x_rows(c.m, HIDDEN, 0x4E20 + c.m as u64);
        h.clear_fault()?;
        let got = seg_m(h, c, &segments, HIDDEN, Feed::Gain { x: &x, gain: &g })
            .map_err(|e| format!("{name}: {e}"))?;
        common::expect_clean(h, "the M-row segmented mat-vec")?;
        for row in 0..c.m {
            let want = alone(&x, row).map_err(|e| format!("{name}: {e}"))?;
            let at = row * rows;
            row_diff(&got[at..at + rows], &want, row).map_err(|e| format!("{name}: {e}"))?;
        }
        // One row's NaN input, each row in turn: the norm site raised, that
        // row NaN, the other row the clean 1-row bits.
        for nan_row in nan_rows(c.m) {
            let mut bad = x_rows(c.m, HIDDEN, 0x4E2F);
            bad[nan_row * HIDDEN + 17] = f32::NAN;
            h.clear_fault()?;
            let got = seg_m(h, c, &segments, HIDDEN, Feed::Gain { x: &bad, gain: &g })?;
            common::expect_fault(h, "a NaN input row", FaultSite::NormQuant)?;
            for row in 0..c.m {
                let mine = &got[row * rows..(row + 1) * rows];
                if row == nan_row {
                    if let Some(r) = mine.iter().position(|v| !v.is_nan()) {
                        return Err(format!(
                            "{name}'s NaN row {nan_row} kept output {r} finite: {:?}",
                            mine[r]
                        ));
                    }
                } else {
                    let want = alone(&bad, row).map_err(|e| format!("{name}'s NaN case: {e}"))?;
                    row_diff(mine, &want, row).map_err(|e| format!("{name}'s NaN case: {e}"))?;
                }
            }
            h.clear_fault()?;
        }
    }
    Ok(Verdict::Noted(
        "both P1 groups: every row is the 1-row launch's bits; a NaN input row raised \
         norm_quant and stayed in its own row"
            .to_string(),
    ))
}

/// The 1-row pair over activation row `row` of `x`, the shared stacks and
/// picks of `launch`.
fn pair_row(
    h: &Harness<'_>,
    launch: &PairIn<'_>,
    x: &[f32],
    cols: usize,
    row: usize,
) -> Result<Vec<f32>, String> {
    launch_pair(
        h,
        PairIn {
            x: &x[row * cols..(row + 1) * cols],
            ..*launch
        },
    )
}

/// The hand-on of one stream row by the 1-row launch, the step's own: the
/// row times `gain` and the scale word after it, one more word than the row.
fn next_one(h: &Harness<'_>, c: Cell, row: &[f32], gain: &[f32]) -> Result<Vec<f32>, String> {
    let (device, stream) = (h.device, h.stream);
    let cols = row.len();
    let sentinel = f32::from_bits(SENTINEL_BITS);
    let x = device.upload(stream, row).map_err(why)?;
    let g = device.upload(stream, gain).map_err(why)?;
    let mut out = device
        .upload(stream, &vec![sentinel; cols + 2])
        .map_err(why)?;
    h.encode(|encoder| {
        h.kernels.norm_next(
            encoder,
            NormNextParams {
                quant: c.quant,
                x: x.window(Elems(0), Elems(cols))?,
                gain: g.window(Elems(0), Elems(cols))?,
                eps: EPS,
                layer: LAYER,
                out: out.window_mut(Elems(0), Elems(cols + 1))?,
                fault: h.device.fault_word(),
            },
        )
    })?;
    let mut back = vec![0f32; cols + 2];
    device
        .read(stream, out.whole().map_err(why)?, &mut back)
        .map_err(why)?;
    if back[cols + 1].to_bits() != SENTINEL_BITS {
        return Err("the 1-row hand-on wrote past its scale word".to_string());
    }
    back.truncate(cols + 1);
    Ok(back)
}

/// What the step hands a reader of `M` rows, row by row with the 1-row
/// hand-on: the rows times `gain` (`cols` values each), then each row's scale
/// word. The faults the rows raise are left in the fault word.
fn hand_on_rows(
    h: &Harness<'_>,
    c: Cell,
    x: &[f32],
    cols: usize,
    gain: &[f32],
) -> Result<Vec<f32>, String> {
    let mut rows = Vec::with_capacity(c.m * cols + c.m);
    let mut scales = Vec::with_capacity(c.m);
    for r in 0..c.m {
        let one = next_one(h, c, &x[r * cols..(r + 1) * cols], gain)?;
        rows.extend_from_slice(&one[..cols]);
        scales.push(one[cols]);
    }
    rows.extend(scales);
    Ok(rows)
}

/// The hand-on over `M` rows of `x`: the rows times `gain` and the `M` scale
/// words, the guards around the output window checked: the front guard is a
/// vector wide, so the window starts on 16 bytes as the launch needs.
fn next_m(
    h: &Harness<'_>,
    c: Cell,
    x: &[f32],
    cols: usize,
    gain: &[f32],
) -> Result<Vec<f32>, String> {
    let m = c.m;
    let (device, stream) = (h.device, h.stream);
    let sentinel = f32::from_bits(SENTINEL_BITS);
    let words = m * cols + m;
    let x_buf = device
        .upload(stream, &padded(sentinel, ACT_PAD, x, ACT_PAD))
        .map_err(why)?;
    let gain_buf = device
        .upload(stream, &padded(sentinel, ACT_PAD, gain, ACT_PAD))
        .map_err(why)?;
    let mut out = device
        .upload(
            stream,
            &padded(sentinel, ACT_PAD, &common::sentinel_rows(words), ACT_PAD),
        )
        .map_err(why)?;
    h.encode(|encoder| {
        h.kernels.norm_next_m(
            encoder,
            NormNextMParams {
                quant: c.quant,
                m,
                x: x_buf.window(Elems(ACT_PAD), Elems(m * cols))?,
                gain: gain_buf.window(Elems(ACT_PAD), Elems(cols))?,
                eps: EPS,
                layer: LAYER,
                out: out.window_mut(Elems(ACT_PAD), Elems(words))?,
                fault: h.device.fault_word(),
            },
        )
    })?;
    let mut back = vec![0f32; words + 2 * ACT_PAD];
    device
        .read(stream, out.whole().map_err(why)?, &mut back)
        .map_err(why)?;
    let guards = back[..ACT_PAD].iter().chain(&back[ACT_PAD + words..]);
    if guards.into_iter().any(|v| v.to_bits() != SENTINEL_BITS) {
        return Err("the hand-on wrote outside its output window".to_string());
    }
    Ok(back[ACT_PAD..ACT_PAD + words].to_vec())
}

/// The hand-on over M rows of the 27B's stream: each row's values and scale
/// word the 1-row hand-on's bits on that row alone; a row whose stream is not
/// finite raises the norm site and hands on NaN, the other row the 1-row bits.
fn hand_on_at(h: &Harness<'_>, c: Cell) -> Clause {
    let g = gain(HIDDEN, 0x5010);
    let x = x_rows(c.m, HIDDEN, 0x5020 + c.m as u64);
    h.clear_fault()?;
    let want = hand_on_rows(h, c, &x, HIDDEN, &g)?;
    common::expect_clean(h, "the 1-row hand-on")?;
    let got = next_m(h, c, &x, HIDDEN, &g)?;
    common::expect_clean(h, "the M-row hand-on")?;
    for row in 0..c.m {
        same_bits(
            &format!("row {row}'s values against the 1-row hand-on"),
            &got[row * HIDDEN..(row + 1) * HIDDEN],
            &want[row * HIDDEN..(row + 1) * HIDDEN],
        )?;
    }
    same_bits(
        "the scale words against the 1-row hand-on's",
        &got[c.m * HIDDEN..],
        &want[c.m * HIDDEN..],
    )?;
    // One row's NaN stream, each row in turn: its scale NaN and the norm site
    // raised, the other row's words the clean 1-row words.
    for nan_row in nan_rows(c.m) {
        let mut bad = x_rows(c.m, HIDDEN, 0x502F);
        bad[nan_row * HIDDEN + 17] = f32::NAN;
        h.clear_fault()?;
        let want = hand_on_rows(h, c, &bad, HIDDEN, &g)?;
        h.clear_fault()?;
        let got = next_m(h, c, &bad, HIDDEN, &g)?;
        common::expect_fault(h, "a NaN stream row", FaultSite::NormQuant)?;
        if !got[c.m * HIDDEN + nan_row].is_nan() {
            return Err(format!(
                "the NaN row {nan_row}'s scale is {:?}, not NaN",
                got[c.m * HIDDEN + nan_row]
            ));
        }
        for row in (0..c.m).filter(|row| *row != nan_row) {
            same_bits(
                &format!("a NaN stream row {nan_row}: row {row}"),
                &got[row * HIDDEN..(row + 1) * HIDDEN],
                &want[row * HIDDEN..(row + 1) * HIDDEN],
            )?;
            if got[c.m * HIDDEN + row].to_bits() != want[c.m * HIDDEN + row].to_bits() {
                return Err(format!(
                    "a NaN stream row {nan_row} changed row {row}'s scale: {:?} against {:?}",
                    got[c.m * HIDDEN + row],
                    want[c.m * HIDDEN + row]
                ));
            }
        }
    }
    h.clear_fault()?;
    Ok(Verdict::Noted(format!(
        "{HIDDEN} values a row: every row and its scale word are the 1-row hand-on's \
         bits; a NaN stream row raised norm_quant and handed on a NaN scale, the other row's \
         words unchanged"
    )))
}

/// The scaled M-row segmented mat-vec at the 27B's two P1 segment groups:
/// the rows the 1-row hand-on wrote, read scaled, are the 1-row norm-on-load
/// launch's bits (the engine step's) on each row's stream; a NaN stream row
/// is NaN in its own row, with the norm site raised, and the other row keeps
/// the 1-row bits.
fn seg_scaled_at(h: &Harness<'_>, c: Cell) -> Clause {
    let groups: [(&str, &[usize]); 2] =
        [("delta_p1", &DELTA_SEGMENTS), ("attn_p1", &ATTN_SEGMENTS)];
    for (gi, (name, rows_of)) in groups.iter().enumerate() {
        let owned: Vec<Vec<u8>> = rows_of
            .iter()
            .enumerate()
            .map(|(j, n)| matrix(c.quant, *n, HIDDEN, 0x5110 + (8 * gi + j) as u64))
            .collect();
        let segments: Vec<(usize, &[u8])> = rows_of
            .iter()
            .zip(&owned)
            .map(|(n, w)| (*n, w.as_slice()))
            .collect();
        let g = gain(HIDDEN, 0x5130 + gi as u64);
        let rows: usize = rows_of.iter().sum();
        let alone = |x: &[f32], row: usize| -> Result<Vec<f32>, String> {
            h.seg(&SegLaunch {
                quant: c.quant,
                cols: HIDDEN,
                segments: segments.clone(),
                x: &x[row * HIDDEN..(row + 1) * HIDDEN],
                y0: &common::sentinel_rows(rows),
                gain: &g,
                eps: EPS,
                layer: LAYER,
            })
        };
        let x = x_rows(c.m, HIDDEN, 0x5120 + c.m as u64);
        let xn = hand_on_rows(h, c, &x, HIDDEN, &g)?;
        h.clear_fault()?;
        let got = seg_m(h, c, &segments, HIDDEN, Feed::Scaled { xn: &xn })
            .map_err(|e| format!("{name}: {e}"))?;
        common::expect_clean(h, "the scaled M-row segmented mat-vec")?;
        for row in 0..c.m {
            let want = alone(&x, row).map_err(|e| format!("{name}: {e}"))?;
            let at = row * rows;
            row_diff(&got[at..at + rows], &want, row).map_err(|e| format!("{name}: {e}"))?;
        }
        for nan_row in nan_rows(c.m) {
            let mut bad = x_rows(c.m, HIDDEN, 0x512F);
            bad[nan_row * HIDDEN + 17] = f32::NAN;
            let xn = hand_on_rows(h, c, &bad, HIDDEN, &g)?;
            h.clear_fault()?;
            let got = seg_m(h, c, &segments, HIDDEN, Feed::Scaled { xn: &xn })?;
            common::expect_fault(h, "a NaN stream row", FaultSite::NormQuant)?;
            for row in 0..c.m {
                let mine = &got[row * rows..(row + 1) * rows];
                if row == nan_row {
                    if let Some(r) = mine.iter().position(|v| !v.is_nan()) {
                        return Err(format!(
                            "{name}'s NaN row {nan_row} kept output {r} finite: {:?}",
                            mine[r]
                        ));
                    }
                } else {
                    let want = alone(&bad, row).map_err(|e| format!("{name}'s NaN case: {e}"))?;
                    row_diff(mine, &want, row).map_err(|e| format!("{name}'s NaN case: {e}"))?;
                }
            }
            h.clear_fault()?;
        }
    }
    Ok(Verdict::Noted(
        "both P1 groups: every row read scaled is the 1-row norm-on-load launch's \
         bits; a NaN stream row raised norm_quant and stayed in its own row"
            .to_string(),
    ))
}

/// The scaled M-row gate-up pair at the instance's own experts: every row the
/// 1-row pair's bits over the same stacks and picks; a NaN stream row is NaN
/// in its own row's slots only; an id past the stack is NaN in its slot of
/// every row and raises the expert-id site.
fn pair_scaled_at(h: &Harness<'_>, c: Cell) -> Clause {
    let e = h.geom().experts;
    let cols = PAIR_COLS;
    let weights = synthetic_pair_for(&e, c.quant, 0x5210);
    let weights = PairWeights {
        gate: biased(c.quant, weights.gate),
        up: biased(c.quant, weights.up),
        shared_gate: biased(c.quant, weights.shared_gate),
        shared_up: biased(c.quant, weights.shared_up),
    };
    let norm = synthetic_norm(EPS);
    let ids: Vec<i32> = (0..e.routed_ids).map(|i| (i % 4) as i32).collect();
    let launch = PairIn {
        quant: c.quant,
        shared_quant: c.quant,
        n_experts: N_EXPERTS,
        ids: &ids,
        gate: &weights.gate,
        up: &weights.up,
        shared_gate: &weights.shared_gate,
        shared_up: &weights.shared_up,
        x: &x_rows(1, cols, 0x5220),
        norm: &norm,
        y0: &common::sentinel_rows(e.slots * e.k),
    };
    let out_words = e.slots * e.k;
    let x = x_rows(c.m, cols, 0x5220 + c.m as u64);
    let xn = hand_on_rows(h, c, &x, cols, &norm.gain)?;
    h.clear_fault()?;
    let got = pair_m(h, c, &launch, &xn)?;
    common::expect_clean(h, "the scaled M-row pair")?;
    for row in 0..c.m {
        let want = pair_row(h, &launch, &x, cols, row)?;
        let at = row * out_words;
        row_diff(&got[at..at + out_words], &want, row)?;
    }
    let mut bad = x_rows(c.m, cols, 0x522F);
    let nan_row = c.m - 1;
    bad[nan_row * cols + 17] = f32::NAN;
    let xn = hand_on_rows(h, c, &bad, cols, &norm.gain)?;
    h.clear_fault()?;
    let got = pair_m(h, c, &launch, &xn)?;
    for row in 0..c.m {
        let want = pair_row(h, &launch, &bad, cols, row)?;
        let at = row * out_words;
        let mine = &got[at..at + out_words];
        if row == nan_row {
            if let Some(r) = mine.iter().position(|v| !v.is_nan()) {
                return Err(format!("the NaN row kept word {r} finite: {:?}", mine[r]));
            }
        } else {
            row_diff(mine, &want, row)?;
        }
    }
    h.clear_fault()?;
    // A routed id past the stack: that slot is NaN in every row and raises the
    // expert-id site, every row the 1-row pair's bits.
    let bad_slot = 2usize.min(e.routed_ids - 1);
    let mut bad_ids = ids.clone();
    bad_ids[bad_slot] = N_EXPERTS as i32;
    let bad_launch = PairIn {
        ids: &bad_ids,
        ..launch
    };
    let x = x_rows(c.m, cols, 0x522E);
    let xn = hand_on_rows(h, c, &x, cols, &norm.gain)?;
    h.clear_fault()?;
    let got = pair_m(h, c, &bad_launch, &xn)?;
    common::expect_fault(h, "an id past the stack", FaultSite::ExpertId)?;
    for row in 0..c.m {
        let want = pair_row(h, &bad_launch, &x, cols, row)?;
        let at = row * out_words;
        row_diff(&got[at..at + out_words], &want, row)
            .map_err(|e| format!("an id past the stack: {e}"))?;
        let slot = &got[at + bad_slot * e.k..at + (bad_slot + 1) * e.k];
        if let Some(r) = slot.iter().position(|v| !v.is_nan()) {
            return Err(format!(
                "an id past the stack left row {row}'s slot {bad_slot} word {r} finite: {:?}",
                slot[r]
            ));
        }
    }
    h.clear_fault()?;
    Ok(Verdict::Noted(format!(
        "at the instance's {} slots of {}: every row read scaled is the 1-row pair's \
         bits; a NaN stream row stayed in its own row's slots; an id past the stack raised \
         expert_id in its slot of every row",
        e.slots, e.k
    )))
}

/// The scaled M-row head over the whole 27B vocabulary: every row's logits and
/// pick the 1-row head's on that row's stream; a NaN stream row leaves its own
/// logits NaN and its pick no token, the other row clean.
fn head_scaled_at(h: &Harness<'_>, c: Cell) -> Clause {
    let weights = matrix(c.quant, VOCAB, HIDDEN, 0x5250);
    let g = gain(HIDDEN, 0x5260);
    let (device, stream) = (h.device, h.stream);
    let bufs = |x: &[f32]| -> Result<HeadBufs, String> {
        Ok(HeadBufs {
            cell: c,
            weights: device.upload(stream, &weights).map_err(why)?,
            x: device.upload(stream, x).map_err(why)?,
            gain: device.upload(stream, &g).map_err(why)?,
            logits: device
                .upload(
                    stream,
                    &vec![f32::from_bits(SENTINEL_BITS); (x.len() / HIDDEN) * VOCAB],
                )
                .map_err(why)?,
            picks: device
                .upload(stream, &vec![u32::MAX; x.len() / HIDDEN])
                .map_err(why)?,
        })
    };
    let x = x_rows(c.m, HIDDEN, 0x5270 + c.m as u64);
    let xn = hand_on_rows(h, c, &x, HIDDEN, &g)?;
    let handed = device.upload(stream, &xn).map_err(why)?;
    let mut run = bufs(&x)?;
    h.clear_fault()?;
    let (logits, picks) = run.run_m(h, &handed)?;
    common::expect_clean(h, "the scaled M-row head")?;
    for (row, pick) in picks.iter().copied().enumerate() {
        let (alone, id) = run.run_one(h, row)?;
        let at = row * VOCAB;
        row_diff(&logits[at..at + VOCAB], &alone, row)?;
        if pick != id {
            return Err(format!("row {row}'s pick is {pick}, the 1-row head's {id}"));
        }
    }
    let mut bad = x_rows(c.m, HIDDEN, 0x527F);
    let nan_row = c.m - 1;
    bad[nan_row * HIDDEN + 17] = f32::NAN;
    let xn = hand_on_rows(h, c, &bad, HIDDEN, &g)?;
    let handed = device.upload(stream, &xn).map_err(why)?;
    let mut run = bufs(&bad)?;
    h.clear_fault()?;
    let (logits, picks) = run.run_m(h, &handed)?;
    if h.fault()?.is_none() {
        return Err("a NaN stream row raised nothing".to_string());
    }
    for (row, pick) in picks.iter().copied().enumerate() {
        let (alone, id) = run.run_one(h, row)?;
        let at = row * VOCAB;
        let mine = &logits[at..at + VOCAB];
        if row == nan_row {
            if let Some(r) = mine.iter().position(|v| !v.is_nan()) {
                return Err(format!("the NaN row kept logit {r} finite: {:?}", mine[r]));
            }
            if pick != 0xFFFF_FFFF {
                return Err(format!(
                    "the NaN row's pick is {pick}, not the no-token word"
                ));
            }
        } else {
            row_diff(mine, &alone, row)?;
            if pick != id {
                return Err(format!(
                    "the clean row's pick is {pick}, the 1-row head's {id}"
                ));
            }
        }
    }
    h.clear_fault()?;
    Ok(Verdict::Noted(format!(
        "{VOCAB}x{HIDDEN}: every row read scaled has the 1-row head's logits and \
         pick; a NaN stream row's pick is no token"
    )))
}

/// The shapes the bit clause launches at a cell, drawn from the cell's own
/// seed: rows no threadgroup's eight divide, rows it divides, columns of one
/// block (a lane of the map holds no group at all), of three, of the full lane
/// map's eight, and two longer counts. `(rows, columns)`.
fn bit_shapes(c: Cell) -> Vec<(usize, usize)> {
    let vpb = c.quant.values_per_block();
    let at = QUANTS
        .iter()
        .position(|q| *q == c.quant)
        .expect("a cell's quant is one of the family");
    let mut rng = Rng::new(0x6B30_0000 + 97 * c.m as u64 + 7919 * at as u64);
    let rows = |rng: &mut Rng| (1 + (rng.next() % 112) * 8 + (rng.next() % 7)) as usize;
    vec![
        (rows(&mut rng), vpb),
        (rows(&mut rng), 3 * vpb),
        (8 * (1 + rng.next() % 70) as usize, 8 * vpb),
        (rows(&mut rng), (9 + rng.next() % 29) as usize * vpb),
        (rows(&mut rng), 40 * vpb),
    ]
}

/// The bit contract at the drawn shapes: random weights and activations, and
/// every row of the M-row launch the 1-row launch's bits on that row alone —
/// the plain residual (`y[m, r] += W[r, :] . x[m, :]`) and the norm on the
/// load — for every M of the cell's quant. A row count no threadgroup's rows
/// divide leaves the last group's dead rows unwritten; a one-block column
/// count leaves every lane but the first with no group.
fn bits_at(h: &Harness<'_>, c: Cell) -> Clause {
    for (i, (rows, cols)) in bit_shapes(c).into_iter().enumerate() {
        let seed = 0x6B40 + ((c.m as u64) << 8) + ((i as u64) << 40);
        let weights = matrix(c.quant, rows, cols, seed);
        let x = x_rows(c.m, cols, seed + 1);
        let y0 = x_rows(c.m, rows, seed + 2);
        let g = gain(cols, seed + 3);
        h.clear_fault()?;
        let got = MatvecCase {
            cell: c,
            rows,
            cols,
            weights: &weights,
            x: &x,
            y0: &y0,
        }
        .run(h)
        .map_err(|e| format!("{rows}x{cols} residual: {e}"))?;
        common::expect_clean(h, &format!("the M-row mat-vec at {rows}x{cols}"))?;
        for row in 0..c.m {
            let alone = h
                .matvec(&Launch {
                    quant: c.quant,
                    rows,
                    cols,
                    weights: &weights,
                    x: &x[row * cols..(row + 1) * cols],
                    y0: &y0[row * rows..(row + 1) * rows],
                    mode: ModeSpec::Residual,
                })
                .map_err(|e| format!("{rows}x{cols} residual: {e}"))?;
            let at = row * rows;
            row_diff(&got[at..at + rows], &alone, row)
                .map_err(|e| format!("{rows}x{cols} residual: {e}"))?;
        }
        let alone = |row: usize| -> Result<Vec<f32>, String> {
            h.seg(&SegLaunch {
                quant: c.quant,
                cols,
                segments: vec![(rows, weights.as_slice())],
                x: &x[row * cols..(row + 1) * cols],
                y0: &common::sentinel_rows(rows),
                gain: &g,
                eps: EPS,
                layer: LAYER,
            })
            .map_err(|e| format!("{rows}x{cols} norm on load: {e}"))
        };
        let got = seg_m(
            h,
            c,
            &[(rows, weights.as_slice())],
            cols,
            Feed::Gain { x: &x, gain: &g },
        )
        .map_err(|e| format!("{rows}x{cols} norm on load: {e}"))?;
        common::expect_clean(h, &format!("the M-row segmented mat-vec at {rows}x{cols}"))?;
        for row in 0..c.m {
            let at = row * rows;
            row_diff(&got[at..at + rows], &alone(row)?, row)
                .map_err(|e| format!("{rows}x{cols} norm on load: {e}"))?;
        }
    }
    Ok(Verdict::Noted(
        "five drawn shapes (one block to forty, row counts no threadgroup divides and counts it \
         does): every row is the 1-row launch's bits, residual and norm on load"
            .to_string(),
    ))
}

/// The buffers the refusal cases launch over: the weights of one small
/// tensor (`weights_len` bytes at the window's offset in its padded buffer),
/// four activation rows, a gain, an output window, the hand-on's output
/// (`out`, whose window starts on 16 bytes), the routed ids, four pick words,
/// and the head-normed launch's own: the delta geometry's columns (`hn_cols`)
/// with their weights (`hn_weights_len` bytes), two numerator rows and two
/// partials rows.
struct RefusalBufs {
    weights: MetalBuffer<u8>,
    weights_len: usize,
    x: MetalBuffer<f32>,
    gain: MetalBuffer<f32>,
    y: MetalBuffer<f32>,
    out: MetalBuffer<f32>,
    ids: MetalBuffer<i32>,
    picks: MetalBuffer<u32>,
    hn_weights: MetalBuffer<u8>,
    hn_weights_len: usize,
    hn_cols: usize,
    hn_g: MetalBuffer<f32>,
    hn_partials: MetalBuffer<f32>,
}

/// The tensor's weights in `weights`, the window exactly its `len` bytes: the
/// launches check the weights' length first, so a window with the buffer's
/// guards would be the refusal of every case after it.
fn tensor(
    weights: &MetalBuffer<u8>,
    len: usize,
) -> Result<bloomery_device::Window<'_, u8, bloomery_metal::MetalDevice>, DeviceError> {
    weights.window(Elems(weight_pad(QUANT)), Elems(len))
}

/// A refusal case's plain launch over the refusal buffers: `m` rows of `rows`
/// outputs over `cols` columns, with `x_words` input words and `y_words`
/// output words; the cases that name a window pass a count the shape does not
/// take.
#[derive(Clone, Copy)]
struct Plain {
    quant: Quant,
    m: usize,
    rows: usize,
    cols: usize,
    x_words: usize,
    y_words: usize,
}

impl Plain {
    fn params<'b>(&self, b: &'b mut RefusalBufs) -> Result<MatvecMParams<'b>, DeviceError> {
        Ok(MatvecMParams {
            quant: self.quant,
            m: self.m,
            rows: self.rows,
            cols: self.cols,
            weights: tensor(&b.weights, b.weights_len)?,
            x: b.x.window(Elems(ACT_PAD), Elems(self.x_words))?,
            y: b.y.window_mut(Elems(OUT_GUARD), Elems(self.y_words))?,
        })
    }
}

/// The M-row launches' refusals: an M the family holds no entry of, a window
/// the M rows do not fit, the pair's instance shapes and the head's argmax
/// quads, each refused by name with nothing written, and the well-formed
/// launch accepted and writing.
pub fn refusals(h: &Harness<'_>) -> Clause {
    let rows = 64usize;
    let cols = 128usize;
    let weights = synthetic::matrix(QUANT, rows, cols, 0x4F90);
    let x = x_rows(4, cols, 0x4F91);
    let g = gain(cols, 0x4F92);
    let (device, stream) = (h.device, h.stream);
    let sentinel = f32::from_bits(SENTINEL_BITS);
    // The head-normed launch's own shape: the delta geometry's columns, at
    // the same row count.
    let delta = &h.geom().delta;
    let hn_cols = delta.head_cols * delta.value_heads;
    let hn_weights = matrix(QUANT, rows, hn_cols, 0x4F94);
    let hn_partials_len = delta.partials_stride;
    let mut bufs = RefusalBufs {
        weights: device
            .upload(
                stream,
                &padded(0xFFu8, weight_pad(QUANT), &weights, WEIGHT_TAIL),
            )
            .map_err(why)?,
        weights_len: weights.len(),
        x: device
            .upload(stream, &padded(sentinel, ACT_PAD, &x, 1))
            .map_err(why)?,
        gain: device
            .upload(stream, &padded(sentinel, ACT_PAD, &g, 1))
            .map_err(why)?,
        y: device
            .upload(
                stream,
                &padded(
                    sentinel,
                    OUT_GUARD,
                    &common::sentinel_rows(4 * rows),
                    OUT_GUARD,
                ),
            )
            .map_err(why)?,
        out: device
            .upload(
                stream,
                &padded(
                    sentinel,
                    ACT_PAD,
                    &common::sentinel_rows(4 * cols + 4),
                    ACT_PAD,
                ),
            )
            .map_err(why)?,
        ids: device.upload(stream, &[0i32; 8]).map_err(why)?,
        picks: device.upload(stream, &[u32::MAX; 4]).map_err(why)?,
        hn_weights: device
            .upload(
                stream,
                &padded(0xFFu8, weight_pad(QUANT), &hn_weights, WEIGHT_TAIL),
            )
            .map_err(why)?,
        hn_weights_len: hn_weights.len(),
        hn_cols,
        hn_g: device
            .upload(
                stream,
                &padded(sentinel, ACT_PAD, &x_rows(4, hn_cols, 0x4F95), 1),
            )
            .map_err(why)?,
        hn_partials: device
            .upload(
                stream,
                &padded(sentinel, VALUE_PAD, &x_rows(4, hn_partials_len, 0x4F96), 1),
            )
            .map_err(why)?,
    };
    let segs = [Segment {
        cols,
        rows,
        weight_blocks: 0,
        out_offset: 0,
    }];
    let untouched = |h: &Harness<'_>, b: &RefusalBufs| {
        common::still(h, &b.y, |v| v.to_bits() == SENTINEL_BITS)
            .map_err(|e| format!("the outputs: {e}"))
    };
    let e = h.geom().experts;
    let well_formed = 2 * cols;

    let plain = Plain {
        quant: QUANT,
        m: 2,
        rows,
        cols,
        x_words: well_formed,
        y_words: 2 * rows,
    };
    let case = |name: &'static str, needle: &'static str, p: Plain| {
        BadArg::new(
            name,
            needle,
            Box::new(move |b: &mut RefusalBufs, enc| h.kernels.matvec_m(enc, p.params(b)?)),
        )
    };
    let matvec_cases: Vec<BadArg<'_, RefusalBufs>> = vec![
        case(
            "M of 1",
            "M is 1",
            Plain {
                m: 1,
                x_words: cols,
                y_words: rows,
                ..plain
            },
        ),
        case(
            "M past the family's eight",
            "M is 9",
            Plain {
                m: MROWS + 1,
                ..plain
            },
        ),
        case("M of 16", "M is 16", Plain { m: 16, ..plain }),
        case(
            "the A4H family",
            "no M-row entry",
            Plain {
                quant: Quant::A4H,
                ..plain
            },
        ),
        case(
            "a short x window",
            "the x window",
            Plain {
                x_words: well_formed - 1,
                ..plain
            },
        ),
        case(
            "a short y window",
            "the y window",
            Plain {
                y_words: 2 * rows - 1,
                ..plain
            },
        ),
    ];
    let count = common::refuse_launches(h, "matvec mrows", &mut bufs, matvec_cases, untouched)?;

    // The head-normed M-row launch's own cases: an M the family holds no
    // entry of, a quant without one, a window too short for the M rows at
    // their strides, and an output stride that would overlap the rows.
    let headnorm_launch = |b: &mut RefusalBufs,
                           enc: &mut bloomery_metal::encode::ComputeEncoder<'_>,
                           quant: Quant,
                           m: usize,
                           g_words: usize,
                           partials_words: usize,
                           y_words: usize,
                           out_stride: usize| {
        h.kernels.headnorm_m(
            enc,
            HeadNormMParams {
                quant,
                m,
                rows,
                cols: b.hn_cols,
                weights: b
                    .hn_weights
                    .window(Elems(weight_pad(QUANT)), Elems(b.hn_weights_len))?,
                g: b.hn_g.window(Elems(ACT_PAD), Elems(g_words))?,
                partials: b
                    .hn_partials
                    .window(Elems(VALUE_PAD), Elems(partials_words))?,
                y: b.y.window_mut(Elems(OUT_GUARD), Elems(y_words))?,
                out_stride,
                eps: EPS,
                fault: h.device.fault_word(),
                layer: LAYER,
            },
        )
    };
    let both = (2 * hn_cols, 2 * hn_partials_len, 2 * rows);
    let headnorm_cases: Vec<BadArg<'_, RefusalBufs>> = vec![
        BadArg::new(
            "the head-normed M of 1",
            "this launch is a4 at M = 1",
            Box::new(|b, enc| {
                headnorm_launch(b, enc, QUANT, 1, hn_cols, hn_partials_len, rows, rows)
            }),
        ),
        BadArg::new(
            "the head-normed M past the family's eight",
            "this launch is a4 at M = 9",
            Box::new(|b, enc| {
                headnorm_launch(b, enc, QUANT, MROWS + 1, both.0, both.1, both.2, rows)
            }),
        ),
        BadArg::new(
            "the head-normed A4H family",
            "this launch is a4h",
            Box::new(|b, enc| headnorm_launch(b, enc, Quant::A4H, 2, both.0, both.1, both.2, rows)),
        ),
        BadArg::new(
            "a short head-normed g window",
            "the g window",
            Box::new(move |b, enc| {
                headnorm_launch(b, enc, QUANT, 2, both.0 - 1, both.1, both.2, rows)
            }),
        ),
        BadArg::new(
            "a short head-normed partials window",
            "the partials window",
            Box::new(move |b, enc| {
                headnorm_launch(b, enc, QUANT, 2, both.0, both.1 - 1, both.2, rows)
            }),
        ),
        BadArg::new(
            "a short head-normed y window",
            "the y window",
            Box::new(move |b, enc| {
                headnorm_launch(b, enc, QUANT, 2, both.0, both.1, both.2 - 1, rows)
            }),
        ),
        BadArg::new(
            "an output stride below the rows",
            "the output rows overlap",
            Box::new(move |b, enc| {
                headnorm_launch(b, enc, QUANT, 2, both.0, both.1, both.2, rows - 1)
            }),
        ),
    ];
    let count =
        count + common::refuse_launches(h, "headnorm mrows", &mut bufs, headnorm_cases, untouched)?;

    // One scale word for two rows: the scaled input holds a word a row.
    let seg_case = BadArg::new(
        "a scale word for two rows",
        "the scale window",
        Box::new(|b: &mut RefusalBufs, enc| {
            h.kernels.matvec_seg_m(
                enc,
                SegMParams {
                    quant: QUANT,
                    m: 2,
                    segments: &segs,
                    weights: tensor(&b.weights, b.weights_len)?,
                    x: b.x.window(Elems(ACT_PAD), Elems(well_formed))?,
                    y: b.y.window_mut(Elems(OUT_GUARD), Elems(2 * rows))?,
                    norm: LoadNorm::Scaled {
                        scale: b.gain.window(Elems(ACT_PAD), Elems(1))?,
                    },
                    fault: h.device.fault_word(),
                    layer: LAYER,
                },
            )
        }),
    );
    let count = count
        + common::refuse_launches(h, "matvec seg mrows", &mut bufs, vec![seg_case], untouched)?;

    let pair_case = BadArg::new(
        "one slot",
        "slots",
        Box::new(|b: &mut RefusalBufs, enc| {
            h.kernels.pair_m(
                enc,
                PairMParams {
                    quant: QUANT,
                    shared_quant: QUANT,
                    m: 2,
                    slots: 1,
                    k: e.k,
                    cols,
                    n_experts: 1,
                    ids: b.ids.window(Elems(0), Elems(1))?,
                    gate: b.weights.window(Elems(0), Elems(0))?,
                    up: b.weights.window(Elems(0), Elems(0))?,
                    shared_gate: None,
                    shared_up: None,
                    x: b.x.window(Elems(ACT_PAD), Elems(well_formed))?,
                    scale: b.gain.window(Elems(ACT_PAD), Elems(2))?,
                    y: b.y.window_mut(Elems(OUT_GUARD), Elems(2 * rows))?,
                    out_stride: e.k,
                    fault: h.device.fault_word(),
                    layer: LAYER,
                },
            )
        }),
    );
    let count =
        count + common::refuse_launches(h, "pair mrows", &mut bufs, vec![pair_case], untouched)?;

    // The head's own cases: logits rows the argmax cannot read as quads, and
    // a picks window shorter than the M rows. The weights are the small
    // tensor's, too short for the vocabulary the head names, so the cases
    // whose refusal is a later check pass a row count the weights refuse
    // first — the two cases here name their own needle before it.
    let head_case = BadArg::new(
        "quads plus two",
        "float4 quads",
        Box::new(|b: &mut RefusalBufs, enc| {
            h.kernels.head_m(
                enc,
                HeadMParams {
                    quant: QUANT,
                    m: 2,
                    rows: rows + 2,
                    k: cols,
                    simdgroups: HEAD_SIMD_GROUPS,
                    weights: tensor(&b.weights, b.weights_len)?,
                    x: b.x.window(Elems(ACT_PAD), Elems(well_formed))?,
                    scale: b.gain.window(Elems(ACT_PAD), Elems(2))?,
                    logits: b.y.window_mut(Elems(OUT_GUARD), Elems(2 * (rows + 2)))?,
                    step_ids: b.picks.window_mut(Elems(0), Elems(2))?,
                    fault: h.device.fault_word(),
                    layer: LAYER,
                },
            )
        }),
    );
    let count =
        count + common::refuse_launches(h, "head mrows", &mut bufs, vec![head_case], untouched)?;

    // The hand-on's own cases, over its own output buffer.
    let next_launch = |b: &mut RefusalBufs,
                       enc: &mut bloomery_metal::encode::ComputeEncoder<'_>,
                       quant: Quant,
                       m: usize,
                       cols: usize,
                       out_words: usize,
                       eps: f32| {
        h.kernels.norm_next_m(
            enc,
            NormNextMParams {
                quant,
                m,
                x: b.x.window(Elems(ACT_PAD), Elems(m * cols))?,
                gain: b.gain.window(Elems(ACT_PAD), Elems(cols))?,
                eps,
                layer: LAYER,
                out: b.out.window_mut(Elems(ACT_PAD), Elems(out_words))?,
                fault: h.device.fault_word(),
            },
        )
    };
    let untouched_out = |h: &Harness<'_>, b: &RefusalBufs| {
        common::still(h, &b.out, |v| v.to_bits() == SENTINEL_BITS)
            .map_err(|e| format!("the outputs: {e}"))
    };
    let next_cases: Vec<BadArg<'_, RefusalBufs>> = vec![
        BadArg::new(
            "M of 1",
            "M is 1",
            Box::new(|b: &mut RefusalBufs, enc| next_launch(b, enc, QUANT, 1, cols, cols + 1, EPS)),
        ),
        BadArg::new(
            "the A4H family",
            "no M-row entry",
            Box::new(|b: &mut RefusalBufs, enc| {
                next_launch(b, enc, Quant::A4H, 2, cols, 2 * cols + 2, EPS)
            }),
        ),
        BadArg::new(
            "columns that are not whole blocks",
            "not whole blocks",
            Box::new(|b: &mut RefusalBufs, enc| {
                next_launch(b, enc, QUANT, 2, cols - 4, 2 * (cols - 4) + 2, EPS)
            }),
        ),
        BadArg::new(
            "a short out window",
            "the out window",
            Box::new(|b: &mut RefusalBufs, enc| {
                next_launch(b, enc, QUANT, 2, cols, 2 * cols + 1, EPS)
            }),
        ),
        BadArg::new(
            "an epsilon that is not finite",
            "is not finite",
            Box::new(|b: &mut RefusalBufs, enc| {
                next_launch(b, enc, QUANT, 2, cols, 2 * cols + 2, f32::NAN)
            }),
        ),
    ];
    let count = count
        + common::refuse_launches(h, "norm next mrows", &mut bufs, next_cases, untouched_out)?;

    // The launch adds into its outputs, so the well-formed one runs over
    // finite ones (a NaN sentinel stays a NaN), and a word that is not zero is
    // its write.
    bufs.y = device
        .upload(
            stream,
            &padded(0.0f32, OUT_GUARD, &vec![0.0f32; 4 * rows], OUT_GUARD),
        )
        .map_err(why)?;
    common::accepted_writes(
        h,
        &mut bufs,
        Box::new(move |b: &mut RefusalBufs, enc| h.kernels.matvec_m(enc, plain.params(b)?)),
        |h, b| common::moved(h, &b.y, |v| *v != 0.0),
    )?;
    common::accepted_writes(
        h,
        &mut bufs,
        Box::new(|b: &mut RefusalBufs, enc| next_launch(b, enc, QUANT, 2, cols, 2 * cols + 2, EPS)),
        |h, b| common::moved(h, &b.out, |v| v.to_bits() != SENTINEL_BITS),
    )?;
    // Zeroed again, so a word that is not zero is the head-normed launch's
    // write and not the plain launch's above.
    bufs.y = device
        .upload(
            stream,
            &padded(0.0f32, OUT_GUARD, &vec![0.0f32; 4 * rows], OUT_GUARD),
        )
        .map_err(why)?;
    common::accepted_writes(
        h,
        &mut bufs,
        Box::new(|b: &mut RefusalBufs, enc| {
            headnorm_launch(b, enc, QUANT, 2, both.0, both.1, both.2, rows)
        }),
        |h, b| common::moved(h, &b.y, |v| *v != 0.0),
    )?;
    Ok(Verdict::Noted(format!(
        "{count} refusals by name, nothing written; the well-formed launches write"
    )))
}

/// One few-row launch of a clause: `m` rows of `rows` outputs over `cols`
/// columns, `x` holding at least `m` input rows and `y0` the output's own rows.
struct FewCase<'a> {
    m: usize,
    quant: Quant,
    rows: usize,
    cols: usize,
    weights: &'a [u8],
    x: &'a [f32],
    y0: &'a [f32],
}

impl FewCase<'_> {
    /// The launch's outputs read back, the window's guards checked.
    fn run(&self, h: &Harness<'_>) -> Result<Vec<f32>, String> {
        let (device, stream) = (h.device, h.stream);
        let (m, rows, cols) = (self.m, self.rows, self.cols);
        let sentinel = f32::from_bits(SENTINEL_BITS);
        let pad = weight_pad(QUANT);
        let weights_buf = device
            .upload(stream, &padded(0xFFu8, pad, self.weights, WEIGHT_TAIL))
            .map_err(why)?;
        let x_buf = device
            .upload(stream, &padded(sentinel, ACT_PAD, &self.x[..m * cols], 1))
            .map_err(why)?;
        let mut y = device
            .upload(
                stream,
                &padded(sentinel, OUT_GUARD, &self.y0[..m * rows], OUT_GUARD),
            )
            .map_err(why)?;
        h.encode(|encoder| {
            h.kernels.matvec_few(
                encoder,
                MatvecFewParams {
                    quant: self.quant,
                    m,
                    rows,
                    cols,
                    weights: weights_buf.window(Elems(pad), Elems(self.weights.len()))?,
                    x: x_buf.window(Elems(ACT_PAD), Elems(m * cols))?,
                    x_stride: cols,
                    y: y.window_mut(Elems(OUT_GUARD), Elems(m * rows))?,
                },
            )
        })?;
        read_guards(h, &y, m * rows)
    }
}

/// The unit roundoff of f32.
const UNIT: f64 = 1.0 / 16_777_216.0;

/// The few-row residual mat-vec at M = 3 to 16 (one activation fragment to 8,
/// two from 9): every activation row within the
/// f32 accumulation band of the exact value and of the 1-row kernel's output
/// on that row alone. THE ORDER IS THE GATE: the fragment multiply's order is
/// not the 1-row kernel's, so the bands are the two paths' own (`few_path_ops`
/// and `oracle::band`) over the terms' magnitudes, and a row offset wrong in
/// one fragment is far outside them. A NaN input row is NaN in its own
/// outputs only, and a row count a threadgroup's 32 rows do not divide never
/// stores past its last row.
pub fn matvec_few(h: &Harness<'_>) -> Clause {
    for (name, rows, cols) in [
        ("attn_out", HIDDEN, OUT_COLS),
        ("down", HIDDEN, FF),
        // 47 threadgroups of 32 rows and one of 27.
        ("tail_resid", TAIL_ROWS, OUT_COLS),
    ] {
        let nblocks = cols / QUANT.values_per_block();
        let weights = matrix(QUANT, rows, cols, 0x4D71);
        let x = x_rows(FEW_MAX, cols, 0x4D72);
        let y0 = x_rows(FEW_MAX, rows, 0x4D73);
        // Each activation row's exact outputs and the 1-row kernel's, once:
        // the rows are the same for every M.
        let mut exact = Vec::with_capacity(FEW_MAX);
        let mut alone = Vec::with_capacity(FEW_MAX);
        for row in 0..FEW_MAX {
            let xr = &x[row * cols..(row + 1) * cols];
            let x64: Vec<f64> = xr.iter().map(|&v| f64::from(v)).collect();
            exact.push(
                oracle::reference(QUANT, &weights, rows, cols, &x64)
                    .map_err(|e| format!("{name}: {e}"))?,
            );
            h.clear_fault()?;
            alone.push(
                h.matvec(&Launch {
                    quant: QUANT,
                    rows,
                    cols,
                    weights: &weights,
                    x: xr,
                    y0: &y0[row * rows..(row + 1) * rows],
                    mode: ModeSpec::Residual,
                })
                .map_err(|e| format!("{name}: {e}"))?,
            );
        }
        let one = oracle::band(QUANT, nblocks, oracle::Kind::Residual);
        let few_factor = oracle::gamma_bound(few_path_ops(nblocks));
        let floor = (few_path_ops(nblocks) + one.ops()) as f64 * f64::from(f32::MIN_POSITIVE);
        for m in FEW_MIN..=FEW_MAX {
            h.clear_fault()?;
            let got = FewCase {
                m,
                quant: QUANT,
                rows,
                cols,
                weights: &weights,
                x: &x,
                y0: &y0,
            }
            .run(h)
            .map_err(|e| format!("{name} {rows}x{cols} M={m}: {e}"))?;
            common::expect_clean(h, "the few-row mat-vec")?;
            for row in 0..m {
                let mine = &got[row * rows..(row + 1) * rows];
                for r in 0..rows {
                    let carried = f64::from(y0[row * rows + r]);
                    let want = carried + exact[row].y[r];
                    let width =
                        (few_factor + one.factor()) * exact[row].magnitude[r] * (1.0 + UNIT)
                            + 2.0 * UNIT * want.abs()
                            + floor;
                    let to_exact = (f64::from(mine[r]) - want).abs();
                    let to_alone = (f64::from(mine[r]) - f64::from(alone[row][r])).abs();
                    if !mine[r].is_finite() || to_exact > width || to_alone > width {
                        return Err(format!(
                            "{name} {rows}x{cols} M={m} row {row} output {r}: got {:e}, the 1-row \
                             kernel {:e}, exact {want:e}; errors {to_exact:e} and {to_alone:e} over \
                             the band {width:e}",
                            mine[r], alone[row][r]
                        ));
                    }
                }
            }
        }
    }
    // One row's NaN input, each row in turn at M = 5, the one fragment's last
    // row count, the second fragment's first and its last: that row's
    // every output is NaN and the other rows' are untouched by it (the same
    // launch without the NaN, bit for bit: a row's columns never mix).
    let (rows, cols) = (HIDDEN, OUT_COLS);
    let weights = matrix(QUANT, rows, cols, 0x4D74);
    let y0 = x_rows(FEW_MAX, rows, 0x4D76);
    let clean = x_rows(FEW_MAX, cols, 0x4D75);
    for m in [5, FEW_FRAGMENT, FEW_FRAGMENT + 1, FEW_MAX] {
        let base = FewCase {
            m,
            quant: QUANT,
            rows,
            cols,
            weights: &weights,
            x: &clean,
            y0: &y0,
        }
        .run(h)
        .map_err(|e| format!("M={m} clean: {e}"))?;
        for nan_row in 0..m {
            let mut bad = clean.clone();
            bad[nan_row * cols + 17] = f32::NAN;
            let got = FewCase {
                m,
                quant: QUANT,
                rows,
                cols,
                weights: &weights,
                x: &bad,
                y0: &y0,
            }
            .run(h)
            .map_err(|e| format!("M={m} NaN row {nan_row}: {e}"))?;
            for row in 0..m {
                let span = row * rows..(row + 1) * rows;
                if row == nan_row {
                    if let Some(r) = got[span].iter().position(|v| !v.is_nan()) {
                        return Err(format!("M={m}: the NaN row kept output {r} finite"));
                    }
                } else {
                    same_bits(
                        &format!("M={m} row {row} beside NaN row {nan_row}"),
                        &got[span.clone()],
                        &base[span],
                    )?;
                }
            }
        }
    }
    // The launch's refusals, by name.
    let weights = matrix(QUANT, HIDDEN, OUT_COLS, 0x4D77);
    let x = x_rows(FEW_MAX + 1, OUT_COLS, 0x4D78);
    let y0 = x_rows(FEW_MAX + 1, HIDDEN, 0x4D79);
    for (what, m, quant, cols, expect) in [
        ("M = 2", 2, QUANT, OUT_COLS, "the launch runs"),
        ("M = 17", FEW_MAX + 1, QUANT, OUT_COLS, "the launch runs"),
        ("A8", 4, Quant::A8, OUT_COLS, "no few-row entry"),
        (
            "columns of a lone group",
            4,
            QUANT,
            OUT_COLS - 64,
            "not whole blocks",
        ),
    ] {
        let err = FewCase {
            m,
            quant,
            rows: HIDDEN,
            cols,
            weights: &weights,
            x: &x,
            y0: &y0,
        }
        .run(h)
        .err()
        .ok_or_else(|| format!("{what} was not refused"))?;
        if !err.contains(expect) {
            return Err(format!("{what}: refused as {err:?}, not as {expect:?}"));
        }
    }
    Ok(Verdict::Noted(
        "residual at the out, down and row-tail shapes, M = 3 to 16: every row within the f32 band \
         of the exact value and of the 1-row kernel; a NaN input row is NaN in its own row only; \
         M outside 3..=16, A8 and a half block of columns are refused by name"
            .to_string(),
    ))
}

/// [`matvec_at`] over every cell.
pub fn matvec(h: &Harness<'_>) -> Clause {
    every_cell(h, matvec_at)
}

/// [`bits_at`] over every cell.
pub fn bits(h: &Harness<'_>) -> Clause {
    every_cell(h, bits_at)
}

/// [`headnorm_at`] over every cell.
pub fn headnorm(h: &Harness<'_>) -> Clause {
    every_cell(h, headnorm_at)
}

/// [`seg_at`] over every cell.
pub fn seg(h: &Harness<'_>) -> Clause {
    every_cell(h, seg_at)
}

/// [`hand_on_at`] over every cell.
pub fn hand_on(h: &Harness<'_>) -> Clause {
    every_cell(h, hand_on_at)
}

/// [`seg_scaled_at`] over every cell.
pub fn seg_scaled(h: &Harness<'_>) -> Clause {
    every_cell(h, seg_scaled_at)
}

/// [`pair_scaled_at`] over every cell.
pub fn pair_scaled(h: &Harness<'_>) -> Clause {
    every_cell(h, pair_scaled_at)
}

/// [`head_scaled_at`] over every cell.
pub fn head_scaled(h: &Harness<'_>) -> Clause {
    every_cell(h, head_scaled_at)
}

/// The M-row clauses in the order the gate runs them: the launches in the
/// step's order, the hand-on and the scaled readers, then the refusals.
pub fn table<'a>(h: &'a Harness<'a>) -> Vec<(&'static str, super::ClauseRun<'a>)> {
    vec![
        (
            "mrows_bits",
            Box::new(move || bits(h)) as super::ClauseRun<'a>,
        ),
        (
            "mrows_matvec",
            Box::new(move || matvec(h)) as super::ClauseRun<'a>,
        ),
        (
            "mrows_headnorm",
            Box::new(move || headnorm(h)) as super::ClauseRun<'a>,
        ),
        ("mrows_few", Box::new(move || matvec_few(h))),
        ("mrows_seg", Box::new(move || seg(h))),
        ("mrows_next", Box::new(move || hand_on(h))),
        ("mrows_seg_scaled", Box::new(move || seg_scaled(h))),
        ("mrows_pair_scaled", Box::new(move || pair_scaled(h))),
        ("mrows_head_scaled", Box::new(move || head_scaled(h))),
        ("mrows_refusals", Box::new(move || refusals(h))),
    ]
}
