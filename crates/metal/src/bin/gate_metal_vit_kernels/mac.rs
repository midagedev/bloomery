//! The vision tower's GEMM and pointwise kernels' gate body (macOS only).
//!
//! `kernels/gemm.metal`'s dense-f16 entries (`DenseGemm`) and `kernels/vit.metal`'s
//! four passes (`VitKernels`), on this machine's device. The clauses:
//!
//! - `gemm`: the dense GEMM, store and residual, over f32 rows (cast and checked
//!   as staged) and half rows, ragged shapes, weight windows at an offset, strided
//!   outputs and inputs, against the exact f64 sum within the f32 accumulation
//!   bound; the tower's largest shapes on a sample. Writes the output's elements
//!   and nothing else.
//! - `subnormal`: a weight of 2^-20 times 1.0 gives 2^-20, 2^-24 stays, an
//!   activation of 2^-20 stays, through the GEMM; and the pointwise passes store
//!   subnormal halves as they are (f16's subnormals are not flushed).
//! - `norm`, `gelu`: against exact f64 within the f16 rounding plus the pipeline's
//!   f32 slack; strided rows, and nothing written outside them.
//! - `rope`: the turn of q and k and the conversion of v, bit-equal to the host's
//!   f32 rule; `positions`: the position rows, bit-equal to the host's rule, with
//!   and without the bf16 rounding.
//! - `nonfinite`: a value that is not finite or past the half range raises the
//!   quantizer's fault site and is stored as NaN, in the GEMM's f32 staging and in
//!   every pass; the rows around it are exact.
//! - `refusals`: every launch a kernel does not take is refused by name and
//!   writes nothing.
//! - `twin`: the shipped source compiled at run time (the text the mutants edit)
//!   gives the shipped library's bits.
//!
//! `--mutant NAME` runs the clause the mutant is aimed at on the source with the
//! mutant's edit; `--mutants-all` runs each in a child and requires it red.
//! `--only CLAUSE` runs one clause, `--list` prints the clause names.

use std::process::{Command, ExitCode};

use bloomery_device::conformance::{Clause, Report, Verdict, expect_range, why};
use bloomery_device::{Buffer, Device, DeviceError, Elem, Elems, Fault, FaultSite, FaultWord};
use bloomery_metal::MetalStream;
use bloomery_metal::buffer::MetalBuffer;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::encode::ComputeEncoder;
use bloomery_metal::instance::HOST;
use bloomery_metal::kernels::vit::{
    VitGeluParams, VitKernels, VitNormParams, VitPosParams, VitRopeParams,
};
use bloomery_metal::kernels::{DenseGemm, DenseGemmParams, GemmMode, GemmX};
use bloomery_metal::library::Library;

#[path = "../shared/mutants.rs"]
#[allow(dead_code, reason = "the gate edits the main program only")]
mod mutants;
#[path = "../shared/vit_oracle.rs"]
mod oracle;

use mutants::{Mutant, Program, source_at};
use oracle::{Draw, f16_of, half};

/// What an f32 output element holds before the launch: a NaN no result is.
const SENT32: u32 = 0x7fc0_5a5a;

/// What an f16 output element holds before the launch.
const SENT16: u16 = 0x7e5a;

/// What an input gap or tail holds: a NaN that poisons any sum it enters.
const POISON16: u16 = 0x7e00;

/// Rows of poison after an input's last row, and of sentinel after the output's:
/// more than a tile holds, so a launch that runs past its rows lands in them.
const TAIL_ROWS: usize = 70;

/// The layer a raise is recorded in during the gate's launches.
const LAYER: u32 = 5;

/// What the gate runs on.
struct Harness<'a> {
    device: &'a MetalDevice,
    stream: &'a MetalStream,
}

impl Harness<'_> {
    /// Encode one launch and submit it whether or not `encode` refused, so a clause
    /// sees any work a refused launch encoded; the refusal is returned after.
    fn encode(
        &self,
        encode: impl FnOnce(&mut ComputeEncoder<'_>) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        let mut recording = self.stream.begin()?;
        let result = {
            let mut encoder = recording.compute_encoder()?;
            let result = encode(&mut encoder);
            encoder.end();
            result
        };
        self.stream.submit(recording)?;
        result
    }

    fn up<T: Elem>(&self, host: &[T]) -> Result<MetalBuffer<T>, String> {
        self.device.upload(self.stream, host).map_err(why)
    }

    fn down<T: Elem + Default>(&self, buf: &MetalBuffer<T>) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); buf.len().get()];
        self.device
            .read(self.stream, buf.whole().map_err(why)?, &mut out)
            .map_err(why)?;
        Ok(out)
    }

    /// The fault the launches so far raised, cleared.
    fn take_fault(&self) -> Result<Option<Fault>, String> {
        let word = self.device.fault_word();
        let fault = word.read(self.stream).map_err(why)?;
        word.clear(self.stream).map_err(why)?;
        Ok(fault)
    }

    /// A clean fault word, or the clause's failure naming `what`.
    fn expect_clean(&self, what: &str) -> Result<(), String> {
        match self.take_fault()? {
            None => Ok(()),
            Some(fault) => Err(format!("{what} raised {fault}")),
        }
    }

    /// The quantizer's fault, raised at the gate's layer.
    fn expect_raised(&self, what: &str) -> Result<(), String> {
        let want = Fault::at(LAYER, FaultSite::QuantColumn);
        match self.take_fault()? {
            Some(fault) if fault == want => Ok(()),
            Some(fault) => Err(format!("{what} raised {fault}, not {want}")),
            None => Err(format!("{what} raised nothing")),
        }
    }
}

/// The launchers the gate runs.
struct Kernels {
    gemm: DenseGemm,
    vit: VitKernels,
}

impl Kernels {
    fn of(library: &Library) -> Result<Self, String> {
        Ok(Self {
            gemm: DenseGemm::new(library).map_err(why)?,
            vit: VitKernels::new(library).map_err(why)?,
        })
    }
}

/// Where an output's rows lie in its buffer, and the check that a launch wrote
/// them and nothing else.
#[derive(Clone, Copy)]
struct Layout {
    at: usize,
    stride: usize,
    rows: usize,
    width: usize,
}

impl Layout {
    fn contains(&self, i: usize) -> bool {
        i >= self.at
            && (i - self.at) / self.stride < self.rows
            && (i - self.at) % self.stride < self.width
    }

    fn rows_at(&self, row: usize) -> usize {
        self.at + row * self.stride
    }

    fn len(&self) -> usize {
        self.at + (self.rows + TAIL_ROWS) * self.stride
    }

    /// Every element outside the rows holds the sentinel, so a launch wrote
    /// nothing else; with `written`, none inside it does either.
    fn check<T: Copy>(
        &self,
        what: &str,
        out: &[T],
        is_sentinel: impl Fn(T) -> bool,
        written: bool,
    ) -> Result<(), String> {
        for (i, &v) in out.iter().enumerate() {
            let inside = self.contains(i);
            if !inside && !is_sentinel(v) {
                return Err(format!(
                    "{what}: element {i} outside the rows was written: a launch wrote past its rows"
                ));
            }
            if written && inside && is_sentinel(v) {
                return Err(format!(
                    "{what}: element {i} (row {} value {}) was not written",
                    (i - self.at) / self.stride,
                    (i - self.at) % self.stride
                ));
            }
        }
        Ok(())
    }
}

fn sent32(v: f32) -> bool {
    v.to_bits() == SENT32
}

fn sent16(v: u16) -> bool {
    v == SENT16
}

// ---------------------------------------------------------------------- GEMM

/// What a dense GEMM case runs.
#[derive(Clone, Copy)]
struct GemmCase {
    n: usize,
    k: usize,
    r: usize,
    mode: GemmMode,
    half_rows: bool,
    /// The weights' offset into their buffer, in halves, a multiple of four.
    w_at: usize,
    /// Elements past a row of the activations and of the output.
    x_gap: usize,
    y_gap: usize,
    /// The first output row's offset, a multiple of four.
    y_at: usize,
    /// Check a sample of the output, not all of it.
    sampled: bool,
}

const fn case(n: usize, k: usize, r: usize, mode: GemmMode, half_rows: bool) -> GemmCase {
    GemmCase {
        n,
        k,
        r,
        mode,
        half_rows,
        w_at: 0,
        x_gap: 0,
        y_gap: 0,
        y_at: 0,
        sampled: false,
    }
}

const STORE: GemmMode = GemmMode::Store;
const RESID: GemmMode = GemmMode::Residual;

/// The GEMM's cases: edge tiles on each side of 64 weight rows and activation
/// rows, one block of 16 columns up to the tower's widths, an offset weight
/// window, strided rows, and the tower's two long shapes on a sample.
fn gemm_cases() -> Vec<GemmCase> {
    let mut cases = vec![
        case(1, 32, 1, STORE, false),
        case(1, 32, 1, STORE, true),
        case(63, 32, 65, STORE, true),
        case(64, 32, 64, RESID, false),
        case(65, 64, 63, RESID, true),
        case(65, 64, 63, STORE, false),
        case(130, 1152, 70, STORE, true),
        case(1152, 1152, 65, STORE, true),
        case(200, 1536, 130, RESID, false),
    ];
    cases.push(GemmCase {
        w_at: 16,
        x_gap: 4,
        y_gap: 4,
        y_at: 8,
        ..case(100, 96, 90, STORE, true)
    });
    cases.push(GemmCase {
        w_at: 8,
        x_gap: 8,
        y_gap: 8,
        y_at: 4,
        ..case(100, 96, 90, RESID, false)
    });
    cases.push(GemmCase {
        sampled: true,
        ..case(3456, 1152, 3520, STORE, true)
    });
    cases.push(GemmCase {
        sampled: true,
        ..case(1152, 4352, 3520, RESID, true)
    });
    cases.push(GemmCase {
        sampled: true,
        ..case(4352, 1152, 3520, STORE, false)
    });
    cases
}

/// The output elements a sampled case compares: the corners, the tile edges and
/// pseudo-random ones.
fn sample_points(n: usize, r: usize, seed: u64) -> Vec<(usize, usize)> {
    let mut draw = Draw::new(seed);
    let mut points = vec![(0, 0), (r - 1, n - 1), (r - 1, 0), (0, n - 1)];
    for (row, col) in [(63, 63), (64, 64), (65, 1), (1, 65), (r / 2, n / 2)] {
        points.push((row.min(r - 1), col.min(n - 1)));
    }
    let pick =
        |draw: &mut Draw, len: usize| ((draw.unit() + 1.0) * 0.5 * len as f32) as usize % len;
    for _ in 0..96 {
        points.push((pick(&mut draw, r), pick(&mut draw, n)));
    }
    points
}

/// The worst ratio of an error to its bound over the case.
fn gemm_run(
    h: &Harness<'_>,
    gemm: &DenseGemm,
    c: GemmCase,
    seed: u64,
) -> Result<(f64, Vec<f32>), String> {
    let GemmCase { n, k, r, .. } = c;
    let mut draw = Draw::new(seed);
    let weights = draw.halves(n * k, 1.0 / (k as f32).sqrt());
    let mut host_w = vec![POISON16; c.w_at];
    host_w.extend_from_slice(&weights);
    host_w.extend(std::iter::repeat_n(POISON16, 128));
    let w_bytes: Vec<u8> = host_w.iter().flat_map(|w| w.to_le_bytes()).collect();
    let w_buf = h.up(&w_bytes)?;

    // The activations: the values, each row `x_stride` apart, poison between.
    let x_stride = k + c.x_gap;
    let x_len = (r + TAIL_ROWS) * x_stride;
    let x_vals = draw.floats(r * k, 1.0);
    let x_eff: Vec<f64> = x_vals.iter().map(|&v| half(f16_of(v))).collect();
    let (x_f32, x_f16) = if c.half_rows {
        let mut host = vec![POISON16; x_len];
        for row in 0..r {
            for col in 0..k {
                host[row * x_stride + col] = f16_of(x_vals[row * k + col]);
            }
        }
        (None, Some(h.up(&host)?))
    } else {
        let mut host = vec![f32::NAN; x_len];
        for row in 0..r {
            host[row * x_stride..][..k].copy_from_slice(&x_vals[row * k..][..k]);
        }
        (Some(h.up(&host)?), None)
    };

    // The output's row stride is a whole number of float4s.
    let y_stride = (n + c.y_gap).next_multiple_of(4);
    let layout = Layout {
        at: c.y_at,
        stride: y_stride,
        rows: r,
        width: n,
    };
    let mut y0 = vec![f32::from_bits(SENT32); layout.len()];
    let resid = matches!(c.mode, GemmMode::Residual);
    if resid {
        for row in 0..r {
            for col in 0..n {
                y0[layout.rows_at(row) + col] = draw.unit();
            }
        }
    }
    let mut y_buf = h.up(&y0)?;
    let x_extent = (r - 1) * x_stride + k;
    h.encode(|encoder| {
        let x = match (&x_f32, &x_f16) {
            (Some(b), _) => GemmX::F32 {
                x: b.window(Elems(0), Elems(x_extent))?,
                stride: x_stride,
            },
            (_, Some(b)) => GemmX::F16 {
                x: b.window(Elems(0), Elems(x_extent))?,
                stride: x_stride,
            },
            _ => unreachable!("one of the two activation buffers is made"),
        };
        gemm.launch(
            encoder,
            DenseGemmParams {
                rows: n,
                cols: k,
                acts: r,
                weights: w_buf.window(Elems(c.w_at * 2), Elems(n * k * 2))?,
                x,
                y: y_buf.window_mut(Elems(c.y_at), Elems((r - 1) * y_stride + n))?,
                y_stride,
                mode: c.mode,
                fault: h.device.fault_word(),
                layer: LAYER,
            },
        )
    })
    .map_err(why)?;
    let y = h.down(&y_buf)?;
    h.expect_clean("the launch")?;
    layout.check("gemm", &y, sent32, !resid && !c.sampled)?;

    let points: Vec<(usize, usize)> = if c.sampled {
        sample_points(n, r, seed)
    } else {
        (0..r)
            .flat_map(|row| (0..n).map(move |col| (row, col)))
            .collect()
    };
    let mut worst = 0f64;
    for (row, col) in points {
        let d = oracle::dot(&weights[col * k..][..k], &x_eff[row * k..][..k]);
        let before = resid.then(|| f64::from(y0[layout.rows_at(row) + col]));
        let want = d.sum + before.unwrap_or(0.0);
        let got = f64::from(y[layout.rows_at(row) + col]);
        let bound = oracle::gemm_bound(k, &d, before);
        let err = (got - want).abs();
        if !got.is_finite() || err > bound.max(f64::MIN_POSITIVE) {
            return Err(format!(
                "gemm n={n} k={k} r={r} {} {}: output ({row}, {col}) is {got}, the exact sum {want}, off by {err:.3e} against the bound {bound:.3e}",
                if resid { "residual" } else { "store" },
                if c.half_rows { "half rows" } else { "f32 rows" },
            ));
        }
        worst = worst.max(err / bound.max(f64::MIN_POSITIVE));
    }
    Ok((worst, y))
}

fn gemm(h: &Harness<'_>, k: &Kernels) -> Clause {
    let cases = gemm_cases();
    let mut worst = 0f64;
    for (i, c) in cases.iter().enumerate() {
        worst = worst.max(gemm_run(h, &k.gemm, *c, 100 + i as u64)?.0);
    }
    Ok(Verdict::Noted(format!(
        "{} cases, every checked element within the f32 accumulation bound, the worst at {worst:.3} of it",
        cases.len()
    )))
}

// ------------------------------------------------------------------ subnormal

/// The GEMM's subnormals: one product a weight row, so every result is exact.
fn subnormal_gemm(h: &Harness<'_>, gemm: &DenseGemm, half_rows: bool) -> Result<(), String> {
    let (n, k, r) = (64, 32, 64);
    let mut w = vec![0u16; n * k];
    w[0] = 0x0010; // 2^-20
    w[k] = 0x0001; // 2^-24, the smallest subnormal
    w[2 * k + 5] = 0x3c00; // 1.0
    let mut x = vec![0f32; r * k];
    x[0] = 1.0;
    x[5] = 2f32.powi(-20);
    x[k] = 2f32.powi(-24);
    let w_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w_buf = h.up(&w_bytes)?;
    let x_halves: Vec<u16> = x.iter().map(|&v| f16_of(v)).collect();
    let x_f32 = h.up(&x)?;
    let x_f16 = h.up(&x_halves)?;
    let mut y_buf = h.up(&vec![f32::from_bits(SENT32); r * n])?;
    h.encode(|encoder| {
        let x = if half_rows {
            GemmX::F16 {
                x: x_f16.window(Elems(0), Elems(r * k))?,
                stride: k,
            }
        } else {
            GemmX::F32 {
                x: x_f32.window(Elems(0), Elems(r * k))?,
                stride: k,
            }
        };
        gemm.launch(
            encoder,
            DenseGemmParams {
                rows: n,
                cols: k,
                acts: r,
                weights: w_buf.window(Elems(0), Elems(n * k * 2))?,
                x,
                y: y_buf.window_mut(Elems(0), Elems(r * n))?,
                y_stride: n,
                mode: STORE,
                fault: h.device.fault_word(),
                layer: LAYER,
            },
        )
    })
    .map_err(why)?;
    let y = h.down(&y_buf)?;
    h.expect_clean("the subnormal GEMM")?;
    let rows = if half_rows { "half" } else { "f32" };
    // One product a result, so each is exact: y[0][0] = 2^-20 * 1.0, y[0][1] =
    // 2^-24 * 1.0, y[0][2] = 1.0 * x[0][5] = 2^-20, y[1][1] = 2^-24 * x[1][0].
    let expect = [
        (0, 0, 2f32.powi(-20), "a weight of 2^-20 times 1.0"),
        (0, 1, 2f32.powi(-24), "a weight of 2^-24 times 1.0"),
        (0, 2, 2f32.powi(-20), "1.0 times an activation of 2^-20"),
        (1, 1, 2f32.powi(-48), "2^-24 times 2^-24"),
    ];
    for (row, col, want, what) in expect {
        let got = y[row * n + col];
        if got != want {
            return Err(format!(
                "{rows} rows: {what} gave {got:e} at ({row}, {col}), not {want:e} (a subnormal half was flushed)"
            ));
        }
    }
    Ok(())
}

fn subnormal(h: &Harness<'_>, k: &Kernels) -> Clause {
    subnormal_gemm(h, &k.gemm, true)?;
    subnormal_gemm(h, &k.gemm, false)?;
    // LayerNorm: rows of +-1 take the gain 2^-20, so every value is +-2^-20 to
    // within 1e-6 and stores as the half subnormal 0x0010 / 0x8010.
    let dim = 8;
    let x: Vec<f32> = (0..dim)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let gain = vec![2f32.powi(-20); dim];
    let bias = vec![0f32; dim];
    let y = norm_launch(h, &k.vit, 1, dim, &x, &gain, &bias, 1e-6, (0, 0), 0)?;
    for (i, &bits) in y.iter().enumerate() {
        let want = if i % 2 == 0 { 0x0010 } else { 0x8010 };
        if bits != want {
            return Err(format!(
                "layer norm stored {bits:#06x} at {i}, not the subnormal {want:#06x}"
            ));
        }
    }
    // GELU: gelu(2^-18) is 2^-19 (1 + 3e-6), 32 spacings of 2^-24: 0x0020.
    let x = [
        2f32.powi(-18),
        -2f32.powi(-18),
        2f32.powi(-20),
        -2f32.powi(-20),
    ];
    let y = gelu_launch(h, &k.vit, 1, 4, &x, (0, 0, 0))?;
    for (&bits, want) in y.iter().zip([0x0020u16, 0x8020, 0x0008, 0x8008]) {
        if bits != want {
            return Err(format!(
                "gelu stored {bits:#06x}, not the subnormal {want:#06x}"
            ));
        }
    }
    // rope and convert: v values and an unturned pair keep their subnormals.
    let heads = 1;
    let width = heads * 72;
    let mut x = vec![0f32; 3 * width];
    for j in 0..width {
        x[2 * width + j] = 2f32.powi(-20);
    }
    x[0] = 2f32.powi(-20); // q pair 0, x1
    let cs = oracle::rope_table(1, 1, oracle::ROPE_THETA);
    let y = rope_launch(h, &k.vit, 1, heads, &x, &cs, (0, 0))?;
    if y[0] != 0x0010 || y[2 * width] != 0x0010 || y[3 * width - 1] != 0x0010 {
        return Err(format!(
            "rope and convert stored q {:#06x}, v {:#06x} and {:#06x}, not the subnormal 0x0010",
            y[0],
            y[2 * width],
            y[3 * width - 1]
        ));
    }
    Ok(Verdict::Noted(
        "2^-20 and 2^-24 survive the GEMM (both operand paths), and the passes' subnormal stores"
            .to_string(),
    ))
}

// ----------------------------------------------------------------- LayerNorm

/// One LayerNorm launch over `rows` rows of `dim`, the rows `x_gap` apart in
/// the input and `y_gap` in the output (halves), the output at `y_at`; the
/// values of the output rows, row by row.
#[allow(clippy::too_many_arguments)]
fn norm_launch(
    h: &Harness<'_>,
    vit: &VitKernels,
    rows: usize,
    dim: usize,
    x: &[f32],
    gain: &[f32],
    bias: &[f32],
    eps: f32,
    (x_gap, y_gap): (usize, usize),
    y_at: usize,
) -> Result<Vec<u16>, String> {
    let x_stride = dim + x_gap;
    let mut host = vec![f32::NAN; (rows + TAIL_ROWS) * x_stride];
    for row in 0..rows {
        host[row * x_stride..][..dim].copy_from_slice(&x[row * dim..][..dim]);
    }
    let x_buf = h.up(&host)?;
    let g_buf = h.up(gain)?;
    let b_buf = h.up(bias)?;
    let y_stride = dim + y_gap;
    let layout = Layout {
        at: y_at,
        stride: y_stride,
        rows,
        width: dim,
    };
    let mut y_buf = h.up(&vec![SENT16; layout.len()])?;
    h.encode(|encoder| {
        vit.layer_norm(
            encoder,
            VitNormParams {
                rows,
                dim,
                x: x_buf.window(Elems(0), Elems((rows - 1) * x_stride + dim))?,
                x_stride,
                gain: g_buf.window(Elems(0), Elems(dim))?,
                bias: b_buf.window(Elems(0), Elems(dim))?,
                eps,
                y: y_buf.window_mut(Elems(y_at), Elems((rows - 1) * y_stride + dim))?,
                y_stride,
                fault: h.device.fault_word(),
                layer: LAYER,
            },
        )
    })
    .map_err(why)?;
    let y = h.down(&y_buf)?;
    layout.check("layer norm", &y, sent16, true)?;
    Ok((0..rows)
        .flat_map(|row| y[layout.rows_at(row)..][..dim].to_vec())
        .collect())
}

/// The gap that makes a row of `width` halves a whole number of 16-byte words
/// apart from the next, and at least eight.
fn gap8(width: usize) -> usize {
    (8 - width % 8) % 8 + 8
}

/// The cases: rows, dim, the mean and the spread of the row's values.
const NORM_CASES: &[(usize, usize, f32, f32)] = &[
    (1, 4, 0.0, 1.0),
    (3, 12, 8.0, 1.0),
    (50, 1152, 0.0, 1.0),
    (7, 1152, 8.0, 1.0),
    (5, 1152, 0.0, 0.01),
    (9, 4608, 3.0, 1.0),
    (4, 1536, 0.0, 2.0),
];

const NORM_EPS: f32 = 1e-6;

fn norm(h: &Harness<'_>, k: &Kernels) -> Clause {
    let mut worst = 0f64;
    for (i, &(rows, dim, mean, spread)) in NORM_CASES.iter().enumerate() {
        let mut draw = Draw::new(300 + i as u64);
        let x: Vec<f32> = draw
            .floats(rows * dim, spread)
            .into_iter()
            .map(|v| v + mean)
            .collect();
        let gain: Vec<f32> = draw.floats(dim, 0.5).into_iter().map(|v| v + 1.0).collect();
        let bias = draw.floats(dim, 1.0);
        let strided = if i % 2 == 0 { (0, 0) } else { (8, gap8(dim)) };
        let y = norm_launch(h, &k.vit, rows, dim, &x, &gain, &bias, NORM_EPS, strided, 8)?;
        h.expect_clean("the layer norm")?;
        for row in 0..rows {
            let exact = oracle::layer_norm(&x[row * dim..][..dim], &gain, &bias, NORM_EPS);
            for col in 0..dim {
                let got = half(y[row * dim + col]);
                let err = (got - exact.y[col]).abs();
                if !got.is_finite() || err > exact.bound[col] {
                    return Err(format!(
                        "layer norm {rows}x{dim} mean {mean} spread {spread}: row {row} value {col} is {got}, the exact {}, off by {err:.3e} against the bound {:.3e}",
                        exact.y[col], exact.bound[col]
                    ));
                }
                worst = worst.max(err / exact.bound[col]);
            }
        }
    }
    Ok(Verdict::Noted(format!(
        "{} cases within the f16 rounding plus the f32 slack, the worst at {worst:.3} of the bound; only the rows written",
        NORM_CASES.len()
    )))
}

// ---------------------------------------------------------------------- GELU

/// One GELU launch over `rows` rows of `cols`, the rows `x_gap` apart in the input,
/// `y_gap` in the output, the output at `y_at` (halves); the output rows.
fn gelu_launch(
    h: &Harness<'_>,
    vit: &VitKernels,
    rows: usize,
    cols: usize,
    x: &[f32],
    (x_gap, y_gap, y_at): (usize, usize, usize),
) -> Result<Vec<u16>, String> {
    let x_stride = cols + x_gap;
    let mut host = vec![f32::NAN; (rows + TAIL_ROWS) * x_stride];
    for row in 0..rows {
        host[row * x_stride..][..cols].copy_from_slice(&x[row * cols..][..cols]);
    }
    let x_buf = h.up(&host)?;
    let y_stride = cols + y_gap;
    let layout = Layout {
        at: y_at,
        stride: y_stride,
        rows,
        width: cols,
    };
    let mut y_buf = h.up(&vec![SENT16; layout.len()])?;
    h.encode(|encoder| {
        vit.gelu_tanh(
            encoder,
            VitGeluParams {
                rows,
                cols,
                x: x_buf.window(Elems(0), Elems((rows - 1) * x_stride + cols))?,
                x_stride,
                y: y_buf.window_mut(Elems(y_at), Elems((rows - 1) * y_stride + cols))?,
                y_stride,
                fault: h.device.fault_word(),
                layer: LAYER,
            },
        )
    })
    .map_err(why)?;
    let y = h.down(&y_buf)?;
    layout.check("gelu", &y, sent16, true)?;
    Ok((0..rows)
        .flat_map(|row| y[layout.rows_at(row)..][..cols].to_vec())
        .collect())
}

/// The values the GELU case holds beside the random ones.
const GELU_SPECIALS: [f32; 14] = [
    0.0, 0.5, -0.5, 1.0, -1.0, 3.0, -3.0, 6.0, -6.0, -12.0, 12.0, 40.0, -40.0, 0.001,
];

fn gelu(h: &Harness<'_>, k: &Kernels) -> Clause {
    let mut worst = 0f64;
    let cases = [(1usize, 4usize), (5, 12), (40, 1152), (9, 4352)];
    for (i, &(rows, cols)) in cases.iter().enumerate() {
        let mut x = Draw::new(500 + i as u64).floats(rows * cols, 8.0);
        for (at, &v) in GELU_SPECIALS.iter().enumerate() {
            if at < x.len() {
                x[at] = v;
            }
        }
        let gaps = if i % 2 == 0 {
            (0, 0, 0)
        } else {
            (8, gap8(cols), 8)
        };
        let y = gelu_launch(h, &k.vit, rows, cols, &x, gaps)?;
        h.expect_clean("the gelu")?;
        for (at, (&bits, &xv)) in y.iter().zip(&x).enumerate() {
            let exact = oracle::gelu(xv);
            let got = half(bits);
            let bound = oracle::gelu_bound(xv, exact);
            let err = (got - exact).abs();
            if !got.is_finite() || err > bound {
                return Err(format!(
                    "gelu {rows}x{cols}: value {at} of x = {xv} is {got}, the exact {exact}, off by {err:.3e} against the bound {bound:.3e}"
                ));
            }
            worst = worst.max(err / bound);
        }
    }
    Ok(Verdict::Noted(format!(
        "{} cases within the f16 rounding plus the f32 slack, the worst at {worst:.3} of the bound; only the rows written",
        cases.len()
    )))
}

// ----------------------------------------------------------------- rope + convert

/// One launch over `n` patches of `heads` heads: `x` the fused rows (`3 * heads *
/// 72` values), `cs` the table; the f16 rows. `(x_gap, y_gap)` are the halves/floats
/// past a row.
fn rope_launch(
    h: &Harness<'_>,
    vit: &VitKernels,
    n: usize,
    heads: usize,
    x: &[f32],
    cs: &[f32],
    (x_gap, y_gap): (usize, usize),
) -> Result<Vec<u16>, String> {
    let width = 3 * heads * 72;
    let x_stride = width + x_gap;
    let mut host = vec![f32::NAN; (n + TAIL_ROWS) * x_stride];
    for row in 0..n {
        host[row * x_stride..][..width].copy_from_slice(&x[row * width..][..width]);
    }
    let x_buf = h.up(&host)?;
    let cs_buf = h.up(cs)?;
    let y_stride = width + y_gap;
    let layout = Layout {
        at: 0,
        stride: y_stride,
        rows: n,
        width,
    };
    let mut y_buf = h.up(&vec![SENT16; layout.len()])?;
    h.encode(|encoder| {
        vit.rope_convert(
            encoder,
            VitRopeParams {
                n,
                heads,
                x: x_buf.window(Elems(0), Elems((n - 1) * x_stride + width))?,
                x_stride,
                cs: cs_buf.window(Elems(0), Elems(n * 72))?,
                y: y_buf.window_mut(Elems(0), Elems((n - 1) * y_stride + width))?,
                y_stride,
                fault: h.device.fault_word(),
                layer: LAYER,
            },
        )
    })
    .map_err(why)?;
    let y = h.down(&y_buf)?;
    layout.check("rope and convert", &y, sent16, true)?;
    Ok((0..n)
        .flat_map(|row| y[layout.rows_at(row)..][..width].to_vec())
        .collect())
}

/// The host rule on f16 bits: q and k turned, v converted.
fn rope_host(n: usize, heads: usize, x: &[f32], cs: &[f32]) -> Vec<u16> {
    let part = heads * 72;
    let mut out = vec![0u16; n * 3 * part];
    for p in 0..n {
        for which in 0..3 {
            for hd in 0..heads {
                for j in 0..oracle::PAIRS {
                    let at = p * 3 * part + which * part + hd * 72 + j;
                    let (x1, x2) = (x[at], x[at + oracle::PAIRS]);
                    let (y1, y2) = if which < 2 {
                        oracle::rope_pair(
                            x1,
                            x2,
                            cs[2 * (p * oracle::PAIRS + j)],
                            cs[2 * (p * oracle::PAIRS + j) + 1],
                        )
                    } else {
                        (x1, x2)
                    };
                    out[at] = f16_of(y1);
                    out[at + oracle::PAIRS] = f16_of(y2);
                }
            }
        }
    }
    out
}

/// The cases: patches and heads.
const ROPE_CASES: &[(usize, usize)] = &[(1, 1), (5, 2), (37, 16), (130, 16)];

fn rope(h: &Harness<'_>, k: &Kernels) -> Clause {
    for (i, &(n, heads)) in ROPE_CASES.iter().enumerate() {
        let width = 3 * heads * 72;
        let x = Draw::new(700 + i as u64).floats(n * width, 3.0);
        let cs = oracle::rope_table(n.div_ceil(8), 8, oracle::ROPE_THETA)[..n * 72].to_vec();
        let gaps = if i % 2 == 0 { (0, 0) } else { (8, 8) };
        let y = rope_launch(h, &k.vit, n, heads, &x, &cs, gaps)?;
        h.expect_clean("the rope and convert")?;
        let want = rope_host(n, heads, &x, &cs);
        if let Some(at) = y.iter().zip(&want).position(|(a, b)| a != b) {
            let (p, c) = (at / width, at % width);
            return Err(format!(
                "rope and convert n={n} heads={heads}: patch {p} column {c} stored {:#06x}, the host's rule {:#06x}",
                y[at], want[at]
            ));
        }
    }
    Ok(Verdict::Noted(format!(
        "{} cases bit-equal to the host's f32 rule (q and k turned, v converted)",
        ROPE_CASES.len()
    )))
}

// ------------------------------------------------------------------ positions

/// One launch: the table `side x side` of `dim`-value rows to an `n_y x n_x` grid.
fn positions_launch(
    h: &Harness<'_>,
    vit: &VitKernels,
    (side, dim): (usize, usize),
    (n_y, n_x): (usize, usize),
    table: &[f32],
    round: bool,
    y_gap: usize,
) -> Result<Vec<f32>, String> {
    let rows = n_y * n_x;
    let y_stride = dim + y_gap;
    let layout = Layout {
        at: 0,
        stride: y_stride,
        rows,
        width: dim,
    };
    let table_buf = h.up(table)?;
    let mut y_buf = h.up(&vec![f32::from_bits(SENT32); layout.len()])?;
    h.encode(|encoder| {
        vit.positions(
            encoder,
            VitPosParams {
                side,
                dim,
                n_y,
                n_x,
                table: table_buf.window(Elems(0), Elems(side * side * dim))?,
                y: y_buf.window_mut(Elems(0), Elems((rows - 1) * y_stride + dim))?,
                y_stride,
                round_bf16: round,
            },
        )
    })
    .map_err(why)?;
    let y = h.down(&y_buf)?;
    layout.check("positions", &y, sent32, true)?;
    Ok((0..rows)
        .flat_map(|row| y[layout.rows_at(row)..][..dim].to_vec())
        .collect())
}

/// A positions case: the table's side and width, and the image's patch grid.
type PosCase = ((usize, usize), (usize, usize));

/// The cases.
const POS_CASES: &[PosCase] = &[
    ((1, 4), (2, 2)),
    ((2, 4), (2, 4)),
    ((4, 8), (4, 6)),
    ((8, 4), (6, 4)),
    ((48, 16), (22, 32)),
    ((48, 1152), (8, 10)),
];

fn positions(h: &Harness<'_>, k: &Kernels) -> Clause {
    for (i, &((side, dim), grid)) in POS_CASES.iter().enumerate() {
        let table = Draw::new(900 + i as u64).floats(side * side * dim, 1.0);
        for round in [false, true] {
            let y = positions_launch(h, &k.vit, (side, dim), grid, &table, round, i % 3 * 4)?;
            let want = oracle::positions(&table, side, dim, grid, round);
            if let Some(at) = y
                .iter()
                .zip(&want)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                return Err(format!(
                    "positions side {side} dim {dim} grid {grid:?} round {round}: row {} value {} is {:e}, the host's rule {:e}",
                    at / dim,
                    at % dim,
                    y[at],
                    want[at]
                ));
            }
        }
    }
    Ok(Verdict::Noted(format!(
        "{} cases, each with and without the bf16 rounding, bit-equal to the host's rule",
        POS_CASES.len()
    )))
}

// ------------------------------------------------------------------ nonfinite

/// A value that is not finite or past the half range: raises, stores NaN; what is
/// around it is exact.
fn nonfinite(h: &Harness<'_>, k: &Kernels) -> Clause {
    // GEMM, f32 rows: a row with an inf is NaN in every output and raises; the other
    // rows are exact; a half-range overflow raises the same.
    for bad in [f32::INFINITY, f32::NAN, 70_000.0] {
        let (n, kk, r) = (64, 32, 64);
        let mut draw = Draw::new(1100);
        let w = draw.halves(n * kk, 0.2);
        let mut x = draw.floats(r * kk, 1.0);
        x[3 * kk + 7] = bad;
        let w_bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_buf = h.up(&w_bytes)?;
        let x_buf = h.up(&x)?;
        let mut y_buf = h.up(&vec![f32::from_bits(SENT32); r * n])?;
        h.encode(|encoder| {
            k.gemm.launch(
                encoder,
                DenseGemmParams {
                    rows: n,
                    cols: kk,
                    acts: r,
                    weights: w_buf.window(Elems(0), Elems(n * kk * 2))?,
                    x: GemmX::F32 {
                        x: x_buf.window(Elems(0), Elems(r * kk))?,
                        stride: kk,
                    },
                    y: y_buf.window_mut(Elems(0), Elems(r * n))?,
                    y_stride: n,
                    mode: STORE,
                    fault: h.device.fault_word(),
                    layer: LAYER,
                },
            )
        })
        .map_err(why)?;
        let y = h.down(&y_buf)?;
        h.expect_raised(&format!("a GEMM activation of {bad}"))?;
        for row in 0..r {
            for col in 0..n {
                let got = y[row * n + col];
                if row == 3 {
                    if !got.is_nan() {
                        return Err(format!(
                            "gemm: a row with {bad} stored {got} at {col}, not NaN"
                        ));
                    }
                } else {
                    let xs: Vec<f64> = x[row * kk..][..kk]
                        .iter()
                        .map(|&v| half(f16_of(v)))
                        .collect();
                    let d = oracle::dot(&w[col * kk..][..kk], &xs);
                    if (f64::from(got) - d.sum).abs() > oracle::gemm_bound(kk, &d, None) {
                        return Err(format!(
                            "gemm: row {row} beside a bad row is {got} at {col}, the exact {}",
                            d.sum
                        ));
                    }
                }
            }
        }
    }
    // LayerNorm: a NaN or an overflowing output.
    {
        let (rows, dim) = (3, 16);
        let mut x = Draw::new(1200).floats(rows * dim, 1.0);
        x[dim + 5] = f32::NAN;
        let gain = vec![1.0f32; dim];
        let bias = vec![0.0f32; dim];
        let y = norm_launch(h, &k.vit, rows, dim, &x, &gain, &bias, NORM_EPS, (0, 0), 0)?;
        h.expect_raised("a NaN in a layer norm row")?;
        if !y[dim..2 * dim].iter().all(|&b| half(b).is_nan()) {
            return Err("layer norm: a row with a NaN is not NaN throughout".to_string());
        }
        for row in [0, 2] {
            let exact = oracle::layer_norm(&x[row * dim..][..dim], &gain, &bias, NORM_EPS);
            for col in 0..dim {
                if (half(y[row * dim + col]) - exact.y[col]).abs() > exact.bound[col] {
                    return Err(format!(
                        "layer norm: row {row} beside a NaN row is off at {col}"
                    ));
                }
            }
        }
        let x = Draw::new(1201).floats(2 * dim, 1.0);
        let gain = vec![1.0e6f32; dim];
        let y = norm_launch(h, &k.vit, 2, dim, &x, &gain, &bias, NORM_EPS, (0, 0), 0)?;
        h.expect_raised("a layer norm output past the half range")?;
        // An output the half range cannot hold is NaN; one well inside it is the
        // exact value; the few at the edge are not judged.
        let (mut over, mut inside) = (0usize, 0usize);
        for row in 0..2 {
            let exact = oracle::layer_norm(&x[row * dim..][..dim], &gain, &bias, NORM_EPS);
            for col in 0..dim {
                let (got, want) = (half(y[row * dim + col]), exact.y[col]);
                if want.abs() > 65_504.0 * 1.001 {
                    over += 1;
                    if !got.is_nan() {
                        return Err(format!(
                            "layer norm: an output of {want} is stored as {got}, not NaN"
                        ));
                    }
                } else if want.abs() < 65_504.0 * 0.999 {
                    inside += 1;
                    if (got - want).abs() > exact.bound[col] {
                        return Err(format!(
                            "layer norm: an output of {want} beside an overflow is stored as {got}"
                        ));
                    }
                }
            }
        }
        if over == 0 || inside == 0 {
            return Err(format!(
                "layer norm: the overflow case has {over} outputs past the range and {inside} inside it"
            ));
        }
    }
    // GELU: a NaN, an inf and an overflow each NaN alone; the other lanes exact.
    {
        let mut x = Draw::new(1300).floats(24, 2.0);
        x[2] = f32::NAN;
        x[9] = f32::INFINITY;
        x[17] = 70_000.0;
        let y = gelu_launch(h, &k.vit, 1, 24, &x, (0, 0, 0))?;
        h.expect_raised("a bad value in a GELU row")?;
        for (at, (&bits, &xv)) in y.iter().zip(&x).enumerate() {
            if [2, 9, 17].contains(&at) {
                if !half(bits).is_nan() {
                    return Err(format!(
                        "gelu: a bad value at {at} stored {bits:#06x}, not NaN"
                    ));
                }
            } else {
                let exact = oracle::gelu(xv);
                if (half(bits) - exact).abs() > oracle::gelu_bound(xv, exact) {
                    return Err(format!("gelu: the value {at} beside a bad one is off"));
                }
            }
        }
    }
    // rope and convert: a NaN in a q pair is NaN in both of its values, a NaN in v
    // alone is NaN in its own; an overflow in v is NaN and raises.
    {
        let (heads, n) = (1, 3);
        let width = 3 * heads * 72;
        let at = |patch: usize, part: usize, j: usize| patch * width + part * 72 + j;
        let mut x = Draw::new(1400).floats(n * width, 2.0);
        let cs = oracle::rope_table(1, n, oracle::ROPE_THETA)[..n * 72].to_vec();
        x[at(1, 0, 10)] = f32::NAN;
        x[at(2, 2, 4)] = f32::NAN;
        x[at(0, 2, 20)] = 70_000.0;
        let y = rope_launch(h, &k.vit, n, heads, &x, &cs, (0, 0))?;
        h.expect_raised("a bad value in the fused rows")?;
        let nan = |i: usize| half(y[i]).is_nan();
        if !(nan(at(1, 0, 10)) && nan(at(1, 0, 46))) {
            return Err("rope: a NaN in a q pair is not NaN in both values".to_string());
        }
        if !(nan(at(2, 2, 4)) && !nan(at(2, 2, 40))) {
            return Err("rope: a NaN in v is not NaN in its own value alone".to_string());
        }
        if !(nan(at(0, 2, 20)) && !nan(at(0, 2, 56))) {
            return Err(
                "rope: a v value past the half range is not stored as NaN alone".to_string(),
            );
        }
    }
    Ok(Verdict::Noted(
        "inf, NaN and 70000 raise the quantizer's site and store NaN in the GEMM and every pass, the neighbours exact".to_string(),
    ))
}

// ------------------------------------------------------------------- refusals

/// One buffer set the refusals launch against: valid windows, a call varies one.
struct Fixture {
    w: MetalBuffer<u8>,
    x32: MetalBuffer<f32>,
    x16: MetalBuffer<u16>,
    y32: MetalBuffer<f32>,
    y16: MetalBuffer<u16>,
    /// A second half output, for a launch whose output is the thing varied.
    y16b: MetalBuffer<u16>,
    gain: MetalBuffer<f32>,
    cs: MetalBuffer<f32>,
    table: MetalBuffer<f32>,
}

impl Fixture {
    fn new(h: &Harness<'_>) -> Result<Self, String> {
        Ok(Self {
            w: h.up(&vec![0u8; 64 * 32 * 2 + 64])?,
            x32: h.up(&vec![0f32; 64 * 512])?,
            x16: h.up(&vec![0u16; 64 * 512 + 64])?,
            y32: h.up(&vec![f32::from_bits(SENT32); 64 * 512])?,
            y16: h.up(&vec![SENT16; 64 * 512])?,
            y16b: h.up(&vec![SENT16; 64 * 512])?,
            gain: h.up(&vec![1f32; 64])?,
            cs: h.up(&vec![0f32; 64 * 72 + 64])?,
            table: h.up(&vec![0f32; 64 * 64])?,
        })
    }
}

fn refusals(h: &Harness<'_>, k: &Kernels) -> Clause {
    let mut fx = Fixture::new(h)?;
    let fault = h.device.fault_word();
    let mut count = 0usize;
    macro_rules! refuse {
        ($what:expr, $needle:expr, $call:expr) => {{
            count += 1;
            expect_range(h.encode($call), $what, $needle)
                .map_err(|e| format!("refusal {count} ({}): {e}", $needle))?;
        }};
    }
    // The dense GEMM: a valid 64 x 32 x 64 launch with one thing wrong each.
    macro_rules! gemm_call {
        (|$p:ident| $edit:expr) => {
            |encoder: &mut ComputeEncoder<'_>| {
                let mut $p = DenseGemmParams {
                    rows: 64,
                    cols: 32,
                    acts: 64,
                    weights: fx.w.window(Elems(0), Elems(64 * 32 * 2))?,
                    x: GemmX::F32 {
                        x: fx.x32.window(Elems(0), Elems(64 * 32))?,
                        stride: 32,
                    },
                    y: fx.y32.window_mut(Elems(0), Elems(64 * 64))?,
                    y_stride: 64,
                    mode: STORE,
                    fault,
                    layer: LAYER,
                };
                $edit;
                k.gemm.launch(encoder, $p)
            }
        };
    }
    refuse!("gemm", "is empty", gemm_call!(|p| p.rows = 0));
    refuse!(
        "gemm",
        "not whole blocks of 32",
        gemm_call!(|p| p.cols = 24)
    );
    refuse!(
        "gemm",
        "multiple of the four",
        gemm_call!(|p| p.y_stride = 66)
    );
    refuse!("gemm", "narrower", gemm_call!(|p| p.y_stride = 60));
    refuse!("gemm", "x stride", {
        gemm_call!(|p| p.x = GemmX::F32 {
            x: fx.x32.window(Elems(0), Elems(64 * 32)).unwrap(),
            stride: 28
        })
    });
    refuse!("gemm", "weights window holds", {
        gemm_call!(|p| p.weights = fx.w.window(Elems(0), Elems(64 * 32 * 2 - 2)).unwrap())
    });
    refuse!("gemm", "half4", {
        gemm_call!(|p| p.weights = fx.w.window(Elems(2), Elems(64 * 32 * 2)).unwrap())
    });
    refuse!("gemm", "half4", {
        gemm_call!(|p| p.x = GemmX::F16 {
            x: fx.x16.window(Elems(2), Elems(64 * 32)).unwrap(),
            stride: 32
        })
    });
    // LayerNorm.
    macro_rules! norm_call {
        (|$p:ident| $edit:expr) => {
            |encoder: &mut ComputeEncoder<'_>| {
                let mut $p = VitNormParams {
                    rows: 4,
                    dim: 16,
                    x: fx.x32.window(Elems(0), Elems(64))?,
                    x_stride: 16,
                    gain: fx.gain.window(Elems(0), Elems(16))?,
                    bias: fx.gain.window(Elems(0), Elems(16))?,
                    eps: 1e-6,
                    y: fx.y16.window_mut(Elems(0), Elems(64))?,
                    y_stride: 16,
                    fault,
                    layer: LAYER,
                };
                $edit;
                k.vit.layer_norm(encoder, $p)
            }
        };
    }
    refuse!(
        "vision pointwise",
        "whole float4s",
        norm_call!(|p| p.dim = 18)
    );
    refuse!("vision pointwise", "epsilon", norm_call!(|p| p.eps = 0.0));
    refuse!(
        "vision pointwise",
        "epsilon",
        norm_call!(|p| p.eps = f32::NAN)
    );
    refuse!(
        "vision pointwise",
        "multiple of 8",
        norm_call!(|p| p.y_stride = 20)
    );
    refuse!("vision pointwise", "gain window holds", {
        norm_call!(|p| p.gain = fx.gain.window(Elems(0), Elems(12)).unwrap())
    });
    refuse!("vision pointwise", "16-byte aligned", {
        norm_call!(|p| p.x = fx.x32.window(Elems(1), Elems(64)).unwrap())
    });
    refuse!("vision pointwise", "is empty", norm_call!(|p| p.rows = 0));
    // GELU.
    macro_rules! gelu_call {
        (|$p:ident| $edit:expr) => {
            |encoder: &mut ComputeEncoder<'_>| {
                let mut $p = VitGeluParams {
                    rows: 4,
                    cols: 16,
                    x: fx.x32.window(Elems(0), Elems(64))?,
                    x_stride: 16,
                    y: fx.y16.window_mut(Elems(0), Elems(64))?,
                    y_stride: 16,
                    fault,
                    layer: LAYER,
                };
                $edit;
                k.vit.gelu_tanh(encoder, $p)
            }
        };
    }
    refuse!(
        "vision pointwise",
        "whole float4s",
        gelu_call!(|p| p.cols = 18)
    );
    refuse!(
        "vision pointwise",
        "multiple of 8",
        gelu_call!(|p| p.y_stride = 20)
    );
    refuse!("vision pointwise", "window holds", {
        gelu_call!(|p| p.y = fx.y16b.window_mut(Elems(0), Elems(40)).unwrap())
    });
    // rope and convert.
    macro_rules! rope_call {
        (|$p:ident| $edit:expr) => {
            |encoder: &mut ComputeEncoder<'_>| {
                let mut $p = VitRopeParams {
                    n: 2,
                    heads: 1,
                    x: fx.x32.window(Elems(0), Elems(2 * 216))?,
                    x_stride: 216,
                    cs: fx.cs.window(Elems(0), Elems(2 * 72))?,
                    y: fx.y16.window_mut(Elems(0), Elems(2 * 216))?,
                    y_stride: 216,
                    fault,
                    layer: LAYER,
                };
                $edit;
                k.vit.rope_convert(encoder, $p)
            }
        };
    }
    refuse!(
        "vision pointwise",
        "shorter than",
        rope_call!(|p| p.y_stride = 200)
    );
    refuse!("vision pointwise", "cs window holds", {
        rope_call!(|p| p.cs = fx.cs.window(Elems(0), Elems(2 * 72 + 4)).unwrap())
    });
    refuse!(
        "vision pointwise",
        "multiple of 8",
        rope_call!(|p| p.y_stride = 220)
    );
    refuse!("vision pointwise", "is empty", rope_call!(|p| p.heads = 0));
    // positions.
    macro_rules! pos_call {
        (|$p:ident| $edit:expr) => {
            |encoder: &mut ComputeEncoder<'_>| {
                let mut $p = VitPosParams {
                    side: 4,
                    dim: 8,
                    n_y: 4,
                    n_x: 6,
                    table: fx.table.window(Elems(0), Elems(4 * 4 * 8))?,
                    y: fx.y32.window_mut(Elems(0), Elems(4 * 6 * 8))?,
                    y_stride: 8,
                    round_bf16: false,
                };
                $edit;
                k.vit.positions(encoder, $p)
            }
        };
    }
    refuse!("vision pointwise", "merge groups", pos_call!(|p| p.n_x = 5));
    refuse!("vision pointwise", "table window holds", {
        pos_call!(|p| p.table = fx.table.window(Elems(0), Elems(4 * 4 * 8 - 1)).unwrap())
    });
    refuse!(
        "vision pointwise",
        "shorter than",
        pos_call!(|p| p.y_stride = 4)
    );
    refuse!("vision pointwise", "is empty", pos_call!(|p| p.side = 0));
    // Nothing a refused launch encoded wrote: the outputs still hold their sentinel.
    for (what, bits) in [
        (
            "f32 outputs",
            h.down(&fx.y32)?.iter().all(|v| v.to_bits() == SENT32),
        ),
        (
            "half outputs",
            h.down(&fx.y16)?.iter().all(|&v| v == SENT16),
        ),
    ] {
        if !bits {
            return Err(format!("a refused launch wrote the {what}"));
        }
    }
    h.expect_clean("the refused launches")?;
    let _ = &mut fx;
    Ok(Verdict::Noted(format!(
        "{count} launches refused by name, nothing written"
    )))
}

// ----------------------------------------------------------------------- twin

/// The shipped library and the source compiled at run time give the same bits on
/// one case of each kernel.
fn twin(h: &Harness<'_>, shipped: &Kernels, plain: &Kernels) -> Clause {
    let bits = |k: &Kernels| -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        for (i, c) in [
            case(70, 64, 70, STORE, true),
            case(70, 64, 70, RESID, false),
        ]
        .into_iter()
        .enumerate()
        {
            for v in gemm_run(h, &k.gemm, c, 40 + i as u64)?.1 {
                out.extend(v.to_bits().to_le_bytes());
            }
        }
        let x = Draw::new(41).floats(4 * 64, 3.0);
        let gain = vec![1.25f32; 64];
        let bias = vec![0.5f32; 64];
        for v in norm_launch(h, &k.vit, 4, 64, &x, &gain, &bias, NORM_EPS, (0, 0), 0)? {
            out.extend(v.to_le_bytes());
        }
        for v in gelu_launch(h, &k.vit, 4, 64, &x, (0, 0, 0))? {
            out.extend(v.to_le_bytes());
        }
        let cs = oracle::rope_table(1, 4, oracle::ROPE_THETA)[..4 * 72].to_vec();
        let xr = Draw::new(42).floats(4 * 216, 2.0);
        for v in rope_launch(h, &k.vit, 4, 1, &xr, &cs, (0, 0))? {
            out.extend(v.to_le_bytes());
        }
        let table = Draw::new(43).floats(16 * 8, 1.0);
        for v in positions_launch(h, &k.vit, (4, 8), (4, 6), &table, true, 0)? {
            out.extend(v.to_bits().to_le_bytes());
        }
        Ok(out)
    };
    let a = bits(shipped)?;
    let b = bits(plain)?;
    if a != b {
        return Err("the source compiled at run time differs from the shipped library".to_string());
    }
    Ok(Verdict::Noted(format!(
        "{} bytes of outputs equal",
        a.len()
    )))
}

// -------------------------------------------------------------------- mutants

const MUTANTS: &[Mutant] = &[
    Mutant {
        name: "dense_block_reversed",
        clause: "gemm",
        why: "the dense dequant reads a chunk's four vectors in reverse",
        edits: &[(
            "reg[i] = vec<T, 4>(blk.v[4 * il + i]);",
            "reg[i] = vec<T, 4>(blk.v[4 * il + 3 - i]);",
            1,
        )],
    },
    Mutant {
        name: "dense_subnormal_flushed",
        clause: "subnormal",
        why: "the dense dequant flushes the half subnormals to zero",
        edits: &[(
            "reg[i] = vec<T, 4>(blk.v[4 * il + i]);",
            "reg[i] = vec<T, 4>(select(float4(blk.v[4 * il + i]), float4(0.0f), fabs(float4(blk.v[4 * il + i])) < 6.1035156e-5f));",
            1,
        )],
    },
    Mutant {
        name: "gemm_residual_dropped",
        clause: "gemm",
        why: "the residual epilogue stores the product without the output's earlier value",
        edits: &[(
            "p[n] = RESID ? p[n] + c[i][j].x : c[i][j].x;",
            "p[n] = c[i][j].x;",
            1,
        )],
    },
    Mutant {
        name: "gemm_edge_store_unbounded",
        clause: "gemm",
        why: "the edge store writes the columns past the output's last",
        edits: &[("if (n < nr0) {", "if (true) {", 1)],
    },
    Mutant {
        name: "norm_variance_uncentred",
        clause: "norm",
        why: "the variance sums the squares of the values, not of the centred ones",
        edits: &[(
            "const float4 d = xr[q] - float4(mean);",
            "const float4 d = xr[q];",
            1,
        )],
    },
    Mutant {
        name: "norm_output_uncentred",
        clause: "norm",
        why: "the output scales the value, not the centred value",
        edits: &[(
            "const float4 centred = xr[q] - float4(mean);",
            "const float4 centred = xr[q];",
            1,
        )],
    },
    Mutant {
        name: "norm_eps_dropped",
        clause: "norm",
        why: "the reciprocal root takes the variance without the epsilon",
        edits: &[(
            "1.0f / sqrt(var + as_type<float>(args.eps_bits))",
            "1.0f / sqrt(var)",
            1,
        )],
    },
    Mutant {
        name: "norm_bias_dropped",
        clause: "norm",
        why: "the output leaves the bias out",
        edits: &[(
            "gemm_half4(gained + b[q], faults, args.layer)",
            "gemm_half4(gained, faults, args.layer)",
            1,
        )],
    },
    Mutant {
        name: "norm_cast_unchecked",
        clause: "nonfinite",
        why: "the LayerNorm stores its halves without the checked cast",
        edits: &[(
            "yr[q] = gemm_half4(gained + b[q], faults, args.layer);",
            "yr[q] = half4(gained + b[q]);",
            1,
        )],
    },
    Mutant {
        name: "gelu_cubic_dropped",
        clause: "gelu",
        why: "the cubic term of the tanh argument is left out",
        edits: &[(
            "const float inner = 0.79788456080286535588f * x * (1.0f + 0.044715f * x * x);",
            "const float inner = 0.79788456080286535588f * x;",
            1,
        )],
    },
    Mutant {
        name: "gelu_not_halved",
        clause: "gelu",
        why: "the GELU is not halved",
        edits: &[(
            "return 0.5f * x * (1.0f + tanh(inner));",
            "return x * (1.0f + tanh(inner));",
            1,
        )],
    },
    Mutant {
        name: "gelu_ignores_stride",
        clause: "gelu",
        why: "the output rows are packed, not at their stride",
        edits: &[(
            "*(device half4 *)(y + (ulong)tgpig.y * args.y_stride + c) =\n        gemm_half4(g, faults, args.layer);",
            "*(device half4 *)(y + (ulong)tgpig.y * args.cols + c) =\n        gemm_half4(g, faults, args.layer);",
            1,
        )],
    },
    Mutant {
        name: "rope_sign",
        clause: "rope",
        why: "the first turned value adds the sine term",
        edits: &[(
            "y1 = a - b;\n        y2 = d + e;",
            "y1 = a + b;\n        y2 = d + e;",
            1,
        )],
    },
    Mutant {
        name: "rope_turns_v",
        clause: "rope",
        why: "the value rows are turned too",
        edits: &[("if (which < 2u) {", "if (which < 3u) {", 1)],
    },
    Mutant {
        name: "rope_pair_distance",
        clause: "rope",
        why: "the pair's partner is one value on, not half a head",
        edits: &[(
            "x[(ulong)p * args.x_stride + col + VIT_PAIRS]",
            "x[(ulong)p * args.x_stride + col + 1u]",
            1,
        )],
    },
    Mutant {
        name: "rope_table_of_patch_zero",
        clause: "rope",
        why: "every patch turns by the first patch's angles",
        edits: &[(
            "const float c = cs[2u * (p * VIT_PAIRS + j)];",
            "const float c = cs[2u * j];",
            1,
        )],
    },
    Mutant {
        name: "positions_weight_swapped",
        clause: "positions",
        why: "the second term takes the first's x weight",
        edits: &[(
            "const float t1 = b * wx * (1.0f - wy);",
            "const float t1 = b * (1.0f - wx) * (1.0f - wy);",
            1,
        )],
    },
    Mutant {
        name: "positions_raster_order",
        clause: "positions",
        why: "the rows come out in raster order, not in merge order",
        edits: &[
            (
                "const uint py = 2u * (g / groups_x) + q / 2u;",
                "const uint py = m / args.n_x;",
                1,
            ),
            (
                "const uint px = 2u * (g % groups_x) + q % 2u;",
                "const uint px = m % args.n_x;",
                1,
            ),
        ],
    },
    Mutant {
        name: "positions_bf16_dropped",
        clause: "positions",
        why: "the values are not rounded to bf16",
        edits: &[("args.round_bf16 != 0u ? vit_round_bf16(v) : v", "v", 1)],
    },
];

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).map(String::as_str)
}

/// Each mutant in a child of this gate, which must end red on its clause.
fn mutants_all() -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            println!("gate_metal_vit_kernels --mutants-all: FAIL (the gate's own path: {e})");
            return ExitCode::FAILURE;
        }
    };
    let mut green = Vec::new();
    for mutant in MUTANTS {
        let out = match Command::new(&exe).args(["--mutant", mutant.name]).output() {
            Ok(out) => out,
            Err(e) => {
                println!("mutant {}: the child gate did not start: {e}", mutant.name);
                return ExitCode::FAILURE;
            }
        };
        let text = String::from_utf8_lossy(&out.stdout);
        let red =
            !out.status.success() && text.contains(&format!("clause {}: FAIL", mutant.clause));
        println!(
            "mutant {}: {} on {}",
            mutant.name,
            if red { "red" } else { "NOT RED" },
            mutant.clause
        );
        if !red {
            green.push(mutant.name);
        }
    }
    if green.is_empty() {
        println!(
            "gate_metal_vit_kernels --mutants-all: PASS ({} mutants, each red on its clause)",
            MUTANTS.len()
        );
        ExitCode::SUCCESS
    } else {
        println!(
            "gate_metal_vit_kernels --mutants-all: FAIL (not red: {})",
            green.join(", ")
        );
        ExitCode::FAILURE
    }
}

pub fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--mutants-all") {
        return mutants_all();
    }
    let mutant = match flag(&args, "--mutant") {
        Some(name) => match MUTANTS.iter().find(|m| m.name == name) {
            Some(m) => Some(m),
            None => {
                println!("gate_metal_vit_kernels: no mutant named {name}");
                return ExitCode::from(64);
            }
        },
        None => None,
    };
    let device = match MetalDevice::open(&HOST) {
        Ok(device) => device,
        Err(e @ DeviceError::Unsupported { .. }) => {
            println!("clause open: REFUSED ({e})");
            return ExitCode::from(78);
        }
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let h = Harness {
        device: &device,
        stream: device.stream(),
    };
    let shipped = match Kernels::of(device.library()) {
        Ok(k) => k,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let text_library = |text: &str| -> Result<(Library, Kernels), String> {
        let library = Library::from_source_text(&device, text).map_err(why)?;
        let kernels = Kernels::of(&library)?;
        Ok((library, kernels))
    };
    let edited = match mutant {
        Some(m) => match source_at(device.library().instance(), m, Program::Main)
            .and_then(|text| text_library(&text))
        {
            Ok(built) => Some(built),
            Err(e) => {
                println!("gate_metal_vit_kernels: the mutant does not build: {e}");
                return ExitCode::from(64);
            }
        },
        None => None,
    };
    let only = flag(&args, "--only").or(mutant.map(|m| m.clause));
    let plain = if only.is_none_or(|o| o == "twin") {
        let base = Mutant {
            name: "none",
            clause: "twin",
            why: "the unedited source",
            edits: &[],
        };
        match source_at(device.library().instance(), &base, Program::Main)
            .and_then(|text| text_library(&text))
        {
            Ok(built) => Some(built),
            Err(e) => {
                println!("clause twin: FAIL (the source does not build: {e})");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let under_test = edited.as_ref().map_or(&shipped, |(_, k)| k);
    if let Ok(info) = device.info() {
        println!("device: {}", info.name);
    }
    if let Some(m) = mutant {
        println!("mutant: {} ({})", m.name, m.why);
    }
    type Run<'a> = Box<dyn Fn() -> Clause + 'a>;
    let clauses: Vec<(&'static str, Run<'_>)> = vec![
        ("gemm", Box::new(|| gemm(&h, under_test))),
        ("subnormal", Box::new(|| subnormal(&h, under_test))),
        ("norm", Box::new(|| norm(&h, under_test))),
        ("gelu", Box::new(|| gelu(&h, under_test))),
        ("rope", Box::new(|| rope(&h, under_test))),
        ("positions", Box::new(|| positions(&h, under_test))),
        ("nonfinite", Box::new(|| nonfinite(&h, under_test))),
        ("refusals", Box::new(|| refusals(&h, under_test))),
        (
            "twin",
            Box::new(|| match &plain {
                Some((_, k)) => twin(&h, &shipped, k),
                None => Err("the twin was not built".to_string()),
            }),
        ),
    ];
    if args.iter().any(|a| a == "--list") {
        for (name, _) in &clauses {
            println!("{name}");
        }
        return ExitCode::SUCCESS;
    }
    if let Some(name) = only
        && !clauses.iter().any(|(n, _)| *n == name)
    {
        println!("gate_metal_vit_kernels: no clause named {name}");
        return ExitCode::from(64);
    }
    let mut report = Report::new();
    for (name, run) in &clauses {
        if only.is_none_or(|o| o == *name) {
            report.clause(name, run());
        }
    }
    let scope = match (mutant, only) {
        (Some(m), _) => format!(" (mutant {})", m.name),
        (None, Some(name)) => format!(" (only {name})"),
        (None, None) => String::new(),
    };
    report.finish(&format!("gate_metal_vit_kernels{scope}"))
}
