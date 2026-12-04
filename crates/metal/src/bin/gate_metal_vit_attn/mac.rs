//! The vision attention gate's body (macOS only).
//!
//! `kernels/vit_attn.metal`'s flash, launched through `kernels::vit_attn`, on
//! this machine's device. The clauses:
//!
//! - `accuracy`: the output of every case (n from 1 to 3520, head 72 and 64,
//!   three spreads of the scores) against the exact attention of its f16 inputs
//!   in f64, within the f16 rounding bound the oracle derives; the rows of a
//!   long case are a sample that holds every block edge.
//! - `bounds`: a launch writes the rows' values and nothing else (the gaps
//!   between rows, the rows past n and the words before the window hold their
//!   sentinel), and reads nothing else (the gaps of its inputs and the rows past
//!   n are NaN, so a read of one poisons the output).
//! - `layout`: the fused projection's rows and three separate buffers, at
//!   different offsets and strides, give the same bits.
//! - `nonfinite`: a NaN key or value row makes every output of its head NaN and
//!   leaves the other heads within the bound.
//! - `refusals`: every launch the kernel does not take is refused by name and
//!   writes nothing.
//! - `twin`: the kernel file compiled at run time (the text the mutants edit)
//!   gives the shipped library's bits.
//!
//! `--mutant NAME` runs the clause the mutant is aimed at on the kernel file
//! with the mutant's edit; `--mutants-all` runs each in a child and requires it
//! red. `--only CLAUSE` runs one clause, `--list` prints the clause names.

use std::process::{Command, ExitCode};

use bloomery_device::conformance::{Clause, Report, Verdict, expect_range, why};
use bloomery_device::{Buffer, Device, DeviceError, Elems, FaultWord};
use bloomery_metal::MetalStream;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::encode::ComputeEncoder;
use bloomery_metal::instance::HOST;
use bloomery_metal::kernels::vit_attn::{VitAttn, VitAttnParams};
use bloomery_metal::library::Library;
use gguf::quant::half_to_f32;

#[path = "../shared/vit_attn_oracle.rs"]
mod oracle;

use oracle::{Rows, Spread};

/// The kernel file: the text the mutants edit and the twin clause compiles.
const KERNEL: &str = include_str!("../../../kernels/vit_attn.metal");

/// What an output element holds before the launch: a NaN no result is.
const SENTINEL: u16 = 0x7e5a;

/// What an input gap or tail holds: a NaN that poisons any sum it enters.
const POISON: u16 = 0x7e00;

/// Rows of poison after the last row of an input, and of sentinel after the last
/// row of the output: more than a row block and a key tile hold, so a launch that
/// runs past `n` by either lands in them.
const TAIL_ROWS: usize = 72;

/// Heads of the tower's cases.
const HEADS: usize = 16;

/// The cases of the accuracy clause: patch count, spread, head dimension.
const CASES: &[(usize, Spread, usize)] = &[
    (1, Spread::Typical, 72),
    (4, Spread::Typical, 72),
    (33, Spread::Typical, 72),
    (100, Spread::Typical, 72),
    (100, Spread::Flat, 72),
    (100, Spread::Peaked, 72),
    (960, Spread::Typical, 72),
    (1040, Spread::Typical, 72),
    (1040, Spread::Peaked, 72),
    (3520, Spread::Typical, 72),
    (100, Spread::Typical, 64),
    (1040, Spread::Typical, 64),
];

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
    ) -> Result<(), String> {
        let mut recording = self.stream.begin().map_err(why)?;
        let result = {
            let mut encoder = recording.compute_encoder().map_err(why)?;
            let result = encode(&mut encoder);
            encoder.end();
            result
        };
        self.stream.submit(recording).map_err(why)?;
        result.map_err(why)
    }
}

/// The two entries the gate launches: the tower's head and Inkling 2's.
struct Pair {
    h72: VitAttn,
    h64: VitAttn,
}

impl Pair {
    fn of(library: &Library) -> Result<Self, String> {
        Ok(Self {
            h72: VitAttn::new(library, 72).map_err(why)?,
            h64: VitAttn::new(library, 64).map_err(why)?,
        })
    }

    fn head(&self, head: usize) -> &VitAttn {
        if head == 64 { &self.h64 } else { &self.h72 }
    }
}

/// Where a launch's inputs lie: the fused projection (`q | k | v` in a row, then
/// `gap` poisoned elements) or three buffers (a row, then `gap`), the first row
/// `at` elements into its buffer.
#[derive(Clone, Copy)]
enum Place {
    Fused { gap: usize, at: usize },
    Separate { gap: usize, at: usize },
}

/// A launch's whole output buffer, and where its rows are.
struct Ended {
    bits: Vec<u16>,
    at: usize,
    stride: usize,
    n: usize,
    width: usize,
}

impl Ended {
    /// The rows' values, row by row.
    fn rows(&self) -> impl Iterator<Item = &[u16]> {
        (0..self.n).map(|r| &self.bits[self.at + r * self.stride..][..self.width])
    }

    /// Every element outside the rows is the sentinel, and none inside it.
    fn untouched(&self) -> Result<(), String> {
        for (i, bits) in self.bits.iter().enumerate() {
            let inside = i >= self.at
                && (i - self.at) / self.stride < self.n
                && (i - self.at) % self.stride < self.width;
            if inside && *bits == SENTINEL {
                return Err(format!(
                    "n={} element {i} (row {} value {}) was not written",
                    self.n,
                    (i - self.at) / self.stride,
                    (i - self.at) % self.stride
                ));
            }
            if !inside && *bits != SENTINEL {
                return Err(format!(
                    "n={} element {i} outside the rows holds {bits:#06x}: a launch wrote past its rows",
                    self.n
                ));
            }
        }
        Ok(())
    }
}

/// `rows` laid per `place`, launched on `kernel`, with the output rows `out_gap`
/// apart beyond the row and `out_at` elements into the buffer.
fn launch(
    h: &Harness<'_>,
    kernel: &VitAttn,
    rows: &Rows,
    place: Place,
    out_gap: usize,
    out_at: usize,
) -> Result<Ended, String> {
    let (device, stream) = (h.device, h.stream);
    let (n, heads, width) = (rows.n, rows.heads, rows.width());
    let (stride, at, fused) = match place {
        Place::Fused { gap, at } => (3 * width + gap, at, true),
        Place::Separate { gap, at } => (width + gap, at, false),
    };
    let extent = (n - 1) * stride + width;
    let host = |parts: &[(usize, &[u16])]| -> Vec<u16> {
        let mut host = vec![POISON; at + (n + TAIL_ROWS) * stride];
        for r in 0..n {
            for (col, src) in parts {
                host[at + r * stride + col..][..width].copy_from_slice(&src[r * width..][..width]);
            }
        }
        host
    };
    let out_stride = width + out_gap;
    let out_extent = (n - 1) * out_stride + width;
    let mut out = device
        .upload(
            stream,
            &vec![SENTINEL; out_at + (n + TAIL_ROWS) * out_stride],
        )
        .map_err(why)?;
    let scale = 1.0 / (rows.head as f32).sqrt();
    if fused {
        let qkv = device
            .upload(
                stream,
                &host(&[(0, &rows.q), (width, &rows.k), (2 * width, &rows.v)]),
            )
            .map_err(why)?;
        h.encode(|encoder| {
            kernel.launch(
                encoder,
                VitAttnParams {
                    heads,
                    n,
                    q: qkv.window(Elems(at), Elems(extent))?,
                    k: qkv.window(Elems(at + width), Elems(extent))?,
                    v: qkv.window(Elems(at + 2 * width), Elems(extent))?,
                    stride,
                    out: out.window_mut(Elems(out_at), Elems(out_extent))?,
                    out_stride,
                    scale,
                },
            )
        })?;
    } else {
        let q = device.upload(stream, &host(&[(0, &rows.q)])).map_err(why)?;
        let k = device.upload(stream, &host(&[(0, &rows.k)])).map_err(why)?;
        let v = device.upload(stream, &host(&[(0, &rows.v)])).map_err(why)?;
        h.encode(|encoder| {
            kernel.launch(
                encoder,
                VitAttnParams {
                    heads,
                    n,
                    q: q.window(Elems(at), Elems(extent))?,
                    k: k.window(Elems(at), Elems(extent))?,
                    v: v.window(Elems(at), Elems(extent))?,
                    stride,
                    out: out.window_mut(Elems(out_at), Elems(out_extent))?,
                    out_stride,
                    scale,
                },
            )
        })?;
    }
    let mut bits = vec![0u16; out_at + (n + TAIL_ROWS) * out_stride];
    device
        .read(stream, out.whole().map_err(why)?, &mut bits)
        .map_err(why)?;
    if let Some(fault) = device.fault_word().read(stream).map_err(why)? {
        return Err(format!("the launch raised {fault}"));
    }
    Ok(Ended {
        bits,
        at: out_at,
        stride: out_stride,
        n,
        width,
    })
}

/// Every case against the exact attention.
fn accuracy(h: &Harness<'_>, kernels: &Pair) -> Clause {
    let mut worst = 0f64;
    let mut max_abs = 0f64;
    let mut values = 0usize;
    for (case, &(n, spread, head)) in CASES.iter().enumerate() {
        let rows = Rows::draw(n, HEADS, head, spread, case as u64);
        let sample = oracle::sample_rows(n);
        let exact = oracle::exact(&rows, &sample);
        let ended = launch(
            h,
            kernels.head(head),
            &rows,
            Place::Fused { gap: 8, at: 16 },
            8,
            4,
        )?;
        ended.untouched()?;
        let all: Vec<usize> = (0..HEADS).collect();
        let fit = oracle::fit(
            &rows,
            &sample,
            &exact,
            &ended.bits[ended.at..],
            ended.stride,
            &all,
        )
        .map_err(|e| format!("head {head} {}: {e}", spread.name()))?;
        if fit.worst > 1.0 {
            return Err(format!(
                "head {head} n={n} {}: row {} head {} value {} is {:.2} times the f16 bound off the exact attention (largest error {:.3e})",
                spread.name(),
                fit.at.0,
                fit.at.1,
                fit.at.2,
                fit.worst,
                fit.max_abs
            ));
        }
        worst = worst.max(fit.worst);
        max_abs = max_abs.max(fit.max_abs);
        values += fit.values;
    }
    Ok(Verdict::Noted(format!(
        "{} cases, {values} values within the f16 bound, the worst at {worst:.3} of it (largest error {max_abs:.2e})",
        CASES.len()
    )))
}

/// A launch writes its rows and nothing else, and reads nothing else.
fn bounds(h: &Harness<'_>, kernels: &Pair) -> Clause {
    let cases = [(1, 72), (5, 72), (33, 72), (100, 64), (1040, 72)];
    for (case, &(n, head)) in cases.iter().enumerate() {
        let rows = Rows::draw(n, 2, head, Spread::Typical, 100 + case as u64);
        for place in [
            Place::Separate { gap: 8, at: 8 },
            Place::Fused { gap: 0, at: 0 },
        ] {
            let ended = launch(h, kernels.head(head), &rows, place, 2, 2)?;
            ended.untouched()?;
            for (r, row) in ended.rows().enumerate() {
                if let Some(d) = row.iter().position(|b| !half_to_f32(*b).is_finite()) {
                    return Err(format!(
                        "head {head} n={n} row {r} value {d} is not finite: a poisoned gap or tail row was read"
                    ));
                }
            }
        }
    }
    Ok(Verdict::Noted(format!(
        "{} sizes, two layouts each: only the rows written, nothing poisoned read",
        cases.len()
    )))
}

/// The layouts give the same bits.
fn layout(h: &Harness<'_>, kernels: &Pair) -> Clause {
    for &(n, head) in &[(100, 72), (1040, 72), (100, 64)] {
        let rows = Rows::draw(n, 4, head, Spread::Typical, 200 + n as u64);
        let a = launch(
            h,
            kernels.head(head),
            &rows,
            Place::Fused { gap: 0, at: 0 },
            0,
            0,
        )?;
        let b = launch(
            h,
            kernels.head(head),
            &rows,
            Place::Separate { gap: 16, at: 24 },
            8,
            6,
        )?;
        for (r, (x, y)) in a.rows().zip(b.rows()).enumerate() {
            if x != y {
                let d = x.iter().zip(y).position(|(p, q)| p != q).unwrap_or(0);
                return Err(format!(
                    "head {head} n={n} row {r} value {d}: fused {:#06x}, separate {:#06x}",
                    x[d], y[d]
                ));
            }
        }
    }
    Ok(Verdict::Noted(
        "fused and separate layouts, at other offsets and strides, are bit-equal".to_string(),
    ))
}

/// A NaN key or value row of one head makes that head's every output NaN; the
/// other heads are the exact attention within the bound.
fn nonfinite(h: &Harness<'_>, kernels: &Pair) -> Clause {
    let (n, heads, head) = (100, 4, 72);
    let clean = Rows::draw(n, heads, head, Spread::Typical, 300);
    let sample = oracle::sample_rows(n);
    let exact = oracle::exact(&clean, &sample);
    let mut rows = Rows {
        n,
        heads,
        head,
        q: clean.q.clone(),
        k: clean.k.clone(),
        v: clean.v.clone(),
    };
    let width = rows.width();
    let nan = POISON;
    // Key 17 of head 1 and value 50 of head 2.
    rows.k[17 * width + head..][..head].fill(nan);
    rows.v[50 * width + 2 * head..][..head].fill(nan);
    let ended = launch(
        h,
        kernels.head(head),
        &rows,
        Place::Fused { gap: 0, at: 0 },
        0,
        0,
    )?;
    ended.untouched()?;
    for (r, row) in ended.rows().enumerate() {
        for poisoned in [1usize, 2] {
            for d in 0..head {
                let got = half_to_f32(row[poisoned * head + d]);
                if !got.is_nan() {
                    return Err(format!(
                        "row {r} head {poisoned} value {d} is {got}, not NaN, with a NaN {} row in the head",
                        if poisoned == 1 { "key" } else { "value" }
                    ));
                }
            }
        }
    }
    let fit = oracle::fit(&clean, &sample, &exact, &ended.bits, ended.stride, &[0, 3])?;
    if fit.worst > 1.0 {
        return Err(format!(
            "the clean heads are {:.2} times the f16 bound off the exact attention beside poisoned ones",
            fit.worst
        ));
    }
    Ok(Verdict::Noted(
        "a NaN key row and a NaN value row each make their head's outputs NaN, the other heads exact"
            .to_string(),
    ))
}

/// One refusal case: the well-formed launch (2 heads of 72, 40 rows, three
/// buffers at stride 144) with one thing changed.
struct Case {
    what: &'static str,
    needle: &'static str,
    n: usize,
    heads: usize,
    scale: f32,
    stride: usize,
    out_stride: usize,
    /// Elements the q window is short of its extent.
    q_short: usize,
    /// Where the k window starts, in elements.
    k_at: usize,
    /// Where the out window starts, in elements.
    out_at: usize,
}

const WELL_FORMED: Case = Case {
    what: "",
    needle: "",
    n: 40,
    heads: 2,
    scale: 0.118,
    stride: 144,
    out_stride: 144,
    q_short: 0,
    k_at: 0,
    out_at: 0,
};

/// Every launch the kernel does not take is refused by name and writes nothing.
fn refusals(h: &Harness<'_>, kernels: &Pair) -> Clause {
    let (device, stream) = (h.device, h.stream);
    let rows = 40 + TAIL_ROWS;
    let q = device
        .upload(stream, &vec![POISON; rows * 160 + 16])
        .map_err(why)?;
    let k = device
        .upload(stream, &vec![POISON; rows * 160 + 16])
        .map_err(why)?;
    let v = device
        .upload(stream, &vec![POISON; rows * 160 + 16])
        .map_err(why)?;
    let c = WELL_FORMED;
    let cases = [
        Case {
            what: "no rows",
            needle: "is empty",
            n: 0,
            ..c
        },
        Case {
            what: "no heads",
            needle: "is empty",
            heads: 0,
            ..c
        },
        Case {
            what: "a zero scale",
            needle: "not finite and positive",
            scale: 0.0,
            ..c
        },
        Case {
            what: "a negative scale",
            needle: "not finite and positive",
            scale: -0.1,
            ..c
        },
        Case {
            what: "a NaN scale",
            needle: "not finite and positive",
            scale: f32::NAN,
            ..c
        },
        Case {
            what: "a stride of 140",
            needle: "16-byte words",
            stride: 140,
            ..c
        },
        Case {
            what: "a stride shorter than the row",
            needle: "shorter than the row",
            stride: 136,
            ..c
        },
        Case {
            what: "an odd output stride",
            needle: "32-bit words of halves",
            out_stride: 145,
            ..c
        },
        Case {
            what: "an output stride shorter than the row",
            needle: "shorter than the row",
            out_stride: 142,
            ..c
        },
        Case {
            what: "a q window one value short",
            needle: "q window holds",
            q_short: 1,
            ..c
        },
        Case {
            what: "a k window at the third value",
            needle: "not 16-byte aligned",
            k_at: 2,
            ..c
        },
        Case {
            what: "an out window at the second value",
            needle: "32-bit words",
            out_at: 1,
            ..c
        },
    ];
    for case in &cases {
        let mut out = device
            .upload(stream, &vec![SENTINEL; rows * 160 + 16])
            .map_err(why)?;
        let width = case.heads * 72;
        let extent = case.n.saturating_sub(1) * case.stride + width;
        let result = h.encode(|encoder| {
            kernels.h72.launch(
                encoder,
                VitAttnParams {
                    heads: case.heads,
                    n: case.n,
                    q: q.window(Elems(0), Elems(extent - case.q_short))?,
                    k: k.window(Elems(case.k_at), Elems(extent))?,
                    v: v.window(Elems(0), Elems(extent))?,
                    stride: case.stride,
                    out: out.window_mut(
                        Elems(case.out_at),
                        Elems(case.n.saturating_sub(1) * case.out_stride + width),
                    )?,
                    out_stride: case.out_stride,
                    scale: case.scale,
                },
            )
        });
        refused(result, case)?;
        let mut back = vec![0u16; rows * 160 + 16];
        device
            .read(stream, out.whole().map_err(why)?, &mut back)
            .map_err(why)?;
        if back.iter().any(|b| *b != SENTINEL) {
            return Err(format!("{}: a refused launch wrote its output", case.what));
        }
    }
    let library_refusal = expect_range(
        VitAttn::new(device.library(), 80).map(|_| ()),
        "vision attention",
        "no kernel for a head",
    );
    library_refusal.map_err(|e| format!("a head of 80: {e}"))?;
    Ok(Verdict::Noted(format!(
        "{} launches and a head of 80 refused by name, nothing written",
        cases.len()
    )))
}

/// The launch's refusal is the kernel's, and names the case's needle.
fn refused(result: Result<(), String>, case: &Case) -> Result<(), String> {
    match result {
        Ok(()) => Err(format!("{}: the launch was accepted", case.what)),
        Err(e) if e.contains("vision attention") && e.contains(case.needle) => Ok(()),
        Err(e) => Err(format!(
            "{}: the refusal does not name {:?}: {e}",
            case.what, case.needle
        )),
    }
}

/// The twin: the kernel file compiled at run time gives the shipped bits.
fn twin(h: &Harness<'_>, shipped: &Pair, text: &Pair) -> Clause {
    for &(n, head) in &[(100, 72), (1040, 72), (100, 64)] {
        let rows = Rows::draw(n, 4, head, Spread::Typical, 400 + n as u64);
        let place = Place::Fused { gap: 0, at: 0 };
        let a = launch(h, shipped.head(head), &rows, place, 0, 0)?;
        let b = launch(h, text.head(head), &rows, place, 0, 0)?;
        if a.bits != b.bits {
            return Err(format!(
                "head {head} n={n}: the run-time compile of the kernel file is not the shipped library's bits"
            ));
        }
    }
    Ok(Verdict::Noted(
        "the kernel file compiled at run time is the shipped library's bits".to_string(),
    ))
}

/// A defect and the clause that must be red on it.
struct Mutant {
    name: &'static str,
    clause: &'static str,
    why: &'static str,
    /// `(find, replace, occurrences of find)`, applied in order.
    edits: &'static [(&'static str, &'static str, usize)],
}

const MUTANTS: &[Mutant] = &[
    Mutant {
        name: "key_mask_off",
        clause: "accuracy",
        why: "every key of a ragged last tile counts: zero keys weigh in",
        edits: &[(
            "live[j] = k0 + (j / 2u) * 8u + fn + (j % 2u) < n;",
            "live[j] = true;",
            1,
        )],
    },
    Mutant {
        name: "ragged_tile_dropped",
        clause: "accuracy",
        why: "the tile count rounds down: a last tile of fewer than KT keys is never read",
        edits: &[(
            "const uint tiles = (n + KT - 1u) / KT;",
            "const uint tiles = n / KT;",
            1,
        )],
    },
    Mutant {
        name: "last_tile_dropped",
        clause: "accuracy",
        why: "the last tile is never read",
        edits: &[(
            "const uint tiles = (n + KT - 1u) / KT;",
            "const uint tiles = (n + KT - 1u) / KT - 1u;",
            1,
        )],
    },
    Mutant {
        name: "scale_doubled",
        clause: "accuracy",
        why: "the score is scaled twice",
        edits: &[(
            "const float scale = args.scale_log2e;",
            "const float scale = args.scale_log2e * 2.0f;",
            1,
        )],
    },
    Mutant {
        name: "rescale_dropped",
        clause: "accuracy",
        why: "the accumulators are not rescaled when the maximum moves",
        edits: &[(
            "acc[rf][c].thread_elements()[0] *= factor;",
            "acc[rf][c].thread_elements()[0] *= 1.0f;",
            1,
        )],
    },
    Mutant {
        name: "sum_not_carried",
        clause: "accuracy",
        why: "the weight sum restarts every tile",
        edits: &[(
            "run_l[rf] = fma(run_l[rf], factor, weights);",
            "run_l[rf] = weights;",
            1,
        )],
    },
    Mutant {
        name: "not_normalized",
        clause: "accuracy",
        why: "the output is not divided by the weight sum",
        edits: &[("const float inv = 1.0f / l;", "const float inv = 1.0f;", 1)],
    },
    Mutant {
        name: "sum_one_shuffle",
        clause: "accuracy",
        why: "a row's weight sum misses the lanes of the second column pair",
        edits: &[("l += simd_shuffle_xor(l, ushort(8));", "l += 0.0f;", 1)],
    },
    Mutant {
        name: "max_one_shuffle",
        clause: "accuracy",
        why: "the lanes of a row take different maxima",
        edits: &[(
            "tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));",
            "tile_max = tile_max + 0.0f;",
            1,
        )],
    },
    Mutant {
        name: "key_not_transposed",
        clause: "accuracy",
        why: "the score reads the key tile untransposed",
        edits: &[("ulong2(0, 0), true);", "ulong2(0, 0), false);", 1)],
    },
    Mutant {
        name: "max_not_subtracted",
        clause: "accuracy",
        why: "the weight is exp2 of the scaled score, not of its distance from the maximum",
        edits: &[(
            "fast::exp2(fma(raw[j], scale, bias))",
            "fast::exp2(raw[j] * scale)",
            1,
        )],
    },
    Mutant {
        name: "stores_past_n",
        clause: "bounds",
        why: "the rows past n store their values",
        edits: &[(
            "if (row < n) {\n            const float inv",
            "if (true) {\n            const float inv",
            1,
        )],
    },
    Mutant {
        name: "keys_past_n_loaded",
        clause: "bounds",
        why: "the keys past n are read from memory, not zero-filled",
        edits: &[("if (key < n) {", "if (true) {", 1)],
    },
];

/// `KERNEL` with the mutant's edits, each find text required the number of times
/// it names.
fn mutated(mutant: &Mutant) -> Result<String, String> {
    let mut text = KERNEL.to_string();
    for (find, replace, count) in mutant.edits {
        let found = text.matches(find).count();
        if found != *count {
            return Err(format!(
                "mutant {}: {find:?} occurs {found} times, not {count}",
                mutant.name
            ));
        }
        text = text.replace(find, replace);
    }
    Ok(text)
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).map(String::as_str)
}

/// Each mutant in a child of this gate, which must end red on its clause.
fn mutants_all() -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            println!("gate_metal_vit_attn --mutants-all: FAIL (the gate's own path: {e})");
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
            "gate_metal_vit_attn --mutants-all: PASS ({} mutants, each red on its clause)",
            MUTANTS.len()
        );
        ExitCode::SUCCESS
    } else {
        println!(
            "gate_metal_vit_attn --mutants-all: FAIL (not red: {})",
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
                println!("gate_metal_vit_attn: no mutant named {name}");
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
    let shipped = match Pair::of(device.library()) {
        Ok(p) => p,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let text_library = |text: &str| -> Result<(Library, Pair), String> {
        let library = Library::from_source_text(&device, text).map_err(why)?;
        let pair = Pair::of(&library)?;
        Ok((library, pair))
    };
    let edited = match mutant {
        Some(m) => match mutated(m).and_then(|text| text_library(&text)) {
            Ok(built) => Some(built),
            Err(e) => {
                println!("gate_metal_vit_attn: the mutant does not build: {e}");
                return ExitCode::from(64);
            }
        },
        None => None,
    };
    let only = flag(&args, "--only").or(mutant.map(|m| m.clause));
    let plain = if only.is_none_or(|o| o == "twin") {
        match text_library(KERNEL) {
            Ok(built) => Some(built),
            Err(e) => {
                println!("clause twin: FAIL (the kernel file does not build: {e})");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };
    let under_test = edited.as_ref().map_or(&shipped, |(_, pair)| pair);
    let info = device.info();
    if let Ok(info) = &info {
        println!("device: {}", info.name);
    }
    if let Some(m) = mutant {
        println!("mutant: {} ({})", m.name, m.why);
    }
    type Run<'a> = Box<dyn Fn() -> Clause + 'a>;
    let clauses: Vec<(&'static str, Run<'_>)> = vec![
        ("accuracy", Box::new(|| accuracy(&h, under_test))),
        ("bounds", Box::new(|| bounds(&h, under_test))),
        ("layout", Box::new(|| layout(&h, under_test))),
        ("nonfinite", Box::new(|| nonfinite(&h, under_test))),
        ("refusals", Box::new(|| refusals(&h, under_test))),
        (
            "twin",
            Box::new(|| match &plain {
                Some((_, pair)) => twin(&h, &shipped, pair),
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
        println!("gate_metal_vit_attn: no clause named {name}");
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
    report.finish(&format!("gate_metal_vit_attn{scope}"))
}
