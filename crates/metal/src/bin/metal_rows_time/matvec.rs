//! The M-row mat-vec's arms (`--matvec`): the M-row launch at M = 1, 2, 3,
//! 4, 6 and 8 against the one-row launch once a row, behind a flush.
//!
//! The method is the Inkling 2 investigation's (`macink/out/probe2-matvec.tsv`):
//! a timed command buffer holds the arm alone and follows a flush buffer on
//! the queue, so the weights are in no cache when the arm starts; the arm's
//! time is its buffer's own GPU interval. Every buffer waits for the one
//! before it through the stream's boundary event and signals it at its end
//! (a token recording, submitted signalled): the resources are untracked, so
//! the queue's order alone does not keep two buffers' dispatches apart, and
//! a buffer committed behind another may start while that one still runs.
//! The base line says where each timed buffer started against its flush's
//! end (`gap_us_*`, `gap_negative`): a negative gap is a buffer that did not
//! wait, and its interval is not its own. The flush is
//! a dispatch that reads `--flush-mb` (256: several times every cache) of a
//! buffer no arm binds. An empty dispatch at the shape's grid is timed the
//! same way beside the arms: its median interval is a dispatch's fixed cost,
//! which every figure takes off. The arms of a rep follow one another, their
//! order turning a place a rep, and a figure is the median over
//! `--matvec-reps` reps (20) after [`WARM`] reps that are not kept. The
//! buffers are encoded and committed in chunks, so the GPU runs on under the
//! host's encoding of the chunk after them.
//!
//! The shapes come from the command line (`--matvec`), each
//! `quant:rows:cols`, or `quant:rows:cols:seg+seg...` for the segmented
//! entries; no model file is opened. The entries are `resid` (the plain
//! residual mat-vec: `y[m, r] += W[r, :] . x[m, :]`), `segnorm` (the
//! segmented mat-vec with the norm on the load) and `segscaled` (the
//! segmented mat-vec over rows a join already normed, M scale words). At one
//! row the two arms are the same launch, the 1-row kernel's.
//!
//! A number this prints is this machine's, from no timing lease, and is not a
//! published result. Rows are tab-separated.

use std::mem;
use std::time::Duration;

use bloomery_device::conformance::why;
use bloomery_device::{Buffer, Device, DeviceError, Elems, FaultWord, Stream};
use bloomery_metal::buffer::MetalBuffer;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::encode::{Binding, Bindings, ComputeEncoder};
use bloomery_metal::fault::MetalFaultWord;
use bloomery_metal::kernels::{
    Kernels, LoadNorm, MAX_SEGMENTS, MROWS, MatvecMParams, MatvecParams, Mode, Quant, SegMParams,
    SegParams, Segment,
};
use bloomery_metal::library::{Library, Pipeline};
use bloomery_metal::stream::{GpuStamps, MetalStream, Recording, Signalled};

use super::MatvecRun;
use super::gpu_time::{median, percentile};
use super::oracle::activations;
use super::synthetic;

/// The flush and the empty dispatch, compiled beside the engine's library
/// from this text alone.
const FLUSH_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
// A buffer read whole by one dispatch: a thread reads `iters` uint4 at the
// stride of its threadgroup's threads.
kernel void rows_flush(device uint4 *data [[buffer(0)]],
                       constant uint2 &dims [[buffer(1)]],
                       uint gid [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    uint iters = dims.x;
    uint threads = dims.y;
    device const uint4 *base = data + (ulong)gid * (ulong)iters * threads;
    uint4 acc = uint4(0u);
    for (uint i = 0; i < iters; i++) {
        acc ^= base[i * threads + tid];
    }
    // The read must stay: the store is on a match no word of the buffer makes.
    if (acc.x == 0xdeadbeefu && acc.y == 0x13572468u && acc.z == 0x2468ace0u && acc.w == 0x0badf00du) {
        *(device uint4 *)data = acc;
    }
}
// A dispatch that does nothing: the launch's own cost.
kernel void rows_empty() {}
"#;

/// The flush's threadgroup: its threads, and the `uint4` a thread reads.
const FLUSH_THREADS: usize = 256;
const FLUSH_ITERS: usize = 8;

/// The norm's epsilon the normed entries take.
const EPS: f32 = 1e-6;

/// The layer a raise is recorded in.
const LAYER: u32 = 3;

/// The reps before the first kept one.
const WARM: usize = 3;

/// How long the host waits for one buffer's stamps.
const WAIT: Duration = Duration::from_secs(60);

/// The bytes of the flush buffer's fill, written at a time.
const FILL_BYTES: usize = 4 << 20;

/// A shape on the command line: `quant:rows:cols`, or `quant:rows:cols:seg+seg...`
/// for the segmented entries.
#[derive(Clone)]
pub struct MatvecShape {
    /// The weight type: one the M-row family holds.
    pub quant: Quant,
    /// The output rows: the segments' sum.
    pub rows: usize,
    /// The input columns, a multiple of the type's block values.
    pub cols: usize,
    /// The segments' rows; one segment of every row when none were named.
    pub segs: Vec<usize>,
}

impl MatvecShape {
    /// The shape `spec` names, or why it names none.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let bad = |what: &str| format!("{spec:?}: {what}");
        let mut fields = spec.split(':');
        let quant = match fields.next() {
            Some("a4") => Quant::A4,
            Some("a8") => Quant::A8,
            Some("q8_0") => Quant::Q8_0,
            _ => return Err(bad("the weight type is a4, a8 or q8_0")),
        };
        let rows: usize = fields
            .next()
            .ok_or_else(|| bad("no row count"))?
            .parse()
            .map_err(|_| bad("the row count is a whole number"))?;
        let cols: usize = fields
            .next()
            .ok_or_else(|| bad("no column count"))?
            .parse()
            .map_err(|_| bad("the column count is a whole number"))?;
        let segs = match fields.next() {
            None | Some("") => vec![rows],
            Some(list) => list
                .split('+')
                .map(|tok| {
                    tok.trim()
                        .parse::<usize>()
                        .map_err(|_| bad("the segments are + -separated row counts"))
                })
                .collect::<Result<Vec<_>, _>>()?,
        };
        if fields.next().is_some() {
            return Err(bad("at most four fields: quant:rows:cols[:seg+seg...]"));
        }
        if rows == 0 || cols == 0 {
            return Err(bad("an empty shape"));
        }
        if segs.contains(&0) {
            return Err(bad("a segment has no rows"));
        }
        if segs.iter().sum::<usize>() != rows {
            return Err(bad("the segments' rows do not sum to the row count"));
        }
        if !cols.is_multiple_of(quant.values_per_block()) {
            return Err(bad(&format!(
                "{cols} columns are not whole blocks of {}",
                quant.values_per_block()
            )));
        }
        Ok(Self {
            quant,
            rows,
            cols,
            segs,
        })
    }

    /// The segments as the segmented launches take them.
    fn segments(&self) -> Vec<Segment> {
        let blocks_per_row = self.cols / self.quant.values_per_block();
        let mut weight_blocks = 0;
        let mut out_offset = 0;
        self.segs
            .iter()
            .map(|&rows| {
                let segment = Segment {
                    cols: self.cols,
                    rows,
                    weight_blocks,
                    out_offset,
                };
                weight_blocks += rows * blocks_per_row;
                out_offset += rows;
                segment
            })
            .collect()
    }

    /// The shape as the command line names it.
    fn name(&self) -> String {
        let segs: Vec<String> = self.segs.iter().map(ToString::to_string).collect();
        format!(
            "{}:{}x{}:{}",
            self.quant.name(),
            self.rows,
            self.cols,
            segs.join("+")
        )
    }

    /// The weights' bytes: the rows' blocks.
    fn weight_bytes(&self) -> usize {
        self.rows * (self.cols / self.quant.values_per_block()) * self.quant.block_bytes()
    }
}

/// An entry of the family the arms time.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Entry {
    /// The plain residual mat-vec.
    Resid,
    /// The segmented mat-vec, the norm on the load.
    SegNorm,
    /// The segmented mat-vec over rows a join already normed.
    SegScaled,
}

impl Entry {
    /// The entry `name` names, or why it names none.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "resid" => Ok(Self::Resid),
            "segnorm" => Ok(Self::SegNorm),
            "segscaled" => Ok(Self::SegScaled),
            other => Err(format!("{other:?} is no entry (resid, segnorm, segscaled)")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Resid => "resid",
            Self::SegNorm => "segnorm",
            Self::SegScaled => "segscaled",
        }
    }
}

/// One timed arm: an entry at a shape over `m` rows, the M-row launch or the
/// one-row launch once a row.
#[derive(Clone, Copy)]
struct Arm {
    shape: usize,
    entry: Entry,
    m: usize,
    one_row: bool,
}

/// The tensors of a shape: synthetic weights, and activations, residuals, a
/// gain and scale words for the most rows an arm takes.
struct Tensors {
    weights: MetalBuffer<u8>,
    x: MetalBuffer<f32>,
    y: MetalBuffer<f32>,
    gain: MetalBuffer<f32>,
    scale: MetalBuffer<f32>,
}

/// What a timed buffer holds: arm `usize`, or the empty dispatch at shape
/// `usize`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Timed {
    Arm(usize),
    Empty(usize),
}

/// The arms of `run` on `device`, each printed as it is timed.
pub fn arms(run: &MatvecRun, device: &MetalDevice, kernels: &Kernels) -> Result<(), String> {
    let stream = device.stream();
    let library = Library::from_source_text(device, FLUSH_SOURCE).map_err(why)?;
    let flush_pipeline = library.pipeline("rows_flush").map_err(why)?;
    let empty_pipeline = library.pipeline("rows_empty").map_err(why)?;
    let flush_buffer = flush_buffer(device, stream, run.flush_mb).map_err(why)?;
    for shape in &run.shapes {
        if run.entries.iter().any(|e| *e != Entry::Resid) && shape.segs.len() > MAX_SEGMENTS {
            return Err(format!(
                "{}: {} segments, a dispatch runs at most {MAX_SEGMENTS}",
                shape.name(),
                shape.segs.len()
            ));
        }
    }
    let mut tensors = Vec::with_capacity(run.shapes.len());
    for (at, shape) in run.shapes.iter().enumerate() {
        tensors.push(tensors_of(device, stream, shape, at).map_err(why)?);
    }
    device.fault_word().clear(stream).map_err(why)?;
    let mut arms: Vec<Arm> = Vec::new();
    for shape in 0..run.shapes.len() {
        for entry in &run.entries {
            for &m in &run.ms {
                // At one row both arms are the one-row launch.
                for one_row in [false, true] {
                    if one_row && m == 1 {
                        continue;
                    }
                    arms.push(Arm {
                        shape,
                        entry: *entry,
                        m,
                        one_row,
                    });
                }
            }
        }
    }
    let ms: Vec<String> = run.ms.iter().map(ToString::to_string).collect();
    let entries: Vec<&str> = run.entries.iter().map(|e| e.name()).collect();
    println!(
        "matvec_info\tmethod=flush-then-buffer\treps={}\twarm={WARM}\tflush_mb={}\tms={}\tentries={}",
        run.reps,
        run.flush_mb,
        ms.join(","),
        entries.join(",")
    );

    // Buffer `k` of a rep: the arm, or the empty dispatch at the shape after the last arm.
    let timed_of = |k: usize| -> Timed {
        if k < arms.len() {
            Timed::Arm(k)
        } else {
            Timed::Empty(k - arms.len())
        }
    };
    let count = arms.len() + run.shapes.len();
    let mut samples = Samples::new(arms.len(), run.shapes.len());
    // The chunks committed and not collected, the oldest first.
    let mut waiting: Vec<Chunk> = Vec::new();
    for rep in 0..WARM + run.reps {
        let mut pairs: Vec<Pair> = Vec::new();
        let mut signalled: Vec<Signalled> = Vec::new();
        for timed in (0..count).map(|k| timed_of((k + rep) % count)) {
            if pairs.len() == CHUNK {
                commit(
                    stream,
                    mem::take(&mut pairs),
                    mem::take(&mut signalled),
                    rep,
                    &mut waiting,
                    &mut samples,
                )?;
            }
            let mut flush = chained(stream).map_err(why)?;
            {
                let mut encoder = flush.compute_encoder().map_err(why)?;
                encode_flush(&mut encoder, &flush_pipeline, &flush_buffer).map_err(why)?;
                encoder.end();
            }
            let flush_stamps = flush.stamps();
            signalled.push(stream.submit_signalled(flush).map_err(why)?);
            let mut buffer = chained(stream).map_err(why)?;
            {
                let mut encoder = buffer.compute_encoder().map_err(why)?;
                match timed {
                    Timed::Arm(k) => {
                        let arm = arms[k];
                        launch(
                            kernels,
                            &mut encoder,
                            arm,
                            &run.shapes[arm.shape],
                            &mut tensors[arm.shape],
                            device.fault_word(),
                        )
                        .map_err(why)?;
                    }
                    Timed::Empty(s) => {
                        encode_empty(&mut encoder, &empty_pipeline, kernels, &run.shapes[s])
                            .map_err(why)?;
                    }
                }
                encoder.end();
            }
            pairs.push(Pair {
                timed,
                flush: flush_stamps,
                buffer: buffer.stamps(),
            });
            signalled.push(stream.submit_signalled(buffer).map_err(why)?);
        }
        commit(stream, pairs, signalled, rep, &mut waiting, &mut samples)?;
    }
    for chunk in waiting.drain(..) {
        samples.collect(stream, chunk)?;
    }
    stream.sync().map_err(why)?;
    if let Some(fault) = device.fault_word().read(stream).map_err(why)? {
        return Err(format!("an arm raised {fault}"));
    }
    let flush_med = median(&samples.flushes);
    let empties: Vec<f64> = samples.per_empty.iter().map(|s| median(s)).collect();
    let all_empties: Vec<f64> = samples.per_empty.iter().flatten().copied().collect();
    println!(
        "matvec_base\tflush_us_median={:.1}\tflush_us_p10={:.1}\tflush_us_p90={:.1}\tflush_gbps={:.1}\tgap_us_median={:.2}\tgap_us_p10={:.2}\tgap_us_p90={:.2}\tgap_negative={}\tempty_us_median={:.2}\tempty_us_p10={:.2}\tempty_us_p90={:.2}",
        flush_med,
        percentile(&samples.flushes, 0.1),
        percentile(&samples.flushes, 0.9),
        run.flush_mb as f64 * 1_048_576.0 / (flush_med * 1e3),
        median(&samples.gaps),
        percentile(&samples.gaps, 0.1),
        percentile(&samples.gaps, 0.9),
        samples.gaps.iter().filter(|g| **g < 0.0).count(),
        median(&all_empties),
        percentile(&all_empties, 0.1),
        percentile(&all_empties, 0.9),
    );
    for (s, shape) in run.shapes.iter().enumerate() {
        println!(
            "matvec_empty\tshape={}\tus_median={:.2}\tus_p10={:.2}\tus_p90={:.2}",
            shape.name(),
            empties[s],
            percentile(&samples.per_empty[s], 0.1),
            percentile(&samples.per_empty[s], 0.9),
        );
    }
    // Each arm's figure: its median interval over its shape's empty median.
    let mut figures: Vec<f64> = Vec::with_capacity(arms.len());
    for (k, arm) in arms.iter().enumerate() {
        let shape = &run.shapes[arm.shape];
        let net: Vec<f64> = samples.per_arm[k]
            .iter()
            .map(|t| t - empties[arm.shape])
            .collect();
        let us = median(&net);
        figures.push(us);
        println!(
            "matvec\tentry={}\tshape={}\tm={}\tarm={}\tlaunches={}\tus={us:.2}\tus_min={:.2}\tus_p10={:.2}\tus_p90={:.2}\tgbps={:.1}",
            arm.entry.name(),
            shape.name(),
            arm.m,
            if arm.one_row { "one" } else { "mrow" },
            usize::from(arm.one_row) * arm.m,
            percentile(&net, 0.0),
            percentile(&net, 0.1),
            percentile(&net, 0.9),
            shape.weight_bytes() as f64 / us / 1e3,
        );
    }
    for (s, shape) in run.shapes.iter().enumerate() {
        for entry in &run.entries {
            let of = |m: usize, one_row: bool| -> Result<f64, String> {
                let k = arms
                    .iter()
                    .position(|a| {
                        a.shape == s && a.entry == *entry && a.m == m && a.one_row == one_row
                    })
                    .ok_or_else(|| format!("{} at M = {m} has no arm", shape.name()))?;
                Ok(figures[k])
            };
            let base = of(1, false)?;
            for &m in &run.ms {
                if m == 1 {
                    continue;
                }
                println!(
                    "matvec_ratio\tentry={}\tshape={}\tm={m}\tmrow_over_m1={:.3}\tone_over_m1={:.3}",
                    entry.name(),
                    shape.name(),
                    of(m, false)? / base,
                    of(m, true)? / base,
                );
            }
        }
    }
    Ok(())
}

/// The pairs a chunk holds: at most this many flushes, each followed by its
/// timed buffer, are encoded before the chunk is collected after.
const CHUNK: usize = 6;

/// The chunks committed and not collected while another is encoded.
const CHUNKS_AHEAD: usize = 2;

/// One place of a rep: the flush, then the timed buffer after it.
struct Pair {
    /// What the timed buffer holds.
    timed: Timed,
    /// The flush's stamps and the timed buffer's.
    flush: GpuStamps,
    buffer: GpuStamps,
}

/// The buffers of one chunk: a flush, then the timed buffer alone, for each
/// of its places, with what submits their signals.
struct Chunk {
    /// The rep the buffers were encoded in: a warm rep's samples are not kept.
    rep: usize,
    pairs: Vec<Pair>,
    /// The two signalled submits of each place, to settle once read.
    signalled: Vec<Signalled>,
}

/// The intervals read, in microseconds.
#[derive(Default)]
struct Samples {
    per_arm: Vec<Vec<f64>>,
    per_empty: Vec<Vec<f64>>,
    flushes: Vec<f64>,
    /// Each timed buffer's start less its flush's end: where it started.
    gaps: Vec<f64>,
}

impl Samples {
    /// Room for `arms` arms and `shapes` empty dispatches, no sample yet.
    fn new(arms: usize, shapes: usize) -> Self {
        Self {
            per_arm: vec![Vec::new(); arms],
            per_empty: vec![Vec::new(); shapes],
            flushes: Vec::new(),
            gaps: Vec::new(),
        }
    }

    /// Settle a chunk's submits and read its stamps: a kept rep's intervals
    /// go into their places, a warm rep's are only waited for.
    fn collect(&mut self, stream: &MetalStream, chunk: Chunk) -> Result<(), String> {
        for signalled in chunk.signalled {
            stream.settle(signalled).map_err(why)?;
        }
        for pair in chunk.pairs {
            let flush = pair.flush.times(WAIT).map_err(why)?;
            let buffer = pair.buffer.times(WAIT).map_err(why)?;
            if chunk.rep < WARM {
                continue;
            }
            self.flushes.push((flush.end - flush.start) * 1e6);
            self.gaps.push((buffer.start - flush.end) * 1e6);
            let us = (buffer.end - buffer.start) * 1e6;
            match pair.timed {
                Timed::Arm(k) => self.per_arm[k].push(us),
                Timed::Empty(s) => self.per_empty[s].push(us),
            }
        }
        Ok(())
    }
}

/// A recording whose buffer's first command waits for the last signalled
/// buffer's end: the place after the one before it, whatever the queue does.
fn chained(stream: &MetalStream) -> Result<Recording<'_>, DeviceError> {
    let (recording, _) = stream.begin()?.open_token_encoder()?.finish();
    Ok(recording)
}

/// Commit a chunk's buffers, the flush of each place before its timed
/// buffer, and hold its stamps with the chunks not collected yet. A queue
/// holds a bounded number of buffers that did not complete and blocks in the
/// next one's creation past it: a rep of 66 such buffers hung on this machine
/// and one of 44 ran. So the chunks in flight hold at most
/// `(CHUNKS_AHEAD + 1) * 2 * CHUNK` buffers, the oldest is collected once
/// [`CHUNKS_AHEAD`] are held, and the GPU runs on under the host's encoding
/// of the chunk after them: every buffer waits for the one before it.
fn commit(
    stream: &MetalStream,
    pairs: Vec<Pair>,
    signalled: Vec<Signalled>,
    rep: usize,
    waiting: &mut Vec<Chunk>,
    samples: &mut Samples,
) -> Result<(), String> {
    if waiting.len() == CHUNKS_AHEAD {
        samples.collect(stream, waiting.remove(0))?;
    }
    waiting.push(Chunk {
        rep,
        pairs,
        signalled,
    });
    Ok(())
}

/// The flush buffer: `mb` mebibytes no page of which is the zero page.
fn flush_buffer(
    device: &MetalDevice,
    stream: &MetalStream,
    mb: usize,
) -> Result<MetalBuffer<u8>, DeviceError> {
    let bytes = mb << 20;
    let mut buffer = device.zeroed::<u8>(stream, Elems(bytes))?;
    let fill: Vec<u8> = (0..FILL_BYTES)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    let mut at = 0;
    while at < bytes {
        let len = FILL_BYTES.min(bytes - at);
        device.write(
            stream,
            buffer.window_mut(Elems(at), Elems(len))?,
            &fill[..len],
        )?;
        at += len;
    }
    Ok(buffer)
}

/// The tensors of `shape`, seeded by its place `at`.
fn tensors_of(
    device: &MetalDevice,
    stream: &MetalStream,
    shape: &MatvecShape,
    at: usize,
) -> Result<Tensors, DeviceError> {
    let seed = 0x4D30 + at as u64;
    let weights = device.upload(
        stream,
        &synthetic::matrix(shape.quant, shape.rows, shape.cols, seed),
    )?;
    let x = device.upload(stream, &activations(MROWS * shape.cols, seed + 1, 1.0))?;
    let y = device.upload(stream, &activations(MROWS * shape.rows, seed + 2, 0.5))?;
    let gain: Vec<f32> = (0..shape.cols)
        .map(|i| 0.5 + ((i * 7 % 13) as f32 / 12.0))
        .collect();
    let gain = device.upload(stream, &gain)?;
    let scale = device.upload(stream, &[1.0f32; MROWS])?;
    Ok(Tensors {
        weights,
        x,
        y,
        gain,
        scale,
    })
}

/// One flush dispatch on `encoder`: the buffer read whole.
fn encode_flush(
    encoder: &mut ComputeEncoder<'_>,
    pipeline: &Pipeline,
    buffer: &MetalBuffer<u8>,
) -> Result<(), DeviceError> {
    let bytes = buffer.len().get();
    let groups = bytes / (FLUSH_THREADS * FLUSH_ITERS * 16);
    let dims: Vec<u8> = [FLUSH_ITERS as u32, FLUSH_THREADS as u32]
        .iter()
        .flat_map(|w| w.to_ne_bytes())
        .collect();
    encoder.set_pipeline(pipeline);
    let mut slot = Bindings::new(encoder);
    slot.set(Binding::of(&buffer.window(Elems(0), Elems(bytes))?)?)?;
    slot.set(Binding::bytes(&dims)?)?;
    slot.dispatch_groups(groups, 1, FLUSH_THREADS)
}

/// The empty dispatch at the shape's grid, on `encoder`.
fn encode_empty(
    encoder: &mut ComputeEncoder<'_>,
    pipeline: &Pipeline,
    kernels: &Kernels,
    shape: &MatvecShape,
) -> Result<(), DeviceError> {
    encoder.set_pipeline(pipeline);
    let mut slot = Bindings::new(encoder);
    let rows_per_group = kernels.simdgroups() * kernels.rows_per_simd_group();
    slot.dispatch_groups(
        shape.rows.div_ceil(rows_per_group),
        1,
        kernels.threads_per_group(),
    )
}

/// One arm on `encoder`: the M-row launch, or the one-row launch once a row
/// with a barrier between the launches.
fn launch(
    kernels: &Kernels,
    encoder: &mut ComputeEncoder<'_>,
    arm: Arm,
    shape: &MatvecShape,
    t: &mut Tensors,
    fault: &MetalFaultWord,
) -> Result<(), DeviceError> {
    // At one row the M-row entry is the 1-row kernel's.
    if arm.one_row || arm.m == 1 {
        for row in 0..arm.m {
            if row > 0 {
                encoder.memory_barrier();
            }
            one_row(kernels, encoder, arm.entry, shape, t, fault, row)?;
        }
        return Ok(());
    }
    let (quant, rows, cols) = (shape.quant, shape.rows, shape.cols);
    let segments = shape.segments();
    let weights = t.weights.window(Elems(0), Elems(shape.weight_bytes()))?;
    let x = t.x.window(Elems(0), Elems(arm.m * cols))?;
    let y = t.y.window_mut(Elems(0), Elems(arm.m * rows))?;
    match arm.entry {
        Entry::Resid => kernels.matvec_m(
            encoder,
            MatvecMParams {
                quant,
                m: arm.m,
                rows,
                cols,
                weights,
                x,
                y,
            },
        ),
        Entry::SegNorm => kernels.matvec_seg_m(
            encoder,
            SegMParams {
                quant,
                m: arm.m,
                segments: &segments,
                weights,
                x,
                y,
                norm: LoadNorm::Gain {
                    gain: t.gain.window(Elems(0), Elems(cols))?,
                    eps: EPS,
                },
                fault,
                layer: LAYER,
            },
        ),
        Entry::SegScaled => kernels.matvec_seg_m(
            encoder,
            SegMParams {
                quant,
                m: arm.m,
                segments: &segments,
                weights,
                x,
                y,
                norm: LoadNorm::Scaled {
                    scale: t.scale.window(Elems(0), Elems(arm.m))?,
                },
                fault,
                layer: LAYER,
            },
        ),
    }
}

/// The one-row launch of `entry` on `encoder`, over row `row` of the tensors.
fn one_row(
    kernels: &Kernels,
    encoder: &mut ComputeEncoder<'_>,
    entry: Entry,
    shape: &MatvecShape,
    t: &mut Tensors,
    fault: &MetalFaultWord,
    row: usize,
) -> Result<(), DeviceError> {
    let (quant, rows, cols) = (shape.quant, shape.rows, shape.cols);
    let segments = shape.segments();
    let weights = t.weights.window(Elems(0), Elems(shape.weight_bytes()))?;
    let x = t.x.window(Elems(row * cols), Elems(cols))?;
    let y = t.y.window_mut(Elems(row * rows), Elems(rows))?;
    match entry {
        Entry::Resid => kernels.matvec(
            encoder,
            MatvecParams {
                quant,
                rows,
                cols,
                weights,
                x,
                y,
                mode: Mode::Residual,
            },
        ),
        Entry::SegNorm => kernels.matvec_seg(
            encoder,
            SegParams {
                quant,
                segments: &segments,
                weights,
                x,
                y,
                norm: LoadNorm::Gain {
                    gain: t.gain.window(Elems(0), Elems(cols))?,
                    eps: EPS,
                },
                fault,
                layer: LAYER,
            },
        ),
        Entry::SegScaled => kernels.matvec_seg(
            encoder,
            SegParams {
                quant,
                segments: &segments,
                weights,
                x,
                y,
                norm: LoadNorm::Scaled {
                    scale: t.scale.window(Elems(row), Elems(1))?,
                },
                fault,
                layer: LAYER,
            },
        ),
    }
}
