//! The tower's chain: the order of the launches of one encode, over the buffers of
//! [`Scratch`] and the weights of [`Weights`] (the module's table), and the tap sink a gate
//! reads the intermediate tensors through. The launches go through a [`Recorder`]: it keeps one
//! command buffer open across them and, at a tap, ends the buffer, waits for it and reads the
//! rows before the chain goes on — so an encode that takes no tap runs in one buffer.
//!
//! A linear layer is a dense-f16 GEMM into f32 rows and a bias add; where the CUDA tower's GEMM
//! adds its residual in the epilogue, this one accumulates into the stream in place
//! (`GemmMode::Residual` over the stream's own rows), the bias added into the stream first, so
//! the stream stays in one buffer the whole chain. The tap of a residual layer without its
//! residual (llama.cpp's `attn_out` and `ffn_out` nodes) is a second GEMM, a storing one, run
//! beside the fused launch when a sink asks for it; `.raw` is the same launch before its bias.

use std::time::Duration;

use bloomery_device::{Buffer, Device, DeviceError, Elems, FaultWord, Stream, Window, WindowMut};
use gguf::quant::{f32_to_f16_bits, half_to_f32};
use vision::Patches;
use vision::arch::qwen3vl::tables::{HEAD_DIM, PAIRS, POS_SIDE};
use vision::arch::qwen3vl::{Hparams, TEMPORAL_FRAMES};

use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::kernels::vit::{VitGeluParams, VitKernels, VitNormParams, VitPosParams, VitRopeParams};
use crate::kernels::vit_attn::{VitAttn, VitAttnParams};
use crate::kernels::{
    DenseGemm, DenseGemmParams, GemmMode, GemmX, WeightAlign, args_bytes, check_weights_align,
    check_window_len, range, word,
};
use crate::library::{Library, Pipeline};
use crate::stream::{GpuInterval, GpuStamps, MetalStream, Recording};

use super::load::Weights;
use super::scratch::Scratch;
use super::{TowerError, WHAT};

/// The launches before the first block: the position rows, the patch bias, the patch GEMM.
pub(crate) const LAUNCHES_HEAD: usize = 3;

/// The launches of one block: two norms, four GEMMs, four bias adds, the rope and the attention.
pub(crate) const LAUNCHES_BLOCK: usize = 13;

/// The launches after the last block: the final norm, two GEMMs and three bias adds.
pub(crate) const LAUNCHES_TAIL: usize = 6;

/// The fault word's layer the tower's launches raise in: the patch embedding
/// [`LAYER_TOWER`], block `b` `LAYER_TOWER + 1 + b`, the merger `LAYER_TOWER + 1 + 64` — above
/// every text model's layers and below the head's and the unnamed one's.
pub const LAYER_TOWER: u32 = 0xFF00;

/// The merger's layer: past every block's (the tower's 27 and room for a wider one).
pub(crate) const LAYER_MERGER: u32 = LAYER_TOWER + 1 + 64;

/// The rows of a forced step as binary16 bits, the tower's operand type: the first value that is
/// not finite, or that binary16 rounds to an infinity (a finite magnitude of 65520 or more), is
/// refused by name and index before any launch.
fn forced_halves(vit: &[f32]) -> Result<Vec<u16>, TowerError> {
    const FORCED: &str = "Qwen3-VL tower forced step";
    let mut halves = Vec::with_capacity(vit.len());
    for (at, &v) in vit.iter().enumerate() {
        if !v.is_finite() {
            return Err(TowerError::shape(
                FORCED,
                format!("value {at} is {v}; the tower takes finite rows"),
            ));
        }
        let bits = f32_to_f16_bits(v);
        if !half_to_f32(bits).is_finite() {
            return Err(TowerError::shape(
                FORCED,
                format!(
                    "value {at} is {v:e}; the tower holds its rows as finite binary16 (65504 at most)"
                ),
            ));
        }
        halves.push(bits);
    }
    Ok(halves)
}

/// The threads in a bias launch's threadgroup (`kernels/bias.metal`'s launch).
const BIAS_THREADS: usize = 64;

/// How long a read of the chain's GPU interval waits for its buffer.
const STAMP_WAIT: Duration = Duration::from_secs(60);

/// Where an encode's intermediate tensors go when a caller asks for them (a gate). `wants` is
/// asked before each named point; a `true` ends the command buffer open there, waits for it,
/// and hands the tensor over: f32 rows through [`TapSink::take_f32`], binary16 rows (bits)
/// through [`TapSink::take_f16` — a sink that does not read bits gets them widened exactly as
/// f32]. `cols` values a row. The names are the module's table.
pub trait TapSink {
    /// Whether the sink reads the tensor named `name`.
    fn wants(&self, name: &str) -> bool;
    /// Take `rows · cols` f32 values of the tensor `name`, row by row.
    fn take_f32(&mut self, name: &str, cols: usize, values: Vec<f32>);
    /// Take `rows · cols` binary16 values of the tensor `name`, as their bits, row by row.
    fn take_f16(&mut self, name: &str, cols: usize, bits: Vec<u16>) {
        let values = bits.iter().map(|&b| gguf::quant::half_to_f32(b)).collect();
        self.take_f32(name, cols, values);
    }
}

/// An encode's result: the rows the text model reads in place of an image's tokens (`tokens`
/// f32 rows of `out_dim` values, reading order), a window of the tower's own buffer that lives
/// until the encoder's next call, and what the chain took.
pub struct Encoded<'a> {
    /// The rows' window: it keeps the tower's buffer borrowed, so the buffer lives as long as
    /// this value and the encoder cannot launch while it does.
    window: Window<'a, f32, MetalDevice>,
    /// The same elements as the host sees them.
    pages: bloomery_device::HostPages<f32>,
    tokens: usize,
    out_dim: usize,
    dispatches: usize,
    buffers: usize,
    stamps: Option<GpuStamps>,
}

impl Encoded<'_> {
    /// The merged tokens the rows hold.
    #[must_use]
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// The output width of a row: the text model's embedding width.
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// The dispatches the chain encoded.
    #[must_use]
    pub fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// The command buffers the chain ran in: one when no tap was taken.
    #[must_use]
    pub fn buffers(&self) -> usize {
        self.buffers
    }

    /// The rows, as a slice of the device buffer's pages. The encode that returned this value
    /// waited for the chain, and no launch can touch the buffer while this value borrows the
    /// encoder, so the host reads what the device wrote.
    #[must_use]
    pub fn rows(&self) -> &[f32] {
        // SAFETY: no device work is in flight on these pages (the encode synced the stream
        // before it returned this value) and none can start while this value borrows the
        // encoder, whose launches all take `&mut`; the buffer is borrowed shared by the window,
        // so no host store reaches it.
        unsafe { self.pages.as_slice() }
    }

    /// The rows as a window of the tower's buffer, for a copy on the device.
    #[must_use]
    pub fn window(&self) -> Window<'_, f32, MetalDevice> {
        self.window
    }

    /// The seconds the GPU ran the chain, when it ran in one command buffer; `None` when a tap
    /// split it, and the device's refusal when its stamps cannot be read.
    pub fn gpu_seconds(&self) -> Result<Option<f64>, DeviceError> {
        match &self.stamps {
            Some(stamps) if self.buffers == 1 => match stamps.interval(STAMP_WAIT)? {
                GpuInterval::Ran(seconds) => Ok(Some(seconds)),
                GpuInterval::StillRunning => Err(DeviceError::backend(
                    "command buffer",
                    "the tower's command buffer was still running when the wait ended",
                )),
            },
            _ => Ok(None),
        }
    }
}

/// The pipelines a tower launches: the dense-f16 GEMM, the pointwise passes, the attention
/// of the tower's head width, and the bias add. Not part of [`crate::kernels::Kernels`]: a
/// session without images builds none of them.
pub struct TowerKernels {
    pub(crate) gemm: DenseGemm,
    pub(crate) vit: VitKernels,
    pub(crate) attn: VitAttn,
    bias: Pipeline,
}

impl TowerKernels {
    /// The pipelines of `library`, the device's main one; a head of [`HEAD_DIM`] values (the
    /// Qwen3-VL tower's), and a name that is missing refused by name.
    pub fn new(library: &Library) -> Result<Self, DeviceError> {
        Self::with_head(library, HEAD_DIM)
    }

    /// [`TowerKernels::new`] with the attention of heads of `head_dim` values.
    pub fn with_head(library: &Library, head_dim: usize) -> Result<Self, DeviceError> {
        Ok(Self {
            gemm: DenseGemm::new(library)?,
            vit: VitKernels::new(library)?,
            attn: VitAttn::new(library, head_dim)?,
            bias: library.pipeline("bias_rows")?,
        })
    }

    /// `y[r] += bias[r's column]` over `rows` f32 rows: `kernels/bias.metal`'s `bias_rows`,
    /// one thread a float4. The row stride and the width are multiples of four, the bias
    /// `cols` values on 16 bytes.
    pub(crate) fn bias_rows(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        y: WindowMut<'_, f32, MetalDevice>,
        y_stride: usize,
        bias: Window<'_, f32, MetalDevice>,
        rows: usize,
        cols: usize,
    ) -> Result<(), DeviceError> {
        if rows == 0 || cols == 0 {
            return Err(range(
                WHAT,
                format!("{rows} rows of {cols} values is empty"),
            ));
        }
        if !cols.is_multiple_of(4) {
            return Err(range(
                WHAT,
                format!("{cols} values a row are not whole float4s"),
            ));
        }
        if !y_stride.is_multiple_of(4) || y_stride < cols {
            return Err(range(
                WHAT,
                format!("a row stride of {y_stride} is not a multiple of four at least {cols}"),
            ));
        }
        let y_end = (rows - 1)
            .checked_mul(y_stride)
            .and_then(|at| at.checked_add(cols))
            .ok_or_else(|| range(WHAT, format!("{rows} rows of stride {y_stride} do not fit")))?;
        if y.len().get() < y_end {
            return Err(range(
                WHAT,
                format!(
                    "the rows hold {} values; {rows} of stride {y_stride} need {y_end}",
                    y.len().get()
                ),
            ));
        }
        check_window_len(WHAT, "bias", bias.len(), cols)?;
        for (name, start) in [
            ("y", y.byte_range()?.start.get()),
            ("bias", bias.byte_range()?.start.get()),
        ] {
            check_weights_align(WHAT, name, start, WeightAlign::Float4)?;
        }
        let cols4 = cols / 4;
        let args = args_bytes([
            word(WHAT, "the float4 count", cols4)?,
            word(WHAT, "the row stride in float4s", y_stride / 4)?,
        ]);
        encoder.set_pipeline(&self.bias);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of_mut(&y)?)?;
        slot.set(Binding::of(&bias)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.dispatch_groups(cols4.div_ceil(BIAS_THREADS), rows, BIAS_THREADS)
    }
}

/// The command buffers a chain runs in: one open across the launches, ended and waited for at
/// a tap and at the end. A launch that refuses leaves the open buffer uncommitted.
pub(crate) struct Recorder<'a> {
    pub(crate) device: &'a MetalDevice,
    pub(crate) stream: &'a MetalStream,
    pub(crate) fault: &'a MetalFaultWord,
    pending: Option<Recording<'a>>,
    stamps: Option<GpuStamps>,
    dispatches: usize,
    buffers: usize,
}

impl<'a> Recorder<'a> {
    pub(crate) fn new(
        device: &'a MetalDevice,
        stream: &'a MetalStream,
        fault: &'a MetalFaultWord,
    ) -> Self {
        Self {
            device,
            stream,
            fault,
            pending: None,
            stamps: None,
            dispatches: 0,
            buffers: 0,
        }
    }

    /// Encode `f`'s launches into the open buffer, opening one when none is.
    pub(crate) fn launch(
        &mut self,
        f: impl FnOnce(&mut ComputeEncoder<'_>) -> Result<(), DeviceError>,
    ) -> Result<(), TowerError> {
        let mut recording = match self.pending.take() {
            Some(open) => open,
            None => {
                let fresh = self.stream.begin()?;
                self.stamps = Some(fresh.stamps());
                self.buffers += 1;
                fresh
            }
        };
        let result = {
            let mut encoder = recording.compute_encoder()?;
            let result = f(&mut encoder);
            self.dispatches += encoder.count().dispatches;
            encoder.end();
            result
        };
        if result.is_ok() {
            self.pending = Some(recording);
        }
        result.map_err(TowerError::Device)
    }

    /// Commit the open buffer, if one is open, and wait for the stream.
    pub(crate) fn flush(&mut self) -> Result<(), TowerError> {
        if let Some(open) = self.pending.take() {
            self.stream.submit(open)?;
            self.stream.sync()?;
        }
        Ok(())
    }

    /// The end of the chain: the open buffer committed and waited for, and what the chain took.
    pub(crate) fn finish(mut self) -> Result<(usize, usize, Option<GpuStamps>), TowerError> {
        self.flush()?;
        Ok((self.dispatches, self.buffers, self.stamps))
    }

    /// Hand the first `rows · cols` f32 values of the buffer `which` names of the scratch to
    /// `taps` under `name`, when it asks: the open buffer ends and the stream waits first.
    pub(crate) fn tap32<S>(
        &mut self,
        s: &mut S,
        taps: &mut dyn TapSink,
        name: &str,
        which: fn(&S) -> &MetalBuffer<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), TowerError> {
        self.tap32_at(s, taps, name, which, 0, rows, cols)
    }

    /// [`Recorder::tap32`] of the rows from row `first` on.
    #[allow(
        clippy::too_many_arguments,
        reason = "one tap's inputs, each named (scratch, sink, name, buffer, first row, shape)"
    )]
    pub(crate) fn tap32_at<S>(
        &mut self,
        s: &mut S,
        taps: &mut dyn TapSink,
        name: &str,
        which: fn(&S) -> &MetalBuffer<f32>,
        first: usize,
        rows: usize,
        cols: usize,
    ) -> Result<(), TowerError> {
        if !taps.wants(name) {
            return Ok(());
        }
        self.flush()?;
        let mut values = vec![0f32; rows * cols];
        let window = which(s).window(Elems(first * cols), Elems(rows * cols))?;
        self.device.read(self.stream, window, &mut values)?;
        taps.take_f32(name, cols, values);
        Ok(())
    }

    /// [`Recorder::tap32`] of binary16 rows: their bits.
    pub(crate) fn tap16<S>(
        &mut self,
        s: &mut S,
        taps: &mut dyn TapSink,
        name: &str,
        which: fn(&S) -> &MetalBuffer<u16>,
        rows: usize,
        cols: usize,
    ) -> Result<(), TowerError> {
        if !taps.wants(name) {
            return Ok(());
        }
        self.flush()?;
        let mut bits = vec![0u16; rows * cols];
        let window = which(s).window(Elems(0), Elems(rows * cols))?;
        self.device.read(self.stream, window, &mut bits)?;
        taps.take_f16(name, cols, bits);
        Ok(())
    }
}

/// One dense-f16 GEMM of the chain: the operands as buffers and counts, the windows cut inside
/// the launch.
pub(crate) struct Gemm<'a> {
    /// The operand: binary16 rows `x_stride` apart, at element `x_at` of the buffer.
    pub(crate) x: &'a MetalBuffer<u16>,
    pub(crate) x_at: usize,
    pub(crate) x_stride: usize,
    /// The weight: `rows × cols` binary16 words.
    pub(crate) w: &'a MetalBuffer<u16>,
    /// The output's columns (the weight's rows) and the input's columns.
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// The activation rows: the output's rows.
    pub(crate) acts: usize,
    /// The output: f32 rows `y_stride` apart, at element `y_at` of the buffer.
    pub(crate) y: &'a mut MetalBuffer<f32>,
    pub(crate) y_at: usize,
    pub(crate) y_stride: usize,
    pub(crate) mode: GemmMode,
    pub(crate) layer: u32,
}

/// One GEMM: the windows cut here, inside the launch.
pub(crate) fn gemm(
    gemm: &DenseGemm,
    rec: &mut Recorder<'_>,
    a: Gemm<'_>,
) -> Result<(), TowerError> {
    let fault = rec.fault;
    rec.launch(move |encoder| {
        gemm.launch(
            encoder,
            DenseGemmParams {
                rows: a.rows,
                cols: a.cols,
                acts: a.acts,
                weights: a.w.whole()?.cast::<u8>()?,
                x: GemmX::F16 {
                    x: a.x
                        .window(Elems(a.x_at), Elems((a.acts - 1) * a.x_stride + a.cols))?,
                    stride: a.x_stride,
                },
                y: a.y
                    .window_mut(Elems(a.y_at), Elems((a.acts - 1) * a.y_stride + a.rows))?,
                y_stride: a.y_stride,
                mode: a.mode,
                fault,
                layer: a.layer,
            },
        )
    })
}

/// One bias add into `rows` f32 rows of `y` from element `y_at`, `y_stride` apart.
#[allow(
    clippy::too_many_arguments,
    reason = "one launch's inputs, each named (kernels, recorder, rows, stride, bias, shape)"
)]
pub(crate) fn bias(
    k: &TowerKernels,
    rec: &mut Recorder<'_>,
    y: &mut MetalBuffer<f32>,
    y_at: usize,
    y_stride: usize,
    bias: &MetalBuffer<f32>,
    rows: usize,
    cols: usize,
) -> Result<(), TowerError> {
    rec.launch(|encoder| {
        k.bias_rows(
            encoder,
            y.window_mut(Elems(y_at), Elems(rows * y_stride))?,
            y_stride,
            bias.whole()?,
            rows,
            cols,
        )
    })
}

/// The result of a finished chain over the rows' window.
pub(crate) fn encoded(
    window: Window<'_, f32, MetalDevice>,
    tokens: usize,
    dispatches: usize,
    buffers: usize,
    stamps: Option<GpuStamps>,
    out_dim: usize,
) -> Result<Encoded<'_>, TowerError> {
    let (at, len) = (window.byte_range()?.start, window.len());
    // SAFETY: `window` is a window of a live buffer — it borrows it for as long as the
    // result does — and its elements are the `len` at byte `at`: the window's own range,
    // which `Buffer::window` checked. The pages are only read through `as_slice`.
    let pages = unsafe { window.raw().pages::<f32>(at, len)? };
    Ok(Encoded {
        window,
        pages,
        tokens,
        out_dim,
        dispatches,
        buffers,
        stamps,
    })
}

/// The weights and the pipelines the chain launches, and what the hyperparameters fix.
pub(crate) struct Chain {
    hp: Hparams,
    ff: usize,
    k: TowerKernels,
    w: Weights,
}

impl Chain {
    /// The chain of uploaded `w`: its pipelines from the device's library.
    pub(crate) fn new(device: &MetalDevice, hp: Hparams, w: Weights) -> Result<Self, TowerError> {
        Ok(Self {
            ff: super::load::ff_padded(&hp),
            k: TowerKernels::new(device.library())?,
            hp,
            w,
        })
    }

    /// Encode one image: its patches copied in, the chain, the fault word read. See
    /// [`super::Encoder::encode`].
    pub(crate) fn encode<'a>(
        &self,
        device: &MetalDevice,
        s: &'a mut Scratch,
        patches: &Patches,
        taps: &mut dyn TapSink,
    ) -> Result<Encoded<'a>, TowerError> {
        let hp = &self.hp;
        let grid = (patches.n_vit_h, patches.n_vit_w);
        let n = grid.0 * grid.1;
        let k_patch = TEMPORAL_FRAMES * 3 * hp.patch * hp.patch;
        if n == 0 || patches.patch_len != k_patch || patches.bf16.len() != n * k_patch {
            return Err(TowerError::shape(
                "Qwen3-VL tower encode",
                format!(
                    "{}x{} patches of {} values ({} in all); the tower takes {k_patch} per patch of a whole {}x{} merge grid",
                    grid.0,
                    grid.1,
                    patches.patch_len,
                    patches.bf16.len(),
                    hp.merge,
                    hp.merge
                ),
            ));
        }
        s.start(hp, grid)?;
        s.set_patches(&patches.bf16, n * k_patch)?;
        let stream = device.stream();
        let mut rec = Recorder::new(device, stream, device.fault_word());
        self.head(&mut rec, s, taps, grid, n)?;
        for b in 0..hp.n_layer {
            self.block(&mut rec, s, taps, b, n)?;
        }
        let tokens = self.tail(&mut rec, s, taps, n, false)?;
        let (dispatches, buffers, stamps) = rec.finish()?;
        if let Some(fault) = device.fault_word().read(stream)? {
            return Err(TowerError::Fault(fault));
        }
        let rows = s.rows.window(Elems(0), Elems(tokens * hp.out_dim))?;
        encoded(rows, tokens, dispatches, buffers, stamps, hp.out_dim)
    }

    /// The chain after the last block on the reference's own final-norm output: `vit` as
    /// binary16 rows into the norm's buffer, then the merger. See
    /// [`super::Encoder::forced_tail`].
    pub(crate) fn forced_tail<'a>(
        &self,
        device: &MetalDevice,
        s: &'a mut Scratch,
        grid: (usize, usize),
        vit: &[f32],
    ) -> Result<Encoded<'a>, TowerError> {
        let (hp, dim) = (&self.hp, self.hp.dim);
        let n = s.start(hp, grid)?;
        if vit.len() != n * dim {
            return Err(TowerError::shape(
                "Qwen3-VL tower forced step",
                format!("{} values for {n} rows of {dim}", vit.len()),
            ));
        }
        s.h.write_at(Elems(0), &forced_halves(vit)?)?;
        let stream = device.stream();
        let mut rec = Recorder::new(device, stream, device.fault_word());
        let tokens = self.tail(&mut rec, s, &mut super::NoTaps, n, true)?;
        let (dispatches, buffers, stamps) = rec.finish()?;
        if let Some(fault) = device.fault_word().read(stream)? {
            return Err(TowerError::Fault(fault));
        }
        let rows = s.rows.window(Elems(0), Elems(tokens * hp.out_dim))?;
        encoded(rows, tokens, dispatches, buffers, stamps, hp.out_dim)
    }

    /// One GEMM: the windows cut here, inside the launch.
    fn gemm(&self, rec: &mut Recorder<'_>, a: Gemm<'_>) -> Result<(), TowerError> {
        gemm(&self.k.gemm, rec, a)
    }

    /// One bias add into f32 rows of a buffer.
    fn bias(
        &self,
        rec: &mut Recorder<'_>,
        y: &mut MetalBuffer<f32>,
        y_stride: usize,
        b: &MetalBuffer<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), TowerError> {
        bias(&self.k, rec, y, 0, y_stride, b, rows, cols)
    }

    /// The chain before the first block on the `n` patches of a `grid`: the position rows into
    /// the stream, the patch bias, the patch GEMM accumulating into the stream.
    fn head(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
        grid: (usize, usize),
        n: usize,
    ) -> Result<(), TowerError> {
        let (hp, w, k) = (&self.hp, &self.w, &self.k);
        let dim = hp.dim;
        let k_patch = TEMPORAL_FRAMES * 3 * hp.patch * hp.patch;
        let (layer, fault) = (LAYER_TOWER, rec.fault);
        rec.launch(|encoder| {
            k.vit.positions(
                encoder,
                VitPosParams {
                    side: POS_SIDE,
                    dim,
                    n_y: grid.0,
                    n_x: grid.1,
                    table: w.pos.whole()?,
                    y: s.stream.window_mut(Elems(0), Elems(n * dim))?,
                    y_stride: dim,
                    round_bf16: false,
                },
            )
        })?;
        rec.tap32(s, taps, "pos", |s| &s.stream, n, dim)?;
        let (gemm, patch_w) = (&k.gemm, &w.patch_w);
        let patch_gemm = |rec: &mut Recorder<'_>, s: &mut Scratch, mode: GemmMode| {
            rec.launch(|encoder| {
                gemm.launch(
                    encoder,
                    DenseGemmParams {
                        rows: dim,
                        cols: k_patch,
                        acts: n,
                        weights: patch_w.whole()?.cast::<u8>()?,
                        x: GemmX::F32 {
                            x: s.patches.window(Elems(0), Elems(n * k_patch))?,
                            stride: k_patch,
                        },
                        y: match mode {
                            GemmMode::Store => s.wide.window_mut(Elems(0), Elems(n * dim))?,
                            GemmMode::Residual => s.stream.window_mut(Elems(0), Elems(n * dim))?,
                        },
                        y_stride: dim,
                        mode,
                        fault,
                        layer,
                    },
                )
            })
        };
        // The patch embedding without the position rows, for a tap: a storing launch into the
        // side buffer, its raw output first when asked, then its bias.
        if taps.wants("embed.patch") || taps.wants("embed.patch.raw") {
            patch_gemm(rec, s, GemmMode::Store)?;
            rec.tap32(s, taps, "embed.patch.raw", |s| &s.wide, n, dim)?;
            self.bias(rec, &mut s.wide, dim, &w.patch_b, n, dim)?;
            rec.tap32(s, taps, "embed.patch", |s| &s.wide, n, dim)?;
        }
        self.bias(rec, &mut s.stream, dim, &w.patch_b, n, dim)?;
        patch_gemm(rec, s, GemmMode::Residual)?;
        rec.tap32(s, taps, "embed", |s| &s.stream, n, dim)?;
        Ok(())
    }

    /// Block `b` of the chain on the stream's first `n` rows, in place.
    fn block(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
        b: usize,
        n: usize,
    ) -> Result<(), TowerError> {
        let (hp, w, k, ff) = (&self.hp, &self.w, &self.k, self.ff);
        let bw = &w.blocks[b];
        let dim = hp.dim;
        let (layer, fault) = (LAYER_TOWER + 1 + b as u32, rec.fault);
        let name = |op: &str| format!("blk{b}.{op}");
        let (norm1, qkv, qrot, krot) = (name("norm1"), name("qkv"), name("qrot"), name("krot"));
        let (sdpa, attn, resid1, norm2) =
            (name("sdpa"), name("attn"), name("resid1"), name("norm2"));
        let (up, act, mlp) = (name("up"), name("act"), name("mlp"));

        rec.launch(|encoder| {
            k.vit.layer_norm(
                encoder,
                VitNormParams {
                    rows: n,
                    dim,
                    x: s.stream.window(Elems(0), Elems(n * dim))?,
                    x_stride: dim,
                    gain: bw.ln1[0].whole()?,
                    bias: bw.ln1[1].whole()?,
                    eps: hp.eps,
                    y: s.h.window_mut(Elems(0), Elems(n * dim))?,
                    y_stride: dim,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, &norm1, |s| &s.h, n, dim)?;
        self.gemm(
            rec,
            Gemm {
                x: &s.h,
                x_at: 0,
                x_stride: dim,
                w: &bw.qkv_w,
                rows: 3 * dim,
                cols: dim,
                acts: n,
                y: &mut s.wide,
                y_at: 0,
                y_stride: 3 * dim,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        self.bias(rec, &mut s.wide, 3 * dim, &bw.qkv_b, n, 3 * dim)?;
        rec.tap32(s, taps, &qkv, |s| &s.wide, n, 3 * dim)?;
        rec.launch(|encoder| {
            k.vit.rope_convert(
                encoder,
                VitRopeParams {
                    n,
                    heads: hp.n_head,
                    x: s.wide.window(Elems(0), Elems(n * 3 * dim))?,
                    x_stride: 3 * dim,
                    cs: s.cs.window(Elems(0), Elems(n * 2 * PAIRS))?,
                    y: s.qkv.window_mut(Elems(0), Elems(n * 3 * dim))?,
                    y_stride: 3 * dim,
                    fault,
                    layer,
                },
            )
        })?;
        if taps.wants(&qrot) || taps.wants(&krot) {
            rec.flush()?;
            let mut bits = vec![0u16; n * 3 * dim];
            let window = s.qkv.window(Elems(0), Elems(n * 3 * dim))?;
            rec.device.read(rec.stream, window, &mut bits)?;
            for (tap, c0) in [(&qrot, 0), (&krot, dim)] {
                if taps.wants(tap) {
                    let cols: Vec<u16> = bits
                        .chunks_exact(3 * dim)
                        .flat_map(|r| r[c0..c0 + dim].iter().copied())
                        .collect();
                    taps.take_f16(tap, dim, cols);
                }
            }
        }
        let q_len = (n - 1) * 3 * dim + dim;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        rec.launch(|encoder| {
            k.attn.launch(
                encoder,
                VitAttnParams {
                    heads: hp.n_head,
                    n,
                    q: s.qkv.window(Elems(0), Elems(q_len))?,
                    k: s.qkv.window(Elems(dim), Elems(q_len))?,
                    v: s.qkv.window(Elems(2 * dim), Elems(q_len))?,
                    stride: 3 * dim,
                    out: s.att.window_mut(Elems(0), Elems(n * dim))?,
                    out_stride: dim,
                    scale,
                },
            )
        })?;
        rec.tap16(s, taps, &sdpa, |s| &s.att, n, dim)?;
        // The output projection without the residual, for a tap; then the fused one: the bias
        // into the stream, the GEMM accumulating into it.
        if taps.wants(&attn) || taps.wants(&format!("{attn}.raw")) {
            let raw = format!("{attn}.raw");
            self.gemm(
                rec,
                Gemm {
                    x: &s.att,
                    x_at: 0,
                    x_stride: dim,
                    w: &bw.o_w,
                    rows: dim,
                    cols: dim,
                    acts: n,
                    y: &mut s.wide,
                    y_at: 0,
                    y_stride: dim,
                    mode: GemmMode::Store,
                    layer,
                },
            )?;
            rec.tap32(s, taps, &raw, |s| &s.wide, n, dim)?;
            self.bias(rec, &mut s.wide, dim, &bw.o_b, n, dim)?;
            rec.tap32(s, taps, &attn, |s| &s.wide, n, dim)?;
        }
        self.bias(rec, &mut s.stream, dim, &bw.o_b, n, dim)?;
        self.gemm(
            rec,
            Gemm {
                x: &s.att,
                x_at: 0,
                x_stride: dim,
                w: &bw.o_w,
                rows: dim,
                cols: dim,
                acts: n,
                y: &mut s.stream,
                y_at: 0,
                y_stride: dim,
                mode: GemmMode::Residual,
                layer,
            },
        )?;
        rec.tap32(s, taps, &resid1, |s| &s.stream, n, dim)?;
        rec.launch(|encoder| {
            k.vit.layer_norm(
                encoder,
                VitNormParams {
                    rows: n,
                    dim,
                    x: s.stream.window(Elems(0), Elems(n * dim))?,
                    x_stride: dim,
                    gain: bw.ln2[0].whole()?,
                    bias: bw.ln2[1].whole()?,
                    eps: hp.eps,
                    y: s.h.window_mut(Elems(0), Elems(n * dim))?,
                    y_stride: dim,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, &norm2, |s| &s.h, n, dim)?;
        self.gemm(
            rec,
            Gemm {
                x: &s.h,
                x_at: 0,
                x_stride: dim,
                w: &bw.up_w,
                rows: ff,
                cols: dim,
                acts: n,
                y: &mut s.wide,
                y_at: 0,
                y_stride: ff,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        self.bias(rec, &mut s.wide, ff, &bw.up_b, n, ff)?;
        rec.tap32(s, taps, &up, |s| &s.wide, n, ff)?;
        rec.launch(|encoder| {
            k.vit.gelu_tanh(
                encoder,
                VitGeluParams {
                    rows: n,
                    cols: ff,
                    x: s.wide.window(Elems(0), Elems(n * ff))?,
                    x_stride: ff,
                    y: s.up.window_mut(Elems(0), Elems(n * ff))?,
                    y_stride: ff,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, &act, |s| &s.up, n, ff)?;
        // The down projection without the residual, for a tap; then the fused one.
        if taps.wants(&mlp) || taps.wants(&format!("{mlp}.raw")) {
            let raw = format!("{mlp}.raw");
            self.gemm(
                rec,
                Gemm {
                    x: &s.up,
                    x_at: 0,
                    x_stride: ff,
                    w: &bw.down_w,
                    rows: dim,
                    cols: ff,
                    acts: n,
                    y: &mut s.wide,
                    y_at: 0,
                    y_stride: dim,
                    mode: GemmMode::Store,
                    layer,
                },
            )?;
            rec.tap32(s, taps, &raw, |s| &s.wide, n, dim)?;
            self.bias(rec, &mut s.wide, dim, &bw.down_b, n, dim)?;
            rec.tap32(s, taps, &mlp, |s| &s.wide, n, dim)?;
        }
        self.bias(rec, &mut s.stream, dim, &bw.down_b, n, dim)?;
        self.gemm(
            rec,
            Gemm {
                x: &s.up,
                x_at: 0,
                x_stride: ff,
                w: &bw.down_w,
                rows: dim,
                cols: ff,
                acts: n,
                y: &mut s.stream,
                y_at: 0,
                y_stride: dim,
                mode: GemmMode::Residual,
                layer,
            },
        )?;
        rec.tap32(s, taps, &format!("blk{b}"), |s| &s.stream, n, dim)?;
        Ok(())
    }

    /// The chain after the last block: the final norm of the stream (skipped when the norm's
    /// output is already in its buffer, a forced step) and the merger into the rows; returns the
    /// merged tokens.
    fn tail(
        &self,
        rec: &mut Recorder<'_>,
        s: &mut Scratch,
        taps: &mut dyn TapSink,
        n: usize,
        vit_given: bool,
    ) -> Result<usize, TowerError> {
        let (hp, w, k) = (&self.hp, &self.w, &self.k);
        let dim = hp.dim;
        let merged = dim * hp.merge * hp.merge;
        let n_tok = n / (hp.merge * hp.merge);
        let (layer, fault) = (LAYER_MERGER, rec.fault);
        if !vit_given {
            rec.launch(|encoder| {
                k.vit.layer_norm(
                    encoder,
                    VitNormParams {
                        rows: n,
                        dim,
                        x: s.stream.window(Elems(0), Elems(n * dim))?,
                        x_stride: dim,
                        gain: w.post_ln[0].whole()?,
                        bias: w.post_ln[1].whole()?,
                        eps: hp.eps,
                        y: s.h.window_mut(Elems(0), Elems(n * dim))?,
                        y_stride: dim,
                        fault,
                        layer,
                    },
                )
            })?;
        }
        rec.tap16(s, taps, "vit", |s| &s.h, n, dim)?;
        // The merge is a re-read: the norm's `n` rows of `dim` halves are `n_tok` rows of
        // `merged`.
        self.gemm(
            rec,
            Gemm {
                x: &s.h,
                x_at: 0,
                x_stride: merged,
                w: &w.mm0_w,
                rows: merged,
                cols: merged,
                acts: n_tok,
                y: &mut s.hidden,
                y_at: 0,
                y_stride: merged,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        self.bias(rec, &mut s.hidden, merged, &w.mm0_b, n_tok, merged)?;
        rec.tap32(s, taps, "merger.pre", |s| &s.hidden, n_tok, merged)?;
        rec.launch(|encoder| {
            k.vit.gelu_tanh(
                encoder,
                VitGeluParams {
                    rows: n_tok,
                    cols: merged,
                    x: s.hidden.window(Elems(0), Elems(n_tok * merged))?,
                    x_stride: merged,
                    y: s.hidden16.window_mut(Elems(0), Elems(n_tok * merged))?,
                    y_stride: merged,
                    fault,
                    layer,
                },
            )
        })?;
        rec.tap16(s, taps, "merger.h", |s| &s.hidden16, n_tok, merged)?;
        self.gemm(
            rec,
            Gemm {
                x: &s.hidden16,
                x_at: 0,
                x_stride: merged,
                w: &w.mm2_w,
                rows: hp.out_dim,
                cols: merged,
                acts: n_tok,
                y: &mut s.rows,
                y_at: 0,
                y_stride: hp.out_dim,
                mode: GemmMode::Store,
                layer,
            },
        )?;
        self.bias(rec, &mut s.rows, hp.out_dim, &w.mm2_b, n_tok, hp.out_dim)?;
        Ok(n_tok)
    }
}

#[cfg(test)]
mod tests {
    use gguf::quant::half_to_f32;

    use super::forced_halves;

    /// A forced step's rows narrow to binary16 as they are, up to the last value that rounds to a
    /// finite half (the largest f32 under 65520); the first value that is not finite, or that
    /// rounds to an infinity (65520 is the tie to it), is refused by name and index.
    #[test]
    fn a_forced_row_is_held_as_a_finite_half_or_refused_by_name() {
        let ok = forced_halves(&[0.0, -1.5, 65504.0, 65519.0, -65519.0, 1e-9]).unwrap();
        let back: Vec<f32> = ok.iter().map(|&b| half_to_f32(b)).collect();
        assert_eq!(back, [0.0, -1.5, 65504.0, 65504.0, -65504.0, 0.0]);
        let refuse = |v: &[f32]| forced_halves(v).unwrap_err().to_string();
        assert_eq!(
            refuse(&[0.0, 0.0, 0.0, f32::NAN]),
            "Qwen3-VL tower forced step: value 3 is NaN; the tower takes finite rows"
        );
        assert!(refuse(&[f32::NEG_INFINITY]).contains("value 0 is -inf;"));
        for v in [65520.0f32, -65520.0, 7e4, f32::MAX] {
            let text = refuse(&[1.0, v]);
            assert!(
                text.starts_with(&format!(
                    "Qwen3-VL tower forced step: value 1 is {v:e}; the tower holds its rows as finite binary16"
                )),
                "{v}: {text}"
            );
        }
        // The first offender by index, whichever kind.
        assert!(refuse(&[7e4, f32::NAN]).contains("value 0 is 7e4;"));
        assert!(refuse(&[f32::NAN, 7e4]).contains("value 0 is NaN;"));
    }
}
