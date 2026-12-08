//! The RMS norm of a chunk of rows: `y = (x · gain) · scale` for each row, in
//! the order of the router's norm. The kernel is `kernels/norm.metal`'s
//! `norm_rows`: one threadgroup a row, the router's thread count, the threads
//! striding over the row's float4s. At a width the router's tile (the floats
//! one pass of the threads covers) divides, the sums are the router's bit for
//! bit; at another width the last pass is short and the sums are the same walk
//! over the float4s the row has.
//!
//! A row whose scale is unusable raises the norm site and is NaN, and the
//! other rows are unaffected.
//!
//! The sandwich residual is the same norm with another store
//! ([`Kernels::norm_add_rows`], the kernel's `norm_add_rows`): `y += add ·
//! ((x · gain) · scale)` in place, `x` the sub-layer's output and `y` the
//! residual stream. The norm's sums are `norm_rows`' own, so the value added
//! is the bits `norm_rows` writes. A row the norm cannot take is NaN in the
//! stream.
//!
//! A one-row join whose next launch norms the stream on load
//! ([`Kernels::norm_add_next`], each type's `<q>_norm_add_next`) also writes
//! that launch's input for it: the new row times the next norm's gain, and
//! after it one word, the next norm's scale, summed in the next launch's own
//! lane order over its weight type. The next launch takes them as
//! [`LoadNorm::Scaled`](super::LoadNorm) and its rows are the bits of the
//! norm on load.
//!
//! A plain residual hands on the same input with no join
//! ([`Kernels::norm_next`], each type's `<q>_norm_next`): the stream, which
//! the out projection already added into, times the next norm's gain, and the
//! next norm's scale summed in the same walk.

use bloomery_device::{DeviceError, Window, WindowMut};

use crate::device::MetalDevice;
use crate::encode::{Binding, Bindings, ComputeEncoder};
use crate::fault::MetalFaultWord;
use crate::library::Pipeline;

use super::rows::check_strided;
use super::{Kernels, Quant, WeightAlign, args_bytes, check_weights_align, check_window_len, word};

/// The next launch's gain, the output it reads and the two argument words
/// (its epsilon and its layer), bound after the join's own.
type Next<'a, 'w> = Option<(
    &'a Window<'w, f32, MetalDevice>,
    &'a WindowMut<'w, f32, MetalDevice>,
    &'a [[u8; 4]; 2],
)>;

const WHAT: &str = "norm rows";
const WHAT_ADD: &str = "norm add rows";
const WHAT_NEXT: &str = "norm add next";
const WHAT_PLAIN: &str = "norm next";
const WHAT_JOIN: &str = "mtp join";
const WHAT_PACK: &str = "mtp pack streams";

/// The argument words both norm kernels take: cols, layer, eps and the two
/// strides.
const SHARED_WORDS: usize = 5;

/// The norm of `rows` rows of `cols` values.
pub struct NormRowsParams<'w> {
    /// Rows in the chunk. Zero is refused.
    pub rows: usize,
    /// Values in a row: a multiple of four.
    pub cols: usize,
    /// The input, `x_stride` elements between rows.
    pub x: Window<'w, f32, MetalDevice>,
    /// Elements between rows of `x`: a multiple of four, at least `cols`.
    pub x_stride: usize,
    /// The norm's gain, `cols` values.
    pub gain: Window<'w, f32, MetalDevice>,
    /// The output, `y_stride` elements between rows.
    pub y: WindowMut<'w, f32, MetalDevice>,
    /// Elements between rows of `y`: a multiple of four, at least `cols`.
    pub y_stride: usize,
    /// The epsilon added to the mean of the squares.
    pub eps: f32,
    /// The fault word a raise lands in.
    pub fault: &'w MetalFaultWord,
    /// The layer a raise is recorded in.
    pub layer: u32,
}

/// The sandwich residual of `rows` rows: `y += add · norm(x)` for each row.
/// `norm.x` is the sub-layer's output, `norm.y` the residual stream, read and
/// written in place.
pub struct NormAddRowsParams<'w> {
    /// The norm and the windows it reads and writes.
    pub norm: NormRowsParams<'w>,
    /// The scale of the normed value added into the stream. Finite.
    pub add: f32,
}

/// A one-row sandwich join that also hands the next launch its normed input.
/// `join.norm.rows` is 1.
pub struct NormAddNextParams<'w> {
    /// The join: `y += add · norm(x)` on one row.
    pub join: NormAddRowsParams<'w>,
    /// The next launch's weight type, whose lane order the scale is summed
    /// in. F32 has no entry and is refused by name.
    pub quant: Quant,
    /// The next norm's gain, `cols` values on a 16-byte boundary.
    pub gain: Window<'w, f32, MetalDevice>,
    /// The next norm's epsilon.
    pub eps: f32,
    /// The layer the next norm's raise is recorded in.
    pub layer: u32,
    /// `cols` values of the new row times `gain`, then the scale word, on a
    /// 16-byte boundary.
    pub out: WindowMut<'w, f32, MetalDevice>,
}

/// A plain residual's hand-on: the next launch's input from the stream as it
/// stands, `cols` values (the stream's length).
pub struct NormNextParams<'w> {
    /// The next launch's weight type, whose lane order the scale is summed
    /// in. F32 has no entry and is refused by name.
    pub quant: Quant,
    /// The stream, whole blocks of `quant`, on a 16-byte boundary.
    pub x: Window<'w, f32, MetalDevice>,
    /// The next norm's gain, the stream's length, on a 16-byte boundary.
    pub gain: Window<'w, f32, MetalDevice>,
    /// The next norm's epsilon.
    pub eps: f32,
    /// The layer the next norm's raise is recorded in.
    pub layer: u32,
    /// The stream times `gain`, then the scale word, on a 16-byte boundary.
    pub out: WindowMut<'w, f32, MetalDevice>,
    /// The fault word a raise lands in.
    pub fault: &'w MetalFaultWord,
}

/// The hidden row a draft step joins, and what the join does with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HiddenRow {
    /// The row as the target's last layer left it, before the output norm.
    Pre,
    /// The row after the target's output norm: the join norms the row by the
    /// output norm's gain first.
    Post,
}

/// The draft's input join: `y = [ norm_ge(e) | norm_gh(h') ]`, `h'` the hidden
/// row `h` or, for [`HiddenRow::Post`], `norm_go(h)`, each norm the bits of
/// [`Kernels::norm_rows`] over one row.
pub struct MtpJoinParams<'w> {
    /// Values in each half: a multiple of four.
    pub cols: usize,
    /// The token's embedding row, `cols` values.
    pub emb: Window<'w, f32, MetalDevice>,
    /// The hidden row, `cols` values.
    pub hid: Window<'w, f32, MetalDevice>,
    /// The embedding half's gain (`pre_fc_norm_embedding`), `cols` values.
    pub gain_emb: Window<'w, f32, MetalDevice>,
    /// The hidden half's gain (`pre_fc_norm_hidden`), `cols` values.
    pub gain_hid: Window<'w, f32, MetalDevice>,
    /// The target's output norm gain, `cols` values; read for
    /// [`HiddenRow::Post`] only.
    pub gain_out: Window<'w, f32, MetalDevice>,
    /// Which hidden row the draft was given.
    pub hidden: HiddenRow,
    /// The output: the embedding half, then the hidden half, `2 * cols` values.
    pub y: WindowMut<'w, f32, MetalDevice>,
    /// The epsilon added to the mean of the squares.
    pub eps: f32,
    /// The fault word a raise lands in.
    pub fault: &'w MetalFaultWord,
    /// The layer a raise is recorded in.
    pub layer: u32,
}

/// Multi-stream MTP input pack (`qwen4exp`): for each row `t` in `0..rows` and
/// stream `s` in `0..streams`, writes `[norm_ge(emb[t]) | norm_gh(hid[t])[s]]`
/// at `(t * streams + s) * (2 * cols)`.
pub struct MtpPackStreamsParams<'w> {
    /// Values per stream (`hidden`): positive multiple of four.
    pub cols: usize,
    /// Residual stream count (4 for `qwen4exp`).
    pub streams: usize,
    /// Number of token rows (`1..`).
    pub rows: usize,
    /// Token embeddings, `rows * cols` values.
    pub emb: Window<'w, f32, MetalDevice>,
    /// Target hyper-connection streams, `rows * streams * cols` values.
    pub hid: Window<'w, f32, MetalDevice>,
    /// Embedding RMS gain (`nextn.enorm.weight`), `cols` values.
    pub gain_emb: Window<'w, f32, MetalDevice>,
    /// Hidden RMS gain (`nextn.hnorm.weight`), `streams * cols` values.
    pub gain_hid: Window<'w, f32, MetalDevice>,
    /// Packed output for `eh_proj`, `rows * streams * 2 * cols` values.
    pub y: WindowMut<'w, f32, MetalDevice>,
    /// RMS epsilon.
    pub eps: f32,
    /// Fault word.
    pub fault: &'w MetalFaultWord,
    /// Layer index for fault reporting.
    pub layer: u32,
}

fn refuse(what: &'static str, detail: impl Into<String>) -> DeviceError {
    super::range(what, detail)
}

impl Kernels {
    /// Encode the draft's input join: one dispatch, one threadgroup. A width
    /// that is not whole float4s, a window that is not the shape or not on a
    /// 16-byte boundary, and a non-finite epsilon are refused by name and
    /// nothing is encoded.
    #[must_use = "a refused launch encoded nothing"]
    pub fn mtp_join(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: MtpJoinParams<'_>,
    ) -> Result<(), DeviceError> {
        let what = WHAT_JOIN;
        if p.cols == 0 || !p.cols.is_multiple_of(4) {
            return Err(refuse(
                what,
                format!("cols {} is not a multiple of four, whole float4s", p.cols),
            ));
        }
        if !p.eps.is_finite() {
            return Err(refuse(what, format!("the epsilon {} is not finite", p.eps)));
        }
        for (name, len) in [
            ("emb", p.emb.len()),
            ("hid", p.hid.len()),
            ("gain_emb", p.gain_emb.len()),
            ("gain_hid", p.gain_hid.len()),
            ("gain_out", p.gain_out.len()),
        ] {
            check_window_len(what, name, len, p.cols)?;
        }
        check_window_len(what, "y", p.y.len(), 2 * p.cols)?;
        for (name, start) in [
            ("emb", p.emb.byte_range()?.start.get()),
            ("hid", p.hid.byte_range()?.start.get()),
            ("gain_emb", p.gain_emb.byte_range()?.start.get()),
            ("gain_hid", p.gain_hid.byte_range()?.start.get()),
            ("gain_out", p.gain_out.byte_range()?.start.get()),
            ("y", p.y.byte_range()?.start.get()),
        ] {
            check_weights_align(what, name, start, WeightAlign::Float4)?;
        }
        let post = u32::from(p.hidden == HiddenRow::Post);
        let args = args_bytes([word(what, "cols", p.cols)?, p.layer, p.eps.to_bits(), post]);
        encoder.set_pipeline(&self.mtp_join);
        let mut slot = Bindings::new(encoder);
        slot.set_all(&[
            Binding::of(&p.emb)?,
            Binding::of(&p.hid)?,
            Binding::of(&p.gain_emb)?,
            Binding::of(&p.gain_hid)?,
            Binding::of(&p.gain_out)?,
            Binding::of_mut(&p.y)?,
            Binding::bytes(args.as_flattened())?,
            p.fault.binding(),
        ])?;
        slot.dispatch_groups(1, 1, self.router_threads())
    }

    /// Encode the multi-stream MTP input pack (`qwen4exp`): one threadgroup per row.
    #[must_use = "a refused launch encoded nothing"]
    pub fn mtp_pack_streams(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: MtpPackStreamsParams<'_>,
    ) -> Result<(), DeviceError> {
        let what = WHAT_PACK;
        if p.rows == 0 || p.streams == 0 {
            return Err(refuse(
                what,
                format!(
                    "rows={} streams={}; both must be positive",
                    p.rows, p.streams
                ),
            ));
        }
        if p.cols == 0 || !p.cols.is_multiple_of(4) {
            return Err(refuse(
                what,
                format!("cols {} is not a multiple of four, whole float4s", p.cols),
            ));
        }
        if !p.eps.is_finite() {
            return Err(refuse(what, format!("the epsilon {} is not finite", p.eps)));
        }
        let wide = p.streams * p.cols;
        check_window_len(what, "emb", p.emb.len(), p.rows * p.cols)?;
        check_window_len(what, "hid", p.hid.len(), p.rows * wide)?;
        check_window_len(what, "gain_emb", p.gain_emb.len(), p.cols)?;
        check_window_len(what, "gain_hid", p.gain_hid.len(), wide)?;
        check_window_len(what, "y", p.y.len(), p.rows * wide * 2)?;
        for (name, start) in [
            ("emb", p.emb.byte_range()?.start.get()),
            ("hid", p.hid.byte_range()?.start.get()),
            ("gain_emb", p.gain_emb.byte_range()?.start.get()),
            ("gain_hid", p.gain_hid.byte_range()?.start.get()),
            ("y", p.y.byte_range()?.start.get()),
        ] {
            check_weights_align(what, name, start, WeightAlign::Float4)?;
        }
        let args = args_bytes([
            word(what, "cols", p.cols)?,
            word(what, "streams", p.streams)?,
            word(what, "rows", p.rows)?,
            p.layer,
            p.eps.to_bits(),
        ]);
        encoder.set_pipeline(&self.mtp_pack_streams);
        let mut slot = Bindings::new(encoder);
        slot.set(Binding::of(&p.emb)?)?;
        slot.set(Binding::of(&p.hid)?)?;
        slot.set(Binding::of(&p.gain_emb)?)?;
        slot.set(Binding::of(&p.gain_hid)?)?;
        slot.set(Binding::of_mut(&p.y)?)?;
        slot.set(Binding::bytes(args.as_flattened())?)?;
        slot.set(p.fault.binding())?;
        slot.dispatch_groups(p.rows, 1, self.router_threads())
    }

    /// Encode the norm of a chunk of rows: one dispatch, a threadgroup a row.
    /// A shape the kernel does not take or a window that is not that shape is
    /// refused by name and nothing is encoded.
    #[must_use = "a refused launch encoded nothing"]
    pub fn norm_rows(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: NormRowsParams<'_>,
    ) -> Result<(), DeviceError> {
        self.encode_rows(encoder, WHAT, &self.norm_rows, &p, None, None)
    }

    /// Encode the sandwich residual of a chunk of rows: one dispatch, a
    /// threadgroup a row, the shapes and refusals of [`Kernels::norm_rows`].
    /// A scale that is not finite is refused by name too.
    #[must_use = "a refused launch encoded nothing"]
    pub fn norm_add_rows(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: NormAddRowsParams<'_>,
    ) -> Result<(), DeviceError> {
        self.encode_join(encoder, WHAT_ADD, &self.norm_add_rows, &p, None)
    }

    /// Encode a one-row sandwich join and the next launch's input: one
    /// dispatch, one threadgroup. The join's shapes and refusals are
    /// [`Kernels::norm_add_rows`]'; a row count other than 1, columns that
    /// are not whole blocks of `quant`, a next epsilon that is not finite and
    /// an output shorter than `cols + 1` are refused by name too.
    #[must_use = "a refused launch encoded nothing"]
    pub fn norm_add_next(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: NormAddNextParams<'_>,
    ) -> Result<(), DeviceError> {
        let n = &p.join.norm;
        if n.rows != 1 {
            return Err(refuse(
                WHAT_NEXT,
                format!("{} rows, the join hands one row on", n.rows),
            ));
        }
        let Some(family) = self.dense_family(p.quant) else {
            return Err(refuse(
                WHAT_NEXT,
                format!("{} has no entry", p.quant.name()),
            ));
        };
        if !n.cols.is_multiple_of(p.quant.values_per_block()) {
            return Err(refuse(
                WHAT_NEXT,
                format!("cols {} are not whole blocks of {}", n.cols, p.quant.name()),
            ));
        }
        if !p.eps.is_finite() {
            return Err(refuse(
                WHAT_NEXT,
                format!("the next eps {} is not finite", p.eps),
            ));
        }
        check_window_len(WHAT_NEXT, "gain", p.gain.len(), n.cols)?;
        check_window_len(WHAT_NEXT, "out", p.out.len(), n.cols + 1)?;
        for (name, start) in [
            ("gain", p.gain.byte_range()?.start.get()),
            ("out", p.out.byte_range()?.start.get()),
        ] {
            check_weights_align(WHAT_NEXT, name, start, WeightAlign::Float4)?;
        }
        let next = args_bytes([p.eps.to_bits(), p.layer]);
        self.encode_join(
            encoder,
            WHAT_NEXT,
            family.norm_add_next(),
            &p.join,
            Some((&p.gain, &p.out, &next)),
        )
    }

    /// Encode a plain residual's hand-on: one dispatch, one threadgroup of
    /// the router's thread count. A type with no entry, a stream that is not
    /// whole blocks of `quant`, a next epsilon that is not finite, a gain
    /// other than the stream's length, an output other than `cols + 1` and a
    /// window off a 16-byte boundary are refused by name, and nothing is
    /// encoded.
    #[must_use = "a refused launch encoded nothing"]
    pub fn norm_next(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        p: NormNextParams<'_>,
    ) -> Result<(), DeviceError> {
        let Some(family) = self.dense_family(p.quant) else {
            return Err(refuse(
                WHAT_PLAIN,
                format!("{} has no entry", p.quant.name()),
            ));
        };
        let cols = p.x.len().0;
        if cols == 0 || !cols.is_multiple_of(p.quant.values_per_block()) {
            return Err(refuse(
                WHAT_PLAIN,
                format!("cols {cols} are not whole blocks of {}", p.quant.name()),
            ));
        }
        if !p.eps.is_finite() {
            return Err(refuse(
                WHAT_PLAIN,
                format!("the next eps {} is not finite", p.eps),
            ));
        }
        check_window_len(WHAT_PLAIN, "gain", p.gain.len(), cols)?;
        check_window_len(WHAT_PLAIN, "out", p.out.len(), cols + 1)?;
        for (name, start) in [
            ("x", p.x.byte_range()?.start.get()),
            ("gain", p.gain.byte_range()?.start.get()),
            ("out", p.out.byte_range()?.start.get()),
        ] {
            check_weights_align(WHAT_PLAIN, name, start, WeightAlign::Float4)?;
        }
        let args = args_bytes([word(WHAT_PLAIN, "cols", cols)?, p.eps.to_bits(), p.layer]);
        encoder.set_pipeline(family.norm_next());
        let mut slot = Bindings::new(encoder);
        slot.set_all(&[
            Binding::of(&p.x)?,
            Binding::of(&p.gain)?,
            Binding::of_mut(&p.out)?,
            Binding::bytes(args.as_flattened())?,
            p.fault.binding(),
        ])?;
        slot.dispatch_groups(1, 1, self.router_threads())
    }

    /// A join with its next launch's input windows and argument words.
    fn encode_join(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        what: &'static str,
        pipeline: &Pipeline,
        p: &NormAddRowsParams<'_>,
        next: Next<'_, '_>,
    ) -> Result<(), DeviceError> {
        if !p.add.is_finite() {
            return Err(refuse(
                what,
                format!("the add scale {} is not finite", p.add),
            ));
        }
        self.encode_rows(encoder, what, pipeline, &p.norm, Some(p.add), next)
    }

    fn encode_rows(
        &self,
        encoder: &mut ComputeEncoder<'_>,
        what: &'static str,
        pipeline: &Pipeline,
        p: &NormRowsParams<'_>,
        add: Option<f32>,
        next: Next<'_, '_>,
    ) -> Result<(), DeviceError> {
        if p.rows == 0 {
            return Err(refuse(what, "rows of 0"));
        }
        if p.cols == 0 || !p.cols.is_multiple_of(4) {
            return Err(refuse(
                what,
                format!("cols {} is not a multiple of four, whole float4s", p.cols),
            ));
        }
        for (name, stride) in [("x", p.x_stride), ("y", p.y_stride)] {
            if !stride.is_multiple_of(4) {
                return Err(refuse(
                    what,
                    format!("the {name} stride {stride} is not a multiple of four floats"),
                ));
            }
        }
        check_strided(what, "x", p.x.len(), p.rows, p.x_stride, p.cols)?;
        check_strided(what, "y", p.y.len(), p.rows, p.y_stride, p.cols)?;
        check_window_len(what, "gain", p.gain.len(), p.cols)?;
        for (name, start) in [
            ("x", p.x.byte_range()?.start.get()),
            ("gain", p.gain.byte_range()?.start.get()),
            ("y", p.y.byte_range()?.start.get()),
        ] {
            check_weights_align(what, name, start, WeightAlign::Float4)?;
        }
        // The add scale is the sixth word, sent only by the sandwich residual.
        let args = args_bytes([
            word(what, "cols", p.cols)?,
            p.layer,
            p.eps.to_bits(),
            word(what, "the x stride", p.x_stride)?,
            word(what, "the y stride", p.y_stride)?,
            add.map_or(0, f32::to_bits),
        ]);
        let sent = &args[..SHARED_WORDS + usize::from(add.is_some())];
        encoder.set_pipeline(pipeline);
        let mut slot = Bindings::new(encoder);
        slot.set_all(&[
            Binding::of(&p.x)?,
            Binding::of(&p.gain)?,
            Binding::of_mut(&p.y)?,
            Binding::bytes(sent.as_flattened())?,
            p.fault.binding(),
        ])?;
        if let Some((gain, out, words)) = next {
            slot.set_all(&[
                Binding::of(gain)?,
                Binding::of_mut(out)?,
                Binding::bytes(words.as_flattened())?,
            ])?;
        }
        slot.dispatch_groups(p.rows, 1, self.router_threads())
    }
}

#[cfg(test)]
mod tests {
    use bloomery_device::fault::FaultWord;
    use bloomery_device::{Buffer, Elems};

    use super::*;
    use crate::buffer::MetalBuffer;
    use crate::device::MetalDevice;
    use crate::instance::QWEN4_35B_A3B;

    #[test]
    fn mtp_pack_streams_matches_cpu_reference() {
        let device = MetalDevice::open(&QWEN4_35B_A3B).expect("metal device");
        let kernels = Kernels::new(&device).expect("kernels");
        let stream = device.new_stream().expect("stream");
        let cols = 16usize;
        let streams = 4usize;
        let rows = 3usize;
        let wide = streams * cols;
        let eps = 1e-6f32;

        let emb: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.13 - 1.7).sin())
            .collect();
        let hid: Vec<f32> = (0..rows * wide)
            .map(|i| ((i as f32) * 0.07 + 0.5).cos() * 2.0)
            .collect();
        let gain_e: Vec<f32> = (0..cols).map(|i| 0.5 + (i as f32) * 0.05).collect();
        let gain_h: Vec<f32> = (0..wide).map(|i| 1.2 - (i as f32) * 0.01).collect();

        let mut expected = vec![0.0f32; rows * wide * 2];
        for t in 0..rows {
            let er = &emb[t * cols..(t + 1) * cols];
            let hr = &hid[t * wide..(t + 1) * wide];
            let se = 1.0f32 / (er.iter().map(|v| v * v).sum::<f32>() / cols as f32 + eps).sqrt();
            let sh = 1.0f32 / (hr.iter().map(|v| v * v).sum::<f32>() / wide as f32 + eps).sqrt();
            for s in 0..streams {
                let dst = &mut expected[(t * streams + s) * (2 * cols)..][..2 * cols];
                for d in 0..cols {
                    dst[d] = (er[d] * se) * gain_e[d];
                    dst[cols + d] = (hr[s * cols + d] * sh) * gain_h[s * cols + d];
                }
            }
        }

        let mut b_emb = MetalBuffer::<f32>::new(device.handle(), Elems(emb.len())).unwrap();
        let mut b_hid = MetalBuffer::<f32>::new(device.handle(), Elems(hid.len())).unwrap();
        let mut b_ge = MetalBuffer::<f32>::new(device.handle(), Elems(gain_e.len())).unwrap();
        let mut b_gh = MetalBuffer::<f32>::new(device.handle(), Elems(gain_h.len())).unwrap();
        let mut b_y = MetalBuffer::<f32>::new(device.handle(), Elems(expected.len())).unwrap();
        b_emb.write(&emb).unwrap();
        b_hid.write(&hid).unwrap();
        b_ge.write(&gain_e).unwrap();
        b_gh.write(&gain_h).unwrap();
        let fault = MetalFaultWord::new(device.handle()).unwrap();
        fault.clear(&stream).unwrap();

        let mut rec = stream.begin().unwrap().open_token_encoder().unwrap();
        rec.encoder(|enc| {
            kernels.mtp_pack_streams(
                enc,
                MtpPackStreamsParams {
                    cols,
                    streams,
                    rows,
                    emb: b_emb.window(Elems(0), b_emb.len())?,
                    hid: b_hid.window(Elems(0), b_hid.len())?,
                    gain_emb: b_ge.window(Elems(0), b_ge.len())?,
                    gain_hid: b_gh.window(Elems(0), b_gh.len())?,
                    y: b_y.window_mut(Elems(0), b_y.len())?,
                    eps,
                    fault: &fault,
                    layer: 40,
                },
            )
        })
        .unwrap();
        let (recording, _) = rec.finish();
        let sig = stream.submit_signalled(recording).unwrap();
        let _ = stream.settle(sig).unwrap();
        assert!(fault.read(&stream).unwrap().is_none());

        let mut got = vec![0.0f32; expected.len()];
        b_y.pages().read_at(Elems(0), &mut got).unwrap();
        let max_err = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "max_err={max_err}");
    }
}
