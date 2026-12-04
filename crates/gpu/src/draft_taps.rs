//! The taps a block draft reads: the rows entering the layers it names (HF's
//! `hidden_states[L]`), laid by a body's walks into one device buffer and
//! read back by its session. A body holds one [`DraftTaps`] a kind of walk,
//! copies each tapped layer's rows in with [`DraftTaps::enter`] (launched in
//! a capture as in an eager walk), and plans what a read may ask for where
//! the host plans the walk ([`DraftTaps::plan`]). `n_layer` is the count of
//! hidden states the body can lay in: the layers' when the last layer's
//! output is not one, one more when it is.
//!
//! The buffer is `[tap][row][hidden]` f32, `rows_cap` rows a tap, so one
//! tapped layer's rows of a walk are one contiguous device copy; the
//! readback interleaves them into a position's row of the taps' layers in
//! the order they were named.

use crate::DeviceBufferRaw;
use crate::GpuError;
use crate::model::fit::FIT_RESERVE;
use crate::tensor::{Window, WindowMut, host_filled};
use cuda_core::{CudaStream, DeviceBuffer};

const WHAT: &str = "draft_taps";

/// Where a tapped prompt call hands its rows: the first position they hold,
/// then one tapped row a position.
pub type TapRowsSink<'a> = dyn FnMut(u32, &[f32]) -> Result<(), GpuError> + 'a;

/// The floats of the taps' buffer for `layers` (`rows_cap` rows of `hidden`
/// values a layer), once the layers are checked: strictly rising, each below
/// `n_layer`; and the bytes with [`FIT_RESERVE`] more within `free`. Each
/// refusal is by name.
fn buffer_len(
    layers: &[usize],
    n_layer: usize,
    (hidden, rows_cap): (usize, usize),
    free: usize,
) -> Result<usize, GpuError> {
    if layers.windows(2).any(|w| w[0] >= w[1]) {
        return Err(GpuError::shape(
            WHAT,
            format!("tapped layers {layers:?} are not strictly rising"),
        ));
    }
    if let Some(&l) = layers.iter().find(|&&l| l >= n_layer) {
        return Err(GpuError::shape(
            WHAT,
            format!("tapped layer {l} of a model of {n_layer} layers"),
        ));
    }
    let len = rows_cap
        .checked_mul(layers.len())
        .and_then(|n| n.checked_mul(hidden))
        .ok_or_else(|| GpuError::shape(WHAT, "the taps' buffer overflows usize"))?;
    let need = len * size_of::<f32>();
    if need + FIT_RESERVE > free {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "the taps at {layers:?} ({rows_cap} rows of {hidden} values a layer) need {need} \
                 bytes and {FIT_RESERVE} more stay free for what the load allocates after them; \
                 the card has {free} free"
            ),
        ));
    }
    Ok(len)
}

/// The tapped layers and their buffer.
pub struct DraftTaps {
    layers: Vec<usize>,
    hidden: usize,
    rows_cap: usize,
    buf: DeviceBuffer<f32>,
    /// The rows the last walk laid in, set where the host plans the walk (a
    /// replayed graph runs no host code): what a read may ask for.
    last: usize,
    /// Host memory [`DraftTaps::read_into`] lands its copies in: one tap's
    /// rows, the device copy's destination.
    stage: Vec<f32>,
    /// What [`DraftTaps::read_into`] returns: the rows of every tap side by
    /// side. Both are kept between reads, every page written
    /// ([`DraftTaps::warm_host`]), so a read allocates and faults in nothing.
    rows_out: Vec<f32>,
}

impl DraftTaps {
    /// The buffer for taps at `layers` (strictly rising, each below
    /// `n_layer`) of a body of `hidden` values a row and walks of up to
    /// `rows_cap` rows, against `free` device bytes with [`FIT_RESERVE`]
    /// left ([`buffer_len`]).
    pub fn new(
        stream: &CudaStream,
        layers: &[usize],
        n_layer: usize,
        (hidden, rows_cap): (usize, usize),
        free: usize,
    ) -> Result<DraftTaps, GpuError> {
        let len = buffer_len(layers, n_layer, (hidden, rows_cap), free)?;
        Ok(DraftTaps {
            layers: layers.to_vec(),
            hidden,
            rows_cap,
            buf: DeviceBuffer::<f32>::zeroed(stream, len)?,
            last: 0,
            stage: Vec::new(),
            rows_out: Vec::new(),
        })
    }

    /// Size the host memory of [`DraftTaps::read_into`] for reads of up to
    /// `rows` rows (at most the buffer's), every page written: load-time
    /// work, so the first read of a served request meets memory that is
    /// already the process's and not pages the kernel hands over one fault
    /// at a time.
    pub fn warm_host(&mut self, rows: usize) {
        self.host_for(rows.min(self.rows_cap));
    }

    /// The host memory for reads of `rows` rows, grown (and filled) only
    /// when it holds fewer.
    fn host_for(&mut self, rows: usize) {
        let (stage, out) = (rows * self.hidden, rows * self.width());
        if self.stage.len() < stage {
            self.stage = host_filled(stage);
        }
        if self.rows_out.len() < out {
            self.rows_out = host_filled(out);
        }
    }

    /// The tapped layers, in the order they were named.
    #[must_use]
    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    /// Floats one position's tapped row holds.
    #[must_use]
    pub fn width(&self) -> usize {
        self.layers.len() * self.hidden
    }

    /// Device bytes of the taps' buffer.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.buf.num_bytes()
    }

    /// The tap slot of `layer`, if it is tapped.
    #[must_use]
    pub fn slot(&self, layer: usize) -> Option<usize> {
        self.layers.iter().position(|&l| l == layer)
    }

    /// The walk about to run lays in `rows` rows: what [`DraftTaps::read`]
    /// may ask for until the next walk is planned.
    pub fn plan(&mut self, rows: usize) {
        self.last = rows;
    }

    /// Byte offset of row `row` of tap slot `slot`.
    fn offset(&self, slot: usize, row: usize) -> usize {
        (slot * self.rows_cap + row) * self.hidden * size_of::<f32>()
    }

    /// Enqueue the copy of the first `m` rows of `x`, the rows entering the
    /// layer of `slot`, into the slot's rows. One device copy, launched in a
    /// capture as in an eager walk.
    pub fn enter(
        &mut self,
        stream: &CudaStream,
        slot: usize,
        x: &DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        self.enter_at(stream, slot, x, (0, m))
    }

    /// [`DraftTaps::enter`] into the slot's rows from `at`: the chunk of a
    /// walk planned over several, whose rows are `at ..` of the plan.
    pub fn enter_at(
        &mut self,
        stream: &CudaStream,
        slot: usize,
        x: &DeviceBuffer<f32>,
        (at, m): (usize, usize),
    ) -> Result<(), GpuError> {
        let hidden = self.hidden;
        let mut dst = self.slot_window_mut(slot, at, m)?;
        let src = Window::<f32>::of(x, 0, m * hidden)?;
        dst.copy_from_device_raw(&src, stream)?;
        Ok(())
    }

    /// Mutable device window of rows `at .. at + m` of tap slot `slot`
    /// (`m * hidden` f32 values), for a body that computes its tapped rows
    /// directly into the tap buffer (e.g., hyper-connection stream mean).
    pub fn slot_window_mut(
        &mut self,
        slot: usize,
        at: usize,
        m: usize,
    ) -> Result<WindowMut<'_, f32>, GpuError> {
        if m == 0 || at + m > self.rows_cap {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a walk of {m} rows from row {at} over taps of {} rows (set the taps again \
                     after a larger walk)",
                    self.rows_cap
                ),
            ));
        }
        let len = m * self.hidden;
        let off = self.offset(slot, at);
        WindowMut::<f32>::of_mut(&mut self.buf, off, len)
    }

    /// Rows `from .. from + rows` of the last walk, one [`DraftTaps::width`]
    /// row each, a position's taps in the order the layers were named.
    /// Blocking. Refused by name past the rows the last walk laid in.
    pub fn read(
        &self,
        stream: &CudaStream,
        from: usize,
        rows: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.check_rows(from, rows)?;
        let mut out = vec![0f32; rows * self.width()];
        self.gather(stream, from, &mut vec![0f32; rows * self.hidden], &mut out)?;
        Ok(out)
    }

    /// [`DraftTaps::read`] into the host memory the taps keep
    /// ([`DraftTaps::warm_host`]): the rows are valid until the next read.
    /// Blocking. Refused by name past the rows the last walk laid in.
    pub fn read_into(
        &mut self,
        stream: &CudaStream,
        from: usize,
        rows: usize,
    ) -> Result<&[f32], GpuError> {
        self.check_rows(from, rows)?;
        self.host_for(rows);
        let (hidden, width) = (self.hidden, self.width());
        let mut stage = std::mem::take(&mut self.stage);
        let mut out = std::mem::take(&mut self.rows_out);
        let r = self.gather(
            stream,
            from,
            &mut stage[..rows * hidden],
            &mut out[..rows * width],
        );
        self.stage = stage;
        self.rows_out = out;
        r?;
        Ok(&self.rows_out[..rows * width])
    }

    /// Refused by name unless `from .. from + rows` are rows the last walk
    /// laid in.
    fn check_rows(&self, from: usize, rows: usize) -> Result<(), GpuError> {
        if rows == 0 || from + rows > self.last {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "rows {from}..{} of the last walk, which laid in {} (a walk before the read)",
                    from + rows,
                    self.last
                ),
            ));
        }
        Ok(())
    }

    /// The rows `from ..` of every tap into `out` (a position's taps side by
    /// side), each tap's rows through `stage` (`rows · hidden` values) as one
    /// device copy.
    fn gather(
        &self,
        stream: &CudaStream,
        from: usize,
        stage: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let width = self.width();
        for slot in 0..self.layers.len() {
            Window::<f32>::of(&self.buf, self.offset(slot, from), stage.len())?
                .copy_to_host(stream, stage)?;
            for (r, row) in stage.chunks_exact(self.hidden).enumerate() {
                let at = r * width + slot * self.hidden;
                out[at..at + self.hidden].copy_from_slice(row);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{DraftTaps, FIT_RESERVE, buffer_len};
    use cuda_core::DeviceBuffer;

    /// Qwen3.6-35B-A3B's shape: 40 layers of 2,048 values, a 4,096-row
    /// ubatch arena.
    const SHAPE: (usize, usize) = (2048, 4096);

    /// The buffer is `rows_cap · taps · hidden` floats, and a card with
    /// exactly its bytes and the reserve holds it.
    #[test]
    fn the_buffer_holds_a_row_of_every_tap_and_fits_to_the_reserve() {
        let layers = [0, 9, 19, 29, 39];
        let len = buffer_len(&layers, 40, SHAPE, usize::MAX / 2).unwrap();
        assert_eq!(len, 4096 * 5 * 2048);
        let need = len * 4;
        assert!(buffer_len(&layers, 40, SHAPE, need + FIT_RESERVE).is_ok());
        let short = buffer_len(&layers, 40, SHAPE, need + FIT_RESERVE - 1).unwrap_err();
        assert!(short.to_string().contains("stay free"), "{short}");
    }

    /// Layers out of order, repeated or past the model are refused by name.
    #[test]
    fn layers_out_of_order_or_past_the_model_are_refused_by_name() {
        let free = usize::MAX / 2;
        for bad in [&[3usize, 3][..], &[5, 2][..]] {
            let e = buffer_len(bad, 40, SHAPE, free).unwrap_err();
            assert!(e.to_string().contains("strictly rising"), "{e}");
        }
        let e = buffer_len(&[0, 40], 40, SHAPE, free).unwrap_err();
        assert!(e.to_string().contains("layer 40 of a model of 40"), "{e}");
        assert!(buffer_len(&[0, 39], 40, SHAPE, free).is_ok());
    }

    /// A read into the memory the taps keep returns the rows the owned read does, and every
    /// read lands in the memory the load sized: a warmed read allocates nothing.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_read_into_the_kept_memory_equals_the_owned_read_and_reuses_it() {
        let (_ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let (hidden, rows_cap, layers) = (3, 4, [0, 2]);
        let mut taps = DraftTaps::new(&stream, &layers, 3, (hidden, rows_cap), usize::MAX / 2)
            .expect("the taps");
        for slot in 0..layers.len() {
            let x: Vec<f32> = (0..rows_cap * hidden)
                .map(|i| (slot * 100 + i) as f32)
                .collect();
            let dev = DeviceBuffer::from_host(&stream, &x).expect("a walk's rows");
            taps.enter(&stream, slot, &dev, rows_cap)
                .expect("the copy in");
        }
        taps.plan(rows_cap);
        taps.warm_host(rows_cap);
        let want = taps.read(&stream, 1, 3).expect("the owned read");
        assert_eq!(want[..3], [3.0, 4.0, 5.0], "row 1 of tap 0 first");
        assert_eq!(want[3..6], [103.0, 104.0, 105.0], "then row 1 of tap 1");
        let whole = taps.read_into(&stream, 0, rows_cap).expect("a whole read");
        let kept = whole.as_ptr();
        assert_eq!(
            whole[hidden * 2..hidden * 2 + 6],
            want[..6],
            "rows 1 of both taps"
        );
        let part = taps.read_into(&stream, 1, 3).expect("a partial read");
        assert_eq!(part, want, "the kept read is the owned read");
        assert_eq!(
            part.as_ptr(),
            kept,
            "the partial read lands in the same memory"
        );
        assert!(
            taps.read_into(&stream, 2, rows_cap).is_err(),
            "rows past the walk's are refused by name"
        );
    }
}
