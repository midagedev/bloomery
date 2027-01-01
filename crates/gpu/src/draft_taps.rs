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
use crate::tensor::{Pitched, Window, WindowMut, dtod_2d, dtoh_2d, host_filled};
use cuda_core::{CudaContext, CudaEvent, CudaStream, DeviceBuffer, PinnedHostBuffer};
use model::arch::dflash2::FeatureTap;
use std::sync::Arc;

const WHAT: &str = "draft_taps";

/// Where a tapped prompt call hands its rows: the first position they hold,
/// then one tapped row a position.
pub type TapRowsSink<'a> = dyn FnMut(u32, &[f32]) -> Result<(), GpuError> + 'a;

/// [`TapRowsSink`] for a draft on the same card: the first position, then the rows where they lie.
pub type CardTapsSink<'a> = dyn FnMut(u32, CardTaps<'_>) -> Result<(), GpuError> + 'a;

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
    ctx: Arc<CudaContext>,
    layers: Vec<usize>,
    /// Where a hyper-connection body takes a tapped layer's row.
    point: FeatureTap,
    hidden: usize,
    rows_cap: usize,
    buf: DeviceBuffer<f32>,
    /// The rows the last walk laid in, set where the host plans the walk (a
    /// replayed graph runs no host code): what a read may ask for.
    last: usize,
    /// Where they lie, for a walk that lays its last rows alone
    /// ([`DraftTaps::plan_from`]).
    laid: Laid,
    /// Pinned host memory [`DraftTaps::read_into`] lands its single 2D async
    /// D2H copy in: `[tap][row][hidden]`, grown once via [`DraftTaps::warm_host`]
    /// or on first read.
    stage: Option<PinnedHostBuffer<f32>>,
    /// Completion event for the async 2D D2H copy into `stage`.
    copied: CudaEvent,
    /// What [`DraftTaps::read_into`] returns: the rows of every tap side by
    /// side. Both are kept between reads, every page written
    /// ([`DraftTaps::warm_host`]), so a read allocates and faults in nothing.
    rows_out: Vec<f32>,
}

impl Drop for DraftTaps {
    fn drop(&mut self) {
        let _ = self.copied.synchronize();
    }
}

/// Where a walk's rows lie in the buffer: those from its row `skip` on, from
/// the buffer's row `at`. The whole walk from the buffer's first row by
/// default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Laid {
    skip: usize,
    at: usize,
}

impl Laid {
    /// The part of the walk's rows `r0 .. r0 + m` the buffer takes: the rows
    /// of it passed over, the buffer's row of the next one and how many they
    /// are; `None` where it takes none.
    fn part(&self, r0: usize, m: usize) -> Option<(usize, usize, usize)> {
        let over = self.skip.saturating_sub(r0);
        (over < m).then(|| (over, self.at + r0 + over - self.skip, m - over))
    }
}

/// Rows of the last walk, its first or a run of them ([`CardTaps::past`]), still on the card: a draft on the same card takes
/// them with [`CardTaps::lay`] and no host copy.
pub struct CardTaps<'a> {
    taps: &'a mut DraftTaps,
    stream: &'a CudaStream,
    from: usize,
    rows: usize,
}

impl CardTaps<'_> {
    /// The rows after the first `n`. Refused by name where that leaves none.
    pub fn past(self, n: usize) -> Result<Self, GpuError> {
        if n >= self.rows {
            return Err(GpuError::shape(
                WHAT,
                format!("the rows past {n} of {} tapped rows", self.rows),
            ));
        }
        Ok(CardTaps {
            from: self.from + n,
            rows: self.rows - n,
            ..self
        })
    }

    /// The `rows` rows from the `from`-th on. Refused by name where these do not hold them, or for no rows.
    pub fn run(&mut self, from: usize, rows: usize) -> Result<CardTaps<'_>, GpuError> {
        if rows == 0 || from + rows > self.rows {
            return Err(GpuError::shape(
                WHAT,
                format!("rows {from}..{} of {} tapped rows", from + rows, self.rows),
            ));
        }
        Ok(CardTaps {
            taps: self.taps,
            stream: self.stream,
            from: self.from + from,
            rows,
        })
    }

    /// The rows, and the floats of one.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.taps.width())
    }

    /// Enqueue on `to`, behind the walk that laid the rows in, their copy to the front of `dst`, one row of every tap a
    /// position ([`DraftTaps::read_into`]'s layout). The walk's stream waits for the copy before its next work, so the next
    /// walk may lay its rows over these.
    pub fn lay(self, to: &CudaStream, dst: &mut DeviceBuffer<u32>) -> Result<(), GpuError> {
        let CardTaps {
            taps,
            stream,
            from,
            rows,
        } = self;
        let word = size_of::<f32>();
        let (row, width) = (taps.hidden * word, taps.width() * word);
        taps.copied.record(stream)?;
        to.wait(&taps.copied)?;
        let shape = Pitched {
            width: row,
            rows,
            dev_pitch: row,
            host_pitch: width,
        };
        let laid = (0..taps.layers.len()).try_for_each(|slot| {
            dtod_2d(
                to,
                (&taps.buf, taps.laid_at(slot, from)),
                (&mut *dst, slot * row),
                shape,
            )
        });
        // Also behind a copy that was refused: the ones before it still run.
        taps.copied.record(to)?;
        stream.wait(&taps.copied)?;
        laid
    }
}

impl DraftTaps {
    /// The first `rows` rows of the last walk on `stream`, for [`CardTaps::lay`]. Refused as [`DraftTaps::read_into`].
    pub fn on_card<'a>(
        &'a mut self,
        stream: &'a CudaStream,
        rows: usize,
    ) -> Result<CardTaps<'a>, GpuError> {
        self.run_on_card(stream, 0, rows)
    }

    /// [`DraftTaps::on_card`] of the `rows` rows from the walk's row `from`
    /// on, which a walk that lays its last rows alone holds
    /// ([`DraftTaps::plan_from`]).
    pub fn run_on_card<'a>(
        &'a mut self,
        stream: &'a CudaStream,
        from: usize,
        rows: usize,
    ) -> Result<CardTaps<'a>, GpuError> {
        self.check_rows(from, rows)?;
        Ok(CardTaps {
            taps: self,
            stream,
            from,
            rows,
        })
    }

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
        let ctx = Arc::clone(stream.context());
        let copied = ctx.new_event_with_flags(None)?;
        Ok(DraftTaps {
            ctx,
            layers: layers.to_vec(),
            point: FeatureTap::LayerInput,
            hidden,
            rows_cap,
            buf: DeviceBuffer::<f32>::zeroed(stream, len)?,
            last: 0,
            laid: Laid::default(),
            stage: None,
            copied,
            rows_out: Vec::new(),
        })
    }

    /// Size the host memory of [`DraftTaps::read_into`] for reads of up to
    /// `rows` rows (at most the buffer's), every page written: load-time
    /// work, so the first read of a served request meets memory that is
    /// already the process's and not pages the kernel hands over one fault
    /// at a time.
    pub fn warm_host(&mut self, rows: usize) -> Result<(), GpuError> {
        self.host_for(rows.min(self.rows_cap))
    }

    /// The host memory for reads of `rows` rows, grown (and filled) only
    /// when it holds fewer.
    fn host_for(&mut self, rows: usize) -> Result<(), GpuError> {
        let out = rows * self.width();
        if self.stage.as_ref().is_none_or(|b| b.len() < out) {
            self.copied.synchronize()?;
            self.stage = Some(crate::tensor::pinned_zeroed(
                &self.ctx,
                out,
                "cuMemAllocHost (the draft's taps)",
            )?);
        }
        if self.rows_out.len() < out {
            self.rows_out = host_filled(out);
        }
        Ok(())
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

    /// The taps with each tapped layer's row taken at `point`.
    #[must_use]
    pub fn at(mut self, point: FeatureTap) -> DraftTaps {
        self.point = point;
        self
    }

    /// How many of a hyper-connection walk's tap nodes are copies of rows the
    /// walk already holds (every attention input, and the embedding entering
    /// layer 0); the others are stream-mean launches.
    #[must_use]
    pub fn copies(&self) -> usize {
        match self.point {
            FeatureTap::AttnInput => self.layers.len(),
            FeatureTap::LayerInput => usize::from(self.slot(0).is_some()),
        }
    }

    /// The tap slot of `layer` when it is tapped at `point`.
    #[must_use]
    pub fn slot_at(&self, layer: usize, point: FeatureTap) -> Option<usize> {
        self.slot(layer).filter(|_| self.point == point)
    }

    /// The walk about to run lays in `rows` rows: what [`DraftTaps::read_into`]
    /// may ask for until the next walk is planned.
    pub fn plan(&mut self, rows: usize) {
        self.last = rows;
        self.laid = Laid::default();
    }

    /// [`DraftTaps::plan`] for a walk of `rows` rows that lays those from
    /// `skip` on alone, from the buffer's row `at`: one of several walks
    /// whose rows stand in the buffer together until each is read. A read
    /// before `skip` is refused by name. Refused by name past the buffer's
    /// rows.
    pub fn plan_from(&mut self, rows: usize, skip: usize, at: usize) -> Result<(), GpuError> {
        let skip = skip.min(rows);
        if at + (rows - skip) > self.rows_cap {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "rows {skip}..{rows} of a walk from row {at} of taps of {} rows",
                    self.rows_cap
                ),
            ));
        }
        self.last = rows;
        self.laid = Laid { skip, at };
        Ok(())
    }

    /// The part of the walk's rows `r0 .. r0 + m` the taps take: how many
    /// of them come before it, the buffer's row it starts at
    /// ([`DraftTaps::slot_window_mut`], [`DraftTaps::enter_at`]) and its
    /// rows; `None` where they take none ([`DraftTaps::plan_from`]).
    #[must_use]
    pub fn part(&self, r0: usize, m: usize) -> Option<(usize, usize, usize)> {
        self.laid.part(r0, m)
    }

    /// The rows the buffer holds a tap.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows_cap
    }

    /// Byte offset of the buffer's row `row` of tap slot `slot`.
    fn offset(&self, slot: usize, row: usize) -> usize {
        (slot * self.rows_cap + row) * self.hidden * size_of::<f32>()
    }

    /// Byte offset of the last walk's row `row` of tap slot `slot`, a row it
    /// laid ([`DraftTaps::check_rows`]).
    fn laid_at(&self, slot: usize, row: usize) -> usize {
        self.offset(slot, self.laid.at + row - self.laid.skip)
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
    #[cfg(test)]
    pub(crate) fn read(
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

    /// Rows `from .. from + rows` of the last walk into the host memory the
    /// taps keep ([`DraftTaps::warm_host`]): the rows are valid until the next
    /// read. Blocking. Refused by name past the rows the last walk laid in.
    pub fn read_into(
        &mut self,
        stream: &CudaStream,
        from: usize,
        rows: usize,
    ) -> Result<&[f32], GpuError> {
        self.check_rows(from, rows)?;
        self.host_for(rows)?;
        let n_taps = self.layers.len();
        let hidden = self.hidden;
        let width = self.width();
        let span = rows * hidden;
        let total = rows * width;
        let dev_off = self.laid_at(0, from);
        let stage = self
            .stage
            .as_mut()
            .expect("host_for allocated stage for at least `total` floats");
        let row_bytes = span * size_of::<f32>();
        let shape = Pitched {
            width: row_bytes,
            rows: n_taps,
            dev_pitch: self.rows_cap * hidden * size_of::<f32>(),
            host_pitch: row_bytes,
        };
        let host_bytes = total * size_of::<f32>();
        // SAFETY: `stage` is pinned memory of at least `total` floats; we
        // record and synchronize `self.copied` right below before reading.
        unsafe {
            dtoh_2d(
                stream,
                &self.buf,
                dev_off,
                stage.as_mut_slice().as_mut_ptr().cast(),
                host_bytes,
                shape,
            )?;
        }
        self.copied.record(stream)?;
        self.copied.synchronize()?;
        let src = &stage.as_slice()[..total];
        let out = &mut self.rows_out[..total];
        for slot in 0..n_taps {
            let slot_src = &src[slot * span..(slot + 1) * span];
            for (r, row) in slot_src.chunks_exact(hidden).enumerate() {
                let at = r * width + slot * hidden;
                out[at..at + hidden].copy_from_slice(row);
            }
        }
        Ok(&self.rows_out[..total])
    }

    /// Refused by name unless `from .. from + rows` are rows the last walk
    /// laid in.
    fn check_rows(&self, from: usize, rows: usize) -> Result<(), GpuError> {
        if rows == 0 || from < self.laid.skip || from + rows > self.last {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "rows {from}..{} of the last walk, which laid in {}..{} (a walk before the \
                     read)",
                    from + rows,
                    self.laid.skip,
                    self.last
                ),
            ));
        }
        Ok(())
    }

    /// The rows `from ..` of every tap into `out` (a position's taps side by
    /// side), each tap's rows through `stage` (`rows · hidden` values) as one
    /// device copy.
    #[cfg(test)]
    fn gather(
        &self,
        stream: &CudaStream,
        from: usize,
        stage: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), GpuError> {
        let width = self.width();
        for slot in 0..self.layers.len() {
            Window::<f32>::of(&self.buf, self.laid_at(slot, from), stage.len())?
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
    use super::{DraftTaps, FIT_RESERVE, Laid, buffer_len};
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

    /// A walk laid whole takes every run where its rows are. One that lays its rows from 1,000 on, from the
    /// buffer's row 30, takes nothing of a run before them, the end of the run they begin in and the next
    /// run whole, one behind the other. Mutant: `at + r0 + over` without the rows passed over leaves the
    /// second run 1,000 rows past the first's.
    #[test]
    fn a_walk_that_lays_its_last_rows_takes_the_runs_from_there() {
        let whole = Laid::default();
        assert_eq!(whole.part(0, 512), Some((0, 0, 512)));
        assert_eq!(whole.part(512, 88), Some((0, 512, 88)));
        let last = Laid { skip: 1000, at: 30 };
        assert_eq!(last.part(0, 512), None);
        assert_eq!(last.part(488, 512), None);
        assert_eq!(last.part(512, 512), Some((488, 30, 24)));
        assert_eq!(last.part(1024, 512), Some((0, 54, 512)));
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
        taps.warm_host(rows_cap).expect("warm host");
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

    /// Rows laid out on the card are the rows a host read returns, bit for bit, and each side's stream waits for the
    /// other's: the walk's stream still has the rows' copies to run when the draft's asks for them, and the next walk
    /// lays its own over them at once. The rows past the asked ones keep what they held. Mutants: `to.wait` left out
    /// (zeros or the walk before), `stream.wait` left out (the walk after).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_rows_laid_on_the_card_are_the_rows_read_through_the_host() {
        let (ctx, walk) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let draft = ctx.new_stream().expect("the draft's stream");
        let (hidden, rows_cap, layers) = (1 << 20, 4, [0, 2]);
        let mut taps = DraftTaps::new(&walk, &layers, 3, (hidden, rows_cap), usize::MAX / 2)
            .expect("the taps");
        let rows_of = |round: usize, slot: usize| -> DeviceBuffer<f32> {
            let x: Vec<f32> = (0..rows_cap * hidden)
                .map(|i| ((round * 10 + slot + 1) * 100_000 + i % 9973) as f32)
                .collect();
            DeviceBuffer::from_host(&walk, &x).expect("a walk's rows")
        };
        let rounds: Vec<[DeviceBuffer<f32>; 2]> =
            (0..6).map(|r| [rows_of(r, 0), rows_of(r, 1)]).collect();
        let width = taps.width();
        let n = 3;
        let mut dst: Vec<DeviceBuffer<u32>> = (0..rounds.len())
            .map(|_| DeviceBuffer::from_host(&draft, &vec![7u32; rows_cap * width]).expect("dst"))
            .collect();
        walk.synchronize().expect("the walks' rows");
        draft.synchronize().expect("the draft's rows");
        for (r, dst) in rounds.iter().zip(&mut dst) {
            for _ in 0..8 {
                for (slot, x) in r.iter().enumerate() {
                    taps.enter(&walk, slot, x, rows_cap).expect("the copy in");
                }
            }
            taps.plan(rows_cap);
            let rows = taps.on_card(&walk, n).expect("the walk's rows");
            assert_eq!(rows.shape(), (n, width));
            rows.lay(&draft, dst).expect("the copy on the card");
        }
        for (r, (x, dst)) in rounds.iter().zip(&dst).enumerate() {
            for (slot, x) in x.iter().enumerate() {
                taps.enter(&walk, slot, x, rows_cap).expect("the copy in");
            }
            let want = taps.read_into(&walk, 0, n).expect("the host read");
            let got = dst.to_host_vec(&draft).expect("readback");
            let off = want
                .iter()
                .zip(&got)
                .filter(|(w, g)| w.to_bits() != **g)
                .count();
            assert_eq!(off, 0, "round {r}: {off} values part from the host read");
            assert!(
                got[n * width..].iter().all(|v| *v == 7),
                "past the asked rows"
            );
        }
        assert!(
            taps.on_card(&walk, rows_cap + 1).is_err(),
            "rows past the walk's are refused by name"
        );
    }
}
