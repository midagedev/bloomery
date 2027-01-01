//! Tables of experts' places the host writes and the card's launches read, a word an expert, from card memory.
//!
//! A launch reads its table once a block, all of it: in host memory every block takes the link's round trip
//! (`ds41_ffn_places` over 320 blocks, 390 µs there and 2.1 µs from the card, on an RTX 5090: `docs/cards/placemap-bench.card`).
//!
//! **The order.** [`PlaceRows::publish`] enqueues the copy on the stream whose launches read the rows. So it
//! runs behind every launch enqueued before it, the last readers of what the card rows held among them, and
//! ahead of every launch enqueued after it, the readers of what it brings. Nothing else orders them: rows two
//! streams read need rows of their own, and a copy on a stream that reads none of them lands under the
//! launches still to read the table before.
//!
//! A host row is its copy's source until the copy has run. The host writes it again once a launch enqueued
//! behind the copy is known done.

use std::ops::Range;

use cuda_core::{CudaStream, DeviceBuffer, sys};

use crate::graph::MappedHost;
use crate::{GpuError, WindowMut};

const WHAT: &str = "rows of places";

/// Rows of places (module doc): the host's, and the card's the launches read, which may be fewer.
pub(super) struct PlaceRows {
    host: MappedHost,
    card: DeviceBuffer<u32>,
    /// Words a row.
    words: usize,
}

impl PlaceRows {
    /// `host` rows of `words` the host fills, all zero, and `card` the launches read. Load-time only.
    pub(super) fn new(
        stream: &CudaStream,
        words: usize,
        (host, card): (usize, usize),
    ) -> Result<PlaceRows, GpuError> {
        Ok(PlaceRows {
            host: MappedHost::new(
                stream.context(),
                host * words * size_of::<u32>(),
                "cuMemHostAlloc (rows of places)",
            )?,
            card: DeviceBuffer::zeroed(stream, card * words)?,
            words,
        })
    }

    /// The host rows `rows`, for the host to fill. Refused by name: rows past the host's.
    ///
    /// # Safety
    /// Every copy [`PlaceRows::publish`] made of them has run.
    pub(super) unsafe fn rows_mut(&mut self, rows: Range<usize>) -> Result<&mut [u32], GpuError> {
        let (at, len) = self.span(&rows, self.host.bytes() / size_of::<u32>())?;
        let from = self.host.host_at(at * size_of::<u32>()).cast::<u32>();
        // SAFETY: `len` words inside the page (checked above), which is zeroed when made and aligned past a
        // word; `&mut self` is the one host access, and the card reads none of them now (this fn's contract).
        Ok(unsafe { std::slice::from_raw_parts_mut(from, len) })
    }

    /// Enqueue on `stream`, the one whose launches read them, the copy of the host rows `rows` to the card's
    /// from `to` on, whose address this is: behind the launches that read what lay there, ahead of those
    /// enqueued next (module doc). Refused by name: rows past the host's or the card's.
    pub(super) fn publish(
        &self,
        stream: &CudaStream,
        rows: Range<usize>,
        to: usize,
    ) -> Result<sys::CUdeviceptr, GpuError> {
        let (at, len) = self.span(&rows, self.host.bytes() / size_of::<u32>())?;
        self.span(&(to..to + rows.len()), self.card.len())?;
        let dst = self.card_at(to);
        let from = self.host.host_at(at * size_of::<u32>()).cast::<u32>();
        // SAFETY: both spans lie in their rows (checked above) for as long as this owner; the host writes the
        // source again only once the copy has run ([`PlaceRows::rows_mut`]); and the card's rows are read on
        // `stream` alone, in its order.
        unsafe {
            WindowMut::<u32>::from_raw(dst, len, stream.context())
                .copy_from_host_async_unchecked(stream, std::slice::from_raw_parts(from, len))?;
        }
        Ok(dst)
    }

    /// The address of the card's row `row`: what lies there is what the last [`PlaceRows::publish`] over it
    /// brought.
    pub(super) fn card_at(&self, row: usize) -> sys::CUdeviceptr {
        self.card.cu_deviceptr() + (row * self.words * size_of::<u32>()) as u64
    }

    /// The first word and the words of `rows`, of `held`.
    fn span(&self, rows: &Range<usize>, held: usize) -> Result<(usize, usize), GpuError> {
        let (at, len) = (rows.start * self.words, rows.len() * self.words);
        if len == 0 || at + len > held {
            return Err(GpuError::shape(
                WHAT,
                format!("rows {rows:?} of {} words in {held}", self.words),
            ));
        }
        Ok((at, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostFlags;
    use crate::graph::cu;
    use std::time::Duration;

    /// Two layers' tables through one card row, their launches (a copy of the row each) held behind a host
    /// flag until both tables are published: each launch reads its own layer's. Mutants: the copy on a stream
    /// of its own, which puts the second layer's table under the first's launch; the second copy left out, so
    /// its launch reads the previous layer's.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_launch_reads_its_own_layers_places() {
        const WORDS: usize = 512;
        const WAIT: Duration = Duration::from_millis(50);
        let (ctx, stream) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let flags = HostFlags::new(&ctx, 1).expect("a host flag");
        let mut rows = PlaceRows::new(&stream, WORDS, (2, 1)).expect("two host rows, one card row");
        let table = |layer: u32| (0..WORDS as u32).map(move |id| (layer + 1) << 16 | id);
        for layer in 0..2 {
            // SAFETY: nothing is published yet.
            let row = unsafe { rows.rows_mut(layer..layer + 1) }.expect("a host row");
            (row.iter_mut().zip(table(layer as u32))).for_each(|(w, t)| *w = t);
        }
        let read: Vec<DeviceBuffer<u32>> = (0..2)
            .map(|_| DeviceBuffer::zeroed(&stream, WORDS).expect("a launch's reading"))
            .collect();
        stream.synchronize().expect("the allocations");
        flags.clear(0).expect("clear");
        flags.enqueue_wait(&stream, 0).expect("the hold");
        for (layer, out) in read.iter().enumerate() {
            let at = (rows.publish(&stream, layer..layer + 1, 0)).expect("the layer's table");
            // SAFETY: the card row and `out` are `WORDS` words each, alive until the stream is drained below.
            let rc = unsafe {
                sys::cuMemcpyDtoDAsync_v2(
                    out.cu_deviceptr(),
                    at,
                    WORDS * size_of::<u32>(),
                    stream.cu_stream(),
                )
            };
            cu(rc, "cuMemcpyDtoDAsync_v2").expect("the layer's launch");
        }
        std::thread::sleep(WAIT);
        flags.raise(0).expect("raise");
        for (layer, out) in read.iter().enumerate() {
            let got = out.to_host_vec(&stream).expect("readback");
            let other = got
                .iter()
                .zip(table(layer as u32))
                .filter(|(g, w)| **g != *w)
                .count();
            assert_eq!(
                other, 0,
                "layer {layer}'s launch read {other} of {WORDS} places of another table"
            );
        }
        let past = rows.publish(&stream, 1..3, 0).expect_err("past the host's");
        assert!(past.to_string().contains(WHAT), "{past}");
        let past = rows.publish(&stream, 0..1, 1).expect_err("past the card's");
        assert!(past.to_string().contains(WHAT), "{past}");
    }
}
