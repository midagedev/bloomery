//! A checkpoint's stores taken off the card behind the walk ([`CopyStage`]).
//!
//! A store that the next launch writes again is the mark's only until then, so its copy to the host on the
//! engine stream holds that launch for the link's time: 150 us for a 3.1 MB state at 21 GB/s. Here the store
//! is copied card to card first, 3.4 us at 918 GB/s, and the copy to the host reads that on a stream of its
//! own, under the launches that follow. The rates are an RTX 5090's in the trace of a 39,000-id prompt, the
//! times derived from them.

use std::sync::Arc;

use cuda_core::{CudaEvent, CudaStream, DeviceBuffer, sys};

use crate::GpuError;
use crate::host::bulk::Rooms;
use crate::raw_async::DeviceBufferRaw;

/// Card room for the stores of one layer at one mark, between the card's copy of them and the host's.
///
/// The order is the card's, kept by two events: a copy to the host starts behind the copies into the room
/// (`taken`), and the next copies into the room start behind the copy to the host before them (`left`). The
/// engine stream so waits for the link only when a layer's stores come before the last ones have left.
pub struct CopyStage {
    span: DeviceBuffer<u32>,
    /// The stream the copies to the host run on.
    copy: Arc<CudaStream>,
    /// The engine stream's: the room holds the stores.
    taken: CudaEvent,
    /// The copy stream's: the room may be written again.
    left: CudaEvent,
    ended: bool,
}

impl CopyStage {
    /// The bytes of room the stores of `lens` f32s take at once.
    #[must_use]
    pub fn bytes(lens: impl IntoIterator<Item = usize>) -> usize {
        lens.into_iter().map(Rooms::taken::<f32>).sum()
    }

    /// A stage over `span`, its copies to the host on `copy`.
    ///
    /// # Safety
    /// `span` stands until [`CopyStage::end`]'s stream has passed it, or until the stage's drop, and nothing
    /// else uses it meanwhile.
    pub unsafe fn over(
        span: DeviceBuffer<u32>,
        copy: Arc<CudaStream>,
    ) -> Result<CopyStage, GpuError> {
        let flags = Some(sys::CUevent_flags_enum_CU_EVENT_DISABLE_TIMING);
        let (taken, left) = {
            let ctx = copy.context();
            (
                ctx.new_event_with_flags(flags)?,
                ctx.new_event_with_flags(flags)?,
            )
        };
        Ok(CopyStage {
            span,
            copy,
            taken,
            left,
            ended: false,
        })
    }

    /// `stores` as `engine`'s work so far leaves them, copied into the room, and `off(stream, i, copied)` for
    /// each, which enqueues the `i`-th's copy to the host on the stream it is given. What `engine` runs next
    /// may write the stores. Refused by name past the room; after an error the caller waits for the copy
    /// stream before it reads, frees or reuses what `off` wrote.
    pub fn take<'s>(
        &mut self,
        engine: &CudaStream,
        stores: impl IntoIterator<Item = &'s DeviceBuffer<f32>>,
        mut off: impl FnMut(&CudaStream, usize, &DeviceBuffer<f32>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        engine.wait(&self.left)?;
        // SAFETY: the room is the stage's ([`CopyStage::over`]), and the copies that read the views before
        // these are ahead of them through `left`.
        let mut room = unsafe { Rooms::over(&self.span, engine.context()) };
        let mut held = Vec::new();
        for store in stores {
            let mut at = room.take::<f32>(store.len())?;
            at.copy_from_device_raw(store, engine)?;
            held.push(at);
        }
        self.taken.record(engine)?;
        self.copy.wait(&self.taken)?;
        let sent = (held.iter().enumerate()).try_for_each(|(i, at)| off(&self.copy, i, at));
        // Behind the copies that were sent, whatever stopped the rest.
        self.left.record(&self.copy)?;
        sent
    }

    /// The last store is taken: what `engine` runs after this may write the room.
    pub fn end(mut self, engine: &CudaStream) -> Result<(), GpuError> {
        engine.wait(&self.left)?;
        self.ended = true;
        Ok(())
    }
}

impl Drop for CopyStage {
    /// A stage no [`CopyStage::end`] closed is one of a call that unwound: its copies end before the room
    /// is another's.
    fn drop(&mut self) {
        if !self.ended {
            let synced = self.copy.synchronize();
            self.copy.context().record_err(synced);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HostFlags;
    use cuda_core::PinnedHostBuffer;
    use std::time::Duration;

    const LEN: usize = 1 << 16;
    const WAIT: Duration = Duration::from_millis(50);

    /// Whether `stream` runs dry while the holds stand.
    fn idle(stream: &CudaStream) -> bool {
        std::thread::sleep(WAIT);
        stream.query().expect("a stream's state")
    }

    /// Three marks of a store through one stage, the store written again behind each, as a walk's next unit
    /// writes it, and the room written by its next owner behind the stage's end. A copy to the host waits for
    /// the store to lie in the room; while one is held, the engine stream passes the mark and the write behind
    /// it, and stops ahead of the next mark's copy into the room and of the next owner's write. Each copy
    /// holds the store as its mark left it. Mutants: no wait for `taken` (the first copy reads an empty
    /// room), none for `left` in [`CopyStage::take`] (the second reads the third mark's store), none in
    /// [`CopyStage::end`] (the third reads the next owner's bytes).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_held_a_staged_copy_holds_its_own_mark() {
        let (ctx, engine) = crate::capsync::fresh_stream(0).expect("CUDA device 0 with a stream");
        let copy = ctx.new_stream().expect("a copy stream");
        let holds = HostFlags::new(&ctx, 3).expect("the holds");
        let values: Vec<DeviceBuffer<f32>> = (0..5)
            .map(|v| DeviceBuffer::from_host(&engine, &vec![v as f32; LEN]).expect("a value"))
            .collect();
        let mut store = DeviceBuffer::<f32>::zeroed(&engine, LEN).expect("the store");
        let mut host: Vec<PinnedHostBuffer<f32>> = (0..3)
            .map(|_| PinnedHostBuffer::zeroed(&ctx, LEN).expect("a mark's copy"))
            .collect();
        let words = CopyStage::bytes([LEN]) / size_of::<u32>();
        let room = DeviceBuffer::<u32>::zeroed(&engine, words).expect("the room");
        // SAFETY: the room is the test's and outlives both views; its next owner writes it behind `end`.
        let (span, mut next) = unsafe {
            (
                crate::tensor::borrowed::<u32>(room.cu_deviceptr(), words, &ctx),
                crate::tensor::borrowed::<f32>(room.cu_deviceptr(), LEN, &ctx),
            )
        };
        // SAFETY: as above.
        let mut stage = unsafe { CopyStage::over(span, Arc::clone(&copy)) }.expect("a stage");
        let take = |stage: &mut CopyStage, store: &DeviceBuffer<f32>, to: &mut _| {
            stage.take(&engine, [store], |on, _, at| {
                // SAFETY: `to` is read and freed once both streams are drained below.
                Ok(unsafe { at.copy_to_pinned_host_async(on, to) }?)
            })
        };
        engine.synchronize().expect("the allocations");

        let hold = |stream: &CudaStream, f: usize| {
            holds.clear(f).expect("clear");
            holds.enqueue_wait(stream, f).expect("a hold");
        };
        hold(&engine, 0);
        let write = |store: &mut DeviceBuffer<f32>, v: usize| {
            (store.copy_from_device_raw(&values[v], &engine)).expect("a unit's write");
        };
        write(&mut store, 1);
        take(&mut stage, &store, &mut host[0]).expect("the first mark");
        let early = idle(&copy);
        holds.raise(0).expect("raise");
        copy.synchronize().expect("the first copy");

        hold(&copy, 1);
        write(&mut store, 2);
        take(&mut stage, &store, &mut host[1]).expect("the second mark");
        write(&mut store, 3);
        let under = idle(&engine);
        hold(&copy, 2);
        take(&mut stage, &store, &mut host[2]).expect("the third mark");
        write(&mut store, 0);
        let reused = idle(&engine);
        holds.raise(1).expect("raise");
        stage.end(&engine).expect("the end");
        (next.copy_from_device_raw(&values[4], &engine)).expect("the next owner's write");
        let ended = idle(&engine);
        holds.raise(2).expect("raise");
        copy.synchronize().expect("the copies");
        engine.synchronize().expect("the walk");

        for (i, got) in host.iter().enumerate() {
            let want = (i + 1) as f32;
            let other = (got.as_slice().iter()).filter(|&&g| g != want).count();
            assert_eq!(
                other, 0,
                "mark {i}: {other} of {LEN} values of another mark"
            );
        }
        assert!(!early, "a copy to the host ran ahead of the store's");
        assert!(under, "a copy to the host held the unit behind its mark");
        assert!(
            !reused,
            "the room was written again under a copy to the host"
        );
        assert!(
            !ended,
            "the room's next owner wrote it under a copy to the host"
        );
    }
}
