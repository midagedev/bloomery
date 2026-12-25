//! A card copy of one store's rows, which a prompt pass reads while pages of the store lie on the host.
//!
//! A step reads the rows one list names, which cross the link once. A prompt's rows read a list each, so
//! in place they would cross it again and again. [`KvStage::open`] brings a store's rows over once and
//! [`KvStage::load`] the rows the pass has since written; the pass writes the store itself, so the stage
//! holds nothing of its own. One stage serves every store of its width in turn; nothing here names a
//! model.

use std::ops::{Deref, Range};

use cuda_core::{CudaStream, DeviceCopy};

use super::Room;
use super::kv::RoomTensor;
use crate::{DeviceTensor, GpuError};

const WHAT: &str = "kv stage";

/// The card copy ([module doc](self)).
pub struct KvStage<T: DeviceCopy> {
    rows: DeviceTensor<T>,
    /// The visit whose store the rows are, by the pass's own number for it.
    visit: Option<usize>,
    opened: u64,
}

/// Whether launches that read `reads` rows of a store, repeats counted, move fewer over the link through
/// a stage of its `live` rows than in place. A store all on the card needs no stage.
#[must_use]
pub fn stage_pays<T: DeviceCopy>(store: &RoomTensor<T>, live: usize, reads: usize) -> bool {
    store.mapped().1 > 0 && reads > live
}

impl<T: DeviceCopy> KvStage<T> {
    /// A stage of `rows` rows of `cols` values, every one of them on the card, holding no store's.
    ///
    /// # Errors
    ///
    /// The allocation's.
    pub fn new(stream: &CudaStream, rows: usize, cols: usize) -> Result<KvStage<T>, GpuError> {
        Ok(KvStage {
            rows: DeviceTensor::zeroed(stream, rows, cols)?,
            visit: None,
            opened: 0,
        })
    }

    /// The card bytes the stage holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.rows.buf().num_bytes()
    }

    /// The visits the stage has been opened for since it was made.
    #[must_use]
    pub fn opened(&self) -> u64 {
        self.opened
    }

    /// Whether the rows here are visit `visit`'s.
    #[must_use]
    pub fn holds(&self, visit: usize) -> bool {
        self.visit == Some(visit)
    }

    /// The rows here are no visit's from now on: a store may be written without [`KvStage::load`].
    pub fn close(&mut self) {
        self.visit = None;
    }

    /// `store`'s rows in `live` brought here for visit `visit`, in the order of the room's stream.
    ///
    /// # Errors
    ///
    /// As [`KvStage::load`], after which the rows here are no visit's.
    pub fn open(
        &mut self,
        visit: usize,
        store: &RoomTensor<T>,
        live: &[Range<usize>],
    ) -> Result<(), GpuError> {
        self.close();
        for rows in live {
            self.load(store, rows.clone())?;
        }
        self.visit = Some(visit);
        self.opened += 1;
        Ok(())
    }

    /// Rows `rows` of `store` copied to the same rows here, in the order of the room's stream.
    ///
    /// # Errors
    ///
    /// By name: a store of another width, rows past either, and a row no fit backs.
    pub fn load(&mut self, store: &RoomTensor<T>, rows: Range<usize>) -> Result<(), GpuError> {
        let (ours, theirs) = (&self.rows, &**store);
        let shapes = [(ours.rows(), ours.cols()), (theirs.rows(), theirs.cols())];
        let most = ours.rows().min(theirs.rows());
        if ours.cols() != theirs.cols() || rows.start > rows.end || rows.end > most {
            return Err(GpuError::shape(
                WHAT,
                format!("rows {rows:?} of a stage and a store of {shapes:?}"),
            ));
        }
        let row = ours.cols() * size_of::<T>();
        let (at, bytes) = (rows.start * row, rows.len() * row);
        let to = ours.buf().cu_deviceptr();
        store.room().by_side(at..at + bytes, |room, from| {
            room.copy(
                to + from.start as u64,
                room.va(0) + from.start as u64,
                from.len(),
            )
        })
    }
}

impl Room {
    /// `run` called with each stretch of the bytes `bytes` whose pages lie on one side, the card or the
    /// host, in order. Refused by name for a page no fit backed.
    fn by_side(
        &self,
        bytes: Range<usize>,
        run: impl Fn(&Room, Range<usize>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let side = |i: usize| {
            self.own(i)
                .map(super::Owned::is_host)
                .ok_or(GpuError::State {
                    what: WHAT,
                    missing: "a fit through the rows a stage copies",
                })
        };
        self.stream.context().bind_to_thread()?;
        let mut at = bytes.start;
        while at < bytes.end {
            let host = side(at / self.page)?;
            let mut to = (at / self.page + 1) * self.page;
            while to < bytes.end && side(to / self.page)? == host {
                to += self.page;
            }
            let to = to.min(bytes.end);
            run(self, at..to)?;
            at = to;
        }
        Ok(())
    }
}

impl<T: DeviceCopy> Deref for KvStage<T> {
    type Target = DeviceTensor<T>;

    fn deref(&self) -> &DeviceTensor<T> {
        &self.rows
    }
}
