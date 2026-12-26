//! The body's rooms: every stored layer's cache rows are one ([`bloomery_gpu::RoomTensor`]) and every
//! indexer's keys another, reserved for the context and backed page by page as far as the sequence
//! reaches. A list names the cache rows a step reads, so under the plan's `BLOOMERY_KV_HOST` word their
//! pages may lie on the host; the keys are read whole and stay on the card. A looped layer's ring lies
//! behind its rows in the same tensor and is backed with the first of them.
//!
//! The plan counts the rooms at its floor ([`model::arch::place_hybrid::KvLayout::with_latent_rooms`]);
//! fitting them, experts' bytes for them and the give-back are the common owner's
//! ([`bloomery_gpu::tier_rooms`]).

use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::tier_rooms::{RoomBook, TierRooms};
use bloomery_gpu::{ElasticStats, GivePhases, GpuError, KvGiveback, RoomTensor};

use crate::body::Body;

impl Body {
    /// [`TierRooms::room_mapped`].
    #[must_use]
    pub fn room_mapped(&self) -> (usize, usize) {
        TierRooms::room_mapped(self)
    }

    /// [`TierRooms::kv_giveback`].
    #[must_use]
    pub fn kv_giveback(&self) -> KvGiveback {
        TierRooms::kv_giveback(self)
    }

    /// [`TierRooms::set_kv_giveback`].
    ///
    /// # Errors
    /// As there.
    pub fn set_kv_giveback(&mut self, mode: KvGiveback) -> Result<(), GpuError> {
        TierRooms::set_kv_giveback(self, mode)
    }

    /// [`TierRooms::kv_giveback_stats`].
    #[must_use]
    pub fn kv_giveback_stats(&self) -> ElasticStats {
        TierRooms::kv_giveback_stats(self)
    }

    /// [`TierRooms::kv_giveback_phases`].
    #[must_use]
    pub fn kv_giveback_phases(&self) -> GivePhases {
        TierRooms::kv_giveback_phases(self)
    }
}

impl TierRooms for Body {
    const ROOMS: &'static str = "glm_loop Body rooms";

    fn context(&self) -> usize {
        self.sh.ctx
    }

    fn book(&self) -> &RoomBook {
        &self.rooms
    }

    fn book_mut(&mut self) -> &mut RoomBook {
        &mut self.rooms
    }

    fn shell(&self) -> &TierShell<HostRun> {
        &self.shell
    }

    fn shell_mut(&mut self) -> &mut TierShell<HostRun> {
        &mut self.shell
    }

    fn each_room(&self, f: &mut dyn FnMut(&RoomTensor<u16>)) {
        for st in &self.stores {
            if let Some(i) = &st.index {
                f(&i.keys);
            }
            f(&st.latent);
        }
    }

    fn each_room_mut(
        &mut self,
        f: &mut dyn FnMut(&mut RoomTensor<u16>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        for st in &mut self.stores {
            // The keys first: they have no other place than the card.
            if let Some(i) = &mut st.index {
                f(&mut i.keys)?;
            }
            f(&mut st.latent)?;
        }
        Ok(())
    }
}
