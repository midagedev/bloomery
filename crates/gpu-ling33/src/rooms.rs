//! The body's rooms: every latent layer's cached rows, reserved for the context and backed page by page as
//! far as the sequence reaches. A list names the rows a step reads, so under the plan's `BLOOMERY_KV_HOST`
//! word their pages may lie on the host. The delta layers' states and the pooled index keys are flat.
//!
//! The plan counts the rooms at its floor ([`model::arch::place_hybrid::KvLayout::with_latent_rooms`]);
//! fitting them, experts' bytes for them and the give-back are the common owner's
//! ([`bloomery_gpu::tier_rooms`]).

use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::shell::TierShell;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::{RoomBook, TierRooms};
use bloomery_gpu::{GpuError, RoomTensor};

use crate::body::Body;
use crate::mix::Store;

impl<R: RouterEntry> TierRooms for Body<R> {
    const ROOMS: &'static str = "ling33 Body rooms";

    fn context(&self) -> usize {
        self.ctx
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
        for store in &self.stores {
            if let Store::Csa { latent, .. } = store {
                f(latent);
            }
        }
    }

    fn each_room_mut(
        &mut self,
        f: &mut dyn FnMut(&mut RoomTensor<u16>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        self.stores.iter_mut().try_for_each(|store| match store {
            Store::Csa { latent, .. } => f(latent),
            Store::Kda(_) => Ok(()),
        })
    }
}
