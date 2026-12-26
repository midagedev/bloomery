//! A sequence of Ling 3.3 saved and put back ([`bloomery_gpu::checkpoint::pointed`]): by position, each
//! latent layer's cached rows and the index keys of its pools; at the position and at each point carried,
//! each delta layer's state and conv ring and the raw index rows of a pool not yet whole.

use bloomery_gpu::checkpoint::pointed::{PointBody, PointStores};
use bloomery_gpu::checkpoint::saved::Spans;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::{Gpu, GpuError};
use model::arch::ling33::batch::PROMPT_ROWS;
use model::arch::ling33::hparams::Kind;
use model::arch::ling33::place::PlanInputs;

use crate::body::Body;
use crate::mix::Store;
use crate::seq::{CHECKPOINT_EVERY, deltas};

impl<R: RouterEntry + 'static> PointBody for Body<R> {
    const WHAT: &'static str = "ling33 sequence state";

    fn settled(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        self.stands_at(pos)?;
        self.apply_cut(gpu.stream())?;
        self.settle(gpu.stream())
    }

    fn reach(&mut self, n: usize) -> Result<(), GpuError> {
        self.fit(0, n)
    }

    fn lend(&mut self, n: usize) -> Result<PointStores<'_>, GpuError> {
        let pool = self.hp.indexer.kpool;
        let (mut rows, mut recurrent, mut planes) = (Vec::new(), Vec::new(), Vec::new());
        for store in &mut self.stores {
            match store {
                Store::Kda(k) => recurrent.extend(k.parts_mut()),
                Store::Csa { latent, index } => {
                    let row = latent.cols();
                    rows.push(Spans::by_position(latent.buf_mut(), 1, 0, n, row)?);
                    let key = (pool, index.pooled.cols());
                    rows.push(Spans::by_pool(index.pooled.buf_mut(), 1, 0, n, key)?);
                    planes.push(index.ring.buf_mut());
                }
            }
        }
        Ok(PointStores {
            who: &self.who,
            rows,
            recurrent,
            planes,
            ckpt: &mut self.ckpt,
        })
    }

    fn stand(&mut self, gpu: &Gpu, n: u32) -> Result<(), GpuError> {
        for k in deltas(&mut self.stores) {
            k.stand_at(gpu.stream(), n)?;
        }
        self.held = n;
        self.forget_records();
        Ok(())
    }
}

/// The host bytes of a saved sequence of `n` positions on the load `inputs` plans, a point of it `point`
/// bytes ([`crate::seq::price`])
/// ([`bloomery_gpu::checkpoint::pointed::PointSeq::bytes`]'s terms at plan time): each latent layer's rows,
/// and the stores of one position at the state's own and at each point a save carries at most, the first, the
/// last user's turn, the last and the anchors between ([`runtime::seqstate::Ledger::save_points`]).
#[must_use]
pub fn seq_bytes(inputs: &PlanInputs, point: u64, n: usize) -> u64 {
    let hp = &inputs.hp;
    let latent = hp.kinds.iter().filter(|k| **k == Kind::Csa).count();
    let pos = u32::try_from(n).unwrap_or(u32::MAX);
    let anchors = (0..u32::BITS)
        .map_while(|i| {
            CHECKPOINT_EVERY
                .checked_shl(i)
                .filter(|&a| a >> i == CHECKPOINT_EVERY)
        })
        .take_while(|&a| a < pos)
        .count();
    // A user's turn is a point of its own from a unit past the call's start.
    let carried = 2 + usize::from(n > PROMPT_ROWS) + anchors;
    let packed = inputs.kv.latent_kv().packed_row_u16s(hp.mla.kv_lora);
    let row = hp.mla.pe + packed.unwrap_or(hp.mla.kv_lora);
    let rows = n * row + n.div_ceil(hp.indexer.kpool) * hp.indexer.d;
    (latent * rows * size_of::<u16>()) as u64 + point * (1 + carried) as u64
}
