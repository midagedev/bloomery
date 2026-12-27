//! A sequence of GLM-5.4: what it holds, and its state saved and put back
//! ([`bloomery_gpu::checkpoint::pointed`]).
//!
//! Every piece of a sequence, and what a point and a saved state hold of it. A piece missing here would be
//! a wrong answer with no error, so a store added to [`LayerStore`](crate::attn::LayerStore) or a record
//! added to [`Body`] gets its row:
//!
//! | piece | a point | a saved state |
//! |---|---|---|
//! | a layer's cache rows, one a position: the roped key values in f16, then the latent in the cache's form | none: a position after the cut writes its row before any launch reads it | the rows of every position held |
//! | an indexer layer's keys, one a position in f16 | none, as the rows | the keys of every position held |
//! | a looped layer's rows of its second walk, in the ring behind its rows by position | those a later step reads, the window less one below the position | the same |
//! | the end the ring's rows stand at, on the host | none: the position gives it ([`runtime::stores::ring_written_end`]) | the same |
//! | the position | the ledger's | the state's own |
//!
//! A saved state also carries the points a later request is likely to go back to
//! ([`runtime::seqstate::Ledger::save_points`]), each as the second column says.
//!
//! What a sequence leaves behind and no state holds:
//! - which of its rows lie on the card and which on the host: a put-back fits the rooms for its positions
//!   ([`PointBody::reach`]), and a copy reads and writes a store at one address wherever its pages are;
//! - the card copy of a layer's rows a prompt pass reads: each prompt call closes it before it reads it;
//! - an indexer's scores and its lists, the rows a walk of the loop starts from and their damp values: every
//!   step and every unit writes them before it reads them;
//! - the experts the residency machine keeps on the card, which are the load's: with the machine on, an
//!   answer depends on the requests before it, put back or not;
//! - where the next call takes a point for a user's message: its caller says so before every call
//!   ([`Body::turns_of`]).

use bloomery_gpu::checkpoint::pointed::{PointBody, PointStores};
use bloomery_gpu::checkpoint::saved::Spans;
use bloomery_gpu::tier_rooms::TierRooms;
use bloomery_gpu::{Gpu, GpuError};
use model::arch::glm_loop::place::PlanInputs;
use runtime::seqstate::Price;

use crate::body::{Body, cache_row};
use crate::prefill::T_MAX;
use crate::rings::checkpoint_host;

/// What this file's refusals name.
const WHAT: &str = "glm_loop sequence state";

/// The host bytes of a saved sequence by its positions, from the file's widths and the cache's form: what
/// [`bloomery_gpu::checkpoint::pointed::PointSeq::bytes`] holds, before a load exists.
#[derive(Clone, Copy, Debug)]
pub struct SeqBytes {
    /// The bytes a position takes in every layer's rows and in the indexer layers' keys.
    position: u64,
    price: Price,
}

impl SeqBytes {
    /// Refused by name for a cache form the latent is no whole blocks of.
    pub fn of(inputs: &PlanInputs) -> Result<SeqBytes, GpuError> {
        let hp = &inputs.hp;
        let indexers = (0..hp.n_trunk).filter(|&l| hp.runs_indexer(l)).count();
        let rows = hp.n_trunk * cache_row(hp, inputs.kv.latent_kv())?;
        let values = rows + indexers * hp.indexer_d;
        Ok(SeqBytes {
            position: (values * size_of::<u16>()) as u64,
            price: checkpoint_host(inputs)?.price,
        })
    }

    /// The most a state of `n` positions holds: the rows of every position, the rings' window at its own
    /// position, and one at each point a save carries, the last user's message among them, which no call
    /// takes nearer its start than a unit ([`Body::turns_of`]).
    #[must_use]
    pub fn at(&self, n: usize) -> u64 {
        let turn = u64::from(n > T_MAX);
        let windows = 1 + self.price.saved_points(n as u64) + turn;
        self.position * n as u64 + self.price.point_bytes * windows
    }
}

impl PointBody for Body {
    const WHAT: &'static str = self::WHAT;

    /// The rings hold the window below `pos` while it lies in their reach, or once the cut that waits there
    /// is carried out.
    fn settled(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        let floor = self.by_position();
        if pos < floor {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a copy of position {pos}: the rings, written up to {}, hold no position under {floor}",
                    self.written
                ),
            ));
        }
        self.apply_cut(gpu.stream())
    }

    fn reach(&mut self, n: usize) -> Result<(), GpuError> {
        self.fit(0, n)
    }

    /// Each layer's cache rows and, of an indexer layer, its keys, in layer order; then the rings. Past the
    /// context a store's rows are its ring's, so such an `n` is refused by name here.
    fn lend(&mut self, n: usize) -> Result<PointStores<'_>, GpuError> {
        if n > self.sh.ctx {
            return Err(GpuError::shape(
                WHAT,
                format!("{n} positions of a context of {}", self.sh.ctx),
            ));
        }
        let mut rows = Vec::new();
        for st in &mut self.stores {
            let row = st.latent.cols();
            rows.push(Spans::by_position(st.latent.buf_mut(), 1, 0, n, row)?);
            if let Some(index) = &mut st.index {
                let key = index.keys.cols();
                rows.push(Spans::by_position(index.keys.buf_mut(), 1, 0, n, key)?);
            }
        }
        Ok(PointStores {
            who: &self.who,
            rows,
            recurrent: Vec::new(),
            planes: self.rings.planes(),
            ckpt: &mut self.ckpt,
        })
    }

    fn stand(&mut self, _gpu: &Gpu, n: u32) -> Result<(), GpuError> {
        self.stand_at(n);
        Ok(())
    }
}
