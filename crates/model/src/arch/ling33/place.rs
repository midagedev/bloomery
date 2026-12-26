//! A Ling 3.3 file planned onto a machine: the common hybrid owner's plan ([`place_hybrid`]) over this
//! family's reading ([`PlanInputs`]), and the by-position rooms each layer holds
//! ([`Hparams::pos_bufs`]). A delta layer holds a state whatever the context. A latent layer caches one
//! row a position (the latent and the roped key values, f16), attends the rows its indexer keeps, and
//! holds one pooled index key and its score every `kpool` positions, scored whole every step.
//!
//! The cached rows are rooms, backed as far as the sequence reaches and, being selected, host-able; the
//! pooled keys and scores are plain buffers the plan counts at the context's cap, as Hy4's are
//! ([`crate::arch::hy4::place`]).

use gguf::Split;
use runtime::stores::{Access, F16_BYTES, PosBuf, PosLayout};

use super::hparams::{Hparams, Kind};
use super::spec;
use crate::arch::place_hybrid;
use crate::placement::{PlacementError, kernels};

pub use place_hybrid::{KvLayout, PlaceError};

/// What a plan of a Ling 3.3 file is made from, read from its headers.
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The engine the plan's refusals name.
const ENGINE: &str = "Ling 3.3";

/// The name of a latent layer's cached rows in a room's refusal and the plan's lines.
pub const CACHE_ROWS: &str = "a Ling latent layer's cached rows";

impl PlanInputs {
    /// [`PlanInputs::describe`], then the file refused with every feature the engine does not run
    /// ([`PlacementError::Unimplemented`]).
    pub fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::describe(split)?.runnable()
    }

    /// The file as it is, whatever the coverage list holds, and the host's room. The roles and the
    /// description are the registry's reader's ([`spec::read`]), so the plan and the description of a
    /// file are one reading. Refused by name, before any load: a dense site whose q8_1 input column is
    /// wider than the card's activation holds ([`kernels::check_q8_act_width`]).
    pub fn describe(split: &Split) -> Result<PlanInputs, PlacementError> {
        let hp = Hparams::read(split)?;
        let read = spec::read(split)?;
        read.tensors
            .tensors
            .iter()
            .try_for_each(kernels::check_q8_act_width)?;
        let rooms = hp.pos_layout();
        Ok(PlanInputs::new(ENGINE, hp, read.tensors, read.spec)?.with_rooms(rooms))
    }

    /// A context of `ctx` positions as a body serves it: at least one position and at most the trained
    /// context (`context_length`), refused by name past either.
    pub fn check_ctx(&self, ctx: u64) -> Result<(), PlacementError> {
        let train = self.hp.n_ctx_train as u64;
        if ctx == 0 || ctx > train {
            return Err(PlacementError::Metadata {
                key: "context_length".to_string(),
                detail: format!("a context of {ctx} positions; the file trains {train}"),
            });
        }
        Ok(())
    }
}

impl Hparams {
    /// The cached row's bytes: the latent and the roped key values, f16.
    #[must_use]
    pub fn cache_row_bytes(&self) -> u64 {
        self.mla.row() as u64 * F16_BYTES
    }

    /// The by-position buffers layer `l` holds in rooms, the one declaration the plan's floor and
    /// padding terms and the card body's room constructor read: a latent layer's cached rows, of which a
    /// step reads the indexer's `top_k` and the unfinished pool's.
    #[must_use]
    pub fn pos_bufs(&self, l: usize) -> Vec<PosBuf> {
        if self.kind(l) == Kind::Kda {
            return Vec::new();
        }
        vec![PosBuf {
            what: CACHE_ROWS,
            row: self.cache_row_bytes(),
            per: 1,
            runs: 1,
            access: Access::Select {
                rows: (self.indexer.top_k + self.indexer.kpool) as u64,
            },
        }]
    }

    /// Every layer's [`Hparams::pos_bufs`], one sequence's.
    #[must_use]
    pub fn pos_layout(&self) -> PosLayout {
        PosLayout::new((0..self.n_layer).map(|l| self.pos_bufs(l)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{file, released};
    use super::*;
    use crate::placement::KvBytes;

    /// The released model's stores: a delta layer's bytes do not grow with the context, a latent one's
    /// are a cached row a position and a pooled key with its score every four. The bytes are
    /// [derived] from the widths: 576 values of f16 a row, 128 of f16 and one f32 a pool.
    #[test]
    fn a_latent_layer_grows_and_a_delta_layer_does_not() {
        let hp = released();
        let plan = PlanInputs::describe(&file("place", &hp)).expect("describes");
        let at = |l: usize, ctx: u64| plan.kv.layer_bytes(l, ctx);
        assert_eq!(at(0, 1 << 18), at(0, 4096));
        assert_eq!(at(7, 8192) - at(7, 4096), 4096 * 1152 + 1024 * 260);
        assert_eq!(hp.pos_bufs(0), []);
        assert_eq!(hp.pos_bufs(7).len(), 1);
        assert!(plan.check_ctx(1 << 20).is_ok());
        assert!(plan.check_ctx((1 << 20) + 1).is_err());
    }

    /// No program runs the family yet, so a start is refused by what is missing, not placed.
    #[test]
    fn a_plan_is_refused_until_a_program_runs_it() {
        let e = PlanInputs::read(&file("place-refused", &released()))
            .map(|_| ())
            .unwrap_err();
        assert!(matches!(e, PlacementError::Unimplemented(_)), "{e}");
    }
}
