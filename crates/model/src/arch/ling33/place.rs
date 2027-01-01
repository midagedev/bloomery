//! A Ling 3.3 file planned onto a machine: the common hybrid owner's plan ([`place_hybrid`]) over this
//! family's reading ([`PlanInputs`]). What each layer keeps is read off the description
//! ([`KvLayout::of_visits`]). A delta layer holds a state whatever the context. A latent layer caches one
//! row a position, the latent in the form the load asks for ([`KvLayout::with_cache_kv`]) beside the roped
//! key values, attends the rows its indexer keeps, and holds one pooled index key and its score every
//! `kpool` positions, scored whole every step.
//!
//! The cached rows are rooms ([`KvLayout::with_latent_rooms`]), backed as far as the sequence reaches and,
//! being selected, host-able, which a server leaves to the experts there unless the lever asks
//! ([`PlanInputs::with_kv_host_unset`]); the pooled keys and scores are plain buffers the plan counts at the
//! context's cap, as Hy4's are ([`crate::arch::hy4::place`]). The prompt calls' card buffers are the plan's
//! prompt reserve ([`batch`](super::batch)) and the indexer's scores over the context its scratch. The host
//! experts the room cannot hold are paged ([`PlanInputs::with_nvme_tier`]).

use gguf::Split;

use super::batch::{
    PROMPT_ROWS, check_indexer, index_scores_pool_bytes, prompt_reserve_bytes, rope_row_bytes,
};
use super::hparams::Hparams;
use super::spec;
use crate::arch::place_hybrid;
use crate::placement::{PlacementError, kernels};
use bloomery_levers::KvHost;

pub use place_hybrid::{KvLayout, PlaceError};

/// What a plan of a Ling 3.3 file is made from, read from its headers.
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The engine the plan's refusals name.
const ENGINE: &str = "Ling 3.3";

impl PlanInputs {
    /// [`PlanInputs::describe`], then the file refused with every feature the engine does not run
    /// ([`PlacementError::Unimplemented`]).
    pub fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::describe(split)?.runnable()
    }

    /// The file as it is, whatever the coverage list holds, and the host's room. The roles and the
    /// description are the registry's reader's ([`spec::read`]), so the plan and the description of a
    /// file are one reading. Refused by name, before any load: a dense site whose q8_1 input column is
    /// wider than the card's activation holds ([`kernels::check_q8_act_width`]), and an indexer tensor
    /// that is not F32 ([`check_indexer`]). The prompt reserve is the batch of one unit a walk; a load
    /// that walks more prices it by [`configure_group`](super::batch::configure_group).
    pub fn describe(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::describe_as(split, Hparams::read(split)?)
    }

    /// [`PlanInputs::read`] of the file under the keys `hp`, for a gate whose reference set changed one.
    pub fn read_as(split: &Split, hp: Hparams) -> Result<PlanInputs, PlacementError> {
        PlanInputs::describe_as(split, hp)?.runnable()
    }

    fn describe_as(split: &Split, hp: Hparams) -> Result<PlanInputs, PlacementError> {
        let read = spec::read_as(split, hp.clone())?;
        read.tensors
            .tensors
            .iter()
            .try_for_each(kernels::check_q8_act_width)?;
        check_indexer(&hp, &read.tensors)?;
        let unit = (PROMPT_ROWS as u64, 1);
        let reserve = prompt_reserve_bytes(&hp, &read.spec, &read.tensors, unit)?;
        let (listed, kpool) = (hp.listed() as u64, hp.indexer.kpool as u64);
        let rope_row = rope_row_bytes(&hp);
        Ok(PlanInputs::new(ENGINE, hp, read.tensors, read.spec)?
            .with_block_scratch(index_scores_pool_bytes(), kpool)
            .with_position_scratch(rope_row)
            .with_latent_rooms(listed)
            .with_kv_host_unset(KvHost::Off)
            .with_prompt_reserve(reserve)
            .with_nvme_tier())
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

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::super::batch::{LATENT_KV, WALK_UNITS, configure_group, index_ring_bytes};
    use super::super::fixture::header::{file, keys, open, released, tensors};
    use super::*;
    use crate::arch::ling33::hparams::Kind;
    use crate::arch::place_hybrid::SlotReserve;
    use crate::arch::synthetic::Ty;
    use crate::placement::workstation::{self, CardSpec, HostRead};
    use crate::placement::{KvBytes, PlanLevers};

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
        let rooms = plan.kv.rooms().expect("the cached rows are rooms");
        assert!(rooms.buffers(0).is_empty());
        // The scores of 65,536 pools over 16 rows, and a rope row of 64 f32 a position.
        assert_eq!(
            plan.kv.stage_position_bytes(1 << 18),
            (65_536 * 16 + 262_144 * 64) * 4
        );
        assert_eq!(rooms.buffers(7).len(), 1);
        assert!(plan.check_ctx(1 << 20).is_ok());
        assert!(plan.check_ctx((1 << 20) + 1).is_err());
    }

    /// The released header is one the body's program covers: every tensor and rule of it has a launch.
    #[test]
    fn the_released_plan_is_covered() {
        PlanInputs::read(&file("place-covered", &released())).expect("covered");
    }

    const MIB: u64 = 1 << 20;
    /// One 32 GB card, as a server's census reads it.
    const CARD: CardSpec = CardSpec {
        name: "32 GB card",
        total_bytes: 32_607 * MIB,
        driver_reserve_bytes: 32_607 * MIB - 33_766_244_352,
        device: None,
        free_bytes: None,
        held_by: None,
        integrated: false,
        margin_bytes: None,
        compute_capability: None,
        granule_bytes: workstation::GRANULE,
    };

    /// The released model as a server opens it on one card, in either expert mix: 262,144 positions of
    /// 4-bit cached rows, walks of 16,384 ids and the expert stream's ring in its plan. Every routed layer
    /// has experts on the card.
    #[test]
    fn one_card_serves_262144_positions_in_either_mix() {
        let hp = released();
        for (tag, gate_up, down) in [
            ("served-iq3", Ty::Iq3Xxs, Ty::Iq3Xxs),
            ("served-iq2", Ty::Iq2Xxs, Ty::Q3K),
        ] {
            let mut held = tensors(&hp);
            for (name, _, ty) in &mut held {
                if name.ends_with("_exps.weight") {
                    *ty = if name.contains("down") { down } else { gate_up };
                }
            }
            let mut inputs = PlanInputs::read(&open(tag, &keys(&hp), &held)).expect("covered");
            inputs.room = (workstation::HOST_USABLE, HostRead::Given);
            inputs.kv = inputs.kv.with_latent_kv(LATENT_KV.k).expect("blocks");
            configure_group(&mut inputs, WALK_UNITS).expect("the widest walk");
            let inputs = inputs.with_stream().expect("the ring");
            let machine = workstation::plan_on(CARD, hp.n_layer);
            let plan = inputs
                .plan(&machine, 1 << 18, &PlanLevers::default())
                .unwrap_or_else(|e| panic!("{tag}: {e}"));
            let routed = hp.n_layer - hp.dense_lead;
            let on_card: u64 = plan.n_l.iter().sum();
            println!(
                "plan {tag}: {on_card} of {} experts on the card, kv {} B, prompt {} B, a layer {:?}",
                routed as u64 * hp.experts.n_expert as u64,
                inputs.kv.bytes(0..hp.n_layer, 1 << 18),
                inputs.prompt_reserve,
                plan.n_l
            );
            assert!(plan.n_l[hp.dense_lead..].iter().all(|&n| n > 0), "{tag}");
        }
    }

    /// The released model planned for several sequences: the card's stores term counts each one's, its
    /// prompt term the pass once and each later sequence's raw index rows, and a plan of one is the plan
    /// no reserve was priced for. Mutant: `plan_with_slots` reserving `prompt_batch_bytes`.
    #[test]
    fn a_plan_of_several_sequences_counts_each_ones_bytes() {
        let hp = released();
        let mut inputs = PlanInputs::read(&file("place-slots", &hp)).expect("covered");
        inputs.room = (workstation::HOST_USABLE, HostRead::Given);
        inputs.kv = inputs.kv.with_latent_kv(LATENT_KV.k).expect("blocks");
        configure_group(&mut inputs, WALK_UNITS).expect("the widest walk");
        let mut inputs = inputs.with_stream().expect("the ring");
        let machine = workstation::plan_on(CARD, hp.n_layer);
        let levers = PlanLevers::default();
        let of = |inputs: &PlanInputs, slots: usize| {
            let slots = NonZeroUsize::new(slots).expect("a slot");
            let plan = inputs
                .plan_with_slots(&machine, 1 << 15, &levers, slots)
                .unwrap_or_else(|e| panic!("{slots} slots: {e}"));
            let card = &plan.cards[0];
            (card.kv_bytes, card.prompt_bytes, plan.n_l.clone())
        };
        let plain = of(&inputs, 1);
        // A ring a latent layer, a row the key beside its gate in f16.
        let ring = index_ring_bytes(&hp);
        let latent = hp.kinds.iter().filter(|k| **k == Kind::Csa).count();
        assert_eq!(
            ring,
            (latent * hp.index_ring() * 2 * hp.indexer.d * 2) as u64
        );
        let pass = 64 * MIB;
        inputs.slot_reserve = SlotReserve {
            pass,
            each: ring,
            ..SlotReserve::default()
        };
        assert_eq!(of(&inputs, 1), plain, "one sequence");
        for n in [2u64, 4] {
            let (kv, prompt, n_l) = of(&inputs, n as usize);
            assert_eq!(kv, n * plain.0, "{n} sequences' stores");
            assert_eq!(prompt, plain.1 + pass + (n - 1) * ring, "{n} sequences");
            assert!(n_l.iter().sum::<u64>() <= plain.2.iter().sum::<u64>());
        }
    }
}
