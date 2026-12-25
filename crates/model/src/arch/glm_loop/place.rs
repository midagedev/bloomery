//! A `glm_loop` file planned onto a machine: the common hybrid owner's plan ([`place_hybrid`]) over
//! this family's reading. What each layer keeps is read off the description
//! ([`KvLayout::of_visits`]): a latent row a position on every layer, an index key a position on
//! each layer that runs an indexer, and on a layer the loop walks twice a short ring of rows behind
//! the first walk's, in the same tensor, the latent in the form the load asks for
//! ([`KvLayout::with_cache_kv`]). The body holds them in rooms ([`KvLayout::with_latent_rooms`]): a list
//! names the rows a step reads, so their pages may live on the host, which a server leaves to the experts
//! there unless the lever asks ([`PlanInputs::with_kv_host_unset`]): the pages past the plan's floor take
//! card experts' room.
//!
//! The card experts' formats are the common leg's (`Program::GlmLoopBody`'s rule): a layer whose
//! gate and up are of one type the leg runs and whose down it reads over its 128-value form is a
//! card layer, and any other layer's experts stay on the host. The plan spreads the card's experts
//! by the reads a token makes of a layer's, so a layer of the loop holds about twice one outside it.
//! The host experts the room cannot hold are paged ([`PlanInputs::with_nvme_tier`]).
//!
//! The prompt batch's card buffers are the plan's prompt reserve ([`prompt_reserve_bytes`] at
//! [`PROMPT_ROWS`] rows), and the indexer's scores over the context are its position scratch
//! ([`index_scores_row_bytes`]).

use gguf::Split;
use models::ModelSpec;

use super::hparams::Hparams;
use super::names as stems;
use super::spec;
use super::stream::{bulk_host_bytes, bulk_pass_bytes};
use crate::arch::kv_quant::{KvPair, KvSideFmt};
use crate::arch::names::blk;
use crate::arch::place_hybrid::{self, routed_batch, site_reads};
use crate::placement::kernels::SiteAct;
use crate::placement::kernels::attention::Forms;
use crate::placement::kernels::ffn::{PromptWalk, dense_route_bytes};
use crate::placement::kernels::heads::{UpProj, k_b, v_b};
use crate::placement::{ModelTensors, PlacementError};
use bloomery_levers::KvHost;

pub use place_hybrid::{KvLayout, PlaceError};

/// What a plan of a `glm_loop` file is made from, read from its headers.
pub type PlanInputs = place_hybrid::PlanInputs<Hparams>;

/// The engine the plan's refusals name.
const ENGINE: &str = "GLM-5.4";

/// The rows of a prompt block the reserve is sized for, the host union's columns: the widest launch
/// a second walk's ring keeps room for beside its window.
pub const PROMPT_ROWS: usize = crate::moe::UNION_MAX_COLS;

/// The form a server keeps the cached latents in where its flags name none; `q8_0` and `f16` stay
/// values of `--cache-type-k`.
pub const LATENT_KV: KvPair = KvPair {
    k: KvSideFmt::Hq4,
    v: KvSideFmt::Hq4,
};

/// Rows one attention launch of the prompt batch reads: the partials' rows, which a unit's rows
/// walk a sub-block at a time.
pub const ATTN_ROWS: usize = 8;

/// Rows one indexer launch of the prompt batch scores.
pub const IDX_CHUNK: usize = 16;

/// The selected latent flash's segments past one segment's keys, and a segment's keys: the flash
/// kernels' own, which the body holds these to.
pub const FLASH_SEGMENTS: u64 = 80;
pub const SEG_KEYS: u64 = 64;

/// The bytes of indexer scores a position of the context takes on the card: one f32 a row an indexer
/// launch scores, on the prompt batch's scratch and the step's own row of one, each of which every
/// full layer uses in turn.
#[must_use]
pub fn index_scores_row_bytes() -> u64 {
    4 * (IDX_CHUNK as u64 + 1)
}

fn overflow() -> PlacementError {
    PlacementError::Metadata {
        key: "glm_loop prompt reserve".into(),
        detail: "buffer bytes overflow u64".into(),
    }
}

/// The lists a prompt unit keeps, `top_k` cells a row each: one of its own for every full layer whose
/// list a later walk joins, which that walk reads after the layers between wrote theirs, and one the
/// other full layers write in turn.
#[must_use]
pub fn held_lists(spec: &ModelSpec) -> usize {
    1 + spec::list_joins(spec)
        .iter()
        .filter(|&&joins| joins)
        .count()
}

/// Whether some trunk layer reads its `attn_v_b` as a stack of the heads, over a q8_1 column a head.
/// A per-head matrix of a type no launch reads is refused by name here, before anything loads.
pub fn head_stacks(hp: &Hparams, model: &ModelTensors) -> Result<bool, PlacementError> {
    let mut stacks = false;
    for l in 0..hp.n_trunk {
        let (k, v) = (blk(l, stems::ATTN_K_B), blk(l, stems::ATTN_V_B));
        let refuse = |name: &str| {
            let name = name.to_owned();
            move |detail| PlacementError::Tensor { name, detail }
        };
        for t in &model.tensors {
            if t.name == k {
                k_b(&k, t.ty).map_err(refuse(&k))?;
            } else if t.name == v {
                stacks |= v_b(&v, t.ty).map_err(refuse(&v))? != UpProj::Planes;
            }
        }
    }
    Ok(stacks)
}

/// The prompt batch's attention buffers over `rows` rows a unit and `sets` units a walk, in f32 or u32
/// values a row unless said: the
/// normed input and the output (two hidden rows), the query latent and its norm, the projected heads
/// and their roped form, the queries absorbed into the latent beside their roped part, the cached row
/// (projected, normed, roped), the index queries, heads' weights and key, and the heads' values. A unit
/// holds its own of what a later layer or launch of the walk reads after another unit ran: each row's
/// rope row and its bits, the lists it keeps ([`held_lists`]) and the second walk's, its ring row and
/// three counts, and the list's width. Then an indexer launch's queries and weights a token per column,
/// a sub-block's latent outputs and the flash partials over the widest list, which is the first walk's
/// `top_k` beside the second's window; the q8 forms the projections read at each of their three widths;
/// and, where a layer's values are read off a stack of the heads ([`head_stacks`]), a sub-block's latent
/// outputs in the q8_1 form with each column's head.
pub fn attention_bytes(
    hp: &Hparams,
    spec: &ModelSpec,
    model: &ModelTensors,
    (rows, sets): (u64, u64),
) -> Result<u64, PlacementError> {
    let w = |v: usize| v as u64;
    let (hidden, heads, latent, rope) =
        (w(hp.n_embd), w(hp.n_head), w(hp.kv_lora), w(hp.rope_dims));
    let (q_lora, idx_heads, idx_d) = (w(hp.q_lora), w(hp.indexer_heads), w(hp.indexer_d));
    let values = heads * w(hp.head_v);
    let top_k = w(hp.indexer_top_k);
    let listed = top_k + w(hp.region.window);
    let index = idx_heads * (idx_d + 1);
    let row_values = 2 * hidden
        + 2 * q_lora
        + 2 * heads * w(hp.head_k)
        + heads * (latent + rope)
        + 3 * (latent + rope)
        + index
        + idx_d
        + values;
    let unit_values = (2 * rope + w(held_lists(spec)) * top_k + listed + 4)
        .checked_mul(rows)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(sets))
        .ok_or_else(overflow)?;
    let q_rows = w(ATTN_ROWS) * heads;
    let segments = if listed <= SEG_KEYS {
        1
    } else {
        FLASH_SEGMENTS
    };
    let launch_values = w(IDX_CHUNK) * index + q_rows * (latent + segments * (latent + 2));
    let (mut from_hidden, mut from_query, mut from_values) =
        (Forms::default(), Forms::default(), Forms::default());
    for l in 0..hp.n_trunk {
        let reads = |stem| site_reads(model, &blk(l, stem));
        for stem in [stems::ATTN_Q_A, stems::ATTN_KV_A_MQA] {
            from_hidden = from_hidden.with(reads(stem)?);
        }
        from_query = from_query.with(reads(stems::ATTN_Q_B)?);
        from_values = from_values.with(reads(stems::ATTN_OUTPUT)?);
        if hp.runs_indexer(l) {
            from_hidden = from_hidden
                .with(reads(stems::INDEXER_ATTN_K)?)
                .with(reads(stems::INDEXER_PROJ)?);
            from_query = from_query.with(reads(stems::INDEXER_ATTN_Q_B)?);
        }
    }
    let head_cols = if head_stacks(hp, model)? {
        Forms::default()
            .with(SiteAct::Q8x128)
            .bytes(q_rows, latent)
            .and_then(|b| b.checked_add(q_rows.checked_mul(4)?))
    } else {
        Some(0)
    };
    let terms = [
        head_cols,
        row_values
            .checked_mul(rows)
            .and_then(|v| v.checked_add(launch_values))
            .and_then(|v| v.checked_add(unit_values))
            .and_then(|v| v.checked_mul(4)),
        from_hidden.bytes(rows, hidden),
        from_query.bytes(rows, q_lora),
        from_values.bytes(rows, values),
        dense_route_bytes(rows),
    ];
    terms
        .into_iter()
        .try_fold(0u64, |sum, t| sum.checked_add(t?))
        .ok_or_else(overflow)
}

/// The prompt batch's card bytes over `rows` rows a unit and `sets` units a walk: the attention's
/// ([`attention_bytes`]), each unit's rows with the row each walk of the loop starts from beside its
/// damp value, and the routed block's batch ([`routed_batch`]), which the units run in turn.
pub fn prompt_reserve_bytes(
    hp: &Hparams,
    spec: &ModelSpec,
    model: &ModelTensors,
    (rows, sets): (u64, u64),
) -> Result<u64, PlacementError> {
    let hidden = hp.n_embd as u64;
    let walk = PromptWalk { hidden, sets }.bytes(rows);
    let damp = hidden
        .checked_add(1)
        .and_then(|v| v.checked_mul(rows))
        .and_then(|v| v.checked_mul(sets))
        .and_then(|v| v.checked_mul(4));
    let ffn = routed_batch(spec, model, rows, false)?.bytes(rows);
    [walk, damp, ffn]
        .into_iter()
        .try_fold(attention_bytes(hp, spec, model, (rows, sets))?, |sum, t| {
            sum.checked_add(t?)
        })
        .ok_or_else(overflow)
}

/// Price the prompt group `group` before the plan borrows the inputs: each unit of the group takes its
/// own rows, words and lists, and the rest is shared. A group of more than one also takes the buffers of the
/// pass that reads a layer's experts whole ([`bulk_pass_bytes`]) and, on the host, the pinned staging they
/// cross in ([`bulk_host_bytes`]). Refused by name for a group outside 1 to the lever's most; the reserves
/// are left as they were then.
pub fn configure_group(inputs: &mut PlanInputs, group: usize) -> Result<(), PlacementError> {
    runtime::prompt::check_group(group, bloomery_levers::PREFILL_GROUP_MAX as usize).map_err(
        |error| PlacementError::Metadata {
            key: runtime::prompt::GROUP_LEVER.into(),
            detail: error.to_string(),
        },
    )?;
    let sets = runtime::prompt::group_sets(group) as u64;
    let units = prompt_reserve_bytes(
        &inputs.hp,
        &inputs.spec,
        &inputs.model,
        (PROMPT_ROWS as u64, sets),
    )?;
    let (pass, staging) = if group > 1 {
        (bulk_pass_bytes(inputs)?, bulk_host_bytes(inputs)?)
    } else {
        (0, 0)
    };
    inputs.prompt_reserve = units.checked_add(pass).ok_or_else(overflow)?;
    inputs.prompt_host = staging;
    Ok(())
}

impl PlanInputs {
    /// [`PlanInputs::describe`], then the file refused with every feature no row of the family's
    /// program covers ([`PlacementError::Unimplemented`]).
    pub fn read(split: &Split) -> Result<PlanInputs, PlacementError> {
        PlanInputs::describe(split)?.runnable()
    }

    /// The file as it is, whatever the coverage list holds, and the host's room and the arena's
    /// given bytes, a room that cannot be read refused by name. The prompt reserve is the batch of one
    /// unit a walk; a load that runs a prompt group of more prices it by [`configure_group`].
    pub fn describe(split: &Split) -> Result<PlanInputs, PlacementError> {
        let hp = Hparams::read(split)?;
        let read = spec::read(split)?;
        let reserve =
            prompt_reserve_bytes(&hp, &read.spec, &read.tensors, (PROMPT_ROWS as u64, 1))?;
        let listed = hp.indexer_top_k as u64;
        Ok(PlanInputs::new(ENGINE, hp, read.tensors, read.spec)?
            .with_position_scratch(index_scores_row_bytes())
            .with_latent_rooms(listed)
            .with_kv_host_unset(KvHost::Off)
            .with_prompt_reserve(reserve)
            .with_nvme_tier())
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU64, NonZeroUsize};

    use super::super::fixture::header::{
        Mix, file, keys, open, open_in, released, released_llama_cpp, tensors,
    };
    use super::*;
    use crate::arch::names::routed_stacks;
    use crate::arch::place_hybrid::assert_ring_cap;
    use crate::arch::place_hybrid::stream_slot_bytes;
    use crate::arch::synthetic::Ty;
    use crate::placement::kernels::ffn::{WideBlock, WideForms};
    use crate::placement::kernels::{DownAct, DownForms, q8_act_bytes};
    use crate::placement::workstation::{self, CardSpec, HostNeed, HostRead};
    use crate::placement::{self, KvBytes, PlanLevers};
    use bloomery_levers::KvFloor;

    const MIB: u64 = 1 << 20;

    /// A 32 GB card as its driver reports it: 33,766,244,352 bytes a plan can use.
    const CARD: CardSpec = CardSpec {
        name: "32 GB card",
        total_bytes: 32_607 * MIB,
        driver_reserve_bytes: 32_607 * MIB - 33_766_244_352,
        device: None,
        free_bytes: None,
        held_by: None,
        integrated: false,
        margin_bytes: None,
        granule_bytes: workstation::GRANULE,
    };

    /// A file of the released model with Q4_K projections, a Q6_K head and routed stacks of the
    /// types given, on a host of [`workstation::HOST_USABLE`].
    fn inputs(tag: &str, gate_up: Ty, down: Ty) -> PlanInputs {
        let mix = Mix {
            gate: gate_up,
            up: gate_up,
            down,
            trunk: Ty::Q4K,
            v_b: Ty::Q8_0,
            damp: Ty::F32,
            head: Ty::Q6K,
            embed: Ty::Q4K,
        };
        let hp = released();
        let split = open(tag, &keys(&hp), &tensors(&hp, &mix));
        let mut inputs = PlanInputs::describe(&split).expect("describes");
        inputs.room = (workstation::HOST_USABLE, HostRead::Given);
        inputs
    }

    /// The released model's stores: 78 latent rows and 21 index keys a position, and behind each of
    /// the loop's 28 layers' rows the second walk's ring. f16 rows are 1,152 B (512 latent values
    /// and 64 roped), q8_0 672 and hq4 416, so a position takes 95,232, 57,792 and 37,824 B; the
    /// rings are 128 rows a layer for one-token launches (4.1 MB) and 4,223 for launches of 4,096
    /// (136 MB), whatever the context. Mutants: the loop's layers sized as one walk (no ring), as
    /// two whole walks (2 x ctx rows), or the index key counted on every layer.
    #[test]
    fn the_stores_are_a_row_a_position_and_a_short_ring() {
        let inputs = PlanInputs::describe(&file("stores", &released())).expect("describes");
        let one = |fmt| {
            inputs
                .kv
                .clone()
                .with_latent_kv(fmt)
                .expect("512 values are whole blocks")
                .with_pass_rows(NonZeroU64::MIN)
        };
        let ring_rows = 28 * 128;
        for (fmt, row, position) in [
            (KvSideFmt::F16, 1_152, 95_232),
            (KvSideFmt::Q8_0, 672, 57_792),
            (KvSideFmt::Hq4, 416, 37_824),
        ] {
            assert_eq!(78 * row + 21 * 256, position);
            for ctx in [32_768, 131_072, 262_144] {
                let bytes = one(fmt).bytes(0..78, ctx);
                println!("stores {} @{ctx}: {bytes} B", fmt.name());
                assert_eq!(
                    bytes,
                    position * ctx + ring_rows * row,
                    "{} @{ctx}",
                    fmt.name()
                );
            }
        }
        assert_eq!(ring_rows * 1_152, 4_128_768);
        let wide = inputs
            .kv
            .clone()
            .with_pass_rows(NonZeroU64::new(4_096).expect("not zero"));
        assert_eq!(
            wide.bytes(0..78, 262_144) - 95_232 * 262_144,
            28 * 4_223 * 1_152
        );
        let kv = one(KvSideFmt::F16);
        let rows = |l| kv.rows_at(l, 4_096);
        assert_eq!(
            [rows(25), rows(26), rows(53), rows(54)],
            [4_096, 4_224, 4_224, 4_096]
        );
        // A context shorter than the window has no row the ring would wrap.
        assert_eq!(kv.rows_at(26, 64), 128);
        assert_eq!(kv.layer_bytes(26, 4_096), 4_224 * 1_152 + 4_096 * 256);
        assert_eq!(kv.layer_bytes(27, 4_096), 4_224 * 1_152);
        assert_eq!(
            kv.layer_bytes(78, 4_096),
            0,
            "the next-token layer keeps nothing here"
        );
    }

    /// The released model planned on a 32 GB card beside the workstation's host, by routed types,
    /// context and K/V format: printed, and held to what the plan must be.
    ///
    /// - A routed layer whose stacks the common leg runs holds card experts, a loop layer twice one
    ///   outside it to within the rounding of a slot, so the card takes more of a token's picks than
    ///   an even spread of as many experts would. The leg runs a Q3_K down beside a gate·up it runs
    ///   and no Q3_K gate·up, so a file of all three holds every expert on the host.
    /// - The dense lead holds none, and every expert is on the card, the host or the NVMe tier, which
    ///   pages where the experts pass the host's room.
    /// - f16 rows at 262,144 positions do not fit beside the trunk, and are refused by the card's
    ///   bytes; a quantized latent fits.
    ///
    /// Mutants: the common plan without [`PlanLevers::weighing_visits`] (an even spread), the
    /// second walk's rows left out of the stores.
    #[test]
    fn the_released_model_is_planned_by_visits() {
        // The types, whether the common leg runs them and whether their experts pass the host.
        let mixes = [
            (Ty::Iq1S, Ty::Iq1S, true, false),
            (Ty::Iq2Xxs, Ty::Iq2Xxs, true, false),
            (Ty::Iq2Xxs, Ty::Q3K, true, false),
            (Ty::Iq2Xxs, Ty::Q4K, true, false),
            (Ty::Q3K, Ty::Q3K, false, true),
            (Ty::Q4K, Ty::Q4K, true, true),
        ];
        let part = 6_144 * 2_048u64;
        let gb = |b: u64| b as f64 / 1e9;
        for (gate_up, down, leg, pages) in mixes {
            let expert = 2 * gate_up.bytes(part) + down.bytes(part);
            let base = inputs(&format!("plan-{gate_up:?}-{down:?}"), gate_up, down);
            let machine = workstation::plan_on(CARD, base.model.layers);
            for (ctx, fmt) in [
                (4_096u64, KvSideFmt::F16),
                (32_768, KvSideFmt::F16),
                (131_072, KvSideFmt::F16),
                (131_072, KvSideFmt::Hq4),
                (262_144, KvSideFmt::Q8_0),
                (262_144, KvSideFmt::Hq4),
            ] {
                let at = format!("{gate_up:?}/{down:?} ctx={ctx} kv={}", fmt.name());
                let mut inputs = base.clone();
                inputs.kv = inputs.kv.with_latent_kv(fmt).expect("whole blocks");
                let plan = inputs
                    .plan(&machine, ctx, &PlanLevers::default())
                    .unwrap_or_else(|e| panic!("{at}: {e}"));
                let bad = plan.violations();
                assert!(bad.is_empty(), "{at}: {}", placement::joined(&bad));
                let (card, host) = (&plan.cards[0], &plan.host);
                let outside = || plan.n_l[3..26].iter().chain(&plan.n_l[54..]);
                let inside = || plan.n_l[26..54].iter();
                let span = |mut n: Vec<u64>| {
                    n.sort_unstable();
                    (n[0], n[n.len() - 1])
                };
                let (out, core) = (
                    span(outside().copied().collect()),
                    span(inside().copied().collect()),
                );
                let picks = outside().sum::<u64>() + 2 * inside().sum::<u64>();
                println!(
                    "plan {at}: dense {:.2} GB, kv {:.2}, prompt {:.2}, card experts {} = {:.2} GB \
                     ({}..{} a layer outside the loop, {}..{} in it, {:.1} % of the picks); host \
                     experts {:.1} GB, nvme {:.1} GB",
                    gb(card.dense_bytes),
                    gb(card.kv_bytes),
                    gb(card.prompt_bytes),
                    card.experts,
                    gb(card.expert_bytes),
                    out.0,
                    out.1,
                    core.0,
                    core.1,
                    100.0 * picks as f64 / (103.0 * 256.0),
                    gb(host.expert_bytes),
                    gb(host.nvme_expert_bytes),
                );
                assert_eq!(plan.n_l[..3], [0, 0, 0], "{at}: the dense lead");
                assert_eq!(
                    card.expert_bytes + host.expert_bytes + host.nvme_expert_bytes,
                    75 * 256 * expert,
                    "{at}: every expert is in one place"
                );
                assert_eq!(host.nvme_expert_bytes > 0, pages, "{at}: the NVMe tier");
                if leg {
                    assert!(out.0 > 0, "{at}: every routed layer holds an expert");
                    assert!(
                        2 * out.0 <= core.1 + 2 && core.0 <= 2 * out.1,
                        "{at}: {core:?} in the loop beside {out:?}"
                    );
                    assert!(
                        75 * picks > 103 * card.experts,
                        "{at}: {picks} picks of {} experts, no more than an even spread's",
                        card.experts
                    );
                } else {
                    assert_eq!(card.experts, 0, "{at}: the leg runs no Q3_K gate·up");
                }
            }
            let refused = base
                .plan(&machine, 262_144, &PlanLevers::default())
                .expect_err("f16 rows do not fit beside the trunk")
                .to_string();
            println!("plan {gate_up:?}/{down:?} ctx=262144 kv=f16: {refused}");
            assert!(refused.contains("32 GB card"), "{refused}");
        }
    }

    /// The files people publish, in llama.cpp's form, by the types their headers name: a gate and an
    /// up of two types beside a Q6_K trunk whose values are read off a stack of the heads, and a
    /// one-type gate·up under planes with Q8_0 damp gates. Every routed layer gets card experts, and
    /// only the stacked values cost the batch its extra columns. A per-head matrix of a type no
    /// launch reads is refused by its name. Mutants: the looped body's pairs gone (0 card experts);
    /// `head_stacks` always false (the bytes are equal).
    #[test]
    fn the_published_mixes_card_every_routed_layer() {
        let published = |tag: &str, mix: &Mix| {
            let hp = released_llama_cpp();
            open_in(hp.dialect, tag, &keys(&hp), &tensors(&hp, mix))
        };
        let six = |gate, up| Mix {
            gate,
            up,
            down: up,
            trunk: Ty::Q6K,
            v_b: Ty::Q6K,
            damp: Ty::Bf16,
            head: Ty::Q6K,
            embed: Ty::Q6K,
        };
        let eight = |gate, up, down| Mix {
            gate,
            up,
            down,
            trunk: Ty::Q8_0,
            v_b: Ty::Q8_0,
            damp: Ty::Q8_0,
            head: Ty::Q8_0,
            embed: Ty::Q8_0,
        };
        for (tag, mix, stacked) in [
            ("pub-iq1m", six(Ty::Iq2Xxs, Ty::Iq1M), true),
            ("pub-iq2s", six(Ty::Iq2S, Ty::Iq2Xs), true),
            ("pub-loop", eight(Ty::Iq2Xs, Ty::Iq2Xs, Ty::Iq2S), false),
            ("pub-rest", eight(Ty::Iq2Xxs, Ty::Iq1M, Ty::Iq2Xxs), false),
            ("pub-low", eight(Ty::Iq1M, Ty::Iq1S, Ty::Iq1M), false),
        ] {
            let mut inputs = PlanInputs::describe(&published(tag, &mix)).expect("describes");
            inputs.room = (workstation::HOST_USABLE, HostRead::Given);
            inputs.kv = inputs.kv.with_latent_kv(KvSideFmt::Hq4).expect("blocks");
            assert_eq!(inputs.model.layers, 78, "{tag}");
            let machine = workstation::plan_on(CARD, inputs.model.layers);
            let plan = inputs
                .plan(&machine, 32_768, &PlanLevers::default())
                .unwrap_or_else(|e| panic!("{tag}: {e}"));
            println!("plan {tag}: {:?}", plan.n_l);
            assert!(
                plan.n_l[3..].iter().all(|&n| n > 0),
                "{tag}: {:?}",
                plan.n_l
            );
            assert_eq!(
                head_stacks(&inputs.hp, &inputs.model).expect("read"),
                stacked,
                "{tag}"
            );
            let sized = |model: &ModelTensors| {
                attention_bytes(&inputs.hp, &inputs.spec, model, (512, 1)).expect("sized")
            };
            let mut planes = inputs.model.clone();
            for t in &mut planes.tensors {
                if t.name.ends_with("attn_v_b.weight") {
                    t.ty = gguf::GgmlType::Q8_0;
                }
            }
            assert_eq!(sized(&inputs.model) > sized(&planes), stacked, "{tag}");
        }
        let mut bad = PlanInputs::describe(&published("pub-bad", &six(Ty::Iq2S, Ty::Iq2Xs)))
            .expect("describes");
        let name = blk(30, stems::ATTN_K_B);
        let k = bad.model.tensors.iter_mut().find(|t| t.name == name);
        k.expect("the keys' heads").ty = gguf::GgmlType::Q2_K;
        let e = head_stacks(&bad.hp, &bad.model).expect_err("no launch reads Q2_K heads");
        assert!(e.to_string().contains(&name), "{e}");
    }

    /// The common routed batch of the released file: 256 experts of which 8 are picked, the shared
    /// expert's block and the dense lead's each at its own width, their Q4_K projections over the
    /// 128-value form, and the card leg's scratch in the one down form the stacks read. A projection
    /// the description does not hold is refused by its name. Mutants: the dense lead left out, the
    /// shared block at the routed expert's names.
    #[test]
    fn the_routed_batch_is_the_files_widest_blocks() {
        let inputs = inputs("batch", Ty::Iq2Xxs, Ty::Iq2Xxs);
        let batch = routed_batch(&inputs.spec, &inputs.model, 512, false).expect("priced");
        let wide = |ff| WideBlock {
            hidden: 6_144,
            ff,
            input: WideForms::default().with(SiteAct::Q8x128),
            down: WideForms::default().with(SiteAct::Q8x128),
        };
        assert_eq!(batch.shared, wide(2_048));
        assert_eq!(batch.dense, Some(wide(12_288)));
        assert_eq!((batch.hidden, batch.experts, batch.used), (6_144, 256, 8));
        let leg = batch.card.expect("the common leg's scratch");
        assert_eq!(
            (leg.n_embd, leg.ff, leg.n_used, leg.chunk),
            (6_144, 2_048, 8, 512)
        );
        assert_eq!(leg.downs, DownForms::of(DownAct::Q8Act));
        let mut model = inputs.model.clone();
        let name = blk(1, stems::FFN_UP);
        model.tensors.retain(|t| t.name != name);
        let e = routed_batch(&inputs.spec, &model, 512, false).expect_err("no such tensor");
        assert!(e.to_string().contains(&name), "{e}");
    }

    /// The prompt batch's bytes by the released widths, at Q4_K projections and 512 rows: the
    /// attention's rows are 127,076 values a row, 4,128 a row of an indexer launch of 16 beside the
    /// list's width, and 41,632 a query head of a sub-block of 8 rows [derived], and beside them the q8
    /// columns the projections read of the hidden row, the query latent and the heads' values, and the
    /// route; the scores are 16 f32 a position and the step's one. Mutants: a term of the front left
    /// out, the list counted without the second walk's window, or one list held for the whole trunk.
    #[test]
    fn the_prompt_reserve_counts_the_front() {
        let inputs = inputs("reserve", Ty::Iq2Xxs, Ty::Iq2Xxs);
        let rows = PROMPT_ROWS as u64;
        let attention =
            attention_bytes(&inputs.hp, &inputs.spec, &inputs.model, (rows, 1)).expect("sized");
        assert_eq!(
            held_lists(&inputs.spec),
            8,
            "the loop's seven full layers and the rest's one"
        );
        let floats = 4 * (127_076 * rows + 16 * 4_128 + 1 + 8 * 64 * (512 + 80 * 514));
        let q8 = q8_act_bytes;
        let forms = q8(rows, 6_144) + q8(rows, 2_048) + q8(rows, 64 * 256);
        assert_eq!(
            attention,
            floats + forms + dense_route_bytes(rows).expect("a route")
        );
        let whole = prompt_reserve_bytes(&inputs.hp, &inputs.spec, &inputs.model, (rows, 1))
            .expect("sized");
        println!("prompt reserve: attention {attention} B, whole {whole} B");
        assert_eq!(inputs.prompt_reserve, whole);
        assert!(whole > attention);
        // A unit past the first: its rows in and out of a layer with their positions and counts, the row
        // and damp value of a walk's start, its eight lists and the second walk's of a window more, its rope
        // rows and its counts.
        let lists = 8 * 2_048 + 2_048 + 128;
        let unit = 4 * ((2 * 6_144 + 2 + 6_145 + lists + 2 * 64 + 4) * rows + 1);
        let pass = bulk_pass_bytes(&inputs).expect("the stacks read a pass");
        assert!(pass > 2 * 4 * 512 * 8 * 2_048, "{pass}");
        let slot = stream_slot_bytes(&inputs.model, routed_stacks, 256).expect("the stacks");
        for (group, sets) in [(1, 1), (2, 3), (4, 5), (8, 9)] {
            let mut inputs = inputs.clone();
            configure_group(&mut inputs, group).expect("priced");
            let pass = if group > 1 { pass } else { 0 };
            assert_eq!(
                inputs.prompt_reserve,
                whole + (sets - 1) * unit + pass,
                "{group}"
            );
            let staged = if group > 1 { 48 * slot } else { 0 };
            assert_eq!(inputs.prompt_host, staged, "{group}");
        }
        let mut refused = inputs.clone();
        let e = configure_group(&mut refused, 9).expect_err("past the lever's most");
        assert!(e.to_string().contains("BLOOMERY_PREFILL_GROUP"), "{e}");
        assert_eq!(refused.prompt_reserve, whole);
        assert_eq!(index_scores_row_bytes(), 68);
        let kv = &inputs.kv;
        let rope_rows = kv
            .clone()
            .with_position_scratch(0)
            .stage_position_bytes(4_096);
        assert_eq!(kv.stage_position_bytes(4_096) - rope_rows, 68 * 4_096);
    }

    /// A plan that streams keeps the ring at its floor out of the expert budget by the one rule, 128 slots
    /// of 11.9 MB and the pass, whatever the group; a plan that does not gives the ring no room. Mutants:
    /// the ring left out of the budget, or a half of another floor.
    #[test]
    fn a_streaming_plan_keeps_the_ring_out_of_the_expert_budget() {
        use super::super::stream::{STREAM_HALF_SLOTS, stream_ring, stream_room_cap};
        let mut inputs = inputs("ring", Ty::Iq2Xxs, Ty::Q3K);
        configure_group(&mut inputs, 4).expect("priced");
        let machine = workstation::plan_on(CARD, inputs.model.layers);
        let ring = stream_ring(&inputs).expect("a ring");
        assert_eq!((ring.floor, ring.slot), (STREAM_HALF_SLOTS, 11_894_784));
        let (stage, n_l) = assert_ring_cap(&inputs, ring, &machine, 8_192);
        println!(
            "ring half {} slots, experts a layer {n_l:?}",
            stage.ring_half
        );
        assert!(stage.ring_half >= STREAM_HALF_SLOTS);
        let levers = PlanLevers::default();
        let plain = inputs.plan(&machine, 8_192, &levers).expect("plans");
        assert_eq!(stream_room_cap(&plain, &inputs), 0);
        let streamed = inputs.clone().with_stream().expect("a ring");
        let plan = streamed.plan(&machine, 8_192, &levers).expect("plans");
        assert!(stream_room_cap(&plan, &streamed) >= 2 * STREAM_HALF_SLOTS * 11_894_784);
    }

    /// A server with no lever and no flag set offers 262,144 positions at the experts of the plan's floor:
    /// the pages past it stay on the card and take experts' room as a chat reaches them, fewer in a packed form
    /// than in f16, whose rows of every position the card does not hold. Mutants: the family's backing left to
    /// the common server's, the rooms left undeclared.
    #[test]
    fn an_unset_server_offers_its_whole_context_at_the_floors_experts() {
        const WHOLE: u64 = 262_144;
        let mut inputs = inputs("whole-context", Ty::Iq2Xxs, Ty::Q3K);
        configure_group(&mut inputs, 8).expect("priced");
        let machine = workstation::plan_on(CARD, inputs.model.layers);
        let unset = inputs.resolve_kv(PlanLevers::default(), KvFloor::Unset, None);
        assert_eq!(
            (unset.kv_floor_default, unset.kv_host),
            (Some(8_192), KvHost::Off)
        );
        let spill = inputs.resolve_kv(PlanLevers::default(), KvFloor::Unset, Some(KvHost::Spill));
        assert_eq!(spill.kv_host, KvHost::Spill, "a set word stands");
        let form = |fmt| {
            let kv = KvPair { k: fmt, v: fmt };
            let layout = inputs.kv.clone().with_cache_kv(kv).expect("a form");
            let mut inputs = inputs.clone();
            inputs.kv = layout;
            inputs
        };
        let experts = |inputs: &PlanInputs, ctx: u64, floor: KvFloor| -> Option<u64> {
            let levers = inputs.resolve_kv(PlanLevers::default(), floor, None);
            let plan = inputs.plan(&machine, ctx, &levers).ok()?;
            Some(plan.n_l.iter().sum())
        };
        let mut deep = Vec::new();
        for fmt in [KvSideFmt::F16, KvSideFmt::Q8_0, KvSideFmt::Hq4] {
            let inputs = form(fmt);
            let short = experts(&inputs, 8_192, KvFloor::Unset).expect("plans");
            let whole = experts(&inputs, WHOLE, KvFloor::Unset).expect("plans");
            let filled =
                [32_768, 65_536, 131_072, WHOLE].map(|n| experts(&inputs, n, KvFloor::At(n)));
            println!(
                "{fmt:?}: {short} experts at 8,192 positions; {WHOLE} at the floor: {whole}, filled {filled:?}"
            );
            assert!(whole * 100 >= short * 97, "{fmt:?}: {whole} of {short}");
            assert!(filled.is_sorted_by(|a, b| a > b), "{filled:?}");
            deep.push(filled[3]);
        }
        assert_eq!(deep[0], None, "f16 rows of every position pass the card");
        assert!(deep.is_sorted_by(|a, b| a < b), "{deep:?}");
    }

    /// A plan at the floor is served only for a context its rooms reach as a chat grows, counted here from
    /// the plan's own numbers: a position's bytes past the floor against the card's bytes past its margin and
    /// one count of slots off all 75 layers, which the layer with the fewest bounds by the word's pinned and
    /// spare slots, the one that moves and the one the rule keeps. On a free 32 GB card the packed form serves
    /// 262,144 positions so, q8_0 and f16 fewer; on a card with 28 GB free fewer again, and on a host whose
    /// room makes the residency pin more. A set context past that, and any past the card's own free bytes
    /// where the room turned the residency off, is laid out whole at the start. Mutant: the reach judged by
    /// the whole context's own plan, whose layers give up unequal counts.
    #[test]
    fn a_floor_plan_is_served_only_where_its_rooms_reach_the_context() {
        use crate::placement::Plan;
        use crate::placement::ctx_ask::{Ask, Cap, Limit, Steps, choose_capped, probe_of};
        use bloomery_levers::{RESIDENCY_SERVING, ResidencyPick, ResidencyWhy, UnhostedPool};
        const WHOLE: u64 = 262_144;
        const SLOT: i128 = 11_894_784;
        let mut base = inputs("reach", Ty::Iq2Xxs, Ty::Q3K);
        configure_group(&mut base, 8).expect("priced");
        let one = NonZeroUsize::MIN;
        // The word an unset residency settles to on `plan`, at the room the inputs name.
        let word = |inputs: &PlanInputs, plan: &Plan<'_>| {
            bloomery_levers::residency_at_plan(
                UnhostedPool::NotCarried,
                ResidencyPick {
                    word: RESIDENCY_SERVING,
                    why: ResidencyWhy::Place,
                },
                plan.n_l.iter().copied(),
                plan.host.experts,
                |p| placement::churn::ChurnPool::of(plan, 0, p).map(|pool| pool.bytes),
                plan.host.headroom_bytes,
                HostNeed::of(plan, 0).room_left(&inputs.room),
            )
            .expect("the pool is counted")
            .word
        };
        let held = CardSpec {
            free_bytes: Some(28_000_000_000),
            ..CARD
        };
        let count = |plan: &Plan<'_>| plan.n_l.iter().sum::<u64>();
        let steps = Steps {
            floor: 4_096,
            step: 1_024,
        };
        let limit = Limit {
            positions: 1 << 20,
            source: "context_length",
        };
        let (mut offered, mut unreached) = (Vec::new(), Vec::new());
        // The host's room: ample, short of the pool of the word's own pins, and short of any pool.
        for (tag, card, room) in [
            ("free card", CARD, workstation::HOST_USABLE),
            ("28 GB free", held, workstation::HOST_USABLE),
            ("more pins", CARD, 222_000_000_000),
            ("residency off", CARD, 215_000_000_000),
        ] {
            let machine = workstation::plan_on(card, base.model.layers);
            for (fmt, row) in [
                (KvSideFmt::Hq4, 37_824),
                (KvSideFmt::Q8_0, 57_792),
                (KvSideFmt::F16, 95_232),
            ] {
                let at = format!("{tag}, {}", fmt.name());
                let mut inputs = base.clone();
                inputs.room = (room, HostRead::Given);
                inputs.kv = (inputs.kv.clone())
                    .with_cache_kv(KvPair { k: fmt, v: fmt })
                    .expect("a form");
                let levers = inputs.resolve_kv(PlanLevers::default(), KvFloor::Unset, None);
                let runs = |plan: &Plan<'_>| {
                    let word = word(&inputs, plan);
                    match tag {
                        "residency off" => assert_eq!(word, "off", "{at}"),
                        "more pins" => assert!(!["off", RESIDENCY_SERVING].contains(&word), "{at}"),
                        _ => assert_eq!(word, RESIDENCY_SERVING, "{at}"),
                    }
                    word
                };
                let served = |ctx: u64, set: bool| {
                    let plan = inputs.plan(&machine, ctx, &levers)?;
                    let word = runs(&plan);
                    inputs.served(plan, (&levers, one), set, word)
                };
                // What a floor plan's rooms ask past what the card finds for them.
                let past = |plan: &Plan<'_>| {
                    let floor = plan.kv_floor.expect("a floor plan");
                    let asks = i128::from(row * (plan.ctx_max - floor));
                    let fewest = *plan.n_l[3..].iter().min().expect("75 layers");
                    let kept = bloomery_levers::residency_word_least_fewest(runs(plan));
                    let slots = kept.map_or(0, |kept| fewest.saturating_sub(kept + 1));
                    let margin = i128::from(plan.machine.cards[0].margin_bytes);
                    let free = (plan.cards[0].headroom_bytes - margin).max(0);
                    asks - free - i128::from(slots) * 75 * SLOT
                };
                let cap = Some(Cap { bar: WHOLE });
                let unset = choose_capped(Ask::Default, 1, limit, steps, cap, |ctx| {
                    probe_of(served(ctx, false))
                })
                .unwrap_or_else(|e| panic!("{at}: {e}"));
                let floored = unset.plan.kv_floor.is_some();
                println!(
                    "{at}: unset {} positions, {} experts, at the floor {floored}",
                    unset.slot_ctx,
                    count(&unset.plan)
                );
                assert!(floored || tag == "residency off", "{at}");
                if floored && past(&unset.plan) > 0 {
                    unreached.push(format!("{at}: unset {}", unset.slot_ctx));
                }
                offered.push(unset.slot_ctx);
                for ctx in [32_768, 65_536, 131_072, 196_608, WHOLE] {
                    match served(ctx, true) {
                        Ok(plan) if plan.kv_floor.is_some() => {
                            if past(&plan) > 0 {
                                unreached.push(format!("{at}: set {ctx}"));
                            }
                        }
                        Ok(plan) => {
                            println!("{at}: {ctx} laid out whole, {} experts", count(&plan));
                            assert!(plan.violations().is_empty(), "{at}: {ctx}");
                            assert!(!floored || ctx > unset.slot_ctx, "{at}: {ctx}");
                        }
                        Err(e) => {
                            println!("{at}: {ctx}: {e}");
                            let whole = inputs.plan(&machine, ctx, &levers.whole());
                            assert!(whole.is_err(), "{at}: {ctx} fits beside the trunk");
                            assert_ne!(fmt, KvSideFmt::Hq4, "{at}: {ctx}");
                        }
                    }
                }
            }
        }
        assert!(
            unreached.is_empty(),
            "past what the card finds: {unreached:#?}"
        );
        assert_eq!(offered[0], WHOLE, "the packed form on a free card");
        assert!(offered[..3].is_sorted_by(|a, b| a > b), "{offered:?}");
        assert!(offered[1] > 131_072, "{offered:?}");
        for less in [&offered[3..6], &offered[6..9]] {
            assert!(
                offered[..3].iter().zip(less).all(|(a, b)| b < a),
                "{offered:?}"
            );
        }
    }
}
