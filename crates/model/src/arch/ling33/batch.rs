//! The card bytes a Ling 3.3 load keeps for its prompt calls, by the shapes the body makes them at.
//!
//! A prompt call walks the layers with its units of [`PROMPT_ROWS`] rows. A unit's mixer runs in
//! position order over runs of [`MIX_ROWS`] rows, and the rows between a mixer's launches are kept for
//! one run, whatever the units a walk takes: a delta layer's state and a latent layer's cache take one
//! run after another to the same bits as one launch of them all. Its feed-forward block runs the whole
//! unit ([`routed_batch`]), and the units of a walk take the mixer and the block in turn.

use models::ModelSpec;

use super::hparams::{Hparams, Kind};
use super::names;
use super::roles::INDEXER;
use super::stream::{bulk_host_bytes, bulk_pass_bytes, bulk_share_bytes};
use crate::arch::kv_quant::{KvPair, KvSideFmt};
use crate::arch::names::blk;
use crate::arch::place_hybrid::{routed_batch, site_reads};
use crate::placement::kernels::SiteAct;
use crate::placement::kernels::attention::Forms;
use crate::placement::kernels::ffn::{PromptWalk, dense_route_bytes};
use crate::placement::kernels::heads::{UpProj, k_b, v_b};
use crate::placement::{ModelTensors, PlacementError};
use gguf::GgmlType;
use runtime::reseat::tail_bytes;

use super::place::PlanInputs;

/// The rows of a prompt unit, the host union's columns.
pub const PROMPT_ROWS: usize = crate::moe::UNION_MAX_COLS;

/// The rows of a unit one run of a mixer takes: all of them. A projection's launch has a block for each
/// 64 rows and 128 outputs, so 128 rows through 8,192 outputs are 128 blocks where a card of 170 SMs
/// holds 340: the launch lasts as long as one block does, and a unit cut in four lasts four of them. A
/// row costs 0.9 MB of the card at the released widths ([`mixer_bytes`]) [derived].
pub const MIX_ROWS: usize = PROMPT_ROWS;

/// The form a server keeps the cached latents in where its flags name none; `q8_0` and `f16` stay
/// values of `--cache-type-k`.
pub const LATENT_KV: KvPair = KvPair {
    k: KvSideFmt::Hq4,
    v: KvSideFmt::Hq4,
};

/// Rows one attention launch of a mixer's run reads: the flash partials' rows.
pub const ATTN_ROWS: usize = 8;

/// Rows one indexer launch of a mixer's run scores.
pub const IDX_ROWS: usize = 16;

/// The most units one walk of the layers takes: 16,384 ids, one copy of a layer's host experts read by
/// all of them.
pub const WALK_UNITS: usize = 32;

/// The selected latent flash's segments past one segment's keys, and a segment's keys: the flash
/// kernels' own, which the body holds these to.
pub const FLASH_SEGMENTS: u64 = 80;
pub const SEG_KEYS: u64 = 64;

/// A pool's values in a raw index row, the key beside its gate.
const INDEX_ROW: u64 = 256;

impl Hparams {
    /// The most rows of a latent layer's cache a row attends: the tokens of the pools the indexer keeps
    /// and those of a pool not yet complete.
    #[must_use]
    pub const fn listed(&self) -> usize {
        self.indexer.top_k + self.indexer.kpool - 1
    }

    /// The raw index rows a latent layer keeps: a run's and those of a pool the run before left
    /// unfinished, whole pools.
    #[must_use]
    pub const fn index_ring(&self) -> usize {
        MIX_ROWS + self.indexer.kpool
    }

    /// The rows of the cache a row of `keys` live positions attends: every one of them while the
    /// complete pools are no more than the kept ones, else the kept pools' and the unfinished one's.
    #[must_use]
    pub const fn listed_at(&self, keys: usize) -> usize {
        let (kpool, top_k) = (self.indexer.kpool, self.indexer.top_k);
        if keys / kpool * kpool <= top_k {
            keys
        } else {
            top_k + keys % kpool
        }
    }
}

fn overflow() -> PlacementError {
    PlacementError::Metadata {
        key: "bailingmoe3 prompt reserve".into(),
        detail: "buffer bytes overflow u64".into(),
    }
}

/// The card bytes of the indexer's scores for each pool of the context: one f32 a row a launch scores.
/// Every latent layer uses them in turn; a layer's own row of one is the layout's.
#[must_use]
pub const fn index_scores_pool_bytes() -> u64 {
    4 * IDX_ROWS as u64
}

/// The card bytes a position of the context takes of the rope rows the latent layers read: one f32 a turned
/// value of a head.
#[must_use]
pub const fn rope_row_bytes(hp: &Hparams) -> u64 {
    4 * hp.mla.pe as u64
}

/// The file refused where a tensor of a latent layer's indexer is not F32: the indexer picks the rows
/// the attention reads, so a type that rounds it changes which rows those are, and the step reads its
/// key and its gate as one f32 weight.
pub fn check_indexer(hp: &Hparams, model: &ModelTensors) -> Result<(), PlacementError> {
    for l in (0..hp.n_layer).filter(|&l| hp.kind(l) == Kind::Csa) {
        for stem in INDEXER {
            let name = blk(l, stem.name);
            let found = model.tensors.iter().find(|t| t.name == name);
            if let Some(t) = found.filter(|t| t.ty != GgmlType::F32) {
                return Err(PlacementError::Tensor {
                    detail: format!(
                        "type {:?}; the indexer chooses the rows a step attends and is read as F32",
                        t.ty
                    ),
                    name,
                });
            }
        }
    }
    Ok(())
}

/// Whether some latent layer reads its `attn_v_b` as a stack of the heads, over a q8_1 column a head. A
/// per-head matrix of a type no launch reads is refused by name here, before anything loads.
pub fn head_stacks(hp: &Hparams, model: &ModelTensors) -> Result<bool, PlacementError> {
    let mut stacks = false;
    for l in (0..hp.n_layer).filter(|&l| hp.kind(l) == Kind::Csa) {
        let (k, v) = (names::attn_k_b(l), names::attn_v_b(l));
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

/// The bytes of a sequence's raw index rows, every latent layer's ring: whatever the context, so no term of
/// the plan's positions. One sequence's stand with the prompt batch's ([`mixer_bytes`]).
#[must_use]
pub fn index_ring_bytes(hp: &Hparams) -> u64 {
    let latent = (0..hp.n_layer).filter(|&l| hp.kind(l) == Kind::Csa).count();
    (latent * hp.index_ring()) as u64 * INDEX_ROW * 2
}

/// The mixers' buffers over a run of `rows` rows, whatever the units a walk takes: a delta layer's rows
/// between its launches with the batch's stage of q, k and v, and its update; a latent layer's, the index queries, their
/// weights and the key beside its gate, the rows' lists, an indexer launch's queries and weights a token
/// per column, a launch's latent outputs and the flash partials over the widest list; the q8 forms the
/// projections read at each of their three widths; and each latent layer's raw index rows.
pub fn mixer_bytes(hp: &Hparams, model: &ModelTensors, rows: u64) -> Result<u64, PlacementError> {
    let w = |v: usize| v as u64;
    let (hidden, heads) = (w(hp.n_embd), w(hp.n_head));
    let (m, ix) = (&hp.mla, &hp.indexer);
    let (q_lora, row) = (w(m.q_lora), w(m.row()));
    let latent = row - w(m.pe);
    let values = heads * w(m.head_v);
    let delta = heads * w(hp.kda.head_dim);
    let joined = 3 * delta;
    let kda = hidden + 3 * joined + 2 * w(hp.kda.head_dim) + 2 * heads + 5 * delta;
    let index = w(ix.heads) * (w(ix.d) + 1);
    let csa = hidden
        + 2 * q_lora
        + 2 * heads * w(m.head_k)
        + heads * row
        + 3 * row
        + heads
        + 2 * values
        + index
        + INDEX_ROW
        + w(hp.listed())
        + 1;
    let q_rows = w(ATTN_ROWS) * heads;
    let segments = if w(hp.listed()) <= SEG_KEYS {
        1
    } else {
        FLASH_SEGMENTS
    };
    // A run's update, whichever mixer made it.
    let update = hidden;
    let launch = w(IDX_ROWS) * index + q_rows * (latent + segments * (latent + 2));
    let (mut from_hidden, mut from_query, mut from_values) =
        (Forms::default(), Forms::default(), Forms::default());
    for l in 0..hp.n_layer {
        let reads = |name: String| site_reads(model, &name);
        if hp.kind(l) == Kind::Kda {
            for name in [
                names::attn_q(l),
                names::attn_k(l),
                names::attn_v(l),
                names::ssm_f_a(l),
                names::ssm_g_a(l),
                names::ssm_beta(l),
            ] {
                from_hidden = from_hidden.with(reads(name)?);
            }
        } else {
            for name in [
                names::attn_q_a(l),
                names::attn_kv_a_mqa(l),
                names::attn_gate(l),
                names::indexer_attn_k(l),
                names::indexer_proj(l),
            ] {
                from_hidden = from_hidden.with(reads(name)?);
            }
            from_query = from_query
                .with(reads(names::attn_q_b(l))?)
                .with(reads(names::indexer_attn_q_b(l))?);
        }
        from_values = from_values.with(reads(names::attn_output(l))?);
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
        (kda + csa + update)
            .checked_mul(rows)
            .and_then(|v| v.checked_add(launch))
            .and_then(|v| v.checked_mul(4)),
        from_hidden.bytes(rows, hidden),
        from_query.bytes(rows, q_lora),
        from_values.bytes(rows, values),
        dense_route_bytes(rows),
        Some(index_ring_bytes(hp)),
    ];
    terms
        .into_iter()
        .try_fold(0u64, |sum, t| sum.checked_add(t?))
        .ok_or_else(overflow)
}

/// The prompt batch's card bytes over `rows` rows a unit and `sets` units a walk: the mixers'
/// ([`mixer_bytes`]), each unit's rows with its lists' lengths, and the routed block's batch
/// ([`routed_batch`]), which the units run in turn.
pub fn prompt_reserve_bytes(
    hp: &Hparams,
    spec: &ModelSpec,
    model: &ModelTensors,
    (rows, sets): (u64, u64),
) -> Result<u64, PlacementError> {
    let hidden = hp.n_embd as u64;
    let walk = PromptWalk { hidden, sets }.bytes(rows);
    let counts = rows.checked_mul(4).and_then(|v| v.checked_mul(sets));
    let ffn = routed_batch(spec, model, rows, false)?.bytes(rows);
    let mixers = mixer_bytes(hp, model, rows.min(MIX_ROWS as u64))?;
    [walk, counts, ffn]
        .into_iter()
        .try_fold(mixers, |sum, t| sum.checked_add(t?))
        .ok_or_else(overflow)
}

/// Price walks of `group` units before the plan borrows the inputs: each unit takes its own rows and the
/// rest is shared. More than one also takes the buffers of the pass that reads a layer's experts whole
/// ([`bulk_pass_bytes`]) and, on the host, the pinned staging they cross in ([`bulk_host_bytes`]), with
/// what a shorter walk shares them with the host through on both ([`bulk_share_bytes`]). Every
/// group counts the routed ids the card's experts are chosen again by behind a prompt ([`tail_bytes`]),
/// which a load with no residency machine does not make. Refused by name outside 1 to [`WALK_UNITS`]; the
/// reserves are left as they were then.
pub fn configure_group(inputs: &mut PlanInputs, group: usize) -> Result<(), PlacementError> {
    runtime::prompt::check_group(group, WALK_UNITS).map_err(|error| PlacementError::Metadata {
        key: runtime::prompt::GROUP_LEVER.into(),
        detail: error.to_string(),
    })?;
    let sets = runtime::prompt::group_sets(group) as u64;
    let shape = (PROMPT_ROWS as u64, sets);
    let units = prompt_reserve_bytes(&inputs.hp, &inputs.spec, &inputs.model, shape)?;
    let (pass, staging, share) = if group > 1 {
        let share = bulk_share_bytes(&inputs.hp, sets as usize);
        (bulk_pass_bytes(inputs)?, bulk_host_bytes(inputs)?, share)
    } else {
        (0, 0, (0, 0))
    };
    let tail = tail_bytes(inputs.hp.n_layer, inputs.hp.experts.n_used) as u64;
    let sum = |of: [u64; 3]| {
        (of.into_iter().try_fold(0u64, |sum, b| sum.checked_add(b))).ok_or_else(overflow)
    };
    let (card, host) = (sum([units, pass, share.0])?, sum([staging, share.1, tail])?);
    (inputs.prompt_reserve, inputs.prompt_host) = (card, host);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::fixture::header::{file, released};
    use super::*;

    /// The pool scores choose the rows a step attends, so a file whose indexer a quantizer narrowed is
    /// refused by the tensor's name, whichever tensor it is.
    #[test]
    fn a_quantized_indexer_is_refused_by_name() {
        let hp = released();
        let mut model = PlanInputs::read(&file("indexer", &hp))
            .expect("covered")
            .model;
        check_indexer(&hp, &model).expect("the released indexer is F32");
        for stem in INDEXER {
            let name = blk(7, stem.name);
            let of = |m: &mut ModelTensors, ty: GgmlType| {
                let t = m.tensors.iter_mut().find(|t| t.name == name);
                std::mem::replace(&mut t.expect("a latent layer's stem").ty, ty)
            };
            let held = of(&mut model, GgmlType::Q8_0);
            let refused = check_indexer(&hp, &model).expect_err(&name).to_string();
            assert!(
                refused.contains(&name) && refused.contains("F32"),
                "{refused}"
            );
            of(&mut model, held);
        }
        check_indexer(&hp, &model).expect("every tensor is back");
    }

    /// A list holds every live row until the complete pools pass the kept ones, then the kept pools' rows
    /// and the unfinished pool's: never more than the width its buffers have.
    #[test]
    fn a_list_is_whole_until_its_pools_pass_the_selection() {
        let hp = released();
        let (top_k, kpool) = (hp.indexer.top_k, hp.indexer.kpool);
        assert_eq!(hp.listed_at(1), 1);
        assert_eq!(hp.listed_at(top_k + kpool - 1), top_k + kpool - 1);
        assert_eq!(hp.listed_at(top_k + kpool), top_k);
        assert_eq!(hp.listed_at((1 << 18) - 1), top_k + kpool - 1);
        let most = (1..4 * top_k).map(|keys| hp.listed_at(keys)).max();
        assert_eq!(most, Some(hp.listed()));
    }

    /// The widest walk is a constant the plan checks: one unit more is refused, and a walk of it reserves
    /// its units' rows on the card and its staging on the host.
    #[test]
    fn a_walk_wider_than_the_plan_prices_is_refused() {
        let mut inputs = PlanInputs::read(&file("walk", &released())).expect("covered");
        let one = inputs.prompt_reserve;
        assert!(configure_group(&mut inputs, WALK_UNITS + 1).is_err());
        assert_eq!((inputs.prompt_reserve, inputs.prompt_host), (one, 0));
        // The last 2,048 rows' 8 ids in each of 72 layers, whatever the walk; the staging only in a wide one.
        let tail = 72 * 2_048 * 8 * 4;
        configure_group(&mut inputs, 1).expect("a unit");
        assert_eq!((inputs.prompt_reserve, inputs.prompt_host), (one, tail));
        configure_group(&mut inputs, WALK_UNITS).expect("the widest");
        let staging = bulk_host_bytes(&inputs).expect("the stacks");
        assert!(inputs.prompt_reserve > one && staging > 0);
        // The picks of 32 units and three maps of 512 places on the card; on the host two unions of 4,096
        // rows of two activations and 16 words, and the slabs of one.
        let (card, host) = bulk_share_bytes(&inputs.hp, WALK_UNITS);
        assert_eq!(card, 32 * 512 * 2 * 8 * 4 + 3 * 512 * 4);
        let rows = 2 * 4_096 * 4 * (2 * inputs.hp.n_embd as u64 + 16);
        assert!(host > rows, "{host} of {rows}");
        assert_eq!(inputs.prompt_host, staging + host + tail);
        assert_eq!(WALK_UNITS * PROMPT_ROWS, 16_384);
    }
}
