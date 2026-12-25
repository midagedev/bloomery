//! A default context's floor on the card's experts
//! ([`card_experts_floor`]) over [`layered`]'s four-layer model, one card
//! of its head and the experts its context leaves room for.

use super::*;
use crate::placement::churn::ChurnPool;
use crate::placement::ctx_ask::{
    Ask, Limit, Probe, Rule, Short, Side, Steps, card_experts_floor, choose, experts_share,
    residency_pool_floor, short_of,
};
use crate::placement::workstation::{HostNeed, HostRead};

/// 18 B of KV a position a layer: 72 B a position over the four layers, so
/// eight positions take one [`EXPERT`].
struct Kv;

impl KvBytes for Kv {
    fn layer_bytes(&self, _layer: usize, ctx_max: u64) -> u64 {
        18 * ctx_max
    }
}

const LIMIT: Limit = Limit {
    positions: 80,
    source: "test",
};

const STEPS: Steps = Steps { floor: 8, step: 8 };

/// A card of the head, the KV of the default's 80 positions and `spare`
/// experts: its plan at `c` positions, a multiple of 8, holds
/// `spare + 10 − c / 8` experts, as many as its room takes.
fn card_of(spare: u64) -> Machine {
    machine_of(HEAD + 80 * 72 + spare * EXPERT)
}

/// One card of `usable` bytes beside the host.
fn machine_of(usable: u64) -> Machine {
    Machine {
        cards: vec![bytes_card("stage", usable, 0..4)],
        tiers: Vec::new(),
        nodes: vec![Node {
            host: host(),
            unified: None,
        }],
    }
}

/// A seat's probe at `c` positions: the plan's experts a layer when it
/// holds, the card's shortfall when it does not, and with `least` a plan
/// that leaves a layer fewer experts short too.
fn probe(
    model: &ModelTensors,
    machine: &Machine,
    c: u64,
    least: Option<u64>,
) -> Result<Probe<Vec<u64>>, PlacementError> {
    let plan = plan_with(model, machine, c, &Kv, None)?;
    if let Some(short) = short_of(&plan.violations()) {
        return Ok(Probe::Short(short));
    }
    match least.map(|least| card_experts_floor(&plan, 0, least)) {
        Some(Err(e)) => e.card_short().map(Probe::Short).ok_or(e),
        _ => Ok(Probe::Holds(plan.n_l)),
    }
}

/// A plan that leaves layers under the floor is short on the card by the
/// bytes of the experts it lacks, over every layer: five experts over four
/// layers leave three of them one, which two a layer asks one more each.
/// FAIL-first: a comparison of `<=` where the floor counts a layer short
/// (`held < want`) counts layer 0 too and turns the layer count red.
#[test]
fn a_plan_under_the_floor_is_short_by_the_experts_it_lacks() {
    let model = layered(4);
    let machine = card_of(5);
    let plan = plan_with(&model, &machine, 80, &Kv, None).expect("a plan");
    assert_eq!(
        plan.n_l,
        [2, 1, 1, 1],
        "five experts: the round robin's second round reaches layer 0 only"
    );
    let e = card_experts_floor(&plan, 0, 2).expect_err("three layers hold one expert");
    assert!(
        matches!(
            e,
            PlacementError::CardExpertsFloor { layers: 3, least: 2, need, room, .. }
                if (need, room) == (8 * EXPERT, 5 * EXPERT)
        ),
        "{e}"
    );
    assert_eq!(
        e.card_short(),
        Some(Short {
            on: Side::Card,
            need: 8 * EXPERT,
            room: 5 * EXPERT
        }),
        "the refusal reads as a short card by the experts the plan lacks"
    );
    card_experts_floor(&plan, 0, 1).expect("every layer holds one");
    card_experts_floor(&plan, 0, 0).expect("a floor of none asks nothing");
    assert!(
        matches!(
            card_experts_floor(&plan, 1, 2),
            Err(PlacementError::Experts(_))
        ),
        "a plan of one card names no card 1"
    );
}

/// A layer holds at most its stack, so a floor past it asks the whole stack.
/// FAIL-first: a `want` that is `least` without the stack's cap asks nine of
/// a layer of eight and turns this red.
#[test]
fn the_floor_asks_no_more_than_a_layers_stack_holds() {
    let model = layered(4);
    let machine = card_of(32);
    let plan = plan_with(&model, &machine, 80, &Kv, None).expect("a plan");
    assert_eq!(plan.n_l, [8, 8, 8, 8], "a card with room for every expert");
    card_experts_floor(&plan, 0, 9).expect("a layer holds its eight, all it has");
}

/// The share is read of the layer the card gives the fewest, rounds down,
/// never falls under what the word runs on, and is none where that layer
/// holds less than the word needs. FAIL-first: the most a layer holds read in
/// the fewest's place gives 5 in the first case; a share with no lower bound
/// gives 1 in the second.
#[test]
fn a_share_of_the_floor_plans_experts_is_what_a_default_keeps() {
    let model = layered(4);
    let share = |spare, share, fewest| {
        let machine = card_of(spare);
        let plan = plan_with(&model, &machine, 80, &Kv, None).expect("a plan");
        experts_share(&plan, 0, share, fewest)
    };
    assert_eq!(share(21, (7, 8), 2), Some(4), "layers of 6, 5, 5, 5");
    assert_eq!(share(12, (1, 2), 2), Some(2), "layers of 3");
    assert_eq!(share(5, (7, 8), 2), None, "a layer of one");
    assert_eq!(share(0, (7, 8), 0), Some(0), "nothing held, nothing needed");
}

/// A stage with no routed stack has no experts to ask for.
/// FAIL-first: a loop that takes a layer with no routed stack for one of
/// zero-byte experts counts it short and turns this red.
#[test]
fn a_stage_with_no_routed_stack_has_no_floor() {
    let mut model = layered(4);
    model.tensors.retain(|t| t.role != Role::RoutedExperts);
    let machine = card_of(0);
    let plan = plan_with(&model, &machine, 80, &Kv, None).expect("a dense plan");
    assert_eq!(
        plan.n_l,
        [0, 0, 0, 0],
        "a dense plan holds no routed expert"
    );
    card_experts_floor(&plan, 0, 2).expect("no layer holds a routed expert to ask for");
}

/// A card the default's target fills with context and nothing else: the plain
/// fit takes the target and every layer holds no expert, where the fit that
/// reads the floor takes the largest context whose plan leaves two a layer —
/// 16 positions, eight experts — and names the plan one step above short by
/// the one expert it lacks there.
/// FAIL-first: a probe without the floor (`least` None) takes the target, 80
/// positions and no expert, and turns the floored assertions red; a floor that
/// skips the layers holding none, as the residency rule's `fewest` does, sees
/// no layer at the target and does the same.
#[test]
fn a_default_leaves_the_floor_where_the_plain_fit_spends_the_card_on_context() {
    let model = layered(4);
    let machine = card_of(0);
    let fit = |least: Option<u64>| {
        choose(Ask::Default, 1, LIMIT, STEPS, |c| {
            probe(&model, &machine, c, least)
        })
        .expect("a default")
    };
    let plain = fit(None);
    assert_eq!(
        (plain.slot_ctx, plain.rule),
        (80, Rule::Target),
        "the card holds the target with no expert beside it"
    );
    assert_eq!(plain.plan, [0, 0, 0, 0], "the whole card is context");
    let floored = fit(Some(2));
    assert_eq!(
        floored.slot_ctx, 16,
        "eight experts, two a layer, are what 16 positions leave"
    );
    assert_eq!(
        floored.rule,
        Rule::Fitted {
            from: 80,
            short: Short {
                on: Side::Card,
                need: 8 * EXPERT,
                room: 7 * EXPERT
            }
        },
        "the step above, 24 positions, leaves seven experts of the eight"
    );
    assert_eq!(floored.plan, [2, 2, 2, 2], "the floor's experts a layer");
}

/// A target that already leaves the floor, or more, stays the target: the
/// floor moves a default only where the plain fit spends the experts' room.
/// Twelve experts are three a layer, so a floor of three holds with nothing
/// to spare.
/// FAIL-first: a comparison of `<=` in the floor (`held < want`) counts a
/// layer that holds exactly the floor short, fits below the target for a
/// floor of three and turns this red.
#[test]
fn a_target_that_leaves_the_experts_stays_the_target() {
    let model = layered(4);
    let machine = card_of(12);
    for least in [None, Some(2), Some(3)] {
        let chosen = choose(Ask::Default, 1, LIMIT, STEPS, |c| {
            probe(&model, &machine, c, least)
        })
        .expect("a default");
        assert_eq!(
            (chosen.slot_ctx, chosen.rule),
            (80, Rule::Target),
            "{least:?}"
        );
        assert_eq!(
            chosen.plan,
            [3, 3, 3, 3],
            "{least:?}: twelve experts, three a layer"
        );
    }
}

/// A dense plan's fitted context is the same with the floor and without: its
/// stage holds no routed stack, so the floor asks nothing of it. The card
/// holds 40 of the 80 positions; both fits name the same plan one step above
/// short.
/// FAIL-first: a floor that reads a layer with no routed stack as one of
/// experts lacking (`stacks.peek()` dropped) sees every layer short, takes the
/// floor of 8 positions and turns this red.
#[test]
fn a_dense_plans_fitted_context_is_unchanged_by_the_floor() {
    let mut model = layered(4);
    model.tensors.retain(|t| t.role != Role::RoutedExperts);
    let machine = machine_of(HEAD + 40 * 72);
    let fit = |least: Option<u64>| {
        choose(Ask::Default, 1, LIMIT, STEPS, |c| {
            probe(&model, &machine, c, least)
        })
        .expect("a default")
    };
    let (plain, floored) = (fit(None), fit(Some(2)));
    assert_eq!(plain.slot_ctx, 40, "the card holds 40 positions of the 80");
    assert!(
        matches!(plain.rule, Rule::Fitted { from: 80, .. }),
        "{:?}",
        plain.rule
    );
    assert_eq!(
        (floored.slot_ctx, floored.rule),
        (plain.slot_ctx, plain.rule),
        "a stage with no routed stack asks nothing of the context"
    );
}

/// The pool a plan of twelve card experts (three a layer) leaves its churn
/// at the highest count of pinned experts the card slots hold, one: the
/// ceiling is the fewest three less the spare and the one that moves
/// ([`bloomery_levers::residency38_pool_ceiling`]).
fn pool_of(plan: &Plan<'_>) -> u64 {
    let ceiling = bloomery_levers::residency38_pool_ceiling(3).expect("three experts hold one");
    assert_eq!(ceiling, 1);
    let pool = ChurnPool::of(plan, 0, ceiling).expect("a pool").bytes;
    assert!(pool > 0, "two experts a layer past the pinned one");
    assert!(
        ChurnPool::of(plan, 0, 0).expect("a pool").bytes > pool,
        "the pool shrinks as the count grows"
    );
    pool
}

/// The pool's floor is the pool at the highest count the card slots hold, the
/// smallest it can take, against the host's headroom less what the load holds
/// beside the plan: the residency word climbs from its own count to that one
/// and runs where the pool fits, so a pool that fits there is a word that
/// runs, to the byte. FAIL-first: a floor that reads the pool at no pinned
/// experts (`pinned` 0) refuses a headroom the word runs on, and one that
/// reads it with `<` accepts a headroom one byte short.
#[test]
fn the_pool_floor_is_the_least_pool_against_the_headroom_to_the_byte() {
    let model = layered(4);
    let machine = card_of(12);
    let mut plan = plan_with(&model, &machine, 80, &Kv, None).expect("a plan");
    assert_eq!(plan.n_l, [3, 3, 3, 3]);
    assert!(plan.host.experts > 0, "the host leg serves the rest");
    let pool = pool_of(&plan);
    plan.host.headroom_bytes = i128::from(pool);
    residency_pool_floor(&plan, 0, 0).expect("a headroom of exactly the pool");
    plan.host.headroom_bytes = i128::from(pool) - 1;
    let e = residency_pool_floor(&plan, 0, 0).expect_err("one byte short");
    assert!(
        matches!(&e, PlacementError::PoolFloor { ceiling: 1, need, room, .. }
            if (*need, *room) == (pool, pool - 1)),
        "{e}"
    );
    assert_eq!(
        e.card_short(),
        Some(Short {
            on: Side::Host,
            need: pool,
            room: pool - 1
        }),
        "read as a short host by the pool's bytes"
    );
    // What the load holds beside the plan comes off the headroom first.
    plan.host.headroom_bytes = i128::from(pool) + 100;
    residency_pool_floor(&plan, 0, 100).expect("the draft's 100 B fit beside the pool");
    assert!(residency_pool_floor(&plan, 0, 101).is_err());
    // A negative headroom is a room of none.
    plan.host.headroom_bytes = -5;
    assert!(matches!(
        residency_pool_floor(&plan, 0, 0),
        Err(PlacementError::PoolFloor { room: 0, .. })
    ));
}

/// The room the plan was made at binds beside the headroom: what it leaves
/// past the plan's host need ([`HostNeed::room_left`]) is the other budget
/// `room_for` holds the pool to. FAIL-first: a floor that reads the headroom
/// alone accepts a room one byte short of the pool.
#[test]
fn the_pool_floor_reads_what_the_plans_room_leaves() {
    let model = layered(4);
    let machine = card_of(12);
    let mut plan = plan_with(&model, &machine, 80, &Kv, None).expect("a plan");
    let pool = pool_of(&plan);
    plan.host.headroom_bytes = i128::MAX / 4;
    let need = HostNeed::of(&plan, 0).bytes();
    let at = |plan: &mut Plan<'_>, room: u64| {
        plan.host.room = Some((room, (room, HostRead::Given)));
        residency_pool_floor(plan, 0, 0)
    };
    at(&mut plan, need + pool).expect("a room that leaves exactly the pool");
    let e = at(&mut plan, need + pool - 1).expect_err("one byte short");
    assert!(
        matches!(&e, PlacementError::PoolFloor { need: n, room, .. }
            if (*n, *room) == (pool, pool - 1)),
        "{e}"
    );
}

/// A plan with no routed expert on the host, or none on the card to climb
/// from, asks nothing of the host's room: the word is `off` for those reasons,
/// which this floor does not name. FAIL-first: a floor that skips the
/// host-experts check refuses a card that holds every expert with no pool to
/// serve.
#[test]
fn the_pool_floor_asks_nothing_where_the_word_is_off_for_another_reason() {
    let model = layered(4);
    let (whole_card, few_card) = (card_of(32), card_of(5));
    let mut whole = plan_with(&model, &whole_card, 80, &Kv, None).expect("a plan");
    assert_eq!(whole.host.experts, 0);
    whole.host.headroom_bytes = -1;
    residency_pool_floor(&whole, 0, 0).expect("the card holds every expert: no pool to serve");
    let mut few = plan_with(&model, &few_card, 80, &Kv, None).expect("a plan");
    few.host.headroom_bytes = -1;
    residency_pool_floor(&few, 0, 0).expect("one expert a layer holds no slot to climb");
    let mut dense = layered(4);
    dense.tensors.retain(|t| t.role != Role::RoutedExperts);
    let dense_card = card_of(0);
    let mut plan = plan_with(&dense, &dense_card, 80, &Kv, None).expect("a dense plan");
    plan.host.headroom_bytes = -1;
    residency_pool_floor(&plan, 0, 0).expect("a dense plan has no pool");
    assert!(matches!(
        residency_pool_floor(&plan, 1, 0),
        Err(PlacementError::Experts(_)) | Ok(())
    ));
}

/// The least pool of `plan`'s card: the pool at the highest count of pinned
/// experts its fewest card experts a layer leave the slots. It grows as the
/// context shrinks, the card then holding more experts.
fn least_pool(plan: &Plan<'_>) -> u64 {
    let fewest = plan
        .n_l
        .iter()
        .copied()
        .filter(|&n| n > 0)
        .min()
        .expect("card experts");
    let ceiling = bloomery_levers::residency38_pool_ceiling(fewest).expect("a climb");
    ChurnPool::of(plan, 0, ceiling).expect("a pool").bytes
}

/// A default's fit leaves the pool its bytes: where the K/V a longer context
/// holds on the host takes the headroom, the plain fit takes the target and
/// the word resolves `off`, and the fit that reads the pool takes the largest
/// context whose headroom still holds it, the plan one step above short on
/// the host by the pool. The headroom here is the pool's bytes at that context
/// plus `slack − 100 c`, a K/V of 100 B a position on the host.
/// FAIL-first: a probe without the pool floor takes the target, 80 positions,
/// and turns the floored assertions red.
#[test]
fn a_default_leaves_the_pool_where_the_plain_fit_fills_the_host_with_context() {
    let model = layered(4);
    let machine = card_of(12);
    let probe = |c: u64, slack: i128, floor: bool| {
        let mut plan = plan_with(&model, &machine, c, &Kv, None)?;
        plan.host.headroom_bytes = i128::from(least_pool(&plan)) + slack - 100 * i128::from(c);
        match floor.then(|| residency_pool_floor(&plan, 0, 0)) {
            Some(Err(e)) => e.card_short().map(Probe::Short).ok_or(e),
            _ => Ok(Probe::Holds(plan.n_l)),
        }
    };
    let fit = |slack, floor| {
        choose(Ask::Default, 1, LIMIT, STEPS, |c| probe(c, slack, floor)).expect("a default")
    };
    // 100 B a position against 8,000 B of slack: the pool fits up to the target.
    let (plain, floored) = (fit(8000, false), fit(8000, true));
    assert_eq!((plain.slot_ctx, plain.rule), (80, Rule::Target));
    assert_eq!((floored.slot_ctx, floored.rule), (80, Rule::Target));
    // 301 B poorer: the pool fits up to 76 positions, which the steps of eight
    // round to 72; the plain fit still takes 80 and the word is off there.
    let poorer = 8000 - 301;
    assert_eq!(
        fit(poorer, false).slot_ctx,
        80,
        "the plain fit spends the host"
    );
    let chosen = fit(poorer, true);
    assert_eq!(
        chosen.slot_ctx, 72,
        "the largest context whose headroom holds the pool"
    );
    let at80 = plan_with(&model, &machine, 80, &Kv, None).expect("a plan");
    let pool80 = least_pool(&at80);
    assert_eq!(
        chosen.rule,
        Rule::Fitted {
            from: 80,
            short: Short {
                on: Side::Host,
                need: pool80,
                room: pool80 - 301
            }
        },
        "the plan one step above is short on the host by the pool"
    );
}
