//! The NVMe tier split at a count ([`expert_nvme_tier_at`]): a plan of three equal routed layers,
//! which no room pages (its floor `base + 3 W` is its need), split at the count a caller names
//! with the books the room's split writes.

use super::*;

/// [`layered`]`(3)` on a stage card that holds none of its 24 experts, beside this workstation's
/// host: every layer's 8 ids on the host, one stack of [`EXPERT`] bytes an expert.
fn three() -> (ModelTensors, Machine) {
    let machine = Machine {
        cards: vec![bytes_card("stage", HEAD, 0..3)],
        tiers: Vec::new(),
        nodes: vec![Node {
            host: workstation::host(),
            unified: None,
        }],
    };
    (layered(3), machine)
}

/// Each routed layer's ids on the host and on the NVMe tier, ascending.
fn split_homes(plan: &Plan<'_>) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut out = vec![(Vec::new(), Vec::new()); plan.model.layers];
    for row in &plan.rows {
        let t = &plan.model.tensors[row.tensor];
        let Some(l) = t.layer.filter(|_| t.role == Role::RoutedExperts) else {
            continue;
        };
        let ids = |device: Device| -> Vec<u32> {
            row.segments
                .iter()
                .filter(|s| s.device == device)
                .flat_map(|s| s.experts.iter().flat_map(|e| e.ids().to_vec()))
                .collect()
        };
        out[l] = (ids(Device::Host), ids(Device::Nvme));
    }
    out
}

/// No room pages three equal routed layers: the floor is `base + 3 W`, the need `base + 3 W`, so
/// a room the need holds splits nothing and a room under it is under the floor, refused by name.
/// The reason a three-layer cut's gate pages at a count instead.
#[test]
fn no_room_pages_three_equal_routed_layers() {
    let (model, machine) = three();
    let need = {
        let plan = plan_with(&model, &machine, 4096, &NoKv, None).expect("the plan");
        workstation::HostNeed::of(&plan, 0).bytes()
    };
    for room in [u64::MAX, need, need - 1, need - EXPERT, need / 2, 1 << 20] {
        let mut plan = plan_with(&model, &machine, 4096, &NoKv, None).expect("the plan");
        match expert_nvme_tier(&mut plan, room, None) {
            Ok(()) => assert_eq!(plan.host.nvme_expert_bytes, 0, "room {room} pages"),
            Err(PlacementError::HostRoomFloor { floor, .. }) => {
                assert!(
                    floor >= need,
                    "room {room}: a floor {floor} under the need {need}"
                );
            }
            Err(e) => panic!("room {room}: {e}, not the floor's refusal"),
        }
    }
}

/// The split at a count keeps each layer's first `keep` host ids and pages the id tail through
/// an arena of the slots given over the floor's slot set, with the room split's books: the moved
/// bytes leave the host's resident experts for the NVMe tier's, the host leg serves the same
/// experts, the window reserve is two of the heaviest layer's host bytes, and the headroom is the
/// room past the arena less the plan's host terms. Mutant: the window reserve left out.
#[test]
fn a_split_at_a_count_pages_each_layers_id_tail_with_the_room_splits_books() {
    let (model, machine) = three();
    let mut plan = plan_with(&model, &machine, 4096, &NoKv, None).expect("the plan");
    let before = plan.host.clone();
    let nvme_before = plan.nvme_bytes;
    assert!(
        split_homes(&plan)
            .iter()
            .all(|(host, nvme)| host.len() == 8 && nvme.is_empty()),
        "every id on the host before the split"
    );
    let least = ArenaFloor::of(&plan).expect("the arena's floor");
    let room = workstation::PLAN_ROOM;
    expert_nvme_tier_at(&mut plan, room, (3, least.slots)).expect("the split");
    let moved = 3 * 5 * EXPERT;
    let arena = least.slots * least.slot_set;
    assert_eq!(plan.host.nvme_expert_bytes, moved);
    assert_eq!(plan.host.expert_bytes, before.expert_bytes - moved);
    assert_eq!(plan.nvme_bytes, nvme_before + moved);
    assert_eq!(
        plan.host.experts, before.experts,
        "the host leg serves the same experts"
    );
    assert_eq!(plan.host.nvme_arena_bytes, arena);
    assert_eq!(arena_slots(&plan).expect("the slots"), least.slots);
    assert_eq!(
        plan.host.reserve_bytes,
        before.reserve_bytes + 8 * EXPERT,
        "an arena split reserves 1 W of host headroom instead of a 2 W page-cache window"
    );
    assert_eq!(
        plan.host.headroom_bytes,
        workstation::HostNeed::of(&plan, 0).headroom(room - arena)
    );
    for (l, (host, nvme)) in split_homes(&plan).iter().enumerate() {
        assert_eq!(host, &[0, 1, 2], "layer {l} keeps its id prefix");
        assert_eq!(nvme, &[3, 4, 5, 6, 7], "layer {l} pages its id tail");
    }
}

/// Refused by name: a count that leaves a layer nothing to page, slots under the arena's floor, a
/// room under the arena, and a plan the split already ran on.
#[test]
fn a_split_at_a_count_refuses_by_name() {
    let (model, machine) = three();
    let fresh = || plan_with(&model, &machine, 4096, &NoKv, None).expect("the plan");
    let least = ArenaFloor::of(&fresh()).expect("the arena's floor");
    let room = workstation::PLAN_ROOM;
    let text = |r: Result<(), PlacementError>| r.expect_err("a refusal").to_string();
    let all = text(expert_nvme_tier_at(&mut fresh(), room, (8, least.slots)));
    assert!(all.contains("keeps all its 8 host ids"), "{all}");
    match expert_nvme_tier_at(&mut fresh(), room, (3, least.slots - 1)) {
        Err(PlacementError::NvTierArenaUnder { least: l, .. }) => assert_eq!(l, least),
        other => panic!("{other:?}, not the arena's floor"),
    }
    let small = text(expert_nvme_tier_at(
        &mut fresh(),
        least.bytes - 1,
        (3, least.slots),
    ));
    assert!(small.contains("under the arena"), "{small}");
    let mut plan = fresh();
    expert_nvme_tier_at(&mut plan, room, (3, least.slots)).expect("the split");
    let twice = text(expert_nvme_tier_at(&mut plan, room, (3, least.slots)));
    assert!(twice.contains("already"), "{twice}");
}
