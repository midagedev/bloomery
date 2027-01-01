use super::*;
use crate::placement::workstation::{HostNeed, Hosting};

const LAYERS: usize = 2;
const EXPERTS: u64 = 8;

/// The synthetic program's answer: the token embedding may stay on the host.
fn yielding(t: &ModelTensor) -> SlabPlace {
    match t.role {
        Role::TokenEmbedding => SlabPlace::Yields,
        _ => SlabPlace::Resident,
    }
}

/// A token embedding of 40,960 file bytes, a norm a layer and a stack of eight experts a layer.
fn model(rule: fn(&ModelTensor) -> SlabPlace) -> ModelTensors {
    let tensor = |name: String, layer, role, ty: GgmlType, dims: Vec<u64>, gathered_rows| {
        let values: u64 = dims.iter().product();
        ModelTensor {
            name,
            shard: 0,
            layer,
            role,
            ty,
            file_bytes: values / ty.blck_size().expect("a block") * ty.type_size().expect("a size"),
            dims,
            gathered_rows,
        }
    };
    let mut tensors = vec![tensor(
        "token_embd.weight".to_owned(),
        None,
        Role::TokenEmbedding,
        GgmlType::F32,
        vec![256, 40],
        Some(1),
    )];
    for l in 0..LAYERS {
        tensors.push(tensor(
            format!("{l}.norm"),
            Some(l),
            Role::Attention,
            GgmlType::F32,
            vec![256],
            None,
        ));
        tensors.push(tensor(
            format!("{l}.ffn_gate_exps.weight"),
            Some(l),
            Role::RoutedExperts,
            GgmlType::Q4_K,
            vec![256, 64, EXPERTS],
            None,
        ));
    }
    ModelTensors {
        tensors,
        layers: LAYERS,
        experts: EXPERTS,
        experts_used: 2,
        bf16_words: |_| false,
        dense_slab: Some(rule),
    }
}

/// One card of `usable` bytes that runs every layer, the head and the embedding.
fn machine(usable: u64, unified: bool) -> Machine {
    Machine {
        cards: vec![Card {
            usable_bytes: usable,
            granule_bytes: NonZeroU64::new(4096).expect("nonzero"),
            ..card("card", 0..LAYERS, true, true)
        }],
        tiers: Vec::new(),
        nodes: vec![Node {
            host: host(),
            unified: unified.then_some(UnifiedPool { bytes: 1 << 30 }),
        }],
    }
}

/// The segment the plan gives the token embedding.
fn seat<'p>(plan: &'p Plan<'_>) -> &'p Segment {
    let [s] = plan.rows[0].segments.as_slice() else {
        panic!("the embedding in one segment");
    };
    s
}

/// The embedding leaves its card only where that puts more routed experts there: the card then
/// reads it in place, in the card's format, and the plan counts its bytes on the host as pinned.
#[test]
fn the_embedding_leaves_its_card_for_experts_alone() {
    let yields = model(yielding);
    let plan = |model, usable| {
        let machine: &'static Machine = Box::leak(Box::new(machine(usable, false)));
        plan_with(model, machine, 4096, &NoKv, None)
    };
    // Every expert fits beside the table: it stays.
    let whole = plan(&yields, 1 << 30).expect("the plan");
    assert_eq!(whole.experts_on_cards(), LAYERS as u64 * EXPERTS);
    assert_eq!(seat(&whole).device, Device::Card(0));
    assert_eq!(whole.card_table_bytes(), 0);

    // Room for 55,296 bytes of experts beside the table, 96,256 without it. A layer's stack of n
    // experts takes n · 9,216 bytes in whole granules of 4,096: 3 and 2 are 28,672 + 20,480, 5 and
    // 4 are 49,152 + 36,864, and one expert more passes either room.
    let floor = {
        let c = &whole.cards[0];
        (1u64 << 30) - u64::try_from(c.headroom_bytes).expect("room") - c.expert_bytes
    };
    let short = floor + 6 * 9216;
    let on_card_model = model(|_| SlabPlace::Resident);
    let kept = plan(&on_card_model, short).expect("the plan");
    let left = plan(&yields, short).expect("the plan");
    assert_eq!(seat(&kept).device, Device::Card(0));
    assert_eq!(
        (seat(&left).device, seat(&left).format),
        (Device::Host, seat(&kept).format),
        "the host holds the card's own form"
    );
    assert!(seat(&left).read_in_place());
    assert_eq!(
        (kept.experts_on_cards(), left.experts_on_cards()),
        (5, 9),
        "the table's bytes go to experts"
    );
    let table = yields.tensors[0].file_bytes;
    assert_eq!(left.card_table_bytes(), table);
    assert_eq!(left.host.table_bytes, table);
    assert_eq!(
        kept.cards[0].dense_bytes - left.cards[0].dense_bytes,
        table,
        "the card's dense bytes fall by the table"
    );
    assert_eq!(left.violations(), Vec::new());

    // The card's load uploads the table; another card's does not.
    assert_eq!(left.rows[0].uploads(0).count(), 1);
    assert_eq!(left.rows[0].uploads(1).count(), 0);
    assert!(
        DenseSlab::of_card(&yields, &left.rows, 0)
            .expect("the slab")
            .expect("the norms")
            .place("token_embd.weight")
            .is_none(),
        "the card's slab leaves the table out"
    );

    // Its bytes are pinned whether or not the host's experts are locked.
    let need = HostNeed::of(&left, 0);
    for lock in [false, true] {
        let classes = need
            .classes(
                &left,
                Hosting {
                    lock,
                    arena_pinned: false,
                },
            )
            .expect("the classes");
        assert_eq!(classes.bytes(), need.bytes());
        assert!(classes.pinned >= table, "pinned {}", classes.pinned);
    }

    // A program that reads the table on a card alone may not find it on the host.
    let refused = Plan {
        model: &on_card_model,
        ..left
    };
    assert!(
        refused.violations().iter().any(
            |v| matches!(v, Violation::Segments { tensor, .. } if tensor == "token_embd.weight")
        )
    );
}

/// A card that holds the dense tensors only without the table is planned without it.
#[test]
fn a_card_the_embedding_does_not_fit_is_planned_without_it() {
    let (yields, kept) = (model(yielding), model(|_| SlabPlace::Resident));
    let wide = machine(1 << 30, false);
    let whole = plan_with(&yields, &wide, 4096, &NoKv, None).expect("the plan");
    let c = &whole.cards[0];
    let floor = (1u64 << 30) - u64::try_from(c.headroom_bytes).expect("room") - c.expert_bytes;
    let tight = machine(floor - 8192, false);
    let over = plan_with(&kept, &tight, 4096, &NoKv, None).expect("the plan");
    assert!(
        matches!(over.violations().as_slice(), [Violation::CardOver { .. }]),
        "the table passes the card"
    );
    let plan = plan_with(&yields, &tight, 4096, &NoKv, None).expect("the plan");
    assert!(seat(&plan).read_in_place());
    assert_eq!(plan.violations(), Vec::new());

    // Bytes the caller keeps beside the plan count as the plan's own do, whatever the rule gives
    // the cards: the card holds the plan, and not the 8,192 bytes more, with the table on it.
    let exact = machine(floor, false);
    let levers = PlanLevers::default();
    for (reserve, device) in [(0, Device::Card(0)), (8192, Device::Host)] {
        let plan = plan_host_routed_reserving(&yields, &exact, 4096, &NoKv, &levers, reserve)
            .expect("the plan");
        assert_eq!(seat(&plan).device, device, "reserve {reserve}");
        assert_eq!(plan.violations_beside(reserve), Vec::new());
    }
}

/// An expert cap both seats reach, and a pool that holds the table either way, leave it on the
/// card.
#[test]
fn the_embedding_stays_where_leaving_gains_no_expert() {
    let yields = model(yielding);
    let wide = machine(1 << 30, false);
    let levers = PlanLevers {
        card_experts_cap: Some(3),
        ..PlanLevers::default()
    };
    let capped = plan(&yields, &wide, 4096, &NoKv, &levers).expect("the plan");
    assert_eq!(capped.experts_on_cards(), 3);
    assert_eq!(seat(&capped).device, Device::Card(0));

    let c = &capped.cards[0];
    let floor = (1u64 << 30) - u64::try_from(c.headroom_bytes).expect("room") - c.expert_bytes;
    for (unified, device) in [(false, Device::Host), (true, Device::Card(0))] {
        let short = machine(floor + 6 * 9216, unified);
        let plan = plan_with(&yields, &short, 4096, &NoKv, None).expect("the plan");
        assert_eq!(seat(&plan).device, device, "unified {unified}");
    }
}
