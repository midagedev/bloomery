use super::*;

const SLAB_LAYERS: usize = 2;

/// The synthetic program's answer, by the name's tail.
fn slab_rule(t: &ModelTensor) -> SlabPlace {
    match t.name.split_once('.').map_or("", |(_, stem)| stem) {
        "router" => SlabPlace::Part { joint: 0, at: 0 },
        "router_tail" => SlabPlace::Part { joint: 0, at: 1 },
        "mixed" => SlabPlace::Part { joint: 1, at: 0 },
        "mixed_tail" => SlabPlace::Part { joint: 1, at: 1 },
        "merged" => SlabPlace::Freed,
        _ => SlabPlace::Resident,
    }
}

/// Two layers of dense tensors below and above a 4 KiB granule, one of several planes, a joint
/// whose second part comes first in the file, a joint of two elements, a tensor freed after the
/// load, and a routed stack.
fn packed_model() -> ModelTensors {
    let mut tensors = Vec::new();
    for l in 0..SLAB_LAYERS {
        for (stem, role, ty, dims) in [
            ("norm", Role::Attention, GgmlType::F32, vec![300]),
            ("router_tail", Role::Router, GgmlType::F32, vec![64, 1]),
            ("big", Role::Attention, GgmlType::Q4_K, vec![256, 40]),
            ("planes", Role::Attention, GgmlType::NVFP4_ROWS, vec![64, 5]),
            ("router", Role::Router, GgmlType::F32, vec![64, 33]),
            ("mixed", Role::Attention, GgmlType::F32, vec![64, 3]),
            ("mixed_tail", Role::Attention, GgmlType::BF16, vec![64, 3]),
            ("merged", Role::Attention, GgmlType::F32, vec![64, 7]),
            (
                "ffn_gate_exps.weight",
                Role::RoutedExperts,
                GgmlType::Q4_K,
                vec![256, 4, 8],
            ),
        ] {
            let values: u64 = dims.iter().product();
            tensors.push(ModelTensor {
                name: format!("{l}.{stem}"),
                shard: 0,
                layer: Some(l),
                role,
                ty,
                dims,
                file_bytes: values / ty.blck_size().expect("a block")
                    * ty.type_size().expect("a size"),
                gathered_rows: None,
            });
        }
    }
    ModelTensors {
        tensors,
        layers: SLAB_LAYERS,
        experts: 8,
        experts_used: 2,
        bf16_words: |t| t.name.ends_with("mixed_tail"),
        dense_slab: Some(slab_rule),
    }
}

/// The bytes card 0 takes from the allocator for `plan`, counted from the slab the loader cuts and
/// the buffers it allocates beside it, without the plan's own sum.
fn allocated(plan: &Plan<'_>, granule: NonZeroU64) -> u64 {
    let (model, rows) = (plan.model, &plan.rows);
    let slab = DenseSlab::of_card(model, rows, 0).expect("the slab");
    let mut buffers: Vec<u64> = slab.iter().map(DenseSlab::bytes).collect();
    for r in rows {
        let t = &model.tensors[r.tensor];
        if slab.as_ref().is_some_and(|s| s.place(&t.name).is_some()) {
            continue;
        }
        for s in r.segments.iter().filter(|s| s.device == Device::Card(0)) {
            buffers.extend(s.buffer_bytes(t, model.experts).expect("buffers"));
        }
    }
    allocator_bytes(granule, buffers)
}

/// The slab holds each resident tensor's buffers, every one of its own bytes, apart from the
/// others and aligned, a joint's parts end to end in the joint's order; a joint of two elements
/// and a freed tensor stay out of it; and the plan's dense and rounding bytes are the allocator's
/// for the slab and what is beside it.
#[test]
fn a_cards_slab_holds_its_dense_buffers_and_the_plan_counts_them() {
    let model = packed_model();
    let granule = NonZeroU64::new(4096).expect("nonzero");
    let machine = Machine {
        cards: vec![Card {
            usable_bytes: 1 << 30,
            granule_bytes: granule,
            ..card("card", 0..SLAB_LAYERS, true, false)
        }],
        tiers: Vec::new(),
        nodes: vec![Node {
            host: host(),
            unified: None,
        }],
    };
    let plan = plan_with(&model, &machine, 4096, &NoKv, None).expect("the plan");
    let slab = DenseSlab::of_card(&model, &plan.rows, 0)
        .expect("the slab")
        .expect("a packed program");

    let mut held: Vec<(Range<u64>, String)> = Vec::new();
    for r in &plan.rows {
        let t = &model.tensors[r.tensor];
        let stem = t.name.split_once('.').expect("a layer").1;
        let out = matches!(
            stem,
            "mixed" | "mixed_tail" | "merged" | "ffn_gate_exps.weight"
        );
        assert_eq!(slab.place(&t.name).is_none(), out, "{}", t.name);
        let Some(place) = slab.place(&t.name) else {
            continue;
        };
        let [s] = r.segments.as_slice() else {
            panic!("{}: one segment", t.name);
        };
        let lens: Vec<u64> = place.iter().map(|p| p.end - p.start).collect();
        assert_eq!(
            lens,
            s.buffer_bytes(t, model.experts).expect("buffers"),
            "{}",
            t.name
        );
        for p in place {
            assert!(
                stem == "router_tail" || p.start.is_multiple_of(SLAB_ALIGN),
                "{}: {p:?}",
                t.name
            );
            held.push((p.clone(), t.name.clone()));
        }
    }
    held.sort_by_key(|(p, _)| p.start);
    for w in held.windows(2) {
        assert!(w[0].0.end <= w[1].0.start, "{w:?}");
    }
    assert!(held.last().expect("a buffer").0.end <= slab.bytes());
    for l in 0..SLAB_LAYERS {
        let at = |stem: &str| slab.place(&format!("{l}.{stem}")).expect("a part")[0].clone();
        assert_eq!(at("router").end, at("router_tail").start, "layer {l}");
    }

    let c = &plan.cards[0];
    assert_eq!(
        c.dense_bytes + c.expert_bytes + c.rounding_bytes,
        allocated(&plan, granule)
    );
}

/// The expert rule's footprint counts the slab once and the stacks at any counts beside it: the
/// allocator's replay of the slab, then every buffer outside it.
#[test]
fn a_footprint_counts_the_slab_once_beside_the_stacks() {
    let model = packed_model();
    let granule = NonZeroU64::new(4096).expect("nonzero");
    let uploads: Vec<_> = model
        .tensors
        .iter()
        .map(|t| {
            let held = match t.role {
                Role::RoutedExperts => Held::Experts {
                    layer: t.layer.expect("a layer"),
                    rows_per_expert: 4,
                },
                _ => Held::Rows(rows_of(t)),
            };
            (t, model.card_format(t).expect("a card format"), held)
        })
        .collect();
    let dense = uploads
        .iter()
        .filter(|(t, ..)| t.role != Role::RoutedExperts)
        .map(|&(t, format, _)| {
            (
                t,
                format,
                card_buffers(t, format, rows_of(t)).expect("buffers"),
            )
        });
    let slab = DenseSlab::of(model.dense_slab, dense).expect("a slab");
    let footprint = Footprint::new(granule, model.dense_slab, &uploads);
    for n_l in [[0, 0], [1, 0], [8, 3], [8, 8]] {
        let beside = uploads
            .iter()
            .filter(|(t, ..)| slab.place(&t.name).is_none())
            .flat_map(|&(t, format, held)| {
                let rows = match held {
                    Held::Rows(rows) => rows,
                    Held::Experts {
                        layer,
                        rows_per_expert,
                    } => n_l[layer] * rows_per_expert,
                };
                if rows == 0 {
                    Vec::new()
                } else {
                    card_buffers(t, format, rows).expect("buffers")
                }
            });
        assert_eq!(
            footprint.at(&n_l).expect("a footprint"),
            allocator_bytes(granule, [slab.bytes()].into_iter().chain(beside)),
            "{n_l:?}"
        );
    }
}
