//! ISTA-DASLab's four `Inkling-2-Mini-GSQ-RCO-*` files read and plan as published: llama.cpp master's
//! `inkling2_loop` dialect with its `loop.varying` flag, a fused gate·up stack in IQ1_S to IQ3_S, a
//! down stack in IQ4_NL and Q2_0, attention projections in IQ4_XS to Q8_0 beside BF16 ones, a BF16
//! embedding and a Q5_K or IQ4_XS head.
//!
//! The header is one file's key block (`inkling2_mini_gsq_hdr.kv.json`: the tokenizer's tables by
//! their lengths, no chat template) and the tensor table of the four, written here by stem. A stem's
//! types are dealt over its layers in the order listed: the counts are the files', the layer each type
//! sits on is not kept.

#[path = "common/header_tables.rs"]
mod header_tables;

use gguf::Split;
use model::arch::coverage;
use model::arch::inkling2::hparams::{Dialect, Hparams};
use model::arch::inkling2::place::Inputs;
use model::placement::workstation::{self, CardSpec};
use model::placement::{PlanLevers, kernels};

const LAYERS: usize = 24;
/// The loop's core.
const CORE: std::ops::Range<usize> = 6..18;

/// The layers that hold a stem.
#[derive(Clone, Copy, PartialEq)]
enum On {
    Every,
    Core,
    /// The four layers with no window: the last of each block of six.
    Windowless,
    Windowed,
    /// Every layer but the first.
    AfterFirst,
}

impl On {
    fn holds(self, l: usize) -> bool {
        let windowless = l % 6 == 5;
        match self {
            On::Every => true,
            On::Core => CORE.contains(&l),
            On::Windowless => windowless,
            On::Windowed => !windowless,
            On::AfterFirst => l > 0,
        }
    }
}

/// The stems every file holds in one type.
const COMMON: &[(On, &str, &str, &str)] = &[
    (On::Every, "attn_k_conv.weight", "F32", "4x1024"),
    (On::Windowed, "attn_norm.weight", "F32", "2304"),
    (On::Every, "attn_post_conv.weight", "F32", "4x2304"),
    (On::Every, "attn_q_clip.weight", "F32", "128x24"),
    (On::Every, "attn_rel.weight", "BF16", "2304x384"),
    (On::Every, "attn_rel_bias.weight", "F32", "16x1024"),
    (On::Every, "attn_rel_clip.weight", "F32", "16x24"),
    (On::Every, "attn_sink_proj.weight", "BF16", "2304x24"),
    (On::Every, "attn_v_conv.weight", "F32", "4x1024"),
    (On::Every, "exp_probs_b.bias", "F32", "128"),
    (On::Every, "ffn_gate_inp.weight", "F32", "2304x128"),
    (On::Every, "ffn_norm.weight", "F32", "2304"),
    (On::Every, "ffn_post_conv.weight", "F32", "4x2304"),
    (On::Every, "ffn_res_query.weight", "F32", "2304"),
    (On::Windowless, "attn_k_conv_proj.weight", "BF16", "2304x32"),
    (On::Windowless, "attn_v_conv_proj.weight", "BF16", "2304x32"),
    (On::Windowless, "attn_q_inp_norm.weight", "F32", "2304"),
    (On::Windowless, "attn_k_inp_norm.weight", "F32", "2304"),
    (On::Windowless, "attn_v_inp_norm.weight", "F32", "2304"),
    (On::Core, "loop_msg_query.weight", "F32", "2304x4"),
];

/// The stems whose types differ between the files, by a layer's shape, in [`FILES`]' column order.
const MIXED: [(&str, &str); 7] = [
    ("attn_q.weight", "2304x3072"),
    ("attn_k.weight", "2304x1024"),
    ("attn_v.weight", "2304x1024"),
    ("attn_output.weight", "3072x2304"),
    ("attn_gate.weight", "2304x3072"),
    ("ffn_gate_up_exps.weight", "2304x2304x128"),
    ("ffn_down_exps.weight", "1152x2304x128"),
];

/// A stem's types and the layers that hold each.
type Types = &'static [(&'static str, usize)];

/// Each file: its head's type and [`MIXED`]'s columns.
const FILES: [(&str, &str, [Types; 7]); 4] = [
    (
        "IQ2_S",
        "IQ4_XS",
        [
            &[("IQ4_XS", 20), ("Q4_K", 3), ("Q5_K", 1)],
            &[("IQ4_XS", 11), ("Q4_K", 5), ("Q5_K", 6), ("Q6_K", 2)],
            &[
                ("IQ4_XS", 1),
                ("Q4_K", 4),
                ("Q5_K", 10),
                ("Q6_K", 6),
                ("Q8_0", 3),
            ],
            &[("IQ4_XS", 8), ("Q4_K", 10), ("Q5_K", 3), ("Q6_K", 3)],
            &[("IQ4_XS", 18), ("Q4_K", 5), ("Q5_K", 1)],
            &[
                ("IQ1_M", 3),
                ("IQ1_S", 7),
                ("IQ2_S", 3),
                ("IQ2_XS", 6),
                ("IQ2_XXS", 5),
            ],
            &[("IQ4_NL", 9), ("Q2_0", 15)],
        ],
    ),
    (
        "IQ3_XXS",
        "Q5_K",
        [
            &[("IQ4_XS", 15), ("Q4_K", 2), ("Q5_K", 5), ("Q6_K", 2)],
            &[
                ("IQ4_XS", 9),
                ("Q4_K", 3),
                ("Q5_K", 5),
                ("Q6_K", 6),
                ("Q8_0", 1),
            ],
            &[("Q5_K", 10), ("Q6_K", 10), ("Q8_0", 4)],
            &[("IQ4_XS", 4), ("Q4_K", 4), ("Q5_K", 6), ("Q6_K", 10)],
            &[("IQ4_XS", 9), ("Q4_K", 12), ("Q5_K", 2), ("Q6_K", 1)],
            &[
                ("IQ1_S", 3),
                ("IQ2_S", 6),
                ("IQ2_XS", 6),
                ("IQ2_XXS", 6),
                ("IQ3_S", 1),
                ("IQ3_XXS", 2),
            ],
            &[("IQ4_NL", 18), ("Q2_0", 6)],
        ],
    ),
    (
        "IQ3_S",
        "Q5_K",
        [
            &[("IQ4_XS", 5), ("Q4_K", 6), ("Q5_K", 3), ("Q6_K", 10)],
            &[
                ("IQ4_XS", 3),
                ("Q4_K", 4),
                ("Q5_K", 7),
                ("Q6_K", 9),
                ("Q8_0", 1),
            ],
            &[("Q4_K", 1), ("Q5_K", 5), ("Q6_K", 11), ("Q8_0", 7)],
            &[("Q4_K", 2), ("Q5_K", 7), ("Q6_K", 12), ("Q8_0", 3)],
            &[("IQ4_XS", 2), ("Q4_K", 9), ("Q5_K", 6), ("Q6_K", 7)],
            &[
                ("IQ1_S", 3),
                ("IQ2_S", 3),
                ("IQ2_XS", 2),
                ("IQ2_XXS", 6),
                ("IQ3_S", 4),
                ("IQ3_XXS", 6),
            ],
            &[("IQ4_NL", 21), ("Q2_0", 3)],
        ],
    ),
    (
        "Q2_K_XL",
        "Q5_K",
        [
            &[("IQ4_XS", 14), ("Q4_K", 7), ("Q5_K", 2), ("Q6_K", 1)],
            &[
                ("IQ4_XS", 8),
                ("Q4_K", 9),
                ("Q5_K", 5),
                ("Q6_K", 1),
                ("Q8_0", 1),
            ],
            &[
                ("IQ4_XS", 3),
                ("Q4_K", 3),
                ("Q5_K", 7),
                ("Q6_K", 6),
                ("Q8_0", 5),
            ],
            &[("IQ4_XS", 7), ("Q4_K", 6), ("Q5_K", 6), ("Q6_K", 5)],
            &[("IQ4_XS", 13), ("Q4_K", 9), ("Q5_K", 1), ("Q8_0", 1)],
            &[
                ("IQ1_M", 2),
                ("IQ1_S", 5),
                ("IQ2_S", 8),
                ("IQ2_XS", 3),
                ("IQ2_XXS", 5),
                ("IQ3_XXS", 1),
            ],
            &[("IQ4_NL", 13), ("Q2_0", 11)],
        ],
    ),
];

/// The key block with the tokenizer's two tables at their lengths.
fn keys() -> String {
    let mut table: serde_json::Value =
        serde_json::from_str(include_str!("inkling2_mini_gsq_hdr.kv.json")).expect("the keys");
    let keys = table.as_object_mut().expect("an object");
    for (key, item) in [
        ("tokenizer.ggml.tokens", serde_json::json!("")),
        ("tokenizer.ggml.token_type", serde_json::json!(1)),
    ] {
        let len = keys[key]["array_len"].as_u64().expect("the length");
        keys.insert(key.to_string(), vec![item; len as usize].into());
    }
    table.to_string()
}

/// The header of a file whose head is of type `head` and whose mixed stems hold `types`; a tensor
/// `edit` answers a type for holds that one.
fn header(
    tag: &str,
    head: &str,
    types: &[Types; 7],
    edit: impl Fn(&str) -> Option<&'static str>,
) -> Split {
    let mut lines: Vec<(String, &str, &str)> = vec![
        ("output.weight".into(), head, "2304x201024"),
        ("output_norm.weight".into(), "F32", "2304"),
        ("output_res_query.weight".into(), "F32", "2304"),
        ("token_embd.weight".into(), "BF16", "2304x201024"),
        ("token_embd_norm.weight".into(), "F32", "2304"),
    ];
    for l in 0..LAYERS {
        let mut put = |stem: &str, ty: &'static str, dims: &'static str| {
            lines.push((format!("blk.{l}.{stem}"), ty, dims));
        };
        for (_, stem, ty, dims) in COMMON.iter().filter(|(on, ..)| on.holds(l)) {
            put(stem, ty, dims);
        }
        for ((stem, dims), types) in MIXED.iter().zip(types) {
            let mut dealt = types.iter().flat_map(|&(ty, n)| [ty].repeat(n));
            put(stem, dealt.nth(l).expect("a type a layer"), dims);
        }
        if On::AfterFirst.holds(l) {
            let rows = if On::Windowless.holds(l) {
                "2304x3"
            } else {
                "2304"
            };
            put("attn_res_query.weight", "F32", rows);
        }
        if On::Core.holds(l) {
            for module in ["q", "k", "v", "ffn"] {
                put(&format!("loop_{module}_ctrl_down.weight"), "F32", "4608x64");
                put(&format!("loop_{module}_ctrl_gain.weight"), "F32", "64x2304");
                put(
                    &format!("loop_{module}_ctrl_forget.weight"),
                    "F32",
                    "64x2304",
                );
            }
        }
    }
    let table: Vec<String> = lines
        .iter()
        .map(|(name, ty, dims)| format!("{name}\t{}\t{dims}\t0", edit(name).unwrap_or(ty)))
        .collect();
    header_tables::header_of(tag, &keys(), &table.join("\n"))
}

/// A card of `gib` GiB with no device behind it.
fn card_of(gib: u64) -> CardSpec {
    CardSpec {
        name: "card",
        total_bytes: gib << 30,
        driver_reserve_bytes: 550 << 20,
        device: None,
        free_bytes: None,
        held_by: None,
        integrated: false,
        margin_bytes: None,
        granule_bytes: workstation::GRANULE,
    }
}

/// Every published file reads as the master dialect's fixed loop of three passes over layers 6 to 17,
/// is covered, its head with it, and plans whole on a 32 GiB card in the types it holds: every expert of
/// the 24 layers on it. Mutants: no `head` for IQ4_XS in `gguf::qtype`; `loop.varying` back among the other dialect's keys
/// (`refuse_other_dialect`: the header stops at it); IQ4_XS out of the attention pin (it names the
/// first IQ4_XS projection).
#[test]
fn the_published_mini_files_read_and_plan_whole() {
    for (what, head, types) in &FILES {
        let split = header(&format!("ink-gsq-{what}"), head, types, |_| None);
        let hp = Hparams::read(&split).unwrap_or_else(|e| panic!("{what}: {e}"));
        let lp = hp.loop_.expect("the Mini loops");
        assert_eq!(hp.dialect, Dialect::Master, "{what}");
        assert_eq!((lp.core_start..lp.core_end, lp.passes), (CORE, 3), "{what}");

        let read = model::arch::inkling2::spec::read(&split).unwrap_or_else(|e| panic!("{e}"));
        let missing = coverage::check(&read.spec, &read.tensors);
        assert!(missing.is_empty(), "{what}: {missing:?}");
        let head_ty = split.find("output.weight").expect("the head").1.ty;
        let runs = kernels::head(head_ty).is_some();
        assert!(runs, "{what}: no head kernel reads {head_ty}");
        let inputs = Inputs::read(&split).unwrap_or_else(|e| panic!("{what}: {e}"));
        let machine = workstation::plan_on(card_of(32), inputs.model.layers);
        let plan = inputs
            .plan(&machine, 32_768, &PlanLevers::default(), true)
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(
            plan.n_l, [128u64; LAYERS],
            "{what}: every expert on the card"
        );
    }
}

/// A dense projection in a type the body launches no site for is refused at the header, by its name and
/// type. Mutant: the attention pin deleted (the load refuses it after the weights went up).
#[test]
fn an_attention_type_the_body_has_no_site_for_is_refused_by_name() {
    let (_, _, types) = &FILES[1];
    let split = header("ink-gsq-q3k", "Q5_K", types, |name| {
        (name == "blk.7.attn_output.weight").then_some("Q3_K")
    });
    let read = model::arch::inkling2::spec::read(&split).expect("the header reads");
    let missing = coverage::check(&read.spec, &read.tensors);
    assert!(
        missing.len() == 1
            && missing[0].feature.contains("attention")
            && missing[0].layer == Some(7),
        "{missing:?}"
    );
}

/// A matrix in a type the body reads and a shape its launches do not is refused at the header too, by
/// its name and type: the sink projection's 24 rows in a type the prompt's matmul reads in tiles of 16,
/// and a Q6_K head over 2,304 values, nine super-blocks a row. The published BF16 sink and Q5_K head
/// are neither (the test above). Mutants: the shape item left out of `check_for` (both files read as
/// covered); `wide_takes_rows` asked with the values a row holds (the Q8_0 sink passes).
#[test]
fn a_shape_no_launch_takes_is_refused_by_name() {
    let (_, _, types) = &FILES[1];
    for (tensor, ty, head, layer, what) in [
        (
            "blk.3.attn_sink_proj.weight",
            "Q8_0",
            "Q5_K",
            Some(3),
            "attention",
        ),
        (
            "blk.3.attn_sink_proj.weight",
            "Q4_K",
            "Q5_K",
            Some(3),
            "attention",
        ),
        ("output.weight", "Q6_K", "Q6_K", None, "head"),
    ] {
        let split = header("ink-gsq-shape", head, types, |name| {
            (name == tensor).then_some(ty)
        });
        let read = model::arch::inkling2::spec::read(&split).expect("the header reads");
        let missing = coverage::check(&read.spec, &read.tensors);
        assert!(
            missing.len() == 1
                && missing[0].feature.contains(what)
                && missing[0].feature.to_uppercase().contains(ty)
                && missing[0].layer == layer,
            "{tensor} in {ty}: {missing:?}"
        );
    }
}
