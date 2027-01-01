//! What the engine reads of llama.cpp's Mistral 5 GGUFs (`general.architecture` `nemochonk`): the
//! published `ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF` IQ3_XXS file and the file of
//! its next-token block, by their headers. The headers are the real files', checked in beside this
//! test (`nemochonk_hdr.kv.json`, `nemochonk_tensors.tsv` and the `nemochonk_mtp_*` pair): every
//! key, the tokenizer's tables and the chat template summarized to their lengths, and every
//! tensor's name, type and dims. That the header is the one the checkpoint folder gives is
//! `bloomery-model-hf`'s test (`the_published_ggufs_header_is_the_folders`).

#[path = "common/header_tables.rs"]
mod header_tables;

use std::collections::{BTreeMap, BTreeSet};

use gguf::arch::nemochonk;
use gguf::{GgmlType, Split};
use model::arch::draft::draft_usable;
use model::arch::mistral5::hparams::{Hparams, unread_keys};
use model::arch::mistral5::spec::Mixer;
use model::arch::mistral5::{names, place, roles};
use model::placement::accepts::{Program, routed_rule};
use model::placement::kernels::relu2_clamped_runs;
use model::placement::{self, CardFormat, PlanLevers, Role, workstation};

const KEYS: &str = include_str!("nemochonk_hdr.kv.json");
const TENSORS: &str = include_str!("nemochonk_tensors.tsv");
const MTP_KEYS: &str = include_str!("nemochonk_mtp_hdr.kv.json");
const MTP_TENSORS: &str = include_str!("nemochonk_mtp_tensors.tsv");

/// The trunk alone.
fn trunk() -> Split {
    header_tables::header_of("trunk", KEYS, TENSORS)
}

/// The trunk with its next-token block's file, as an open of the trunk joins the two.
fn joined(edit: impl Fn(&str) -> String) -> Result<Split, gguf::LoadError> {
    Split::from_headers(vec![
        header_tables::shard_of("trunk", KEYS, TENSORS),
        header_tables::shard_of("block", &edit(MTP_KEYS), MTP_TENSORS),
    ])
}

/// The keys no reader of the model takes, by name: the server's sampling defaults.
const SAMPLING: [&str; 4] = [
    "general.sampling.min_p",
    "general.sampling.temp",
    "general.sampling.top_k",
    "general.sampling.top_p",
];

/// [`unread_keys`] by name: the checked-in header is a JSON object, whose keys come in the order this
/// build's `serde_json` keeps them in (the file's under `preserve_order`, else sorted).
fn unread(split: &Split) -> Vec<String> {
    let mut keys = unread_keys(split);
    keys.sort();
    keys
}

/// The names the reader gives are the model's: every stem of every kind of block and of the
/// next-token block, and none besides.
#[test]
fn the_readers_names_are_the_models() {
    let hp = Hparams::read(&joined(str::to_string).unwrap()).unwrap();
    let mut want: BTreeSet<&str> = hp
        .layout
        .blocks()
        .iter()
        .flat_map(roles::trunk_stems)
        .chain(roles::nextn_stems(true))
        .collect();
    let model = [
        model::arch::names::token_embd(),
        model::arch::names::output(),
        model::arch::names::output_norm(),
        names::output_conn_read(),
    ];
    want.extend(model.iter().map(String::as_str));
    let got: BTreeSet<&str> = nemochonk::canonical_names().into_iter().collect();
    assert_eq!(got, want);
}

/// The description, as numbers: the file's own keys and the facts it leaves to the checkpoint.
#[test]
fn the_files_description_is_the_nanos() {
    let alone = trunk();
    assert_eq!(alone.architecture(), Some("mistral5"));
    assert_eq!(alone.file_architecture(), Some("nemochonk"));
    let hp = Hparams::read(&alone).unwrap();
    assert_eq!((hp.n_layer, hp.n_trunk, hp.n_nextn), (40, 40, 0));
    assert_eq!((hp.n_embd, hp.n_ctx, hp.n_vocab), (3072, 1 << 20, 262_144));
    assert_eq!(hp.rms_eps, 1e-5);
    assert_eq!(hp.layout.ffn_counts(), [8, 4, 28]);
    let at = |m: Mixer| -> Vec<usize> {
        let blocks = hp.layout.blocks().iter().enumerate();
        blocks
            .filter(|(_, b)| b.mixer == m)
            .map(|(i, _)| i)
            .collect()
    };
    assert_eq!(at(Mixer::Dsa), [3, 7, 12, 17, 22, 27, 32, 36]);
    let g = &hp.gdp;
    assert_eq!(
        (g.n_qk_heads, g.n_v_heads, g.qk_dim, g.v_dim),
        (24, 24, 128, 64)
    );
    assert_eq!((g.conv_kernel, g.steps, g.decay_floor), (4, 3, None));
    let a = &hp.attn;
    assert_eq!(
        (a.n_head, a.n_kv, a.head_dim, a.fp8_kv_cache),
        (16, 1, 256, true)
    );
    let i = &a.indexer;
    assert_eq!(
        (i.n_head, i.dim, i.top_k, i.eps, i.fp8),
        (4, 128, 2048, 1e-6, true)
    );
    assert_eq!((hp.dense_ff, hp.clamp_scale), (12_288, 16.0));
    let m = &hp.moe;
    assert_eq!(
        (m.n_expert, m.top_k, m.ff, m.latent, m.shared_ff),
        (512, 10, 4096, 768, 4096)
    );
    assert_eq!(m.routed_scale, 3.16);
    assert_eq!(
        (hp.wide.streams, hp.wide.fp32, hp.logits_fp32),
        (3, false, true)
    );
    assert_eq!(hp.mtp, None);
    assert_eq!(unread(&alone), SAMPLING);

    let both = joined(str::to_string).unwrap();
    let drafted = Hparams::read(&both).unwrap();
    assert_eq!(
        (drafted.n_layer, drafted.n_trunk, drafted.n_nextn),
        (41, 40, 1)
    );
    let mtp = drafted.mtp.unwrap();
    assert_eq!(
        (mtp.depth, mtp.fp8_kv_cache, mtp.shortcut),
        (3, false, true)
    );
    assert_eq!(unread(&both), SAMPLING);
    // An `M` block's one convolution tensor is three; the block's file repeats the embedding and
    // the head, which stay the trunk's.
    let count = |s: &Split| s.iter_tensors().count();
    assert_eq!((count(&alone), count(&both)), (1048 + 2 * 32, 1112 + 27));
    assert_eq!(both.find("token_embd.weight").unwrap().0, 0);
}

/// The block's file is fetched beside a trunk that has none, and one already joined stays usable;
/// a file that holds the block itself takes no other.
#[test]
fn a_trunk_takes_the_blocks_file() {
    draft_usable(&trunk(), None).unwrap();
    let both = joined(str::to_string).unwrap();
    draft_usable(&both, None).unwrap();
    // One file of trunk and block, as the converter writes the model whole.
    let block = MTP_TENSORS.lines().filter(|l| l.starts_with("blk."));
    let tensors: Vec<&str> = TENSORS.lines().chain(block).collect();
    let whole = header_tables::header_of("whole", MTP_KEYS, &tensors.join("\n"));
    assert_eq!(
        Hparams::read(&whole).unwrap(),
        Hparams::read(&both).unwrap()
    );
    let e = draft_usable(&whole, None).unwrap_err().to_string();
    assert!(e.contains("its own next-token block"), "{e}");
}

/// Every tensor has the model's dims and a role, and the types by the site that reads them.
#[test]
fn every_tensor_has_its_site() {
    let split = joined(str::to_string).unwrap();
    let hp = Hparams::read(&split).unwrap();
    let want: BTreeMap<String, Vec<u64>> = hp.tensors().into_iter().collect();
    let got: BTreeMap<String, Vec<u64>> = split
        .iter_tensors()
        .map(|(_, t)| (t.name.clone(), t.dims.clone()))
        .collect();
    assert_eq!(got, want);
    let inputs = place::plan_inputs(&split, 512).unwrap();
    let mut sites: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for t in &inputs.model.tensors {
        if t.dims.len() < 2 || t.role == Role::Unused {
            continue;
        }
        let (kind, stem) = match (t.layer, t.name.splitn(3, '.').nth(2)) {
            (Some(l), Some(stem)) => (format!("{:?} ", hp.layout.blocks()[l].mixer), stem),
            _ => (String::new(), t.name.as_str()),
        };
        // A feed-forward site is one site under either mixer.
        let kind = if stem.starts_with("ffn") { "" } else { &kind };
        let site = format!("{kind}{}", stem.trim_end_matches(".weight"));
        sites.entry(site).or_default().insert(t.ty.to_string());
    }
    let table: Vec<String> = sites
        .iter()
        .map(|(s, t)| format!("{s}: {}", t.iter().cloned().collect::<Vec<_>>().join(" ")))
        .collect();
    assert_eq!(table, SITES);
    let block = split.iter_tensors().filter(|(s, _)| *s == 1);
    let types: BTreeSet<GgmlType> = block.map(|(_, t)| t.ty).collect();
    assert_eq!(types.len(), 3, "F32, Q8_0 and MXFP4: {types:?}");
}

/// The types the IQ3_XXS file holds at each matrix the card reads.
const SITES: &[&str] = &[
    "Dsa attn_k: bf16",
    "Dsa attn_output: q8_0",
    "Dsa attn_q: q8_0",
    "Dsa attn_v: bf16",
    "Dsa indexer_k: bf16",
    "Dsa indexer_q_b: bf16",
    "Dsa indexer_w: f32",
    "Gdp gdp_beta: bf16",
    "Gdp gdp_decay: bf16",
    "Gdp gdp_k: iq2_s iq2_xs iq3_s iq3_xxs iq4_xs q4_K",
    "Gdp gdp_k_conv: f32",
    "Gdp gdp_out: iq3_s iq3_xxs iq4_xs q4_K",
    "Gdp gdp_q: iq2_s iq2_xs iq3_s iq3_xxs iq4_xs q4_K",
    "Gdp gdp_q_conv: f32",
    "Gdp gdp_v: iq2_s iq3_s iq3_xxs iq4_xs q4_K",
    "Gdp gdp_v_conv: f32",
    "Gdp gdp_z: iq2_s iq3_s iq3_xxs iq4_xs q4_K",
    "ffn_down: q8_0",
    "ffn_down_exps: iq2_s iq2_xs iq2_xxs iq3_s iq3_xxs",
    "ffn_down_shexp: iq2_s iq3_s iq4_xs q4_K",
    "ffn_gate_inp: f32",
    "ffn_latent_down: q8_0",
    "ffn_latent_up: q8_0",
    "ffn_up: q8_0",
    "ffn_up_exps: iq2_s iq2_xs iq3_s iq3_xxs",
    "ffn_up_shexp: iq3_s iq3_xxs iq4_xs q4_K",
    "output: iq4_xs",
    "token_embd: bf16",
];

/// `inputs` planned on `machine` for the model's body.
fn plan<'a>(
    inputs: &'a place::PlanInputs,
    machine: &'a placement::Machine,
) -> Result<placement::Plan<'a>, placement::PlacementError> {
    placement::plan_routed_reserving(
        &inputs.model,
        machine,
        CTX,
        &inputs.seq_terms().slots_of(1),
        &PlanLevers::default(),
        routed_rule(Program::Mistral5Body),
        0,
    )
}

/// The plan of the file on one card of 48 GB for the model's body: every tensor but the embedding on
/// the card, the routed stacks with all their experts. Every type has a card layout
/// (`CardFormat::of`) and every routed one a launch in the leg's clamped run
/// (`kernels::relu2_clamped_runs`), so nothing is kept off the card by its type.
#[test]
fn the_plan_places_the_file() {
    let split = joined(str::to_string).unwrap();
    let inputs = place::plan_inputs_drafted(&split, 512, 4).unwrap();
    let kept_off: Vec<&str> = inputs
        .model
        .tensors
        .iter()
        .filter(|t| match t.role {
            Role::Unused => false,
            Role::RoutedExperts => !relu2_clamped_runs(t.ty),
            _ => CardFormat::of(t.ty).is_none(),
        })
        .map(|t| t.name.as_str())
        .collect();
    assert_eq!(kept_off, Vec::<&str>::new());

    let machine = workstation::plan_a(inputs.model.layers);
    let plan = plan(&inputs, &machine).unwrap();
    assert_eq!(plan.violations(), Vec::new());
    let mut on: BTreeMap<String, usize> = BTreeMap::new();
    for (t, row) in inputs.model.tensors.iter().zip(&plan.rows) {
        for s in &row.segments {
            let key = format!("{:?} {:?} {:?}", s.device, t.role, s.format);
            *on.entry(key).or_default() += 1;
        }
    }
    let on: Vec<String> = on.iter().map(|(k, n)| format!("{k}: {n}")).collect();
    assert_eq!(on, PLACED);
    assert_eq!((plan.cards[0].experts, plan.host.experts), (28 * 512, 0));
}

/// On a card of 32 GB more than 85 % of the experts stay on the card, some of every block's: they are
/// 2.28 MB each where the checkpoint folder's MXFP4 ones are 3.34 MB.
#[test]
fn a_32_gb_card_holds_most_of_every_blocks_experts() {
    let split = joined(str::to_string).unwrap();
    let inputs = place::plan_inputs_drafted(&split, 512, 4).unwrap();
    let mut machine = workstation::plan_a(inputs.model.layers);
    machine.cards[0].usable_bytes = 32_607 << 20;
    let plan = plan(&inputs, &machine).unwrap();
    assert_eq!(plan.violations(), Vec::new());
    let (card, host) = (plan.cards[0].experts, plan.host.experts);
    assert_eq!(card + host, 28 * 512);
    assert!(
        card * 100 >= 28 * 512 * 85,
        "{card} of {} experts on the card",
        28 * 512
    );
    let split = plan
        .rows
        .iter()
        .zip(&inputs.model.tensors)
        .filter(|(row, t)| {
            let on_card = |s: &placement::Segment| matches!(s.device, placement::Device::Card(_));
            t.role == Role::RoutedExperts && row.segments.iter().any(on_card)
        });
    assert_eq!(split.count(), 2 * 28, "a block wholly on the host");
}

/// The draft's router gate takes its f32 values on the card whether the file holds it as F32 or
/// BF16, so the two reserve the same bytes.
#[test]
fn the_drafts_gate_is_counted_as_the_card_holds_it() {
    let gate = "blk.40.ffn_gate_inp.weight\tF32";
    assert!(MTP_TENSORS.contains(gate));
    let reserve = |tensors: &str| {
        let split = Split::from_headers(vec![
            header_tables::shard_of("trunk", KEYS, TENSORS),
            header_tables::shard_of("gate", MTP_KEYS, tensors),
        ]);
        let inputs = place::plan_inputs_drafted(&split.unwrap(), 512, 4).unwrap();
        inputs.prompt_reserve
    };
    let half = MTP_TENSORS.replace(gate, "blk.40.ffn_gate_inp.weight\tBF16");
    assert_eq!(reserve(MTP_TENSORS), reserve(&half));
}

/// The rows of the plan by device, role and form.
const PLACED: &[&str] = &[
    "Card(0) Attention Card(Bf16AsF32): 24",
    "Card(0) Attention Card(Bf16Raw): 72",
    "Card(0) Attention Card(F32): 272",
    "Card(0) Attention Card(KQuant): 160",
    "Card(0) Attention Card(Q8_0Planes): 16",
    "Card(0) DenseFfn Card(Q8_0Planes): 64",
    "Card(0) FfnNorm Card(F32): 88",
    "Card(0) Head Card(F32): 2",
    "Card(0) Head Card(KQuant): 1",
    "Card(0) HyperConnection Card(F32): 244",
    "Card(0) RoutedExperts Card(KQuant): 56",
    "Card(0) Router Card(F32): 56",
    "Card(0) SharedExpert Card(KQuant): 56",
    "Host TokenEmbedding HostFile: 1",
    "Unused Unused Unused: 27",
];

/// Positions of the plans' context.
const CTX: u64 = 32_768;

/// A block file of another model is refused by the key that says so.
#[test]
fn a_block_of_another_model_is_refused_by_its_key() {
    for (from, to) in [
        (
            "\"nemochonk.expert_used_count\": 10",
            "\"nemochonk.expert_used_count\": 8",
        ),
        (
            "\"nemochonk.embedding_length\": 3072",
            "\"nemochonk.embedding_length\": 3076",
        ),
        (
            "\"nemochonk.ssm.state_size\": 128",
            "\"nemochonk.ssm.state_size\": 64",
        ),
    ] {
        assert!(MTP_KEYS.contains(from), "{from}");
        let e = joined(|keys| keys.replace(from, to))
            .map(|_| ())
            .unwrap_err()
            .to_string();
        let key = from
            .split('"')
            .nth(1)
            .unwrap()
            .trim_start_matches("nemochonk.");
        assert!(e.contains(key), "{key}: {e}");
    }
}
