//! ergo metadata gate: what the header reader `arch::ergo` resolves from the ggml-org GGUF's
//! header — Amazon Ergo in MXFP4, seven shards — what the coverage check lists for it (the parts
//! no program in this tree runs yet: the work queue of the rounds that build one), the tensors by
//! role and type, the weights by what holds them and the trunk's stores, and the description
//! row's facts with their sources. One contract, one test a clause; each prints what it compared,
//! then fails with the whole list of what differs.
//!
//! The header is the real file's, checked in beside this test (`ergo_hdr.kv.json`,
//! `ergo_tensors.tsv`): shard 1's 56 keys with the tokenizer's three tables summarized to their
//! lengths (the reader holds the vocabulary to the token count and reads no text of them), and
//! the seven shards' 1,149 tensors by name, type and dims. They were read by HTTP Range on
//! 2026-12-04 from `ggml-org/Ergo-GGUF` at `resolve/main`, which the hub's listing of that day
//! and its `x-repo-commit` on 2026-12-05 both name `ca71aedd45c61c8e1348ba5e03140a8a8f882b02`
//! (`Ergo-MXFP4-0000N-of-00007.gguf`, 621,969,479,840 B in all; shard 1 95,837,881,760 B, its
//! header 6,423,952 B, the later shards' 1,659–63,023 B): the first 8 MiB of each, no weight
//! byte. It reads through the same `Split` and reader the engine reads a real file with. No
//! machine holds the GGUF yet, so there is no `hw_` clause on the shards themselves: it comes
//! with the file. `just gate-ergo-meta` runs this test with the reader's unit tests.

#[path = "common/header_tables.rs"]
mod header_tables;
#[path = "common/spec_view.rs"]
mod spec_view;

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gguf::Split;
use model::arch::ergo::{hparams, names, place};
use model::placement::{KvBytes, Role};

/// The file's identity the header tables were read at, stated once for the pins below.
const HUB: &str = "ggml-org/Ergo-GGUF@ca71aedd45c61c8e1348ba5e03140a8a8f882b02";
const TENSORS: usize = 1_149;

// PIN(2026-12-05): the description as `arch::ergo::spec` reads the ggml-org header, line by line
// (the key values checked against the header's 56 keys: 64 layers, hidden 8192, vocab 262144 —
// the token list's length, no `vocab_size` key —, the context 1,048,576, heads 64/8 of 128, the
// window 512 on every layer but each fourth from 3, those 16 full and NoPE, the NORM pairs over
// the 128 values of a head at base 1e6, the dense block 32768 wide on layer 0, 256 experts of 4096
// at the top 8 scaled 2.8284271 behind the biased sigmoid router with the selected-sum norm, each
// expert's output normed and scaled by its own gain row, the shared expert 8192 wide with an
// output norm, every sublayer joined by the gated residual at 1e-12 (bits 0x2b8cbccc), the head
// the projection's values; a SentencePiece tokenizer whose file says `default`, the template of
// 5,978 bytes whose markup opens a thinking span and selects no tool parser).
const VIEW: &[&str] = &[
    "arch Ergo",
    "hidden 8192 vocab 262144 ctx_train 1048576",
    "rms_eps bits 0x2b8cbccc",
    "layers 64 mtp 0",
    "hc None",
    "engram None",
    // PIN(2026-12-17): was `reasoning None`: the template's thinking span is ReasoningFormat::ERGO.
    "chat pre llama template bytes 5978 tools None reasoning Some(ThinkSpan { open: \"<ctrl1>\", close: \"<ctrl2>\" })",
    "[0] gqa 64/8 x 128 rope NormTail 128 base 1000000 yarn - qk_norm true out_gate None win 512 || dense 32768 relusqr || gated",
    "[1-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38,40-42,44-46,48-50,52-54,56-58,60-62] gqa 64/8 x 128 rope NormTail 128 base 1000000 yarn - qk_norm true out_gate None win 512 || moe 256/8 ff 4096 relusqr Sigmoid bias true norm true x2.828427 hash false expert-norm 0.000000000001 shared 8192 relusqr gate false out-norm 0.000000000001 || gated",
    "[3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63] gqa 64/8 x 128 rope None 0 base 0 yarn - qk_norm true out_gate None || moe 256/8 ff 4096 relusqr Sigmoid bias true norm true x2.828427 hash false expert-norm 0.000000000001 shared 8192 relusqr gate false out-norm 0.000000000001 || gated",
];

// PIN(2026-12-05): the defaults the read took, each with its source: the rope's dimension count
// (the loader's fill), the SentencePiece pre-tokenizer, and the description row's — the NORM
// pairs, the rope exactly where a layer is windowed, the router's divisor, the file's fused
// spelling of the projections, and the row's eight facts in its order.
const DEFAULTS: &[&str] = &[
    "rope.dimension_count = attention.key_length (llama.cpp src/llama-model.cpp:1754-1756: n_rot_full is n_embd_head_k_full where the key is absent)",
    "tokenizer.ggml.pre = llama (tokenizer.ggml.model llama; the file says Some(\"default\"))",
    "rope pairs = norm-tail (llama.cpp src/llama-model.cpp:3868-3870: LLM_ARCH_ERGO's rope type is NORM)",
    "rope = where windowed (B:24-25: hparams.rope_pattern = is_swa_impl, the full attention layers NoPE)",
    "router norm = selected-sum (T:392: the kept scores over their sum + 1e-20 (G:2546-2564 clamps the sum at F16's least value where the file carries no expert_weights_norm_eps))",
    "projections = fused (attn_qkv.weight: the q rows, then the k rows, then the v rows)",
    "expert output norm = each expert's own output normed, then scaled by its gain row (G:2772-2784: the Ergo branch rms-norms every expert's output, then multiplies the expert's gathered row of ffn_post_exp_norm)",
    "residual = gated: the stream scaled by its residual scale, the branch its post norm (B:129-133,177-180; T:427-429: sigma(w) on the branch and sqrt(1 + sigma(w))*exp(-0.5*softplus(w)) on the stream, folded at conversion (M:116-134))",
    "experts = down(relu(up)^2), no gate: the dense block, the routed and the shared alike (B:145-146,155-161,169: LLM_FFN_RELU_SQR on the up and down alone)",
    "shared expert output = weighted RMS norm (ffn_post_shexp_norm), added to the routed sum unscaled (B:164-173: the norm after the shared down, then the plain add)",
    "router bias = selection only (G:2475-2477: the bias steers the choice, the kept weights are the unbiased scores)",
    "projections = attn_qkv (the q rows, then the k rows, then the v rows) or attn_q, attn_k, attn_v (llama.cpp src/llama-model.cpp:4229-4242 create_tensor_qkv takes either spelling; G:2092-2122 build_qkv: the fused stack's views)",
    "window pattern = attention.sliding_window_pattern, every fourth layer full where the key is absent (B:20-22; llama.cpp src/llama-model.cpp:4269-4276 load_swa_pattern)",
    "head = the output projection's values, unscaled and uncapped (B:188-197: the final norm, then the projection, no epilogue)",
];

// PIN(2026-12-05): the keys of the file the reader does not read: the sampling pair alone —
// every one of the header's 21 `ergo.*` keys is read.
const UNREAD: &[&str] = &["general.sampling.temp", "general.sampling.top_p"];

// PIN(2026-12-05): every tensor by role and type (1,149 in all), [derived] from the header's
// tensor table: the fused q|k|v stacks and the output projections BF16 (2 a layer); the attention's
// five vectors F32 a layer (the input norm, the q and k norms, the post norm, the residual scale);
// the feed-forward side's three a layer and the shared expert's norm gain on the 63 routed layers
// F32; the routers, the biases and the per-expert gains F32 (3 a routed layer); the dense block's
// two BF16; the routed stacks MXFP4 (2 a routed layer); the shared experts' two BF16 (2 a routed
// layer); the embedding and the head BF16, the head's norm F32.
const TENSORS_BY_ROLE: &[&str] = &[
    "attn bf16 128",
    "attn f32 320",
    "dense_ffn bf16 2",
    "ffn_norm f32 255",
    "head bf16 1",
    "head f32 1",
    "routed mxfp4 126",
    "router f32 189",
    "shexp bf16 126",
    "token_embd bf16 1",
];

// PIN(2026-12-05): the weights once by what holds them, and the stores once a sequence at three
// depths, [derived] by the engine's own layout (`KvLayout`). The routed stacks: 126 MXFP4 of
// 8,589,934,592 values (8192 * 4096 * 256) at 17 B a 32 values = 4,563,402,752 B each; the trunk
// the other 975 tensors' 46,974,237,696 B (the hub's 621,969,479,840 B less the headers and
// their padding). A row is 8 key heads of 128 values, the key and the value, in f16 (4,096 B); a
// windowed layer holds a ring of 1,024 rows once filled (the 512 window and a prompt batch, less
// one, aligned), a full layer every position: at 4,096 the 48 rings' 201,326,592 B and the 16
// planes' 268,435,456 B (ergo0 §E4's 268 MB is these planes alone, its 101 MB the bare windows).
const WEIGHTS: &[&str] = &[
    "weights routed 574988746752 trunk 46974237696 unread 0 total 621962984448 B",
    "stores 6 1572864 B 4096 469762048 B 262144 17381195776 B",
    "windowed layers 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38,40-42,44-46,48-50,52-54,56-58,60-62 (a ring of 1024 rows) full 16",
];

// PIN(2026-12-05): the coverage list — every item no program in this tree runs — once the Ergo
// body runs the family (round 7: `program_of` names `Program::ErgoBody`, its rows in
// `arch::ergo::coverage`): the ggml-org file's BF16 token embedding and output head, which the
// common embedding and head read only widened (`embed_of_widened`, `head_of_widened`: the bootstrap
// file `bloomery-quantize` writes holds them Q8_0), and a tool-call parser for the template
// (§E2's chat row, round 10's). The body rounds' items — the NORM pairs after the per-head q/k norm
// (row 7), the gated residual (rows 10 and 19), each expert's own output norm (row 14) and the
// shared expert's (row 18), the MXFP4 stacks on a card, the dense block's BF16 matrices (the dense
// sites by name read BF16) and the program itself — are run, so none is an item.
const WORK: &[&str] = &[
    "bf16 common output head",
    "bf16 common token embedding",
    "a tool-call parser for this template",
];

/// The checked-in key table with the tokenizer's three tables as arrays of their real lengths (no
/// text of them is read: the reader holds the vocabulary to the token count).
fn keys() -> String {
    let mut table: serde_json::Value =
        serde_json::from_str(include_str!("ergo_hdr.kv.json")).expect("the key table parses");
    let keys = table.as_object_mut().expect("the key table is an object");
    for (key, item) in [
        ("tokenizer.ggml.tokens", serde_json::json!("")),
        ("tokenizer.ggml.scores", serde_json::json!(0.0)),
        ("tokenizer.ggml.token_type", serde_json::json!(1)),
    ] {
        let len = keys[key]["array_len"]
            .as_u64()
            .expect("the summarized length");
        keys.insert(key.to_string(), vec![item; len as usize].into());
    }
    table.to_string()
}

/// The real header, checked in beside this test, laid out as a header-only file named `tag`.
fn header(tag: &str) -> Split {
    header_tables::header_of(tag, &keys(), include_str!("ergo_tensors.tsv"))
}

/// The header's identity: seven shards, 1,149 tensors, the architecture and the name.
fn identity(split: &Split) -> Vec<String> {
    let count = |key: &str| {
        split
            .value(key)
            .and_then(gguf::Value::as_u64)
            .unwrap_or_else(|| panic!("{key}: a count"))
    };
    let text = |key: &str| {
        split
            .value(key)
            .and_then(gguf::Value::as_str)
            .unwrap_or_else(|| panic!("{key}: a string"))
            .to_string()
    };
    vec![
        HUB.to_string(),
        format!(
            "split.count {} split.tensors.count {} tensors {}",
            count("split.count"),
            count("split.tensors.count"),
            split.tensor_count()
        ),
        format!("architecture {}", text("general.architecture")),
        format!("name {}", text("general.name")),
    ]
}

/// The weights by what holds them, and the stores once a sequence at three depths.
fn weights_and_stores(inputs: &place::Inputs) -> Vec<String> {
    let weights = inputs.weights();
    let kv = &inputs.kv;
    let at = |ctx: u64| {
        (0..inputs.spec.layers.len())
            .map(|l| kv.layer_bytes(l, ctx))
            .sum::<u64>()
    };
    let rings: Vec<String> = (0..inputs.spec.layers.len())
        .filter(|&l| kv.rows_at(l, 1 << 20) != 1 << 20)
        .map(|l| l.to_string())
        .collect();
    vec![
        format!(
            "weights routed {} trunk {} unread {} total {} B",
            weights.routed,
            weights.trunk,
            weights.unread,
            weights.total()
        ),
        format!(
            "stores 6 {} B 4096 {} B 262144 {} B",
            at(6),
            at(4096),
            at(262_144)
        ),
        format!(
            "windowed layers {} (a ring of {} rows) full {}",
            spec_view::ranges_of(
                &rings
                    .iter()
                    .map(|l| l.parse().expect("a layer"))
                    .collect::<Vec<_>>()
            ),
            inputs.kv.rows_at(1, 262_144),
            inputs.spec.layers.len().saturating_sub(rings.len())
        ),
    ]
}

/// One file's description, defaults, unread keys, tensors, weights, stores and coverage list:
/// printed, each compared against its pins.
#[test]
fn ergo_header_reads_as_the_ggml_org_file_does() {
    let split = header("ergo");
    let mut o = String::new();
    let mut b = Vec::new();
    spec_view::compare(
        &mut o,
        &mut b,
        "identity",
        &identity(&split),
        &[
            "ggml-org/Ergo-GGUF@ca71aedd45c61c8e1348ba5e03140a8a8f882b02",
            "split.count 7 split.tensors.count 1149 tensors 1149",
            "architecture ergo",
            "name Amazon-FMR/Ergo",
        ],
    );
    let read =
        model::arch::spec(&split).unwrap_or_else(|e| panic!("spec of the ggml-org header: {e}"));
    spec_view::compare(
        &mut o,
        &mut b,
        "description",
        &spec_view::view(&read.spec),
        VIEW,
    );
    spec_view::compare(&mut o, &mut b, "defaults taken", &read.defaults, DEFAULTS);
    let unread = hparams::unread_keys(&split);
    spec_view::compare(&mut o, &mut b, "keys not read", &unread, UNREAD);
    let mut by_role: BTreeMap<(String, String), usize> = BTreeMap::new();
    for t in &read.tensors.tensors {
        *by_role
            .entry((t.role.to_string(), t.ty.to_string()))
            .or_default() += 1;
    }
    let got: Vec<String> = by_role
        .iter()
        .map(|((role, ty), n)| format!("{role} {ty} {n}"))
        .collect();
    let _ = writeln!(o, "tensors {}", read.tensors.tensors.len());
    spec_view::compare(
        &mut o,
        &mut b,
        "tensors by role and type",
        &got,
        TENSORS_BY_ROLE,
    );
    let inputs = place::Inputs::describe(&split).expect("the header describes");
    spec_view::compare(
        &mut o,
        &mut b,
        "weights and stores",
        &weights_and_stores(&inputs),
        WEIGHTS,
    );
    let list = model::arch::coverage::check(&read.spec, &read.tensors);
    let _ = writeln!(o, "coverage (pinned by ergo_coverage_is_the_work_list)");
    for line in spec_view::items(&list) {
        let _ = writeln!(o, "  {line}");
    }
    println!("{o}");
    assert_eq!(
        read.tensors.tensors.len(),
        TENSORS,
        "every tensor of the seven shards"
    );
    assert!(
        b.is_empty(),
        "{} pin(s) differ:\n  {}",
        b.len(),
        b.join("\n  ")
    );
}

// The fused spelling is the ggml-org file's: one attention tensor a layer holds the three
// projections, and the reference's views (llama.cpp `build_qkv`) say which rows are whose. The
// description needs no field for it — the math is the same — and no program reads the stack today
// (`gpu/src/attention_h128.rs` Binding names `attn_q`, `attn_k` and `attn_v`): the body round
// reads it by these rows, or the `--hf` write of our quant chain spells the three tensors.

/// The description's structure beyond its lines: the model's counts, the one fused stack a layer,
/// the reference's row layout of it, and the split spelling's absence.
#[test]
fn ergo_projections_are_the_fused_stack_with_the_references_rows() {
    let split = header("ergo-projections");
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec: {e}"));
    assert_eq!(
        (
            read.tensors.layers,
            read.tensors.experts,
            read.tensors.experts_used
        ),
        (64, 256, 8)
    );
    let fused: Vec<&model::placement::ModelTensor> = read
        .tensors
        .tensors
        .iter()
        .filter(|t| t.name.ends_with(names::ATTENTION_QKV))
        .collect();
    assert_eq!(fused.len(), 64, "one fused stack a layer");
    for (l, t) in fused.iter().enumerate() {
        assert_eq!(t.name, names::attn_qkv(l));
        assert_eq!(t.layer, Some(l));
        assert_eq!(t.role, Role::Attention);
        // ggml order: a row of the stack is the 8,192 inputs, the stack 10,240 rows.
        assert_eq!(
            (t.ty, t.dims.clone()),
            (gguf::GgmlType::BF16, vec![8192, 10_240])
        );
    }
    for stem in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
        assert!(
            read.tensors.tensors.iter().all(|t| !t.name.ends_with(stem)),
            "{stem}: the file spells its projections fused"
        );
    }
    let spec = &read.spec;
    let rows = spec
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            models::Mixer::Gqa(g) => Some(names::QkvRows {
                query: u64::from(g.heads) * u64::from(g.head_dim),
                key: u64::from(g.kv_heads) * u64::from(g.head_dim),
                value: u64::from(g.kv_heads) * u64::from(g.value_dim),
            }),
            _ => None,
        })
        .collect::<Vec<_>>()
        .first()
        .copied()
        .expect("a GQA layer");
    assert_eq!((rows.query, rows.key, rows.value), (8192, 1024, 1024));
    assert_eq!(rows.offsets(), (8192, 9216));
    assert_eq!(rows.total(), 10_240, "the stack's rows");
    assert!(
        read.defaults
            .iter()
            .any(|line| line.starts_with("projections = fused")),
        "{:?}",
        read.defaults
    );
}

/// The coverage list is the work list, exactly: what the body rounds built is run, and what is left
/// is the BF16 embedding and head of the ggml-org file and the chat's parser. FAIL-first: the Ergo
/// body's row of the per-expert norm dropped from `arch::ergo::coverage`, or a reader that reads the
/// norm in gpt-oss's order (`PostExpNorm::ScaledSum`, which no row of this body covers), puts the
/// per-expert item back and this test names it.
#[test]
fn ergo_coverage_is_the_work_list() {
    let split = header("ergo-coverage");
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec: {e}"));
    let list = model::arch::coverage::check(&read.spec, &read.tensors);
    let mut o = String::new();
    let mut b = Vec::new();
    spec_view::compare(&mut o, &mut b, "coverage", &spec_view::items(&list), WORK);
    println!("{o}");
    assert!(
        b.is_empty(),
        "{} pin(s) differ:\n  {}",
        b.len(),
        b.join("\n  ")
    );
    assert_eq!(
        model::placement::accepts::program_of(models::Arch::Ergo),
        Some(model::placement::accepts::Program::ErgoBody)
    );
    // What the body runs is no item: the router, the head-128 group-8 flashes (windowed and
    // full), the q/k norms with and without the NORM pairs, the squared-ReLU experts, shared and
    // dense, the norms and the gated residual, and the MXFP4 stacks on a card.
    for run in [
        "router: sigmoid, 256 experts, top 8, with a selection bias",
        "GQA flash, head 128, group 8",
        "per-head QK norm",
        "routed experts of squared ReLU, no gate",
        "shared expert of squared ReLU, no gate",
        "shared expert, ff 8192",
        "squared-ReLU dense layer: ff 32768",
        "each routed expert's output normed",
        "the shared expert's output normed",
        "the gated residual",
        "mxfp4 routed experts on a card",
        "a layer program for ergo",
    ] {
        assert!(
            !spec_view::items(&list).iter().any(|i| i.starts_with(run)),
            "{run:?} runs: {:?}",
            spec_view::items(&list)
        );
    }
    // The placement refuses by the same list.
    match place::Inputs::read(&split) {
        Err(model::placement::PlacementError::Unimplemented(missing)) => {
            let features: Vec<String> = missing.iter().map(|u| u.feature.clone()).collect();
            let want: Vec<String> = list.iter().map(|u| u.feature.clone()).collect();
            assert_eq!(features, want);
        }
        other => panic!("the ggml-org file keeps its items: {other:?}"),
    }
}

/// The fixture's GGUF (`ERGO_GGUF`, default the profile's `GGUF_FIXTURE` under the fixture root):
/// its coverage list printed, the work queue the body round reads first.
#[test]
#[ignore = "hw: the ergo fixture GGUF (/models/fixtures/ergo-gguf/ergo-cut.gguf)"]
fn hw_the_fixture_coverage_list() {
    let path = std::env::var("ERGO_GGUF")
        .unwrap_or_else(|_| "/models/fixtures/ergo-gguf/ergo-cut.gguf".to_string());
    let split = Split::open(std::path::Path::new(&path)).unwrap_or_else(|e| panic!("{path}: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec of {path}: {e}"));
    let list = model::arch::coverage::check(&read.spec, &read.tensors);
    let mut by_role: BTreeMap<(String, String), usize> = BTreeMap::new();
    for t in &read.tensors.tensors {
        *by_role
            .entry((t.role.to_string(), t.ty.to_string()))
            .or_default() += 1;
    }
    for ((role, ty), n) in &by_role {
        println!("tensors {role} {ty} {n}");
    }
    println!("template {}", read.spec.chat.template.is_some());
    for line in spec_view::items(&list) {
        println!("coverage {line}");
    }
}
