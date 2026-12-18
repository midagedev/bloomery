//! qwen35moe metadata gate: what the header reader `arch::qwen35moe` resolves
//! from a Qwen3.6-35B-A3B file, and what the coverage check lists for it —
//! the parts no program in this tree runs yet, the work queue of the rounds
//! that build one, and which layers a prompt call runs at every position
//! (every one: the GQA layers keep their planes, the GDN layers their state).
//! One contract, one test; it prints what it compared, then fails with the
//! whole list of what differs.
//!
//! `hw_`: needs both files on the box (`just gate-qwen35moe-meta`). Headers
//! only: seconds.

#[path = "common/spec_fail_first.rs"]
mod spec_fail_first;
#[path = "common/spec_view.rs"]
mod spec_view;

use std::fmt::Write as _;

use gguf::Split;

/// The two files: the lmstudio `Q4_K_M` the next model runs from, and
/// unsloth's `UD-Q4_K_XL`, whose Q8_0 and Q5_K tensors are the format items.
const Q4KM: &str = "/data/moved/models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf";
const UD: &str = "/data/moved/models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf";

// PIN(2026-09-27): both files' description as `arch::qwen35moe::spec` reads it, line by line, but
// the chat line — docs/research/modelspec-design.md §2b and §5 are what these were checked against.
// PIN(2026-09-27): the delta line re-pinned when the GDN kind gained its output gate's activation
// (SiLU here); the coverage lists below are unchanged.
// PIN(2026-10-20): `out_gate true` -> `out_gate Packed`: `Gqa.out_gate` became the `OutGate` enum, which the view renders with Debug; the values are the same.
const VIEW: &[&str] = &[
    "arch Qwen35Moe",
    "hidden 2048 vocab 248320 ctx_train 262144",
    "rms_eps bits 0x358637bd",
    "layers 40 mtp 0",
    "hc None",
    "engram None",
    "[0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38] delta Gdn { khead_map: Tiled, gate: Silu } k 16 v 32 d 128 conv 4 || moe 256/8 ff 512 swiglu None Softmax bias false norm true x1 hash false shared 512 swiglu None gate true || plain",
    "[3,7,11,15,19,23,27,31,35,39] gqa 16/2 x 256 rope Imrope { sections: [11, 11, 10, 0] } 64 base 10000000 yarn - qk_norm true out_gate Packed || moe 256/8 ff 512 swiglu None Softmax bias false norm true x1 hash false shared 512 swiglu None gate true || plain",
];

// PIN(2026-09-27): each file's chat line (its template's bytes differ).
// PIN(2026-10-19): both lines gained the family's bound parsers, `tools Some(QwenXml) reasoning
// Some(ThinkSpan { .. })` (`arch::qwen35moe::spec::chat`): both templates teach `<tool_call>` with
// `<function=` and `<parameter=` and a `<think>` span, and `crates/serve` parses them from the
// template. Re-pin by specification, not a relaxation: the line states the reader's binding, which
// the coverage list below checks. FAIL-first: the binding removed leaves both lines at `None`.
// PIN(2026-10-20): the reasoning field prints its tags (`ReasoningFormat::ThinkSpan` carries
// them); the values are the same.
const CHAT_Q4KM: &str = "chat pre qwen35 template bytes 7764 tools Some(QwenXml) reasoning Some(ThinkSpan { open: \"<think>\", close: \"</think>\" })";
// PIN(2026-10-20): the reasoning field prints its tags (`ReasoningFormat::ThinkSpan` carries
// them); the values are the same.
const CHAT_UD: &str = "chat pre qwen35 template bytes 8057 tools Some(QwenXml) reasoning Some(ThinkSpan { open: \"<think>\", close: \"</think>\" })";

// PIN(2026-09-27): the keys the reader took a default for, on both files.
// PIN(2026-10-10): `nextn_predict_layers = 0` joined the list on both files: the key is absent from
// each header (ik's llama-gguf lists 41 keys of the Q4_K_M file and 54 of the UD file, none of
// them it, and no `nextn` tensor), and the reader records every default it takes, the next-token
// count's among them (it took the default without recording it before). FAIL-first: the run
// before this pin listed it as `BAD nextn_predict_layers = 0 (llama-hparams.cpp:725,818)` on both.
const DEFAULTS: &[&str] = &[
    "nextn_predict_layers = 0 (llama-hparams.cpp:725,818)",
    "expert_gating_func = softmax (qwen35moe.cpp:499-508)",
    "expert_weights_norm = true (qwen35moe.cpp:499-508)",
    "expert_weights_scale = 1 (qwen35moe.cpp:499-508)",
];

// PIN(2026-09-27): the coverage check's list for the Q4_K_M file (feature: layers): every tensor
// is Q4_K, Q6_K or F32, so no format item. The router (256/8 with the shared expert's gate row)
// and the GQA flash (head 256, group 8) are not items: the shape table's rows serve them
// (`FAIL_FIRST` shows each come back without its row).
// PIN(2026-09-27): six items left both lists with the rows of what Body35 runs, keyed to its
// program: the SiLU-gated GDN (`plan.rs` delta_shape), the sigmoid-gated shared expert of 512
// (`moe_fits`), the QK norm and rope of head 256 (IMROPE sections covering the 64 turned values),
// the output gate, the recurrent-state slot and the mixed trunk; gate-gpu-qwen35moe-e2e runs each.
// The chat surface's two items stay: the program does not run them.
// PIN(2026-10-19): the tool-call parser item left both lists with the reader's binding of the
// family's markup (`arch::qwen35moe::spec::chat`); the coverage check lists it only for a template
// whose `chat.tools` is `None` (`coverage.rs`, `Need::ToolParser`). Re-pin by specification, not a
// relaxation. FAIL-first: the binding removed lists it again on both files.
// PIN(2026-09-30): the pre-tokenizer item left both lists with the tokenizer's qwen35 pre-tokenizer
// (`crates/tokenizer/src/pretok.rs`), which gate-tokenizer holds to the reference's split.
const COVERAGE_Q4KM: &[&str] = &[];

// PIN(2026-09-27): the same for the UD-Q4_K_XL file, with its Q8_0 and Q5_K format items, which
// Body35 does not read.
// PIN(2026-10-03): the type pins split by body (Body35 its own program, its pins its sites' types,
// gpu/src/arch/qwen3moe/body35.rs PROJ, EMBED, HEAD_TY, ROUTED, ROUTED_DOWN): Body35 launches q8_0
// at the head, the embedding and every attention and delta-rule matrix, so those three items left;
// it joins each shared expert into its layer's routed stacks, of one type, q4_K gate and up and
// q4_K or q6_K down, so this file's q8_0 shared experts on every layer are two items. Red on the
// tree before the split: it lists the three q8_0 items and not the shared expert's two.
// PIN(2026-10-03): the routed stacks are the pins' by part (gate and up q4_K, down q4_K or q6_K)
// where the default expert rule's card formats let them through to the load's refusal, so the
// file's q5_K stacks are the two part items (down on 0,2-33,35-37; gate and up on layer 1 alone)
// where one `q5_K routed experts on a card` line named them.
// PIN(2026-10-10): Body35's FFN pins are the card kernel table's rows its dispatch runs
// (`coverage::qwen35_gate_up`, `qwen35_down`, `qwen35_shared`): a q5_K gate·up (`kq_gate_up_act_q5k`)
// and down (`q5k_gemv_sel`) beside their grouped GEMM, and a shared expert of another type than its
// stacks kept apart as its own dense FFN of its type (q8_0 here, on every layer), so the four format
// items left; red on the tree before by exactly those four lines.
const COVERAGE_UD: &[&str] = &[];

// PIN(2026-09-27): each shape-table row of AVAILABLE the files use, and the item it covers on
// them — the coverage change's FAIL-first, on the Q4_K_M file; with them two of Body35's own rows.
// PIN(2026-09-27): the delta-rule and output-gate rows joined when Body35's rows were keyed.
const FAIL_FIRST: &[(&str, &str)] = &[
    (
        "models/src/shape.rs ROUTERS, the Qwen3moe and Qwen35moe bodies",
        "router: softmax, 256 experts, top 8, the shared expert's gate as one more row: 0-39",
    ),
    (
        "models/src/shape.rs GQA",
        "GQA flash, head 256, group 8: 3,7,11,15,19,23,27,31,35,39",
    ),
    (
        "gpu/src/arch/qwen3moe/plan.rs delta_shape (Body35's delta layers)",
        "delta rule GDN: d 128, 16 k-heads and 32 v-heads (tiled), conv 4: 0-2,4-6,8-10,12-14,16-18,20-22,24-26,28-30,32-34,36-38",
    ),
    (
        "gpu/src/arch/qwen3moe/dispatch.rs gated_256 (Body35's output gate)",
        "attention output gate: sigmoid, interleaved with q: 3,7,11,15,19,23,27,31,35,39",
    ),
];

#[test]
#[ignore = "needs the Qwen3.6 files on the box (just gate-qwen35moe-meta)"]
fn hw_qwen35moe_spec() {
    let mut o = String::new();
    let mut b = Vec::new();
    for (path, chat, coverage) in [(Q4KM, CHAT_Q4KM, COVERAGE_Q4KM), (UD, CHAT_UD, COVERAGE_UD)] {
        let split = Split::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
        let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec of {path}: {e}"));
        let _ = writeln!(o, "file {path}");
        let mut view: Vec<&str> = VIEW.to_vec();
        view.insert(6, chat);
        spec_view::compare(
            &mut o,
            &mut b,
            "description",
            &spec_view::view(&read.spec),
            &view,
        );
        spec_view::compare(&mut o, &mut b, "defaults taken", &read.defaults, DEFAULTS);
        let list = model::arch::coverage::check(&read.spec, &read.tensors);
        spec_view::compare(
            &mut o,
            &mut b,
            "coverage",
            &spec_view::items(&list),
            coverage,
        );
        if path == Q4KM {
            for (at, want) in FAIL_FIRST {
                spec_fail_first::fail_first(&mut o, &mut b, &read.spec, &read.tensors, at, want);
            }
        }
        let short: Vec<String> = (0..)
            .zip(&read.spec.layers)
            .filter(|(_, l)| !runtime::state::every_position(l))
            .map(|(i, _): (usize, _)| format!("layer {i}: its stores are windows alone"))
            .collect();
        spec_view::compare(
            &mut o,
            &mut b,
            "layers a prompt call runs at fewer than every position",
            &short,
            &[],
        );
        let err = model::placement::PlacementError::Unimplemented(list);
        let _ = writeln!(o, "as the engine refuses it: {err}");
    }
    println!("{o}");
    assert!(
        b.is_empty(),
        "{} pin(s) differ:\n  {}",
        b.len(),
        b.join("\n  ")
    );
}

/// The dense Qwen3.8-27B (`qwen35`, lmstudio's Q4_K_M): the same reader, no routed expert.
const DENSE_27B: &str = "/data/models/Qwen3.8-27B/Qwen3.8-27B-Q4_K_M.gguf";

// PIN(2026-10-19): the dense file's chat line, as the Qwen3.6 files' above: the family's bound
// parsers (`arch::qwen35moe::spec::chat`), the template's bytes this file's own.
// PIN(2026-10-20): the reasoning field prints its tags (`ReasoningFormat::ThinkSpan` carries
// them); the values are the same.
const CHAT_27B: &str = "chat pre qwen35 template bytes 8952 tools Some(QwenXml) reasoning Some(ThinkSpan { open: \"<think>\", close: \"</think>\" })";

/// The dense file's chat surface and what the coverage check lists for it: the family's markup
/// is bound, and no item is left (every tensor is Q4_K, Q6_K or F32, which Body35 serves). The
/// description's other lines are the Qwen3.8-27B's own and `qwen35_admission` prints them.
#[test]
#[ignore = "needs the Qwen3.8-27B file on the box (just gate-qwen35moe-meta)"]
fn hw_qwen35_dense_chat() {
    let mut o = String::new();
    let mut b = Vec::new();
    let split = Split::open(DENSE_27B).unwrap_or_else(|e| panic!("open {DENSE_27B}: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec of {DENSE_27B}: {e}"));
    let _ = writeln!(o, "file {DENSE_27B}");
    assert_eq!(read.spec.arch, model::arch::models::Arch::Qwen35);
    let chat: Vec<String> = spec_view::view(&read.spec)
        .into_iter()
        .filter(|l| l.starts_with("chat "))
        .collect();
    spec_view::compare(&mut o, &mut b, "chat", &chat, &[CHAT_27B]);
    let list = model::arch::coverage::check(&read.spec, &read.tensors);
    spec_view::compare(&mut o, &mut b, "coverage", &spec_view::items(&list), &[]);
    println!("{o}");
    assert!(
        b.is_empty(),
        "{} pin(s) differ:\n  {}",
        b.len(),
        b.join("\n  ")
    );
}

/// The dense file's in-file next-token layer: the 27B's `blk.64` is full attention with the
/// trunk's shapes, a dense SwiGLU block of the trunk's width and the join's four stems, which the
/// description carries in `mtp` as the layer the trunk's last attention block is. Headers only.
#[test]
#[ignore = "needs the Qwen3.8-27B file on the box (just gate-qwen35moe-meta)"]
fn hw_qwen35_dense_nextn_draft() {
    use model::arch::models::{Ffn, Mixer, MtpHeadNorm, MtpInput, MtpSource, OutGate, Residual};
    use model::arch::qwen35moe::mtp::{self, InFile};

    let split = Split::open(DENSE_27B).unwrap_or_else(|e| panic!("open {DENSE_27B}: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec of {DENSE_27B}: {e}"));
    let InFile::Draft(draft) = mtp::in_file(&split).unwrap_or_else(|e| panic!("in_file: {e}"))
    else {
        panic!("the 27B's tail is not a draft");
    };
    assert_eq!(read.spec.layers.len(), 64, "the trunk gained a layer");
    assert_eq!(read.spec.mtp.as_slice(), std::slice::from_ref(&draft.layer));
    assert!(matches!(draft.source, MtpSource::InFile { layer: 64 }));
    assert_eq!(draft.index, 64);
    assert_eq!(draft.input, MtpInput::HeadRow);
    assert_eq!(draft.head_norm, MtpHeadNorm::Rms);
    assert!(draft.hc.is_none());
    assert_eq!(draft.layer.residual, Residual::Plain);
    let Mixer::Gqa(g) = &draft.layer.mixer else {
        panic!("the 27B's tail mixer {:?}", draft.layer.mixer);
    };
    assert!(g.out_gate == OutGate::Packed && g.qk_norm && g.select.is_none());
    assert!(
        matches!(draft.layer.ffn, Ffn::Dense { ff: 17408, .. }),
        "the 27B's tail feed-forward {:?}",
        draft.layer.ffn
    );
    assert_eq!(
        draft.layer, read.spec.layers[63],
        "the draft layer is the trunk's last attention layer, shape for shape"
    );
    assert_eq!((draft.hidden, draft.vocab), (5120, 248_320));
    assert_eq!((g.heads, g.kv_heads, g.head_dim), (24, 4, 256));
    println!(
        "27B draft index {} mtp {}",
        draft.index,
        read.spec.mtp.len()
    );
}

/// The in-file next-token layer on the three headers this round describes.
/// A1 carries one shaped draft, A2 declares the layer and stores no tensor,
/// A4 has no key. Headers only.
const A1_UNSLOTH_MTP: &str =
    "/data/moved/models/qwen36-hf/unsloth-mtp/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf";
const A2_MINICPM: &str = "/data/models/MiniCPM-V-4.7-35B-A3B/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf";
const A4_Q4KM: &str = "/data/moved/models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf";

#[test]
#[ignore = "needs the Qwen3.6 and MiniCPM headers on the box (just gate-qwen35moe-meta)"]
fn hw_qwen35moe_nextn_draft() {
    use model::arch::models::{Ffn, Mixer, MtpHeadNorm, MtpInput, MtpSource, OutGate, Residual};
    use model::arch::qwen35moe::mtp::{self, InFile};

    let split = Split::open(A1_UNSLOTH_MTP).unwrap_or_else(|e| panic!("open A1: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec A1: {e}"));
    let InFile::Draft(draft) = mtp::in_file(&split).unwrap_or_else(|e| panic!("draft A1: {e}"))
    else {
        panic!("A1 is not a draft");
    };
    assert_eq!(read.spec.layers.len(), 40, "the trunk gained a layer");
    assert_eq!(read.spec.mtp.len(), 1);
    assert_eq!(read.spec.mtp[0], draft.layer);
    assert!(matches!(draft.source, MtpSource::InFile { layer: 40 }));
    assert_eq!(draft.index, 40);
    assert_eq!(draft.input, MtpInput::HeadRow);
    assert_eq!(draft.head_norm, MtpHeadNorm::Rms);
    assert!(draft.hc.is_none());
    assert_eq!(draft.layer.residual, Residual::Plain);
    let Mixer::Gqa(g) = &draft.layer.mixer else {
        panic!("A1 mixer {:?}", draft.layer.mixer);
    };
    assert!(g.out_gate == OutGate::Packed && g.qk_norm && g.select.is_none());
    let Ffn::Moe(moe) = &draft.layer.ffn else {
        panic!("A1 feed-forward {:?}", draft.layer.ffn);
    };
    assert!(moe.shared.is_some_and(|s| s.sigmoid_gate));
    assert_eq!(draft.layer, read.spec.layers[39]);
    assert_eq!(mtp::EH_JOIN, ["e", "h"]);
    assert_eq!((draft.hidden, g.kv_heads, g.head_dim), (2048, 2, 256));
    // PIN(2026-10-14): card-byte assertions removed with the unused in_file_card_bytes API.
    println!("A1 draft index {} mtp {}", draft.index, read.spec.mtp.len());

    let split = Split::open(A2_MINICPM).unwrap_or_else(|e| panic!("open A2: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec A2: {e}"));
    assert!(read.spec.mtp.is_empty(), "A2 drafted");
    assert_eq!(read.spec.layers.len(), 40);
    match mtp::in_file(&split).unwrap_or_else(|e| panic!("A2: {e}")) {
        InFile::Stripped { reason } => {
            assert!(reason.contains("stripped next-token layer"), "{reason}");
            assert!(
                read.defaults.iter().any(|d| d == &reason),
                "{:?}",
                read.defaults
            );
            println!("A2 {reason}");
        }
        other => panic!("A2 {other:?}"),
    }

    let split = Split::open(A4_Q4KM).unwrap_or_else(|e| panic!("open A4: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("spec A4: {e}"));
    assert!(read.spec.mtp.is_empty(), "A4 drafted");
    assert_eq!(read.spec.layers.len(), 40);
    assert!(matches!(
        mtp::in_file(&split).unwrap_or_else(|e| panic!("A4: {e}")),
        InFile::Absent
    ));
    println!("A4 mtp {}", read.spec.mtp.len());
}
