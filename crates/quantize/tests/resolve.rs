mod common;

use std::borrow::Cow;
use std::path::Path;

use common::{Rng, SetTensor, f32_bytes, scratch, write_gguf, write_imatrix};
use gguf::Value;
use gguf::quant::GgmlType;
use quantize::Result;
use quantize::cli::{Parsed, parse};
use quantize::resolve::{Ftype, Model, Options, TensorRef, layer_of, resolve};
use quantize::rules::Rules;

const M8: Model = Model {
    arch: "kimi-k3",
    n_layer_all: 8,
    n_expert: 8,
};
const M64: Model = Model {
    arch: "kimi-k3",
    n_layer_all: 8,
    n_expert: 64,
};
/// DeepSeek-V4.1's counts: 43 blocks, so ggml's Q3_K_M `ffn_down` takes Q5_K for blocks 0 and 1 (`43 / 16`).
const M43: Model = Model {
    arch: "deepseek41",
    n_layer_all: 43,
    n_expert: 256,
};

fn opts(ftype: Ftype) -> Options {
    Options {
        ftype,
        output_tensor_type: None,
        token_embedding_type: None,
    }
}

fn run(
    names: &[(&str, &[u64], GgmlType)],
    rules: &str,
    m: &Model,
    o: &Options,
) -> Result<Vec<GgmlType>> {
    let refs: Vec<TensorRef<'_>> = names
        .iter()
        .map(|&(name, dims, ty)| TensorRef { name, dims, ty })
        .collect();
    resolve(&refs, &Rules::parse(rules).unwrap(), m, o)
}

const D: &[u64] = &[512, 256];
const B: GgmlType = GgmlType::BF16;

#[test]
fn the_eight_expert_model_bumps_attention_and_the_early_ffn_down() {
    let t = run(
        &[
            ("token_embd.weight", D, B),
            ("blk.0.attn_k.weight", D, B),
            ("blk.0.attn_v.weight", D, B),
            ("blk.0.attn_q.weight", D, B),
            ("blk.0.attn_output.weight", D, B),
            ("blk.0.ffn_down.weight", D, B),
            ("blk.4.ffn_down.weight", D, B),
            ("blk.0.ffn_up.weight", D, B),
            ("blk.0.attn_norm.weight", &[512], GgmlType::F32),
            ("output.weight", D, B),
        ],
        "",
        &M8,
        &opts(Ftype::Q4KM),
    )
    .unwrap();
    use GgmlType::*;
    // token_embd is tied to nothing here (output.weight exists): the default; attn_k and attn_v go to Q8_0 at
    // eight experts; attn_output to Q5_K; ffn_down of layer 0 (< 8/8) to Q6_K and of layer 4 stays Q4_K.
    assert_eq!(
        t,
        [Q4_K, Q8_0, Q8_0, Q4_K, Q5_K, Q6_K, Q4_K, Q4_K, F32, Q6_K]
    );
}

#[test]
fn flags_and_rules_win_and_a_ruled_tensor_leaves_the_counters_alone() {
    let o = Options {
        ftype: Ftype::Q5KM,
        output_tensor_type: Some(GgmlType::Q6_K),
        token_embedding_type: Some(GgmlType::Q4_K),
    };
    let names = [
        ("token_embd.weight", D, B),
        ("output.weight", D, B),
        ("blk.0.attn_v.weight", D, B),
        ("blk.1.attn_v.weight", D, B),
        ("blk.2.attn_v.weight", D, B),
    ];
    let t = run(&names, "", &M64, &o).unwrap();
    // three attn_v tensors, n_attention_wv = 3: use_more_bits(0, 3) holds (0 < 3/8 is false, 0 >= 21/8=2 false,
    // (0-0)%3 == 2 false): none of the first, so Q5_K for all but where (i-0)%3 == 2: the third is Q6_K.
    assert_eq!(
        t,
        [
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::Q5_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K
        ]
    );
    // a rule on the first attn_v leaves i_attention_wv at 0 for the next: it is now the first the logic types
    let t = run(&names, "blk\\.0\\.attn_v\\.weight=q8_0", &M64, &o).unwrap();
    assert_eq!(t[2], GgmlType::Q8_0);
    assert_eq!(t[3], GgmlType::Q5_K);
    assert_eq!(
        t[4],
        GgmlType::Q5_K,
        "the counter did not move for the ruled tensor"
    );
}

#[test]
fn what_the_port_does_not_write_is_refused_by_name() {
    // IQ1_S's first eighth of ffn_down is Q2_K unless a rule names it
    let names = [("blk.0.ffn_down.weight", D, B)];
    let e = run(&names, "", &M64, &opts(Ftype::Iq1S)).unwrap_err();
    assert!(
        e.to_string().contains("blk.0.ffn_down.weight") && e.to_string().contains("Q2_K"),
        "{e}"
    );
    assert_eq!(
        run(&names, "ffn_down=iq1_s", &M64, &opts(Ftype::Iq1S)).unwrap(),
        [GgmlType::IQ1_S]
    );
    // a row that is not a whole number of blocks
    let odd = [("blk.0.attn_q.weight", &[300u64, 4][..], B)];
    let e = run(&odd, "", &M64, &opts(Ftype::Q4KM)).unwrap_err();
    assert!(e.to_string().contains("300"), "{e}");
    // a rule type the port does not write
    assert!(Rules::parse("x=q2_k").is_ok());
    assert!(run(&names, "blk=q2_k", &M64, &opts(Ftype::Q4KM)).is_err());
    // a layer the counters cannot place
    let bad = [("blk.9.ffn_down.weight", D, B)];
    let e = run(&bad, "", &M64, &opts(Ftype::Q4KM)).unwrap_err();
    assert!(e.to_string().contains("Bad layer 9"), "{e}");
}

#[test]
fn a_rule_naming_q3_k_types_the_stacks_and_a_row_off_its_blocks_is_refused() {
    let stack: &[u64] = &[512, 4, 8];
    let names = [
        ("blk.0.ffn_gate_exps.weight", stack, B),
        ("blk.0.ffn_up_exps.weight", stack, B),
        ("blk.0.ffn_down_exps.weight", stack, B),
    ];
    let t = run(
        &names,
        "ffn_(gate|up)_exps=q3_k ffn_down_exps=q4_k",
        &M64,
        &opts(Ftype::Q4KM),
    )
    .unwrap();
    assert_eq!(t, [GgmlType::Q3_K, GgmlType::Q3_K, GgmlType::Q4_K]);
    let odd = [("blk.0.ffn_gate_exps.weight", &[300u64, 4, 8][..], B)];
    let e = run(&odd, "ffn_gate_exps=q3_k", &M64, &opts(Ftype::Q4KM)).unwrap_err();
    assert!(
        e.to_string().contains("300") && e.to_string().contains("Q3_K"),
        "{e}"
    );
}

#[test]
fn file_types_parse_and_carry_llama_ftype_ids() {
    for (s, id) in [
        ("q4_k_m", 15),
        ("Q5_K_M", 17),
        ("Q6_K", 18),
        ("q8_0", 7),
        ("q3_k_m", 12),
        ("iq2_xxs", 19),
        ("IQ1_S", 24),
    ] {
        assert_eq!(Ftype::parse(s).unwrap().id(), id, "{s}");
    }
    assert!(Ftype::parse("Q2_K").is_err());
}

#[test]
fn layers_are_read_from_the_name_as_sscanf_does() {
    assert_eq!(layer_of("blk.12.ffn_down.weight"), Some(12));
    assert_eq!(layer_of("blk.x.ffn_down.weight"), None);
    assert_eq!(layer_of("token_embd.weight"), None);
    assert_eq!(layer_of("blk.7weight"), None);
}

/// A set of one `general.architecture` and its block and expert counts.
struct Set(Vec<(String, gguf::Value)>);

impl quantize::source::Source for Set {
    fn label(&self) -> String {
        "set".into()
    }
    fn keys(&self) -> &[(String, gguf::Value)] {
        &self.0
    }
    fn shard_count(&self) -> usize {
        1
    }
    fn tensors(&self) -> Vec<(usize, gguf::TensorInfo)> {
        vec![]
    }
    fn read(&self, _name: &str, _bytes: std::ops::Range<u64>) -> quantize::Result<Cow<'_, [u8]>> {
        Err(quantize::Error::Refused(
            "no tensor data in this test".into(),
        ))
    }
}

/// [`Model::read`]: each row of the architecture table reads its set's block and expert counts
/// under its own word, and an architecture no row names is refused naming the rows. Mutant (red
/// at the refusal): the `exaone-moe` row out of the table.
#[test]
fn the_architecture_rows_read_their_sets_and_refuse_another() {
    let set = |arch: &str| {
        Set(vec![
            (
                gguf::GENERAL_ARCHITECTURE.to_string(),
                gguf::Value::String(arch.into()),
            ),
            (format!("{arch}.block_count"), gguf::Value::U32(79)),
            (format!("{arch}.expert_count"), gguf::Value::U32(256)),
        ])
    };
    for arch in [
        "kimi-k3",
        "exaone-moe",
        "deepseek41",
        "ernie5_5",
        "qwen4exp",
        "ergo",
        "glm_loop",
        "hy_v4_flash",
        "bailingmoe3",
    ] {
        let m = Model::read(&set(arch)).unwrap();
        assert_eq!(
            (m.arch, m.n_layer_all, m.n_expert),
            (arch, 79, 256),
            "{arch}"
        );
    }
    let e = Model::read(&set("flint")).unwrap_err().to_string();
    assert!(
        e.contains("\"flint\"")
            && e.contains("kimi-k3")
            && e.contains("exaone-moe")
            && e.contains("deepseek41")
            && e.contains("ernie5_5")
            && e.contains("qwen4exp")
            && e.contains("ergo")
            && e.contains("glm_loop")
            && e.contains("hy_v4_flash")
            && e.contains("bailingmoe3"),
        "{e}"
    );
}

/// A glm_loop set: the latent attention's and the indexer's projections take the file type, the
/// routers, the correction bias, the index key's norm and the one-row damp gates keep theirs, and
/// the per-head latent matrices take Q8_0 under every file type. A rule that types `attn_k_b`, 192
/// columns, in super-blocks is refused by name and another architecture's is refused as ever; a rule
/// that names a type the body does not read the matrix in, one its columns hold included, is refused in
/// the plan by tensor name, since the body would refuse the written file at load, and one that names a
/// type it reads `attn_v_b` in is taken. The all-Q3_K file is the Q4_K_M trunk under one rule. Mutants
/// (red at every file type): either row of `ARCH_TYPED` out; (red at the named types) the refusal of a
/// rule's type out.
#[test]
fn a_glm_loop_set_types_its_per_head_latent_matrices_q8_0() {
    use GgmlType::*;
    let m = Model {
        arch: "glm_loop",
        n_layer_all: 79,
        n_expert: 256,
    };
    let gate = "loop_gate.0.weight";
    let tensors: Vec<(&str, &[u64], GgmlType)> = vec![
        ("token_embd.weight", &[6144, 154_880], BF16),
        ("output.weight", &[6144, 154_880], BF16),
        (gate, &[6144, 1], F32),
        ("blk.6.attn_q_a.weight", &[6144, 2048], BF16),
        ("blk.6.attn_kv_a_mqa.weight", &[6144, 576], BF16),
        ("blk.6.attn_k_b.weight", &[192, 512, 64], BF16),
        ("blk.6.attn_v_b.weight", &[512, 256, 64], BF16),
        ("blk.6.attn_output.weight", &[16384, 6144], BF16),
        ("blk.6.indexer.attn_q_b.weight", &[2048, 4096], BF16),
        ("blk.6.indexer.k_norm.weight", &[128], F32),
        ("blk.6.ffn_gate_inp.weight", &[6144, 256], F32),
        ("blk.6.exp_probs_b.bias", &[256], F32),
        ("blk.6.ffn_gate_exps.weight", &[6144, 2048, 256], BF16),
        ("blk.6.ffn_down_exps.weight", &[2048, 6144, 256], BF16),
        ("blk.78.nextn.eh_proj.weight", &[12288, 6144], BF16),
    ];
    let got = run(&tensors, "", &m, &opts(Ftype::Q3KM)).unwrap();
    assert_eq!(
        got,
        [
            Q3_K, Q6_K, F32, Q3_K, Q3_K, Q8_0, Q8_0, Q4_K, Q3_K, F32, F32, F32, Q3_K, Q4_K, Q3_K
        ]
    );
    let rule = r"ffn_(down|gate|up)_exps\.weight$=q3_k";
    let got = run(&tensors, rule, &m, &opts(Ftype::Q4KM)).unwrap();
    assert_eq!(
        got,
        [
            Q4_K, Q6_K, F32, Q4_K, Q4_K, Q8_0, Q8_0, Q4_K, Q4_K, F32, F32, F32, Q3_K, Q3_K, Q4_K
        ]
    );
    let narrow = |arch: &'static str, rule: &str| {
        let m = Model { arch, ..m };
        run(&tensors[5..6], rule, &m, &opts(Ftype::Q4KM))
    };
    // The matrix a rule names a type for, and the type it names: `attn_v_b`'s 512 columns hold a
    // super-block, `attn_k_b`'s 192 hold the copied types alone.
    for (at, rule, name) in [
        (5, r"attn_k_b\.weight$=bf16", "blk.6.attn_k_b.weight"),
        (6, r"attn_v_b\.weight$=q3_k", "blk.6.attn_v_b.weight"),
        (6, r"attn_v_b\.weight$=f16", "blk.6.attn_v_b.weight"),
    ] {
        let e = run(&tensors[at..=at], rule, &m, &opts(Ftype::Q4KM))
            .expect_err(rule)
            .to_string();
        assert!(e.contains(name) && e.contains("Q8_0"), "{rule}: {e}");
    }
    // The type the body reads, named by a rule, is taken.
    let got = run(
        &tensors[5..=6],
        r"attn_[kv]_b\.weight$=q8_0",
        &m,
        &opts(Ftype::Q4KM),
    )
    .unwrap();
    assert_eq!(got, [Q8_0, Q8_0]);
    for (rule, want) in [("q6_k", Q6_K), ("iq2_xxs", IQ2_XXS)] {
        let rule = format!(r"attn_v_b\.weight$={rule}");
        let got = run(&tensors[6..=6], &rule, &m, &opts(Ftype::Q4KM)).unwrap();
        assert_eq!(got, [want], "{rule}");
    }
    for (arch, rule) in [("glm_loop", r"\.attn_.*=q4_k"), ("exaone-moe", "")] {
        let e = narrow(arch, rule).unwrap_err().to_string();
        assert!(e.contains("attn_k_b.weight: 192 columns"), "{arch}: {e}");
    }
}

/// Every tensor stem of a Ling 3.3 set (a delta layer 4, a latent one 7), as the folder's map makes
/// it, under the three rules files: the trunk Q4_K, the latent layer, the head and the narrow gates
/// Q8_0, the router and the indexer as the input holds them, the routed stacks by the file's mix. The
/// `ling33-cut-*` files are those over the fixture's layers. Every type is one the reader takes.
#[test]
fn the_ling33_rules_type_every_stem_as_the_body_reads_it() {
    use GgmlType::*;
    let m = Model {
        arch: "bailingmoe3",
        n_layer_all: 72,
        n_expert: 512,
    };
    let fp8 = FP8_B128;
    // The source type, and the type written: `None` is the routed stack's of the file.
    let rows: &[(&str, &[u64], GgmlType, Option<GgmlType>)] = &[
        ("token_embd.weight", &[4096, 157_184], BF16, Some(Q4_K)),
        ("output.weight", &[4096, 157_184], BF16, Some(Q8_0)),
        ("output_norm.weight", &[4096], F32, Some(F32)),
        ("blk.0.ffn_gate.weight", &[4096, 10_240], fp8, Some(Q4_K)),
        ("blk.0.ffn_down.weight", &[10_240, 4096], fp8, Some(Q4_K)),
        ("blk.4.attn_norm.weight", &[4096], F32, Some(F32)),
        ("blk.4.attn_q.weight", &[4096, 8192], fp8, Some(Q4_K)),
        ("blk.4.attn_k.weight", &[4096, 8192], fp8, Some(Q4_K)),
        ("blk.4.attn_v.weight", &[4096, 8192], fp8, Some(Q4_K)),
        (
            "blk.4.ssm_conv1d_q.weight",
            &[4, 1, 8192, 1],
            F32,
            Some(F32),
        ),
        ("blk.4.ssm_f_a.weight", &[4096, 8192], fp8, Some(Q4_K)),
        ("blk.4.ssm_g_a.weight", &[4096, 8192], fp8, Some(Q4_K)),
        ("blk.4.ssm_beta.weight", &[4096, 64], BF16, Some(Q8_0)),
        ("blk.4.ssm_a", &[1, 64], F32, Some(F32)),
        ("blk.4.ssm_dt.bias", &[8192], F32, Some(F32)),
        ("blk.4.ssm_norm.weight", &[128], F32, Some(F32)),
        ("blk.4.attn_output.weight", &[8192, 4096], fp8, Some(Q4_K)),
        ("blk.7.attn_q_a_norm.weight", &[1536], F32, Some(F32)),
        ("blk.7.attn_q_a.weight", &[4096, 1536], fp8, Some(Q8_0)),
        ("blk.7.attn_q_b.weight", &[1536, 12_288], fp8, Some(Q8_0)),
        ("blk.7.attn_kv_a_mqa.weight", &[4096, 576], fp8, Some(Q8_0)),
        ("blk.7.attn_k_b.weight", &[128, 512, 64], BF16, Some(Q8_0)),
        ("blk.7.attn_v_b.weight", &[512, 128, 64], BF16, Some(Q8_0)),
        ("blk.7.attn_gate.weight", &[4096, 64], BF16, Some(Q8_0)),
        ("blk.7.attn_output.weight", &[8192, 4096], fp8, Some(Q8_0)),
        (
            "blk.7.indexer.attn_q_b.weight",
            &[1536, 4096],
            F32,
            Some(F32),
        ),
        ("blk.7.indexer.attn_k.weight", &[4096, 128], F32, Some(F32)),
        ("blk.7.indexer.proj.weight", &[4096, 32], F32, Some(F32)),
        ("blk.7.indexer.k_norm.weight", &[128], F32, Some(F32)),
        (
            "blk.7.indexer_compressor_gate.weight",
            &[4096, 128],
            F32,
            Some(F32),
        ),
        (
            "blk.7.indexer_compressor_ape.weight",
            &[128, 4],
            F32,
            Some(F32),
        ),
        ("blk.7.ffn_gate_inp.weight", &[4096, 512], F32, Some(F32)),
        ("blk.7.exp_probs_b.bias", &[512], F32, Some(F32)),
        ("blk.7.ffn_gate_exps.weight", &[4096, 1280, 512], fp8, None),
        ("blk.7.ffn_up_exps.weight", &[4096, 1280, 512], fp8, None),
        ("blk.7.ffn_down_exps.weight", &[1280, 4096, 512], fp8, None),
        (
            "blk.7.ffn_gate_shexp.weight",
            &[4096, 1280],
            fp8,
            Some(Q4_K),
        ),
        (
            "blk.7.ffn_down_shexp.weight",
            &[1280, 4096],
            fp8,
            Some(Q4_K),
        ),
    ];
    for (what, rules, cut, [gate, up, down]) in [
        (
            "q3k",
            include_str!("../../../tools/quant-rules/ling33-q3k.rules"),
            include_str!("../../../tools/quant-rules/ling33-cut-q3k.rules"),
            [Q3_K; 3],
        ),
        (
            "iq3",
            include_str!("../../../tools/quant-rules/ling33-iq3.rules"),
            include_str!("../../../tools/quant-rules/ling33-cut-iq3.rules"),
            [IQ3_XXS; 3],
        ),
        (
            "iq2q3",
            include_str!("../../../tools/quant-rules/ling33-iq2q3.rules"),
            include_str!("../../../tools/quant-rules/ling33-cut-iq2q3.rules"),
            [IQ2_XXS, IQ2_XXS, Q3_K],
        ),
    ] {
        let tensors: Vec<_> = rows.iter().map(|r| (r.0, r.1, r.2)).collect();
        let got = run(&tensors, rules, &m, &opts(Ftype::Q4KM)).unwrap();
        for (&(name, _, _, want), got) in rows.iter().zip(got) {
            let want = want.unwrap_or(match name {
                "blk.7.ffn_gate_exps.weight" => gate,
                "blk.7.ffn_up_exps.weight" => up,
                _ => down,
            });
            assert_eq!(got, want, "{what}: {name}");
            let stem = name
                .strip_prefix("blk.")
                .map_or(name, |r| r.split_once('.').unwrap().1);
            let read = gguf::arch::bailingmoe3::allowed_types(stem).unwrap();
            assert!(read.contains(&got), "{what}: {name} is {got:?}");
        }
        // The fixture's latent layers are its blocks 3 and 5.
        assert_eq!(
            rules.replace("7|15|23|31|39|47|55|63|71", "3|5"),
            cut,
            "{what}"
        );
    }
    // The key matrix's 128 columns hold no super-block, and the body reads the value one in Q8_0 or a
    // K-quant: a rule of another type is refused by the tensor's name.
    for rule in [r"attn_k_b\.weight$=q4_k", r"attn_v_b\.weight$=iq2_xxs"] {
        let e = run(
            &[
                ("blk.7.attn_k_b.weight", &[128, 512, 64], BF16),
                ("blk.7.attn_v_b.weight", &[512, 128, 64], BF16),
            ],
            rule,
            &m,
            &opts(Ftype::Q4KM),
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains(&rule[..8]), "{rule}: {e}");
    }
}

/// A hy_v4_flash set: the mixes, the engram site's gate, bias and scales, the n-gram table, the
/// router, the indexer's head weights and its pooled compressor keep their type, `engram_kv` and every
/// other dense projection takes the file type, and the per-head latent matrices take Q8_0 under every
/// file type; a rule moves the big dense stems alone, and one that names another type for `attn_v_b`
/// or `attn_k_b` is refused by tensor name. Mutants (each red here): a row of `ARCH_KEPT` out, a row of
/// `ARCH_TYPED` out, the refusal of a rule's type out.
#[test]
fn a_hy_v4_flash_set_keeps_its_mixes_and_types_its_per_head_latent_matrices_q8_0() {
    use GgmlType::*;
    let m = Model {
        arch: "hy_v4_flash",
        n_layer_all: 42,
        n_expert: 512,
    };
    let kept: Vec<(&str, &[u64], GgmlType)> = vec![
        ("output_hc_fn.weight", &[12288, 4], F32),
        ("blk.1.hc_attn_fn.weight", &[12288, 8], F32),
        ("blk.1.engram_gate.weight", &[3072, 4], F32),
        ("blk.1.engram_hc_scale.weight", &[3072, 4], F32),
        ("blk.1.engram_kv_b.weight", &[3072, 5], F32),
        ("blk.1.engram_lookup_norm.weight", &[96, 16], F32),
        ("blk.1.indexer.proj.weight", &[3072, 16], F32),
        ("blk.1.indexer_compressor_ape.weight", &[128, 4], F32),
        ("blk.1.indexer_compressor_gate.weight", &[128, 128], F32),
        ("blk.1.indexer_compressor_value.weight", &[128, 128], F32),
        ("blk.1.ffn_gate_inp.weight", &[3072, 512], F32),
        ("blk.1.attn_sinks.weight", &[32], F32),
        ("blk.1.exp_probs_b.bias", &[512], F32),
        ("per_layer_token_embd.weight", &[96, 660_006_416], IQ4_NL),
    ];
    for ftype in [Ftype::Q4KM, Ftype::Q8_0] {
        let got = run(&kept, "", &m, &opts(ftype)).unwrap();
        let want: Vec<GgmlType> = kept.iter().map(|t| t.2).collect();
        assert_eq!(got, want, "{ftype:?}");
    }
    let moved: Vec<(&str, &[u64], GgmlType)> = vec![
        ("output.weight", &[3072, 120_832], BF16),
        ("blk.5.attn_gate.weight", &[3072, 8192], Q8_0),
        ("blk.5.attn_k_b.weight", &[192, 512, 32], Q8_0),
        ("blk.5.attn_kv_a_mqa.weight", &[3072, 576], Q8_0),
        ("blk.5.attn_output.weight", &[8192, 3072], Q8_0),
        ("blk.5.attn_q_b.weight", &[1024, 8192], Q8_0),
        ("blk.5.attn_v_b.weight", &[512, 256, 32], Q8_0),
        ("blk.11.engram_kv.weight", &[1536, 15360], Q8_0),
        ("blk.5.ffn_routed_down.weight", &[3072, 1536], Q8_0),
        ("blk.5.ffn_routed_up.weight", &[1536, 3072], Q8_0),
        ("blk.5.ffn_gate_exps.weight", &[1536, 1536, 512], Q4_K),
    ];
    assert_eq!(
        run(&moved, "", &m, &opts(Ftype::Q5KM)).unwrap(),
        [
            Q6_K, Q5_K, Q8_0, Q5_K, Q5_K, Q5_K, Q8_0, Q5_K, Q5_K, Q5_K, Q5_K
        ]
    );
    let rules = "^output\\.=bf16 exps=q4_k attn_(gate|output|q_b)\\.weight$=q6_k";
    assert_eq!(
        run(&moved, rules, &m, &opts(Ftype::Q8_0)).unwrap(),
        [
            BF16, Q6_K, Q8_0, Q8_0, Q6_K, Q6_K, Q8_0, Q8_0, Q8_0, Q8_0, Q4_K
        ]
    );
    for (at, rule, name) in [
        (2, r"attn_k_b\.weight$=bf16", "blk.5.attn_k_b.weight"),
        (6, r"attn_v_b\.weight$=q6_k", "blk.5.attn_v_b.weight"),
    ] {
        let e = run(&moved[at..=at], rule, &m, &opts(Ftype::Q8_0))
            .expect_err(rule)
            .to_string();
        assert!(e.contains(name) && e.contains("Q8_0"), "{rule}: {e}");
    }
}

/// The rules of bloomery's own Hy4.1-flash file, read from the tree, on a layer of each kind: `attn_gate`
/// and the experts Q4_K, the other dense projections Q5_K, the head Q6_K, and Q8_0 for everything the
/// rules do not name, the index's query projection among it. Mutant: the rules' `^blk` anchor out (the
/// index's `attn_q_b` goes to Q5_K), or a stem out of the second rule.
#[test]
fn the_hy41_fast_rules_type_the_dense_part_and_the_experts() {
    use GgmlType::*;
    let m = Model {
        arch: "hy_v4_flash",
        n_layer_all: 42,
        n_expert: 512,
    };
    let set: Vec<(&str, &[u64], GgmlType, GgmlType)> = vec![
        ("token_embd.weight", &[3072, 120_832], BF16, Q8_0),
        ("output.weight", &[3072, 120_832], BF16, Q6_K),
        ("blk.0.ffn_gate.weight", &[3072, 12_288], BF16, Q5_K),
        ("blk.0.ffn_down.weight", &[12_288, 3072], BF16, Q5_K),
        ("blk.5.attn_gate.weight", &[3072, 8192], BF16, Q4_K),
        ("blk.5.attn_output.weight", &[8192, 3072], BF16, Q5_K),
        ("blk.5.attn_q_a.weight", &[3072, 1024], BF16, Q5_K),
        ("blk.5.attn_q_b.weight", &[1024, 8192], BF16, Q5_K),
        ("blk.5.attn_kv_a_mqa.weight", &[3072, 576], BF16, Q5_K),
        ("blk.5.attn_k_b.weight", &[192, 512, 32], BF16, Q8_0),
        ("blk.5.attn_v_b.weight", &[512, 256, 32], BF16, Q8_0),
        ("blk.5.indexer.attn_q_b.weight", &[1024, 2048], BF16, Q8_0),
        ("blk.5.indexer.attn_k.weight", &[3072, 128], BF16, Q8_0),
        ("blk.11.engram_kv.weight", &[1536, 15_360], BF16, Q8_0),
        ("blk.5.ffn_routed_down.weight", &[3072, 1536], BF16, Q5_K),
        ("blk.5.ffn_routed_up.weight", &[1536, 3072], BF16, Q5_K),
        ("blk.5.ffn_gate_shexp.weight", &[3072, 3072], BF16, Q5_K),
        ("blk.5.ffn_down_shexp.weight", &[3072, 3072], BF16, Q5_K),
        ("blk.5.ffn_gate_exps.weight", &[1536, 1536, 512], BF16, Q4_K),
        ("blk.5.ffn_up_exps.weight", &[1536, 1536, 512], BF16, Q4_K),
        ("blk.5.ffn_down_exps.weight", &[1536, 1536, 512], BF16, Q4_K),
        ("blk.5.ffn_gate_inp.weight", &[3072, 512], F32, F32),
    ];
    let given: Vec<(&str, &[u64], GgmlType)> = set.iter().map(|t| (t.0, t.1, t.2)).collect();
    let rules = include_str!("../../../tools/quant-rules/hy41-flash-fast.rules");
    let got = run(&given, rules, &m, &opts(Ftype::Q8_0)).unwrap();
    for (t, ty) in set.iter().zip(got) {
        assert_eq!(ty, t.3, "{}", t.0);
    }
}

/// The stricter Hy4.1-flash rules (`tools/quant-rules/hy41-flash-strict.rules`, file type Q8_0) over
/// the checkpoint's BF16 matrices: the gate, the attention output, `attn_q_b` and the shared experts
/// Q6_K; the down stacks of the twelve layers the file names Q6_K, every other routed stack Q4_K; the
/// head and every other matrix the file type, layer 0's own feed-forward and the index with them.
/// Mutants (red): the down stacks' rule after the general one (`blk.20.ffn_down_exps` Q4_K); a layer
/// number out of the list (`blk.38.ffn_down_exps` Q4_K).
#[test]
fn the_hy41_strict_rules_widen_twelve_down_stacks_and_the_large_dense_stems() {
    use GgmlType::*;
    let m = Model {
        arch: "hy_v4_flash",
        n_layer_all: 42,
        n_expert: 512,
    };
    let wide = [20, 23, 24, 25, 26, 27, 31, 33, 34, 35, 36, 38];
    let mut set: Vec<(String, Vec<u64>, GgmlType)> = vec![
        ("token_embd.weight".into(), vec![3072, 120_832], Q8_0),
        ("output.weight".into(), vec![3072, 120_832], Q8_0),
        ("blk.0.ffn_gate.weight".into(), vec![3072, 12_288], Q8_0),
        ("blk.0.ffn_down.weight".into(), vec![12_288, 3072], Q8_0),
        ("blk.5.attn_gate.weight".into(), vec![3072, 8192], Q6_K),
        ("blk.5.attn_output.weight".into(), vec![8192, 3072], Q6_K),
        ("blk.5.attn_q_b.weight".into(), vec![1024, 8192], Q6_K),
        ("blk.5.attn_q_a.weight".into(), vec![3072, 1024], Q8_0),
        ("blk.5.attn_kv_a_mqa.weight".into(), vec![3072, 576], Q8_0),
        (
            "blk.5.indexer.attn_q_b.weight".into(),
            vec![1024, 2048],
            Q8_0,
        ),
        (
            "blk.5.ffn_routed_down.weight".into(),
            vec![3072, 1536],
            Q8_0,
        ),
        ("blk.5.ffn_gate_shexp.weight".into(), vec![3072, 3072], Q6_K),
        ("blk.5.ffn_down_shexp.weight".into(), vec![3072, 3072], Q6_K),
    ];
    for il in 1..42 {
        for part in ["gate", "up", "down"] {
            let ty = if part == "down" && wide.contains(&il) {
                Q6_K
            } else {
                Q4_K
            };
            let name = format!("blk.{il}.ffn_{part}_exps.weight");
            set.push((name, vec![1536, 1536, 512], ty));
        }
    }
    let given: Vec<(&str, &[u64], GgmlType)> = set.iter().map(|t| (&*t.0, &*t.1, BF16)).collect();
    let rules = include_str!("../../../tools/quant-rules/hy41-flash-strict.rules");
    let got = run(&given, rules, &m, &opts(Ftype::Q8_0)).unwrap();
    for (t, ty) in set.iter().zip(got) {
        assert_eq!(ty, t.2, "{}", t.0);
    }
}

/// An ergo set under Q8_0 with llama-quantize's rule that keeps the routed stacks
/// (`ffn_(up|down)_exps\.weight$=mxfp4`, Amazon Ergo's released experts): the stacks stay MXFP4; the
/// attention, the head, the embedding, the dense block's and the shared experts' projections take the
/// file type; the router, the correction bias, every norm and the two one-dimensional residual scales
/// keep their type, as no row of `llama-quant.cpp` names the architecture and its arch-free rules
/// leave them. Without the rule the stacks take the file type; under IQ1_S the fused query, key
/// and value projection takes Q4_K, the output projection IQ2_XXS, and the embedding and the head
/// the types their flags name. Mutant (red at `blk.1.ffn_up_exps.weight` under the rule): the rule
/// dropped from the file; (red at `blk.0.attn_resid_scale.weight`) the scale typed.
#[test]
fn an_ergo_set_keeps_its_stacks_under_the_rule_and_the_rest_takes_the_file_type() {
    use GgmlType::*;
    let m = Model {
        arch: "ergo",
        n_layer_all: 4,
        n_expert: 256,
    };
    let (qkv, up, down) = (
        &[512u64, 640][..],
        &[512u64, 256, 8][..],
        &[256u64, 512, 8][..],
    );
    let (mat, wide, vec, rows) = (
        &[512u64, 512][..],
        &[512u64, 1024][..],
        &[512u64][..],
        &[512u64, 256][..],
    );
    let tensors: Vec<(&str, &[u64], GgmlType)> = vec![
        ("token_embd.weight", &[512, 64], F32),
        ("output.weight", &[512, 64], BF16),
        ("output_norm.weight", vec, F32),
        ("blk.0.attn_qkv.weight", qkv, BF16),
        ("blk.0.attn_output.weight", mat, BF16),
        ("blk.0.attn_norm.weight", vec, F32),
        ("blk.0.attn_resid_scale.weight", vec, F32),
        ("blk.0.ffn_resid_scale.weight", vec, F32),
        ("blk.0.ffn_up.weight", wide, BF16),
        ("blk.0.ffn_down.weight", &[1024, 512], BF16),
        ("blk.1.attn_qkv.weight", qkv, BF16),
        ("blk.1.ffn_gate_inp.weight", rows, F32),
        ("blk.1.exp_probs_b.bias", &[256], F32),
        ("blk.1.ffn_up_exps.weight", up, MXFP4),
        ("blk.1.ffn_down_exps.weight", down, MXFP4),
        ("blk.1.ffn_post_exp_norm.weight", rows, F32),
        ("blk.1.ffn_up_shexp.weight", mat, BF16),
        ("blk.1.ffn_down_shexp.weight", mat, BF16),
        ("blk.1.ffn_post_shexp_norm.weight", vec, F32),
    ];
    let rule = r"ffn_(up|down)_exps\.weight$=mxfp4";
    let got = run(&tensors, rule, &m, &opts(Ftype::Q8_0)).unwrap();
    assert_eq!(
        got,
        [
            Q8_0, Q8_0, F32, Q8_0, Q8_0, F32, F32, F32, Q8_0, Q8_0, Q8_0, F32, F32, MXFP4, MXFP4,
            F32, Q8_0, Q8_0, F32
        ]
    );
    let got = run(&tensors, "", &m, &opts(Ftype::Q8_0)).unwrap();
    assert_eq!((got[13], got[14]), (Q8_0, Q8_0));
    let iq = Options {
        ftype: Ftype::Iq1S,
        output_tensor_type: Some(Q6_K),
        token_embedding_type: Some(Q8_0),
    };
    let got = run(&tensors, rule, &m, &iq).unwrap();
    assert_eq!(
        got,
        [
            Q8_0, Q6_K, F32, Q4_K, IQ2_XXS, F32, F32, F32, IQ1_S, IQ1_S, Q4_K, F32, F32, MXFP4,
            MXFP4, F32, IQ1_S, IQ1_S, F32
        ]
    );
}

/// An ernie5_5 set under Q8_0, no rules: the FP8 128-block projections take the file type (the
/// indexer's query projection with them), and the rows keyed to the architecture keep every
/// tensor the reader holds in one stored type as the folder load makes it: the embedding, the
/// head, the two routers and the compressor's matrices BF16, the routed stacks MXFP4, the mixers,
/// the head mix, the position table and the indexer's matrices as converted. Mutant (red at the
/// `blk.1.ffn_gate_inp_1.weight` row): a fragment out of the row, or `indexer.` whole.
#[test]
fn an_ernie5_5_set_keeps_its_stored_types_and_takes_the_file_type_for_its_fp8_projections() {
    use GgmlType::*;
    let m = Model {
        arch: "ernie5_5",
        n_layer_all: 3,
        n_expert: 512,
    };
    let f8 = &[2048u64, 64][..];
    let mx = &[2048u64, 2048, 512][..];
    let names = [
        ("token_embd.weight", D, B),
        ("output.weight", D, B),
        ("output_hc_fn.weight", D, F32),
        ("output_hc_base.weight", &[4][..], F32),
        ("output_multimax_ranges.weight", &[4][..], F32),
        ("blk.0.attn_norm.weight", &[4096][..], F32),
        ("blk.0.hc_attn_fn.weight", D, F32),
        ("blk.0.hc_attn_scale.weight", &[3][..], F32),
        ("blk.0.attn_vha_u.weight", D, F32),
        ("blk.0.attn_compressor_ape.weight", D, F32),
        ("blk.0.attn_compressor_kv.weight", D, B),
        ("blk.0.attn_compressor_gate.weight", D, B),
        ("blk.0.attn_q_b.weight", f8, FP8_B128),
        ("blk.0.attn_output_a.weight", f8, FP8_B128),
        ("blk.0.ffn_gate.weight", f8, FP8_B128),
        ("blk.1.ffn_gate_inp.weight", D, B),
        ("blk.1.ffn_gate_inp_1.weight", D, B),
        ("blk.1.exp_probs_b.bias", &[512][..], F32),
        ("blk.1.ffn_gate_exps.weight", mx, MXFP4),
        ("blk.1.ffn_up_exps.weight", mx, MXFP4),
        ("blk.1.ffn_down_exps.weight", mx, MXFP4),
        ("blk.1.ffn_routed_down.weight", f8, FP8_B128),
        ("blk.1.ffn_gate_shexp.weight", f8, FP8_B128),
        ("blk.2.indexer.attn_q_b.weight", f8, FP8_B128),
        ("blk.2.indexer.attn_k.weight", D, B),
        ("blk.2.indexer.proj.weight", D, B),
        ("blk.2.indexer.k_norm.weight", &[128][..], F32),
        ("blk.2.indexer.k_norm.bias", &[128][..], F32),
        ("blk.2.attn_kv_b.weight", f8, FP8_B128),
    ];
    assert_eq!(
        run(&names, "", &m, &opts(Ftype::Q8_0)).unwrap(),
        [
            B, B, F32, F32, F32, F32, F32, F32, F32, F32, B, B, Q8_0, Q8_0, Q8_0, B, B, F32, MXFP4,
            MXFP4, MXFP4, Q8_0, Q8_0, Q8_0, B, B, F32, F32, Q8_0
        ]
    );
}

/// A flag or a rule may name a type the quantizer copies: a tensor already in it is typed as it
/// is, and a type no row of the table has is refused naming what the quantizer writes and copies.
#[test]
fn a_copied_type_names_a_tensor_already_in_it() {
    use GgmlType::*;
    for (s, ty) in [
        ("f16", F16),
        ("bf16", B),
        ("mxfp4", MXFP4),
        ("FP8_B128", FP8_B128),
        ("iq4_nl", IQ4_NL),
    ] {
        assert_eq!(quantize::resolve::parse_type(s).unwrap(), ty, "{s}");
    }
    let e = quantize::resolve::parse_type("q2_k")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("copies F16, BF16, MXFP4, FP8_B128 and IQ4_NL"),
        "{e}"
    );
    // A rule naming a stored type keeps the tensor that is in it: the FP8 projection stays FP8_B128
    // where the file type alone would write it Q8_0 (the plan refuses the rule for a tensor of
    // another type: no writer converts to a copied type).
    let f8 = ("blk.0.attn_q_b.weight", &[2048u64, 64][..], FP8_B128);
    let bf = ("blk.0.attn_kv.weight", &[2048u64, 64][..], B);
    let m = Model {
        arch: "ernie5_5",
        n_layer_all: 3,
        n_expert: 512,
    };
    assert_eq!(
        run(
            &[f8, bf],
            "attn_q_b=fp8_b128 attn_kv=bf16",
            &m,
            &opts(Ftype::Q8_0)
        )
        .unwrap(),
        [FP8_B128, B]
    );
}

/// A K-EXAONE set at the file's counts types as llama-quantize's driver types it under Q4_K_M:
/// the untied `output` at Q6_K and `token_embd` at the default; `attn_v` by its counter's
/// `use_more_bits` (the third of three at Q6_K), the routed and shared `ffn_down` by the layer
/// their names spell (`blk.62` — (62 − 9) % 3 == 2 — at Q6_K, `blk.10` at the default), the rest
/// of the FFN and attention at the default; and `tensor_allows_quantization` keeps the router's
/// tables F32: `exp_probs_b.bias` fails the `weight` ending, the gate and the norms the norm and
/// gate rules, while the next-token block (`blk.78`, its `nextn.eh_proj` at the default — the
/// Q8_0 floor of that name is glm5-next's alone) types like any block. Mutant (red at the
/// `blk.10` row): the layer read from the counter where the name's layer belongs.
#[test]
fn an_exaone_moe_set_types_as_llama_quantize_types_it() {
    use GgmlType::*;
    let m = Model {
        arch: "exaone-moe",
        n_layer_all: 79,
        n_expert: 256,
    };
    let names = [
        ("token_embd.weight", D, B),
        ("output.weight", D, B),
        ("blk.2.attn_v.weight", D, B),
        ("blk.70.attn_v.weight", D, B),
        ("blk.78.attn_v.weight", D, B),
        ("blk.2.attn_k.weight", D, B),
        ("blk.2.attn_q.weight", D, B),
        ("blk.2.attn_output.weight", D, B),
        ("blk.62.ffn_down_exps.weight", &[256, 512, 256][..], B),
        ("blk.10.ffn_down_exps.weight", &[256, 512, 256][..], B),
        ("blk.10.ffn_up_exps.weight", &[256, 512, 256][..], B),
        ("blk.10.ffn_gate_exps.weight", &[256, 512, 256][..], B),
        ("blk.10.ffn_down_shexp.weight", D, B),
        ("blk.0.ffn_gate.weight", D, B),
        ("blk.78.nextn.eh_proj.weight", D, B),
        ("blk.2.ffn_gate_inp.weight", D, F32),
        ("blk.2.exp_probs_b.bias", &[256][..], F32),
        ("blk.78.nextn.enorm.weight", &[256][..], F32),
        ("blk.2.attn_norm.weight", &[256][..], F32),
    ];
    assert_eq!(
        run(&names, "", &m, &opts(Ftype::Q4KM)).unwrap(),
        [
            Q4_K, Q6_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q4_K, Q4_K,
            Q4_K, F32, F32, F32, F32
        ]
    );
    // An IQ type's attn_v at four experts or more takes the Q4_K branch the port carries.
    assert_eq!(
        run(
            &[("blk.2.attn_v.weight", D, B), ("output.weight", D, B)],
            "",
            &m,
            &opts(Ftype::Iq2Xxs)
        )
        .unwrap(),
        [Q4_K, Q5_K]
    );
}

/// ggml's Q3_K_M (`llama_tensor_get_type_impl`) over a non-eight-expert set: the first two `attn_v`-like tensors
/// by counter Q5_K and the rest Q4_K, `attn_output` Q4_K, `ffn_down` (routed and shared) Q5_K for the first
/// `n_layer / 16` blocks by the block the name spells and Q4_K after, `output` Q6_K and every other quantizable
/// tensor the default Q3_K. At eight experts `attn_v` is Q8_0 and `attn_output` Q5_K. Mutant (red at the
/// `blk.1` `attn_v`): the Q5_K bump read as `< 1` where ggml has `< 2`.
#[test]
fn the_q3_k_m_word_types_as_llama_quantize_types_it() {
    use GgmlType::*;
    let names = [
        ("token_embd.weight", D, B),
        ("output.weight", D, B),
        ("blk.0.attn_v.weight", D, B),
        ("blk.1.attn_v.weight", D, B),
        ("blk.2.attn_kv_b.weight", D, B),
        ("blk.3.attn_v.weight", D, B),
        ("blk.0.attn_q.weight", D, B),
        ("blk.0.attn_output.weight", D, B),
        ("blk.0.ffn_down_exps.weight", &[256, 512, 64][..], B),
        ("blk.1.ffn_down_shexp.weight", D, B),
        ("blk.2.ffn_down_exps.weight", &[256, 512, 64][..], B),
        ("blk.42.ffn_down_shexp.weight", D, B),
        ("blk.0.ffn_gate_exps.weight", &[256, 512, 64][..], B),
        ("blk.0.ffn_up_shexp.weight", D, B),
        ("blk.0.ffn_gate_inp.weight", &[256, 64][..], F32),
        ("blk.0.attn_norm.weight", &[256][..], F32),
    ];
    let m = Model {
        arch: "deepseek41",
        n_layer_all: 43,
        n_expert: 64,
    };
    assert_eq!(
        run(&names, "", &m, &opts(Ftype::Q3KM)).unwrap(),
        [
            Q3_K, Q6_K, Q5_K, Q5_K, Q4_K, Q4_K, Q3_K, Q4_K, Q5_K, Q5_K, Q4_K, Q4_K, Q3_K, Q3_K,
            F32, F32
        ]
    );
    let eight = Model {
        arch: "deepseek41",
        n_layer_all: 43,
        n_expert: 8,
    };
    let t = run(&names[..8], "", &eight, &opts(Ftype::Q3KM)).unwrap();
    assert_eq!((t[2], t[3], t[7]), (Q8_0, Q8_0, Q5_K));
}

/// A DeepSeek-V4.1 set under Q3_K_M with no rule types as the `Q3_K_M` file does: the routed and shared `ffn_down`
/// of blocks 0 and 1 Q5_K and the other blocks' Q4_K, everything else quantizable Q3_K (the grouped
/// `attn_output_a` and `attn_output_b` included: neither is ggml's `attn_output` category), `output` Q6_K, and the
/// router, the engram gate and the two engram gain vectors keep their types.
#[test]
fn a_deepseek41_set_under_q3_k_m_types_as_the_q3_k_m_file_does() {
    use GgmlType::*;
    let routed: &[u64] = &[256, 512, 8];
    let names = [
        ("token_embd.weight", D, B),
        ("output.weight", D, B),
        ("per_layer_token_embd.weight", D, B),
        ("blk.0.attn_q_a.weight", D, B),
        ("blk.0.attn_q_b.weight", D, B),
        ("blk.0.attn_kv.weight", D, B),
        ("blk.0.attn_output_a.weight", D, B),
        ("blk.0.attn_output_b.weight", D, B),
        ("blk.0.ffn_gate_exps.weight", routed, B),
        ("blk.0.ffn_up_exps.weight", routed, B),
        ("blk.0.ffn_down_exps.weight", routed, B),
        ("blk.0.ffn_down_shexp.weight", D, B),
        ("blk.0.hc_attn_fn.weight", D, F32),
        ("blk.0.ffn_gate_inp.weight", &[256, 8][..], F32),
        ("blk.1.ffn_down_exps.weight", routed, B),
        ("blk.2.ffn_down_exps.weight", routed, B),
        ("blk.2.ffn_down_shexp.weight", D, B),
        ("blk.1.engram_kv.weight", D, B),
        ("blk.1.engram_gate.weight", D, F32),
        ("blk.1.engram_q.weight", D, B),
        ("blk.1.engram_k.weight", D, B),
        ("blk.42.ffn_down_exps.weight", routed, B),
    ];
    assert_eq!(
        run(&names, "", &M43, &opts(Ftype::Q3KM)).unwrap(),
        [
            Q3_K, Q6_K, Q3_K, Q3_K, Q3_K, Q3_K, Q3_K, Q3_K, Q3_K, Q3_K, Q5_K, Q5_K, Q3_K, F32,
            Q5_K, Q4_K, Q4_K, Q3_K, F32, B, B, Q4_K
        ]
    );
}

/// A Qwen4 (`qwen4exp`) set at the released file's counts (41 blocks, 256 experts) under Q4_K_M with no rule: no
/// line of `llama-quant.cpp` keys to the architecture, so the arch-free checks and the standard logic type it.
/// `attn_qkv_gate` is attn_v-like (the second of two attn_v-like tensors takes `use_more_bits`' Q6_K, as `attn_v`
/// does), `attn_q`, `attn_k` and `attn_output` the default, the router, its shared gate, the GDN conv and the
/// indexer projection stay as converted, `hc_ffn_down_inject` is `ffn_down` (Q6_K at block 0) and `hc_ffn_up`
/// `ffn_up` by the substring rule, the routed and shared `ffn_down` Q6_K where `use_more_bits` holds for the block
/// the name spells (0, 7, 35, 40) and Q4_K elsewhere (6), and `ssm_out`, `ssm_beta_alpha`, `hc_attn_*`,
/// `output_hc_down`, the PLE key and `nextn.eh_proj` OTHER, the default. Under Q8_0 every quantizable tensor is
/// Q8_0, `output.weight` among them. Mutant (red at the `hc_ffn_down_inject` row): the category read as OTHER.
#[test]
fn a_qwen4exp_set_types_as_llama_quantize_types_it() {
    use GgmlType::*;
    let m = Model {
        arch: "qwen4exp",
        n_layer_all: 41,
        n_expert: 256,
    };
    let stack: &[u64] = &[512, 4, 8];
    let names = [
        ("token_embd.weight", D, B),
        ("output.weight", D, B),
        ("blk.0.attn_qkv_gate.weight", D, B),
        ("blk.3.attn_q.weight", D, B),
        ("blk.3.attn_k.weight", D, B),
        ("blk.3.attn_v.weight", D, B),
        ("blk.3.attn_output.weight", D, B),
        ("blk.3.indexer.q_proj.weight", D, B),
        ("blk.0.ssm_out.weight", D, B),
        ("blk.0.ssm_beta_alpha.weight", D, B),
        ("blk.0.ssm_conv1d.weight", D, B),
        ("blk.0.hc_attn_down_inject.weight", D, B),
        ("blk.0.hc_ffn_down_inject.weight", D, B),
        ("blk.0.hc_attn_up.weight", D, B),
        ("blk.0.hc_ffn_up.weight", D, B),
        ("output_hc_down.weight", D, B),
        ("blk.0.ffn_gate_inp.weight", D, F32),
        ("blk.0.ffn_gate_inp_shexp.weight", &[2048][..], F32),
        ("blk.0.ffn_gate_exps.weight", stack, B),
        ("blk.0.ffn_up_exps.weight", stack, B),
        ("blk.0.ffn_down_exps.weight", stack, B),
        ("blk.6.ffn_down_exps.weight", stack, B),
        ("blk.7.ffn_down_exps.weight", stack, B),
        ("blk.35.ffn_down_exps.weight", stack, B),
        ("blk.40.ffn_down_exps.weight", stack, B),
        ("blk.0.ffn_gate_shexp.weight", D, B),
        ("blk.0.ffn_down_shexp.weight", D, B),
        ("blk.0.ple_key.weight", D, B),
        ("blk.40.nextn.eh_proj.weight", D, B),
    ];
    assert_eq!(
        run(&names, "", &m, &opts(Ftype::Q4KM)).unwrap(),
        [
            Q4_K, Q6_K, Q4_K, Q4_K, Q4_K, Q6_K, Q4_K, B, Q4_K, Q4_K, B, Q4_K, Q6_K, Q4_K, Q4_K,
            Q4_K, F32, F32, Q4_K, Q4_K, Q6_K, Q4_K, Q6_K, Q6_K, Q6_K, Q4_K, Q6_K, Q4_K, Q4_K
        ]
    );
    let t = run(&names, "", &m, &opts(Ftype::Q8_0)).unwrap();
    for (i, ty) in t.iter().enumerate() {
        // under Q8_0 every quantizable tensor is Q8_0, the output among them; the four the checks keep are as stored
        let want = match i {
            7 | 10 => B,
            16 | 17 => F32,
            _ => Q8_0,
        };
        assert_eq!(*ty, want, "{}", names[i].0);
    }
    // an IQ type's first eighth of ffn_down is Q2_K: refused by name, the layer read from the name
    let e = run(
        &[("blk.0.ffn_down_exps.weight", stack, B)],
        "",
        &m,
        &opts(Ftype::Iq1S),
    )
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("blk.0.ffn_down_exps.weight") && e.contains("Q2_K"),
        "{e}"
    );
    let e = run(
        &[("blk.41.ffn_down_exps.weight", stack, B)],
        "",
        &m,
        &opts(Ftype::Q4KM),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("Bad layer 41"), "{e}");
}

/// The DeepSeek-V4.1 header facts `Plan::build` reads, over synthetic files and a host run.
mod grouped {
    use super::*;

    const NE0: usize = 256;
    const GROUPS: usize = 4;
    const ROWS: usize = 3;
    /// The in_sum2 over the counts the entries below carry.
    const COUNT: f32 = 2.0;

    fn f32_tensor(name: &str, dims: &[u64], v: &[f32]) -> SetTensor {
        (name.to_string(), dims.to_vec(), GgmlType::F32, f32_bytes(v))
    }

    /// A DeepSeek-V4.1-headed file of `tensors` with `deepseek41.attention.output_group_count` `groups`, when set.
    fn v41_file(path: &Path, groups: Option<u32>, tensors: &[SetTensor]) {
        let mut kvs = vec![
            (
                gguf::GENERAL_ARCHITECTURE.to_string(),
                Value::String("deepseek41".to_string()),
            ),
            ("deepseek41.block_count".to_string(), Value::U32(43)),
            ("deepseek41.expert_count".to_string(), Value::U32(256)),
        ];
        if let Some(g) = groups {
            kvs.push((
                "deepseek41.attention.output_group_count".to_string(),
                Value::U32(g),
            ));
        }
        write_gguf(path, &kvs, tensors);
    }

    /// `Q3_K_M` over `file` on the host with `imatrix`: every output tensor's bytes, or the plan's refusal.
    fn quantize(
        work: &Path,
        tag: &str,
        file: &Path,
        imatrix: Option<&Path>,
    ) -> Result<Vec<(String, Vec<u8>)>> {
        let out = work.join(format!("{tag}.out.gguf"));
        let mut argv = vec!["--cpu".to_string()];
        if let Some(im) = imatrix {
            argv.extend(["--imatrix".to_string(), im.display().to_string()]);
        }
        argv.extend([
            file.display().to_string(),
            out.display().to_string(),
            "Q3_K_M".to_string(),
        ]);
        let Parsed::Run(a) = parse(argv).unwrap() else {
            panic!("a run");
        };
        let prep = quantize::run::prepare(&a)?;
        quantize::run(
            &a,
            prep,
            &mut quantize::host::HostBackend::new(),
            &mut |_| {},
        )?;
        let g = gguf::Gguf::open(&out).unwrap();
        Ok(g.iter_tensors()
            .map(|t| (t.name.clone(), g.data(t).unwrap().to_vec()))
            .collect())
    }

    fn bytes_of<'a>(out: &'a [(String, Vec<u8>)], name: &str) -> &'a [u8] {
        &out.iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("no {name} in the output"))
            .1
    }

    /// The grouped `blk.0.attn_output_a.weight` of `GROUPS * ROWS` rows over `imp` (`GROUPS` vectors of `NE0`), in a
    /// file of its own, its imatrix next to it.
    fn grouped_case(
        work: &Path,
        tag: &str,
        w: &[f32],
        imp: &[f32],
    ) -> (std::path::PathBuf, std::path::PathBuf) {
        let file = work.join(format!("{tag}.gguf"));
        let im = work.join(format!("{tag}.imatrix.gguf"));
        v41_file(
            &file,
            Some(GROUPS as u32),
            &[f32_tensor(
                "blk.0.attn_output_a.weight",
                &[NE0 as u64, (GROUPS * ROWS) as u64],
                w,
            )],
        );
        write_imatrix(
            &im,
            &[(
                "blk.0.attn_output_a.weight",
                &imp.iter().map(|v| v * COUNT).collect::<Vec<_>>(),
                &[COUNT],
            )],
        );
        (file, im)
    }

    /// A block-diagonal `attn_output_a` (`deepseek41.attention.output_group_count` groups of an equal share of the
    /// rows, each reading its own `ne0`-value slice of the importance) is quantized group by group: its bytes equal
    /// the same rows as separate 2-D tensors, each with the group's slice as its entry, and an entry of one `ne0`
    /// vector equals the plain 2-D tensor with it (llama-quantize's rule), which the per-group bytes are not.
    /// Mutant (red at the first assert): slice 0 of the entry for every group.
    #[test]
    fn a_grouped_tensor_takes_its_groups_slice_of_the_importance() {
        let work = scratch("groups");
        let mut rng = Rng(0x5eed_0001);
        let w: Vec<f32> = (0..NE0 * GROUPS * ROWS).map(|_| rng.sym()).collect();
        let imp: Vec<f32> = (0..NE0 * GROUPS).map(|_| 0.05 + 4.0 * rng.unit()).collect();
        let rows_of = |g: usize| &w[g * ROWS * NE0..(g + 1) * ROWS * NE0];

        // the reference: one 2-D tensor a group, each with its slice as its whole entry
        let split = work.join("split.gguf");
        let split_im = work.join("split.imatrix.gguf");
        let names: Vec<String> = (0..GROUPS)
            .map(|g| format!("blk.{g}.attn_q_a.weight"))
            .collect();
        let tensors: Vec<SetTensor> = (0..GROUPS)
            .map(|g| f32_tensor(&names[g], &[NE0 as u64, ROWS as u64], rows_of(g)))
            .collect();
        v41_file(&split, Some(GROUPS as u32), &tensors);
        let sums: Vec<Vec<f32>> = (0..GROUPS)
            .map(|g| {
                imp[g * NE0..(g + 1) * NE0]
                    .iter()
                    .map(|v| v * COUNT)
                    .collect()
            })
            .collect();
        let entries: Vec<(&str, &[f32], &[f32])> = (0..GROUPS)
            .map(|g| (names[g].as_str(), sums[g].as_slice(), &[COUNT][..]))
            .collect();
        write_imatrix(&split_im, &entries);
        let separate = quantize(&work, "split", &split, Some(&split_im)).unwrap();
        let want: Vec<u8> = names
            .iter()
            .flat_map(|n| bytes_of(&separate, n).to_vec())
            .collect();

        let (file, im) = grouped_case(&work, "grouped", &w, &imp);
        let grouped = quantize(&work, "grouped", &file, Some(&im)).unwrap();
        assert!(
            bytes_of(&grouped, "blk.0.attn_output_a.weight") == want.as_slice(),
            "the grouped tensor equals its groups quantized apart"
        );

        // one vector for every group: the plain 2-D tensor with that vector as its entry
        let plain = work.join("plain.gguf");
        let plain_im = work.join("plain.imatrix.gguf");
        v41_file(
            &plain,
            Some(GROUPS as u32),
            &[f32_tensor(
                "blk.0.attn_q_a.weight",
                &[NE0 as u64, (GROUPS * ROWS) as u64],
                &w,
            )],
        );
        write_imatrix(&plain_im, &[("blk.0.attn_q_a.weight", &sums[0], &[COUNT])]);
        let one = quantize(&work, "plain", &plain, Some(&plain_im)).unwrap();
        let (file1, im1) = grouped_case(&work, "shared", &w, &imp[..NE0]);
        let shared = quantize(&work, "shared", &file1, Some(&im1)).unwrap();
        assert!(
            bytes_of(&shared, "blk.0.attn_output_a.weight")
                == bytes_of(&one, "blk.0.attn_q_a.weight"),
            "an entry of ne0 values serves every group, as llama-quantize's 2-D rule does"
        );
        assert!(
            bytes_of(&shared, "blk.0.attn_output_a.weight") != want.as_slice(),
            "the per-group entry is not decoration: one vector for all groups quantizes differently"
        );
        let _ = std::fs::remove_dir_all(&work);
    }

    /// The refusals, each by name: an entry of neither `ne0` nor `ne0 x groups` values, a stacked tensor's entry of
    /// one vector (llama-quantize refuses it), the header lacking the group count, rows the groups do not divide
    /// equally, and a block-diagonal tensor of more than two dimensions.
    #[test]
    fn a_grouped_tensor_that_cannot_be_split_is_refused_by_name() {
        let work = scratch("groups-refused");
        let mut rng = Rng(0x5eed_0002);
        let mut values = |n: usize| -> Vec<f32> { (0..n).map(|_| rng.sym()).collect() };
        let dims = [NE0 as u64, (GROUPS * ROWS) as u64];
        let name = "blk.0.attn_output_a.weight";

        let file = work.join("a.gguf");
        v41_file(
            &file,
            Some(GROUPS as u32),
            &[f32_tensor(name, &dims, &values(NE0 * GROUPS * ROWS))],
        );
        for n in [2 * NE0, NE0 * GROUPS + NE0] {
            let im = work.join(format!("a{n}.imatrix.gguf"));
            write_imatrix(&im, &[(name, &vec![1.0; n], &[COUNT])]);
            let e = quantize(&work, "a", &file, Some(&im))
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(name)
                    && e.contains(&format!("{n} values"))
                    && e.contains(&format!("{NE0} or {}", NE0 * GROUPS))
                    && e.contains(&format!("{GROUPS} row groups")),
                "{e}"
            );
        }

        let stacked = work.join("stacked.gguf");
        v41_file(
            &stacked,
            Some(GROUPS as u32),
            &[f32_tensor(
                "blk.0.attn_q_a.weight",
                &[NE0 as u64, ROWS as u64, 2],
                &values(NE0 * ROWS * 2),
            )],
        );
        let im = work.join("stacked.imatrix.gguf");
        write_imatrix(&im, &[("blk.0.attn_q_a.weight", &vec![1.0; NE0], &[COUNT])]);
        let e = quantize(&work, "stacked", &stacked, Some(&im))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("blk.0.attn_q_a.weight") && e.contains("2 experts") && !e.contains(" or "),
            "{e}"
        );

        let no_key = work.join("nokey.gguf");
        v41_file(
            &no_key,
            None,
            &[f32_tensor(name, &dims, &values(NE0 * GROUPS * ROWS))],
        );
        let e = quantize(&work, "nokey", &no_key, None)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains(name) && e.contains("deepseek41.attention.output_group_count"),
            "{e}"
        );

        let odd = work.join("odd.gguf");
        v41_file(
            &odd,
            Some(5),
            &[f32_tensor(name, &dims, &values(NE0 * GROUPS * ROWS))],
        );
        let e = quantize(&work, "odd", &odd, None).unwrap_err().to_string();
        assert!(
            e.contains(name) && e.contains("12 rows do not divide into 5 equal groups"),
            "{e}"
        );

        let deep = work.join("deep.gguf");
        v41_file(
            &deep,
            Some(GROUPS as u32),
            &[f32_tensor(
                name,
                &[NE0 as u64, GROUPS as u64, 2],
                &values(NE0 * GROUPS * 2),
            )],
        );
        let e = quantize(&work, "deep", &deep, None)
            .unwrap_err()
            .to_string();
        assert!(e.contains(name) && e.contains("2-D"), "{e}");
        let _ = std::fs::remove_dir_all(&work);
    }
}

/// A rule that names a tensor's stored type holds the tensor: the plan's fate is `Copy`, the writer writes the input's
/// bytes, and `--allow-requantize` beside the rule changes nothing. A Qwen4-shaped two-shard set, host only (`--cpu`):
/// the IQ4_NL embedding on the first shard and the per-layer table on the second, a Q6_K and a Q5_K expert stack, and
/// one Q8_0 projection a rule moves to Q6_K — the Mac file's rules in little (`docs/quantize.md`). The controls: the
/// same stack under a rule naming another type is refused without the flag and converted with it, and a copied type
/// named for a tensor not stored in it is refused. Mutant (red at the first assert): `decide`'s stored-type test moved
/// below the requantize check, or a stored-type rule made to convert.
mod stored {
    use super::*;
    use common::{Rng, SetTensor, scratch, write_gguf};
    use gguf::kquant::KType;
    use quantize::host::HostBackend;
    use quantize::plan::{Fate, Target};

    /// One expert: three rows of 256 values.
    const STACK: &[u64] = &[256, 3, 2];
    const HELD: &str = "^token_embd\\.weight$=iq4_nl ^per_layer_token_embd\\.weight$=iq4_nl \
                        ^blk\\.0\\.ffn_down_exps\\.weight$=q6_k ^blk\\.1\\.ffn_down_exps\\.weight$=q5_k";

    /// `rows` Q6_K rows of seeded bytes whose scale (a block's last two bytes, an f16) is 1.0: any bytes are a stored
    /// row, and the values they decode to stay finite for the control that requantizes them.
    fn q6_k(rng: &mut Rng, rows: usize) -> Vec<u8> {
        let mut b = Vec::with_capacity(rows * 210);
        for _ in 0..rows {
            b.extend((0..208).map(|_| rng.below(256) as u8));
            b.extend_from_slice(&[0x00, 0x3c]);
        }
        b
    }

    /// Q5_K rows: `d` 1.0, `dmin` 0, the rest seeded.
    fn q5_k(rng: &mut Rng, rows: usize) -> Vec<u8> {
        let mut b = Vec::with_capacity(rows * 176);
        for _ in 0..rows {
            b.extend_from_slice(&[0x00, 0x3c, 0x00, 0x00]);
            b.extend((0..172).map(|_| rng.below(256) as u8));
        }
        b
    }

    /// Q8_0 rows: eight blocks of `d` 1.0 and 32 seeded quarters.
    fn q8_0(rng: &mut Rng, rows: usize) -> Vec<u8> {
        let mut b = Vec::with_capacity(rows * 272);
        for _ in 0..rows {
            for _ in 0..8 {
                b.extend_from_slice(&[0x00, 0x3c]);
                b.extend((0..32).map(|_| rng.below(256) as u8));
            }
        }
        b
    }

    /// IQ4_NL rows of seeded bytes: copied, never decoded.
    fn iq4_nl(rng: &mut Rng, rows: usize) -> Vec<u8> {
        (0..rows * 144).map(|_| rng.below(256) as u8).collect()
    }

    /// The two-shard set: `arch`'s header on the first shard and the per-layer table alone on the second, as the
    /// released files split them.
    fn write_set(work: &Path, arch: &str, shard1: &[SetTensor], table: &SetTensor) {
        let dir = work.join("in");
        std::fs::create_dir_all(&dir).unwrap();
        let split = |no: u16| {
            vec![
                ("split.no".to_string(), Value::U16(no)),
                ("split.count".to_string(), Value::U16(2)),
                (
                    "split.tensors.count".to_string(),
                    Value::I32((shard1.len() + 1) as i32),
                ),
            ]
        };
        let mut kvs = vec![
            (
                gguf::GENERAL_ARCHITECTURE.to_string(),
                Value::String(arch.to_string()),
            ),
            (format!("{arch}.block_count"), Value::U32(2)),
            (format!("{arch}.expert_count"), Value::U32(2)),
        ];
        kvs.extend(split(0));
        write_gguf(&dir.join("in-00001-of-00002.gguf"), &kvs, shard1);
        write_gguf(
            &dir.join("in-00002-of-00002.gguf"),
            &split(1),
            std::slice::from_ref(table),
        );
    }

    #[derive(Debug)]
    struct Ran {
        /// Per tensor in output order: name, type, fate, bytes out.
        fates: Vec<(String, GgmlType, Fate, u64)>,
        /// The written tensors in output order: name, type, bytes.
        out: Vec<(String, GgmlType, Vec<u8>)>,
    }

    /// `Q8_0` over the set under `rules` (`--cpu --keep-split`), `--allow-requantize` when `allow`: the plan's fates
    /// and the written tensors, or the refusal.
    fn quantize(work: &Path, tag: &str, rules: &str, allow: bool) -> Result<Ran> {
        let rules_path = work.join(format!("{tag}.rules"));
        std::fs::write(&rules_path, rules).unwrap();
        std::fs::create_dir_all(work.join(tag)).unwrap();
        let mut argv = vec![
            "--cpu".to_string(),
            "--keep-split".to_string(),
            "--tensor-type-file".to_string(),
            rules_path.display().to_string(),
        ];
        if allow {
            argv.push("--allow-requantize".to_string());
        }
        let out = work.join(tag).join("out");
        argv.extend([
            work.join("in/in-00001-of-00002.gguf").display().to_string(),
            out.display().to_string(),
            "Q8_0".to_string(),
        ]);
        let Parsed::Run(a) = parse(argv).unwrap() else {
            panic!("a run");
        };
        let prep = quantize::run::prepare(&a)?;
        let fates = prep
            .plan
            .items
            .iter()
            .map(|i| (i.name.clone(), i.dst, i.fate, i.bytes_out))
            .collect();
        quantize::run(&a, prep, &mut HostBackend::new(), &mut |_| {})?;
        let mut written = Vec::new();
        for no in 1..=2 {
            let shard = out.with_file_name(format!("out-{no:05}-of-00002.gguf"));
            let g = gguf::Gguf::open_split_shard(shard).unwrap();
            written.extend(
                g.iter_tensors()
                    .map(|t| (t.name.clone(), t.ty, g.data(t).unwrap().to_vec())),
            );
        }
        Ok(Ran {
            fates,
            out: written,
        })
    }

    #[test]
    fn a_rule_naming_the_stored_type_copies_the_tensor() {
        let work = scratch("stored");
        let mut rng = Rng(0x5eed_0004);
        let shard1 = [
            (
                "token_embd.weight".to_string(),
                vec![256, 2],
                GgmlType::IQ4_NL,
                iq4_nl(&mut rng, 2),
            ),
            (
                "blk.0.ffn_down_exps.weight".to_string(),
                STACK.to_vec(),
                GgmlType::Q6_K,
                q6_k(&mut rng, 6),
            ),
            (
                "blk.1.ffn_down_exps.weight".to_string(),
                STACK.to_vec(),
                GgmlType::Q5_K,
                q5_k(&mut rng, 6),
            ),
            (
                "blk.0.ssm_out.weight".to_string(),
                vec![256, 4],
                GgmlType::Q8_0,
                q8_0(&mut rng, 4),
            ),
        ];
        let table = (
            "per_layer_token_embd.weight".to_string(),
            vec![256, 2],
            GgmlType::IQ4_NL,
            iq4_nl(&mut rng, 2),
        );
        // the input, in output order: name, type, bytes
        let input: Vec<(String, GgmlType, Vec<u8>)> = shard1
            .iter()
            .chain(std::iter::once(&table))
            .map(|(n, _, ty, b)| (n.clone(), *ty, b.clone()))
            .collect();
        write_set(&work, "qwen4exp", &shard1, &table);
        let moved = format!("{HELD} ^blk\\.0\\.ssm_out\\.weight$=q6_k");

        // The rules that hold and one that moves: the flag is the moved tensor's, and it makes no held tensor convert.
        let ran = quantize(&work, "moved", &moved, true).unwrap();
        assert_eq!(
            ran.fates.iter().map(|f| f.2).collect::<Vec<_>>(),
            [
                Fate::Copy,
                Fate::Copy,
                Fate::Copy,
                Fate::Convert(Target::K(KType::Q6K)),
                Fate::Copy
            ],
            "one conversion, every held tensor a copy"
        );
        assert_eq!(ran.fates[3].3, 4 * 210, "the moved tensor's bytes out");
        assert_eq!(ran.out.len(), 5, "both shards written");
        for (name, ty, bytes) in &ran.out {
            let (_, want_ty, want) = input.iter().find(|w| &w.0 == name).unwrap();
            if name == "blk.0.ssm_out.weight" {
                assert_eq!((*ty, bytes.len()), (GgmlType::Q6_K, 4 * 210));
                assert_ne!(bytes, want, "the rule moved it: a conversion, not a copy");
            } else {
                assert_eq!(
                    (*ty, bytes.as_slice()),
                    (*want_ty, want.as_slice()),
                    "{name} is copied byte for byte"
                );
            }
        }

        // A plan that only holds needs no flag, and writes the input's every tensor back: the projection with no
        // rule takes the file type, which is its stored type.
        let held = quantize(&work, "held", HELD, false).unwrap();
        assert!(held.fates.iter().all(|f| f.2 == Fate::Copy));
        assert_eq!(held.out, input);

        // The control: a rule naming another type for a stored tensor is a requantization.
        let requant = "^token_embd\\.weight$=iq4_nl ^per_layer_token_embd\\.weight$=iq4_nl \
                       ^blk\\.1\\.ffn_down_exps\\.weight$=q5_k ^blk\\.0\\.ffn_down_exps\\.weight$=q5_k";
        let e = quantize(&work, "refused", requant, false)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("blk.0.ffn_down_exps.weight")
                && e.contains("requantizing from type Q6_K")
                && e.contains("--allow-requantize"),
            "{e}"
        );
        let ran = quantize(&work, "requant", requant, true).unwrap();
        assert_eq!(ran.fates[1].2, Fate::Convert(Target::K(KType::Q5K)));
        let (name, ty, bytes) = &ran.out[1];
        assert_eq!(
            (name.as_str(), *ty, bytes.len()),
            ("blk.0.ffn_down_exps.weight", GgmlType::Q5_K, 6 * 176)
        );
        assert_ne!(bytes, &held.out[1].2, "requantized: not the stored bytes");
        assert_eq!(
            ran.out[2].2, held.out[2].2,
            "the Q5_K stack beside it is held"
        );

        // A copied type named for a tensor not stored in it is refused: the port writes no IQ4_NL.
        let e = quantize(
            &work,
            "nowriter",
            &format!("{HELD} ^blk\\.0\\.ssm_out\\.weight$=iq4_nl"),
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("blk.0.ssm_out.weight")
                && e.contains("IQ4_NL")
                && e.contains("not one this quantizer writes"),
            "{e}"
        );
        let _ = std::fs::remove_dir_all(&work);
    }

    /// Hy4-flash's n-gram table in Tencent's F8_E4M3 is copied, and the written header names the type by ggml's
    /// file id, 43: bloomery's own id for the type (2008) is one no other reader knows, and this reader takes both.
    /// Mutant: the writer's `file_id` back to `as_u32`.
    #[test]
    fn a_copied_f8_e4m3_table_is_written_under_ggmls_file_id() {
        let work = scratch("file-id");
        let mut rng = Rng(0x5eed_0005);
        let dense = (
            "blk.0.attn_gate.weight".to_string(),
            vec![256, 2],
            GgmlType::Q8_0,
            q8_0(&mut rng, 2),
        );
        let name = "per_layer_token_embd.weight";
        let rows = (0..3 * 96).map(|_| rng.below(0x7f) as u8).collect();
        let table = (name.to_string(), vec![96, 3], GgmlType::F8E4M3, rows);
        write_set(&work, "hy_v4_flash", &[dense], &table);
        let ran = quantize(&work, "copied", "attn_gate=q6_k", true).unwrap();
        assert_eq!(ran.fates[1].2, Fate::Copy);
        assert_eq!((ran.out[1].1, &ran.out[1].2), (table.2, &table.3));
        let file = std::fs::read(work.join("copied/out-00002-of-00002.gguf")).unwrap();
        let at = file
            .windows(name.len())
            .position(|w| w == name.as_bytes())
            .unwrap()
            + name.len();
        // The tensor's row: its name, a u32 count of dims, two u64 dims, the u32 type.
        assert_eq!(file[at..at + 4], 2u32.to_le_bytes());
        assert_eq!(file[at + 20..at + 24], 43u32.to_le_bytes());
        let _ = std::fs::remove_dir_all(&work);
    }
}
