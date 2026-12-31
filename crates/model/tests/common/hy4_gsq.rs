//! The published `Hy4.1-flash-GSQ-RCO-*` files as header-only `Split`s: the converted file's tensors
//! ([`super::hy4_header`]) in the types each file holds them in.

use gguf::Split;

use super::hy4_header::{converted_kv, converted_tensors, header_tables};

/// The types ISTA-DASLab's four `Hy4.1-flash-GSQ-RCO-*` files hold a stem in, read from their tensor
/// tables: the stems, and each type with the layers that hold it (their order over the layers is not
/// kept). A stem not here is the converted file's.
const GSQ_COMMON: &[(&str, &[(&str, usize)])] = &[
    ("token_embd", &[("BF16", 1)]),
    ("ffn_down", &[("BF16", 1)]),
    ("ffn_gate", &[("BF16", 1)]),
    ("ffn_up", &[("BF16", 1)]),
    ("engram_kv", &[("BF16", 4)]),
    ("indexer.attn_k", &[("BF16", 12)]),
    ("indexer.attn_q_b", &[("BF16", 12)]),
    ("indexer_compressor_gate", &[("BF16", 12)]),
    ("indexer_compressor_value", &[("BF16", 12)]),
    ("ffn_routed_down", &[("BF16", 41)]),
    ("ffn_routed_up", &[("BF16", 41)]),
    ("attn_k_b", &[("BF16", 42)]),
    ("attn_kv_a_mqa", &[("BF16", 42)]),
    ("attn_q_a", &[("BF16", 42)]),
    ("attn_v_b", &[("BF16", 42)]),
    ("attn_q_b", &[("Q8_0", 42)]),
    ("ffn_down_shexp", &[("Q8_0", 41)]),
    ("ffn_gate_shexp", &[("Q8_0", 41)]),
    ("ffn_up_shexp", &[("Q8_0", 41)]),
];

/// The stems whose types differ between the four files, in the order `output`, `attn_output`,
/// `attn_gate`, `ffn_down_exps`, then `ffn_gate_exps` and `ffn_up_exps` alike.
pub type GsqFile = (&'static str, [&'static [(&'static str, usize)]; 5]);

pub const GSQ_FILES: [GsqFile; 4] = [
    (
        "IQ2_XXS",
        [
            &[("IQ3_S", 1)],
            &[("IQ4_XS", 25), ("Q4_K", 17)],
            &[("IQ4_XS", 34), ("Q4_K", 8)],
            &[
                ("IQ2_S", 8),
                ("IQ2_XS", 9),
                ("IQ2_XXS", 16),
                ("IQ3_XXS", 1),
                ("Q1_0", 7),
            ],
            &[
                ("IQ2_S", 4),
                ("IQ2_XS", 10),
                ("IQ2_XXS", 16),
                ("IQ3_XXS", 1),
                ("Q1_0", 10),
            ],
        ],
    ),
    (
        "IQ2_S",
        [
            &[("IQ4_XS", 1)],
            &[("IQ4_XS", 28), ("Q4_K", 14)],
            &[("IQ4_XS", 37), ("Q4_K", 5)],
            &[
                ("IQ2_S", 10),
                ("IQ2_XS", 6),
                ("IQ2_XXS", 9),
                ("IQ3_S", 8),
                ("IQ3_XXS", 7),
                ("Q1_0", 1),
            ],
            &[
                ("IQ2_S", 12),
                ("IQ2_XS", 4),
                ("IQ2_XXS", 11),
                ("IQ3_S", 4),
                ("IQ3_XXS", 7),
                ("Q1_0", 3),
            ],
        ],
    ),
    (
        "Q2_K_XL",
        [
            &[("Q3_K", 1)],
            &[("IQ4_XS", 24), ("Q4_K", 18)],
            &[("IQ4_XS", 34), ("Q4_K", 8)],
            &[("Q2_K", 31), ("Q3_K", 9), ("Q5_K", 1)],
            &[("Q2_K", 35), ("Q3_K", 6)],
        ],
    ),
    (
        "Q3_K_S",
        [
            &[("Q4_K", 1)],
            &[("IQ4_XS", 22), ("Q4_K", 18), ("Q5_K", 2)],
            &[("IQ4_XS", 26), ("Q4_K", 16)],
            &[("IQ4_XS", 9), ("Q2_K", 12), ("Q3_K", 19), ("Q4_K", 1)],
            &[("IQ4_XS", 7), ("Q2_K", 16), ("Q3_K", 18)],
        ],
    ),
];

/// The header of the published file `file` with the tables' file attached: the converted file's tensors
/// in the file's own types, the n-gram table BF16, `ple.file` naming its file. `run` answers the type a
/// tensor of `stem` is given in place of the file's, `None` for the file's own.
pub fn gsq_header(
    tag: &str,
    file: &GsqFile,
    run: impl Fn(&str, &str) -> Option<&'static str>,
) -> Split {
    let (_, [output, attn_output, attn_gate, down, gate_up]) = file;
    let own: [(&str, &[(&str, usize)]); 6] = [
        ("output", output),
        ("attn_output", attn_output),
        ("attn_gate", attn_gate),
        ("ffn_down_exps", down),
        ("ffn_gate_exps", gate_up),
        ("ffn_up_exps", gate_up),
    ];
    let mut seen = std::collections::BTreeMap::<String, usize>::new();
    let mut out = String::new();
    for line in converted_tensors(|_, _| None).lines() {
        let mut col: Vec<&str> = line.split('\t').collect();
        let leaf = col[0]
            .splitn(3, '.')
            .nth(2)
            .filter(|_| col[0].starts_with("blk."));
        let stem = leaf
            .unwrap_or(col[0])
            .trim_end_matches(".weight")
            .to_string();
        let mut rows = GSQ_COMMON.iter().chain(&own);
        if let Some((_, types)) = rows.find(|(s, _)| *s == stem) {
            let at = seen.entry(stem.clone()).or_default();
            let mut left = *at;
            let ty = types.iter().find(|(_, n)| {
                let here = left < *n;
                left = left.saturating_sub(*n);
                here
            });
            let (ty, _) = ty.unwrap_or_else(|| panic!("{}: a layer past {types:?}", col[0]));
            col[1] = run(&stem, ty).unwrap_or(ty);
            *at += 1;
        }
        if stem == "per_layer_token_embd" {
            col[1] = "BF16";
        }
        out.push_str(&col.join("\t"));
        out.push('\n');
    }
    for (stem, types) in GSQ_COMMON.iter().chain(&own) {
        let of_file: usize = types.iter().map(|(_, n)| n).sum();
        assert_eq!(seen.get(*stem), Some(&of_file), "{stem}");
    }
    let kv = converted_kv(|m| {
        let file = "Hy4.1-flash-Engram-BF16.gguf";
        m.insert("hy_v4_flash.ple.file".into(), file.into());
    });
    header_tables::header_of(tag, &kv, &out)
}
