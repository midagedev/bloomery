//! One small Mistral 5 model written twice, as the checkpoint folder (`safetensors` and
//! `params.json`) and as the GGUF files llama.cpp's converter writes of it, a trunk and its
//! next-token block (`conversion/nemochonk.py`, whose transforms [`Converter`] repeats): both open
//! as the same description and the same tensors, and the host forward's logits are the same bits.
//!
//! The converter here takes the folder's own words, so nothing of the reader under test
//! (`gguf::arch::nemochonk`, `model_hf::arch::mistral5`) makes the file it reads. One choice keeps
//! the comparison exact: the constants the converter resolves (a sigmoid, an exponential) are made
//! by the engine's f32 formulas, not by torch's, whose last bit may differ.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gguf::write::{Layout, TensorDecl, Writer};
use gguf::{GgmlType, Split, Value};
use model::arch::mistral5::forward::{Capture, Model, Options, SourceTensors, Tensors};
use model::arch::mistral5::hparams::{Hparams, unread_keys};
use model::arch::mistral5::wide::{keep_factor, read_factor, write_factor};
use model::part::{Part, Source};
use model_hf::arch::mistral5::Stored;
use model_hf::folder::{self, Ask};
use serde_json::json;

/// What takes one tensor of the model: its name, its shape, the size of its values and their mean.
type Put<'a> = dyn FnMut(String, &[usize], f32, f32) + 'a;

// The shape: every kind of block, and dims no two of which a wrong map could exchange.
const PATTERN: &str = "M-M*EMEM*-M*E";
const DIM: usize = 64;
const HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const GDP_HEADS: usize = 4;
const GDP_QK: usize = 8;
const GDP_V: usize = 5;
const UPDATES: usize = 3;
const TAPS: usize = 4;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 128;
const DENSE_FF: usize = 160;
const EXPERTS: usize = 6;
const EXPERT_FF: usize = 96;
const LATENT: usize = 32;
const VOCAB: usize = 50;
const FORGET: f32 = 0.1;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 24
    }

    /// `±(8..=15)/8 · 2^-e`, `e` in `0..4`: an E4M3 value under the folder's scales, whose fit
    /// changes none.
    fn weight(&mut self) -> f32 {
        let r = self.next();
        let m = (8 + (r & 7)) as f32 / 8.0;
        let v = m * 0.5f32.powi(((r >> 3) & 3) as i32);
        if r & 32 == 0 { v } else { -v }
    }
}

/// The magnitudes of a four-bit float, by code.
const FP4: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The block scale of every expert, `2^-5`, and of every eight-bit weight, `2^-6`.
const EXPERT_SCALE: f32 = 1.0 / 32.0;
const WEIGHT_SCALE: f32 = 1.0 / 64.0;

fn bf16(v: f32) -> f32 {
    f32::from_bits(u32::from(gguf::quant::fp32_to_bf16_bits(v)) << 16)
}

fn is_expert(name: &str) -> bool {
    name.contains(".experts.")
}

/// One tensor of the folder: its shape (rows first) and its values, exact in the folder's words.
struct Raw {
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// The folder's tensors by name, an expert's by its own.
struct Small(BTreeMap<String, Raw>);

impl Small {
    fn new() -> Small {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut all = BTreeMap::new();
        let mut put = |name: String, shape: &[usize], amp: f32, base: f32| {
            let n = shape.iter().product();
            let mut one = || {
                if is_expert(&name) {
                    let r = rng.next();
                    let v = FP4[(r & 7) as usize] * EXPERT_SCALE;
                    return if r & 8 == 0 || v == 0.0 { v } else { -v };
                }
                bf16(base + amp * rng.weight())
            };
            let values = (0..n).map(|_| one()).collect();
            all.insert(
                name,
                Raw {
                    shape: shape.to_vec(),
                    values,
                },
            );
        };
        // Weights near 1/sqrt(width), norms and the like near 1.
        let w = 1.0 / 16.0;
        let connection = |put: &mut Put<'_>, p: String| {
            put(format!("{p}.reader.read_logit"), &[3], 1.0, 0.0);
            put(format!("{p}.writer.write_logit"), &[3], 1.0, 0.0);
            put(
                format!("{p}.writer.discount.retention_logit"),
                &[3],
                1.0,
                0.0,
            );
        };
        let attention = |put: &mut Put<'_>, p: &str| {
            let (q, kv) = (HEADS * HEAD_DIM, HEAD_DIM);
            put(format!("{p}.attention.wq.weight"), &[q, DIM], w, 0.0);
            put(format!("{p}.attention.wk.weight"), &[kv, DIM], w, 0.0);
            put(format!("{p}.attention.wv.weight"), &[kv, DIM], w, 0.0);
            put(format!("{p}.attention.wo.weight"), &[DIM, q], w, 0.0);
            let ix = format!("{p}.attention.indexer");
            put(
                format!("{ix}.wq_b.weight"),
                &[INDEX_HEADS * INDEX_DIM, DIM],
                w,
                0.0,
            );
            put(format!("{ix}.wk.weight"), &[INDEX_DIM, DIM], w, 0.0);
            put(
                format!("{ix}.weights_proj.weight"),
                &[INDEX_HEADS, DIM],
                w,
                0.0,
            );
            put(format!("{ix}.q_input_norm.weight"), &[DIM], 0.125, 1.0);
            put(format!("{ix}.q_input_norm.bias"), &[DIM], 0.125, 0.0);
            put(format!("{ix}.k_norm.weight"), &[INDEX_DIM], 0.125, 1.0);
            put(format!("{ix}.k_norm.bias"), &[INDEX_DIM], 0.125, 0.0);
        };
        let moe = |put: &mut Put<'_>, p: &str| {
            for e in 0..EXPERTS {
                put(
                    format!("{p}.experts.{e}.w1.weight"),
                    &[EXPERT_FF, LATENT],
                    w,
                    0.0,
                );
                put(
                    format!("{p}.experts.{e}.w2.weight"),
                    &[LATENT, EXPERT_FF],
                    w,
                    0.0,
                );
            }
            put(format!("{p}.gate.weight"), &[EXPERTS, DIM], w, 0.0);
            put(format!("{p}.router_biases"), &[EXPERTS], 0.125, 0.0);
            put(
                format!("{p}.routed_expert_down_proj.weight"),
                &[LATENT, DIM],
                w,
                0.0,
            );
            put(
                format!("{p}.routed_expert_norm.weight"),
                &[LATENT],
                0.125,
                1.0,
            );
            put(
                format!("{p}.routed_expert_up_proj.weight"),
                &[DIM, LATENT],
                w,
                0.0,
            );
            put(
                format!("{p}.shared_experts.w1.weight"),
                &[EXPERT_FF, DIM],
                w,
                0.0,
            );
            put(
                format!("{p}.shared_experts.w2.weight"),
                &[DIM, EXPERT_FF],
                w,
                0.0,
            );
            put(
                format!("{p}.shortcut_moe_pre_norm.weight"),
                &[DIM],
                0.125,
                1.0,
            );
        };
        for (l, kind) in PATTERN.chars().enumerate() {
            // An `E` sublayer's tensors sit under its mixer's index.
            let p = format!("layers.{}", if kind == 'E' { l - 1 } else { l });
            let part = if matches!(kind, 'M' | '*') {
                "attention"
            } else {
                "ffn"
            };
            put(format!("{p}.{part}_norm.weight"), &[DIM], 0.125, 1.0);
            connection(&mut put, format!("{p}.{part}_connection"));
            match kind {
                'M' => {
                    let (q, v) = (GDP_HEADS * GDP_QK, GDP_HEADS * GDP_V);
                    let a = format!("{p}.attention");
                    for (name, rows) in [
                        ("wq", q),
                        ("wk", q * UPDATES),
                        ("wv", v * UPDATES),
                        ("wo_gate", v),
                        ("w_decay", GDP_HEADS),
                        ("w_beta", GDP_HEADS * UPDATES),
                    ] {
                        put(format!("{a}.{name}.weight"), &[rows, DIM], w, 0.0);
                    }
                    put(format!("{a}.wo.weight"), &[DIM, v], w, 0.0);
                    for (name, rows) in [("q", q), ("k", q * UPDATES), ("v", v * UPDATES)] {
                        put(format!("{a}.{name}_conv1d.weight"), &[rows, TAPS], 0.5, 0.0);
                    }
                    put(format!("{a}.o_norm.weight"), &[v], 0.125, 1.0);
                    put(format!("{a}.decay.A_log"), &[GDP_HEADS], 0.5, 0.0);
                    put(format!("{a}.decay.dt_bias"), &[GDP_HEADS], 1.0, -2.0);
                }
                '*' => attention(&mut put, &p),
                '-' => {
                    put(format!("{p}.ffn.ffn.w1.weight"), &[DENSE_FF, DIM], w, 0.0);
                    put(format!("{p}.ffn.ffn.w2.weight"), &[DIM, DENSE_FF], w, 0.0);
                }
                'E' => {
                    moe(&mut put, &p);
                    put(
                        format!("{p}.shortcut_moe_reader.read_logit"),
                        &[3],
                        1.0,
                        0.0,
                    );
                }
                other => panic!("{other}"),
            }
        }
        let p = "mtp_layers.0";
        attention(&mut put, p);
        moe(&mut put, p);
        put(format!("{p}.attention_norm.weight"), &[DIM], 0.125, 1.0);
        put(format!("{p}.ffn_norm.weight"), &[DIM], 0.125, 1.0);
        put("mtp_linear.weight".into(), &[DIM, 2 * DIM], w, 0.0);
        for name in ["mtp_norm", "mtp_norm_e", "mtp_norm_h"] {
            put(format!("{name}.weight"), &[DIM], 0.125, 1.0);
        }
        put("norm.weight".into(), &[DIM], 0.125, 1.0);
        put("wide_residual_readout.read_logit".into(), &[3], 1.0, 0.0);
        put("tok_embeddings.weight".into(), &[VOCAB, DIM], 0.5, 0.0);
        put("output.weight".into(), &[VOCAB, DIM], w, 0.0);
        Small(all)
    }
}

fn params() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../hf/tests/fixtures/mistral5-params.json"
    );
    let mut p: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut set = |at: &str, v: serde_json::Value| {
        *p.pointer_mut(at).unwrap_or_else(|| panic!("no {at}")) = v;
    };
    set("/dim", json!(DIM));
    set("/n_layers", json!(PATTERN.len()));
    set("/hybrid_layer_pattern", json!(PATTERN));
    set("/head_dim", json!(HEAD_DIM));
    set("/hidden_dim", json!(DENSE_FF));
    set("/n_heads", json!(HEADS));
    set("/vocab_size", json!(VOCAB));
    set("/max_position_embeddings", json!(256));
    for dsa in ["/dsa", "/mtp/dsa"] {
        set(&format!("{dsa}/n_heads"), json!(INDEX_HEADS));
        set(&format!("{dsa}/head_dim"), json!(INDEX_DIM));
        set(&format!("{dsa}/topk"), json!(8));
    }
    let sharing: Vec<&str> = PATTERN
        .chars()
        .map(|c| if c == '*' { "full" } else { "off" })
        .collect();
    set("/dsa/sharing", json!(sharing.join(",")));
    set("/moe/num_experts", json!(EXPERTS));
    set("/moe/num_experts_per_tok", json!(2));
    set("/moe/expert_hidden_dim", json!(EXPERT_FF));
    set("/moe/expert_latent_dim", json!(LATENT));
    set("/gdp/n_qk_heads", json!(GDP_HEADS));
    set("/gdp/n_v_heads", json!(GDP_HEADS));
    set("/gdp/qk_head_dim", json!(GDP_QK));
    set("/gdp/v_head_dim", json!(GDP_V));
    set("/vision_encoder", serde_json::Value::Null);
    p
}

/// The weights the folder keeps a scale a block of 32 beside.
const SCALED: [&str; 10] = [
    ".ffn.ffn.w1.weight",
    ".ffn.ffn.w2.weight",
    ".indexer.wq_b.weight",
    ".shared_experts.w1.weight",
    ".shared_experts.w2.weight",
    "mtp_linear.weight",
    ".attention.wq.weight",
    ".attention.wk.weight",
    ".attention.wv.weight",
    ".attention.wo.weight",
];

/// Whether the released folder keeps `name` with block scales: the matrices of a `*` layer and of
/// the feed-forward sublayers, not a GDP layer's.
fn is_scaled(name: &str) -> bool {
    let delta = name
        .strip_prefix("layers.")
        .and_then(|r| r.split_once('.'))
        .is_some_and(|(l, _)| PATTERN.as_bytes()[l.parse::<usize>().unwrap()] == b'M');
    !(delta && name.contains(".attention.")) && SCALED.iter().any(|s| name.ends_with(s))
}

impl Small {
    fn write_folder(&self, dir: &Path) {
        let mut files: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        for (name, t) in &self.0 {
            let blocks = |shape: &[usize]| vec![shape[0], shape[1] / 32];
            if is_expert(name) {
                let code = |v: f32| {
                    let m = v.abs() / EXPERT_SCALE;
                    let c = FP4.iter().position(|&x| x == m).expect("a four-bit value") as u8;
                    c | if v.is_sign_negative() { 8 } else { 0 }
                };
                let (pairs, _) = t.values.as_chunks::<2>();
                let codes = pairs.iter().map(|p| code(p[0]) | code(p[1]) << 4).collect();
                let scale = (127 + EXPERT_SCALE.log2() as i32) as u8;
                files.push((name.clone(), "U8", vec![t.shape[0], t.shape[1] / 2], codes));
                let shape = blocks(&t.shape);
                let scales = vec![scale; shape.iter().product()];
                files.push((format!("{name}_scale"), "U8", shape, scales));
                continue;
            }
            if name.ends_with("router_biases") {
                files.push((name.clone(), "F32", t.shape.clone(), f32s(&t.values)));
                continue;
            }
            let words = t
                .values
                .iter()
                .flat_map(|&v| gguf::quant::fp32_to_bf16_bits(v).to_le_bytes())
                .collect();
            files.push((name.clone(), "BF16", t.shape.clone(), words));
            if is_scaled(name) {
                let shape = blocks(&t.shape);
                let scales = f32s(&vec![WEIGHT_SCALE; shape.iter().product()]);
                files.push((
                    name.replace(".weight", ".qscale_weight"),
                    "F32",
                    shape,
                    scales,
                ));
            }
        }
        let list: Vec<(&str, &str, &[usize], &[u8])> = files
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(dir.join("model.safetensors"), safetensors::write(&list)).unwrap();
        std::fs::write(dir.join("params.json"), params().to_string()).unwrap();
    }
}

/// llama.cpp's `NemoChonkModel` on the small folder, every weight written in F32 but the
/// next-token block's experts, which its files keep in MXFP4.
struct Converter<'a> {
    folder: &'a BTreeMap<String, Raw>,
    /// The sublayers of each block of the pattern, `M-`, `*E`, `M`...
    blocks: Vec<String>,
    /// The block of each layer of the pattern.
    block_of: Vec<usize>,
}

type Written = (String, Vec<u64>, GgmlType, Vec<u8>);

impl<'a> Converter<'a> {
    fn new(folder: &'a Small) -> Converter<'a> {
        let mut blocks: Vec<String> = Vec::new();
        let mut block_of = Vec::new();
        for c in PATTERN.chars() {
            if matches!(c, 'M' | '*') {
                blocks.push(String::new());
            }
            blocks.last_mut().unwrap().push(c);
            block_of.push(blocks.len() - 1);
        }
        blocks.push("*E".into());
        Converter {
            folder: &folder.0,
            blocks,
            block_of,
        }
    }

    /// `_reorder_updates`: `[head][update][width]` rows to `[update][head][width]`.
    fn reorder(t: &Raw) -> Vec<f32> {
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let width = rows / GDP_HEADS / UPDATES;
        let mut out = Vec::with_capacity(t.values.len());
        for u in 0..UPDATES {
            for h in 0..GDP_HEADS {
                let at = (h * UPDATES + u) * width * cols;
                out.extend_from_slice(&t.values[at..at + width * cols]);
            }
        }
        out
    }

    /// llama.cpp's stem of a folder tensor of a block (`gguf-py/gguf/tensor_mapping.py`).
    fn stem(rest: &str, gdp: bool) -> &'static str {
        match rest {
            "attention_norm.weight" => "attn_norm.weight",
            "attention_connection.reader.read_logit" => "hc_attn_read.weight",
            "attention_connection.writer.write_logit" => "hc_attn_write.weight",
            "attention_connection.writer.discount.retention_logit" => "hc_attn_mix.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "ffn_connection.reader.read_logit" => "hc_ffn_read.weight",
            "ffn_connection.writer.write_logit" => "hc_ffn_write.weight",
            "ffn_connection.writer.discount.retention_logit" => "hc_ffn_mix.weight",
            "shortcut_moe_reader.read_logit" => "hc_moe_read.weight",
            "shortcut_moe_pre_norm.weight" => "ffn_pre_exp_norm.weight",
            "attention.wq.weight" => "attn_q.weight",
            "attention.wk.weight" => "attn_k.weight",
            "attention.wv.weight" => "attn_v.weight",
            "attention.wo.weight" => "attn_output.weight",
            "attention.wo_gate.weight" if gdp => "attn_gate.weight",
            "attention.w_decay.weight" if gdp => "ssm_alpha.weight",
            "attention.w_beta.weight" if gdp => "ssm_beta.weight",
            "attention.decay.A_log" if gdp => "ssm_a.weight",
            "attention.decay.dt_bias" if gdp => "ssm_dt.bias",
            "attention.o_norm.weight" if gdp => "ssm_norm.weight",
            "attention.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
            "attention.indexer.wk.weight" => "indexer.attn_k.weight",
            "attention.indexer.weights_proj.weight" => "indexer.proj.weight",
            "attention.indexer.q_input_norm.weight" => "indexer.q_norm.weight",
            "attention.indexer.q_input_norm.bias" => "indexer.q_norm.bias",
            "attention.indexer.k_norm.weight" => "indexer.k_norm.weight",
            "attention.indexer.k_norm.bias" => "indexer.k_norm.bias",
            "ffn.ffn.w1.weight" => "ffn_up.weight",
            "ffn.ffn.w2.weight" => "ffn_down.weight",
            "gate.weight" => "ffn_gate_inp.weight",
            "router_biases" => "exp_probs_b.bias",
            "routed_expert_down_proj.weight" => "ffn_latent_down.weight",
            "routed_expert_norm.weight" => "ffn_routed_norm.weight",
            "routed_expert_up_proj.weight" => "ffn_latent_up.weight",
            "shared_experts.w1.weight" => "ffn_up_shexp.weight",
            "shared_experts.w2.weight" => "ffn_down_shexp.weight",
            other => panic!("{other}: no stem"),
        }
    }

    /// The expert stacks of block `b`, whose folder prefix is `p`.
    fn experts(&self, b: usize, p: &str, mxfp4: bool) -> Vec<Written> {
        [
            ("w1", "ffn_up_exps", LATENT, EXPERT_FF),
            ("w2", "ffn_down_exps", EXPERT_FF, LATENT),
        ]
        .into_iter()
        .map(|(w, stem, k, rows)| {
            let values: Vec<f32> = (0..EXPERTS)
                .flat_map(|e| {
                    let t = &self.folder[&format!("{p}.experts.{e}.{w}.weight")];
                    t.values.clone()
                })
                .collect();
            let (ty, bytes) = if mxfp4 {
                (GgmlType::MXFP4, mxfp4_blocks(&values))
            } else {
                (GgmlType::F32, le(&values))
            };
            let dims = vec![k as u64, rows as u64, EXPERTS as u64];
            (format!("blk.{b}.{stem}.weight"), dims, ty, bytes)
        })
        .collect()
    }

    /// The tensors of one export: the trunk's (`--no-mtp`) or the next-token block's (`--mtp`).
    fn tensors(&self, mtp: bool) -> Vec<Written> {
        let last = self.blocks.len() - 1;
        let mut out: Vec<Written> = Vec::new();
        let mut f32s = |name: String, shape: &[usize], values: &[f32]| {
            let dims = shape.iter().rev().map(|&d| d as u64).collect();
            out.push((name, dims, GgmlType::F32, le(values)));
        };
        for (name, t) in self.folder {
            let own = name.starts_with("mtp_");
            let whole = match name.as_str() {
                "tok_embeddings.weight" => Some("token_embd.weight".to_string()),
                "output.weight" => Some("output.weight".to_string()),
                "norm.weight" if !mtp => Some("output_norm.weight".to_string()),
                "mtp_linear.weight" => Some(format!("blk.{last}.nextn.eh_proj.weight")),
                "mtp_norm_e.weight" => Some(format!("blk.{last}.nextn.enorm.weight")),
                "mtp_norm_h.weight" => Some(format!("blk.{last}.nextn.hnorm.weight")),
                "mtp_norm.weight" => Some(format!("blk.{last}.nextn.shared_head_norm.weight")),
                _ => None,
            };
            if let Some(name) = whole {
                if !own || mtp {
                    f32s(name, &t.shape, &t.values);
                }
                continue;
            }
            if name == "wide_residual_readout.read_logit" {
                if !mtp {
                    let read: Vec<f32> = t.values.iter().map(|&l| read_factor(l)).collect();
                    f32s("hc_head_read.weight".into(), &t.shape, &read);
                }
                continue;
            }
            if own != mtp || is_expert(name) || name.contains("_conv1d.") || name == "norm.weight" {
                continue;
            }
            let (b, rest) = match name.strip_prefix("mtp_layers.0.") {
                Some(rest) => (last, rest),
                None => {
                    let (l, rest) = name["layers.".len()..].split_once('.').unwrap();
                    (self.block_of[l.parse::<usize>().unwrap()], rest)
                }
            };
            let gdp = self.blocks[b].starts_with('M');
            let to = format!("blk.{b}.{}", Self::stem(rest, gdp));
            let mapped = |f: fn(f32) -> f32| t.values.iter().map(|&l| f(l)).collect::<Vec<f32>>();
            if rest.ends_with(".read_logit") {
                f32s(to, &t.shape, &mapped(read_factor));
            } else if rest.ends_with(".write_logit") {
                f32s(to, &t.shape, &mapped(write_factor));
            } else if rest.ends_with(".retention_logit") {
                let n = t.shape[0];
                let mut mix = vec![0.0; n * n];
                for (i, &l) in t.values.iter().enumerate() {
                    mix[i * (n + 1)] = keep_factor(l, FORGET);
                }
                f32s(to, &[n, n], &mix);
            } else if rest.ends_with(".A_log") {
                f32s(to, &t.shape, &mapped(|a| -a.exp()));
            } else if gdp
                && [
                    "attention.wk.weight",
                    "attention.wv.weight",
                    "attention.w_beta.weight",
                ]
                .contains(&rest)
            {
                f32s(to, &t.shape, &Self::reorder(t));
            } else {
                f32s(to, &t.shape, &t.values);
            }
        }
        for (l, kind) in PATTERN.chars().enumerate().filter(|_| !mtp) {
            if kind == 'M' {
                let conv =
                    |p: &str| &self.folder[&format!("layers.{l}.attention.{p}_conv1d.weight")];
                let (q, k, v) = (conv("q"), conv("k"), conv("v"));
                let values = [q.values.clone(), Self::reorder(k), Self::reorder(v)].concat();
                let rows = q.shape[0] + k.shape[0] + v.shape[0];
                let to = format!("blk.{}.ssm_conv1d.weight", self.block_of[l]);
                f32s(to, &[rows, TAPS], &values);
            }
        }
        if mtp {
            out.extend(self.experts(last, "mtp_layers.0", true));
        } else {
            for (l, _) in PATTERN.chars().enumerate().filter(|&(_, c)| c == 'E') {
                out.extend(self.experts(self.block_of[l], &format!("layers.{}", l - 1), false));
            }
        }
        out
    }

    /// The header's keys (`set_gguf_parameters`).
    fn keys(&self, mtp: bool) -> Vec<(String, Value)> {
        let blocks = &self.blocks[..self.blocks.len() - usize::from(!mtp)];
        let u = |n: usize| Value::U32(u32::try_from(n).unwrap());
        let by_block = |of: &dyn Fn(&str) -> usize| {
            let one = |b: &String| Value::I32(i32::try_from(of(b)).unwrap());
            Value::Array(blocks.iter().map(one).collect())
        };
        let held = |c: char, n: usize| move |b: &str| if b.contains(c) { n } else { 0 };
        let mut keys = vec![
            ("block_count", u(blocks.len())),
            ("context_length", u(256)),
            ("embedding_length", u(DIM)),
            ("feed_forward_length", by_block(&held('-', DENSE_FF))),
            ("attention.head_count", u(HEADS)),
            ("attention.head_count_kv", by_block(&held('*', 1))),
            ("rope.freq_base", Value::F32(10000.0)),
            ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("attention.key_length", u(HEAD_DIM)),
            ("attention.value_length", u(HEAD_DIM)),
            ("vocab_size", u(VOCAB)),
            ("expert_count", u(EXPERTS)),
            ("expert_used_count", u(2)),
            ("expert_shared_count", u(1)),
            (
                "expert_feed_forward_length",
                by_block(&held('E', EXPERT_FF)),
            ),
            ("expert_weights_scale", Value::F32(3.16)),
            ("expert_weights_norm", Value::Bool(true)),
            ("expert_gating_func", u(2)),
            ("moe_latent_size", u(LATENT)),
            ("attention.indexer.head_count", u(INDEX_HEADS)),
            ("attention.indexer.key_length", u(INDEX_DIM)),
            ("attention.indexer.top_k", u(8)),
            ("attention.layer_norm_epsilon", Value::F32(1e-6)),
            ("ssm.conv_kernel", u(TAPS)),
            ("ssm.group_count", u(GDP_HEADS)),
            ("ssm.state_size", u(GDP_QK)),
            ("ssm.time_step_rank", u(GDP_HEADS)),
            ("ssm.inner_size", u(GDP_HEADS * GDP_V)),
            ("router_bias_space", Value::String("score".into())),
            ("hyper_connection.count", u(3)),
        ];
        if mtp {
            keys.push(("nextn_predict_layers", u(1)));
        }
        let word = Value::String("nemochonk".into());
        [("general.architecture".to_string(), word)]
            .into_iter()
            .chain(keys.into_iter().map(|(k, v)| (format!("nemochonk.{k}"), v)))
            .collect()
    }

    fn write(&self, mtp: bool, path: &Path) {
        let tensors = self.tensors(mtp);
        let decls = tensors
            .iter()
            .map(|(name, dims, ty, bytes)| TensorDecl {
                name: name.clone(),
                dims: dims.clone(),
                type_id: ty.as_u32(),
                nbytes: bytes.len() as u64,
            })
            .collect();
        let layout = Layout::new(&self.keys(mtp), decls).unwrap();
        let mut w = Writer::new(std::fs::File::create(path).unwrap(), layout).unwrap();
        for (name, _, _, bytes) in &tensors {
            w.tensor(name, bytes).unwrap();
        }
        w.finish().unwrap();
    }
}

fn le(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// `values` as ggml's MXFP4 blocks: the scale's exponent byte, then 32 codes, value `i` and
/// `i + 16` in one byte.
fn mxfp4_blocks(values: &[f32]) -> Vec<u8> {
    let (blocks, _) = values.as_chunks::<32>();
    let mut out = Vec::new();
    for block in blocks {
        let code = |v: f32| {
            let m = v.abs() / EXPERT_SCALE;
            let c = FP4.iter().position(|&x| x == m).expect("a four-bit value") as u8;
            c | if v.is_sign_negative() { 8 } else { 0 }
        };
        out.push((127 + EXPERT_SCALE.log2() as i32) as u8);
        out.extend((0..16).map(|i| code(block[i]) | code(block[i + 16]) << 4));
    }
    out
}

/// A directory of this test's own, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let path = std::env::temp_dir().join(format!("m5nemo-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Dir(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn widen(part: &Part<'_>) -> Vec<f32> {
    let info = &part.info;
    let k = info.dims[0] as usize;
    let n = info.dims.iter().product::<u64>() as usize;
    let bytes = part.spans().concat();
    let row = bytes.len() / (n / k);
    let mut out = vec![0.0f32; n];
    for (src, dst) in bytes.chunks_exact(row).zip(out.chunks_exact_mut(k)) {
        gguf::quant::dequant_row(info.ty, src, dst).unwrap();
    }
    out
}

/// Every tensor of `hp` in `source`, widened.
fn all_of<S: Source>(hp: &Hparams, source: &S) -> BTreeMap<String, (Vec<u64>, Vec<u32>)> {
    let tensors = SourceTensors::new(source).unwrap();
    hp.tensors()
        .into_iter()
        .map(|(name, dims)| {
            let part = tensors.part(&name).unwrap();
            let bits = widen(&part).into_iter().map(f32::to_bits).collect();
            (name, (dims, bits))
        })
        .collect()
}

fn logits<S: Source>(hp: &Hparams, source: &S) -> Vec<u32> {
    let tensors = SourceTensors::new(source).unwrap();
    let model = Model::bind(hp.clone(), &tensors, Options::default()).unwrap();
    let ids = [3, 17, 5, 17, 49, 0, 21, 22, 23, 30, 31, 2];
    let mut session = model.new_session();
    let all = Capture {
        taps: true,
        all_positions: false,
    };
    let pass = model.pass(&mut session, &ids, all).unwrap();
    let step = model.step(&mut session, 7, all).unwrap();
    [pass.logits, step.logits]
        .concat()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn the_folder_and_the_gguf_are_one_model() {
    let small = Small::new();
    let dir = Dir::new("folder");
    small.write_folder(&dir.0);
    let folder = folder::open_untokenized::<Stored>(&dir.0, Ask::default()).unwrap();
    let hp = Hparams::read(&folder.header).unwrap();
    assert_eq!((hp.n_trunk, hp.n_nextn), (8, 1));

    let files = Dir::new("gguf");
    let trunk = files.0.join("small.gguf");
    let converter = Converter::new(&small);
    converter.write(false, &trunk);
    let alone = Split::open(&trunk).unwrap();
    converter.write(true, &files.0.join("its-block.gguf"));
    let split = Split::open(&trunk).unwrap();
    assert_eq!(split.architecture(), Some("mistral5"));
    assert_eq!(split.file_architecture(), Some("nemochonk"));
    assert_eq!(
        Hparams::read(&split).unwrap(),
        hp,
        "the two headers' descriptions"
    );
    assert_eq!(unread_keys(&split), Vec::<String>::new());

    let ours = all_of(&hp, &folder.source);
    let theirs = all_of(&hp, &split);
    let apart: Vec<&String> = ours
        .iter()
        .filter(|(n, t)| theirs[*n] != **t)
        .map(|(n, _)| n)
        .collect();
    assert!(apart.is_empty(), "tensors that differ: {apart:?}");
    assert_eq!(
        split.iter_tensors().count(),
        ours.len(),
        "no tensor beyond the description's"
    );

    let want = logits(&hp, &folder.source);
    let first = f32::from_bits(want[0]);
    assert!(want.iter().all(|&b| f32::from_bits(b).is_finite()));
    assert!(
        want.iter().any(|&b| f32::from_bits(b) != first),
        "one value everywhere"
    );
    assert_eq!(logits(&hp, &split), want, "the logits' bits");
    // The trunk without the block's file is the model without a draft.
    let hp = Hparams::read(&alone).unwrap();
    assert_eq!((hp.n_trunk, hp.n_nextn), (8, 0));
    assert_eq!(logits(&hp, &alone), want);
}
