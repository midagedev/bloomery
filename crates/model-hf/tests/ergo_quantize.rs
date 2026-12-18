//! Amazon Ergo in `bloomery-quantize`: a checkpoint folder (`model_type: ergo`) quantized to the
//! GGUF of the ggml-org file (`ggml-org/Ergo-GGUF`), host only. The quantizer's plan, rules and
//! writer are the crate's; the input is the folder as `--hf` reads it (`quantize_source::open`: the
//! split `prepare` writes of it), and the rule `ffn_(up|down)_exps\.weight$=mxfp4` keeps the routed
//! stacks in the checkpoint's MXFP4.
//!
//! The clauses, on a toy folder of both block kinds with bytes in every stored format
//! ([`a_toy_ergo_folder_quantizes_to_the_gguf_of_the_ggml_org_file`], any machine) and on the
//! fixture cut ([`hw_the_ergo_cut_quantizes_to_the_gguf_of_the_ggml_org_file`], the fixture root's
//! `ergo`, `ERGOQ_CUT` to name another; `ERGOQ_OUT` names a path the GGUF is kept at):
//!
//! - (a) the structure: every tensor under the name, the dims and the type of the ggml-org file's
//!   table ([`common::expected_tensors`]), each a type the reader's list holds for its stem;
//! - (b) the recurrence, the routed stacks: expert by expert, the GGUF's bytes are the
//!   checkpoint's planes block for block — every scale byte and every E2M1 code kept, the
//!   nibbles moved as ggml's MXFP4 block holds them ([`common::Plane::blocks`]) — and decode to
//!   the OCP MXFP4 value of the stored planes ([`common::Plane::values`]);
//! - (c) the recurrence, the rest: every Q8_0 matrix is ggml's reference Q8_0 over the
//!   checkpoint's values (the shared expert's `[in, out]` matrices transposed), every F32 tensor
//!   the checkpoint's values, and the residual gate's fold within eight units of the last place;
//! - (d) the keys: the ggml-org file's keys a reader takes, each at the config's value;
//! - (e) the debuggability: `--plan` prints and writes nothing; a tensor the map does not know, a
//!   half residual pair, a scale byte that is no scale, a config of another shape and a shard
//!   still arriving each refuse or say by name.

#[path = "common/ergo_quantize.rs"]
mod common;
#[path = "common/prepare_bin.rs"]
mod prepare_bin;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use common::*;
use gguf::arch::ergo::allowed_types;
use gguf::quant::{GgmlType, Q8Block, bf16_bits_to_f32, dequant_row};
use gguf::{GgmlType as Ty, Split, Value};
use quantize::cli::{Args, HfInput, Parsed, parse};
use quantize::run::Summary;
use safetensors::{Dtype, Folder};
use serde_json::json;

/// The 56 keys of the ggml-org file's first shard, in its order.
const GGML_ORG_KEYS: [&str; 56] = [
    "general.architecture",
    "general.type",
    "general.sampling.top_p",
    "general.sampling.temp",
    "general.name",
    "general.finetune",
    "general.size_label",
    "general.license",
    "general.license.name",
    "general.license.link",
    "general.base_model.count",
    "general.base_model.0.name",
    "general.base_model.0.organization",
    "general.base_model.0.repo_url",
    "general.tags",
    "general.languages",
    "ergo.block_count",
    "ergo.context_length",
    "ergo.embedding_length",
    "ergo.feed_forward_length",
    "ergo.attention.head_count",
    "ergo.attention.head_count_kv",
    "ergo.rope.freq_base",
    "ergo.attention.layer_norm_rms_epsilon",
    "ergo.expert_count",
    "ergo.expert_used_count",
    "ergo.attention.key_length",
    "ergo.attention.value_length",
    "general.file_type",
    "ergo.leading_dense_block_count",
    "ergo.expert_feed_forward_length",
    "ergo.expert_shared_feed_forward_length",
    "ergo.expert_shared_count",
    "ergo.expert_gating_func",
    "ergo.expert_weights_norm",
    "ergo.expert_weights_scale",
    "ergo.attention.sliding_window",
    "ergo.attention.sliding_window_pattern",
    "general.quantization_version",
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.scores",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
    "tokenizer.chat_template",
    "tokenizer.ggml.clean_spaces",
    "tokenizer.ggml.add_space_prefix",
    "split.no",
    "split.count",
    "split.tensors.count",
];

/// The ggml-org keys that describe the release (its name, licence, base model and tags) and say
/// how that file was split: what no reader of the model takes, and what a file written from a
/// checkpoint folder does not carry.
const RELEASE_KEYS: [&str; 18] = [
    "general.type",
    "general.sampling.top_p",
    "general.sampling.temp",
    "general.name",
    "general.finetune",
    "general.size_label",
    "general.license",
    "general.license.name",
    "general.license.link",
    "general.base_model.count",
    "general.base_model.0.name",
    "general.base_model.0.organization",
    "general.base_model.0.repo_url",
    "general.tags",
    "general.languages",
    "split.no",
    "split.count",
    "split.tensors.count",
];

/// The arguments of a run from the folder `dir` to `out` under the file type Q8_0, host only;
/// `rules` names a rules file when there is one.
fn args(dir: &Path, out: &Path, rules: Option<&Path>) -> Args {
    let mut a: Vec<String> = vec![
        "--hf".into(),
        dir.display().to_string(),
        "--hf-arch".into(),
        "ergo".into(),
        "--cpu".into(),
    ];
    if let Some(r) = rules {
        a.extend(["--tensor-type-file".into(), r.display().to_string()]);
    }
    a.extend([out.display().to_string(), "Q8_0".into()]);
    let Parsed::Run(args) = parse(a).unwrap_or_else(|e| panic!("the command line: {e}")) else {
        panic!("not a run");
    };
    args
}

/// The rule file of the bootstrap mix: the routed stacks stay MXFP4, the rest takes the file type.
fn keep_mxfp4(work: &Path) -> PathBuf {
    let rules = work.join("keep-mxfp4.txt");
    std::fs::write(&rules, "ffn_(up|down)_exps\\.weight$=mxfp4\n").unwrap();
    rules
}

/// The folder `dir` as `--hf --hf-arch ergo` reads it.
fn hf_source(dir: &Path) -> quantize::Result<Box<dyn quantize::source::Source + Send>> {
    hf_source_as(dir, "ergo")
}

/// The folder `dir` as `--hf --hf-arch WORD` reads it.
fn hf_source_as(
    dir: &Path,
    word: &str,
) -> quantize::Result<Box<dyn quantize::source::Source + Send>> {
    model_hf::quantize_source::open(&HfInput {
        dir: dir.to_path_buf(),
        arch: Some(word.to_string()),
        drop: vec![],
        shard_gib: 48,
    })
}

/// Quantize `dir` to `out` as `a` asks, the folder read through `--hf`'s own source; the run's
/// lines and its summary.
fn quantize(dir: &Path, a: &Args) -> (Vec<String>, Summary) {
    let mut lines = Vec::new();
    let s = quantize::run::prepare_from(a, hf_source(dir).unwrap_or_else(|e| panic!("{e}")))
        .and_then(|prep| {
            quantize::run(a, prep, &mut quantize::host::HostBackend::new(), &mut |l| {
                lines.push(l.to_string())
            })
        })
        .unwrap_or_else(|e| panic!("{}: {e}\n{}", dir.display(), lines.join("\n")));
    (lines, s)
}

/// A GGUF file opened as one.
fn gguf(path: &Path) -> Split {
    match model_hf::ModelFile::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())) {
        model_hf::ModelFile::Gguf(split) => split,
        model_hf::ModelFile::Folder(_) => panic!("{}: a GGUF", path.display()),
    }
}

fn config_of(folder: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(folder.join("config.json")).unwrap()).unwrap()
}

fn without_split(keys: &[(String, Value)]) -> Vec<(String, Value)> {
    keys.iter()
        .filter(|(k, _)| !k.starts_with("split."))
        .cloned()
        .collect()
}

/// The refusal of `r`, which must be one.
fn refused<T>(r: quantize::Result<T>) -> String {
    match r {
        Ok(_) => panic!("read clean where a refusal was looked for"),
        Err(e) => e.to_string(),
    }
}

/// A fresh work directory under `ERGOQ_WORK`, else the temp dir, named for the calling test.
fn work_dir(tag: &str) -> PathBuf {
    let base = std::env::var_os("ERGOQ_WORK").map_or_else(std::env::temp_dir, PathBuf::from);
    let d = base.join(format!("ergoq-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

// ---------------------------------------------------------------------------------------------
// The recurrence: the checkpoint's values, by hand

/// The stored F32 or BF16 tensor `name` of `planes` as the rows the GGUF holds: each value
/// widened exactly. A tensor stored `[in, out]` (`transpose`) has a row an output, the
/// checkpoint's column.
fn made_rows(planes: &Folder, name: &str, transpose: bool) -> Vec<Vec<f32>> {
    let raw = planes.raw(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let flat: Vec<f32> = match raw.dtype {
        Dtype::F32 => raw
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Dtype::Bf16 => raw
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_bits_to_f32(u16::from_le_bytes(*b)))
            .collect(),
        d => panic!("{name}: {d:?}"),
    };
    let cols = *raw.shape.last().expect("a shape");
    if !transpose {
        return flat.chunks_exact(cols).map(<[f32]>::to_vec).collect();
    }
    let rows = flat.len() / cols;
    (0..cols)
        .map(|o| (0..rows).map(|i| flat[i * cols + o]).collect())
        .collect()
}

/// The stored F32 tensor `name` of `planes`, as f32.
fn f32s(planes: &Folder, name: &str) -> Vec<f32> {
    let raw = planes.raw(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(raw.dtype, Dtype::F32, "{name}");
    raw.bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// The stored tensor a Q8_0 tensor of the GGUF is made of, and whether its rows are transposed:
/// every matrix the file type writes, as the checkpoint names it (`layers.L.` of a block's).
fn q8_source(name: &str) -> (String, bool) {
    let (l, stem) = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .unwrap_or(("", name));
    let stored = |rest: &str| {
        if l.is_empty() {
            rest.to_string()
        } else {
            format!("layers.{l}.{rest}")
        }
    };
    match stem {
        "token_embd.weight" => (stored("tok_embeddings.weight"), false),
        "output.weight" => (stored("output.weight"), false),
        "attn_qkv.weight" => (stored("attention.wqkv.weight"), false),
        "attn_output.weight" => (stored("attention.wo.weight"), false),
        "ffn_up.weight" => (stored("feed_forward.up.weight"), false),
        "ffn_down.weight" => (stored("feed_forward.down.weight"), false),
        "ffn_up_shexp.weight" => (stored("feed_forward.shared_up_proj"), true),
        "ffn_down_shexp.weight" => (stored("feed_forward.shared_down_proj"), true),
        other => panic!("{other}: not a matrix the file type writes Q8_0"),
    }
}

/// The largest error a Q8_0 block makes against the values `x` it was written from, as ggml's
/// reference rule derives it (`Q8Block::quantize_ref`: `d = amax / 127`, stored as the f16 `D`;
/// a value reads back `D * q`): under `d * (1/2 + 127 * 2^-23) + 127 * max(d * 2^-11, 2^-25)`.
fn q8_0_band(amax: f32) -> f32 {
    let d = amax / 127.0;
    d * (0.5 + 127.0 * f32::EPSILON)
        + 127.0 * (d * 2.0f32.powi(-11)).max(2.0f32.powi(-25)) * (1.0 + f32::EPSILON)
}

/// `written`, a Q8_0 tensor of `ne0` values a row, against the rows `x` it was written from:
/// every block the reference rule's bytes, every value within its block's band. Returns the
/// largest `|y - x| / band`.
fn assert_q8_0(name: &str, x: &[Vec<f32>], written: &[u8], ne0: usize) -> f32 {
    let row = ne0 / 32 * 34;
    assert_eq!(written.len(), x.len() * row, "{name}: bytes");
    let mut v = vec![0.0f32; ne0];
    let mut worst = 0.0f32;
    for (r, x) in x.iter().enumerate() {
        assert_eq!(x.len(), ne0, "{name}: row {r}");
        let y = &written[r * row..][..row];
        dequant_row(Ty::Q8_0, y, &mut v).unwrap();
        for (b, x) in x.chunks(32).enumerate() {
            let block: &[f32; 32] = x.try_into().unwrap();
            let want = Q8Block::quantize_ref(block)
                .expect("a finite block with an f16 scale")
                .to_bytes();
            assert_eq!(
                &y[b * 34..(b + 1) * 34],
                &want[..],
                "{name}: row {r} block {b}: not the reference rule's bytes"
            );
            let band = q8_0_band(block.iter().fold(0.0f32, |a, v| a.max(v.abs())));
            for (j, (x, y)) in block.iter().zip(&v[b * 32..][..32]).enumerate() {
                let err = (y - x).abs();
                assert!(
                    err <= band,
                    "{name}: row {r} block {b} value {j}: {y} against {x} is off by {err}, the band {band}"
                );
                worst = worst.max(err / band);
            }
        }
    }
    worst
}

/// Whether `a` and `b` are within `n` units of the last place of the two (a zero's sign is
/// nothing).
fn within_ulp(a: f32, b: f32, n: u64) -> bool {
    if a == b {
        return true;
    }
    // The bits in the order of the values: a positive's up from zero, a negative's down.
    let order = |x: f32| {
        let bits = i64::from(x.to_bits());
        if bits < 0 { i64::MIN - bits } else { bits }
    };
    order(a).abs_diff(order(b)) <= n
}

/// The residual gate's fold of the stored pair, from the definition: the post-branch norm is the
/// stored norm times `σ(w)`, the scale of the stream `sqrt(1 + σ(w)) · exp(−½ softplus(w))`, the
/// checkpoint's `w`.
fn gate(norm: f32, w: f32, scale: bool) -> f32 {
    let branch = 1.0 / (1.0 + (-w).exp());
    let softplus = if w > 20.0 { w } else { (1.0 + w.exp()).ln() };
    if scale {
        (1.0 + branch).sqrt() * (-0.5 * softplus).exp()
    } else {
        norm * branch
    }
}

/// Clauses (a) to (d) on the GGUF at `at`, written from the checkpoint folder `folder` at the
/// widths of its `config.json` (the toy's or the cut's): every tensor under the ggml-org file's
/// name, dims and type; the routed stacks the checkpoint's planes; every other tensor the
/// checkpoint's values; the keys the config's. Returns how many Q8_0 and MXFP4 tensors it holds.
fn prove(folder: &Path, at: &Path) -> (usize, usize) {
    let split = gguf(at);
    let config = config_of(folder);
    let planes = Folder::open(folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display()));
    let f = |key: &str| usize::try_from(config[key].as_u64().expect(key)).unwrap();
    let (layers, dense, hidden, experts, ff) = (
        f("num_hidden_layers"),
        f("num_dense_blocks"),
        f("hidden_size"),
        f("num_experts"),
        f("moe_intermediate_size"),
    );

    // (a) the structure.
    let got: BTreeMap<String, (Vec<u64>, GgmlType)> = split
        .iter_tensors()
        .map(|(_, t)| (t.name.clone(), (t.dims.clone(), t.ty)))
        .collect();
    assert_eq!(
        split.iter_tensors().count(),
        got.len(),
        "a tensor's name is twice in the file"
    );
    assert_eq!(got, expected_tensors(&config), "the ggml-org table");
    for (name, (_, ty)) in &got {
        let allowed = allowed_types(quantize::fit::stem_of(name))
            .unwrap_or_else(|| panic!("{name}: the reader has no list"));
        assert!(
            allowed.contains(ty),
            "{name} is {ty:?}; the reader takes {allowed:?}"
        );
    }
    let n_q8 = got.values().filter(|(_, ty)| *ty == Ty::Q8_0).count();
    let n_mx = got.values().filter(|(_, ty)| *ty == Ty::MXFP4).count();
    println!(
        "clause (a) {} tensors, each the ggml-org file's name, dims and type (Q8_0 {n_q8}, MXFP4 {n_mx}): PASS",
        got.len()
    );

    // (b) the routed stacks: the checkpoint's planes block for block, and their OCP value.
    let mut values = 0u64;
    for l in dense..layers {
        for (stem, source, rows, k) in [
            ("ffn_up_exps.weight", "feed_forward.up_proj", ff, hidden),
            ("ffn_down_exps.weight", "feed_forward.down_proj", hidden, ff),
        ] {
            let name = format!("blk.{l}.{stem}");
            let (_, t) = split
                .find(&name)
                .unwrap_or_else(|| panic!("{name} is not a tensor of the file"));
            assert_eq!(t.ty, Ty::MXFP4, "{name}");
            let [codes, scales] = [source, &format!("{source}_scale")].map(|s| {
                planes
                    .raw(&format!("layers.{l}.{s}"))
                    .unwrap_or_else(|e| panic!("layers.{l}.{s}: {e}"))
            });
            assert_eq!(
                (codes.shape, scales.shape),
                (&[experts, rows, k / 2][..], &[experts, rows, k / 32][..]),
                "layers.{l}.{source}"
            );
            let plane = Plane {
                rows,
                k,
                codes: codes.bytes,
                scales: scales.bytes,
            };
            let written = split.data(&name).unwrap();
            let per = rows * (k / 32) * 17;
            assert_eq!(written.len(), experts * per, "{name}");
            let mut v = vec![0.0f32; k];
            for e in 0..experts {
                let got = &written[e * per..(e + 1) * per];
                assert_same_bytes(got, &plane.blocks(e), format!("{name}: expert {e}"));
                let want = plane.values(e);
                for (r, w) in want.chunks_exact(k).enumerate() {
                    dequant_row(Ty::MXFP4, &got[r * (k / 32 * 17)..][..k / 32 * 17], &mut v)
                        .unwrap();
                    assert_same_f32s(&v, w, format!("{name}: expert {e} row {r}"));
                }
                values += (rows * k) as u64;
            }
        }
    }
    println!(
        "clause (b) {} expert stacks ({values} values) are the checkpoint's MXFP4 blocks and decode to the OCP value: PASS",
        2 * (layers - dense)
    );

    // (c) the rest: every Q8_0 matrix the reference rule over the checkpoint's values.
    let mut worst = 0.0f32;
    for (_, t) in split.iter_tensors().filter(|(_, t)| t.ty == Ty::Q8_0) {
        let (source, transpose) = q8_source(&t.name);
        let x = made_rows(&planes, &source, transpose);
        worst = worst.max(assert_q8_0(
            &t.name,
            &x,
            split.data(&t.name).unwrap(),
            usize::try_from(t.dims[0]).unwrap(),
        ));
    }
    // The F32 tensors: the checkpoint's vectors and its expert norm, the router widened and
    // transposed, the residual gate's fold.
    let mut folded = 0usize;
    for (_, t) in split.iter_tensors().filter(|(_, t)| t.ty == Ty::F32) {
        let got = split.data(&t.name).unwrap();
        let (l, stem) = t
            .name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .map_or((None, t.name.as_str()), |(l, s)| (Some(l), s));
        let stored = |rest: &str| match l {
            Some(l) => f32s(&planes, &format!("layers.{l}.{rest}")),
            None => f32s(&planes, rest),
        };
        let same = |x: Vec<f32>| assert_same_bytes(got, &f32_bytes(&x), &t.name);
        match (l, stem) {
            (None, "output_norm.weight") => same(stored("norm.weight")),
            (Some(_), "attn_norm.weight") => same(stored("attention_norm.weight")),
            (Some(_), "ffn_norm.weight") => same(stored("ffn_norm.weight")),
            (Some(_), "attn_q_norm.weight") => same(stored("attention.q_norm.weight")),
            (Some(_), "attn_k_norm.weight") => same(stored("attention.k_norm.weight")),
            (Some(_), "ffn_post_shexp_norm.weight") => {
                same(stored("feed_forward.shared_expert_output_norm.scale"));
            }
            (Some(_), "exp_probs_b.bias") => same(stored("feed_forward.router_bias")),
            (Some(_), "ffn_post_exp_norm.weight") => {
                same(stored("feed_forward.expert_output_norm.scale"));
            }
            (Some(l), "ffn_gate_inp.weight") => {
                // An expert's row is its inputs: the checkpoint's column, BF16 widened exactly.
                same(
                    made_rows(
                        &planes,
                        &format!("layers.{l}.feed_forward.gate_kernel"),
                        true,
                    )
                    .concat(),
                );
            }
            (
                Some(_),
                "post_attention_norm.weight"
                | "attn_resid_scale.weight"
                | "post_ffw_norm.weight"
                | "ffn_resid_scale.weight",
            ) => {
                let (norm, gate_w, scale) = match stem {
                    "post_attention_norm.weight" => (
                        "post_attention_norm.weight",
                        "post_attention_residual.scale",
                        false,
                    ),
                    "attn_resid_scale.weight" => (
                        "post_attention_norm.weight",
                        "post_attention_residual.scale",
                        true,
                    ),
                    "post_ffw_norm.weight" => {
                        ("post_ffn_norm.weight", "post_ffn_residual.scale", false)
                    }
                    _ => ("post_ffn_norm.weight", "post_ffn_residual.scale", true),
                };
                let (norm, w) = (stored(norm), stored(gate_w));
                assert_eq!(
                    (norm.len(), got.len()),
                    (hidden, hidden * 4),
                    "{name}",
                    name = t.name
                );
                for i in 0..hidden {
                    let y = f32::from_le_bytes(got[i * 4..][..4].try_into().unwrap());
                    let want = gate(norm[i], w[i], scale);
                    assert!(
                        within_ulp(y, want, 8),
                        "{}[{i}]: {y} ({:#010x}) against the fold {want} ({:#010x})",
                        t.name,
                        y.to_bits(),
                        want.to_bits()
                    );
                }
                folded += 1;
            }
            _ => panic!("{}: not an F32 tensor of the ggml-org file", t.name),
        }
    }
    println!(
        "clause (c) {n_q8} Q8_0 tensors are the reference rule's bytes over the checkpoint's values (the largest error {worst:.3} of its band), every F32 tensor the checkpoint's values, {folded} the residual gate's fold: PASS"
    );

    // (d) the keys: the ggml-org file's keys a reader takes, each at the config's value.
    let keys = without_split(split.keys());
    // The `bloomery.fixture.*` keys of a cut folder ride into the split as the folder holds them
    // (the fixture tier reads the file as the fixture it is); a folder that holds none writes none.
    let (fixture, keys): (Vec<_>, Vec<_>) = keys
        .into_iter()
        .partition(|(k, _)| k.starts_with("bloomery.fixture."));
    assert_eq!(
        fixture,
        refset::fixture::folder_values(folder).unwrap(),
        "the folder's fixture keys, by value"
    );
    let mut names: Vec<&str> = keys.iter().map(|(k, _)| k.as_str()).collect();
    let mut want: Vec<&str> = GGML_ORG_KEYS
        .iter()
        .filter(|k| !RELEASE_KEYS.contains(k))
        .copied()
        .collect();
    // One key more than the ggml-org file holds: the folder's generation stop ids, which keep
    // serving's loader from ending generation at the pieces the reference names as an end
    // (`<end_of_turn>`, `</s>`) as the file's reader does.
    want.push("tokenizer.ggml.eog_token_ids");
    names.sort_unstable();
    want.sort_unstable();
    assert_eq!(names, want, "the keys a reader of the model takes");
    assert_eq!(
        split.value("general.architecture"),
        Some(&Value::String("ergo".into()))
    );
    for (k, v) in expected_arch_keys(&config) {
        assert_eq!(split.value(&k), Some(&v), "{k}");
    }
    assert_eq!(
        split.value("general.file_type"),
        Some(&Value::U32(7)),
        "Q8_0"
    );
    assert_eq!(
        split.value("general.quantization_version"),
        Some(&Value::U32(2))
    );
    // The vocabulary: the toy's by value; a folder of the released vocabulary at the ggml-org
    // file's scalars and first pieces.
    if config["vocab_size"].as_u64() == Some(VOCAB as u64) {
        for (k, v) in expected_toy_tokenizer_keys() {
            assert_eq!(split.value(&k), Some(&v), "{k}");
        }
        // The folder's stop ids, and serving's tokenizer over the file: it ends generation at
        // those two and splits a text on the control pieces and on the three plain added tokens
        // of `tokenizer.json` (`<tool>`, `<end_of_turn>`, `</s>`), as HF does: each is one id,
        // where the pieces alone would spell `<tool>` as its characters.
        assert_eq!(
            split.value("tokenizer.ggml.eog_token_ids"),
            Some(&Value::Array(vec![Value::U32(1), Value::U32(5)]))
        );
        let served = tokenizer::Tokenizer::from_keys(split.keys()).unwrap();
        assert_eq!(served.eog(), [1, 5]);
        let mut split = served.special_tokens().to_vec();
        split.sort_unstable();
        assert_eq!(split, [0, 1, 2, 3, 5, 13, 15, 16, 17]);
        for (text, id) in [("<tool>", 15), ("<end_of_turn>", 16), ("</s>", 17)] {
            assert_eq!(served.encode(text, false, true), [id], "{text}");
        }
        assert_eq!(served.encode("<tool>", false, false), [15]);
        let side = served.encode("▁hello world", false, false);
        assert_eq!(
            served.encode("▁hello world<tool>▁hello world", false, false),
            [side.clone(), vec![15], side].concat(),
            "a plain added token splits the text it stands in"
        );
    } else {
        let Value::Array(tokens) = split.value("tokenizer.ggml.tokens").unwrap() else {
            panic!("tokenizer.ggml.tokens");
        };
        let Value::Array(types) = split.value("tokenizer.ggml.token_type").unwrap() else {
            panic!("tokenizer.ggml.token_type");
        };
        let Value::Array(scores) = split.value("tokenizer.ggml.scores").unwrap() else {
            panic!("tokenizer.ggml.scores");
        };
        let vocab = config["vocab_size"].as_u64().unwrap() as usize;
        assert_eq!(
            (tokens.len(), types.len(), scores.len()),
            (vocab, vocab, vocab)
        );
        let first: Vec<&str> = tokens[..8]
            .iter()
            .map(|t| match t {
                Value::String(s) => s.as_str(),
                _ => panic!("{t:?}"),
            })
            .collect();
        assert_eq!(
            first,
            [
                "<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<2mass>", "[@BOS@]", "<ctrl0>"
            ]
        );
        let types: Vec<i32> = types[..8]
            .iter()
            .map(|t| match t {
                Value::I32(x) => *x,
                _ => panic!("{t:?}"),
            })
            .collect();
        // `<mask>`, `<2mass>` and `[@BOS@]` are plain added tokens of the released
        // `tokenizer.json`, NORMAL in the ggml-org file and USER_DEFINED here ([derived]: the
        // box-side branch is not run on this machine).
        assert_eq!(types, [3, 3, 3, 2, 4, 4, 4, 3]);
        assert!(scores[..8].iter().all(|s| s.as_f32() == Some(0.0)));
        for (k, want) in [
            ("tokenizer.ggml.model", Value::String("llama".into())),
            ("tokenizer.ggml.pre", Value::String("default".into())),
            ("tokenizer.ggml.bos_token_id", Value::U32(2)),
            ("tokenizer.ggml.eos_token_id", Value::U32(248)),
            ("tokenizer.ggml.unknown_token_id", Value::U32(3)),
            ("tokenizer.ggml.padding_token_id", Value::U32(0)),
            ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
            ("tokenizer.ggml.add_eos_token", Value::Bool(false)),
            ("tokenizer.ggml.clean_spaces", Value::Bool(false)),
            ("tokenizer.ggml.add_space_prefix", Value::Bool(false)),
        ] {
            assert_eq!(split.value(k), Some(&want), "{k}");
        }
    }
    println!(
        "clause (d) {} keys, the ggml-org file's that a reader takes, each at the config's: PASS",
        keys.len()
    );
    (n_q8, n_mx)
}

/// The toy folder quantized through the plan: the clauses (a) to (d) on its GGUF.
#[test]
fn a_toy_ergo_folder_quantizes_to_the_gguf_of_the_ggml_org_file() {
    let work = work_dir("toy");
    let folder = work.join("ergo-toy");
    write_toy_folder(&folder);
    let out = work.join("toy.gguf");
    let (lines, s) = quantize(&folder, &args(&folder, &out, Some(&keep_mxfp4(&work))));
    let (n_q8, n_mx) = prove(&folder, &out);
    assert_eq!(
        (s.quantized, s.files.len()),
        (n_q8, 1),
        "{}",
        lines.join("\n")
    );
    assert_eq!(n_mx, 2 * (LAYERS - DENSE_LAYERS));
    let stored: usize = toy_tensors().iter().map(|t| t.3.len()).sum();
    println!(
        "toy: {stored} B stored, {} B out, {n_q8} tensors Q8_0, {n_mx} MXFP4 stacks, the run {:.1} s",
        std::fs::metadata(&out).unwrap().len(),
        s.wall_s
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// The fixture cut (`ERGOQ_CUT`, else the fixture root's `ergo`, the folder `fixture cut` writes
/// from `tools/fixture-cuts/ergo.json`; a folder of another layer count is the released one, which
/// is the lead's run). `ERGOQ_OUT` names where the GGUF is kept, else a work directory's.
#[test]
#[ignore = "hw: the ergo fixture cut (default <fixture root>/ergo, /models/fixtures/ergo)"]
fn hw_the_ergo_cut_quantizes_to_the_gguf_of_the_ggml_org_file() {
    let folder = cut_folder();
    let work = work_dir("cut");
    let out = std::env::var_os("ERGOQ_OUT")
        .filter(|o| !o.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| work.join("ergo-cut.gguf"));
    assert!(
        out.parent().is_some_and(Path::is_dir),
        "{}: the output's directory does not exist",
        out.display()
    );
    let (lines, s) = quantize(&folder, &args(&folder, &out, Some(&keep_mxfp4(&work))));
    let (n_q8, n_mx) = prove(&folder, &out);
    assert_eq!(
        (s.quantized, s.files.len()),
        (n_q8, 1),
        "{}",
        lines.join("\n")
    );
    // A cut folder's fixture keys ride into the GGUF, so the fixture tier opens it as the fixture.
    let split = gguf(&out);
    let carried: Vec<(String, Value)> = split
        .keys()
        .iter()
        .filter(|(k, _)| k.starts_with("bloomery.fixture."))
        .cloned()
        .collect();
    assert_eq!(
        carried,
        refset::fixture::folder_values(&folder).unwrap(),
        "the folder's fixture keys"
    );
    assert_eq!(
        refset::fixture::keys(&out).unwrap(),
        refset::fixture::keys(&first_shard(&folder)).unwrap(),
        "the GGUF's `# fixture` line is the cut's"
    );
    let planes = Folder::open(&folder).unwrap();
    let stored: u64 = planes
        .names()
        .map(|n| planes.raw(n).unwrap().bytes.len() as u64)
        .sum();
    println!(
        "the cut: {stored} B of tensor data, {n_q8} tensors Q8_0, {n_mx} MXFP4 stacks, {} B out, the run {:.1} s",
        std::fs::metadata(&out).unwrap().len(),
        s.wall_s
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// The cut's first shard, `model-00001-of-N.safetensors` (`fixture cut` packs whole layers into
/// shards of a size cap, so N is the cut's).
fn first_shard(folder: &Path) -> PathBuf {
    let mut firsts: Vec<PathBuf> = std::fs::read_dir(folder)
        .unwrap_or_else(|e| panic!("{}: {e}", folder.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("model-00001-of-") && n.ends_with(".safetensors"))
        })
        .collect();
    assert_eq!(
        firsts.len(),
        1,
        "{}: not one first shard: {firsts:?}",
        folder.display()
    );
    firsts.pop().unwrap()
}

/// The fixture cut's folder: `ERGOQ_CUT`, else the fixture root's `ergo`; one of four layers.
fn cut_folder() -> PathBuf {
    let folder = std::env::var_os("ERGOQ_CUT")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let root = refset::fixture::root().unwrap_or_else(|_| "/models/fixtures".to_string());
            PathBuf::from(format!("{root}/ergo"))
        });
    let layers = config_of(&folder)["num_hidden_layers"]
        .as_u64()
        .expect("num_hidden_layers");
    assert_eq!(
        layers,
        4,
        "{}: a folder of {layers} layers; this gate reads the cut of four (tools/fixture-cuts/ergo.json), the vendor's folder is the lead's run",
        folder.display()
    );
    folder
}

/// The released folder (`ERGOQ_FULL`, no default path: the box does not keep the vendor's folder,
/// and `just gate-ergo-quant`, a fixture-tier gate, defers this clause by name) planned as the bootstrap
/// set: headers alone, no tensor's bytes read, so it runs while a shard is still arriving (the
/// print then names it). Every routed stack MXFP4 and copied at the bytes of its blocks, every
/// other matrix Q8_0, the vectors F32; the print is the one `bloomery-quantize --plan` makes.
#[test]
#[ignore = "hw: the released MXFP4 folder (ERGOQ_FULL, no default; gate-ergo-quant defers it as deferred(no vendor folder))"]
fn hw_the_full_folder_plan_prints_types_and_bytes() {
    let folder = std::env::var_os("ERGOQ_FULL")
        .filter(|d| !d.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "ERGOQ_FULL names the released MXFP4 folder and is not set: the box does not keep \
                 the folder, so this clause has no default path and runs by hand, never from the \
                 fixture-tier gate"
            )
        });
    let config = config_of(&folder);
    let f = |key: &str| config[key].as_u64().expect(key);
    let (layers, dense, hidden, experts, ff) = (
        f("num_hidden_layers"),
        f("num_dense_blocks"),
        f("hidden_size"),
        f("num_experts"),
        f("moe_intermediate_size"),
    );
    let work = work_dir("full");
    let out = work.join("full.gguf");
    let rules = keep_mxfp4(&work);
    let mut a = args(&folder, &out, Some(&rules));
    a.plan = true;
    let prep =
        quantize::run::prepare_from(&a, hf_source(&folder).unwrap_or_else(|e| panic!("{e}")))
            .unwrap_or_else(|e| panic!("{e}"));
    let text = prep.plan.render(&a, Some(1 << 40), 8);
    println!("{text}");
    // The tensors: three model-level, a dense block's twelve and a routed block's eighteen.
    assert_eq!(
        prep.plan.items.len() as u64,
        3 + dense * 12 + (layers - dense) * 18,
        "the tensors of {layers} blocks"
    );
    // A routed stack: `experts` matrices of `ff * hidden` values, 17 bytes a 32 values.
    let stack = experts * ff * hidden / 32 * 17;
    for (name, dims) in [
        (
            "  blk.1.ffn_up_exps.weight ",
            format!("{hidden}x{ff}x{experts}"),
        ),
        (
            "  blk.1.ffn_down_exps.weight ",
            format!("{ff}x{hidden}x{experts}"),
        ),
    ] {
        let want = format!("MXFP4 -> MXFP4 [{dims}] {stack} -> {stack} B: copied");
        assert!(
            text.lines()
                .any(|l| l.starts_with(name) && l.ends_with(&want)),
            "no line begins {name:?} and ends {want:?}"
        );
    }
    // The ggml-org file keeps every matrix this plan makes Q8_0 as BF16 (2 bytes a weight), and
    // its seven shards hold `GGML_ORG_TOTAL` bytes: the plan's tensors with those matrices at
    // BF16 are that total less the seven GGUF headers (6,495,392 bytes when measured, 2026-12-05:
    // shard 1's 6,423,952 and shard 7's 63,023 from the files' own headers, five more of ~1.7 KB).
    const GGML_ORG_TOTAL: u64 = 621_969_479_840;
    let mut bf16_total = 0u64;
    let mut lines = 0usize;
    for line in text.lines().filter(|l| l.starts_with("  ")) {
        // `name SRC -> DST [dims] bytes_in -> bytes_out B: fate`
        let t: Vec<&str> = line.split_whitespace().collect();
        assert!(t.len() > 8 && t[2] == "->" && t[6] == "->", "{line}");
        let weights: u64 = t[4]
            .trim_matches(['[', ']'])
            .split('x')
            .map(|d| d.parse::<u64>().unwrap())
            .product();
        let out_bytes: u64 = t[7].parse().unwrap();
        bf16_total += if t[3] == "Q8_0" {
            weights * 2
        } else {
            out_bytes
        };
        lines += 1;
    }
    assert_eq!(lines, prep.plan.items.len(), "a line a tensor");
    let headers = GGML_ORG_TOTAL - bf16_total;
    println!(
        "the plan's tensors with the Q8_0 matrices at BF16: {bf16_total} B; ggml-org's seven files hold {GGML_ORG_TOTAL} B, {headers} B more (their headers)"
    );
    assert!(
        (6_000_000..8_000_000).contains(&headers),
        "the plan with BF16 matrices is {bf16_total} B, ggml-org's files {GGML_ORG_TOTAL} B"
    );
    assert!(!out.exists(), "--plan wrote {}", out.display());
    let _ = std::fs::remove_dir_all(&work);
}

// ---------------------------------------------------------------------------------------------
// The debuggability

/// `--plan` prints every tensor's source type, target type and bytes, the input's note and the
/// file's size, and writes nothing: no output file is there after it, and no tensor's bytes are
/// read (the folder's second shard may be gone).
#[test]
fn the_plan_prints_types_and_bytes_and_writes_nothing() {
    let work = work_dir("plan");
    let folder = work.join("ergo-toy");
    write_toy_folder(&folder);
    let out = work.join("toy.gguf");
    let rules = keep_mxfp4(&work);
    let whole = {
        let mut a = args(&folder, &out, Some(&rules));
        a.plan = true;
        let prep = quantize::run::prepare_from(&a, hf_source(&folder).unwrap()).unwrap();
        assert!(prep.plan.note.is_none(), "a whole folder has no note");
        prep.plan.render(&a, Some(1 << 40), 8)
    };
    println!("{whole}");
    assert!(
        whole.starts_with(
            "bloomery-quantize --plan: 1 output shard(s), 69 tensors, file type Q8_0; "
        ),
        "{whole}"
    );
    for (name, types) in [
        (
            "  token_embd.weight ",
            "F32 -> Q8_0 [128x274] 140288 -> 37264 B: converted on the host",
        ),
        (
            "  blk.0.ffn_up.weight ",
            "BF16 -> Q8_0 [128x160] 40960 -> 21760 B: converted on the host",
        ),
        (
            "  blk.0.ffn_down.weight ",
            "BF16 -> Q8_0 [160x128] 40960 -> 21760 B: converted on the host",
        ),
        (
            "  blk.1.ffn_up_exps.weight ",
            "MXFP4 -> MXFP4 [128x64x8] 34816 -> 34816 B: copied",
        ),
        (
            "  blk.1.ffn_down_exps.weight ",
            "MXFP4 -> MXFP4 [64x128x8] 34816 -> 34816 B: copied",
        ),
        (
            "  blk.1.ffn_gate_inp.weight ",
            "F32 -> F32 [128x8] 4096 -> 4096 B: copied",
        ),
        (
            "  blk.1.attn_resid_scale.weight ",
            "F32 -> F32 [128] 512 -> 512 B: copied",
        ),
    ] {
        assert!(
            whole
                .lines()
                .any(|l| l.starts_with(name) && l.ends_with(types)),
            "no line begins {name:?} and ends {types:?}"
        );
    }
    assert!(!out.exists(), "--plan wrote {}", out.display());

    // The same print while the download is short a shard: the plan is the whole folder's and the
    // print says what it rests on.
    let _ = std::fs::remove_dir_all(&folder);
    let short = work.join("ergo-short");
    write_toy_folder(&short);
    std::fs::remove_file(short.join("model-00002-of-00002.safetensors")).unwrap();
    let mut a = args(&short, &work.join("short.gguf"), Some(&rules));
    a.plan = true;
    let prep = quantize::run::prepare_from(&a, hf_source(&short).unwrap()).unwrap();
    let text = prep.plan.render(&a, Some(1 << 40), 8);
    println!("{}", text.lines().take(3).collect::<Vec<_>>().join("\n"));
    let note = prep.plan.note.as_deref().expect("the note");
    assert!(
        note.contains("model-00002-of-00002.safetensors")
            && note.contains("planned from the config"),
        "{note}"
    );
    let strip = |t: &str| {
        t.lines()
            .filter(|l| !l.starts_with("input: "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(strip(&text), strip(&whole), "the plan of the whole folder");
    let _ = std::fs::remove_dir_all(&work);
}

/// A tensor the map does not know, a half residual pair and a config of another shape are refused
/// by name before any byte is read; a scale byte that is no scale is refused by name when its
/// plane is read (a plan reads headers alone and cannot see it).
/// `prepare` of `folder` into `prefix` with the Q8_0 rewrite lever (`BLOOMERY_PREPARE_Q8`) set or unset.
fn prepare(folder: &Path, prefix: &Path, q8: bool) -> std::process::Output {
    let mut run = prepare_bin::command(env!("CARGO_BIN_EXE_prepare"));
    if q8 {
        run.env("BLOOMERY_PREPARE_Q8", "1");
    }
    run.arg(folder).arg(prefix).output().unwrap()
}

/// The split `prepare` writes of an Ergo folder is one the reader opens: the checkpoint's F32 token
/// embedding is written Q8_0 (a type the reader's table holds for it, [`allowed_types`]) under the
/// lever, and refused by name before any byte is written without it, where it was written F32 and
/// refused only when the finished split was opened.
/// Mutant: the embedding declared F32 again (`Origin::File(F32)` with `Plain::F32`), red at the
/// first assertion on the written split's `token_embd.weight` type.
#[test]
fn a_prepared_toy_ergo_split_opens_in_the_reader() {
    let work = work_dir("prepare");
    let folder = work.join("folder");
    write_toy_folder(&folder);

    let bare = work.join("bare");
    let o = prepare(&folder, &bare, false);
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(
        !o.status.success(),
        "prepare wrote without the lever: {said}"
    );
    assert!(
        said.contains("token_embd.weight is stored F32")
            && said.contains("BLOOMERY_PREPARE_Q8=1 writes Q8_0"),
        "{said}"
    );
    let left: Vec<_> = std::fs::read_dir(&work)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("bare"))
        .collect();
    assert!(left.is_empty(), "a refused prepare left {left:?}");

    let prefix = work.join("split");
    let o = prepare(&folder, &prefix, true);
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    assert!(o.status.success(), "prepare with the lever: {said}");
    let first = std::fs::read_dir(&work)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("split-00001-of-"))
        })
        .expect("the first shard");
    let split = gguf(&first);
    let embed = split
        .iter_tensors()
        .find(|(_, t)| t.name == "token_embd.weight")
        .map(|(_, t)| t.ty)
        .expect("token_embd.weight");
    assert!(
        allowed_types("token_embd.weight").unwrap().contains(&embed),
        "the split holds token_embd.weight as {embed:?}, a type the reader's table does not hold"
    );
    assert_eq!(embed, Ty::Q8_0);
    model::arch::spec(&split).unwrap_or_else(|e| panic!("the reader refuses the split: {e}"));
    let _ = std::fs::remove_dir_all(&work);
}

#[test]
fn what_the_map_does_not_know_is_refused_by_name() {
    let work = work_dir("refuse");
    let opens = |dir: &Path| {
        hf_source(dir)
            .map(|s| s.tensors().len())
            .map_err(|e| e.to_string())
    };
    let tensor = |name: &str, dtype: Dtype, shape: &[usize]| {
        let n = shape.iter().product::<usize>() * dtype.size();
        (name.to_string(), dtype, shape.to_vec(), vec![7u8; n])
    };

    // The one word the map has is the header's `--hf-arch`; another word is refused by name.
    let plain = work.join("plain");
    write_toy_folder(&plain);
    let e = hf_source_as(&plain, "ernie5_5")
        .err()
        .expect("another word")
        .to_string();
    assert!(
        e.contains("--arch \"ernie5_5\"") && e.contains("one architecture word, \"ergo\""),
        "{e}"
    );

    // Serving's loader splits a text on `</s>` where the reference's names promote it. HF splits on
    // it only where `tokenizer.json` lists it as an added token: a folder that does not is
    // refused (serving's split is HF's added tokens exactly), where one that does (the toy's)
    // opens.
    let bare = work.join("bare");
    write_toy_folder(&bare);
    let mut tok: serde_json::Value =
        serde_json::from_slice(&std::fs::read(bare.join("tokenizer.json")).unwrap()).unwrap();
    tok["added_tokens"]
        .as_array_mut()
        .unwrap()
        .retain(|a| a["content"] != "</s>");
    std::fs::write(bare.join("tokenizer.json"), tok.to_string()).unwrap();
    let e = opens(&bare).unwrap_err();
    assert!(
        e.contains("serving splits text on tokens [0, 1, 2, 3, 5, 13, 15, 16, 17], HF on its added tokens [0, 1, 2, 3, 5, 13, 15, 16]"),
        "{e}"
    );

    // HF splits a text on each plain added token, so serving must make each one id: a byte piece
    // (BYTE, not typed user-defined) that `tokenizer.json` lists as one is its characters to the
    // merges, which the check names by token and by the ids serving gave it.
    let byte = work.join("byte");
    write_toy_folder(&byte);
    let mut tok: serde_json::Value =
        serde_json::from_slice(&std::fs::read(byte.join("tokenizer.json")).unwrap()).unwrap();
    let id = pieces().iter().position(|p| p.0 == "<0x41>").unwrap();
    tok["added_tokens"].as_array_mut().unwrap().push(json!({
        "id": id, "content": "<0x41>", "special": false, "normalized": false,
        "single_word": false, "lstrip": false, "rstrip": false}));
    std::fs::write(byte.join("tokenizer.json"), tok.to_string()).unwrap();
    let e = opens(&byte).unwrap_err();
    assert!(
        e.contains(&format!(
            "serving encodes HF's plain added token \"<0x41>\" (id {id}) as ["
        )) && e.contains("where HF keeps it one token"),
        "{e}"
    );

    let extra = work.join("extra");
    write_variant(
        &extra,
        &[tensor("mtp.weight", Dtype::F32, &[E])],
        &[],
        toy_config(),
    );
    let e = opens(&extra).unwrap_err();
    assert!(
        e.contains("mtp.weight") && e.ends_with("not an Ergo tensor"),
        "{e}"
    );
    write_variant(
        &extra,
        &[tensor(
            "layers.2.feed_forward.gate_proj",
            Dtype::Bf16,
            &[FF, E],
        )],
        &[],
        toy_config(),
    );
    let e = opens(&extra).unwrap_err();
    assert!(
        e.contains("layers.2.feed_forward.gate_proj")
            && e.contains("not an Ergo tensor of a routed block 2"),
        "{e}"
    );

    // A routed plane of another expert count, its scale plane beside it.
    write_variant(
        &extra,
        &[
            tensor(
                "layers.2.feed_forward.up_proj",
                Dtype::U8,
                &[EXPERTS + 1, FF, E / 2],
            ),
            tensor(
                "layers.2.feed_forward.up_proj_scale",
                Dtype::U8,
                &[EXPERTS + 1, FF, E / 32],
            ),
        ],
        &[
            "layers.2.feed_forward.up_proj",
            "layers.2.feed_forward.up_proj_scale",
        ],
        toy_config(),
    );
    let e = opens(&extra).unwrap_err();
    assert!(
        e.contains("layers.2.feed_forward.up_proj") && e.contains("routed block 2"),
        "{e}"
    );

    // Half of a norm and residual gate pair.
    let half = work.join("half");
    write_variant(
        &half,
        &[],
        &["layers.1.post_ffn_residual.scale"],
        toy_config(),
    );
    let e = opens(&half).unwrap_err();
    assert!(
        e.contains("layers.1.post_ffn_norm.weight")
            && e.contains("half of a norm and residual gate pair"),
        "{e}"
    );

    // A missing stem.
    let missing = work.join("missing");
    write_variant(
        &missing,
        &[],
        &["layers.3.attention.k_norm.weight"],
        toy_config(),
    );
    let e = opens(&missing).unwrap_err();
    assert!(
        e.contains("blk.3.attn_k_norm.weight") && e.contains("is missing from the folder"),
        "{e}"
    );

    // A config of another shape: a routed width the file says is not the experts'.
    let mut other = toy_config();
    other["intermediate_size"] = json!(FF * 2);
    let other_dir = work.join("other");
    write_variant(&other_dir, &[], &[], other);
    let e = opens(&other_dir).unwrap_err();
    assert!(
        e.contains("intermediate_size") && e.contains("moe_intermediate_size"),
        "{e}"
    );
    let mut other = toy_config();
    other["global_attention_scale"] = json!(0.5);
    let other_dir = work.join("other");
    let _ = std::fs::remove_dir_all(&other_dir);
    write_variant(&other_dir, &[], &[], other);
    let e = opens(&other_dir).unwrap_err();
    assert!(e.contains("global_attention_scale"), "{e}");

    // A scale byte that is E8M0's NaN: the plan reads headers alone and prints; the write refuses
    // the plane by name.
    let nan = work.join("nan");
    write_toy_folder(&nan);
    let (path, at) = {
        let planes = Folder::open(&nan).unwrap();
        let (path, range) = planes
            .file_range("layers.1.feed_forward.up_proj_scale")
            .unwrap();
        (path, range.start + 3)
    };
    let mut file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(at)).unwrap();
    std::io::Write::write_all(&mut file, &[0xFF]).unwrap();
    drop(file);
    let rules = keep_mxfp4(&work);
    let out = work.join("nan.gguf");
    let a = args(&nan, &out, Some(&rules));
    let prep = quantize::run::prepare_from(&a, hf_source(&nan).unwrap()).unwrap();
    assert_eq!(prep.plan.items.len(), 69, "the plan reads headers alone");
    let e = refused(quantize::run(
        &a,
        prep,
        &mut quantize::host::HostBackend::new(),
        &mut |_| {},
    ));
    println!("{e}");
    assert!(
        e.contains("blk.1.ffn_up_exps.weight")
            && e.contains("layers.1.feed_forward.up_proj: MXFP4-OCP expert 0: row 0 block 3")
            && e.contains("scale byte 0xff"),
        "{e}"
    );
    assert!(!out.exists(), "a refused run leaves no output");
    let _ = std::fs::remove_dir_all(&work);
}

/// A folder whose shards are not all there is planned from the config's table of what it stores: the
/// plan is the whole folder's and the print says what it rests on, naming the shard that is not there
/// or not whole; no tensor's bytes are read before every shard is (a read is refused naming that
/// shard, a write so writes nothing), and once they are they read as the whole folder's. A folder
/// of several shards and no index is refused naming the index.
#[test]
fn a_folder_whose_shards_are_still_arriving_is_planned_from_its_config() {
    let work = work_dir("arriving");
    let whole = work.join("whole");
    write_toy_folder(&whole);
    let rules = keep_mxfp4(&work);
    let plan_of = |dir: &Path| {
        let a = args(dir, &work.join("x.gguf"), Some(&rules));
        let prep = quantize::run::prepare_from(&a, hf_source(dir).unwrap()).unwrap();
        let line = |i: &quantize::plan::Item| {
            (
                i.name.clone(),
                i.src,
                i.dst,
                i.bytes_in,
                i.bytes_out,
                i.fate,
            )
        };
        (
            prep.plan.items.iter().map(&line).collect::<Vec<_>>(),
            prep.plan.bytes_out,
        )
    };
    let (want, want_bytes) = plan_of(&whole);
    let second = "model-00002-of-00002.safetensors";

    // The second shard is not there yet.
    let absent = work.join("absent");
    write_toy_folder(&absent);
    std::fs::remove_file(absent.join(second)).unwrap();
    let source = hf_source(&absent).unwrap();
    let note = source.note().expect("the note");
    assert!(
        note.contains(second) && note.starts_with("the folder's shards are not all there"),
        "{note}"
    );
    assert_eq!(plan_of(&absent), (want.clone(), want_bytes));
    assert_no_reads(&absent, second);

    // The second shard is there and short: its header says more bytes than the file holds.
    let short = work.join("short");
    write_toy_folder(&short);
    let path = short.join(second);
    let len = std::fs::metadata(&path).unwrap().len();
    let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(len - 1024).unwrap();
    drop(file);
    let note = hf_source(&short).unwrap().note().expect("the note");
    assert!(
        note.contains(second) && note.contains("in a data section of"),
        "{note}"
    );
    assert_eq!(plan_of(&short), (want, want_bytes));
    assert_no_reads(&short, second);

    // A write on a folder a shard of which is not there is refused before any file is made.
    let out = work.join("short.gguf");
    let a = args(&short, &out, Some(&rules));
    let prep = quantize::run::prepare_from(&a, hf_source(&short).unwrap()).unwrap();
    let e = refused(quantize::run(
        &a,
        prep,
        &mut quantize::host::HostBackend::new(),
        &mut |_| {},
    ));
    assert!(e.contains(second), "{e}");
    assert!(!out.exists(), "a refused run leaves no output");

    // A folder of several shards and no index names the index.
    let no_index = work.join("no-index");
    write_toy_folder(&no_index);
    std::fs::remove_file(no_index.join(Folder::INDEX)).unwrap();
    let e = refused(hf_source(&no_index));
    assert!(e.contains(Folder::INDEX), "{e}");

    // A single-file checkpoint with no index reads: its one file is the whole folder.
    let single = work.join("single");
    write_toy_folder(&single);
    std::fs::remove_file(single.join(Folder::INDEX)).unwrap();
    for shard in [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ] {
        std::fs::remove_file(single.join(shard)).unwrap();
    }
    let mut tensors = toy_tensors();
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let views: Vec<(&str, &str, &[usize], &[u8])> = tensors
        .iter()
        .map(|(n, d, s, b)| (n.as_str(), d.name(), s.as_slice(), b.as_slice()))
        .collect();
    std::fs::write(single.join("model.safetensors"), safetensors::write(&views)).unwrap();
    let (source, indexed) = (
        hf_source(&single).expect("an unindexed single-file checkpoint reads"),
        hf_source(&whole).unwrap(),
    );
    assert_eq!(source.tensors().len(), indexed.tensors().len());
    for (_, t) in source.tensors() {
        assert_same_bytes(
            &source.read(&t.name, 0..t.nbytes).unwrap(),
            &indexed.read(&t.name, 0..t.nbytes).unwrap(),
            &t.name,
        );
    }

    // The same folder with its shards whole again: no note, and every tensor the whole folder's.
    let again = work.join("again");
    write_toy_folder(&again);
    let (source, whole) = (hf_source(&again).unwrap(), hf_source(&whole).unwrap());
    assert!(source.note().is_none());
    for (_, t) in source.tensors() {
        assert_same_bytes(
            &source.read(&t.name, 0..t.nbytes).unwrap(),
            &whole.read(&t.name, 0..t.nbytes).unwrap(),
            &t.name,
        );
    }
    let _ = std::fs::remove_dir_all(&work);
}

/// Of the folder `dir`, whose shard `shard` is not there or not whole, every tensor's bytes refuse
/// the read by the shard's name: a tensor of a shard that is there too.
fn assert_no_reads(dir: &Path, shard: &str) {
    let source = hf_source(dir).unwrap();
    for (_, t) in source.tensors() {
        let e = refused(source.read(&t.name, 0..t.nbytes));
        assert!(e.contains(shard), "{}: {e}", t.name);
    }
}

/// A stack the checkpoint stores as one plane a projection reads the experts of a run alone: a run
/// of whole experts is that slice of the stack's bytes, the stored planes' blocks of those experts;
/// a run that is not whole experts, or past the tensor, is refused by name.
#[test]
fn a_stack_of_one_plane_reads_the_experts_of_a_run_alone() {
    let work = work_dir("runs");
    let folder = work.join("ergo-toy");
    write_toy_folder(&folder);
    let source = hf_source(&folder).unwrap();
    let name = "blk.2.ffn_up_exps.weight";
    let info = source
        .tensors()
        .into_iter()
        .find(|(_, t)| t.name == name)
        .map(|(_, t)| t)
        .unwrap();
    let per = FF * (E / 32) * 17;
    let run_of = |e0: usize, e1: usize| source.read(name, (e0 * per) as u64..(e1 * per) as u64);
    assert_eq!(info.nbytes, (EXPERTS * per) as u64);
    let whole = source.read(name, 0..info.nbytes).unwrap().into_owned();
    let planes = Folder::open(&folder).unwrap();
    let (codes, scales) = (
        planes.raw("layers.2.feed_forward.up_proj").unwrap(),
        planes.raw("layers.2.feed_forward.up_proj_scale").unwrap(),
    );
    let plane = Plane {
        rows: FF,
        k: E,
        codes: codes.bytes,
        scales: scales.bytes,
    };
    for (e0, e1) in [(0, 1), (2, 5), (EXPERTS - 1, EXPERTS)] {
        let run = run_of(e0, e1).unwrap();
        assert_same_bytes(
            &run,
            &whole[e0 * per..e1 * per],
            format!("experts {e0}..{e1} of the whole"),
        );
        for e in e0..e1 {
            assert_same_bytes(
                &run[(e - e0) * per..][..per],
                &plane.blocks(e),
                format!("expert {e} of the run"),
            );
        }
    }
    let e = source.read(name, 1..info.nbytes).unwrap_err().to_string();
    assert!(
        e.contains(name) && e.contains("are not whole experts"),
        "{e}"
    );
    let e = source
        .read(name, 0..info.nbytes + 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains(name) && e.contains("of a tensor of"), "{e}");
    let _ = std::fs::remove_dir_all(&work);
}

/// The identity keys `fixture cut` writes into a folder's first shard, as its metadata holds them.
const CUT_KEYS: [(&str, &str); 8] = [
    ("bloomery.fixture.card_budget", "8589934592"),
    ("bloomery.fixture.expert_ff", "512"),
    ("bloomery.fixture.layers", "0,1,3,4"),
    (
        "bloomery.fixture.manifest_sha256",
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    ),
    (
        "bloomery.fixture.rev",
        "6c3135eb42c8ef2ae46eb693e1a503f57432ff26",
    ),
    ("bloomery.fixture.source", "Amazon-FMR/Ergo"),
    ("bloomery.fixture.version", "1"),
    ("format", "pt"),
];

/// The shard at `shard` with `meta` as its `__metadata__`, its tensors untouched.
fn set_metadata(shard: &Path, meta: &[(&str, &str)]) {
    let bytes = std::fs::read(shard).unwrap();
    let n = usize::try_from(u64::from_le_bytes(bytes[..8].try_into().unwrap())).unwrap();
    let mut header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let meta: serde_json::Map<String, serde_json::Value> = meta
        .iter()
        .map(|(k, v)| ((*k).to_string(), serde_json::Value::from(*v)))
        .collect();
    header.insert("__metadata__".to_string(), meta.into());
    let mut text = serde_json::to_string(&header).unwrap();
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(&bytes[8 + n..]);
    std::fs::write(shard, out).unwrap();
}

/// A GGUF written from a cut folder carries the folder's `bloomery.fixture.*` keys, so the fixture
/// tier opens it as the fixture it is: exactly the folder's keys, no subset key, the same `# fixture`
/// line as the folder's first shard, and every other key the keyless run's. A folder that holds
/// none writes none.
#[test]
fn a_cut_folders_fixture_keys_land_in_the_gguf() {
    let work = work_dir("fxkeys");
    let folder = work.join("ergo-toy");
    write_toy_folder(&folder);
    let rules = keep_mxfp4(&work);
    let keys = |path: &Path| -> Vec<(String, Value)> {
        gguf(path)
            .keys()
            .iter()
            .filter(|(k, _)| k.starts_with("bloomery.fixture."))
            .cloned()
            .collect()
    };
    let plain = work.join("plain.gguf");
    let _ = quantize(&folder, &args(&folder, &plain, Some(&rules)));
    assert!(
        keys(&plain).is_empty(),
        "a folder with no fixture key writes none"
    );

    let first = folder.join("model-00001-of-00002.safetensors");
    set_metadata(&first, &CUT_KEYS);
    let cut = work.join("cut.gguf");
    let _ = quantize(&folder, &args(&folder, &cut, Some(&rules)));
    let carried = keys(&cut);
    assert_eq!(
        carried,
        refset::fixture::folder_values(&folder).unwrap(),
        "the folder's keys"
    );
    assert_eq!(
        carried.len(),
        CUT_KEYS.len() - 1,
        "every fixture key but format"
    );
    let split = gguf(&cut);
    assert_eq!(
        split.value("bloomery.fixture.version"),
        Some(&Value::U32(1))
    );
    assert_eq!(
        split.value("bloomery.fixture.subset"),
        None,
        "the fixture tier refuses a file that carries the subset key"
    );
    assert_eq!(
        refset::fixture::keys(&cut).unwrap(),
        refset::fixture::keys(&first).unwrap(),
        "the GGUF's `# fixture` line is the folder's"
    );
    let rest = |p: &Path| -> Vec<(String, Value)> {
        without_split(gguf(p).keys())
            .into_iter()
            .filter(|(k, _)| !k.starts_with("bloomery.fixture."))
            .collect()
    };
    assert_eq!(rest(&cut), rest(&plain), "no other key moves");
    let _ = std::fs::remove_dir_all(&work);
}
