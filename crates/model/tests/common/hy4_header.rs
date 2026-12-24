//! The checked-in Hy4-flash header (`hy4_hdr.kv.json`, `hy4_tensors.tsv`) as a header-only `Split`, with
//! the token map the key table summarizes given the file's measured shape: what `hy4_meta` and
//! `hy4_fixture` read the real file's header through.

use gguf::Split;

#[path = "header_tables.rs"]
pub mod header_tables;

/// The checked-in header tables.
pub const KV: &str = include_str!("../hy4_hdr.kv.json");
pub const TENSORS: &str = include_str!("../hy4_tensors.tsv");

pub const VOCAB: usize = 120_832;
/// The token map's compressed range: ids below [`IDENTITY_FROM`] map into `0..COMPRESSED`.
pub const COMPRESSED: usize = 92_620;
/// The first of the last 14 ids, whose map entry is the id itself.
pub const IDENTITY_FROM: usize = 120_818;
/// `engram.pad_token_id`.
pub const PAD: usize = 120_002;
/// The map's value at [`PAD`]: the id the pad slot hashes as.
pub const PAD_MAPPED: u64 = 91_804;

/// The map `engram.token_map` is given: the file's measured shape. Every id below
/// [`IDENTITY_FROM`] maps into `0..COMPRESSED` (`t · COMPRESSED / IDENTITY_FROM`), the pad maps to
/// [`PAD_MAPPED`] as the file's does, and the last 14 ids map to themselves.
pub fn token_map() -> Vec<u64> {
    (0..VOCAB)
        .map(|t| {
            if t == PAD {
                PAD_MAPPED
            } else if t >= IDENTITY_FROM {
                t as u64
            } else {
                (t * COMPRESSED / IDENTITY_FROM) as u64
            }
        })
        .collect()
}

/// The key table with `engram.token_map` as the array [`token_map`] makes, and `edit` applied to
/// the object.
pub fn kv_with(edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> String {
    let mut table: serde_json::Value = serde_json::from_str(KV).expect("the key table parses");
    let object = table.as_object_mut().expect("the key table is an object");
    object.insert(
        "hy_v4_flash.engram.token_map".to_string(),
        serde_json::Value::Array(token_map().into_iter().map(Into::into).collect()),
    );
    edit(object);
    table.to_string()
}

/// The header of the checked-in tables as a `Split`, `tag` its file's name.
pub fn header(tag: &str) -> Split {
    header_tables::header_of(tag, &kv_with(|_| {}), TENSORS)
}

/// The key table of the file llama.cpp's converter makes of Hy4.1-flash (Xylolabs' `Q4_K_M`, read from
/// its shard 1): no next-token block, so 42 blocks and per-block arrays of 42, and the rope's
/// position sections written out; every other key as Tencent's file has it.
pub fn converted_kv(edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> String {
    kv_with(|m| {
        m.remove("hy_v4_flash.nextn_predict_layers");
        m.insert("hy_v4_flash.block_count".into(), 42.into());
        m.insert(
            "hy_v4_flash.rope.dimension_sections".into(),
            serde_json::json!([12, 10, 10, 0]),
        );
        for key in [
            "attention.head_count",
            "attention.sliding_window_pattern",
            "swiglu_clamp_exp",
        ] {
            m.get_mut(&format!("hy_v4_flash.{key}"))
                .and_then(|v| v.as_array_mut())
                .expect("a per-block array")
                .truncate(42);
        }
        retag(m, ":opensource");
        edit(m);
    })
}

/// The header's chat template with `tag` in every special token, where Hy4-flash's writes
/// `:6124c78e`: the Hy4.1-flash checkpoint's writes `:opensource`.
pub fn retag(m: &mut serde_json::Map<String, serde_json::Value>, tag: &str) {
    let template = m.get_mut("tokenizer.chat_template").expect("a template");
    let text = template.as_str().expect("a string");
    assert!(text.contains(":6124c78e"));
    *template = text.replace(":6124c78e", tag).into();
}

/// That file's tensor table: Tencent's without `blk.42`, the n-gram table IQ4_NL, the compressor's
/// two projections F32 and layer 36's down stack Q6_K, `stacks` giving a routed stack's type where it
/// answers one (`gate`, `up` or `down`, and the layer).
pub fn converted_tensors(stacks: impl Fn(&str, usize) -> Option<&'static str>) -> String {
    let mut out = String::new();
    for line in TENSORS.lines() {
        let [name, ty, dims, shard] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("a table line of four columns: {line:?}");
        };
        let layer = name
            .strip_prefix("blk.")
            .and_then(|n| n.split('.').next())
            .map(|l| l.parse::<usize>().expect("a layer"));
        if layer == Some(42) {
            continue;
        }
        let leaf = name.splitn(3, '.').nth(2).unwrap_or(name);
        let ty = match (leaf, layer) {
            _ if name == "per_layer_token_embd.weight" => "IQ4_NL",
            ("indexer_compressor_gate.weight" | "indexer_compressor_value.weight", _) => "F32",
            ("ffn_gate_exps.weight", Some(l)) => stacks("gate", l).unwrap_or(ty),
            ("ffn_up_exps.weight", Some(l)) => stacks("up", l).unwrap_or(ty),
            ("ffn_down_exps.weight", Some(l)) => {
                stacks("down", l).unwrap_or(if l == 36 { "Q6_K" } else { ty })
            }
            _ => ty,
        };
        out.push_str(&format!("{name}\t{ty}\t{dims}\t{shard}\n"));
    }
    out
}

/// The header of that file as a `Split`.
pub fn converted_header(tag: &str) -> Split {
    header_tables::header_of(tag, &converted_kv(|_| {}), &converted_tensors(|_, _| None))
}
