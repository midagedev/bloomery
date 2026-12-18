//! The Pixtral tower as Mistral's consolidated checkpoint holds it (Mistral 5 Nano,
//! `params.json` + `consolidated-*.safetensors`): the same network as Mistral Large 4's mmproj
//! (30 blocks of heads of 128, the 2×2 patch merger, the GELU adapter), so the card tower
//! ([`super::tensors`], `bloomery_gpu_vision::arch::pixtral`) is shared and only the source of its
//! weights differs.
//!
//! * [`hparams`] — the `vision_encoder` object of `params.json` and the text model's width and
//!   epsilon, refused by key and value for everything this crate does not run.
//! * [`source_name`] — a tensor of [`super::names`] (llama.cpp's spelling, the one the tower loads
//!   by) as the checkpoint spells it. The consolidated rows are already in llama.cpp's file order:
//!   the query and key rows hold adjacent rotary pairs (vLLM's `apply_rotary_emb_vit` turns
//!   adjacent pairs, `pixtral.py:991-1001`) and the merger's K is the channel slowest, then the
//!   patch row, then its column (`unfold`, `pixtral.py:1496-1522`), the order of
//!   [`crate::arch::merger::conv_k_in_file`]. So no value is moved here.
//! * [`Consolidated`] — the folder opened for the tower: the table of [`rows`] checked against the
//!   folder's headers (every name once, BF16, the shape the table gives, nothing else of the
//!   tower's prefixes), the values read as bf16 or widened f32, and the `[IMG_BREAK]` row. The
//!   checkpoint has no break tensor: the row is the text model's own embedding of `[IMG_BREAK]`
//!   (`select_token_id(tokens, image_token_id)`, `pixtral.py:363-375`: only `[IMG]` positions are
//!   replaced by the tower's rows, the break and end positions keep their embeddings).

use std::path::Path;

use safetensors::{Dtype, Folder};
use serde_json::Value as Json;

use super::media::{IMAGE_BREAK_ID, IMAGE_END_ID, IMAGE_TOKEN_ID};
use super::{Hparams, ROPE_THETA, tensors};
use crate::VisionError;
use crate::preprocess::CLIP;

/// The text model's embedding table, the source of the `[IMG_BREAK]` row.
pub const EMBEDDING: &str = "tok_embeddings.weight";

/// The prefixes of every tower tensor of the checkpoint.
pub const PREFIXES: [&str; 4] = [
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
];

/// The RMS norm epsilon of the tower's norms and, by the reference's own override, of the
/// pre-projector norm (the text model's `norm_eps`).
const EPS: f32 = 1e-5;

/// Layers a tower may have: the real checkpoint's 30, or a cut of its first layers.
const MAX_LAYERS: u64 = 30;

/// `(key, value)` of `vision_encoder` that must hold exactly this crate's network.
const COUNTS: [(&str, u64); 11] = [
    ("hidden_size", 2048),
    ("num_attention_heads", 16),
    ("intermediate_size", 6144),
    ("patch_size", 14),
    ("spatial_merge_size", 2),
    ("image_size", 1540),
    ("max_image_size", 1540),
    ("num_channels", 3),
    ("image_token_id", IMAGE_TOKEN_ID as u64),
    ("image_break_token_id", IMAGE_BREAK_ID as u64),
    ("image_end_token_id", IMAGE_END_ID as u64),
];

/// The booleans of `vision_encoder` and the value each must hold.
const FLAGS: [(&str, bool); 3] = [
    ("add_pre_mm_projector_layer_norm", true),
    ("adapter_bias", false),
    ("projector_gelu_tanh_approximate", true),
];

fn bad(key: &str, detail: impl Into<String>) -> VisionError {
    VisionError::Metadata {
        key: format!("params.json {key}"),
        detail: detail.into(),
    }
}

fn unsigned(object: &serde_json::Map<String, Json>, key: &str) -> Result<u64, VisionError> {
    object
        .get(key)
        .ok_or_else(|| bad(key, "is absent"))?
        .as_u64()
        .ok_or_else(|| bad(key, "is not an unsigned integer"))
}

/// The hyperparameters of the tower a `params.json` declares: every `vision_encoder` key read,
/// every value held to what this crate runs, and the projector's width and epsilon taken from the
/// text model (`dim`, `norm_eps`). A `params.json` with no `vision_encoder` (or a null one, a
/// text-only cut) is refused by name: there is no tower to run.
pub fn hparams(params: &Json) -> Result<Hparams, VisionError> {
    let vision = match params.get("vision_encoder") {
        Some(Json::Object(o)) => o,
        Some(Json::Null) | None => {
            return Err(bad(
                "vision_encoder",
                "is absent or null: this folder has no image tower",
            ));
        }
        Some(_) => return Err(bad("vision_encoder", "is not an object")),
    };
    const OTHERS: [&str; 3] = ["num_hidden_layers", "mm_projector_id", "rope_theta"];
    for key in vision.keys() {
        let known = COUNTS.iter().any(|(k, _)| k == key)
            || FLAGS.iter().any(|(k, _)| k == key)
            || OTHERS.contains(&key.as_str());
        if !known {
            return Err(bad(
                &format!("vision_encoder.{key}"),
                "is a key this crate does not read; the tower runs Mistral's Pixtral network only",
            ));
        }
    }
    for (key, want) in COUNTS {
        let got = unsigned(vision, key).map_err(|_| {
            bad(
                &format!("vision_encoder.{key}"),
                "is absent or not an unsigned integer",
            )
        })?;
        if got != want {
            return Err(bad(
                &format!("vision_encoder.{key}"),
                format!("is {got}; the tower runs {want}"),
            ));
        }
    }
    for (key, want) in FLAGS {
        match vision.get(key).and_then(Json::as_bool) {
            Some(got) if got == want => {}
            other => {
                return Err(bad(
                    &format!("vision_encoder.{key}"),
                    format!("is {other:?}; the tower runs {want}"),
                ));
            }
        }
    }
    match vision.get("mm_projector_id").and_then(Json::as_str) {
        Some("patch_merge") => {}
        other => {
            return Err(bad(
                "vision_encoder.mm_projector_id",
                format!("is {other:?}; the tower runs \"patch_merge\""),
            ));
        }
    }
    match vision.get("rope_theta").and_then(Json::as_f64) {
        Some(theta) if theta as f32 == ROPE_THETA => {}
        other => {
            return Err(bad(
                "vision_encoder.rope_theta",
                format!("is {other:?}; the tower turns its heads at {ROPE_THETA:e}"),
            ));
        }
    }
    let n_layer = unsigned(vision, "num_hidden_layers").map_err(|_| {
        bad(
            "vision_encoder.num_hidden_layers",
            "is absent or not an unsigned integer",
        )
    })?;
    if !(1..=MAX_LAYERS).contains(&n_layer) {
        return Err(bad(
            "vision_encoder.num_hidden_layers",
            format!(
                "is {n_layer}; the tower runs 1 to {MAX_LAYERS} blocks (30 in the checkpoint, fewer in a cut)"
            ),
        ));
    }
    let out_dim = params
        .get("dim")
        .and_then(Json::as_u64)
        .ok_or_else(|| bad("dim", "is absent or not an unsigned integer"))?;
    if out_dim == 0 || out_dim % super::hparams::TILE_N != 0 {
        return Err(bad(
            "dim",
            format!(
                "is {out_dim}; the projector's output width is a GEMM tile count: it must be a positive multiple of {}",
                super::hparams::TILE_N
            ),
        ));
    }
    match params.get("norm_eps").and_then(Json::as_f64) {
        Some(eps) if eps as f32 == EPS => {}
        other => {
            return Err(bad(
                "norm_eps",
                format!(
                    "is {other:?}; the pre-projector norm takes the text model's epsilon and the tower runs {EPS:e}"
                ),
            ));
        }
    }
    Ok(Hparams {
        n_layer: n_layer as usize,
        dim: 2048,
        n_head: 16,
        ff: 6144,
        patch: 14,
        merge: 2,
        out_dim: out_dim as usize,
        eps: EPS,
        stats: CLIP,
    })
}

/// The parsed `params.json` of the checkpoint folder `dir`.
fn params_of(dir: &Path) -> Result<Json, VisionError> {
    let at = dir.join("params.json");
    let bytes = std::fs::read(&at).map_err(|e| bad(&at.display().to_string(), e.to_string()))?;
    serde_json::from_slice(&bytes).map_err(|e| bad(&at.display().to_string(), e.to_string()))
}

/// Whether the checkpoint folder `dir` declares an image tower: a `params.json` whose
/// `vision_encoder` is an object. A directory with no `params.json` (a GGUF split's) or a text-only
/// cut (`vision_encoder` null or absent) declares none.
#[must_use]
pub fn declares_tower(dir: &Path) -> bool {
    params_of(dir)
        .ok()
        .is_some_and(|p| matches!(p.get("vision_encoder"), Some(Json::Object(_))))
}

/// [`hparams`] of the `params.json` in the checkpoint folder `dir`.
pub fn hparams_of(dir: &Path) -> Result<Hparams, VisionError> {
    hparams(&params_of(dir)?)
}

/// The checkpoint's name of a tensor of [`super::names`], `None` for a name the tower has no
/// tensor under (the `[IMG_BREAK]` row, which is not a tensor of the checkpoint).
#[must_use]
pub fn source_name(llama: &str) -> Option<String> {
    const OUTSIDE: [(&str, &str); 6] = [
        ("v.patch_embd.weight", "vision_encoder.patch_conv.weight"),
        ("v.pre_ln.weight", "vision_encoder.ln_pre.weight"),
        ("mm.input_norm.weight", "pre_mm_projector_norm.weight"),
        (
            "mm.patch_merger.weight",
            "patch_merger.merging_layer.weight",
        ),
        ("mm.1.weight", "vision_language_adapter.w_in.weight"),
        ("mm.2.weight", "vision_language_adapter.w_out.weight"),
    ];
    const IN_BLOCK: [(&str, &str); 9] = [
        ("ln1.weight", "attention_norm.weight"),
        ("attn_q.weight", "attention.wq.weight"),
        ("attn_k.weight", "attention.wk.weight"),
        ("attn_v.weight", "attention.wv.weight"),
        ("attn_out.weight", "attention.wo.weight"),
        ("ln2.weight", "ffn_norm.weight"),
        ("ffn_gate.weight", "feed_forward.w1.weight"),
        ("ffn_up.weight", "feed_forward.w3.weight"),
        ("ffn_down.weight", "feed_forward.w2.weight"),
    ];
    if let Some((_, to)) = OUTSIDE.iter().find(|(from, _)| *from == llama) {
        return Some((*to).to_string());
    }
    let rest = llama.strip_prefix("v.blk.")?;
    let (block, stem) = rest.split_once('.')?;
    let block: usize = block.parse().ok()?;
    let (_, to) = IN_BLOCK.iter().find(|(from, _)| *from == stem)?;
    Some(format!("vision_encoder.transformer.layers.{block}.{to}"))
}

/// One tensor of the tower's table as the checkpoint holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// The name in [`super::names`] (what the tower loads by).
    pub llama: String,
    /// The checkpoint's name ([`source_name`]).
    pub name: String,
    /// The torch shape, outermost axis first: ggml's dims reversed.
    pub shape: Vec<usize>,
}

/// Every tensor of a tower of `hp`, in [`tensors::expected`]'s order: the checkpoint has all but
/// the `[IMG_BREAK]` row of that table.
#[must_use]
pub fn rows(hp: &Hparams) -> Vec<Row> {
    tensors::expected(hp)
        .into_iter()
        .filter_map(|e| {
            let name = source_name(&e.name)?;
            Some(Row {
                llama: e.name,
                name,
                shape: e.dims.iter().rev().map(|&d| d as usize).collect(),
            })
        })
        .collect()
}

fn tensor_err(name: &str, detail: impl Into<String>) -> VisionError {
    VisionError::Tensor {
        name: name.to_string(),
        detail: detail.into(),
    }
}

/// A checkpoint folder opened for the tower.
pub struct Consolidated {
    folder: Folder,
    hp: Hparams,
}

impl std::fmt::Debug for Consolidated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Consolidated")
            .field("dir", &self.folder.dir())
            .field("hp", &self.hp)
            .finish()
    }
}

impl Consolidated {
    /// The folder `dir` read for a tower of `hp`: the folder's headers checked against [`rows`]
    /// (each tensor there once, BF16, at its shape; no other tensor under [`PREFIXES`]) and the
    /// text embedding table present as BF16 with `hp.out_dim` columns. Refused by tensor name.
    pub fn open(dir: &Path, hp: &Hparams) -> Result<Consolidated, VisionError> {
        let table = rows(hp);
        let mut wanted: Vec<&str> = table.iter().map(|r| r.name.as_str()).collect();
        wanted.push(EMBEDDING);
        let folder = Folder::open_part(dir, &wanted)
            .map_err(|e| tensor_err(&dir.display().to_string(), e.to_string()))?;
        for row in &table {
            let raw = folder
                .raw(&row.name)
                .map_err(|e| tensor_err(&row.name, e.to_string()))?;
            if raw.dtype != Dtype::Bf16 {
                return Err(tensor_err(
                    &row.name,
                    format!("is {}; the tower reads BF16", raw.dtype.name()),
                ));
            }
            if raw.shape != row.shape.as_slice() {
                return Err(tensor_err(
                    &row.name,
                    format!(
                        "has shape {:?}; the tower's table has {:?}",
                        raw.shape, row.shape
                    ),
                ));
            }
        }
        if let Some(extra) = folder.names().find(|n| {
            PREFIXES.iter().any(|p| n.starts_with(p)) && !table.iter().any(|r| r.name == *n)
        }) {
            return Err(tensor_err(
                extra,
                format!(
                    "is a tower tensor the table of a {}-block tower does not hold",
                    hp.n_layer
                ),
            ));
        }
        let emb = folder
            .raw(EMBEDDING)
            .map_err(|e| tensor_err(EMBEDDING, e.to_string()))?;
        if emb.dtype != Dtype::Bf16 || emb.shape.len() != 2 || emb.shape[1] != hp.out_dim {
            return Err(tensor_err(
                EMBEDDING,
                format!(
                    "is {} {:?}; the break row needs a BF16 table of {} columns",
                    emb.dtype.name(),
                    emb.shape,
                    hp.out_dim
                ),
            ));
        }
        if emb.shape[0] <= IMAGE_END_ID as usize {
            return Err(tensor_err(
                EMBEDDING,
                format!("has {} rows, fewer than the image ids", emb.shape[0]),
            ));
        }
        Ok(Consolidated {
            folder,
            hp: hp.clone(),
        })
    }

    /// The tower's hyperparameters.
    #[must_use]
    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    fn raw_of(&self, llama: &str) -> Result<safetensors::Raw<'_>, VisionError> {
        let name = source_name(llama)
            .ok_or_else(|| tensor_err(llama, "has no tensor in the checkpoint"))?;
        self.folder
            .raw(&name)
            .map_err(|e| tensor_err(&name, e.to_string()))
    }

    /// The values of `llama` (a name of [`super::names`]) as stored: bf16 bits.
    pub fn bf16(&self, llama: &str) -> Result<Vec<u16>, VisionError> {
        Ok(bf16_bits(self.raw_of(llama)?.bytes))
    }

    /// The values of `llama` widened to f32, which is exact for bf16.
    pub fn f32s(&self, llama: &str) -> Result<Vec<f32>, VisionError> {
        Ok(self
            .raw_of(llama)?
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect())
    }

    /// The `[IMG_BREAK]` row: row [`IMAGE_BREAK_ID`] of the text embedding, bf16.
    pub fn img_break(&self) -> Result<Vec<u16>, VisionError> {
        self.embedding_row(IMAGE_BREAK_ID)
    }

    /// The `[IMG_END]` row: row [`IMAGE_END_ID`] of the text embedding, bf16. The image's last
    /// position keeps the text model's own embedding of it (`mistral_common::spans`), which a
    /// serve seat that takes the whole span as rows appends to the tower's.
    pub fn img_end(&self) -> Result<Vec<u16>, VisionError> {
        self.embedding_row(IMAGE_END_ID)
    }

    /// Row `id` of the text embedding table, bf16.
    fn embedding_row(&self, id: u32) -> Result<Vec<u16>, VisionError> {
        let emb = self
            .folder
            .raw(EMBEDDING)
            .map_err(|e| tensor_err(EMBEDDING, e.to_string()))?;
        let width = self.hp.out_dim;
        let at = id as usize * width * 2;
        Ok(bf16_bits(&emb.bytes[at..at + width * 2]))
    }
}

fn bf16_bits(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::PathBuf;

    use serde_json::json;

    use super::super::names;
    use super::*;

    /// Nano's real `params.json` (md5-equal to the file on the box), kept by the door's fixtures.
    fn nano() -> Json {
        serde_json::from_str(include_str!(
            "../../../../hf/tests/fixtures/mistral5-params.json"
        ))
        .expect("params.json")
    }

    #[test]
    fn nanos_params_are_the_tower_this_crate_runs() {
        let hp = hparams(&nano()).expect("nano's tower");
        assert_eq!(
            (
                hp.n_layer, hp.dim, hp.n_head, hp.ff, hp.patch, hp.merge, hp.out_dim
            ),
            (30, 2048, 16, 6144, 14, 2, 3072)
        );
        assert_eq!(hp.eps, 1e-5);
        assert_eq!(hp.stats, CLIP);
    }

    /// Every value this crate does not run is refused by key and value.
    #[test]
    fn other_values_are_refused_by_key() {
        let with = |path: &[&str], v: Json| {
            let mut p = nano();
            let (last, parents) = path.split_last().expect("a path");
            let mut at = &mut p;
            for k in parents {
                at = at.get_mut(*k).expect("key");
            }
            at[*last] = v;
            p
        };
        let cases = [
            (
                with(&["vision_encoder", "hidden_size"], json!(1024)),
                "vision_encoder.hidden_size: is 1024; the tower runs 2048",
            ),
            (
                with(&["vision_encoder", "patch_size"], json!(16)),
                "vision_encoder.patch_size: is 16",
            ),
            (
                with(&["vision_encoder", "image_break_token_id"], json!(7)),
                "vision_encoder.image_break_token_id: is 7",
            ),
            (
                with(&["vision_encoder", "adapter_bias"], json!(true)),
                "vision_encoder.adapter_bias: is Some(true)",
            ),
            (
                with(
                    &["vision_encoder", "projector_gelu_tanh_approximate"],
                    json!(false),
                ),
                "vision_encoder.projector_gelu_tanh_approximate: is Some(false)",
            ),
            (
                with(&["vision_encoder", "mm_projector_id"], json!("mlp")),
                "vision_encoder.mm_projector_id",
            ),
            (
                with(&["vision_encoder", "rope_theta"], json!(1.0e6)),
                "vision_encoder.rope_theta",
            ),
            (
                with(&["vision_encoder", "num_hidden_layers"], json!(31)),
                "vision_encoder.num_hidden_layers: is 31",
            ),
            (
                with(&["vision_encoder", "num_hidden_layers"], json!(0)),
                "vision_encoder.num_hidden_layers: is 0",
            ),
            (
                with(&["vision_encoder", "extra"], json!(1)),
                "vision_encoder.extra: is a key this crate does not read",
            ),
            (
                with(&["vision_encoder"], Json::Null),
                "vision_encoder: is absent or null",
            ),
            (with(&["dim"], json!(3000)), "dim: is 3000"),
            (with(&["norm_eps"], json!(1e-6)), "norm_eps"),
        ];
        for (params, want) in cases {
            let e = hparams(&params).expect_err(want).to_string();
            assert!(e.contains(want), "{e:?} lacks {want:?}");
        }
    }

    #[test]
    fn a_cut_of_the_first_layers_is_a_tower() {
        let mut p = nano();
        p["vision_encoder"]["num_hidden_layers"] = json!(2);
        let hp = hparams(&p).expect("two blocks");
        assert_eq!(hp.n_layer, 2);
        assert_eq!(rows(&hp).len(), 6 + 2 * 9);
    }

    /// The table is the checkpoint's own: the 276 vision rows of the door's names fixture
    /// (`crates/hf/tests/fixtures/mistral5-names.tsv`, derived from `tensors.json`) in name, dtype
    /// and shape, and the bytes sum to the 3,339,231,232 B the door counted.
    #[test]
    fn the_table_is_the_checkpoints_vision_tensors() {
        let tsv = include_str!("../../../../hf/tests/fixtures/mistral5-names.tsv");
        let mut fixture: Vec<(String, Vec<usize>)> = Vec::new();
        let mut bytes = 0u64;
        for line in tsv.lines() {
            let mut f = line.split('\t');
            let (name, ty, shape) = (f.next().unwrap(), f.next().unwrap(), f.next().unwrap());
            if PREFIXES.iter().any(|p| name.starts_with(p)) {
                assert_eq!(ty, "BF16", "{name}");
                let shape: Vec<usize> = shape.split(',').map(|d| d.parse().expect("dim")).collect();
                bytes += 2 * shape.iter().product::<usize>() as u64;
                fixture.push((name.to_string(), shape));
            }
        }
        fixture.sort();
        let hp = hparams(&nano()).expect("tower");
        let mut ours: Vec<(String, Vec<usize>)> =
            rows(&hp).into_iter().map(|r| (r.name, r.shape)).collect();
        ours.sort();
        assert_eq!(ours.len(), 276);
        assert_eq!(ours, fixture);
        assert_eq!(bytes, 3_339_231_232);
    }

    #[test]
    fn every_llama_name_maps_once_and_the_break_row_maps_to_nothing() {
        let hp = hparams(&nano()).expect("tower");
        let table = tensors::expected(&hp);
        assert_eq!(table.len(), 277);
        let mapped: HashSet<String> = table.iter().filter_map(|e| source_name(&e.name)).collect();
        assert_eq!(mapped.len(), 276);
        assert_eq!(source_name(&names::img_break()), None);
        assert_eq!(
            source_name(&names::ffn_gate_weight(7)).as_deref(),
            Some("vision_encoder.transformer.layers.7.feed_forward.w1.weight")
        );
        assert_eq!(
            source_name(&names::ffn_up_weight(7)).as_deref(),
            Some("vision_encoder.transformer.layers.7.feed_forward.w3.weight")
        );
        assert_eq!(
            source_name(&names::attn_out_weight(29)).as_deref(),
            Some("vision_encoder.transformer.layers.29.attention.wo.weight")
        );
        assert_eq!(source_name("v.blk.x.ln1.weight"), None);
        assert_eq!(source_name("v.blk.3.nothing.weight"), None);
    }

    /// A tower of small widths, every tensor filled with the index of its row in the table, in a
    /// folder of two shards; `drop` names a tensor to leave out and `extra` one to add.
    fn folder(
        tag: &str,
        hp: &Hparams,
        drop: Option<&str>,
        extra: Option<(&str, Vec<usize>)>,
    ) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("consolidated-{tag}-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).expect("dir");
        let mut made: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        for (i, row) in rows(hp).into_iter().enumerate() {
            if drop == Some(row.name.as_str()) {
                continue;
            }
            let n: usize = row.shape.iter().product();
            let bytes = (0..n)
                .flat_map(|k| (((i * 7 + k) % 251) as u16 | 0x3f00).to_le_bytes())
                .collect();
            made.push((row.name, row.shape, bytes));
        }
        let vocab = 20;
        let emb: Vec<u8> = (0..vocab * hp.out_dim)
            .flat_map(|k| (k as u16).to_le_bytes())
            .collect();
        made.push((EMBEDDING.to_string(), vec![vocab, hp.out_dim], emb));
        if let Some((name, shape)) = extra {
            let n: usize = shape.iter().product();
            made.push((name.to_string(), shape, vec![0; 2 * n]));
        }
        let (a, b) = made.split_at(made.len() / 2);
        for (file, part) in [
            ("consolidated-00001-of-00002.safetensors", a),
            ("consolidated-00002-of-00002.safetensors", b),
        ] {
            let tensors: Vec<(&str, &str, &[usize], &[u8])> = part
                .iter()
                .map(|(n, s, b)| (n.as_str(), "BF16", s.as_slice(), b.as_slice()))
                .collect();
            std::fs::write(dir.join(file), safetensors::write(&tensors)).expect("shard");
        }
        dir
    }

    fn small() -> Hparams {
        Hparams {
            n_layer: 2,
            dim: 128,
            n_head: 1,
            ff: 256,
            patch: 14,
            merge: 2,
            out_dim: 64,
            eps: 1e-5,
            stats: CLIP,
        }
    }

    #[test]
    fn a_folder_reads_by_the_towers_names() {
        let hp = small();
        let dir = folder("ok", &hp, None, None);
        let c = Consolidated::open(&dir, &hp).expect("opens");
        let table = rows(&hp);
        let at = table
            .iter()
            .position(|r| r.llama == names::attn_q_weight(1))
            .expect("row");
        let q = c.bf16(&names::attn_q_weight(1)).expect("q");
        assert_eq!(q.len(), 128 * 128);
        assert_eq!(q[0], ((at * 7) % 251) as u16 | 0x3f00);
        let g = c.f32s(&names::pre_ln_weight()).expect("gain");
        assert_eq!(
            g[0].to_bits() >> 16,
            u32::from(c.bf16(&names::pre_ln_weight()).expect("bits")[0])
        );
        let brk = c.img_break().expect("break");
        assert_eq!(brk.len(), 64);
        assert_eq!(brk[0], (12 * 64) as u16);
        assert!(c.bf16(&names::img_break()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_missing_tensor_is_refused_by_name() {
        let hp = small();
        let name = "vision_encoder.transformer.layers.1.attention.wv.weight";
        let dir = folder("missing", &hp, Some(name), None);
        let e = Consolidated::open(&dir, &hp)
            .expect_err("missing")
            .to_string();
        assert!(e.contains(name), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tower_tensor_the_table_does_not_hold_is_refused_by_name() {
        let hp = small();
        let name = "vision_encoder.transformer.layers.2.attention.wq.weight";
        let dir = folder("extra", &hp, None, Some((name, vec![128, 128])));
        let e = Consolidated::open(&dir, &hp)
            .expect_err("extra")
            .to_string();
        assert!(e.contains(name) && e.contains("2-block"), "{e}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_tensor_of_another_width_is_refused_by_name() {
        let hp = small();
        let dir = folder("width", &hp, None, None);
        let wrong = Hparams { out_dim: 128, ..hp };
        let e = Consolidated::open(&dir, &wrong)
            .expect_err("shape")
            .to_string();
        assert!(
            e.contains("vision_language_adapter") || e.contains("tok_embeddings"),
            "{e}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
