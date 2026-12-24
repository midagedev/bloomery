//! Hy4.1-flash's DFly2.1 draft: a folder of the target's whole `config.json`, whose `dfly_*` keys
//! state the draft beside the target's `text_config`, and one safetensors file of BF16 tensors under
//! [`PREFIX`]. [`read`] takes the config, [`fits`] holds it to the target it is opened beside,
//! [`tensors`] states every tensor the draft reads and [`check`] holds a file's header to that
//! statement. The reference is SGLang's `configs/hy_v4_dfly.py` and
//! `models/hunyuan_v4_flash_dfly.py` with its PR 61121.
//!
//! The config can also state forms this reader has no layers for: a block that does not draft from
//! its anchor, a local window, an attention that is not causal, hyper-connections in the draft, a
//! head of its own, a hidden correction, a fusion of other rows. Each is refused by its key.

use safetensors::{Dtype, Safetensors};
use serde_json::Value;

use super::{Error, field, flag, ids, kind, size, uint};

/// The `model_type`, and a GGUF's `general.architecture`, of the one target the draft reads.
pub const TARGET: &str = "hy_v4_flash";

/// The release of the one checkpoint a DFly2.1 draft is trained against. Hy4-flash states the same
/// architecture, widths and sparse layers, so only a name tells the two apart ([`release`]).
pub const RELEASE: &str = "4.1";

/// The prefix of the draft's tensors.
pub const PREFIX: &str = "model.dfly_layers.";

/// The block rows the fused row enters under `dfly_mtp_fusion: fuse012`, a gate each.
pub const FUSE_ROWS: usize = 3;

/// The draft as its config states it.
#[derive(Clone, Debug, PartialEq)]
pub struct Draft {
    /// The target layers whose cache and lists the draft's layers read, one a draft layer.
    pub layers: Vec<usize>,
    /// The target's list width.
    pub top_k: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub mask_id: u32,
    /// The block's rows, each of which drafts an id: `dfly_block_size` counts the anchor's id too.
    pub rows: usize,
    pub eps: f32,
    pub q_lora: usize,
    /// A cache row's latent values, and its rotated ones.
    pub latent: usize,
    pub rope: usize,
    pub heads: usize,
    /// A query head's values that are not rotated.
    pub nope: usize,
    pub head_v: usize,
    pub ff: usize,
    /// The correction's low row and its gated width.
    pub rank: usize,
    pub inter: usize,
    /// The sparse layers' rope base.
    pub rope_base: f32,
}

/// The Hy4 release `name` states: the digits after `hy`, a separator or a `v` between them
/// (`Hy4.1-flash` is `4.1`, `hy_v4_flash` `4`). `None` for a name that states none.
#[must_use]
pub fn release(name: &str) -> Option<&str> {
    let bytes = name.as_bytes();
    let digit = |i: usize| bytes.get(i).is_some_and(u8::is_ascii_digit);
    (0..bytes.len()).find_map(|i| {
        let starts = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if !starts || !name.get(i..i + 2)?.eq_ignore_ascii_case("hy") {
            return None;
        }
        let from = (i + 2..bytes.len())
            .find(|&j| !matches!(bytes[j], b'-' | b'_' | b' ' | b'v' | b'V'))
            .filter(|&j| digit(j))?;
        let mut end = from;
        while digit(end) || (bytes.get(end) == Some(&b'.') && digit(end + 1)) {
            end += 1;
        }
        Some(&name[from..end])
    })
}

/// The target a draft is opened beside, as its own file states it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target<'a> {
    pub arch: &'a str,
    pub hidden: usize,
    pub vocab: usize,
    pub top_k: usize,
    /// A trunk layer each: whether it is a sparse one, with a cache row a position and a list.
    pub sparse: &'a [bool],
    /// The names the file goes by, the one its header states first.
    pub names: &'a [&'a str],
}

impl<'a> Target<'a> {
    /// The release the first name that states one states ([`release`]).
    #[must_use]
    pub fn release(&self) -> Option<&'a str> {
        self.names.iter().find_map(|n| release(n))
    }

    /// Why the names do not pair the target with the draft; `None` where they state [`RELEASE`]. A
    /// name is all that tells, and it can be wrong: the caller refuses the pair or says so and drafts.
    #[must_use]
    pub fn unpaired(&self) -> Option<String> {
        let state = match self.release() {
            Some(RELEASE) => return None,
            Some(have) => format!("Hy{have}"),
            None => "no Hy4 release".to_owned(),
        };
        Some(format!(
            "the target's names {:?} state {state}, and the draft is Hy{RELEASE}-flash's: beside \
             another checkpoint few of its ids are kept",
            self.names
        ))
    }
}

fn number(obj: &Value, key: &'static str) -> Result<f32, Error> {
    let v = field(obj, key)?;
    v.as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or_else(|| Error::Type {
            key,
            got: kind(v),
            want: "a positive number",
        })
}

/// `key` holds `want`, the one form the draft's layers have.
fn only(obj: &Value, key: &'static str, want: &Value) -> Result<(), Error> {
    let have = obj.get(key).unwrap_or(&Value::Null);
    if have == want {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "`{key}` is {have}; the draft's layers are built for {want}"
    )))
}

/// The draft `text`, a checkpoint folder's `config.json`, states. A config of another target and a
/// form this reader has no layers for are refused by name.
pub fn read(text: &str) -> Result<Draft, Error> {
    let root: Value = serde_json::from_str(text).map_err(|e| Error::Json(e.to_string()))?;
    let t = field(&root, "text_config")?;
    only(&root, "model_type", &TARGET.into())?;
    let d = &root;
    for (key, want) in [
        ("dfly_sample_from_anchor", Value::Bool(true)),
        ("dfly_context_local_window", Value::Null),
        ("dfly_attn_causal", Value::Bool(true)),
        ("dfly_attn_post_proj_norm", Value::Bool(true)),
        ("dfly_mtp_fusion", "fuse012".into()),
        ("dfly_mlp_type", "dense".into()),
        ("dfly_enable_logit_correction", Value::Bool(true)),
        ("dfly_enable_confidence_head", Value::Bool(true)),
        ("dfly_confidence_head_with_lc", Value::Bool(true)),
    ] {
        only(d, key, &want)?;
    }
    for key in [
        "dfly_enable_ihc",
        "dfly_has_own_lm_head",
        "dfly_enable_hidden_correction",
    ] {
        if flag(d, key, false)? {
            return Err(Error::Unsupported(format!(
                "`{key}` is true; the draft's layers have no such part"
            )));
        }
    }
    let layers = ids(d, "dfly_target_kv_layers")?;
    let lists = ids(d, "dfly_target_index_layer")?;
    if layers != lists {
        return Err(Error::Unsupported(format!(
            "`dfly_target_kv_layers` {layers:?} and `dfly_target_index_layer` {lists:?} differ; a \
             draft layer reads one target layer's cache through that layer's list"
        )));
    }
    let n = size(d, "dfly_num_hidden_layers")?;
    if n == 0 || layers.len() != n {
        return Err(Error::Unsupported(format!(
            "`dfly_num_hidden_layers` is {n} over the target layers {layers:?}"
        )));
    }
    let block = size(d, "dfly_block_size")?;
    let slots = size(d, "dfly_logit_correction_num_slots")?;
    if block < 2 || slots != block - 1 {
        return Err(Error::Unsupported(format!(
            "`dfly_block_size` is {block} and `dfly_logit_correction_num_slots` {slots}; a slot \
             scale a drafted id, one id fewer than the block"
        )));
    }
    let mask_id = u32::try_from(uint(d, "dfly_mask_token_id")?)
        .map_err(|_| Error::Unsupported("`dfly_mask_token_id` is no u32 id".into()))?;
    let ropes = field(field(t, "rope_parameters")?, "deepseek_sparse_attention")?;
    let out = Draft {
        top_k: size(d, "dfly_target_index_topk")?,
        hidden: size(t, "hidden_size")?,
        vocab: size(t, "vocab_size")?,
        mask_id,
        rows: block - 1,
        eps: number(d, "dfly_rms_norm_eps")?,
        q_lora: size(t, "q_lora_rank")?,
        latent: size(t, "kv_lora_rank")?,
        rope: size(t, "qk_rope_head_dim")?,
        heads: size(t, "num_attention_heads")?,
        nope: size(t, "qk_nope_head_dim")?,
        head_v: size(t, "v_head_dim")?,
        ff: size(d, "dfly_intermediate_size")?,
        rank: size(d, "dfly_logit_correction_rank")?,
        inter: size(d, "dfly_logit_correction_intermediate_size")?,
        rope_base: number(ropes, "rope_theta")?,
        layers,
    };
    if out.mask_id as usize >= out.vocab {
        return Err(Error::Unsupported(format!(
            "`dfly_mask_token_id` {} of a vocabulary of {}",
            out.mask_id, out.vocab
        )));
    }
    Ok(out)
}

/// Whether draft `d` reads `t`'s shapes, refused by the first that differs. Whose draft it is only the
/// names tell ([`Target::unpaired`]), and the caller judges those.
pub fn fits(d: &Draft, t: &Target<'_>) -> Result<(), Error> {
    let refuse = |why: String| Err(Error::Unsupported(why));
    if t.arch != TARGET {
        return refuse(format!(
            "a DFly2.1 draft reads a {TARGET} target's cache and lists; the target is {}",
            t.arch
        ));
    }
    for (what, have, want) in [
        ("hidden width", d.hidden, t.hidden),
        ("vocabulary", d.vocab, t.vocab),
        ("list width", d.top_k, t.top_k),
    ] {
        if have != want {
            return refuse(format!(
                "the draft's {what} is {have}; the target's is {want}"
            ));
        }
    }
    match d
        .layers
        .iter()
        .find(|&&l| !t.sparse.get(l).copied().unwrap_or(false))
    {
        Some(l) => refuse(format!(
            "the draft reads target layer {l}, which is no sparse layer of the target's {}",
            t.sparse.len()
        )),
        None => Ok(()),
    }
}

/// Every tensor the draft reads and its shape, in the file's names.
#[must_use]
pub fn tensors(d: &Draft) -> Vec<(String, Vec<usize>)> {
    let h = d.hidden;
    let (vals, row) = (d.heads * d.head_v, d.latent + d.rope);
    let mut out = Vec::new();
    let mut put = |name: String, shape: &[usize]| out.push((name, shape.to_vec()));
    for i in 0..d.layers.len() {
        for (name, shape) in [
            ("input_layernorm.weight", &[h][..]),
            ("post_attention_layernorm.weight", &[h]),
            ("mlp.gate_proj.weight", &[d.ff, h]),
            ("mlp.up_proj.weight", &[d.ff, h]),
            ("mlp.down_proj.weight", &[h, d.ff]),
            ("self_attn.q_a_proj.weight", &[d.q_lora, h]),
            ("self_attn.q_a_layernorm.weight", &[d.q_lora]),
            (
                "self_attn.q_b_proj.weight",
                &[d.heads * (d.nope + d.rope), d.q_lora],
            ),
            ("self_attn.kv_a_proj_with_mqa.weight", &[row, h]),
            ("self_attn.kv_a_layernorm.weight", &[d.latent]),
            (
                "self_attn.kv_b_proj.weight",
                &[d.heads * (d.nope + d.head_v), d.latent],
            ),
            ("self_attn.linear_gate.weight", &[vals, h]),
            ("self_attn.o_proj.weight", &[h, vals]),
            ("self_attn.post_proj_norm.weight", &[h]),
            ("self_attn.learnable_sink_param", &[d.heads]),
        ] {
            put(layer(i, name), shape);
        }
    }
    for (name, shape) in [
        ("final_norm.weight", &[h][..]),
        ("mtp_fusion.enorm.weight", &[h]),
        ("mtp_fusion.hnorm.weight", &[h]),
        ("mtp_fusion.eh_proj.weight", &[h, 2 * h]),
        ("mtp_fusion.gate", &[h]),
        ("mtp_fusion.gate1", &[h]),
        ("mtp_fusion.gate2", &[h]),
        ("logit_correction.hidden_norm.weight", &[h]),
        ("logit_correction.embed_norm.weight", &[h]),
        ("logit_correction.gate_proj.weight", &[d.inter, 2 * h]),
        ("logit_correction.up_proj.weight", &[d.inter, 2 * h]),
        ("logit_correction.down_proj.weight", &[d.rank, d.inter]),
        ("logit_correction.out_proj.weight", &[d.vocab, d.rank]),
        ("logit_correction.slot_scale", &[d.rows]),
        ("confidence_head.proj.weight", &[1, h + d.rank]),
        ("confidence_head.proj.bias", &[1]),
    ] {
        put(format!("{PREFIX}{name}"), shape);
    }
    out
}

/// Tensor `name` of draft layer `i`.
#[must_use]
pub fn layer(i: usize, name: &str) -> String {
    format!("{PREFIX}{i}.{name}")
}

/// `file`'s header against [`tensors`]: each tensor BF16 at its shape, none missing and none the
/// draft does not read, the first that differs refused by name.
pub fn check(d: &Draft, file: &Safetensors) -> Result<(), Error> {
    let want = tensors(d);
    let refuse = |name: &str, detail: String| {
        Err(Error::Tensor {
            name: name.to_owned(),
            detail,
        })
    };
    for (name, shape) in &want {
        let Some(e) = file.entry(name) else {
            return refuse(name, "is missing".into());
        };
        if e.dtype != Dtype::Bf16 || e.shape != *shape {
            return refuse(
                name,
                format!(
                    "is {} {:?}; the draft reads BF16 {shape:?}",
                    e.dtype.name(),
                    e.shape
                ),
            );
        }
    }
    match file.names().find(|n| !want.iter().any(|(w, _)| w == n)) {
        Some(extra) => refuse(extra, "is not one the draft reads".into()),
        None => Ok(()),
    }
}

#[cfg(test)]
#[path = "dfly_tests.rs"]
mod tests;
