//! Every tensor name of an `inkling2v` encoder file: the class row and its position, the patch
//! embedding (no bias), the position table, the front LayerNorm, the `v.blk.{N}.*` names every
//! ViT block carries (query, key and value apart, each with a bias; `ls1` and `ls2`, the
//! residual scales, with a weight only) and the projector's two layers (`mm.1`, `mm.2`, neither
//! with a bias). [`super::tensors`] checks a file against this list. [`mlx_name`] maps each name
//! to the tensor of the same weights in the MLX folder the Mac tower reads.
//!
//! The file has no post norm, no fused projection and no newline row.

use crate::arch::naming::{Part, blk, mm, vit};

pub use crate::arch::naming::patch_embd_weight;

const CLASS_EMBD: &str = "class_embd";
const CLASS_POSITION_EMBD: &str = "class_position_embd";
const POSITION_EMBD: &str = "position_embd";
const PRE_LN: &str = "pre_ln";
const LN1: &str = "ln1";
const LN2: &str = "ln2";
const LS1: &str = "ls1";
const LS2: &str = "ls2";
const ATTN_Q: &str = "attn_q";
const ATTN_K: &str = "attn_k";
const ATTN_V: &str = "attn_v";
const ATTN_OUT: &str = "attn_out";
const FFN_UP: &str = "ffn_up";
const FFN_DOWN: &str = "ffn_down";

/// `v.class_embd` — the class row's embedding; a bare parameter, the name has no leaf.
pub fn class_embd() -> String {
    format!("v.{CLASS_EMBD}")
}

/// `v.class_position_embd.weight` — the class row's position embedding, added to
/// [`class_embd`] (the reference's `cls_position_embedding`).
pub fn class_position_embd() -> String {
    vit(CLASS_POSITION_EMBD, Part::Weight)
}

/// `v.position_embd.weight` — the learned position table, one row per position of a square grid.
pub fn position_embd() -> String {
    vit(POSITION_EMBD, Part::Weight)
}

/// `v.pre_ln.weight` — the gain of the LayerNorm ahead of the blocks.
pub fn pre_ln_weight() -> String {
    vit(PRE_LN, Part::Weight)
}

/// `v.pre_ln.bias`.
pub fn pre_ln_bias() -> String {
    vit(PRE_LN, Part::Bias)
}

macro_rules! block_names {
    ($($weight:ident, $bias:ident, $stem:ident, $doc:literal;)*) => {$(
        #[doc = concat!("`v.blk.{block}.", $doc, ".weight`.")]
        pub fn $weight(block: usize) -> String {
            blk(block, $stem, Part::Weight)
        }
        #[doc = concat!("`v.blk.{block}.", $doc, ".bias`.")]
        pub fn $bias(block: usize) -> String {
            blk(block, $stem, Part::Bias)
        }
    )*};
}

block_names! {
    ln1_weight, ln1_bias, LN1, "ln1";
    ln2_weight, ln2_bias, LN2, "ln2";
    attn_q_weight, attn_q_bias, ATTN_Q, "attn_q";
    attn_k_weight, attn_k_bias, ATTN_K, "attn_k";
    attn_v_weight, attn_v_bias, ATTN_V, "attn_v";
    attn_out_weight, attn_out_bias, ATTN_OUT, "attn_out";
    ffn_up_weight, ffn_up_bias, FFN_UP, "ffn_up";
    ffn_down_weight, ffn_down_bias, FFN_DOWN, "ffn_down";
}

/// `v.blk.{block}.ls1.weight` — the scale of the attention branch of a block (the reference's
/// `lambda_1`), a bare parameter the converter names with a weight leaf.
pub fn ls1_weight(block: usize) -> String {
    blk(block, LS1, Part::Weight)
}

/// `v.blk.{block}.ls2.weight` — the scale of the MLP branch (`lambda_2`).
pub fn ls2_weight(block: usize) -> String {
    blk(block, LS2, Part::Weight)
}

/// `mm.1.weight` — the projector's first layer, ggml dims `[4·dim, 4·dim]`, no bias.
pub fn mm1_weight() -> String {
    mm(1, Part::Weight)
}

/// `mm.2.weight` — the projector's second layer to the text model's width, ggml dims
/// `[4·dim, out]`, no bias.
pub fn mm2_weight() -> String {
    mm(2, Part::Weight)
}

/// The prefix of every vision tensor of the MLX folder (`model.safetensors.index.json`).
pub const MLX: &str = "model.vision_tower";

/// The MLX folder's name of the tensor the file names `name`, or `None` for a name that is not
/// one of the file's. The weights are the same values (the bf16 matrices byte for byte, the f32
/// vectors exactly as bf16); the layouts differ in one tensor, the patch embedding, which the
/// file holds as a convolution kernel `[dim, 3, p, p]` and the folder as the linear weight
/// `[dim, p·p·3]` in (row, column, channel) order, and in the shapes' axis order, which ggml
/// writes reversed.
#[must_use]
pub fn mlx_name(name: &str) -> Option<String> {
    if let Some(rest) = name.strip_prefix("v.blk.") {
        let (block, leaf) = rest.split_once('.')?;
        let block: usize = block.parse().ok()?;
        let leaf = match leaf {
            "ln1.weight" => "layernorm_before.weight",
            "ln1.bias" => "layernorm_before.bias",
            "ln2.weight" => "layernorm_after.weight",
            "ln2.bias" => "layernorm_after.bias",
            "ls1.weight" => "lambda_1",
            "ls2.weight" => "lambda_2",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_out.weight" => "self_attn.out_proj.weight",
            "attn_out.bias" => "self_attn.out_proj.bias",
            "ffn_up.weight" => "mlp.fc1.weight",
            "ffn_up.bias" => "mlp.fc1.bias",
            "ffn_down.weight" => "mlp.fc2.weight",
            "ffn_down.bias" => "mlp.fc2.bias",
            _ => return None,
        };
        return Some(format!("{MLX}.layers.{block}.{leaf}"));
    }
    let tail = match name {
        "v.class_embd" => "embeddings.class_embedding",
        "v.class_position_embd.weight" => "embeddings.cls_position_embedding",
        "v.patch_embd.weight" => "embeddings.patch_embedding.weight",
        "v.position_embd.weight" => "embeddings.position_embedding.weight",
        "v.pre_ln.weight" => "pre_layernorm.weight",
        "v.pre_ln.bias" => "pre_layernorm.bias",
        "mm.1.weight" => "merger.linear_1.weight",
        "mm.2.weight" => "merger.linear_2.weight",
        _ => return None,
    };
    Some(format!("{MLX}.{tail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every name of the file as llama.cpp's converter writes it
    /// (`Inkling2VisionModel.modify_tensors`).
    #[test]
    fn inkling2v_the_names_are_the_files() {
        assert_eq!(class_embd(), "v.class_embd");
        assert_eq!(class_position_embd(), "v.class_position_embd.weight");
        assert_eq!(patch_embd_weight(), "v.patch_embd.weight");
        assert_eq!(position_embd(), "v.position_embd.weight");
        assert_eq!(pre_ln_weight(), "v.pre_ln.weight");
        assert_eq!(pre_ln_bias(), "v.pre_ln.bias");
        assert_eq!(ln1_weight(0), "v.blk.0.ln1.weight");
        assert_eq!(ln1_bias(1), "v.blk.1.ln1.bias");
        assert_eq!(ln2_weight(5), "v.blk.5.ln2.weight");
        assert_eq!(ln2_bias(6), "v.blk.6.ln2.bias");
        assert_eq!(ls1_weight(22), "v.blk.22.ls1.weight");
        assert_eq!(ls2_weight(3), "v.blk.3.ls2.weight");
        assert_eq!(attn_q_weight(22), "v.blk.22.attn_q.weight");
        assert_eq!(attn_q_bias(2), "v.blk.2.attn_q.bias");
        assert_eq!(attn_k_weight(3), "v.blk.3.attn_k.weight");
        assert_eq!(attn_k_bias(4), "v.blk.4.attn_k.bias");
        assert_eq!(attn_v_weight(7), "v.blk.7.attn_v.weight");
        assert_eq!(attn_v_bias(8), "v.blk.8.attn_v.bias");
        assert_eq!(attn_out_weight(9), "v.blk.9.attn_out.weight");
        assert_eq!(attn_out_bias(10), "v.blk.10.attn_out.bias");
        assert_eq!(ffn_up_weight(11), "v.blk.11.ffn_up.weight");
        assert_eq!(ffn_up_bias(12), "v.blk.12.ffn_up.bias");
        assert_eq!(ffn_down_weight(13), "v.blk.13.ffn_down.weight");
        assert_eq!(ffn_down_bias(14), "v.blk.14.ffn_down.bias");
        assert_eq!(mm1_weight(), "mm.1.weight");
        assert_eq!(mm2_weight(), "mm.2.weight");
    }

    /// The MLX folder's names of a few tensors, and a name that is not the file's maps to none.
    #[test]
    fn inkling2v_the_mlx_names() {
        for (name, want) in [
            ("v.class_embd", "embeddings.class_embedding"),
            ("v.patch_embd.weight", "embeddings.patch_embedding.weight"),
            ("v.blk.0.ls1.weight", "layers.0.lambda_1"),
            (
                "v.blk.22.attn_out.bias",
                "layers.22.self_attn.out_proj.bias",
            ),
            ("v.blk.7.ffn_down.weight", "layers.7.mlp.fc2.weight"),
            ("mm.2.weight", "merger.linear_2.weight"),
        ] {
            assert_eq!(
                mlx_name(name),
                Some(format!("model.vision_tower.{want}")),
                "{name}"
            );
        }
        for stranger in [
            "v.patch_embd.bias",
            "mm.2.bias",
            "v.blk.x.ln1.weight",
            "v.blk.0.attn_qkv.weight",
            "v.image_newline",
            "",
        ] {
            assert_eq!(mlx_name(stranger), None, "{stranger}");
        }
    }
}
