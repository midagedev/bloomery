//! The role of every tensor in a `muse-glimmer` file, by exact name. Every layer carries the same
//! 14 stems, all of them required (llama.cpp creates each with no `TENSOR_NOT_REQUIRED`): the
//! Muse attention block ([`muse::ATTENTION`]: the pre-norm, q, k, v, the q/k norms, the output
//! gate and the output projection), the attention's post-norm, the dense SwiGLU block with its
//! pre-norm, and the block's post-norm. The head is its own matrix (`output.weight`): the file
//! ties nothing. A name the table does not hold fails the file with every such name listed.

use gguf::Split;

use super::hparams::Hparams;
use super::names::{self, POST_ATTN_NORM, POST_FFW_NORM};
use crate::arch::classify::{Counts, classify_groups};
use crate::arch::muse;
use crate::arch::stems::{self, Stem, join, req};
use crate::placement::{ModelTensor, ModelTensors, PlacementError, Role};

/// The norm on the attention sublayer's output.
const POST_MIXER: &[Stem] = &[req(POST_ATTN_NORM, Role::Attention)];

/// The norm on the feed-forward block's output.
const POST_BLOCK: &[Stem] = &[req(POST_FFW_NORM, Role::FfnNorm)];

/// What every layer carries after its attention: the attention's post-norm, the dense block with
/// its pre-norm, and the block's post-norm.
const BLOCK: &[Stem] = &join::<6>(&[POST_MIXER, stems::DENSE, POST_BLOCK]);

/// Every tensor of `split` with its role and header facts.
pub fn classify(split: &Split, hp: &Hparams) -> Result<ModelTensors, PlacementError> {
    let mut model = classify_groups(
        split,
        &[muse::ATTENTION, BLOCK],
        Counts::new(hp.n_layer, 0, 0),
    )?;
    model.bf16_words = bf16_words;
    Ok(model)
}

/// Whether the body reads BF16 tensor `t` in its words ([`ModelTensors::bf16_words`]): the token
/// embedding, whose rows the card's lookup widens as it reads them
/// (`Q38Kernels::enqueue_embed_lookup`). A widened table has no lookup and holds twice the bytes.
fn bf16_words(t: &ModelTensor) -> bool {
    t.name == names::token_embd()
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, muse};
    use crate::arch::classify::assert_one_role_per_stem;
    use crate::placement::Role;

    /// The groups give every stem one role, no group lists a stem twice, and their sizes are the
    /// file's: the attention's eight and six more, 14 a layer. Mutant: a stem listed in two groups,
    /// or `join`'s count off.
    #[test]
    fn a_layer_holds_fourteen_stems_of_one_role_each() {
        assert_one_role_per_stem(&[muse::ATTENTION, BLOCK]);
        assert_eq!((muse::ATTENTION.len(), BLOCK.len()), (8, 6));
    }

    /// The sandwich norms sit with the layer: the attention's post-norm with the attention's
    /// tensors, the block's with the feed-forward norm. A role of `Head` or `Unread` on either
    /// leaves the layer's card without a tensor the layer's step reads.
    #[test]
    fn the_post_norms_are_the_layers() {
        let role = |name: &str| BLOCK.iter().find(|s| s.name == name).map(|s| s.role);
        assert_eq!(role("post_attention_norm.weight"), Some(Role::Attention));
        assert_eq!(role("post_ffw_norm.weight"), Some(Role::FfnNorm));
        assert_eq!(role("ffn_norm.weight"), Some(Role::FfnNorm));
        assert_eq!(role("ffn_down.weight"), Some(Role::DenseFfn));
    }
}
