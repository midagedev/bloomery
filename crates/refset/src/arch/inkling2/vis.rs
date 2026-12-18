//! The Inkling 2 Mini image-input families: llama.cpp mainline's mtmd `inkling2v` tower (the ViT with a class row, learned
//! positions, 2-D RoPE and LayerScale, and its 2x2 merging projector) on [`MMPROJ`], dumped by `tools/ref/clefvis/dump_mtmd.cpp`
//! (`just dump-ref-ivis`) in the node dumps' set format, at the mainline tree [`LCPP_BUILD`]. One family a kind of set, as the
//! other seats' are ([`crate::arch::nemotron_h_moe::vis`]; the kinds and what they hold are [`crate::clefvis::Kind`]'s): the
//! preprocess (set A), the tower's 27 nodes and final embeddings (set B, with the card run's CPU twin) and the ids llama-server's
//! chat path gives the request of `tools/ref/clefvis/requests-inkling2.jsonl` (set E). The tree's loader refuses the Mini's text
//! file in full (its tensor names are the PR tree's), so the text model is opened for its vocabulary and chat template only and the
//! prompt kinds that need a forward pass are the media round's; a text forward pass at the PR tree ([`super::LCPP`]) is where the
//! "first logits after an image" would be frozen, and its binary has no source tree to link a dumper against.
//! What this seat's sets state that another seat's do not is read from their own lines ([`crate::clefvis`]): the
//! `# projector inkling2v` layout (the file states no pixel bounds, so the line carries mtmd's `set_limit_image_tokens(1, 4096)`
//! in pixels), `# positions normal` and the `<|unused_200054|>` token; a node of set B holds the patches in the raster order of the
//! patch grid, the class row first in all but `patch_embd` and `projected` ([`crate::clefvis::inkling_block_row`] maps a raster
//! row to the merge-block order HF and the device chains run in).

use crate::RefError;
use crate::clefvis::{Kind, Profile, ProjectorKind, vis_families};
use crate::family::{Build, Family, Identity};

/// The projector every Inkling 2 Mini image-input set is dumped with: the Mini's bf16 mmproj beside its text file.
pub const MMPROJ: &str = "/data/models/Inkling-2-Mini-GGUF/mmproj-BF16.gguf";

/// The sha256 of [`MMPROJ`] (641,805,760 bytes).
// PIN(2026-12-04): `sha256sum` of the file on the box, equal to the bytes the Mac's MLX folder's tower tensors were compared
// against (422 of 422 tensors, `specs/visink/out/cmp_all.log`); `clefvis.sh` holds the file to it at every dump.
pub const MMPROJ_SHA256: &str = "2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7";

/// The mainline commit the sets name in their `# build` line: `git rev-parse --short=9` of the tree `just dump-ref-ivis` links
/// against (59b716523, "hexagon: move conv2d_dw kernels to a separate file (#32982)", a CUDA build). `clefvis.sh` writes the
/// tree's commit alone, not the libllama digest the node dumps' build line carries.
pub const LCPP_BUILD: &str = "59b716523";

/// The image token `<|unused_200054|>` in Inkling's vocabulary: the id the chat template's image block carries and mtmd repeats for
/// each of an image's tokens.
pub const IMAGE_PAD_ID: u32 = 200_054;

/// The text model of the chat-ids set: the Mini's file, opened for its vocabulary and chat template ([`super::MODEL`]).
fn text_model() -> Result<String, RefError> {
    Ok(super::MODEL.to_string())
}

/// The seat: the projector, the text width 2,304 and the id of `<|unused_200054|>`.
pub static PROFILE: Profile = Profile {
    mmproj: MMPROJ,
    mmproj_sha256: MMPROJ_SHA256,
    n_embd: 2304,
    image_pad_id: IMAGE_PAD_ID,
    projector: ProjectorKind::Inkling2v,
    respell: None,
};

/// [`MMPROJ`], as a tower family's `runs`.
fn mmproj() -> Result<String, RefError> {
    Ok(MMPROJ.to_string())
}

vis_families! {
    recipe: "just dump-ref-ivis",
    prefix: "ref_inkling2_vis",
    name: "inkling2-vis",
    profile: PROFILE,
    arch: super::ARCH,
    build: LCPP_BUILD,
    mmproj: mmproj,
    text: text_model,
    kinds: [preproc, taps],
}

/// Set E: the ids llama-server's chat path gives the one request of `tools/ref/clefvis/requests-inkling2.jsonl` (the picture of
/// `vis-640x400`, then a sentence asking for its description), with the rendered prompt. The macro's chat-ids family names the
/// Qwen seats' six sets; this seat dumps one.
pub static CHATIDS: Family = Family {
    name: "inkling2-vis-chatids",
    sets: &["ref_inkling2_vis_chatids_i1"],
    resolve: None,
    recipe: "just dump-ref-ivis --ids",
    identity: Identity::Clefvis(Kind::ChatIds, &PROFILE),
    arch: Some(super::ARCH),
    build: Some(Build::Is(LCPP_BUILD)),
    runs: Some(text_model),
    draft_runs: None,
    consumers: &[],
};
