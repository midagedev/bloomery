//! The Metal side of an image seat: a `qwen3vl_merger` encoder file opened for a text model on
//! this device, held against that model, and its tower made ready for the session's image calls.
//!
//! The checks are the CUDA seat's (`gpu-gates`' `vision_seat::Projector::check_text`, its
//! `qwen3vl_merger` row), kept here as a copy of that one row: that module links the CUDA
//! crates, and the Metal backend runs only this projector type. Every mismatch is refused by
//! name: another projector type, rows of another width than the text model's embedding, an
//! image id the text vocabulary spells otherwise, a text rope that is not IMROPE over the
//! sections the projector places rows by, and a per-layer embedding whose `ple.image_token_id`
//! is not the projector's image token.
//!
//! The token limits are the flags' over [`DEFAULT_LIMITS`]: 8 to 1,024 merged tokens an image
//! (mtmd's own maximum is 4,096; a Mac seat starts at a quarter of it, and the tower's
//! activations are sized for the maximum).

use std::path::Path;
use std::sync::Arc;

use gguf::Gguf;
use serde_json::{Value, json};
use vision::arch::qwen3vl::{self, Hparams, TokenLimits};
use vision::media::{MediaModel, expand_spans};

use crate::device::MetalDevice;
use crate::session::media::{KEPT_IMAGES, Tower};

use super::{Encoder, scratch_bytes_of, weight_bytes_of};

/// The image-token limits a Metal seat starts from when no flag gives one.
pub const DEFAULT_LIMITS: (usize, usize) = (8, 1024);

/// The ids of an image's block in the prompt, each with the string the text vocabulary holds
/// it as: the `qwen3vl_merger` row of the CUDA seat's table.
pub const IDS: [(u32, &str); 3] = [
    (qwen3vl::media::VISION_START_ID, "<|vision_start|>"),
    (qwen3vl::media::VISION_END_ID, "<|vision_end|>"),
    (qwen3vl::media::IMAGE_TOKEN_ID, "<|image_pad|>"),
];

/// The IMROPE sections the projector places image rows by.
pub const TEXT_ROPE: [u32; 4] = [11, 11, 10, 0];

/// What the text model's file says that its projector must agree with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextSide {
    /// `embedding_length`.
    pub n_embd: usize,
    /// `rope.dimension_sections`.
    pub sections: [u32; 4],
    /// `ple.image_token_id`, when the file carries a per-layer embedding.
    pub ple_image: Option<Option<u32>>,
}

/// An encoder file opened for a text model: its tower on the device and the model's image input.
pub struct Seat {
    pub tower: Tower,
    pub media: Arc<qwen3vl::Media>,
    pub limits: TokenLimits,
}

/// The default limits, as [`TokenLimits`].
pub fn default_limits() -> TokenLimits {
    TokenLimits::new(DEFAULT_LIMITS.0, DEFAULT_LIMITS.1).expect("the default limits are ordered")
}

/// The encoder file at `path` opened at `limits`, held against `text` (`token` spells an id of
/// the text vocabulary), and its tower loaded on `device`. Every refusal names the file.
pub fn open(
    device: MetalDevice,
    path: &Path,
    limits: TokenLimits,
    text: &TextSide,
    token: &dyn Fn(u32) -> Option<String>,
) -> Result<Seat, String> {
    let at = |e: &dyn std::fmt::Display| format!("--mmproj {}: {e}", path.display());
    let file = Gguf::open(path).map_err(|e| at(&e))?;
    let kind = vision::arch::projector_type(&file).map_err(|e| at(&e))?;
    if kind != qwen3vl::PROJECTOR_TYPE {
        return Err(at(&format!(
            "projector type {kind:?}; a Metal seat takes {:?}",
            qwen3vl::PROJECTOR_TYPE
        )));
    }
    let hp = Hparams::read(&file).map_err(|e| at(&e))?;
    let media = Arc::new(qwen3vl::Media::new(
        hp.size_rule(limits).map_err(|e| at(&e))?,
    ));
    check_text(&hp, media.as_ref(), text, token).map_err(|e| at(&e))?;
    let encoder = Encoder::open(&device, &file, limits).map_err(|e| at(&e))?;
    Ok(Seat {
        tower: Tower::new(device, encoder),
        media,
        limits,
    })
}

/// The bytes a seat of the encoder file at `path` takes on the device at `limits`, read from the
/// file's header alone: the tower's weights (binary16), its activations sized for the maximum,
/// and the rows of the [`KEPT_IMAGES`] images it keeps at the maximum. Refused by name: a file
/// the reader or the hyperparameters refuse.
pub fn device_bytes(path: &Path, limits: TokenLimits) -> Result<u64, String> {
    let at = |e: &dyn std::fmt::Display| format!("--mmproj {}: {e}", path.display());
    let file = Gguf::open(path).map_err(|e| at(&e))?;
    let hp = Hparams::read(&file).map_err(|e| at(&e))?;
    let rows = (KEPT_IMAGES * limits.max() * hp.out_dim * 4) as u64;
    Ok(weight_bytes_of(&hp) + scratch_bytes_of(&hp, limits.max()) + rows)
}

/// The projector against the text model: every mismatch refused by name.
pub fn check_text(
    hp: &Hparams,
    media: &dyn MediaModel,
    text: &TextSide,
    token: &dyn Fn(u32) -> Option<String>,
) -> Result<(), String> {
    if hp.out_dim != text.n_embd {
        return Err(format!(
            "the encoder's rows are {} wide, the model's embedding is {}",
            hp.out_dim, text.n_embd
        ));
    }
    for (id, want) in IDS {
        match token(id) {
            Some(got) if got == want => {}
            got => {
                return Err(format!(
                    "the projector's image id {id} is {want:?}, and the model's vocabulary holds {}",
                    got.map_or("no such token".to_owned(), |g| format!("{g:?}"))
                ));
            }
        }
    }
    if text.sections != TEXT_ROPE {
        return Err(format!(
            "the projector places image rows by IMROPE sections {TEXT_ROPE:?}, and the text \
             model rotates over sections {:?}",
            text.sections
        ));
    }
    match text.ple_image {
        None => {}
        Some(None) => {
            return Err("the text model carries per-layer embeddings and no \
                        ple.image_token_id, which must be the projector's image token"
                .to_owned());
        }
        Some(Some(id)) => {
            let image = media
                .image_token()
                .ok_or("the projector has no chat image token for ple.image_token_id")?;
            if id != image {
                return Err(format!(
                    "the text model's ple.image_token_id is {id}, the projector's image token is \
                     {image}"
                ));
            }
        }
    }
    Ok(())
}

/// One user turn of `images` images then `text`, rendered by the chat template `template` with
/// the generation prompt and thinking off: what a client's chat request of that turn becomes.
pub fn one_turn(template: &str, text: &str, images: usize) -> Result<String, String> {
    let t = serve::ChatTemplate::parse(template).map_err(|e| format!("chat template: {e}"))?;
    let mut content: Vec<Value> = (0..images).map(|_| json!({"type": "image"})).collect();
    content.push(json!({"type": "text", "text": text}));
    let vars = json!({
        "messages": [{"role": "user", "content": content}],
        "add_generation_prompt": true,
        "enable_thinking": false,
    });
    let Value::Object(vars) = vars else {
        unreachable!("a json object literal")
    };
    t.render(&vars).map_err(|e| format!("chat template: {e}"))
}

/// The ids of a rendered prompt with each image token expanded to its image's span
/// ([`expand_spans`]): the ids and each span's first index.
pub fn expand(ids: &[u32], span_lens: &[usize]) -> Result<(Vec<u32>, Vec<usize>), String> {
    let e =
        expand_spans(ids, qwen3vl::media::IMAGE_TOKEN_ID, span_lens).map_err(|e| e.to_string())?;
    Ok((e.ids, e.spans.iter().map(|s| s.start).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text() -> TextSide {
        TextSide {
            n_embd: 2048,
            sections: TEXT_ROPE,
            ple_image: Some(Some(qwen3vl::media::IMAGE_TOKEN_ID)),
        }
    }

    fn vocab(id: u32) -> Option<String> {
        IDS.iter()
            .find(|(i, _)| *i == id)
            .map(|(_, s)| (*s).to_owned())
    }

    /// Qwen4's projector's figures, at `out_dim`.
    fn hp(out_dim: usize) -> Hparams {
        Hparams {
            n_layer: 27,
            dim: 1152,
            n_head: 16,
            ff: 4304,
            patch: 16,
            merge: 2,
            out_dim,
            eps: 1e-6,
        }
    }

    /// Each mismatch is refused by what it is; the matching model passes.
    #[test]
    fn check_text_refuses_each_mismatch_by_name() {
        let media = qwen3vl::Media::new(hp(2048).size_rule(default_limits()).expect("rule"));
        assert_eq!(check_text(&hp(2048), &media, &text(), &vocab), Ok(()));
        let e = check_text(&hp(2560), &media, &text(), &vocab).expect_err("width");
        assert!(e.contains("2560 wide"), "{e}");
        let other = |id: u32| (id != 248_054).then(|| vocab(id)).flatten();
        let e = check_text(&hp(2048), &media, &text(), &other).expect_err("vocab");
        assert!(e.contains("248054") && e.contains("no such token"), "{e}");
        let mut t = text();
        t.sections = [24, 20, 20, 0];
        let e = check_text(&hp(2048), &media, &t, &vocab).expect_err("rope");
        assert!(e.contains("[24, 20, 20, 0]"), "{e}");
        t = text();
        t.ple_image = Some(None);
        let e = check_text(&hp(2048), &media, &t, &vocab).expect_err("no key");
        assert!(e.contains("no ple.image_token_id"), "{e}");
        t.ple_image = Some(Some(7));
        let e = check_text(&hp(2048), &media, &t, &vocab).expect_err("other id");
        assert!(e.contains("is 7"), "{e}");
    }

    /// The default limits are a quarter of mtmd's maximum, ordered.
    #[test]
    fn default_limits_are_eight_to_1024() {
        let l = default_limits();
        assert_eq!((l.min(), l.max()), (8, 1024));
    }
}
