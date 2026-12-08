//! The Metal side of an Inkling 2 image seat: an `inkling2v` encoder file opened for an Inkling 2
//! text model on this device, held against that model, and its tower loaded. The checks are the
//! CUDA seat's `inkling2v` row (`gpu-gates`' `vision_seat`), kept here as a copy of that one row
//! (that module links the CUDA crates): the projector type, rows as wide as the text model's
//! embedding, and the two ids of an image's block spelled by the text vocabulary as the projector
//! writes them. Every mismatch is refused by name.
//!
//! The tower comes from an encoder file (`--mmproj`) or from the Inkling 2 MLX folder the text
//! model is read from, whose `model.vision_tower.*` tensors are the same weights
//! ([`Encoder::open_folder`]): a directory path is the folder.

use std::path::Path;
use std::sync::Arc;

use gguf::Gguf;
use vision::arch::inkling2v::media::{CONTENT_IMAGE, CONTENT_IMAGE_ID, IMAGE_PAD, IMAGE_PAD_ID};
use vision::arch::inkling2v::{self, FolderConfig, Hparams, Media, TokenLimits};

use crate::device::MetalDevice;
use crate::inkling2_geom::HIDDEN;
use crate::session::media::KEPT_IMAGES;

use super::{Encoder, folder_hparams, scratch_bytes_of, weight_bytes_of};

/// The ids of an image's block in the prompt, each with the string the text vocabulary holds it
/// as: the `inkling2v` row of the CUDA seat's table.
pub const IDS: [(u32, &str); 2] = [(CONTENT_IMAGE_ID, CONTENT_IMAGE), (IMAGE_PAD_ID, IMAGE_PAD)];

/// An encoder file opened for a text model: its tower on the device and the model's image input.
pub struct Seat {
    pub encoder: Encoder,
    pub media: Arc<Media>,
    pub limits: TokenLimits,
}

/// The encoder file at `path` opened at `limits` — or, when `path` is a directory, the vision
/// tower of that Inkling 2 MLX folder — held against a text model of embedding width `n_embd`
/// (`token` spells an id of its vocabulary), and its tower loaded on `device`. Every refusal
/// names the path.
pub fn open(
    device: &MetalDevice,
    path: &Path,
    limits: TokenLimits,
    n_embd: usize,
    token: &dyn Fn(u32) -> Option<String>,
) -> Result<Seat, String> {
    let at = |e: &dyn std::fmt::Display| named(path, e);
    let hp = hparams(path)?;
    check_text(&hp, n_embd, token).map_err(|e| at(&e))?;
    let rule = hp.size_rule(limits).map_err(|e| at(&e))?;
    let media = Arc::new(Media::new(rule, hp.stats));
    let encoder = if path.is_dir() {
        Encoder::open_folder(device, path, limits)
    } else {
        let file = Gguf::open(path).map_err(|e| at(&e))?;
        Encoder::open(device, &file, limits)
    }
    .map_err(|e| at(&e))?;
    Ok(Seat {
        encoder,
        media,
        limits,
    })
}

/// Bytes the seat holds on the device at `limits`: the tower's weights and activations, and the
/// rows of the images it keeps encoded. From the file's header or the folder's `config.json`
/// alone.
pub fn device_bytes(path: &Path, limits: TokenLimits) -> Result<u64, String> {
    Ok(bytes_of(&hparams(path)?, limits))
}

/// [`device_bytes`] of the Inkling 2 Mini's folder tower at `limits`, with the folder not on disk:
/// a pick by catalog name asks the room for the tower before it fetches the folder. The tower is
/// one fixed network ([`Hparams::from_folder`] holds a `config.json` to its values), and the
/// Mini's embedding width is [`HIDDEN`], so the figure is the one [`device_bytes`] reads off the
/// folder once it is there (a test holds the two together).
pub fn mini_device_bytes(limits: TokenLimits) -> Result<u64, String> {
    let hp = Hparams::from_folder(&mini_config())
        .map_err(|e| format!("the Inkling 2 Mini's image tower: {e}"))?;
    Ok(bytes_of(&hp, limits))
}

/// The `vision_config` and `text_config.hidden_size` of `mlx-community/Inkling-2-Mini-4bit`'s
/// `config.json`.
fn mini_config() -> FolderConfig {
    FolderConfig {
        num_hidden_layers: 23,
        hidden_size: 1024,
        num_attention_heads: 16,
        mlp_ratio: 4.0,
        native_patch_size: 20,
        adapter_merge_size: 2,
        posemb_grid_size: 32,
        layer_norm_eps: 1e-5,
        text_hidden_size: HIDDEN as u64,
    }
}

/// The weights, the activations of the largest image `limits` allow and the rows of the images
/// the session keeps encoded.
fn bytes_of(hp: &Hparams, limits: TokenLimits) -> u64 {
    let rows = (KEPT_IMAGES * limits.max() * hp.out_dim * 4) as u64;
    weight_bytes_of(hp) + scratch_bytes_of(hp, limits.max()) + rows
}

/// A refusal of the tower at `path`, named as the user gave it: `--mmproj FILE`, or the folder.
fn named(path: &Path, e: &dyn std::fmt::Display) -> String {
    if path.is_dir() {
        format!("the image tower of {}: {e}", path.display())
    } else {
        format!("--mmproj {}: {e}", path.display())
    }
}

/// The hyperparameters at `path`: an encoder file's header (its projector type `inkling2v`), or
/// a folder's `config.json`.
fn hparams(path: &Path) -> Result<Hparams, String> {
    let at = |e: &dyn std::fmt::Display| named(path, e);
    if path.is_dir() {
        return folder_hparams(path).map_err(|e| at(&e));
    }
    let file = Gguf::open(path).map_err(|e| at(&e))?;
    let kind = vision::arch::projector_type(&file).map_err(|e| at(&e))?;
    if kind != inkling2v::PROJECTOR_TYPE {
        return Err(at(&format!(
            "projector type {kind:?}; an Inkling 2 model takes {:?}",
            inkling2v::PROJECTOR_TYPE
        )));
    }
    Hparams::read(&file).map_err(|e| at(&e))
}

/// The projector against the text model: every mismatch refused by name.
pub fn check_text(
    hp: &Hparams,
    n_embd: usize,
    token: &dyn Fn(u32) -> Option<String>,
) -> Result<(), String> {
    if hp.out_dim != n_embd {
        return Err(format!(
            "the encoder's rows are {} wide, the model's embedding is {n_embd}",
            hp.out_dim
        ));
    }
    for (id, want) in IDS {
        match token(id) {
            Some(t) if t == want => {}
            Some(t) => {
                return Err(format!(
                    "the inkling2v projector's id {id} is {want:?}; the model's vocabulary spells it {t:?}"
                ));
            }
            None => {
                return Err(format!(
                    "the inkling2v projector's id {id} ({want:?}) is past the model's vocabulary"
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use vision::arch::inkling2v::Hparams;
    use vision::preprocess::ChannelStats;

    use super::{IDS, check_text, device_bytes, mini_device_bytes};
    use crate::vision::inkling2v::default_limits;

    fn hp() -> Hparams {
        Hparams {
            n_layer: 23,
            dim: 1024,
            n_head: 16,
            ff: 4096,
            patch: 20,
            merge: 2,
            out_dim: 2304,
            eps: 1e-5,
            stats: ChannelStats {
                mean: [0.5; 3],
                std: [0.5; 3],
            },
        }
    }

    fn vocab(id: u32) -> Option<String> {
        IDS.iter()
            .find(|(i, _)| *i == id)
            .map(|(_, s)| (*s).to_string())
    }

    /// The bytes a pick asks for the Mini's folder tower before the folder is on disk are the
    /// bytes the folder's own `config.json` gives [`device_bytes`], at the default limits and at
    /// smaller ones: 929,847,552 at 1 to 1,024 tokens [derived: the weights' 639,352,832 B (the
    /// tower gate's folder clause, 2026-12-08), 214,997,248 B of activations
    /// (`scratch_bytes_of`) and 8 x 1,024 x 2,304 x 4 B of kept rows]. Mutants: a width other than
    /// the Mini's, a tower of other counts, the kept rows left out.
    #[test]
    fn the_catalogs_tower_bytes_are_the_folders() {
        let dir = std::env::temp_dir().join(format!("bloomery-ink2v-seat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a temp dir");
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config": {"hidden_size": 2304}, "vision_config": {"native_patch_size": 20, "adapter_merge_size": 2, "hidden_size": 1024, "num_hidden_layers": 23, "num_attention_heads": 16, "mlp_ratio": 4.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-05}}"#,
        )
        .expect("a config");
        for max in [1024, 256] {
            let limits = vision::arch::inkling2v::TokenLimits::new(1, max).expect("limits");
            assert_eq!(
                mini_device_bytes(limits),
                device_bytes(&dir, limits),
                "at {max} tokens"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(mini_device_bytes(default_limits()), Ok(929_847_552));
    }

    /// The Mini's text model takes the Mini's projector; another width, an id spelled otherwise
    /// and an id past the vocabulary are each refused by name.
    #[test]
    fn the_projector_is_held_against_the_text_model() {
        check_text(&hp(), 2304, &vocab).unwrap();
        let wide = check_text(&hp(), 4096, &vocab).unwrap_err();
        assert!(
            wide.contains("2304 wide") && wide.contains("4096"),
            "{wide}"
        );
        let other = |id: u32| {
            (id == 200_054)
                .then(|| "<|image_pad|>".to_string())
                .or(vocab(id))
        };
        let spelled = check_text(&hp(), 2304, &other).unwrap_err();
        assert!(
            spelled.contains("200054") && spelled.contains("<|image_pad|>"),
            "{spelled}"
        );
        let past = check_text(&hp(), 2304, &|_| None).unwrap_err();
        assert!(past.contains("past the model's vocabulary"), "{past}");
    }
}
