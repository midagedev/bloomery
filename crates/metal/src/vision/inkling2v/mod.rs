//! The Inkling 2 Mini image tower on Metal (the `inkling2v` projector, llama.cpp's mtmd
//! `inkling2v` graph, HF's `Inkling2VisionTransformer`): the weights of one mmproj file on the
//! device once, the activations of the largest image its token limits allow beside them, and
//! [`Encoder::encode`], from an image's bf16 patches (merge order, one frame a patch,
//! `vision::arch::inkling2v::media`) to the f32 rows the text model reads in place of the
//! image's pad ids: one row a merged token, no separator rows.
//!
//! The chain is the CUDA tower's (`gpu-vision`'s `inkling2v`), op by op, with the graph node each
//! group of launches transcribes; `r = n + 1` rows, the class row first:
//!
//! | launches | graph node | tap ([`TapSink`]) |
//! |---|---|---|
//! | class row `cls + cls_pos` into row 0 (a host write before the first launch); position rows (the 32×32 table resampled bilinearly, half-pixel) into rows `1..r` | `resize_position_embeddings` | `pos` |
//! | GEMM `patches · patch_embdᵀ` (K = 3·20² = 1,200, zero-padded to 1,216), no bias, accumulating onto the position rows | `patch_embd`, `embeddings` | `patch_embd` (without the position rows), `embeddings` |
//! | LayerNorm `pre_ln`, f32 in and out, into the stream | `pre_ln` | `pre_ln` |
//! | per block `b` of 23: | | |
//! | LayerNorm `ln1` → f16 rows | `ln1` | `blk{b}.norm1` |
//! | GEMM `h · [q \| k \| v]ᵀ` (1,024 → 3,072) → f32; `+= b` | `Qcur`/`Kcur`/`Vcur` | `blk{b}.qkv` |
//! | 2D RoPE of q and k (heads of 64), the rows cast to f16 | `build_rope_2d` | |
//! | attention, 16 heads of 64, non-causal, the class row among the keys | `build_attn` | `blk{b}.sdpa` |
//! | GEMM `a · woᵀ` → f32; `stream += ls1 ⊙ (· + b)` | `attn_out_scaled`, `ffn_inp` | `blk{b}.resid1` |
//! | LayerNorm `ln2` → f16 | `ln2` | `blk{b}.norm2` |
//! | GEMM `h · upᵀ` (→ 4,096) → f32; `+= b`; exact GELU → f16 | `ffn_up`, `ffn_gelu` | `blk{b}.up`, `blk{b}.act` |
//! | GEMM `act · downᵀ` → f32; `stream += ls2 ⊙ (· + b)` | `ffn_out_scaled`, `layer_out` | `layer_out-{b}` |
//! | GEMM `[n/4, 4·1,024] · mm1ᵀ` on the stream's patch rows (the class row skipped, the merge a re-read of the f32 rows, cast to f16 as the GEMM stages them) → f32; exact GELU → f16 | `mm.1`, `gelu` | `mm1.pre`, `mm1` |
//! | GEMM `· mm2ᵀ` (→ 2,304) → f32 rows | `mm.2` | `projected` |
//!
//! Where the CUDA tower rounds every op's output to bf16, this one keeps the residual stream and
//! every GEMM output in f32 and narrows to f16 only where a GEMM or the attention reads (the
//! LayerNorm, RoPE and GELU passes of `kernels/vit.metal`, and the merger's GEMM, whose staging
//! casts its f32 rows with the same check). A residual branch closes with `vit_scaled_residual`
//! (`x += s ⊙ (t + b)`), the scale in f32, as the CUDA tower's scaled GEMM epilogue does. The
//! RoPE kernel turns `(j, j + 32)`; the query's and key's rows and biases are permuted at load
//! by `vision::arch::inkling2v::rope::adjacent_source`, and the table is
//! `vision::arch::inkling2v::rope::table` (the class row at `(0, 0)`, patch `(y, x)` at
//! `(x + 1, y + 1)`). The ViT runs in merge order, as the CUDA tower does: its blocks are per
//! row but for the attention, which the same order of queries, keys, values and positions leaves
//! as the reference's raster order computes it.
//!
//! Weights as the device holds them: every matrix binary16, narrowed from bf16 (the patch kernel
//! from f32) at load, the loss accounted and held to `vision::narrow`'s budget
//! ([`Encoder::loss`]); the patch kernel's 1,200 columns zero-padded to 1,216 (a whole count of
//! the GEMM's K step; the patches' padded columns are zero too); a block's query, key and value
//! as one `[3·dim, dim]` matrix with one bias; the position table, the class row (`cls +
//! cls_pos`, one f32 row), every norm gain and bias, every linear bias and both residual scales
//! f32. The load refuses a file whose uploads differ from [`weight_bytes_of`]'s figure.
//!
//! Scratch is allocated once from the token limit ([`scratch_bytes_of`]); an image allocates
//! nothing, and one past the limit is refused by name. An encode runs in one command buffer when
//! no tap is taken, waits for it, and returns the fault word's state with the rows: a kernel
//! that found a value past the half range raised it, and the encoder is poisoned until
//! [`Encoder::reset`].

mod chain;
mod load;
mod scratch;
pub mod seat;

use std::path::Path;

use gguf::Gguf;
use safetensors::{Dtype, Folder};
use vision::Patches;
use vision::arch::inkling2v::{FolderConfig, Hparams, TokenLimits, names, rope, tensors};
use vision::narrow::Loss;

use crate::device::MetalDevice;
use bloomery_device::{Device, FaultWord};

use super::{Encoded, TapSink, TowerError};
use chain::Chain;
use load::{Source, Weights};
use scratch::{Lens, Scratch};

/// What the tower was doing when it refused.
const WHAT: &str = "Inkling 2 tower";

/// The merge this tower runs: four patches a token.
const MERGE: usize = 2;

/// The token limits a Metal seat opens the tower with when it is given none: 1,024 merged tokens
/// (a 1,280×1,280 image), a quarter of mtmd's 4,096 (`Hparams::default_limits`) — the activations
/// at 4,096 are ~0.9 GB.
pub fn default_limits() -> TokenLimits {
    TokenLimits::new(1, 1024).expect("1 to 1,024 tokens is a valid range")
}

/// The loaded tower: the chain of one file, the activations of the largest image its limits
/// allow, and the fault layers its kernels raise in. A call takes `&mut self`: one image at a
/// time owns the activations, and the rows it returns borrow them until the next call.
pub struct Encoder {
    hp: Hparams,
    chain: Chain,
    s: Scratch,
    limits: TokenLimits,
    weight_bytes: u64,
    loss: Loss,
}

impl Encoder {
    /// Read the file's hyperparameters and tensor table (both refused by name when they are not
    /// an `inkling2v` encoder's), narrow and upload every weight — refused by name when a
    /// matrix's loss is past the budget or the uploads are not [`weight_bytes_of`]'s figure — and
    /// allocate the activations for images of at most `limits`' token count. Load-time only.
    pub fn open(
        device: &MetalDevice,
        file: &Gguf,
        limits: TokenLimits,
    ) -> Result<Encoder, TowerError> {
        let hp = Hparams::read(file).map_err(TowerError::Refused)?;
        tensors::check(
            &hp,
            file.iter_tensors()
                .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ty)),
        )
        .map_err(TowerError::Refused)?;
        Encoder::open_source(device, Source::File(file), hp, limits)
    }

    /// [`Encoder::open`] on the vision tower of an Inkling 2 MLX folder: the hyperparameters of
    /// its `config.json` ([`folder_hparams`]), its `model.vision_tower.*` tensors checked against
    /// the file's table (`tensors::check_folder`, the folder's names), and the same load, whose
    /// uploads are the file's bits. Every refusal names the folder.
    pub fn open_folder(
        device: &MetalDevice,
        dir: &Path,
        limits: TokenLimits,
    ) -> Result<Encoder, TowerError> {
        let hp = folder_hparams(dir)?;
        let folder = Folder::open(dir)
            .map_err(|e| TowerError::shape(WHAT, format!("{}: {e}", dir.display())))?;
        check_folder(&folder, &hp)?;
        Encoder::open_source(device, Source::Folder(&folder), hp, limits)
    }

    /// The load both opens share: the shape the chain runs, the weights (held to
    /// [`weight_bytes_of`]), the activations at `limits`.
    fn open_source(
        device: &MetalDevice,
        src: Source<'_>,
        hp: Hparams,
        limits: TokenLimits,
    ) -> Result<Encoder, TowerError> {
        if hp.head_dim() != rope::HEAD_DIM
            || hp.merge != MERGE
            || !hp.dim.is_multiple_of(32)
            || !hp.ff.is_multiple_of(32)
            || !hp.out_dim.is_multiple_of(4)
        {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "heads of {} values, merge {}, width {}, ff {}, out {}; the tower runs heads of {}, merge {MERGE}, widths that are multiples of 32 and an output width that is a multiple of 4",
                    hp.head_dim(),
                    hp.merge,
                    hp.dim,
                    hp.ff,
                    hp.out_dim,
                    rope::HEAD_DIM
                ),
            ));
        }
        let (w, loss) = Weights::load(device, src, &hp)?;
        let uploaded = w.bytes();
        let figure = load::weight_bytes_of(&hp);
        if uploaded != figure {
            return Err(TowerError::shape(
                WHAT,
                format!(
                    "uploaded {uploaded} B of weights; the figure of the file's hyperparameters (weight_bytes_of) is {figure} B"
                ),
            ));
        }
        let lens = Lens::of(&hp, limits.max())?;
        let s = Scratch::new(device, lens)?;
        let chain = Chain::new(device, hp.clone(), w)?;
        Ok(Encoder {
            hp,
            chain,
            s,
            limits,
            weight_bytes: uploaded,
            loss,
        })
    }

    /// The file's hyperparameters.
    #[must_use]
    pub fn hparams(&self) -> &Hparams {
        &self.hp
    }

    /// The token limits the activations are sized for.
    #[must_use]
    pub fn limits(&self) -> TokenLimits {
        self.limits
    }

    /// The width of a row the encode returns: the text model's embedding width.
    #[must_use]
    pub fn out_dim(&self) -> usize {
        self.hp.out_dim
    }

    /// Bytes of weights on the device: what the load uploaded, held to [`weight_bytes_of`].
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    /// Bytes of activations on the device: the buffers of the largest image the limits allow
    /// ([`scratch_bytes_of`]).
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        scratch_bytes_of(&self.hp, self.limits.max())
    }

    /// The narrowing loss of the load: every matrix's counts added.
    #[must_use]
    pub fn loss(&self) -> Loss {
        self.loss
    }

    /// Chain launches of one encode at `n_layer` blocks: the position rows, the patch GEMM and
    /// the front norm, thirteen per block, and the merger's three.
    #[must_use]
    pub const fn launches(n_layer: usize) -> usize {
        chain::LAUNCHES_HEAD + chain::LAUNCHES_BLOCK * n_layer + chain::LAUNCHES_TAIL
    }

    /// Encode one image's patches on `device`: the whole chain, then the rows. The patches are
    /// copied into the tower's buffers, the chain is submitted and waited for, and the fault
    /// word is read: a kernel that raised it fails the encode by name and the tower stays
    /// poisoned until [`Encoder::reset`]. The rows are `n_tokens` f32 rows of the file's
    /// `out_dim` values, the text model's input rows in reading order.
    pub fn encode(
        &mut self,
        device: &MetalDevice,
        patches: &Patches,
    ) -> Result<Encoded<'_>, TowerError> {
        self.encode_tapped(device, patches, &mut super::NoTaps)
    }

    /// [`Encoder::encode`], handing the named intermediate tensors ([`TapSink`], the module's
    /// table) to `taps`. A tap ends the command buffer open at that point and waits for it, so a
    /// tapped encode runs in as many buffers as it has taps; an untapped one runs in one.
    pub fn encode_tapped<'a>(
        &'a mut self,
        device: &MetalDevice,
        patches: &Patches,
        taps: &mut dyn TapSink,
    ) -> Result<Encoded<'a>, TowerError> {
        self.chain.encode(device, &mut self.s, patches, taps)
    }

    /// Clear a raised fault word on `device`: the next encode rewrites every value it reads, so
    /// the tower is whole again once the word is.
    pub fn reset(&mut self, device: &MetalDevice) -> Result<(), TowerError> {
        device.fault_word().clear(device.stream())?;
        Ok(())
    }
}

/// The `config.json` of an Inkling 2 MLX folder read into [`FolderConfig`]: its `vision_config`
/// entries and `text_config.hidden_size`, each refused by its path in the file when absent or not
/// a number; then [`Hparams::from_folder`]'s checks.
pub fn folder_hparams(dir: &Path) -> Result<Hparams, TowerError> {
    let path = dir.join("config.json");
    let at = |detail: String| TowerError::shape(WHAT, format!("{}: {detail}", path.display()));
    let text = std::fs::read_to_string(&path).map_err(|e| at(e.to_string()))?;
    let config = safetensors::parse_unique("config.json", &text).map_err(|e| at(e.to_string()))?;
    let vision = config
        .get("vision_config")
        .ok_or_else(|| at("has no vision_config: the folder holds no image tower".into()))?;
    let count = |section: &serde_json::Value, prefix: &str, key: &str| {
        section
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| at(format!("{prefix}.{key} is absent or not a count")))
    };
    let real = |key: &str| {
        vision
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .ok_or_else(|| at(format!("vision_config.{key} is absent or not a number")))
    };
    let text_config = config.get("text_config").ok_or_else(|| {
        at("has no text_config: the tower's output width is the text model's".into())
    })?;
    let c = FolderConfig {
        num_hidden_layers: count(vision, "vision_config", "num_hidden_layers")?,
        hidden_size: count(vision, "vision_config", "hidden_size")?,
        num_attention_heads: count(vision, "vision_config", "num_attention_heads")?,
        mlp_ratio: real("mlp_ratio")?,
        native_patch_size: count(vision, "vision_config", "native_patch_size")?,
        adapter_merge_size: count(vision, "vision_config", "adapter_merge_size")?,
        posemb_grid_size: count(vision, "vision_config", "posemb_grid_size")?,
        layer_norm_eps: real("layer_norm_eps")?,
        text_hidden_size: count(text_config, "text_config", "hidden_size")?,
    };
    Hparams::from_folder(&c).map_err(TowerError::Refused)
}

/// The weights of the encoder file and of the folder `dir`'s tower, read on the host as the load
/// reads them (no device), compared bit for bit: the tensors and values compared, or the first
/// value that differs, named. The two hyperparameters must be equal first.
pub fn same_weights(file: &Gguf, dir: &Path) -> Result<(usize, u64), TowerError> {
    let hp = Hparams::read(file).map_err(TowerError::Refused)?;
    let folder_hp = folder_hparams(dir)?;
    if folder_hp != hp {
        return Err(TowerError::shape(
            WHAT,
            format!("the folder's hyperparameters {folder_hp:?} are not the file's {hp:?}"),
        ));
    }
    let folder = Folder::open(dir)
        .map_err(|e| TowerError::shape(WHAT, format!("{}: {e}", dir.display())))?;
    check_folder(&folder, &hp)?;
    load::same_weights(Source::File(file), Source::Folder(&folder), &hp)
}

/// Whether `dir` is a model folder holding an Inkling 2 image tower: a `config.json` with a
/// `vision_config` and a weight index naming `model.vision_tower.*` tensors. Reads the two JSON
/// files alone; [`Encoder::open_folder`] checks the rest.
#[must_use]
pub fn folder_has_tower(dir: &Path) -> bool {
    let config = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| safetensors::parse_unique("config.json", &t).ok());
    if config.is_none_or(|c| c.get("vision_config").is_none()) {
        return false;
    }
    let prefix = format!("{}.", names::MLX);
    Folder::weight_map(&dir.join(Folder::INDEX))
        .is_ok_and(|map| map.keys().any(|k| k.starts_with(&prefix)))
}

/// The folder's tensors against the file's table, under the folder's names.
fn check_folder(folder: &Folder, hp: &Hparams) -> Result<(), TowerError> {
    let mut entries = Vec::new();
    for name in folder.names() {
        let raw = folder
            .raw(name)
            .map_err(|e| TowerError::shape(WHAT, format!("tensor {name}: {e}")))?;
        entries.push((name, raw.shape, raw.dtype == Dtype::Bf16));
    }
    tensors::check_folder(hp, entries).map_err(TowerError::Refused)?;
    Ok(())
}

/// Bytes of activations the device holds for a file with these hyperparameters at `max_tokens`
/// merged tokens, zero when a count does not fit.
#[must_use]
pub fn scratch_bytes_of(hp: &Hparams, max_tokens: usize) -> u64 {
    Lens::of(hp, max_tokens).map_or(0, Lens::bytes)
}

/// Bytes of weights the device holds for a file with these hyperparameters: binary16 matrices
/// (the patch kernel padded), the f32 position table, class row and vectors.
#[must_use]
pub fn weight_bytes_of(hp: &Hparams) -> u64 {
    load::weight_bytes_of(hp)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use vision::arch::inkling2v::Hparams;
    use vision::preprocess::ChannelStats;

    use super::{folder_has_tower, folder_hparams};

    /// A folder under the temporary directory, removed when dropped.
    struct Dir(PathBuf);

    impl Dir {
        fn new(tag: &str) -> Dir {
            let d = std::env::temp_dir().join(format!(
                "bloomery-ink2v-folder-{tag}-{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).expect("temp dir");
            Dir(d)
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The Mini's `config.json` (its `vision_config` and `text_config.hidden_size`, as
    /// `mlx-community/Inkling-2-Mini-4bit` writes them), with `vision` spliced into the vision
    /// section.
    fn config(vision: &str) -> String {
        format!(
            r#"{{"model_type": "inkling2_loop", "text_config": {{"hidden_size": 2304}}, "vision_config": {{"temporal_patch_size": 2, "native_patch_size": 20, "adapter_merge_size": 2, "projection_hidden_dim": 4096, "projector_bias": false, "hidden_size": 1024, "num_hidden_layers": 23, {vision} "mlp_ratio": 4.0, "posemb_grid_size": 32, "layer_norm_eps": 1e-05}}}}"#
        )
    }

    /// The Mini's folder config reads to the Mini's file's hyperparameters; a missing entry, a
    /// repeated key and a folder with no vision section are each refused by name. A folder holds
    /// a tower when its config has a vision section and its weight index names
    /// `model.vision_tower.*` tensors; no index, an index of text tensors alone or no vision
    /// section is none.
    #[test]
    fn a_folder_config_reads_as_the_file() {
        let d = Dir::new("cfg");
        let write = |text: &str| std::fs::write(d.0.join("config.json"), text).expect("write");
        write(&config(r#""num_attention_heads": 16,"#));
        let hp = folder_hparams(&d.0).expect("the Mini's folder reads");
        assert_eq!(
            hp,
            Hparams {
                n_layer: 23,
                dim: 1024,
                n_head: 16,
                ff: 4096,
                patch: 20,
                merge: 2,
                out_dim: 2304,
                eps: 1e-5,
                stats: ChannelStats::HALF,
            }
        );
        assert!(!folder_has_tower(&d.0), "no weight index: no tower");
        let index = |keys: &[&str]| {
            let map: Vec<String> = keys
                .iter()
                .map(|k| format!(r#""{k}": "model-00001-of-00001.safetensors""#))
                .collect();
            let text = format!(
                r#"{{"metadata": {{}}, "weight_map": {{{}}}}}"#,
                map.join(", ")
            );
            std::fs::write(d.0.join("model.safetensors.index.json"), text).expect("write index");
        };
        index(&["language_model.model.embed_tokens.weight"]);
        assert!(
            !folder_has_tower(&d.0),
            "an index of text tensors alone: no tower"
        );
        index(&[
            "language_model.model.embed_tokens.weight",
            "model.vision_tower.patch_embed.proj.weight",
        ]);
        assert!(
            folder_has_tower(&d.0),
            "an index naming model.vision_tower.*: a tower"
        );
        write(&config(""));
        let e = folder_hparams(&d.0).unwrap_err().to_string();
        assert!(
            e.contains("vision_config.num_attention_heads is absent or not a count"),
            "{e}"
        );
        write(&config(
            r#""num_attention_heads": 16, "num_attention_heads": 16,"#,
        ));
        let e = folder_hparams(&d.0).unwrap_err().to_string();
        assert!(e.contains("config.json"), "{e}");
        write(r#"{"text_config": {"hidden_size": 2304}}"#);
        let e = folder_hparams(&d.0).unwrap_err().to_string();
        assert!(e.contains("has no vision_config"), "{e}");
        assert!(!folder_has_tower(&d.0));
    }
}
