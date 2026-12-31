//! Common DFlash2 draft opener for any `ChainBody` target (`GpuModel<B>`).
//!
//! Reads a DFlash2 GGUF file (`model::arch::dflash2`) or an NVFP4 assistant folder (ModelOpt's
//! W4A16_NVFP4: `config.json` and `model.safetensors`, [`FolderDraft`]), borrows the target
//! model's resident output matrix in place (`Q6_K`, `Q8_0`, or `BF16`), and reads the target's
//! embedding rows either directly from a GGUF `Split` (`EmbedSource::Target`) or from the
//! target's resident BF16 `token_embd.weight` (`EmbedSource::OwnHost`, for checkpoint folders
//! like `Folder38`). A folder's projections and fc run as W4A16 products
//! (`bloomery_gpu::dspark::w4a16`); its selector tables are quantized to Q8_0 at load.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use app::dspark::CardDspark;
use bloomery_gpu::dspark::dense::{Bf16Source, DenseLayers, Nv4Source};
use bloomery_gpu::dspark::head::{Head, HeadTail, HeadWeights};
use bloomery_gpu::dspark::selector::SelectorTail;
use bloomery_gpu::dspark::w4a16::{self, Nv4Matrix, Nv4Rows};
use bloomery_gpu::dspark::{
    DsparkBody, EmbedSource, Fc4Weights, FcWeights, HeadSource, HostEmbed, InPlace, Q8Rows,
    TargetHead,
};
use bloomery_gpu::model::{ChainBody, Rollback, Rows};
use bloomery_gpu::mxfp4::{NV_BLOCK_VALUES, ue4m3_half};
use bloomery_gpu::to_host;
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_gates::GateError;
use gguf::quant::KVALUES_MXFP4;
use gguf::{GgmlType, Split};
use model::arch::dflash2::{self, Hparams, names};
use model::arch::models::headpick::HeadSet;
use model::arch::names as arch_names;
use model::embed::EmbedTable;
use safetensors::{Dtype, Folder, Safetensors};

pub type Layers = DenseLayers;
pub type Dflash2Draft = CardDspark<Layers>;

/// An NVFP4 assistant folder's tensors, read in place: `model.safetensors`, or the shards its
/// index names.
pub struct FolderDraft {
    shards: Vec<Safetensors>,
    by_name: BTreeMap<String, usize>,
}

impl FolderDraft {
    /// The folder at `dir`: its index's shards, or its one `model.safetensors`.
    pub fn open(dir: &Path) -> Result<FolderDraft, GateError> {
        let index = dir.join(Folder::INDEX);
        let map: BTreeMap<String, String> = if index.is_file() {
            Folder::weight_map(&index).map_err(|e| format!("{}: {e}", index.display()))?
        } else {
            BTreeMap::new()
        };
        let mut files: Vec<String> = map.values().cloned().collect();
        files.sort_unstable();
        files.dedup();
        if files.is_empty() {
            files.push("model.safetensors".to_string());
        }
        let mut shards = Vec::with_capacity(files.len());
        let mut by_name = BTreeMap::new();
        for (i, f) in files.iter().enumerate() {
            let path = dir.join(f);
            let st = Safetensors::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            for n in st.names() {
                by_name.insert(n.to_string(), i);
            }
            shards.push(st);
        }
        Ok(FolderDraft { shards, by_name })
    }

    /// The shard that holds `name`.
    fn file(&self, name: &str) -> Result<&Safetensors, GpuError> {
        self.by_name
            .get(name)
            .map(|&i| &self.shards[i])
            .ok_or_else(|| GpuError::shape(WHAT, format!("the folder holds no tensor {name}")))
    }

    /// Tensor `name` as stored, refused by name unless it is `dtype` of `shape`.
    fn bytes(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&[u8], GpuError> {
        let raw = self
            .file(name)?
            .raw(name)
            .map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        if raw.dtype != dtype || raw.shape != shape {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{name} is {} {:?}; the draft reads {} {shape:?}",
                    raw.dtype.name(),
                    raw.shape,
                    dtype.name()
                ),
            ));
        }
        Ok(raw.bytes)
    }
}

impl Bf16Source for FolderDraft {
    fn bf16(&self, name: &str) -> Result<(&[u16], &[usize]), GpuError> {
        self.file(name)?
            .bf16(name)
            .map_err(|e| GpuError::shape(WHAT, e.to_string()))
    }
}

impl Nv4Source for FolderDraft {
    fn nv4(&self, stem: &str, rows: usize, k: usize) -> Result<Nv4Matrix<'_>, GpuError> {
        let codes = self.bytes(&format!("{stem}.weight"), Dtype::U8, &[rows, k / 2])?;
        let scales = self.bytes(
            &format!("{stem}.weight_scale"),
            Dtype::F8E4M3,
            &[rows, k / w4a16::BLOCK],
        )?;
        let name = format!("{stem}.weight_scale_2");
        let raw = self
            .file(&name)?
            .raw(&name)
            .map_err(|e| GpuError::shape(WHAT, e.to_string()))?;
        let scale = match (raw.dtype, raw.bytes) {
            (Dtype::F32, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
            _ => {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{name} is {} {:?}; the draft reads one F32",
                        raw.dtype.name(),
                        raw.shape
                    ),
                ));
            }
        };
        Nv4Matrix::new((codes, scales, scale), rows, k)
    }
}

/// A DFlash2 draft as stored: Meta's GGUF file, or an NVFP4 assistant folder.
enum DraftFile {
    Gguf(Split),
    Folder(FolderDraft),
}

impl DraftFile {
    /// The draft at `path` (a folder when `path` is a directory) and its header.
    fn open(path: &Path) -> Result<(DraftFile, Hparams), GateError> {
        if path.is_dir() {
            let hp = folder_hparams(path)?;
            Ok((DraftFile::Folder(FolderDraft::open(path)?), hp))
        } else {
            let draft = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            let hp = Hparams::read(&draft).map_err(|e| format!("{}: {e}", path.display()))?;
            dflash2::check(&draft, &hp).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok((DraftFile::Gguf(draft), hp))
        }
    }
}

/// An NVFP4 assistant folder's header from its `config.json`: a `DFlash2DraftModel` with
/// `dflash_config`, quantized `W4A16_NVFP4` in blocks of 16. Its `target_layer_ids` name the
/// layers whose output the draft reads, so the taps are each id plus one (the GGUF header's
/// layer inputs). A missing key, another architecture or quantization, and a model of
/// different layer types are refused by name.
fn folder_hparams(dir: &Path) -> Result<Hparams, GateError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let c: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let at = |ptr: &str| {
        c.pointer(ptr)
            .ok_or_else(|| format!("{}: no {ptr}", path.display()))
    };
    let int = |ptr: &str| -> Result<usize, GateError> {
        Ok(at(ptr)?
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| format!("{}: {ptr} is not a count", path.display()))?)
    };
    let float = |ptr: &str| -> Result<f32, GateError> {
        Ok(at(ptr)?
            .as_f64()
            .ok_or_else(|| format!("{}: {ptr} is not a number", path.display()))? as f32)
    };
    let text_of = |ptr: &str| at(ptr).ok().and_then(|v| v.as_str().map(str::to_string));
    let arch = c
        .pointer("/architectures/0")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let quant = text_of("/quantization_config/quant_algo").unwrap_or_default();
    let group = int("/quantization_config/group_size")?;
    if arch != "DFlash2DraftModel" || quant != "W4A16_NVFP4" || group != w4a16::BLOCK {
        return Err(format!(
            "{}: a {arch:?} draft quantized {quant:?} in groups of {group}; the opener reads a \
             DFlash2DraftModel quantized W4A16_NVFP4 in groups of {}",
            path.display(),
            w4a16::BLOCK
        )
        .into());
    }
    let n_layer = int("/num_hidden_layers")?;
    let kinds = at("/layer_types")?
        .as_array()
        .ok_or_else(|| format!("{}: /layer_types is not a list", path.display()))?;
    if kinds.len() != n_layer
        || kinds
            .iter()
            .any(|k| k.as_str() != Some("sliding_attention"))
    {
        return Err(format!(
            "{}: {} layer types for {n_layer} layers; the draft runs every layer under the \
             sliding window",
            path.display(),
            kinds.len()
        )
        .into());
    }
    let ids = at("/dflash_config/target_layer_ids")?
        .as_array()
        .ok_or_else(|| format!("{}: target_layer_ids is not a list", path.display()))?;
    let target_layers = ids
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .map(|v| v + 1)
                .ok_or_else(|| format!("{}: a target layer id is not a count", path.display()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The config's own words for the tap (llama.cpp's converter reads the same two).
    let feature_tap = match text_of("/dflash_config/feature_tap_mode").as_deref() {
        None => None,
        Some("hc_mean") => Some(dflash2::FeatureTap::LayerInput),
        Some("attn_mix") => Some(dflash2::FeatureTap::AttnInput),
        Some(other) => {
            return Err(format!(
                "{}: feature_tap_mode {other:?} is neither hc_mean nor attn_mix",
                path.display()
            )
            .into());
        }
    };
    let n_embd = int("/hidden_size")?;
    let rope_base = match c.pointer("/rope_parameters/rope_theta") {
        Some(_) => float("/rope_parameters/rope_theta")?,
        None => float("/rope_theta")?,
    };
    let causal = at("/is_causal")?
        .as_bool()
        .ok_or_else(|| format!("{}: /is_causal is not a flag", path.display()))?;
    Ok(Hparams {
        n_layer,
        n_embd,
        n_ff: int("/intermediate_size")?,
        n_head: int("/num_attention_heads")?,
        n_head_kv: int("/num_key_value_heads")?,
        head_dim: int("/head_dim")?,
        rope_base,
        rms_eps: float("/rms_norm_eps")?,
        causal,
        window: int("/sliding_window")?,
        n_ctx_train: int("/max_position_embeddings")?,
        block_size: int("/dflash_config/block_size")?,
        conv: dflash2::Conv {
            kernel: int("/dflash_config/conv_kernel_size")?,
            group: int("/dflash_config/conv_group_size")?,
        },
        selector: dflash2::Selector {
            rank: int("/dflash_config/selector_rank")?,
            top_k: int("/dflash_config/selector_top_k")?,
        },
        target_layers,
        target_hidden: n_embd,
        feature_tap,
        mask_token: u32::try_from(int("/dflash_config/mask_token_id")?)?,
        n_vocab: int("/vocab_size")?,
    })
}

const WHAT: &str = "dflash2";
const HEAD_SCRATCH: u64 = 64 << 20;
// Generous slack for CUDA graph nodes & tap buffer (5 layers * 4096 * 2048 * 4 B ≈ 160 MiB).
const TAP_SLACK: u64 = 256 << 20;

/// Card bytes a plan should reserve for a DFlash2 draft beside a target model
/// whose head is read in place.
pub fn reserve(draft: &Split, hp: &Hparams, target_is_dir: bool) -> Result<u64, GateError> {
    let mut weights = 0u64;
    for name in owned() {
        let (_, t) = draft
            .find(&name)
            .ok_or_else(|| format!("{WHAT}: no tensor {name} in the draft file"))?;
        // A matrix sits on the card as Q8_0 rows whatever the file stores (34 bytes a block of 32
        // values); a gain as its f32.
        weights += match t.ty {
            GgmlType::F32 => t.nbytes,
            _ => t.dims.iter().product::<u64>() / 32 * 34,
        };
    }
    let layers = Layers::dflash2_card_bytes_for(hp, hp.window, !target_is_dir)?;
    let working =
        DsparkBody::<Layers>::working_bytes(&dflash2::shape(hp), hp.n_embd, target_is_dir);
    Ok(layers + weights + working + HEAD_SCRATCH + TAP_SLACK)
}

/// Card bytes of the Q8_0 copy a draft of up to [`Head::NARROW_ROWS`] head rows makes of the GGUF
/// `target`'s output matrix ([`owner_weights`]), which [`reserve`] does not count: 0 where the card
/// holds the matrix in a form the draft's head reads in place.
#[allow(
    dead_code,
    reason = "a shared module: the Qwen3.8 seat's targets come in types the head reads no row of"
)]
pub fn own_head_bytes(target: &Split, hp: &Hparams) -> Result<u64, GateError> {
    let name = bloomery_gpu::weights::head_tensor(target);
    let (_, t) = target
        .find(name)
        .ok_or_else(|| format!("{WHAT}: no tensor {name} in the target file"))?;
    let in_place = matches!(
        t.ty,
        GgmlType::Q6_K
            | GgmlType::Q5_K
            | GgmlType::Q4_K
            | GgmlType::Q8_0
            | GgmlType::BF16
            | GgmlType::MXFP8
            | GgmlType::NVFP4
            | GgmlType::NVFP4_ROWS
    );
    Ok(if in_place {
        0
    } else {
        (hp.n_vocab * (hp.n_embd + hp.n_embd / 16)) as u64
    })
}

/// Card bytes a plan should reserve for a DFlash2 draft at `path` (either a GGUF file or an NVFP4
/// assistant folder) beside a target model whose head is read in place, together with its header.
pub fn reserve_path(path: &Path, target_is_dir: bool) -> Result<(Hparams, u64), GateError> {
    let (draft, hp) = DraftFile::open(path)?;
    let bytes = match &draft {
        DraftFile::Gguf(split) => reserve(split, &hp, target_is_dir)?,
        DraftFile::Folder(_) => {
            let q8 = |rows: usize, k: usize| (rows * (k + k / 16)) as u64;
            let (h, vocab, rank) = (hp.n_embd, hp.n_vocab, hp.selector.rank);
            let weights = Nv4Rows::bytes_at(h, hp.fc_in())
                + 2 * (h * 4) as u64
                + q8(rank, h)
                + 2 * q8(vocab, rank);
            let layers = Layers::dflash2_nv4_card_bytes(&hp, hp.window, !target_is_dir)?;
            let working =
                DsparkBody::<Layers>::working_bytes(&dflash2::shape(&hp), hp.n_embd, target_is_dir);
            layers + weights + working + HEAD_SCRATCH + TAP_SLACK
        }
    };
    Ok((hp, bytes))
}

/// Open a DFlash2 draft on the same card as target `m` (`target_path` is either
/// a GGUF file or a checkpoint folder), borrowing `m`'s resident output matrix
/// in place. Rebinds `m`'s CUDA context before returning.
#[allow(
    dead_code,
    reason = "a shared module: a seat opens its draft by one of the two"
)]
pub fn open<B>(
    gpu: Gpu,
    draft_path: &Path,
    target_path: &Path,
    m: &GpuModel<B>,
    ctx: usize,
    card: &'static str,
) -> Result<(Hparams, Dflash2Draft), GateError>
where
    B: ChainBody + app::Prompt + app::Keep + Rows + Rollback + 'static,
{
    open_reading(gpu, (draft_path, target_path), m, ctx, card, false)
}

/// [`open`] with a GGUF draft's Q8_0 layers and fc reading BF16 rows at every width
/// (`DenseLayers::reading_bf16`): fewer card cycles a proposal, its scores a rounding away from the
/// f32 rows'. A folder draft reads BF16 rows either way.
#[allow(
    dead_code,
    reason = "a shared module: a seat opens its draft by one of the two"
)]
pub fn open_bf16<B>(
    gpu: Gpu,
    draft_path: &Path,
    target_path: &Path,
    m: &GpuModel<B>,
    ctx: usize,
    card: &'static str,
) -> Result<(Hparams, Dflash2Draft), GateError>
where
    B: ChainBody + app::Prompt + app::Keep + Rows + Rollback + 'static,
{
    open_reading(gpu, (draft_path, target_path), m, ctx, card, true)
}

fn open_reading<B>(
    gpu: Gpu,
    (draft_path, target_path): (&Path, &Path),
    m: &GpuModel<B>,
    ctx: usize,
    card: &'static str,
    bf16: bool,
) -> Result<(Hparams, Dflash2Draft), GateError>
where
    B: ChainBody + app::Prompt + app::Keep + Rows + Rollback + 'static,
{
    let target_ctx = Arc::clone(m.gpu().context());
    let loaded = (|| {
        let (free, _) = gpu.mem_info()?;
        let (draft, hp) = DraftFile::open(draft_path)?;
        let shape = dflash2::shape(&hp);

        let target_file = if target_path.is_dir() {
            None
        } else {
            Some(Arc::new(Split::open(target_path).map_err(|e| {
                format!("open {}: {e}", target_path.display())
            })?))
        };
        let embed = match &target_file {
            None => None,
            Some(target) => Some(
                EmbedTable::new(Arc::clone(target), &arch_names::token_embd(), hp.n_embd)
                    .map_err(|e| format!("{WHAT}: the target's embedding: {e}"))?,
            ),
        };
        let embed_src = match &embed {
            None => EmbedSource::OwnHost(host_embed_from_model(m, hp.n_embd, hp.n_vocab)?),
            Some(_) => EmbedSource::Target,
        };
        let layers = match (&draft, embed) {
            (DraftFile::Gguf(d), None) => Layers::load_dflash2_host_embed(&gpu, d, &hp, ctx)?,
            (DraftFile::Gguf(d), Some(e)) => Layers::load_dflash2(&gpu, d, &hp, ctx, e)?,
            (DraftFile::Folder(f), e) => Layers::load_dflash2_nv4(&gpu, f, &hp, ctx, e)?,
        };
        let layers = match &draft {
            DraftFile::Gguf(_) if bf16 => layers.reading_bf16()?,
            DraftFile::Gguf(_) | DraftFile::Folder(_) => layers,
        };

        // The target verifies its MAX_ROWS rows, so a proposal holds one id fewer: the head
        // reads the block's rows up to that proposal's last, or as many as it takes of the
        // target's matrix, and the proposals stop there.
        let first = shape.first_row();
        let verified = <B as Rows>::MAX_ROWS;
        let of = (target_file.as_deref(), first + shape.width(verified));
        let (fc, head) = owner_weights(&gpu, &draft, &hp, m, of)?;
        let most = (verified - 1).min(Head::most_rows(&head.source) - first);
        let widest = shape.width(most + 1);
        let body = match fc {
            Fc::Q8(fc) => {
                DsparkBody::new_proposing(&gpu, &shape, layers, fc, head, embed_src, widest)?
            }
            Fc::Nv4(fc) => {
                DsparkBody::new_proposing_fc4(&gpu, &shape, layers, fc, head, embed_src, widest)?
            }
        };
        let (left, _) = gpu.mem_info()?;
        let rows = target_file.as_deref().and_then(|t| other_rows(t, &hp));
        let taken = free.saturating_sub(left);
        Ok::<_, GateError>((hp, shape, (body, most), taken, rows))
    })();
    target_ctx.bind_to_thread().map_err(GpuError::from)?;
    let (hp, shape, (body, most), taken, rows) = loaded?;
    let held = body.layers().held(&body.own_held());
    let at = (card, most);
    let mut spark = CardDspark::new_proposing::<B>(body, gpu, target_ctx, at, shape, held, taken)?;
    if let Some(ids) = rows {
        spark = spark.with_row_list(&ids)?;
    }
    eprintln!(
        "draft head lists={:?} vocab={}",
        spark.head_lists(),
        hp.n_vocab
    );
    Ok((hp, spark))
}

/// The shipped list of head rows for text past the vocabulary's first ids, where `target`'s tokenizer is the list's
/// (`model::arch::qwen35moe::head_list`); a target of another tokenizer has none, and its line says so.
fn other_rows(target: &Split, hp: &Hparams) -> Option<Arc<[u32]>> {
    let vocab = u32::try_from(hp.n_vocab).ok()?;
    match model::arch::qwen35moe::head_list::tokenizer_rows(target, vocab) {
        Ok(pick) => match pick.rows {
            HeadSet::List { ids, .. } => Some(ids),
            HeadSet::Full => {
                eprintln!("draft head lists: the leading one alone ({})", pick.why);
                None
            }
        },
        Err(e) => {
            eprintln!("draft head lists: none beside the leading one: {e}");
            None
        }
    }
}

fn host_embed_from_model<B: ChainBody>(
    m: &GpuModel<B>,
    n_embd: usize,
    n_vocab: usize,
) -> Result<HostEmbed, GateError> {
    let name = arch_names::token_embd();
    match m.weights().get(&name) {
        Some(DevWeight::Bf16 { w, k }) if *k == n_embd && w.rows() == n_vocab => {
            let words = to_host(m.gpu().stream(), w.buf())?;
            let mut bf16 = Vec::with_capacity(words.len() * 2);
            for word in words {
                bf16.push(word as u16);
                bf16.push((word >> 16) as u16);
            }
            Ok(HostEmbed {
                rows: n_vocab,
                cols: n_embd,
                bf16,
            })
        }
        Some(DevWeight::Q8_0 { qs, d, k }) if *k == n_embd && d.rows() == n_vocab => {
            let q_words = to_host(m.gpu().stream(), qs.buf())?;
            let d_bits = to_host(m.gpu().stream(), d.buf())?;
            let mut bf16 = Vec::with_capacity(n_vocab * n_embd);
            for (bi, &scale_bits) in d_bits.iter().enumerate() {
                let scale = gguf::quant::half_to_f32(scale_bits);
                let base = bi * 8;
                for &word in &q_words[base..base + 8] {
                    for b in word.to_le_bytes() {
                        let v = (b as i8 as f32) * scale;
                        bf16.push(gguf::quant::fp32_to_bf16_bits(v));
                    }
                }
            }
            Ok(HostEmbed {
                rows: n_vocab,
                cols: n_embd,
                bf16,
            })
        }
        Some(DevWeight::Nvfp4 { qs, e, k, scale, .. })
            if *k == n_embd && qs.rows() == n_vocab && n_embd.is_multiple_of(NV_BLOCK_VALUES) =>
        {
            let q_words = to_host(m.gpu().stream(), qs.buf())?;
            let e_words = to_host(m.gpu().stream(), e.buf())?;
            Ok(HostEmbed {
                rows: n_vocab,
                cols: n_embd,
                bf16: nvfp4_rows_bf16(&q_words, &e_words, n_embd, *scale),
            })
        }
        other => Err(format!(
            "{WHAT}: checkpoint folder target's {name} is not BF16, Q8_0 or NVFP4 [{n_vocab} x {n_embd}] ({})",
            other.map_or("absent", |_| "unexpected type or shape")
        )
        .into()),
    }
}

/// Rows `ids` of `w`, a resident matrix of `k`-value rows, decoded on the host to f32, row after row: a K-quant by the GGUF
/// reader's rule (`gguf::quant::dequant_row`) over the row's bytes, NVFP4 by [`nvfp4_rows_bf16`]. Another type is refused
/// by name. Blocking; gate use.
pub fn host_rows<B: ChainBody>(
    m: &GpuModel<B>,
    w: &DevWeight,
    ids: &[usize],
    k: usize,
) -> Result<Vec<f32>, GateError> {
    let stream = m.gpu().stream();
    let mut out = Vec::with_capacity(ids.len() * k);
    match w {
        DevWeight::KQuant { ty, w, k: wk } if *wk == k => {
            let words = to_host(stream, w.buf())?;
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let (Some(size), Some(blck)) = (ty.type_size(), ty.blck_size()) else {
                return Err(format!("{WHAT}: {ty} has no block size").into());
            };
            let row_bytes = usize::try_from(size)? * k / usize::try_from(blck)?;
            let mut row = vec![0.0f32; k];
            for &id in ids {
                let src = bytes
                    .get(id * row_bytes..(id + 1) * row_bytes)
                    .ok_or_else(|| format!("{WHAT}: row {id} past the matrix"))?;
                gguf::quant::dequant_row(*ty, src, &mut row)
                    .map_err(|e| format!("{WHAT}: row {id}: {e}"))?;
                out.extend_from_slice(&row);
            }
        }
        DevWeight::Nvfp4 {
            qs,
            e,
            k: wk,
            scale,
            ..
        } if *wk == k => {
            let (q_words, e_words) = (to_host(stream, qs.buf())?, to_host(stream, e.buf())?);
            let (qw, ew) = (k / 8, k / 64);
            for &id in ids {
                let (q, e) = (
                    q_words
                        .get(id * qw..(id + 1) * qw)
                        .ok_or_else(|| format!("{WHAT}: row {id} past the matrix"))?,
                    e_words
                        .get(id * ew..(id + 1) * ew)
                        .ok_or_else(|| format!("{WHAT}: row {id} past the matrix"))?,
                );
                out.extend(
                    nvfp4_rows_bf16(q, e, k, *scale)
                        .into_iter()
                        .map(gguf::quant::bf16_bits_to_f32),
                );
            }
        }
        _ => {
            return Err(format!(
                "{WHAT}: a host twin of a {k}-value matrix that is not K-quant or NVFP4"
            )
            .into());
        }
    }
    Ok(out)
}

/// NVFP4 planes (`DevWeight::Nvfp4`: `k / 8` code words and `k / 64` scale words a row) decoded to
/// bf16 rows: a 32-value unit `u` is four code words, its two sub-blocks of 16 values two words each
/// (a word's low nibbles the sub-block's values 0..4 or 4..8, its high nibbles 8..12 or 12..16), the
/// sub-blocks' UE4M3 scales bytes `2(u & 1)` and `2(u & 1) + 1` of scale word `u / 2`; a value is
/// its doubled E2M1 code times the halved scale times the tensor's `scale` (`mxfp4::Nvfp4`'s
/// decode, on the host). The f32 rounds to bf16 by nearest-even.
fn nvfp4_rows_bf16(q_words: &[u32], e_words: &[u32], k: usize, scale: f32) -> Vec<u16> {
    let (qw, ew) = (k / 8, k / NV_BLOCK_VALUES);
    let rows = q_words.len() / qw;
    let mut out = Vec::with_capacity(rows * k);
    for r in 0..rows {
        let (q, e) = (
            &q_words[r * qw..(r + 1) * qw],
            &e_words[r * ew..(r + 1) * ew],
        );
        for u in 0..k / 32 {
            let word = e[u / 2];
            for sub in 0..2 {
                let byte = (word >> (16 * (u & 1) + 8 * sub)) & 0xff;
                let d = ue4m3_half(byte) * scale;
                let pair = [q[4 * u + 2 * sub], q[4 * u + 2 * sub + 1]];
                for shift in [0, 4] {
                    for w in pair {
                        for b in 0..4 {
                            let code = (w >> (8 * b + shift)) & 0xf;
                            let v = f32::from(KVALUES_MXFP4[code as usize]) * d;
                            out.push(gguf::quant::fp32_to_bf16_bits(v));
                        }
                    }
                }
            }
        }
    }
    out
}

/// The draft's fc: a GGUF file's as Q8_0 rows, a folder's NVFP4 as stored.
enum Fc {
    Q8(FcWeights),
    Nv4(Fc4Weights),
}

/// The owner's own tensors of `draft` other than its head's projection: fc, the hidden norm and
/// the output norm, and the selector's tables.
struct Owned {
    fc: Fc,
    norm: bloomery_gpu::DeviceTensor<f32>,
    selector: [Q8Rows; 3],
}

/// The owner's tensors of a GGUF draft (`Weights` for the gains, Q8_0 rows for the matrices) or of
/// a folder (fc NVFP4, the gains widened from bf16, the selector's bf16 tables quantized to Q8_0).
fn owned_weights(gpu: &Gpu, draft: &DraftFile, hp: &Hparams) -> Result<Owned, GateError> {
    let (n_embd, vocab, rank) = (hp.n_embd, hp.n_vocab, hp.selector.rank);
    match draft {
        DraftFile::Gguf(draft) => {
            let gains = [names::enc_output_norm(), names::output_norm()];
            let mut w = Weights::load_where(gpu.stream(), draft, |n| gains.iter().any(|o| o == n))?;
            Ok(Owned {
                fc: Fc::Q8(FcWeights {
                    fc: q8_rows(gpu, draft, &names::fc(), hp.fc_in(), n_embd)?,
                    norm: take_f32(&mut w, &names::enc_output_norm(), n_embd)?,
                    eps: hp.rms_eps,
                }),
                norm: take_f32(&mut w, &names::output_norm(), n_embd)?,
                selector: [
                    q8_rows(gpu, draft, &names::selector_hidden(), n_embd, rank)?,
                    q8_rows(gpu, draft, &names::selector_predecessor(), rank, vocab)?,
                    q8_rows(gpu, draft, &names::selector_successor(), rank, vocab)?,
                ],
            })
        }
        DraftFile::Folder(f) => {
            let packed = Nv4Rows::pack(&f.nv4("fc", n_embd, hp.fc_in())?, &|r| r)?;
            let gain = |name: &str| -> Result<bloomery_gpu::DeviceTensor<f32>, GateError> {
                let v = f.f32s(name, &[n_embd])?;
                Ok(bloomery_gpu::DeviceTensor::upload(
                    gpu.stream(),
                    &v,
                    1,
                    n_embd,
                )?)
            };
            let table = |name: &str, rows: usize, k: usize| -> Result<Q8Rows, GateError> {
                Ok(f.q8_rows(gpu, name, rows, k, &|r| r)
                    .map_err(|e| format!("{WHAT}: {name}: {e}"))?)
            };
            Ok(Owned {
                fc: Fc::Nv4(Fc4Weights {
                    fc: Nv4Rows::upload(gpu.stream(), &packed)?,
                    norm: gain("hidden_norm.weight")?,
                    eps: hp.rms_eps,
                }),
                norm: gain("norm.weight")?,
                selector: [
                    table("candidate_selector.hidden_projection.weight", rank, n_embd)?,
                    table("candidate_selector.predecessor_codebook", vocab, rank)?,
                    table("candidate_selector.successor_codebook", vocab, rank)?,
                ],
            })
        }
    }
}

/// The draft's fc and head. The head's projection is the target's output read in place where the
/// target holds it as a type the draft head reads: Q6_K, Q5_K, Q4_K, NVFP4, Q8_0, BF16 or MXFP8, and a
/// low-bit type for a head of more than [`Head::NARROW_ROWS`] rows `head_rows` (Muse Glimmer's
/// IQ4_XS output: 0.76 GB read once a block). Another type the GGUF reader decodes, and a low-bit
/// one under a narrower head, whose row lists read a part of the matrix, gives the draft its own
/// Q8_0 copy of that output, quantized at load (`Q8Rows::from_gguf`).
fn owner_weights<B: ChainBody>(
    gpu: &Gpu,
    draft: &DraftFile,
    hp: &Hparams,
    m: &GpuModel<B>,
    (target_file, head_rows): (Option<&Split>, usize),
) -> Result<(Fc, HeadWeights), GateError> {
    let (n_embd, vocab) = (hp.n_embd, hp.n_vocab);
    let Owned { fc, norm, selector } = owned_weights(gpu, draft, hp)?;
    if m.gpu().context().cu_ctx() != gpu.context().cu_ctx() {
        return Err(format!(
            "{WHAT}: the target's output head is read in place on the target's card context; \
             the draft opened on another"
        )
        .into());
    }
    let out = if m.weights().get("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let projection = match m.weights().get(out) {
        Some(DevWeight::KQuant {
            ty: GgmlType::Q6_K,
            w,
            k,
        }) if *k == n_embd => {
            // SAFETY: `w` lives in `m` on this card for the session's lifetime.
            TargetHead::Q6KInPlace(unsafe { InPlace::new(w, gpu.context()) })
        }
        Some(DevWeight::KQuant {
            ty: GgmlType::Q4_K,
            w,
            k,
        }) if *k == n_embd => {
            // SAFETY: `w` lives in `m` on this card for the session's lifetime.
            TargetHead::Q4KInPlace(unsafe { InPlace::new(w, gpu.context()) })
        }
        Some(DevWeight::KQuant {
            ty: GgmlType::Q5_K,
            w,
            k,
        }) if *k == n_embd => {
            // SAFETY: `w` lives in `m` on this card for the session's lifetime.
            TargetHead::Q5KInPlace(unsafe { InPlace::new(w, gpu.context()) })
        }
        Some(DevWeight::KQuant { ty, w, k })
            if *k == n_embd
                && head_rows > Head::NARROW_ROWS
                && TargetHead::reads_low_bit(*ty, *k) =>
        {
            TargetHead::LowBitInPlace {
                ty: *ty,
                // SAFETY: `w` lives in `m` on this card for the session's lifetime.
                w: unsafe { InPlace::new(w, gpu.context()) },
            }
        }
        Some(DevWeight::KQuant { ty, k, .. }) if *k == n_embd && target_file.is_some() => {
            let file = target_file.ok_or_else(|| format!("{WHAT}: the target file"))?;
            let rows = Q8Rows::from_gguf(gpu, file, out, vocab, n_embd)
                .map_err(|e| format!("{WHAT}: the target's {ty} {out} as the draft's Q8_0: {e}"))?;
            return Ok((fc, head_weights(hp, norm, selector, HeadSource::Own(rows))));
        }
        Some(DevWeight::Nvfp4 {
            qs, e, k, scale, ..
        }) if *k == n_embd => TargetHead::Nvfp4InPlace {
            // SAFETY: `qs` lives in `m` on this card for the session's lifetime.
            qs: unsafe { InPlace::new(qs, gpu.context()) },
            // SAFETY: `e` lives in `m` on this card for the session's lifetime.
            e: unsafe { InPlace::new(e, gpu.context()) },
            scale: *scale,
        },
        Some(DevWeight::Q8_0 { qs, d, k }) if *k == n_embd => TargetHead::Q8_0InPlace {
            // SAFETY: `qs` lives in `m` on this card for the session's lifetime.
            qs: unsafe { InPlace::new(qs, gpu.context()) },
            // SAFETY: `d` lives in `m` on this card for the session's lifetime.
            d: unsafe { InPlace::new(d, gpu.context()) },
        },
        Some(DevWeight::Bf16 { w, k }) if *k == n_embd => {
            // SAFETY: `w` lives in `m` on this card for the session's lifetime.
            TargetHead::Bf16InPlace(unsafe { InPlace::new(w, gpu.context()) })
        }
        Some(DevWeight::Mxfp8 { qs, e, k }) if *k == n_embd => TargetHead::Mxfp8InPlace {
            // SAFETY: `qs` lives in `m` on this card for the session's lifetime.
            qs: unsafe { InPlace::new(qs, gpu.context()) },
            // SAFETY: `e` lives in `m` on this card for the session's lifetime.
            e: unsafe { InPlace::new(e, gpu.context()) },
        },
        other => {
            return Err(format!(
                "{WHAT}: the target's {out} is not a supported in-place head (Q6_K, Q5_K, Q4_K, NVFP4, \
                 Q8_0, BF16, MXFP8, or a low-bit type under a head of more than {} rows, with \
                 k={n_embd}; this head reads {head_rows}); got {}",
                Head::NARROW_ROWS,
                other.map_or("absent", |_| "unsupported type or width")
            )
            .into());
        }
    };
    let head = head_weights(hp, norm, selector, HeadSource::Target(projection));
    Ok((fc, head))
}

/// The draft head over `source`: the draft's output norm and its selector tables (hidden,
/// predecessor, successor).
fn head_weights(
    hp: &Hparams,
    norm: bloomery_gpu::DeviceTensor<f32>,
    [hidden, pred, succ]: [Q8Rows; 3],
    source: HeadSource,
) -> HeadWeights {
    HeadWeights {
        norm,
        eps: hp.rms_eps,
        source,
        tail: HeadTail::Selector(SelectorTail {
            hidden,
            pred,
            succ,
            top_k: hp.selector.top_k,
        }),
    }
}

fn owned() -> [String; 6] {
    [
        names::fc(),
        names::enc_output_norm(),
        names::output_norm(),
        names::selector_hidden(),
        names::selector_predecessor(),
        names::selector_successor(),
    ]
}

/// The draft's matrix `name`, `rows` rows of `k`, as Q8_0 rows on the card: a Q8_0 matrix as stored,
/// a Q4_K or BF16 one (Meta's file) quantized to Q8_0 at load (`Q8Rows::from_gguf`).
fn q8_rows(
    gpu: &Gpu,
    draft: &Split,
    name: &str,
    k: usize,
    rows: usize,
) -> Result<Q8Rows, GateError> {
    Ok(Q8Rows::from_gguf(gpu, draft, name, rows, k).map_err(|e| format!("{WHAT}: {name}: {e}"))?)
}

fn take_f32(
    w: &mut Weights,
    name: &str,
    len: usize,
) -> Result<bloomery_gpu::DeviceTensor<f32>, GateError> {
    match w.take(name) {
        Some(DevWeight::F32 { w, .. }) if w.buf().len() == len => Ok(w),
        Some(DevWeight::F32 { w, .. }) => Err(format!(
            "{WHAT}: {name} holds {} f32; the draft reads {len}",
            w.buf().len()
        )
        .into()),
        _ => Err(format!("{WHAT}: {name} is not resident as f32").into()),
    }
}
