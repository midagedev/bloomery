//! `dflash2` — a DFlash2 draft file: the architecture string `dflash` with a
//! selector head (`selector_hidden.weight`), which tells it apart from V4.1's
//! DSpark draft ([`super::dspark`]) under the same string. Raon-1-mini's draft
//! is one.
//!
//! The draft: `fc` projects the target's rows at `target_layers` (each
//! `target_hidden_size` wide: a hyper-connection target's whole stream set),
//! `enc.output_norm` normalizes the projection, and every layer turns it into
//! its own K and V at the row's position. A block `[id_last, mask × (b − 1)]`
//! then runs through dense Qwen3-shaped layers (GQA with q/k norms, SiLU
//! MLP), each attending to the context and to the whole block (the file's
//! `attention.causal` is false) within the sliding window. Around both
//! sub-layers sits DFlash2's dynamic convolution over the block's rows:
//! `attn_conv_proj`/`ffn_conv_proj` give each row `kernel × 2` coefficients
//! per channel group, added to `*_conv_base`; side 0 mixes the sub-layer's
//! input, side 1 its output. `output_norm` precedes the target's output
//! projection; the selector scores the top `selector_top_k` ids of every
//! block row against the row before (`runtime::selector`). The token
//! embedding and the output projection are the target's and are not in this
//! file.
//!
//! This module reads the file and does not run it: [`Hparams::read`] takes
//! every key it needs, [`names`] owns the tensor names and [`tensors`] states
//! the shape and type of every tensor; [`check`] holds the file to that
//! statement; [`shape`] is the geometry the common DSpark owner runs it by.

use gguf::{GgmlType, Split, Value};
use runtime::dspark::{Context, DraftVocab, DsparkShape, HeadKind};

use super::{DFLASH, meta_arr, meta_bool, meta_f32, meta_usize, metadata, n_vocab, positive};
use crate::placement::PlacementError;

/// The tensor whose presence makes a `dflash` file a DFlash2 draft.
const SELECTOR: &str = "selector_hidden.weight";

/// Keys that would change the block pass or the head's logits (scales, a soft
/// cap); this reader serves none of them and refuses a file that carries one.
/// M-RoPE sections have a rule of their own ([`one_axis`]).
const UNSERVED: [&str; 5] = [
    "embedding_scale",
    "attention.scale",
    "attention.value_scale",
    "logit_scale",
    "final_logit_softcapping",
];

/// Whether `split` is a DFlash2 draft: a `dflash` file with a selector head.
pub fn is_dflash2(split: &Split) -> bool {
    super::is_dflash(split) && split.find(SELECTOR).is_some()
}

/// DFlash2's dynamic convolution around both sub-layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv {
    /// `conv_kernel_size` — the block rows one output row mixes, itself and
    /// the ones before it.
    pub kernel: usize,
    /// `conv_group_size` — channels sharing one coefficient.
    pub group: usize,
}

impl Conv {
    /// Coefficients one row's projection gives: per channel group, `kernel`
    /// taps on each of the two sides.
    #[must_use]
    pub fn coeffs(&self, n_embd: usize) -> usize {
        n_embd / self.group * self.kernel * 2
    }
}

/// DFlash2's selector head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selector {
    /// `selector_rank` — the width of the pairwise score's factors.
    pub rank: usize,
    /// `selector_top_k` — candidates a block row keeps.
    pub top_k: usize,
}

/// Where in a hyper-connection target's layer a draft's context row is
/// taken. A target without streams has one residual row a layer, and both
/// name it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureTap {
    /// The mean of the streams entering the tapped layer.
    LayerInput,
    /// The row the tapped layer's attention reads: the streams mixed by the
    /// layer's first hyper-connection, before the mixer.
    AttnInput,
}

impl FeatureTap {
    /// The tap of a draft whose file names none, for a qwen4exp target of
    /// `n_layer` layers of `hidden` values; `None` for a target whose drafts'
    /// tap is not recorded here, which the draft's file must name. The
    /// drafts of Qwen4-35B-A3B (40 layers of 2,048) were trained on the
    /// attention input, those of Qwen3.8-Flash-Next (48 of 2,560) on the
    /// stream mean, and no checkpoint says so (llama.cpp's converter keeps
    /// the same table by target).
    #[must_use]
    pub fn of_qwen4exp(n_layer: usize, hidden: usize) -> Option<FeatureTap> {
        match (n_layer, hidden) {
            (40, 2048) => Some(FeatureTap::AttnInput),
            (48, 2560) => Some(FeatureTap::LayerInput),
            _ => None,
        }
    }
}

/// The hyperparameters of a DFlash2 draft file.
#[derive(Clone, Debug, PartialEq)]
pub struct Hparams {
    /// `block_count`.
    pub n_layer: usize,
    /// `embedding_length` — the draft's width, the target's stream width too.
    pub n_embd: usize,
    /// `feed_forward_length`.
    pub n_ff: usize,
    /// `attention.head_count`.
    pub n_head: usize,
    /// `attention.head_count_kv`.
    pub n_head_kv: usize,
    /// `attention.key_length`, which `attention.value_length` equals.
    pub head_dim: usize,
    /// `rope.freq_base` — NEOX rotation over the whole head.
    pub rope_base: f32,
    /// `attention.layer_norm_rms_epsilon`.
    pub rms_eps: f32,
    /// `attention.causal` — whether a block row attends only to earlier rows of
    /// the block (`true`, e.g. Qwen4 DFlash2) or to all block rows (`false`).
    pub causal: bool,
    /// `attention.sliding_window` — every layer's, as
    /// `attention.sliding_window_pattern` must say.
    pub window: usize,
    /// `context_length`.
    pub n_ctx_train: usize,
    /// `block_size` — rows of one block: the anchor and `block_size − 1`
    /// mask rows.
    pub block_size: usize,
    /// `conv_kernel_size`, `conv_group_size`.
    pub conv: Conv,
    /// `selector_rank`, `selector_top_k`.
    pub selector: Selector,
    /// `target_layers` — the target layers whose entering rows the draft
    /// reads (llama.cpp's layer input: the rows layer `L − 1` leaves).
    pub target_layers: Vec<usize>,
    /// `target_hidden_size` — values of one tapped row; the draft's own width
    /// when the file has no such key (Meta's Muse Glimmer draft, as
    /// llama.cpp reads it: `target_layers × n_embd` features into `fc`).
    pub target_hidden: usize,
    /// `target_feature_tap` — `layer_input` or `attn_input`; `None` for a
    /// file without the key, whose tap the target decides
    /// ([`FeatureTap::of_qwen4exp`]).
    pub feature_tap: Option<FeatureTap>,
    /// `tokenizer.ggml.mask_token_id`.
    pub mask_token: u32,
    /// The target's vocabulary, which the selector's tables cover.
    pub n_vocab: usize,
}

impl Hparams {
    /// Every hyperparameter from `split`'s header. A missing or malformed
    /// key, a file of another architecture, or a value this reader does not
    /// serve (a causal block, a layer outside the window, an activation other
    /// than SiLU, a scale key) is an error naming the key.
    pub fn read(split: &Split) -> Result<Hparams, PlacementError> {
        if !is_dflash2(split) {
            return Err(PlacementError::Metadata {
                key: "architecture".to_string(),
                detail: format!(
                    "is {:?} without {SELECTOR}, not a {DFLASH:?} DFlash2 draft",
                    split.architecture()
                ),
            });
        }
        let n_layer = positive(split, "block_count")?;
        let n_embd = positive(split, "embedding_length")?;
        let head_dim = positive(split, "attention.key_length")?;
        let value_length = meta_usize(split, "attention.value_length")?;
        if value_length != head_dim {
            let detail = format!("is {value_length}, the key length is {head_dim}");
            return Err(metadata(split, "attention.value_length", detail));
        }
        let causal = meta_bool(split, "attention.causal")?;
        windowed(split, n_layer)?;
        activation(split)?;
        for key in UNSERVED {
            if split.value(&split.arch_key(key)).is_some() {
                return Err(metadata(split, key, "is set; this reader serves none"));
            }
        }
        one_axis(split, head_dim)?;
        let conv = Conv {
            kernel: positive(split, "conv_kernel_size")?,
            group: positive(split, "conv_group_size")?,
        };
        if !n_embd.is_multiple_of(conv.group) {
            let detail = format!("is {}, which does not divide {n_embd}", conv.group);
            return Err(metadata(split, "conv_group_size", detail));
        }
        let block_size = positive(split, "block_size")?;
        if block_size < 2 {
            return Err(metadata(split, "block_size", "is 1: no row to draft"));
        }
        Ok(Hparams {
            n_layer,
            n_embd,
            n_ff: positive(split, "feed_forward_length")?,
            n_head: positive(split, "attention.head_count")?,
            n_head_kv: positive(split, "attention.head_count_kv")?,
            head_dim,
            rope_base: meta_f32(split, "rope.freq_base")?,
            rms_eps: meta_f32(split, "attention.layer_norm_rms_epsilon")?,
            causal,
            window: positive(split, "attention.sliding_window")?,
            n_ctx_train: positive(split, "context_length")?,
            block_size,
            conv,
            selector: Selector {
                rank: positive(split, "selector_rank")?,
                top_k: positive(split, "selector_top_k")?,
            },
            target_layers: super::dspark::target_layers(split)?,
            target_hidden: match super::optional_usize(split, "target_hidden_size")? {
                Some(0) => {
                    return Err(metadata(split, "target_hidden_size", "is 0"));
                }
                Some(w) => w,
                None => n_embd,
            },
            feature_tap: feature_tap(split)?,
            mask_token: super::dspark::mask_token(split)?,
            n_vocab: n_vocab(split)?,
        })
    }

    /// Values of one context row before `fc`: every tap's row, in
    /// `target_layers` order.
    #[must_use]
    pub fn fc_in(&self) -> usize {
        self.target_layers.len() * self.target_hidden
    }
}

/// The draft file's geometry as the common DSpark owner reads it. The taps
/// are the file's `target_layers` as they stand, each tap the whole stream set
/// entering that layer (`target_hidden` values). The block is
/// `[id_last, mask × (b − 1)]` and row 0 is only the anchor, so a block of `b`
/// rows drafts `b − 1` ids; the selector runs over the whole block every time.
/// The selector's tables cover the target's own ids. Pass the result to
/// `DsparkShape::check` before use.
#[must_use]
pub fn shape(hp: &Hparams) -> DsparkShape {
    DsparkShape {
        block: hp.block_size,
        row0_drafts: false,
        taps: hp.target_layers.clone(),
        hidden: hp.target_hidden,
        context: Context::Fc,
        vocab: DraftVocab::Full { n: hp.n_vocab },
        mask_id: hp.mask_token,
        window: Some(hp.window),
        head: HeadKind::Selector {
            rank: hp.selector.rank,
            top_k: hp.selector.top_k,
        },
    }
}

/// Every layer windowed: `attention.sliding_window_pattern` true for each of
/// the first `n_layer` layers.
fn windowed(split: &Split, n_layer: usize) -> Result<(), PlacementError> {
    let key = "attention.sliding_window_pattern";
    let items = meta_arr(split, key)?;
    if items.len() < n_layer {
        let detail = format!("has {} entries for {n_layer} layers", items.len());
        return Err(metadata(split, key, detail));
    }
    if let Some((l, v)) = items[..n_layer]
        .iter()
        .enumerate()
        .find(|(_, v)| v.as_bool() != Some(true))
    {
        let detail = format!("layer {l} is {v:?}; every layer is read windowed");
        return Err(metadata(split, key, detail));
    }
    Ok(())
}

/// `rope.dimension_sections`, where the file writes it: every pair of the head
/// on the first axis. llama.cpp's converter writes that for a draft whose
/// target ropes on several axes (Qwen3.8-Flash-Next's), since the draft itself
/// ropes on the token's one position; those are the pairs a file without the
/// key turns. Sections that give another axis a pair are refused by name.
fn one_axis(split: &Split, head_dim: usize) -> Result<(), PlacementError> {
    match super::rope_sections(split, head_dim)? {
        None | Some([_, 0, 0, 0]) => Ok(()),
        Some(s) => Err(metadata(
            split,
            "rope.dimension_sections",
            format!("is {s:?}; the draft turns every pair by the token's one position"),
        )),
    }
}

/// `target_feature_tap`: absent, `layer_input` or `attn_input`; any other
/// value is refused by name.
fn feature_tap(split: &Split) -> Result<Option<FeatureTap>, PlacementError> {
    let key = "target_feature_tap";
    match split.value(&split.arch_key(key)) {
        None => Ok(None),
        Some(Value::String(s)) if s == "layer_input" => Ok(Some(FeatureTap::LayerInput)),
        Some(Value::String(s)) if s == "attn_input" => Ok(Some(FeatureTap::AttnInput)),
        Some(v) => Err(metadata(
            split,
            key,
            format!("is {v:?}, neither layer_input nor attn_input"),
        )),
    }
}

/// `hidden_activation`: absent or `silu` (the reference's default); any
/// other value is refused by name.
fn activation(split: &Split) -> Result<(), PlacementError> {
    let key = "hidden_activation";
    match split.value(&split.arch_key(key)) {
        None => Ok(()),
        Some(Value::String(s)) if s == "silu" => Ok(()),
        Some(v) => Err(metadata(
            split,
            key,
            format!("is {v:?}; only silu is served"),
        )),
    }
}

/// The draft's tensor names.
pub mod names {
    /// `fc` over the taps.
    #[must_use]
    pub fn fc() -> String {
        "fc.weight".to_string()
    }

    /// The norm after `fc`.
    #[must_use]
    pub fn enc_output_norm() -> String {
        "enc.output_norm.weight".to_string()
    }

    /// The norm before the target's output projection.
    #[must_use]
    pub fn output_norm() -> String {
        "output_norm.weight".to_string()
    }

    /// The selector's gate over the head's input row.
    #[must_use]
    pub fn selector_hidden() -> String {
        super::SELECTOR.to_string()
    }

    /// The selector's factor of the row before.
    #[must_use]
    pub fn selector_predecessor() -> String {
        "selector_predecessor.weight".to_string()
    }

    /// The selector's factor of the scored row.
    #[must_use]
    pub fn selector_successor() -> String {
        "selector_successor.weight".to_string()
    }

    /// Layer `l`'s tensor `what` (`attn_q.weight`, `ffn_conv_base`, …).
    #[must_use]
    pub fn blk(l: usize, what: &str) -> String {
        format!("blk.{l}.{what}")
    }
}

/// A tensor the draft reads: its name, shape in ggml's `ne` order, and the
/// type this reader takes it in.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: Ty,
}

/// The types a tensor may have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// A gain or a convolution base: f32.
    F32,
    /// A matrix: Q8_0 rows on the card, the draft row kernel's type, read from a Q8_0 matrix as the
    /// file stores it or decoded and quantized to Q8_0 at load from one of [`MATRIX_TYPES`]' others
    /// (Meta's Muse Glimmer draft stores Q4_K and BF16 matrices).
    Q8_0,
}

/// The file types a matrix is read from, as [`Ty::Q8_0`] takes them (every matrix quant type
/// `gguf::quant::dequant_row` decodes cleanly, quantized to Q8_0 at load).
pub const MATRIX_TYPES: &str = "Q8_0, or any GGUF matrix quant supported by gguf::quant::dequant_row quantized to Q8_0 at load";

impl Ty {
    /// Whether a tensor of the file's type `ty` is read as this type.
    #[must_use]
    pub fn takes(self, ty: GgmlType) -> bool {
        match self {
            Ty::F32 => ty == GgmlType::F32,
            Ty::Q8_0 => matches!(
                ty,
                GgmlType::Q8_0
                    | GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q3_K
                    | GgmlType::Q2_K
                    | GgmlType::Q5_0
                    | GgmlType::Q5_1
                    | GgmlType::Q2_0
                    | GgmlType::IQ4_NL
                    | GgmlType::IQ4_XS
                    | GgmlType::IQ3_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ2_S
                    | GgmlType::IQ2_XS
                    | GgmlType::IQ2_XXS
                    | GgmlType::IQ1_S
                    | GgmlType::IQ1_M
                    | GgmlType::Q1_0
                    | GgmlType::MXFP4
                    | GgmlType::NVFP4
                    | GgmlType::BF16
                    | GgmlType::F16
                    | GgmlType::F32
            ),
        }
    }
}

/// Every tensor of the draft, layer by layer and then the model-level ones,
/// with the shapes `hp` implies.
#[must_use]
pub fn tensors(hp: &Hparams) -> Vec<Tensor> {
    let u = |v: usize| v as u64;
    let embd = u(hp.n_embd);
    let q = u(hp.n_head * hp.head_dim);
    let kv = u(hp.n_head_kv * hp.head_dim);
    let ff = u(hp.n_ff);
    let coeffs = u(hp.conv.coeffs(hp.n_embd));
    let kernel = u(hp.conv.kernel);
    let t = |name: String, dims: Vec<u64>, ty: Ty| Tensor { name, dims, ty };
    let mut out = Vec::new();
    for l in 0..hp.n_layer {
        let b = |what: &str| names::blk(l, what);
        out.extend([
            t(b("attn_norm.weight"), vec![embd], Ty::F32),
            t(b("attn_conv_proj.weight"), vec![embd, coeffs], Ty::Q8_0),
            t(b("attn_conv_base"), vec![embd, kernel, 2], Ty::F32),
            t(b("attn_q.weight"), vec![embd, q], Ty::Q8_0),
            t(b("attn_k.weight"), vec![embd, kv], Ty::Q8_0),
            t(b("attn_v.weight"), vec![embd, kv], Ty::Q8_0),
            t(b("attn_q_norm.weight"), vec![u(hp.head_dim)], Ty::F32),
            t(b("attn_k_norm.weight"), vec![u(hp.head_dim)], Ty::F32),
            t(b("attn_output.weight"), vec![q, embd], Ty::Q8_0),
            t(b("ffn_norm.weight"), vec![embd], Ty::F32),
            t(b("ffn_conv_proj.weight"), vec![embd, coeffs], Ty::Q8_0),
            t(b("ffn_conv_base"), vec![embd, kernel, 2], Ty::F32),
            t(b("ffn_gate.weight"), vec![embd, ff], Ty::Q8_0),
            t(b("ffn_up.weight"), vec![embd, ff], Ty::Q8_0),
            t(b("ffn_down.weight"), vec![ff, embd], Ty::Q8_0),
        ]);
    }
    let rank = u(hp.selector.rank);
    let vocab = u(hp.n_vocab);
    out.extend([
        t(names::fc(), vec![u(hp.fc_in()), embd], Ty::Q8_0),
        t(names::enc_output_norm(), vec![embd], Ty::F32),
        t(names::output_norm(), vec![embd], Ty::F32),
        t(names::selector_hidden(), vec![embd, rank], Ty::Q8_0),
        t(names::selector_predecessor(), vec![rank, vocab], Ty::Q8_0),
        t(names::selector_successor(), vec![rank, vocab], Ty::Q8_0),
    ]);
    out
}

/// Hold `split` to [`tensors`]: every stated tensor present with its shape
/// and type, and no tensor the statement does not name. Each mismatch is an
/// error naming the tensor.
pub fn check(split: &Split, hp: &Hparams) -> Result<(), PlacementError> {
    let stated = tensors(hp);
    for s in &stated {
        let (_, t) = split.find(&s.name).ok_or_else(|| PlacementError::Tensor {
            name: s.name.clone(),
            detail: "is not in the file".to_string(),
        })?;
        if t.dims != s.dims {
            return Err(PlacementError::Tensor {
                name: s.name.clone(),
                detail: format!(
                    "has dims {:?}; the hyperparameters imply {:?}",
                    t.dims, s.dims
                ),
            });
        }
        if !s.ty.takes(t.ty) {
            return Err(PlacementError::Tensor {
                name: s.name.clone(),
                detail: format!("is {:?}; this reader takes {:?}", t.ty, s.ty),
            });
        }
    }
    if let Some((_, t)) = split
        .iter_tensors()
        .find(|(_, t)| !stated.iter().any(|s| s.name == t.name))
    {
        return Err(PlacementError::Tensor {
            name: t.name.clone(),
            detail: "is in the file but not in the DFlash2 statement".to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Conv, FeatureTap, Hparams, Selector, Ty, tensors};
    use gguf::write::{Layout, TensorDecl};
    use gguf::{GgmlType, Split, Value};

    /// A matrix is read from Q8_0 as stored or from any dequantizable GGUF matrix type
    /// (including Meta's Q4_K/BF16 and Unsloth's mixed Q4_K/Q5_K/Q6_K/IQ4 drafts); unsupported
    /// types such as Q4_0, and matrix types for F32 gains, are refused.
    #[test]
    fn matrices_take_meta_s_types() {
        for ty in [
            GgmlType::Q8_0,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::BF16,
            GgmlType::F16,
        ] {
            assert!(Ty::Q8_0.takes(ty), "{ty:?}");
            assert!(!Ty::F32.takes(ty), "a gain of {ty:?}");
        }
        for ty in [GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q8_K] {
            assert!(!Ty::Q8_0.takes(ty), "{ty:?}");
        }
        assert!(Ty::Q8_0.takes(GgmlType::F32));
        assert!(Ty::F32.takes(GgmlType::F32));
    }

    /// Raon-1-mini's draft as its header states it.
    fn raon() -> Hparams {
        Hparams {
            n_layer: 5,
            n_embd: 2560,
            n_ff: 8192,
            n_head: 20,
            n_head_kv: 5,
            head_dim: 128,
            rope_base: 1e7,
            rms_eps: 1e-5,
            causal: false,
            window: 2048,
            n_ctx_train: 262_144,
            block_size: 8,
            conv: Conv {
                kernel: 2,
                group: 16,
            },
            selector: Selector {
                rank: 256,
                top_k: 16,
            },
            target_layers: vec![2, 7, 12, 17, 22],
            target_hidden: 10_240,
            feature_tap: None,
            mask_token: 0,
            n_vocab: 259_840,
        }
    }

    /// The statement reproduces the file's 81 tensors and their dims as the
    /// header lists them.
    #[test]
    fn statement_matches_the_raon_header() {
        let hp = raon();
        let t = tensors(&hp);
        assert_eq!(t.len(), 81);
        let dims = |name: &str| {
            t.iter()
                .find(|x| x.name == name)
                .map(|x| x.dims.clone())
                .unwrap_or_else(|| panic!("{name} not stated"))
        };
        assert_eq!(dims("fc.weight"), vec![51_200, 2560]);
        assert_eq!(dims("blk.0.attn_conv_proj.weight"), vec![2560, 640]);
        assert_eq!(dims("blk.0.attn_conv_base"), vec![2560, 2, 2]);
        assert_eq!(dims("blk.4.attn_k.weight"), vec![2560, 640]);
        assert_eq!(dims("blk.4.attn_output.weight"), vec![2560, 2560]);
        assert_eq!(dims("selector_successor.weight"), vec![256, 259_840]);
        assert_eq!(dims("selector_hidden.weight"), vec![2560, 256]);
        let f32s = t.iter().filter(|x| x.ty == Ty::F32).count();
        assert_eq!(f32s, 5 * 6 + 2);
    }

    /// Each qwen4exp family's drafts read their own rows, and a target of any
    /// other shape has none to guess.
    #[test]
    fn a_qwen4exp_target_names_its_drafts_tap() {
        assert_eq!(
            FeatureTap::of_qwen4exp(40, 2048),
            Some(FeatureTap::AttnInput)
        );
        assert_eq!(
            FeatureTap::of_qwen4exp(48, 2560),
            Some(FeatureTap::LayerInput)
        );
        for other in [(48, 2048), (40, 2560), (4, 2560)] {
            assert_eq!(FeatureTap::of_qwen4exp(other.0, other.1), None, "{other:?}");
        }
    }

    /// The header llama.cpp's converter gives the Qwen3.8-Flash-Next draft
    /// (`incoai/Qwen3.8-Flash-Next-DFlash2`), with `sections` as its M-RoPE
    /// sections where given.
    fn flash_next(sections: Option<[i32; 4]>) -> Split {
        let ints = |v: &[i32]| Value::Array(v.iter().map(|&n| Value::I32(n)).collect());
        let mut kvs: Vec<(&str, Value)> = vec![
            ("general.architecture", Value::String("dflash".into())),
            ("dflash.block_count", Value::U32(5)),
            ("dflash.context_length", Value::U32(262_144)),
            ("dflash.embedding_length", Value::U32(2560)),
            ("dflash.feed_forward_length", Value::U32(7680)),
            ("dflash.attention.head_count", Value::U32(32)),
            ("dflash.attention.head_count_kv", Value::U32(8)),
            ("dflash.rope.freq_base", Value::F32(1e4)),
            ("dflash.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("dflash.attention.key_length", Value::U32(128)),
            ("dflash.attention.value_length", Value::U32(128)),
            ("dflash.block_size", Value::U32(8)),
            ("dflash.conv_kernel_size", Value::U32(2)),
            ("dflash.conv_group_size", Value::U32(16)),
            ("dflash.selector_rank", Value::U32(256)),
            ("dflash.selector_top_k", Value::U32(16)),
            ("dflash.target_layers", ints(&[6, 16, 26, 36, 46])),
            ("dflash.attention.sliding_window", Value::U32(2048)),
            (
                "dflash.attention.sliding_window_pattern",
                Value::Array(vec![Value::Bool(true); 5]),
            ),
            ("dflash.attention.causal", Value::Bool(false)),
            ("dflash.vocab_size", Value::U32(248_320)),
            ("tokenizer.ggml.mask_token_id", Value::U32(248_077)),
        ];
        if let Some(s) = sections {
            kvs.push(("dflash.rope.dimension_sections", ints(&s)));
        }
        let kvs: Vec<(String, Value)> = kvs.into_iter().map(|(k, v)| (k.into(), v)).collect();
        let selector = TensorDecl {
            name: super::SELECTOR.into(),
            dims: vec![2560, 256],
            type_id: GgmlType::F32.as_u32(),
            nbytes: 2560 * 256 * 4,
        };
        let layout = Layout::new(&kvs, vec![selector]).expect("a layout");
        Split::header_only("flash-next-draft.gguf".into(), &layout).expect("a header")
    }

    /// The Flash-Next draft's header reads with the converter's one-axis
    /// sections as it does without the key, and its taps are the stream mean's
    /// layers; a section on a second axis, and sections that do not fill the
    /// head, are refused by the key's name.
    #[test]
    fn one_axis_sections_are_the_plain_rotation() {
        let plain = Hparams::read(&flash_next(None)).expect("no sections");
        assert_eq!(plain.target_layers, [6, 16, 26, 36, 46]);
        assert_eq!(
            (plain.block_size, plain.causal, plain.fc_in()),
            (8, false, 12_800)
        );
        assert_eq!(
            Hparams::read(&flash_next(Some([64, 0, 0, 0]))).expect("one axis"),
            plain
        );
        for bad in [[32, 32, 0, 0], [0, 64, 0, 0], [32, 0, 0, 0]] {
            let e = Hparams::read(&flash_next(Some(bad)))
                .expect_err("another axis")
                .to_string();
            assert!(e.contains("rope.dimension_sections"), "{bad:?}: {e}");
        }
    }

    /// Meta's Muse Glimmer 1.5 draft (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`): a block of 16,
    /// taps at the inputs of layers 2, 14, 26, 38, 50, no `target_hidden_size` (the draft's own
    /// 6656), and the 81 tensors with the dims its header lists.
    #[test]
    fn statement_matches_meta_s_glimmer_header() {
        let hp = Hparams {
            n_embd: 6656,
            n_ff: 19_968,
            n_head: 32,
            n_head_kv: 8,
            rope_base: 5e5,
            n_ctx_train: 1_048_576,
            block_size: 16,
            target_layers: vec![2, 14, 26, 38, 50],
            target_hidden: 6656,
            mask_token: 201_818,
            n_vocab: 202_048,
            ..raon()
        };
        assert_eq!(hp.fc_in(), 33_280);
        let t = tensors(&hp);
        assert_eq!(t.len(), 81);
        let dims = |name: &str| {
            t.iter()
                .find(|x| x.name == name)
                .map(|x| x.dims.clone())
                .unwrap_or_else(|| panic!("{name} not stated"))
        };
        for (name, want) in [
            ("fc.weight", vec![33_280, 6656]),
            ("blk.0.attn_conv_proj.weight", vec![6656, 1664]),
            ("blk.0.attn_conv_base", vec![6656, 2, 2]),
            ("blk.0.attn_q.weight", vec![6656, 4096]),
            ("blk.0.attn_k.weight", vec![6656, 1024]),
            ("blk.0.attn_output.weight", vec![4096, 6656]),
            ("blk.0.ffn_down.weight", vec![19_968, 6656]),
            ("selector_successor.weight", vec![256, 202_048]),
            ("selector_hidden.weight", vec![6656, 256]),
        ] {
            assert_eq!(dims(name), want, "{name}");
        }
    }
}
