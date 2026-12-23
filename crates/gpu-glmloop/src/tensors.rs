//! Each stored layer's attention tensors and the loop's gates, bound at load to the file's types: a
//! projection is a [`Site`] of the common tables, a vector the name of a resident f32 tensor. A type
//! with no launch is refused by name before any step. The feed-forward tensors are the routed
//! block's own ([`crate::ffn::Routed`]).

use bloomery_gpu::GpuError;
use bloomery_gpu::arch::hybrid::Site;
use bloomery_gpu::site::{SiteTy, vector};
use bloomery_gpu::weights::{DevWeight, Weights};
use gguf::Split;
use gguf::quant::GgmlType;
use model::arch::glm_loop::hparams::Hparams;
use model::arch::glm_loop::names as stems;
use model::arch::names::blk;

const WHAT: &str = "glm_loop tensors";

/// A layer's own indexer.
pub(crate) struct Idx {
    /// The index queries, from the normed query latent.
    pub q_b: Site,
    /// The index key, from the normed input.
    pub k: Site,
    pub k_norm_w: String,
    pub k_norm_b: String,
    /// The index heads' weights, from the normed input.
    pub proj: Site,
}

/// A stored layer's attention.
pub(crate) struct Layer {
    pub attn_norm: String,
    pub q_a: Site,
    pub q_a_norm: String,
    pub q_b: Site,
    pub kv_a: Site,
    pub kv_a_norm: String,
    /// The per-head absorption into the latent and the per-head values out of it, both Q8_0 planes.
    pub k_b: String,
    pub v_b: String,
    pub o: Site,
    /// `None` on a layer that reads another's list.
    pub idx: Option<Idx>,
}

/// A walk's damp gate: its resident row and its bias.
pub(crate) struct Gate {
    pub w: String,
    pub b: f32,
}

impl Layer {
    /// Every site the layer launches, for the load's activation forms.
    pub(crate) fn sites(&self) -> impl Iterator<Item = &Site> {
        [&self.q_a, &self.q_b, &self.kv_a, &self.o]
            .into_iter()
            .chain(
                self.idx
                    .iter()
                    .flat_map(|idx| [&idx.q_b, &idx.k, &idx.proj]),
            )
    }

    /// Stored layer `l` of `file`, resident in `w`.
    pub(crate) fn of(
        (file, w): (&Split, &Weights),
        hp: &Hparams,
        l: usize,
    ) -> Result<Layer, GpuError> {
        let (hidden, heads, latent) = (hp.n_embd, hp.n_head, hp.kv_lora);
        let site = |stem: &str, rows: usize, k: usize| {
            Site::of_file((file, w), WHAT, blk(l, stem), (rows, k), SiteTy::ALL)
        };
        let vec_name = |stem: &str, len: usize| vector(w, WHAT, blk(l, stem), len);
        let planes = |stem: &str, rows: usize, k: usize| {
            let name = blk(l, stem);
            match w.resident(WHAT, &name)? {
                DevWeight::Q8_0 { d, .. } if d.rows() == rows && d.cols() * 32 == k => Ok(name),
                _ => Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{name} is not a Q8_0 weight of {rows} rows of {k} values, which the \
                         per-head projection reads"
                    ),
                )),
            }
        };
        let idx = if hp.runs_indexer(l) {
            let d = hp.indexer_d;
            Some(Idx {
                q_b: site(stems::INDEXER_ATTN_Q_B, hp.indexer_heads * d, hp.q_lora)?,
                k: site(stems::INDEXER_ATTN_K, d, hidden)?,
                k_norm_w: vec_name(stems::INDEXER_K_NORM_W, d)?,
                k_norm_b: vec_name(stems::INDEXER_K_NORM_B, d)?,
                proj: site(stems::INDEXER_PROJ, hp.indexer_heads, hidden)?,
            })
        } else {
            None
        };
        Ok(Layer {
            attn_norm: vec_name(stems::ATTN_NORM, hidden)?,
            q_a: site(stems::ATTN_Q_A, hp.q_lora, hidden)?,
            q_a_norm: vec_name(stems::ATTN_Q_A_NORM, hp.q_lora)?,
            q_b: site(stems::ATTN_Q_B, heads * hp.head_k, hp.q_lora)?,
            kv_a: site(stems::ATTN_KV_A_MQA, latent + hp.rope_dims, hidden)?,
            kv_a_norm: vec_name(stems::ATTN_KV_A_NORM, latent)?,
            k_b: planes(stems::ATTN_K_B, heads * latent, hp.head_k - hp.rope_dims)?,
            v_b: planes(stems::ATTN_V_B, heads * hp.head_v, latent)?,
            o: site(stems::ATTN_OUTPUT, hidden, heads * hp.head_v)?,
            idx,
        })
    }
}

impl Gate {
    /// The gate of walk `cycle` over rows of `hidden` values.
    pub(crate) fn of(
        (file, w): (&Split, &Weights),
        hidden: usize,
        cycle: usize,
    ) -> Result<Gate, GpuError> {
        Ok(Gate {
            w: vector(w, WHAT, stems::loop_gate(cycle), hidden)?,
            b: file_scalar(file, &stems::loop_gate_bias(cycle))?,
        })
    }
}

/// The one f32 value of the file tensor `name`.
fn file_scalar(file: &Split, name: &str) -> Result<f32, GpuError> {
    let (shard, t) = file
        .find(name)
        .and_then(|(s, t)| Some((file.shard(s)?, t)))
        .ok_or_else(|| GpuError::shape(WHAT, format!("{name} is not in the model file")))?;
    let bytes = shard.data(t)?;
    match <[u8; 4]>::try_from(bytes) {
        Ok(v) if t.ty == GgmlType::F32 => Ok(f32::from_le_bytes(v)),
        _ => Err(GpuError::shape(
            WHAT,
            format!("{name} is {} of {:?}, not one F32 value", t.ty, t.dims),
        )),
    }
}
