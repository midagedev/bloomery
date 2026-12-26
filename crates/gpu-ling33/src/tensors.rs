//! Each layer's mixer, bound at load to the file's types, and what the load moves before it binds: the
//! rows the file keeps in llama.cpp's rope order ([`rows::move_of`]), the decay's rate of the file's sign,
//! and the index key and its gate joined into one weight. A type with no launch is refused by name before
//! any step. The feed-forward tensors are the routed block's own ([`crate::ffn::Routed`]).

use bloomery_gpu::GpuError;
use bloomery_gpu::arch::hybrid::Site;
use bloomery_gpu::arch::latent_roped::{RopedDims, RopedNames, RopedSites};
use bloomery_gpu::linear::kda_sites::{self, KdaNames, KdaSites, Rank};
use bloomery_gpu::linear::mixer_kda::{KdaDecay, KdaDims, KdaFile, KdaRule};
use bloomery_gpu::site::{SiteTy, vector};
use bloomery_gpu::weights::{DevWeight, TensorPart, Weights};
use cuda_core::CudaStream;
use gguf::{GgmlType, Gguf, Split, TensorInfo};
use model::arch::ling33::hparams::{Hparams, Kind};
use model::arch::ling33::names;
use model::arch::ling33::rows::{self, Unit};
use model::arch::names::blk;
use models::KdaGate;

use crate::index::INDEX_ROW;

const WHAT: &str = "ling33 tensors";

/// The latent layers' stems a load moves the rows or the values of.
const MOVED: [&str; 7] = [
    "attn_q_b.weight",
    "attn_kv_a_mqa.weight",
    "indexer.attn_q_b.weight",
    "indexer.attn_k.weight",
    "indexer_compressor_gate.weight",
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
];
/// The position table's stem, whose name ends as the file spells it.
const APE: &str = "indexer_compressor_ape.weight";

/// A latent layer's indexer.
pub(crate) struct Idx {
    /// The index queries, from the normed query latent.
    pub q_b: Site,
    /// The index key's rows, then its gate's, from the normed input: one f32 weight of the two.
    pub key: Site,
    /// The index heads' weights, from the normed input.
    pub proj: Site,
    pub k_norm: String,
    pub k_norm_bias: String,
    pub ape: String,
}

/// A layer's mixer.
pub(crate) enum Mixer {
    Kda(Box<KdaSites>),
    Csa(Box<(RopedSites, Idx)>),
}

/// The delta layers' widths and rule: a decay of σ over the file's bound, no write gate.
pub(crate) fn kda_dims(hp: &Hparams) -> Result<KdaDims, GpuError> {
    let file = KdaFile {
        embd: hp.n_embd,
        heads: hp.n_head,
        head_dim: hp.kda.head_dim,
        conv_taps: hp.kda.conv,
        rms_eps: hp.rms_eps,
    };
    let decay = match hp.gate {
        KdaGate::Sigmoid { lower_bound } => KdaDecay::Sigmoid { lower_bound },
        KdaGate::Softplus => KdaDecay::Softplus,
    };
    KdaDims::of_file(
        WHAT,
        file,
        KdaRule {
            decay,
            beta_scale: 1.0,
            write_gate: false,
        },
    )
}

/// Delta layer `l`'s tensors as the file names them: one full-rank projection each for the decay and the
/// output gate.
fn kda_names(l: usize) -> KdaNames {
    KdaNames {
        layer: l,
        norm: names::attn_norm(l),
        qkv: [names::attn_q(l), names::attn_k(l), names::attn_v(l)],
        conv: ['q', 'k', 'v'].map(|p| names::ssm_conv1d(l, p)),
        forget: Rank::Full(names::ssm_f_a(l)),
        gate: Rank::Full(names::ssm_g_a(l)),
        beta: names::ssm_beta(l),
        dt_bias: names::ssm_dt_bias(l),
        a: names::ssm_a(l),
        sign: rows::RATE,
        gate_norm: names::ssm_norm(l),
        out: names::attn_output(l),
    }
}

/// The name of layer `l`'s joined index key and gate.
fn index_key(l: usize) -> String {
    format!("derived.blk.{l}.indexer.key_and_gate")
}

/// The weights the launches read that the file holds in another order, sign or number of tensors, made
/// in the place of the ones the load just read ([module doc](self)). Load-time only.
pub(crate) fn derive(
    stream: &CudaStream,
    file: &Split,
    hp: &Hparams,
    layers: impl IntoIterator<Item = usize>,
    w: &mut Weights,
) -> Result<(), GpuError> {
    for l in layers {
        match hp.kind(l) {
            Kind::Kda => {
                kda_sites::derive(WHAT, (stream, file), w, &kda_names(l), hp.n_head)?;
            }
            Kind::Csa => {
                let moved = MOVED
                    .iter()
                    .chain([&APE])
                    .map(|stem| moved(file, hp, (l, stem)))
                    .collect::<Result<Vec<_>, GpuError>>()?;
                let parts: Vec<_> = moved
                    .iter()
                    .map(|(info, bytes)| TensorPart {
                        info: info.clone(),
                        spans: vec![bytes.as_slice()],
                        scale: None,
                    })
                    .collect();
                w.replace_parts(stream, &parts)?;
                let (key, gate) = (names::indexer_attn_k(l), names::indexer_compressor_gate(l));
                w.join_rows(stream, &[&key, &gate], index_key(l))?;
            }
        }
    }
    Ok(())
}

/// Layer `l`'s tensor of `stem` as the kernels read it. A stem no move covers is a refusal by name: a
/// tensor read as it stands is one whose rope turns the wrong values.
fn moved(
    file: &Split,
    hp: &Hparams,
    (l, stem): (usize, &str),
) -> Result<(TensorInfo, Vec<u8>), GpuError> {
    let name = blk(l, stem);
    let bad = |detail: String| GpuError::shape(WHAT, format!("{name}: {detail}"));
    let (shard, t) = file_tensor(file, &name)?;
    let (unit, mv) =
        rows::move_of(hp, stem).ok_or_else(|| bad("no move of its rows is known".to_owned()))?;
    let bytes = shard.data(t)?;
    let size = match unit {
        Unit::Row => {
            let rows: u64 = t.dims[1..].iter().product();
            bytes.len() / rows as usize
        }
        Unit::Value if t.ty == GgmlType::F32 => size_of::<f32>(),
        Unit::Value => {
            return Err(bad(format!(
                "values of type {} do not move one by one; the indexer's are F32",
                t.ty
            )));
        }
    };
    Ok((t.clone(), mv.apply(bytes, size)))
}

impl Mixer {
    /// Layer `l`'s mixer in `file`, resident in `w`, after [`derive`].
    pub(crate) fn of(
        at: (&Split, &Weights),
        hp: &Hparams,
        (roped, kda): (&RopedDims, &KdaDims),
        l: usize,
    ) -> Result<Mixer, GpuError> {
        if hp.kind(l) == Kind::Kda {
            let sites = KdaSites::load(WHAT, at, &kda_names(l), kda, SiteTy::ALL)?;
            return Ok(Mixer::Kda(Box::new(sites)));
        }
        let names = RopedNames {
            attn_norm: names::attn_norm(l),
            q_a: names::attn_q_a(l),
            q_a_norm: names::attn_q_a_norm(l),
            q_b: names::attn_q_b(l),
            kv_a: names::attn_kv_a_mqa(l),
            kv_a_norm: names::attn_kv_a_norm(l),
            k_b: names::attn_k_b(l),
            v_b: names::attn_v_b(l),
            out: names::attn_output(l),
            gate: Some(names::attn_gate(l)),
        };
        let sites = RopedSites::load(WHAT, at, names, roped)?;
        Ok(Mixer::Csa(Box::new((sites, Idx::of(at, hp, l)?))))
    }

    /// Every site the mixer launches, for the load's activation forms.
    pub(crate) fn sites(&self) -> Vec<&Site> {
        match self {
            Mixer::Kda(k) => k.sites().collect(),
            Mixer::Csa(c) => {
                let (a, idx) = &**c;
                a.sites().chain([&idx.q_b, &idx.key, &idx.proj]).collect()
            }
        }
    }
}

impl Idx {
    fn of((file, w): (&Split, &Weights), hp: &Hparams, l: usize) -> Result<Idx, GpuError> {
        let ix = &hp.indexer;
        let site = |name: String, rows: usize, k: usize| {
            Site::of_file((file, w), WHAT, name, (rows, k), &[SiteTy::F32])
        };
        let joined = index_key(l);
        match w.resident(WHAT, &joined)? {
            DevWeight::F32 { w: held, k } if held.rows() == INDEX_ROW && *k == hp.n_embd => {}
            _ => {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{joined} is not {INDEX_ROW} f32 rows of {} values",
                        hp.n_embd
                    ),
                ));
            }
        }
        Ok(Idx {
            q_b: site(names::indexer_attn_q_b(l), ix.heads * ix.d, hp.mla.q_lora)?,
            key: Site::new(joined, SiteTy::F32, hp.n_embd),
            proj: site(names::indexer_proj(l), ix.heads, hp.n_embd)?,
            k_norm: vector(w, WHAT, names::indexer_k_norm(l), ix.d)?,
            k_norm_bias: vector(w, WHAT, names::indexer_k_norm_bias(l), ix.d)?,
            ape: names::indexer_compressor_ape(l),
        })
    }
}

/// The file tensor `name` and the shard that holds it.
fn file_tensor<'f>(file: &'f Split, name: &str) -> Result<(&'f Gguf, &'f TensorInfo), GpuError> {
    file.find(name)
        .and_then(|(s, t)| Some((file.shard(s)?, t)))
        .ok_or_else(|| GpuError::shape(WHAT, format!("{name} is not in the model file")))
}
