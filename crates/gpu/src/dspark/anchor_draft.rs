//! A fused DSpark draft over [`CtxDenseLayers`] whose head is the anchor form of the recurrent
//! Markov head ([`RnnTail::ANCHOR`]), its correction folded through the target's output matrix, by
//! the load or by the file's writer ([`Tables`]): Inkling 2's draft. [`AnchorDraft::load`] reads
//! every weight by its statement name through a [`Bf16Source`], so the forms a draft ships in (a
//! checkpoint folder's BF16, a GGUF's Q8_0 blocks and F32 vectors) build the same body: each matrix
//! lands as Q8_0 rows ([`Bf16Source::q8_rows`]), each vector as f32 ([`Bf16Source::f32s`]).
//!
//! The statement names: `layers.N.dflare_norm.weight` and `markov_head.dflare_norm.weight` (each
//! mix's gain, the layers' in order and the head's last), `norm.weight`, and the head's
//! `markov_head.{markov_w1, rnn_proj}`; of trained tables `fuse_weight` (a row of tap logits per
//! mix) and `markov_head.hidden_out`; of ready ones `layers.N.dflare_mix` and
//! `markov_head.dflare_mix` (a mix's weights each) and `markov_head.markov_w2` with its bias.

use cuda_core::DeviceBuffer;
use runtime::dspark::{DsparkShape, Tables};

use super::ctx_dense::{AnchorEmbed, CtxDenseLayers, CtxSpec};
use super::dense::Bf16Source;
use super::fold::{Folded, fold};
use super::fuse::{check_mix, mix_weights};
use super::head::{HeadTail, HeadWeights, RnnTail};
use super::{DsparkBody, EmbedSource, FuseWeights, HeadSource, TargetHead};
use crate::{DeviceTensor, Gpu, GpuError};

/// What the draft's statement gives the load beyond its tensors.
pub struct AnchorDraft<'a> {
    /// The draft's shape: its taps, block and fused context.
    pub shape: &'a DsparkShape,
    /// The layers' statement.
    pub layers: CtxSpec,
    /// The draft's hidden width (the target's).
    pub hidden: usize,
    /// The recurrent head's rank.
    pub rank: usize,
    /// How the source writes the mixes and the correction.
    pub tables: Tables,
    /// `markov_w1`'s rows: one an id of the target's, padded or not as the file holds it.
    pub w1_rows: usize,
    /// The target's final soft cap, on the head's sum.
    pub softcap: f32,
}

impl AnchorDraft<'_> {
    /// The draft's body on `gpu` from `src`, the block's anchor row from `anchor` and the head's
    /// projection through `output`, the target's matrix in place, as is the fold of trained tables.
    /// Each tensor is refused by name at a shape other than the statement's. Load-time only; blocks.
    pub fn load(
        self,
        gpu: &Gpu,
        src: &dyn Bf16Source,
        anchor: AnchorEmbed,
        output: TargetHead,
    ) -> Result<DsparkBody<CtxDenseLayers>, GpuError> {
        let s = gpu.stream();
        let (n, hidden, rank) = (self.layers.layers, self.hidden, self.rank);
        let eps = self.layers.eps;
        let layers = CtxDenseLayers::load(gpu, src, self.layers, anchor)?;

        let taps = self.shape.taps.len();
        let mix = match self.tables {
            Tables::Trained => mix_weights(&src.f32s("fuse_weight", &[n + 1, taps])?, taps)?,
            Tables::Ready => {
                let mut mix = Vec::with_capacity((n + 1) * taps);
                let layers = (0..n).map(|l| format!("layers.{l}.dflare_mix"));
                for name in layers.chain(["markov_head.dflare_mix".to_owned()]) {
                    let row = src.f32s(&name, &[taps])?;
                    check_mix(&name, &row)?;
                    mix.extend(row);
                }
                mix
            }
        };
        let mut gains = Vec::with_capacity((n + 1) * hidden);
        for l in 0..n {
            gains.extend(src.f32s(&format!("layers.{l}.dflare_norm.weight"), &[hidden])?);
        }
        gains.extend(src.f32s("markov_head.dflare_norm.weight", &[hidden])?);
        let fuse = FuseWeights {
            mix: DeviceBuffer::from_host(s, &mix)?,
            gains: DeviceBuffer::from_host(s, &gains)?,
            eps,
        };

        let folded = match self.tables {
            Tables::Trained => {
                let hidden_out = src.f32s("markov_head.hidden_out.weight", &[hidden, rank])?;
                let hidden_b = src.f32s("markov_head.hidden_out.bias", &[hidden])?;
                fold(gpu, &output, &hidden_out, &hidden_b, hidden, rank)?
            }
            Tables::Ready => {
                let ids = self.shape.vocab.rows();
                let c = src.f32s("markov_head.markov_w2.bias", &[ids])?;
                Folded {
                    w2: src.q8_rows(gpu, "markov_head.markov_w2.weight", ids, rank, &|r| r)?,
                    c: DeviceBuffer::from_host(s, &c)?,
                }
            }
        };
        let joint_in = 2 * rank + 2 * hidden;
        let w1 = src.q8_rows(
            gpu,
            "markov_head.markov_w1.weight",
            self.w1_rows,
            rank,
            &|r| r,
        )?;
        let joint = src.q8_rows(
            gpu,
            "markov_head.rnn_proj.weight",
            3 * rank,
            joint_in,
            &|r| r,
        )?;
        let joint_b = src.f32s("markov_head.rnn_proj.bias", &[3 * rank])?;
        let norm = src.f32s("norm.weight", &[hidden])?;
        let head = HeadWeights {
            norm: DeviceTensor::upload(s, &norm, 1, hidden)?,
            eps,
            source: HeadSource::Target(output),
            tail: HeadTail::MarkovRnn(RnnTail {
                w1,
                w2: folded.w2,
                joint,
                joint_b: DeviceBuffer::from_host(s, &joint_b)?,
                softcap: Some(self.softcap),
                row: RnnTail::ANCHOR,
                c: Some(folded.c),
            }),
        };
        DsparkBody::fused(gpu, self.shape, layers, fuse, head, EmbedSource::Target)
    }
}
