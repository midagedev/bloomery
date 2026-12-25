//! Hy4.1-flash's DFly2.1 draft beside its target: the released file's tensors
//! ([`hf::dspark::hy4`]) on the common latent draft ([`LatentDraft`]) with the correction head
//! ([`bloomery_gpu::dspark::correction`]), the body as its target ([`Tapped`]), and the drafted
//! loop's side of it ([`Dfly`] as a [`Draft`]).
//!
//! What is the file's own here: a draft layer `i` reads target layer `layers[i]`'s cache and lists;
//! `kv_b_proj` holds a head's key rows and then its value rows, the key part turned for the query
//! ([`turned`]); the fused row is `eh_proj · [enorm(E(last)) | hnorm(output_norm(hidden))]` under a
//! gate each for rows 0, 1 and 2; `gate_proj` and `up_proj` of the correction read `[hidden |
//! embedding]`, split by column so the hidden half runs once a block. The matrices are NVFP4 on the
//! card (the per-head halves of `kv_b_proj`, the fusion's and the correction's `down_proj` Q8_0),
//! quantized at load from the file's BF16. So is the target's output matrix, which the draft holds
//! once more at four bits: a block reads it whole, 1.0 ms of a DGX Spark's 4.7 ms block against
//! 1.9 ms in the target's own MXFP8 planes [measured 2026-12-24].
//!
//! A round proposes up to seven ids with a confidence each, so the width a round verifies is
//! [`runtime::width::Choosing`]'s, as for the other block drafts that state one. The draft holds no
//! state between rounds: its block's cache rows lie past the target's position, where the target's
//! next pass writes.

use bloomery_gpu::dspark::correction::{CorrectionTail, EmbedRow, EmbedRows};
use bloomery_gpu::dspark::dense::Bf16Source;
use bloomery_gpu::dspark::head::{HeadTail, HeadWeights};
use bloomery_gpu::dspark::latent_draft::{
    BlockTarget, LATENT, LatentDims, LatentDraft, LatentFuse, LatentLayer, ROPE, Seat,
};
use bloomery_gpu::dspark::w4a16::{Nv4Owned, Nv4Rows, RowInto};
use bloomery_gpu::dspark::{HeadSource, Q8Rows, Submit};
use bloomery_gpu::model::{ChainBody, refuse_reserve_past};
use bloomery_gpu::{DeviceTensor, Gpu, GpuError};
use cuda_core::DeviceBuffer;
use hf::dspark::hy4::{self, FUSE_ROWS, PREFIX};
use runtime::{Draft, TapNeed, Verify};

use crate::body::Body;

const WHAT: &str = "Hy4 DFly2.1 draft";

/// The confidence head's projection.
const CONF: &str = "confidence_head.proj";

/// The ids one block proposes.
pub const WIDTH: usize = 7;

/// The draft's working buffers, the kernel modules and the captured graphs on the card. The widest
/// buffer is the attention's partials, 36.8 MB at the released widths: 224 query rows by 80 segments
/// by 514 values; the head's four stages of seven rows over the vocabulary are 13.5 MB more
/// [derived]. A load whose buffers pass [`SCRATCH_BUFFERS`] is refused by name; the last quarter is
/// the rest's [assumed].
pub const SCRATCH_ALLOWANCE: u64 = 96 << 20;

/// The share of [`SCRATCH_ALLOWANCE`] the draft's buffers may take ([`LatentDraft::scratch_bytes`]).
pub const SCRATCH_BUFFERS: u64 = SCRATCH_ALLOWANCE / 4 * 3;

/// The target's side of a load.
pub struct TargetSide<'a> {
    /// Its output matrix: `(rows, values a row, a row's reader)`.
    pub head: (usize, usize, &'a RowInto<'a>),
    /// Its output norm's gain and epsilon.
    pub norm: (&'a [f32], f32),
    /// Its embedding rows.
    pub embed: &'a EmbedRow<'a>,
}

/// The draft on the card.
pub struct Dfly {
    net: LatentDraft,
    /// The target layer each draft layer reads.
    layers: Vec<usize>,
    /// How a block is submitted: replayed, outside a gate.
    pub submit: Submit,
}

/// The widths of `d`, refused by name when the latent draft has no launch for them.
pub fn dims(d: &hy4::Draft) -> Result<LatentDims, GpuError> {
    if (d.latent, d.rope, d.rows) != (LATENT, ROPE, WIDTH) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "cache rows of {} + {} values and a block of {}; the draft runs {LATENT} + {ROPE} \
                 and {WIDTH}",
                d.latent, d.rope, d.rows
            ),
        ));
    }
    Ok(LatentDims {
        layers: d.layers.len(),
        hidden: d.hidden,
        eps: d.eps,
        q_lora: d.q_lora,
        heads: d.heads,
        nope: d.nope,
        head_v: d.head_v,
        ff: d.ff,
        rows: d.rows,
        fuse_rows: FUSE_ROWS,
        top_k: d.top_k,
        rope_base: d.rope_base,
        mask_id: d.mask_id,
    })
}

/// The draft's weight bytes: on the card, and in host memory the card reads (the correction's
/// embedding rows) [derived].
#[must_use]
pub fn weight_bytes(d: &hy4::Draft, dims: &LatentDims) -> (u64, u64) {
    let nv4 = 4 * d.inter * d.hidden + d.vocab * (d.rank + d.hidden);
    let f32s = d.hidden + d.rows + d.hidden + d.rank;
    (
        dims.weight_bytes() + (nv4 / 16 * 9 + d.rank * d.inter / 32 * 34 + 4 * f32s) as u64,
        (2 * d.vocab * d.hidden) as u64,
    )
}

impl Dfly {
    /// [`Dfly::new`] beside the loaded target itself: the output matrix, the output norm and the
    /// embedding rows of `body`'s file.
    pub fn beside(
        (gpu, body): (&Gpu, &Body),
        d: &hy4::Draft,
        src: &dyn Bf16Source,
    ) -> Result<Dfly, GpuError> {
        let (rows, k, row) = body.output_rows()?;
        let gain = body.output_gain()?;
        let side = TargetSide {
            head: (rows, k, &*row),
            norm: (&gain, ChainBody::head_eps(body)),
            embed: &body.embedding(),
        };
        Dfly::new(gpu, d, src, side)
    }

    /// The target layer each draft layer reads.
    #[must_use]
    pub fn layers(&self) -> &[usize] {
        &self.layers
    }

    /// The draft `d` states over `src`'s tensors, beside `target`. A tensor the file lacks or holds
    /// at another shape is refused by name. The output matrix goes first: what its packing holds on
    /// the host, twice its four-bit rows (0.42 GB at the released widths [derived]), is given back
    /// before the embedding rows (0.74 GB) take the host reserve of [`weight_bytes`]. Load-time only.
    pub fn new(
        gpu: &Gpu,
        d: &hy4::Draft,
        src: &dyn Bf16Source,
        target: TargetSide<'_>,
    ) -> Result<Dfly, GpuError> {
        let dims = dims(d)?;
        let r = Reader { gpu, d, src };
        let own = own_head(gpu, d, target.head)?;
        let layers = (0..d.layers.len())
            .map(|i| r.layer(i))
            .collect::<Result<Vec<_>, _>>()?;
        let mut mask = vec![0f32; d.hidden];
        (target.embed)(d.mask_id, &mut mask)?;
        let head = HeadWeights {
            norm: r.tensor("final_norm.weight", &[d.hidden], (1, d.hidden))?,
            eps: d.eps,
            tail: HeadTail::Correction(Box::new(r.correction(target.embed)?)),
            source: HeadSource::Own4(own),
        };
        let net = LatentDraft::new(gpu, dims, layers, r.fuse(target.norm)?, head, &mask)?;
        refuse_reserve_past(
            WHAT,
            "block buffers",
            SCRATCH_BUFFERS,
            net.scratch_bytes(),
            "a block's rows of every stage",
        )?;
        Ok(Dfly {
            net,
            layers: d.layers.clone(),
            submit: Submit::Graph,
        })
    }

    /// The layers and the head, for a gate's stages.
    #[must_use]
    pub fn net(&self) -> &LatentDraft {
        &self.net
    }

    /// The same, to arm its taps.
    pub fn net_mut(&mut self) -> &mut LatentDraft {
        &mut self.net
    }

    /// Propose `out.len()` ids after `last` and as many confidences ([`LatentDraft::propose`]).
    pub fn block(
        &mut self,
        gpu: &Gpu,
        t: &mut (impl BlockTarget + ?Sized),
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<(), GpuError> {
        self.net.propose(gpu, t, last, (out, p), self.submit)
    }
}

/// The target's output matrix as the draft's own NVFP4 rows; of another shape than the draft's rows
/// and vocabulary, refused by name.
fn own_head(
    gpu: &Gpu,
    d: &hy4::Draft,
    (rows, k, row): (usize, usize, &RowInto<'_>),
) -> Result<Nv4Rows, GpuError> {
    if (rows, k) != (d.vocab, d.hidden) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "an output matrix of {rows} rows of {k} values; the draft's logits are {} rows of {}",
                d.vocab, d.hidden
            ),
        ));
    }
    let packed = Nv4Rows::pack(&Nv4Owned::from_rows(rows, k, row)?.matrix()?, &|r| r)?;
    Nv4Rows::upload(gpu.stream(), &packed)
}

/// The file's tensors at the draft's widths.
struct Reader<'a> {
    gpu: &'a Gpu,
    d: &'a hy4::Draft,
    src: &'a dyn Bf16Source,
}

impl Reader<'_> {
    /// Tensor `name` under the draft's prefix as f32 on the card.
    fn row(&self, name: &str, shape: &[usize]) -> Result<DeviceBuffer<f32>, GpuError> {
        let v = self.src.f32s(&format!("{PREFIX}{name}"), shape)?;
        Ok(DeviceBuffer::from_host(self.gpu.stream(), &v)?)
    }

    /// The same as `rows` rows of `cols` values.
    fn tensor(
        &self,
        name: &str,
        shape: &[usize],
        (rows, cols): (usize, usize),
    ) -> Result<DeviceTensor<f32>, GpuError> {
        let v = self.src.f32s(&format!("{PREFIX}{name}"), shape)?;
        DeviceTensor::upload(self.gpu.stream(), &v, rows, cols)
    }

    /// Tensor `name` as its bits, `rows` rows of `k` values.
    fn bits(&self, name: &str, rows: usize, k: usize) -> Result<&[u16], GpuError> {
        let name = format!("{PREFIX}{name}");
        let (bits, shape) = self.src.bf16(&name)?;
        if shape != [rows, k] || bits.len() != rows * k {
            return Err(GpuError::shape(
                WHAT,
                format!("{name} is {shape:?}; the load reads {:?}", [rows, k]),
            ));
        }
        Ok(bits)
    }

    fn q8(&self, bits: &[u16], rows: usize, k: usize) -> Result<Q8Rows, GpuError> {
        Q8Rows::from_bf16(self.gpu, bits, rows, k, &|r| r)
    }

    fn nv4(&self, bits: &[u16], rows: usize, k: usize) -> Result<Nv4Rows, GpuError> {
        let m = Nv4Owned::from_bf16(bits, rows, k)?;
        Nv4Rows::upload(self.gpu.stream(), &Nv4Rows::pack(&m.matrix()?, &|r| r)?)
    }

    fn matrix(&self, name: &str, rows: usize, k: usize) -> Result<Q8Rows, GpuError> {
        self.q8(self.bits(name, rows, k)?, rows, k)
    }

    fn layer(&self, i: usize) -> Result<LatentLayer, GpuError> {
        let d = self.d;
        let (h, vals) = (d.hidden, d.heads * d.head_v);
        let row = |name: &str, n: usize| self.row(&format!("{i}.{name}"), &[n]);
        let at = |name: &str| format!("{i}.{name}.weight");
        let nv4 =
            |name: &str, rows, k| Nv4Owned::from_bf16(self.bits(&at(name), rows, k)?, rows, k);
        let kv_b = self.bits(
            &format!("{i}.self_attn.kv_b_proj.weight"),
            d.heads * (d.nope + d.head_v),
            LATENT,
        )?;
        let (k_b, v_b) = turned(kv_b, d.heads, d.nope, d.head_v);
        let q_a = nv4("self_attn.q_a_proj", d.q_lora, h)?;
        let kv_a = nv4("self_attn.kv_a_proj_with_mqa", LATENT + ROPE, h)?;
        let (gate, up) = (nv4("mlp.gate_proj", d.ff, h)?, nv4("mlp.up_proj", d.ff, h)?);
        let mat = |name: &str, rows, k| self.nv4(self.bits(&at(name), rows, k)?, rows, k);
        let s = self.gpu.stream();
        Ok(LatentLayer {
            attn_norm: row("input_layernorm.weight", h)?,
            qkv_a: Nv4Rows::upload(
                s,
                &Nv4Rows::pack_stack((&q_a.matrix()?, &|r| r), &kv_a.matrix()?)?,
            )?,
            q_a_norm: row("self_attn.q_a_layernorm.weight", d.q_lora)?,
            q_b: mat("self_attn.q_b_proj", d.heads * (d.nope + ROPE), d.q_lora)?,
            kv_a_norm: row("self_attn.kv_a_layernorm.weight", LATENT)?,
            k_b: self.q8(&k_b, d.heads * LATENT, d.nope)?,
            v_b: self.q8(&v_b, vals, LATENT)?,
            sinks: row("self_attn.learnable_sink_param", d.heads)?,
            gate: mat("self_attn.linear_gate", vals, h)?,
            out: mat("self_attn.o_proj", h, vals)?,
            out_norm: row("self_attn.post_proj_norm.weight", h)?,
            ff_norm: row("post_attention_layernorm.weight", h)?,
            ff_gu: Nv4Rows::upload(s, &Nv4Rows::pack_pair(&gate.matrix()?, &up.matrix()?)?)?,
            ff_down: mat("mlp.down_proj", h, d.ff)?,
        })
    }

    fn fuse(&self, (gain, eps): (&[f32], f32)) -> Result<LatentFuse, GpuError> {
        let h = self.d.hidden;
        let eh = self.bits("mtp_fusion.eh_proj.weight", h, 2 * h)?;
        let mut gates = Vec::with_capacity(FUSE_ROWS * h);
        for name in ["gate", "gate1", "gate2"] {
            let name = format!("{PREFIX}mtp_fusion.{name}");
            gates.extend(self.src.f32s(&name, &[h])?);
        }
        let s = self.gpu.stream();
        Ok(LatentFuse {
            target_norm: DeviceBuffer::from_host(s, gain)?,
            target_eps: eps,
            embed_norm: self.row("mtp_fusion.enorm.weight", &[h])?,
            hidden_norm: self.row("mtp_fusion.hnorm.weight", &[h])?,
            proj_e: self.q8(&columns(eh, 2 * h, 0..h), h, h)?,
            proj_h: self.q8(&columns(eh, 2 * h, h..2 * h), h, h)?,
            gates: DeviceBuffer::from_host(s, &gates)?,
        })
    }

    fn correction(&self, embed: &EmbedRow<'_>) -> Result<CorrectionTail, GpuError> {
        let d = self.d;
        let h = d.hidden;
        let at = |name: &str| format!("logit_correction.{name}");
        let gate = self.bits(&at("gate_proj.weight"), d.inter, 2 * h)?;
        let up = self.bits(&at("up_proj.weight"), d.inter, 2 * h)?;
        let half = |cols: std::ops::Range<usize>| {
            let mut v = columns(gate, 2 * h, cols.clone());
            v.extend(columns(up, 2 * h, cols));
            self.nv4(&v, 2 * d.inter, h)
        };
        let e_gain = self
            .src
            .f32s(&format!("{PREFIX}{}", at("embed_norm.weight")), &[h])?;
        Ok(CorrectionTail {
            hidden_norm: self.row(&at("hidden_norm.weight"), &[h])?,
            eps: d.eps,
            gu_h: half(0..h)?,
            gu_e: half(h..2 * h)?,
            down: self.matrix(&at("down_proj.weight"), d.rank, d.inter)?,
            out: self.nv4(
                self.bits(&at("out_proj.weight"), d.vocab, d.rank)?,
                d.vocab,
                d.rank,
            )?,
            slot_scale: self.row(&at("slot_scale"), &[d.rows])?,
            embed: EmbedRows::new(self.gpu.context(), (d.vocab, h), (&e_gain, d.eps), embed)?,
            conf: self.tensor(&format!("{CONF}.weight"), &[1, h + d.rank], (1, h + d.rank))?,
            conf_b: self.src.f32s(&format!("{PREFIX}{CONF}.bias"), &[1])?[0],
        })
    }
}

/// Columns `cols` of `bits`, rows of `k` values.
fn columns(bits: &[u16], k: usize, cols: std::ops::Range<usize>) -> Vec<u16> {
    bits.chunks_exact(k)
        .flat_map(|r| &r[cols.clone()])
        .copied()
        .collect()
}

/// `kv_b_proj`'s two parts, a head's `nope` key rows and then its `head_v` value rows of [`LATENT`]
/// values: the key part turned, [`LATENT`] rows of `nope` values a head (the query's latent is
/// `Kᵀ · q`), and the value rows as they stand.
fn turned(kv_b: &[u16], heads: usize, nope: usize, head_v: usize) -> (Vec<u16>, Vec<u16>) {
    let mut k = vec![0u16; heads * LATENT * nope];
    let mut v = Vec::with_capacity(heads * head_v * LATENT);
    let head = (nope + head_v) * LATENT;
    for (src, dst) in kv_b
        .chunks_exact(head)
        .zip(k.chunks_exact_mut(LATENT * nope))
    {
        let (key, value) = src.split_at(nope * LATENT);
        for (r, row) in key.as_chunks::<LATENT>().0.iter().enumerate() {
            for (l, &x) in row.iter().enumerate() {
                dst[l * nope + r] = x;
            }
        }
        v.extend_from_slice(value);
    }
    (k, v)
}

/// The body as a block's target: its draft tap ([`crate::draft_tap`]) with draft layer `i` over
/// target layer `layers[i]`.
pub struct Tapped<'a> {
    body: &'a mut Body,
    layers: &'a [usize],
}

impl<'a> Tapped<'a> {
    #[must_use]
    pub fn new(body: &'a mut Body, layers: &'a [usize]) -> Tapped<'a> {
        Tapped { body, layers }
    }

    fn layer(&self, i: usize) -> Result<usize, GpuError> {
        self.layers.get(i).copied().ok_or_else(|| {
            GpuError::shape(WHAT, format!("draft layer {i} of {}", self.layers.len()))
        })
    }
}

impl BlockTarget for Tapped<'_> {
    fn selected(&self, i: usize) -> Result<(&DeviceBuffer<u32>, &DeviceBuffer<u32>), GpuError> {
        let s = self.body.draft_selected(self.layer(i)?)?;
        Ok((s.list, s.counts))
    }

    fn cache(&self, i: usize) -> Result<&DeviceTensor<u16>, GpuError> {
        Ok(self.body.draft_kv(self.layer(i)?)?.cache)
    }

    fn cache_mut(&mut self, i: usize) -> Result<&mut DeviceTensor<u16>, GpuError> {
        let l = self.layer(i)?;
        Ok(self.body.draft_kv_mut(l)?)
    }

    fn hidden(&self) -> Result<&DeviceBuffer<f32>, GpuError> {
        self.body.draft_hidden()
    }

    /// The body turns every row by its own place in the store: a file whose rows an image folds
    /// takes no image here, so the two are one.
    fn seat(&self) -> Result<Seat, GpuError> {
        let pos = self.body.held();
        Ok(Seat {
            pos,
            turn: pos,
            row: self.body.draft_last()?.anchor(),
        })
    }

    fn fit(&mut self, rows: usize) -> Result<(), GpuError> {
        self.body.draft_fit(rows)
    }

    fn embed(&self, id: u32, out: &mut [f32]) -> Result<(), GpuError> {
        self.body.embed_into(id, out)
    }
}

/// A drafted loop's target the draft reads: its body's cache, lists and rows ([`BlockTarget`]) on
/// its own card.
pub trait DflyTarget: Verify {
    /// Run `f` over the card and the body's side of a block whose layer `i` reads target layer
    /// `layers[i]`.
    fn with_block<R>(
        &mut self,
        layers: &[usize],
        f: impl FnOnce(&Gpu, &mut dyn BlockTarget) -> Result<R, GpuError>,
    ) -> Result<R, Self::Error>;
}

impl<T: DflyTarget> Draft<T> for Dfly {
    const WIDTH: usize = WIDTH;
    /// The target's own tap holds what a block reads.
    const TAPS: TapNeed = TapNeed::None;

    fn begin(&mut self, _t: &T, _prompt: &[u32], _first: u32) -> Result<(), T::Error> {
        Ok(())
    }

    fn propose(&mut self, t: &mut T, last: u32, out: &mut [u32]) -> Result<usize, T::Error> {
        self.propose_p(t, last, out, &mut [])
    }

    fn propose_p(
        &mut self,
        t: &mut T,
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, T::Error> {
        let n = out.len().min(WIDTH);
        let conf = p.len().min(n);
        let Dfly {
            net,
            layers,
            submit,
        } = self;
        t.with_block(layers, |gpu, side| {
            net.propose(gpu, side, last, (&mut out[..n], &mut p[..conf]), *submit)
        })?;
        Ok(n)
    }

    fn accept(
        &mut self,
        _t: &mut T,
        _rows: &[u32],
        _out: &[u32],
        _accepted: usize,
    ) -> Result<(), T::Error> {
        Ok(())
    }

    fn stepped(&mut self, _t: &mut T, _last: u32, _next: u32) -> Result<(), T::Error> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_key_part_is_turned_and_the_value_part_kept() {
        let (heads, nope, head_v) = (2, 3, 2);
        let kv: Vec<u16> = (0..heads * (nope + head_v) * LATENT)
            .map(|i| (i % 65_521) as u16)
            .collect();
        let (k, v) = turned(&kv, heads, nope, head_v);
        for h in 0..heads {
            let at = h * (nope + head_v) * LATENT;
            for r in 0..nope {
                for l in 0..LATENT {
                    assert_eq!(k[(h * LATENT + l) * nope + r], kv[at + r * LATENT + l]);
                }
            }
            let want = &kv[at + nope * LATENT..][..head_v * LATENT];
            assert_eq!(&v[h * head_v * LATENT..][..head_v * LATENT], want);
        }
        assert_eq!(columns(&kv[..8], 4, 1..3), [kv[1], kv[2], kv[5], kv[6]]);
    }
}
