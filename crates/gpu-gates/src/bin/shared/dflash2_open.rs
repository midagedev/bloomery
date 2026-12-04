//! Common DFlash2 draft opener for any `ChainBody` target (`GpuModel<B>`).
//!
//! Reads a DFlash2 GGUF file (`model::arch::dflash2`), borrows the target model's resident
//! output matrix in place (`Q6_K`, `Q8_0`, or `BF16`), and reads the target's embedding rows
//! either directly from a GGUF `Split` (`EmbedSource::Target`) or from the target's resident
//! BF16 `token_embd.weight` (`EmbedSource::OwnHost`, for checkpoint folders like `Folder38`).

use std::path::Path;
use std::sync::Arc;

use app::dspark::CardDspark;
use bloomery_gpu::dspark::dense::DenseLayers;
use bloomery_gpu::dspark::head::{HeadTail, HeadWeights};
use bloomery_gpu::dspark::selector::SelectorTail;
use bloomery_gpu::dspark::{
    DsparkBody, EmbedSource, FcWeights, HeadSource, HostEmbed, InPlace, Q8Rows, TargetHead,
};
use bloomery_gpu::model::{ChainBody, Rollback, Rows};
use bloomery_gpu::to_host;
use bloomery_gpu::weights::{DevWeight, Weights};
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use bloomery_gpu_gates::GateError;
use gguf::{GgmlType, Split};
use model::arch::dflash2::{self, Hparams, names};
use model::arch::names as arch_names;
use model::embed::EmbedTable;

pub type Layers = DenseLayers;
pub type Dflash2Draft = CardDspark<Layers>;

const WHAT: &str = "dflash2";
const HEAD_SCRATCH: u64 = 64 << 20;

/// Card bytes a plan should reserve for a DFlash2 draft beside a target model
/// whose head is read in place.
pub fn reserve(draft: &Split, hp: &Hparams, target_is_dir: bool) -> Result<u64, GateError> {
    let mut weights = 0u64;
    for name in owned() {
        let (_, t) = draft
            .find(&name)
            .ok_or_else(|| format!("{WHAT}: no tensor {name} in the draft file"))?;
        weights += t.nbytes;
    }
    let layers = Layers::dflash2_card_bytes_for(hp, hp.window, !target_is_dir)?;
    let working =
        DsparkBody::<Layers>::working_bytes(&dflash2::shape(hp), hp.n_embd, target_is_dir);
    // Include generous slack for CUDA graph nodes & tap buffer (5 layers * 4096 * 2048 * 4 B ≈ 160 MiB).
    let tap_slack: u64 = 256 << 20;
    Ok(layers + weights + working + HEAD_SCRATCH + tap_slack)
}

/// Open a DFlash2 draft on the same card as target `m` (`target_path` is either
/// a GGUF file or a checkpoint folder), borrowing `m`'s resident output matrix
/// in place. Rebinds `m`'s CUDA context before returning.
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
    let target_ctx = Arc::clone(m.gpu().context());
    let loaded = (|| {
        let (free, _) = gpu.mem_info()?;
        let draft =
            Split::open(draft_path).map_err(|e| format!("open {}: {e}", draft_path.display()))?;
        let hp = Hparams::read(&draft).map_err(|e| format!("{}: {e}", draft_path.display()))?;
        dflash2::check(&draft, &hp).map_err(|e| format!("{}: {e}", draft_path.display()))?;
        let shape = dflash2::shape(&hp);

        let (layers, embed_src) = if target_path.is_dir() {
            let host_embed = host_embed_from_model(m, hp.n_embd, hp.n_vocab)?;
            let layers = Layers::load_dflash2_host_embed(&gpu, &draft, &hp, ctx)?;
            (layers, EmbedSource::OwnHost(host_embed))
        } else {
            let target = Arc::new(
                Split::open(target_path)
                    .map_err(|e| format!("open {}: {e}", target_path.display()))?,
            );
            let embed = EmbedTable::new(target, &arch_names::token_embd(), hp.n_embd)
                .map_err(|e| format!("{WHAT}: the target's embedding: {e}"))?;
            let layers = Layers::load_dflash2(&gpu, &draft, &hp, ctx, embed)?;
            (layers, EmbedSource::Target)
        };

        let (fc, head) = owner_weights(&gpu, &draft, &hp, m)?;
        let body = DsparkBody::new(&gpu, &shape, layers, fc, head, embed_src)?;
        let (left, _) = gpu.mem_info()?;
        Ok::<_, GateError>((hp, shape, body, free.saturating_sub(left)))
    })();
    target_ctx.bind_to_thread().map_err(GpuError::from)?;
    let (hp, shape, body, taken) = loaded?;
    let held = body.layers().held(&body.own_held());
    let spark = CardDspark::new::<B>(body, gpu, target_ctx, card, shape, held, taken)?;
    Ok((hp, spark))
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
        other => Err(format!(
            "{WHAT}: checkpoint folder target's {name} is not BF16 or Q8_0 [{n_vocab} x {n_embd}] ({})",
            other.map_or("absent", |_| "unexpected type or shape")
        )
        .into()),
    }
}

fn owner_weights<B: ChainBody>(
    gpu: &Gpu,
    draft: &Split,
    hp: &Hparams,
    m: &GpuModel<B>,
) -> Result<(FcWeights, HeadWeights), GateError> {
    let stream = gpu.stream();
    let owned = owned();
    let mut w = Weights::load_where(stream, draft, |n| owned.iter().any(|o| o == n))?;
    let (n_embd, rank, vocab) = (hp.n_embd, hp.selector.rank, hp.n_vocab);
    let fc = FcWeights {
        fc: take_q8(&mut w, &names::fc(), hp.fc_in(), n_embd)?,
        norm: take_f32(&mut w, &names::enc_output_norm(), n_embd)?,
        eps: hp.rms_eps,
    };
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
                "{WHAT}: the target's {out} is not a supported in-place head (Q6_K, Q8_0, BF16, \
                 or MXFP8 with k={n_embd}); got {}",
                other.map_or("absent", |_| "unsupported type or width")
            )
            .into());
        }
    };
    let head = HeadWeights {
        norm: take_f32(&mut w, &names::output_norm(), n_embd)?,
        eps: hp.rms_eps,
        source: HeadSource::Target(projection),
        tail: HeadTail::Selector(SelectorTail {
            hidden: take_q8(&mut w, &names::selector_hidden(), n_embd, rank)?,
            pred: take_q8(&mut w, &names::selector_predecessor(), rank, vocab)?,
            succ: take_q8(&mut w, &names::selector_successor(), rank, vocab)?,
            top_k: hp.selector.top_k,
        }),
    };
    Ok((fc, head))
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

fn take_q8(w: &mut Weights, name: &str, k: usize, rows: usize) -> Result<Q8Rows, GateError> {
    match w.take(name) {
        Some(DevWeight::Q8_0 { qs, d, k: wk }) if wk == k && d.rows() == rows => {
            Ok(Q8Rows { qs, d })
        }
        Some(DevWeight::Q8_0 { d, k: wk, .. }) => Err(format!(
            "{WHAT}: {name} is {} rows of {wk}; the draft reads {rows} of {k}",
            d.rows()
        )
        .into()),
        _ => Err(format!("{WHAT}: {name} is not resident as Q8_0 rows").into()),
    }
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
