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
use bloomery_gpu::dspark::head::{Head, HeadTail, HeadWeights};
use bloomery_gpu::dspark::selector::SelectorTail;
use bloomery_gpu::dspark::{
    DsparkBody, EmbedSource, FcWeights, HeadSource, HostEmbed, InPlace, Q8Rows, TargetHead,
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

        let target_file = if target_path.is_dir() {
            None
        } else {
            Some(Arc::new(Split::open(target_path).map_err(|e| {
                format!("open {}: {e}", target_path.display())
            })?))
        };
        let (layers, embed_src) = match &target_file {
            None => {
                let host_embed = host_embed_from_model(m, hp.n_embd, hp.n_vocab)?;
                let layers = Layers::load_dflash2_host_embed(&gpu, &draft, &hp, ctx)?;
                (layers, EmbedSource::OwnHost(host_embed))
            }
            Some(target) => {
                let embed =
                    EmbedTable::new(Arc::clone(target), &arch_names::token_embd(), hp.n_embd)
                        .map_err(|e| format!("{WHAT}: the target's embedding: {e}"))?;
                let layers = Layers::load_dflash2(&gpu, &draft, &hp, ctx, embed)?;
                (layers, EmbedSource::Target)
            }
        };

        // The target verifies its MAX_ROWS rows, so a proposal holds one id fewer: the head
        // reads the block's rows up to that proposal's last.
        let widest = shape.width(<B as Rows>::MAX_ROWS);
        let head_rows = shape.first_row() + widest;
        let (fc, head) = owner_weights(&gpu, &draft, &hp, m, (target_file.as_deref(), head_rows))?;
        let body = DsparkBody::new_proposing(&gpu, &shape, layers, fc, head, embed_src, widest)?;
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

/// The draft's fc and head. The head's projection is the target's output read in place where the
/// target holds it as a type the draft head reads (Q6_K, Q8_0, BF16, MXFP8, and Q4_K or NVFP4 for a
/// head of up to [`Head::NARROW_ROWS`] rows `head_rows`: Muse Glimmer's 0.76 GB); a target file
/// whose output is another type the GGUF reader decodes, or a Q4_K output under a wider head,
/// gives the draft its own Q8_0 copy of that output, quantized at load (`Q8Rows::from_gguf`).
fn owner_weights<B: ChainBody>(
    gpu: &Gpu,
    draft: &Split,
    hp: &Hparams,
    m: &GpuModel<B>,
    (target_file, head_rows): (Option<&Split>, usize),
) -> Result<(FcWeights, HeadWeights), GateError> {
    let stream = gpu.stream();
    let gains = [names::enc_output_norm(), names::output_norm()];
    let mut w = Weights::load_where(stream, draft, |n| gains.iter().any(|o| o == n))?;
    let (n_embd, vocab) = (hp.n_embd, hp.n_vocab);
    let fc = FcWeights {
        fc: q8_rows(gpu, draft, &names::fc(), hp.fc_in(), n_embd)?,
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
        Some(DevWeight::KQuant {
            ty: GgmlType::Q4_K,
            w,
            k,
        }) if *k == n_embd && head_rows <= Head::NARROW_ROWS => {
            // SAFETY: `w` lives in `m` on this card for the session's lifetime.
            TargetHead::Q4KInPlace(unsafe { InPlace::new(w, gpu.context()) })
        }
        Some(DevWeight::KQuant { ty, k, .. }) if *k == n_embd && target_file.is_some() => {
            let file = target_file.ok_or_else(|| format!("{WHAT}: the target file"))?;
            let rows = Q8Rows::from_gguf(gpu, file, out, vocab, n_embd)
                .map_err(|e| format!("{WHAT}: the target's {ty} {out} as the draft's Q8_0: {e}"))?;
            return Ok((
                fc,
                head_weights(gpu, draft, hp, &mut w, HeadSource::Own(rows))?,
            ));
        }
        Some(DevWeight::Nvfp4 {
            qs, e, k, scale, ..
        }) if *k == n_embd && head_rows <= Head::NARROW_ROWS => TargetHead::Nvfp4InPlace {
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
                "{WHAT}: the target's {out} is not a supported in-place head (Q6_K, Q8_0, BF16, \
                 MXFP8, or Q4_K or NVFP4 under a head of up to {} rows, with k={n_embd}; this \
                 head reads {head_rows}); got {}",
                Head::NARROW_ROWS,
                other.map_or("absent", |_| "unsupported type or width")
            )
            .into());
        }
    };
    let head = head_weights(gpu, draft, hp, &mut w, HeadSource::Target(projection))?;
    Ok((fc, head))
}

/// The draft head over `source`: the draft's output norm and its selector tables.
fn head_weights(
    gpu: &Gpu,
    draft: &Split,
    hp: &Hparams,
    w: &mut Weights,
    source: HeadSource,
) -> Result<HeadWeights, GateError> {
    let (n_embd, rank, vocab) = (hp.n_embd, hp.selector.rank, hp.n_vocab);
    Ok(HeadWeights {
        norm: take_f32(w, &names::output_norm(), n_embd)?,
        eps: hp.rms_eps,
        source,
        tail: HeadTail::Selector(SelectorTail {
            hidden: q8_rows(gpu, draft, &names::selector_hidden(), n_embd, rank)?,
            pred: q8_rows(gpu, draft, &names::selector_predecessor(), rank, vocab)?,
            succ: q8_rows(gpu, draft, &names::selector_successor(), rank, vocab)?,
            top_k: hp.selector.top_k,
        }),
    })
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
