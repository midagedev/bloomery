//! bloomery-gpu-vision — the image encoders on the card: from the bf16 patch tensor of
//! [`vision::arch`] to the bf16 rows the text model reads in place of an image's tokens. One
//! tower per projector type of the encoder file (an mmproj GGUF):
//!
//! * `deepseek41v` — DeepSeek-V4.1-Flash's ViT (32 blocks, 2D RoPE, full bidirectional
//!   attention) and its aligner ([`encoder`]);
//! * `qwen3vl_merger` — the Qwen3-VL ViT (27 blocks of heads of 72, LayerNorm with bias, GELU-tanh
//!   MLP, learned 48×48 positions resized to the grid, 2D RoPE) and its 2×2 merger, shared by
//!   Clef-Flash, Qwen3.6-35B-A3B and Qwen3.8-Flash-Next, whose files differ only in the merger's
//!   output width ([`qwen3vl`]);
//! * `glm5v` — GLM-5.3-Flash's ViT (24 blocks of RMS norm, a per-head RMS norm on query and key, a
//!   SwiGLU MLP with bias, 2D RoPE, no position table, a Conv3d patch embedding) and its merger (a
//!   2×2 convolution, a linear, LayerNorm, GELU and a SwiGLU MLP to the text model's width)
//!   ([`glm5v`]);
//! * `minicpmv4_7` — MiniCPM-V 4.7's ViT (27 blocks of heads of 72, LayerNorm with bias, learned
//!   70×70 positions gathered by nearest bucket, no RoPE) with a windowed-attention merger after
//!   block 6 and a final merger, 16 patches to a token ([`minicpmv`]).
//!
//! * `nemotron_omni` — Nemotron 3.5 Bolt's RADIO ViT (32 blocks of heads of 80, LayerNorm with
//!   bias, a GELU MLP, no RoPE, ten prefix rows, learned 128×128 positions resized to the grid)
//!   with a pixel-shuffle projector ([`radio`]).
//! * `pixtral` — Mistral Large 4's Pixtral ViT (30 blocks of heads of 128, RMS norm, a SiLU-gated
//!   MLP, no bias, 2D RoPE of adjacent pairs, no position table) with a 2×2 patch merger, a GELU
//!   MLP to the text model's width and the `[IMG_BREAK]` row between grid rows ([`pixtral`]).
//! * `hy_v4_flash` — Hy4-flash's SigLIP ViT (27 blocks of heads of 72, LayerNorm with bias, a
//!   GELU-tanh MLP, no RoPE, learned 128×128 positions resampled by HunyuanVL's rule) with an RMS
//!   norm, a 2×2 strided convolution, an erf GELU, a 1×1 convolution to the text model's width
//!   and the newline row after every grid row ([`hy4v`]).
//! * `inkling2v` — Inkling 2 Mini's ViT (23 blocks of heads of 64, LayerNorm with bias, an exact-GELU
//!   MLP, a class row, learned 32×32 positions resampled to the grid, 2D RoPE of adjacent pairs, a
//!   LayerScale on both residual branches of an f32 stream) with a 2×2 merger and two linear layers
//!   to the text model's width ([`inkling2v`]).
//!
//! [`open`] reads the file's projector type and loads the tower; [`Tower`] is what a seat holds.
//!
//! The device code lives in its own crate for the reason `bloomery-gpu-deepseek41` does: a
//! compiler defect in one of these kernels breaks the builds that depend on this crate and no
//! other. Every kernel entry carries the prefix `vis_` — cuda-oxide derives a kernel's host
//! symbol from its entry name alone, so a name another crate also declares fails to link.
//!
//! Numeric contract: every op takes bf16 inputs, computes in f32 and rounds its output to bf16
//! (round to nearest even) at the op boundaries of the reference (for V4.1 `inference/vision.py`,
//! run by torch in bf16; for Qwen3-VL the nodes of llama.cpp's graph), listed in each tower's
//! module. Each kernel module states its own rule and carries the host transcription the gate
//! compares the kernel with.
//!
//! * [`gemm_bf16`] — the tensor-core GEMM `C = A·Bᵀ (+ bias)` with its epilogues (GELU,
//!   residual add), every linear layer of both towers.
//! * [`attn`] — non-causal multi-head attention over one image, online softmax: heads of 64
//!   (`vis_attn`) and heads of 72 (`vis_attn_h72`).
//! * [`attn_h80`] — heads of 80 (`vis_attn_h80`), the RADIO tower's attention.
//! * [`attn_h128`] — heads of 128 (`vis_attn_h128`), the Pixtral tower's attention.
//! * [`attn_group`] — heads of 72 attending inside consecutive groups of rows only
//!   (`vis_attn_group`), the vit_merger's windowed attention of MiniCPM-V's tower.
//! * [`rope2d`] — the 2D rotary embedding of the query and key heads and its angle tables:
//!   heads of 64 (`vis_rope2d`), heads of 72 (`vis_rope2d_h72`) and heads of 128
//!   (`vis_rope2d_h128`).
//! * [`mean_groups`] — the mean of consecutive groups of f32 rows (`vis_mean_groups`), the
//!   down-sample's residual of MiniCPM-V's vit_merger.
//! * [`norm`] — RMSNorm over bf16 rows with f32 gains, whole rows or the heads of a segment.
//! * [`layer_norm`] — LayerNorm with gain and bias.
//! * [`mlp`] — the SiLU gate between the ViT MLPs' linears, with an optional clamp.
//! * [`gelu_tanh`] — the GELU of the Qwen3-VL tower (tanh) and the `glm5v` merger (erf), in place.
//! * [`pos_bilinear`] — the Qwen3-VL tower's learned position rows resized to the image's grid.
//! * [`pos_half`] — the RADIO tower's, resized with half-pixel centers (`vis_pos_half`).
//! * [`pos_hunyuan`] — the HunyuanVL rule's, the `hy_v4_flash` tower's (`vis_pos_hunyuan`).
//! * [`relu_sq`] — ReLU squared in place, the RADIO projector's activation.
//! * [`aligner`] — the 3×3 unfold of V4.1's ViT grid into the aligner's input rows.
//! * [`chain`] — what both chains share: weight reading, taps, the rows an encode returns.
//! * [`encoder`], [`qwen3vl`], [`glm5v`], [`minicpmv`], [`radio`], [`pixtral`], [`hy4v`], [`inkling2v`] —
//!   each tower's weights on the card and whole chain.
//!
//! Like `bloomery-gpu`, this crate is built with `cargo oxide` only.

pub mod aligner;
pub mod attn;
pub mod attn_group;
pub mod attn_h128;
pub mod attn_h80;
pub mod chain;
pub mod encoder;
pub mod gelu_tanh;
pub mod gemm_bf16;
#[path = "arch/gemma4v.rs"]
pub mod gemma4v;
pub mod glm5v;
#[path = "arch/hy4v.rs"]
pub mod hy4v;
#[path = "arch/inkling2v.rs"]
pub mod inkling2v;
pub mod layer_norm;
pub mod mean_groups;
pub mod minicpmv;
pub mod mlp;
pub mod norm;
#[path = "arch/pixtral.rs"]
pub mod pixtral;
pub(crate) mod pointwise;
pub mod pos_bilinear;
pub mod pos_half;
pub mod pos_hunyuan;
pub mod qwen3vl;
pub mod radio;
pub mod relu_sq;
pub mod rope2d;

/// bf16 bits to the f32 they denote (exact).
#[inline(always)]
#[must_use]
pub fn bf16_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// f32 to bf16 bits, round to nearest, ties to even; a NaN stays a NaN. The device's rounding
/// (`cuda_device::convert::f32_to_bf16_rne`) — one function, so the host rules round as the
/// kernels do.
#[inline(always)]
#[must_use]
pub fn f32_bf16(x: f32) -> u16 {
    cuda_device::convert::f32_to_bf16_rne(x)
}

use bloomery_gpu::GpuError;
use cuda_core::{CudaContext, CudaStream};
use gguf::Gguf;
use std::sync::Arc;
use vision::Patches;
use vision::arch::qwen3vl::TokenLimits;
use vision::arch::{
    deepseek41v, glm5v as glm5v_host, hy4v as hy4v_host, inkling2v as inkling2v_host,
    minicpmv as minicpmv_host, pixtral as pixtral_host, qwen3vl as qwen3vl_host,
    radio as radio_host,
};

/// One media tower on the card, whichever projector type its file declares. A call takes
/// `&mut self`: one input owns the tower's activations, which are allocated at load. Image rows
/// borrow them until the next call; audio rows are returned as owned f32 values.
pub trait Tower: Send {
    /// Encode one prepared audio chunk into text-width f32 rows.
    fn encode_audio(&mut self, _chunk: &vision::media::AudioChunk) -> Result<AudioRows, GpuError> {
        Err(GpuError::Shape {
            what: "Tower::encode_audio",
            detail: "the tower does not support audio".into(),
        })
    }
    /// Encode one image's patches into the rows of its tokens, without waiting for the card;
    /// read them on the stream the tower was opened with.
    fn encode(&mut self, patches: &Patches) -> Result<chain::Encoded<'_>, GpuError>;
    /// Width of a row: the text model's embedding width.
    fn out_dim(&self) -> usize;
    /// Bytes of weights on the card.
    fn weight_bytes(&self) -> u64;
    /// Bytes of activations on the card.
    fn scratch_bytes(&self) -> u64;
    /// The projector's separator rows (`v.tok_embd_sep`), `out_dim` f32 values each, which a
    /// prompt carries after a tile's rows; `None` for a tower whose prompt carries none.
    fn separators(&self) -> Option<&[f32]> {
        None
    }
}

/// One chunk's text-width soft rows, in token-major order.
pub struct AudioRows {
    pub tokens: usize,
    pub values: Vec<f32>,
}

impl Tower for encoder::Encoder {
    fn encode(&mut self, patches: &Patches) -> Result<chain::Encoded<'_>, GpuError> {
        encoder::Encoder::encode(self, patches)
    }
    fn out_dim(&self) -> usize {
        self.hparams().out_dim
    }
    fn weight_bytes(&self) -> u64 {
        encoder::Encoder::weight_bytes(self)
    }
    fn scratch_bytes(&self) -> u64 {
        encoder::Encoder::scratch_bytes(self)
    }
}

/// Open the tower the file's `clip.projector_type` names and load it onto the card: V4.1's sizes
/// its activations from its own grid plan and ignores `limits`; the other towers size them for
/// images of at most `limits`' token count. A projector type with no tower here, or none
/// at all, is refused by name. A MiniCPM-V file's tower is sized for tiles of `16 · limits.max()`
/// patches: its caller passes the bound of one tile (a 448 slice is 64 tokens), not an image's.
/// Load-time only.
pub fn open(
    ctx: &Arc<CudaContext>,
    stream: &Arc<CudaStream>,
    file: &Gguf,
    limits: TokenLimits,
) -> Result<Box<dyn Tower>, GpuError> {
    let projector = vision::arch::projector_type(file).ok();
    match projector {
        Some(vision::arch::gemma4v::PROJECTOR_TYPE) => {
            Ok(Box::new(gemma4v::Encoder::load(ctx, stream, file, limits)?))
        }
        Some(deepseek41v::PROJECTOR_TYPE) => {
            Ok(Box::new(encoder::Encoder::load(ctx, stream, file)?))
        }
        Some(glm5v_host::PROJECTOR_TYPE) => Ok(Box::new(glm5v::Encoder::load(
            ctx,
            stream,
            file,
            limits.max(),
        )?)),
        Some(qwen3vl_host::PROJECTOR_TYPE) => {
            Ok(Box::new(qwen3vl::Encoder::load(ctx, stream, file, limits)?))
        }
        Some(minicpmv_host::PROJECTOR_TYPE) => Ok(Box::new(minicpmv::Encoder::load(
            ctx,
            stream,
            file,
            minicpmv::PATCHES_PER_TOKEN * limits.max(),
        )?)),
        Some(radio_host::PROJECTOR_TYPE) => {
            Ok(Box::new(radio::Encoder::load(ctx, stream, file, limits)?))
        }
        Some(pixtral_host::PROJECTOR_TYPE) => {
            Ok(Box::new(pixtral::Encoder::load(ctx, stream, file, limits)?))
        }
        Some(hy4v_host::PROJECTOR_TYPE) => {
            Ok(Box::new(hy4v::Encoder::load(ctx, stream, file, limits)?))
        }
        Some(inkling2v_host::PROJECTOR_TYPE) => Ok(Box::new(inkling2v::Encoder::load(
            ctx, stream, file, limits,
        )?)),
        other => Err(GpuError::Shape {
            what: "gpu_vision::open",
            detail: format!(
                "clip.projector_type is {other:?}; this build has a tower for \"{}\", \"{}\", \"{}\", \"{}\", \"{}\", \"{}\", \"{}\", \"{}\" and \"{}\"",
                vision::arch::gemma4v::PROJECTOR_TYPE,
                deepseek41v::PROJECTOR_TYPE,
                glm5v_host::PROJECTOR_TYPE,
                qwen3vl_host::PROJECTOR_TYPE,
                minicpmv_host::PROJECTOR_TYPE,
                radio_host::PROJECTOR_TYPE,
                pixtral_host::PROJECTOR_TYPE,
                hy4v_host::PROJECTOR_TYPE,
                inkling2v_host::PROJECTOR_TYPE
            ),
        }),
    }
}

#[cfg(test)]
mod cpu_parity_tests {
    use super::*;
    use std::time::Instant;
    use vision::Rgb8;

    fn synthetic_rgb(w: usize, h: usize) -> Rgb8 {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                data.push(((x * 255) / w.max(1)) as u8);
                data.push(((y * 255) / h.max(1)) as u8);
                data.push((((x + y) * 127) / (w + h).max(1)) as u8);
            }
        }
        Rgb8 {
            width: w,
            height: h,
            data,
        }
    }

    fn cosine_and_max_diff(a: &[u16], b: &[u16]) -> (f64, f32) {
        assert_eq!(a.len(), b.len(), "output lengths differ");
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        let mut max_diff = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            let (fx, fy) = (bf16_f32(x), bf16_f32(y));
            dot += f64::from(fx) * f64::from(fy);
            na += f64::from(fx) * f64::from(fx);
            nb += f64::from(fy) * f64::from(fy);
            max_diff = max_diff.max((fx - fy).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        (cos, max_diff)
    }

    /// Compare GPU and pure-Rust CPU vision towers on any mmproj file given by `BLOOMERY_MMPROJ`.
    #[test]
    #[ignore = "needs CUDA card and BLOOMERY_MMPROJ path"]
    fn hw_cpu_matches_gpu_mmproj() {
        let path = std::env::var("BLOOMERY_MMPROJ").expect("set BLOOMERY_MMPROJ=/path/to/mmproj");
        let file = Gguf::open(&path).expect("open mmproj");
        let kind = vision::arch::projector_type(&file).expect("projector_type");
        let limits = TokenLimits::new(8, 256).expect("limits");
        let (_card, media) = vision::arch::open(&file, limits).expect("vision::arch::open");
        let rgb = synthetic_rgb(224, 224);
        let prep = media.prepare(&rgb).expect("prepare");
        let patches = prep.input.grid().expect("single grid");

        let (ctx, stream) = bloomery_gpu::capsync::fresh_stream(0).expect("gpu");
        let mut gpu_tower = open(&ctx, &stream, &file, limits).expect("gpu tower load");
        let t_gpu = Instant::now();
        let gpu_out = {
            let gpu_enc = gpu_tower.encode(patches).expect("gpu encode");
            bloomery_gpu::to_host(&stream, gpu_enc.rows.buf()).expect("gpu readback")
        };
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

        // 1-ULP BF16 sensitivity control: flip 1 LSB in 1 of every 16 input patch values and
        // measure how much the GPU network itself moves across its 24–30 BF16 layers. Towers that
        // restrict inputs to exact normalized RGB bytes (e.g. `gemma4v`) skip the synthetic flip.
        let mut perturbed = patches.clone();
        for (i, b) in perturbed.bf16.iter_mut().enumerate() {
            if i % 16 == 0 {
                *b ^= 1;
            }
        }
        let sens = match gpu_tower.encode(&perturbed) {
            Ok(pert_enc) => {
                let pert_out = bloomery_gpu::to_host(&stream, pert_enc.rows.buf())
                    .expect("gpu perturbed readback");
                Some(cosine_and_max_diff(&gpu_out, &pert_out))
            }
            Err(_) => None,
        };

        let mut cpu_tower: Box<dyn vision::cpu::HostTower> = match kind {
            qwen3vl_host::PROJECTOR_TYPE => {
                Box::new(vision::cpu::qwen3vl::Encoder::load(&file, limits).expect("cpu qwen3vl"))
            }
            pixtral_host::PROJECTOR_TYPE => {
                Box::new(vision::cpu::pixtral::Encoder::load(&file, limits).expect("cpu pixtral"))
            }
            glm5v_host::PROJECTOR_TYPE => {
                Box::new(vision::cpu::glm5v::Encoder::load(&file, limits.max()).expect("cpu glm5v"))
            }
            deepseek41v::PROJECTOR_TYPE => {
                Box::new(vision::cpu::deepseek41v::Encoder::load(&file).expect("cpu ds41v"))
            }
            hy4v_host::PROJECTOR_TYPE => {
                Box::new(vision::cpu::hy4v::Encoder::load(&file, limits).expect("cpu hy4v"))
            }
            inkling2v_host::PROJECTOR_TYPE => Box::new(
                vision::cpu::inkling2v::Encoder::load(&file, limits).expect("cpu inkling2v"),
            ),
            vision::arch::gemma4v::PROJECTOR_TYPE => {
                Box::new(vision::cpu::gemma4v::Encoder::load(&file, limits).expect("cpu gemma4v"))
            }
            other => panic!("unsupported projector in parity test: {other}"),
        };
        let t_cpu = Instant::now();
        let cpu_out = cpu_tower.encode(patches).expect("cpu encode");
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

        let (cos, max_diff) = cosine_and_max_diff(&gpu_out, &cpu_out);
        let sens_note = match sens {
            Some((sc, sm)) => format!(" (1-ULP GPU control: cos={sc:.6} max_diff={sm:.5})"),
            None => String::new(),
        };
        eprintln!(
            "CPU vs GPU parity [{kind}] ({}x{} patches, {} vals): cos={cos:.6} max_diff={max_diff:.5}\
             {sens_note} gpu={gpu_ms:.1}ms cpu={cpu_ms:.1}ms",
            patches.n_vit_h,
            patches.n_vit_w,
            cpu_out.len()
        );
        // Must beat 0.999 directly OR stay within 4x the network's own 1-ULP BF16 sensitivity
        // (matching `gate_glm5v_tower` / `gate_mistral5_vision`'s sensitivity-scaled band).
        let dist = 1.0 - cos;
        let sens_ok = sens.is_some_and(|(sc, _)| dist <= 4.0 * (1.0 - sc).max(1e-6));
        assert!(
            cos > 0.999 || sens_ok,
            "[{kind}] CPU vs GPU drift too large: cos={cos:.6}{sens_note}, max_diff={max_diff}"
        );
    }
}
