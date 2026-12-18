//! The next-token draft of Mistral 5 on the card: the file's one next-token block (`blk.{n_trunk}`,
//! the reference's `mtp.py`) run beside the trunk, its drafts verified by the trunk's pass
//! ([`Body::verify`]).
//!
//! A row of the draft at position `p` reads the token after `p` and the trunk's readout row at `p`
//! (the final-normed row the head reads): `x = eh_proj([enorm(embed(t_{p+1})) | hnorm(h_p)])`
//! (the common input pack, [`MtpKernels::enqueue_mtp_input`]), then one block of the crate's block
//! program on one plain stream (a reader of factor 1, a writer of factors 1 and 1, so
//! `x <- x + update`): the attention norm and its own DSA mixer and cache, the FFN norm, the shortcut
//! pre-norm of the block's input feeding the routed experts (all 512 on the card), the shared expert
//! on the FFN row, then the readout's norm (`nextn.shared_head_norm`); its output `g_p` is the
//! hidden of the next draft step, and the shared head over it drafts `t_{p+2}`. The reference pairs
//! the target's hidden at `p` with the token at `p + 1` (`target_dependent_ar/speculator.py`:
//! "The output hidden state at position P and the token id at P+1 are used to draft the token at
//! P+2") and feeds the block's own output to the next step (the model returns one tensor).
//!
//! The draft's cache holds a row for every position the trunk ran: a prompt's units run the draft
//! over their rows after the trunk's pass ([`Body::prompt`]; a unit's last row pairs with the next
//! unit's first id, the prompt's last row with the token the prompt's head picks, so it waits for
//! the first draft); a window refreshes the rows its verify kept with the trunk's readout rows,
//! drafts the first token off the last of them, then takes its own steps ([`Body::draft`]). A
//! position's row is written again by the next refresh, so the steps past the kept rows leave
//! nothing behind.

use bloomery_gpu::head::{Head, HeadNorm};
use bloomery_gpu::mtp::{MtpInputArgs, MtpKernels};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{Gpu, GpuError, GpuModel, PinnedStage, Pitched, dtod_2d, to_host};
use cuda_core::DeviceBuffer;
use gguf::Split;
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::names;
use model::arch::mistral5::place::{DRAFT_POS_BYTES, DRAFT_ROWS, PASS_SCORE_ROW};

use super::{Body, card_of};
use crate::block::{BlockIn, FfnIn, FfnSites, MoeSites, Program, ReaderIn, WriterIn};
use crate::mixer::{Dims, LayerIn, MixerCall, Mixers, WordsAt, attn_qkv, gdp_shape, indexer_kw};
use crate::moe::{MoeSpec, N_EXPERT};
use crate::wide::WideSpec;
use bloomery_gpu::route_body::sigmoid_keyed_512_10::BiasSpace;

/// What this file's errors name.
const WHAT: &str = "mistral5::Draft";

/// A read logit whose factor is 1: `sigmoid(30)` is 1 in f32 (`1 + 9.4e-14` rounds to 1), and so
/// in bf16. With a write logit of 0 (`2 sigmoid(0) = 1`) and no forgetting (`max_forget` 0, a keep
/// factor of 1) the one-stream wide residual is the draft's plain `x <- x + update`.
const PLAIN_READ: [f32; 1] = [30.0];
const PLAIN_WRITE: [f32; 1] = [0.0];

/// A gate's FAIL-first: a defect of the draft's inputs, each of which the draft's clauses must
/// turn red.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutant {
    /// Each draft row reads the trunk's readout row of the position before its own.
    HiddenRow,
    /// The input pack's two norms with gains of one (`enorm`, `hnorm` dropped).
    NoInputNorms,
    /// A draft step past the first reads the trunk's last kept row again, not the draft's output.
    TrunkDepth,
}

/// The draft block on the card and its sequence state.
pub struct Draft {
    w: Weights,
    prog: Program,
    mixers: Mixers,
    k: MtpKernels,
    stage: PinnedStage<u32>,
    emb: DeviceBuffer<f32>,
    hid: DeviceBuffer<f32>,
    pack: DeviceBuffer<f32>,
    x: DeviceBuffer<f32>,
    enorm: DeviceBuffer<f32>,
    hnorm: DeviceBuffer<f32>,
    ones: DeviceBuffer<f32>,
    head: Head,
    eh_proj: String,
    dim: usize,
    eps: f32,
    mutant: Option<Mutant>,
}

/// The name of stem `stem` of the next-token block `b`.
fn nb(b: usize, stem: &str) -> String {
    names::block_tensor(b, stem)
}

impl Draft {
    /// The card bytes the draft holds: its weights, its block program's rows, its cache and the
    /// pass's rows, its input rows and its head.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.w.resident_bytes()
            + self.prog.bytes()
            + self.mixers.bytes()
            + [
                &self.emb,
                &self.hid,
                &self.pack,
                &self.x,
                &self.enorm,
                &self.hnorm,
                &self.ones,
            ]
            .iter()
            .map(|b| b.num_bytes())
            .sum::<usize>()
            + self.head.resident_bytes()
    }

    /// The draft over `tokens.len()` rows from position `pos`: row `i` reads `tokens[i]` and the
    /// hidden row `hidden.1 + i` of `hidden.0` (the hidden row of a step past the first is the
    /// draft's own output, copied to row 0 of its rows first). With `head`, the shared head over
    /// the last row: its argmax. The embedding rows come from the host's table (`embed`).
    fn rows(
        &mut self,
        (gpu, w_head): (&Gpu, &Weights),
        embed: &mut super::placed::HostEmbed,
        hidden: (Option<&DeviceBuffer<f32>>, usize),
        pos: u32,
        (tokens, head): (&[u32], bool),
    ) -> Result<Option<u32>, GpuError> {
        let m = tokens.len();
        let d = self.dim;
        let stream = gpu.stream();
        if m == 0 || m > DRAFT_ROWS {
            return Err(GpuError::shape(
                WHAT,
                format!("a draft pass of {m} rows: 1 ..= {DRAFT_ROWS}"),
            ));
        }
        embed.upload(stream, tokens, &mut self.emb)?;
        if let (Some(src), at) = hidden {
            let rows = |n: usize| Pitched {
                width: d * 4,
                rows: n,
                dev_pitch: d * 4,
                host_pitch: d * 4,
            };
            match (self.mutant, at) {
                // The defect's pairing: each row the hidden row of the position before; a row
                // with none before it in the trunk's pass keeps its own.
                (Some(Mutant::HiddenRow), 0) => {
                    dtod_2d(stream, (src, 0), (&mut self.hid, 0), rows(1))?;
                    if m > 1 {
                        dtod_2d(stream, (src, 0), (&mut self.hid, d * 4), rows(m - 1))?;
                    }
                }
                (Some(Mutant::HiddenRow), at) => {
                    dtod_2d(stream, (src, (at - 1) * d * 4), (&mut self.hid, 0), rows(m))?;
                }
                (_, at) => dtod_2d(stream, (src, at * d * 4), (&mut self.hid, 0), rows(m))?,
            }
        }
        let len = WordsAt { cap: DRAFT_ROWS }.total();
        let host = self.stage.host_mut()?;
        self.mixers.fill_words(tokens, pos, &mut host[..len])?;
        self.stage
            .upload_into(stream, self.mixers.words_mut(), len)?;
        let gains = if self.mutant == Some(Mutant::NoInputNorms) {
            (&self.ones, &self.ones)
        } else {
            (&self.enorm, &self.hnorm)
        };
        self.k.enqueue_mtp_input(
            stream,
            MtpInputArgs {
                e: &self.emb,
                h: &self.hid,
                enorm: gains.0,
                hnorm: gains.1,
                hidden: d,
                eps: self.eps,
                m,
                streams: 1,
                fault: gpu.unlabelled_sink(),
                out: &mut self.pack,
            },
        )?;
        self.prog.begin(gpu, m)?;
        self.prog
            .lin()
            .enqueue(gpu, (&self.w, &self.eh_proj), &self.pack, m, &mut self.x)?;
        self.prog.enqueue_block(
            gpu,
            &self.w,
            0,
            Some(&self.x),
            &mut MixerCall {
                mixers: &mut self.mixers,
                w: &self.w,
            },
        )?;
        self.prog.enqueue_readout(gpu)?;
        if !head {
            return Ok(None);
        }
        dtod_2d(
            stream,
            (self.prog.taps().readout, (m - 1) * d * 4),
            (self.head.input_mut(), 0),
            Pitched {
                width: d * 4,
                rows: 1,
                dev_pitch: d * 4,
                host_pitch: d * 4,
            },
        )?;
        self.head.enqueue(gpu, w_head)?;
        let ids = self.head.tokens(gpu)?;
        ids.first()
            .copied()
            .map(Some)
            .ok_or_else(|| GpuError::shape(WHAT, "the draft head read no id"))
    }

    /// The draft's output row of its last pass (`[dim]`, its last row of the readout) into row 0
    /// of its hidden rows: the next step's hidden.
    fn keep_output(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let (d, m) = (self.dim, self.prog.rows());
        dtod_2d(
            gpu.stream(),
            (self.prog.taps().readout, (m - 1) * d * 4),
            (&mut self.hid, 0),
            Pitched {
                width: d * 4,
                rows: 1,
                dev_pitch: d * 4,
                host_pitch: d * 4,
            },
        )
    }

    /// The draft's last output row and its head's logits on the host (a gate's read): the normed
    /// output row of the last pass's last row and the head's vocabulary of logits.
    pub fn read_last(&self, gpu: &Gpu) -> Result<(Vec<f32>, Vec<f32>), GpuError> {
        let all = to_host(gpu.stream(), self.prog.taps().readout)?;
        let (d, m) = (self.dim, self.prog.rows());
        let row = all
            .get((m - 1) * d..m * d)
            .ok_or_else(|| GpuError::shape(WHAT, format!("row {m} of the draft's readout")))?
            .to_vec();
        Ok((row, self.head.logits_to_host(gpu)?))
    }
}

impl Body {
    /// Arm the next-token draft of the model of header `hp`: the block `blk.{n_trunk}` read from
    /// `file` (a GGUF holding the block's tensors: the model's own split, or a draft file written
    /// from a folder, which holds no other tensor) onto the
    /// card with its state for `ctx` positions, after the verify heads ([`Body::arm_verify_heads`]).
    /// The plan's `reserve` (`model::arch::mistral5::place::plan_inputs_drafted`'s
    /// `prompt_reserve`) and position scratch at `ctx` must hold the trunk's buffers beside its
    /// terms, the draft's and the verify heads. Load-time only. Refused by name: a file with no next-token block, a load
    /// whose embedding is on the card (the draft reads its rows from the host's table), a load
    /// whose prompt runs as steps, a block of another shape, buffers past the reserve.
    pub fn arm_draft(
        model: &mut GpuModel<Body>,
        (hp, file): (&Hparams, &Split),
        (ctx, reserve): (usize, u64),
    ) -> Result<(), GpuError> {
        let (gpu, w_trunk, body) = model.body_parts(WHAT)?;
        if hp.n_nextn != 1 || hp.n_embd != body.dim {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{} next-token blocks of width {}: the draft is one block of the trunk's {}",
                    hp.n_nextn, hp.n_embd, body.dim
                ),
            ));
        }
        if body.embed.is_none() || body.cap() < 2 {
            return Err(GpuError::shape(
                WHAT,
                "a draft on a load whose embedding is on the card or whose prompt runs as steps: \
                 the draft reads its embedding rows from the host's table and fills its cache \
                 from the prompt's pass",
            ));
        }
        let b = hp.n_trunk;
        let stream = gpu.stream();
        let prefix = format!("blk.{b}.");
        let mut w = Weights::load_where_as(stream, file, |n| n.starts_with(&prefix), &card_of)?;
        let qkv = [names::ATTN_Q, names::ATTN_K, names::ATTN_V].map(|s| nb(b, s));
        let refs: Vec<&str> = qkv.iter().map(String::as_str).collect();
        w.join_rows(stream, &refs, attn_qkv(b))?;
        let kw = [names::INDEXER_K, names::INDEXER_W].map(|s| nb(b, s));
        let refs: Vec<&str> = kw.iter().map(String::as_str).collect();
        w.join_rows(stream, &refs, indexer_kw(b))?;
        let host = |name: &str| -> Result<Vec<f32>, GpuError> {
            to_host(stream, w.f32_buf(WHAT, &nb(b, name))?)
        };
        let attn_norm = host(names::ATTN_NORM)?;
        let ffn_norm = host(names::FFN_NORM)?;
        let short_norm = host(names::SHORTCUT_NORM)?;
        let bias = host(names::EXP_PROBS_B)?;
        let latent_norm = host(names::FFN_LATENT_NORM)?;
        let out_norm = host(names::NEXTN_SHARED_HEAD_NORM)?;
        let enorm = host(names::NEXTN_ENORM)?;
        let hnorm = host(names::NEXTN_HNORM)?;
        if enorm.len() != hp.n_embd || hnorm.len() != hp.n_embd {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "enorm {} and hnorm {} values; want {}",
                    enorm.len(),
                    hnorm.len(),
                    hp.n_embd
                ),
            ));
        }
        let sites = [
            names::FFN_GATE_INP,
            names::FFN_LATENT_DOWN,
            names::FFN_UP_EXPS,
            names::FFN_DOWN_EXPS,
            names::FFN_LATENT_UP,
            names::FFN_UP_SHEXP,
            names::FFN_DOWN_SHEXP,
        ]
        .map(|s| nb(b, s));
        let block = BlockIn {
            attn_reader: ReaderIn {
                read_logit: &PLAIN_READ,
                norm: &attn_norm,
            },
            attn_writer: WriterIn {
                write_logit: &PLAIN_WRITE,
                retention_logit: &PLAIN_WRITE,
            },
            ffn: Some(FfnIn {
                reader: ReaderIn {
                    read_logit: &PLAIN_READ,
                    norm: &ffn_norm,
                },
                writer: WriterIn {
                    write_logit: &PLAIN_WRITE,
                    retention_logit: &PLAIN_WRITE,
                },
                sites: FfnSites::Moe(MoeSites {
                    shortcut: ReaderIn {
                        read_logit: &PLAIN_READ,
                        norm: &short_norm,
                    },
                    gate: &sites[0],
                    bias: &bias,
                    down_proj: &sites[1],
                    experts: [&sites[2], &sites[3]],
                    n_card: N_EXPERT,
                    norm: &latent_norm,
                    up_proj: &sites[4],
                    shared: [&sites[5], &sites[6]],
                }),
            }),
        };
        let wide = WideSpec {
            dim: hp.n_embd,
            streams: 1,
            eps: hp.rms_eps,
            max_forget: 0.0,
            // The trunk's streams are bf16 (Nano: no `residual_in_fp32`); so is the draft's one.
            bf16: true,
        };
        let moe = MoeSpec {
            latent: hp.moe.latent,
            expert_ff: hp.moe.ff,
            shared_ff: hp.moe.shared_ff,
            routed_scale: hp.moe.routed_scale,
            clamp_scale: hp.clamp_scale,
            eps: hp.rms_eps,
            space: BiasSpace::Score,
        };
        let prog = Program::load(
            gpu,
            &w,
            (wide, moe),
            &[block],
            ReaderIn {
                read_logit: &PLAIN_READ,
                norm: &out_norm,
            },
            DRAFT_ROWS,
        )?;
        let dims = Dims {
            dim: hp.n_embd,
            gdp: gdp_shape(
                hp.gdp.n_v_heads,
                (hp.gdp.qk_dim, hp.gdp.v_dim),
                hp.gdp.steps,
            )?,
            gdp_eps: hp.rms_eps,
            index_eps: hp.attn.indexer.eps,
            top_k: hp.attn.indexer.top_k,
        };
        let layer = LayerIn::Attn {
            qkv: attn_qkv(b),
            ikw: indexer_kw(b),
            wq_b: nb(b, names::INDEXER_Q_B),
            wo: nb(b, names::ATTN_OUTPUT),
            q_norm: [host(names::INDEXER_Q_NORM)?, host(names::INDEXER_Q_NORM_B)?],
            k_norm: [host(names::INDEXER_K_NORM)?, host(names::INDEXER_K_NORM_B)?],
        };
        let mixers = Mixers::new(gpu, dims, vec![Some(layer)], (DRAFT_ROWS, ctx))?;
        let d = hp.n_embd;
        let rows = |n: usize| DeviceBuffer::<f32>::zeroed(stream, DRAFT_ROWS * n);
        let draft = Draft {
            prog,
            mixers,
            k: MtpKernels::load(gpu.context())?,
            stage: PinnedStage::new(gpu.context(), WordsAt { cap: DRAFT_ROWS }.total())?,
            emb: rows(d)?,
            hid: rows(d)?,
            pack: rows(2 * d)?,
            x: rows(d)?,
            enorm: DeviceBuffer::from_host(stream, &enorm)?,
            hnorm: DeviceBuffer::from_host(stream, &hnorm)?,
            ones: DeviceBuffer::from_host(stream, &vec![1.0f32; d])?,
            head: Head::with_norm(gpu, w_trunk, hp.rms_eps, 1, HeadNorm::Mixed)?,
            eh_proj: nb(b, names::NEXTN_EH_PROJ),
            dim: d,
            eps: hp.rms_eps,
            mutant: None,
            w,
        };
        stream.synchronize()?;
        // The plan's terms for what is made here: its reserve and its position scratch at `ctx`
        // (the trunk's score rows at its pass rows and the draft's cache, score and key rows).
        let per_pos = PASS_SCORE_ROW * body.cap() as u64 + DRAFT_POS_BYTES;
        let made = body.beside_bytes() + (draft.bytes() + body.verify_head_bytes()) as u64;
        bloomery_gpu::model::refuse_reserve_past(
            WHAT,
            "the draft's buffers",
            reserve + per_pos * ctx as u64,
            made,
            "the trunk's step and pass buffers, the draft's weights, rows, cache and head, and the \
             verify heads, against the plan's reserve and position scratch \
             (model::arch::mistral5::place::plan_inputs_drafted)",
        )?;
        body.draft = Some(draft);
        Ok(())
    }

    /// The armed draft (a gate's reads and mutants).
    pub fn draft_mut(&mut self) -> Result<&mut Draft, GpuError> {
        self.draft.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "an armed draft (Body::arm_draft)",
        })
    }

    /// The draft's cache rows of the trunk pass that just ran over `ids` from `pos` (its readout
    /// rows in place): rows `0 .. ids.len() - 1` read the next ids, the last reads `next` where
    /// the caller knows it (the next unit's first id), else it waits for the first draft
    /// ([`Body::draft`]). In chunks of [`DRAFT_ROWS`] rows, no head. Nothing without a draft.
    pub(super) fn draft_prefill(
        &mut self,
        (gpu, w): (&Gpu, &Weights),
        ids: &[u32],
        pos: u32,
        next: Option<u32>,
    ) -> Result<(), GpuError> {
        let Some(draft) = self.draft.as_mut() else {
            return Ok(());
        };
        let embed = self.embed.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the host's embedding table",
        })?;
        let tokens: Vec<u32> = ids.iter().skip(1).copied().chain(next).collect();
        // The host's embedding rows hold a pass's rows: a chunk is at most those.
        let rows = DRAFT_ROWS.min(self.mixers.cap());
        let readout = self.prog.taps().readout;
        for (c, chunk) in tokens.chunks(rows).enumerate() {
            let at = c * rows;
            let p = pos + at as u32;
            draft.rows((gpu, w), embed, (Some(readout), at), p, (chunk, false))?;
        }
        Ok(())
    }

    /// Draft `k` tokens (`1 ..= DRAFT_ROWS`): the draft's rows of positions `pos .. pos +
    /// next.len()` refreshed from the last trunk pass's readout rows of those positions (the rows a
    /// verify kept, or the prompt's last), row `i` reading `next[i]` (the token the trunk put after
    /// its position, the last the one it just picked); the head over the last row drafts the first
    /// token; then `k - 1` steps, each reading the token the step before drafted and that step's
    /// own output. Refused by name: no draft armed, rows outside the last trunk pass, a draft
    /// past the context.
    pub fn draft(
        model: &mut GpuModel<Body>,
        pos: u32,
        next: &[u32],
        k: usize,
    ) -> Result<Vec<u32>, GpuError> {
        let (gpu, w, body) = model.body_parts(WHAT)?;
        let (p0, m) = body.last_pass;
        let r = next.len();
        if r == 0 || k == 0 || k > DRAFT_ROWS || pos < p0 || pos as usize + r > p0 as usize + m {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{k} drafts off the rows of positions {pos} ..< {}: the last trunk pass ran \
                     {p0} ..< {} (at least one row, 1 ..= {DRAFT_ROWS} drafts)",
                    pos as usize + r,
                    p0 as usize + m
                ),
            ));
        }
        let readout = body.prog.taps().readout;
        let embed = body.embed.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "the host's embedding table",
        })?;
        let draft = body.draft.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "an armed draft (Body::arm_draft)",
        })?;
        let at = (pos - p0) as usize;
        let mut out = Vec::with_capacity(k);
        let mut last = None;
        let rows = DRAFT_ROWS.min(body.mixers.cap());
        for (c, chunk) in next.chunks(rows).enumerate() {
            let head = (c + 1) * rows >= r;
            let p = pos + (c * rows) as u32;
            last = draft.rows(
                (gpu, w),
                embed,
                (Some(readout), at + c * rows),
                p,
                (chunk, head),
            )?;
        }
        let mut tok = last.ok_or_else(|| GpuError::shape(WHAT, "the refresh read no draft"))?;
        out.push(tok);
        for j in 1..k {
            let p = pos + (r - 1 + j) as u32;
            let hidden = if draft.mutant == Some(Mutant::TrunkDepth) {
                // The defect: the trunk's last kept row again, not the draft's own output.
                (Some(readout), at + r - 1)
            } else {
                draft.keep_output(gpu)?;
                (None, 0)
            };
            tok = draft
                .rows((gpu, w), embed, hidden, p, (&[tok], true))?
                .ok_or_else(|| GpuError::shape(WHAT, "a draft step read no id"))?;
            out.push(tok);
        }
        Ok(out)
    }
}

impl Draft {
    /// Set or clear a gate's FAIL-first defect ([`Mutant`]).
    pub fn set_mutant(&mut self, mutant: Option<Mutant>) {
        self.mutant = mutant;
    }
}
