//! Header and tensor verification for Qwen4 (`qwen4exp`) GGUF files on Metal.
//!
//! Validates every tensor shape and weight type before allocation, and computes
//! the exact device byte tally (`Bytes`) for `plan::fit_at` and `room_at_open`.
//! The `per_layer_token_embd.weight` table stays host-resident (zero GPU VRAM)
//! and is decoded per token/pass into the PLE staging buffer.

use gguf::Split;
use gguf::quant::GgmlType;
use model::arch::qwen35moe::hparams::Hparams;
use model::arch::qwen35moe::names::{self, Sub};

use runtime::seqstate::Price;

use crate::checkpoint::{self, Store};
use crate::delta_geom;
use crate::kernels::{PLE_RING_ROWS, QSA_DIM, QSA_HEADS, QSA_POOL, QSA_RING_ROWS, Quant};
use crate::plan::Item;
use crate::session::room::{Bytes, Tally};

/// Family name used in error messages.
pub const WHAT: &str = "qwen4exp";

/// Four gated hyper-connection residual streams.
pub const STREAMS: usize = 4;

/// Maximum tokens per batched prefill pass on Metal.
pub const PASS_ROWS: usize = 64;

/// Maximum rows verified in one speculative verify pass (`1 + MTP_WIDTH`).
pub const VERIFY_ROWS: usize = 4;

/// Maximum draft tokens proposed by the MTP chain (`VERIFY_ROWS - 1`).
pub const MTP_WIDTH: usize = 3;

/// A refusal from the header/tensor check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal(pub String);

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{WHAT}: {}", self.0)
    }
}

/// Embedding weight type on Metal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbedKind {
    Quant(Quant),
    Iq4Nl,
}

impl EmbedKind {
    pub fn of_ggml(ty: GgmlType) -> Option<Self> {
        if ty == GgmlType::IQ4_NL {
            return Some(Self::Iq4Nl);
        }
        let q = Quant::of_ggml(ty)?;
        match q {
            Quant::Q6K | Quant::F32 => None,
            other => Some(Self::Quant(other)),
        }
    }
}

/// A dense projection tensor: name, launch quant, stored GGUF type, `[rows, cols]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Site {
    pub name: String,
    pub quant: Quant,
    pub stored: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl Site {
    pub fn bytes(&self) -> usize {
        self.rows * (self.cols / self.quant.values_per_block()) * self.quant.block_bytes()
    }
}

/// Hyper-connection weights for one sublayer (either merged `down_inject` or split `down` + `inject`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HcSites {
    pub norm: String,
    pub down_inject: Option<Site>,
    pub down: Option<Site>,
    pub inject: Option<Site>,
    pub up: Site,
}

/// PLE layer weights (resident on GPU; the huge n-gram table stays on host).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleSites {
    pub key: Site,
    pub value: Site,
    pub norm_key: String,
    pub norm_query: String,
    pub norm_conv: String,
    pub conv1d: String,
}

/// GDN mixer tensors (supports merged `attn_qkv_gate` / `ssm_beta_alpha` or split).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdnSites {
    pub qkv_gate: Option<Site>,
    pub qkv: Option<Site>,
    pub gate: Option<Site>,
    pub beta_alpha: Option<Site>,
    pub beta: Option<Site>,
    pub alpha: Option<Site>,
    pub conv1d: String,
    pub dt_bias: String,
    pub ssm_a: String,
    pub norm: String,
    pub out: Site,
}

/// QSA selecting-attention mixer tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaSites {
    pub q: Site,
    pub k: Site,
    pub v: Site,
    pub q_norm: String,
    pub k_norm: String,
    pub out: Site,
    pub idx_q: Site,
    pub idx_k: Site,
    pub idx_q_norm: String,
    pub idx_k_norm: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MixerSites {
    Gdn(GdnSites),
    Qsa(QsaSites),
}

/// MoE FFN tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSites {
    pub router: String,
    pub shared_gate_inp: String,
    pub gate_exps: Site,
    pub up_exps: Site,
    pub down_exps: Site,
    pub shared_gate: Site,
    pub shared_up: Site,
    pub shared_down: Site,
}

/// Verified per-layer plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    pub index: usize,
    pub ple: Option<PleSites>,
    pub hc_attn: HcSites,
    pub mixer: MixerSites,
    pub hc_ffn: HcSites,
    pub moe: MoeSites,
}

/// Verified Qwen4 model metadata and tensor plan.
#[derive(Clone, Debug, PartialEq)]
pub struct Checked {
    pub ctx: usize,
    pub ctx_train: usize,
    pub hidden: usize,
    pub wide: usize,
    pub hc_rank: usize,
    pub vocab: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub rot_dims: usize,
    pub rope_base: f32,
    /// `rope.dimension_sections`: the pairs each position axis rotates, which an image's rows
    /// follow (`session::media`); a text row reads one position on every axis.
    pub rope_sections: [u32; 4],
    /// `rope.section_order`: which slot of an image row each section reads.
    pub rope_order: model::arch::qwen35moe::hparams::SectionOrder,
    /// `ple.image_token_id`: the id the PLE hash takes inside an image span only; `None` when
    /// the file carries none (an image is then refused by name).
    pub ple_image: Option<u32>,
    pub eps: f32,
    pub gdn_n_k: usize,
    pub gdn_n_v: usize,
    pub gdn_head: usize,
    pub gdn_conv_taps: usize,
    pub qsa_kept: usize,
    pub n_experts: usize,
    pub n_used: usize,
    pub ff_expert: usize,
    pub ple_layer: usize,
    pub embed_name: String,
    pub embed_kind: EmbedKind,
    pub embed_bytes: usize,
    pub out_hc_norm: String,
    pub out_hc_down: Site,
    pub out_hc_up: Site,
    pub head: Site,
    pub layers: Vec<LayerPlan>,
}

/// Result of checking a file header.
pub struct Outcome {
    pub spec_line: Option<String>,
    pub items: Vec<Item<Refusal>>,
    pub checked: Option<Checked>,
}

impl Outcome {
    pub fn checked_or_first(self) -> Result<Checked, Refusal> {
        if let Some(c) = self.checked {
            return Ok(c);
        }
        let first = self
            .items
            .into_iter()
            .next()
            .map(|i| i.error)
            .unwrap_or_else(|| Refusal("file check failed".to_string()));
        Err(first)
    }
}

impl Checked {
    pub fn gdn_channels(&self) -> usize {
        (2 * self.gdn_n_k + self.gdn_n_v) * self.gdn_head
    }

    pub fn gdn_v_dim(&self) -> usize {
        self.gdn_n_v * self.gdn_head
    }

    pub fn gdn_layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|l| matches!(l.mixer, MixerSites::Gdn(_)))
            .count()
    }

    pub fn qsa_layers(&self) -> usize {
        self.layers.len() - self.gdn_layers()
    }

    /// Exact device byte tally at `self.ctx` rows (`every` is checkpoint spacing).
    pub fn bytes_at(&self, every: u32) -> Result<Bytes, Refusal> {
        let mut weights = Tally::default();
        let mut kv = Tally::default();
        let mut state = Tally::default();
        let mut scratch = Tally::default();
        let mut rows = Tally::default();

        weights.add(self.embed_bytes as u64);
        weights.add((self.wide * 4) as u64); // out_hc_norm
        weights.add(self.out_hc_down.bytes() as u64);
        weights.add(self.out_hc_up.bytes() as u64);
        weights.add(self.head.bytes() as u64);

        let add_hc = |w: &mut Tally, hc: &HcSites| {
            w.add((self.wide * 4) as u64);
            if let Some(di) = &hc.down_inject {
                w.add(di.bytes() as u64);
            } else {
                if let Some(d) = &hc.down {
                    w.add(d.bytes() as u64);
                }
                if let Some(i) = &hc.inject {
                    w.add(i.bytes() as u64);
                }
            }
            w.add(hc.up.bytes() as u64);
        };

        for l in &self.layers {
            if let Some(ple) = &l.ple {
                weights.add(ple.key.bytes() as u64);
                weights.add(ple.value.bytes() as u64);
                weights.add((self.wide * 4) as u64 * 3);
                weights.add((self.wide * 4 * 4) as u64);
            }
            add_hc(&mut weights, &l.hc_attn);
            match &l.mixer {
                MixerSites::Gdn(g) => {
                    if let Some(qg) = &g.qkv_gate {
                        weights.add(qg.bytes() as u64);
                    } else {
                        if let Some(qkv) = &g.qkv {
                            weights.add(qkv.bytes() as u64);
                        }
                        if let Some(gt) = &g.gate {
                            weights.add(gt.bytes() as u64);
                        }
                    }
                    if let Some(ba) = &g.beta_alpha {
                        weights.add(ba.bytes() as u64);
                    } else {
                        if let Some(b) = &g.beta {
                            weights.add(b.bytes() as u64);
                        }
                        if let Some(a) = &g.alpha {
                            weights.add(a.bytes() as u64);
                        }
                    }
                    weights.add((self.gdn_channels() * self.gdn_conv_taps * 4) as u64);
                    weights.add((self.gdn_n_v * 4) as u64 * 2);
                    weights.add((self.gdn_head * 4) as u64);
                    weights.add(g.out.bytes() as u64);

                    // Recurrent state + conv ring (RING_ROWS = 11 rows)
                    state.add((self.gdn_n_v * self.gdn_head * self.gdn_head * 4) as u64);
                    state.add((crate::kernels::RING_ROWS * self.gdn_channels() * 4) as u64);
                }
                MixerSites::Qsa(q) => {
                    weights.add(q.q.bytes() as u64);
                    weights.add(q.k.bytes() as u64);
                    weights.add(q.v.bytes() as u64);
                    weights.add((self.head_dim * 4) as u64 * 2);
                    weights.add(q.out.bytes() as u64);
                    weights.add(q.idx_q.bytes() as u64);
                    weights.add(q.idx_k.bytes() as u64);
                    weights.add((QSA_DIM * 4) as u64 * 2);

                    // KV planes (f16) + raw key ring + pooled keys
                    let plane = (self.n_kv * self.ctx * self.head_dim * 2) as u64;
                    kv.add(plane);
                    kv.add(plane);
                    kv.add((QSA_RING_ROWS * QSA_DIM * 2) as u64);
                    let pools = self.ctx / QSA_POOL;
                    kv.add((pools.max(1) * QSA_DIM * 2) as u64);
                }
            }
            add_hc(&mut weights, &l.hc_ffn);
            weights.add((self.n_experts * self.hidden * 4) as u64);
            weights.add((self.hidden * 4) as u64);
            weights.add(l.moe.gate_exps.bytes() as u64);
            weights.add(l.moe.up_exps.bytes() as u64);
            weights.add(l.moe.down_exps.bytes() as u64);
            weights.add(l.moe.shared_gate.bytes() as u64);
            weights.add(l.moe.shared_up.bytes() as u64);
            weights.add(l.moe.shared_down.bytes() as u64);
        }

        // PLE conv ring + RoPE table
        state.add((PLE_RING_ROWS * self.wide * 4) as u64);
        scratch.add((self.ctx * self.rot_dims * 4) as u64);
        // Logits + step/pass scratch (conservative upper bound)
        scratch.add((self.vocab * 4) as u64);
        rows.add((PASS_ROWS * self.wide * 4 * 6) as u64);
        rows.add((PASS_ROWS * self.gdn_channels() * 4 * 3) as u64);
        rows.add((PASS_ROWS * (self.n_used + 1) * self.hidden * 4) as u64);

        let stores = self.checkpoint_stores();
        let point = checkpoint::point_bytes(&stores).map_err(|e| Refusal(e.to_string()))?;
        let budget = Price {
            point_bytes: point,
            every,
        }
        .budget(self.ctx as u64)
        .map_err(|e| Refusal(format!("checkpoints at {} rows: {e}", self.ctx)))?;
        let mut copies = Tally::default();
        if let Some(n) = budget.checked_div(point) {
            for _ in 0..n {
                for &store in &stores {
                    copies.add(store.bytes());
                }
            }
        }

        Ok(Bytes {
            weights,
            kv,
            state,
            scratch,
            rows,
            pipelines: Tally::default(),
            copies,
        })
    }

    /// Recurrent and ring stores copied at every checkpoint (KV planes are
    /// append-only and stay valid on cut).
    pub(crate) fn checkpoint_stores(&self) -> Vec<Store> {
        let mut stores = Vec::with_capacity(1 + 2 * self.n_layer);
        stores.push(Store::F32(PLE_RING_ROWS * self.wide));
        for l in &self.layers {
            match &l.mixer {
                MixerSites::Gdn(_) => {
                    stores.push(Store::F32(self.gdn_n_v * self.gdn_head * self.gdn_head));
                    stores.push(Store::F32(crate::kernels::RING_ROWS * self.gdn_channels()));
                }
                MixerSites::Qsa(_) => {
                    stores.push(Store::U16(QSA_RING_ROWS * QSA_DIM));
                }
            }
        }
        stores
    }
}

pub(super) fn find_site(
    split: &Split,
    name: String,
    rows: usize,
    cols: usize,
) -> Result<Site, Refusal> {
    let Some((_, t)) = split.find(&name) else {
        return Err(Refusal(format!("missing tensor {name}")));
    };
    let (d0, d1) = (
        t.dims.first().copied().unwrap_or(0) as usize,
        t.dims.get(1).copied().unwrap_or(0) as usize,
    );
    if d0 != cols || d1 != rows {
        return Err(Refusal(format!(
            "{name}: shape [{d0}, {d1}] != expected [{cols}, {rows}]"
        )));
    }
    let quant = match t.ty {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => Quant::F32,
        other => Quant::of_ggml(other).ok_or_else(|| {
            Refusal(format!(
                "{name}: unsupported weight type {other:?} on Metal"
            ))
        })?,
    };
    if !cols.is_multiple_of(quant.values_per_block()) {
        return Err(Refusal(format!(
            "{name}: cols {cols} not a multiple of block size {}",
            quant.values_per_block()
        )));
    }
    Ok(Site {
        name,
        quant,
        stored: t.ty,
        rows,
        cols,
    })
}

pub(super) fn find_stack(
    split: &Split,
    name: String,
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Site, Refusal> {
    let Some((_, t)) = split.find(&name) else {
        return Err(Refusal(format!("missing tensor {name}")));
    };
    let (d0, d1, d2) = (
        t.dims.first().copied().unwrap_or(0) as usize,
        t.dims.get(1).copied().unwrap_or(0) as usize,
        t.dims.get(2).copied().unwrap_or(0) as usize,
    );
    if d0 != cols || d1 != rows || d2 != experts {
        return Err(Refusal(format!(
            "{name}: shape [{d0}, {d1}, {d2}] != expected [{cols}, {rows}, {experts}]"
        )));
    }
    let quant = Quant::of_ggml(t.ty).ok_or_else(|| {
        Refusal(format!(
            "{name}: unsupported routed expert type {:?} on Metal",
            t.ty
        ))
    })?;
    if quant == Quant::F32 {
        return Err(Refusal(format!("{name}: F32 routed experts unsupported")));
    }
    Ok(Site {
        name,
        quant,
        stored: t.ty,
        rows: experts * rows,
        cols,
    })
}

pub(super) fn find_f32(split: &Split, name: String, want_elems: usize) -> Result<String, Refusal> {
    let Some((_, t)) = split.find(&name) else {
        return Err(Refusal(format!("missing tensor {name}")));
    };
    let elems: usize = t.dims.iter().map(|&d| d as usize).product();
    if elems != want_elems {
        return Err(Refusal(format!(
            "{name}: {elems} elements != expected {want_elems}"
        )));
    }
    if !matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        return Err(Refusal(format!(
            "{name}: expected F32/F16/BF16, got {:?}",
            t.ty
        )));
    }
    Ok(name)
}

/// Validate one Hyper-Connection (HC) sub-block (`Attn` or `Ffn`) of layer `l` in `split`.
pub(super) fn check_hc_site(
    split: &Split,
    l: usize,
    sub: Sub,
    wide: usize,
    hc_rank: usize,
) -> Result<HcSites, Refusal> {
    let norm = find_f32(split, names::hc_norm(l, sub), wide)?;
    let di_name = names::hc_down_inject(l, sub);
    let (down_inject, down, inject) = if split.find(&di_name).is_some() {
        (
            Some(find_site(split, di_name, hc_rank + STREAMS, wide)?),
            None,
            None,
        )
    } else {
        (
            None,
            Some(find_site(split, names::hc_down(l, sub), hc_rank, wide)?),
            Some(find_site(split, names::hc_inject(l, sub), STREAMS, wide)?),
        )
    };
    let up = find_site(split, names::hc_up(l, sub), wide, hc_rank)?;
    Ok(HcSites {
        norm,
        down_inject,
        down,
        inject,
        up,
    })
}

/// Check a Qwen4 (`qwen4exp`) GGUF file at `ctx` positions.
pub fn check(split: &Split, ctx: usize) -> Outcome {
    let mut items = Vec::new();
    let mut refuse = |msg: String| {
        items.push(Item {
            layer: None,
            error: Refusal(msg),
        });
    };

    let hp = match Hparams::read(split) {
        Ok(h) => h,
        Err(e) => {
            refuse(format!("hparams: {e}"));
            return Outcome {
                spec_line: None,
                items,
                checked: None,
            };
        }
    };

    let Some(exp) = hp.exp.as_ref() else {
        refuse("file has no qwen4exp metadata".to_string());
        return Outcome {
            spec_line: None,
            items,
            checked: None,
        };
    };

    let hidden = hp.n_embd;
    let wide = STREAMS * hidden;
    let hc_rank = exp.hc_rank;
    let n_layer = hp.n_trunk;
    let n_head = hp.n_head;
    let n_kv = hp.n_head_kv;
    let head_dim = hp.head_dim;
    let rot_dims = hp.rope_dims;
    let rope_base = hp.rope_base;
    let eps = hp.rms_eps;
    let gdn_n_k = hp.k_heads;
    let gdn_n_v = hp.v_heads;
    let gdn_head = hp.state;
    let gdn_conv_taps = hp.conv;
    let n_experts = hp.n_expert;
    let n_used = hp.n_used;
    let ff_expert = hp.expert_ff;
    let ple_layer = exp.ple.map_or(1, |p| p.layer);
    let qsa_kept = exp.idx_top_k;

    // Verify geometry matches compiled `QWEN4_35B_A3B` Metal instance.
    if hidden != 2048
        || exp.hc_streams != STREAMS
        || n_head != 16
        || n_kv != 2
        || head_dim != 256
        || rot_dims != 64
        || gdn_n_k != 16
        || gdn_n_v != 32
        || gdn_head != 128
        || gdn_conv_taps != delta_geom::CONV_TAPS
        || n_experts != 256
        || n_used != 8
        || ff_expert != 512
    {
        refuse(format!(
            "geometry (H={hidden}, streams={}, heads={n_head}/{n_kv}x{head_dim}, gdn={gdn_n_k}/{gdn_n_v}x{gdn_head}, \
             moe={n_experts}x{ff_expert} top-{n_used}) does not match QWEN4_35B_A3B Metal instance",
            exp.hc_streams
        ));
        return Outcome {
            spec_line: None,
            items,
            checked: None,
        };
    }

    let ctx_train = hp.n_ctx_train;
    if ctx == 0 || ctx > ctx_train {
        refuse(format!("ctx {ctx} outside 1..={ctx_train}"));
    }

    let embed_name = names::token_embd();
    let (vocab, embed_kind, embed_bytes) = match split.find(&embed_name) {
        Some((_, t)) => {
            let v = t.dims.get(1).copied().unwrap_or(0) as usize;
            let c = t.dims.first().copied().unwrap_or(0) as usize;
            if c != hidden {
                refuse(format!("{embed_name}: cols {c} != {hidden}"));
            }
            match EmbedKind::of_ggml(t.ty) {
                Some(k) => (v, k, t.nbytes as usize),
                None => {
                    refuse(format!(
                        "{embed_name}: unsupported embedding type {:?} on Metal",
                        t.ty
                    ));
                    (v, EmbedKind::Iq4Nl, 0)
                }
            }
        }
        None => {
            refuse(format!("missing tensor {embed_name}"));
            (0, EmbedKind::Iq4Nl, 0)
        }
    };

    let spec_line = Some(format!(
        "qwen4exp layers={n_layer} H={hidden} streams={STREAMS} rank={hc_rank} \
         experts={n_experts}x{ff_expert} top={n_used} vocab={vocab} ctx={ctx}/{ctx_train}"
    ));

    if split.find(&names::per_layer_token_embd()).is_none() {
        refuse(format!("missing tensor {}", names::per_layer_token_embd()));
    }

    let out_hc_norm = match find_f32(split, names::output_hc_norm(), wide) {
        Ok(n) => n,
        Err(e) => {
            refuse(e.0);
            String::new()
        }
    };
    let out_hc_down = match find_site(split, names::output_hc_down(), hc_rank, wide) {
        Ok(s) => s,
        Err(e) => {
            refuse(e.0);
            return Outcome {
                spec_line,
                items,
                checked: None,
            };
        }
    };
    let out_hc_up = match find_site(split, names::output_hc_up(), wide, hc_rank) {
        Ok(s) => s,
        Err(e) => {
            refuse(e.0);
            return Outcome {
                spec_line,
                items,
                checked: None,
            };
        }
    };
    let head = match find_site(split, names::output(), vocab, hidden) {
        Ok(s) => {
            if matches!(s.quant, Quant::Q4K | Quant::F32) {
                refuse(format!(
                    "{}: Metal head kernel does not accept {:?}",
                    s.name, s.quant
                ));
            }
            s
        }
        Err(e) => {
            refuse(e.0);
            return Outcome {
                spec_line,
                items,
                checked: None,
            };
        }
    };

    let check_hc = |l: usize, sub: Sub| check_hc_site(split, l, sub, wide, hc_rank);

    let gdn_ch = (2 * gdn_n_k + gdn_n_v) * gdn_head;
    let gdn_v = gdn_n_v * gdn_head;
    let mut layers = Vec::with_capacity(n_layer);

    for l in 0..n_layer {
        let ple = if l == ple_layer {
            match (|| -> Result<PleSites, Refusal> {
                Ok(PleSites {
                    key: find_site(split, names::ple_key(l), wide, hidden)?,
                    value: find_site(split, names::ple_value(l), hidden, hidden)?,
                    norm_key: find_f32(split, names::ple_norm_key(l), wide)?,
                    norm_query: find_f32(split, names::ple_norm_query(l), wide)?,
                    norm_conv: find_f32(split, names::ple_norm_conv(l), wide)?,
                    conv1d: find_f32(split, names::ple_conv1d(l), wide * 4)?,
                })
            })() {
                Ok(p) => Some(p),
                Err(e) => {
                    refuse(e.0);
                    None
                }
            }
        } else {
            None
        };

        let hc_attn = match check_hc(l, Sub::Attn) {
            Ok(h) => h,
            Err(e) => {
                refuse(e.0);
                return Outcome {
                    spec_line,
                    items,
                    checked: None,
                };
            }
        };

        let is_qsa = split.find(&names::attn_q(l)).is_some();
        let mixer = if is_qsa {
            match (|| -> Result<QsaSites, Refusal> {
                Ok(QsaSites {
                    q: find_site(split, names::attn_q(l), n_head * head_dim * 2, hidden)?,
                    k: find_site(split, names::attn_k(l), n_kv * head_dim, hidden)?,
                    v: find_site(split, names::attn_v(l), n_kv * head_dim, hidden)?,
                    q_norm: find_f32(split, names::attn_q_norm(l), head_dim)?,
                    k_norm: find_f32(split, names::attn_k_norm(l), head_dim)?,
                    out: find_site(split, names::attn_output(l), hidden, n_head * head_dim)?,
                    idx_q: find_site(split, names::indexer_q_proj(l), QSA_HEADS * QSA_DIM, hidden)?,
                    idx_k: find_site(split, names::indexer_k_proj(l), QSA_DIM, hidden)?,
                    idx_q_norm: find_f32(split, names::indexer_q_norm(l), QSA_DIM)?,
                    idx_k_norm: find_f32(split, names::indexer_k_norm(l), QSA_DIM)?,
                })
            })() {
                Ok(q) => MixerSites::Qsa(q),
                Err(e) => {
                    refuse(e.0);
                    return Outcome {
                        spec_line,
                        items,
                        checked: None,
                    };
                }
            }
        } else {
            match (|| -> Result<GdnSites, Refusal> {
                let qg_name = names::attn_qkv_gate(l);
                let (qkv_gate, qkv, gate) = if split.find(&qg_name).is_some() {
                    (
                        Some(find_site(split, qg_name, gdn_ch + gdn_v, hidden)?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(find_site(split, names::attn_qkv(l), gdn_ch, hidden)?),
                        Some(find_site(split, names::attn_gate(l), gdn_v, hidden)?),
                    )
                };
                let ba_name = names::ssm_beta_alpha(l);
                let (beta_alpha, beta, alpha) = if split.find(&ba_name).is_some() {
                    (
                        Some(find_site(split, ba_name, 2 * gdn_n_v, hidden)?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(find_site(split, names::ssm_beta(l), gdn_n_v, hidden)?),
                        Some(find_site(split, names::ssm_alpha(l), gdn_n_v, hidden)?),
                    )
                };
                Ok(GdnSites {
                    qkv_gate,
                    qkv,
                    gate,
                    beta_alpha,
                    beta,
                    alpha,
                    conv1d: find_f32(split, names::ssm_conv1d(l), gdn_ch * gdn_conv_taps)?,
                    dt_bias: find_f32(split, names::ssm_dt_bias(l), gdn_n_v)?,
                    ssm_a: find_f32(split, names::ssm_a(l), gdn_n_v)?,
                    norm: find_f32(split, names::ssm_norm(l), gdn_head)?,
                    out: find_site(split, names::ssm_out(l), hidden, gdn_v)?,
                })
            })() {
                Ok(g) => MixerSites::Gdn(g),
                Err(e) => {
                    refuse(e.0);
                    return Outcome {
                        spec_line,
                        items,
                        checked: None,
                    };
                }
            }
        };

        let hc_ffn = match check_hc(l, Sub::Ffn) {
            Ok(h) => h,
            Err(e) => {
                refuse(e.0);
                return Outcome {
                    spec_line,
                    items,
                    checked: None,
                };
            }
        };

        let moe = match (|| -> Result<MoeSites, Refusal> {
            Ok(MoeSites {
                router: find_f32(split, names::ffn_gate_inp(l), n_experts * hidden)?,
                shared_gate_inp: find_f32(split, names::ffn_gate_inp_shexp(l), hidden)?,
                gate_exps: find_stack(
                    split,
                    names::ffn_gate_exps(l),
                    n_experts,
                    ff_expert,
                    hidden,
                )?,
                up_exps: find_stack(split, names::ffn_up_exps(l), n_experts, ff_expert, hidden)?,
                down_exps: find_stack(
                    split,
                    names::ffn_down_exps(l),
                    n_experts,
                    hidden,
                    ff_expert,
                )?,
                shared_gate: find_site(split, names::ffn_gate_shexp(l), ff_expert, hidden)?,
                shared_up: find_site(split, names::ffn_up_shexp(l), ff_expert, hidden)?,
                shared_down: find_site(split, names::ffn_down_shexp(l), hidden, ff_expert)?,
            })
        })() {
            Ok(m) => m,
            Err(e) => {
                refuse(e.0);
                return Outcome {
                    spec_line,
                    items,
                    checked: None,
                };
            }
        };

        layers.push(LayerPlan {
            index: l,
            ple,
            hc_attn,
            mixer,
            hc_ffn,
            moe,
        });
    }

    if !items.is_empty() {
        return Outcome {
            spec_line,
            items,
            checked: None,
        };
    }

    let _ = QSA_POOL;
    Outcome {
        spec_line,
        items,
        checked: Some(Checked {
            ctx,
            ctx_train,
            hidden,
            wide,
            hc_rank,
            vocab,
            n_layer,
            n_head,
            n_kv,
            head_dim,
            rot_dims,
            rope_base,
            rope_sections: hp.rope_sections,
            rope_order: hp.rope_order,
            ple_image: exp.ple.and_then(|p| p.image),
            eps,
            gdn_n_k,
            gdn_n_v,
            gdn_head,
            gdn_conv_taps,
            qsa_kept,
            n_experts,
            n_used,
            ff_expert,
            ple_layer,
            embed_name,
            embed_kind,
            embed_bytes,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            head,
            layers,
        }),
    }
}

/// Check the file and its room against `free` bytes of device memory.
pub fn check_room(split: &Split, ctx: usize, free: Result<u64, String>) -> Outcome {
    let mut outcome = check(split, ctx);
    let Some(checked) = outcome.checked.as_ref() else {
        return outcome;
    };
    match free {
        Ok(avail) => {
            if let Err(e) = crate::session::room::room(
                &super::plan::File(split),
                checked,
                super::session::CHECKPOINT_EVERY,
                avail,
            ) {
                outcome.items.push(Item {
                    layer: None,
                    error: e,
                });
                outcome.checked = None;
            }
        }
        Err(why) => {
            outcome.items.push(Item {
                layer: None,
                error: Refusal(format!("device free bytes unreadable ({why})")),
            });
            outcome.checked = None;
        }
    }
    outcome
}
