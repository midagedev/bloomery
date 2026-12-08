//! Qwen4 (`qwen4exp`) Metal MTP draft layer and [`runtime::mtp::Host`].
//!
//! Loads the official `blk.{n_layer}.*` next-token layer either directly from
//! the target GGUF (`path = None`) or from a standalone MTP sidecar GGUF
//! (`path = Some(file)`, e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`), borrowing the
//! target's resident `token_embd`, `rope`, and `output` head.
//!
//! - `WalkMode::Store` (up to [`STORE_ROWS`] rows): embeds tokens, packs
//!   `[rms(e)·enorm | rms(h)·hnorm[s]]`, runs `eh_proj` (`4·m` rows) and
//!   attention HC mix, projects `K`/`V`, and appends to the dense f16 KV cache
//!   (`attention_append_rows`).
//! - `Host::chain` (`WIDTH = 3`): runs refresh rows `0..n-1` store-only, runs
//!   refresh row `n-1` whole (dense gated GQA -> MoE -> `hc_head` -> target
//!   head), then chains `0..c.own` own steps reading the GPU-written token id
//!   and `l_out` hidden state — all in one command buffer and one settle.

use std::path::Path;
use std::sync::Arc;

use bloomery_device::fault::FaultWord;
use bloomery_device::{Elems, Stream, Window};
use gguf::Split;
use model::arch::qwen35moe::names::{self, Sub};
use runtime::mtp::{Chain, Exec, Hidden, Host, HostSink, MtpDraft, Walk, WalkMode};
use runtime::prompt::CallEnd;

use super::arena::{HcBufs, MoeBufs, ProjBuf, load_f32, load_hc, load_moe, load_proj, zeroed};
use super::check::{
    Checked, EmbedKind, HcSites, MTP_WIDTH, MoeSites, PASS_ROWS, Refusal, STREAMS, Site,
    VERIFY_ROWS, find_f32, find_site, find_stack,
};
use super::ops::{all, all_mut, encode_hc_body, encode_moe, encode_proj, win, win_mut};
use super::session::{MtpArena, Session, SessionError, refuse};
use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::encode::ComputeEncoder;
use crate::kernels::{
    AttentionAppendRowsParams, AttentionRowsParams, AttnCache, EmbedParams, Geometry,
    HEAD_SIMD_GROUPS, HcLoParams, HcMixParams, HcNormMode, HcNormParams, HeadParams, Kernels,
    LoadNorm, MtpPackStreamsParams, SEGMENT_CAP, segments_for_keys,
};
use crate::residency::Alloc;
use crate::session::prompt::prompt_call;

/// Maximum rows in one store walk (`4 * STORE_ROWS * 4096 == PASS_ROWS * wide`,
/// fitting the target's `scratch.gemm_f16` with no extra cast buffer).
pub const STORE_ROWS: usize = 32;

const _: () = {
    let () = <Session as Host>::FITS;
    assert!(
        <Session as Host>::STORE_ROWS >= <Session as Host>::WALK_ROWS,
        "MTP store walk must cover at least WALK_ROWS"
    );
};

/// Device bytes allocated by [`Session::open_mtp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpOpened {
    /// Draft layer weights and norm gains.
    pub weight_bytes: u64,
    /// Draft layer dense f16 KV cache.
    pub kv_bytes: u64,
}

/// Verified tensor plan for the Qwen4 MTP layer (`blk.{layer}.*`).
struct MtpSites {
    layer: usize,
    enorm: String,
    hnorm: String,
    eh_proj: Site,
    hc_attn: HcSites,
    q: Site,
    k: Site,
    v: Site,
    q_norm: String,
    k_norm: String,
    out: Site,
    hc_ffn: HcSites,
    moe: MoeSites,
    hc_head_norm: String,
    hc_head_down: Site,
    hc_head_up: Site,
}

impl MtpSites {
    fn weight_bytes(&self, c: &Checked) -> u64 {
        let mut total = 0u64;
        let add_hc = |total: &mut u64, hc: &HcSites| {
            *total += (c.wide * 4) as u64;
            if let Some(di) = &hc.down_inject {
                *total += di.bytes() as u64;
            } else {
                if let Some(d) = &hc.down {
                    *total += d.bytes() as u64;
                }
                if let Some(i) = &hc.inject {
                    *total += i.bytes() as u64;
                }
            }
            *total += hc.up.bytes() as u64;
        };
        total += (c.hidden * 4) as u64; // enorm
        total += (c.wide * 4) as u64; // hnorm
        total += self.eh_proj.bytes() as u64;
        add_hc(&mut total, &self.hc_attn);
        total += self.q.bytes() as u64;
        total += self.k.bytes() as u64;
        total += self.v.bytes() as u64;
        total += (c.head_dim * 4 * 2) as u64; // q_norm + k_norm
        total += self.out.bytes() as u64;
        add_hc(&mut total, &self.hc_ffn);
        total += ((c.n_experts + 1) * c.hidden * 4 * 2) as u64; // router + shared + concatenated
        total += self.moe.gate_exps.bytes() as u64;
        total += self.moe.up_exps.bytes() as u64;
        total += self.moe.down_exps.bytes() as u64;
        total += self.moe.shared_gate.bytes() as u64;
        total += self.moe.shared_up.bytes() as u64;
        total += self.moe.shared_down.bytes() as u64;
        total += (c.wide * 4) as u64; // hc_head_norm
        total += self.hc_head_down.bytes() as u64;
        total += self.hc_head_up.bytes() as u64;
        total
    }
}

fn check_mtp_sites(split: &Split, c: &Checked, standalone: bool) -> Result<MtpSites, SessionError> {
    let layer = if split
        .find(&format!("blk.{}.nextn.eh_proj.weight", c.n_layer))
        .is_some()
    {
        c.n_layer
    } else if standalone && split.find("blk.0.nextn.eh_proj.weight").is_some() {
        0
    } else {
        return Err(refuse(format!(
            "MTP draft layer missing: expected blk.{}.nextn.eh_proj.weight",
            c.n_layer
        )));
    };
    let b = |stem: &str| format!("blk.{layer}.{stem}");
    let map_err = |e: Refusal| refuse(format!("MTP layer {layer}: {}", e.0));

    let enorm = find_f32(split, b("nextn.enorm.weight"), c.hidden).map_err(map_err)?;
    let hnorm = find_f32(split, b("nextn.hnorm.weight"), c.wide).map_err(map_err)?;
    let eh_proj =
        find_site(split, b("nextn.eh_proj.weight"), c.hidden, 2 * c.hidden).map_err(map_err)?;
    let hc_attn =
        super::check::check_hc_site(split, layer, Sub::Attn, c.wide, c.hc_rank).map_err(map_err)?;
    let q = find_site(
        split,
        names::attn_q(layer),
        c.n_head * c.head_dim * 2,
        c.hidden,
    )
    .map_err(map_err)?;
    let k =
        find_site(split, names::attn_k(layer), c.n_kv * c.head_dim, c.hidden).map_err(map_err)?;
    let v =
        find_site(split, names::attn_v(layer), c.n_kv * c.head_dim, c.hidden).map_err(map_err)?;
    let q_norm = find_f32(split, names::attn_q_norm(layer), c.head_dim).map_err(map_err)?;
    let k_norm = find_f32(split, names::attn_k_norm(layer), c.head_dim).map_err(map_err)?;
    let out = find_site(
        split,
        names::attn_output(layer),
        c.hidden,
        c.n_head * c.head_dim,
    )
    .map_err(map_err)?;
    let hc_ffn =
        super::check::check_hc_site(split, layer, Sub::Ffn, c.wide, c.hc_rank).map_err(map_err)?;
    let moe = MoeSites {
        router: find_f32(split, names::ffn_gate_inp(layer), c.n_experts * c.hidden)
            .map_err(map_err)?,
        shared_gate_inp: find_f32(split, names::ffn_gate_inp_shexp(layer), c.hidden)
            .map_err(map_err)?,
        gate_exps: find_stack(
            split,
            names::ffn_gate_exps(layer),
            c.n_experts,
            c.ff_expert,
            c.hidden,
        )
        .map_err(map_err)?,
        up_exps: find_stack(
            split,
            names::ffn_up_exps(layer),
            c.n_experts,
            c.ff_expert,
            c.hidden,
        )
        .map_err(map_err)?,
        down_exps: find_stack(
            split,
            names::ffn_down_exps(layer),
            c.n_experts,
            c.hidden,
            c.ff_expert,
        )
        .map_err(map_err)?,
        shared_gate: find_site(split, names::ffn_gate_shexp(layer), c.ff_expert, c.hidden)
            .map_err(map_err)?,
        shared_up: find_site(split, names::ffn_up_shexp(layer), c.ff_expert, c.hidden)
            .map_err(map_err)?,
        shared_down: find_site(split, names::ffn_down_shexp(layer), c.hidden, c.ff_expert)
            .map_err(map_err)?,
    };
    let hc_head_norm = find_f32(split, b("nextn.hc_head_norm.weight"), c.wide).map_err(map_err)?;
    let hc_head_down =
        find_site(split, b("nextn.hc_head_down.weight"), c.hc_rank, c.wide).map_err(map_err)?;
    let hc_head_up =
        find_site(split, b("nextn.hc_head_up.weight"), c.wide, c.hc_rank).map_err(map_err)?;

    Ok(MtpSites {
        layer,
        enorm,
        hnorm,
        eh_proj,
        hc_attn,
        q,
        k,
        v,
        q_norm,
        k_norm,
        out,
        hc_ffn,
        moe,
        hc_head_norm,
        hc_head_down,
        hc_head_up,
    })
}

/// GPU weights, dense KV cache, and working buffers for the Qwen4 MTP layer.
pub(super) struct MtpBufs {
    enorm: MetalBuffer<f32>,
    hnorm: MetalBuffer<f32>,
    eh_proj: ProjBuf,
    hc_attn: HcBufs,
    q: ProjBuf,
    k: ProjBuf,
    v: ProjBuf,
    q_norm: MetalBuffer<f32>,
    k_norm: MetalBuffer<f32>,
    out: ProjBuf,
    hc_ffn: HcBufs,
    moe: MoeBufs,
    hc_head_norm: MetalBuffer<f32>,
    hc_head_down: ProjBuf,
    hc_head_up: ProjBuf,
    /// Dense f16 KV cache planes `[n_kv][ctx][head_dim]`.
    k_cache: MetalBuffer<u16>,
    v_cache: MetalBuffer<u16>,
    /// Split-K attention partials and fold tickets.
    attn_partials: MetalBuffer<f32>,
    attn_ticket: MetalBuffer<u32>,
    /// Packed `eh_proj` inputs `[STORE_ROWS * STREAMS * 2 * hidden]`.
    pack: MetalBuffer<f32>,
    /// Draft's own 4-stream hidden output `l_out` (`[wide]`) for chained `own` steps.
    own_h: MetalBuffer<f32>,
    /// Host-uploaded hidden row (`[wide]`) for `Hidden::Host`.
    host_h: MetalBuffer<f32>,
    /// GPU-written token ids for a chain (`[MTP_WIDTH]`).
    chain_ids: MetalBuffer<u32>,
}

/// Positions of the current sequence held in the draft's KV cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Held(usize);

impl Held {
    pub(super) fn get(self) -> usize {
        self.0
    }

    pub(super) fn empty(&mut self) {
        self.0 = 0;
    }

    pub(super) fn cut_to(&mut self, pos: u32) {
        self.0 = self.0.min(pos as usize);
    }

    fn start(&mut self, pos0: u32) -> Result<(), SessionError> {
        if pos0 == 0 {
            self.0 = 0;
        }
        if pos0 as usize > self.0 {
            return Err(refuse(format!(
                "MTP walk from position {pos0}: draft cache only holds positions below {}",
                self.0
            )));
        }
        Ok(())
    }

    fn walked(&mut self, pos0: u32, rows: usize) {
        self.0 = self.0.max(pos0 as usize + rows);
    }
}

pub(super) struct MtpState {
    bufs: MtpBufs,
    layer: u32,
    pub(super) held: Held,
}

impl MtpState {
    fn load(
        alloc: &Alloc<'_>,
        split: &Split,
        c: &Checked,
        geom: &Geometry,
        sites: &MtpSites,
    ) -> Result<(Self, MtpOpened), SessionError> {
        let plane = c.n_kv * c.ctx * c.head_dim;
        let partials = geom
            .attn
            .partials_len(SEGMENT_CAP)
            .ok_or_else(|| refuse("MTP attention partials wrap"))?;
        let bufs = MtpBufs {
            enorm: load_f32(alloc, split, &sites.enorm, c.hidden)?,
            hnorm: load_f32(alloc, split, &sites.hnorm, c.wide)?,
            eh_proj: load_proj(alloc, split, &sites.eh_proj)?,
            hc_attn: load_hc(alloc, split, &sites.hc_attn, c.wide)?,
            q: load_proj(alloc, split, &sites.q)?,
            k: load_proj(alloc, split, &sites.k)?,
            v: load_proj(alloc, split, &sites.v)?,
            q_norm: load_f32(alloc, split, &sites.q_norm, c.head_dim)?,
            k_norm: load_f32(alloc, split, &sites.k_norm, c.head_dim)?,
            out: load_proj(alloc, split, &sites.out)?,
            hc_ffn: load_hc(alloc, split, &sites.hc_ffn, c.wide)?,
            moe: load_moe(alloc, split, c, &sites.moe)?,
            hc_head_norm: load_f32(alloc, split, &sites.hc_head_norm, c.wide)?,
            hc_head_down: load_proj(alloc, split, &sites.hc_head_down)?,
            hc_head_up: load_proj(alloc, split, &sites.hc_head_up)?,
            k_cache: zeroed(alloc, plane)?,
            v_cache: zeroed(alloc, plane)?,
            attn_partials: zeroed(alloc, partials)?,
            attn_ticket: zeroed(alloc, c.n_kv)?,
            pack: zeroed(alloc, STORE_ROWS * STREAMS * 2 * c.hidden)?,
            own_h: zeroed(alloc, c.wide)?,
            host_h: zeroed(alloc, c.wide)?,
            chain_ids: zeroed(alloc, MTP_WIDTH)?,
        };
        let opened = MtpOpened {
            weight_bytes: sites.weight_bytes(c),
            kv_bytes: (plane * 2 * 2) as u64,
        };
        let layer = u32::try_from(sites.layer).map_err(|_| refuse("MTP layer index wraps u32"))?;
        Ok((
            Self {
                bufs,
                layer,
                held: Held::default(),
            },
            opened,
        ))
    }

    pub(super) fn reset(&mut self) {
        self.held.empty();
    }
}

/// Encode target token embedding of `ids` (`m` tokens) into `s.emb[0..m*h]`.
#[allow(clippy::too_many_arguments)]
fn encode_embed<'w>(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    embed: &MetalBuffer<u8>,
    ids: Window<'w, u32, MetalDevice>,
    emb: &mut MetalBuffer<f32>,
    fault: &crate::fault::MetalFaultWord,
    layer: u32,
) -> Result<(), SessionError> {
    let m = ids.len().get();
    let h = c.hidden;
    match c.embed_kind {
        EmbedKind::Iq4Nl => k.embed_iq4_nl(
            enc,
            all(embed)?,
            c.vocab,
            h,
            ids,
            win_mut(emb, 0, m * h)?,
            fault,
            layer,
        )?,
        EmbedKind::Quant(q) => k.embed(
            enc,
            EmbedParams {
                quant: q,
                table: all(embed)?,
                vocab: c.vocab,
                cols: h,
                ids,
                out: win_mut(emb, 0, m * h)?,
                fault,
                layer,
            },
        )?,
    }
    enc.memory_barrier();
    Ok(())
}

/// Which buffer holds the input hidden row(s) for an MTP dispatch.
#[derive(Clone, Copy)]
enum HidSrc {
    Step,
    Rows(usize),
    Host,
    Own,
}

/// Encode `m` (`1..=STORE_ROWS`) store-only MTP rows (up through KV append).
#[allow(clippy::too_many_arguments)]
fn encode_mtp_store(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    arena: &mut super::arena::Arena,
    mtp: &mut MtpBufs,
    id_off: usize,
    m: usize,
    pos0: u32,
    hid_src: HidSrc,
    layer: u32,
) -> Result<(), SessionError> {
    let h = c.hidden;
    let wide = c.wide;
    let kv_stride = c.n_kv * c.head_dim;
    let s = &mut arena.scratch;

    encode_embed(
        enc,
        k,
        c,
        &arena.embed,
        win(&s.token_ids, id_off, m)?,
        &mut s.emb,
        &s.fault,
        layer,
    )?;

    let hid_win = match hid_src {
        HidSrc::Step => win(&arena.step_res, 0, m * wide)?,
        HidSrc::Rows(first) => win(&arena.rows_res, first * wide, m * wide)?,
        HidSrc::Host => win(&mtp.host_h, 0, m * wide)?,
        HidSrc::Own => win(&mtp.own_h, 0, m * wide)?,
    };
    k.mtp_pack_streams(
        enc,
        MtpPackStreamsParams {
            cols: h,
            streams: STREAMS,
            rows: m,
            emb: win(&s.emb, 0, m * h)?,
            hid: hid_win,
            gain_emb: all(&mtp.enorm)?,
            gain_hid: all(&mtp.hnorm)?,
            y: win_mut(&mut mtp.pack, 0, m * wide * 2)?,
            eps: c.eps,
            fault: &s.fault,
            layer,
        },
    )?;
    enc.memory_barrier();

    // eh_proj: 4*m rows of [4096 -> 2048] into s.res[0] ([m][4][2048]).
    encode_proj(
        enc,
        k,
        &mtp.eh_proj,
        &mtp.pack,
        &mut s.res[0],
        h,
        STREAMS * m,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    // Attn HC norm (Plain) + mix -> s.mixed
    k.hc_gated_norm(
        enc,
        HcNormParams {
            hidden: h,
            streams: STREAMS,
            m,
            mode: HcNormMode::Plain,
            res: win_mut(&mut s.res[0], 0, m * wide)?,
            y: None,
            wgt: None,
            gamma: all(&mtp.hc_attn.norm)?,
            xn: win_mut(&mut s.xn, 0, m * wide)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    encode_hc_body(enc, k, c, &mtp.hc_attn, s, m, layer)?;

    // K, V projections + norm/RoPE/f16 append only.
    encode_proj(
        enc,
        k,
        &mtp.k,
        &s.mixed,
        &mut s.qsa_k,
        kv_stride,
        m,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    encode_proj(
        enc,
        k,
        &mtp.v,
        &s.mixed,
        &mut s.qsa_v,
        kv_stride,
        m,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    k.attention_append_rows(
        enc,
        AttentionAppendRowsParams {
            head_dim: c.head_dim,
            kv_heads: c.n_kv,
            ctx: c.ctx,
            eps: c.eps,
            layer,
            from: pos0,
            rows: m,
            k: win(&s.qsa_k, 0, m * kv_stride)?,
            k_stride: kv_stride,
            v: win(&s.qsa_v, 0, m * kv_stride)?,
            v_stride: kv_stride,
            k_gain: Some(all(&mtp.k_norm)?),
            rope: all(&arena.rope)?,
            cache: AttnCache::F16 {
                k: all_mut(&mut mtp.k_cache)?,
                v: all_mut(&mut mtp.v_cache)?,
            },
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    Ok(())
}

/// Token id source for a full 1-row MTP step.
#[derive(Clone, Copy)]
enum IdSrc {
    /// From `scratch.token_ids[idx]` (uploaded by host for refresh).
    Refresh(usize),
    /// From `mtp.chain_ids[idx]` (written by the previous GPU step in the chain).
    Chain(usize),
}

/// Encode one full MTP row at `pos`: embed -> pack -> eh_proj -> dense GQA ->
/// MoE FFN -> hc_head -> borrowed target head -> `mtp.chain_ids[pick_slot]` and
/// `l_out` -> `mtp.own_h`.
#[allow(clippy::too_many_arguments)]
fn encode_mtp_full(
    enc: &mut ComputeEncoder<'_>,
    k: &Kernels,
    c: &Checked,
    arena: &mut super::arena::Arena,
    mtp: &mut MtpBufs,
    id_src: IdSrc,
    pos: u32,
    hid_src: HidSrc,
    pick_slot: usize,
    layer: u32,
) -> Result<(), SessionError> {
    let h = c.hidden;
    let wide = c.wide;
    let q_stride = c.n_head * c.head_dim * 2;
    let kv_stride = c.n_kv * c.head_dim;
    let out_stride = c.n_head * c.head_dim;
    let s = &mut arena.scratch;

    let id_win = match id_src {
        IdSrc::Refresh(i) => win(&s.token_ids, i, 1)?,
        IdSrc::Chain(i) => win(&mtp.chain_ids, i, 1)?,
    };
    encode_embed(enc, k, c, &arena.embed, id_win, &mut s.emb, &s.fault, layer)?;

    let hid_win = match hid_src {
        HidSrc::Step => win(&arena.step_res, 0, wide)?,
        HidSrc::Rows(r) => win(&arena.rows_res, r * wide, wide)?,
        HidSrc::Host => win(&mtp.host_h, 0, wide)?,
        HidSrc::Own => win(&mtp.own_h, 0, wide)?,
    };
    k.mtp_pack_streams(
        enc,
        MtpPackStreamsParams {
            cols: h,
            streams: STREAMS,
            rows: 1,
            emb: win(&s.emb, 0, h)?,
            hid: hid_win,
            gain_emb: all(&mtp.enorm)?,
            gain_hid: all(&mtp.hnorm)?,
            y: win_mut(&mut mtp.pack, 0, wide * 2)?,
            eps: c.eps,
            fault: &s.fault,
            layer,
        },
    )?;
    enc.memory_barrier();

    // eh_proj over 4 packed stream rows -> s.res[0][0..wide].
    encode_proj(
        enc,
        k,
        &mtp.eh_proj,
        &mtp.pack,
        &mut s.res[0],
        h,
        STREAMS,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    // Attn HC norm (Plain) + mix -> s.mixed
    k.hc_gated_norm(
        enc,
        HcNormParams {
            hidden: h,
            streams: STREAMS,
            m: 1,
            mode: HcNormMode::Plain,
            res: win_mut(&mut s.res[0], 0, wide)?,
            y: None,
            wgt: None,
            gamma: all(&mtp.hc_attn.norm)?,
            xn: win_mut(&mut s.xn, 0, wide)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    encode_hc_body(enc, k, c, &mtp.hc_attn, s, 1, layer)?;

    // Dense gated GQA over MTP KV cache.
    encode_proj(
        enc,
        k,
        &mtp.q,
        &s.mixed,
        &mut s.qsa_q,
        q_stride,
        1,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    encode_proj(
        enc,
        k,
        &mtp.k,
        &s.mixed,
        &mut s.qsa_k,
        kv_stride,
        1,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    encode_proj(
        enc,
        k,
        &mtp.v,
        &s.mixed,
        &mut s.qsa_v,
        kv_stride,
        1,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    let segs = segments_for_keys(pos + 1) as usize;
    let partials_len = k
        .geom()
        .attn
        .partials_len(segs)
        .ok_or_else(|| refuse("MTP attention partials wrap"))?;
    k.attention_rows(
        enc,
        AttentionRowsParams {
            head_dim: c.head_dim,
            query_heads: c.n_head,
            kv_heads: c.n_kv,
            segments: segs,
            ctx: c.ctx,
            eps: c.eps,
            layer,
            from: pos,
            rows: 1,
            q: win(&s.qsa_q, 0, q_stride)?,
            q_stride,
            k: win(&s.qsa_k, 0, kv_stride)?,
            k_stride: kv_stride,
            v: win(&s.qsa_v, 0, kv_stride)?,
            v_stride: kv_stride,
            q_gain: Some(all(&mtp.q_norm)?),
            k_gain: Some(all(&mtp.k_norm)?),
            rope: all(&arena.rope)?,
            cache: AttnCache::F16 {
                k: all_mut(&mut mtp.k_cache)?,
                v: all_mut(&mut mtp.v_cache)?,
            },
            partials: win_mut(&mut mtp.attn_partials, 0, partials_len)?,
            out: win_mut(&mut s.qsa_out, 0, out_stride)?,
            out_stride,
            fault: &s.fault,
            ticket: all_mut(&mut mtp.attn_ticket)?,
        },
    )?;
    enc.memory_barrier();

    encode_proj(
        enc,
        k,
        &mtp.out,
        &s.qsa_out,
        &mut s.y,
        h,
        1,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();

    // FFN HC combine + norm + mix + MoE FFN -> s.y
    k.hc_gated_norm(
        enc,
        HcNormParams {
            hidden: h,
            streams: STREAMS,
            m: 1,
            mode: HcNormMode::Combine,
            res: win_mut(&mut s.res[0], 0, wide)?,
            y: Some(win(&s.y, 0, h)?),
            wgt: Some(win(&s.hc_wgt, 0, STREAMS)?),
            gamma: all(&mtp.hc_ffn.norm)?,
            xn: win_mut(&mut s.xn, 0, wide)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    encode_hc_body(enc, k, c, &mtp.hc_ffn, s, 1, layer)?;
    encode_moe(enc, k, c, &mtp.moe, s, 1, layer)?;

    // Head HC combine + norm: updates s.res[0] in place to `l_out` and writes s.xn.
    k.hc_gated_norm(
        enc,
        HcNormParams {
            hidden: h,
            streams: STREAMS,
            m: 1,
            mode: HcNormMode::Combine,
            res: win_mut(&mut s.res[0], 0, wide)?,
            y: Some(win(&s.y, 0, h)?),
            wgt: Some(win(&s.hc_wgt, 0, STREAMS)?),
            gamma: all(&mtp.hc_head_norm)?,
            xn: win_mut(&mut s.xn, 0, wide)?,
            eps: c.eps,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    // Save `l_out` for chained `own` steps before the next iteration overwrites s.res[0].
    k.copy_f32(
        enc,
        win(&s.res[0], 0, wide)?,
        win_mut(&mut mtp.own_h, 0, wide)?,
    )?;

    // Head HC mix (no inject) -> s.mixed
    let r = c.hc_rank;
    encode_proj(
        enc,
        k,
        &mtp.hc_head_down,
        &s.xn,
        &mut s.hc_down,
        r,
        1,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();
    k.hc_gated_lo(
        enc,
        HcLoParams {
            rank: r,
            streams: STREAMS,
            m: 1,
            down_stride: r,
            inj_stride: STREAMS,
            down_raw: win(&s.hc_down, 0, r)?,
            inj_raw: None,
            lo: win_mut(&mut s.hc_lo, 0, r)?,
            wgt: None,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();
    encode_proj(
        enc,
        k,
        &mtp.hc_head_up,
        &s.hc_lo,
        &mut s.hc_g,
        wide,
        1,
        &s.one_scale,
        &mut s.gemm_f16,
        &s.fault,
        layer,
    )?;
    enc.memory_barrier();
    k.hc_gated_mix(
        enc,
        HcMixParams {
            hidden: h,
            streams: STREAMS,
            m: 1,
            xn: win(&s.xn, 0, wide)?,
            g: win(&s.hc_g, 0, wide)?,
            mixed: win_mut(&mut s.mixed, 0, h)?,
            layer,
            fault: &s.fault,
        },
    )?;
    enc.memory_barrier();

    // Borrowed target output head -> mtp.chain_ids[pick_slot]
    k.head(
        enc,
        HeadParams {
            quant: arena.head.quant,
            rows: c.vocab,
            k: h,
            simdgroups: HEAD_SIMD_GROUPS,
            weights: all(&arena.head.data)?,
            x: win(&s.mixed, 0, h)?,
            norm: LoadNorm::Scaled {
                scale: win(&s.one_scale, 0, 1)?,
            },
            logits: all_mut(&mut s.logits)?,
            step_id: win_mut(&mut mtp.chain_ids, pick_slot, 1)?,
            fault: &s.fault,
            layer,
        },
    )?;
    enc.memory_barrier();
    Ok(())
}

/// Executor adapter for `runtime::mtp` prompt unit sinks.
struct SessionExec<'a>(&'a mut Session);

impl Exec<MtpArena> for SessionExec<'_> {
    type Err = SessionError;

    fn walk(&mut self, w: &Walk<'_, MtpArena>) -> Result<(), SessionError> {
        Host::walk(self.0, w, ())
    }

    fn held(&mut self) -> Result<usize, SessionError> {
        Host::held(self.0)
    }
}

impl Session {
    fn mtp_ref(&self) -> Result<&MtpState, SessionError> {
        self.mtp
            .as_ref()
            .ok_or_else(|| refuse("MTP draft is not open on this session"))
    }

    /// Whether a cut to `pos` can rejoin the MTP draft from a saved checkpoint
    /// hidden row.
    pub fn draft_rejoins(&self, pos: u32) -> bool {
        let Some(mtp) = self.mtp.as_ref() else {
            return false;
        };
        if self.poisoned.is_some() || pos == 0 || pos >= self.pos || (pos as usize) > mtp.held.get()
        {
            return false;
        }
        self.checkpoint_hiddens
            .get(&pos)
            .is_some_and(|row| row.len() == self.checked.wide)
    }

    /// Open the Qwen4 MTP draft layer: from the target GGUF itself (`path = None`,
    /// reading in-file `blk.{n_layer}.*`) or from a standalone MTP sidecar GGUF
    /// (`path = Some(file)`). Also allocates verify rollback buffers.
    pub fn open_mtp(&mut self, path: Option<&Path>) -> Result<MtpOpened, SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending("open_mtp")?;
        if self.mtp.is_some() {
            return Err(refuse("MTP draft is already open on this session"));
        }
        if self.pos != 0 {
            return Err(refuse(format!(
                "open_mtp at position {}: open MTP before feeding tokens",
                self.pos
            )));
        }

        let split_arc: Arc<Split> = match path {
            Some(p) => Arc::new(
                Split::open(p).map_err(|e| refuse(format!("open MTP {}: {e}", p.display())))?,
            ),
            None => Arc::clone(self.arena.ple_host.split()),
        };
        let sites = check_mtp_sites(&split_arc, &self.checked, path.is_some())?;

        self.ensure_verify_bufs()?;
        let residency = self
            .stream
            .residency()
            .ok_or_else(|| refuse("residency set missing"))?;
        let staged = residency.stage();
        let alloc = Alloc::new(&self.device, &staged);
        let (state, opened) = MtpState::load(
            &alloc,
            &split_arc,
            &self.checked,
            self.kernels.geom(),
            &sites,
        )?;
        staged.commit();

        self.mtp = Some(state);
        Ok(opened)
    }

    /// Build the [`runtime::mtp::MtpDraft`] over this session's opened MTP layer.
    pub fn mtp_draft(&self) -> Result<MtpDraft<Session>, SessionError> {
        self.mtp_ref()?;
        Ok(MtpDraft::new(
            (),
            (),
            WalkMode::Eager,
            self.checked.wide,
            STORE_ROWS,
        ))
    }

    fn draft_ready(&self, what: &str) -> Result<(), SessionError> {
        if let Some(f) = self.poisoned {
            return Err(SessionError::Poisoned(f));
        }
        self.not_pending(what)?;
        self.stream.sync()?;
        Ok(())
    }
}

fn target_hid_src(walk: MtpArena, first: usize, n: usize) -> Result<HidSrc, SessionError> {
    match walk {
        MtpArena::Step if first == 0 && n == 1 => Ok(HidSrc::Step),
        MtpArena::Step => Err(refuse(format!(
            "MTP walk of {n} rows from row {first} of step arena (holds 1 row)"
        ))),
        MtpArena::Rows if first.checked_add(n).is_some_and(|end| end <= PASS_ROWS) => {
            Ok(HidSrc::Rows(first))
        }
        MtpArena::Rows => Err(refuse(format!(
            "MTP walk of {n} rows from row {first} of rows arena (holds {PASS_ROWS} rows)"
        ))),
    }
}

impl Host for Session {
    const WIDTH: usize = MTP_WIDTH;
    const WALK_ROWS: usize = VERIFY_ROWS;
    const STORE_ROWS: usize = STORE_ROWS;

    type Arena = MtpArena;
    const STEP_ARENA: MtpArena = MtpArena::Step;
    const VERIFY_ARENA: MtpArena = MtpArena::Rows;
    type Path = ();
    type Head = ();
    type Cause = SessionError;

    fn held(&self) -> Result<usize, SessionError> {
        Ok(self.mtp_ref()?.held.get())
    }

    fn rejoins(&self, pos: u32) -> bool {
        self.draft_rejoins(pos)
    }

    fn walk(&mut self, w: &Walk<'_, MtpArena>, (): ()) -> Result<(), SessionError> {
        if w.mode != WalkMode::Store {
            return Err(refuse(format!(
                "MTP walk in mode {:?}: only WalkMode::Store is supported outside chain",
                w.mode
            )));
        }
        let n = w.tokens.len();
        if n == 0 || n > STORE_ROWS {
            return Err(refuse(format!(
                "MTP store walk of {n} rows outside 1..={STORE_ROWS}"
            )));
        }
        w.pos0
            .checked_add(n as u32)
            .filter(|&e| e as usize <= self.checked.ctx)
            .ok_or_else(|| {
                refuse(format!(
                    "MTP store walk of {n} from {} passes ctx {}",
                    w.pos0, self.checked.ctx
                ))
            })?;
        self.draft_ready("MTP store walk")?;
        let hid_src = match w.hidden {
            Hidden::Host(row) => {
                if n != 1 || row.len() != self.checked.wide {
                    return Err(refuse(format!(
                        "MTP host hidden walk: n={n}, len={}, expected n=1 len={}",
                        row.len(),
                        self.checked.wide
                    )));
                }
                HidSrc::Host
            }
            Hidden::Target { walk, first } => target_hid_src(walk, first, n)?,
        };
        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| refuse("MTP draft is not open on this session"))?;
        mtp.held.start(w.pos0)?;
        if let Hidden::Host(row) = w.hidden {
            mtp.bufs.host_h.write(row)?;
        }
        self.arena.scratch.token_ids.write_at(Elems(0), w.tokens)?;
        self.arena.scratch.fault.clear(&self.stream)?;

        let mut rec = self.stream.begin()?.open_token_encoder()?;
        let layer = mtp.layer;
        rec.encoder(|enc| {
            encode_mtp_store(
                enc,
                &self.kernels,
                &self.checked,
                &mut self.arena,
                &mut mtp.bufs,
                0,
                n,
                w.pos0,
                hid_src,
                layer,
            )
        })?;
        let (recording, _) = rec.finish();
        let signalled = self.stream.submit_signalled(recording)?;
        let _settled = self.stream.settle(signalled)?;
        if let Some(f) = self.arena.scratch.fault.read(&self.stream)? {
            self.poisoned = Some(f);
            return Err(SessionError::Fault(f));
        }
        self.mtp
            .as_mut()
            .expect("checked above")
            .held
            .walked(w.pos0, n);
        Ok(())
    }

    fn chain(
        &mut self,
        c: &Chain<MtpArena>,
        (): (),
        out: &mut [u32],
        p: Option<&mut [f32]>,
    ) -> Result<usize, SessionError> {
        if p.is_some() {
            return Err(refuse(
                "MTP chain probabilities unsupported: head reads picks only",
            ));
        }
        match c.mode {
            WalkMode::Eager => {}
            WalkMode::Store => {
                return Err(refuse("MTP chain in Store mode: chain reads the head"));
            }
            WalkMode::Graph => {
                return Err(refuse("MTP chain in Graph mode: Metal walks are eager"));
            }
        }
        let r = &c.refresh;
        let n = r.tokens.len();
        if n == 0 || n > Self::WALK_ROWS {
            return Err(refuse(format!(
                "MTP chain refresh of {n} rows outside 1..={}",
                Self::WALK_ROWS
            )));
        }
        let proposal = 1 + c.own;
        if proposal > Self::WIDTH {
            return Err(refuse(format!(
                "MTP chain proposal of {proposal} exceeds WIDTH {}",
                Self::WIDTH
            )));
        }
        if out.len() < proposal {
            return Err(refuse(format!(
                "MTP chain proposal of {proposal} into {} places",
                out.len()
            )));
        }
        let total_rows = n + c.own;
        if r.pos0
            .checked_add(total_rows as u32)
            .is_none_or(|e| e as usize > self.checked.ctx)
        {
            return Err(refuse(format!(
                "MTP chain of {total_rows} from {} passes ctx {}",
                r.pos0, self.checked.ctx
            )));
        }
        self.draft_ready("MTP chain")?;
        let hid_src = target_hid_src(r.walk, r.first, n)?;
        let last_hid = match hid_src {
            HidSrc::Step => HidSrc::Step,
            HidSrc::Rows(first) => HidSrc::Rows(first + n - 1),
            other => other,
        };

        let mtp = self
            .mtp
            .as_mut()
            .ok_or_else(|| refuse("MTP draft is not open on this session"))?;
        mtp.held.start(r.pos0)?;
        self.arena.scratch.token_ids.write_at(Elems(0), &r.tokens)?;
        self.arena.scratch.fault.clear(&self.stream)?;

        let mut rec = self.stream.begin()?.open_token_encoder()?;
        let layer = mtp.layer;
        rec.encoder(|enc| -> Result<(), SessionError> {
            // 1. Refresh prefix rows 0..n-1: store-only KV append.
            if n > 1 {
                encode_mtp_store(
                    enc,
                    &self.kernels,
                    &self.checked,
                    &mut self.arena,
                    &mut mtp.bufs,
                    0,
                    n - 1,
                    r.pos0,
                    hid_src,
                    layer,
                )?;
            }
            // 2. Refresh last row n-1: full MTP layer -> chain_ids[0] and own_h.
            encode_mtp_full(
                enc,
                &self.kernels,
                &self.checked,
                &mut self.arena,
                &mut mtp.bufs,
                IdSrc::Refresh(n - 1),
                r.pos0 + (n - 1) as u32,
                last_hid,
                0,
                layer,
            )?;
            // 3. Chained own steps 0..c.own: each reads previous GPU token & own_h.
            for k_own in 0..c.own {
                encode_mtp_full(
                    enc,
                    &self.kernels,
                    &self.checked,
                    &mut self.arena,
                    &mut mtp.bufs,
                    IdSrc::Chain(k_own),
                    r.pos0 + (n + k_own) as u32,
                    HidSrc::Own,
                    k_own + 1,
                    layer,
                )?;
            }
            Ok(())
        })?;

        let (recording, _) = rec.finish();
        let signalled = self.stream.submit_signalled(recording)?;
        let _settled = self.stream.settle(signalled)?;
        if let Some(f) = self.arena.scratch.fault.read(&self.stream)? {
            self.poisoned = Some(f);
            return Err(SessionError::Fault(f));
        }
        let mtp = self.mtp.as_mut().expect("checked above");
        mtp.held.walked(r.pos0, n);
        let mut ids = [0u32; MTP_WIDTH];
        mtp.bufs
            .chain_ids
            .pages()
            .read_at(Elems(0), &mut ids[..proposal])?;
        for &id in &ids[..proposal] {
            if id as usize >= self.checked.vocab {
                return Err(refuse(format!(
                    "MTP draft picked id {id} outside vocab {}",
                    self.checked.vocab
                )));
            }
        }
        out[..proposal].copy_from_slice(&ids[..proposal]);
        Ok(proposal)
    }

    fn prompt_with(
        &mut self,
        ids: &[u32],
        (): (),
        end: CallEnd,
        (): (),
        sink: Option<&mut HostSink<'_, Self>>,
    ) -> Result<Option<u32>, SessionError> {
        self.prompt_marked_with(ids, &[], (), end, (), sink)
    }

    fn prompt_marked_with(
        &mut self,
        ids: &[u32],
        marks: &[u32],
        (): (),
        end: CallEnd,
        (): (),
        sink: Option<&mut HostSink<'_, Self>>,
    ) -> Result<Option<u32>, SessionError> {
        if end != CallEnd::Argmax {
            return Err(refuse(format!(
                "MTP prompt_marked_with ending {end:?}: only CallEnd::Argmax is supported"
            )));
        }
        self.mtp_ref()?;
        self.refuse_inside("MTP prompt")?;
        let pick = match sink {
            None => prompt_call(self, ids, marks, None)?,
            Some(sink) => {
                let mut unit = |s: &mut Session, arena: MtpArena, first: u32, rows: usize| {
                    sink(&mut SessionExec(s), arena, first, rows)
                };
                prompt_call(self, ids, marks, Some(&mut unit))?
            }
        };
        Ok(Some(pick))
    }

    fn retain_prompt_row(
        &mut self,
        walk: MtpArena,
        first: usize,
        pos: u32,
    ) -> Result<(), SessionError> {
        Err(refuse(format!(
            "retain_prompt_row({walk:?}, {first}, {pos}): Metal session holds one sequence"
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::BufWriter;
    use std::path::PathBuf;

    use gguf::Value;
    use gguf::quant::GgmlType;
    use gguf::write::{Layout, TensorDecl, Writer};
    use runtime::width::Mode as WidthMode;

    use super::*;
    use crate::arch::qwen4exp::check::check;
    use crate::arch::qwen4exp::generate::{greedy, greedy_lookup, greedy_mtp};
    use crate::device::MetalDevice;
    use crate::instance::QWEN4_35B_A3B;

    fn f32_bytes(n: usize, seed: u64, scale: f32) -> Vec<u8> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            out.extend_from_slice(&(u * scale).to_le_bytes());
        }
        out
    }

    fn ones_f32_bytes(n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&1.0f32.to_le_bytes());
        }
        out
    }

    /// Deterministic Q8_0 tensor bytes (`rows * cols / 32 * 34` bytes) with small
    /// finite f16 scales so matmuls produce non-trivial, non-overflowing activations.
    fn q8_0_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let nblocks = rows * (cols / 32);
        let tile_blocks = nblocks.min(256);
        let mut tile = vec![0u8; tile_blocks * 34];
        let d_bits: [u8; 2] = 0x1D1Fu16.to_le_bytes(); // ~0.005
        let mut s = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        for b in 0..tile_blocks {
            let off = b * 34;
            tile[off] = d_bits[0];
            tile[off + 1] = d_bits[1];
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            for j in 0..32 {
                let v = ((s.rotate_left((j as u32) * 3) & 0xF) as i8) - 8;
                tile[off + 2 + j] = v as u8;
            }
        }
        let total = nblocks * 34;
        let mut out = vec![0u8; total];
        for chunk in out.chunks_mut(tile.len()) {
            chunk.copy_from_slice(&tile[..chunk.len()]);
        }
        out
    }

    /// Deterministic Q4_K tensor bytes (`rows * cols / 256 * 144` bytes) with small
    /// finite f16 `d` and zero `dmin` so expert weights stay compact and finite.
    fn q4k_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let nblocks = rows * (cols / 256);
        let tile_blocks = nblocks.min(64);
        let mut tile = vec![0u8; tile_blocks * 144];
        let d_bits: [u8; 2] = 0x1A00u16.to_le_bytes(); // ~0.003
        let mut s = seed.wrapping_add(0xA5A5_5A5A_1234_5678);
        for b in 0..tile_blocks {
            let off = b * 144;
            tile[off] = d_bits[0];
            tile[off + 1] = d_bits[1];
            tile[off + 4..off + 16].fill(0x11);
            s = s.wrapping_mul(6364136223846793005).wrapping_add(3);
            let pattern = (s & 0xFF) as u8;
            tile[off + 16..off + 144].fill(pattern);
        }
        let total = nblocks * 144;
        let mut out = vec![0u8; total];
        for chunk in out.chunks_mut(tile.len()) {
            chunk.copy_from_slice(&tile[..chunk.len()]);
        }
        out
    }

    /// Write a 2-layer `qwen4exp` GGUF (`blk.0` = GDN, `blk.1` = QSA + PLE,
    /// `blk.2` = MTP) plus a matching standalone MTP GGUF (`blk.2` only).
    fn write_synthetic_qwen4_and_mtp(dir: &Path) -> (PathBuf, PathBuf) {
        const H: u64 = 2048;
        const WIDE: u64 = 8192;
        const RANK: u64 = 256;
        const VOCAB: u64 = 128;
        const HEAD_DIM: u64 = 256;
        const N_HEAD: u64 = 16;
        const N_KV: u64 = 2;
        const N_EXP: u64 = 256;
        const FF_EXP: u64 = 512;
        const GDN_CH: u64 = (2 * 16 + 32) * 128; // 8192
        const GDN_V: u64 = 32 * 128; // 4096
        const PLE_ROWS: u64 = 16 * 17; // 16 heads * prime 17

        let head_offsets: Vec<u64> = (0..16).map(|i| i * 17).collect();
        let head_vocabs: Vec<u64> = vec![17u64; 16];

        let u32_arr = |v: &[u32]| Value::Array(v.iter().map(|&x| Value::U32(x)).collect());
        let u64_arr = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
        let bool_arr = |v: &[bool]| Value::Array(v.iter().map(|&x| Value::Bool(x)).collect());

        let mut base_kv = vec![
            (
                "general.architecture".into(),
                Value::String("qwen4exp".into()),
            ),
            (
                "general.name".into(),
                Value::String("synthetic-qwen4".into()),
            ),
            ("qwen4exp.block_count".into(), Value::U32(3)),
            ("qwen4exp.vocab_size".into(), Value::U32(VOCAB as u32)),
            ("qwen4exp.context_length".into(), Value::U32(64)),
            ("qwen4exp.embedding_length".into(), Value::U32(H as u32)),
            (
                "qwen4exp.attention.head_count".into(),
                Value::U32(N_HEAD as u32),
            ),
            (
                "qwen4exp.attention.head_count_kv".into(),
                Value::U32(N_KV as u32),
            ),
            (
                "qwen4exp.attention.key_length".into(),
                Value::U32(HEAD_DIM as u32),
            ),
            (
                "qwen4exp.attention.value_length".into(),
                Value::U32(HEAD_DIM as u32),
            ),
            ("qwen4exp.rope.dimension_count".into(), Value::U32(64)),
            ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
            (
                "qwen4exp.rope.dimension_sections".into(),
                u32_arr(&[11, 11, 10, 0]),
            ),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon".into(),
                Value::F32(1e-6),
            ),
            ("qwen4exp.expert_count".into(), Value::U32(N_EXP as u32)),
            ("qwen4exp.expert_used_count".into(), Value::U32(8)),
            (
                "qwen4exp.expert_feed_forward_length".into(),
                Value::U32(FF_EXP as u32),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length".into(),
                Value::U32(FF_EXP as u32),
            ),
            ("qwen4exp.nextn_predict_layers".into(), Value::U32(1)),
            ("qwen4exp.ssm.conv_kernel".into(), Value::U32(4)),
            ("qwen4exp.ssm.state_size".into(), Value::U32(128)),
            ("qwen4exp.ssm.group_count".into(), Value::U32(16)),
            ("qwen4exp.ssm.time_step_rank".into(), Value::U32(32)),
            ("qwen4exp.ssm.inner_size".into(), Value::U32(GDN_V as u32)),
            (
                "qwen4exp.attention.recurrent_layers".into(),
                bool_arr(&[false, true, false]),
            ),
            ("qwen4exp.full_attention_interval".into(), Value::U32(2)),
            ("qwen4exp.hyper_connection.count".into(), Value::U32(4)),
            (
                "qwen4exp.hyper_connection.low_rank".into(),
                Value::U32(RANK as u32),
            ),
            (
                "qwen4exp.attention.indexer.head_count".into(),
                Value::U32(4),
            ),
            (
                "qwen4exp.attention.indexer.key_length".into(),
                Value::U32(128),
            ),
            ("qwen4exp.attention.indexer.top_k".into(), Value::U32(8)),
            (
                "qwen4exp.attention.compress_ratios".into(),
                u32_arr(&[4, 0, 0]),
            ),
            ("qwen4exp.ple.layers".into(), u32_arr(&[1])),
            ("qwen4exp.ple.ngram_size".into(), Value::U32(3)),
            ("qwen4exp.ple.heads_per_ngram".into(), Value::U32(8)),
            ("qwen4exp.ple.conv_kernel".into(), Value::U32(4)),
            ("qwen4exp.ple.eos_token_id".into(), Value::U32(127)),
            (
                "qwen4exp.embedding_length_per_layer_input".into(),
                Value::U32(128),
            ),
            (
                "qwen4exp.ple.layer_multipliers".into(),
                u64_arr(&[17, 31, 61]),
            ),
            ("qwen4exp.ple.head_offsets".into(), u64_arr(&head_offsets)),
            (
                "qwen4exp.ple.head_vocab_sizes".into(),
                u64_arr(&head_vocabs),
            ),
        ];

        let mut tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        let push = |t: &mut Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
                    name: String,
                    dims: Vec<u64>,
                    ty: GgmlType,
                    data: Vec<u8>| {
            t.push((name, dims, ty, data));
        };

        // Globals
        push(
            &mut tensors,
            names::token_embd(),
            vec![H, VOCAB],
            GgmlType::Q8_0,
            q8_0_bytes(VOCAB as usize, H as usize, 1),
        );
        push(
            &mut tensors,
            names::per_layer_token_embd(),
            vec![128, PLE_ROWS],
            GgmlType::Q8_0,
            q8_0_bytes(PLE_ROWS as usize, 128, 2),
        );
        push(
            &mut tensors,
            names::output_hc_norm(),
            vec![WIDE],
            GgmlType::F32,
            ones_f32_bytes(WIDE as usize),
        );
        push(
            &mut tensors,
            names::output_hc_down(),
            vec![WIDE, RANK],
            GgmlType::Q8_0,
            q8_0_bytes(RANK as usize, WIDE as usize, 3),
        );
        push(
            &mut tensors,
            names::output_hc_up(),
            vec![RANK, WIDE],
            GgmlType::Q8_0,
            q8_0_bytes(WIDE as usize, RANK as usize, 4),
        );
        push(
            &mut tensors,
            names::output(),
            vec![H, VOCAB],
            GgmlType::Q8_0,
            q8_0_bytes(VOCAB as usize, H as usize, 5),
        );

        let add_hc =
            |t: &mut Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>, l: usize, sub: Sub, seed: u64| {
                t.push((
                    names::hc_norm(l, sub),
                    vec![WIDE],
                    GgmlType::F32,
                    ones_f32_bytes(WIDE as usize),
                ));
                t.push((
                    names::hc_down_inject(l, sub),
                    vec![WIDE, RANK + 4],
                    GgmlType::Q8_0,
                    q8_0_bytes((RANK + 4) as usize, WIDE as usize, seed),
                ));
                t.push((
                    names::hc_up(l, sub),
                    vec![RANK, WIDE],
                    GgmlType::Q8_0,
                    q8_0_bytes(WIDE as usize, RANK as usize, seed + 1),
                ));
            };

        let add_moe = |t: &mut Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>, l: usize, seed: u64| {
            t.push((
                names::ffn_gate_inp(l),
                vec![H, N_EXP],
                GgmlType::F32,
                f32_bytes((N_EXP * H) as usize, seed, 0.05),
            ));
            t.push((
                names::ffn_gate_inp_shexp(l),
                vec![H],
                GgmlType::F32,
                f32_bytes(H as usize, seed + 1, 0.05),
            ));
            t.push((
                names::ffn_gate_exps(l),
                vec![H, FF_EXP, N_EXP],
                GgmlType::Q4_K,
                q4k_bytes((N_EXP * FF_EXP) as usize, H as usize, seed + 2),
            ));
            t.push((
                names::ffn_up_exps(l),
                vec![H, FF_EXP, N_EXP],
                GgmlType::Q4_K,
                q4k_bytes((N_EXP * FF_EXP) as usize, H as usize, seed + 3),
            ));
            t.push((
                names::ffn_down_exps(l),
                vec![FF_EXP, H, N_EXP],
                GgmlType::Q4_K,
                q4k_bytes((N_EXP * H) as usize, FF_EXP as usize, seed + 4),
            ));
            t.push((
                names::ffn_gate_shexp(l),
                vec![H, FF_EXP],
                GgmlType::Q4_K,
                q4k_bytes(FF_EXP as usize, H as usize, seed + 5),
            ));
            t.push((
                names::ffn_up_shexp(l),
                vec![H, FF_EXP],
                GgmlType::Q4_K,
                q4k_bytes(FF_EXP as usize, H as usize, seed + 6),
            ));
            t.push((
                names::ffn_down_shexp(l),
                vec![FF_EXP, H],
                GgmlType::Q4_K,
                q4k_bytes(H as usize, FF_EXP as usize, seed + 7),
            ));
        };

        // Layer 0: QSA
        add_hc(&mut tensors, 0, Sub::Attn, 100);
        push(
            &mut tensors,
            names::attn_q(0),
            vec![H, N_HEAD * HEAD_DIM * 2],
            GgmlType::Q8_0,
            q8_0_bytes((N_HEAD * HEAD_DIM * 2) as usize, H as usize, 215),
        );
        push(
            &mut tensors,
            names::attn_k(0),
            vec![H, N_KV * HEAD_DIM],
            GgmlType::Q8_0,
            q8_0_bytes((N_KV * HEAD_DIM) as usize, H as usize, 216),
        );
        push(
            &mut tensors,
            names::attn_v(0),
            vec![H, N_KV * HEAD_DIM],
            GgmlType::Q8_0,
            q8_0_bytes((N_KV * HEAD_DIM) as usize, H as usize, 217),
        );
        push(
            &mut tensors,
            names::attn_q_norm(0),
            vec![HEAD_DIM],
            GgmlType::F32,
            ones_f32_bytes(HEAD_DIM as usize),
        );
        push(
            &mut tensors,
            names::attn_k_norm(0),
            vec![HEAD_DIM],
            GgmlType::F32,
            ones_f32_bytes(HEAD_DIM as usize),
        );
        push(
            &mut tensors,
            names::attn_output(0),
            vec![N_HEAD * HEAD_DIM, H],
            GgmlType::Q8_0,
            q8_0_bytes(H as usize, (N_HEAD * HEAD_DIM) as usize, 218),
        );
        push(
            &mut tensors,
            names::indexer_q_proj(0),
            vec![H, 512],
            GgmlType::Q8_0,
            q8_0_bytes(512, H as usize, 219),
        );
        push(
            &mut tensors,
            names::indexer_k_proj(0),
            vec![H, 128],
            GgmlType::Q8_0,
            q8_0_bytes(128, H as usize, 220),
        );
        push(
            &mut tensors,
            names::indexer_q_norm(0),
            vec![128],
            GgmlType::F32,
            ones_f32_bytes(128),
        );
        push(
            &mut tensors,
            names::indexer_k_norm(0),
            vec![128],
            GgmlType::F32,
            ones_f32_bytes(128),
        );
        add_hc(&mut tensors, 0, Sub::Ffn, 120);
        add_moe(&mut tensors, 0, 130);

        // Layer 1: PLE + GDN
        push(
            &mut tensors,
            names::ple_key(1),
            vec![H, WIDE],
            GgmlType::Q8_0,
            q8_0_bytes(WIDE as usize, H as usize, 200),
        );
        push(
            &mut tensors,
            names::ple_value(1),
            vec![H, H],
            GgmlType::Q8_0,
            q8_0_bytes(H as usize, H as usize, 201),
        );
        push(
            &mut tensors,
            names::ple_norm_key(1),
            vec![WIDE],
            GgmlType::F32,
            ones_f32_bytes(WIDE as usize),
        );
        push(
            &mut tensors,
            names::ple_norm_query(1),
            vec![WIDE],
            GgmlType::F32,
            ones_f32_bytes(WIDE as usize),
        );
        push(
            &mut tensors,
            names::ple_norm_conv(1),
            vec![WIDE],
            GgmlType::F32,
            ones_f32_bytes(WIDE as usize),
        );
        push(
            &mut tensors,
            names::ple_conv1d(1),
            vec![4, WIDE],
            GgmlType::F32,
            f32_bytes((4 * WIDE) as usize, 202, 0.1),
        );
        add_hc(&mut tensors, 1, Sub::Attn, 210);
        push(
            &mut tensors,
            names::attn_qkv_gate(1),
            vec![H, GDN_CH + GDN_V],
            GgmlType::Q8_0,
            q8_0_bytes((GDN_CH + GDN_V) as usize, H as usize, 110),
        );
        push(
            &mut tensors,
            names::ssm_beta_alpha(1),
            vec![H, 64],
            GgmlType::Q8_0,
            q8_0_bytes(64, H as usize, 111),
        );
        push(
            &mut tensors,
            names::ssm_conv1d(1),
            vec![4, GDN_CH],
            GgmlType::F32,
            f32_bytes((4 * GDN_CH) as usize, 112, 0.1),
        );
        push(
            &mut tensors,
            names::ssm_dt_bias(1),
            vec![32],
            GgmlType::F32,
            f32_bytes(32, 113, 0.1),
        );
        push(
            &mut tensors,
            names::ssm_a(1),
            vec![32],
            GgmlType::F32,
            vec![0u8; 32 * 4],
        );
        push(
            &mut tensors,
            names::ssm_norm(1),
            vec![128],
            GgmlType::F32,
            ones_f32_bytes(128),
        );
        push(
            &mut tensors,
            names::ssm_out(1),
            vec![GDN_V, H],
            GgmlType::Q8_0,
            q8_0_bytes(H as usize, GDN_V as usize, 114),
        );
        add_hc(&mut tensors, 1, Sub::Ffn, 225);
        add_moe(&mut tensors, 1, 230);

        // Layer 2: MTP (shared between in-file and standalone file)
        let mut mtp_tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)> = Vec::new();
        let b2 = |stem: &str| format!("blk.2.{stem}");
        mtp_tensors.push((
            b2("nextn.enorm.weight"),
            vec![H],
            GgmlType::F32,
            ones_f32_bytes(H as usize),
        ));
        mtp_tensors.push((
            b2("nextn.hnorm.weight"),
            vec![WIDE],
            GgmlType::F32,
            ones_f32_bytes(WIDE as usize),
        ));
        mtp_tensors.push((
            b2("nextn.eh_proj.weight"),
            vec![2 * H, H],
            GgmlType::Q8_0,
            q8_0_bytes(H as usize, (2 * H) as usize, 300),
        ));
        add_hc(&mut mtp_tensors, 2, Sub::Attn, 310);
        mtp_tensors.push((
            names::attn_q(2),
            vec![H, N_HEAD * HEAD_DIM * 2],
            GgmlType::Q8_0,
            q8_0_bytes((N_HEAD * HEAD_DIM * 2) as usize, H as usize, 315),
        ));
        mtp_tensors.push((
            names::attn_k(2),
            vec![H, N_KV * HEAD_DIM],
            GgmlType::Q8_0,
            q8_0_bytes((N_KV * HEAD_DIM) as usize, H as usize, 316),
        ));
        mtp_tensors.push((
            names::attn_v(2),
            vec![H, N_KV * HEAD_DIM],
            GgmlType::Q8_0,
            q8_0_bytes((N_KV * HEAD_DIM) as usize, H as usize, 317),
        ));
        mtp_tensors.push((
            names::attn_q_norm(2),
            vec![HEAD_DIM],
            GgmlType::F32,
            ones_f32_bytes(HEAD_DIM as usize),
        ));
        mtp_tensors.push((
            names::attn_k_norm(2),
            vec![HEAD_DIM],
            GgmlType::F32,
            ones_f32_bytes(HEAD_DIM as usize),
        ));
        mtp_tensors.push((
            names::attn_output(2),
            vec![N_HEAD * HEAD_DIM, H],
            GgmlType::Q8_0,
            q8_0_bytes(H as usize, (N_HEAD * HEAD_DIM) as usize, 318),
        ));
        add_hc(&mut mtp_tensors, 2, Sub::Ffn, 325);
        add_moe(&mut mtp_tensors, 2, 330);
        mtp_tensors.push((
            b2("nextn.hc_head_norm.weight"),
            vec![WIDE],
            GgmlType::F32,
            ones_f32_bytes(WIDE as usize),
        ));
        mtp_tensors.push((
            b2("nextn.hc_head_down.weight"),
            vec![WIDE, RANK],
            GgmlType::Q8_0,
            q8_0_bytes(RANK as usize, WIDE as usize, 340),
        ));
        mtp_tensors.push((
            b2("nextn.hc_head_up.weight"),
            vec![RANK, WIDE],
            GgmlType::Q8_0,
            q8_0_bytes(WIDE as usize, RANK as usize, 341),
        ));

        let write_gguf =
            |path: &Path, kv: &[(String, Value)], ts: &[(String, Vec<u64>, GgmlType, Vec<u8>)]| {
                let decls: Vec<TensorDecl> = ts
                    .iter()
                    .map(|(name, dims, ty, data)| TensorDecl {
                        name: name.clone(),
                        dims: dims.clone(),
                        type_id: ty.as_u32(),
                        nbytes: data.len() as u64,
                    })
                    .collect();
                let built = Layout::new(kv, decls).expect("layout new");
                let f = BufWriter::new(File::create(path).expect("create gguf"));
                let mut w = Writer::new(f, built).expect("writer new");
                for (name, _, _, data) in ts {
                    w.tensor(name, data).expect("write tensor");
                }
                w.finish().expect("finish gguf");
            };

        let model_path = dir.join("synthetic_qwen4.gguf");
        let mtp_path = dir.join("synthetic_qwen4_mtp.gguf");

        let standalone_kv = vec![
            (
                "general.architecture".into(),
                Value::String("qwen4exp".into()),
            ),
            ("qwen4exp.block_count".into(), Value::U32(3)),
            ("qwen4exp.nextn_predict_layers".into(), Value::U32(1)),
        ];
        write_gguf(&mtp_path, &standalone_kv, &mtp_tensors);

        tensors.extend(mtp_tensors);
        base_kv.push(("general.file_type".into(), Value::U32(7)));
        write_gguf(&model_path, &base_kv, &tensors);

        (model_path, mtp_path)
    }

    #[test]
    fn verify_rollback_and_mtp_match_plain_on_metal_gpu() {
        let dir =
            std::env::temp_dir().join(format!("bloomery_qwen4_mtp_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let (model_path, mtp_path) = write_synthetic_qwen4_and_mtp(&dir);

        let device = MetalDevice::open(&QWEN4_35B_A3B).expect("metal device");
        let mut session =
            Session::open(&device, device.library(), &model_path, 64, None).expect("open session");

        // 1. Verify + commit(k) for k = 1, 2, 3, 4 matches plain steps bit-for-bit.
        let prefix = [1u32, 7, 13];
        let v_tokens = [21u32, 34, 55, 89];
        let tail = [42u32, 99];

        let mut plain_after_k = Vec::new();
        let mut expected_picks = [0u32; 4];
        for k in 1..=4usize {
            session.reset().expect("reset");
            for &id in &prefix {
                session.step(id).expect("prefix step");
            }
            for (i, &id) in v_tokens[..k].iter().enumerate() {
                let p = session.step(id).expect("verify-pos step");
                if k == 4 {
                    expected_picks[i] = p;
                }
            }
            let mut follow = Vec::new();
            for &id in &tail {
                follow.push(session.step(id).expect("tail step"));
            }
            let logits = session.logits_row().expect("plain logits").to_vec();
            plain_after_k.push((follow, logits));
        }

        for k in 1..=4usize {
            session.reset().expect("reset");
            for &id in &prefix {
                session.step(id).expect("prefix step");
            }
            let mut picks = [0u32; 4];
            session
                .verify_rows(&v_tokens, &mut picks)
                .expect("verify_rows");
            assert_eq!(
                picks, expected_picks,
                "verify picks differ from plain steps"
            );
            session.commit_rows(k).expect("commit_rows");
            assert_eq!(session.pos(), (prefix.len() + k) as u32);
            let mut follow = Vec::new();
            for &id in &tail {
                follow.push(session.step(id).expect("tail step after commit"));
            }
            let logits = session.logits_row().expect("logits after commit");
            let (exp_follow, exp_logits) = &plain_after_k[k - 1];
            assert_eq!(
                &follow, exp_follow,
                "post-commit(k={k}) tokens diverged from plain"
            );
            let max_err = logits
                .iter()
                .zip(exp_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "post-commit(k={k}) logits max_err={max_err}"
            );
        }

        // 2. Plain greedy vs Lookup vs In-file MTP (WIDTH=3, Fixed) bit-for-bit agreement.
        let prompt = [2u32, 5, 11, 19, 23, 29];
        session.reset().expect("reset");
        let plain = greedy(&mut session, &prompt, 12, &[], |_| {}).expect("plain greedy");

        session.reset().expect("reset");
        let lookup = greedy_lookup(&mut session, &prompt, 12, &[], WidthMode::Fixed, |_| {})
            .expect("lookup greedy");
        assert_eq!(lookup.ids, plain.ids, "lookup diverged from plain");

        session.reset().expect("reset");
        let opened_in = session.open_mtp(None).expect("open in-file MTP");
        assert!(opened_in.weight_bytes > 0 && opened_in.kv_bytes > 0);
        let mtp_in = greedy_mtp(&mut session, &prompt, 12, &[], WidthMode::Fixed, |_| {})
            .expect("in-file MTP greedy");
        assert_eq!(mtp_in.ids, plain.ids, "in-file MTP diverged from plain");
        assert!(
            mtp_in.tally().proposals > 0,
            "in-file MTP made no proposals"
        );

        // 3. Checkpoint + cut + draft rejoin on in-file MTP.
        session.reset().expect("reset");
        let mut draft = session.mtp_draft().expect("mtp_draft");
        let first_a = draft
            .prompt_call_marked(&mut session, &prompt, &[4], CallEnd::Argmax)
            .expect("prompt_call_marked")
            .expect("argmax");
        assert_eq!(first_a, plain.ids[0]);
        assert!(
            session.draft_rejoins(4),
            "draft should rejoin at checkpoint 4 before cut"
        );
        session.cut(4).expect("cut to mark 4");
        draft.rejoin(4);
        assert_eq!(session.pos(), 4);
        let resumed = draft
            .prompt_call_marked(&mut session, &prompt[4..], &[], CallEnd::Argmax)
            .expect("resumed prompt after cut")
            .expect("argmax");
        assert_eq!(
            resumed, plain.ids[0],
            "resumed argmax after cut must match plain"
        );

        // 4. Standalone sidecar MTP matches plain bit-for-bit.
        drop(session);
        let mut standalone = Session::open(&device, device.library(), &model_path, 64, None)
            .expect("open second session");
        let opened_ext = standalone
            .open_mtp(Some(&mtp_path))
            .expect("open standalone MTP");
        assert_eq!(opened_ext, opened_in);
        let mtp_ext = greedy_mtp(&mut standalone, &prompt, 12, &[], WidthMode::Fixed, |_| {})
            .expect("standalone MTP greedy");
        assert_eq!(mtp_ext.ids, plain.ids, "standalone MTP diverged from plain");
        assert_eq!(
            mtp_ext.tally().accepted,
            mtp_in.tally().accepted,
            "standalone and in-file MTP should have identical acceptance"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local real Qwen4-35B-A3B GGUF files (set BLOOMERY_QWEN4_MODEL and BLOOMERY_QWEN4_MTP_SIDECAR)"]
    fn hw_real_qwen4_35b_mtp_headers_and_sidecar_load() {
        let model_path = std::env::var("BLOOMERY_QWEN4_MODEL")
            .expect("set BLOOMERY_QWEN4_MODEL to a real Qwen4-35B-A3B GGUF path");
        let sidecar_env = std::env::var("BLOOMERY_QWEN4_MTP_SIDECAR")
            .expect("set BLOOMERY_QWEN4_MTP_SIDECAR to a real standalone MTP GGUF path");
        let split = Split::open(Path::new(&model_path)).expect("open real target GGUF");
        let checked = check(&split, 2048)
            .checked_or_first()
            .expect("check real target");
        let sites = check_mtp_sites(&split, &checked, false).expect("check in-file blk.40");
        assert_eq!(sites.layer, 40);
        assert!(sites.weight_bytes(&checked) > 500_000_000);

        let sidecar = Split::open(Path::new(&sidecar_env)).expect("open real standalone MTP GGUF");
        let sites = check_mtp_sites(&sidecar, &checked, true).expect("check standalone blk.40");
        assert_eq!(sites.layer, 40);

        // Upload the real official Q8_0 MTP weights onto Apple Silicon GPU.
        let device = MetalDevice::open(&QWEN4_35B_A3B).expect("metal device");
        let kernels = Kernels::from_library(device.library()).expect("kernels");
        let mut stream = device.new_stream().expect("stream");
        stream.enable_residency(device.metal()).expect("residency");
        let residency = stream.residency().expect("residency");
        let staged = residency.stage();
        let alloc = Alloc::new(device.handle(), &staged);
        let (_state, opened) = MtpState::load(&alloc, &sidecar, &checked, kernels.geom(), &sites)
            .expect("load real Q8_0 MTP onto Metal GPU");
        staged.commit();
        eprintln!(
            "real MTP sidecar loaded on Metal GPU: weight_bytes={} kv_bytes={}",
            opened.weight_bytes, opened.kv_bytes
        );
        assert!(opened.weight_bytes > 800_000_000);
        assert!(opened.kv_bytes > 0);
    }
}
