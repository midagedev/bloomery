//! GPU weights, state buffers, scratch buffers, and host-resident PLE table for
//! Qwen4 (`qwen4exp`) on Metal.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use bloomery_device::Elems;
use engram::Hash;
use engram::hash::History;
use gguf::quant::{GgmlType, dequant_row};
use gguf::{Split, TensorInfo};
use model::arch::qwen35moe::names;

use super::check::{
    Checked, GdnSites, HcSites, LayerPlan, MixerSites, MoeSites, PASS_ROWS, PleSites, QsaSites,
    STREAMS, Site, VERIFY_ROWS,
};
use super::session::{SessionError, refuse};
use crate::buffer::MetalBuffer;
use crate::device::MetalDevice;
use crate::fault::MetalFaultWord;
use crate::kernels::{
    Geometry, PLE_RING_ROWS, QSA_DIM, QSA_HEADS, QSA_POOL, QSA_RING_ROWS, Quant, route_table_words,
};
use crate::residency::Alloc;

pub(super) fn zeroed<T: bloomery_device::Elem>(
    alloc: &Alloc<'_>,
    n: usize,
) -> Result<MetalBuffer<T>, SessionError> {
    let mut b = alloc.buffer(Elems(n))?;
    b.zero();
    Ok(b)
}

/// A loaded projection matrix on GPU.
pub struct ProjBuf {
    pub data: MetalBuffer<u8>,
    pub quant: Quant,
    pub rows: usize,
    pub cols: usize,
}

/// Loaded hyper-connection weights for one sublayer.
pub struct HcBufs {
    pub norm: MetalBuffer<f32>,
    pub down_inject: Option<ProjBuf>,
    pub down: Option<ProjBuf>,
    pub inject: Option<ProjBuf>,
    pub up: ProjBuf,
}

/// Loaded PLE GPU weights (for the PLE layer only).
pub struct PleBufs {
    pub key: ProjBuf,
    pub value: ProjBuf,
    pub norm_key: MetalBuffer<f32>,
    pub norm_query: MetalBuffer<f32>,
    pub norm_conv: MetalBuffer<f32>,
    pub conv1d: MetalBuffer<f32>,
}

/// Loaded GDN weights and recurrent state.
pub struct GdnBufs {
    pub qkv_gate: Option<ProjBuf>,
    pub qkv: Option<ProjBuf>,
    pub gate: Option<ProjBuf>,
    pub beta_alpha: Option<ProjBuf>,
    pub beta: Option<ProjBuf>,
    pub alpha: Option<ProjBuf>,
    pub conv1d: MetalBuffer<f32>,
    pub dt_bias: MetalBuffer<f32>,
    pub ssm_a: MetalBuffer<f32>,
    pub norm: MetalBuffer<f32>,
    pub out: ProjBuf,
    /// Recurrent state: 1 lane of `[n_v][head][head]` f32.
    pub state: MetalBuffer<f32>,
    /// Conv ring: `(taps - 1) * channels` f32.
    pub ring: MetalBuffer<f32>,
}

/// Loaded QSA weights and KV / indexer caches.
pub struct QsaBufs {
    pub q: ProjBuf,
    pub k: ProjBuf,
    pub v: ProjBuf,
    pub q_norm: MetalBuffer<f32>,
    pub k_norm: MetalBuffer<f32>,
    pub out: ProjBuf,
    pub idx_q: ProjBuf,
    pub idx_k: ProjBuf,
    pub idx_q_norm: MetalBuffer<f32>,
    pub idx_k_norm: MetalBuffer<f32>,
    /// KV cache planes `[n_kv][ctx][head_dim]` f16 bits.
    pub k_cache: MetalBuffer<u16>,
    pub v_cache: MetalBuffer<u16>,
    /// Indexer raw key ring `[QSA_RING_ROWS][QSA_DIM]` f16 bits.
    pub idx_ring: MetalBuffer<u16>,
    /// Pooled indexer keys `[ctx / QSA_POOL][QSA_DIM]` f16 bits.
    pub pooled_k: MetalBuffer<u16>,
}

pub enum MixerBufs {
    Gdn(GdnBufs),
    Qsa(QsaBufs),
}

/// Loaded MoE FFN weights.
pub struct MoeBufs {
    pub router: MetalBuffer<f32>,
    pub shared_gate_inp: MetalBuffer<f32>,
    /// Concatenated `[router (n_experts x H); shared_gate_inp (1 x H)]` for batched prefill GEMM.
    pub router_plus_shared: MetalBuffer<f32>,
    pub gate_exps: ProjBuf,
    pub up_exps: ProjBuf,
    pub down_exps: ProjBuf,
    pub shared_gate: ProjBuf,
    pub shared_up: ProjBuf,
    pub shared_down: ProjBuf,
}

/// One layer's weights and stores.
pub struct LayerBufs {
    pub ple: Option<PleBufs>,
    pub hc_attn: HcBufs,
    pub mixer: MixerBufs,
    pub hc_ffn: HcBufs,
    pub moe: MoeBufs,
}

/// The threads a gather reads its rows on once one has to be paged in, the calling thread
/// among them: a decode step gathers 16 rows, a pass of 64 tokens 1,024.
const GATHER_THREADS: usize = 16;

/// A row whose read takes longer than this is a page-in. The table is a file mapping, and the
/// kernel reads a row's page in where its first touch finds it: on an M4 Pro (2026-12-04) a
/// resident row dequantizes in under 2 µs and one paged in takes 100–400 µs, so the two do not
/// meet at this line.
const PAGE_IN: Duration = Duration::from_micros(50);

/// Host-resident PLE n-gram table and history.
pub struct PleHost {
    file: Arc<Split>,
    shard: usize,
    info: TensorInfo,
    width: usize,
    per_token: usize,
    row_bytes: usize,
    hash: Hash,
    pub hist: History,
    ids: Vec<u32>,
    decoded: Vec<f32>,
    /// The last gather met a page-in. Text that made the kernel read rows in stays fresh, so
    /// the next gather reads on threads from its first row; one whose rows were all resident
    /// clears it.
    page_ins: bool,
    /// Every table row the gathers hashed, in order, while a trace is on ([`PleHost::trace`]):
    /// an instrument (the media gate's PLE clause), off in the engine.
    trace: Option<Vec<u32>>,
}

/// The rows of one gather: the table as it is mapped, and where each row's values go.
struct Rows<'a> {
    ty: GgmlType,
    data: &'a [u8],
    row_bytes: usize,
    width: usize,
    /// Table row `ids[i]` is gather row `i`.
    ids: &'a [u32],
    /// `ids.len() * width` values: gather row `i`'s at `i * width`.
    decoded: &'a mut [f32],
}

impl Rows<'_> {
    /// Dequantize gather row `i` into `decoded`; whether reading it was a page-in ([`PAGE_IN`]).
    fn read(&mut self, i: usize) -> Result<bool, SessionError> {
        let row_id = self.ids[i];
        let src_off = row_id as usize * self.row_bytes;
        let dst_off = i * self.width;
        let t = Instant::now();
        dequant_row(
            self.ty,
            &self.data[src_off..src_off + self.row_bytes],
            &mut self.decoded[dst_off..dst_off + self.width],
        )
        .map_err(|e| refuse(format!("PLE dequant row {row_id}: {e}")))?;
        Ok(t.elapsed() > PAGE_IN)
    }

    /// Every row through [`Rows::read`]: [`Rows::read_rows`].
    fn read_all(&mut self, page_ins: bool) -> Result<bool, SessionError> {
        self.read_rows(page_ins, |rows, i| rows.read(i))
    }

    /// Every row through `read`, which says of each whether it was a page-in: on this thread
    /// until one is, unless `page_ins` says the last gather met one, and the rest on threads
    /// ([`in_threads`]). Whether one was met by this gather, which is the next gather's
    /// `page_ins`.
    fn read_rows(
        &mut self,
        page_ins: bool,
        read: impl Fn(&mut Rows<'_>, usize) -> Result<bool, SessionError> + Sync,
    ) -> Result<bool, SessionError> {
        let mut met = false;
        let mut read_rows = 0;
        if !page_ins {
            while read_rows < self.ids.len() && !met {
                met = read(self, read_rows)?;
                read_rows += 1;
            }
        }
        let (ty, data, row_bytes, width) = (self.ty, self.data, self.row_bytes, self.width);
        Ok(met
            | in_threads(
                &self.ids[read_rows..],
                &mut self.decoded[read_rows * width..],
                width,
                |run, out| {
                    let mut rows = Rows {
                        ty,
                        data,
                        row_bytes,
                        width,
                        ids: run,
                        decoded: out,
                    };
                    let mut met = false;
                    for i in 0..run.len() {
                        met |= read(&mut rows, i)?;
                    }
                    Ok(met)
                },
            )?)
    }
}

/// `run` over `ids` in near-equal runs on up to [`GATHER_THREADS`] threads, the calling
/// thread taking the first; a run gets its table rows and `decoded`'s values at `width` a row
/// (`decoded` holds `ids.len() * width`). Whether a run said so. A run's refusal is the one a
/// run of the rows in order returns: the lowest row's, and of two runs the lower's, whichever
/// refused first.
fn in_threads(
    ids: &[u32],
    decoded: &mut [f32],
    width: usize,
    run: impl Fn(&[u32], &mut [f32]) -> Result<bool, SessionError> + Sync,
) -> Result<bool, SessionError> {
    debug_assert_eq!(
        decoded.len(),
        ids.len() * width,
        "a gather's decoded holds one row's width a table row"
    );
    let threads = GATHER_THREADS.min(ids.len());
    if threads <= 1 {
        return run(ids, decoded);
    }
    let per = ids.len().div_ceil(threads);
    let (first, rest) = ids.split_at(per);
    let (first_out, rest_out) = decoded.split_at_mut(per * width);
    thread::scope(|s| {
        let spawned: Vec<_> = rest
            .chunks(per)
            .zip(rest_out.chunks_mut(per * width))
            .map(|(run_ids, run_out)| {
                let run = &run;
                s.spawn(move || run(run_ids, run_out))
            })
            .collect();
        let mut any = run(first, first_out)?;
        for handle in spawned {
            any |= handle
                .join()
                .unwrap_or_else(|p| std::panic::resume_unwind(p))?;
        }
        Ok(any)
    })
}

impl PleHost {
    pub fn open(file: Arc<Split>, vocab: usize, hidden: usize) -> Result<Self, SessionError> {
        let name = names::per_layer_token_embd();
        let vocab_u32 = u32::try_from(vocab).map_err(|_| refuse(format!("vocab {vocab}")))?;
        let hash = Hash::ple_from_keys(file.keys(), "qwen4exp", vocab_u32)
            .map_err(|e| refuse(format!("PLE hash: {e}")))?;
        let hist = hash
            .new_history()
            .map_err(|e| refuse(format!("PLE history: {e}")))?;
        let (shard, info) = file
            .find(&name)
            .map(|(s, t)| (s, t.clone()))
            .ok_or_else(|| refuse(format!("missing tensor {name}")))?;
        let width = info.dims.first().copied().unwrap_or(0) as usize;
        let per_token = hidden.checked_div(width).unwrap_or(0);
        if width == 0 || per_token * width != hidden {
            return Err(refuse(format!(
                "{name}: width {width} does not divide hidden {hidden}"
            )));
        }
        let (Some(blck), Some(sz)) = (info.ty.blck_size(), info.ty.type_size()) else {
            return Err(refuse(format!("{name}: unsized type {:?}", info.ty)));
        };
        let row_bytes = width / blck as usize * sz as usize;
        Ok(Self {
            file,
            shard,
            info,
            width,
            per_token,
            row_bytes,
            hash,
            hist,
            ids: Vec::with_capacity(PASS_ROWS * per_token),
            decoded: Vec::with_capacity(PASS_ROWS * hidden),
            page_ins: false,
            trace: None,
        })
    }

    /// Record the table rows every later gather hashes (`on`), or stop and drop the record.
    pub fn trace(&mut self, on: bool) {
        self.trace = on.then(Vec::new);
    }

    /// The table rows recorded since the trace began or was last taken; none with no trace.
    pub fn take_trace(&mut self) -> Vec<u32> {
        self.trace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// The table rows a fresh sequence's hash gives `tokens` in one call from position 0, the
    /// hash taking the image token inside `images` only (`Hash::ple_rows_media`; none:
    /// `Hash::ple_rows_into`): the reference a trace is held to.
    pub fn reference(
        &self,
        tokens: &[u32],
        images: &[std::ops::Range<usize>],
    ) -> Result<Vec<u32>, SessionError> {
        let mut hist = self
            .hash
            .new_history()
            .map_err(|e| refuse(format!("PLE history: {e}")))?;
        let mut out = vec![0u32; tokens.len() * self.per_token];
        let hashed = if images.is_empty() {
            self.hash.ple_rows_into(&mut hist, 0, tokens, &mut out)
        } else {
            self.hash
                .ple_rows_media(&mut hist, 0, tokens, images, &mut out)
        };
        hashed.map_err(|e| refuse(format!("PLE reference hash: {e}")))?;
        Ok(out)
    }

    /// The tokens a PLE history holds: the hash's `n_gram − 1` predecessors.
    pub fn history_len(&self) -> usize {
        self.hash.n_gram().saturating_sub(1)
    }

    /// The history a saved state carries, `tokens` and the position it stands before, held
    /// against this hash: its length and every id a text token of the model. Refused by name; a
    /// history that passes is the one a sequence that ran those ids would hold.
    pub fn history_of(&self, tokens: Vec<u32>, next: u64) -> Result<History, SessionError> {
        if tokens.len() != self.history_len() {
            return Err(refuse(format!(
                "a PLE history of {} tokens; this hash's holds {}",
                tokens.len(),
                self.history_len()
            )));
        }
        let engram::hash::Window::Eos(window) = self.hash.window() else {
            return Err(refuse("a PLE history read for a hash of mapped ids"));
        };
        for &t in &tokens {
            window
                .check(t)
                .map_err(|e| refuse(format!("a saved PLE history: {e}")))?;
        }
        Ok(History::of(tokens, next))
    }

    pub(super) fn split(&self) -> &Arc<Split> {
        &self.file
    }

    /// Advance `self.hist` over `tokens` from `pos0` without dequantizing rows
    /// (used when rolling back speculative verify history to `accepted` tokens).
    pub(super) fn advance_only(&mut self, pos0: u32, tokens: &[u32]) -> Result<(), SessionError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let need_ids = tokens.len() * self.per_token;
        self.ids.resize(need_ids, 0);
        self.hash
            .ple_rows_into(&mut self.hist, u64::from(pos0), tokens, &mut self.ids)
            .map_err(|e| refuse(format!("PLE history replay at pos {pos0}: {e}")))?;
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), SessionError> {
        self.hist = self
            .hash
            .new_history()
            .map_err(|e| refuse(format!("PLE history reset: {e}")))?;
        self.page_ins = false;
        Ok(())
    }

    /// Gather and dequantize PLE embeddings for `tokens` starting at `pos0`
    /// into `[tokens.len()][hidden]` f32 slice, advancing `self.hist`. `images` are the rows of
    /// `tokens` an image's span holds (ascending, apart, inside): the hash takes the image
    /// token there only (`Hash::ple_rows_media`); a text call passes none
    /// (`Hash::ple_rows_into`, which refuses the image token).
    ///
    /// The table stays behind its file mapping, so a row the kernel has not read in yet is a
    /// page-in, and a gather meets one a row at a time on fresh text: the rows are read on
    /// threads then ([`Rows::read_all`]), each where the same row read in order would put it.
    pub fn gather(
        &mut self,
        pos0: u32,
        tokens: &[u32],
        images: &[std::ops::Range<usize>],
    ) -> Result<&[f32], SessionError> {
        let m = tokens.len();
        let need_ids = m * self.per_token;
        self.ids.resize(need_ids, 0);
        let hashed = if images.is_empty() {
            self.hash
                .ple_rows_into(&mut self.hist, u64::from(pos0), tokens, &mut self.ids)
        } else {
            self.hash.ple_rows_media(
                &mut self.hist,
                u64::from(pos0),
                tokens,
                images,
                &mut self.ids,
            )
        };
        hashed.map_err(|e| refuse(format!("PLE hash at pos {pos0}: {e}")))?;
        if let Some(t) = self.trace.as_mut() {
            t.extend_from_slice(&self.ids[..need_ids]);
        }
        let data = self
            .file
            .shard(self.shard)
            .ok_or_else(|| refuse("PLE shard missing"))?
            .data(&self.info)
            .map_err(|e| refuse(format!("PLE data: {e}")))?;
        self.decoded.resize(need_ids * self.width, 0.0);
        let mut rows = Rows {
            ty: self.info.ty,
            data,
            row_bytes: self.row_bytes,
            width: self.width,
            ids: &self.ids,
            decoded: &mut self.decoded,
        };
        self.page_ins = rows.read_all(self.page_ins)?;
        Ok(&self.decoded)
    }
}

/// Working scratch buffers shared across layers for decode (`m=1`) and prefill (`m<=PASS_ROWS`).
pub struct Scratch {
    /// Input token ids `[PASS_ROWS]`.
    pub token_ids: MetalBuffer<u32>,
    /// Single `1.0f32` scalar for `LoadNorm::Scaled`.
    pub one_scale: MetalBuffer<f32>,
    /// Single `0u32` lane word for single-lane delta recurrence.
    pub lane_zero: MetalBuffer<u32>,
    /// Embedding output `[PASS_ROWS][H]`.
    pub emb: MetalBuffer<f32>,
    /// Residual streams ping-pong `[2]` of `[PASS_ROWS][4*H]`.
    pub res: [MetalBuffer<f32>; 2],
    /// Normed streams `[PASS_ROWS][4*H]`.
    pub xn: MetalBuffer<f32>,
    /// HC down (+ optional inject) output `[PASS_ROWS][rank + 4]`.
    pub hc_down: MetalBuffer<f32>,
    /// HC separate inject output `[PASS_ROWS][4]`.
    pub hc_inj: MetalBuffer<f32>,
    /// HC bottleneck `[PASS_ROWS][rank]`.
    pub hc_lo: MetalBuffer<f32>,
    /// HC inject combine weights `[PASS_ROWS][4]`.
    pub hc_wgt: MetalBuffer<f32>,
    /// HC up pre-sigmoid gates `[PASS_ROWS][4*H]`.
    pub hc_g: MetalBuffer<f32>,
    /// HC mixed output `[PASS_ROWS][H]`.
    pub mixed: MetalBuffer<f32>,
    /// Sublayer output `[PASS_ROWS][H]`.
    pub y: MetalBuffer<f32>,
    /// PLE host-uploaded embeddings `[PASS_ROWS][H]`.
    pub ple_e: MetalBuffer<f32>,
    /// PLE key `[PASS_ROWS][4*H]`, value `[PASS_ROWS][H]`, gv `[PASS_ROWS][4*H]`, ngv `[PASS_ROWS][4*H]`.
    pub ple_key: MetalBuffer<f32>,
    pub ple_val: MetalBuffer<f32>,
    pub ple_gv: MetalBuffer<f32>,
    pub ple_ngv: MetalBuffer<f32>,
    /// GDN buffers: qkv `[PASS_ROWS][8192]`, z `[PASS_ROWS][4096]`, merged qkv_z `[PASS_ROWS][12288]`,
    /// beta `[PASS_ROWS][32]`, alpha `[PASS_ROWS][32]`, ba `[PASS_ROWS][64]`,
    /// delta_g `[PASS_ROWS][4096]`, delta_partials `[PASS_ROWS][partials_stride]`, delta_prep `[PASS_ROWS][prep]`.
    pub gdn_qkv: MetalBuffer<f32>,
    pub gdn_z: MetalBuffer<f32>,
    pub gdn_qkv_z: MetalBuffer<f32>,
    pub gdn_beta: MetalBuffer<f32>,
    pub gdn_alpha: MetalBuffer<f32>,
    pub gdn_ba: MetalBuffer<f32>,
    pub gdn_g: MetalBuffer<f32>,
    pub gdn_partials: MetalBuffer<f32>,
    pub gdn_prep: MetalBuffer<f32>,
    /// QSA buffers: q `[PASS_ROWS][8192]`, k `[PASS_ROWS][512]`, v `[PASS_ROWS][512]`,
    /// idx_q `[PASS_ROWS][512]`, idx_k `[PASS_ROWS][128]`,
    /// scores `[PASS_ROWS][score_stride]`, token_list `[PASS_ROWS][list_stride]`, vis_len `[PASS_ROWS]`,
    /// attn_out `[PASS_ROWS][4096]`.
    pub qsa_q: MetalBuffer<f32>,
    pub qsa_k: MetalBuffer<f32>,
    pub qsa_v: MetalBuffer<f32>,
    pub qsa_idx_q: MetalBuffer<f32>,
    pub qsa_idx_k: MetalBuffer<f32>,
    pub qsa_scores: MetalBuffer<f32>,
    pub qsa_list: MetalBuffer<u32>,
    pub qsa_vis: MetalBuffer<u32>,
    pub qsa_out: MetalBuffer<f32>,
    pub qsa_score_stride: usize,
    pub qsa_list_stride: usize,
    /// MoE decode scratch: router partials, ticket, logits, ids (u32 / i32 view), weights, expert h `[9][512]`.
    pub route_partials: MetalBuffer<f32>,
    pub route_ticket: MetalBuffer<u32>,
    pub route_logits: MetalBuffer<f32>,
    pub route_ids: MetalBuffer<u32>,
    pub route_w: MetalBuffer<f32>,
    pub expert_h: MetalBuffer<f32>,
    /// MoE prefill scratch (`PASS_ROWS` rows).
    pub pass_route_logits: MetalBuffer<f32>,
    pub pass_route_ids: MetalBuffer<u32>,
    pub pass_route_w: MetalBuffer<f32>,
    pub pass_sorted: MetalBuffer<u32>,
    pub pass_inv: MetalBuffer<u32>,
    pub pass_tiles: MetalBuffer<u32>,
    pub pass_expert_h: MetalBuffer<f32>,
    pub pass_expert_y: MetalBuffer<f32>,
    /// Casted f16 activations for prefill GEMM (`PASS_ROWS * max_k` u16).
    pub gemm_f16: MetalBuffer<u16>,
    /// Head logits `[vocab]` and winning id `[1]`.
    pub logits: MetalBuffer<f32>,
    pub step_id: MetalBuffer<u32>,
    /// Fault word.
    pub fault: MetalFaultWord,
}

/// Lazily allocated verify rollback buffers (only created when speculative
/// verify or MTP drafting is used).
pub struct VerifyBufs {
    /// One `VERIFY_ROWS`-lane GDN state ring per GDN layer (in `arena.layers` GDN order).
    pub gdn_rings: Vec<MetalBuffer<f32>>,
    /// Constant lane index table `[0, 1, ..., VERIFY_ROWS - 1]` for `delta_rows_ring`.
    pub lane_words: MetalBuffer<u32>,
    /// Argmax picks for the `m` verified rows (`[VERIFY_ROWS]`).
    pub picks: MetalBuffer<u32>,
}

impl VerifyBufs {
    pub(super) fn alloc(alloc: &Alloc<'_>, c: &Checked) -> Result<Self, SessionError> {
        let gdn_count = c.gdn_layers();
        let lane_elems = c.gdn_n_v * c.gdn_head * c.gdn_head;
        let mut gdn_rings = Vec::with_capacity(gdn_count);
        for _ in 0..gdn_count {
            gdn_rings.push(zeroed(alloc, VERIFY_ROWS * lane_elems)?);
        }
        let mut lane_words = alloc.buffer(Elems(VERIFY_ROWS))?;
        let words: [u32; VERIFY_ROWS] = core::array::from_fn(|i| i as u32);
        lane_words.write(&words)?;
        let picks = zeroed(alloc, VERIFY_ROWS)?;
        Ok(Self {
            gdn_rings,
            lane_words,
            picks,
        })
    }
}

/// Complete Qwen4 Metal arena.
pub struct Arena {
    pub embed: MetalBuffer<u8>,
    pub out_hc_norm: MetalBuffer<f32>,
    pub out_hc_down: ProjBuf,
    pub out_hc_up: ProjBuf,
    pub head: ProjBuf,
    pub layers: Vec<LayerBufs>,
    pub ple_ring: MetalBuffer<f32>,
    pub ple_host: PleHost,
    pub rope: MetalBuffer<f32>,
    /// Final combined 4-stream residual (`res_hc`) left by the last single-token
    /// step (`[wide]`), immune to MTP walks overwriting `scratch`.
    pub step_res: MetalBuffer<f32>,
    /// Final combined 4-stream residuals (`res_hc`) left by the last prompt pass
    /// or verify (`[PASS_ROWS * wide]`), immune to MTP walks overwriting `scratch`.
    pub rows_res: MetalBuffer<f32>,
    pub scratch: Scratch,
}

fn load_f32_vec(split: &Split, name: &str, want: usize) -> Result<Vec<f32>, SessionError> {
    let (shard, info) = split
        .find(name)
        .ok_or_else(|| refuse(format!("missing tensor {name}")))?;
    let raw = split
        .shard(shard)
        .ok_or_else(|| refuse(format!("{name}: shard {shard} missing")))?
        .data(info)
        .map_err(|e| refuse(format!("{name}: {e}")))?;
    let mut vals = vec![0.0f32; want];
    match info.ty {
        GgmlType::F32 => {
            if raw.len() != want * 4 {
                return Err(refuse(format!("{name}: {} B != {}", raw.len(), want * 4)));
            }
            let (chunks, _) = raw.as_chunks::<4>();
            for (dst, ch) in vals.iter_mut().zip(chunks) {
                *dst = f32::from_le_bytes(*ch);
            }
        }
        other => {
            dequant_row(other, raw, &mut vals)
                .map_err(|e| refuse(format!("{name}: dequant {other:?}: {e}")))?;
        }
    }
    Ok(vals)
}

pub(super) fn load_f32(
    alloc: &Alloc<'_>,
    split: &Split,
    name: &str,
    want: usize,
) -> Result<MetalBuffer<f32>, SessionError> {
    let vals = load_f32_vec(split, name, want)?;
    let mut buf = alloc.buffer(Elems(want))?;
    buf.write(&vals)?;
    Ok(buf)
}

pub(super) fn load_proj(
    alloc: &Alloc<'_>,
    split: &Split,
    s: &Site,
) -> Result<ProjBuf, SessionError> {
    let (shard, info) = split
        .find(&s.name)
        .ok_or_else(|| refuse(format!("missing tensor {}", s.name)))?;
    let raw = split
        .shard(shard)
        .ok_or_else(|| refuse(format!("{}: shard {shard} missing", s.name)))?
        .data(info)
        .map_err(|e| refuse(format!("{}: {e}", s.name)))?;
    let mut buf = alloc.buffer(Elems(s.bytes()))?;
    if s.quant == Quant::F32 && s.stored != GgmlType::F32 {
        let vals = load_f32_vec(split, &s.name, s.rows * s.cols)?;
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        buf.write(&bytes)?;
    } else {
        if raw.len() != s.bytes() {
            return Err(refuse(format!(
                "{}: {} B != expected {} B",
                s.name,
                raw.len(),
                s.bytes()
            )));
        }
        buf.write(raw)?;
    }
    Ok(ProjBuf {
        data: buf,
        quant: s.quant,
        rows: s.rows,
        cols: s.cols,
    })
}

pub(super) fn load_hc(
    alloc: &Alloc<'_>,
    split: &Split,
    hc: &HcSites,
    wide: usize,
) -> Result<HcBufs, SessionError> {
    Ok(HcBufs {
        norm: load_f32(alloc, split, &hc.norm, wide)?,
        down_inject: hc
            .down_inject
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        down: hc
            .down
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        inject: hc
            .inject
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        up: load_proj(alloc, split, &hc.up)?,
    })
}

fn build_rope_table(ctx: usize, rot_dims: usize, base: f32) -> Vec<f32> {
    let pairs = rot_dims / 2;
    let mut table = vec![0.0f32; ctx * rot_dims];
    let inv_freq: Vec<f64> = (0..pairs)
        .map(|i| (base as f64).powf(-2.0 * (i as f64) / (rot_dims as f64)))
        .collect();
    for pos in 0..ctx {
        let row = &mut table[pos * rot_dims..(pos + 1) * rot_dims];
        for (i, &freq) in inv_freq.iter().enumerate() {
            let angle = (pos as f64) * freq;
            row[2 * i] = angle.cos() as f32;
            row[2 * i + 1] = angle.sin() as f32;
        }
    }
    table
}

impl Arena {
    pub fn load(
        device: &MetalDevice,
        alloc: Alloc<'_>,
        file: Arc<Split>,
        c: &Checked,
        geom: &Geometry,
    ) -> Result<Self, SessionError> {
        let split = file.as_ref();
        // Embedding table
        let (eshard, einfo) = split
            .find(&c.embed_name)
            .ok_or_else(|| refuse(format!("missing {}", c.embed_name)))?;
        let eraw = split
            .shard(eshard)
            .ok_or_else(|| refuse("embed shard missing"))?
            .data(einfo)
            .map_err(|e| refuse(format!("embed data: {e}")))?;
        let mut embed = alloc.buffer(Elems(eraw.len()))?;
        embed.write(eraw)?;

        let out_hc_norm = load_f32(&alloc, split, &c.out_hc_norm, c.wide)?;
        let out_hc_down = load_proj(&alloc, split, &c.out_hc_down)?;
        let out_hc_up = load_proj(&alloc, split, &c.out_hc_up)?;
        let head = load_proj(&alloc, split, &c.head)?;

        let mut layers = Vec::with_capacity(c.n_layer);
        for lp in &c.layers {
            layers.push(load_layer(&alloc, split, c, lp)?);
        }

        let ple_ring = zeroed(&alloc, PLE_RING_ROWS * c.wide)?;
        let ple_host = PleHost::open(file, c.vocab, c.hidden)?;

        let rope_vals = build_rope_table(c.ctx, c.rot_dims, c.rope_base);
        let mut rope = alloc.buffer(Elems(rope_vals.len()))?;
        rope.write(&rope_vals)?;

        let step_res = zeroed(&alloc, c.wide)?;
        let rows_res = zeroed(&alloc, PASS_ROWS * c.wide)?;
        let scratch = alloc_scratch(device, &alloc, c, geom)?;

        Ok(Self {
            embed,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            head,
            layers,
            ple_ring,
            ple_host,
            rope,
            step_res,
            rows_res,
            scratch,
        })
    }

    pub fn reset(&mut self) -> Result<(), SessionError> {
        self.ple_host.reset()?;
        self.ple_ring.zero();
        for l in &mut self.layers {
            match &mut l.mixer {
                MixerBufs::Gdn(g) => {
                    g.state.zero();
                    g.ring.zero();
                }
                MixerBufs::Qsa(q) => {
                    q.idx_ring.zero();
                }
            }
        }
        Ok(())
    }
}

fn load_layer(
    alloc: &Alloc<'_>,
    split: &Split,
    c: &Checked,
    lp: &LayerPlan,
) -> Result<LayerBufs, SessionError> {
    let ple = lp
        .ple
        .as_ref()
        .map(|p: &PleSites| -> Result<PleBufs, SessionError> {
            Ok(PleBufs {
                key: load_proj(alloc, split, &p.key)?,
                value: load_proj(alloc, split, &p.value)?,
                norm_key: load_f32(alloc, split, &p.norm_key, c.wide)?,
                norm_query: load_f32(alloc, split, &p.norm_query, c.wide)?,
                norm_conv: load_f32(alloc, split, &p.norm_conv, c.wide)?,
                conv1d: load_f32(alloc, split, &p.conv1d, c.wide * 4)?,
            })
        })
        .transpose()?;

    let hc_attn = load_hc(alloc, split, &lp.hc_attn, c.wide)?;
    let mixer = match &lp.mixer {
        MixerSites::Gdn(g) => MixerBufs::Gdn(load_gdn(alloc, split, c, g)?),
        MixerSites::Qsa(q) => MixerBufs::Qsa(load_qsa(alloc, split, c, q)?),
    };
    let hc_ffn = load_hc(alloc, split, &lp.hc_ffn, c.wide)?;
    let moe = load_moe(alloc, split, c, &lp.moe)?;

    Ok(LayerBufs {
        ple,
        hc_attn,
        mixer,
        hc_ffn,
        moe,
    })
}

fn load_gdn(
    alloc: &Alloc<'_>,
    split: &Split,
    c: &Checked,
    g: &GdnSites,
) -> Result<GdnBufs, SessionError> {
    let ch = c.gdn_channels();
    Ok(GdnBufs {
        qkv_gate: g
            .qkv_gate
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        qkv: g
            .qkv
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        gate: g
            .gate
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        beta_alpha: g
            .beta_alpha
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        beta: g
            .beta
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        alpha: g
            .alpha
            .as_ref()
            .map(|s| load_proj(alloc, split, s))
            .transpose()?,
        conv1d: load_f32(alloc, split, &g.conv1d, ch * c.gdn_conv_taps)?,
        dt_bias: load_f32(alloc, split, &g.dt_bias, c.gdn_n_v)?,
        ssm_a: load_f32(alloc, split, &g.ssm_a, c.gdn_n_v)?,
        norm: load_f32(alloc, split, &g.norm, c.gdn_head)?,
        out: load_proj(alloc, split, &g.out)?,
        state: zeroed(alloc, c.gdn_n_v * c.gdn_head * c.gdn_head)?,
        ring: zeroed(alloc, crate::kernels::RING_ROWS * ch)?,
    })
}

fn load_qsa(
    alloc: &Alloc<'_>,
    split: &Split,
    c: &Checked,
    q: &QsaSites,
) -> Result<QsaBufs, SessionError> {
    let plane = c.n_kv * c.ctx * c.head_dim;
    let pools = (c.ctx / QSA_POOL).max(1);
    Ok(QsaBufs {
        q: load_proj(alloc, split, &q.q)?,
        k: load_proj(alloc, split, &q.k)?,
        v: load_proj(alloc, split, &q.v)?,
        q_norm: load_f32(alloc, split, &q.q_norm, c.head_dim)?,
        k_norm: load_f32(alloc, split, &q.k_norm, c.head_dim)?,
        out: load_proj(alloc, split, &q.out)?,
        idx_q: load_proj(alloc, split, &q.idx_q)?,
        idx_k: load_proj(alloc, split, &q.idx_k)?,
        idx_q_norm: load_f32(alloc, split, &q.idx_q_norm, QSA_DIM)?,
        idx_k_norm: load_f32(alloc, split, &q.idx_k_norm, QSA_DIM)?,
        k_cache: zeroed(alloc, plane)?,
        v_cache: zeroed(alloc, plane)?,
        idx_ring: zeroed(alloc, QSA_RING_ROWS * QSA_DIM)?,
        pooled_k: zeroed(alloc, pools * QSA_DIM)?,
    })
}

pub(super) fn load_moe(
    alloc: &Alloc<'_>,
    split: &Split,
    c: &Checked,
    m: &MoeSites,
) -> Result<MoeBufs, SessionError> {
    let r_vals = load_f32_vec(split, &m.router, c.n_experts * c.hidden)?;
    let s_vals = load_f32_vec(split, &m.shared_gate_inp, c.hidden)?;
    let mut router = alloc.buffer(Elems(r_vals.len()))?;
    router.write(&r_vals)?;
    let mut shared_gate_inp = alloc.buffer(Elems(s_vals.len()))?;
    shared_gate_inp.write(&s_vals)?;
    let mut both = Vec::with_capacity(r_vals.len() + s_vals.len());
    both.extend_from_slice(&r_vals);
    both.extend_from_slice(&s_vals);
    let mut router_plus_shared = alloc.buffer(Elems(both.len()))?;
    router_plus_shared.write(&both)?;
    Ok(MoeBufs {
        router,
        shared_gate_inp,
        router_plus_shared,
        gate_exps: load_proj(alloc, split, &m.gate_exps)?,
        up_exps: load_proj(alloc, split, &m.up_exps)?,
        down_exps: load_proj(alloc, split, &m.down_exps)?,
        shared_gate: load_proj(alloc, split, &m.shared_gate)?,
        shared_up: load_proj(alloc, split, &m.shared_up)?,
        shared_down: load_proj(alloc, split, &m.shared_down)?,
    })
}

fn alloc_scratch(
    device: &MetalDevice,
    alloc: &Alloc<'_>,
    c: &Checked,
    geom: &Geometry,
) -> Result<Scratch, SessionError> {
    let m = PASS_ROWS;
    let h = c.hidden;
    let wide = c.wide;
    let ch = c.gdn_channels();
    let v_dim = c.gdn_v_dim();
    let slots = c.n_used + 1;
    let qsa_score_stride = (c.ctx / QSA_POOL).max(1).next_multiple_of(4);
    let qsa_list_stride = (c.qsa_kept * QSA_POOL + QSA_POOL - 1).next_multiple_of(4);
    let prep_row = geom
        .delta
        .prepared_elems(c.gdn_n_k)
        .ok_or_else(|| refuse("delta prep layout wraps"))?;
    let pass_slots = m * slots;
    let tiles_words = route_table_words(pass_slots, c.n_experts + 1);

    let mut one_scale = alloc.buffer(Elems(1))?;
    one_scale.write(&[1.0f32])?;
    let lane_zero = zeroed(alloc, 1)?;
    let fault = MetalFaultWord::new(device.handle())?;

    Ok(Scratch {
        token_ids: zeroed(alloc, m)?,
        one_scale,
        lane_zero,
        emb: zeroed(alloc, m * h)?,
        res: [zeroed(alloc, m * wide)?, zeroed(alloc, m * wide)?],
        xn: zeroed(alloc, m * wide)?,
        hc_down: zeroed(alloc, m * (c.hc_rank + STREAMS))?,
        hc_inj: zeroed(alloc, m * STREAMS)?,
        hc_lo: zeroed(alloc, m * c.hc_rank)?,
        hc_wgt: zeroed(alloc, m * STREAMS)?,
        hc_g: zeroed(alloc, m * wide)?,
        mixed: zeroed(alloc, m * h)?,
        y: zeroed(alloc, m * h)?,
        ple_e: zeroed(alloc, m * h)?,
        ple_key: zeroed(alloc, m * wide)?,
        ple_val: zeroed(alloc, m * h)?,
        ple_gv: zeroed(alloc, m * wide)?,
        ple_ngv: zeroed(alloc, m * wide)?,
        gdn_qkv: zeroed(alloc, m * ch)?,
        gdn_z: zeroed(alloc, m * v_dim)?,
        gdn_qkv_z: zeroed(alloc, m * (ch + v_dim))?,
        gdn_beta: zeroed(alloc, m * c.gdn_n_v)?,
        gdn_alpha: zeroed(alloc, m * c.gdn_n_v)?,
        gdn_ba: zeroed(alloc, m * 2 * c.gdn_n_v)?,
        gdn_g: zeroed(alloc, m * v_dim)?,
        gdn_partials: zeroed(alloc, m * geom.delta.partials_stride)?,
        gdn_prep: zeroed(alloc, m * prep_row)?,
        qsa_q: zeroed(alloc, m * c.n_head * c.head_dim * 2)?,
        qsa_k: zeroed(alloc, m * c.n_kv * c.head_dim)?,
        qsa_v: zeroed(alloc, m * c.n_kv * c.head_dim)?,
        qsa_idx_q: zeroed(alloc, m * QSA_HEADS * QSA_DIM)?,
        qsa_idx_k: zeroed(alloc, m * QSA_DIM)?,
        qsa_scores: zeroed(alloc, m * qsa_score_stride)?,
        qsa_list: zeroed(alloc, m * qsa_list_stride)?,
        qsa_vis: zeroed(alloc, m)?,
        qsa_out: zeroed(alloc, m * c.n_head * c.head_dim)?,
        qsa_score_stride,
        qsa_list_stride,
        route_partials: zeroed(alloc, geom.router.partials)?,
        route_ticket: zeroed(alloc, 1)?,
        route_logits: zeroed(alloc, geom.router.rows)?,
        route_ids: zeroed(alloc, slots)?,
        route_w: zeroed(alloc, slots)?,
        expert_h: zeroed(alloc, slots * c.ff_expert)?,
        pass_route_logits: zeroed(alloc, m * geom.router.rows.next_multiple_of(4))?,
        pass_route_ids: zeroed(alloc, pass_slots)?,
        pass_route_w: zeroed(alloc, pass_slots)?,
        pass_sorted: zeroed(alloc, pass_slots)?,
        pass_inv: zeroed(alloc, pass_slots)?,
        pass_tiles: zeroed(alloc, tiles_words)?,
        pass_expert_h: zeroed(alloc, pass_slots * c.ff_expert)?,
        pass_expert_y: zeroed(alloc, pass_slots * h)?,
        gemm_f16: zeroed(alloc, m * wide)?,
        logits: zeroed(alloc, c.vocab)?,
        step_id: zeroed(alloc, 1)?,
        fault,
    })
}

#[cfg(test)]
mod gather_tests {
    use std::collections::HashSet;
    use std::sync::Mutex;
    use std::thread::{self, ThreadId};

    use super::{GATHER_THREADS, GgmlType, Rows, dequant_row, in_threads, refuse};
    use crate::arch::qwen4exp::session::SessionError;

    /// A table of `rows` rows of `ty`, `width` values a row, every row its own blocks: Q8_0's
    /// block is an f16 scale then its 32 int8 values. A row's bytes, and the bytes.
    fn table(ty: GgmlType, rows: usize, width: usize) -> (usize, Vec<u8>) {
        let blck = ty.blck_size().expect("Q8_0 is a named type") as usize;
        let size = ty.type_size().expect("Q8_0 is a named type") as usize;
        let row_bytes = width / blck * size;
        let mut data = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..width / blck {
                let at = r * row_bytes + b * size;
                let scale = (0x3c00 + ((r + b) % 8) as u16).to_le_bytes();
                data[at..at + 2].copy_from_slice(&scale);
                for k in 0..blck {
                    data[at + 2 + k] = (r * 7 + b * 3 + k * 5) as u8;
                }
            }
        }
        (row_bytes, data)
    }

    /// The values of `ids`' rows as a read in order dequantizes them, as their bits.
    fn in_order(
        ty: GgmlType,
        data: &[u8],
        row_bytes: usize,
        width: usize,
        ids: &[u32],
    ) -> Vec<u32> {
        let mut out = vec![0.0f32; ids.len() * width];
        for (i, &id) in ids.iter().enumerate() {
            let src = id as usize * row_bytes;
            dequant_row(
                ty,
                &data[src..src + row_bytes],
                &mut out[i * width..][..width],
            )
            .expect("a row of the table decodes");
        }
        bits(&out)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    fn rows_of<'a>(
        ty: GgmlType,
        data: &'a [u8],
        row_bytes: usize,
        ids: &'a [u32],
        decoded: &'a mut [f32],
        width: usize,
    ) -> Rows<'a> {
        Rows {
            ty,
            data,
            row_bytes,
            width,
            ids,
            decoded,
        }
    }

    /// The runs put every row where a read in order puts it. A thread a row up to the cap and
    /// none beside the caller for a row alone; past the cap as many threads as the rows make
    /// runs of near-equal size (17 rows are nine runs of two rows or one, 1,024 are sixteen of
    /// 64), no run more than a row longer than another.
    ///
    /// Mutant: a run written from its run's first row, or every run left to the caller.
    #[test]
    fn the_runs_read_every_row_where_a_read_in_order_does() {
        let (ty, rows, width) = (GgmlType::Q8_0, 1_024, 128);
        let (row_bytes, data) = table(ty, rows, width);
        let order: Vec<u32> = (0..rows as u32).rev().collect();
        for (n, threads) in [
            (1, 1),
            (2, 2),
            (GATHER_THREADS - 1, GATHER_THREADS - 1),
            (GATHER_THREADS, GATHER_THREADS),
            (GATHER_THREADS + 1, 9),
            (33, 11),
            (rows, GATHER_THREADS),
        ] {
            let ids = &order[..n];
            let mut decoded = vec![f32::NAN; n * width];
            let read_on = Mutex::new((HashSet::<ThreadId>::new(), Vec::new()));
            let any = in_threads(ids, &mut decoded, width, |run, out| {
                read_on
                    .lock()
                    .expect("no run panics while holding the lock")
                    .0
                    .insert(thread::current().id());
                for (k, &id) in run.iter().enumerate() {
                    let src = id as usize * row_bytes;
                    dequant_row(
                        ty,
                        &data[src..src + row_bytes],
                        &mut out[k * width..][..width],
                    )
                    .expect("a row of the table decodes");
                }
                read_on
                    .lock()
                    .expect("no run panics while holding the lock")
                    .1
                    .push(run.len());
                Ok(true)
            })
            .expect("no run refuses");
            assert!(any, "{n} rows: every run says so, so the gather does");
            assert_eq!(
                bits(&decoded),
                in_order(ty, &data, row_bytes, width, ids),
                "{n} rows: each row's values sit at the row's place"
            );
            let (used, run_lens) = read_on.into_inner().expect("no run panicked");
            assert_eq!(
                used.len(),
                threads,
                "{n} rows read on {threads} threads, the caller among them"
            );
            assert_eq!(
                run_lens.iter().sum::<usize>(),
                n,
                "{n} rows: every row is in a run"
            );
            let mut by_len = run_lens.clone();
            by_len.sort_unstable();
            assert!(
                by_len
                    .last()
                    .zip(by_len.first())
                    .is_some_and(|(long, short)| long - short <= 1),
                "{n} rows: no run is more than a row longer than another, {:?}",
                run_lens
            );
        }
    }

    /// A refusal is the lowest refusing row's: the caller's run's over a spawned run's that
    /// refused long before it, and of two spawned runs the lower's though it refused last.
    ///
    /// Mutant: the refusal that came first in time returned.
    #[test]
    fn the_refusal_is_the_lowest_row_whichever_run_refused_first() {
        // Sixteen runs of four rows, a thread a run; the first three refuse.
        const PER: usize = 4;
        let ids: Vec<u32> = (0..(GATHER_THREADS * PER) as u32).collect();
        let refuse_row = |run: &[u32]| {
            let first = usize::try_from(run[0]).expect("a row id fits") / PER;
            match first {
                0 => {
                    thread::sleep(std::time::Duration::from_millis(40));
                    refuse("the caller's run: its last row")
                }
                1 => {
                    thread::sleep(std::time::Duration::from_millis(20));
                    refuse("the second run: its last row")
                }
                _ => refuse("the third run: its last row"),
            }
        };
        for (refusing, want) in [
            (vec![0, 1, 2], "the caller's run: its last row"),
            (vec![1, 2], "the second run: its last row"),
            (vec![2], "the third run: its last row"),
        ] {
            let mut decoded = vec![0.0; ids.len()];
            let err = in_threads(&ids, &mut decoded, 1, |run, _| {
                let first = usize::try_from(run[0]).expect("a row id fits") / PER;
                match refusing.contains(&first) {
                    true => Err(refuse_row(run)),
                    false => Ok(false),
                }
            })
            .expect_err("a run refuses");
            let SessionError::Shape { detail, .. } = err else {
                panic!("a run's refusal is the session's: {err:?}");
            };
            assert_eq!(detail, want, "runs {refusing:?} refuse");
        }
    }

    /// Rows read on threads hold what a read in order puts there, a row a thread up to the cap
    /// and a run of rows to a thread past it.
    #[test]
    fn the_rows_read_on_threads_hold_what_a_read_in_order_puts_there() {
        let (ty, rows, width) = (GgmlType::Q8_0, 64, 128);
        let (row_bytes, data) = table(ty, rows, width);
        let order: Vec<u32> = (0..rows as u32).map(|r| (r * 13) % rows as u32).collect();
        for n in [1, 2, GATHER_THREADS, GATHER_THREADS + 1, rows] {
            let ids = &order[..n];
            let mut decoded = vec![f32::NAN; n * width];
            rows_of(ty, &data, row_bytes, ids, &mut decoded, width)
                .read_all(true)
                .expect("every row decodes");
            assert_eq!(
                bits(&decoded),
                in_order(ty, &data, row_bytes, width, ids),
                "{n} rows: each row's values sit at the row's place"
            );
        }
    }

    /// A row's read is a page-in when it runs past [`super::PAGE_IN`] and is not on a short
    /// read: the wide row's every time (four million values, over half a millisecond even in a
    /// release build), the narrow one's on some of many — a short read can be preempted, so no
    /// single one of them is held to it.
    ///
    /// Mutant: a read's line moved where no dequant crosses it.
    #[test]
    fn a_read_past_the_page_in_line_is_one_and_a_short_read_is_not() {
        let (ty, rows, width) = (GgmlType::Q8_0, 4, 1 << 22);
        let ids: Vec<u32> = (0..rows as u32).collect();
        let (row_bytes, data) = table(ty, rows, width);
        let mut decoded = vec![0.0; rows * width];
        let mut wide = rows_of(ty, &data, row_bytes, &ids, &mut decoded, width);
        for i in 0..rows {
            assert!(
                wide.read(i).expect("a wide row decodes"),
                "row {i}: {width} values take longer than a page-in's line"
            );
        }
        let width = 128;
        let (row_bytes, data) = table(ty, rows, width);
        let mut decoded = vec![0.0; rows * width];
        let mut narrow = rows_of(ty, &data, row_bytes, &ids, &mut decoded, width);
        let short = (0..256)
            .map(|i| narrow.read(i % rows).expect("a narrow row decodes"))
            .any(|page_in| !page_in);
        assert!(
            short,
            "some of 256 reads of 128 values finish inside a page-in's line"
        );
    }

    /// A gather reads its rows on the caller until one is a page-in, then the rest on threads
    /// (the caller keeping the first of their runs), and says it met one; a gather of rows that
    /// are no page-ins stays on the caller and says so; told the gather before met one, the
    /// gather reads every row on threads. The rows are where a read in order puts them either
    /// way.
    ///
    /// Mutant: the rest of the rows read on the caller, or the gather before forgotten.
    #[test]
    fn after_a_page_in_the_rest_of_the_gather_is_read_on_threads() {
        const ROWS: usize = 2 * GATHER_THREADS;
        const WIDTH: usize = 128;
        let ty = GgmlType::Q8_0;
        let (row_bytes, data) = table(ty, ROWS, WIDTH);
        let ids: Vec<u32> = (0..ROWS as u32).collect();
        let caller = thread::current().id();
        let range = |rows: std::ops::Range<usize>| rows.map(|r| r as u32).collect::<Vec<_>>();
        #[derive(Debug)]
        struct Case {
            /// The rows whose read is a page-in.
            page_ins: Vec<u32>,
            /// Whether the gather before met one.
            fresh: bool,
            /// The threads that read, the caller among them.
            threads: usize,
            /// The rows the caller reads: those before the first page-in and it, then the
            /// first run of the rest.
            on_caller: Vec<u32>,
        }
        let cases = [
            Case {
                page_ins: Vec::new(),
                fresh: false,
                threads: 1,
                on_caller: range(0..ROWS),
            },
            Case {
                page_ins: range(0..1),
                fresh: false,
                threads: GATHER_THREADS,
                on_caller: range(0..3),
            },
            // 26 rows are left; two a run over 13 threads, the caller's the first two.
            Case {
                page_ins: range(5..6),
                fresh: false,
                threads: 13,
                on_caller: range(0..8),
            },
            Case {
                page_ins: range(ROWS - 1..ROWS),
                fresh: false,
                threads: 1,
                on_caller: range(0..ROWS),
            },
            Case {
                page_ins: Vec::new(),
                fresh: true,
                threads: GATHER_THREADS,
                on_caller: range(0..2),
            },
            Case {
                page_ins: range(9..10),
                fresh: true,
                threads: GATHER_THREADS,
                on_caller: range(0..2),
            },
        ];
        for case in &cases {
            let mut decoded = vec![f32::NAN; ROWS * WIDTH];
            let mut rows = rows_of(ty, &data, row_bytes, &ids, &mut decoded, WIDTH);
            let read_on = Mutex::new(vec![None; ROWS]);
            let met = rows
                .read_rows(case.fresh, |rows, i| {
                    // The row is read for its values; whether it is a page-in is the case's.
                    let id = rows.ids[i];
                    read_on
                        .lock()
                        .expect("no run panics while holding the lock")[id as usize] =
                        Some(thread::current().id());
                    rows.read(i).map(|_| case.page_ins.contains(&id))
                })
                .expect("every row decodes");
            assert_eq!(
                met,
                !case.page_ins.is_empty(),
                "{case:?}: the gather says whether it met a page-in"
            );
            assert_eq!(
                bits(&decoded),
                in_order(ty, &data, row_bytes, WIDTH, &ids),
                "{case:?}: each row's values sit at the row's place"
            );
            let read_on = read_on.into_inner().expect("no run panicked");
            let on_caller = read_on
                .iter()
                .zip(&ids)
                .filter(|(on, _)| **on == Some(caller))
                .map(|(_, &id)| id)
                .collect::<Vec<_>>();
            assert_eq!(
                on_caller, case.on_caller,
                "{case:?}: the rows the caller reads"
            );
            let threads = read_on
                .iter()
                .filter_map(Option::as_ref)
                .collect::<HashSet<_>>();
            assert_eq!(
                threads.len(),
                case.threads,
                "{case:?}: the threads that read, the caller among them"
            );
        }
    }
}
