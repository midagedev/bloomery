//! The first layers of a Muse Glimmer trunk run on the host, for a file whose whole trunk the card
//! does not hold: the embedding, its weightless norm and layers `[0, M)`, the card's body being the
//! trunk's tail (`gguf::Split::tail`), whose first layer reads the rows this returns in place of
//! the embedding's norm ([`attach`]). Every walk of the body, a step, a prompt's unit and a verify,
//! runs its ids here first ([`GlimmerBody::run_host`]) and copies the rows from one pinned page.
//!
//! The layer is llama.cpp's `src/models/muse-glimmer.cpp`: pre-norm, q/k/v, the per-head q/k norm,
//! the rope in NORM pairs on the sliding layers, scaled softmax attention over the window (sliding)
//! or every key (full), times `sigmoid(gate · x)`, the output projection, a post-norm at 1e-8 and
//! the residual; then pre-norm, SwiGLU, a post-norm at 1e-8 and the residual. The projections are
//! the CPU engine's fused kernels (`model::ops`).

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Mutex;

use bloomery_gpu::{Gpu, GpuError};
use cuda_core::{CudaStream, PinnedHostBuffer};
use gguf::{GgmlType, Split, TensorInfo, Value};
use model::arch::glimmer::ARCH;
use model::ops::{Tensor2, matmul_q, matmul_q_group, rms_norm};

use crate::body::{GlimmerBody, GlimmerModel, WHAT, shape};
use crate::half::{self, dots, push_f16, weigh};
use crate::step::{Fixed, Walk};
use crate::stream::Stream;

/// The epsilon of the two post-norms, which the file's own does not set.
const POST_EPS: f32 = 1e-8;

/// The sliding layers' keys held past the window: the deepest cut below the written end a sequence
/// serves. The card's rings hold less (`runtime::stores::ring_rows`), so every cut they grant is
/// one this grants.
const CUT_REACH: usize = 4096;

/// The keys of one block of an attention scan: a block's K rows (128 floats each) stay in L2 while
/// the queries of a group read them.
const KEY_BLOCK: usize = 512;

/// The query rows a prompt's attention scans the keys for at once.
const QUERY_ROWS: usize = 4;

fn err(s: impl std::fmt::Display) -> GpuError {
    shape(format!("host layers: {s}"))
}

/// One layer's keys and values, a run a K/V head, `hd` values a position from position `base`, in the
/// f16 the card's stores hold ([`crate::stream`] exchanges the two as they are).
#[derive(Clone, Default)]
struct LayerKv {
    base: usize,
    k: Vec<Vec<u16>>,
    v: Vec<Vec<u16>>,
}

/// One sequence's host state: every host layer's keys and values up to `len` positions.
#[derive(Clone, Default)]
pub struct HostSeq {
    layers: Vec<LayerKv>,
    len: usize,
    /// The first position a cut to the last prompt's mark reads ([`crate::seq::seq_mark`]): a sliding
    /// layer drops no key from it on.
    floor: Option<usize>,
}

/// The host bytes the first layers of a file take, read from its header.
#[derive(Default)]
pub struct HostShape {
    weights: u64,
    sliding: u64,
    full: u64,
    /// One layer's keys and values of one position.
    row: u64,
    window: u64,
}

impl HostShape {
    /// The first `layers` layers of `split`; refused by name where a key they are sized by is missing.
    pub fn read(split: &Split, layers: usize) -> Result<HostShape, GpuError> {
        if layers == 0 {
            return Ok(HostShape::default());
        }
        let uint = |k: &str| {
            split
                .arch_get_u64(k)
                .ok_or_else(|| err(format!("no {ARCH}.{k}")))
        };
        let pattern = split
            .arch_get_arr("attention.sliding_window_pattern")
            .ok_or_else(|| err("no attention.sliding_window_pattern"))?;
        let sliding = pattern
            .iter()
            .take(layers)
            .filter(|v| v.as_bool() == Some(true))
            .count() as u64;
        let weights = split
            .iter_tensors()
            .filter(|(_, t)| of_the_first(&t.name, layers))
            .map(|(_, t)| t.nbytes)
            .sum();
        let heads = uint("attention.head_count_kv")?;
        Ok(HostShape {
            weights,
            sliding,
            full: layers as u64 - sliding,
            row: heads * uint("attention.key_length")? * 2 * size_of::<u16>() as u64,
            window: uint("attention.sliding_window")?,
        })
    }

    /// The bytes of the layers' tensors and the embedding's.
    #[must_use]
    pub fn weights(&self) -> u64 {
        self.weights
    }

    /// The most a sequence of `positions` holds ([`HostHead::trim`]'s bound on a sliding layer).
    #[must_use]
    pub fn seq_bytes(&self, positions: usize) -> u64 {
        let n = positions as u64;
        let held = n.min(2 * (self.window + CUT_REACH as u64));
        self.row * (self.full * n + self.sliding * held)
    }
}

/// Whether `name` is the embedding or a tensor of the first `layers` layers.
fn of_the_first(name: &str, layers: usize) -> bool {
    name == "token_embd.weight"
        || name
            .strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .and_then(|(l, _)| l.parse::<usize>().ok())
            .is_some_and(|l| l < layers)
}

impl HostSeq {
    /// The host bytes the keys and values take.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|kv| kv.k.iter().chain(&kv.v))
            .map(|run| size_of_val(&run[..]))
            .sum()
    }

    fn new(layers: usize, kv_heads: usize) -> HostSeq {
        let empty = LayerKv {
            base: 0,
            k: vec![Vec::new(); kv_heads],
            v: vec![Vec::new(); kv_heads],
        };
        HostSeq {
            layers: vec![empty; layers],
            len: 0,
            floor: None,
        }
    }

    /// Drop the rows from position `pos` on, `hd` values a head's row.
    fn cut(&mut self, pos: usize, hd: usize) {
        for kv in &mut self.layers {
            let keep = pos.saturating_sub(kv.base) * hd;
            for run in kv.k.iter_mut().chain(&mut kv.v) {
                run.truncate(keep);
            }
        }
        self.len = pos;
    }
}

/// A projection's tensor, found once at the load: its shard and its entry there.
struct Site {
    shard: usize,
    info: TensorInfo,
}

/// What a layer is made of.
struct Layer {
    sliding: bool,
    /// q, k, v and the attention gate, which one quantized `x` feeds.
    attn: [Site; 4],
    attn_out: Site,
    /// The SwiGLU's gate and up.
    ffn: [Site; 2],
    ffn_down: Site,
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attn_post: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_post: Vec<f32>,
}

/// The host layers and the live sequence they hold.
pub struct HostHead {
    split: Split,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    window: usize,
    eps: f32,
    inv_freq: Vec<f32>,
    layers: Vec<Layer>,
    seq: HostSeq,
    /// The layers a block draft reads the entering rows of, and those rows of the last run.
    taps: Vec<(usize, Vec<f32>)>,
}

impl HostHead {
    /// The first `layers` layers of `split` (the whole file) with an empty sequence, their tensors'
    /// pages read in. Refused by name: a CPU without AVX2, FMA and F16C, a tensor or key the
    /// layers read that the file does not hold.
    pub fn open(split: Split, layers: usize) -> Result<HostHead, GpuError> {
        if !half::supported() {
            return Err(err("the CPU has no AVX2, FMA and F16C"));
        }
        let uint = |k: &str| {
            split
                .arch_get_u64(k)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .ok_or_else(|| err(format!("no {ARCH}.{k}")))
        };
        let hidden = uint("embedding_length")?;
        let heads = uint("attention.head_count")?;
        let kv_heads = uint("attention.head_count_kv")?;
        let hd = uint("attention.key_length")?;
        let window = uint("attention.sliding_window")?;
        let eps = split
            .arch_get_f32("attention.layer_norm_rms_epsilon")
            .ok_or_else(|| err("no attention.layer_norm_rms_epsilon"))?;
        let base = split
            .arch_get_f32("rope.freq_base_swa")
            .or_else(|| split.arch_get_f32("rope.freq_base"))
            .ok_or_else(|| err("no rope.freq_base"))?;
        let pattern = split
            .arch_get_arr("attention.sliding_window_pattern")
            .ok_or_else(|| err("no attention.sliding_window_pattern"))?;
        if !heads.is_multiple_of(kv_heads) || !hd.is_multiple_of(8) {
            return Err(err(format!("{heads} heads over {kv_heads} of width {hd}")));
        }
        let gain = |l: usize, n: &str, len: usize| -> Result<Vec<f32>, GpuError> {
            let name = format!("blk.{l}.{n}.weight");
            let (_, t) = split.find(&name).ok_or_else(|| err(format!("no {name}")))?;
            let bytes = split.data(&name).map_err(|e| err(format!("{name}: {e}")))?;
            if t.ty != GgmlType::F32 || bytes.len() != len * size_of::<f32>() {
                return Err(err(format!("{name} is not {len} F32 values")));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };
        let site = |l: usize, n: &str| -> Result<Site, GpuError> {
            let name = format!("blk.{l}.{n}.weight");
            let (shard, info) = split.find(&name).ok_or_else(|| err(format!("no {name}")))?;
            Ok(Site {
                shard,
                info: info.clone(),
            })
        };
        let read = (0..layers)
            .map(|l| {
                Ok(Layer {
                    sliding: pattern
                        .get(l)
                        .and_then(Value::as_bool)
                        .ok_or_else(|| err(format!("no sliding_window_pattern for layer {l}")))?,
                    attn: [
                        site(l, "attn_q")?,
                        site(l, "attn_k")?,
                        site(l, "attn_v")?,
                        site(l, "attn_gate")?,
                    ],
                    attn_out: site(l, "attn_output")?,
                    ffn: [site(l, "ffn_gate")?, site(l, "ffn_up")?],
                    ffn_down: site(l, "ffn_down")?,
                    attn_norm: gain(l, "attn_norm", hidden)?,
                    q_norm: gain(l, "attn_q_norm", hd)?,
                    k_norm: gain(l, "attn_k_norm", hd)?,
                    attn_post: gain(l, "post_attention_norm", hidden)?,
                    ffn_norm: gain(l, "ffn_norm", hidden)?,
                    ffn_post: gain(l, "post_ffw_norm", hidden)?,
                })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let head = HostHead {
            hidden,
            heads,
            kv_heads,
            hd,
            window,
            eps,
            inv_freq: (0..hd / 2)
                .map(|i| base.powf(-((2 * i) as f32) / hd as f32))
                .collect(),
            layers: read,
            seq: HostSeq::new(layers, kv_heads),
            taps: Vec::new(),
            split,
        };
        head.read_pages()?;
        Ok(head)
    }

    /// Read every page of the host layers' tensors in, so the first request does not wait on the
    /// disk.
    fn read_pages(&self) -> Result<(), GpuError> {
        for (_, t) in self.split.iter_tensors() {
            if !of_the_first(&t.name, self.layers.len()) {
                continue;
            }
            let bytes = self.split.data(&t.name).map_err(err)?;
            threads::pool().for_each_chunk(bytes.len().div_ceil(4096), |pages| {
                let sum = pages.fold(0u8, |a, p| a.wrapping_add(bytes[p * 4096]));
                std::hint::black_box(sum);
            });
        }
        Ok(())
    }

    /// The layers the host runs.
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// The live sequence cut to its first `pos` positions. Refused by name: a cut past its end, or
    /// one whose window a sliding layer no longer holds.
    fn truncate(&mut self, pos: usize) -> Result<(), GpuError> {
        if pos == 0 {
            self.seq = self.empty_seq();
            return Ok(());
        }
        let hd = self.hd;
        let seq = &mut self.seq;
        if pos > seq.len {
            return Err(err(format!("a cut to {pos} of {} positions", seq.len)));
        }
        let from = (pos + 1).saturating_sub(self.window);
        if seq
            .layers
            .iter()
            .zip(&self.layers)
            .any(|(kv, l)| kv.base > if l.sliding { from } else { 0 })
        {
            return Err(err(format!("a cut to {pos} loses window keys")));
        }
        seq.cut(pos, hd);
        Ok(())
    }

    /// A prompt ended at `pos`: keep what a cut to as deep as a card's ring goes below it reads.
    pub(crate) fn mark(&mut self, pos: usize) {
        self.seq.floor = Some(pos.saturating_sub(self.window + CUT_REACH));
    }

    /// A sequence of no position.
    pub(crate) fn empty_seq(&self) -> HostSeq {
        HostSeq::new(self.layers.len(), self.kv_heads)
    }

    /// Exchange the live sequence with `seq`.
    pub(crate) fn swap(&mut self, seq: &mut HostSeq) {
        std::mem::swap(&mut self.seq, seq);
    }

    fn shard(&self, w: &Site) -> Result<&gguf::Gguf, GpuError> {
        self.split
            .shard(w.shard)
            .ok_or_else(|| err(format!("{}: no shard {}", w.info.name, w.shard)))
    }

    /// `W · x`.
    fn project(&self, w: &Site, x: &Tensor2) -> Result<Tensor2, GpuError> {
        matmul_q(self.shard(w)?, &w.info, x).map_err(|e| err(format!("{}: {e}", w.info.name)))
    }

    /// `W · x` of each of `ws`, `x` quantized once for the lot.
    fn project_all<const N: usize>(
        &self,
        ws: &[Site; N],
        x: &Tensor2,
    ) -> Result<[Tensor2; N], GpuError> {
        let out = if ws.iter().all(|w| w.shard == ws[0].shard) {
            let infos = ws.each_ref().map(|w| &w.info);
            matmul_q_group(self.shard(&ws[0])?, &infos, &[x; N])
                .map_err(|e| err(format!("{} and beside: {e}", ws[0].info.name)))?
        } else {
            ws.iter()
                .map(|w| self.project(w, x))
                .collect::<Result<Vec<_>, _>>()?
        };
        out.try_into()
            .map_err(|_| err(format!("{} and beside: outputs short", ws[0].info.name)))
    }

    /// The embedding rows of `ids`.
    fn embed(&self, ids: &[u32]) -> Result<Tensor2, GpuError> {
        const NAME: &str = "token_embd.weight";
        let (_, e) = self
            .split
            .find(NAME)
            .ok_or_else(|| err(format!("no {NAME}")))?;
        let bytes = self.split.data(NAME).map_err(err)?;
        let vocab = e.dims.get(1).copied().unwrap_or(1) as usize;
        let row = bytes.len() / vocab;
        let mut x = Tensor2::zeros(self.hidden, ids.len());
        for (t, &id) in ids.iter().enumerate() {
            let id = id as usize;
            if id >= vocab {
                return Err(err(format!("token {id} past vocabulary {vocab}")));
            }
            gguf::quant::dequant_row(e.ty, &bytes[id * row..(id + 1) * row], x.col_mut(t))
                .map_err(|e| err(format!("embedding row {id}: {e}")))?;
        }
        Ok(x)
    }

    /// The file the layers are read from.
    pub(crate) fn split(&self) -> &Split {
        &self.split
    }

    /// The live sequence cut to `pos` where it is not there.
    fn stand_at(&mut self, pos: usize) -> Result<(), GpuError> {
        if pos == self.seq.len {
            return Ok(());
        }
        self.truncate(pos)
    }

    /// The rows entering layer 0 for `ids`: their embeddings by the weightless norm.
    fn enter(&self, ids: &[u32]) -> Result<Tensor2, GpuError> {
        Ok(rms_norm(
            &self.embed(ids)?,
            &vec![1.0f32; self.hidden],
            self.eps,
        ))
    }

    /// Where layer `l` is tapped, its tap's `m` rows to `read`.
    pub(crate) fn tap(
        &mut self,
        l: usize,
        m: usize,
        read: impl FnOnce(&mut [f32]) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        match self.taps.iter_mut().find(|(t, _)| *t == l) {
            Some((_, rows)) => {
                rows.resize(m * self.hidden, 0.0);
                read(rows)
            }
            None => Ok(()),
        }
    }

    /// What layer `l`'s rows from `at` on read of K/V head `h` below `at`: the first position, its
    /// keys and its values.
    pub(crate) fn keys(
        &self,
        l: usize,
        h: usize,
        at: usize,
    ) -> Result<(usize, &[u16], &[u16]), GpuError> {
        let kv = &self.seq.layers[l];
        let from = self.first_key(self.layers[l].sliding, at).min(at);
        let run = from
            .checked_sub(kv.base)
            .map(|first| first * self.hd..(at - kv.base) * self.hd);
        run.and_then(|r| Some((from, kv.k[h].get(r.clone())?, kv.v[h].get(r)?)))
            .ok_or_else(|| err(format!("layer {l} does not hold positions {from}..{at}")))
    }

    /// Append `m` positions the card ran, each layer's K and V as `[head][row][hd]`.
    fn land<'a>(&mut self, m: usize, layers: impl Iterator<Item = (&'a [u16], &'a [u16])>) {
        let (mut seq, run) = (std::mem::take(&mut self.seq), m * self.hd);
        for ((kv, layer), (k, v)) in seq.layers.iter_mut().zip(&self.layers).zip(layers) {
            self.trim(kv, layer.sliding, (seq.len, seq.floor));
            for (runs, src) in [(&mut kv.k, k), (&mut kv.v, v)] {
                for (to, head) in runs.iter_mut().zip(src.chunks_exact(run)) {
                    to.extend_from_slice(head);
                }
            }
        }
        seq.len += m;
        self.seq = seq;
    }

    /// The rows entering the card's first layer for `ids` at positions `pos ..`, row after row: the
    /// sequence cut to `pos` first, the positions appended to it. A failed run appends none.
    fn run(&mut self, ids: &[u32], pos: usize) -> Result<Vec<f32>, GpuError> {
        self.stand_at(pos)?;
        let mut seq = std::mem::take(&mut self.seq);
        let mut taps = std::mem::take(&mut self.taps);
        let r = self.run_on(&mut seq, &mut taps, ids);
        if r.is_err() {
            seq.cut(pos, self.hd);
        }
        (self.seq, self.taps) = (seq, taps);
        r
    }

    fn run_on(
        &self,
        seq: &mut HostSeq,
        taps: &mut [(usize, Vec<f32>)],
        ids: &[u32],
    ) -> Result<Vec<f32>, GpuError> {
        let rows = ids.len();
        let mut x = self.enter(ids)?;
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some((_, rows)) = taps.iter_mut().find(|(t, _)| *t == l) {
                rows.clone_from(&x.data);
            }
            let xn = rms_norm(&x, &layer.attn_norm, self.eps);
            let [q, k, v, gate] = self.project_all(&layer.attn, &xn)?;
            let per_head = |t: Tensor2, heads: usize, gain: &[f32]| {
                rms_norm(
                    &Tensor2::from_vec(self.hd, heads * rows, t.into_data()),
                    gain,
                    self.eps,
                )
            };
            let mut q = per_head(q, self.heads, &layer.q_norm);
            let mut k = per_head(k, self.kv_heads, &layer.k_norm);
            if layer.sliding {
                self.rope(&mut q.data, self.heads, seq.len);
                self.rope(&mut k.data, self.kv_heads, seq.len);
            }
            let kv = &mut seq.layers[l];
            self.append(kv, layer.sliding, (seq.len, seq.floor), (&k.data, &v.data));
            let mut att = self.attend(kv, layer.sliding, seq.len, &q.data, rows);
            each_mut(&mut att, |at, part| {
                for (a, g) in part.iter_mut().zip(&gate.data[at..]) {
                    *a /= 1.0 + (-g).exp();
                }
            });
            let att = Tensor2::from_vec(self.heads * self.hd, rows, att);
            let out = self.project(&layer.attn_out, &att)?;
            add(&mut x, &rms_norm(&out, &layer.attn_post, POST_EPS));

            let xn = rms_norm(&x, &layer.ffn_norm, self.eps);
            let [g, mut u] = self.project_all(&layer.ffn, &xn)?;
            each_mut(&mut u.data, |at, part| {
                for (u, g) in part.iter_mut().zip(&g.data[at..]) {
                    *u *= g / (1.0 + (-g).exp());
                }
            });
            let out = self.project(&layer.ffn_down, &u)?;
            add(&mut x, &rms_norm(&out, &layer.ffn_post, POST_EPS));
        }
        seq.len += rows;
        Ok(x.into_data())
    }

    /// The NORM-pair rotation of `x`'s rows, `heads` of `hd` floats a position from `pos0`.
    fn rope(&self, x: &mut [f32], heads: usize, pos0: usize) {
        for (t, row) in x.chunks_exact_mut(heads * self.hd).enumerate() {
            let at = (pos0 + t) as f32;
            let turn: Vec<(f32, f32)> = self.inv_freq.iter().map(|f| (at * f).sin_cos()).collect();
            for head in row.chunks_exact_mut(self.hd) {
                for (pair, (s, c)) in head.as_chunks_mut::<2>().0.iter_mut().zip(&turn) {
                    let [a, b] = *pair;
                    *pair = [a * c - b * s, a * s + b * c];
                }
            }
        }
    }

    /// Drop a sliding layer's oldest keys once it holds twice what it keeps of `len` positions.
    fn trim(&self, kv: &mut LayerKv, sliding: bool, (len, floor): (usize, Option<usize>)) {
        let hd = self.hd;
        let keep = self.window + CUT_REACH;
        if sliding && len - kv.base >= 2 * keep {
            let to = (len - keep).min(floor.unwrap_or(usize::MAX));
            let drop = to.saturating_sub(kv.base);
            for run in kv.k.iter_mut().chain(&mut kv.v) {
                run.drain(..drop * hd);
            }
            kv.base += drop;
        }
    }

    /// Append the rows of `k` and `v` (`kv_heads * hd` floats a position) after `len` positions.
    fn append(
        &self,
        kv: &mut LayerKv,
        sliding: bool,
        (len, floor): (usize, Option<usize>),
        (k, v): (&[f32], &[f32]),
    ) {
        let hd = self.hd;
        self.trim(kv, sliding, (len, floor));
        for (runs, src) in [(&mut kv.k, k), (&mut kv.v, v)] {
            for row in src.chunks_exact(self.kv_heads * hd) {
                for (run, head) in runs.iter_mut().zip(row.chunks_exact(hd)) {
                    // SAFETY: `open` asked `half::supported`.
                    unsafe { push_f16(head, run) };
                }
            }
        }
    }

    /// The first position a query at `p` reads.
    fn first_key(&self, sliding: bool, p: usize) -> usize {
        if sliding {
            (p + 1).saturating_sub(self.window)
        } else {
            0
        }
    }

    /// Scaled softmax attention of the `rows` query rows at positions `pos0 ..` over `kv`.
    fn attend(&self, kv: &LayerKv, sliding: bool, pos0: usize, q: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0f32; rows * self.heads * self.hd];
        if rows == 1 {
            self.attend_one(kv, sliding, pos0, q, &mut out);
            return out;
        }
        let units = rows.div_ceil(QUERY_ROWS) * self.kv_heads;
        let dst = SendPtr(out.as_mut_ptr());
        // One unit an index, handed out as threads come free: a full layer's later rows read more.
        let next = std::sync::atomic::AtomicUsize::new(0);
        threads::pool().for_each_chunk(threads::pool().threads(), |_| {
            loop {
                let u = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if u >= units {
                    return;
                }
                let t0 = u / self.kv_heads * QUERY_ROWS;
                let ts = t0..(t0 + QUERY_ROWS).min(rows);
                self.attend_unit(kv, sliding, pos0, q, (ts, u % self.kv_heads), dst);
            }
        });
        out
    }

    /// The queries of rows `ts` that read K/V head `h`, block of keys after block of keys.
    fn attend_unit(
        &self,
        kv: &LayerKv,
        sliding: bool,
        pos0: usize,
        q: &[f32],
        (ts, h): (Range<usize>, usize),
        dst: SendPtr,
    ) {
        thread_local! {
            static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        let (hd, group) = (self.hd, self.heads / self.kv_heads);
        let scale = 1.0 / (hd as f32).sqrt();
        let (keys, values) = (&kv.k[h], &kv.v[h]);
        let lo = self.first_key(sliding, pos0 + ts.start);
        let end = pos0 + ts.end;
        let width = end - lo;
        let query = |t: usize, g: usize| (t * self.heads + h * group + g) * hd;
        let span = |t: usize, block: &Range<usize>| {
            block.start.max(self.first_key(sliding, pos0 + t))..block.end.min(pos0 + t + 1)
        };
        SCORES.with_borrow_mut(|scores| {
            scores.resize(ts.len() * group * width, 0.0);
            let blocks = || {
                (lo..end)
                    .step_by(KEY_BLOCK)
                    .map(|b| b..(b + KEY_BLOCK).min(end))
            };
            for block in blocks() {
                for (i, t) in ts.clone().enumerate() {
                    let js = span(t, &block);
                    if js.is_empty() {
                        continue;
                    }
                    let k = &keys[(js.start - kv.base) * hd..(js.end - kv.base) * hd];
                    for g in 0..group {
                        let at = (i * group + g) * width;
                        let s = &mut scores[at + js.start - lo..at + js.end - lo];
                        let row = &q[query(t, g)..query(t, g) + hd];
                        // SAFETY: `open` asked `half::supported`.
                        unsafe { dots(row, k, scale, s) };
                    }
                }
            }
            for (i, t) in ts.clone().enumerate() {
                let js = span(t, &(lo..end));
                for g in 0..group {
                    let at = (i * group + g) * width;
                    softmax(&mut scores[at + js.start - lo..at + js.end - lo]);
                }
            }
            for block in blocks() {
                for (i, t) in ts.clone().enumerate() {
                    let js = span(t, &block);
                    if js.is_empty() {
                        continue;
                    }
                    let v = &values[(js.start - kv.base) * hd..(js.end - kv.base) * hd];
                    for g in 0..group {
                        let at = (i * group + g) * width;
                        let s = &scores[at + js.start - lo..at + js.end - lo];
                        // SAFETY: a (row, head) belongs to one unit, a unit runs once, and the
                        // buffer holds `rows * heads * hd` floats and outlives the dispatch.
                        let o = unsafe { std::slice::from_raw_parts_mut(dst.at(query(t, g)), hd) };
                        // SAFETY: `open` asked `half::supported`.
                        unsafe { weigh(s, v, o) };
                    }
                }
            }
        });
    }

    /// One query row: the pool's threads share the keys instead of the queries.
    fn attend_one(&self, kv: &LayerKv, sliding: bool, p: usize, q: &[f32], out: &mut [f32]) {
        let (hd, heads, group) = (self.hd, self.heads, self.heads / self.kv_heads);
        let scale = 1.0 / (hd as f32).sqrt();
        let lo = self.first_key(sliding, p);
        let n = p + 1 - lo;
        let from = (lo - kv.base) * hd;
        let mut scores = vec![0f32; heads * n];
        let dst = SendPtr(scores.as_mut_ptr());
        threads::pool().for_each_chunk(n, |js| {
            for b in js.clone().step_by(KEY_BLOCK) {
                let b = b..(b + KEY_BLOCK).min(js.end);
                for g in 0..heads {
                    let k = &kv.k[g / group][from + b.start * hd..from + b.end * hd];
                    // SAFETY: the chunks of `0..n` are disjoint, so head `g`'s scores of `b` have
                    // this one writer, in a buffer of `heads * n` floats that outlives the dispatch.
                    let s =
                        unsafe { std::slice::from_raw_parts_mut(dst.at(g * n + b.start), b.len()) };
                    // SAFETY: `open` asked `half::supported`.
                    unsafe { dots(&q[g * hd..(g + 1) * hd], k, scale, s) };
                }
            }
        });
        threads::pool().for_each_chunk(heads, |gs| {
            for g in gs {
                // SAFETY: head `g`'s scores have this one writer, as above.
                softmax(unsafe { std::slice::from_raw_parts_mut(dst.at(g * n), n) });
            }
        });
        let scores = &scores;
        // Each thread's part by its first key, summed in key order so a query's bits do not depend on
        // which thread finished first.
        let parts = Mutex::new(Vec::new());
        threads::pool().for_each_chunk(n, |js| {
            let mut part = vec![0f32; heads * hd];
            for b in js.clone().step_by(KEY_BLOCK) {
                let b = b..(b + KEY_BLOCK).min(js.end);
                for (g, o) in part.chunks_exact_mut(hd).enumerate() {
                    let v = &kv.v[g / group][from + b.start * hd..from + b.end * hd];
                    // SAFETY: `open` asked `half::supported`.
                    unsafe { weigh(&scores[g * n + b.start..g * n + b.end], v, o) };
                }
            }
            parts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((js.start, part));
        });
        let mut parts = parts.into_inner().unwrap_or_else(|e| e.into_inner());
        parts.sort_unstable_by_key(|(start, _)| *start);
        for (_, part) in &parts {
            for (o, p) in out.iter_mut().zip(part) {
                *o += p;
            }
        }
    }
}

/// Which walk of the body the host layers run for ([`GlimmerBody::run_host`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostRows {
    /// A step's row or a verify's, whose host layers run on the host.
    Step,
    /// A prompt's unit, whose host layers the card runs where it is wide enough.
    Unit,
}

/// A body's host layers: the layers, the page their rows cross to the card in, and the draft taps'
/// rows of both sides.
pub(crate) struct HostPart {
    head: HostHead,
    page: PinnedHostBuffer<f32>,
    merged: Vec<f32>,
    /// The layers' card side for a prompt's units ([`crate::stream::attach`]).
    stream: Option<Stream>,
    /// Whether the page holds the rows entering layer 0 for a unit the card side is to run, and not
    /// those entering the card's first layer.
    streams: bool,
}

impl HostPart {
    /// The page every walk's first layer reads, and its length in floats.
    pub(crate) fn page(&self) -> (*const f32, usize) {
        (self.page.as_slice().as_ptr(), self.page.len())
    }

    pub(crate) fn set_stream(&mut self, stream: Stream) {
        self.stream = Some(stream);
    }

    /// Run the host layers over `walk`'s rows on the card where the page holds layer 0's.
    pub(crate) fn walk(&mut self, fx: &Fixed<'_>, walk: &mut Walk<'_>) -> Result<(), GpuError> {
        match self.stream.as_mut() {
            Some(stream) if self.streams => stream.walk(fx, walk, &mut self.head),
            _ => Ok(()),
        }
    }

    pub(crate) fn head_mut(&mut self) -> &mut HostHead {
        &mut self.head
    }

    pub(crate) fn head(&self) -> &HostHead {
        &self.head
    }

    /// Tap the rows entering `layers`, each a host layer.
    pub(crate) fn set_taps(&mut self, layers: &[usize]) {
        self.head.taps = layers.iter().map(|&l| (l, Vec::new())).collect();
    }

    pub(crate) fn taps(&self) -> impl Iterator<Item = usize> {
        self.head.taps.iter().map(|(l, _)| *l)
    }

    /// The host taps' rows `from ..` of the last run beside `card`, the card taps' `rows` rows: a
    /// position's taps side by side, the host's layers first as they come first.
    pub(crate) fn merge(
        &mut self,
        card: &[f32],
        (from, rows): (usize, usize),
    ) -> Result<&[f32], GpuError> {
        let h = self.head.hidden;
        self.merged.clear();
        for (r, card) in card.chunks_exact(card.len() / rows).enumerate() {
            for (l, tap) in &self.head.taps {
                let row = tap
                    .get((from + r) * h..(from + r + 1) * h)
                    .ok_or_else(|| err(format!("tap {l}: row {} was not run", from + r)))?;
                self.merged.extend_from_slice(row);
            }
            self.merged.extend_from_slice(card);
        }
        Ok(&self.merged)
    }
}

/// Give the body of `m`, a trunk's tail, the layers before it: `head` runs them, and every walk
/// from here on reads its entering rows from the host. Before the prompt pass, the draft taps and
/// the step's capture. Refused by name: a second host part, another width.
pub fn attach(m: &mut GlimmerModel, head: HostHead) -> Result<(), GpuError> {
    let (gpu, _, body) = m.body_parts(WHAT)?;
    if body.host.is_some() || body.hidden != head.hidden {
        return Err(err(format!(
            "of width {} on a body of {} that holds {}",
            head.hidden,
            body.hidden,
            if body.host.is_some() { "some" } else { "none" }
        )));
    }
    let page = bloomery_gpu::pinned_zeroed(
        gpu.context(),
        crate::PASS_ROWS * body.hidden,
        "cuMemAllocHost (the host head's rows)",
    )?;
    body.host = Some(HostPart {
        head,
        page,
        merged: Vec::new(),
        stream: None,
        streams: false,
    });
    Ok(())
}

impl GlimmerBody {
    /// The layers the host runs before the card's first; 0 on a whole-card load.
    #[must_use]
    pub fn host_layers(&self) -> usize {
        self.host.as_ref().map_or(0, |h| h.head.layers())
    }

    /// Run `ids` at positions `pos ..` through the host layers and leave their rows in the page
    /// the next walk reads, or for a prompt's unit the card side takes ([`Stream::takes`]) the
    /// rows entering layer 0; nothing on a whole-card load. The stream is synchronized before the
    /// page is written: an earlier unit's copy from it may still be waiting.
    pub(crate) fn run_host(
        &mut self,
        stream: &CudaStream,
        ids: &[u32],
        pos: u32,
        rows: HostRows,
    ) -> Result<(), GpuError> {
        let Some(host) = self.host.as_mut() else {
            return Ok(());
        };
        let on_card = |s: &Stream| s.takes(ids.len(), pos);
        host.streams = rows == HostRows::Unit && host.stream.as_ref().is_some_and(on_card);
        let rows = if host.streams {
            host.head.stand_at(pos as usize)?;
            host.head.enter(ids)?.into_data()
        } else {
            host.head.run(ids, pos as usize)?
        };
        stream.synchronize()?;
        host.page
            .as_mut_slice()
            .get_mut(..rows.len())
            .ok_or_else(|| err(format!("{} rows past the page", ids.len())))?
            .copy_from_slice(&rows);
        Ok(())
    }

    /// Take the `m` positions the card side ran in the last unit into the host's sequence, once the
    /// stream has written them; nothing where the host ran them.
    pub(crate) fn land_host(&mut self, stream: &CudaStream, m: usize) -> Result<(), GpuError> {
        let Some(host) = self.host.as_mut().filter(|h| h.streams) else {
            return Ok(());
        };
        host.streams = false;
        stream.synchronize()?;
        if let Some(s) = &host.stream {
            host.head.land(m, s.back(m));
        }
        Ok(())
    }

    /// The draft taps' rows `from .. from + rows` of the last walk, one row a position.
    pub(crate) fn read_taps(
        &mut self,
        gpu: &Gpu,
        from: usize,
        rows: usize,
    ) -> Result<&[f32], GpuError> {
        let card = self
            .draft
            .as_mut()
            .ok_or(GpuError::State {
                what: WHAT,
                missing: "the draft taps (rows::set_draft_taps)",
            })?
            .read_into(gpu.stream(), from, rows)?;
        match self.host.as_mut() {
            Some(host) => host.merge(card, (from, rows)),
            None => Ok(card),
        }
    }
}

/// The live sequence's host layers, for a saved state; `None` on a whole-card load.
pub fn save(m: &GlimmerModel) -> Result<Option<HostSeq>, GpuError> {
    Ok(m.body(WHAT)?.host.as_ref().map(|h| h.head.seq.clone()))
}

/// `seq`'s first positions, as many as `m` stands at, as the live sequence's host layers. Refused
/// by name: a state of another split of the trunk.
pub fn restore(m: &mut GlimmerModel, seq: &HostSeq) -> Result<(), GpuError> {
    let pos = m.pos() as usize;
    let (_, _, body) = m.body_parts(WHAT)?;
    match body.host.as_mut() {
        Some(host) if host.head.layers() == seq.layers.len() => {
            host.head.seq = seq.clone();
            host.head.truncate(pos)
        }
        _ => Err(err("a saved state of another split of the trunk")),
    }
}

/// A buffer the pool's threads write disjoint parts of.
#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: every use writes parts no two threads share, of a buffer that outlives the dispatch.
unsafe impl Send for SendPtr {}
// SAFETY: as above.
unsafe impl Sync for SendPtr {}

impl SendPtr {
    /// # Safety
    /// `i` is inside the buffer.
    unsafe fn at(self, i: usize) -> *mut f32 {
        // SAFETY: the caller's contract.
        unsafe { self.0.add(i) }
    }
}

/// `f(at, part)` over `x` cut among the pool's threads, `at` the part's first index.
fn each_mut(x: &mut [f32], f: impl Fn(usize, &mut [f32]) + Sync) {
    let dst = SendPtr(x.as_mut_ptr());
    threads::pool().for_each_chunk(x.len(), |r| {
        // SAFETY: the pool's chunks are disjoint parts of `0..x.len()`.
        f(r.start, unsafe {
            std::slice::from_raw_parts_mut(dst.at(r.start), r.len())
        });
    });
}

fn add(x: &mut Tensor2, y: &Tensor2) {
    for (a, b) in x.data.iter_mut().zip(&y.data) {
        *a += b;
    }
}

fn softmax(s: &mut [f32]) {
    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f32;
    for v in s.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in s.iter_mut() {
        *v *= inv;
    }
}
