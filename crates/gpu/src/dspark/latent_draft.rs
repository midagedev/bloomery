//! A block draft that keeps no context of its own: each of its layers reads one target layer's
//! latent cache rows at the positions the target's own selector listed ([`LatentDraft`],
//! Hy4.1-flash's DFly2.1). [`super::DsparkBody`] owns drafts that append tapped rows to a K/V of
//! their own; here the target's store is the context, and the head ([`super::head`]) is the common
//! one.
//!
//! # A block
//!
//! `m` rows at the store's places `pos .. pos + m` after `last`, the token at the target's position:
//! row 0 is `last`'s embedding, the rest the mask id's. The target's last hidden row, normed as the target's
//! head norms it, and row 0's embedding make one fused row, which enters rows `0 .. fuse_rows` under
//! a gate each ([`LatentFuse`]). A layer is, over the rows `x`:
//!
//! 1. `n = norm(x)`; the query `q_b · norm(q_a · n)`, each head's last [`ROPE`] values turned at the
//!    row's position, the rest through the head's `k_b` onto the latent;
//! 2. the block's own cache rows `[k_rope | norm(latent)]` of `kv_a · n`, written into the target
//!    layer's store at `pos ..`: rows no position holds, which the target's next pass writes again;
//! 3. the latent flash with a sink a head ([`crate::flash`]) over row `j`'s list: the target's list
//!    at its last kept row, then `pos ..= pos + j` (the block is causal);
//! 4. `v_b` a head, the output gate `sigmoid(gate · n)`, the output projection, its norm; added to
//!    `x`;
//! 5. the SiLU-gated block over `norm(x)`, added to `x`.
//!
//! Its matrices are NVFP4 rows ([`W4a16`]), the per-head ones (`k_b`, `v_b`) and the fusion's Q8_0,
//! and every product takes the block's `m` columns in one launch, each weight read once.
//!
//! # The graph
//!
//! Every position-dependent value is a staged word, so one capture replays at any position. It bakes
//! in the target's buffers, so it is kept by their addresses: a target that holds several sequences'
//! stores has a capture a store set, at most [`GRAPHS`] of them, the oldest dropped first.

use cuda_core::DeviceBuffer;
use model::arch::models::OutGate;

use super::Q8Rows;
use super::correction::{CorrectionKernels, ListArgs};
use super::head::{Head, HeadWeights};
use super::stage::Inbox;
use super::w4a16::{self, Cols, Nv4Rows, Out, W4a16};
use crate::flash::{FlashGeom, FlashKernels, FlashSelArgs, partials_ms_len, partials_v_len};
use crate::fused::FusedKernels;
use crate::linear::out_gate::{OutGateArgs, OutGateKernels};
use crate::model::StepKernels;
use crate::q8f32::{GemvOut, Q8_0GemvHeadsMcolArgs, Q8_0GemvMcolArgs};
use crate::rope_table::{Direction, RopeSpec, RopeTable};
use crate::{DeviceTensor, Gpu, GpuError, Graph, copy_row};

use super::Submit;

const WHAT: &str = "dspark::LatentDraft";

/// Rotated values of a head and of a cache row.
pub const ROPE: usize = 64;
/// A cache row's latent.
pub const LATENT: usize = 512;
/// A cache row: the rotated part, then the latent.
pub const ROW: usize = ROPE + LATENT;
/// Captures kept, one a store set.
pub const GRAPHS: usize = 8;
/// The most rows a block holds: the row kernels' columns.
pub const MAX_ROWS: usize = 8;

/// What a block reads of its target and where it lays its own cache rows, by draft layer.
pub trait BlockTarget {
    /// Draft layer `i`'s target layer's lists of its last pass, rows of [`LatentDims::top_k`] cache
    /// rows, and each row's live length.
    fn selected(&self, i: usize) -> Result<(&DeviceBuffer<u32>, &DeviceBuffer<u32>), GpuError>;
    /// Draft layer `i`'s target layer's cache, f16 rows of [`ROW`] values by position.
    fn cache(&self, i: usize) -> Result<&DeviceTensor<u16>, GpuError>;
    /// The same rows for writing at positions the target does not hold.
    fn cache_mut(&mut self, i: usize) -> Result<&mut DeviceTensor<u16>, GpuError>;
    /// The last pass's hidden rows before the target's output norm.
    fn hidden(&self) -> Result<&DeviceBuffer<f32>, GpuError>;
    /// Where the next row goes, and the last pass's row of the position before it.
    fn seat(&self) -> Result<Seat, GpuError>;
    /// Back the store's rows `pos .. pos + rows` and make their pages the sequence's own, as every
    /// writer of a room does ([`crate::room`]).
    fn fit(&mut self, rows: usize) -> Result<(), GpuError>;
    /// Token `id`'s embedding row.
    fn embed(&self, id: u32, out: &mut [f32]) -> Result<(), GpuError>;
}

/// Where a target stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Seat {
    /// The next row's place in the store.
    pub pos: u32,
    /// Its rotary position: `pos` for text, less what an image before it folded.
    pub turn: u32,
    /// The last pass's row of position `pos − 1`.
    pub row: usize,
}

/// A draft's widths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatentDims {
    pub layers: usize,
    pub hidden: usize,
    pub eps: f32,
    pub q_lora: usize,
    pub heads: usize,
    /// A query head's values that are not rotated.
    pub nope: usize,
    pub head_v: usize,
    pub ff: usize,
    /// The block's rows, each of which drafts an id.
    pub rows: usize,
    /// The first rows the fused row enters.
    pub fuse_rows: usize,
    /// The target's list width.
    pub top_k: usize,
    pub rope_base: f32,
    pub mask_id: u32,
}

impl LatentDims {
    fn check(&self) -> Result<(), GpuError> {
        let blocks = |n: usize| n > 0 && n.is_multiple_of(32);
        let ok = self.layers > 0
            && self.top_k > 0
            && (1..=MAX_ROWS).contains(&self.rows)
            && (1..=self.rows).contains(&self.fuse_rows)
            && [self.hidden, self.q_lora, self.nope, self.ff].map(blocks) == [true; 4]
            && blocks(self.heads * self.head_v)
            && self.heads.is_multiple_of(16);
        if ok {
            Ok(())
        } else {
            Err(GpuError::shape(WHAT, format!("no launch takes {self:?}")))
        }
    }

    /// Words of a block row's list: the target's list and the block, on a 32-word step.
    fn stride(&self) -> usize {
        (self.top_k + self.rows).next_multiple_of(32)
    }

    /// A query head's values.
    fn head_k(&self) -> usize {
        self.nope + ROPE
    }

    /// The layers' and the fusion's weight bytes on the card [derived]: NVFP4 is 9 bytes a block of 16
    /// values, Q8_0 34 a block of 32, a gain or sink 4 a value.
    #[must_use]
    pub fn weight_bytes(&self) -> u64 {
        let (h, n) = (self.hidden, self.heads);
        let heads = n * (self.nope + self.head_v) * LATENT;
        let layer = h * self.q_lora
            + self.q_lora * n * self.head_k()
            + h * ROW
            + 2 * h * n * self.head_v
            + 3 * h * self.ff;
        let gains = self.layers * (4 * h + self.q_lora + LATENT + n) + (3 + self.fuse_rows) * h;
        ((self.layers * layer) / 16 * 9 + (self.layers * heads + 2 * h * h) / 32 * 34 + 4 * gains)
            as u64
    }
}

/// One layer's weights: NVFP4 matrices, Q8_0 rows a head and f32 gains.
pub struct LatentLayer {
    pub attn_norm: DeviceBuffer<f32>,
    /// `q_a` over `kv_a` (`[latent | k_rope]` rows), one walk.
    pub qkv_a: Nv4Rows,
    pub q_a_norm: DeviceBuffer<f32>,
    pub q_b: Nv4Rows,
    pub kv_a_norm: DeviceBuffer<f32>,
    /// The key's up projection turned for the query: `LATENT` rows of `nope` values a head.
    pub k_b: Q8Rows,
    /// The value's: `head_v` rows of `LATENT` values a head.
    pub v_b: Q8Rows,
    pub sinks: DeviceBuffer<f32>,
    pub gate: Nv4Rows,
    pub out: Nv4Rows,
    pub out_norm: DeviceBuffer<f32>,
    pub ff_norm: DeviceBuffer<f32>,
    /// The gate and up rows, a pair.
    pub ff_gu: Nv4Rows,
    pub ff_down: Nv4Rows,
}

/// The fused row's weights: `P_e · norm(E(last)) + P_h · norm(target_norm(hidden))`.
pub struct LatentFuse {
    /// The target's output norm: its gain and epsilon.
    pub target_norm: DeviceBuffer<f32>,
    pub target_eps: f32,
    pub embed_norm: DeviceBuffer<f32>,
    pub hidden_norm: DeviceBuffer<f32>,
    pub proj_e: Q8Rows,
    pub proj_h: Q8Rows,
    /// A gate a row it enters, `fuse_rows · hidden`.
    pub gates: DeviceBuffer<f32>,
}

/// The block's stages of the last eager pass, for a gate.
pub struct LatentTaps {
    /// The rows after the fusion.
    pub fused: DeviceBuffer<f32>,
    /// Each layer's attention output after its norm.
    pub attn: Vec<DeviceBuffer<f32>>,
    /// Each layer's output rows.
    pub out: Vec<DeviceBuffer<f32>>,
}

struct Kernels {
    step: StepKernels,
    fused: FusedKernels,
    flash: FlashKernels,
    out_gate: OutGateKernels,
    cor: CorrectionKernels,
    nv: W4a16,
}

/// The block's buffers. Rows are token-major.
struct Scratch {
    x: DeviceBuffer<f32>,
    /// `x` plus a sub-layer's output, and the next one's input.
    y: DeviceBuffer<f32>,
    n: DeviceBuffer<f32>,
    qa: DeviceBuffer<f32>,
    qr: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    q_rope: DeviceBuffer<f32>,
    q_cur: DeviceBuffer<f32>,
    kv_a: DeviceBuffer<f32>,
    kv_s: DeviceBuffer<f32>,
    kvr: DeviceBuffer<f32>,
    list: DeviceBuffer<u32>,
    list_n: DeviceBuffer<u32>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
    av: DeviceBuffer<f32>,
    g: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    o: DeviceBuffer<f32>,
    /// The products' columns: a normed row, the query's, the gated values and the gated units.
    xh: Cols,
    xq: Cols,
    xv: Cols,
    xf: Cols,
    /// The fusion's: the hidden row, its norms, the products.
    hid: DeviceBuffer<f32>,
    hn: DeviceBuffer<f32>,
    pe: DeviceBuffer<f32>,
    ph: DeviceBuffer<f32>,
    f: DeviceBuffer<f32>,
}

/// The staged inputs of a block.
struct Inputs {
    /// `[pos, the target's row]`.
    words: Inbox<u32>,
    /// Each block row's cache row.
    at: Inbox<u32>,
    first: Inbox<u32>,
    cs: Inbox<f32>,
    /// `last`'s embedding.
    e0: Inbox<f32>,
}

/// The draft on the card (module doc).
pub struct LatentDraft {
    /// Declared first: dropped before the buffers they name.
    graphs: Vec<(Vec<u64>, Graph)>,
    d: LatentDims,
    layers: Vec<LatentLayer>,
    fuse: LatentFuse,
    head: Head,
    k: Kernels,
    s: Scratch,
    inp: Inputs,
    rope: RopeTable,
    /// The mask id's embedding in every block row.
    masks: DeviceBuffer<f32>,
    rope_src: DeviceBuffer<u32>,
    rope_dst: DeviceBuffer<u32>,
    taps: Option<LatentTaps>,
}

impl LatentDraft {
    /// The draft over `layers`, `fuse` and `head`, `mask` the mask id's embedding row. A width no
    /// launch takes and a weight of another shape are refused by name. Load-time only.
    pub fn new(
        gpu: &Gpu,
        d: LatentDims,
        layers: Vec<LatentLayer>,
        fuse: LatentFuse,
        head: HeadWeights,
        mask: &[f32],
    ) -> Result<LatentDraft, GpuError> {
        d.check()?;
        check_weights(&d, &layers, &fuse, mask)?;
        let (s, ctx) = (gpu.stream(), gpu.context());
        let z = |n: usize| DeviceBuffer::<f32>::zeroed(s, n);
        let (m, h, heads) = (d.rows, d.hidden, d.heads);
        let (head_k, vals) = (d.head_k(), heads * d.head_v);
        let q_rows = m * heads;
        let mut rope_src = Vec::with_capacity(q_rows * ROPE);
        let mut rope_dst = Vec::with_capacity(q_rows * ROPE);
        for r in 0..q_rows {
            for i in 0..ROPE {
                rope_src.push(u32_of(r * head_k + d.nope + i)?);
                rope_dst.push(u32_of(r * ROW + i)?);
            }
        }
        let scratch = Scratch {
            x: z(m * h)?,
            y: z(m * h)?,
            n: z(m * h)?,
            qa: z(m * d.q_lora)?,
            qr: z(m * d.q_lora)?,
            q: z(q_rows * head_k)?,
            q_rope: z(q_rows * head_k)?,
            q_cur: z(q_rows * ROW)?,
            kv_a: z(m * ROW)?,
            kv_s: z(m * ROW)?,
            kvr: z(m * ROW)?,
            list: DeviceBuffer::zeroed(s, m * d.stride())?,
            list_n: DeviceBuffer::zeroed(s, m)?,
            part_v: z(partials_v_len(q_rows, d.stride()))?,
            part_ms: z(partials_ms_len(q_rows, d.stride()))?,
            att: z(q_rows * LATENT)?,
            av: z(m * vals)?,
            g: z(m * vals)?,
            gated: z(m * vals)?,
            o: z(m * h)?,
            xh: Cols::new(s, h)?,
            xq: Cols::new(s, d.q_lora)?,
            xv: Cols::new(s, vals)?,
            xf: Cols::new(s, d.ff)?,
            hid: z(h)?,
            hn: z(h)?,
            pe: z(h)?,
            ph: z(h)?,
            f: z(h)?,
        };
        Ok(LatentDraft {
            graphs: Vec::new(),
            head: Head::new(gpu, head, h, m)?,
            k: Kernels {
                step: StepKernels::load(ctx)?,
                fused: FusedKernels::load(ctx)?,
                flash: FlashKernels::load(ctx)?,
                out_gate: OutGateKernels::load(ctx)?,
                cor: CorrectionKernels::load(ctx)?,
                nv: W4a16::load(
                    ctx,
                    s,
                    [
                        (d.q_lora + ROW, h),
                        (heads * head_k, d.q_lora),
                        (vals, h),
                        (h, vals),
                        (h, d.ff),
                    ]
                    .into_iter()
                    .map(|(rows, k)| w4a16::part_len(rows, k, m))
                    .max()
                    .unwrap_or(0),
                )?,
            },
            s: scratch,
            inp: Inputs {
                words: Inbox::new(gpu, 2)?,
                at: Inbox::new(gpu, m)?,
                first: Inbox::new(gpu, 1)?,
                cs: Inbox::new(gpu, m * ROPE)?,
                e0: Inbox::new(gpu, h)?,
            },
            rope: RopeTable::new(&RopeSpec::window(d.rope_base, ROPE))?,
            masks: DeviceBuffer::from_host(s, &mask.repeat(m))?,
            rope_src: DeviceBuffer::from_host(s, &rope_src)?,
            rope_dst: DeviceBuffer::from_host(s, &rope_dst)?,
            taps: None,
            d,
            layers,
            fuse,
        })
    }

    /// The device bytes of the working buffers, a stage's rows each, the head's with them: beside
    /// them stand the kernel modules and the captured graphs.
    #[must_use]
    pub fn scratch_bytes(&self) -> u64 {
        let Scratch {
            x,
            y,
            n,
            qa,
            qr,
            q,
            q_rope,
            q_cur,
            kv_a,
            kv_s,
            kvr,
            list,
            list_n,
            part_v,
            part_ms,
            att,
            av,
            g,
            gated,
            o,
            xh,
            xq,
            xv,
            xf,
            hid,
            hn,
            pe,
            ph,
            f,
        } = &self.s;
        let floats = [
            x, y, n, qa, qr, q, q_rope, q_cur, kv_a, kv_s, kvr, part_v, part_ms, att, av, g, gated,
            o, hid, hn, pe, ph, f,
        ];
        let words = [list, list_n];
        let cols = [xh, xq, xv, xf];
        let of = |lens: usize| (lens * size_of::<f32>()) as u64;
        of(floats.iter().map(|b| b.len()).sum::<usize>())
            + of(words.iter().map(|b| b.len()).sum())
            + cols.iter().map(|c| Cols::bytes_at(c.k)).sum::<u64>()
            + self.k.nv.bytes()
            + self.head.scratch_bytes()
    }

    /// The draft's widths.
    #[must_use]
    pub fn dims(&self) -> &LatentDims {
        &self.d
    }

    /// The head, for a gate's readbacks.
    #[must_use]
    pub fn head(&self) -> &Head {
        &self.head
    }

    /// The stages of the last eager block, once [`LatentDraft::arm_taps`] ran.
    #[must_use]
    pub fn taps(&self) -> Option<&LatentTaps> {
        self.taps.as_ref()
    }

    /// Make the tap buffers. The eager blocks after it copy their stages; a replay does not.
    pub fn arm_taps(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let n = self.d.rows * self.d.hidden;
        let z = || DeviceBuffer::zeroed(gpu.stream(), n);
        let per = |_| z();
        self.taps = Some(LatentTaps {
            fused: z()?,
            attn: (0..self.d.layers).map(per).collect::<Result<_, _>>()?,
            out: (0..self.d.layers).map(per).collect::<Result<_, _>>()?,
        });
        Ok(())
    }

    /// Propose `out.len()` ids (1 ..= the block's rows) after `last`, the token at `t`'s position,
    /// and each id's confidence into `p` (as many, or none). The whole block runs whatever the
    /// width. Leaves the target where it stands; its rows past the position hold the block's own.
    /// Blocking. A fault a launch raised is [`GpuError::Fault`].
    pub fn propose<T: BlockTarget + ?Sized>(
        &mut self,
        gpu: &Gpu,
        t: &mut T,
        last: u32,
        (out, p): (&mut [u32], &mut [f32]),
        submit: Submit,
    ) -> Result<(), GpuError> {
        let m = self.d.rows;
        if out.is_empty() || out.len() > m || !(p.is_empty() || p.len() == out.len()) {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a proposal of {} ids and {} confidences; 1..={m} ids",
                    out.len(),
                    p.len()
                ),
            ));
        }
        self.stage(gpu, t, last)?;
        match submit {
            Submit::Eager => self.enqueue(gpu, t, true)?,
            Submit::Graph => {
                let at = self.captured(gpu, t)?;
                self.graphs[at].1.launch(gpu.stream())?;
            }
        }
        let (ids, conf) = self.head.tokens_p(gpu.stream(), m)?;
        out.copy_from_slice(&ids[..out.len()]);
        let n = p.len();
        p.copy_from_slice(&conf[..n]);
        Ok(())
    }

    /// The capture over `t`'s buffers: its index, made on the first block over them. A store's row
    /// count is in the key beside its address: the launches hold it as their bound.
    fn captured<T: BlockTarget + ?Sized>(
        &mut self,
        gpu: &Gpu,
        t: &mut T,
    ) -> Result<usize, GpuError> {
        let mut key = Vec::with_capacity(4 * self.d.layers);
        for i in 0..self.d.layers {
            let (list, counts) = t.selected(i)?;
            let cache = t.cache(i)?;
            key.extend([
                cache.buf().cu_deviceptr(),
                cache.rows() as u64,
                list.cu_deviceptr(),
                counts.cu_deviceptr(),
            ]);
        }
        if let Some(i) = self.graphs.iter().position(|(k, _)| *k == key) {
            return Ok(i);
        }
        if self.graphs.len() == GRAPHS {
            // A replay of it may still run.
            gpu.stream().synchronize()?;
            self.graphs.remove(0);
        }
        let g = Graph::capture(gpu.stream(), |_| self.enqueue(gpu, t, false))?;
        self.graphs.push((key, g));
        Ok(self.graphs.len() - 1)
    }

    /// Stage a block after `last` at the target's seat: its words, its positions' turns, the
    /// embedding row and the target's hidden row. Never inside a capture.
    fn stage<T: BlockTarget + ?Sized>(
        &mut self,
        gpu: &Gpu,
        t: &mut T,
        last: u32,
    ) -> Result<(), GpuError> {
        let (s, m, h) = (gpu.stream(), self.d.rows, self.d.hidden);
        let Seat { pos, turn, row } = t.seat()?;
        let rows = t.cache(0)?.rows();
        if pos == 0 || pos as usize + m > rows {
            return Err(GpuError::shape(
                WHAT,
                format!("a block of {m} rows at position {pos} of a store of {rows}"),
            ));
        }
        t.fit(m)?;
        self.inp
            .words
            .host_mut()?
            .copy_from_slice(&[pos, u32_of(row)?]);
        self.inp.words.upload(s, 2)?;
        for (a, at) in self.inp.at.host_mut()?.iter_mut().zip(pos..) {
            *a = at;
        }
        self.inp.at.upload(s, m)?;
        self.inp.first.host_mut()?[0] = last;
        self.inp.first.upload(s, 1)?;
        let turns = self.inp.cs.host_mut()?.as_chunks_mut::<ROPE>().0;
        for (cs, at) in turns.iter_mut().zip(turn..) {
            self.rope.write_into(at, Direction::Forward, cs);
        }
        self.inp.cs.upload(s, m * ROPE)?;
        t.embed(last, self.inp.e0.host_mut()?)?;
        self.inp.e0.upload(s, h)?;
        crate::draft::retain_hidden_row(s, t.hidden()?, row, h, &mut self.s.hid)
    }

    /// The staged block's launches: the fusion, the layers, the head and its loop.
    fn enqueue<T: BlockTarget + ?Sized>(
        &mut self,
        gpu: &Gpu,
        t: &mut T,
        tapped: bool,
    ) -> Result<(), GpuError> {
        let (s, n) = (gpu.stream(), self.d.rows * self.d.hidden);
        self.fusion(gpu)?;
        if let Some(taps) = self.taps.as_mut().filter(|_| tapped) {
            copy_row(s, &self.s.x, &mut taps.fused, n)?;
        }
        for i in 0..self.d.layers {
            self.attention(gpu, t, i)?;
            if let Some(taps) = self.taps.as_mut().filter(|_| tapped) {
                copy_row(s, &self.s.n, &mut taps.attn[i], n)?;
            }
            self.feed_forward(gpu, i)?;
            if let Some(taps) = self.taps.as_mut().filter(|_| tapped) {
                copy_row(s, &self.s.x, &mut taps.out[i], n)?;
            }
        }
        self.head.enqueue_logits(gpu, &self.s.x, self.d.rows)?;
        self.head
            .enqueue_tail(gpu, self.d.rows, self.inp.first.dev())
    }

    /// The block's rows into `s.x`: the masks, `last`'s embedding over row 0, the fused row.
    fn fusion(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let (s, e) = (gpu.stream(), gpu.elem());
        let (d, w, b) = (&self.d, &self.fuse, &mut self.s);
        let (h, e0) = (d.hidden, self.inp.e0.dev());
        copy_row(s, &self.masks, &mut b.x, d.rows * h)?;
        copy_row(s, e0, &mut b.x, h)?;
        e.enqueue_rms_norm(s, &b.hid, &w.target_norm, w.target_eps, h, 1, &mut b.hn)?;
        e.enqueue_rms_norm(s, &b.hn, &w.hidden_norm, d.eps, h, 1, &mut b.f)?;
        product(gpu, &w.proj_h, &b.f, 1, &mut b.ph)?;
        e.enqueue_rms_norm(s, e0, &w.embed_norm, d.eps, h, 1, &mut b.hn)?;
        product(gpu, &w.proj_e, &b.hn, 1, &mut b.pe)?;
        e.enqueue_add(s, &b.pe, &b.ph, h, &mut b.f)?;
        self.k
            .cor
            .enqueue_fuse(s, (&w.gates, &b.f), (d.fuse_rows, h), &mut b.x)
    }

    /// Layer `i`'s attention over `s.x` (module doc 1 to 4), its normed output in `s.n` and the sum
    /// in `s.y`.
    fn attention<T: BlockTarget + ?Sized>(
        &mut self,
        gpu: &Gpu,
        t: &mut T,
        i: usize,
    ) -> Result<(), GpuError> {
        let (s, e) = (gpu.stream(), gpu.elem());
        let fault = gpu.layer_sink(i)?;
        let (d, w, b, k) = (&self.d, &self.layers[i], &mut self.s, &mut self.k);
        let (m, h, heads, head_k) = (d.rows, d.hidden, d.heads, d.head_k());
        let cs = self.inp.cs.dev();
        e.enqueue_rms_norm(s, &b.x, &w.attn_norm, d.eps, h, m, &mut b.n)?;
        k.nv.enqueue_cols(s, &b.n, m, &mut b.xh)?;
        let both = Out::Two {
            y0: &mut b.qa,
            y1: &mut b.kv_a,
        };
        k.nv.enqueue_product(s, &w.qkv_a, &b.xh, m, both)?;
        k.nv.enqueue_product(s, &w.gate, &b.xh, m, Out::One(&mut b.g))?;
        e.enqueue_rms_norm(s, &b.qa, &w.q_a_norm, d.eps, d.q_lora, m, &mut b.qr)?;
        k.nv.enqueue_cols(s, &b.qr, m, &mut b.xq)?;
        k.nv.enqueue_product(s, &w.q_b, &b.xq, m, Out::One(&mut b.q))?;
        // The turn runs over every 64-value run of a head; the gather keeps the tail's.
        let runs = u32_of(heads * head_k / ROPE)?;
        e.enqueue_rope(s, &b.q, cs, ROPE, runs, m, &mut b.q_rope)?;
        heads_product(
            gpu,
            &w.k_b,
            &b.q,
            (LATENT, head_k, ROW, ROPE),
            m,
            heads,
            &mut b.q_cur,
        )?;
        k.step.enqueue_gather(
            s,
            &b.q_rope,
            &self.rope_src,
            &self.rope_dst,
            m * heads * ROPE,
            &mut b.q_cur,
        )?;
        k.fused.enqueue_kv_norm_rope_append_rows(
            s,
            &b.kv_a,
            &w.kv_a_norm,
            cs,
            self.inp.at.dev(),
            d.eps,
            LATENT,
            ROPE,
            m,
            &mut b.kv_s,
            &mut b.kvr,
            t.cache_mut(i)?,
            fault,
        )?;
        let (list, counts) = t.selected(i)?;
        let cache = t.cache(i)?;
        k.cor.enqueue_lists(
            s,
            ListArgs {
                words: self.inp.words.dev(),
                list,
                counts,
                top_k: d.top_k,
                cache_rows: cache.rows(),
                stride: d.stride(),
                m,
                fault,
                out: &mut b.list,
                out_n: &mut b.list_n,
            },
        )?;
        k.flash.enqueue_flash_latent_sel_sink(
            s,
            FlashSelArgs {
                q: &b.q_cur,
                kv: cache,
                list: &b.list,
                counts: &b.list_n,
                stride: d.stride(),
                kq_scale: 1.0 / (head_k as f32).sqrt(),
                geom: FlashGeom {
                    tokens: m,
                    heads,
                    rope_dims: ROPE,
                    latent_dims: LATENT,
                },
                part_v: &mut b.part_v,
                part_ms: &mut b.part_ms,
                fault,
            },
            &w.sinks,
            &mut b.att,
        )?;
        heads_product(
            gpu,
            &w.v_b,
            &b.att,
            (d.head_v, LATENT, d.head_v, 0),
            m,
            heads,
            &mut b.av,
        )?;
        k.out_gate.enqueue_out_gate_head(
            s,
            OutGateArgs {
                kind: OutGate::Proj,
                attn: &b.av,
                gate: &b.g,
                n_head: heads,
                m,
                fault,
                y: &mut b.gated,
            },
            d.head_v,
        )?;
        k.nv.enqueue_cols(s, &b.gated, m, &mut b.xv)?;
        k.nv.enqueue_product(s, &w.out, &b.xv, m, Out::One(&mut b.o))?;
        e.enqueue_rms_norm(s, &b.o, &w.out_norm, d.eps, h, m, &mut b.n)?;
        e.enqueue_add(s, &b.x, &b.n, m * h, &mut b.y)
    }

    /// Layer `i`'s SiLU-gated block over `s.y` (module doc 5), the sum in `s.x`.
    fn feed_forward(&mut self, gpu: &Gpu, i: usize) -> Result<(), GpuError> {
        let (s, e) = (gpu.stream(), gpu.elem());
        let (d, w, b, nv) = (&self.d, &self.layers[i], &mut self.s, &mut self.k.nv);
        let (m, h) = (d.rows, d.hidden);
        e.enqueue_rms_norm(s, &b.y, &w.ff_norm, d.eps, h, m, &mut b.n)?;
        nv.enqueue_cols(s, &b.n, m, &mut b.xh)?;
        nv.enqueue_gate_up(s, &w.ff_gu, &b.xh, m, &mut b.xf)?;
        nv.enqueue_product(s, &w.ff_down, &b.xf, m, Out::One(&mut b.o))?;
        e.enqueue_add(s, &b.y, &b.o, m * h, &mut b.x)
    }

    /// The head's projection of the last tapped block's rows before the correction, `[id][row]`, for a
    /// gate: it runs the projection again, so the head's logits are no longer the block's. Blocking.
    pub fn base_logits(&mut self, gpu: &Gpu) -> Result<Vec<f32>, GpuError> {
        let x = self
            .taps
            .as_ref()
            .and_then(|t| t.out.last())
            .ok_or(GpuError::State {
                what: WHAT,
                missing: "armed taps",
            })?;
        self.head.enqueue_logits(gpu, x, self.d.rows)?;
        self.head.logits(gpu.stream(), self.d.rows)
    }

    /// Launches and copies each capture holds, the oldest first.
    #[must_use]
    pub fn graph_nodes(&self) -> Vec<usize> {
        self.graphs.iter().map(|(_, g)| g.node_count()).collect()
    }
}

/// `y[c] = w · x[c]` over `m` token-major rows.
fn product(
    gpu: &Gpu,
    w: &Q8Rows,
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    gpu.q8f32().enqueue_q8_0_gemv_mcol(
        gpu.stream(),
        Q8_0GemvMcolArgs {
            qs: &w.qs,
            d: &w.d,
            x,
            m,
            out: GemvOut::TokenMajor,
            y,
        },
    )
}

/// Each head's own product over `m` rows of `heads` heads: `rows` weight rows a head, a head's input
/// and output strides, and where in the output head its rows start.
fn heads_product(
    gpu: &Gpu,
    w: &Q8Rows,
    x: &DeviceBuffer<f32>,
    (rows, x_head, y_head, y_off): (usize, usize, usize, usize),
    m: usize,
    heads: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
        gpu.stream(),
        Q8_0GemvHeadsMcolArgs {
            qs: &w.qs,
            d: &w.d,
            x,
            rows_per_head: rows,
            x_head_stride: x_head,
            y_head_stride: y_head,
            y_off,
            m,
            x_col_stride: heads * x_head,
            y_col_stride: heads * y_head,
            y,
        },
    )
}

/// A Q8_0 matrix's rows and values a row.
fn q8(w: &Q8Rows) -> (usize, usize) {
    (w.d.rows(), w.d.cols() * 32)
}

fn u32_of(n: usize) -> Result<u32, GpuError> {
    u32::try_from(n).map_err(|_| GpuError::shape(WHAT, format!("{n} is past u32")))
}

/// Every weight's shape against the widths, refused by name.
fn check_weights(
    d: &LatentDims,
    layers: &[LatentLayer],
    fuse: &LatentFuse,
    mask: &[f32],
) -> Result<(), GpuError> {
    let refuse = |name: String, have: (usize, usize), need: (usize, usize)| {
        GpuError::shape(
            WHAT,
            format!("{name} is {have:?}; the widths need {need:?}"),
        )
    };
    let mat = |name: String, have: (usize, usize), need: (usize, usize)| {
        if have == need {
            Ok(())
        } else {
            Err(refuse(name, have, need))
        }
    };
    let vec = |name: String, have: usize, need: usize| {
        if have == need {
            Ok(())
        } else {
            Err(refuse(name, (1, have), (1, need)))
        }
    };
    if layers.len() != d.layers {
        return Err(refuse(
            "the layer list".into(),
            (1, layers.len()),
            (1, d.layers),
        ));
    }
    let (h, n) = (d.hidden, d.heads);
    let vals = n * d.head_v;
    for (i, w) in layers.iter().enumerate() {
        for (name, have, need) in [
            ("q_a over kv_a", w.qkv_a.shape(), (d.q_lora + ROW, h)),
            ("q_b", w.q_b.shape(), (n * d.head_k(), d.q_lora)),
            ("k_b", q8(&w.k_b), (n * LATENT, d.nope)),
            ("v_b", q8(&w.v_b), (vals, LATENT)),
            ("gate", w.gate.shape(), (vals, h)),
            ("out", w.out.shape(), (h, vals)),
            ("ff_gate and ff_up", w.ff_gu.shape(), (2 * d.ff, h)),
            ("ff_down", w.ff_down.shape(), (h, d.ff)),
        ] {
            mat(format!("layer {i}'s {name}"), have, need)?;
        }
        for (name, v, need) in [
            ("attn_norm", &w.attn_norm, h),
            ("q_a_norm", &w.q_a_norm, d.q_lora),
            ("kv_a_norm", &w.kv_a_norm, LATENT),
            ("sinks", &w.sinks, n),
            ("out_norm", &w.out_norm, h),
            ("ff_norm", &w.ff_norm, h),
        ] {
            vec(format!("layer {i}'s {name}"), v.len(), need)?;
        }
    }
    mat(
        "the fusion's embedding half".into(),
        q8(&fuse.proj_e),
        (h, h),
    )?;
    mat("the fusion's hidden half".into(), q8(&fuse.proj_h), (h, h))?;
    vec("the target's output norm".into(), fuse.target_norm.len(), h)?;
    vec(
        "the fusion's embedding norm".into(),
        fuse.embed_norm.len(),
        h,
    )?;
    vec("the fusion's hidden norm".into(), fuse.hidden_norm.len(), h)?;
    vec(
        "the fusion's gates".into(),
        fuse.gates.len(),
        d.fuse_rows * h,
    )?;
    vec("the mask id's embedding".into(), mask.len(), h)
}
