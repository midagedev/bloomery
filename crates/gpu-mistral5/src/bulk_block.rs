//! The block program over thousands of rows at once: the sublayers of [`super::Program`] in the
//! order a layer-major prompt runs them ([`crate::body::bulk`]), over rows of the prompt call's
//! borrowed room.
//!
//! A chunk of the prompt keeps its [`Carry`] from block to block (the wide residual's streams and
//! the write the next boundary carries) and, inside a block, its [`Routed`] rows (what the router
//! sends out and what comes back); everything else ([`BulkRows`]) is scratch that every block and
//! every chunk writes anew. One block over one chunk is: the boundary with its two reads
//! ([`Program::bulk_front`], with an `E` block's router, latent projection and that projection's
//! MXFP8 form), the mixer ([`crate::mixer::bulk`]), an `E` block's experts, resident and
//! streamed, and their join ([`Program::bulk_residents`], [`Program::bulk_streamed`],
//! [`Program::bulk_join`]), then the mixer's write and the shared expert or the dense FFN
//! ([`Program::bulk_back`]). Between the parts the scratch is free: the chunks of a pass run each
//! part in turn, so a block's streamed experts meet every chunk's slots.
//!
//! **Bits against [`super::Program`]'s pass.** The boundary, the router, the BF16 projections and
//! the join are its launches at more rows. An MXFP8 or MXFP6 projection runs the bulk W8A8 tile, whose
//! cells are the small W8A8 tile's bit for bit (`gate_bulk`, `band`). The experts differ: their
//! rows and activations enter the products as MXFP8 (E4M3 codes under a power-of-two scale a 32
//! values) where the pass's route GEMM quantizes them to eight-bit integers, and a routed row's sum
//! takes its slots in slot order whatever serves them, as a load with every expert on the card
//! sums them.

use bloomery_gpu::gemm::{BulkForm, BulkKernels, BulkStack, GemmRoute, UNPACKED_ROWS};
use bloomery_gpu::host::bulk::{Rooms, StackView};
use bloomery_gpu::q8f32::E4m3Scales;
use bloomery_gpu::weights::{DevWeight, HEAD_TENSOR, Weights};
use bloomery_gpu::{FaultSink, Gpu, GpuError, Pitched, dtod_2d};
use cuda_core::DeviceBuffer;
use gguf::quant::{MXFP6_CODE_WORDS, MXFP6_WORDS};

use super::{
    FfnPlan, Join, JoinHosted, KindPlan, MoePlan, N_EXPERT, N_USED, Pending, Program, ReadPlan,
    Write, moe_plan, order,
};
use crate::lin::Lin;

const WHAT: &str = "mistral5 bulk prompt";

/// What a bulk launch reads beside its rows.
#[derive(Clone, Copy)]
pub(crate) struct BulkCx<'a> {
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub tile: &'a BulkKernels,
    /// The GEMM kernels, and the dense projections of a site no bulk form serves.
    pub lin: &'a Lin,
    pub b: usize,
    pub m: usize,
    /// Where a launch of the chunk raises: block `b`'s layer; the draft, whose own block is its 0, the
    /// layer past the trunk's. A fault below a failed copy's layer is taken for its own cause
    /// ([`bloomery_gpu::host::bulk::BulkLane::end_pass`]), so no launch raises below what fed it.
    pub fault: FaultSink,
}

impl BulkCx<'_> {
    /// `y = W · x` over the chunk's rows: an MXFP8 or MXFP6 weight's W8A8 product through `form`, which takes
    /// `x`'s planes; any other through [`Lin`]. An MXFP6 weight of [`UNPACKED_ROWS`] rows or more goes
    /// through `plane` where it has the room: the same bits, sooner.
    pub(crate) fn dense(
        &self,
        name: &str,
        x: &DeviceBuffer<f32>,
        (form, plane): (&mut BulkForm, &mut Option<DeviceBuffer<u32>>),
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (gpu, w, m) = (self.gpu, self.w, self.m);
        if let Some(DevWeight::Mxfp8 { k, .. } | DevWeight::Mxfp6 { k, .. }) = w.get(name) {
            let planes = w.e4m3(WHAT, name)?;
            if *k == form.k() {
                self.tile
                    .enqueue_form(gpu.stream(), x, m, form, self.fault)?;
                if let Some(plane) = plane.as_mut()
                    && planes.scales == E4m3Scales::Mxfp6
                    && m >= UNPACKED_ROWS
                    && plane.len() >= planes.qs.rows() * k / 4
                {
                    return self.lin.g32().enqueue_mxfp6_w8a8_unpacked(
                        (gpu.stream(), gpu.q8f32()),
                        planes,
                        plane,
                        (x, form),
                        m,
                        y,
                    );
                }
                return self.lin.g32().enqueue_mxfp8_w8a8_bulk(
                    gpu.stream(),
                    planes,
                    (x, form),
                    m,
                    y,
                );
            }
        }
        self.lin.enqueue(gpu, (w, name), self.fault, x, m, y)
    }
}

/// What a chunk keeps between blocks.
pub(crate) struct Carry {
    streams: DeviceBuffer<f32>,
    /// The output the next boundary writes, and the shared expert's beside it.
    upd: DeviceBuffer<f32>,
    extra: DeviceBuffer<f32>,
    pending: Pending,
}

impl Carry {
    /// Card bytes a row takes.
    pub(crate) fn row_bytes(dim: usize, streams: usize) -> usize {
        4 * dim * (streams + 2)
    }

    /// The carry of a chunk of up to `rows` rows, cut from `room`.
    pub(crate) fn cut(
        room: &mut Rooms,
        rows: usize,
        (dim, streams): (usize, usize),
    ) -> Result<Carry, GpuError> {
        Ok(Carry {
            streams: room.take(rows * streams * dim)?,
            upd: room.take(rows * dim)?,
            extra: room.take(rows * dim)?,
            pending: Pending::Embed,
        })
    }

    /// The chunk's rows start over: the next front writes the embedding.
    pub(crate) fn begin(&mut self) {
        self.pending = Pending::Embed;
    }

    /// Where a block with no FFN leaves its mixer's rows for the next boundary.
    pub(crate) fn mixer_out(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.upd
    }
}

/// What a chunk keeps inside a block: its mixer's rows, and on an `E` block the routed rows with
/// the slots their experts fill.
pub(crate) struct Routed {
    pub mixer_out: DeviceBuffer<f32>,
    ids: DeviceBuffer<u32>,
    weights: DeviceBuffer<f32>,
    latent: DeviceBuffer<f32>,
    latent_x: BulkForm,
    slots: DeviceBuffer<f32>,
    /// Each slot's side, the host mark where the host sums it, and the host's sums.
    sel: DeviceBuffer<u32>,
    pub hsum: DeviceBuffer<f32>,
}

impl Routed {
    /// Card bytes a row takes, beside the views' alignment.
    pub(crate) fn row_bytes(w: &BulkWidths) -> usize {
        4 * (w.dim + 3 * N_USED + (2 + N_USED) * w.latent) + form_bytes(w.latent)
    }

    /// The rows of a chunk of up to `rows`, cut from `room`.
    pub(crate) fn cut(room: &mut Rooms, rows: usize, w: &BulkWidths) -> Result<Routed, GpuError> {
        Ok(Routed {
            mixer_out: room.take(rows * w.dim)?,
            ids: room.take(rows * N_USED)?,
            weights: room.take(rows * N_USED)?,
            latent: room.take(rows * w.latent)?,
            latent_x: form(room, rows, w.latent)?,
            slots: room.take(rows * N_USED * w.latent)?,
            sel: room.take(rows * N_USED)?,
            hsum: room.take(rows * w.latent)?,
        })
    }

    /// The latent rows, the picks and their weights after a front: what the host serves from.
    pub(crate) fn out(&self) -> (&DeviceBuffer<f32>, &DeviceBuffer<u32>, &DeviceBuffer<f32>) {
        (&self.latent, &self.ids, &self.weights)
    }

    /// The picks, and where their places go.
    pub(crate) fn places(&mut self) -> (&DeviceBuffer<u32>, &mut DeviceBuffer<u32>) {
        (&self.ids, &mut self.sel)
    }
}

/// The widths the scratch is cut for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BulkWidths {
    pub dim: usize,
    /// The GDP's joined projection row, conv channels, betas, heads and output width.
    pub proj: usize,
    pub channels: usize,
    pub betas: usize,
    pub heads: usize,
    pub gdp_out: usize,
    /// The attention's joined projection and its output rows.
    pub qkv: usize,
    pub att: usize,
    pub latent: usize,
    pub expert_ff: usize,
    pub shared_ff: usize,
    pub dense_ff: usize,
    /// Words of [`plane_words`]'s plane.
    pub plane: usize,
}

/// Words of the plane [`BulkCx::dense`] lays an MXFP6 weight's codes out in, a byte a value: the widest
/// of the weights it multiplies, of a load's MXFP6 weights `(name, words)`. 0 for a load with none. The
/// head is not one of them (a bulk pass reads out one row, through the head's own kernels), and it is the
/// widest matrix of a load: a plane of its size borrows that many bytes of experts more, each copied out
/// of the slots' way and back.
pub(crate) fn plane_words<'a>(weights: impl Iterator<Item = (&'a str, usize)>) -> usize {
    weights
        .filter(|(name, _)| *name != HEAD_TENSOR)
        .map(|(_, words)| words / MXFP6_WORDS * MXFP6_CODE_WORDS)
        .max()
        .unwrap_or(0)
}

/// The scratch of a chunk of up to `cap` rows. Two regions hold what never lives at once: `a` the
/// GDP projection, then the experts' activations, then an FFN's hidden rows and its activation's
/// planes; `b` the conv channels, then the FFN's activation.
pub(crate) struct BulkRows {
    pub mixer_in: DeviceBuffer<f32>,
    pub shortcut: DeviceBuffer<f32>,
    pub ffn_in: DeviceBuffer<f32>,
    /// Where a dense product lays an MXFP6 weight's codes out ([`BulkCx::dense`]).
    pub plane: Option<DeviceBuffer<u32>>,
    /// The planes of a hidden-width row.
    pub x: BulkForm,
    pub logits: DeviceBuffer<f32>,
    pub latent_sum: DeviceBuffer<f32>,
    latent_normed: DeviceBuffer<f32>,
    // The mixers'.
    pub beta: DeviceBuffer<f32>,
    pub decay: DeviceBuffer<f32>,
    pub o: DeviceBuffer<f32>,
    pub yg: DeviceBuffer<f32>,
    /// Region a.
    pub proj: DeviceBuffer<f32>,
    pub yg_x: BulkForm,
    pub att_x: BulkForm,
    /// A draft's input pack, two hidden rows wide.
    pair_x: BulkForm,
    expert_h: BulkForm,
    hidden: DeviceBuffer<f32>,
    act_x: [BulkForm; 2],
    /// Region b.
    pub qkv: DeviceBuffer<f32>,
    pub att: DeviceBuffer<f32>,
    act: DeviceBuffer<f32>,
}

/// The bytes of one row of a form of `k` values: codes, scales and the refusal word.
fn form_bytes(k: usize) -> usize {
    BulkForm::bytes_at(1, k)
}

/// A form of `rows` rows of `k` values cut from `room`.
fn form(room: &mut Rooms, rows: usize, k: usize) -> Result<BulkForm, GpuError> {
    let codes = room.take(rows * k / 4)?;
    let scales = room.take((rows * k).div_ceil(bloomery_gpu::gemm::BULK_LINE))?;
    let refused = room.take(rows)?;
    BulkForm::over([codes, scales, refused], rows, k)
}

/// Views cut by each of `cuts` from the same bytes of `room`, which moves past the longest.
macro_rules! shared {
    ($room:ident, $($name:ident = $cut:expr;)*) => {
        let at = $room.mark();
        let mut end = at;
        $(
            $room.back_to(at);
            let $name = $cut;
            end = end.max($room.mark());
        )*
        $room.back_to(end);
    };
}

impl BulkRows {
    /// Card bytes a chunk of `rows` rows takes, an upper bound: the views' alignment is counted at
    /// 256 bytes a view.
    pub(crate) fn bytes(rows: usize, w: &BulkWidths) -> usize {
        let f = |n: usize| 4 * n;
        let q = form_bytes;
        let ff = w.shared_ff.max(w.dense_ff).max(2 * w.dim);
        let a = f(w.proj)
            .max(f(w.qkv))
            .max(N_USED * q(w.expert_ff))
            .max(q(2 * w.dim))
            .max(f(ff));
        let b = f(w.channels).max(f(w.att)).max(f(ff));
        let row = 3 * f(w.dim)
            + q(w.dim)
            + f(N_EXPERT)
            + 2 * f(w.latent)
            + f(w.betas + w.heads)
            + 2 * f(w.gdp_out)
            + a
            + b;
        rows * row + 4 * w.plane + 64 * 256
    }

    /// The scratch cut from `room`.
    pub(crate) fn cut(room: &mut Rooms, rows: usize, w: &BulkWidths) -> Result<BulkRows, GpuError> {
        let d = w.dim;
        let mixer_in = room.take(rows * d)?;
        let shortcut = room.take(rows * d)?;
        let ffn_in = room.take(rows * d)?;
        let plane = (w.plane > 0).then(|| room.take(w.plane)).transpose()?;
        let x = form(room, rows, d)?;
        let logits = room.take(rows * N_EXPERT)?;
        let latent_sum = room.take(rows * w.latent)?;
        let latent_normed = room.take(rows * w.latent)?;
        let beta = room.take(rows * w.betas)?;
        let decay = room.take(rows * w.heads)?;
        let o = room.take(rows * w.gdp_out)?;
        let yg = room.take(rows * w.gdp_out)?;
        let ff = w.shared_ff.max(w.dense_ff).max(2 * d);
        shared! { room,
            proj = room.take(rows * w.proj.max(w.qkv))?;
            yg_x = form(room, rows, w.gdp_out)?;
            att_x = form(room, rows, w.att)?;
            pair_x = form(room, rows, 2 * d)?;
            expert_h = form(room, rows * N_USED, w.expert_ff)?;
            hidden = room.take(rows * ff)?;
            shared_x = form(room, rows, w.shared_ff)?;
            dense_x = form(room, rows, w.dense_ff)?;
        }
        shared! { room,
            qkv = room.take(rows * w.channels)?;
            att = room.take(rows * w.att)?;
            act = room.take(rows * ff)?;
        }
        Ok(BulkRows {
            mixer_in,
            shortcut,
            ffn_in,
            plane,
            x,
            logits,
            latent_sum,
            latent_normed,
            beta,
            decay,
            o,
            yg,
            proj,
            yg_x,
            att_x,
            pair_x,
            expert_h,
            hidden,
            act_x: [shared_x, dense_x],
            qkv,
            att,
            act,
        })
    }

    /// The first rows of the FFN input, where the caller lays a chunk's embedding before block 0's
    /// front (nothing else of a front writes them).
    pub(crate) fn embed_mut(&mut self) -> &mut DeviceBuffer<f32> {
        &mut self.ffn_in
    }

    /// A draft's input pack: the embedding rows ([`BulkRows::embed_mut`]), the readout rows, and
    /// where the joined rows go.
    pub(crate) fn pair(
        &mut self,
    ) -> (
        &DeviceBuffer<f32>,
        &DeviceBuffer<f32>,
        &mut DeviceBuffer<f32>,
    ) {
        (&self.ffn_in, &self.mixer_in, &mut self.act)
    }
}

/// A block's streamed experts: their stacks in the ring and where each expert id sits.
pub(crate) struct Streamed<'a> {
    pub up: StackView<'a>,
    pub down: StackView<'a>,
    /// Per expert id its place in the stacks, or the host mark.
    pub places: &'a DeviceBuffer<u32>,
    pub n: usize,
}

impl Program {
    /// The rows' widths of this program and `mixer`'s.
    pub(crate) fn bulk_widths(
        &self,
        w: &Weights,
        mixer: crate::mixer::bulk::MixerWidths,
    ) -> BulkWidths {
        let plane = plane_words(w.names().filter_map(|n| {
            let p = w.e4m3(WHAT, n).ok()?;
            (p.scales == E4m3Scales::Mxfp6).then(|| (n, p.qs.buf().len()))
        }));
        let dense_ff = self
            .blocks
            .iter()
            .filter_map(|p| match p.ffn.as_ref().map(|f| &f.kind) {
                Some(KindPlan::Dense { ff, .. }) => Some(*ff),
                _ => None,
            })
            .max()
            .unwrap_or(self.moe.shared_ff);
        BulkWidths {
            dim: self.wide.dim,
            proj: mixer.proj,
            channels: mixer.channels,
            betas: mixer.betas,
            heads: mixer.heads,
            gdp_out: mixer.gdp_out,
            qkv: mixer.qkv,
            att: mixer.att,
            latent: self.moe.latent,
            expert_ff: self.moe.expert_ff,
            shared_ff: self.moe.shared_ff,
            dense_ff,
            plane,
        }
    }

    /// The program's blocks.
    pub(crate) fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The wide residual's streams.
    pub(crate) fn streams(&self) -> usize {
        self.wide.streams
    }

    /// Whether the bulk walk runs this program: its card stacks are MXFP4 file blocks.
    pub(crate) fn bulk_runs(&self, w: &Weights) -> bool {
        (0..self.blocks.len()).all(|b| match moe_plan(&self.blocks, b) {
            Ok(p) => p.n_card == 0 || self.stacks(w, p).is_ok(),
            Err(_) => true,
        })
    }

    /// The card stacks of `p` as the bulk tile reads them, `[up, down]`.
    fn stacks<'a>(
        &self,
        w: &'a Weights,
        p: &MoePlan,
    ) -> Result<[&'a DeviceBuffer<u32>; 2], GpuError> {
        let of = |name: &str| match w.resident(WHAT, name)? {
            DevWeight::KQuant {
                ty: gguf::GgmlType::MXFP4,
                w: words,
                ..
            } => Ok(words.buf()),
            _ => Err(GpuError::shape(
                WHAT,
                format!("{name}: the bulk expert tile reads MXFP4 file blocks"),
            )),
        };
        Ok([of(&p.experts[0])?, of(&p.experts[1])?])
    }

    /// Block `cx.b`'s boundary over the chunk: the pending write into its streams (block 0 lays
    /// the embedding rows [`BulkRows::embed_mut`] holds), the mixer's read and, on an `E` block,
    /// the shortcut read, the router's picks, the latent rows and their planes.
    pub(crate) fn bulk_front(
        &self,
        cx: &BulkCx<'_>,
        rows: &mut BulkRows,
        routed: &mut Routed,
        c: &mut Carry,
    ) -> Result<(), GpuError> {
        let (gpu, b, m, fault) = (cx.gpu, cx.b, cx.m, cx.fault);
        let plan = self
            .blocks
            .get(b)
            .ok_or_else(|| order(b, "a block of the program"))?;
        let write = match c.pending {
            Pending::Embed if b == 0 => Write::Init(&rows.ffn_in),
            Pending::Embed => return Err(order(b, "the embedding rows at block 0's front alone")),
            Pending::MixerOut { at } => Write::Update {
                upd: &c.upd,
                extra: None,
                at,
            },
            Pending::Upd { extra, at } => Write::Update {
                upd: &c.upd,
                extra: extra.then_some(&c.extra),
                at,
            },
        };
        let moe = match &plan.ffn {
            Some(FfnPlan {
                kind: KindPlan::Moe(p),
                ..
            }) => Some(p.as_ref()),
            _ => None,
        };
        // The bulk pass routes from the block-start row alone.
        let shortcut = match moe {
            Some(p) => Some(p.shortcut.as_ref().ok_or_else(|| {
                GpuError::shape(
                    WHAT,
                    format!("block {}: a bulk pass with no shortcut", cx.b),
                )
            })?),
            None => None,
        };
        self.k.wide.enqueue(
            gpu.stream(),
            &self.wide,
            (m, &self.coef),
            write,
            &mut c.streams,
            (plan.attn_read.read(), &mut rows.mixer_in),
            (shortcut.map(ReadPlan::read), &mut rows.shortcut),
            fault,
        )?;
        let Some(p) = moe else {
            return Ok(());
        };
        self.k.router.enqueue_router_rows(
            (gpu.stream(), gpu, cx.lin.g32()),
            cx.w.f32_tensor(WHAT, &p.gate)?,
            &rows.shortcut,
            (&p.bias, self.moe.space),
            self.moe.routed_scale,
            m,
            &mut rows.logits,
            (&mut routed.ids, &mut routed.weights),
            fault,
        )?;
        let Routed {
            latent, latent_x, ..
        } = routed;
        cx.dense(
            &p.down_proj,
            &rows.shortcut,
            (&mut rows.x, &mut rows.plane),
            latent,
        )?;
        cx.tile
            .enqueue_form(gpu.stream(), latent, m, latent_x, fault)
    }

    /// Block `cx.b`'s resident experts over the chunk's slots, each into its own row: the experts
    /// at the places `places` names of the `n` its stacks hold.
    pub(crate) fn bulk_residents(
        &self,
        cx: &BulkCx<'_>,
        (rows, routed): (&mut BulkRows, &mut Routed),
        route: &mut GemmRoute,
        (places, n): (&DeviceBuffer<u32>, usize),
    ) -> Result<(), GpuError> {
        let [up, down] = self.stacks(cx.w, moe_plan(&self.blocks, cx.b)?)?;
        self.bulk_stack(cx, (rows, routed), route, (up, down), (places, n))
    }

    /// Block `cx.b`'s streamed experts over the chunk's slots, after their copies have landed on
    /// the stream. Between them and the residents they hold every expert of the layer.
    pub(crate) fn bulk_streamed(
        &self,
        cx: &BulkCx<'_>,
        (rows, routed): (&mut BulkRows, &mut Routed),
        route: &mut GemmRoute,
        s: &Streamed<'_>,
    ) -> Result<(), GpuError> {
        self.bulk_stack(cx, (rows, routed), route, (&s.up, &s.down), (s.places, s.n))
    }

    /// The slots of the `n` experts of one stack pair: the route over `places`, the up product
    /// with its activation, the down product.
    fn bulk_stack(
        &self,
        cx: &BulkCx<'_>,
        (rows, routed): (&mut BulkRows, &mut Routed),
        route: &mut GemmRoute,
        (up, down): (&DeviceBuffer<u32>, &DeviceBuffer<u32>),
        (places, n): (&DeviceBuffer<u32>, usize),
    ) -> Result<(), GpuError> {
        let stream = cx.gpu.stream();
        let fault = cx.fault;
        route.over_experts(n)?;
        cx.lin.g32().enqueue_route_remap(
            stream,
            &routed.ids,
            places,
            cx.m * N_USED,
            route,
            fault,
        )?;
        let (latent, ff) = (self.moe.latent, self.moe.expert_ff);
        cx.tile.enqueue_expert_up(
            stream,
            (
                BulkStack {
                    w: up,
                    rows: ff,
                    k: latent,
                },
                route,
            ),
            (&routed.latent_x, N_USED),
            &mut rows.expert_h,
            fault,
        )?;
        cx.tile.enqueue_expert_down(
            stream,
            (
                BulkStack {
                    w: down,
                    rows: latent,
                    k: ff,
                },
                route,
            ),
            &rows.expert_h,
            &mut routed.slots,
        )
    }

    /// Block `cx.b`'s join over the chunk: the slots' weighted sum in slot order, the routed norm
    /// and the latent up-projection into the chunk's carry; `hosted`, the slots `routed.sel` marks as
    /// the host's come from its sums `routed.hsum`.
    pub(crate) fn bulk_join(
        &self,
        cx: &BulkCx<'_>,
        (rows, routed): (&mut BulkRows, &mut Routed),
        c: &mut Carry,
        hosted: bool,
    ) -> Result<(), GpuError> {
        let p = moe_plan(&self.blocks, cx.b)?;
        let at = self.blocks[cx.b]
            .ffn
            .as_ref()
            .map(|f| f.write)
            .ok_or_else(|| order(cx.b, "a join of an E block"))?;
        let (stream, fault) = (cx.gpu.stream(), cx.fault);
        let (sum, normed) = (&mut rows.latent_sum, &mut rows.latent_normed);
        if hosted {
            let j = JoinHosted {
                card: &routed.slots,
                hsum: &routed.hsum,
                sel: &routed.sel,
                weights: &routed.weights,
                gain: &p.norm,
                n_card: N_EXPERT,
                latent: self.moe.latent,
                m: cx.m,
                eps: self.moe.eps,
            };
            self.k.join.enqueue_hosted(stream, &j, sum, normed, fault)?;
        } else {
            let j = Join {
                card: &routed.slots,
                host: &routed.slots,
                sel: &routed.ids,
                weights: &routed.weights,
                gain: &p.norm,
                n_card: N_EXPERT,
                latent: self.moe.latent,
                m: cx.m,
                eps: self.moe.eps,
            };
            self.k.join.enqueue(stream, &j, sum, normed, fault)?;
        }
        cx.dense(
            &p.up_proj,
            &rows.latent_normed,
            (&mut routed.latent_x, &mut rows.plane),
            &mut c.upd,
        )?;
        c.pending = Pending::Upd { extra: true, at };
        Ok(())
    }

    /// Whether block `b` has an FFN sublayer: without one the mixer writes
    /// [`Carry::mixer_out`] and [`Program::bulk_no_ffn`] follows it.
    pub(crate) fn has_ffn(&self, b: usize) -> bool {
        self.blocks.get(b).is_some_and(|p| p.ffn.is_some())
    }

    /// A block with no FFN: the next boundary carries the mixer's rows.
    pub(crate) fn bulk_no_ffn(&self, b: usize, c: &mut Carry) {
        c.pending = Pending::MixerOut {
            at: self.blocks[b].attn_write,
        };
    }

    /// Block `cx.b`'s back over the chunk: the mixer's write with the FFN's read, then the shared
    /// expert (`E`, after its join) or the dense FFN.
    pub(crate) fn bulk_back(
        &self,
        cx: &BulkCx<'_>,
        (rows, routed): (&mut BulkRows, &Routed),
        c: &mut Carry,
    ) -> Result<(), GpuError> {
        let (gpu, b, m, fault) = (cx.gpu, cx.b, cx.m, cx.fault);
        let plan = &self.blocks[b];
        let Some(ffn) = &plan.ffn else {
            return Err(order(b, "a back of a block with an FFN sublayer"));
        };
        self.k.wide.enqueue(
            gpu.stream(),
            &self.wide,
            (m, &self.coef),
            Write::Update {
                upd: &routed.mixer_out,
                extra: None,
                at: plan.attn_write,
            },
            &mut c.streams,
            (ffn.read.read(), &mut rows.ffn_in),
            (None, &mut rows.shortcut),
            fault,
        )?;
        let (names, ff, dense) = match &ffn.kind {
            KindPlan::Dense { w: names, ff } => (names, *ff, 1),
            KindPlan::Moe(p) => (&p.shared, self.moe.shared_ff, 0),
        };
        cx.dense(
            &names[0],
            &rows.ffn_in,
            (&mut rows.x, &mut rows.plane),
            &mut rows.hidden,
        )?;
        self.k.clamp.enqueue_rows(
            gpu.stream(),
            &rows.hidden,
            m * ff,
            self.moe.clamp_scale,
            fault,
            &mut rows.act,
        )?;
        let out = if dense == 1 { &mut c.upd } else { &mut c.extra };
        cx.dense(
            &names[1],
            &rows.act,
            (&mut rows.act_x[dense], &mut rows.plane),
            out,
        )?;
        if dense == 1 {
            c.pending = Pending::Upd {
                extra: false,
                at: ffn.write,
            };
        }
        Ok(())
    }

    /// The readout of the chunk after the last block, its last row into `head`'s input.
    pub(crate) fn bulk_readout(
        &self,
        cx: &BulkCx<'_>,
        rows: &mut BulkRows,
        c: &mut Carry,
    ) -> Result<(), GpuError> {
        let last = self.blocks.len() - 1;
        let write = match c.pending {
            Pending::MixerOut { at } => Write::Update {
                upd: &c.upd,
                extra: None,
                at,
            },
            Pending::Upd { extra, at } => Write::Update {
                upd: &c.upd,
                extra: extra.then_some(&c.extra),
                at,
            },
            Pending::Embed => return Err(order(last, "a pass with a block")),
        };
        self.k.wide.enqueue(
            cx.gpu.stream(),
            &self.wide,
            (cx.m, &self.coef),
            write,
            &mut c.streams,
            (self.readout.read(), &mut rows.mixer_in),
            (None, &mut rows.shortcut),
            cx.gpu.layer_sink(last)?,
        )
    }

    /// The chunk's last readout row to `head`, and to the program's own readout rows as their row
    /// 0, where a draft reads the last pass's.
    pub(crate) fn bulk_last(
        &mut self,
        cx: &BulkCx<'_>,
        rows: &BulkRows,
        head: Option<&mut DeviceBuffer<f32>>,
    ) -> Result<(), GpuError> {
        let width = self.wide.dim * 4;
        let row = || Pitched {
            width,
            rows: 1,
            dev_pitch: width,
            host_pitch: width,
        };
        let from = (cx.m - 1) * width;
        for to in head.into_iter().chain([&mut self.bufs.readout]) {
            dtod_2d(cx.gpu.stream(), (&rows.mixer_in, from), (to, 0), row())?;
        }
        Ok(())
    }

    /// A one-stream program's first read of a chunk whose input rows are `proj` over the pack
    /// [`BulkRows::pair`] left: the stream laid with them, block 0's attention norm into the mixer's
    /// input rows. `c`'s streams hold the one stream.
    pub(crate) fn bulk_first_read(
        &self,
        cx: &BulkCx<'_>,
        proj: &str,
        rows: &mut BulkRows,
        c: &mut Carry,
    ) -> Result<(), GpuError> {
        let plan = self
            .blocks
            .first()
            .ok_or_else(|| order(0, "a block of the program"))?;
        cx.dense(
            proj,
            &rows.act,
            (&mut rows.pair_x, &mut rows.plane),
            &mut rows.ffn_in,
        )?;
        self.k.wide.enqueue(
            cx.gpu.stream(),
            &self.wide,
            (cx.m, &self.coef),
            Write::Init(&rows.ffn_in),
            &mut c.streams,
            (plan.attn_read.read(), &mut rows.mixer_in),
            (None, &mut rows.shortcut),
            cx.fault,
        )
    }
}

#[cfg(test)]
mod tests {
    use bloomery_gpu::weights::HEAD_TENSOR;

    use super::plane_words;

    /// The plane holds the widest matrix the bulk pass multiplies, a byte a value, and never the head, which is
    /// fourteen times it on this load.
    ///
    /// FAIL-first: with the head's filter gone the plane is the head's 805,306,368 bytes.
    #[test]
    fn the_unpack_plane_is_the_widest_block_weights() {
        let words = |rows: usize, k: usize| rows * k / 512 * 96;
        let load = [
            ("blk.0.gdp_in.weight", words(18_536, 3_072)),
            (HEAD_TENSOR, words(262_144, 3_072)),
            ("blk.3.ffn_down_proj.weight", words(1_024, 3_072)),
        ];
        assert_eq!(plane_words(load.into_iter()) * 4, 18_536 * 3_072);
        assert_eq!(plane_words([load[1]].into_iter()), 0);
        assert_eq!(plane_words(std::iter::empty()), 0);
    }
}
