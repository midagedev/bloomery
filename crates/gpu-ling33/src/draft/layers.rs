//! The DSpark draft's stages on the target's card: the common owner's layers ([`LingLayers`], a
//! [`DraftLayers`]) and [`open`], which loads the file beside its target and builds the owner
//! ([`DsparkBody`]) over them. The file and its statement are `model::arch::ling33::dspark`'s.
//!
//! A stage is the target's latent attention without its indexer
//! ([`latent_roped`](bloomery_gpu::arch::latent_roped)) over a ring of its own, then a routed block whose
//! experts are all resident ([`routed_ffn`](bloomery_gpu::arch::routed_ffn)); this module holds the ring, the
//! staging and the order of the launches. fc, the hidden norm, the positions, the head and the graphs are the
//! owner's.
//!
//! # The ring
//!
//! Each stage keeps `window + ROWS` cached rows. The slots count from the context's first position, `base`: the
//! row of position `p` sits in slot `(p - base) % window`, and the visible rows are the ring's first
//! `min(rows since base, window)` slots, so a block's keys are the run from slot 0: the visible rows, then the
//! block's own, which the pass appends behind them. A context may so start at any position, a conversation put
//! back from a saved state at the first id read after it. The
//! softmax is over a set of keys, so the run needs no unrolling, and every row's list is the slots in order,
//! laid once at the load. A context row that owns a slot a block row used is appended before a block reads it.
//!
//! # A block's width
//!
//! A block is not causal: a row reads the mask rows after it. Every pass runs the file's whole block, as the
//! draft was trained, and a shorter proposal reads its first rows only.
//!
//! # Staging
//!
//! What a replayed pass reads and a position decides (each row's slot and rope row, the live key count, the
//! anchor's embedded row) is copied to the card by the stage calls, never inside a capture. The mask rows sit
//! in the block's input from the load.

use std::sync::Arc;

use bloomery_gpu::DeviceBufferRaw;
use bloomery_gpu::arch::hybrid::{Acts, GqaCx, Site};
use bloomery_gpu::arch::latent_roped::{
    Listed, RopedCx, RopedDims, RopedKernels, RopedNames, RopedRows, RopedSites,
};
use bloomery_gpu::arch::routed_ffn::{
    self, Ffn, FfnKernels, FfnRows, Glu, Routed, RoutedShape, ffn_rows,
};
use bloomery_gpu::arch::rows_kit::{RowKernels, RowsKit, add_row_forms};
use bloomery_gpu::arch::site_rows::ColSites;
use bloomery_gpu::dspark::dense::{gguf_f32, gguf_tensor};
use bloomery_gpu::dspark::head::{HeadTail, HeadWeights, MarkovConf, MarkovTail};
use bloomery_gpu::dspark::stage::{Inbox, put_f32};
use bloomery_gpu::dspark::{
    DraftLayers, DsparkBody, EmbedSource, FcWeights, HeadSource, LayersMark, OwnHeld, Q8Rows,
    TargetHead, planes_to_card, planes_to_host,
};
use bloomery_gpu::flash_gqa::FlashGqaKernels;
use bloomery_gpu::gemm::Gemm32Kernels;
use bloomery_gpu::kquant::Act;
use bloomery_gpu::linear::LinearKernels;
use bloomery_gpu::model::GpuModel;
use bloomery_gpu::rope_table::{Direction, RopeSpec, RopeTable};
use bloomery_gpu::route_body::sigmoid_grouped_128_4::RouterKernels as Router;
use bloomery_gpu::routed_block::RouterEntry;
use bloomery_gpu::site::{KGemvKernels, SiteTy};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{DeviceTensor, Gpu, GpuError, Window, WindowMut, capturing};
use cuda_core::DeviceBuffer;
use gguf::{GgmlType, Split};
use model::arch::dspark::DraftHeld;
use model::arch::kv_quant::KvSideFmt;
use model::arch::ling33::dspark::{self as file, Hparams, names, stage};
use model::arch::models::RouterGroups;
use model::arch::names::{output, token_embd};
use model::embed::EmbedTable;
use model::placement::kernels::{self, DownAct};
use runtime::dspark::confidence::ConfidenceHead;

use super::pass::MAX_ROWS;
use crate::body::Body;

const WHAT: &str = "ling33 draft";

/// Rows of one append group, of a block at most, and the slots a ring keeps past the window.
const ROWS: usize = file::PASS_ROWS;

/// The ids a proposal holds at most: a verify's rows past the one the model already owes.
pub const WIDEST: usize = MAX_ROWS - 1;

/// The draft on its card: the common owner over [`LingLayers`].
pub type LingDraft = DsparkBody<LingLayers>;

fn refuse(detail: String) -> GpuError {
    GpuError::shape(WHAT, detail)
}

fn planned<E: std::error::Error + Send + Sync + 'static>(e: E) -> GpuError {
    GpuError::plan(WHAT, e)
}

/// `n` as a word of a stage image.
fn word(what: &str, n: usize) -> Result<u32, GpuError> {
    u32::try_from(n).map_err(|_| refuse(format!("{what} {n} passes u32")))
}

/// Position `first + t`.
fn position(first: u32, t: usize) -> Result<u32, GpuError> {
    u32::try_from(t)
        .ok()
        .and_then(|t| first.checked_add(t))
        .ok_or_else(|| refuse(format!("position {first} + {t} passes u32")))
}

/// One stage: its attention's sites, its routed block and its ring.
struct Stage {
    attn: RopedSites,
    ffn_norm: String,
    ffn: Ffn,
    ring: DeviceTensor<u16>,
}

impl Stage {
    fn load(
        gpu: &Gpu,
        of: (&Split, &Weights),
        (hp, d): (&Hparams, &RopedDims),
        l: usize,
    ) -> Result<Stage, GpuError> {
        let attn = RopedNames {
            attn_norm: stage::attn_norm(l),
            q_a: stage::attn_q_a(l),
            q_a_norm: stage::attn_q_a_norm(l),
            q_b: stage::attn_q_b(l),
            kv_a: stage::attn_kv_a_mqa(l),
            kv_a_norm: stage::attn_kv_a_norm(l),
            k_b: stage::attn_k_b(l),
            v_b: stage::attn_v_b(l),
            out: stage::attn_output(l),
            gate: Some(stage::attn_gate(l)),
        };
        let (e, ff) = (hp.n_embd, hp.experts.n_shared * hp.experts.shared_width);
        let site = |name: String, rows: usize, k: usize| {
            Site::of_file(of, WHAT, name, (rows, k), SiteTy::ALL)
        };
        let row = d
            .kv_row()
            .ok_or_else(|| refuse(format!("a cached latent of {} values", d.latent)))?;
        Ok(Stage {
            attn: RopedSites::load(WHAT, of, attn, d)?,
            ffn_norm: stage::ffn_norm(l),
            ffn: Ffn::Routed(Routed {
                router: stage::ffn_gate_inp(l),
                bias: stage::exp_probs_b(l),
                stacks: stage::routed_stacks(l),
                shared: Glu {
                    gate: site(stage::ffn_gate_shexp(l), ff, e)?,
                    up: site(stage::ffn_up_shexp(l), ff, e)?,
                    down: site(stage::ffn_down_shexp(l), e, ff)?,
                    ff,
                },
                latent: None,
                sum_norm: None,
            }),
            ring: DeviceTensor::zeroed(gpu.stream(), hp.ring_rows(), row)?,
        })
    }

    /// Every site the stage launches.
    fn sites(&self) -> Vec<&Site> {
        let mut out: Vec<&Site> = self.attn.sites().collect();
        if let Ffn::Routed(r) = &self.ffn {
            out.extend(r.sites());
        }
        out
    }
}

/// The kernels the stages launch beyond the `Gpu`'s own.
struct Kernels {
    roped: RopedKernels,
    ffn: FfnKernels<Router>,
    linear: LinearKernels,
    rows: RowKernels,
    kgemv: KGemvKernels,
    g32: Gemm32Kernels,
    /// Read by [`GqaCx`], which every site takes; no launch here runs it.
    gqa: FlashGqaKernels,
}

/// The rows between the launches, [`ROWS`] of each.
struct Scratch {
    roped: RopedRows,
    ffn: FfnRows<Router>,
    acts: Acts,
    /// A row-major site's columns.
    columns: DeviceBuffer<f32>,
    /// A block's update, and the stream between a stage's halves.
    update: DeviceBuffer<f32>,
    mid: DeviceBuffer<f32>,
    xn: DeviceBuffer<f32>,
}

impl Scratch {
    /// The activation forms' bytes are not among these: the file's sites read rows as they are.
    fn bytes(&self) -> usize {
        self.roped.bytes()
            + self.ffn.bytes()
            + [&self.columns, &self.update, &self.mid, &self.xn]
                .map(DeviceBuffer::num_bytes)
                .iter()
                .sum::<usize>()
    }
}

/// The stage calls' card images ([module doc](self)).
struct Images {
    /// The block's input rows: the anchor's at row 0, the mask token's after it from the load.
    rows: Inbox<f32>,
    /// `block` slots, `block` live key counts, `block` rope rows.
    block: Inbox<u32>,
    /// `cap` slots, then the rope rows of the staged run.
    context: Inbox<u32>,
    /// A block row's list, the ring's slots in order, once a row.
    list: DeviceBuffer<u32>,
}

impl Images {
    fn bytes(&self) -> usize {
        self.rows.device_bytes()
            + self.block.device_bytes()
            + self.context.device_bytes()
            + self.list.num_bytes()
    }
}

/// What the last stage call prepared: an eager pass runs only on its own stage, and a replay is refused
/// before any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Staged {
    None,
    Kv(usize),
    Block(usize),
}

/// The draft's stages on the card ([module doc](self)).
pub struct LingLayers {
    hp: Hparams,
    /// The target's layers: a fault in stage `l` is raised as layer `first + l`.
    first: usize,
    d: RopedDims,
    w: Weights,
    /// Every weight buffer's bytes in the file's order, the load's.
    held: Vec<u64>,
    stages: Vec<Stage>,
    k: Kernels,
    s: Scratch,
    img: Images,
    rope: RopeTable,
    /// The target's `token_embd`, read on the host: the anchor's row.
    embed: EmbedTable,
    /// Rope rows on their way to an image.
    turns: Vec<f32>,
    staged: Staged,
    /// The first position of the context ([module doc](self)); `None` before any row.
    base: Option<u32>,
}

/// The form the experts' down stacks read, one for every stage: the leg's buffers hold one.
fn down_act(draft: &Split, hp: &Hparams) -> Result<DownAct, GpuError> {
    let of = |l: usize| {
        let [_, _, name] = stage::routed_stacks(l);
        let ty = draft.find(&name).map(|(_, t)| t.ty);
        ty.and_then(kernels::down)
            .map(|(_, act)| act)
            .ok_or_else(|| GpuError::tensor(WHAT, &name, "of a type a card down launch reads"))
    };
    let act = of(0)?;
    match (1..hp.n_layer).find(|&l| of(l).ok() != Some(act)) {
        Some(l) => Err(refuse(format!(
            "stage {l}'s down stack reads another form than stage 0's {act:?}"
        ))),
        None => Ok(act),
    }
}

impl LingLayers {
    /// The stages of `draft` on `gpu`, for a target of `first` layers whose `token_embd` is `embed`.
    /// Load-time only.
    fn load(
        gpu: &Gpu,
        draft: &Split,
        hp: &Hparams,
        first: usize,
        embed: EmbedTable,
    ) -> Result<LingLayers, GpuError> {
        if hp.block_size > ROWS {
            return Err(refuse(format!(
                "a block of {} rows; a pass holds 1..={ROWS}",
                hp.block_size
            )));
        }
        let x = &hp.experts;
        let groups = Some(RouterGroups { count: 8, used: 4 });
        if (x.n_expert, x.n_used, x.groups) != (Router::N_EXPERT, Router::N_USED, groups) {
            return Err(refuse(format!(
                "a router of {} experts, the top {} of {:?}; the draft's is {} experts, the top {} of {groups:?}",
                x.n_expert,
                x.n_used,
                x.groups,
                Router::N_EXPERT,
                Router::N_USED
            )));
        }
        let (ctx, stream) = (gpu.context(), gpu.stream());
        let d = RopedDims {
            hidden: hp.n_embd,
            heads: hp.n_head,
            q_lora: hp.mla.q_lora,
            head_k: hp.mla.head_k,
            head_v: hp.mla.head_v,
            latent: hp.mla.kv_lora,
            rope: hp.mla.pe,
            kv: KvSideFmt::F16,
            eps: hp.rms_eps,
            listed: hp.ring_rows(),
        };
        let w = Weights::load_where(stream, draft, file::of_stage)?;
        let held = draft
            .iter_tensors()
            .filter_map(|(_, t)| w.get(&t.name))
            .flat_map(|t| t.buffer_bytes())
            .map(|n| n as u64)
            .collect();
        let stages = (0..hp.n_layer)
            .map(|l| Stage::load(gpu, (draft, &w), (hp, &d), l))
            .collect::<Result<Vec<_>, _>>()?;
        let stacks = stages.iter().any(|s| s.attn.stacks());
        let sites = || stages.iter().flat_map(Stage::sites);
        let mut acts = Acts::new(stream, sites())?;
        add_row_forms(stream, &mut acts, sites())?;
        let (e, shared) = (hp.n_embd, x.n_shared * x.shared_width);
        let shape = RoutedShape {
            down: down_act(draft, hp)?,
            ..RoutedShape::plain(x.ff)
        };
        let widest = shared.max(e).max(d.heads * d.head_k);
        let zeros = |n: usize| DeviceBuffer::zeroed(stream, n);
        let s = Scratch {
            roped: RopedRows::new(stream, &d, ROWS, stacks)?,
            ffn: FfnRows::new(stream, e, (shared, shape), ROWS)?,
            acts,
            columns: zeros(routed_ffn::stage_len(widest))?,
            update: zeros(ROWS * e)?,
            mid: zeros(ROWS * e)?,
            xn: zeros(ROWS * e)?,
        };
        let (block, cap) = (hp.block_size, hp.append_rows());
        let mut rows = vec![0.0f32; block * e];
        let (anchor, masks) = rows.split_at_mut(e);
        embed.row_into(hp.mask_token, anchor)?;
        for row in masks.chunks_exact_mut(e) {
            row.copy_from_slice(anchor);
        }
        let ring = word("a ring of", hp.ring_rows())?;
        let list: Vec<u32> = (0..block).flat_map(|_| 0..ring).collect();
        let img = Images {
            rows: Inbox::from_host(gpu, &rows)?,
            block: Inbox::new(gpu, block * (2 + d.rope))?,
            context: Inbox::new(gpu, cap * (1 + d.rope))?,
            list: DeviceBuffer::from_host(stream, &list)?,
        };
        Ok(LingLayers {
            k: Kernels {
                roped: RopedKernels::load(gpu, stacks)?,
                ffn: FfnKernels::load(gpu)?,
                linear: LinearKernels::load(ctx)?,
                rows: RowKernels::load(ctx)?,
                kgemv: KGemvKernels::load(gpu)?,
                g32: Gemm32Kernels::load(ctx)?,
                gqa: FlashGqaKernels::load(ctx)?,
            },
            rope: RopeTable::new(&RopeSpec::window(hp.rope_base, d.rope)).map_err(planned)?,
            turns: Vec::with_capacity(cap * d.rope),
            hp: hp.clone(),
            staged: Staged::None,
            base: None,
            first,
            d,
            w,
            held,
            stages,
            s,
            img,
            embed,
        })
    }

    /// The file's hyperparameters.
    #[must_use]
    pub fn hp(&self) -> &Hparams {
        &self.hp
    }

    /// Stage `l`'s ring, a gate's readout.
    #[must_use]
    pub fn ring(&self, l: usize) -> Option<&DeviceTensor<u16>> {
        self.stages.get(l).map(|s| &s.ring)
    }

    /// The last pass's picks of its last stage, a row's kept experts in rank order and their weights: a
    /// gate's readout. Blocking.
    pub fn picks(&self, gpu: &Gpu) -> Result<(Vec<u32>, Vec<f32>), GpuError> {
        self.s.ffn.picks(gpu.stream())
    }

    fn rings(&self) -> Vec<&DeviceBuffer<u16>> {
        self.stages.iter().map(|s| s.ring.buf()).collect()
    }

    fn ring_bytes(&self) -> Vec<u64> {
        let rings = self.rings();
        rings.iter().map(|r| r.num_bytes() as u64).collect()
    }

    fn working_bytes(&self) -> u64 {
        (self.s.bytes() + self.img.bytes()) as u64
    }

    /// The buffers the load allocated: the stages' weights, then the owner's (`own`), the rings, and every
    /// working buffer.
    #[must_use]
    pub fn held(&self, own: &OwnHeld) -> DraftHeld {
        let mut weights = self.held.clone();
        weights.extend(own.weights.iter().copied().filter(|&n| n > 0));
        DraftHeld {
            weights,
            rings: self.ring_bytes(),
            working: self.working_bytes() + own.working,
        }
    }

    /// The rope rows of the `n` positions from `first` into `out`, zeros to its end.
    fn turn(&mut self, first: u32, n: usize) -> Result<(), GpuError> {
        self.turns.clear();
        for t in 0..n {
            let p = position(first, t)?;
            self.rope.push(p, Direction::Forward, &mut self.turns);
        }
        Ok(())
    }

    /// Refuse an eager launch no stage call prepared; a capture runs before any stage call.
    fn ready(&self, gpu: &Gpu, want: Staged) -> Result<(), GpuError> {
        if self.staged == want || capturing(gpu.stream())? {
            return Ok(());
        }
        Err(GpuError::state(
            WHAT,
            "a launch of the rows the last stage call staged",
        ))
    }
}

/// What every launch of a pass reads: the card, the weights, the kernels and the widths.
struct PassCx<'a> {
    gpu: &'a Gpu,
    w: &'a Weights,
    k: &'a Kernels,
    d: &'a RopedDims,
}

impl PassCx<'_> {
    fn roped(&self) -> RopedCx<'_> {
        RopedCx {
            what: WHAT,
            gpu: self.gpu,
            w: self.w,
            k: &self.k.roped,
            d: self.d,
        }
    }

    fn gqa(&self) -> GqaCx<'_> {
        GqaCx {
            what: WHAT,
            gpu: self.gpu,
            w: self.w,
            kgemv: &self.k.kgemv,
            g32: &self.k.g32,
            flash: &self.k.gqa,
            mma: false,
            out_gate: None,
            hidden: self.d.hidden,
            eps: self.d.eps,
            n_kv: 1,
            ctx: self.d.listed,
        }
    }

    fn kit<'s>(&'s self, columns: &'s mut DeviceBuffer<f32>) -> RowsKit<'s> {
        RowsKit {
            linear: &self.k.linear,
            rows: &self.k.rows,
            stage: columns,
        }
    }
}

impl DraftLayers for LingLayers {
    const MAX_ROWS: usize = ROWS;
    const APPEND_GROUP: usize = ROWS;

    fn block_rows(&self) -> usize {
        self.hp.block_size
    }

    fn hidden(&self) -> usize {
        self.hp.n_embd
    }

    fn replayable(&self) -> Result<(), GpuError> {
        if self.staged == Staged::None {
            return Err(GpuError::state(WHAT, "a stage call before the replay"));
        }
        Ok(())
    }

    fn stage_kv(&mut self, gpu: &Gpu, first: u32, n: usize) -> Result<(), GpuError> {
        let cap = self.hp.append_rows();
        if n == 0 || n > cap {
            return Err(refuse(format!(
                "an append of {n} rows; one takes 1..={cap}"
            )));
        }
        let window = word("a window of", self.hp.window)?;
        let base = *self.base.get_or_insert(first);
        if first < base {
            return Err(refuse(format!(
                "an append at position {first} of a context that starts at {base}"
            )));
        }
        self.turn(first, n)?;
        let rope = self.d.rope;
        let image = self.img.context.host_mut()?;
        for (t, slot) in image[..n].iter_mut().enumerate() {
            *slot = (position(first, t)? - base) % window;
        }
        put_f32(&mut image[cap..cap + n * rope], &self.turns);
        self.img.context.upload(gpu.stream(), cap + n * rope)?;
        self.staged = Staged::Kv(n);
        Ok(())
    }

    fn append_kv(&mut self, gpu: &Gpu, x: &DeviceBuffer<f32>, n: usize) -> Result<(), GpuError> {
        self.ready(gpu, Staged::Kv(n))?;
        let (e, rope, cap) = (self.hp.n_embd, self.d.rope, self.hp.append_rows());
        if n == 0 || n > cap || x.len() < n * e {
            return Err(refuse(format!(
                "an append of {n} rows from {} values of {e}-wide rows",
                x.len()
            )));
        }
        let LingLayers {
            stages,
            s,
            img,
            k,
            w,
            d,
            first,
            ..
        } = self;
        let cx = PassCx { gpu, w, k, d };
        for t in (0..n).step_by(ROWS) {
            let m = ROWS.min(n - t);
            let rows = Window::<f32>::of(x, size_of::<f32>() * t * e, m * e)?;
            let (slots, cs) = (
                img.context.u32s(t, m)?,
                img.context.f32s(cap + t * rope, m * rope)?,
            );
            for (l, st) in stages.iter_mut().enumerate() {
                let l = *first + l;
                let mut cols = ColSites {
                    cx: cx.gqa(),
                    acts: &mut s.acts,
                    kit: cx.kit(&mut s.columns),
                };
                let roped = cx.roped();
                roped.cached(&mut cols, (&st.attn, l, m), &rows, &mut s.roped)?;
                let (fault, at) = (gpu.layer_sink(l)?, (&*slots, &*cs));
                roped.append((&st.attn, m), at, &mut s.roped, fault, &mut st.ring)?;
            }
        }
        Ok(())
    }

    fn stage_block(
        &mut self,
        gpu: &Gpu,
        last: u32,
        pos: u32,
        m: usize,
        ctx: usize,
    ) -> Result<(), GpuError> {
        let (block, rope) = (self.hp.block_size, self.d.rope);
        if m == 0 || m > block {
            return Err(refuse(format!(
                "a proposal over {m} rows; the file's blocks hold {block}"
            )));
        }
        if ctx > self.hp.window {
            return Err(refuse(format!(
                "a block over {ctx} context rows; the ring keeps {}",
                self.hp.window
            )));
        }
        self.turn(pos, block)?;
        let keys = word("live keys", ctx + block)?;
        let image = self.img.block.host_mut()?;
        for (t, slot) in image[..block].iter_mut().enumerate() {
            *slot = word("a ring slot", ctx + t)?;
        }
        image[block..2 * block].fill(keys);
        put_f32(&mut image[2 * block..], &self.turns);
        let e = self.hp.n_embd;
        self.embed
            .row_into(last, &mut self.img.rows.host_mut()?[..e])?;
        self.img.block.upload(gpu.stream(), block * (2 + rope))?;
        self.img.rows.upload(gpu.stream(), e)?;
        self.staged = Staged::Block(m);
        Ok(())
    }

    fn enqueue_block(
        &mut self,
        gpu: &Gpu,
        x: &mut DeviceBuffer<f32>,
        m: usize,
    ) -> Result<(), GpuError> {
        self.ready(gpu, Staged::Block(m))?;
        let (e, eps) = (self.hp.n_embd, self.hp.rms_eps);
        let (rows, scale) = (self.hp.block_size, self.hp.experts.weights_scale);
        if m == 0 || m > rows || x.len() < rows * e {
            return Err(refuse(format!(
                "a proposal over {m} rows of a block of {rows} into {} values of {e}-wide rows",
                x.len()
            )));
        }
        let LingLayers {
            stages,
            s,
            img,
            k,
            w,
            d,
            first,
            ..
        } = self;
        let (stream, elem) = (gpu.stream(), gpu.elem());
        {
            let input = Window::<f32>::of(img.rows.dev(), 0, rows * e)?;
            let mut to = WindowMut::<f32>::of_mut(&mut *x, 0, rows * e)?;
            to.copy_from_device_raw(&input, stream)?;
        }
        let slots = img.block.u32s(0, rows)?;
        let counts = img.block.u32s(rows, rows)?;
        let cs = img.block.f32s(2 * rows, rows * d.rope)?;
        let listed = Listed {
            list: &img.list,
            counts: &counts,
            stride: d.listed,
        };
        let cx = PassCx { gpu, w, k, d };
        let roped = cx.roped();
        for (l, st) in stages.iter_mut().enumerate() {
            let l = *first + l;
            let fault = gpu.layer_sink(l)?;
            let mut cols = ColSites {
                cx: cx.gqa(),
                acts: &mut s.acts,
                kit: cx.kit(&mut s.columns),
            };
            let (at, b) = ((&st.attn, l, rows), &mut s.roped);
            roped.project(&mut cols, at, x, b, (Vec::new(), Vec::new()))?;
            // Every row stands in the ring before any is attended: a row reads the ones after it.
            roped.append((&st.attn, rows), (&slots, &cs), b, fault, &mut st.ring)?;
            roped.attend(at, &cs, (&st.ring, listed), b, fault)?;
            roped.output(&mut cols, at, b, fault, &mut s.update)?;
            elem.enqueue_add(stream, &s.update, x, rows * e, &mut s.mid)?;

            let gain = cx.w.f32_buf(WHAT, &st.ffn_norm)?;
            elem.enqueue_rms_norm(stream, &s.mid, gain, eps, e, rows, &mut s.xn)?;
            ffn_rows(
                &cx.gqa(),
                &cx.k.ffn,
                &mut s.acts,
                (Act::SiluMul, scale),
                (l, &st.ffn),
                rows,
                &s.xn,
                &mut s.ffn,
                &mut s.update,
                cx.kit(&mut s.columns),
            )?;
            elem.enqueue_add(stream, &s.update, &s.mid, rows * e, x)?;
        }
        Ok(())
    }

    fn reset(&mut self, _gpu: &Gpu) -> Result<(), GpuError> {
        self.staged = Staged::None;
        self.base = None;
        Ok(())
    }

    fn starts_anywhere(&self) -> bool {
        true
    }

    fn cuts(&self) -> bool {
        true
    }

    /// The rings as they stand. Every slot is a position's by the owner's count, so the planes are the whole
    /// of it.
    fn mark(&self, gpu: &Gpu, last: Option<LayersMark>) -> Result<Option<LayersMark>, GpuError> {
        Ok(Some(LayersMark {
            planes: planes_to_host(gpu, &self.rings(), last)?,
            base: self.base,
            count: 0,
        }))
    }

    fn put(&mut self, gpu: &Gpu, mark: &LayersMark) -> Result<(), GpuError> {
        planes_to_card(gpu, &self.rings(), &mark.planes)?;
        self.staged = Staged::None;
        self.base = mark.base;
        Ok(())
    }

    /// No row moves: a slot is its position's, and the owner says how many a block reads.
    fn cut(&mut self, _n: usize) -> Result<(), GpuError> {
        self.staged = Staged::None;
        Ok(())
    }

    fn card_bytes(&self, _ctx: usize) -> u64 {
        self.held.iter().sum::<u64>() + self.ring_bytes().iter().sum::<u64>() + self.working_bytes()
    }
}

/// The f32 vector `name` of `split`, `n` values, as the one-row tensor the owner's norms take.
fn gain(gpu: &Gpu, split: &Split, name: &str, n: usize) -> Result<DeviceTensor<f32>, GpuError> {
    DeviceTensor::upload(gpu.stream(), &gguf_f32(split, name, &[n])?, 1, n)
}

/// A Markov table's bf16 bytes: a row an id, `rank` values each.
fn table<'a>(draft: &'a Split, name: &str, hp: &Hparams) -> Result<&'a [u8], GpuError> {
    gguf_tensor(draft, name, GgmlType::BF16, &[hp.markov_rank, hp.n_vocab])
}

/// [`table`] on the card, two values to a word, as the Markov loop reads it.
fn table_words(
    gpu: &Gpu,
    draft: &Split,
    name: &str,
    hp: &Hparams,
) -> Result<DeviceTensor<u32>, GpuError> {
    let bytes = table(draft, name, hp)?.as_chunks::<4>().0;
    let words: Vec<u32> = bytes.iter().map(|b| u32::from_le_bytes(*b)).collect();
    DeviceTensor::upload(gpu.stream(), &words, hp.n_vocab, hp.markov_rank / 2)
}

/// The confidence head on the host, over `markov_w1` where `draft` maps it.
fn confidence(draft: &Arc<Split>, hp: &Hparams) -> Result<MarkovConf, GpuError> {
    let w = gguf_f32(draft, &names::conf_proj(), &[hp.n_embd + hp.markov_rank, 1])?;
    let b = gguf_f32(draft, &names::conf_proj_b(), &[1])?;
    let head = ConfidenceHead::new(w, b[0], hp.markov_rank).map_err(planned)?;
    let table = EmbedTable::new(Arc::clone(draft), &names::markov_w1(), hp.markov_rank)?;
    Ok(MarkovConf::Host(head, table))
}

/// Open `draft`, a Ling 3.3 DSpark file, on `gpu`, another `Gpu` of the card `target` stands on: the draft's
/// keys and statement held to the file ([`file::check`]) and to the target ([`file::fit`]), the target's
/// `output` read in place where it stands, its `token_embd` read on the host from `target_file` for each
/// block's anchor and mask rows, and the owner over the stages, for proposals of at most [`WIDEST`] ids.
///
/// The draft's graphs hold the address of the target's `output`: the caller runs the draft only while the
/// target stands loaded. Load-time only.
///
/// # Errors
/// By name: a file that is not this draft or not this target's, a target on another card context, an
/// `output` with no in-place row kernel, and an importance collector attached to the process, whose entries
/// the draft's tensors would take the target's names in.
///
/// # Safety
/// The returned draft runs no call after `target`'s weights are moved, replaced or freed.
pub unsafe fn open<R: RouterEntry>(
    gpu: &Gpu,
    draft: &Arc<Split>,
    (target, target_file): (&GpuModel<Body<R>>, Arc<Split>),
) -> Result<LingDraft, GpuError> {
    if bloomery_gpu::imatrix::collector().is_some() {
        return Err(GpuError::state(
            WHAT,
            "a process with no importance collector: the draft's tensors carry the target's names",
        ));
    }
    if target.gpu().context().cu_ctx() != gpu.context().cu_ctx() {
        return Err(refuse(
            "the target's output is read in place on its card's context; the draft opened on another"
                .to_string(),
        ));
    }
    let hp = Hparams::read(draft).map_err(planned)?;
    file::check(draft, &hp).map_err(planned)?;
    let of = &target.body(WHAT)?.hp;
    file::fit(&hp, of).map_err(planned)?;
    let shape = file::shape(&hp);
    let (e, first) = (hp.n_embd, of.n_layer);
    let embed = EmbedTable::new(target_file, &token_embd(), e)?;
    let layers = LingLayers::load(gpu, draft, &hp, first, embed)?;
    let fc = FcWeights {
        fc: Q8Rows::from_gguf(gpu, draft, &names::fc(), e, hp.fc_in())?,
        norm: gain(gpu, draft, &names::enc_output_norm(), e)?,
        eps: hp.rms_eps,
    };
    // SAFETY: the caller runs the draft only while the target's weights stand allocated and in place, and
    // the check above holds `gpu` to their context.
    let projection = unsafe {
        TargetHead::in_place(
            target.weights(),
            (&output(), e),
            shape.first_row() + WIDEST,
            gpu.context(),
        )
    }?;
    let head = HeadWeights {
        norm: gain(gpu, draft, &names::output_norm(), e)?,
        eps: hp.rms_eps,
        source: HeadSource::Target(projection),
        tail: HeadTail::Markov(MarkovTail {
            markov_w1: table_words(gpu, draft, &names::markov_w1(), &hp)?,
            markov_w2: table_words(gpu, draft, &names::markov_w2(), &hp)?,
            to_target: None,
            conf: Some(confidence(draft, &hp)?),
        }),
    };
    DsparkBody::new_proposing(gpu, &shape, layers, fc, head, EmbedSource::Target, WIDEST)
}

/// The buffers `body`'s load allocated, counted from the buffers themselves: the stages' weights, the
/// owner's, the rings and every working buffer. The captured graphs are not buffers.
#[must_use]
pub fn held(body: &LingDraft) -> DraftHeld {
    body.layers().held(&body.own_held())
}
