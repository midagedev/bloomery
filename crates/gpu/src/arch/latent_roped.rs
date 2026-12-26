//! Latent attention whose cached row is a roped part of the key beside the latent (the DeepSeek-V2 rule
//! with its up-projections absorbed), over the rows a family's lists name: the halves around a family's
//! own indexer, for a step's row and a prompt batch's rows alike ([`SiteRows`]).
//!
//! - [`RopedCx::project`]: the normed input's query and key projections, the normed query latent and its
//!   heads, with the family's own sites over the same two inputs;
//! - [`RopedCx::cached`]: the cached rows alone, of rows that take no query;
//! - [`RopedCx::append`]: each row's cached row, the latent normed and stored in the plan's form and the
//!   roped values turned, at the row's position;
//! - [`RopedCx::attend`]: each head's roped values beside its others absorbed into the latent, one softmax
//!   over the rows the row's list names, each head's latent output opened to its values;
//! - [`RopedCx::output`]: a gate of one value a head where the layer has one, and the output projection.
//!
//! A head's K of `attn_k_b` and `attn_v_b` is read as Q8_0 planes, or, the values', as a stack of the
//! heads ([`HeadUp`]). Every launch takes its rows in the order of their positions. A batch whose rows'
//! lists name rows at or below their own may be cut into runs; one whose lists name rows after their own
//! (a block draft's) appends every row before it attends any.

use crate::arch::hybrid::Site;
use crate::arch::site_rows::{SiteOut, SiteRows};
use crate::flash::{
    FlashGeom, FlashKernels, FlashMergeSelArgs, FlashSelArgs, partials_ms_len, partials_v_len,
};
use crate::fused::FusedKernels;
use crate::head_up::{HeadCols, HeadUp, HeadUpKernels};
use crate::heads_gemm::{HeadRowsCopy, HeadRowsKernels};
use crate::linear::out_gate::{OutGateArgs, OutGateKernels};
use crate::q8f32::Q8_0GemvHeadsMcolArgs;
use crate::site::{SiteTy, vector};
use crate::tensor::{DeviceTensor, Window, WindowMut};
use crate::weights::Weights;
use crate::{FaultSink, Gpu, GpuError};
use ::model::arch::kv_quant::KvSideFmt;
use ::model::arch::models::OutGate;
use ::model::placement::kernels::heads::k_b;
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;

/// Rows one attention launch reads: the partials' rows.
pub const ATTN_ROWS: usize = 8;

/// The widths every launch takes, read once.
#[derive(Clone, Copy, Debug)]
pub struct RopedDims {
    pub hidden: usize,
    pub heads: usize,
    pub q_lora: usize,
    /// A query head's whole width, its roped values the last `rope` of it.
    pub head_k: usize,
    pub head_v: usize,
    pub latent: usize,
    pub rope: usize,
    /// The form the cached latent is stored in.
    pub kv: KvSideFmt,
    pub eps: f32,
    /// The cells of a row's list.
    pub listed: usize,
}

impl RopedDims {
    /// The values of the projected cached row, the latent before the roped ones.
    #[must_use]
    pub const fn row(&self) -> usize {
        self.latent + self.rope
    }

    /// The u16 values of a cached row: the roped values in f16, then the latent in [`RopedDims::kv`].
    /// `None` where the latent is not whole blocks of the form.
    #[must_use]
    pub fn kv_row(&self) -> Option<usize> {
        Some(self.rope + self.kv.packed_row_u16s(self.latent)?)
    }
}

/// The file's names of a layer's tensors.
pub struct RopedNames {
    pub attn_norm: String,
    pub q_a: String,
    pub q_a_norm: String,
    pub q_b: String,
    pub kv_a: String,
    pub kv_a_norm: String,
    pub k_b: String,
    pub v_b: String,
    pub out: String,
    /// The projection of the gate of one value a head, on a family that has one.
    pub gate: Option<String>,
}

/// A layer's typed projections and the names of its gains.
pub struct RopedSites {
    pub attn_norm: String,
    pub q_a: Site,
    pub q_a_norm: String,
    pub q_b: Site,
    pub kv_a: Site,
    pub kv_a_norm: String,
    pub k_b: HeadUp,
    pub v_b: HeadUp,
    pub out: Site,
    pub gate: Option<Site>,
}

impl RopedSites {
    /// The sites `n` names at `d`'s widths, each type read from `file`'s header and checked against the
    /// resident weight; refusals name `what`. Load-time only.
    pub fn load(
        what: &'static str,
        (file, w): (&Split, &Weights),
        n: RopedNames,
        d: &RopedDims,
    ) -> Result<RopedSites, GpuError> {
        let site = |name: String, rows: usize, k: usize| {
            Site::of_file((file, w), what, name, (rows, k), SiteTy::ALL)
        };
        let gain = |name: String, len: usize| vector(w, what, name, len);
        let ty = |name: &str| {
            file.find(name)
                .map(|(_, t)| t.ty)
                .ok_or_else(|| GpuError::shape(what, format!("{name} is not in the model file")))
        };
        let refuse = |e: String| GpuError::shape(what, e);
        let (values, plain) = (d.heads * d.head_v, d.head_k - d.rope);
        let k_b = {
            let ty = ty(&n.k_b)?;
            k_b(&n.k_b, ty).map_err(refuse)?;
            HeadUp::of(w, n.k_b, ty, (d.heads * d.latent, plain))?
        };
        let v_b = {
            let ty = ty(&n.v_b)?;
            HeadUp::of(w, n.v_b, ty, (values, d.latent))?
        };
        Ok(RopedSites {
            attn_norm: gain(n.attn_norm, d.hidden)?,
            q_a: site(n.q_a, d.q_lora, d.hidden)?,
            q_a_norm: gain(n.q_a_norm, d.q_lora)?,
            q_b: site(n.q_b, d.heads * d.head_k, d.q_lora)?,
            kv_a: site(n.kv_a, d.row(), d.hidden)?,
            kv_a_norm: gain(n.kv_a_norm, d.latent)?,
            k_b,
            v_b,
            out: site(n.out, d.hidden, values)?,
            gate: n.gate.map(|g| site(g, d.heads, d.hidden)).transpose()?,
        })
    }

    /// Every site the layer launches, for the load's activation forms.
    pub fn sites(&self) -> impl Iterator<Item = &Site> + Clone {
        [&self.q_a, &self.q_b, &self.kv_a, &self.out]
            .into_iter()
            .chain(&self.gate)
    }

    /// Whether the values are read off a stack of the heads, which takes columns of its own.
    #[must_use]
    pub fn stacks(&self) -> bool {
        matches!(self.v_b, HeadUp::Sel(_))
    }
}

/// The kernels the launches here run beyond the `Gpu`'s own.
pub struct RopedKernels {
    pub fused: FusedKernels,
    flash: FlashKernels,
    copy: HeadRowsKernels,
    gate: OutGateKernels,
    /// Loaded where a layer reads its values off a stack of the heads.
    up: Option<HeadUpKernels>,
}

impl RopedKernels {
    /// Load-time only. `stacks`: some layer's [`RopedSites::stacks`].
    pub fn load(gpu: &Gpu, stacks: bool) -> Result<RopedKernels, GpuError> {
        let ctx = gpu.context();
        Ok(RopedKernels {
            fused: FusedKernels::load(ctx)?,
            flash: FlashKernels::load(ctx)?,
            copy: HeadRowsKernels::load(ctx)?,
            gate: OutGateKernels::load(ctx)?,
            up: stacks.then(|| HeadUpKernels::load(gpu)).transpose()?,
        })
    }

    /// The strided copy of runs of rows, for a family's launches beside these.
    #[must_use]
    pub fn copy(&self) -> &HeadRowsKernels {
        &self.copy
    }
}

/// The rows between the launches, of up to the rows they were made for, and one attention launch's.
pub struct RopedRows {
    pub xn: DeviceBuffer<f32>,
    qa: DeviceBuffer<f32>,
    pub qr: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    q_rope: DeviceBuffer<f32>,
    /// The flash rows, `[roped | absorbed]` a head.
    q_cur: DeviceBuffer<f32>,
    kv_a: DeviceBuffer<f32>,
    kv_s: DeviceBuffer<f32>,
    kvr: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    values: DeviceBuffer<f32>,
    gated: DeviceBuffer<f32>,
    att: DeviceBuffer<f32>,
    cols: Option<HeadCols>,
    part_v: DeviceBuffer<f32>,
    part_ms: DeviceBuffer<f32>,
}

impl RopedRows {
    /// The f32 values a row takes across the buffers: what a plan counts, times 4 bytes and the rows.
    #[must_use]
    pub const fn values(d: &RopedDims) -> usize {
        d.hidden
            + 2 * d.q_lora
            + 2 * d.heads * d.head_k
            + d.heads * d.row()
            + 3 * d.row()
            + d.heads
            + 2 * d.heads * d.head_v
    }

    /// The buffers of up to `rows` rows. Load-time only.
    pub fn new(
        stream: &CudaStream,
        d: &RopedDims,
        rows: usize,
        stacks: bool,
    ) -> Result<RopedRows, GpuError> {
        let launch = ATTN_ROWS.min(rows);
        let z = |n: usize| DeviceBuffer::zeroed(stream, rows * n);
        let q_rows = launch * d.heads;
        Ok(RopedRows {
            xn: z(d.hidden)?,
            qa: z(d.q_lora)?,
            qr: z(d.q_lora)?,
            q: z(d.heads * d.head_k)?,
            q_rope: z(d.heads * d.head_k)?,
            q_cur: z(d.heads * d.row())?,
            kv_a: z(d.row())?,
            kv_s: z(d.row())?,
            kvr: z(d.row())?,
            gate: z(d.heads)?,
            values: z(d.heads * d.head_v)?,
            gated: z(d.heads * d.head_v)?,
            att: DeviceBuffer::zeroed(stream, q_rows * d.latent)?,
            cols: stacks
                .then(|| HeadCols::new(stream, (launch, d.heads, d.latent)))
                .transpose()?,
            part_v: DeviceBuffer::zeroed(stream, partials_v_len(q_rows, d.listed))?,
            part_ms: DeviceBuffer::zeroed(stream, partials_ms_len(q_rows, d.listed))?,
        })
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        [
            &self.xn,
            &self.qa,
            &self.qr,
            &self.q,
            &self.q_rope,
            &self.q_cur,
            &self.kv_a,
            &self.kv_s,
            &self.kvr,
            &self.gate,
            &self.values,
            &self.gated,
            &self.att,
            &self.part_v,
            &self.part_ms,
        ]
        .into_iter()
        .map(DeviceBuffer::num_bytes)
        .sum::<usize>()
            + self.cols.as_ref().map_or(0, HeadCols::device_bytes)
    }
}

/// The rows a launch attends: row `t`'s are `list[t · stride ..]`, the first `counts[t]` of them.
#[derive(Clone, Copy)]
pub struct Listed<'a> {
    pub list: &'a DeviceBuffer<u32>,
    pub counts: &'a DeviceBuffer<u32>,
    pub stride: usize,
}

/// What the launches of one layer are made with.
pub struct RopedCx<'a> {
    pub what: &'static str,
    pub gpu: &'a Gpu,
    pub w: &'a Weights,
    pub k: &'a RopedKernels,
    pub d: &'a RopedDims,
}

impl RopedCx<'_> {
    /// Run the layer's projections of the rows `x`: from the normed input the query latent, the cached
    /// row and the gate, with `input` the family's own sites of it, and from the normed query latent the
    /// heads' queries, with `query` the family's own of it.
    pub fn project(
        &self,
        rows: &mut impl SiteRows,
        (a, l, m): (&RopedSites, usize, usize),
        x: &DeviceBuffer<f32>,
        b: &mut RopedRows,
        (input, query): (Vec<SiteOut<'_, '_>>, Vec<SiteOut<'_, '_>>),
    ) -> Result<(), GpuError> {
        let d = self.d;
        let mut outs: Vec<SiteOut<'_, '_>> = vec![
            (&a.q_a, d.q_lora, &mut b.qa),
            (&a.kv_a, d.row(), &mut b.kv_a),
        ];
        if let Some(g) = &a.gate {
            outs.push((g, d.heads, &mut b.gate));
        }
        outs.extend(input);
        rows.normed((l, m), x, &a.attn_norm, &mut b.xn, &mut outs)?;
        let mut outs: Vec<SiteOut<'_, '_>> = vec![(&a.q_b, d.heads * d.head_k, &mut b.q)];
        outs.extend(query);
        rows.normed((l, m), &b.qa, &a.q_a_norm, &mut b.qr, &mut outs)
    }

    /// The cached rows alone of the rows `x`, for [`RopedCx::append`], with no norm of the layer's before
    /// the projection: a block draft's context, whose rows are normed once for all its layers.
    pub fn cached(
        &self,
        rows: &mut impl SiteRows,
        (a, l, m): (&RopedSites, usize, usize),
        x: &DeviceBuffer<f32>,
        b: &mut RopedRows,
    ) -> Result<(), GpuError> {
        rows.project((l, m), x, &mut [(&a.kv_a, self.d.row(), &mut b.kv_a)])
    }

    /// Each row's cached row at its position `pos`, turned by its row of `cs`.
    pub fn append(
        &self,
        (a, m): (&RopedSites, usize),
        (pos, cs): (&DeviceBuffer<u32>, &DeviceBuffer<f32>),
        b: &mut RopedRows,
        fault: FaultSink,
        cache: &mut DeviceTensor<u16>,
    ) -> Result<(), GpuError> {
        let d = self.d;
        self.k.fused.enqueue_kv_norm_rope_append_fmt(
            self.gpu.stream(),
            &b.kv_a,
            self.w.f32_buf(self.what, &a.kv_a_norm)?,
            cs,
            pos,
            d.eps,
            d.latent,
            d.rope,
            m,
            &mut b.kv_s,
            &mut b.kvr,
            cache,
            fault,
            d.kv,
        )
    }

    /// Each row's heads over the cached rows `at` names, their values left for [`RopedCx::output`].
    pub fn attend(
        &self,
        (a, l, m): (&RopedSites, usize, usize),
        cs: &DeviceBuffer<f32>,
        (cache, at): (&DeviceTensor<u16>, Listed<'_>),
        b: &mut RopedRows,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.absorb((a, m), cs, b)?;
        for t in (0..m).step_by(ATTN_ROWS) {
            let n = ATTN_ROWS.min(m - t);
            self.flash((t, n), (cache, at), b, fault)?;
            self.open((a, l), (t, n), b, fault)?;
        }
        Ok(())
    }

    /// The flash rows: each head's roped values turned, and its others absorbed into the latent.
    fn absorb(
        &self,
        (a, m): (&RopedSites, usize),
        cs: &DeviceBuffer<f32>,
        b: &mut RopedRows,
    ) -> Result<(), GpuError> {
        let (stream, d) = (self.gpu.stream(), self.d);
        let (queries, row) = (d.heads * d.head_k, d.row());
        let vectors = (queries / d.rope) as u32;
        self.gpu
            .elem()
            .enqueue_rope(stream, &b.q, cs, d.rope, vectors, m, &mut b.q_rope)?;
        self.per_head(
            &a.k_b,
            m,
            HeadWindows {
                x: &b.q,
                x_head: d.head_k,
                rows: d.latent,
                y_head: row,
                y_off: d.rope,
            },
            &mut b.q_cur,
        )?;
        self.k.copy.enqueue_copy(
            stream,
            HeadRowsCopy {
                x: &b.q_rope,
                x_stride: d.head_k,
                x_off: d.head_k - d.rope,
                width: d.rope,
                rows: m * d.heads,
                y_stride: row,
                y_off: 0,
                y: &mut b.q_cur,
            },
        )
    }

    /// The softmax of rows `t .. t + n` over their lists' rows of `cache`, into the launch's `att`.
    fn flash(
        &self,
        (t, n): (usize, usize),
        (cache, at): (&DeviceTensor<u16>, Listed<'_>),
        b: &mut RopedRows,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let (stream, d) = (self.gpu.stream(), self.d);
        let row = d.heads * d.row();
        let q = part(&b.q_cur, t * row, n * row)?;
        let list = part(at.list, t * at.stride, n * at.stride)?;
        let counts = part(at.counts, t, n)?;
        self.k.flash.enqueue_flash_latent_mma_sel_fmt(
            stream,
            FlashSelArgs {
                q: &q,
                kv: cache,
                list: &list,
                counts: &counts,
                stride: at.stride,
                kq_scale: 1.0 / (d.head_k as f32).sqrt(),
                geom: FlashGeom {
                    tokens: n,
                    heads: d.heads,
                    rope_dims: d.rope,
                    latent_dims: d.latent,
                },
                part_v: &mut b.part_v,
                part_ms: &mut b.part_ms,
                fault,
            },
            d.kv,
        )?;
        self.k.flash.enqueue_flash_merge_sel(
            stream,
            FlashMergeSelArgs {
                counts: &counts,
                stride: at.stride,
                tokens: n,
                heads: d.heads,
                latent_dims: d.latent,
                part_v: &b.part_v,
                part_ms: &b.part_ms,
                y: &mut b.att,
            },
        )
    }

    /// The latent outputs of rows `t .. t + n` opened to their heads' values.
    fn open(
        &self,
        (a, l): (&RopedSites, usize),
        (t, n): (usize, usize),
        b: &mut RopedRows,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let d = self.d;
        let values = d.heads * d.head_v;
        let mut y = part_mut(&mut b.values, t * values, n * values)?;
        if let HeadUp::Sel(stack) = &a.v_b {
            let (Some(up), Some(cols)) = (&self.k.up, b.cols.as_mut()) else {
                return Err(GpuError::state(
                    self.what,
                    "the kernels and columns of a value projection read as a stack",
                ));
            };
            let x = (&b.att, n, d.head_v, l);
            return up.enqueue(self.gpu, (self.w, stack), cols, x, fault, &mut y);
        }
        self.per_head(
            &a.v_b,
            n,
            HeadWindows {
                x: &b.att,
                x_head: d.latent,
                rows: d.head_v,
                y_head: d.head_v,
                y_off: 0,
            },
            &mut y,
        )
    }

    /// `m` rows of heads through a per-head matrix that is no stack.
    fn per_head(
        &self,
        site: &HeadUp,
        m: usize,
        v: HeadWindows<'_>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (stream, heads) = (self.gpu.stream(), self.d.heads);
        let (x_col, y_col) = (heads * v.x_head, heads * v.y_head);
        let name = match site {
            HeadUp::Planes(name) => name,
            HeadUp::Sel(_) => {
                return Err(GpuError::state(
                    self.what,
                    "a key projection read as planes",
                ));
            }
        };
        let (qs, d) = self.w.q8_planes(self.what, name)?;
        for t in (0..m).step_by(ATTN_ROWS) {
            let n = ATTN_ROWS.min(m - t);
            let x = part(v.x, t * x_col, n * x_col)?;
            let mut y = part_mut(y, t * y_col, n * y_col)?;
            self.gpu.q8f32().enqueue_q8_0_gemv_heads_mcol(
                stream,
                Q8_0GemvHeadsMcolArgs {
                    qs,
                    d,
                    x: &x,
                    rows_per_head: v.rows,
                    x_head_stride: v.x_head,
                    y_head_stride: v.y_head,
                    y_off: v.y_off,
                    m: n,
                    x_col_stride: x_col,
                    y_col_stride: y_col,
                    y: &mut y,
                },
            )?;
        }
        Ok(())
    }

    /// The rows' values under the layer's gate, projected to its output.
    pub fn output(
        &self,
        rows: &mut impl SiteRows,
        (a, l, m): (&RopedSites, usize, usize),
        b: &mut RopedRows,
        fault: FaultSink,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let d = self.d;
        let values = if a.gate.is_some() {
            self.k.gate.enqueue_out_gate_head(
                self.gpu.stream(),
                OutGateArgs {
                    kind: OutGate::ProjHead,
                    attn: &b.values,
                    gate: &b.gate,
                    n_head: d.heads,
                    m,
                    fault,
                    y: &mut b.gated,
                },
                d.head_v,
            )?;
            &b.gated
        } else {
            &b.values
        };
        rows.project((l, m), values, &mut [(&a.out, d.hidden, out)])
    }
}

/// A per-head launch's windows: head `h` of a row reads its K from `x[h · x_head ..]` and writes
/// `rows` to `y[h · y_head + y_off ..]`.
struct HeadWindows<'a> {
    x: &'a DeviceBuffer<f32>,
    x_head: usize,
    rows: usize,
    y_head: usize,
    y_off: usize,
}

/// `len` values of `buf` from value `off`.
fn part<T>(buf: &DeviceBuffer<T>, off: usize, len: usize) -> Result<Window<'_, T>, GpuError> {
    Window::of(buf, off * size_of::<T>(), len)
}

/// [`part`], to write.
fn part_mut<T>(
    buf: &mut DeviceBuffer<T>,
    off: usize,
    len: usize,
) -> Result<WindowMut<'_, T>, GpuError> {
    WindowMut::of_mut(buf, off * size_of::<T>(), len)
}
