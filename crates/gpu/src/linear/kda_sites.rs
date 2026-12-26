//! A KDA layer's projections as typed sites, for a family whose layers launch through
//! [`GqaCx`] ([`KdaSites`]): the mixer ([`crate::linear::mixer_kda`]) over the weights the file
//! names, each through the launch its type selects. Kimi K3 and Ling 3.3 run it.
//!
//! What a family gives is its names ([`KdaNames`]) and with them the two facts its file decides:
//! - the rank of the forget and of the gate projection ([`Rank`]). A full-rank one is one site from
//!   the normed row to the inner width: the forget one writes the decay's raw rows `f`, the gate
//!   one the gate rows `z`, and the half beside it is never written. A low-rank one is a pair: the
//!   first from the normed row, the second on the first's rows. Kimi K3's file has a full-rank
//!   gate and a low-rank forget pair, Ling 3.3's both full-rank;
//! - the sign its `ssm_a` holds ([`RateSign`]). The kernels read `−exp(A_log)`; a file of the other
//!   sign is negated into a derived weight at load ([`derive`]), and a file whose values have not
//!   the sign its family names is refused by the tensor's name, whichever it is.
//!
//! q, k, v and every site that reads the normed row share one q8_1 form of it where their types
//! read one. [`step`] runs one row of the layer, [`rows`] a pass of up to [`PASS_ROWS`]: each row
//! the step's bits, the K-quant sites through one q8_1 form of the rows (q, k and v stacked
//! row-major in the pass's stage and laid into the joined rows by one copy), a site with no
//! m-column launch on each row's window. The three conv tap sets are joined in q, k, v order at
//! load ([`derive`]).

use crate::arch::hybrid::{Acts, GqaCx, Site};
use crate::arch::rows_kit::{RowsKit, collect_rows, has_columns, kgemv_rows, order, project_rows};
use crate::dspark::dense::gguf_f32;
use crate::linear::LinearKernels;
use crate::linear::mixer_kda::{self, KdaBufs, KdaDims, KdaIn, KdaProj, KdaState, KdaVecs};
use crate::linear::{CONV_TAPS, HEAD, LinearShape, PASS_ROWS};
use crate::site::{self, Form, Order, SiteTy};
use crate::tensor::{DeviceTensor, WindowMut};
use crate::weights::{DevWeight, Weights};
use crate::{Gpu, GpuError};
use cuda_core::{CudaStream, DeviceBuffer};
use gguf::Split;
use model::arch::kda::RateSign;

/// A projection from the hidden width to the inner one, as the file factors it.
#[derive(Clone, Debug)]
pub enum Rank<T> {
    /// One matrix.
    Full(T),
    /// A pair: down to one width, then up from it.
    Low([T; 2]),
}

impl<T> Rank<T> {
    /// The matrices, the one that reads the normed row first.
    fn parts(&self) -> &[T] {
        match self {
            Rank::Full(t) => std::slice::from_ref(t),
            Rank::Low(pair) => pair,
        }
    }

    /// The matrix that reads the normed row.
    fn first(&self) -> &T {
        match self {
            Rank::Full(t) | Rank::Low([t, _]) => t,
        }
    }
}

/// The file's names of layer `l`'s KDA tensors, and how it holds two of them.
#[derive(Clone, Debug)]
pub struct KdaNames {
    /// The layer they are, for the names of the derived weights.
    pub layer: usize,
    pub norm: String,
    pub qkv: [String; 3],
    pub conv: [String; 3],
    pub forget: Rank<String>,
    pub gate: Rank<String>,
    pub beta: String,
    pub dt_bias: String,
    pub a: String,
    pub sign: RateSign,
    pub gate_norm: String,
    pub out: String,
}

impl KdaNames {
    /// The joined conv taps of q, k and v, in the conv's channel order: the one weight the mixer's
    /// conv reads.
    fn conv_joined(&self) -> String {
        format!("derived.blk.{}.ssm_conv1d_qkv", self.layer)
    }

    /// The rates the mixer reads: the file's own tensor, or the one [`derive`] negated.
    fn rates(&self) -> String {
        match self.sign {
            RateSign::Negative => self.a.clone(),
            RateSign::Positive => format!("derived.blk.{}.ssm_a", self.layer),
        }
    }
}

/// Make the weights the layer's launches read that its file does not hold: the three conv tap sets
/// joined into the one vector the mixer reads, and the decay's rates `−exp(A_log)` of `heads` value
/// heads when the file holds the other sign. Every value of `ssm_a` is checked against
/// [`KdaNames::sign`], either way; a refusal names `what`. Load-time only; a body calls it for
/// every KDA layer before [`KdaSites::load`].
///
/// # Errors
///
/// The tensor's name when `ssm_a` is missing, not `heads` f32 (a vector of them, or one column of rows of
/// one value, as `bailingmoe3` files hold it), or not of the family's sign.
pub fn derive(
    what: &'static str,
    (stream, file): (&CudaStream, &Split),
    w: &mut Weights,
    n: &KdaNames,
    heads: usize,
) -> Result<(), GpuError> {
    let column = file
        .find(&n.a)
        .is_some_and(|(_, t)| t.dims == [1, heads as u64]);
    let held = if column {
        gguf_f32(file, &n.a, &[1, heads])?
    } else {
        gguf_f32(file, &n.a, &[heads])?
    };
    let rates = n
        .sign
        .rates(&n.a, &held)
        .map_err(|e| GpuError::plan(what, e))?;
    if n.sign == RateSign::Positive {
        let w32 = DeviceTensor::upload(stream, &rates, 1, heads)?;
        w.insert_derived(n.rates(), DevWeight::F32 { w: w32, k: heads })?;
    }
    w.join_rows(
        stream,
        &n.conv.each_ref().map(String::as_str),
        n.conv_joined(),
    )
}

/// One KDA layer's typed projections and the names of its f32 vectors.
pub struct KdaSites {
    /// q, k and v, written into the joined rows' three windows.
    qkv: [Site; 3],
    /// The output gate's projection.
    g: Rank<Site>,
    beta: Site,
    /// The forget projection.
    f: Rank<Site>,
    out: Site,
    /// The layer's norm, the joined conv taps, dt bias, the decay's rates, the gate norm.
    vecs: [String; 5],
}

impl KdaSites {
    /// The sites `n` names at `d`'s widths, each type read from `file`'s header, one of `types`, and
    /// checked against the resident weight, and its vectors checked by length; refusals name
    /// `what`. A low-rank pair's inner width is one head's. Load-time only, after [`derive`].
    pub fn load(
        what: &'static str,
        (file, w): (&Split, &Weights),
        n: &KdaNames,
        d: &KdaDims,
        types: &'static [SiteTy],
    ) -> Result<KdaSites, GpuError> {
        let embd = d.embd;
        let lin = d.shape;
        let (qk, v) = (lin.n_k * HEAD, lin.n_v * HEAD);
        let typed = |name: &String, shape: (usize, usize)| {
            Site::of_file((file, w), what, name.clone(), shape, types)
        };
        let inner = |r: &Rank<String>| -> Result<Rank<Site>, GpuError> {
            Ok(match r {
                Rank::Full(t) => Rank::Full(typed(t, (v, embd))?),
                Rank::Low([a, b]) => Rank::Low([typed(a, (HEAD, embd))?, typed(b, (v, HEAD))?]),
            })
        };
        let vector = |name: String, len: usize| site::vector(w, what, name, len);
        let [q, k, val] = &n.qkv;
        Ok(KdaSites {
            qkv: [
                typed(q, (qk, embd))?,
                typed(k, (qk, embd))?,
                typed(val, (v, embd))?,
            ],
            g: inner(&n.gate)?,
            beta: typed(&n.beta, (lin.n_v, embd))?,
            f: inner(&n.forget)?,
            out: typed(&n.out, (embd, v))?,
            vecs: [
                vector(n.norm.clone(), embd)?,
                vector(n.conv_joined(), lin.channels() * CONV_TAPS)?,
                vector(n.dt_bias.clone(), v)?,
                vector(n.rates(), lin.n_v)?,
                vector(n.gate_norm.clone(), HEAD)?,
            ],
        })
    }

    /// Every site the layer launches, for the load's [`Acts::new`].
    pub fn sites(&self) -> impl Iterator<Item = &Site> {
        self.qkv
            .iter()
            .chain(self.g.parts())
            .chain([&self.beta])
            .chain(self.f.parts())
            .chain([&self.out])
    }

    /// The sites that read the normed row, with where each one's outputs land and how many they
    /// are: q, k and v, the gate's, β's, the forget projection's.
    fn inputs(&self, shape: LinearShape) -> [(&Site, To, usize); 6] {
        let (qk, v) = (shape.n_k * HEAD, shape.n_v * HEAD);
        let [q, k, val] = &self.qkv;
        let inner = |r: &Rank<Site>, full: To, half: To| match r {
            Rank::Full(_) => (full, v),
            Rank::Low(_) => (half, HEAD),
        };
        let (g_to, g_rows) = inner(&self.g, To::Gate, To::GateHalf);
        let (f_to, f_rows) = inner(&self.f, To::Forget, To::ForgetHalf);
        [
            (q, To::Joined(0), qk),
            (k, To::Joined(qk), qk),
            (val, To::Joined(2 * qk), v),
            (self.g.first(), g_to, g_rows),
            (&self.beta, To::Beta, shape.n_v),
            (self.f.first(), f_to, f_rows),
        ]
    }

    /// The layer's resident f32 vectors, as the mixer reads them; a refusal names `what`.
    fn vecs<'w>(&self, what: &'static str, w: &'w Weights) -> Result<KdaVecs<'w>, GpuError> {
        let [norm, conv, dt_bias, a, gate_norm] = &self.vecs;
        Ok(KdaVecs {
            norm: w.f32_buf(what, norm)?,
            conv: w.f32_buf(what, conv)?,
            dt_bias: w.f32_buf(what, dt_bias)?,
            a: w.f32_buf(what, a)?,
            gate_norm: w.f32_buf(what, gate_norm)?,
        })
    }
}

/// The step's projections of one delta layer: its sites, the activation forms they read and the
/// launch context.
struct Step<'a> {
    cx: &'a GqaCx<'a>,
    sites: &'a KdaSites,
    shape: LinearShape,
    acts: &'a mut Acts,
}

/// Where an input site's rows land.
#[derive(Clone, Copy)]
enum To {
    /// The joined rows from channel `.0`.
    Joined(usize),
    /// The gate's rows `z`: a full-rank gate.
    Gate,
    /// The gate's first half.
    GateHalf,
    /// β's raw rows.
    Beta,
    /// The decay's raw rows `f`: a full-rank forget projection.
    Forget,
    /// The forget projection's first half.
    ForgetHalf,
}

/// The window of `y` an input site of `rows` outputs writes at a step.
fn window<'b>(y: &'b mut KdaIn<'_>, to: To, rows: usize) -> Result<WindowMut<'b, f32>, GpuError> {
    if let To::Joined(at) = to {
        return WindowMut::of_mut(&mut *y.qkv, 4 * at, rows);
    }
    let whole = rows_of(y, to)?;
    let len = whole.len();
    WindowMut::of_mut(whole, 0, len)
}

/// The buffer of `y` an input site past q, k and v writes token-major.
fn rows_of<'b>(y: &'b mut KdaIn<'_>, to: To) -> Result<&'b mut DeviceBuffer<f32>, GpuError> {
    match to {
        To::Joined(_) => Err(GpuError::state(
            "kda_sites",
            "a joined row is a window of the pass's channels, not a buffer",
        )),
        To::Gate => Ok(&mut *y.z),
        To::GateHalf => Ok(&mut *y.ga),
        To::Beta => Ok(&mut *y.beta_raw),
        To::Forget => Ok(&mut *y.f),
        To::ForgetHalf => Ok(&mut *y.fa),
    }
}

impl KdaProj for Step<'_> {
    /// The sites that read the normed row ([`KdaSites::inputs`]), the K-quant ones through one q8_1
    /// form of it and the others each through its own, then the second half of each low-rank pair.
    /// A full-rank projection writes `f` or `z` itself, and its `fa` or `ga` is not written.
    fn input(
        &mut self,
        gpu: &Gpu,
        l: usize,
        m: usize,
        xn: &DeviceBuffer<f32>,
        mut y: KdaIn<'_>,
    ) -> Result<(), GpuError> {
        let (cx, s) = (self.cx, self.sites);
        if m != 1 {
            return Err(GpuError::shape(
                cx.what,
                format!("layer {l}: {m} rows through the step's gemvs"),
            ));
        }
        let input = s.inputs(self.shape);
        let q8 = |t: &Site| t.ty().reads() == Form::Q8x128;
        if input.iter().any(|(t, ..)| q8(t)) {
            let act = self.acts.q8_1_at(cx.what, cx.hidden, 1)?;
            gpu.enqueue_quantize_q8_1_layer(xn, act, l)?;
            for &(t, to, rows) in input.iter().filter(|(t, ..)| q8(t)) {
                let mut win = window(&mut y, to, rows)?;
                collect_rows(cx, t, xn, 1)?;
                t.kgemv(cx, act, l, &mut win)?;
            }
        }
        for &(t, to, rows) in input.iter().filter(|(t, ..)| !q8(t)) {
            let mut win = window(&mut y, to, rows)?;
            t.project(cx, self.acts, l, xn, &mut win)?;
        }
        if let Rank::Low([_, f_b]) = &s.f {
            f_b.project(cx, self.acts, l, y.fa, y.f)?;
        }
        if let Rank::Low([_, g_b]) = &s.g {
            g_b.project(cx, self.acts, l, y.ga, y.z)?;
        }
        Ok(())
    }

    /// `out = o_proj · gated`: the site quantizes `gated` into its own form.
    fn output(
        &mut self,
        _gpu: &Gpu,
        l: usize,
        m: usize,
        gated: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        if m != 1 {
            return Err(GpuError::shape(
                self.cx.what,
                format!("layer {l}: {m} rows"),
            ));
        }
        self.sites.out.project(self.cx, self.acts, l, gated, out)
    }
}

/// Enqueue delta layer `l` at one row: `bufs.x` the layer's input (the mixed row, before the
/// layer's norm), `bufs.out` the update the layer hands back, the store `st` read and written in
/// place. `d` are the layer's widths and rule.
pub fn step(
    cx: &GqaCx<'_>,
    k: &LinearKernels,
    acts: &mut Acts,
    sites: &KdaSites,
    (l, d): (usize, &KdaDims),
    st: KdaState<'_>,
    bufs: KdaBufs<'_>,
) -> Result<(), GpuError> {
    let gpu = cx.gpu;
    let vecs = sites.vecs(cx.what, cx.w)?;
    let mut proj = Step {
        cx,
        sites,
        shape: d.shape,
        acts,
    };
    mixer_kda::enqueue(gpu, gpu.stream(), k, &mut proj, (l, 1, d), &vecs, st, bufs)
}

/// A pass's projections of one delta layer over 2 to [`PASS_ROWS`] rows: the step's sites, forms
/// and context, and the pass's kit.
struct Rows<'a, 'k> {
    cx: &'a GqaCx<'a>,
    sites: &'a KdaSites,
    shape: LinearShape,
    acts: &'a mut Acts,
    kit: &'a mut RowsKit<'k>,
}

impl KdaProj for Rows<'_, '_> {
    /// [`Step::input`]'s projections over the pass's `m` rows: the K-quant sites through one
    /// q8_1 form of the normed rows, q, k and v stacked row-major in the stage and laid into the
    /// joined rows by one copy, the other sites each token-major ([`project_rows`]), then the
    /// second half of each low-rank pair. A q, k or v that is not an m-column row-major K-quant is
    /// refused by name.
    fn input(
        &mut self,
        gpu: &Gpu,
        l: usize,
        m: usize,
        xn: &DeviceBuffer<f32>,
        mut y: KdaIn<'_>,
    ) -> Result<(), GpuError> {
        let (cx, s, shape) = (self.cx, self.sites, self.shape);
        let (qk, v) = (shape.n_k * HEAD, shape.n_v * HEAD);
        let joined = [(&s.qkv[0], qk), (&s.qkv[1], qk), (&s.qkv[2], v)];
        if let Some((t, _)) = joined
            .iter()
            .find(|(t, _)| order(t) != Some(Order::RowMajor) || !has_columns(t))
        {
            return Err(GpuError::shape(
                cx.what,
                format!(
                    "layer {l}: a pass of {m} rows stacks q, k and v as row-major K-quants with an \
                     m-column launch; {} is {} at {} values a row",
                    t.name(),
                    t.ty(),
                    t.k()
                ),
            ));
        }
        let input = s.inputs(shape);
        let rest = &input[3..];
        let shared = |t: &Site| t.ty().reads() == Form::Q8x128 && has_columns(t);
        {
            let act = self.acts.q8_1_at(cx.what, cx.hidden, m)?;
            gpu.enqueue_quantize_q8_1_layer(xn, act, l)?;
            let mut at = 0;
            for (t, rows) in joined {
                collect_rows(cx, t, xn, m)?;
                let mut win = WindowMut::<f32>::of_mut(&mut *self.kit.stage, 4 * at, rows * m)?;
                t.kgemv(cx, act, l, &mut win)?;
                at += rows * m;
            }
            self.kit
                .rows
                .tm
                .enqueue(gpu.stream(), self.kit.stage, shape.channels(), m, y.qkv)?;
            for &(t, to, rows) in rest.iter().filter(|(t, ..)| shared(t)) {
                collect_rows(cx, t, xn, m)?;
                kgemv_rows(cx, self.kit, (t, rows), act, l, rows_of(&mut y, to)?)?;
            }
        }
        let at = (l, m);
        for &(t, to, rows) in rest.iter().filter(|(t, ..)| !shared(t)) {
            let out = rows_of(&mut y, to)?;
            project_rows(cx, self.kit, self.acts, at, (t, rows), xn, out)?;
        }
        if let Rank::Low([_, f_b]) = &s.f {
            project_rows(cx, self.kit, self.acts, at, (f_b, v), y.fa, y.f)?;
        }
        if let Rank::Low([_, g_b]) = &s.g {
            project_rows(cx, self.kit, self.acts, at, (g_b, v), y.ga, y.z)?;
        }
        Ok(())
    }

    /// `out = o_proj · gated` over the pass's rows ([`project_rows`]).
    fn output(
        &mut self,
        _gpu: &Gpu,
        l: usize,
        m: usize,
        gated: &DeviceBuffer<f32>,
        out: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let t = (&self.sites.out, self.cx.hidden);
        project_rows(self.cx, self.kit, self.acts, (l, m), t, gated, out)
    }
}

/// f32s of the stage a delta layer's pass of up to [`PASS_ROWS`] rows writes: the joined
/// channels (or the model width, if wider) of every row.
#[must_use]
pub fn stage_len(d: &KdaDims) -> usize {
    PASS_ROWS * d.shape.channels().max(d.embd)
}

/// Enqueue delta layer `l` over a pass of `m` rows, 1 to [`PASS_ROWS`], in position order:
/// `bufs.x` the rows' inputs token-major, `bufs.pos` their positions (`pos[t] = pos[0] + t`),
/// `bufs.out` the rows' updates, every buffer of `bufs` at least `m` rows of its width; the store
/// `st` is read and written in place, each row the step's bits. One row is [`step`]; a count past
/// [`PASS_ROWS`] is refused by name. `d` are the layer's widths and rule.
pub fn rows(
    cx: &GqaCx<'_>,
    mut kit: RowsKit<'_>,
    acts: &mut Acts,
    sites: &KdaSites,
    (l, d, m): (usize, &KdaDims, usize),
    st: KdaState<'_>,
    bufs: KdaBufs<'_>,
) -> Result<(), GpuError> {
    let k = kit.linear;
    if m == 1 {
        return step(cx, k, acts, sites, (l, d), st, bufs);
    }
    if !(2..=PASS_ROWS).contains(&m) {
        return Err(GpuError::shape(
            cx.what,
            format!("layer {l}: a pass of {m} rows; a pass runs 1 to {PASS_ROWS}"),
        ));
    }
    let gpu = cx.gpu;
    let vecs = sites.vecs(cx.what, cx.w)?;
    let mut proj = Rows {
        cx,
        sites,
        shape: d.shape,
        acts,
        kit: &mut kit,
    };
    mixer_kda::enqueue(gpu, gpu.stream(), k, &mut proj, (l, m, d), &vecs, st, bufs)
}
