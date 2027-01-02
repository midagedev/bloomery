//! A weight site's type picks its launch: the one owner of which kernel a
//! dense projection of a file's type runs, shared by the bodies that read a
//! site in more than one type.
//!
//! A site is one projection of a layer — `y = W · x` over a unit's columns,
//! token-major (`y[c · rows + r]`). Its [`SiteTy`] is the file tensor's type,
//! read once at load from the file's header ([`file_site`], before any byte
//! is uploaded) and checked against the resident weight ([`site`]); a type no
//! launch here reads is refused by name, with the site.
//!
//! The launches by type and arm:
//! - [`gemv`], a unit of at most eight columns over the f32 rows: Q8_0 the
//!   q8f32 gemv (`q8_0_gemv` at one column, `q8_0_gemv_mcol` token-major
//!   past it, the two bit for bit equal on a column), F32 `f32_gemv` at one
//!   column and `f32_gemv_mcol` past it (token-major, bit for bit `f32_gemv`
//!   on every row and column, so the F32 tile's too; an F32 site takes any
//!   column count, the F32 tile past eight, `Gemm32Kernels::enqueue_f32_cols`
//!   picking), MXFP8 (`GgmlType::MXFP8`) the
//!   q8f32 MXFP8 gemv (`mxfp8_gemv` at one column, `mxfp8_gemv_mcol`
//!   token-major past it, bit for bit equal on a column), MXFP6
//!   (`GgmlType::MXFP6`) its `mxfp6_*` twins, FP8_B128
//!   (`GgmlType::FP8_B128`) the same walk's FP8_B128 entries
//!   (`fp8_b128_gemv`, `fp8_b128_gemv_mcol`). BF16 uses `bf16_gemv`
//!   token-major over widened words: bit for bit the F32 entries where it runs the row
//!   walk, and, where `k` is a multiple of 256 and the words and the activation are 16-byte
//!   aligned, the vector walk (`bf16_gemv_1col_vec`, `bf16_gemv_mcol_vec`), the same terms in
//!   another order, within rounding of them.
//!   A K-quant site's gemv is [`kgemv`]. A Q5_0 site's is [`blocks32_gemv`]. An
//!   NVFP4 site's is [`kgemv`] at a width of whole q8_1 super-blocks of 256
//!   values and [`nvfp4_sel32_gemv`] at another ([`reads_at`]).
//! - [`kgemv`], a site at most eight columns over the q8_1 rows: Q3_K, Q4_K
//!   and Q6_K their gemvs, row-major (`m` outputs a row; a Q6_K row of an odd
//!   super-block count the down `_sel` over one expert, one column); Q5_K
//!   and the raw-block types ([`SiteTy::one_expert_sel`]: the i-quants, Q2_K,
//!   Q2_0) the down `_sel` over a stack of one expert, token-major (a slot a
//!   column); NVFP4 `nvfp4_gemv` over its planes times the tensor's scale,
//!   token-major. [`kgemv_order`] is this family's layout and is
//!   `None` for Q5_0. Where a body copies a row-major output token-major,
//!   and its fused groups of Q4_K launches, stay the body's.
//! - [`nvfp4_sel32_gemv`], an NVFP4 site of a width that is no multiple of 256,
//!   at most eight columns over the `Q8Blocks32` rows: `nvfp4_gemv_sel32` over
//!   the planes as one expert times the tensor's scale, token-major.
//! - [`blocks32_gemv`], a Q5_0 site at most eight columns over the
//!   `Q8Blocks32` rows: `enqueue_gemv_q5_0` over the packed weight, the site
//!   as one expert (`row0 = 0`), row-major (`y[r · m + c]`). That row-major
//!   layout is this function's, not [`kgemv_order`]'s.
//! - [`gemm`], a wide unit through a route table: a K-quant the grouped
//!   int8 GEMM over the q8_1 blocks of 128 values ([`GemmAct`]), Q8_0 the
//!   32-value GEMM over the q8 blocks of 32 values ([`GemmAct32`]) on the
//!   q8f32 planes, Q5_0 the same GEMM on the packed weight the gemv reads
//!   (`gemm_q5_0p`, on the unit's one-expert table only), F32 the F32 tile
//!   over the f32 rows (one column a slot, on the unit's one-expert table
//!   only), MXFP8, MXFP6 and FP8_B128 the same tile over their planes
//!   (`mxfp8_tile_gemm`, `mxfp6_tile_gemm`, `fp8_b128_tile_gemm`, the values decoded as they
//!   are staged), BF16 the same tile over widened words (`bf16_tile_gemm`).
//!   On a compute capability 12 device, BF16 and the E4M3 formats instead use
//!   BF16 tensor-core operands
//!   with F32 accumulation (`bf16_mma_gemm`, `mxfp8_mma_gemm`, `fp8_b128_mma_gemm`);
//!   a cell whose row or column holds an exceptional operand replays the exact
//!   F32 tile within that kernel, and every other cell keeps its MMA value.
//!   A site's weight is the resident tensor of its name, rows of it (a part
//!   of a weight joined at load), or, for a K-quant, the words a caller
//!   holds ([`SiteWeight`]). NVFP4 the 32-value GEMM over its planes
//!   (`Gemm32Weight::Nvfp4Planes`, the tensor's scale applied at the store) on
//!   the q8 blocks of 32 of the unit's one-expert table, at any width of the
//!   format's 64-value blocks; a caller quantizes them as a Q8_0 site's.
//! - [`gated`], a wide gate·up·down block over one table: the gate and up
//!   [`gemm`]s, the gate·up rule's SwiGLU written into the form the down's
//!   type reads (the down's activation), and the down [`gemm`] over those
//!   rows, one column a slot.
//!
//! Which activation form a site reads is [`SiteTy::reads`] on the gemv arm
//! ([`reads_at`] at its width) and [`reads_wide`] on the wide arm: a body
//! quantizes a unit's rows into exactly the forms its sites read.
//!
//! A body that names a weight and leaves its type to the file calls a site
//! by name: [`resident_gemv`] at one column, [`resident_gemv_cols`] at up to
//! eight, and on the wide arm [`resident_gemm`] and [`resident_gemm_rows`]
//! (over rows of a joined weight). Each launches
//! what the typed call launches for the site type of the weight's resident
//! form, which the kernel table's dense entry decides
//! ([`of_resident`]); [`resident_site`] checks that type and shape
//! at load. A body whose sites include the K-quants and NVFP4, which read the
//! q8_1 rows of their input, projects by name through [`ByName`]: the same
//! decision, the quantization and the token-major copy the type needs, and
//! an output that is a part of a joined layout.

use crate::cols4::Q8Cols;
use crate::dense_join::{Bf16Site, DenseJoinKernels, Q8Site};
use crate::gemm::twin::sites::Planes8;
use crate::gemm::{
    BlockOrder, Gemm32Args, Gemm32Kernels, Gemm32Weight, GemmAct, GemmAct32, GemmArgs, GemmInput,
    GemmKernels, GemmRoute, GemmWeight, MmaForm, Nvfp4Twin, ProductOut, SwigluSlots, TWIN_ROWS,
    Twin8Sites, TwinPlanes,
};
use crate::host::bulk::Rooms;
use crate::kquant::Act;
use crate::linear::norm_gate::NormOut;
use crate::model::fit::{act_col_bytes, act32_col_bytes, fp4_col_bytes, mxfp8_col_bytes};
use crate::mxfp4::Nvfp4Kernels;
use crate::mxfp4_sel::{Nvfp4Down, Nvfp4SelKernels, Nvfp4Stack};
use crate::q5::Q8Blocks32;
use crate::q6k_sel::Q6kSelKernels;
use crate::q8f32::{
    Bf16GemvMcolArgs, E4m3GemvArgs, E4m3Scales, E4m3Weight, GemvOut, Q8_0GemvMcolArgs, SelArgs,
};
use crate::quant_sel::QuantSelKernels;
use crate::raw_a16::{A16Order, RawA16Kernels};
use crate::tensor::{Pitched, Q8Act, TensorWindow, WindowMut, dtod_2d};
use crate::token_major::TokenMajor;
use crate::weights::{DevWeight, Weights};
use crate::{DeviceTensor, FaultSink, Gpu, GpuError};
use chain::site::list;
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy};
use gguf::quant::GgmlType;
use model::placement::kernels::{
    self,
    narrow::{self, Act as Narrow},
};

pub use chain::site::{SiteTy, file_site};

/// The activation form a site's launch reads: the kernel table's fact.
pub use model::placement::kernels::SiteAct as Form;

/// The activation form a site of family `ty` reads over rows of `k` values: [`SiteTy::reads`],
/// the kernel table's, except NVFP4 at a width the q8_1 super-blocks of 256 values do not
/// divide, which reads the 32-value [`Form::Q8Blocks32`] its one-expert `_sel` gemv takes
/// ([`nvfp4_sel32_gemv`]). A body picks a gemv-arm site's launch and the forms it quantizes into
/// by this; the wide arm's form is [`reads_wide`].
#[must_use]
pub fn reads_at(ty: SiteTy, k: usize) -> Form {
    match kernels::dense(ty.ggml()) {
        Some(entry) => entry.reads_at(k as u64),
        None => ty.reads(),
    }
}

/// The activation form a site of family `ty` reads on the wide arm ([`gemm`]): [`SiteTy::reads`],
/// except NVFP4, whose GEMM reads the q8 blocks of 32 ([`Form::Q8x32`]) at any width of its
/// 64-value blocks, or the native FP4 columns held beside them ([`WideForms`]' `fp4`), while its
/// gemv reads the q8_1 rows ([`reads_at`]). [`WideActs::wants`] and the form a [`gated`] block's SwiGLU writes follow this, so the arm's forms have one owner.
#[must_use]
pub fn reads_wide(ty: SiteTy) -> Form {
    kernels::dense(ty.ggml()).map_or_else(|| ty.reads(), kernels::SiteEntry::reads_wide)
}

/// Where [`kgemv`] writes output `r` of column `c` of a site of `rows` rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// `y[r · m + c]`, the `m` columns of a row together.
    RowMajor,
    /// `y[c · rows + r]`.
    TokenMajor,
}

/// The family of a resident weight: the kernel table's dense entry for the
/// file type its form holds ([`SiteTy::of_ggml`]; an F32 plane is the f32
/// site whatever type it was widened from). `None` for a form no dense entry
/// reads: a stack in the file's blocks of a type whose entry reads another
/// layout (Q8_0's planes), a derived weight and an NVFP4 stack.
/// The resident form is this crate's, so the map is here, beside the
/// launches that read it, and not on the chain's [`SiteTy`].
#[must_use]
pub fn of_resident(w: &DevWeight) -> Option<SiteTy> {
    let ty = match w {
        DevWeight::KQuant { ty, .. } => {
            return SiteTy::of_ggml(*ty).filter(|s| s.kquant() || s.one_expert_sel());
        }
        DevWeight::Q5_0 { .. } => GgmlType::Q5_0,
        DevWeight::Q5_1 { .. } => GgmlType::Q5_1,
        DevWeight::Q8_0 { .. } => GgmlType::Q8_0,
        DevWeight::F32 { .. } => GgmlType::F32,
        DevWeight::Nvfp4 { .. } => GgmlType::NVFP4,
        DevWeight::Mxfp8 { .. } => GgmlType::MXFP8,
        DevWeight::Mxfp6 { .. } => GgmlType::MXFP6,
        DevWeight::Fp8B128 { .. } => GgmlType::FP8_B128,
        DevWeight::Bf16 { .. } => GgmlType::BF16,
        DevWeight::Q8_0Derived { .. } | DevWeight::Nvfp4Stack { .. } => return None,
    };
    SiteTy::of_ggml(ty)
}

/// How [`kgemv`] lays a site out: Q3_K, Q4_K and Q6_K row-major, Q5_K, the raw-block types
/// ([`SiteTy::one_expert_sel`]) and NVFP4 token-major.
/// `None` for a type [`kgemv`] does not run: Q8_0, F32, MXFP8, MXFP6, FP8_B128 and BF16 ([`gemv`]), Q5_0
/// ([`blocks32_gemv`], whose row-major layout `y[r · m + c]` is that function's own), and the MLX
/// affine kinds, a backend's families no card launch reads.
#[must_use]
pub fn kgemv_order(ty: SiteTy) -> Option<Order> {
    match ty {
        SiteTy::Q3K | SiteTy::Q4K | SiteTy::Q6K => Some(Order::RowMajor),
        SiteTy::Q5K
        | SiteTy::Iq4Xs
        | SiteTy::Iq1S
        | SiteTy::Iq1M
        | SiteTy::Iq2Xxs
        | SiteTy::Iq2Xs
        | SiteTy::Iq2S
        | SiteTy::Iq3Xxs
        | SiteTy::Iq3S
        | SiteTy::Q2K
        | SiteTy::Q2_0
        | SiteTy::Nvfp4 => Some(Order::TokenMajor),
        SiteTy::Q5_0
        | SiteTy::Q8_0
        | SiteTy::F32
        | SiteTy::Mxfp8
        | SiteTy::Mxfp6
        | SiteTy::Fp8B128
        | SiteTy::Bf16
        | SiteTy::MlxA4
        | SiteTy::MlxA8
        | SiteTy::MlxA4h
        | SiteTy::MlxA8h => None,
    }
}

/// The grouped GEMM's type of a K-quant or an i-quant, the one the kernel table's GEMM entry for the
/// file type names (`kernels::gemm`); `None` for Q5_0, Q8_0, F32, MXFP8, MXFP6, FP8_B128, BF16, NVFP4 and
/// Q2_0, whose wide GEMM is the 32-value family's ([`gemm`]).
#[must_use]
pub fn gemm_weight(ty: SiteTy) -> Option<GemmWeight> {
    kernels::gemm(ty.ggml()).and_then(GemmWeight::of_entry)
}

/// The resident f32 vector `name` of `len` values, as its name: a vector of another length is refused by name as
/// `what`'s.
pub fn vector(
    w: &Weights,
    what: &'static str,
    name: String,
    len: usize,
) -> Result<String, GpuError> {
    let got = w.f32_buf(what, &name)?.len();
    if got != len {
        return Err(GpuError::shape(
            what,
            format!("{name} holds {got} values; the layer reads {len}"),
        ));
    }
    Ok(name)
}

/// The resident weight of site `name`: of type `ty`, `rows` rows of `k`
/// values — the type its file entry was read as ([`file_site`]); any other
/// variant or shape is refused by name ([`resident_site`]).
pub fn site(
    w: &Weights,
    what: &'static str,
    name: &str,
    shape: (usize, usize),
    ty: SiteTy,
) -> Result<(), GpuError> {
    resident_site(w, what, name, shape, &[ty]).map(drop)
}

/// The family of the resident weight `name` ([`of_resident`]), `rows`
/// rows (every expert's of a stack) of `k` values: a family outside
/// `allowed`, a form no site launch reads, another shape or a weight that is
/// not resident is refused by name as `what`'s.
pub fn resident_site(
    w: &Weights,
    what: &'static str,
    name: &str,
    (rows, k): (usize, usize),
    allowed: &[SiteTy],
) -> Result<SiteTy, GpuError> {
    let t = w.resident(what, name)?;
    let (r, wk) = (t.rows(), t.k());
    match of_resident(t) {
        Some(ty) if allowed.contains(&ty) && (r, wk) == (rows, k) => Ok(ty),
        Some(ty) => Err(GpuError::shape(
            what,
            format!(
                "{name} is resident as {ty} {r} rows of {wk}; the site takes {} {rows} of {k}",
                list(allowed)
            ),
        )),
        None => Err(GpuError::shape(
            what,
            format!(
                "{name} is resident in a form no site launch reads; the site takes {}",
                list(allowed)
            ),
        )),
    }
}

/// The types a dense site of a resident weight launches by name on both
/// arms, the gemv over `m` columns ([`resident_gemv_cols`]) and the wide
/// GEMM ([`resident_gemm`]): those whose launch reads the f32 rows or the q8
/// blocks of 32 ([`SiteTy::reads`]; a unit test holds the list to it).
pub(crate) const BY_NAME: [SiteTy; 6] = [
    SiteTy::Q8_0,
    SiteTy::F32,
    SiteTy::Mxfp8,
    SiteTy::Mxfp6,
    SiteTy::Fp8B128,
    SiteTy::Bf16,
];

/// The types a dense site launches by name through [`ByName`] over up to
/// [`BY_NAME_COLS`] columns: [`BY_NAME`] and the families that read the q8_1
/// blocks of 128 (the K-quants, the raw-block types, NVFP4), every dense family but Q5_0. A unit
/// test holds the list to `placement::accepts::dense_projected`.
pub(crate) const PROJECTED: [SiteTy; 21] = [
    SiteTy::Q3K,
    SiteTy::Q4K,
    SiteTy::Q5K,
    SiteTy::Q6K,
    SiteTy::Iq4Xs,
    SiteTy::Iq1S,
    SiteTy::Iq1M,
    SiteTy::Iq2Xxs,
    SiteTy::Iq2Xs,
    SiteTy::Iq2S,
    SiteTy::Iq3Xxs,
    SiteTy::Iq3S,
    SiteTy::Q2K,
    SiteTy::Q2_0,
    SiteTy::Q8_0,
    SiteTy::F32,
    SiteTy::Nvfp4,
    SiteTy::Mxfp8,
    SiteTy::Mxfp6,
    SiteTy::Fp8B128,
    SiteTy::Bf16,
];

/// The resident K-quant words of `name`, or a named refusal.
pub(crate) fn kq<'w>(
    w: &'w Weights,
    what: &'static str,
    name: &str,
) -> Result<&'w crate::DeviceTensor<u32>, GpuError> {
    match w.get(name) {
        Some(DevWeight::KQuant { w, .. }) => Ok(w),
        Some(_) => Err(GpuError::tensor(what, name, "a K-quant word plane")),
        None => Err(GpuError::tensor(what, name, "resident")),
    }
}

/// `y = W · x` for site `name` of type `ty` over the first `m` (1..=8)
/// columns of the f32 rows `x`, token-major (module doc): Q8_0, F32,
/// MXFP8, MXFP6, FP8_B128 and BF16; an F32 site takes any `m`, the F32 tile of `g32`
/// past eight. A K-quant site is
/// [`kgemv`] and a Q5_0 site is [`blocks32_gemv`]; each is refused here by
/// name.
pub fn gemv(
    gpu: &Gpu,
    g32: &Gemm32Kernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let src = (Some(ty), w, name);
    launch(gpu, gpu.stream(), Some(g32), src, x, m, y)
}

/// [`gemv`] on `stream`, ordered by the caller before its consumers.
pub fn gemv_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    g32: &Gemm32Kernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    launch(gpu, stream, Some(g32), (Some(ty), w, name), x, m, y)
}

/// The resident Q8_0 planes `(qs, d)` of `name`, or a named error.
pub(crate) fn q8_0_planes<'w>(
    w: &'w Weights,
    what: &'static str,
    name: &str,
) -> Result<(&'w DeviceTensor<u32>, &'w DeviceTensor<u16>), GpuError> {
    match w.resident(what, name)? {
        DevWeight::Q8_0 { qs, d, .. } => Ok((qs, d)),
        _ => Err(GpuError::tensor(what, name, "a Q8_0 weight")),
    }
}

/// The resident packed Q5_0 weight of `name`, or a named error.
pub(crate) fn q5_0_weight<'w>(
    w: &'w Weights,
    what: &'static str,
    name: &str,
) -> Result<&'w DeviceTensor<u32>, GpuError> {
    match w.get(name) {
        Some(DevWeight::Q5_0 { w: wt, .. }) => Ok(wt),
        _ => Err(GpuError::tensor(what, name, "a packed Q5_0 weight")),
    }
}

/// [`gemv`] for the resident weight `name` at the site type of its resident
/// form ([`of_resident`]) over the first `m` (1..=8) columns of the
/// f32 rows `x`, token-major: a body whose plan picks each site's type per
/// tensor. `g32` is read only by an F32 site past eight columns (any `m`
/// is served there), which is refused by name without it.
pub fn resident_gemv_cols(
    gpu: &Gpu,
    g32: Option<&Gemm32Kernels>,
    (w, name): (&Weights, &str),
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    resident_gemv_cols_on(gpu, gpu.stream(), g32, (w, name), x, m, y)
}

/// [`resident_gemv_cols`] on `stream`, ordered by the caller before its consumers.
pub fn resident_gemv_cols_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    g32: Option<&Gemm32Kernels>,
    (w, name): (&Weights, &str),
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    launch(gpu, stream, g32, (None, w, name), x, m, y)
}

/// Whether [`resident_gemv_pair_on`] runs the resident weights `names` over one column as one
/// launch: two Q8_0 sites of one width.
#[must_use]
pub fn gemv_pair_fits(w: &Weights, names: [&str; 2]) -> bool {
    let width = |name: &str| match w.get(name) {
        Some(DevWeight::Q8_0 { d, .. }) => Some(d.cols()),
        _ => None,
    };
    let [a, b] = names.map(width);
    a.is_some() && a == b
}

/// Two projections of the f32 rows `x`, each [`resident_gemv_cols_on`]'s launch at `m` columns bit
/// for bit, without `g32`: one launch where [`gemv_pair_fits`] at one column (a grouped-query
/// layer's K and V, whose few rows leave most of a card idle in a launch of their own), else one a
/// projection. Returns whether the one launch ran.
///
/// # Errors
/// [`resident_gemv_cols_on`]'s for either projection.
pub fn resident_gemv_pair_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    (w, names): (&Weights, [&str; 2]),
    x: &DeviceBuffer<f32>,
    m: usize,
    ys: [&mut DeviceBuffer<f32>; 2],
) -> Result<bool, GpuError> {
    const WHAT: &str = "site::resident_gemv_pair_on";
    if m == 1 && gemv_pair_fits(w, names) {
        let planes = [
            q8_0_planes(w, WHAT, names[0])?,
            q8_0_planes(w, WHAT, names[1])?,
        ];
        gpu.q8f32().enqueue_q8_0_gemv_pair(stream, planes, x, ys)?;
        return Ok(true);
    }
    for (name, y) in names.into_iter().zip(ys) {
        resident_gemv_cols_on(gpu, stream, None, (w, name), x, m, y)?;
    }
    Ok(false)
}

/// `y = W · x` at one column for the resident weight `name`, by the site
/// type of its resident form ([`resident_gemv_cols`] at `m` = 1): the
/// one-column gemv of a model that names a projection and leaves its format
/// to the file.
pub fn resident_gemv(
    gpu: &Gpu,
    w: &Weights,
    name: &str,
    x: &DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    resident_gemv_cols(gpu, None, (w, name), x, 1, y)
}

/// The expert-select gemv over the f32 rows (`a`, [`SelArgs`]) of the
/// resident stack `name`, by its resident form: Q8_0 planes
/// `q8_0_gemv_sel_f32`, FP8_B128 planes `fp8_b128_gemv_sel_f32`, each slot's
/// rows bit for bit the form's one-column gemv of that expert's rows. Any
/// other form is refused by name.
pub fn resident_sel_f32(
    gpu: &Gpu,
    w: &Weights,
    name: &str,
    a: &SelArgs<'_>,
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::resident_sel_f32";
    let (q, stream) = (gpu.q8f32(), gpu.stream());
    match w.resident(WHAT, name)? {
        DevWeight::Q8_0 { qs, d, .. } => q.enqueue_q8_0_gemv_sel_f32(stream, (qs, d), a, fault, y),
        DevWeight::Fp8B128 { .. } => {
            q.enqueue_e4m3_gemv_sel_f32(stream, w.e4m3(WHAT, name)?, a, fault, y)
        }
        DevWeight::Nvfp4Stack { .. } => {
            q.enqueue_nvfp4_gemv_sel_f32(stream, w.nvfp4_stack(WHAT, name)?, a, fault, y)
        }
        _ => Err(GpuError::tensor(
            WHAT,
            name,
            "a q8_0, fp8_b128 or nvfp4 stack",
        )),
    }
}

/// The site type of the resident weight `name` ([`of_resident`]): a
/// missing weight, or a form no site launch reads, is refused by name as
/// `what`'s.
pub(crate) fn resident_type(
    w: &Weights,
    what: &'static str,
    name: &str,
) -> Result<SiteTy, GpuError> {
    resident_ty(what, (None, w.resident(what, name)?, name))
}

/// The site type of the resident weight `name` ([`of_resident`]),
/// which must be `declared` when the caller names one: another type, or a
/// form no site launch reads, is refused by name as `what`'s.
fn resident_ty(
    what: &'static str,
    (declared, w, name): (Option<SiteTy>, &DevWeight, &str),
) -> Result<SiteTy, GpuError> {
    match (of_resident(w), declared) {
        (Some(ty), None) => Ok(ty),
        (Some(ty), Some(d)) if ty == d => Ok(ty),
        (Some(ty), Some(d)) => Err(GpuError::shape(
            what,
            format!("{name} is resident as {ty}; the site takes {d}"),
        )),
        (None, _) => Err(GpuError::shape(
            what,
            format!("{name} is resident in a form no site launch reads"),
        )),
    }
}

/// The gemv of resident weight `name` over the first `m` (1..=8) columns
/// of the f32 rows `x`, token-major, at the site type of its resident form, which must be
/// `declared` when the caller names one ([`resident_ty`]). `g32` is read
/// only by an F32 site past eight columns.
fn launch(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    g32: Option<&Gemm32Kernels>,
    (declared, w, name): (Option<SiteTy>, &Weights, &str),
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::gemv";
    let weight = w.resident(WHAT, name)?;
    let ty = resident_ty(WHAT, (declared, weight, name))?;
    match ty.reads() {
        Form::F32 | Form::Q8x32 => with_planes(WHAT, (ty, weight, name), None, |p| {
            gemv_planes(gpu, stream, g32, p, x, m, y)
        }),
        Form::Q8x128 => Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: its gemv is `site::kgemv`, on the q8_1 rows"),
        )),
        Form::Q8Blocks32 => Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: its gemv is `site::blocks32_gemv`, on the Q8Blocks32 rows"),
        )),
    }
}

/// `y = W · x` for the planes `p` over the first `m` (1..=8) columns of the
/// f32 rows `x`, token-major: Q8_0 `q8_0_gemv` at one column and
/// `q8_0_gemv_mcol` past it, F32 the common owner's pick
/// (`Gemm32Kernels::enqueue_f32_cols`: `f32_gemv`, `f32_gemv_mcol` to eight
/// columns, the tile of `g32` past them), BF16 `bf16_gemv`, MXFP8, MXFP6 and
/// FP8_B128 their gemvs.
fn gemv_planes(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    g32: Option<&Gemm32Kernels>,
    p: Planes<'_>,
    x: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let q = gpu.q8f32();
    match p {
        Planes::Q8_0(qs, d) if m == 1 => q.enqueue_q8_0_gemv(stream, qs, d, x, 1, y),
        Planes::Q8_0(qs, d) => q.enqueue_q8_0_gemv_mcol(
            stream,
            Q8_0GemvMcolArgs {
                qs,
                d,
                x,
                m,
                out: GemvOut::TokenMajor,
                y,
            },
        ),
        Planes::F32(w) => Gemm32Kernels::enqueue_f32_cols(g32, q, stream, w, x, m, y),
        Planes::Bf16(w) => q.enqueue_bf16_gemv_mcol(
            stream,
            Bf16GemvMcolArgs {
                w,
                x,
                m,
                out: GemvOut::TokenMajor,
                y,
            },
        ),
        Planes::E4m3(w) => q.enqueue_e4m3_gemv(
            stream,
            E4m3GemvArgs {
                w,
                x,
                m,
                out: GemvOut::TokenMajor,
                y,
            },
        ),
    }
}

/// Rows `at .. at + n` of a weight a site reads, `(at, n)`; all of them at
/// `None`.
pub(crate) type Part = Option<(usize, usize)>;

/// A plane of a dense weight as a launch reads it: the resident plane, or a
/// window of its rows.
pub(crate) enum View<'t, T> {
    All(&'t DeviceTensor<T>),
    Rows(TensorWindow<'t, T>),
}

impl<T> std::ops::Deref for View<'_, T> {
    type Target = DeviceTensor<T>;

    fn deref(&self) -> &DeviceTensor<T> {
        match self {
            View::All(t) => t,
            View::Rows(w) => w,
        }
    }
}

/// Plane `t` of site `name`, or its rows `at .. at + n` at `part`: an empty
/// part or one past the plane's rows is refused by name as `what`'s.
pub(crate) fn view<'t, T: DeviceCopy>(
    what: &'static str,
    (name, part): (&str, Part),
    t: &'t DeviceTensor<T>,
) -> Result<View<'t, T>, GpuError> {
    let Some((at, n)) = part else {
        return Ok(View::All(t));
    };
    if n == 0 || at.checked_add(n).is_none_or(|end| end > t.rows()) {
        return Err(GpuError::shape(
            what,
            format!(
                "{name}: rows {at} .. {at} + {n} of a weight of {} rows",
                t.rows()
            ),
        ));
    }
    let off = at
        .checked_mul(t.cols())
        .and_then(|v| v.checked_mul(size_of::<T>()))
        .ok_or_else(|| GpuError::shape(what, format!("{name}: row {at}'s byte overflows")))?;
    DeviceTensor::window_of(t.buf(), off, n, t.cols()).map(View::Rows)
}

/// The planes of a dense site whose launch reads the f32 rows or q8 blocks
/// of 32 (Q8_0, F32, MXFP8, MXFP6, FP8_B128, BF16).
enum Planes<'p> {
    Q8_0(&'p DeviceTensor<u32>, &'p DeviceTensor<u16>),
    F32(&'p DeviceTensor<f32>),
    Bf16(&'p DeviceTensor<u32>),
    E4m3(E4m3Weight<'p>),
}

/// `f` over the planes of the resident weight `name` as a site of type
/// `ty` reads them ([`Planes`]), each plane's rows `part` (all of them at
/// `None`). A form that is not the one the type's dense entry reads, a type
/// with no such planes and a part past the rows are refused by name as
/// `what`'s.
fn with_planes<R>(
    what: &'static str,
    (ty, w, name): (SiteTy, &DevWeight, &str),
    part: Part,
    f: impl FnOnce(Planes<'_>) -> Result<R, GpuError>,
) -> Result<R, GpuError> {
    let at = (name, part);
    match (ty, w) {
        (SiteTy::Q8_0, DevWeight::Q8_0 { qs, d, .. }) => {
            f(Planes::Q8_0(&*view(what, at, qs)?, &*view(what, at, d)?))
        }
        (SiteTy::F32, DevWeight::F32 { w, .. }) => f(Planes::F32(&*view(what, at, w)?)),
        (SiteTy::Bf16, DevWeight::Bf16 { w, .. }) => f(Planes::Bf16(&*view(what, at, w)?)),
        (SiteTy::Mxfp8, DevWeight::Mxfp8 { qs, e, .. })
        | (SiteTy::Mxfp6, DevWeight::Mxfp6 { qs, e, .. })
        | (SiteTy::Fp8B128, DevWeight::Fp8B128 { qs, e, .. }) => {
            let scales = match w {
                DevWeight::Fp8B128 { scales, .. } => *scales,
                DevWeight::Mxfp6 { .. } => E4m3Scales::Mxfp6,
                _ => E4m3Scales::Mxfp8,
            };
            let (qs, e) = (view(what, at, qs)?, view(what, at, e)?);
            f(Planes::E4m3(E4m3Weight {
                qs: &qs,
                e: &e,
                scales,
            }))
        }
        _ => Err(GpuError::shape(
            what,
            format!("{name} is resident in a form a {ty} site's planes are not"),
        )),
    }
}

/// The most columns a [`Q8Act`] holds, so the most a [`kgemv`] runs.
const KGEMV_COLS: usize = 8;

/// The kernels a site's [`kgemv`] launches beyond the `Gpu`'s own: the
/// K-quant `_sel` family, whose Q5_K down entry over a stack of one expert is
/// the Q5_K gemv, the Q6_K `_sel` entry, which a Q6_K row of an odd
/// super-block count runs the same way, NVFP4's gemv and its `_sel` down
/// ([`nvfp4_sel32_gemv`]), and that one expert's id for each of
/// [`KGEMV_COLS`] slots.
pub struct KGemvKernels {
    kq: QuantSelKernels,
    q6: Q6kSelKernels,
    nv: Nvfp4Kernels,
    nvsel: Nvfp4SelKernels,
    a16: RawA16Kernels,
    one: DeviceBuffer<u32>,
}

impl KGemvKernels {
    /// The device bytes the kernels hold beside their modules: the one
    /// expert's ids.
    pub fn device_bytes(&self) -> usize {
        self.one.num_bytes()
    }

    /// Load the `_sel` family into `gpu`'s context, raising into its fault
    /// word, and zero the ids. Load-time only.
    pub fn load(gpu: &Gpu) -> Result<KGemvKernels, GpuError> {
        Ok(KGemvKernels {
            kq: QuantSelKernels::load(gpu.context(), gpu.fault_word())?,
            q6: Q6kSelKernels::load(gpu.context(), gpu.fault_word())?,
            nv: Nvfp4Kernels::load(gpu.context())?,
            nvsel: Nvfp4SelKernels::load(gpu.context(), gpu.fault_word())?,
            a16: RawA16Kernels::load(gpu.context())?,
            one: DeviceBuffer::zeroed(gpu.stream(), KGEMV_COLS)?,
        })
    }
}

/// `y = W · act` for site `name` of type `ty` over the `act.m()` columns of
/// the q8_1 rows `act`, laid out as [`kgemv_order`] says: Q4_K, Q6_K
/// and Q3_K their gemvs, row-major; Q5_K its dense launch
/// ([`QuantSelKernels::enqueue_gemv_q5k_dense`]) and the raw-block types
/// ([`SiteTy::one_expert_sel`]) their down `_sel` over the site as one expert, both
/// token-major, an id past it raising on `fault`; NVFP4 its gemv times the tensor's scale, token-major. Q8_0, F32, MXFP8, MXFP6, FP8_B128 and BF16 are [`gemv`];
/// Q5_0 is [`blocks32_gemv`]. Each is refused here by name.
pub fn kgemv(
    gpu: &Gpu,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Act,
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    kgemv_on(gpu, gpu.stream(), kk, (ty, w, name), act, fault, y)
}

/// [`kgemv`] on `stream`, which the caller orders before the output's readers.
#[allow(
    clippy::too_many_arguments,
    reason = "the card, the stream, the kernels, the site, the activation, the sink and the output (rust-quality R8)"
)]
pub fn kgemv_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Act,
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::kgemv";
    match ty {
        SiteTy::Q4K => gpu.enqueue_gemv_q4k_on(stream, kq(w, WHAT, name)?, act, y),
        // An odd super-block count leaves the rows unaligned to the words the
        // plain gemv reads: the `_sel` entry addresses rows by byte, so the
        // site runs as a stack of one expert, one column (where its layout
        // is the row-major one; more are `kgemv_cols_on`'s).
        SiteTy::Q6K if act.n_sb() % 2 == 1 => {
            if act.m() != 1 {
                return Err(GpuError::shape(
                    WHAT,
                    format!(
                        "{name} is Q6_K at an odd {} super-blocks a row: one column, got {}",
                        act.n_sb(),
                        act.m()
                    ),
                ));
            }
            let wt = kq(w, WHAT, name)?;
            kk.q6
                .enqueue_gemv_q6k_sel(stream, wt, act, &kk.one, 1, wt.rows(), y)
        }
        SiteTy::Q6K => gpu.enqueue_gemv_q6k_on(stream, kq(w, WHAT, name)?, act, y),
        SiteTy::Q3K => gpu.enqueue_gemv_q3k_on(stream, kq(w, WHAT, name)?, act, y),
        SiteTy::Q5K
        | SiteTy::Iq4Xs
        | SiteTy::Iq1S
        | SiteTy::Iq1M
        | SiteTy::Iq2Xxs
        | SiteTy::Iq2Xs
        | SiteTy::Iq2S
        | SiteTy::Iq3Xxs
        | SiteTy::Iq3S
        | SiteTy::Q2K
        | SiteTy::Q2_0 => {
            let wt = kq(w, WHAT, name)?;
            kk.kq
                .enqueue_gemv_one_expert(stream, ty.ggml(), (wt, act, &kk.one), fault, y)
        }
        SiteTy::Nvfp4 => kk.nv.enqueue_gemv(stream, w.nvfp4(WHAT, name)?, act, y),
        SiteTy::Q8_0
        | SiteTy::F32
        | SiteTy::Mxfp8
        | SiteTy::Mxfp6
        | SiteTy::Fp8B128
        | SiteTy::Bf16 => Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: its gemv is `site::gemv`, on the f32 rows"),
        )),
        SiteTy::Q5_0 => Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: its gemv is `site::blocks32_gemv`, on the Q8Blocks32 rows"),
        )),
        // A backend's family, outside the card kernel table: no card path
        // reads a site of it.
        SiteTy::MlxA4 | SiteTy::MlxA8 | SiteTy::MlxA4h | SiteTy::MlxA8h => Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: no card launch reads it"),
        )),
    }
}

/// Whether four sites can take [`kgemv_quad_on`]: every one an NVFP4 site.
#[must_use]
pub fn kgemv_quad_fits(tys: [SiteTy; 4]) -> bool {
    tys.iter().all(|t| matches!(t, SiteTy::Nvfp4))
}

/// The four NVFP4 sites `parts` (an attention layer's q, output gate, k and v) against the
/// `act.m()` (1..=8) columns `act` in one launch, `ys[i]` the site `i`'s rows, token-major: each
/// value is [`kgemv_on`]'s for that site, bit for bit ([`Nvfp4Kernels::enqueue_gemv_quad`]). A site
/// of another type, or more than eight columns, is a named error; [`kgemv_quad_fits`] asks first.
pub fn kgemv_quad_on(
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    parts: [(SiteTy, &Weights, &str); 4],
    act: &Q8Act,
    ys: [&mut DeviceBuffer<f32>; 4],
) -> Result<(), GpuError> {
    const WHAT: &str = "site::kgemv_quad";
    fn weight<'w>(
        (ty, w, name): (SiteTy, &'w Weights, &str),
    ) -> Result<crate::mxfp4::Nvfp4Weight<'w>, GpuError> {
        match ty {
            SiteTy::Nvfp4 => w.nvfp4(WHAT, name),
            other => Err(GpuError::shape(
                WHAT,
                format!("{name} is {other}: the quad entry runs NVFP4 sites"),
            )),
        }
    }
    kk.nv.enqueue_gemv_quad(
        stream,
        [
            weight(parts[0])?,
            weight(parts[1])?,
            weight(parts[2])?,
            weight(parts[3])?,
        ],
        act,
        ys,
    )
}

/// Whether one launch runs the sites of types `tys` over the same `k`-value BF16 columns
/// ([`w4a16_quad_on`]): every one NVFP4 at a multiple of 128 values, or every one Q4_K at a
/// multiple of 256 values. [`a16_fits`] asks for a site alone.
#[must_use]
pub fn w4a16_fits(tys: &[SiteTy], k: usize) -> bool {
    (k.is_multiple_of(128) && tys.iter().all(|t| *t == SiteTy::Nvfp4))
        || (k.is_multiple_of(256) && tys.iter().all(|t| *t == SiteTy::Q4K))
}

/// Whether [`a16_on`] runs a site of type `ty` over BF16 columns of `k` values: NVFP4 and Q8_0 at a
/// multiple of 128 values, Q4_K, Q3_K, Q2_K, Q2_0 and the IQ types at one of 256.
#[must_use]
pub fn a16_fits(ty: SiteTy, k: usize) -> bool {
    match ty {
        SiteTy::Nvfp4 | SiteTy::Q8_0 => k > 0 && k.is_multiple_of(128),
        SiteTy::Q4K => k > 0 && k.is_multiple_of(256),
        SiteTy::Q3K => RawA16Kernels::takes(GgmlType::Q3_K, k),
        other => other.one_expert_sel() && RawA16Kernels::takes(other.ggml(), k),
    }
}

/// Whether the gemv of the resident weight `name` is one launch over the f32 rows themselves, which holds no form and no
/// staging a [`ByName`] shares: a BF16 site's. A name `w` does not hold is a named error.
pub(crate) fn reads_rows_alone(w: &Weights, name: &str) -> Result<bool, GpuError> {
    let weight = w.resident("site::reads_rows_alone", name)?;
    Ok(matches!(weight, DevWeight::Bf16 { .. }))
}

/// Whether [`narrow_on`] runs the resident weight `name`: a Q8_0 site over rows of a multiple
/// of 128 values. A name `w` does not hold is a named error.
pub fn narrow_fits(w: &Weights, name: &str) -> Result<bool, GpuError> {
    let weight = w.resident("site::narrow_fits", name)?;
    Ok(matches!(weight, DevWeight::Q8_0 { .. }) && weight.k().is_multiple_of(128))
}

/// `y = W · x` for the resident weight `name` over the `m` (1..=16) BF16 columns `xb` (`x`'s
/// values packed two a word, `Elem::enqueue_to_bf16_pairs`), token-major, on the BF16 tensor
/// cores with a row's values split over eight warps: Q8_0 `q8_0_w8a16`. A served arm of the f32
/// gemv: its products are rounded to BF16, and a column's bits are the same at every `m`, so a
/// step and a verify that both run it agree bit for bit. A site [`narrow_fits`] does not hold is
/// refused by name.
pub fn narrow_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    (w, name): (&Weights, &str),
    xb: &DeviceBuffer<f32>,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::narrow";
    gpu.q8f32()
        .enqueue_q8_0_w8a16(stream, q8_0_planes(w, WHAT, name)?, xb, m, y)
}

/// Whether [`join_on`] runs the sites `coded` and `wide` of one input in one launch: every
/// `coded` one resident as Q8_0 and every `wide` one as BF16, all of one width in whole steps of
/// 256 values. A name `w` does not hold is a named error.
pub fn join_fits(w: &Weights, coded: [&str; 3], wide: [&str; 2]) -> Result<bool, GpuError> {
    const WHAT: &str = "site::join_fits";
    let k = w.resident(WHAT, coded[0])?.k();
    let mut fits = k > 0 && k.is_multiple_of(256);
    for name in coded {
        let weight = w.resident(WHAT, name)?;
        fits &= matches!(weight, DevWeight::Q8_0 { .. }) && weight.k() == k;
    }
    for name in wide {
        let weight = w.resident(WHAT, name)?;
        fits &= matches!(weight, DevWeight::Bf16 { .. }) && weight.k() == k;
    }
    Ok(fits)
}

/// A site of a [`join_on`] launch: a resident weight's name and its output.
pub type JoinSite<'a> = (&'a str, &'a mut DeviceBuffer<f32>);

/// The one-column products over `x` of three Q8_0 sites `coded` and of two BF16 ones `wide` in one
/// launch, each output bit for bit its own gemv's ([`resident_gemv`]; [`crate::dense_join`]).
/// Sites [`join_fits`] does not hold are refused by name.
pub fn join_on(
    stream: &cuda_core::CudaStream,
    kernels: &DenseJoinKernels,
    w: &Weights,
    x: &DeviceBuffer<f32>,
    [a, b, c]: [JoinSite<'_>; 3],
    [d, e]: [JoinSite<'_>; 2],
) -> Result<(), GpuError> {
    const WHAT: &str = "site::join";
    let q8 = |(name, y)| -> Result<Q8Site<'_>, GpuError> {
        Ok(Q8Site {
            planes: q8_0_planes(w, WHAT, name)?,
            y,
        })
    };
    let bf16 = |(name, y)| -> Result<Bf16Site<'_>, GpuError> {
        match w.resident(WHAT, name)? {
            DevWeight::Bf16 { w, .. } => Ok(Bf16Site { w, y }),
            _ => Err(GpuError::tensor(WHAT, name, "a BF16 weight")),
        }
    };
    kernels.enqueue(stream, [q8(a)?, q8(b)?, q8(c)?], [bf16(d)?, bf16(e)?], x)
}

/// Whether [`join_wide_on`] runs the sites `names` of one input in one launch with the bits of
/// their own products: every one resident as BF16, all of one width in whole steps of 256 values,
/// their words 16-byte aligned (the vector walk of `enqueue_bf16_gemv_mcol`). A name `w` does not
/// hold is a named error.
pub fn join_wide_fits(w: &Weights, names: &[&str]) -> Result<bool, GpuError> {
    const WHAT: &str = "site::join_wide_fits";
    let mut width = None;
    for name in names {
        let weight = w.resident(WHAT, name)?;
        let k = weight.k();
        let DevWeight::Bf16 { w, .. } = weight else {
            return Ok(false);
        };
        let aligned = w.buf().cu_deviceptr().is_multiple_of(16);
        if !aligned || k == 0 || !k.is_multiple_of(256) || width.is_some_and(|other| other != k) {
            return Ok(false);
        }
        width = Some(k);
    }
    Ok(width.is_some())
}

/// The products over the first `m` (1..=8) columns of `x` of two or four BF16 sites in one launch,
/// token-major, each output bit for bit its own gemv's ([`crate::dense_join`]). Sites
/// [`join_wide_fits`] does not hold are refused by name.
pub fn join_wide_on<const N: usize>(
    stream: &cuda_core::CudaStream,
    kernels: &DenseJoinKernels,
    w: &Weights,
    (x, m): (&DeviceBuffer<f32>, usize),
    sites: [JoinSite<'_>; N],
) -> Result<(), GpuError> {
    const WHAT: &str = "site::join_wide";
    let mut wide = Vec::with_capacity(N);
    for (name, y) in sites {
        match w.resident(WHAT, name)? {
            DevWeight::Bf16 { w, .. } => wide.push(Bf16Site { w, y }),
            _ => return Err(GpuError::tensor(WHAT, name, "a BF16 weight")),
        }
    }
    kernels.enqueue_wide(stream, &mut wide, x, m)
}

/// The BF16 columns [`a16_on`] and [`w4a16_quad_on`] read: `out` holds `x`'s first `n` values as
/// BF16 pairs in f32 storage (`Nvfp4Kernels::enqueue_bf16_pairs`); a value that is not finite
/// raises the F32 product fault into `fault`.
pub fn bf16_pairs_on(
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    x: &DeviceBuffer<f32>,
    n: usize,
    fault: FaultSink,
    out: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    kk.nv.enqueue_bf16_pairs(stream, x, n, fault, out)
}

/// `y = W · x` for site `name` over the `m` (1..=[`W4A16_COLS`]) BF16 columns of `k` values `xb`
/// ([`bf16_pairs_on`]), token-major, on the BF16 tensor cores, each row of the weight read and
/// decoded once for every column: a served arm, the gemv's values within the BF16 rounding of the
/// columns and, for the types [`crate::raw_a16`] and [`narrow_on`] run, of the weights. A site
/// [`a16_fits`] does not hold is a named error.
///
/// [`W4A16_COLS`]: crate::mxfp4::W4A16_COLS
pub fn a16_on(
    gpu: &Gpu,
    kk: &KGemvKernels,
    site: (SiteTy, &Weights, &str),
    xb: &DeviceBuffer<f32>,
    dims: (usize, usize),
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    a16_beside(gpu, gpu.stream(), kk, site, xb, dims, y)
}

/// [`a16_on`] on `stream`, which the caller orders after the columns' writer and before the
/// output's readers.
pub fn a16_beside(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    xb: &DeviceBuffer<f32>,
    (m, k): (usize, usize),
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::a16";
    if !a16_fits(ty, k) {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty} over {k} values: no BF16 entry reads it"),
        ));
    }
    match ty {
        SiteTy::Nvfp4 => kk
            .nv
            .enqueue_w4a16(stream, w.nvfp4(WHAT, name)?, xb, (m, k), y),
        SiteTy::Q4K => kk
            .nv
            .enqueue_q4k_w4a16(stream, kq(w, WHAT, name)?, xb, (m, k), y),
        SiteTy::Q8_0 => narrow_on(gpu, stream, (w, name), xb, m, y),
        raw => kk.a16.enqueue(
            stream,
            (raw.ggml(), kq(w, WHAT, name)?),
            xb,
            (m, k),
            A16Order::TokenMajor,
            y,
        ),
    }
}

/// Quantize the first `m` rows of `x` side by side into `act` on `stream`, for the launches of
/// [`side_by_side`]: a fault raises into `fault`.
pub(crate) fn stand(
    stream: &CudaStream,
    kk: &KGemvKernels,
    (x, m): (&DeviceBuffer<f32>, usize),
    act: &mut Q8Cols,
    fault: FaultSink,
) -> Result<(), GpuError> {
    kk.kq.cols4.enqueue_quantize(stream, x, m, act, fault)
}

/// `y = W · act` on `stream` for site `name` of type `ty` ([`narrow::INTERLEAVED`]) over the rows
/// `act` holds side by side, token-major: the bits of [`kgemv`] at one row, row by row, each weight
/// read and decoded once.
pub(crate) fn side_by_side(
    stream: &CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Cols,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let w = kq(w, "site::side_by_side", name)?;
    kk.kq.cols4.enqueue(stream, ty.ggml(), (w, act), y)
}

/// Whether [`a16_with_kv_on`] runs a site of type `ty` and two of types `kv` over the same BF16 columns of `k` values in one
/// launch: a type [`crate::raw_a16`] reads beside two Q8_0 ones.
#[must_use]
pub fn a16_with_kv_fits(ty: SiteTy, kv: [SiteTy; 2], k: usize) -> bool {
    let raw = !matches!(ty, SiteTy::Nvfp4 | SiteTy::Q4K | SiteTy::Q8_0);
    raw && a16_fits(ty, k) && kv == [SiteTy::Q8_0; 2]
}

/// [`a16_on`] of the site `name` of type `ty` and of the two Q8_0 sites `kv` over the same columns in one launch, `ys` in
/// that order, each output bit for bit its own launch's: a grouped-query layer's k and v have too few rows to fill a card.
/// Sites [`a16_with_kv_fits`] does not hold are a named error.
pub fn a16_with_kv_on(
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    kv: [&str; 2],
    xb: &DeviceBuffer<f32>,
    (m, k): (usize, usize),
    ys: [&mut DeviceBuffer<f32>; 3],
) -> Result<(), GpuError> {
    const WHAT: &str = "site::a16_with_kv";
    if !a16_with_kv_fits(ty, [SiteTy::Q8_0; 2], k) {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty} over {k} values: no entry runs two Q8_0 sites beside it"),
        ));
    }
    let planes = [q8_0_planes(w, WHAT, kv[0])?, q8_0_planes(w, WHAT, kv[1])?];
    let weight = (ty.ggml(), kq(w, WHAT, name)?);
    kk.a16
        .enqueue_with_kv(stream, weight, planes, xb, (m, k), ys)
}

/// [`a16_on`] of an NVFP4 or Q4_K site writing row-major `y[r * m + c]` directly (for output heads
/// without a transpose). Another type is a named error.
pub fn w4a16_rm_on(
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    xb: &DeviceBuffer<f32>,
    (m, k): (usize, usize),
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::w4a16_rm";
    match ty {
        SiteTy::Nvfp4 => kk
            .nv
            .enqueue_w4a16_rm(stream, w.nvfp4(WHAT, name)?, xb, (m, k), y),
        SiteTy::Q4K => kk
            .nv
            .enqueue_q4k_w4a16_rm(stream, kq(w, WHAT, name)?, xb, (m, k), y),
        other => Err(GpuError::shape(
            WHAT,
            format!("{name} is {other}: the W4A16 entry runs NVFP4 or Q4_K sites"),
        )),
    }
}

/// Arguments for [`gated_w4a16_bf16`]: weights, `(gate, up, down)` sites, activation rule, the
/// BF16 stage, dimensions `(m, hidden, ff)`, scratch buffers `(g, u, y)`, and fault sink.
pub struct GatedW4Bf16Args<'a> {
    pub w: &'a Weights,
    pub sites: [(SiteTy, &'a str); 3],
    pub act: crate::kquant::Act,
    /// The block's input rows as BF16 pairs on entry; a block of split launches leaves the down's
    /// input rows in it.
    pub stage: &'a mut DeviceBuffer<f32>,
    pub m: usize,
    pub hidden: usize,
    pub ff: usize,
    pub g: &'a mut DeviceBuffer<f32>,
    pub u: &'a mut DeviceBuffer<f32>,
    pub y: &'a mut DeviceBuffer<f32>,
    pub fault: FaultSink,
}

/// A gated block `y = down · act(gate · x, up · x)` over the BF16 columns `args.stage` holds. Where
/// `gate` and `up` share NVFP4 or Q4_K and `ff` is even, two launches: the fused
/// `*_w4a16_gate_up_act_bf16` into `args.g`, then the down into `args.y`. Else four: gate and up
/// ([`a16_on`]) into `args.g` and `args.u`, their activation's BF16 pairs over the stage they have
/// both read, then the down.
pub fn gated_w4a16_bf16(
    gpu: &Gpu,
    k: &ByNameKernels,
    args: GatedW4Bf16Args<'_>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::gated_w4a16_bf16";
    let GatedW4Bf16Args {
        w,
        sites: [gate, up, down],
        act,
        stage,
        m,
        hidden,
        ff,
        g,
        u,
        y,
        fault,
    } = args;
    let (kk, stream) = (&k.kgemv, gpu.stream());
    if ff.is_multiple_of(2) && gate.0 == up.0 {
        match gate.0 {
            SiteTy::Nvfp4 => {
                kk.nv.enqueue_w4a16_gate_up_act_bf16(
                    stream,
                    crate::mxfp4::W4a16GateUpArgs {
                        gate: w.nvfp4(WHAT, gate.1)?,
                        up: w.nvfp4(WHAT, up.1)?,
                        xb: stage,
                        m,
                        k: hidden,
                        act,
                        fault,
                        out: g,
                    },
                )?;
                return a16_on(gpu, kk, (down.0, w, down.1), g, (m, ff), y);
            }
            SiteTy::Q4K => {
                kk.nv.enqueue_q4k_w4a16_gate_up_act_bf16(
                    stream,
                    crate::mxfp4::W4a16GateUpArgs {
                        gate: kq(w, WHAT, gate.1)?,
                        up: kq(w, WHAT, up.1)?,
                        xb: stage,
                        m,
                        k: hidden,
                        act,
                        fault,
                        out: g,
                    },
                )?;
                return a16_on(gpu, kk, (down.0, w, down.1), g, (m, ff), y);
            }
            _ => {}
        }
    }
    a16_on(gpu, kk, (gate.0, w, gate.1), stage, (m, hidden), g)?;
    a16_on(gpu, kk, (up.0, w, up.1), stage, (m, hidden), u)?;
    kk.nv
        .enqueue_act_bf16_pairs(stream, (g, u), m * ff, act, fault, stage)?;
    a16_on(gpu, kk, (down.0, w, down.1), stage, (m, ff), y)
}

/// A gated block `y = down · act(gate · x, up · x)` over the `m` (1..=[`W4A16_COLS`]) columns of
/// `x` on the BF16 tensor cores: the columns' BF16 pairs into `stage`, then [`gated_w4a16_bf16`].
/// Every product is token-major. A served arm: each the gemv's within [`a16_on`]'s rounding.
///
/// [`W4A16_COLS`]: crate::mxfp4::W4A16_COLS
pub fn gated_w4a16(
    gpu: &Gpu,
    k: &ByNameKernels,
    (w, sites, act): (&Weights, [(SiteTy, &str); 3], crate::kquant::Act),
    (x, m): (&DeviceBuffer<f32>, usize),
    (hidden, ff): (usize, usize),
    (g, u, stage, y): GatedW4Io<'_>,
    fault: FaultSink,
) -> Result<(), GpuError> {
    bf16_pairs_on(gpu.stream(), &k.kgemv, x, m * hidden, fault, stage)?;
    gated_w4a16_bf16(
        gpu,
        k,
        GatedW4Bf16Args {
            w,
            sites,
            act,
            stage,
            m,
            hidden,
            ff,
            g,
            u,
            y,
            fault,
        },
    )
}

/// [`gated_w4a16`]'s buffers: the gate's and the up's rows, the BF16 stage (the wider input's
/// pairs) and the output.
pub type GatedW4Io<'a> = (
    &'a mut DeviceBuffer<f32>,
    &'a mut DeviceBuffer<f32>,
    &'a mut DeviceBuffer<f32>,
    &'a mut DeviceBuffer<f32>,
);

/// [`a16_on`] over four NVFP4 or four Q4_K sites of one input in one launch:
/// an attention layer's q, output gate, k and v.
pub fn w4a16_quad_on(
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    parts: [(SiteTy, &Weights, &str); 4],
    xb: &DeviceBuffer<f32>,
    (m, k): (usize, usize),
    ys: [&mut DeviceBuffer<f32>; 4],
) -> Result<(), GpuError> {
    const WHAT: &str = "site::w4a16_quad";
    if parts.iter().all(|(ty, _, _)| *ty == SiteTy::Q4K) {
        return kk.nv.enqueue_q4k_w4a16_quad(
            stream,
            [
                kq(parts[0].1, WHAT, parts[0].2)?,
                kq(parts[1].1, WHAT, parts[1].2)?,
                kq(parts[2].1, WHAT, parts[2].2)?,
                kq(parts[3].1, WHAT, parts[3].2)?,
            ],
            xb,
            (m, k),
            ys,
        );
    }
    kk.nv.enqueue_w4a16_quad(
        stream,
        [
            w4a16_weight(WHAT, parts[0])?,
            w4a16_weight(WHAT, parts[1])?,
            w4a16_weight(WHAT, parts[2])?,
            w4a16_weight(WHAT, parts[3])?,
        ],
        xb,
        (m, k),
        ys,
    )
}

fn w4a16_weight<'w>(
    what: &'static str,
    (ty, w, name): (SiteTy, &'w Weights, &str),
) -> Result<crate::mxfp4::Nvfp4Weight<'w>, GpuError> {
    match ty {
        SiteTy::Nvfp4 => w.nvfp4(what, name),
        other => Err(GpuError::shape(
            what,
            format!("{name} is {other}: the W4A16 entry runs NVFP4 sites"),
        )),
    }
}

/// `y = W · act` for Q5_0 site `name` over the `act.m()` columns of the
/// `Q8Blocks32` rows `act`, row-major (`y[r · m + c]`). The weight is the
/// packed plane [`Weights::load_where`] uploads (`pack_q5_0`, the one
/// owner). The site is one expert: `row0 = 0`, `n_rows` the plane's rows,
/// `col0 = 0`, `y0 = 0`. A missing packed weight, another type, or a plane
/// the quantizer's columns do not match is a named error.
pub fn blocks32_gemv(
    gpu: &Gpu,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Blocks32,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    blocks32_gemv_on(gpu, gpu.stream(), (ty, w, name), act, y)
}

/// [`blocks32_gemv`] on `stream`, ordered by the caller before its consumers.
pub fn blocks32_gemv_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Blocks32,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::blocks32_gemv";
    let SiteTy::Q5_0 = ty else {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: `site::blocks32_gemv` runs a Q5_0 site"),
        ));
    };
    let wt = q5_0_weight(w, WHAT, name)?;
    gpu.q5()
        .enqueue_gemv_q5_0(stream, wt, act, 0, wt.rows(), 0, act.m(), y, 0)
}

/// `y = W · act` for NVFP4 site `name` whose row width is no multiple of 256 ([`reads_at`]) over
/// the `act.m()` (1..=8) columns of the `Q8Blocks32` rows `act`, token-major (`y[c · rows + r]`):
/// `nvfp4_gemv_sel32` over the planes as a stack of one expert, every column's id 0, times the
/// tensor's scale. A site of another type, a weight that is not NVFP4 planes, a width other than
/// the activation's and more columns than the ids hold are refused by name.
pub fn nvfp4_sel32_gemv(
    gpu: &Gpu,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Blocks32,
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    nvfp4_sel32_gemv_on(gpu.stream(), kk, (ty, w, name), act, fault, y)
}

/// [`nvfp4_sel32_gemv`] on `stream`, ordered by the caller before its consumers.
pub fn nvfp4_sel32_gemv_on(
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Blocks32,
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::nvfp4_sel32_gemv";
    let SiteTy::Nvfp4 = ty else {
        return Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: `site::nvfp4_sel32_gemv` runs an NVFP4 site"),
        ));
    };
    let DevWeight::Nvfp4 { qs, e, scales, .. } = w.resident(WHAT, name)? else {
        return Err(GpuError::tensor(WHAT, name, "an NVFP4 weight"));
    };
    let m = act.m();
    if m > KGEMV_COLS {
        return Err(GpuError::shape(
            WHAT,
            format!("{name}: {m} columns; the site's ids hold {KGEMV_COLS}"),
        ));
    }
    kk.nvsel.enqueue_sel32(
        stream,
        &Nvfp4Down {
            w: Nvfp4Stack { qs, e, scales },
            act,
            sel: &kk.one,
            n_slots: m,
            rows_per_expert: qs.rows(),
            slots_per_col: m,
        },
        fault,
        y,
    )
}

/// The most columns a [`ByName`] projection runs: the K-quant gemv's.
pub const BY_NAME_COLS: usize = KGEMV_COLS;

/// The launches a [`ByName::gemv`] of a whole weight of type `ty` over `m`
/// columns makes beyond the one an f32-row site makes, on a device of
/// `beside` ([`Gpu::beside`]): a K-quant, raw-block or NVFP4 site quantizes its columns into q8_1 rows first, and where
/// those stand one after another ([`narrow::by_name`]) a type whose gemv is
/// row-major ([`kgemv_order`]) copies its result token-major past one column.
/// A body counts its captured walk's launches by this and the weights'
/// resident types and widths, `k` values a row.
#[must_use]
pub fn by_name_extra((ty, k): (SiteTy, usize), m: usize, beside: narrow::Beside) -> usize {
    match narrow::by_name(ty.ggml(), m, beside) {
        None => 0,
        Some(Narrow::Interleaved(_)) => 1,
        Some(Narrow::Columns(m)) => {
            1 + usize::from(m > 1 && cols_order(ty, k / 256, m) == Some(Order::RowMajor))
        }
    }
}

/// How [`kgemv_cols_on`] lays `m` columns of `n_sb` super-blocks out: as [`kgemv_order`] says of the
/// type, but for a Q6_K site of an odd count past one column, whose launch is token-major.
fn cols_order(ty: SiteTy, n_sb: usize, m: usize) -> Option<Order> {
    match ty {
        SiteTy::Q6K if m > 1 && !n_sb.is_multiple_of(2) => Some(Order::TokenMajor),
        _ => kgemv_order(ty),
    }
}

/// [`kgemv_on`] at every column count, laid out as [`cols_order`] says: a Q6_K site of an odd
/// super-block count past one column, which [`kgemv_on`] refuses, runs as a stack of one expert every
/// column names, its weights read once ([`Q6kSelKernels::enqueue_gemv_q6k_sel_cols`]).
#[allow(
    clippy::too_many_arguments,
    reason = "the card, the stream, the kernels, the site, the activation, the sink and the output (rust-quality R8)"
)]
fn kgemv_cols_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    kk: &KGemvKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Act,
    fault: FaultSink,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let m = act.m();
    if cols_order(ty, act.n_sb(), m) == kgemv_order(ty) {
        return kgemv_on(gpu, stream, kk, (ty, w, name), act, fault, y);
    }
    let wt = kq(w, "site::kgemv_cols_on", name)?;
    kk.q6
        .enqueue_gemv_q6k_sel_cols(stream, wt, act, &kk.one, m, wt.rows(), y)
}

/// The launches a [`ByName`] projection makes beyond the f32-row gemv: the
/// K-quant `_sel` family and the row-major copy into token-major rows.
pub struct ByNameKernels {
    pub(crate) kgemv: KGemvKernels,
    tm: TokenMajor,
}

impl ByNameKernels {
    /// Load the K-quant family and the token-major copy into `gpu`'s
    /// context. Load-time only.
    pub fn load(gpu: &Gpu) -> Result<ByNameKernels, GpuError> {
        Ok(ByNameKernels {
            kgemv: KGemvKernels::load(gpu)?,
            tm: TokenMajor::load(gpu.context())?,
        })
    }

    /// The device bytes the kernels hold beside their modules: the K-quant
    /// family's one-expert ids.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.kgemv.device_bytes()
    }

    /// The K-quant family's kernels, what a one-row site's [`kgemv`] takes.
    #[must_use]
    pub fn kgemv(&self) -> &KGemvKernels {
        &self.kgemv
    }
}

/// [`kgemv_cols_on`] into token-major rows, `y[c · rows + r]` (the layout [`gemm`]
/// writes), whatever the launch's order: a row-major gemv of more than
/// one column writes `stage` (`rows · act.m()` values) and copies it
/// token-major; any other writes `y` itself. Each column is the type's
/// one-column launch on that column bit for bit.
#[allow(
    clippy::too_many_arguments,
    reason = "the card, the stream, the kernels, the site, the activation, the sink, the staging and the output (rust-quality R8)"
)]
pub fn kgemv_tokens_on(
    gpu: &Gpu,
    stream: &cuda_core::CudaStream,
    k: &ByNameKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Act,
    fault: FaultSink,
    stage: &mut DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::kgemv_tokens_on";
    let m = act.m();
    if m > 1 && cols_order(ty, act.n_sb(), m) == Some(Order::RowMajor) {
        let rows = w.resident(WHAT, name)?.rows();
        kgemv_cols_on(gpu, stream, &k.kgemv, (ty, w, name), act, fault, stage)?;
        return k.tm.enqueue(stream, stage, rows, m, y);
    }
    kgemv_cols_on(gpu, stream, &k.kgemv, (ty, w, name), act, fault, y)
}

/// [`kgemv_cols_on`] into row-major rows, `y[r · m + c]` (the layout a head's argmax reads), whatever
/// the launch's order: a token-major gemv of more than one column writes `stage` (`rows ·
/// act.m()` values) and copies it row-major; any other writes `y` itself. The values are
/// [`kgemv_tokens_on`]'s.
#[allow(
    clippy::too_many_arguments,
    reason = "the card, the kernels, the site, the activation, the sink, the staging and the output (rust-quality R8)"
)]
pub fn kgemv_rows(
    gpu: &Gpu,
    k: &ByNameKernels,
    (ty, w, name): (SiteTy, &Weights, &str),
    act: &Q8Act,
    fault: FaultSink,
    stage: &mut DeviceBuffer<f32>,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let (m, stream) = (act.m(), gpu.stream());
    if m > 1 && cols_order(ty, act.n_sb(), m) == Some(Order::TokenMajor) {
        let rows = w.resident("site::kgemv_rows", name)?.rows();
        kgemv_cols_on(gpu, stream, &k.kgemv, (ty, w, name), act, fault, stage)?;
        // `y[r · m + c] = stage[c · rows + r]`: the copy of an `m`-row, `rows`-column matrix with the
        // two counts as `token_major`'s `rows` and `m`.
        return k.tm.enqueue(stream, stage, m, rows, y);
    }
    kgemv_cols_on(gpu, stream, &k.kgemv, (ty, w, name), act, fault, y)
}

/// Where a [`ByName`] projection's output goes: column `c`, row `r` to
/// `y[c · stride + at + r]`. A whole weight into its own buffer is
/// `stride = rows, at = 0` ([`Out::whole`]); a part of a stack the consumer
/// reads joined is its row offset `at` in the joined stride.
pub struct Out<'y> {
    pub y: &'y mut DeviceBuffer<f32>,
    pub at: usize,
    pub stride: usize,
}

impl<'y> Out<'y> {
    /// The weight's own rows, token-major, from the start of `y`.
    pub fn whole(y: &'y mut DeviceBuffer<f32>) -> Out<'y> {
        Out {
            y,
            at: 0,
            stride: 0,
        }
    }

    /// Rows `at ..` of each `stride`-value column of `y`.
    pub fn part(y: &'y mut DeviceBuffer<f32>, at: usize, stride: usize) -> Out<'y> {
        Out { y, at, stride }
    }
}

/// The one by-name dense projection for a body that names a weight and
/// leaves its type to the file: any dense family of the kernel table but
/// Q5_0 over `1 ..= `[`BY_NAME_COLS`] columns, token-major, into a whole
/// buffer or a part of a joined layout. The f32-row families are
/// [`resident_gemv_cols`]'s launches; a K-quant or NVFP4 site quantizes the
/// columns into the q8_1 form of its width, runs [`kgemv`] and copies a
/// row-major result token-major ([`kgemv_order`]); two to eight columns of a Q4_K,
/// Q5_K, Q6_K or raw-block site are quantized interleaved instead and take [`crate::cols4`]'s
/// launch, token-major itself. Each column is the site's one-column launch on that row bit for bit.
///
/// Which form a launch reads is [`narrow::by_name`]'s rule, and the forms a unit
/// holds are what its launches' rules read over its sites ([`narrow::Forms`]).
pub struct ByName {
    acts: Vec<Q8Act>,
    /// The interleaved form of two columns and more, one a width.
    cols: Vec<Q8Cols>,
    /// A row-major gemv's output, or a part before its strided copy:
    /// `rows · columns` values at the widest site.
    stage: DeviceBuffer<f32>,
    /// The token-major rows of a part that reads the columns one after another, before its strided copy.
    rows: DeviceBuffer<f32>,
}

impl ByName {
    /// The forms and staging for the K-quant and NVFP4 sites among `names`
    /// (resident in `w`) at each column count `1 ..= cols` (`cols` at most
    /// [`BY_NAME_COLS`]), each launched by its own name ([`ByName::gemv`]); a body
    /// of only f32-row sites holds none. Load-time only.
    pub fn for_sites<'n>(
        gpu: &Gpu,
        w: &Weights,
        names: impl IntoIterator<Item = &'n str>,
        cols: usize,
    ) -> Result<ByName, GpuError> {
        const WHAT: &str = "site::ByName::for_sites";
        let mut sites = Vec::new();
        let mut widest = 0usize;
        for name in names {
            let weight = w.resident(WHAT, name)?;
            if let Some(ty) = of_resident(weight) {
                widest = widest.max(weight.rows());
                sites.push((ty.ggml(), weight.k() as u64));
            }
        }
        let forms = narrow::Forms::by_name(sites, cols, gpu.beside());
        ByName::over(gpu, &forms, widest, cols)
    }

    /// The forms `forms`, and the staging of `cols` (1..=[`BY_NAME_COLS`]) columns of weights of up
    /// to `widest` rows. Load-time only.
    pub(crate) fn over(
        gpu: &Gpu,
        forms: &narrow::Forms,
        widest: usize,
        cols: usize,
    ) -> Result<ByName, GpuError> {
        if !(1..=BY_NAME_COLS).contains(&cols) {
            return Err(GpuError::shape(
                "site::ByName",
                format!("{cols} columns; a by-name unit runs 1..={BY_NAME_COLS}"),
            ));
        }
        let stream = gpu.stream();
        let mut acts: Vec<Q8Act> = Vec::new();
        let mut inter: Vec<Q8Cols> = Vec::new();
        for (form, k) in forms.iter() {
            let k = k as usize;
            match form {
                Narrow::Columns(1) => acts.push(Q8Act::with_k(stream, 1, k)?),
                Narrow::Columns(m) => acts.push(Q8Act::with_slots(stream, m, k)?),
                Narrow::Interleaved(room) => inter.push(Q8Cols::new(stream, k, room)?),
            }
        }
        Ok(ByName {
            acts,
            cols: inter,
            stage: DeviceBuffer::zeroed(stream, (widest * cols).max(1))?,
            rows: DeviceBuffer::zeroed(stream, (widest * cols).max(1))?,
        })
    }

    /// Device bytes of the forms and the staging.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.acts.iter().map(Q8Act::device_bytes).sum::<usize>()
            + self.cols.iter().map(Q8Cols::device_bytes).sum::<usize>()
            + self.stage.num_bytes()
            + self.rows.num_bytes()
    }

    /// `out = W · x` for the resident weight `name`, by the site type of its
    /// resident form, over the first `m` (1..=[`BY_NAME_COLS`]) columns of
    /// the f32 rows `x`; a fault of the quantization raises into layer
    /// `layer`'s sink. `k` is read only by a K-quant, raw-block or NVFP4 site, `g32`
    /// only by an F32 site past eight columns, which no unit here has
    /// ([`resident_gemv_cols`]). A Q5_0 site, a
    /// form the load made no q8_1 rows for, or a part past the output's
    /// stride is refused by name.
    #[allow(
        clippy::too_many_arguments,
        reason = "the projection, the card, the kernels, the site, the layer, the input, its columns and the output (rust-quality R8)"
    )]
    pub fn gemv(
        &mut self,
        gpu: &Gpu,
        kernels: (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
        site: (&Weights, &str),
        layer: usize,
        x: &DeviceBuffer<f32>,
        m: usize,
        out: Out<'_>,
    ) -> Result<(), GpuError> {
        let fault = gpu.layer_sink(layer)?;
        self.gemv_on(gpu, gpu.stream(), kernels, site, fault, x, m, out)
    }

    /// [`ByName::gemv`] on `stream`, which the caller orders before the
    /// output's readers, a fault of the quantization raising into `fault`.
    /// Two projections on two streams at once hold a `ByName` each: a form
    /// and the staging are one projection's.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the stream, the kernels, the site, the sink, the rows, their count and the output (rust-quality R8)"
    )]
    pub fn gemv_on(
        &mut self,
        gpu: &Gpu,
        stream: &cuda_core::CudaStream,
        (k, g32): (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
        (w, name): (&Weights, &str),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        out: Out<'_>,
    ) -> Result<(), GpuError> {
        let mut written = narrow::Written::default();
        let kernels = (k, g32);
        self.part_on(
            gpu,
            stream,
            kernels,
            (w, name),
            (fault, &mut written),
            x,
            m,
            out,
        )
    }

    /// The form [`ByName::gemv`] quantizes `m` columns of the resident weight
    /// `name` into, for a launch that writes it beside its rows
    /// (`NormGateKernels::enqueue_norm_gate_into`), and the word that it is
    /// written, for [`ByName::part_on`] behind that launch; `None` for a site
    /// that reads no q8_1 rows. A form the load did not make is refused by name.
    pub(crate) fn form(
        &mut self,
        gpu: &Gpu,
        (w, name): (&Weights, &str),
        m: usize,
    ) -> Result<Option<(NormOut<'_>, narrow::Written)>, GpuError> {
        const WHAT: &str = "site::ByName::form";
        let weight = w.resident(WHAT, name)?;
        let (ty, k) = (resident_ty(WHAT, (None, weight, name))?, weight.k());
        let Some((form, written)) = narrow::filled(ty.ggml(), m, gpu.beside()) else {
            return Ok(None);
        };
        let form = match form {
            Narrow::Interleaved(_) => NormOut::Cols4(held_cols(WHAT, &mut self.cols, name, k)?),
            Narrow::Columns(m) => NormOut::Q8(held_act(WHAT, &mut self.acts, name, (k, m))?),
        };
        Ok(Some((form, written)))
    }

    /// [`ByName::gemv_on`] of the resident weights `parts` of one width over the same rows `x`:
    /// each writes its rows, from the first `parts` gives it, of the `stride`-value columns of
    /// `y`. The rows are quantized once a form, for every part that reads it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the stream, the kernels, the parts, the sink, the rows, their count and the joined output (rust-quality R8)"
    )]
    pub fn gemv_parts_on(
        &mut self,
        gpu: &Gpu,
        stream: &cuda_core::CudaStream,
        kernels: (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
        (w, parts): (&Weights, &[(String, usize)]),
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        (y, stride): (&mut DeviceBuffer<f32>, usize),
    ) -> Result<(), GpuError> {
        let mut written = narrow::Written::default();
        for (name, at) in parts {
            let out = Out::part(y, *at, stride);
            self.part_on(
                gpu,
                stream,
                kernels,
                (w, name),
                (fault, &mut written),
                x,
                m,
                out,
            )?;
        }
        Ok(())
    }

    /// [`ByName::gemv_on`] of the resident weights `outs` names, all of one width, over the same rows
    /// `x`, each into its own buffer. The rows are quantized once a form, for every weight that reads it.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the stream, the kernels, the weights, the sink, the rows, their count and the outputs (rust-quality R8)"
    )]
    pub fn gemv_each_on<'y>(
        &mut self,
        gpu: &Gpu,
        stream: &cuda_core::CudaStream,
        kernels: (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
        w: &Weights,
        fault: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        outs: impl IntoIterator<Item = (&'y str, &'y mut DeviceBuffer<f32>)>,
    ) -> Result<(), GpuError> {
        let mut written = narrow::Written::default();
        for (name, y) in outs {
            self.part_on(
                gpu,
                stream,
                kernels,
                (w, name),
                (fault, &mut written),
                x,
                m,
                Out::whole(y),
            )?;
        }
        Ok(())
    }

    /// [`ByName::gemv_on`], where `written` names the forms of the weight's width that hold `x`'s `m`
    /// columns already ([`ByName::form`]'s, once its launch is enqueued); the one this weight reads is
    /// added.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the stream, the kernels, the site, the sink, the rows, their count and the output (rust-quality R8)"
    )]
    pub(crate) fn part_on(
        &mut self,
        gpu: &Gpu,
        stream: &cuda_core::CudaStream,
        (k, g32): (Option<&ByNameKernels>, Option<&Gemm32Kernels>),
        (w, name): (&Weights, &str),
        (fault, written): (FaultSink, &mut narrow::Written),
        x: &DeviceBuffer<f32>,
        m: usize,
        out: Out<'_>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "site::ByName::gemv";
        let weight = w.resident(WHAT, name)?;
        let ty = resident_ty(WHAT, (None, weight, name))?;
        let rows = weight.rows();
        let Out { y, at, stride } = out;
        let stride = if stride == 0 { rows } else { stride };
        if !(1..=BY_NAME_COLS).contains(&m) || at + rows > stride {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "{name}: {m} columns of {rows} rows at {at} of a {stride}-value column; \
                     a by-name unit runs 1..={BY_NAME_COLS} columns inside the stride"
                ),
            ));
        }
        let whole = at == 0 && stride == rows;
        let reads = narrow::by_name(ty.ggml(), m, gpu.beside());
        let held = reads.is_some_and(|form| {
            let held = written.holds(form);
            *written = written.with(form);
            held
        });
        match ty.reads() {
            Form::F32 | Form::Q8x32 => {
                if whole {
                    return launch(gpu, stream, g32, (None, w, name), x, m, y);
                }
                if m == 1 {
                    let mut win = WindowMut::<f32>::of_mut(y, at * size_of::<f32>(), rows)?;
                    return launch(gpu, stream, g32, (None, w, name), x, 1, &mut win);
                }
                launch(gpu, stream, g32, (None, w, name), x, m, &mut self.stage)?;
                scatter(stream, &self.stage, (rows, m), y, (at, stride))
            }
            Form::Q8x128 if matches!(reads, Some(Narrow::Interleaved(_))) => {
                let k = k.ok_or(GpuError::state(WHAT, "the by-name kernels"))?;
                let act = held_cols(WHAT, &mut self.cols, name, weight.k())?;
                let cols4 = &k.kgemv.kq.cols4;
                if !held {
                    cols4.enqueue_quantize(stream, x, m, act, fault)?;
                } else if act.cols() != m {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{name}: the form holds {} columns, not {m}", act.cols()),
                    ));
                }
                let site = (kq(w, WHAT, name)?, &*act);
                if whole {
                    return cols4.enqueue(stream, ty.ggml(), site, y);
                }
                cols4.enqueue(stream, ty.ggml(), site, &mut self.stage)?;
                scatter(stream, &self.stage, (rows, m), y, (at, stride))
            }
            Form::Q8x128 => {
                let k = k.ok_or(GpuError::state(WHAT, "the by-name kernels"))?;
                let act = held_act(WHAT, &mut self.acts, name, (weight.k(), m))?;
                if !held {
                    gpu.enqueue_quantize_q8_1_on(stream, x, act, fault)?;
                }
                let key = (ty, w, name);
                if m == 1 && !whole {
                    let mut win = WindowMut::<f32>::of_mut(y, at * size_of::<f32>(), rows)?;
                    return kgemv_on(gpu, stream, &k.kgemv, key, act, fault, &mut win);
                }
                if whole {
                    return kgemv_tokens_on(gpu, stream, k, key, act, fault, &mut self.stage, y);
                }
                let (stage, tokens) = (&mut self.stage, &mut self.rows);
                kgemv_tokens_on(gpu, stream, k, key, act, fault, stage, tokens)?;
                scatter(stream, tokens, (rows, m), y, (at, stride))
            }
            Form::Q8Blocks32 => Err(GpuError::shape(
                WHAT,
                format!(
                    "{name} is {ty}: its activation is the Q8Blocks32 form, which no by-name unit holds"
                ),
            )),
        }
    }

    /// Enqueue the quantization of the `m` rows of `k` values `x` on `stream` for a launch of the
    /// site `name` that the caller makes: the form it writes. A fault raises into `fault`.
    pub(crate) fn quantized(
        &mut self,
        (gpu, stream): (&Gpu, &cuda_core::CudaStream),
        name: &str,
        x: &DeviceBuffer<f32>,
        (m, k): (usize, usize),
        fault: FaultSink,
    ) -> Result<&Q8Act, GpuError> {
        let act = held_act("site::ByName::quantized", &mut self.acts, name, (k, m))?;
        gpu.enqueue_quantize_q8_1_on(stream, x, act, fault)?;
        Ok(act)
    }

    /// Whether `gate` and `up` are NVFP4 sites of one shape: the pair [`ByName::gate_up_swiglu`] runs
    /// as one launch at one column. Any other pair, or a name `w` does not hold, is no such pair (the
    /// caller runs the two projections and the SwiGLU, which name a missing weight themselves).
    #[must_use]
    pub fn gate_up_fused(&self, w: &Weights, gate: &str, up: &str) -> bool {
        let shape = |name: &str| {
            let weight = w.resident("site::ByName::gate_up_fused", name).ok()?;
            (of_resident(weight) == Some(SiteTy::Nvfp4)).then(|| (weight.rows(), weight.k()))
        };
        shape(gate).is_some() && shape(gate) == shape(up)
    }

    /// `glu = silu(gate · x) ⊙ (up · x)` over the one f32 row `x`, for a pair
    /// [`ByName::gate_up_fused`] holds: the row quantized to q8_1 once and one launch over both
    /// tensors, each value the by-name gemv's at that site followed by the SwiGLU entry's, bit for
    /// bit. A pair that is not such a pair, or a form the load made no q8_1 row of, is refused by
    /// name; a fault of the quantization raises into layer `layer`'s sink.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the kernels, the pair, the layer, the row and the output (rust-quality R8)"
    )]
    pub fn gate_up_swiglu(
        &mut self,
        gpu: &Gpu,
        kernels: Option<&ByNameKernels>,
        (w, gate, up): (&Weights, &str, &str),
        layer: usize,
        x: &DeviceBuffer<f32>,
        glu: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "site::ByName::gate_up_swiglu";
        if !self.gate_up_fused(w, gate, up) {
            return Err(GpuError::shape(
                WHAT,
                format!("{gate} and {up} are not NVFP4 sites of one shape"),
            ));
        }
        let k = kernels.ok_or(GpuError::state(WHAT, "the by-name kernels"))?;
        let wk = w.resident(WHAT, gate)?.k();
        let act = held_act(WHAT, &mut self.acts, gate, (wk, 1))?;
        let (stream, fault) = (gpu.stream(), gpu.layer_sink(layer)?);
        gpu.enqueue_quantize_q8_1_on(stream, x, act, fault)?;
        k.kgemv.nv.enqueue_gate_up_silu(
            stream,
            (w.nvfp4(WHAT, gate)?, w.nvfp4(WHAT, up)?),
            act,
            glu,
        )
    }
}

/// The q8_1 form of `m` columns of `k` values among `acts`, site `name`'s, or a refusal by name.
fn held_act<'a>(
    what: &'static str,
    acts: &'a mut [Q8Act],
    name: &str,
    (k, m): (usize, usize),
) -> Result<&'a mut Q8Act, GpuError> {
    acts.iter_mut()
        .find(|a| a.k() == k && a.m() == m)
        .ok_or_else(|| {
            GpuError::shape(
                what,
                format!("{name}: no q8_1 form of {m} columns of {k} values was made"),
            )
        })
}

/// The interleaved form of columns of `k` values among `cols`, site `name`'s, or a refusal by name.
fn held_cols<'a>(
    what: &'static str,
    cols: &'a mut [Q8Cols],
    name: &str,
    k: usize,
) -> Result<&'a mut Q8Cols, GpuError> {
    cols.iter_mut().find(|a| a.k() == k).ok_or_else(|| {
        GpuError::shape(
            what,
            format!("{name}: no interleaved q8_1 form of {k} values was made"),
        )
    })
}

/// `m` columns of `rows` values, token-major in `src`, into `dst` at `at` of
/// each `stride`-value column: one strided copy.
///
/// # Errors
/// The copy's launch error.
pub fn scatter(
    stream: &cuda_core::CudaStream,
    src: &DeviceBuffer<f32>,
    (rows, m): (usize, usize),
    dst: &mut DeviceBuffer<f32>,
    (at, stride): (usize, usize),
) -> Result<(), GpuError> {
    let f = size_of::<f32>();
    dtod_2d(
        stream,
        (src, 0),
        (dst, at * f),
        Pitched {
            width: rows * f,
            rows: m,
            dev_pitch: rows * f,
            host_pitch: stride * f,
        },
    )
}

/// Where a site reads its weight: the resident tensor of a name
/// (`Weights`), or rows of it. Each carries the site's name, which a refusal
/// names. Rows of a site whose launch reads neither the f32 rows nor q8
/// blocks of 32 are refused by name ([`gemm`], [`gated`],
/// [`resident_gemm_rows`]).
#[derive(Clone, Copy)]
pub enum SiteWeight<'a> {
    /// The resident weight of this name.
    Resident(&'a str),
    /// Rows `at .. at + n` of the resident weight `name`: one part of a
    /// weight joined at load (`Weights::join_rows`).
    Part { name: &'a str, at: usize, n: usize },
    /// The NVFP4 planes of the resident weight `name` in `twin`, which the caller wrote there
    /// ([`Nvfp4Twin::write`]): a site of type [`SiteTy::Nvfp4`], whatever the resident weight's.
    Twin { name: &'a str, twin: &'a Nvfp4Twin },
    /// The 8-bit planes of the resident weight `name` in `twin`, which the caller wrote there
    /// ([`Twin8Sites::stand`]): a site of type [`TWIN8`], whatever the resident weight's, whose one product is the
    /// tile of its planes over the same form of its rows ([`Twin8Sites::rows_form`]).
    Twin8 { name: &'a str, twin: &'a Twin8Sites },
}

/// The type a site by 8-bit planes launches as, MXFP8 or int8 ones: like an MXFP8 weight's, its product reads a form made
/// of the f32 rows and no q8 blocks.
const TWIN8: SiteTy = SiteTy::Mxfp8;

impl<'a> SiteWeight<'a> {
    /// The site's name.
    #[must_use]
    pub fn name(self) -> &'a str {
        match self {
            SiteWeight::Resident(name)
            | SiteWeight::Part { name, .. }
            | SiteWeight::Twin { name, .. }
            | SiteWeight::Twin8 { name, .. } => name,
        }
    }

    /// Rows of a type whose launch reads neither the f32 rows nor q8 blocks
    /// of 32, refused by name as `what`.
    fn check(self, what: &'static str, ty: SiteTy) -> Result<(), GpuError> {
        match self {
            SiteWeight::Part { name, .. } if !BY_NAME.contains(&ty) => Err(GpuError::shape(
                what,
                format!(
                    "{name} is {ty}: only a site on the f32 rows or q8 blocks of 32 launches \
                         rows of its weight"
                ),
            )),
            SiteWeight::Twin { name, .. } if ty != SiteTy::Nvfp4 => Err(GpuError::shape(
                what,
                format!("{name} as {ty}: a twin's planes are an nvfp4 site's"),
            )),
            SiteWeight::Twin8 { name, .. } if ty != TWIN8 => Err(GpuError::shape(
                what,
                format!("{name} as {ty}: an 8-bit twin's planes are an mxfp8 site's"),
            )),
            _ => Ok(()),
        }
    }

    /// The resident weight's name and the rows of it a site reads, all of
    /// them at `None`.
    fn rows(self) -> (&'a str, Part) {
        match self {
            SiteWeight::Resident(name)
            | SiteWeight::Twin { name, .. }
            | SiteWeight::Twin8 { name, .. } => (name, None),
            SiteWeight::Part { name, at, n } => (name, Some((at, n))),
        }
    }

    /// The resident weight `name`, by the planes `twin` makes of it now ([`Nvfp4Twin::reads_as`]): NVFP4, MXFP8, or the
    /// file's own.
    #[must_use]
    pub fn of_twin(name: &'a str, twin: &'a Nvfp4Twin) -> SiteWeight<'a> {
        if twin.holds(name) {
            SiteWeight::Twin { name, twin }
        } else {
            match twin.late_fp8().filter(|t| t.holds(name)) {
                Some(twin) => SiteWeight::Twin8 { name, twin },
                None => SiteWeight::Resident(name),
            }
        }
    }

    /// The NVFP4 planes the site reads, whole: the resident weight's, or its twin's. A resident weight of
    /// another type, and rows of one, are refused by name.
    fn nvfp4(self, what: &'static str, w: &'a Weights) -> Result<Nvfp4Planes<'a>, GpuError> {
        match self {
            SiteWeight::Resident(name) => match w.resident(what, name)? {
                DevWeight::Nvfp4 { qs, e, scales, .. } => {
                    Ok(Nvfp4Planes::Held(Nvfp4Stack { qs, e, scales }))
                }
                _ => Err(GpuError::tensor(what, name, "an NVFP4 weight")),
            },
            SiteWeight::Twin8 { name, .. } => Err(GpuError::tensor(what, name, "an NVFP4 weight")),
            SiteWeight::Twin { name, twin } => twin.planes(what, name).map(Nvfp4Planes::Twin),
            SiteWeight::Part { name, .. } => Err(GpuError::shape(
                what,
                format!("{name}: rows of an NVFP4 weight, which its products read whole"),
            )),
        }
    }
}

/// The resident weights as the dense sites of one unit read them: each in its resident form, or by the 8-bit planes
/// `twins` makes of it. A unit whose rows are too few for planes made for it passes the weights alone.
#[derive(Clone, Copy)]
pub struct Reads<'a> {
    pub w: &'a Weights,
    pub twins: Option<&'a Twin8Sites>,
}

impl<'a> From<&'a Weights> for Reads<'a> {
    fn from(w: &'a Weights) -> Reads<'a> {
        Reads { w, twins: None }
    }
}

impl<'a> Reads<'a> {
    /// What a unit of `m` rows reads on a load that holds `twins`: its planes from [`TWIN_ROWS`] rows on, the weights
    /// alone under them.
    #[must_use]
    pub(crate) fn of_unit(w: &'a Weights, twins: Option<&'a Twin8Sites>, m: usize) -> Reads<'a> {
        Reads {
            w,
            twins: twins.filter(|_| m >= TWIN_ROWS),
        }
    }

    /// The weight of site `name`.
    fn src(self, name: &'a str) -> SiteWeight<'a> {
        match self.twins.filter(|t| t.holds(name)) {
            Some(twin) => SiteWeight::Twin8 { name, twin },
            None => SiteWeight::Resident(name),
        }
    }

    /// Site `name` of a gated block ([`Gated`]): the type it reads and its weight.
    pub(crate) fn site(
        self,
        what: &'static str,
        name: &'a str,
    ) -> Result<(SiteTy, SiteWeight<'a>), GpuError> {
        let src = self.src(name);
        let ty = match src {
            SiteWeight::Twin8 { .. } => TWIN8,
            _ => resident_type(self.w, what, name)?,
        };
        Ok((ty, src))
    }

    /// The type site `name` reads, `None` for a weight that is not resident or that no site reads.
    fn ty(self, name: &str) -> Option<SiteTy> {
        let weight = self.w.get(name)?;
        if self.twins.is_some_and(|t| t.holds(name)) {
            return Some(TWIN8);
        }
        of_resident(weight)
    }

    /// Whether site `name` copies its input's `form` ([`copies_form`]).
    fn copies(self, gpu: &Gpu, name: &str, form: MmaForm) -> bool {
        if let Some(twins) = self.twins.filter(|t| t.holds(name)) {
            return form == twins.rows_form();
        }
        self.w.get(name).is_some_and(|w| copies_form(gpu, w, form))
    }
}

/// A site's NVFP4 planes ([`SiteWeight::nvfp4`]).
#[allow(
    clippy::large_enum_variant,
    reason = "views on the stack for one launch: a box would allocate in the step"
)]
enum Nvfp4Planes<'a> {
    Held(Nvfp4Stack<'a>),
    Twin(TwinPlanes<'a>),
}

impl Nvfp4Planes<'_> {
    fn weight(&self) -> Gemm32Weight<'_> {
        Gemm32Weight::Nvfp4Planes(match self {
            Nvfp4Planes::Held(Nvfp4Stack { qs, e, scales }) => Nvfp4Stack { qs, e, scales },
            Nvfp4Planes::Twin(t) => Nvfp4Stack {
                qs: &t.qs,
                e: &t.e,
                scales: &t.scales,
            },
        })
    }
}

/// The activation forms of a wide unit's rows a [`gemm`] picks from: the
/// q8_1 blocks of 128 values, the q8 blocks of 32, and the f32 rows. A form
/// no site of the call reads may be absent.
pub struct WideIn<'a> {
    pub q128: Option<&'a GemmAct>,
    pub q32: Option<&'a GemmAct32>,
    pub f32: Option<&'a DeviceBuffer<f32>>,
}

/// The kernels a wide site launches: the grouped GEMM over q8_1 blocks of
/// 128 always, the 32-value kernels when the load holds them — a load whose
/// sites are all K-quants holds none, and a Q8_0 or F32 site, or a SwiGLU into
/// q8 blocks of 32, is refused by name there.
pub struct WideKernels<'a> {
    pub gemm: &'a GemmKernels,
    pub g32: Option<&'a Gemm32Kernels>,
}

impl WideKernels<'_> {
    /// The 32-value kernels, or a named refusal naming `missing`, what the
    /// site needs them for.
    fn g32(&self, what: &'static str, missing: &'static str) -> Result<&Gemm32Kernels, GpuError> {
        self.g32.ok_or(GpuError::state(what, missing))
    }
}

/// Which forms of one wide input the sites of a unit read: q8_1 blocks of 128
/// for a K-quant site, q8 blocks of 32 for a Q8_0, Q5_0 or NVFP4 site, the f32
/// rows for an F32, MXFP8, MXFP6, FP8_B128 or BF16 site ([`reads_wide`]). `fp4` asks
/// the q8 blocks of 32 for the native FP4 columns beside them, which an NVFP4
/// site's GEMM reads where the build has it ([`GemmAct32::new_routed`]);
/// `mxfp8` asks for the rows' MXFP8 form, which an MXFP8 or MXFP6 site's GEMM, and an
/// FP8_B128 one's with one scale a row, reads in place of the f32 rows there
/// ([`MmaForm::Mxfp8`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideForms {
    pub q128: bool,
    pub q32: bool,
    pub fp4: bool,
    pub mxfp8: bool,
    pub f32: bool,
}

impl WideForms {
    /// No form.
    pub const NONE: WideForms = WideForms::q8(false, false);

    /// The quantized forms `q128` and `q32`, and no f32 rows.
    #[must_use]
    pub const fn q8(q128: bool, q32: bool) -> WideForms {
        WideForms {
            q128,
            q32,
            fp4: false,
            mxfp8: false,
            f32: false,
        }
    }

    /// `self` without the native FP4 and FP8 columns: an NVFP4 site's GEMM
    /// then reads the q8 blocks of 32 and an E4M3 site's the f32 rows. For a
    /// unit whose plan counts those alone.
    #[must_use]
    pub const fn without_native(self) -> WideForms {
        WideForms {
            fp4: false,
            mxfp8: false,
            ..self
        }
    }

    /// `self` for the rows a SwiGLU writes ([`WideActs::swiglu_rows`]): it
    /// writes no MXFP8 form, so an E4M3 down's GEMM reads the f32 rows.
    #[must_use]
    pub const fn of_swiglu(self) -> WideForms {
        WideForms {
            mxfp8: false,
            ..self
        }
    }

    /// `self` without the f32 rows, for a unit's input: its f32 rows are the
    /// caller's own buffer ([`WideActs::input`]), so the unit holds none.
    #[must_use]
    pub const fn without_f32(self) -> WideForms {
        WideForms { f32: false, ..self }
    }

    /// The forms either of `self` and `other` holds.
    #[must_use]
    pub const fn union(self, other: WideForms) -> WideForms {
        WideForms {
            q128: self.q128 | other.q128,
            q32: self.q32 | other.q32,
            fp4: self.fp4 | other.fp4,
            mxfp8: self.mxfp8 | other.mxfp8,
            f32: self.f32 | other.f32,
        }
    }

    /// Device bytes of `cols` columns of `k` values in these forms
    /// ([`WideActs::bytes`] of a [`WideActs::new`] over them).
    #[must_use]
    pub fn bytes(self, cols: usize, k: usize) -> usize {
        cols * (usize::from(self.q128) * act_col_bytes(k)
            + usize::from(self.q32) * act32_col_bytes(k)
            + usize::from(self.q32 && self.fp4) * fp4_col_bytes(k)
            + usize::from(self.mxfp8) * mxfp8_col_bytes(k)
            + usize::from(self.f32) * k * size_of::<f32>())
    }
}

/// The one form [`WideActs::only_form`] hands a launch to fill.
pub enum OnlyForm<'a> {
    /// q8 blocks of 32 values.
    Blocks32(&'a mut GemmAct32),
    /// q8_1 blocks of 128.
    Blocks128(&'a mut GemmAct),
}

/// One wide input's forms, each held when a site of the unit reads it: q8_1
/// blocks of 128 for a K-quant site, q8 blocks of 32 for a Q8_0, Q5_0 or NVFP4
/// site (the scratch `q32`, which also holds the rows' MXFP8 form, with no q8
/// blocks beside it when no site reads those), and the f32 rows of a unit whose
/// rows a SwiGLU writes (a down that reads f32). An input's f32 rows are the caller's ([`WideActs::input`]).
pub struct WideActs {
    pub q128: Option<GemmAct>,
    pub q32: Option<GemmAct32>,
    pub f32: Option<DeviceBuffer<f32>>,
}

impl WideActs {
    /// The wide forms a site of type `ty` reads ([`reads_wide`]): q8_1 blocks
    /// of 128 for a K-quant site; q8 blocks of 32 (`GemmAct32`) for a Q8_0 site,
    /// for an NVFP4 site, whose gemv reads the q8_1 rows ([`reads_at`]) and
    /// whose GEMM reads these or the native FP4 columns, and for a Q5_0 site, whose gemv reads
    /// `Q8Blocks32` and whose GEMM reads the same blocks in the wide layout;
    /// the f32 rows for a site that reads those, an E4M3 one's GEMM their
    /// MXFP8 form where the build has the native FP8 product.
    #[must_use]
    pub fn wants(ty: SiteTy) -> WideForms {
        let reads = reads_wide(ty);
        WideForms {
            q128: reads == Form::Q8x128,
            q32: matches!(reads, Form::Q8x32 | Form::Q8Blocks32),
            fp4: ty == SiteTy::Nvfp4,
            mxfp8: matches!(ty, SiteTy::Mxfp8 | SiteTy::Mxfp6 | SiteTy::Fp8B128),
            f32: reads == Form::F32,
        }
    }

    /// The wide forms any of `tys` reads ([`WideActs::wants`] over them).
    #[must_use]
    pub fn wants_of(tys: &[SiteTy]) -> WideForms {
        tys.iter()
            .fold(WideForms::NONE, |acc, &t| acc.union(WideActs::wants(t)))
    }

    /// `cols` columns of `k` values in the forms `forms` asks for. Load-time
    /// only.
    pub fn new(
        stream: &cuda_core::CudaStream,
        forms: WideForms,
        cols: usize,
        k: usize,
    ) -> Result<WideActs, GpuError> {
        let mxfp8 = forms.mxfp8 && mxfp8_col_bytes(k) > 0;
        Ok(WideActs {
            q128: forms
                .q128
                .then(|| GemmAct::new(stream, cols, k))
                .transpose()?,
            q32: (forms.q32 || mxfp8)
                .then(|| {
                    let act = if forms.q32 && forms.fp4 {
                        GemmAct32::new_routed(stream, cols, k)?
                    } else {
                        GemmAct32::with_planes(stream, cols, k, forms.q32)?
                    };
                    if mxfp8 {
                        act.with_form(stream, MmaForm::Mxfp8)
                    } else {
                        Ok(act)
                    }
                })
                .transpose()?,
            f32: forms
                .f32
                .then(|| DeviceBuffer::zeroed(stream, cols * k))
                .transpose()?,
        })
    }

    /// [`WideActs::new`]'s q8 forms (`forms.q128`, `forms.q32`) as views of `room`. Refused by name:
    /// a form past those two, and a room that ends before them.
    pub fn cut(
        room: &mut Rooms,
        forms: WideForms,
        cols: usize,
        k: usize,
    ) -> Result<WideActs, GpuError> {
        if forms != WideForms::q8(forms.q128, forms.q32) {
            return Err(GpuError::shape(
                "WideActs::cut",
                format!("{forms:?}: a room holds the q8 forms alone"),
            ));
        }
        Ok(WideActs {
            q128: (forms.q128)
                .then(|| GemmAct::cut(room, cols, k))
                .transpose()?,
            q32: (forms.q32)
                .then(|| GemmAct32::cut(room, cols, k))
                .transpose()?,
            f32: None,
        })
    }

    /// The bytes [`WideActs::cut`] takes of a room.
    pub fn room_bytes(forms: WideForms, cols: usize, k: usize) -> Result<usize, GpuError> {
        let q128 = forms.q128.then(|| GemmAct::room_bytes(cols, k));
        let q32 = forms.q32.then(|| GemmAct32::room_bytes(cols, k));
        Ok(q128.transpose()?.unwrap_or(0) + q32.transpose()?.unwrap_or(0))
    }

    pub fn bytes(&self) -> usize {
        self.q128.as_ref().map_or(0, GemmAct::bytes)
            + self.q32.as_ref().map_or(0, GemmAct32::bytes)
            + self.f32.as_ref().map_or(0, DeviceBuffer::num_bytes)
    }

    /// The forms `x`'s first `m` columns are quantized into for sites of
    /// types `tys` ([`WideActsMut::quantize`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the kernels, the sink, the rows, their count and the site types (rust-quality R8)"
    )]
    pub fn quantize(
        &mut self,
        gpu: &Gpu,
        k: &WideKernels<'_>,
        sink: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        tys: &[SiteTy],
    ) -> Result<(), GpuError> {
        self.views_mut()
            .quantize(gpu, k, sink, x, m, Self::wants_of(tys))
    }

    /// The columns a launch that joins, norms and rounds rows ([`Gemm32Kernels::enqueue_gated_join_rms32`]) may leave here in
    /// place of [`WideActs::quantize`] for sites of types `tys`: where they read no form but the q8 blocks of 32 and the
    /// native FP4 columns beside them, the unit holds those, and no collector reads the f32 rows.
    pub fn joined(&mut self, tys: &[SiteTy]) -> Option<&mut GemmAct32> {
        let want = Self::wants_of(tys);
        let only = want.q32 && !want.q128 && !want.f32 && !want.mxfp8;
        self.q32.as_mut().filter(|a| {
            only && Gemm32Kernels::joins_into(a) && crate::imatrix::collector().is_none()
        })
    }

    /// The one q8 form a launch of the caller's may write in place of [`WideActs::quantize`] for
    /// sites of types `tys`: where the sites read no other form, the unit holds it (blocks of 32
    /// with no native FP4 columns beside them), and no collector reads the f32 rows.
    pub fn only_form(&mut self, tys: &[SiteTy]) -> Option<OnlyForm<'_>> {
        let want = Self::wants_of(tys);
        if want.f32 || want.mxfp8 || want.fp4 || crate::imatrix::collector().is_some() {
            return None;
        }
        match (want.q32, want.q128) {
            (true, false) => (self.q32.as_mut())
                .filter(|a| !a.has_native_form())
                .map(OnlyForm::Blocks32),
            (false, true) => self.q128.as_mut().map(OnlyForm::Blocks128),
            _ => None,
        }
    }

    /// From here on the q8_1 rows of a unit of `gemm::TWIN_ROWS` columns or more hold FP4 values
    /// ([`GemmAct::read_as_fp4`]); nothing on a unit with no such rows. Load-time only.
    pub fn read_as_fp4(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        self.q128.as_mut().map_or(Ok(()), |a| a.read_as_fp4(gpu))
    }

    /// The forms as views.
    pub(crate) fn views_mut(&mut self) -> WideActsMut<'_> {
        WideActsMut {
            q128: self.q128.as_mut(),
            q32: self.q32.as_mut(),
        }
    }

    /// The forms beside the f32 rows `f32` a site picks from.
    pub fn input<'a>(&'a self, f32: &'a DeviceBuffer<f32>) -> WideIn<'a> {
        WideIn {
            q128: self.q128.as_ref(),
            q32: self.q32.as_ref(),
            f32: Some(f32),
        }
    }

    /// The forms a gated block's SwiGLU writes: each this unit holds, the f32
    /// rows among them when its downs read those ([`WideActs::wants_of`]).
    pub fn swiglu_rows(&mut self) -> SwigluRows<'_> {
        SwigluRows {
            q128: self.q128.as_mut(),
            q32: self.q32.as_mut(),
            f32: self.f32.as_mut(),
            gate_up: None,
        }
    }
}

/// One wide input's quantized forms as views: those of a [`WideActs`], or of
/// an arena that holds them as plain buffers, so one launch sequence runs over
/// either.
pub(crate) struct WideActsMut<'a> {
    pub q128: Option<&'a mut GemmAct>,
    pub q32: Option<&'a mut GemmAct32>,
}

impl WideActsMut<'_> {
    /// Quantize `x`'s first `m` columns into exactly the forms `want` asks
    /// for. A requested form the unit does not hold, or q8 blocks of 32 on
    /// a load with no 32-value kernels, is refused by name; a native form the
    /// unit has no room for is not written, and its sites read the other form
    /// they have ([`WideForms`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the kernels, the sink, the rows, their count and the requested forms (rust-quality R8)"
    )]
    pub fn quantize(
        &mut self,
        gpu: &Gpu,
        k: &WideKernels<'_>,
        sink: FaultSink,
        x: &DeviceBuffer<f32>,
        m: usize,
        want: WideForms,
    ) -> Result<(), GpuError> {
        const WHAT_Q: &str = "site::WideActsMut::quantize";
        if want.q128 {
            let a = self.q128.as_deref_mut().ok_or(GpuError::state(
                WHAT_Q,
                "the unit's q8_1 blocks of 128 (a K-quant site reads them)",
            ))?;
            gpu.enqueue_quantize_gemm(x, m, a, sink)?;
            a.round_fp4(gpu.stream(), m)?;
        }
        if want.q32 {
            let a = self.q32.as_deref_mut().ok_or(GpuError::state(
                WHAT_Q,
                "the unit's q8 blocks of 32 (a Q8_0, Q5_0 or NVFP4 site reads them)",
            ))?;
            k.g32(
                WHAT_Q,
                "the 32-value kernels q8 blocks of 32 are quantized by",
            )?
            .enqueue_quantize_gemm32(gpu.stream(), x, m, a, sink)?;
        }
        if want.mxfp8
            && let Some(a) = self.q32.as_deref_mut()
            && a.has(MmaForm::Mxfp8)
        {
            k.g32(WHAT_Q, "the 32-value kernels an MXFP8 form is written by")?
                .enqueue_mxfp8_cols(gpu.stream(), x, m, a)?;
        }
        Ok(())
    }

    /// The forms beside the f32 rows `f32` a site picks from.
    pub fn input<'a>(&'a self, f32: &'a DeviceBuffer<f32>) -> WideIn<'a> {
        WideIn {
            q128: self.q128.as_deref(),
            q32: self.q32.as_deref(),
            f32: Some(f32),
        }
    }
}

/// `y = W · x` for site `src` of type `ty`, `rows` rows an expert, over the
/// slots `route` holds, `input` picking each slot's column (module doc). A
/// 32-value GEMM over the unit's one-expert table must find it filled for
/// exactly `m` slots, and an F32 site runs only there (one column a slot);
/// a form the site reads that `x` lacks is refused by name. `w` holds the
/// resident weights `src` may name. An NVFP4 site's GEMM reads the q8 blocks
/// of 32 or the native FP4 columns beside them ([`WideIn::q32`]), not the
/// q8_1 blocks of 128 its gemv reads ([`reads_at`]); [`WideActs::wants`] names them, and a caller quantizes them
/// for it as for a Q8_0 site.
#[allow(
    clippy::too_many_arguments,
    reason = "one site's kernels, weight, rows, inputs, table, column rule, width and output (rust-quality R8)"
)]
pub fn gemm(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    site: (SiteTy, &Weights, SiteWeight<'_>),
    rows: usize,
    x: &WideIn<'_>,
    table: (&GemmRoute, GemmInput),
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    gemm_into(
        gpu.stream(),
        gpu,
        k,
        site,
        rows,
        x,
        table,
        m,
        SiteOut::Cells(y.into()),
    )
    .map(drop)
}

/// [`gemm`] enqueued on `stream`, a branch of the engine stream: the caller has made `x` and `y`
/// ready there and joins the branch before the engine stream reads `y`.
#[allow(
    clippy::too_many_arguments,
    reason = "[`gemm`]'s arguments and the stream (rust-quality R8)"
)]
pub fn gemm_on(
    stream: &CudaStream,
    gpu: &Gpu,
    k: &WideKernels<'_>,
    site: (SiteTy, &Weights, SiteWeight<'_>),
    rows: usize,
    x: &WideIn<'_>,
    table: (&GemmRoute, GemmInput),
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    gemm_into(
        stream,
        gpu,
        k,
        site,
        rows,
        x,
        table,
        m,
        SiteOut::Cells(y.into()),
    )
    .map(drop)
}

/// Where [`gemm_into`] writes a site's product: its cells, or, as a gated
/// block's up, the SwiGLU of the gate GEMM's rows `g` and it in q8 blocks of
/// 32 (`act`, every slot of the table): the up GEMM's SwiGLU epilogue where
/// the site's type has one, else the up GEMM into the up rows' scratch `u`
/// and the quantizer.
enum SiteOut<'a> {
    Cells(ProductOut<'a>),
    Swiglu32 {
        g: &'a DeviceBuffer<f32>,
        u: &'a mut DeviceBuffer<f32>,
        act: &'a mut GemmAct32,
        fault: FaultSink,
    },
}

/// [`gemm`] into `y` ([`SiteOut`]). A BF16 `y` is stored by the product's
/// BF16 store, each cell the F32 product's rounded to nearest even: the
/// K-quant grouped GEMM's, the 32-value GEMM's of Q8_0 and NVFP4 planes, and
/// the dense MMA tile's (an MXFP8 site's W8A8 product and a BF16 site's
/// product over its held BF16 form); a SwiGLU `y` by the up launcher of the
/// K-quant grouped GEMM and the 32-value GEMM's of Q8_0 and NVFP4 planes;
/// false, with nothing launched, for a site whose product has no such store.
/// Always true for an F32 `y`.
#[allow(
    clippy::too_many_arguments,
    reason = "one site's kernels, weight, rows, inputs, table, column rule, width and output (rust-quality R8)"
)]
fn gemm_into(
    stream: &CudaStream,
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (ty, w, src): (SiteTy, &Weights, SiteWeight<'_>),
    rows: usize,
    x: &WideIn<'_>,
    (route, input): (&GemmRoute, GemmInput),
    m: usize,
    y: SiteOut<'_>,
) -> Result<bool, GpuError> {
    const WHAT: &str = "site::gemm";
    // `y`'s cells; a product with no SwiGLU store returns false, launching
    // nothing, for a SwiGLU `y`.
    macro_rules! cells {
        ($y:expr) => {
            match $y {
                SiteOut::Cells(y) => y,
                SiteOut::Swiglu32 { .. } => return Ok(false),
            }
        };
    }
    // `y`'s F32 cells; a product with no BF16 store returns false, launching
    // nothing, for a BF16 `y`.
    macro_rules! f32_cells {
        ($y:expr) => {
            match cells!($y) {
                ProductOut::F32(y) => y,
                ProductOut::Bf16(_) => return Ok(false),
            }
        };
    }
    let name = src.name();
    let missing = |form: &'static str| {
        GpuError::shape(
            WHAT,
            format!("{name} is {ty} and reads {form}, which the unit did not quantize"),
        )
    };
    let dense = || {
        if route.filled() == Some(m) && input == GemmInput::PerSlot {
            Ok(())
        } else {
            Err(GpuError::shape(
                WHAT,
                format!(
                    "{name} is {ty}: it runs on the unit's one-expert table filled for its {m} \
                     slots, one column a slot; the table is filled for {:?}",
                    route.filled()
                ),
            ))
        }
    };
    src.check(WHAT, ty)?;
    if let SiteWeight::Twin8 { twin, .. } = src {
        dense()?;
        let act = x.q32.ok_or_else(|| missing("the 8-bit form of its rows"))?;
        let f32_rows = x.f32.ok_or_else(|| missing("f32 rows"))?;
        let planes = match twin.planes(WHAT, name)? {
            Planes8::Mxfp8(planes) => planes,
            Planes8::Int8(twin, planes) => {
                // As the MXFP8 planes', no other tile reads these.
                return match twin.gemm(stream, planes, (f32_rows, m, act), cells!(y))? {
                    true => Ok(true),
                    false => Err(missing("the int8 form of its rows")),
                };
            }
        };
        let w = planes.dense();
        // No other tile reads the planes: rows without their form are a caller that quantized for the file's values.
        if !crate::gemm::mxfp8_w8a8_reads(&w, act, f32_rows, m) {
            return Err(missing("the MXFP8 form of its rows"));
        }
        let y = cells!(y);
        return k
            .g32(WHAT, "the 32-value kernels an MXFP8 twin's product runs on")?
            .enqueue_mxfp8_w8a8(stream, w, f32_rows, act, m, y)
            .map(|()| true);
    }
    let launched = match ty {
        SiteTy::Nvfp4 | SiteTy::Q2_0 => {
            dense()?;
            let planes;
            let w = if ty == SiteTy::Q2_0 {
                Gemm32Weight::Q2_0File(kq(w, WHAT, name)?)
            } else {
                planes = src.nvfp4(WHAT, w)?;
                planes.weight()
            };
            let g32 = k.g32(
                WHAT,
                "the 32-value kernels an NVFP4 or Q2_0 site runs on (this load holds none)",
            )?;
            let act = x.q32.ok_or_else(|| missing("q8 blocks of 32"))?;
            macro_rules! args {
                ($y:expr) => {
                    Gemm32Args {
                        w,
                        rows_per_expert: rows,
                        act,
                        route,
                        input,
                        y: $y,
                    }
                };
            }
            match y {
                SiteOut::Cells(ProductOut::F32(y)) => g32.enqueue_gemm32(stream, args!(y)),
                SiteOut::Cells(ProductOut::Bf16(y)) => g32.enqueue_gemm32_bf16(stream, args!(y)),
                SiteOut::Swiglu32 { g, u, act, fault } => {
                    g32.enqueue_up_swiglu32(stream, args!(u), g, SwigluSlots::All, act, fault)
                }
            }
        }
        SiteTy::Q3K
        | SiteTy::Q4K
        | SiteTy::Q5K
        | SiteTy::Q6K
        | SiteTy::Iq4Xs
        | SiteTy::Iq1S
        | SiteTy::Iq1M
        | SiteTy::Iq2Xxs
        | SiteTy::Iq2Xs
        | SiteTy::Iq2S
        | SiteTy::Iq3Xxs
        | SiteTy::Iq3S
        | SiteTy::Q2K => {
            let ty =
                gemm_weight(ty).ok_or(GpuError::state(WHAT, "the selected site's GEMM type"))?;
            let w = kq(w, WHAT, name)?;
            let act = x.q128.ok_or_else(|| missing("q8_1 blocks of 128"))?;
            macro_rules! args {
                ($y:expr) => {
                    GemmArgs {
                        ty,
                        w,
                        rows_per_expert: rows,
                        act,
                        route,
                        input,
                        y: $y,
                    }
                };
            }
            match y {
                SiteOut::Cells(ProductOut::F32(y)) => k.gemm.enqueue_gemm(stream, args!(y)),
                SiteOut::Cells(ProductOut::Bf16(_)) if !ty.stores_bf16() => return Ok(false),
                SiteOut::Cells(ProductOut::Bf16(y)) => k.gemm.enqueue_gemm_bf16(stream, args!(y)),
                SiteOut::Swiglu32 { g, u, act, fault } => k.gemm.enqueue_up_swiglu32(
                    k.g32(
                        WHAT,
                        "the 32-value kernels a SwiGLU into q8 blocks of 32 runs on (this load holds none)",
                    )?,
                    stream,
                    args!(u),
                    g,
                    SwigluSlots::All,
                    act,
                    fault,
                ),
            }
        }
        SiteTy::Q8_0
        | SiteTy::F32
        | SiteTy::Mxfp8
        | SiteTy::Mxfp6
        | SiteTy::Fp8B128
        | SiteTy::Bf16 => {
            dense()?;
            let (site, part) = src.rows();
            let weight = w.resident(WHAT, site)?;
            let g32 = || {
                k.g32(
                    WHAT,
                    "the 32-value kernels a Q8_0, F32 or E4M3 site runs on (this load holds none)",
                )
            };
            let f32_rows = || x.f32.ok_or_else(|| missing("f32 rows"));
            return with_planes(WHAT, (ty, weight, site), part, |p| {
                match p {
                    Planes::Q8_0(qs, d) => {
                        let act = x.q32.ok_or_else(|| missing("q8 blocks of 32"))?;
                        macro_rules! args {
                            ($y:expr) => {
                                Gemm32Args {
                                    w: Gemm32Weight::Q8_0Plane { qs, d },
                                    rows_per_expert: rows,
                                    act,
                                    route,
                                    input,
                                    y: $y,
                                }
                            };
                        }
                        match y {
                            SiteOut::Cells(ProductOut::F32(y)) => {
                                g32()?.enqueue_gemm32(stream, args!(y))
                            }
                            SiteOut::Cells(ProductOut::Bf16(y)) => {
                                g32()?.enqueue_gemm32_bf16(stream, args!(y))
                            }
                            SiteOut::Swiglu32 { g, u, act, fault } => g32()?.enqueue_up_swiglu32(
                                stream,
                                args!(u),
                                g,
                                SwigluSlots::All,
                                act,
                                fault,
                            ),
                        }
                    }
                    Planes::F32(t) => {
                        g32()?.enqueue_f32_tile(stream, t, f32_rows()?, m, f32_cells!(y))
                    }
                    Planes::E4m3(t) if gpu.q8f32().dense_mma => match (x.q32, f32_rows()?) {
                        (Some(act), rows) if crate::gemm::mxfp8_w8a8_reads(&t, act, rows, m) => {
                            g32()?.enqueue_mxfp8_w8a8(stream, t, rows, act, m, cells!(y))
                        }
                        (_, rows) => g32()?.enqueue_e4m3_mma(stream, t, rows, m, f32_cells!(y)),
                    },
                    Planes::E4m3(t) => {
                        g32()?.enqueue_e4m3_tile(stream, t, f32_rows()?, m, f32_cells!(y))
                    }
                    Planes::Bf16(t) => match (x.q32, f32_rows()?) {
                        (Some(act), rows)
                            if gpu.q8f32().dense_mma && act.holds(MmaForm::Bf16, rows, m) =>
                        {
                            g32()?.enqueue_bf16_mma_cols(stream, t, rows, act, m, cells!(y))
                        }
                        (_, rows) => {
                            gpu.q8f32()
                                .enqueue_bf16_prompt(stream, t, rows, m, f32_cells!(y))
                        }
                    },
                }
                .map(|()| true)
            });
        }
        SiteTy::Q5_0 => {
            let y = f32_cells!(y);
            dense()?;
            let Some(DevWeight::Q5_0 { w: packed, .. }) = w.get(name) else {
                return Err(GpuError::tensor(WHAT, name, "a packed Q5_0 weight"));
            };
            k.g32(
                WHAT,
                "the 32-value kernels a Q5_0 site runs on (this load holds none)",
            )?
            .enqueue_gemm32(
                stream,
                Gemm32Args {
                    w: Gemm32Weight::Q5_0Packed(packed),
                    rows_per_expert: rows,
                    act: x.q32.ok_or_else(|| missing("q8 blocks of 32"))?,
                    route,
                    input,
                    y,
                },
            )
        }
        // A backend's family, outside the card kernel table: no card path
        // reads a site of it.
        SiteTy::MlxA4 | SiteTy::MlxA8 | SiteTy::MlxA4h | SiteTy::MlxA8h => Err(GpuError::shape(
            WHAT,
            format!("{name} is {ty}: no card launch reads it"),
        )),
    };
    launched.map(|()| true)
}

/// [`gemm`] for the resident weight `name` at the site type of its resident
/// form ([`of_resident`]) on the unit's one-expert table `route`,
/// filled for the first `m` slots, token-major: a body whose plan picks each
/// dense site's type per tensor. A site reads the form its type reads from
/// `x` ([`resident_quantize`] writes the q8 blocks of 32). A site its [`Reads`] names an 8-bit twin of is the
/// product over the planes that stand in the twin ([`Twin8Sites::stand`]).
pub fn resident_gemm<'a>(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, name): (impl Into<Reads<'a>>, &'a str),
    x: &WideIn<'_>,
    route: &GemmRoute,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let reads = w.into();
    let rows = reads.w.resident("site::resident_gemm", name)?.rows();
    let src = reads.src(name);
    wide_by_name(gpu, k, (reads.w, src, rows), x, route, m, y.into()).map(drop)
}

/// [`resident_gemm`] storing each output as BF16 bits, the F32 output rounded
/// to nearest even, where the site's product has a BF16 store
/// ([`gemm_into`]): false, with nothing launched, where it has none.
pub(crate) fn resident_gemm_bf16<'a>(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, name): (impl Into<Reads<'a>>, &'a str),
    x: &WideIn<'_>,
    route: &GemmRoute,
    m: usize,
    y: &mut DeviceBuffer<u16>,
) -> Result<bool, GpuError> {
    let reads = w.into();
    let rows = reads.w.resident("site::resident_gemm_bf16", name)?.rows();
    let src = reads.src(name);
    wide_by_name(gpu, k, (reads.w, src, rows), x, route, m, y.into())
}

/// A resident gate projection followed by the shared gated norm under the
/// model's gate `tail.gate` (sigmoid or SiLU), its output `tail.y` then
/// quantized for the resident sites `readers` into the forms `out` holds
/// ([`quantize_readers`]). BF16 and native W8A8 MXFP8 tensor-core sites
/// finish the norm in their product's store epilogue; on another site a norm
/// whose readers take one q8 form of its rows and no MMA form writes that
/// form in its own launch (`NormGateKernels::enqueue_norm_gate_into`). The
/// MXFP8 epilogue also writes the output's MXFP8 form, so it runs only when
/// that form is all the readers take from `out`'s q8 blocks of 32
/// ([`only_form`]). The projection and a reader are each what the [`Reads`]
/// make of them: planes that stand in an MXFP8 twin take the same epilogue.
#[allow(
    clippy::too_many_arguments,
    reason = "the projection's operands, its norm tail and the output's readers"
)]
pub(crate) fn resident_gemm_norm_gate<'a>(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, name): (impl Into<Reads<'a>>, &'a str),
    x: &WideIn<'_>,
    route: &GemmRoute,
    m: usize,
    (norm, z, tail): (
        &crate::linear::norm_gate::NormGateKernels,
        &mut DeviceBuffer<f32>,
        crate::linear::norm_gate::NormGateTail<'_>,
    ),
    (readers, out): (&[&str], WideActsMut<'_>),
) -> Result<(), GpuError> {
    use crate::linear::norm_gate::{NormGateArgs, NormGateTail};
    let WideActsMut { q128, q32: mut out } = out;
    let what = "site::resident_gemm_norm_gate";
    let w = w.into();
    let weight = w.w.resident(what, name)?;
    let rows = weight.rows();
    let NormGateTail {
        o,
        w: gain,
        gate,
        eps,
        fault,
        y,
    } = tail;
    let tail = NormGateTail {
        o,
        w: gain,
        gate,
        eps,
        fault,
        y: &mut *y,
    };
    let epilogue = gpu.q8f32().dense_mma;
    let twin = match w.src(name) {
        SiteWeight::Twin8 { twin, .. } => match twin.planes(what, name)? {
            Planes8::Mxfp8(planes) => Some(planes),
            // The int8 tile has no norm epilogue: its projection and the norm are launches of their own.
            Planes8::Int8(..) => None,
        },
        _ => None,
    };
    let mxfp8 = match (&twin, weight) {
        (Some(planes), _) => Some(planes.dense()),
        (None, DevWeight::Mxfp8 { .. }) => Some(w.w.e4m3(what, name)?),
        (None, _) => None,
    };
    match (weight, mxfp8, x.q32, x.f32) {
        (DevWeight::Bf16 { w: packed, .. }, _, Some(act), Some(input))
            if epilogue && act.holds(MmaForm::Bf16, input, m) =>
        {
            k.g32(what, "the BF16 prompt kernels")?
                .enqueue_bf16_mma_norm_gate(gpu.stream(), packed, input, act, m, z, tail)?;
        }
        (_, Some(planes), Some(act), Some(input))
            if epilogue
                && out
                    .as_deref()
                    .is_some_and(|o| only_form(gpu, w, readers, o) == Some(MmaForm::Mxfp8))
                && planes.scales == E4m3Scales::Mxfp8
                && crate::gemm::mxfp8_w8a8_reads(&planes, act, input, m) =>
        {
            let out = out.ok_or(GpuError::state(what, "the readers' q8 blocks of 32"))?;
            return k
                .g32(what, "the MXFP8 prompt kernels")?
                .enqueue_mxfp8_w8a8_norm_gate(
                    gpu.stream(),
                    crate::gemm::Mxfp8NormGateArgs {
                        w: planes,
                        x: input,
                        act,
                        n_cols: m,
                        z,
                        tail,
                        out,
                    },
                );
        }
        _ => {
            tail.check_rows(what, rows, m, z.len())?;
            resident_gemm(gpu, k, (w, name), x, route, m, z)?;
            let args = NormGateArgs {
                o,
                z,
                w: gain,
                gate,
                eps,
                n_v: rows / crate::linear::HEAD,
                m,
                fault,
                y: tail.y,
            };
            // A norm whose readers take one q8 form of its rows, and no MMA
            // or native FP4 form, writes that form itself.
            let wants = resident_wants(w, readers);
            let mma = out.as_deref().is_some_and(|o| {
                (MmaForm::ALL.into_iter()).any(|f| o.has(f) && reads_form(gpu, w, readers, f))
            });
            let stream = gpu.stream();
            match (wants.q128, wants.q32, q128, out.as_deref_mut()) {
                (true, false, Some(a), _) if !mma => {
                    norm.enqueue_norm_gate_into(stream, args, NormOut::Q128(&mut *a))?;
                    a.round_fp4(stream, m)?;
                }
                (false, true, _, Some(o)) if !mma && !o.has_native_form() => {
                    norm.enqueue_norm_gate_into(stream, args, NormOut::Q32(&mut *o))?;
                }
                (_, _, q128, _) => {
                    norm.enqueue_norm_gate(stream, args)?;
                    let out = WideActsMut { q128, q32: out };
                    return quantize_readers(gpu, k, (w, readers), (&*y, m), out, fault);
                }
            }
            return match out {
                Some(o) => write_forms(k, stream, (&*y, m), o, (None, fault), |_| false),
                None => Ok(()),
            };
        }
    }
    let out = WideActsMut { q128, q32: out };
    quantize_readers(gpu, k, (w, readers), (&*y, m), out, fault)
}

/// [`resident_gemm`] over rows `at .. at + n` of the resident weight `name`
/// alone ([`SiteWeight::Part`]), their `n` outputs of each slot token-major
/// into `y`, each bit for bit the whole weight's for its row and slot.
pub fn resident_gemm_rows(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, name, (at, n)): (&Weights, &str, (usize, usize)),
    x: &WideIn<'_>,
    route: &GemmRoute,
    m: usize,
    y: &mut DeviceBuffer<f32>,
) -> Result<(), GpuError> {
    let src = SiteWeight::Part { name, at, n };
    wide_by_name(gpu, k, (w, src, n), x, route, m, y.into()).map(drop)
}

/// [`gemm_into`] of site `src`, `rows` rows, at the site type of its
/// resident form, or of the planes an MXFP8 twin holds, on the one-expert
/// table `route` filled for `m` slots.
fn wide_by_name(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, src, rows): (&Weights, SiteWeight<'_>, usize),
    x: &WideIn<'_>,
    route: &GemmRoute,
    m: usize,
    y: ProductOut<'_>,
) -> Result<bool, GpuError> {
    let ty = match src {
        SiteWeight::Twin8 { .. } => TWIN8,
        _ => resident_type(w, "site::resident_gemm", src.name())?,
    };
    let table = (route, GemmInput::PerSlot);
    gemm_into(
        gpu.stream(),
        gpu,
        k,
        (ty, w, src),
        rows,
        x,
        table,
        m,
        SiteOut::Cells(y),
    )
}

/// Whether a site of the resident weight `w` copies its input's `form` on the
/// dense MMA tile when the input holds it ([`GemmAct32::with_form`]): a BF16
/// site the BF16 form; on a native block-scaled build an MXFP8 or MXFP6 site, or an
/// FP8_B128 one with one scale a row, the MXFP8 form.
fn copies_form(gpu: &Gpu, w: &DevWeight, form: MmaForm) -> bool {
    let reads = match (form, w) {
        (MmaForm::Bf16, DevWeight::Bf16 { .. }) => true,
        (MmaForm::Mxfp8, DevWeight::Mxfp8 { .. } | DevWeight::Mxfp6 { .. }) => {
            cfg!(bloomery_nvfp4_mma)
        }
        (MmaForm::Mxfp8, DevWeight::Fp8B128 { scales, .. }) => {
            cfg!(bloomery_nvfp4_mma) && scales.native()
        }
        _ => false,
    };
    gpu.q8f32().dense_mma && reads
}

/// The tile a ubatch's site of the resident weight `w` runs on, as the load's
/// line names it: an FP8 weight's `w8a8` where its input holds the MXFP8 form
/// (`held`, [`copies_form`]) and `bf16` where the tile converts the f32 rows, at
/// half that rate; another type has one tile.
pub(crate) fn tile_name(gpu: &Gpu, w: &DevWeight, held: &[MmaForm]) -> &'static str {
    let fp8 = matches!(
        w,
        DevWeight::Mxfp8 { .. } | DevWeight::Mxfp6 { .. } | DevWeight::Fp8B128 { .. }
    );
    match fp8 {
        true if held.contains(&MmaForm::Mxfp8) && copies_form(gpu, w, MmaForm::Mxfp8) => "w8a8",
        true if gpu.q8f32().dense_mma => "bf16",
        _ => "own",
    }
}

/// Whether a site of one of the resident weights `names` copies `form`
/// ([`copies_form`]).
#[must_use]
pub(crate) fn reads_form<'a>(
    gpu: &Gpu,
    w: impl Into<Reads<'a>>,
    names: &[&str],
    form: MmaForm,
) -> bool {
    let reads = w.into();
    names.iter().any(|n| reads.copies(gpu, n, form))
}

/// The forms of the first `m` columns of the f32 rows `x` that a site of one
/// of the resident weights `names` reads ([`WideActs::wants`] of its type,
/// [`of_resident`]): the q8_1 blocks of 128 into `q128` for a K-quant site,
/// the q8 blocks of 32 into `q32` for a Q8_0, Q5_0 or NVFP4 site, what
/// [`resident_gemm`] reads; and each [`MmaForm`] that `q32` holds room for and
/// a site reads ([`reads_form`], [`write_forms`]). A form no site reads is
/// left marked as another rows', so no later site reads it; q8_1 blocks a
/// site reads that `q128` does not hold are refused by name.
pub fn resident_quantize<'a>(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, names): (impl Into<Reads<'a>>, &[&str]),
    (x, m): (&DeviceBuffer<f32>, usize),
    (q128, q32): (Option<&mut GemmAct>, &mut GemmAct32),
    sink: FaultSink,
) -> Result<(), GpuError> {
    let out = WideActsMut {
        q128,
        q32: Some(q32),
    };
    quantize_readers(gpu, k, (w.into(), names), (x, m), out, sink)
}

/// [`resident_quantize`] into the forms `out` holds: a reader's q8 form
/// `out` lacks is refused by name ([`WideActsMut::quantize`]), and with no q8
/// blocks of 32 there is no MMA form to write.
fn quantize_readers(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (w, names): (Reads<'_>, &[&str]),
    (x, m): (&DeviceBuffer<f32>, usize),
    mut out: WideActsMut<'_>,
    sink: FaultSink,
) -> Result<(), GpuError> {
    let q8 = resident_wants(w, names).without_native();
    out.quantize(gpu, k, sink, x, m, q8)?;
    match out.q32 {
        Some(q32) => write_forms(k, gpu.stream(), (x, m), q32, (w.twins, sink), |f| {
            reads_form(gpu, w, names, f)
        }),
        None => Ok(()),
    }
}

/// The one [`MmaForm`] the sites of the resident weights `readers` take
/// from `act`, when it is all they take: a reader copies it
/// ([`reads_form`]), and none reads a q8 form or another form `act` holds
/// room for. An epilogue that writes this form beside its f32
/// rows leaves the readers nothing to quantize.
#[must_use]
pub(crate) fn only_form<'a>(
    gpu: &Gpu,
    w: impl Into<Reads<'a>>,
    readers: &[&str],
    act: &GemmAct32,
) -> Option<MmaForm> {
    let w = w.into();
    let wants = resident_wants(w, readers);
    if wants.q128 || wants.q32 {
        return None;
    }
    let mut read =
        (MmaForm::ALL.into_iter()).filter(|&f| act.has(f) && reads_form(gpu, w, readers, f));
    let form = read.next()?;
    read.next().is_none().then_some(form)
}

/// The wide forms the sites of the resident weights `names` read
/// ([`WideActs::wants`] of each resident type, [`of_resident`]).
#[must_use]
pub fn resident_wants<'a>(w: impl Into<Reads<'a>>, names: &[&str]) -> WideForms {
    let reads = w.into();
    names
        .iter()
        .filter_map(|n| reads.ty(n))
        .fold(WideForms::NONE, |acc, ty| acc.union(WideActs::wants(ty)))
}

/// Who reads an input's 32-value columns in the native FP4 form.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fp4Rows {
    /// No NVFP4 site.
    Unread,
    /// NVFP4 sites, and sites of the q8 blocks of 32.
    Beside,
    /// NVFP4 sites alone.
    Alone,
}

impl Fp4Rows {
    fn of(tys: &[SiteTy]) -> Fp4Rows {
        let blocks = |&ty: &SiteTy| ty != SiteTy::Nvfp4 && WideActs::wants(ty).q32;
        match (tys.contains(&SiteTy::Nvfp4), tys.iter().any(blocks)) {
            (false, _) => Fp4Rows::Unread,
            (true, true) => Fp4Rows::Beside,
            (true, false) => Fp4Rows::Alone,
        }
    }
}

/// The quantized forms of one wide input a body's resident dense sites read
/// ([`resident_quantize`]): the q8_1 blocks of 128 when a K-quant site reads
/// the rows, and the 32-value scratch, its q8 blocks of 32 held only when a
/// Q8_0, Q5_0 or NVFP4 site reads them and room for each [`MmaForm`] a site
/// copies ([`GemmAct32::with_form`]). The rule is the one a plan counts the
/// rows by (`placement::kernels::wide_act_bytes`).
pub struct DenseActs {
    pub q128: Option<GemmAct>,
    pub q32: GemmAct32,
}

impl DenseActs {
    /// `cols` columns of `k` values in the quantized forms of `wants` (its
    /// readers', [`resident_wants`]), with room for `forms`. The native FP4
    /// columns `wants` may ask for are not held ([`DenseActs::of_sites`] holds
    /// them), nor an MXFP8 form that `forms` does not name. Load-time only.
    pub fn new(
        stream: &cuda_core::CudaStream,
        wants: WideForms,
        (cols, k): (usize, usize),
        forms: &[MmaForm],
    ) -> Result<DenseActs, GpuError> {
        let q32 = forms.iter().try_fold(
            GemmAct32::with_planes(stream, cols, k, wants.q32)?,
            |act, &f| act.with_form(stream, f),
        )?;
        Ok(DenseActs {
            q128: wants
                .q128
                .then(|| GemmAct::new(stream, cols, k))
                .transpose()?,
            q32,
        })
    }

    /// `cols` columns of `k` values in the quantized forms the resident sites
    /// `names` read: each [`MmaForm`] one copies, and where an NVFP4 site
    /// reads them the native FP4 form on a build that has it, the q8 blocks
    /// of 32 beside it only for a site of another type. Load-time only.
    pub fn of_sites(
        gpu: &Gpu,
        (w, names): (&Weights, &[&str]),
        (cols, k): (usize, usize),
    ) -> Result<DenseActs, GpuError> {
        let tys: Vec<SiteTy> = names
            .iter()
            .filter_map(|n| w.get(n).and_then(of_resident))
            .collect();
        let forms: Vec<MmaForm> = [MmaForm::Bf16, MmaForm::Mxfp8]
            .into_iter()
            .filter(|&f| reads_form(gpu, w, names, f))
            .collect();
        let stream = gpu.stream();
        let wants = WideActs::wants_of(&tys);
        let acts = DenseActs::new(
            stream,
            WideForms {
                q32: false,
                ..wants
            },
            (cols, k),
            &[],
        )?;
        let q32 = match Fp4Rows::of(&tys) {
            Fp4Rows::Alone => GemmAct32::new_native_input(stream, cols, k)?,
            Fp4Rows::Beside => GemmAct32::new_routed(stream, cols, k)?,
            Fp4Rows::Unread => GemmAct32::with_planes(stream, cols, k, wants.q32)?,
        };
        Ok(DenseActs {
            q32: forms
                .iter()
                .try_fold(q32, |act, &f| act.with_form(stream, f))?,
            ..acts
        })
    }

    /// The most device bytes [`DenseActs::of_sites`] holds for sites of
    /// types `tys`: an FP8_B128 site counted as one with a scale a row.
    #[must_use]
    pub fn bytes_of(tys: &[SiteTy], (cols, k): (usize, usize)) -> usize {
        let wants = WideActs::wants_of(tys);
        let fp4 = fp4_col_bytes(k) > 0 && Fp4Rows::of(tys) != Fp4Rows::Unread;
        let q32 = wants.q32 && !(fp4 && Fp4Rows::of(tys) == Fp4Rows::Alone);
        let reads = |ty: SiteTy| tys.contains(&ty);
        let forms = WideForms {
            q32,
            f32: false,
            ..wants.without_native()
        };
        // A BF16 or MXFP8 form's values, scale bytes and refusal word.
        forms.bytes(cols, k)
            + cols
                * (usize::from(fp4) * fp4_col_bytes(k)
                    + usize::from(reads(SiteTy::Bf16)) * (2 * k + 4)
                    + usize::from(wants.mxfp8) * mxfp8_col_bytes(k))
    }

    pub fn bytes(&self) -> usize {
        self.q128.as_ref().map_or(0, GemmAct::bytes) + self.q32.bytes()
    }

    /// The forms beside the f32 rows `f32` a site picks from.
    pub fn input<'a>(&'a self, f32: &'a DeviceBuffer<f32>) -> WideIn<'a> {
        WideIn {
            q128: self.q128.as_ref(),
            q32: Some(&self.q32),
            f32: Some(f32),
        }
    }

    /// The quantized forms as [`resident_quantize`] writes them.
    pub fn out(&mut self) -> (Option<&mut GemmAct>, &mut GemmAct32) {
        (self.q128.as_mut(), &mut self.q32)
    }

    /// The quantized forms as views ([`resident_gemm_norm_gate`]'s output).
    pub(crate) fn views_mut(&mut self) -> WideActsMut<'_> {
        WideActsMut {
            q128: self.q128.as_mut(),
            q32: Some(&mut self.q32),
        }
    }
}

/// Each form `q32` holds room for of the first `m` columns of the f32 rows
/// `x`: written (`enqueue_form_cols`, or the launch of the int8 `twins` whose
/// planes read it, which raises a column it refuses into `fault`) when a site
/// reads it (`reads`), else marked as another rows'.
fn write_forms(
    k: &WideKernels<'_>,
    stream: &cuda_core::CudaStream,
    (x, m): (&DeviceBuffer<f32>, usize),
    q32: &mut GemmAct32,
    (twins, fault): (Option<&Twin8Sites>, FaultSink),
    reads: impl Fn(MmaForm) -> bool,
) -> Result<(), GpuError> {
    for form in MmaForm::ALL {
        if !q32.has(form) {
            continue;
        }
        if !reads(form) {
            q32.forget(form);
            continue;
        }
        if form == MmaForm::Int8 {
            let twins = twins.ok_or(GpuError::state(
                "site::write_forms",
                "the int8 twins whose launch writes their rows' form",
            ))?;
            twins.int8_columns(stream, (x, m), q32, fault)?;
            continue;
        }
        k.g32(
            "site::write_forms",
            "the 32-value kernels a site's MMA form is written by",
        )?
        .enqueue_form_cols(stream, form, x, m, q32)?;
    }
    Ok(())
}

/// One gated block over a table: the three sites, their shapes, the gate·up
/// rule between them. The gate and up read the input rows through `input`;
/// the down reads the SwiGLU rows, slot `s` its own column `s`
/// ([`GemmInput::PerSlot`]).
pub struct Gated<'a> {
    pub w: &'a Weights,
    pub route: &'a GemmRoute,
    /// Gate, up and down: each site's type and weight.
    pub gate: (SiteTy, SiteWeight<'a>),
    pub up: (SiteTy, SiteWeight<'a>),
    pub down: (SiteTy, SiteWeight<'a>),
    /// Rows an expert of the gate and up: the SwiGLU's values a column.
    pub ff: usize,
    /// Rows an expert of the down.
    pub hidden: usize,
    pub rule: Act,
    pub input: GemmInput,
}

impl<'a> Gated<'a> {
    /// One of the block's sites as [`gemm`] takes it: type, weights, weight.
    fn at(&self, (ty, src): (SiteTy, SiteWeight<'a>)) -> (SiteTy, &'a Weights, SiteWeight<'a>) {
        (ty, self.w, src)
    }

    /// What the block refuses whatever the rows: words under a type with no
    /// grouped GEMM, and a rule the down's SwiGLU launch lacks
    /// ([`swiglu_launch`]) — checked before the first launch, so a block
    /// refused here has launched nothing.
    fn check(&self) -> Result<(), GpuError> {
        for (ty, src) in [self.gate, self.up, self.down] {
            src.check("site::gated", ty)?;
        }
        swiglu_launch((self.down.0, self.down.1.name()), self.rule).map(|_| ())
    }
}

/// Where a [`gated`] block's SwiGLU writes its rows: the form the down's type
/// reads on the wide arm ([`reads_wide`]). A form the down does not read may
/// be absent; a form it reads that is absent is refused by name.
///
/// A unit that holds a [`WideActs`] takes them from it
/// ([`WideActs::swiglu_rows`]), which holds every form its downs read. A
/// caller whose buffers are cut by width, outside a `WideActs`, states each
/// form it holds ([`SwigluRows::held`]).
pub struct SwigluRows<'a> {
    q128: Option<&'a mut GemmAct>,
    q32: Option<&'a mut GemmAct32>,
    f32: Option<&'a mut DeviceBuffer<f32>>,
    /// The scratch and the block order of the fused NVFP4 gate and up launch,
    /// which then stands for the block's gate, up and SwiGLU
    /// ([`SwigluRows::fused`]).
    gate_up: Option<(&'a mut GemmAct32, BlockOrder)>,
}

impl<'a> SwigluRows<'a> {
    /// The rows a block's gate, up and SwiGLU leave as the one fused NVFP4
    /// launch ([`Gemm32Kernels::enqueue_gate_up_fused32`]) into `act`, its
    /// blocks in `order`: the down's FP4 columns alone, the block's gate and up
    /// outputs unwritten. A block whose sites or rule the launch does not
    /// take is refused by name.
    #[must_use]
    pub fn fused(act: &'a mut GemmAct32, order: BlockOrder) -> SwigluRows<'a> {
        SwigluRows {
            q128: None,
            q32: None,
            f32: None,
            gate_up: Some((act, order)),
        }
    }

    /// The rows over the buffers a caller holds outside a [`WideActs`], one
    /// argument a form: a form left `None` is one the block's down must not
    /// read.
    #[must_use]
    pub fn held(
        q128: Option<&'a mut GemmAct>,
        q32: Option<&'a mut GemmAct32>,
        f32: Option<&'a mut DeviceBuffer<f32>>,
    ) -> SwigluRows<'a> {
        SwigluRows {
            q128,
            q32,
            f32,
            gate_up: None,
        }
    }
}

/// A [`gated`] block's rows: the input in the forms the gate and up read,
/// the gate and up outputs, the SwiGLU's rows and the down's output.
pub struct GatedIo<'a> {
    pub x: &'a WideIn<'a>,
    pub gate: &'a mut DeviceBuffer<f32>,
    pub up: &'a mut DeviceBuffer<f32>,
    pub rows: SwigluRows<'a>,
    pub y: &'a mut DeviceBuffer<f32>,
}

/// The gated block `blk` over `m` input columns: the gate and up GEMMs, the
/// rule's SwiGLU over the `n_slots` slot columns they wrote, and the down GEMM
/// over those `n_slots` columns into `io.y`. On a one-expert table
/// `n_slots == m`; on an expert table it is the slots of the `m` columns.
/// The launches are those of the sites' types ([`gemm`] and the SwiGLU's
/// quantizer into the down's form); a down that reads the plain SwiGLU's q8
/// blocks of 32 takes them from the up GEMM's SwiGLU epilogue where the up's
/// type has one (`swiglu32.rs`), the same bytes, `io.up` then left
/// unwritten; rows made by [`SwigluRows::fused`] take the gate, the up and
/// the SwiGLU from one launch, `io.gate` and `io.up` left unwritten. A form a
/// site reads that `io` lacks is refused by name, and
/// words a site cannot launch ([`SiteWeight`]) before the first launch.
pub fn gated(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    blk: &Gated<'_>,
    (m, n_slots): (usize, usize),
    io: GatedIo<'_>,
    fault: FaultSink,
) -> Result<(), GpuError> {
    blk.check()?;
    let GatedIo {
        x,
        gate,
        up,
        mut rows,
        y,
    } = io;
    let table = (blk.route, blk.input);
    if let Some((act, order)) = rows.gate_up {
        gate_up_fused(gpu, k, blk, (x, m), (&mut *act, order), fault)?;
        let h = WideIn {
            q128: None,
            q32: Some(&*act),
            f32: None,
        };
        let table = (blk.route, GemmInput::PerSlot);
        return gemm(gpu, k, blk.at(blk.down), blk.hidden, &h, table, n_slots, y);
    }
    gemm(gpu, k, blk.at(blk.gate), blk.ff, x, table, m, gate)?;
    // A down that reads the plain SwiGLU's q8 blocks of 32 takes them from the
    // up GEMM's SwiGLU epilogue where the up's type has one.
    let plain32 =
        swiglu_launch((blk.down.0, blk.down.1.name()), blk.rule)? == SwigluLaunch::Q32Plain;
    let fused = match rows.q32.as_deref_mut() {
        Some(act) if plain32 => {
            let y = SiteOut::Swiglu32 {
                g: &*gate,
                u: &mut *up,
                act,
                fault,
            };
            gemm_into(gpu.stream(), gpu, k, blk.at(blk.up), blk.ff, x, table, m, y)?
        }
        _ => false,
    };
    if !fused {
        gemm(gpu, k, blk.at(blk.up), blk.ff, x, table, m, up)?;
        swiglu(gpu, k, blk, (&*gate, &*up), n_slots, &mut rows, fault)?;
    }
    let h = WideIn {
        q128: rows.q128.as_deref(),
        q32: rows.q32.as_deref(),
        f32: rows.f32.as_deref(),
    };
    gemm(
        gpu,
        k,
        blk.at(blk.down),
        blk.hidden,
        &h,
        (blk.route, GemmInput::PerSlot),
        n_slots,
        y,
    )
}

/// A gated block whose three matrices are read as NVFP4: each the resident one, or the twin's planes of a
/// resident low-bit one ([`Nvfp4Twin`]).
pub struct TwinBlock<'a> {
    pub w: &'a Weights,
    pub route: &'a GemmRoute,
    /// The gate, up and down.
    pub sites: [&'a str; 3],
    pub ff: usize,
    pub hidden: usize,
}

/// [`gated`] over `blk` for the first `m` columns of `x` under the plain gate·up: the gate's and the up's planes
/// written into the twin, the fused launch into `act`, the down's planes, the down GEMM into `y`. A down may
/// share its slot with the gate or the up, not those two with each other. Refused by name: what the fused launch
/// refuses ([`SwigluRows::fused`]), and a resident site the twin does not hold that is no NVFP4 weight.
pub fn gated_twin(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    (blk, twin): (&TwinBlock<'_>, &mut Nvfp4Twin),
    (x, m): (&WideIn<'_>, usize),
    (act, order): (&mut GemmAct32, BlockOrder),
    y: &mut DeviceBuffer<f32>,
    fault: FaultSink,
) -> Result<(), GpuError> {
    let [gate, up, down] = blk.sites;
    for name in [gate, up] {
        twin.write_held(gpu, blk.w, name)?;
    }
    gate_up_fused(gpu, k, &blk.over(twin), (x, m), (&mut *act, order), fault)?;
    twin.write_held(gpu, blk.w, down)?;
    let h = WideIn {
        q128: None,
        q32: Some(&*act),
        f32: None,
    };
    let blk = blk.over(twin);
    let table = (blk.route, GemmInput::PerSlot);
    gemm(gpu, k, blk.at(blk.down), blk.hidden, &h, table, m, y)
}

impl<'a> TwinBlock<'a> {
    fn over<'b>(&self, twin: &'b Nvfp4Twin) -> Gated<'b>
    where
        'a: 'b,
    {
        let [gate, up, down] = self
            .sites
            .map(|name| (SiteTy::Nvfp4, SiteWeight::of_twin(name, twin)));
        Gated {
            w: self.w,
            route: self.route,
            gate,
            up,
            down,
            ff: self.ff,
            hidden: self.hidden,
            rule: Act::SiluMul,
            input: GemmInput::PerSlot,
        }
    }
}

/// A [`gated`] block's gate, up and SwiGLU over the first `m` columns of `x` as
/// the fused NVFP4 launch into `act`. Refused by name: a rule other than the
/// plain gate·up, a site with no NVFP4 planes ([`SiteWeight::nvfp4`]), a table not
/// filled for the `m` columns, and what the launch refuses.
fn gate_up_fused(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    blk: &Gated<'_>,
    (x, m): (&WideIn<'_>, usize),
    act: (&mut GemmAct32, BlockOrder),
    fault: FaultSink,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::gate_up_fused";
    if blk.rule != Act::SiluMul {
        return Err(GpuError::shape(
            WHAT,
            format!("{:?}: the fused gate and up runs SiluMul alone", blk.rule),
        ));
    }
    if blk.route.filled() != Some(m) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "{m} columns through a table filled for {:?}",
                blk.route.filled()
            ),
        ));
    }
    let (gate, up) = (blk.gate.1.nvfp4(WHAT, blk.w)?, blk.up.1.nvfp4(WHAT, blk.w)?);
    let x32 = x.q32.ok_or(GpuError::state(
        WHAT,
        "the gate and up's columns in the native FP4 form",
    ))?;
    k.g32(WHAT, "the 32-value kernels")?
        .enqueue_gate_up_fused32(
            gpu.stream(),
            [gate.weight(), up.weight()],
            blk.ff,
            (x32, blk.route, blk.input),
            act,
            fault,
        )
}

/// The launch a gated block's SwiGLU makes into the form its down's type
/// reads, under the gate·up rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwigluLaunch {
    /// `GemmKernels::enqueue_swiglu_act_quant` into q8_1 blocks of 128,
    /// under any rule (`SiluMul` is the launch `enqueue_swiglu_quant`
    /// makes).
    Q128,
    /// `Gemm32Kernels::enqueue_swiglu_quant32` into q8 blocks of 32 under
    /// `SiluMul`: its entry has no rule switch.
    Q32Plain,
    /// `Gemm32Kernels::enqueue_swiglu_act_quant32` into q8 blocks of 32
    /// under any other rule.
    Q32Rule,
    /// `ElemKernels::enqueue_swiglu` into f32 rows under `SiluMul`.
    F32,
    /// `ElemKernels::enqueue_swiglu_rule` into f32 rows under any other
    /// rule.
    F32Rule,
}

/// The launch of a SwiGLU into the form down site `(ty, name)` reads on the
/// wide arm ([`reads_wide`]) under `rule`; a rule the form's launch lacks is
/// refused by name.
fn swiglu_launch((ty, name): (SiteTy, &str), rule: Act) -> Result<SwigluLaunch, GpuError> {
    match (reads_wide(ty), rule) {
        (
            Form::Q8x128,
            Act::SiluMul
            | Act::SwigluClamp { .. }
            | Act::SwigluOai { .. }
            | Act::Situ { .. }
            | Act::SwigluGateClamp { .. },
        ) => Ok(SwigluLaunch::Q128),
        // `SiluMul` keeps the plain entry, which carries no rule switch; the
        // rule's entry writes the same bytes under it.
        (Form::Q8x32, Act::SiluMul) => Ok(SwigluLaunch::Q32Plain),
        (
            Form::Q8x32,
            Act::SwigluClamp { .. }
            | Act::SwigluOai { .. }
            | Act::Situ { .. }
            | Act::SwigluGateClamp { .. },
        ) => Ok(SwigluLaunch::Q32Rule),
        // `SiluMul` keeps the plain entry; the rule's entry writes the same
        // values under it.
        (Form::F32, Act::SiluMul) => Ok(SwigluLaunch::F32),
        (
            Form::F32,
            Act::SwigluClamp { .. }
            | Act::SwigluOai { .. }
            | Act::Situ { .. }
            | Act::SwigluGateClamp { .. },
        ) => Ok(SwigluLaunch::F32Rule),
        (Form::Q8Blocks32, _) => Err(GpuError::shape(
            "site::swiglu",
            format!(
                "{name} is {ty}: its SwiGLU rows are Q8Blocks32, which the wide GEMM writes none of"
            ),
        )),
    }
}

/// The rule's SwiGLU of the first `cols` columns of the gate and up rows
/// (`blk.ff` values each) into `rows`, in the form `blk`'s down reads: one
/// launch with the quantizer for a q8 form, the f32 rows otherwise, then the
/// [`MmaForm`] of them the down copies when `rows.q32` holds room for it.
fn swiglu(
    gpu: &Gpu,
    k: &WideKernels<'_>,
    blk: &Gated<'_>,
    (g, u): (&DeviceBuffer<f32>, &DeviceBuffer<f32>),
    cols: usize,
    rows: &mut SwigluRows<'_>,
    fault: FaultSink,
) -> Result<(), GpuError> {
    const WHAT: &str = "site::swiglu";
    let (ty, src) = blk.down;
    let name = src.name();
    let stream = gpu.stream();
    let lacks = |form: &'static str| {
        GpuError::shape(
            WHAT,
            format!("{name} is {ty} and reads {form}, which the SwiGLU rows lack"),
        )
    };
    match swiglu_launch((ty, name), blk.rule)? {
        SwigluLaunch::Q128 => {
            let a = rows
                .q128
                .as_deref_mut()
                .ok_or_else(|| lacks("q8_1 blocks of 128"))?;
            k.gemm
                .enqueue_swiglu_act_quant(stream, g, u, blk.rule, cols, a, fault)?;
            a.round_fp4(stream, cols)
        }
        SwigluLaunch::Q32Plain => {
            let a = rows
                .q32
                .as_deref_mut()
                .ok_or_else(|| lacks("q8 blocks of 32"))?;
            k.g32(
                WHAT,
                "the 32-value kernels a SwiGLU into q8 blocks of 32 runs on (this load holds none)",
            )?
            .enqueue_swiglu_quant32(stream, g, u, cols, a, fault)
        }
        SwigluLaunch::Q32Rule => {
            let a = rows
                .q32
                .as_deref_mut()
                .ok_or_else(|| lacks("q8 blocks of 32"))?;
            k.g32(
                WHAT,
                "the 32-value kernels a SwiGLU into q8 blocks of 32 runs on (this load holds none)",
            )?
            .enqueue_swiglu_act_quant32(stream, g, u, blk.rule, cols, a, fault)
        }
        SwigluLaunch::F32 => {
            let y = rows.f32.as_deref_mut().ok_or_else(|| lacks("f32 rows"))?;
            gpu.elem().enqueue_swiglu(stream, g, u, cols * blk.ff, y)?;
            match rows.q32.as_deref_mut() {
                Some(q32) => write_forms(k, stream, (&*y, cols), q32, (None, fault), |f| {
                    reads_form(gpu, blk.w, &[name], f)
                }),
                None => Ok(()),
            }
        }
        SwigluLaunch::F32Rule => {
            let y = rows.f32.as_deref_mut().ok_or_else(|| lacks("f32 rows"))?;
            gpu.elem()
                .enqueue_swiglu_rule(stream, blk.rule, (g, u), cols * blk.ff, (fault, y))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Form, Order, SiteTy, SwigluLaunch, WideActs, WideForms, WideKernels, a16_with_kv_fits,
        by_name_extra, file_site, gemm_weight, kgemv_order, reads_at, reads_wide, swiglu_launch,
    };
    use crate::gemm::{Gemm32Kernels, GemmKernels, GemmWeight, MmaForm};
    use crate::kquant::Act;
    use gguf::Split;
    use gguf::quant::{GgmlType, dequant_row};
    use gguf::write::{Layout, TensorDecl};
    use model::placement::kernels::{self, narrow::Beside};

    /// K and V run beside q where q is one of the low-bit types at whole super-blocks and both are Q8_0: an NVFP4, Q4_K or
    /// Q8_0 q, a k or v of another type and a width of half a super-block each run their launches.
    ///
    /// FAIL-first: the fit answering for `kv[0]` alone takes a Q8_0 k beside a Q4_K v.
    #[test]
    fn k_and_v_run_beside_a_low_bit_q_where_both_are_q8_0() {
        let q8 = SiteTy::Q8_0;
        for ty in [SiteTy::Iq3S, SiteTy::Iq2Xxs, SiteTy::Q3K, SiteTy::Q2K] {
            assert!(a16_with_kv_fits(ty, [q8; 2], 6656), "{ty}");
            assert!(!a16_with_kv_fits(ty, [q8; 2], 6656 + 128), "{ty}");
            assert!(!a16_with_kv_fits(ty, [q8, SiteTy::Q4K], 6656), "{ty}");
            assert!(!a16_with_kv_fits(ty, [SiteTy::Q4K, q8], 6656), "{ty}");
        }
        for ty in [SiteTy::Nvfp4, SiteTy::Q4K, q8] {
            assert!(!a16_with_kv_fits(ty, [q8; 2], 6656), "{ty}");
        }
    }

    /// A site's activation form is the kernel table's for its type at any width, except NVFP4,
    /// whose gemv reads whole q8_1 super-blocks of 256 values: at a width they do not divide (the
    /// 2688 and 3712 of a hidden and a shared width of 64 blocks) it reads the 32-value rows its
    /// one-expert `_sel` gemv takes.
    ///
    /// FAIL-first: `SiteEntry::reads_at` answering `reads()` for every width reads NVFP4 at 2688
    /// as the q8_1 rows.
    #[test]
    fn an_nvfp4_site_reads_the_form_its_width_takes() {
        for &ty in SiteTy::ALL {
            for k in [64usize, 256, 2688, 3712, 4096] {
                let want = if ty == SiteTy::Nvfp4 && !k.is_multiple_of(256) {
                    Form::Q8Blocks32
                } else {
                    ty.reads()
                };
                assert_eq!(reads_at(ty, k), want, "{ty} at {k}");
            }
        }
        assert_eq!(reads_at(SiteTy::Nvfp4, 2688), Form::Q8Blocks32);
        assert_eq!(reads_at(SiteTy::Nvfp4, 4096), Form::Q8x128);
    }

    /// The wide arm's form is the type's own except NVFP4's and Q2_0's: their GEMMs read the q8
    /// blocks of 32 where their gemvs read the q8_1 rows, so a unit that holds such a site holds
    /// the q8 blocks of 32 and no q8_1 blocks of 128 for it, at any width of its 64-value blocks.
    /// The FP4 columns beside them are NVFP4's alone.
    ///
    /// FAIL-first: `reads_wide` answering `ty.reads()` for NVFP4 or Q2_0 wants the q8_1 blocks of
    /// 128 and none of 32.
    #[test]
    fn an_nvfp4_site_wants_the_q32_rows_on_the_wide_arm() {
        for &ty in SiteTy::ALL {
            // PIN(2026-12-31): Q2_0 joined NVFP4 with its dense entry, whose wide launch is
            // `Gemm32Weight::Q2_0File` over `GemmAct32`.
            let want = if matches!(ty, SiteTy::Nvfp4 | SiteTy::Q2_0) {
                Form::Q8x32
            } else {
                ty.reads()
            };
            assert_eq!(reads_wide(ty), want, "{ty}");
        }
        let nvfp4 = WideForms {
            fp4: true,
            ..WideForms::q8(false, true)
        };
        assert_eq!(WideActs::wants(SiteTy::Nvfp4), nvfp4);
        assert_eq!(WideActs::wants(SiteTy::Q2_0), WideForms::q8(false, true));
        assert_eq!(
            WideActs::wants_of(&[SiteTy::Nvfp4, SiteTy::Nvfp4, SiteTy::Nvfp4]),
            nvfp4
        );
        // A K-quant gate and up beside an NVFP4 down hold both quantized forms.
        assert_eq!(
            WideActs::wants_of(&[SiteTy::Q4K, SiteTy::Nvfp4]),
            nvfp4.union(WideForms::q8(true, false))
        );
    }

    /// A by-name projection's extra launches follow the type: none for a site
    /// that reads the f32 rows or the q8 blocks of 32, the quantization for a
    /// K-quant, raw-block or NVFP4 site, and the token-major copy past one
    /// column for the row-major types alone (Q3_K, Q4_K, Q6_K), of which Q4_K and
    /// Q6_K go without it at the counts whose columns the device reads side by side.
    ///
    /// Mutants: the copy by [`kgemv_order`] alone (Q4_K at two columns: 2, not 1), and by it past one
    /// column (Q6_K of nine super-blocks, whose launch is token-major: 2, not 1).
    #[test]
    fn a_by_name_projection_counts_its_quantization_and_its_row_major_copy() {
        for (ty, one, few, rows) in [
            (SiteTy::Q8_0, 0, 0, 0),
            (SiteTy::F32, 0, 0, 0),
            (SiteTy::Bf16, 0, 0, 0),
            (SiteTy::Mxfp8, 0, 0, 0),
            (SiteTy::Mxfp6, 0, 0, 0),
            (SiteTy::Fp8B128, 0, 0, 0),
            (SiteTy::Q3K, 1, 2, 2),
            (SiteTy::Q4K, 1, 1, 2),
            (SiteTy::Q6K, 1, 1, 2),
            (SiteTy::Q5K, 1, 1, 1),
            (SiteTy::Iq4Xs, 1, 1, 1),
            (SiteTy::Iq1S, 1, 1, 1),
            (SiteTy::Iq2Xs, 1, 1, 1),
            (SiteTy::Q2K, 1, 1, 1),
            (SiteTy::Q2_0, 1, 1, 1),
            (SiteTy::Nvfp4, 1, 1, 1),
        ] {
            for (beside, at) in [
                (Beside::TwoBanks, [one, few, few, few, few]),
                (Beside::OneBank, [one, few, few, rows, rows]),
                (Beside::Never, [one, rows, rows, rows, rows]),
            ] {
                for (m, want) in [1, 2, 4, 5, 8].into_iter().zip(at) {
                    let got = by_name_extra((ty, 8 * 256), m, beside);
                    assert_eq!(got, want, "{ty}, {m} columns, {beside:?}");
                }
            }
        }
        for m in 1..=8 {
            let got = by_name_extra((SiteTy::Q6K, 9 * 256), m, Beside::Never);
            assert_eq!(got, 1, "Q6_K of nine super-blocks, {m} columns");
        }
    }

    /// Every family is the kernel table's dense row of one file type: a type
    /// has a family exactly where the table names a dense entry for it (F16,
    /// which loads widened to f32, is the f32 site of its widened rows), the
    /// family maps back to that type and is named by it in upper case, its
    /// grouped GEMM is the one the table names for the type, it is a
    /// `kgemv` exactly where it reads the q8_1 rows of 128 values, it
    /// launches by name (`BY_NAME`) exactly where it reads the f32 rows or
    /// the q8 blocks of 32, and by projection (`PROJECTED`) exactly where the
    /// table names a dense entry but Q5_0's.
    #[test]
    fn every_family_is_the_tables_dense_row_of_one_type() {
        // PIN(2026-10-21): consolidate the three site pins, preserving their assertions.
        let own = [
            GgmlType::F8E4M3_ROWS,
            GgmlType::MXFP8,
            GgmlType::NVFP4_ROWS,
            GgmlType::FP8_B128,
            GgmlType::MXFP6,
        ];
        for ty in gguf::QROWS.iter().map(|r| r.ty).chain(own) {
            let family = SiteTy::of_ggml(ty);
            if ty == GgmlType::F16 {
                assert_eq!(
                    family,
                    Some(SiteTy::F32),
                    "{ty}: the f32 site of its widened rows"
                );
                assert_eq!(kernels::dense(ty), None, "{ty}");
                continue;
            }
            assert_eq!(family.is_some(), kernels::dense(ty).is_some(), "{ty}");
            if let Some(s) = family {
                assert_eq!(s.ggml(), ty, "{s}");
            }
        }
        let expected = [
            (SiteTy::Q3K, GgmlType::Q3_K, "Q3_K", Some(GemmWeight::Q3K)),
            (SiteTy::Q4K, GgmlType::Q4_K, "Q4_K", Some(GemmWeight::Q4K)),
            (SiteTy::Q5K, GgmlType::Q5_K, "Q5_K", Some(GemmWeight::Q5K)),
            (SiteTy::Q6K, GgmlType::Q6_K, "Q6_K", Some(GemmWeight::Q6K)),
            (SiteTy::Q5_0, GgmlType::Q5_0, "Q5_0", None),
            (SiteTy::Q8_0, GgmlType::Q8_0, "Q8_0", None),
            (SiteTy::F32, GgmlType::F32, "F32", None),
            (SiteTy::Nvfp4, GgmlType::NVFP4, "NVFP4", None),
            (SiteTy::Mxfp8, GgmlType::MXFP8, "MXFP8", None),
            (SiteTy::Fp8B128, GgmlType::FP8_B128, "FP8_B128", None),
            (SiteTy::Bf16, GgmlType::BF16, "BF16", None),
            (
                SiteTy::Iq4Xs,
                GgmlType::IQ4_XS,
                "IQ4_XS",
                Some(GemmWeight::Iq4Xs),
            ),
            (SiteTy::Mxfp6, GgmlType::MXFP6, "MXFP6", None),
            // PIN(2026-12-31): the raw-block types beside IQ4_XS are sites.
            (
                SiteTy::Iq1S,
                GgmlType::IQ1_S,
                "IQ1_S",
                Some(GemmWeight::Iq1S),
            ),
            (
                SiteTy::Iq1M,
                GgmlType::IQ1_M,
                "IQ1_M",
                Some(GemmWeight::Iq1M),
            ),
            (
                SiteTy::Iq2Xxs,
                GgmlType::IQ2_XXS,
                "IQ2_XXS",
                Some(GemmWeight::Iq2Xxs),
            ),
            (
                SiteTy::Iq2Xs,
                GgmlType::IQ2_XS,
                "IQ2_XS",
                Some(GemmWeight::Iq2Xs),
            ),
            (
                SiteTy::Iq2S,
                GgmlType::IQ2_S,
                "IQ2_S",
                Some(GemmWeight::Iq2S),
            ),
            (
                SiteTy::Iq3Xxs,
                GgmlType::IQ3_XXS,
                "IQ3_XXS",
                Some(GemmWeight::Iq3Xxs),
            ),
            (
                SiteTy::Iq3S,
                GgmlType::IQ3_S,
                "IQ3_S",
                Some(GemmWeight::Iq3S),
            ),
            (SiteTy::Q2K, GgmlType::Q2_K, "Q2_K", Some(GemmWeight::Q2K)),
            (SiteTy::Q2_0, GgmlType::Q2_0, "Q2_0", None),
        ];
        assert_eq!(SiteTy::ALL.len(), expected.len());
        for (&s, (want, ty, label, grouped)) in SiteTy::ALL.iter().zip(expected) {
            assert_eq!(s, want);
            assert_eq!(s.ggml(), ty);
            assert_eq!(s.to_string(), label);
            assert_eq!(gemm_weight(s), grouped);
            assert_eq!(kgemv_order(s).is_some(), s.reads() == Form::Q8x128);
            let by_name = model::placement::accepts::dense_by_name(ty);
            assert_eq!(super::BY_NAME.contains(&s), by_name.is_some(), "{s}");
            if let Some(entry) = by_name {
                assert_eq!(SiteTy::of_entry(entry), Some(s), "{s}");
            }
            let projected = model::placement::accepts::dense_projected(ty);
            assert_eq!(super::PROJECTED.contains(&s), projected.is_some(), "{s}");
            if let Some(entry) = projected {
                assert_eq!(SiteTy::of_entry(entry), Some(s), "{s}");
            }
        }
        assert_eq!(SiteTy::Q5_0.reads(), Form::Q8Blocks32);
        assert_eq!(kgemv_order(SiteTy::Q5_0), None);
        assert_eq!(SiteTy::Nvfp4.reads(), Form::Q8x128);
        assert_eq!(kgemv_order(SiteTy::Nvfp4), Some(Order::TokenMajor));
        assert_eq!(SiteTy::Mxfp8.reads(), Form::F32);
        for s in SiteTy::ALL.iter().filter(|s| s.one_expert_sel()) {
            assert_eq!(kgemv_order(*s), Some(Order::TokenMajor), "{s}");
        }
    }

    /// A site's type is read from the file's header alone: a Q8_0 matrix of
    /// two rows of 64 is read as Q8_0 where Q8_0 is launched, and refused by
    /// name where only K-quants are; a Q3_K, a Q5_K, a Q5_0, an IQ4_XS, an MXFP8
    /// (bloomery's id, sized by the split) and a BF16 one are read as theirs; an
    /// MXFP4 one (a type no site launch reads), a matrix of another shape and a
    /// type outside the allowed list are refused by name.
    ///
    /// PIN(2026-12-31): the refused type with no launch was IQ3_S; it is a site family now
    /// (`SiteTy::Iq3S`), so MXFP4 stands in: its row has no dense entry.
    #[test]
    fn a_site_type_comes_from_the_header_and_a_type_with_no_launch_is_refused() {
        let decl = |name: &str, ty: GgmlType, bytes| TensorDecl {
            name: name.to_owned(),
            dims: vec![256, 2],
            type_id: ty.as_u32(),
            nbytes: bytes,
        };
        let layout = Layout::new(
            &[],
            vec![
                decl("shared", GgmlType::IQ4_XS, 2 * 136),
                TensorDecl {
                    name: "q8".to_owned(),
                    dims: vec![64, 2],
                    type_id: GgmlType::Q8_0.as_u32(),
                    nbytes: 2 * 2 * 34,
                },
                decl("q3", GgmlType::Q3_K, 2 * 110),
                decl("q5", GgmlType::Q5_K, 2 * 176),
                decl("q50", GgmlType::Q5_0, 2 * 8 * 22),
                decl("mx", GgmlType::MXFP8, 2 * 8 * 33),
                decl("bf", GgmlType::BF16, 2 * 256 * 2),
                decl("unsupported", GgmlType::MXFP4, 2 * 8 * 17),
            ],
        )
        .unwrap();
        let file = Split::header_only("sites.gguf".into(), &layout).unwrap();
        for (name, k, want) in [
            ("q8", 64, SiteTy::Q8_0),
            ("q3", 256, SiteTy::Q3K),
            ("q5", 256, SiteTy::Q5K),
            ("q50", 256, SiteTy::Q5_0),
            ("mx", 256, SiteTy::Mxfp8),
            ("bf", 256, SiteTy::Bf16),
        ] {
            assert_eq!(
                file_site(&file, "test", name, (2, k), SiteTy::ALL).ok(),
                Some(want),
                "{name}"
            );
        }
        assert_eq!(
            file_site(&file, "test", "shared", (2, 256), &super::PROJECTED).ok(),
            Some(SiteTy::Iq4Xs)
        );
        for (name, shape, allowed, want) in [
            (
                "q8",
                (2, 64),
                &[SiteTy::Q4K, SiteTy::Q6K][..],
                "q8 is q8_0 in the file",
            ),
            (
                "shared",
                (2, 256),
                &[SiteTy::Q4K][..],
                "shared is iq4_xs in the file",
            ),
            (
                "unsupported",
                (2, 256),
                SiteTy::ALL,
                "unsupported is mxfp4 in the file",
            ),
            ("q8", (4, 64), SiteTy::ALL, "it takes 4 rows of 64"),
            ("shared", (1, 256), SiteTy::ALL, "it takes 1 rows of 256"),
            ("shared", (2, 512), SiteTy::ALL, "it takes 2 rows of 512"),
        ] {
            let Err(chain::ChainError::Shape { what, detail }) =
                file_site(&file, "test", name, shape, allowed)
            else {
                panic!("{name} {shape:?}: not refused as a shape error");
            };
            assert_eq!(what, "test");
            assert!(detail.contains(want), "{name}: {detail}");
        }
    }

    /// The SwiGLU's launch is the down's form under the rule: every K-quant
    /// one launch into q8_1 blocks of 128, Q8_0 and NVFP4 (whose wide GEMM
    /// reads the q8 blocks of 32) the plain 32-value entry under `SiluMul`
    /// (the rule's entry for the clamp and the OAI form), F32, BF16 and MXFP8
    /// the plain f32 rows under `SiluMul` and the rule's f32 rows under the
    /// clamp, the OAI form and SiTU. Mutants: the f32 rule arm dropped (the
    /// rule refused on an f32 down, as before the MXFP8 blocks); the form
    /// read as `ty.reads()`, which sends an NVFP4 down to the q8_1 rows.
    #[test]
    fn the_swiglu_launch_is_the_downs_form_under_the_rule() {
        let clamp = Act::SwigluClamp { limit: 7.0 };
        let oai = Act::SwigluOai {
            alpha: crate::kquant::act::SWIGLU_OAI_ALPHA,
            limit: 7.0,
        };
        let launch = |ty, rule| swiglu_launch((ty, "down"), rule);
        for ty in [
            SiteTy::Q3K,
            SiteTy::Q4K,
            SiteTy::Q5K,
            SiteTy::Q6K,
            SiteTy::Iq4Xs,
            SiteTy::Iq1M,
            SiteTy::Q2K,
        ] {
            for rule in [Act::SiluMul, clamp, oai] {
                assert_eq!(launch(ty, rule).ok(), Some(SwigluLaunch::Q128), "{ty}");
            }
        }
        assert_eq!(
            launch(SiteTy::Q8_0, Act::SiluMul).ok(),
            Some(SwigluLaunch::Q32Plain)
        );
        for rule in [clamp, oai] {
            assert_eq!(launch(SiteTy::Q8_0, rule).ok(), Some(SwigluLaunch::Q32Rule));
        }
        assert_eq!(
            launch(SiteTy::Nvfp4, Act::SiluMul).ok(),
            Some(SwigluLaunch::Q32Plain)
        );
        assert_eq!(
            launch(SiteTy::Q2_0, Act::SiluMul).ok(),
            Some(SwigluLaunch::Q32Plain),
            "a Q2_0 down's wide GEMM reads the q8 blocks of 32"
        );
        for rule in [clamp, oai] {
            assert_eq!(
                launch(SiteTy::Nvfp4, rule).ok(),
                Some(SwigluLaunch::Q32Rule)
            );
        }
        let situ = Act::Situ {
            beta: 1.0,
            linear_beta: crate::kquant::act::SITU_LINEAR_BETA,
        };
        for ty in [SiteTy::F32, SiteTy::Bf16, SiteTy::Mxfp8] {
            assert_eq!(
                launch(ty, Act::SiluMul).ok(),
                Some(SwigluLaunch::F32),
                "{ty}"
            );
            for rule in [clamp, oai, situ] {
                assert_eq!(
                    launch(ty, rule).ok(),
                    Some(SwigluLaunch::F32Rule),
                    "{ty} {rule:?}"
                );
            }
        }
        for rule in [Act::SiluMul, clamp, oai] {
            match launch(SiteTy::Q5_0, rule) {
                Err(e) => {
                    let msg = e.to_string();
                    assert!(
                        msg.contains("down is Q5_0") && msg.contains("Q8Blocks32"),
                        "{msg}"
                    );
                }
                Ok(l) => panic!("a Q5_0 down launched {l:?}"),
            }
        }
    }

    #[test]
    fn a_bf16_site_reads_the_f32_rows_and_is_a_gemv() {
        assert_eq!(SiteTy::of_ggml(GgmlType::BF16), Some(SiteTy::Bf16));
        assert!(SiteTy::ALL.contains(&SiteTy::Bf16));
        assert_eq!(SiteTy::Bf16.reads(), Form::F32);
        assert_eq!(kgemv_order(SiteTy::Bf16), None);
        assert_eq!(gemm_weight(SiteTy::Bf16), None);
        assert_eq!(
            WideActs::wants(SiteTy::Bf16),
            WideForms {
                q128: false,
                q32: false,
                fp4: false,
                mxfp8: false,
                f32: true,
            }
        );
        assert_eq!(SiteTy::Bf16.to_string(), "BF16");
    }

    /// A unit's quantizer writes the MXFP8 form of the rows an FP8_B128 site reads, alone and beside
    /// the q8 blocks of another site, on a build with the native FP8 product: the form is of those
    /// rows and of the columns written, so the site's GEMM takes the native tile and not the f32
    /// rows. A build without it holds no such form. The unit's bytes are the ones its forms count.
    ///
    /// FAIL-first: `WideActsMut::quantize` with its MXFP8 launch removed leaves the form unwritten.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_quantizer_writes_the_mxfp8_form_an_fp8_site_reads() {
        let gpu = crate::Gpu::new().expect("a card");
        let stream = gpu.stream();
        let gemm = GemmKernels::load(gpu.context()).expect("the GEMM kernels");
        let g32 = Gemm32Kernels::load(gpu.context()).expect("the 32-value kernels");
        let kernels = WideKernels {
            gemm: &gemm,
            g32: Some(&g32),
        };
        let (cols, m, k) = (12, 9, 256);
        let rows: Vec<f32> = (0..cols * k)
            .map(|i| ((i * 37 % 257) as f32 - 128.0) / 64.0)
            .collect();
        let x = cuda_core::DeviceBuffer::from_host(stream, &rows).expect("the rows");
        for tys in [
            &[SiteTy::Fp8B128][..],
            &[SiteTy::Fp8B128, SiteTy::Nvfp4],
            &[SiteTy::Fp8B128, SiteTy::Q8_0],
        ] {
            let forms = WideActs::wants_of(tys).without_f32();
            let mut acts = WideActs::new(stream, forms, cols, k).expect("the unit's forms");
            assert_eq!(acts.bytes(), forms.bytes(cols, k), "{tys:?}");
            acts.quantize(&gpu, &kernels, gpu.unlabelled_sink(), &x, m, tys)
                .expect("the forms of m columns");
            let held = |n: usize| {
                acts.q32
                    .as_ref()
                    .is_some_and(|a| a.holds(MmaForm::Mxfp8, &x, n))
            };
            assert_eq!(held(m), crate::NATIVE_FP4, "{tys:?}");
            assert!(!held(m + 1), "{tys:?}");
        }
        assert!(gpu.take_fault().expect("the fault word").is_none());
    }

    /// [`super::kgemv_tokens_on`] over several columns is each column's own launch ([`super::kgemv`]
    /// at one column), bit for bit and token-major, for every K-quant a dense site runs: a pass of
    /// several rows takes a site in one launch and stays the steps it stands for. Q5_K runs as a
    /// device of either kind picks its one-column form. Rows past the columns stay as they were. A
    /// column's rows are the host's f64 dots of the dequantized rows with its values, within the rounding of
    /// its q8_1 form, and [`kgemv_rows`](super::kgemv_rows) writes the same bits row-major from a form of
    /// eight columns narrowed to the launch's (the draft head's launch). A Q6_K row of an odd super-block
    /// count, whose bytes do not fill its words, is among the widths.
    ///
    /// Mutants: the token-major copy left out (Q3_K, Q4_K and Q6_K rows land across the columns); a
    /// column's partial taken for another's in `walk::store_token_major` (Q5_K read once); the copy's two
    /// counts exchanged in `kgemv_rows` (Q5_K: "into rows: column 0 is not its own launch"); the form left
    /// at its eight columns ("into rows: past"); `cols_order` without its odd count (Q6_K, 9 super-blocks:
    /// the launch refused).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_k_quant_site_over_several_columns_is_each_columns_launch() {
        const COLS: usize = super::BY_NAME_COLS;
        const SENT: f32 = 7.5;
        // The super-block's bytes and where its f16 scales stand: Q4_K and Q5_K lead with two, Q3_K
        // and Q6_K close with one.
        let types = [
            (GgmlType::Q3_K, 110, &[108][..]),
            (GgmlType::Q4_K, 144, &[0, 2]),
            (GgmlType::Q5_K, 176, &[0, 2]),
            (GgmlType::Q6_K, 210, &[208]),
        ];
        let gpu = crate::Gpu::new().expect("a card");
        let stream = gpu.stream();
        let load = |once| {
            let mut kernels = super::ByNameKernels::load(&gpu).expect("the kernels");
            kernels.kgemv.kq.read_once = once;
            kernels
        };
        let forms = [
            ("one column by the down", load(false)),
            ("read once", load(true)),
        ];
        let mut rng = crate::span_test::Lcg(0x5eed_0051);
        for (ty, sb, scales) in types {
            let site = SiteTy::of_ggml(ty).expect("a site's type");
            // A Q6_K site of an odd count of super-blocks takes whole warps of four rows.
            let odd = (ty == GgmlType::Q6_K).then_some((9, 64));
            for (n_sb, n_rows) in [(2usize, 61usize), (6, 61), (12, 61)]
                .into_iter()
                .chain(odd)
            {
                let k = 256 * n_sb;
                let mut bytes: Vec<u8> = (0..n_rows * n_sb * sb)
                    .map(|_| (rng.next_u32() >> 24) as u8)
                    .collect();
                for block in bytes.chunks_mut(sb) {
                    for &at in scales {
                        // An f16 in [2^-10, 2^-9): finite rows.
                        block[at + 1] = 0x14 | (block[at + 1] & 3);
                    }
                }
                bytes.resize(bytes.len().next_multiple_of(4 * n_rows), 0);
                let words: Vec<u32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&b| u32::from_le_bytes(b))
                    .collect();
                let name = "derived.site".to_string();
                let mut w = crate::weights::Weights::default();
                let held = crate::weights::DevWeight::KQuant {
                    ty,
                    w: crate::DeviceTensor::upload(stream, &words, n_rows, words.len() / n_rows)
                        .expect("the matrix"),
                    k,
                };
                w.insert_derived(name.clone(), held).expect("a free name");
                let x: Vec<f32> = (0..COLS * k)
                    .map(|_| rng.half_to_one_and_a_half() - 1.0)
                    .collect();
                let run = |kernels: &super::ByNameKernels, x: &[f32], m: usize| -> Vec<u32> {
                    let x = cuda_core::DeviceBuffer::from_host(stream, x).expect("x");
                    let mut act = crate::Q8Act::with_slots(stream, m, k).expect("the form");
                    assert_eq!(
                        act.device_bytes(),
                        crate::Q8Act::bytes_at(m, k),
                        "{m} x {k}"
                    );
                    gpu.enqueue_quantize_q8_1(&x, &mut act).expect("quantize");
                    let rows = vec![SENT; (m + 1) * n_rows];
                    let mut stage =
                        cuda_core::DeviceBuffer::from_host(stream, &rows).expect("the stage");
                    let mut y = cuda_core::DeviceBuffer::from_host(stream, &rows).expect("y");
                    super::kgemv_tokens_on(
                        &gpu,
                        stream,
                        kernels,
                        (site, &w, &name),
                        &act,
                        gpu.unlabelled_sink(),
                        &mut stage,
                        &mut y,
                    )
                    .expect("the launch");
                    let y = y.to_host_vec(stream).expect("rows");
                    let past = &y[m * n_rows..];
                    assert!(past.iter().all(|&v| v == SENT), "{ty} {n_sb} {m}: past");
                    y[..m * n_rows].iter().map(|v| v.to_bits()).collect()
                };
                let alone: Vec<Vec<u32>> = (0..COLS)
                    .map(|c| run(&forms[0].1, &x[c * k..(c + 1) * k], 1))
                    .collect();
                assert!(
                    alone[0] != alone[1],
                    "{ty} {n_sb}: two columns of one value"
                );
                let mut row = vec![0.0f32; k];
                for r in 0..n_rows {
                    let at = r * n_sb * sb;
                    dequant_row(ty, &bytes[at..at + n_sb * sb], &mut row).expect("a row");
                    for (c, got) in alone.iter().enumerate() {
                        let terms = row
                            .iter()
                            .zip(&x[c * k..])
                            .map(|(&w, &x)| f64::from(w) * f64::from(x));
                        let want: f64 = terms.clone().sum();
                        let scale = terms.map(|t| t * t).sum::<f64>().sqrt();
                        let got = f64::from(f32::from_bits(got[r]));
                        assert!(
                            (got - want).abs() <= 0.03 * scale + 1e-6,
                            "{ty} {n_sb}, column {c}, row {r}: {got}, the host's {want} ({scale})"
                        );
                    }
                }
                let held = cuda_core::DeviceBuffer::from_host(stream, &x).expect("x");
                let mut act = crate::Q8Act::with_k(stream, COLS, k).expect("the form");
                assert!(act.take_cols(COLS + 1).is_err() && act.take_cols(0).is_err());
                for (form, kernels) in &forms {
                    for m in 1..=COLS {
                        act.take_cols(m).expect("a narrower form");
                        gpu.enqueue_quantize_q8_1(&held, &mut act)
                            .expect("quantize");
                        let rows = vec![SENT; (COLS + 1) * n_rows];
                        let mut stage =
                            cuda_core::DeviceBuffer::from_host(stream, &rows).expect("the stage");
                        let mut y = cuda_core::DeviceBuffer::from_host(stream, &rows).expect("y");
                        super::kgemv_rows(
                            &gpu,
                            kernels,
                            (site, &w, &name),
                            &act,
                            gpu.unlabelled_sink(),
                            &mut stage,
                            &mut y,
                        )
                        .expect("the launch");
                        let y = y.to_host_vec(stream).expect("rows");
                        assert!(
                            y[m * n_rows..].iter().all(|&v| v == SENT),
                            "{ty}, {n_sb} super-blocks, {m} columns, {form}, into rows: past"
                        );
                        for (c, want) in alone.iter().take(m).enumerate() {
                            assert!(
                                (0..n_rows).all(|r| y[r * m + c].to_bits() == want[r]),
                                "{ty}, {n_sb} super-blocks, {m} columns, {form}, into rows: column \
                                 {c} is not its own launch"
                            );
                        }
                    }
                }
                for (form, kernels) in &forms {
                    for m in 1..=COLS {
                        let got = run(kernels, &x[..m * k], m);
                        for (c, want) in alone.iter().take(m).enumerate() {
                            assert!(
                                got[c * n_rows..(c + 1) * n_rows] == want[..],
                                "{ty}, {n_sb} super-blocks, {m} columns, {form}: column {c} is \
                                 not its own launch"
                            );
                        }
                    }
                }
            }
        }
        assert!(gpu.take_fault().expect("the fault word").is_none());
    }

    /// A gemv behind a gated norm that wrote its quantized rows leaves the bits it leaves over the f32
    /// rows of the plain norm: every type whose gemv reads q8_1 rows, over 1 to 8 rows, in the form
    /// [`super::ByName::form`] hands the norm. The gemv is given rows of NaN, which it may not read.
    ///
    /// Mutants: `part_on` quantizing whatever `written` holds (the fault word, at the first type);
    /// `narrow::filled` by the columns one after another at any count (Q2_K at 2 rows: "no q8_1 form of
    /// 2 columns").
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_gemv_reads_the_form_a_norm_before_it_wrote() {
        use super::{BY_NAME_COLS as COLS, ByName, ByNameKernels, Out};
        use crate::card_leg::tests::{stack_bytes, words_of};
        use crate::linear::norm_gate::{GdnGate, NormGateArgs, NormGateKernels};
        use crate::overlap::tests::bits;
        use cuda_core::DeviceBuffer;
        use model::placement::kernels::narrow;
        const ROWS: usize = 32;
        // An even count of super-blocks, which every type's gemv takes at any row count.
        const N_V: usize = 8;
        const K: usize = 128 * N_V;
        let gpu = crate::Gpu::new().expect("a card");
        let (stream, sink) = (gpu.stream(), gpu.unlabelled_sink());
        let kernels = ByNameKernels::load(&gpu).expect("the kernels");
        let norm = NormGateKernels::load(gpu.context()).expect("the norm");
        let mut rng = crate::span_test::Lcg(0x5eed_0057);
        let mut values = |n: usize| {
            let v: Vec<f32> = (0..n).map(|_| rng.half_to_one_and_a_half() - 1.0).collect();
            DeviceBuffer::from_host(stream, &v).expect("values")
        };
        let (o, z, gain) = (values(COLS * K), values(COLS * K), values(128));
        let nan = DeviceBuffer::from_host(stream, &vec![f32::NAN; COLS * K]).expect("rows");
        let mut y = DeviceBuffer::<f32>::zeroed(stream, COLS * K).expect("the norm's rows");
        let mut seen = 0;
        for ty in gguf::QROWS.iter().map(|r| r.ty) {
            if narrow::by_name(ty, 1, gpu.beside()).is_none() || ty == GgmlType::NVFP4 {
                continue;
            }
            seen += 1;
            let words = words_of(&stack_bytes(ty, ROWS, K, 0x5eed + seen), ROWS);
            let held = crate::weights::DevWeight::KQuant {
                ty,
                w: crate::DeviceTensor::upload(stream, &words, ROWS, words.len() / ROWS)
                    .expect("the matrix"),
                k: K,
            };
            let mut w = crate::weights::Weights::default();
            w.insert_derived("derived.site".to_owned(), held)
                .expect("a free name");
            let site = (&w, "derived.site");
            let mut by = ByName::for_sites(&gpu, &w, [site.1], COLS).expect("the forms");
            for m in 1..=COLS {
                let k = (Some(&kernels), None);
                let mut run = |filled: bool| {
                    let mut out = DeviceBuffer::<f32>::zeroed(stream, m * ROWS).expect("out");
                    let args = NormGateArgs {
                        o: &o,
                        z: &z,
                        w: &gain,
                        gate: GdnGate::Sigmoid,
                        eps: 1e-6,
                        n_v: N_V,
                        m,
                        fault: sink,
                        y: &mut y,
                    };
                    let to = Out::whole(&mut out);
                    if filled {
                        let (form, mut written) = by
                            .form(&gpu, site, m)
                            .unwrap_or_else(|e| panic!("{ty}, {m} rows: {e}"))
                            .expect("a form");
                        norm.enqueue_norm_gate_into(stream, args, form)
                            .expect("the norm that writes the form");
                        let to_sink = (sink, &mut written);
                        by.part_on(&gpu, stream, k, site, to_sink, &nan, m, to)
                    } else {
                        norm.enqueue_norm_gate(stream, args).expect("the norm");
                        by.gemv_on(&gpu, stream, k, site, sink, &y, m, to)
                    }
                    .unwrap_or_else(|e| panic!("{ty}, {m} rows, filled {filled}: {e}"));
                    let fault = gpu.take_fault().expect("the fault word");
                    assert!(
                        fault.is_none(),
                        "{ty}, {m} rows, filled {filled}: {fault:?}"
                    );
                    bits(stream, &out)
                };
                let want = run(false);
                assert!(want.iter().any(|&v| v << 1 != 0), "{ty}, {m} rows: zeros");
                assert!(run(true) == want, "{ty}, {m} rows: other values");
            }
        }
        assert!(seen >= 14, "{seen} types");
    }

    /// A unit holds the forms its sites read, f32 rows included: the SwiGLU
    /// rows of a down that reads f32 (MXFP8, MXFP6, BF16, F32, FP8_B128) are held by
    /// the `WideActs` that `wants_of` the down sizes, and counted in its bytes,
    /// so a caller never supplies them ad hoc. An input's f32 rows are the
    /// caller's (`without_f32`). Mutant: `wants` ignoring `Form::F32`, which
    /// puts the MXFP8, MXFP6, BF16 and F32 rows below out of their forms.
    #[test]
    fn a_down_that_reads_f32_wants_f32_rows_in_the_units_forms_and_bytes() {
        let q8 = WideForms::q8;
        let f32_rows = WideForms {
            q128: false,
            q32: false,
            fp4: false,
            mxfp8: false,
            f32: true,
        };
        for &ty in SiteTy::ALL {
            let w = WideActs::wants(ty);
            assert_eq!(w.f32, reads_wide(ty) == Form::F32, "{ty}");
            assert_eq!(w.q128, reads_wide(ty) == Form::Q8x128, "{ty}");
        }
        for ty in [SiteTy::Mxfp8, SiteTy::Mxfp6, SiteTy::Bf16, SiteTy::F32] {
            let wants = WideActs::wants_of(&[ty]);
            assert_eq!(wants.without_native(), f32_rows, "{ty}");
            assert_eq!(wants.without_native().without_f32(), WideForms::NONE);
        }
        // The MXFP8 form beside them is the W8A8 tile's alone, whose weights are E4M3 or, in an MXFP6 site,
        // E2M3 (`mxfp8_w8a8_reads`), and counted only where the build has the product that reads it.
        for &ty in SiteTy::ALL {
            let w8a8 = matches!(ty, SiteTy::Mxfp8 | SiteTy::Mxfp6 | SiteTy::Fp8B128);
            assert_eq!(WideActs::wants(ty).mxfp8, w8a8, "{ty}");
        }
        assert_eq!(WideActs::wants(SiteTy::Fp8B128).of_swiglu(), f32_rows);
        let native = usize::from(crate::NATIVE_FP4) * 3 * (256 + 256 / 32 + 4);
        let fp8 = WideActs::wants(SiteTy::Fp8B128).without_f32();
        assert_eq!(fp8.bytes(3, 256), native);
        // A mixed set holds the union: a K-quant gate·up beside an MXFP8 down.
        assert_eq!(
            WideActs::wants_of(&[SiteTy::Q4K, SiteTy::Mxfp8, SiteTy::Q8_0]),
            WideForms {
                q128: true,
                q32: true,
                fp4: false,
                mxfp8: true,
                f32: true,
            }
        );
        assert_eq!(WideActs::wants_of(&[]), WideForms::NONE);
        assert_eq!(
            WideActs::wants_of(&[SiteTy::Q4K, SiteTy::Q6K]),
            q8(true, false)
        );
        // The f32 rows are cols · k values: the bytes `WideActs::new` allocates.
        let (cols, k) = (3, 256);
        assert_eq!(f32_rows.bytes(cols, k), cols * k * 4);
        assert_eq!(q8(false, false).bytes(cols, k), 0);
        assert_eq!(
            f32_rows.union(q8(true, false)).bytes(cols, k),
            cols * k * 4 + q8(true, false).bytes(cols, k)
        );
    }
}
