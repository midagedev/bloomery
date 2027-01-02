//! Grouped int8 tensor-core GEMM: K-quant weights times q8_1 activations for
//! a batch of token columns, each column routed to one expert of a stack —
//! the prefill shape of a MoE layer, and with a one-expert stack the dense
//! projection. For slots `s < n_slots`,
//! `y[s][n] = Σ_k W[e(s)][n][k] · x[c(s)][k]`, where `e(s)` is the slot's
//! routed expert and `c(s)` its activation column: `s / top_k` when every
//! slot of a token reads the token's input ([`GemmInput::Shared`], gate and
//! up), `s` when each slot has its own ([`GemmInput::PerSlot`], down).
//!
//! Between a gate·up pair and its down, [`GemmKernels::enqueue_swiglu_quant`]
//! writes the down's activations straight from the two GEMMs' rows:
//! `silu(g)·u` per slot column, quantized in the same launch
//! (`gemm_swiglu_quant`), the bytes SwiGLU followed by the quantizer write.
//!
//! Three launches and no host synchronisation between them. The q8_1
//! quantizer every gemv reads ([`Gpu::enqueue_quantize_gemm`] launches the
//! same `q3k_quantize_q8_1` into a [`GemmAct`], which holds more columns
//! than a `Q8Act` may) writes the activations. [`GemmKernels::enqueue_route`]
//! turns the router's ids into a table on the card: the slots grouped by
//! expert, ascending slot order within an expert, cut into tiles of at most
//! [`GEMM_BN`] columns, and the tile count. [`GemmKernels::enqueue_gemm`]
//! launches one block per (tile, `GEMM_BM`-row slab) over a grid sized for
//! the most tiles `n_slots` slots can make; a block past the table's count
//! returns at once, and an expert no slot picked has no tile, so its weights
//! are never read.
//!
//! A one-expert table's launch is `wide.rs`'s instead: the same operands and
//! the same bits over blocks of 64 rows by up to 256 columns, whose rows are
//! decoded once for all of the block's columns (`wide_rows.rs`).
//!
//! One file per owner: `grouped.rs` the GEMM (its decode, staging and block
//! walk, and [`GemmKernels::enqueue_gemm`]), `route.rs` the route table,
//! `swiglu.rs` the SwiGLU quantizer's launcher, `swiglu32.rs` the SwiGLU
//! epilogue an up GEMM of either family writes the down's q8 blocks of 32
//! through, `act.rs` the activation
//! scratch and its quantizer launch, and `kernels.rs` the one device module
//! every entry is declared in — one `#[cuda_module]`, so one bundle load for
//! the whole family.
//!
//! The 32-value family is the same shape for the weights whose scales come
//! per 32 values (Q8_0, IQ4_NL, Q5_1), over [`GemmAct32`] activations (one scale and
//! one code sum per 32 values, K any multiple of 32), in a device module of
//! its own ([`Gemm32Kernels`], `kernels32.rs`): `gemm32.rs` the GEMM and its
//! numeric contract, `act32.rs` the activations and their two quantizers,
//! `remap.rs` the route table over ids mapped to a card stack's slots or to
//! the host, and `f32tile.rs` the wide F32 product. Its GEMMs read the same
//! [`GemmRoute`] as the K-quant ones.
//!
//! `batch.rs` is the sequence over both families a remapped card route runs
//! between the model's places launch and its card sum
//! ([`enqueue_gemm_batch`]): the route table, the gate and up GEMMs, the
//! SwiGLU of the card slots' places and the down GEMM.
//!
//! [`Gpu::enqueue_quantize_gemm`]: crate::Gpu::enqueue_quantize_gemm

mod act;
#[macro_use]
mod grouped;
mod route;
mod swiglu;
#[macro_use]
mod swiglu32;

// After `grouped`: the entries expand its macros, which are in scope only
// after that module's declaration.
mod kernels;

mod act32;
// After `grouped`: its entry expands that module's block.
mod bulk;
mod bulk_experts;
mod f32tile;
#[cfg(bloomery_nvfp4_mma)]
mod fp4_dense;
mod fp4_rows;
mod gate_up;
pub(crate) use gate_up::round_block;
#[cfg(bloomery_nvfp4_mma)]
mod nvfp4mma;
#[macro_use]
mod gemm32;
mod remap;
pub(crate) mod twin;

// After `gemm32`, for the same reason.
mod kernels32;
mod mxfp8gemm;
// After `grouped`: their blocks take that module's vote.
mod pair;
mod pair_down;
mod pair_walk;
mod wide;
mod wide_rows;

mod batch;

pub use act::GemmAct;
pub(crate) use act::GemmActPlanesMut;
pub(crate) use act32::quant32_group;
pub use act32::{GemmAct32, JoinNorm32Args, MmaForm};
pub use batch::{DownW, DownWin, GateUp, enqueue_gemm_batch};
pub use bulk::{BULK_LINE, BulkForm, BulkKernels, UNPACKED_ROWS};
pub use bulk_experts::BulkStack;
pub use f32tile::LINE as F32_TILE_LINE;
pub(crate) use f32tile::mxfp8_w8a8_reads;
pub(crate) use f32tile::{
    Bf16Cols, Bf16Out, Bf16Rows, Bf16WordCols, F32Cols, F32Rows, F32T_THREADS_U32, HcUpMixArgs,
    MMA_COLS, MMA_ROWS, MMA_THREADS, MMA_WARP_COLS, MMA_WARP_ROWS, MMA_WARP_SCRATCH, MmaCols,
    MmaRows, MmaTile, OutForm, STAGE_FLOATS, STAGES, TileRows, bf16_mma_body, bf16_mma_fine_body,
    bf16_mma_launch, bf16_mma_tile, f32_tile_body, fine_grid, fine_launch, form_col, land_values,
    mma_grid, mma_launch_words, mma_tile_origin, store_refused, tile_launch,
};
pub use f32tile::{Mxfp8NormGateArgs, ProductOut};
pub use gate_up::{GateUpArgs, GateUpKernels};
pub use gemm32::{GateUp32Args, Gemm32Args, Gemm32Weight, Q8_0pEntry};
pub use grouped::{GemmArgs, GemmInput, GemmWeight};
pub use kernels::GemmKernels;
pub use kernels32::Gemm32Kernels;
pub use pair::GateUpSwiglu;
pub use pair_walk::{RoutedForm, pair_mean_cols};
pub use remap::{RouteForm, place_map};
pub use route::{BlockOrder, GemmRoute, GemmTile, RouteSet};
pub(crate) use swiglu::q8_planes;
pub use swiglu32::SwigluSlots;
pub(crate) use twin::TwinPlanes;
pub use twin::arm::{Int8Arm, TWIN_SLOTS, TwinArm};
pub use twin::int8::{Int8Host, Int8Walk, Outliers, ValueRows};
pub use twin::sites::{Twin8Sites, TwinOf};
pub use twin::{Nvfp4Twin, TWIN_ROWS, finer_than_twin, slot_bytes as twin_slot_bytes};
pub use wide::DenseForm;

/// Slots one route table and one GEMM take: 40,960 rows, a long prompt's
/// whole walk, at ten slots a row.
pub const GEMM_SLOT_CAP: usize = 409_600;
/// Slots of the widest unit a family sizes its scratch by unless it names its
/// own: a 4096-token ubatch at ten slots a token (ten routed experts, or nine
/// and the shared one).
pub const GEMM_MAX_SLOTS: usize = 40_960;
const _: () = assert!(GEMM_MAX_SLOTS <= GEMM_SLOT_CAP);
/// Columns (slots) one tile holds: eight n-tiles of eight.
pub const GEMM_BN: usize = 64;
/// Values one step of the 32-value family's K walk covers: two blocks. A
/// [`GemmAct32`] column is padded to whole steps.
pub const GEMM32_STEP: usize = 64;
