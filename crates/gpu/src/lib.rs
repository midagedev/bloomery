//! bloomery-gpu — the engine's CUDA kernels and their host launchers, as a
//! library.
//!
//! A gemv's K (values per activation column) is a launch argument; the
//! arithmetic bodies live in `cores::` as device-callable functions
//! (docs/gpu-design.md decision 6). The crate
//! must be compiled with `cargo oxide`; the codegen backend embeds the
//! compiled device bundle in a `.oxart` member of this crate's rlib, and
//! the anchor reference emitted inside `kernels::load` pulls that member
//! into any final binary that calls this API.
//!
//! K enters the kernels as `n_sb` (super-blocks per row, K = 256·n_sb) plus
//! the iteration counts the q8 scratch layout needs (`half_it` =
//! ceil(n_sb/2) two-super-block groups, `quad_it` = ceil(n_sb/4)
//! four-super-block groups); `Q8Act` owns the pairing between them. The
//! launch contracts bind every buffer length as products of those scalars —
//! the grammar has no division, so the ceils travel as arguments.

#![allow(
    rustdoc::private_intra_doc_links,
    reason = "public docs name crate-private constants and kernels on purpose: the crate is \
              not published, its docs are read in source or with --document-private-items, \
              and the link keeps the name checkable"
)]

use ::model::placement::kernels::narrow::Beside;
use cuda_core::{CudaContext, CudaModule, CudaStream, DeviceBuffer, LaunchConfig1D};
use cuda_device::float::add_rn_f32;
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread, warp};
use cuda_host::cuda_module;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

pub mod arch;
pub mod argmax_spread;
pub mod attention_h128;
mod attention_h128_ring;
pub mod attn_res;
pub mod attn_res_step;
pub mod autotune;
mod behind;
pub mod best;
pub mod cand;
pub mod capsync;
mod raw_async;
pub use raw_async::DeviceBufferRaw;
pub mod card_bytes;
pub mod card_experts;
pub mod card_leg;
pub mod card_slots;
pub mod checkpoint;
pub mod cols4;
pub mod compress;
pub mod cores;
pub mod damp_gate;
pub mod dense_join;
pub mod device;
pub mod draft;
pub mod draft_taps;
pub mod dspark;
pub mod elem;
pub mod engram_delta;
pub mod engram_gate;
mod expert_input;
pub mod fault;
pub mod flash;
pub mod flash_chunk;
pub mod flash_gqa;
mod flash_gqa_h128_prefill;
pub mod flash_gqa_h128_swa;
pub mod flash_gqa_prefill;
pub mod flash_gqa_prefill_512;
mod flash_gqa_ring;
pub mod flash_gqa_rows;
pub mod folder;
pub mod fused;
pub mod gate_up_pair;
pub mod gated_quant;
pub mod gelu;
pub mod gemm;
pub(crate) mod graph;
pub mod hc;
pub mod hc_f32_pieces;
pub mod hc_gated;
pub mod hc_ident;
pub mod hc_narrow;
pub mod hc_turn;
pub mod hca;
pub mod head;
pub mod head_rows;
pub mod head_up;
pub mod heads_gemm;
pub mod host;
pub mod hybrid;
pub mod imatrix;
pub mod index_key;
pub mod indexer;
pub mod indexer_fp8;
pub mod iq;
pub mod iq_quant;
pub mod iq_sel;
pub mod joined;
pub mod joined_gemv;
pub mod kpool;
pub mod kquant;
pub mod kv_format;
pub mod kv_quant_gqa;
pub mod kv_quant_h128;
pub mod kv_quant_mla512;
pub mod lane;
pub mod latent;
pub mod latent_gated;
pub mod linear;
pub mod loop_control;
pub mod mamba2;
pub mod mamba2_ssd;
pub mod media;
pub mod model;
pub mod moe_fused;
pub mod mtp;
pub mod multimax;
pub mod mxfp4;
pub mod mxfp4_sel;
mod mxfp6;
pub mod mxfp8_sel;
pub mod norm_proj;
pub mod norm_proj_bf16;
mod overlap;
pub mod parts;
pub mod pass_call;
pub mod planes;
pub mod ple;
pub mod probe;
pub mod prompt_timing;
pub mod q38;
pub mod q3k_sel;
pub mod q4k_sel;
pub mod q5;
pub mod q5_1_sel;
pub mod q6k_heads;
pub mod q6k_ids;
pub mod q6k_sel;
pub mod q8_0_sel32;
pub mod q8f32;
pub mod qk_clip;
pub mod qk_rms;
pub mod qsa;
pub mod quant_sel;
pub mod raw_a16;
pub mod raw_cols;
pub(crate) mod raw_down_join;
pub(crate) mod raw_gate_up_q8;
pub(crate) mod recur;
pub mod rel_bias;
pub mod rel_bias_prefill;
pub mod relu2_clamp;
pub mod replay_scratch;
pub(crate) mod ring_gemm;
pub mod ring_list;
pub(crate) mod room;
pub mod rope_neox;
pub mod rope_norm;
pub mod rope_table;
pub mod rope_tail;
pub mod round_clock;
pub mod route_body;
pub mod route_core;
pub mod route_dial;
pub mod route_norm;
pub(crate) mod route_pick;
pub mod route_softmax;
pub mod route_steer;
pub mod routed_block;
pub mod router;
pub mod rows;
pub(crate) mod seq_rows;
pub mod site;
#[cfg(test)]
mod span_test;
pub(crate) mod tensor;
/// The base-alignment check of a vector launch's buffers, for the family crates' launchers.
pub use tensor::check_alignment;
pub mod token_major;
pub(crate) mod upload;
pub mod vha;
pub(crate) mod view;
pub mod w13_split;
pub mod waits;
pub(crate) mod watchdog;
pub mod weights;
pub mod words;

pub use fault::{FAULT_NONE, FAULT_WORDS, Fault, FaultSink, FaultSite, LAYER_HEAD, LAYER_NONE};
pub use graph::{
    Branch, FLAG_WAIT_OPS, FamilyLaunches, Graph, HostFlags, KERNEL_VARIANTS, KernelNode,
    MappedHost, NodeInfo, StagedRows, VariantCensus, Waits, capture_template, capturing, histogram,
    mem_batch, node_info, op_add, op_barrier_sys, op_wait_geq, op_write, variant_census,
};
pub use model::launcher::{HostLaunches, OnStep};
pub use model::{GpuModel, Slots};
pub use replay_scratch::{POISON, ReplayLeft, ReplayScratch, ReplaySpan, ReplayStep};
pub use room::elastic::{
    CARD_ROOM_ASK, Elastic, ElasticBody, ElasticStats, FilledBytes, GiveBackState, GivePhases,
    HELD_NO_PAGES, HELD_NO_QUANTUM, KvGiveback, LENT_SITE, LentRoom, free_for_card, give_back,
    give_back_at_reset, is_card_oom, settle_to_margin,
};
pub use room::host::host_backed;
pub use room::host_grow::{
    HostGrowBook, HostGrowStats, HostYieldMove, HostYielder, make_beside, take_host_yield,
};
pub use room::kv::{
    CardKeep, FitYield, FreedBytes, KvBacking, KvBackings, KvRoomBody, RoomTensor, fit_rooms,
    kv_backing, take_yield_first,
};
pub use room::kv_stage::{KvStage, stage_pays};
pub use room::tier as tier_rooms;
pub use room::{SharedPages, StackRoom};
pub use watchdog::Busy as EngineBusy;
/// The engine over the DeepSeek-V2-Lite chain — what `GpuModel` alone named
/// before the skeleton became generic over its architecture.
pub type Deepseek2Model = GpuModel<arch::deepseek2::Body>;
/// The qwen3moe engine: the whole model on one card.
pub type Qwen3moeModel = GpuModel<arch::qwen3moe::Body>;
/// The nemotron_h engine: the whole model on one card.
pub type NemotronHModel = GpuModel<arch::nemotron_h::Body>;

/// The nemotron_h_moe engine: the whole model on one card.
pub type NemotronHMoeModel = GpuModel<arch::nemotron_h_moe::Body>;
pub use tensor::{
    DeviceTensor, HostFill, LentUploads, PartedBuffer, PinnedStage, Pitched, Q8Act, TensorWindow,
    Window, WindowMut, copy_row, dtod_2d, fill_u32_async, host_filled, host_filled_beside,
    pinned_zeroed, to_host, upload_2d, window, write_u32_async,
};

/// Host-side failure: context creation, module loading, device allocation,
/// launch, capture, or copy-back.
///
/// The variants are the kinds a reader has to tell apart when a gate prints
/// one: a driver refusal, a caller's geometry mistake, a missing tensor or
/// metadata key, a model object that is not ready, or a failure another
/// crate already described. Every variant names the entry point it came
/// from, because the same geometry complaint reaches a dozen kernels.
#[derive(Debug)]
pub enum GpuError {
    /// A CUDA driver entry point returned a failure code. `op` names the
    /// driver call our wrapper made; a plain `?` on a cuda-core call has no
    /// name of ours to add.
    Driver {
        op: Option<&'static str>,
        source: cuda_core::DriverError,
    },
    /// The embedded device module could not be loaded into the context.
    Module(Box<cuda_host::EmbeddedModuleError>),
    /// A launch configuration does not meet a kernel's launch contract.
    Launch(Box<cuda_core::LaunchContractError>),
    /// The GGUF file could not be read.
    Load(Box<gguf::LoadError>),
    /// An argument breaks an entry point's geometry contract: `what` is the
    /// entry point, `detail` the lengths or shapes that disagree.
    Shape { what: &'static str, detail: String },
    /// A GGUF metadata key the loader needs is absent from the file.
    Metadata {
        what: &'static str,
        key: &'static str,
    },
    /// A tensor is not resident, or is resident in a device format other
    /// than the one the caller reads it as.
    Tensor {
        what: &'static str,
        name: String,
        need: &'static str,
    },
    /// The model does not hold what the call needs: a stage, that stage's
    /// residency, an output head, or a captured graph.
    State {
        what: &'static str,
        missing: &'static str,
    },
    /// Planning, metadata or dequantization carried up from the model crate.
    Model(Box<::model::ModelError>),
    /// The host's plan for the card was refused — its placement, a step's
    /// plan, a step's host rows — by `what`. `source` is the planner's own
    /// error, whatever crate made it, so the chain keeps it.
    Plan {
        what: &'static str,
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// The card and the hybrid host tier lost step with each other: a go that
    /// did not land in time, a card that ran ahead of the host, a handoff of
    /// another sequence number or layer. The tier has released every pending
    /// wait, or `detail` names the tier link end that left one standing, and
    /// refuses to serve again, so the model is unusable, not the call's
    /// arguments wrong.
    Protocol { what: &'static str, detail: String },
    /// A failed service, or a later call a poisoned tier refuses, while the
    /// last release left a tier link end's card waits standing. `source`
    /// keeps the service's error kind and driver code; `detail` names the end
    /// that could not settle its posts. The model's drop frees card memory,
    /// which waits for those waits, so a caller keeps the model alive or ends
    /// the process.
    Unsettled {
        what: &'static str,
        source: Box<GpuError>,
        detail: String,
    },
    /// The residency machine refused a flip whose expert the host would
    /// serve from the file, not from resident pages, once its pages were
    /// read in again: `refused` names the expert and where it was sent. The
    /// machine is unchanged and the refusal counted; a caller that can do
    /// without the flip goes on (a prompt call's pick admits nothing).
    Unresident {
        what: &'static str,
        refused: host::swap::Unresident,
    },
    /// A kernel raised the card's fault word (crate::fault): an input it has
    /// no defined answer for, at `fault`'s layer and site. The step that
    /// read it back returned no token, and the state it wrote — caches,
    /// rings — holds what the fault condemned. `behind` is the call's other
    /// error when the word was read after it failed (a later token refused,
    /// a launch failed, a host refusal the card did not make at or before
    /// that layer): the fault is the call's error because it poisons the
    /// model, and that error's text rides along.
    Fault {
        what: &'static str,
        fault: Fault,
        behind: Option<Box<GpuError>>,
    },
    /// A model refused a step because an earlier step raised `fault`; its
    /// state is condemned until a `reset`.
    Poisoned { what: &'static str, fault: Fault },
    /// The hybrid host tier refused `what` because an earlier service failed
    /// and poisoned it: `poison` is why — refused input, which a reset lifts,
    /// or a failure, a panic or a lost expert tier card, which only a reload
    /// clears.
    HostPoisoned {
        what: &'static str,
        poison: Box<host::Poison>,
    },
    /// An engine-thread wait on the card ran out of its bound
    /// ([`host::ENGINE_BOUND`]): the work `what` waited for had not finished
    /// after `waited`. The card is stuck at work that waits on something
    /// that did not come, or far slower than any step; `note` is what the
    /// host tier's residency machine held then ([`swap::SwapMachine::stall_note`]),
    /// empty without one or where the wait cannot reach it.
    ///
    /// [`swap::SwapMachine::stall_note`]: host::swap::SwapMachine::stall_note
    Stalled {
        what: &'static str,
        waited: std::time::Duration,
        bound: std::time::Duration,
        note: String,
    },
    /// The link to an expert tier on another node failed
    /// ([`host::node`]): its control channel closed, timed out or carried
    /// what the protocol does not, or the file its page is shared through
    /// could not be made or opened. A tier lost this way is a lost card.
    Link { what: &'static str, detail: String },
    /// cuda-core's retirement thread ran no marker a settle queued ([`Gpu::settle_frees`]) within
    /// its bound: marker `marker` of 2 was still waiting after `waited`, past `bound`. The thread
    /// is one a process and runs the cleanups ahead of the marker first, each a `cuMemFree` that
    /// waits for every stream of the device, or runs nothing while a frees hold stands
    /// ([`capsync::Frees`]): `held_polls` of the `polls` the wait made saw a hold up and
    /// `held_now` are up at the end, so one line says which of the two it was. `name` is the
    /// replaced weight a load waited to see freed, the last of them ([`GpuError::for_buffer`]);
    /// `None` for a wait of no load.
    Retirement {
        name: Option<String>,
        marker: usize,
        waited: std::time::Duration,
        bound: std::time::Duration,
        polls: u32,
        held_polls: u32,
        held_now: usize,
    },
    /// The driver had no memory for a buffer ([`room::elastic::no_buffer`]). `what` is the entry
    /// point that asked and `name` the tensor or the part of the load the buffer is for, `None`
    /// until a caller that knows it says so ([`GpuError::for_buffer`]). `memory` says whose memory
    /// was asked, which the driver's code does not: it is one code for the card's and for the
    /// host's page-locked memory. `bytes` is what was asked, `None` where the allocation was made
    /// below any entry of ours. `free` holds the card's free bytes and the host's available bytes,
    /// both read right after the refusal, `None` when one could not be read; `source` is the
    /// driver's refusal.
    NoBuffer {
        what: &'static str,
        name: Option<String>,
        memory: Memory,
        bytes: Option<usize>,
        free: FreeBytes,
        source: cuda_core::DriverError,
    },
    /// A room's fit could not back the pages the rows a sequence reached
    /// lie on: the device holds fewer free bytes than the fit asked, and
    /// nothing made room. `what` names the store the room backs; `detail`
    /// the fit's terms — the positions, the bytes of new pages the fit
    /// still asked, the page it was backing among the room's, the pages
    /// the room had backed, and the device's free bytes then (or why they
    /// could not be read); `source` the driver's own refusal of the page.
    /// `asked` is the bytes of new pages the failing room still asked,
    /// `free` the device's free bytes then (when they could be read) and
    /// `page` the room's page: the numbers a caller that can free bytes
    /// takes the shortfall from. `spill` is set when the room that ran out
    /// is a spill room (its pages go to the host past the card's margin):
    /// freed card bytes cannot cure it.
    NoRoom {
        what: &'static str,
        detail: String,
        source: Box<GpuError>,
        asked: usize,
        free: Option<usize>,
        page: usize,
        spill: bool,
    },
    /// Slot `slot`'s rooms could not be backed for the rows its next call
    /// writes, asked before anything of that call ran ([`model::GpuModel::grow`]):
    /// `source` is the room's [`GpuError::NoRoom`]. No other slot's sequence
    /// moved and the model is not poisoned; the slot's own reset gives its
    /// pages back and leaves it whole.
    SlotRoom { slot: usize, source: Box<GpuError> },
}

/// Whose memory a refused buffer asked for ([`GpuError::NoBuffer`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// The card's.
    Card,
    /// The host's, page-locked for the card (`cuMemAllocHost`, `cuMemHostAlloc`,
    /// `cuMemHostRegister`).
    Host,
    /// The refusal came from a call that does not say: the driver answers both with one code.
    Unsaid,
}

impl std::fmt::Display for Memory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Memory::Card => "card memory",
            Memory::Host => "page-locked host memory",
            Memory::Unsaid => "memory (the card's or the host's, the driver does not say)",
        })
    }
}

/// What a refused buffer left ([`GpuError::NoBuffer`]): the card's free bytes and the host's
/// available bytes, `None` for one that could not be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeBytes {
    pub card: Option<usize>,
    pub host: Option<u64>,
}

impl std::fmt::Display for FreeBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.card {
            Some(b) => write!(f, "the card has {b} B free")?,
            None => write!(f, "the card's free bytes could not be read")?,
        }
        match self.host {
            Some(b) => write!(f, " and the host {b} B available"),
            None => write!(f, " and the host's available bytes could not be read"),
        }
    }
}

impl GpuError {
    /// A geometry contract broken by the caller of `what`.
    pub fn shape(what: &'static str, detail: impl Into<String>) -> GpuError {
        GpuError::Shape {
            what,
            detail: detail.into(),
        }
    }

    /// A tensor `what` looked up that is absent or in the wrong format;
    /// `need` completes "is not …".
    pub fn tensor(what: &'static str, name: impl Into<String>, need: &'static str) -> GpuError {
        GpuError::Tensor {
            what,
            name: name.into(),
            need,
        }
    }

    /// A [`GpuError::NoRoom`] with `note` added to its detail: what a caller
    /// that tried to free card bytes and still ran out says of the attempt.
    /// Any other error is returned as it is.
    #[must_use]
    pub(crate) fn noting_room(self, note: impl std::fmt::Display) -> GpuError {
        match self {
            GpuError::NoRoom {
                what,
                detail,
                source,
                asked,
                free,
                page,
                spill,
            } => GpuError::NoRoom {
                what,
                detail: format!("{detail}; {note}"),
                source,
                asked,
                free,
                spill,
                page,
            },
            other => other,
        }
    }

    /// This error of a tensor's memory with the tensor `name` it was for: a [`GpuError::NoBuffer`]
    /// or a [`GpuError::Retirement`] that has no name yet, or a [`GpuError::NoRoom`], whose own name
    /// is its store's. Any other error is returned as it is.
    #[must_use]
    pub(crate) fn for_buffer(self, name: &str) -> GpuError {
        match self {
            GpuError::NoBuffer {
                what,
                name: None,
                memory,
                bytes,
                free,
                source,
            } => GpuError::NoBuffer {
                what,
                name: Some(name.to_owned()),
                memory,
                bytes,
                free,
                source,
            },
            GpuError::Retirement {
                name: None,
                marker,
                waited,
                bound,
                polls,
                held_polls,
                held_now,
            } => GpuError::Retirement {
                name: Some(name.to_owned()),
                marker,
                waited,
                bound,
                polls,
                held_polls,
                held_now,
            },
            e @ GpuError::NoRoom { .. } => e.noting_room(format_args!("for {name}")),
            other => other,
        }
    }

    /// A model object `what` needs that the caller has not built yet.
    pub fn state(what: &'static str, missing: &'static str) -> GpuError {
        GpuError::State { what, missing }
    }

    /// A metadata key `what` reads that the file does not carry.
    pub(crate) fn metadata(what: &'static str, key: &'static str) -> GpuError {
        GpuError::Metadata { what, key }
    }

    /// The card and the host tier `what` serves out of step, described by
    /// `detail`.
    pub(crate) fn protocol(what: &'static str, detail: impl Into<String>) -> GpuError {
        GpuError::Protocol {
            what,
            detail: detail.into(),
        }
    }

    /// The link to a tier node `what` uses failed, as `detail` says.
    pub(crate) fn link(what: &'static str, detail: impl Into<String>) -> GpuError {
        GpuError::Link {
            what,
            detail: detail.into(),
        }
    }

    /// The fault `fault` that `what` read back from the card's fault word.
    #[must_use]
    pub fn fault(what: &'static str, fault: Fault) -> GpuError {
        GpuError::Fault {
            what,
            fault,
            behind: None,
        }
    }

    /// A host plan `what` asked for, refused with `source`.
    pub fn plan(
        what: &'static str,
        source: impl Into<Box<dyn std::error::Error + Send + Sync>>,
    ) -> GpuError {
        GpuError::Plan {
            what,
            source: source.into(),
        }
    }
}

/// `v` as the `u32` a kernel scalar or a launch dimension takes. `as` would
/// wrap a count past `u32::MAX` into a smaller geometry the launch contract
/// may still accept, so a value that does not fit is a `Shape` error of the
/// entry point `what`, naming the argument `name`.
pub fn launch_u32(what: &'static str, name: &'static str, v: usize) -> Result<u32, GpuError> {
    u32::try_from(v)
        .map_err(|_| GpuError::shape(what, format!("{name} = {v} does not fit the kernel's u32")))
}

/// The first of `lens`' `(name, len, need)` buffers shorter than a launch
/// reads or writes, as a `Shape` error of the entry point `what`.
pub(crate) fn short(what: &'static str, lens: &[(&str, usize, usize)]) -> Result<(), GpuError> {
    match lens.iter().find(|(_, got, need)| got < need) {
        Some((name, got, need)) => Err(GpuError::shape(
            what,
            format!("{name}.len() {got} < {need}"),
        )),
        None => Ok(()),
    }
}

/// Columns a group of [`ColGroups`] holds at most: the m-column cores'.
pub const COL_GROUP: usize = 8;

/// Columns `col0 .. col0 + cols` of an activation cut into the column groups
/// a grouped launch runs ([`Gpu::enqueue_gemv_q3k_groups`] and the grouped
/// entries built on it): the first group of `lead` columns, then groups of
/// [`COL_GROUP`], the last the rest. Each group is the m-column launch over
/// its own columns — column `c` bit for bit the one-column launch on that
/// column (`cores::q3k_row_dot`) — and a row-major output keeps group `g`'s
/// `rows × m` block at `rows · c0`, `c0` its first column counted from
/// `col0`: the groups' own outputs laid end to end. A prompt batch cuts its
/// tokens into chunks the same way, so each chunk's block is the one its own
/// launch writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColGroups {
    col0: usize,
    lead: usize,
    cols: usize,
}

impl ColGroups {
    /// The groups of `cols` columns from `col0` whose first holds `lead`;
    /// refused unless `1 <= lead <= min(COL_GROUP, cols)`.
    pub fn new(col0: usize, lead: usize, cols: usize) -> Result<ColGroups, GpuError> {
        if lead == 0 || lead > COL_GROUP.min(cols) {
            return Err(GpuError::shape(
                "ColGroups::new",
                format!(
                    "a first group of {lead} columns out of {cols}: it holds 1..={COL_GROUP} of them"
                ),
            ));
        }
        Ok(ColGroups { col0, lead, cols })
    }

    /// The first column, counted in the activation.
    #[must_use]
    pub fn col0(&self) -> usize {
        self.col0
    }

    /// The first group's columns.
    #[must_use]
    pub fn lead(&self) -> usize {
        self.lead
    }

    /// Columns over every group.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Groups: the first, then `⌈(cols − lead) / COL_GROUP⌉`.
    #[must_use]
    pub fn count(&self) -> usize {
        col_group_count(self.lead, self.cols)
    }

    /// Group `g`'s first column counted from `col0`, and its columns (0 past
    /// the last group).
    #[must_use]
    pub fn group(&self, g: usize) -> (usize, usize) {
        col_group(g, self.lead, self.cols)
    }
}

/// Group `g` of the column groups whose first holds `lead` of `cols`
/// columns ([`ColGroups`]): its first column and its column count, 0 for a
/// group past the last. Integer arithmetic only: kernels and hosts read the
/// groups through this one rule.
#[inline(always)]
#[must_use]
pub fn col_group(g: usize, lead: usize, cols: usize) -> (usize, usize) {
    let c0 = if g == 0 {
        0
    } else {
        lead + COL_GROUP * (g - 1)
    };
    let len = if g == 0 { lead } else { COL_GROUP };
    (c0, len.min(cols.saturating_sub(c0)))
}

/// Groups of `cols` columns whose first holds `lead` ([`col_group`]): the
/// first, then `⌈(cols − lead) / COL_GROUP⌉`. `1 <= lead <= cols`.
#[inline(always)]
#[must_use]
pub fn col_group_count(lead: usize, cols: usize) -> usize {
    1 + (cols - lead).div_ceil(COL_GROUP)
}

/// The group column `c` belongs to among the column groups whose first holds
/// `lead` ([`col_group`]).
#[inline(always)]
#[must_use]
pub fn col_group_of(c: usize, lead: usize) -> usize {
    if c < lead {
        0
    } else {
        1 + (c - lead) / COL_GROUP
    }
}

/// A row's `m` sums from the per-lane partials of an m-column core:
/// `warp::reduce_sum_f32` per column, the one-column kernels' tree, the
/// columns past `m` left at 0.0. `m` must be warp-uniform — a launch-wide or
/// group-wide constant in every caller.
#[inline(always)]
#[must_use]
pub fn col_sums(f: [f32; 8], m: usize) -> [f32; 8] {
    let mut s = [0.0f32; 8];
    s[0] = warp::reduce_sum_f32(f[0]);
    if m > 1 {
        s[1] = warp::reduce_sum_f32(f[1]);
    }
    if m > 2 {
        s[2] = warp::reduce_sum_f32(f[2]);
    }
    if m > 3 {
        s[3] = warp::reduce_sum_f32(f[3]);
    }
    if m > 4 {
        s[4] = warp::reduce_sum_f32(f[4]);
    }
    if m > 5 {
        s[5] = warp::reduce_sum_f32(f[5]);
    }
    if m > 6 {
        s[6] = warp::reduce_sum_f32(f[6]);
    }
    if m > 7 {
        s[7] = warp::reduce_sum_f32(f[7]);
    }
    s
}

/// Lane 0's store of a row's `m` values: `y[base + c·stride] = v[c]` for
/// `c < m`, one guarded store per column with a constant index (a loop over
/// `c` would index `v` at run time and put it in a local depot).
///
/// # Safety
///
/// `1 <= m <= 8`, every slot `base + c·stride` for `c < m` inside `y`, and
/// no other thread of the launch writes any of them.
#[inline(always)]
pub unsafe fn store_cols(
    y: &mut DisjointSlice<f32>,
    base: usize,
    stride: usize,
    m: usize,
    v: [f32; 8],
) {
    // SAFETY: each store is guarded by c < m, so its slot is one this fn's
    // contract puts inside y and gives to this thread alone.
    unsafe {
        *y.get_unchecked_mut(base) = v[0];
        if m > 1 {
            *y.get_unchecked_mut(base + stride) = v[1];
        }
        if m > 2 {
            *y.get_unchecked_mut(base + 2 * stride) = v[2];
        }
        if m > 3 {
            *y.get_unchecked_mut(base + 3 * stride) = v[3];
        }
        if m > 4 {
            *y.get_unchecked_mut(base + 4 * stride) = v[4];
        }
        if m > 5 {
            *y.get_unchecked_mut(base + 5 * stride) = v[5];
        }
        if m > 6 {
            *y.get_unchecked_mut(base + 6 * stride) = v[6];
        }
        if m > 7 {
            *y.get_unchecked_mut(base + 7 * stride) = v[7];
        }
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::Driver {
                op: Some(op),
                source,
            } => write!(f, "{op}: {source}"),
            GpuError::Driver { op: None, source } => write!(f, "{source}"),
            GpuError::Module(e) => write!(f, "{e}"),
            GpuError::Launch(e) => write!(f, "{e}"),
            GpuError::Load(e) => write!(f, "{e}"),
            GpuError::Shape { what, detail } => write!(f, "{what}: {detail}"),
            GpuError::Metadata { what, key } => write!(f, "{what}: metadata key {key} missing"),
            GpuError::Tensor { what, name, need } => write!(f, "{what}: {name} is not {need}"),
            GpuError::State { what, missing } => write!(f, "{what}: {missing}"),
            GpuError::Model(e) => write!(f, "{e}"),
            GpuError::Plan { what, source } => write!(f, "{what}: {source}"),
            GpuError::Protocol { what, detail } => write!(f, "{what}: {detail}"),
            GpuError::Unsettled {
                what,
                source,
                detail,
            } => write!(f, "{source}; {what} release: {detail}"),
            GpuError::Unresident { what, refused } => write!(f, "{what}: {refused}"),
            GpuError::Fault {
                what,
                fault,
                behind,
            } => {
                write!(f, "{what}: device fault at {fault:#}")?;
                match behind {
                    Some(e) => write!(f, "; the call also failed: {e}"),
                    None => Ok(()),
                }
            }
            GpuError::Poisoned { what, fault } => write!(
                f,
                "{what}: the model is poisoned by an earlier device fault at {fault:#}; reset() \
                 clears it"
            ),
            GpuError::HostPoisoned { what, poison } => write!(
                f,
                "{what}: an earlier hybrid service failed and released the stream: {poison}"
            ),
            GpuError::Link { what, detail } => write!(f, "{what}: {detail}"),
            GpuError::Retirement {
                name,
                marker,
                waited,
                bound,
                polls,
                held_polls,
                held_now,
            } => {
                f.write_str("settle_retirements: ")?;
                if let Some(name) = name {
                    write!(
                        f,
                        "the load waited for the card memory of the weights it replaced, the last \
                         {name}: "
                    )?;
                }
                write!(
                    f,
                    "cuda-core's retirement thread had not run marker {marker} \
                     of 2 after {waited:?}, past its bound {bound:?}; a frees hold was up in \
                     {held_polls} of {polls} polls, {held_now} up now ({})",
                    if *held_polls > 0 || *held_now > 0 {
                        "the thread runs nothing while a hold stands"
                    } else {
                        "no hold: the thread is behind the cleanups ahead of the marker"
                    }
                )
            }
            GpuError::NoBuffer {
                what,
                name,
                memory,
                bytes,
                free,
                source,
            } => {
                let name = name.as_deref().unwrap_or("an unnamed buffer");
                write!(f, "{what}: no {memory} for {name}: ")?;
                match bytes {
                    Some(b) => write!(f, "{b} B asked; ")?,
                    None => write!(f, "its bytes are not known here; ")?,
                }
                write!(f, "after the refusal {free}: {source}")
            }
            GpuError::NoRoom {
                what,
                detail,
                source,
                ..
            } => write!(f, "{what}: {detail}: {source}"),
            GpuError::SlotRoom { slot, source } => {
                write!(f, "slot {slot} cannot grow: {source}")
            }
            GpuError::Stalled {
                what,
                waited,
                bound,
                note,
            } => {
                write!(
                    f,
                    "{what}: the card's work did not finish in {waited:?}, bound {bound:?}"
                )?;
                if note.is_empty() {
                    Ok(())
                } else {
                    write!(f, "; {note}")
                }
            }
        }
    }
}

impl std::error::Error for GpuError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            GpuError::Driver { source, .. } | GpuError::NoBuffer { source, .. } => Some(source),
            GpuError::Module(e) => Some(&**e),
            GpuError::Launch(e) => Some(&**e),
            GpuError::Load(e) => Some(&**e),
            GpuError::Model(e) => Some(&**e),
            GpuError::Plan { source, .. } => Some(&**source),
            GpuError::Unsettled { source, .. } => Some(&**source),
            GpuError::NoRoom { source, .. } | GpuError::SlotRoom { source, .. } => Some(&**source),
            GpuError::Fault {
                behind: Some(e), ..
            } => Some(&**e),
            _ => None,
        }
    }
}

impl From<cuda_core::DriverError> for GpuError {
    fn from(source: cuda_core::DriverError) -> GpuError {
        GpuError::Driver { op: None, source }
    }
}

impl From<cuda_host::EmbeddedModuleError> for GpuError {
    fn from(e: cuda_host::EmbeddedModuleError) -> GpuError {
        GpuError::Module(Box::new(e))
    }
}

impl From<cuda_core::LaunchContractError> for GpuError {
    fn from(e: cuda_core::LaunchContractError) -> GpuError {
        GpuError::Launch(Box::new(e))
    }
}

impl From<gguf::LoadError> for GpuError {
    fn from(e: gguf::LoadError) -> GpuError {
        GpuError::Load(Box::new(e))
    }
}

impl From<::model::ModelError> for GpuError {
    fn from(e: ::model::ModelError) -> GpuError {
        GpuError::Model(Box::new(e))
    }
}

/// A plan the chain crate refused is the same refusal here: its `Shape` and `Tensor` errors become this
/// crate's two variants of the same names, with the text a gate pins unchanged.
impl From<chain::ChainError> for GpuError {
    fn from(e: chain::ChainError) -> GpuError {
        match e {
            chain::ChainError::Shape { what, detail } => GpuError::Shape { what, detail },
            chain::ChainError::Tensor { what, name, need } => GpuError::Tensor { what, name, need },
        }
    }
}

#[cfg(test)]
mod test_gguf;

#[cfg(test)]
mod chain_error_tests {
    use super::GpuError;
    use chain::ChainError;

    /// A refusal of the chain crate converts into the variant of its own name and reads the same:
    /// `what`, then the detail or the tensor's name.
    #[test]
    fn a_chain_refusal_keeps_its_variant_and_its_text() {
        let shape = ChainError::shape("qwen35moe plan", "layer 3: no kernel");
        let text = shape.to_string();
        match GpuError::from(shape) {
            GpuError::Shape { what, detail } => {
                assert_eq!(
                    (what, detail.as_str()),
                    ("qwen35moe plan", "layer 3: no kernel")
                );
            }
            other => panic!("a shape refusal became {other:?}"),
        }
        assert_eq!(
            GpuError::shape("qwen35moe plan", "layer 3: no kernel").to_string(),
            text
        );
        let tensor = ChainError::tensor("w", "token_embd.weight", "in the file");
        let text = tensor.to_string();
        let got = GpuError::from(tensor);
        assert!(matches!(got, GpuError::Tensor { .. }), "{got:?}");
        assert_eq!(got.to_string(), text);
    }
}

/// The most rows a Q4_K weight has where its two to eight columns take the tensor-core entry
/// (`q4k_gemv_mma`, 16 rows a block, every value the m-column entry's): [measured, RTX 5090, 8
/// columns, Glimmer] k and v (256 rows) 7.5 us against the m-column entry's 15.7, q (4,096 rows)
/// 21.1 against 20.0, the FFN's gate (19,968 rows) 75.7 against 67.7.
pub const Q4K_MMA_MAX_ROWS: usize = 1024;

/// One 128-value q8_1 block of column `col` of the activation plane based at
/// `x0`, quantized and stored in the three gemv permutations plus the group
/// sums and the block scale. The body of `kernels::q3k_quantize_q8_1` — the
/// whole numeric contract of q8_1 activations lives here once, and every
/// kernel that writes q8_1 activations reaches it, so their bytes agree by
/// construction rather than by inspection.
///
/// Lives outside the `#[cuda_module]` for the reason `cores` does: a
/// device-callable body. It is not in `cores` because its stores need the
/// module's `DisjointSlice` outputs, which no core takes.
///
/// A block holding a non-finite value has no q8_1 form:
/// [`q8_1_quant_vals`] refuses it (NaN scale, zero codes and sums), and this
/// raises `site` on `fault` for it.
///
/// # Safety
///
/// - `b < 2 * n_sb` and `x.len() >= x0 + (col + 1) * 256 * n_sb`, so the
///   lane's four values are inside column `col` of `x`.
/// - `half_it >= ceil(n_sb / 2)` and `quad_it >= ceil(n_sb / 4)`, and the
///   planes hold at least `col + 1` columns: `q3` of `64 * half_it` words,
///   `q4` of `256 * quad_it`, `q6` of `128 * half_it`, `s8` of `8 * n_sb` and
///   `d8` of `2 * n_sb`. The block's word slots then stay inside column `col`
///   of each plane.
/// - All 32 lanes of one warp enter with the same `(col, b)`, `lane` is the
///   calling lane's id, and no other warp of the grid enters with that pair:
///   the collectives are warp-wide, and each store's slot belongs to this
///   lane alone.
///
/// A kernel caller discharges these from its launch facts (`crate::view`'s
/// module doc): the `requires` clauses bounding `x` and the planes, `(col,
/// b)` split from its warp-uniform block index past its guard, and `half_it`,
/// `quad_it` as `n_sb.div_ceil(2)`, `n_sb.div_ceil(4)`, which each of its
/// launchers passes.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub unsafe fn q8_1_quant_block(
    x: &[f32],
    x0: usize,
    col: usize,
    b: usize,
    n_sb: usize,
    half_it: u32,
    quad_it: u32,
    lane: usize,
    q3: &mut DisjointSlice<u64>,
    q4: &mut DisjointSlice<u32>,
    q6: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
    fault: FaultSink,
    site: FaultSite,
) {
    // Lane covers the four consecutive values 4*lane .. 4*lane+3 of the
    // block; the warp max over the four per-lane maxima is the block amax
    // (no cross-lane byte packing needed, unlike the 32-value geometry where
    // one value per lane forced two shuffle_downs).
    let base = x0 + col * 256 * n_sb + 128 * b + 4 * lane;
    // SAFETY: base + 3 < x0 + (col+1)*256*n_sb <= x.len() by this fn's
    // `# Safety`.
    let v = unsafe {
        [
            *x.get_unchecked(base),
            *x.get_unchecked(base + 1),
            *x.get_unchecked(base + 2),
            *x.get_unchecked(base + 3),
        ]
    };
    // SAFETY: this fn's `# Safety` is [`q8_1_quant_vals`]'s but for the
    // clause on `x`, and `v` holds exactly values `128*b + 4*lane .. +3` of
    // column `col` — the rest of its contract.
    let refused =
        unsafe { q8_1_quant_vals(v, col, b, n_sb, half_it, quad_it, lane, q3, q4, q6, s8, d8) };
    if refused && lane == 0 {
        fault.raise(site);
    }
}

/// [`q8_1_quant_block`] with the squared ReLU applied to each value as it is
/// read — the pass's up rows quantized without the f32 round trip through
/// the activation buffer. The transform is `elem`'s `relu_sqr` rule, value
/// for value: a non-finite input passes through as it is (so the block is
/// refused below exactly as it was over the buffer the elem kernel wrote),
/// a finite one `max(v, 0)²`.
///
/// # Safety
///
/// [`q8_1_quant_block`]'s contract unchanged: its clause on `x` bounds the
/// lane's four loaded values (the transform is applied after that load), and
/// every other clause carries over word for word.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub unsafe fn q8_1_quant_block_relu_sqr(
    x: &[f32],
    x0: usize,
    col: usize,
    b: usize,
    n_sb: usize,
    half_it: u32,
    quad_it: u32,
    lane: usize,
    q3: &mut DisjointSlice<u64>,
    q4: &mut DisjointSlice<u32>,
    q6: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
    fault: FaultSink,
    site: FaultSite,
) {
    let base = x0 + col * 256 * n_sb + 128 * b + 4 * lane;
    // SAFETY: base + 3 < x0 + (col+1)*256*n_sb <= x.len() by this fn's
    // `# Safety`.
    let v = unsafe {
        [
            *x.get_unchecked(base),
            *x.get_unchecked(base + 1),
            *x.get_unchecked(base + 2),
            *x.get_unchecked(base + 3),
        ]
    };
    let relu_sqr = <crate::q5::ReluSqr as crate::q5::Load>::value;
    let v = [
        relu_sqr(v[0]),
        relu_sqr(v[1]),
        relu_sqr(v[2]),
        relu_sqr(v[3]),
    ];
    // SAFETY: [`q8_1_quant_block`]'s clause on `q8_1_quant_vals` — `v` holds
    // the transformed values `128*b + 4*lane .. +3` of column `col`.
    let refused =
        unsafe { q8_1_quant_vals(v, col, b, n_sb, half_it, quad_it, lane, q3, q4, q6, s8, d8) };
    if refused && lane == 0 {
        fault.raise(site);
    }
}

/// The same 128-value q8_1 quantization from the four values already in a
/// lane's registers, for a producer that holds them. The partition is the
/// caller's to keep: the warp entering this must be the same 32 lanes
/// holding the same block's 128 values in the same order, because the amax
/// below is a warp collective and a scale computed over a different set of
/// values changes every byte quantized with it.
///
/// The one owner of the q8_1 refusal. A block holding a non-finite value
/// has no q8_1 form (a NaN lane would round to code 0 and the scale come
/// from the finite lanes, a plausible block), and `f32::max` drops a NaN, so
/// the amax cannot tell: each lane tests its four values and one ballot
/// refuses the block. A refused block is stored with a NaN scale and zero
/// codes and code sums, so every dot over it is NaN. The return says
/// whether this block was refused — the same on every lane — for the caller
/// to raise its own fault site; a caller that ignores it still stores no
/// plausible block. A finite block is stored as it always was.
///
/// # Safety
///
/// [`q8_1_quant_block`]'s, less its clause on `x`, and `v` must be values
/// `128 * b + 4 * lane .. +3` of column `col`.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q8_1_quant_vals(
    v: [f32; 4],
    col: usize,
    b: usize,
    n_sb: usize,
    half_it: u32,
    quad_it: u32,
    lane: usize,
    q3: &mut DisjointSlice<u64>,
    q4: &mut DisjointSlice<u32>,
    q6: &mut DisjointSlice<u32>,
    s8: &mut DisjointSlice<i32>,
    d8: &mut DisjointSlice<f32>,
) -> bool {
    use crate::cores::{q3_slot, q4_slot, q6_slot, q8_quad};

    let (v0, v1, v2, v3) = (v[0], v[1], v[2], v[3]);
    let refused = warp::ballot(!crate::fault::quad_finite(v)) != 0;
    let amax = warp::reduce_max_f32(v0.abs().max(v1.abs()).max(v2.abs()).max(v3.abs()));
    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
    let (word, quad) = q8_quad([v0, v1, v2, v3], d);
    let (word, quad, d) = if refused {
        (0, 0, f32::NAN)
    } else {
        (word, quad, d)
    };

    // v4 = this word's index in value order within the column: the word
    // covers values 128b + 4*lane .. +3, so v4 = 32b + lane (32 words per
    // 128-value block, 2*n_sb blocks per column). Each q*_slot maps it to
    // the load slot of the named gemv geometry — permutations per
    // 2-super-block (q3/q6) or 4-super-block (q4) group, host-verified
    // including this value-span tie (an earlier draft said 16b + lane, which
    // the load-site check alone could not catch because both sides then
    // agree on a wrong bijection over half the column).
    let v4 = (32 * b + lane) as u32;
    // Q3_K u64 pairing: the two fields of a gemv load PAIR (j, j^1) are
    // always held by quantize lanes lane and lane^8 of one block (v4 differs
    // only in bit 3), so q3_slot(v4) is a bijection onto the column's
    // 64*half_it u64 slots with v4's bit 3 selecting the half. All lanes run
    // the collective shuffle; the bit3-clear half stores.
    let g3 = q3_slot(v4);
    let partner = warp::shuffle_xor(word, 8);
    let cb = col * 64 * half_it as usize;
    let p4 = q4_slot(v4);
    let p6 = q6_slot(v4);
    let cu4 = col * 256 * quad_it as usize;
    let cu6 = col * 128 * half_it as usize;
    // SAFETY: q3_slot < 64*half_it, q4_slot < 256*quad_it and q6_slot <
    // 128*half_it per column (permutations of the column's value words onto
    // its group slots, host-verified bijections incl. the q3 pair check);
    // the three stores hit three distinct buffers, bit3-clear lanes of a
    // block write disjoint u64 positions, every lane its own u32 position.
    unsafe {
        if lane & 8 == 0 {
            *q3.get_unchecked_mut(cb + g3 as usize) = (word as u64) | ((partner as u64) << 32);
        }
        *q4.get_unchecked_mut(cu4 + p4 as usize) = word;
        *q6.get_unchecked_mut(cu6 + p6 as usize) = word;
    }

    // 32-value-group signed sums: butterfly over the lane-local quad sums
    // (masks 1, 2, 4); afterwards every lane holds its octet's total and
    // lanes 8k write group 4b + k of the column.
    let mut g = quad;
    g += warp::shuffle_xor(g as u32, 1) as i32;
    g += warp::shuffle_xor(g as u32, 2) as i32;
    g += warp::shuffle_xor(g as u32, 4) as i32;
    if lane & 7 == 0 {
        // SAFETY: group index 4b + lane/8 < 8*n_sb per column; s8 holds
        // m_cols*8*n_sb words and one lane writes each group.
        unsafe {
            *s8.get_unchecked_mut(col * 8 * n_sb + 4 * b + (lane >> 3)) = g;
        }
    }
    if lane == 0 {
        // SAFETY: lane 0 of each warp writes its own d8 slot.
        unsafe {
            *d8.get_unchecked_mut(col * 2 * n_sb + b) = d;
        }
    }
    refused
}

/// The Q6_K per-row gemv walk, one warp a row: the lane geometry, windows and
/// accumulator chains `q6k_gemv` runs. Lives outside the `#[cuda_module]` for
/// the reason `cores` does: a device-callable body.
///
/// The walk of `kernels::q6k_gemv`, of `kernels::q6k_gemv_prefetch` when
/// `PREFETCH`, and of the qwen3moe fused q·k·v entry's Q6_K rows
/// (`arch::qwen3moe::proj::qwen3moe_qkv_q4k_q6k`).
///
/// # Safety
///
/// The arguments meet `q6k_gemv`'s launch contract, `row` is the calling
/// warp's row as the entry computes it from the thread index, and every
/// thread of the launch calls it.
#[allow(
    clippy::too_many_arguments,
    reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
)]
#[inline(always)]
pub(crate) unsafe fn q6k_gemv_walk<const PREFETCH: bool>(
    row: usize,
    w: &[u32],
    q: &[u32],
    d8: &[f32],
    n_rows: u32,
    m_cols: u32,
    n_sb: u32,
    iters: u32,
    mut y: DisjointSlice<f32>,
) {
    use crate::cores::{funnel16, half_to_f32, l2_prefetch, q6k_chain, q6k_dequant, q6k_sub_scale};
    if row >= n_rows as usize {
        return;
    }
    let lane = warp::lane_id() as usize;
    let m = m_cols as usize;
    let n_sb = n_sb as usize;
    let row_bytes = 210 * n_sb;
    if PREFETCH {
        l2_prefetch(w, row * row_bytes, row_bytes, lane);
    }
    let q_col = 128 * iters as usize; // q8 words per column
    let d8_col = 2 * n_sb; // 128-value blocks per column

    let w16 = lane & 15; // sub-block within the super-block
    let half = lane >> 4; // 0: even super-block, 1: odd

    // Per-lane constants (see `q6k_gemv`'s packing comment).
    let qlok = 16 * (w16 & 3); // ql word base, +16 per word, inside ql
    let qhok = 16 * (w16 & 1); // qh byte base, +16 per word, inside qh
    let nib_sh = ((w16 >> 2) & 1) as u32 * 4; // low nibble vs high
    let hib_sh = 2 * ((w16 >> 1) as u32 & 3); // per-half bit pair

    let mut f0 = 0.0f32;
    let mut f1 = 0.0f32;
    let mut f2 = 0.0f32;
    let mut f3 = 0.0f32;
    let mut f4 = 0.0f32;
    let mut f5 = 0.0f32;
    let mut f6 = 0.0f32;
    let mut f7 = 0.0f32;

    let mut it: u32 = 0;
    while it < iters {
        let sbp = ((it << 1) | half as u32) as usize;
        // The sbp guard makes a partial final iteration safe; always
        // true when n_sb is even.
        if sbp < n_sb {
            let base = row * row_bytes + sbp * 210; // byte offset
            // A super-block sits 0 or 2 mod 4 depending on the row's own
            // offset too (odd n_sb shifts every other row), so the
            // funnel select comes from the byte window, not from sbp.
            let par = (base >> 1) & 1;

            // ql window: 4 words at super-block byte 64*(w16>>3) + qlok.
            let lk = (base + 64 * (w16 >> 3) + qlok) >> 2;
            // SAFETY: the last window of the last row ends at byte
            // <= row*row_bytes + row_bytes, and the floored word index
            // stays inside the row's ceil(row_bytes/4) words (see the
            // scales window below for the tight bound).
            let (l0, l1, l2, l3, l4) = unsafe {
                (
                    crate::cores::ldcs(w, lk),
                    crate::cores::ldcs(w, lk + 1),
                    crate::cores::ldcs(w, lk + 2),
                    crate::cores::ldcs(w, lk + 3),
                    crate::cores::ldcs(w, lk + 4),
                )
            };
            let ql0 = if par == 0 { l0 } else { funnel16(l0, l1) };
            let ql1 = if par == 0 { l1 } else { funnel16(l1, l2) };
            let ql2 = if par == 0 { l2 } else { funnel16(l2, l3) };
            let ql3 = if par == 0 { l3 } else { funnel16(l3, l4) };

            // qh window: 4 words at super-block byte 128 + 32*(w16>>3) + qhok.
            let hk = (base + 128 + 32 * (w16 >> 3) + qhok) >> 2;
            // SAFETY: same row bounds as the ql window; the qh section
            // ends at byte 192 of the super-block, before the scales.
            let (h0, h1, h2, h3, h4) = unsafe {
                (
                    crate::cores::ldcs(w, hk),
                    crate::cores::ldcs(w, hk + 1),
                    crate::cores::ldcs(w, hk + 2),
                    crate::cores::ldcs(w, hk + 3),
                    crate::cores::ldcs(w, hk + 4),
                )
            };
            let qh0 = if par == 0 { h0 } else { funnel16(h0, h1) };
            let qh1 = if par == 0 { h1 } else { funnel16(h1, h2) };
            let qh2 = if par == 0 { h2 } else { funnel16(h2, h3) };
            let qh3 = if par == 0 { h3 } else { funnel16(h3, h4) };

            // scales (16 int8 at super-block byte 192) + d (f16 @208):
            // one 5-word window, k..k+4. Even: scales are words k..k+3
            // and d is the low half of word k+4. Odd: the window is
            // funneled and d is the HIGH half of word k+4 (the same
            // load f3 uses).
            let ak = (base + 192) >> 2;
            // SAFETY: ak+4 <= ceil((row+1)*row_bytes/4) - 1: for the
            // last super-block of the last row, ak+4 is at most the
            // buffer's final (possibly zero-padded) word; the launch
            // contract bounds 4*w.len() >= n_rows*210*n_sb.
            let (a0, a1, a2, a3, a4) = unsafe {
                (
                    crate::cores::ldcs(w, ak),
                    crate::cores::ldcs(w, ak + 1),
                    crate::cores::ldcs(w, ak + 2),
                    crate::cores::ldcs(w, ak + 3),
                    crate::cores::ldcs(w, ak + 4),
                )
            };
            let (sw0, sw1, sw2, sw3, d_bits) = if par == 0 {
                (a0, a1, a2, a3, (a4 & 0xffff) as u16)
            } else {
                (
                    funnel16(a0, a1),
                    funnel16(a1, a2),
                    funnel16(a2, a3),
                    funnel16(a3, a4),
                    (a4 >> 16) as u16,
                )
            };
            // Sub-block scale: byte w16 of the scales window, signed.
            let sc = q6k_sub_scale(&[sw0, sw1, sw2, sw3], w16);
            let drow = half_to_f32(d_bits);

            // q6 - 32 per byte: nibble | high-bits<<4, then one SWAR
            // subtract of 32 (borrow-free with the |0x80 bias).
            let vi = [
                q6k_dequant(ql0, qh0, nib_sh, hib_sh),
                q6k_dequant(ql1, qh1, nib_sh, hib_sh),
                q6k_dequant(ql2, qh2, nib_sh, hib_sh),
                q6k_dequant(ql3, qh3, nib_sh, hib_sh),
            ];

            // q8_1 words in the q6 permutation: word i of column c lives
            // at q_col*c + 128it + 32i + lane (host-verified identity
            // with the value-order slot the linear layout used); each
            // load is 32 lane-consecutive words across the warp.
            let qb = 128 * it as usize + lane;
            let d8b = 2 * sbp + (w16 >> 3);

            // Column 0 (always active): one dp4a chain, one FMA.
            {
                // SAFETY: qb + 96 + 3 <= q_col - 1 — this lane's four
                // q8 words are inside the column's q_col words (the
                // permutation's group bound); d8b < d8_col by the sbp
                // guard.
                let (q0, q1, q2, q3, e0) = unsafe {
                    (
                        *q.get_unchecked(qb),
                        *q.get_unchecked(qb + 32),
                        *q.get_unchecked(qb + 64),
                        *q.get_unchecked(qb + 96),
                        *d8.get_unchecked(d8b),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f0 += (a as f32) * (e0 * drow * sc as f32);
            }
            // Columns 1..7, one launch-uniform guard per column so the
            // work scales with m (the amortization curve over m). Column c
            // reads q8 words at q_col*c + qb (+32 per word) and block
            // d8b + d8_col*c.
            // SAFETY: guard m > c means q.len() >= (c+1)*q_col >
            // q_col*c + qb + 99 and d8.len() >= (c+1)*d8_col >
            // d8b + d8_col*c, launch-uniform.
            if m > 1 {
                let cb = q_col + qb;
                let d8c = d8b + d8_col;
                // SAFETY: m > 1, so q.len() >= 2*q_col > cb + 99 and
                // d8.len() >= 2*d8_col > d8c.
                let (q0, q1, q2, q3, e1) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f1 += (a as f32) * (e1 * drow * sc as f32);
            }
            if m > 2 {
                let cb = 2 * q_col + qb;
                let d8c = d8b + 2 * d8_col;
                // SAFETY: m > 2, so q.len() >= 3*q_col > cb + 99 and
                // d8.len() >= 3*d8_col > d8c.
                let (q0, q1, q2, q3, e2) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f2 += (a as f32) * (e2 * drow * sc as f32);
            }
            if m > 3 {
                let cb = 3 * q_col + qb;
                let d8c = d8b + 3 * d8_col;
                // SAFETY: m > 3, so q.len() >= 4*q_col > cb + 99 and
                // d8.len() >= 4*d8_col > d8c.
                let (q0, q1, q2, q3, e3) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f3 += (a as f32) * (e3 * drow * sc as f32);
            }
            if m > 4 {
                let cb = 4 * q_col + qb;
                let d8c = d8b + 4 * d8_col;
                // SAFETY: m > 4, so q.len() >= 5*q_col > cb + 99 and
                // d8.len() >= 5*d8_col > d8c.
                let (q0, q1, q2, q3, e4) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f4 += (a as f32) * (e4 * drow * sc as f32);
            }
            if m > 5 {
                let cb = 5 * q_col + qb;
                let d8c = d8b + 5 * d8_col;
                // SAFETY: m > 5, so q.len() >= 6*q_col > cb + 99 and
                // d8.len() >= 6*d8_col > d8c.
                let (q0, q1, q2, q3, e5) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f5 += (a as f32) * (e5 * drow * sc as f32);
            }
            if m > 6 {
                let cb = 6 * q_col + qb;
                let d8c = d8b + 6 * d8_col;
                // SAFETY: m > 6, so q.len() >= 7*q_col > cb + 99 and
                // d8.len() >= 7*d8_col > d8c.
                let (q0, q1, q2, q3, e6) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f6 += (a as f32) * (e6 * drow * sc as f32);
            }
            if m > 7 {
                let cb = 7 * q_col + qb;
                let d8c = d8b + 7 * d8_col;
                // SAFETY: m > 7, so q.len() >= 8*q_col > cb + 99 and
                // d8.len() >= 8*d8_col > d8c.
                let (q0, q1, q2, q3, e7) = unsafe {
                    (
                        *q.get_unchecked(cb),
                        *q.get_unchecked(cb + 32),
                        *q.get_unchecked(cb + 64),
                        *q.get_unchecked(cb + 96),
                        *d8.get_unchecked(d8c),
                    )
                };
                let a = q6k_chain(&vi, &[q0, q1, q2, q3]);
                f7 += (a as f32) * (e7 * drow * sc as f32);
            }
        }

        it += 1;
    }

    // Warp-uniform reduction (m is a launch-wide constant). Column c's
    // reduction runs only when m > c; every lane takes the same branch,
    // so the shuffles stay warp-collective, and the tail scales with m
    // exactly like the column bodies above.
    let s0 = warp::reduce_sum_f32(f0);
    if m == 1 {
        if lane == 0 {
            // SAFETY: only lane 0 writes; warp `row` owns y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    } else {
        let s1 = warp::reduce_sum_f32(f1);
        let s2 = if m > 2 { warp::reduce_sum_f32(f2) } else { 0.0 };
        let s3 = if m > 3 { warp::reduce_sum_f32(f3) } else { 0.0 };
        let s4 = if m > 4 { warp::reduce_sum_f32(f4) } else { 0.0 };
        let s5 = if m > 5 { warp::reduce_sum_f32(f5) } else { 0.0 };
        let s6 = if m > 6 { warp::reduce_sum_f32(f6) } else { 0.0 };
        let s7 = if m > 7 { warp::reduce_sum_f32(f7) } else { 0.0 };
        if lane == 0 {
            // SAFETY: only lane 0 of each warp writes the disjoint
            // segment y[row*m .. row*m+m]: store c is guarded by m > c,
            // so exactly the first m slots of the row are touched.
            unsafe {
                let b = row * m;
                *y.get_unchecked_mut(b) = s0;
                if m > 1 {
                    *y.get_unchecked_mut(b + 1) = s1;
                }
                if m > 2 {
                    *y.get_unchecked_mut(b + 2) = s2;
                }
                if m > 3 {
                    *y.get_unchecked_mut(b + 3) = s3;
                }
                if m > 4 {
                    *y.get_unchecked_mut(b + 4) = s4;
                }
                if m > 5 {
                    *y.get_unchecked_mut(b + 5) = s5;
                }
                if m > 6 {
                    *y.get_unchecked_mut(b + 6) = s6;
                }
                if m > 7 {
                    *y.get_unchecked_mut(b + 7) = s7;
                }
            }
        }
    }
}
#[cuda_module]
mod kernels {
    use super::*;
    use crate::cores::{
        MMA_TILE_PITCH, MMA_TILE_ROWS, l2_prefetch, q3k_row_dot, q3k_row_dot_1col, q4k_mma_tile,
        q4k_row_dot, q4k_row_dot_1col,
    };
    use cuda_device::SharedArray;

    // Q3_K packing recap (decode verified against ggml's
    // `dequantize_row_q3_K` in the round-1 kernel at 1e-7):
    // super-block = hmask[32] @ +0, qs[64] @ +32, scales[12] @ +96, d @ +108.
    // Weight k within the super-block (k = 128c+32j+16h+8p+o) reads its low
    // 2 bits from qs byte 32c+16h+8p+o, field j, and its high bit from
    // hmask byte (k mod 32), bit 4c+j. Inverting: qs word w (bytes 4w..4w+3),
    // field j, covers the four CONSECUTIVE weights
    // k = 128*(w/8) + 32*j + 4*(w%8) + b — one dp4a per (word, field)
    // against u32 word (k/4) of the q8_1 activation, with the sub-block
    // scale (16 weights = one field-group of the word) applied per dp4a.

    /// Quantize f32 activations to q8_1: per 128-value block, d = amax/127 and
    /// int8 q = round(x/d). The m columns of `k = 256*n_sb` values each are
    /// read from base `x0`, so a caller can quantize a slice of a wider
    /// buffer without copying it. One warp per block; each lane quantizes
    /// its four consecutive values and writes the packed u32 word once per
    /// gemv lane geometry — the same bytes in the permutation that makes its format's
    /// gemv load instruction address 32 lane-consecutive words (one 128B L1
    /// line) instead of four strided clusters (four lines, four wavefronts
    /// per load — the M>1 marginal cost; the index identity
    /// p(old_slot) == new_slot is host-verified for every load site of all
    /// three formats, so the values are bit-identical to the single linear
    /// store). Q3_K goes one step further: its gemv reads the four words of
    /// an iteration as TWO u64 loads (field pairs share a slot; the pairing
    /// partner is always quantize lane lane^8 of the same block, so one
    /// shuffle builds the u64 — the load-issue count was the residual
    /// per-column cost after the permutation), so q3 is a u64 buffer and
    /// only the bit3-clear lanes store. Also emits s8: the signed-byte sum
    /// of each 32-value group, a 1-2-4 xor butterfly over lane-local quad
    /// sums — exactly the integer the q4k B chain's dp4a(0x01010101, qv)
    /// accumulated, so that chain becomes one i32 load. A 128-value block is
    /// one Q3_K half super-block, the exact span a gemv lane's four fields
    /// cover in one step: all four dp4a share this block's scale, so they
    /// chain in int behind ONE f32 FMA instead of one scale load + FMA per
    /// field.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= x0 + m_cols * 256 * n_sb,
            q3.len() >= m_cols * 64 * half_it,
            q4.len() >= m_cols * 256 * quad_it,
            q6.len() >= m_cols * 128 * half_it,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    pub fn q3k_quantize_q8_1(
        x: &[f32],
        x0: u32,
        m_cols: u32,
        n_sb: u32,
        half_it: u32,
        quad_it: u32,
        mut q3: DisjointSlice<u64>,
        mut q4: DisjointSlice<u32>,
        mut q6: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // One warp per 128-value quant block (eight warps per 256-thread CTA):
        // blk is the global warp index (global tid / 32), not the thread id.
        let blk = thread::index_1d().get() / 32;
        let n_sb = n_sb as usize;
        let blocks_per_col = 2 * n_sb; // 128-value blocks per column
        let total = m_cols as usize * blocks_per_col;
        if blk >= total {
            return;
        }
        let col = blk / blocks_per_col;
        let b = blk % blocks_per_col;
        let lane = warp::lane_id() as usize;
        // SAFETY: col < m_cols, b < 2*n_sb (above), so `requires` bounds x and
        // the planes; both launchers pass n_sb.div_ceil(2) and div_ceil(4);
        // one warp per block index, `lane` its lane id.
        unsafe {
            q8_1_quant_block(
                x,
                x0 as usize,
                col,
                b,
                n_sb,
                half_it,
                quad_it,
                lane,
                &mut q3,
                &mut q4,
                &mut q6,
                &mut s8,
                &mut d8,
                fault,
                FaultSite::QuantColumn,
            )
        };
    }

    /// [`q3k_quantize_q8_1`] with the squared ReLU applied to each value as
    /// it is read ([`q8_1_quant_block_relu_sqr`]): the up rows' f32 buffer
    /// quantized for the down GEMM without the elem pass over the activation
    /// buffer — the same bytes, the values transform inside the load.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            x.len() >= x0 + m_cols * 256 * n_sb,
            q3.len() >= m_cols * 64 * half_it,
            q4.len() >= m_cols * 256 * quad_it,
            q6.len() >= m_cols * 128 * half_it,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    pub fn q3k_quantize_q8_1_relu_sqr(
        x: &[f32],
        x0: u32,
        m_cols: u32,
        n_sb: u32,
        half_it: u32,
        quad_it: u32,
        mut q3: DisjointSlice<u64>,
        mut q4: DisjointSlice<u32>,
        mut q6: DisjointSlice<u32>,
        mut s8: DisjointSlice<i32>,
        mut d8: DisjointSlice<f32>,
        fault: FaultSink,
    ) {
        // One warp per 128-value quant block (eight warps per 256-thread CTA):
        // blk is the global warp index (global tid / 32), not the thread id.
        let blk = thread::index_1d().get() / 32;
        let n_sb = n_sb as usize;
        let blocks_per_col = 2 * n_sb; // 128-value blocks per column
        let total = m_cols as usize * blocks_per_col;
        if blk >= total {
            return;
        }
        let col = blk / blocks_per_col;
        let b = blk % blocks_per_col;
        let lane = warp::lane_id() as usize;
        // SAFETY: col < m_cols, b < 2*n_sb (above), so `requires` bounds x
        // and the planes; one warp per block index, `lane` its lane id.
        unsafe {
            q8_1_quant_block_relu_sqr(
                x,
                x0 as usize,
                col,
                b,
                n_sb,
                half_it,
                quad_it,
                lane,
                &mut q3,
                &mut q4,
                &mut q6,
                &mut s8,
                &mut d8,
                fault,
                FaultSite::QuantColumn,
            )
        };
    }

    /// Q4_K packing recap (word arithmetic verified against ggml's
    /// `dequantize_row_q4_K` on a real attention-output row at 3.6e-8 before
    /// this kernel was written): super-block = d f16 @0, dmin f16 @2, scales[12]
    /// @4, qs[128] @16 — 144 bytes, always 4-aligned, no funnel needed.
    /// Sub-block s (32 consecutive weights, values 32s..32s+32) is nibble
    /// s&1 of qs bytes 32*(s>>1) .. +32: one nibble per byte, the sibling
    /// nibble in the same byte belongs to sub-block s^1. Scale s and min s
    /// unpack from the 12 scale bytes with ggml's get_scale_min_k4.
    /// The min offset forces a second dp4a chain: weight = d*sc*nib -
    /// dmin*mi, so the sub-block dot on quantized activations is
    /// d8*(d*sc*A + (8*d*sc - dmin*mi)*B) with A = dp4a(nib-8, q8) and
    /// B = dp4a(1s, q8) = sum q8 (the -8 offset moves 8*B between the
    /// chains). 16 dp4a cover 32 values — twice Q3_K's density, inherent to
    /// the nibble-sibling layout.
    ///
    /// Q4_K (K = 256*n_sb values, n_sb super-blocks per row) times ONE
    /// q8_1 activation column — the decode shape; `q4k_gemv_mcol` takes
    /// 1..=8. One warp per row. The warp covers FOUR super-blocks per
    /// iteration (lane L owns the 32-value sub-block s = L&7 of super-block
    /// 4*it + L>>3), so the row takes iters = ceil(n_sb/4) iterations; when
    /// n_sb is not a multiple of 4 the last iteration's high octets have no
    /// super-block and their lanes contribute nothing (no warp-collective op
    /// lives in the loop). Each lane keeps its whole sub-block local: the
    /// min-offset B chain reduces to one s8 group-sum load (the quantize
    /// kernel precomputed the exact integer the dp4a(0x01010101) chain
    /// accumulated). The per-row body is `cores::q4k_row_dot_1col`.
    ///
    /// The column count is not a parameter: registers are allocated per
    /// entry, and an entry holding both walks is given more than either
    /// needs alone, so the decode shape would run below the occupancy its
    /// own walk allows.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * 36 * n_sb,
            q.len() >= 256 * iters,
            s8.len() >= 8 * n_sb,
            d8.len() >= 2 * n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn q4k_gemv(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        // SAFETY: the arguments meet this entry's launch contract, which is
        // the walk's; `row` is this warp's row; every thread of the launch
        // calls it.
        unsafe { q4k_gemv_walk::<false>(row, w, q, s8, d8, n_rows, n_sb, iters, y) }
    }

    /// `q4k_gemv` with the warp's row asked of L2 first
    /// ([`l2_prefetch`]): the entry an integrated device launches.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * 36 * n_sb,
            q.len() >= 256 * iters,
            s8.len() >= 8 * n_sb,
            d8.len() >= 2 * n_sb,
            y.len() >= n_rows
        )
    )]
    pub fn q4k_gemv_prefetch(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        // SAFETY: the arguments meet this entry's launch contract, which is
        // the walk's; `row` is this warp's row; every thread of the launch
        // calls it.
        unsafe { q4k_gemv_walk::<true>(row, w, q, s8, d8, n_rows, n_sb, iters, y) }
    }

    /// The walk of [`q4k_gemv`], and of [`q4k_gemv_prefetch`] when `PREFETCH`.
    ///
    /// # Safety
    ///
    /// The arguments meet `q4k_gemv`'s launch contract, `row` is the calling
    /// warp's row as the entry computes it from the thread index, and every
    /// thread of the launch calls it.
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    #[inline(always)]
    unsafe fn q4k_gemv_walk<const PREFETCH: bool>(
        row: usize,
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        if PREFETCH {
            l2_prefetch(w, row * 144 * n_sb as usize, 144 * n_sb as usize, lane);
        }
        let f0 = q4k_row_dot_1col(w, q, s8, d8, n_sb as usize, iters, row, 0, lane);
        let s0 = warp::reduce_sum_f32(f0);
        if lane == 0 {
            // SAFETY: only lane 0 writes; warp `row` owns y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }

    /// `y[r] = res[r] + (W · x)[r]` for a one-column Q4_K weight, two warps
    /// per 64-thread block: bit for bit `q4k_gemv` followed by `elem::add`
    /// with 4× grid spread on narrow hidden rows (e.g. 2688).
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(64)]
    #[launch_contract(
        domain = 1,
        block = (64, 1, 1),
        requires = (
            w.len() >= n_rows * 36 * n_sb,
            q.len() >= 256 * iters,
            s8.len() >= 8 * n_sb,
            d8.len() >= 2 * n_sb,
            res.len() >= n_rows,
            y.len() >= n_rows
        )
    )]
    pub fn q4k_gemv_w2_add(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        res: &[f32],
        n_rows: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let row = thread::index_1d().get() / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let f0 = q4k_row_dot_1col(w, q, s8, d8, n_sb as usize, iters, row, 0, lane);
        let s0 = warp::reduce_sum_f32(f0);
        if lane == 0 {
            // SAFETY: row < n_rows <= res.len(), y.len() by the launch contract.
            unsafe {
                *y.get_unchecked_mut(row) = add_rn_f32(*res.get_unchecked(row), s0);
            }
        }
    }

    /// [`q4k_gemv_mcol`] on the tensor cores: 16 rows a block (`cores::q4k_mma_tile`), every value
    /// the m-column entry's bit for bit, at 2 to 8 columns. The weight is read once for every
    /// column in 8-byte pieces a lane, and the columns' words once for the block's 16 rows, where the
    /// m-column entry has each of its eight rows' lanes reload them.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * 36 * n_sb,
            q.len() >= m_cols * 256 * iters,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= n_rows * m_cols,
            4 * iters >= n_sb,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn q4k_gemv_mma(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        static mut PART: SharedArray<f32, { 32 * MMA_TILE_PITCH }> = SharedArray::UNINIT;
        // SAFETY: PART is this block's own shared allocation; the raw form reaches it without a
        // reference to a `static mut`.
        let part = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PART) };
        let row0 = thread::blockIdx_x() as usize * MMA_TILE_ROWS;
        // SAFETY: the launch contract is the tile's; the host checks the weight's and the columns'
        // 16-byte alignment, and every thread of the block passes the block's row0.
        unsafe {
            q4k_mma_tile(
                (w, n_rows as usize, row0),
                (q, s8, d8),
                (m_cols as usize, n_sb as usize, iters as usize),
                part,
                &mut y,
                thread::threadIdx_x() as usize,
            );
        }
    }

    /// `q4k_gemv` over `m_cols` (1..=8) q8_1 activation columns, `y[r·m +
    /// c]`: one warp per row, the qs window decoded once per iteration into
    /// vi[8] for every column, guarded scalar accumulators. The per-row body
    /// is `cores::q4k_row_dot`, whose column c is `q4k_row_dot_1col` on that
    /// column bit for bit — so column c here is the `q4k_gemv` launch of
    /// column c.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            w.len() >= n_rows * 36 * n_sb,
            q.len() >= m_cols * 256 * iters,
            s8.len() >= m_cols * 8 * n_sb,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= n_rows * m_cols,
            m_cols >= 1,
            m_cols <= 8
        )
    )]
    pub fn q4k_gemv_mcol(
        w: &[u32],
        q: &[u32],
        s8: &[i32],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let m = m_cols as usize;
        let f = q4k_row_dot(
            w,
            q,
            s8,
            d8,
            n_sb as usize,
            iters,
            row,
            0,
            m_cols as usize,
            lane,
        );

        // Warp-uniform reduction (m is a launch-wide constant). Column c's
        // reduction runs only when m > c; every lane takes the same branch,
        // so the shuffles stay warp-collective.
        let s0 = warp::reduce_sum_f32(f[0]);
        let s1 = if m > 1 {
            warp::reduce_sum_f32(f[1])
        } else {
            0.0
        };
        let s2 = if m > 2 {
            warp::reduce_sum_f32(f[2])
        } else {
            0.0
        };
        let s3 = if m > 3 {
            warp::reduce_sum_f32(f[3])
        } else {
            0.0
        };
        let s4 = if m > 4 {
            warp::reduce_sum_f32(f[4])
        } else {
            0.0
        };
        let s5 = if m > 5 {
            warp::reduce_sum_f32(f[5])
        } else {
            0.0
        };
        let s6 = if m > 6 {
            warp::reduce_sum_f32(f[6])
        } else {
            0.0
        };
        let s7 = if m > 7 {
            warp::reduce_sum_f32(f[7])
        } else {
            0.0
        };
        if lane == 0 {
            // SAFETY: only lane 0 of each warp writes the disjoint segment
            // y[row*m .. row*m+m]: store c is guarded by m > c, so exactly
            // the first m slots of the row are touched.
            unsafe {
                let b = row * m;
                *y.get_unchecked_mut(b) = s0;
                if m > 1 {
                    *y.get_unchecked_mut(b + 1) = s1;
                }
                if m > 2 {
                    *y.get_unchecked_mut(b + 2) = s2;
                }
                if m > 3 {
                    *y.get_unchecked_mut(b + 3) = s3;
                }
                if m > 4 {
                    *y.get_unchecked_mut(b + 4) = s4;
                }
                if m > 5 {
                    *y.get_unchecked_mut(b + 5) = s5;
                }
                if m > 6 {
                    *y.get_unchecked_mut(b + 6) = s6;
                }
                if m > 7 {
                    *y.get_unchecked_mut(b + 7) = s7;
                }
            }
        }
    }

    /// Q6_K packing recap (word arithmetic verified against ggml's
    /// `dequantize_row_q6_K` on output.weight bytes at 5.2e-8): super-block
    /// = ql[128] @0, qh[64] @128, scales int8[16] @192, d f16 @208 — 210
    /// bytes, so odd super-blocks sit 2 mod 4 and every window takes the
    /// Q3_K 16-bit funnel. Sub-block s (16 consecutive weights, values
    /// 16s..16s+16, scale byte s signed) reads its low nibble from ql byte
    /// 64*(s>>3) + 16*(s&3) + i (nibble s&4 selects high) and its two high
    /// bits from qh byte 128 + 32*(s>>3) + 16*(s&1) + i, bit pair
    /// 2*((s>>1)&3) — the pair index is per HALF (qh's 2-bit fields repeat
    /// every 32 bytes), which is easy to get wrong. q6 - 32 in [-32,31]
    /// fits a signed byte, so one SWAR subtract folds the offset and the
    /// whole sub-block is a single dp4a chain — no B chain, no min term.
    ///
    /// Q6_K (K = 256*n_sb values, n_sb super-blocks per row) times q8_1
    /// activations, M <= 8. Same lane geometry as q3k_gemv: one warp per
    /// row, iteration covers two super-blocks (lanes 0..15 even, 16..31
    /// odd; iters = ceil(n_sb/2), an odd n_sb guards the last iteration's
    /// odd half), lane owns one 16-value sub-block = one scale = four dp4a
    /// per column.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_rows * 210 * n_sb,
            q.len() >= m_cols * 128 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    pub fn q6k_gemv(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        // SAFETY: the arguments meet this entry's launch contract, which is
        // the walk's; `row` is this warp's row; every thread of the launch
        // calls it.
        unsafe { q6k_gemv_walk::<false>(row, w, q, d8, n_rows, m_cols, n_sb, iters, y) }
    }

    /// `q6k_gemv` with the warp's row asked of L2 first
    /// ([`l2_prefetch`]): the entry an integrated device launches.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_rows * 210 * n_sb,
            q.len() >= m_cols * 128 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= n_rows * m_cols
        )
    )]
    pub fn q6k_gemv_prefetch(
        w: &[u32],
        q: &[u32],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        // SAFETY: the arguments meet this entry's launch contract, which is
        // the walk's; `row` is this warp's row; every thread of the launch
        // calls it.
        unsafe { q6k_gemv_walk::<true>(row, w, q, d8, n_rows, m_cols, n_sb, iters, y) }
    }

    /// Q3_K (K = 256*n_sb values, n_sb super-blocks per row) times q8_1
    /// activations, M <= 8. ggml-mmvq-shaped redesign (round 2): the
    /// activation is quantized once to q8_1 by `q3k_quantize_q8_1`, so the
    /// inner product is a hardware `dp4a` over packed 4xint8 words instead
    /// of per-weight f32 FMAs, and x costs 1/4 the bytes. One warp owns one
    /// row; per iteration the warp covers two super-blocks (lanes 0..15 ->
    /// even sb, 16..31 -> odd sb; iters = ceil(n_sb/2), an odd n_sb guards
    /// the last iteration's odd half) so every lane's 16-weight qs word is
    /// one u32 and the warp's weight loads are contiguous runs. Odd
    /// super-blocks sit 2 mod 4, so every word is assembled from two
    /// aligned u32 loads with a 16-bit funnel select. Each (word, field)
    /// quad is dequantized in registers with SWAR byte arithmetic
    /// (vi = vil - 4*(1-hbit) as signed bytes) and dotted with one u32 of
    /// q8_1 x via dp4a. The q8_1 block is the 128-value half super-block,
    /// the exact span of a lane's four fields (round 3): per column the
    /// four dp4a results are multiplied by their 6-bit sub-block scales and
    /// summed in int, then ONE f32 FMA applies the shared q8_1 scale and
    /// the super-block scale (round 2 loaded d8 and multiplied per field:
    /// the structural M=8 cost). Reduced with a warp shuffle sum.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_rows * 110 * n_sb,
            q.len() >= m_cols * 64 * iters,
            d8.len() >= m_cols * 2 * n_sb,
            y.len() >= n_rows * m_cols
        )
    )]
    #[allow(
        clippy::too_many_arguments,
        reason = "device core: it is handed a kernel entry's flat arguments (rust-quality R8)"
    )]
    pub fn q3k_gemv(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        m_cols: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_rows as usize {
            return;
        }
        let lane = warp::lane_id() as usize;
        let m = m_cols as usize;
        // One column takes the single-column body directly — see the same
        // shape in `q4k_gemv`. The entries whose column count is a literal 1
        // (`q3k_gemv_sel`, the fused block and expert kernels) already get
        // this by constant folding; an entry that takes it at launch does not.
        if m == 1 {
            let f0 = q3k_row_dot_1col(w, q, d8, n_sb as usize, iters, row, 0, lane);
            let s0 = warp::reduce_sum_f32(f0);
            if lane == 0 {
                // SAFETY: only lane 0 writes; warp `row` owns y[row].
                unsafe {
                    *y.get_unchecked_mut(row) = s0;
                }
            }
            return;
        }
        // The per-row body (lane constants, the two-super-block iteration
        // with the SWAR weight decode, the guarded column chains) is
        // `cores::q3k_row_dot`, shared with `q3k_gemv_sel` and the fused
        // block kernels.
        let f = q3k_row_dot(
            w,
            q,
            d8,
            n_sb as usize,
            iters,
            row,
            0,
            m_cols as usize,
            lane,
        );

        // Warp-uniform reduction (m is a launch-wide constant, and > 1 here).
        // Column c's reduction runs only when m > c; every lane takes the same
        // branch, so the shuffles stay warp-collective, and the tail scales
        // with m exactly like the column bodies above.
        let s0 = warp::reduce_sum_f32(f[0]);
        {
            let s1 = warp::reduce_sum_f32(f[1]);
            let s2 = if m > 2 {
                warp::reduce_sum_f32(f[2])
            } else {
                0.0
            };
            let s3 = if m > 3 {
                warp::reduce_sum_f32(f[3])
            } else {
                0.0
            };
            let s4 = if m > 4 {
                warp::reduce_sum_f32(f[4])
            } else {
                0.0
            };
            let s5 = if m > 5 {
                warp::reduce_sum_f32(f[5])
            } else {
                0.0
            };
            let s6 = if m > 6 {
                warp::reduce_sum_f32(f[6])
            } else {
                0.0
            };
            let s7 = if m > 7 {
                warp::reduce_sum_f32(f[7])
            } else {
                0.0
            };
            if lane == 0 {
                // SAFETY: only lane 0 of each warp writes the disjoint
                // segment y[row*m .. row*m+m]: store c is guarded by m > c,
                // so exactly the first m slots of the row are touched.
                unsafe {
                    let b = row * m;
                    *y.get_unchecked_mut(b) = s0;
                    if m > 1 {
                        *y.get_unchecked_mut(b + 1) = s1;
                    }
                    if m > 2 {
                        *y.get_unchecked_mut(b + 2) = s2;
                    }
                    if m > 3 {
                        *y.get_unchecked_mut(b + 3) = s3;
                    }
                    if m > 4 {
                        *y.get_unchecked_mut(b + 4) = s4;
                    }
                    if m > 5 {
                        *y.get_unchecked_mut(b + 5) = s5;
                    }
                    if m > 6 {
                        *y.get_unchecked_mut(b + 6) = s6;
                    }
                    if m > 7 {
                        *y.get_unchecked_mut(b + 7) = s7;
                    }
                }
            }
        }
    }

    /// [`q3k_gemv`] over the column groups of a [`ColGroups`] in one grid:
    /// block `b` runs group `b % n_groups` ([`col_group_count`]) on the eight
    /// rows from `8 · (b / n_groups)`, the group's `m` columns from `col0 +
    /// c0` through `cores::q3k_row_dot` — `q3k_gemv`'s core, its one-column
    /// body at m = 1 included, so a group's rows are that launch's bits on
    /// the group's columns alone — and stores them at `y[n_rows·c0 + row·m +
    /// c]`: the groups' own row-major outputs laid end to end. A row
    /// stretch's blocks are consecutive, so its groups run side by side on
    /// the same weight words.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes its arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_rows * 110 * n_sb,
            q.len() >= col0 * 64 * iters + cols * 64 * iters,
            d8.len() >= col0 * 2 * n_sb + cols * 2 * n_sb,
            y.len() >= n_rows * cols,
            lead >= 1,
            lead <= 8,
            lead <= cols
        )
    )]
    pub fn q3k_gemv_groups(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        n_rows: u32,
        col0: u32,
        lead: u32,
        cols: u32,
        n_sb: u32,
        iters: u32,
        mut y: DisjointSlice<f32>,
    ) {
        let (lead, cols) = (lead as usize, cols as usize);
        let n_groups = col_group_count(lead, cols);
        let b = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        let row = (b / n_groups) * 8 + t / 32;
        let (c0, m) = col_group(b % n_groups, lead, cols);
        // Both tests are block-uniform: a block past the rows, or past the
        // last group, stores nothing.
        if row >= n_rows as usize || m == 0 {
            return;
        }
        let lane = warp::lane_id() as usize;
        // q3k_row_dot's contract: the row inside w and columns col0 + c0 ..
        // col0 + c0 + m (c0 + m <= cols) inside q and d8, by the launch
        // contract; every lane of the warp calls it.
        let f = q3k_row_dot(
            w,
            q,
            d8,
            n_sb as usize,
            iters,
            row,
            col0 as usize + c0,
            m,
            lane,
        );
        let s = col_sums(f, m);
        if lane == 0 {
            // SAFETY: slots n_rows·c0 + row·m + c for c < m are the group's
            // block, inside y (n_rows·(c0 + m) <= n_rows·cols <= y.len()),
            // and belong to this row's warp alone.
            unsafe { store_cols(&mut y, n_rows as usize * c0 + row * m, 1, m, s) };
        }
    }

    /// Q3_K gemv over expert slots selected on the device (the MoE decode
    /// shape): one launch computes `n_slots` experts of a resident flat
    /// stack — `n_experts * rows_per_expert` rows of `110 * n_sb` bytes —
    /// against the ONE quantized activation column of `q`/`d8` (m = 1;
    /// gate and up read the same input). The selected ids are read from
    /// `sel`, a device buffer, so the launch is addressable from inside a
    /// captured graph whose replay consumes whatever a router kernel last
    /// wrote there. Thread geometry as `q3k_gemv` (one warp per output
    /// row); thread row `n = slot * rows_per_expert + row_in_expert`
    /// stores `y[n]` and reads weight row `sel[slot] * rows_per_expert +
    /// row_in_expert`. The arithmetic is the m = 1 path of `q3k_gemv`
    /// verbatim (same cores, same accumulation order), so a slot's output
    /// is bit-identical to `q3k_gemv` run on that expert alone.
    ///
    /// An id >= n_experts cannot be rejected by the host contract (it
    /// lives in device memory): the slot's warps return before their first
    /// load — warp-uniform, no divergent branch — leaving that slot of `y`
    /// untouched and every other slot unaffected. [`hybrid::HOST`] is a slot
    /// the host tier serves, skipped by contract; any other id past the stack
    /// raises [`FaultSite::ExpertId`] on `fault` first.
    #[allow(
        clippy::too_many_arguments,
        reason = "kernel entry: the device ABI takes the arguments flat (rust-quality R8)"
    )]
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (
            4 * w.len() >= n_experts * rows_per_expert * 110 * n_sb,
            q.len() >= 64 * iters,
            d8.len() >= 2 * n_sb,
            sel.len() >= n_slots,
            y.len() >= n_slots * rows_per_expert
        )
    )]
    pub fn q3k_gemv_sel(
        w: &[u32],
        q: &[u64],
        d8: &[f32],
        sel: &[u32],
        n_experts: u32,
        rows_per_expert: u32,
        n_slots: u32,
        n_sb: u32,
        iters: u32,
        fault: FaultSink,
        mut y: DisjointSlice<f32>,
    ) {
        let t = thread::index_1d().get() % 256;
        let row = (thread::index_1d().get() / 256) * 8 + t / 32;
        if row >= n_slots as usize * rows_per_expert as usize {
            return;
        }
        let slot = row / rows_per_expert as usize;
        // SAFETY: slot < n_slots <= sel.len() by the launch contract; the
        // load is warp-uniform (all 32 lanes of the warp share `row`, hence
        // `slot`), so the out-of-range return below never diverges a warp.
        let id = unsafe { *sel.get_unchecked(slot) };
        let lane = warp::lane_id() as usize;
        if id >= n_experts {
            if id != hybrid::HOST && lane == 0 {
                fault.raise(FaultSite::ExpertId);
            }
            return;
        }
        let id = id as usize;
        let row_abs = id * rows_per_expert as usize + row % rows_per_expert as usize;
        // The m = 1 per-row body is `cores::q3k_row_dot`, shared with
        // `q3k_gemv` and the fused block kernels.
        let f = q3k_row_dot(w, q, d8, n_sb as usize, iters, row_abs, 0, 1, lane);
        let s0 = warp::reduce_sum_f32(f[0]);
        if lane == 0 {
            // SAFETY: row < n_slots*rows_per_expert <= y.len() by the launch
            // contract; only lane 0 of the warp writes y[row].
            unsafe {
                *y.get_unchecked_mut(row) = s0;
            }
        }
    }
}

/// Device `dev`'s name, asked of the driver without a context.
fn raw_device_name(dev: cuda_core::sys::CUdevice) -> Result<String, GpuError> {
    let mut buf: [std::ffi::c_char; 256] = [0; 256];
    let len = std::ffi::c_int::try_from(buf.len()).expect("256 fits a c_int");
    // SAFETY: `buf` is a live, writable buffer of `len` bytes for the call,
    // and the driver writes at most that many, a NUL included.
    let rc = unsafe { cuda_core::sys::cuDeviceGetName(buf.as_mut_ptr(), len, dev) };
    graph::cu(rc, "cuDeviceGetName")?;
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.to_ne_bytes()[0])
        .collect();
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Device `dev`'s UUID, asked of the driver without a context.
pub(crate) fn raw_device_uuid(dev: cuda_core::sys::CUdevice) -> Result<[u8; 16], GpuError> {
    let mut uuid = cuda_core::sys::CUuuid { bytes: [0; 16] };
    // SAFETY: `uuid` is a live, writable CUuuid for the call.
    let rc = unsafe { cuda_core::sys::cuDeviceGetUuid_v2(&mut uuid, dev) };
    graph::cu(rc, "cuDeviceGetUuid")?;
    Ok(uuid.bytes.map(|c| c.to_ne_bytes()[0]))
}

/// Device `dev`'s integer attribute `attribute`, asked of the driver without
/// a context; `what` names the call in an error.
pub fn raw_device_attribute(
    dev: cuda_core::sys::CUdevice,
    attribute: cuda_core::sys::CUdevice_attribute,
    what: &'static str,
) -> Result<i32, GpuError> {
    let mut value = 0;
    // SAFETY: `value` is a live out-pointer for the call and `dev` a
    // device handle the driver returned.
    let rc = unsafe { cuda_core::sys::cuDeviceGetAttribute(&mut value, attribute, dev) };
    graph::cu(rc, what)?;
    Ok(value)
}

/// Whether device `dev` runs under WDDM: a Windows driver whose card is not
/// in TCC mode (`CU_DEVICE_ATTRIBUTE_TCC_DRIVER` 0), which backs a device
/// allocation past the card's free bytes with shared system memory instead
/// of refusing it. `false` on every other platform, where the driver refuses
/// it and the attribute names no driver model.
pub(crate) fn raw_device_wddm(dev: cuda_core::sys::CUdevice) -> Result<bool, GpuError> {
    if !cfg!(windows) {
        return Ok(false);
    }
    let tcc = raw_device_attribute(
        dev,
        cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_TCC_DRIVER,
        "cuDeviceGetAttribute(TCC_DRIVER)",
    )?;
    Ok(tcc == 0)
}

/// Whether device `dev` allocates from host memory
/// (`CU_DEVICE_ATTRIBUTE_INTEGRATED`), asked of the driver without a context.
fn raw_device_integrated(dev: cuda_core::sys::CUdevice) -> Result<bool, GpuError> {
    let integrated = raw_device_attribute(
        dev,
        cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_INTEGRATED,
        "cuDeviceGetAttribute(INTEGRATED)",
    )?;
    Ok(integrated != 0)
}

/// Whether the visible device at `ordinal` is an integrated card ([`raw_device_integrated`]: GB10, Jetson), asked of the
/// driver without a context. Load-time only.
pub fn device_integrated(ordinal: usize) -> Result<bool, GpuError> {
    raw_device_integrated(cuda_core::Device::new(ordinal)?.cu_device())
}

/// Device `dev`'s compute capability, `(major, minor)`, asked of the driver
/// without a context.
fn raw_device_compute_capability(dev: cuda_core::sys::CUdevice) -> Result<(u32, u32), GpuError> {
    let major = raw_device_attribute(
        dev,
        cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MAJOR)",
    )?;
    let minor = raw_device_attribute(
        dev,
        cuda_core::sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        "cuDeviceGetAttribute(COMPUTE_CAPABILITY_MINOR)",
    )?;
    compute_capability_of(major, minor)
}

/// A compute capability from the driver's two attributes; a negative one is
/// a named error, not a clamped figure.
fn compute_capability_of(major: i32, minor: i32) -> Result<(u32, u32), GpuError> {
    match (u32::try_from(major), u32::try_from(minor)) {
        (Ok(major), Ok(minor)) => Ok((major, minor)),
        _ => Err(GpuError::shape(
            "census",
            format!("a compute capability of {major}.{minor}"),
        )),
    }
}

/// The CUDA target this crate was built for (`CUDA_OXIDE_TARGET`, such as
/// `sm_86`); `None` when the build was given none.
pub const BUILD_TARGET: Option<&str> = option_env!("GPU_BUILD_TARGET");

/// Whether this build carries the native FP4 products, which a build for
/// `sm_120a`, `sm_121a` or their `f` forms alone has (`build.rs`): a card of
/// compute capability 12 on any other build runs them as an Ampere card does.
pub const NATIVE_FP4: bool = cfg!(bloomery_nvfp4_mma);

/// Whether `ctx`'s device launches the decode gemvs' `_prefetch` entries
/// ([`cores::l2_prefetch`] of the row first): true on an integrated device,
/// whose gemvs wait on DRAM latency; false on a card with its own memory,
/// where the prefetch costs more than it hides and the plain entries run.
/// Load-time only.
pub(crate) fn row_prefetch(ctx: &CudaContext) -> Result<bool, GpuError> {
    raw_device_integrated(ctx.cu_device())
}

/// How far past one row the dense launches read their rows side by side on `ctx`'s device
/// ([`cols4`]): at no count on one whose entries ask for each row ahead ([`row_prefetch`]), else to
/// eight rows, or to four or none where `BLOOMERY_COLS8` says so. Load-time only.
pub(crate) fn beside(ctx: &CudaContext) -> Result<Beside, GpuError> {
    let cols8 = bloomery_levers::cols8().map_err(|e| GpuError::plan("Gpu::beside", e))?;
    Ok(match (row_prefetch(ctx)?, cols8) {
        (true, _) | (_, bloomery_levers::Cols8::Never) => Beside::Never,
        (false, bloomery_levers::Cols8::Off) => Beside::OneBank,
        (false, _) => Beside::TwoBanks,
    })
}

/// Whether the launches whose form is a device's choice run, on `ctx`'s device,
/// the entries that read each weight once: a run of experts whose slots repeat
/// one (else a read a slot), and a dense Q5_K matrix at one column, for the
/// entry's prefetch (at more columns every device reads it once). True on an
/// integrated device, where a repeated read is DRAM time (timed on GB10); false
/// on a card with its own memory, whose larger L2 can serve an expert's repeat
/// and on which the two are not timed against each other. Load-time only.
pub(crate) fn reads_once(ctx: &CudaContext) -> Result<bool, GpuError> {
    raw_device_integrated(ctx.cu_device())
}

/// Whether `ctx`'s device runs the dense prompt sites and the wide BF16
/// router on the BF16 tensor-core tile (`gemm::bf16_mma_body`): the Blackwell
/// consumer parts, compute capability 12 (the RTX 50 series, GB10), whose
/// tensor cores take the tile at a higher rate than the F32 SIMT tile. The
/// tile rounds activations to BF16, so an Ampere card (compute capability
/// 8.6) keeps the exact F32 products. Load-time only.
pub fn dense_mma(ctx: &CudaContext) -> Result<bool, GpuError> {
    Ok(dense_mma_on(ctx.compute_capability()?))
}

/// [`dense_mma`]'s rule on a device's `(major, minor)` compute capability.
const fn dense_mma_on((major, _): (i32, i32)) -> bool {
    major == 12
}

/// The architecture whose build holds the native FP4 and FP8 products a card of compute capability `(major, minor)`
/// runs and this build does not (`native` false, [`NATIVE_FP4`]); `None` where this build is the card's best.
const fn faster_arch((major, minor): (i32, i32), native: bool) -> Option<&'static str> {
    match (major, minor, native) {
        (12, 0, false) => Some("sm_120a"),
        (12, 1, false) => Some("sm_121a"),
        _ => None,
    }
}

/// Say, once a process, that the card `ctx` opened can run more than this build holds ([`faster_arch`]). A machine
/// whose cards differ builds `sm_86` for all of them (`tools/arch.sh`), so it says so at the card that could run more.
fn say_faster_build(ctx: &CudaContext) -> Result<(), GpuError> {
    static SAID: std::sync::Once = std::sync::Once::new();
    let cc = ctx.compute_capability()?;
    if let Some(arch) = faster_arch(cc, NATIVE_FP4) {
        let name = ctx.device_name()?;
        SAID.call_once(|| {
            eprintln!(
                "{name}: compute capability {}.{}, and this build ({}) has no native FP4 or FP8 products: a {arch} build \
                 (the {} release archive) is faster on this card",
                cc.0,
                cc.1,
                BUILD_TARGET.unwrap_or("no target"),
                arch.replace('_', ""),
            );
        });
    }
    Ok(())
}

#[cfg(test)]
mod census_tests {
    use super::{
        BUILD_TARGET, Gpu, NATIVE_FP4, census, compute_capability_of, faster_arch, jit_defect_of,
    };
    use ::model::placement::devices::spec_of_device;
    use ::model::placement::workstation::{A6000, RTX_3090};

    /// The census reads every visible device's compute capability as a
    /// context on that device does, and this workstation's two Ampere cards
    /// read 8.6.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_the_census_reads_each_devices_compute_capability() {
        let seen = census().expect("the census");
        assert!(!seen.is_empty(), "a visible device");
        for d in &seen {
            let read = d
                .compute_capability
                .unwrap_or_else(|| panic!("{}: the census read no compute capability", d.name));
            let ordinal = usize::try_from(d.ordinal).expect("a u32 ordinal fits usize");
            let gpu = Gpu::with_device(ordinal).expect("a Gpu on the device");
            let (major, minor) = gpu.context().compute_capability().expect("its capability");
            assert_eq!(
                (i64::from(read.0), i64::from(read.1)),
                (i64::from(major), i64::from(minor)),
                "{}: the census and a context on it read different capabilities",
                d.name
            );
            let card = spec_of_device(d).name;
            if card == A6000.name || card == RTX_3090.name {
                assert_eq!(
                    read,
                    (8, 6),
                    "{}: an Ampere card of this workstation",
                    d.name
                );
            }
        }
    }

    /// A negative attribute is refused by name; a driver's figures pass whole.
    #[test]
    fn a_negative_capability_attribute_is_refused() {
        assert_eq!(compute_capability_of(8, 6).expect("8.6"), (8, 6));
        for (major, minor) in [(-1, 0), (8, -1)] {
            let e = compute_capability_of(major, minor).expect_err("a negative attribute");
            assert!(e.to_string().contains("compute capability"), "{e}");
        }
    }

    /// A cc 12.x card under a driver before CUDA 13.1 (the Spark's R580,
    /// 13000) must not get our PTX, and the reason names the remedy; CUDA 13.1
    /// on cc 12.x, and any driver on another capability, may compile it.
    #[test]
    fn a_cc12_card_under_a_driver_before_13_1_refuses_our_ptx() {
        for cc in [(12, 0), (12, 1)] {
            let why = jit_defect_of(cc, 13000).expect("cc 12.x under CUDA 13.0");
            assert!(
                why.contains("CUDA 13.0") && why.contains("tools/oxart-pack.sh"),
                "{why}"
            );
        }
        for (cc, driver) in [
            ((12, 0), 13010),
            ((12, 1), 13020),
            ((8, 6), 13000),
            ((9, 0), 12080),
        ] {
            assert_eq!(jit_defect_of(cc, driver), None, "cc {cc:?} under {driver}");
        }
    }

    /// A build for a native-FP4 target says so: the FP4 products follow a
    /// target of compute capability 12.
    #[test]
    fn a_card_is_named_faster_only_under_a_build_without_its_native_products() {
        assert_eq!(faster_arch((12, 0), false), Some("sm_120a"));
        assert_eq!(faster_arch((12, 1), false), Some("sm_121a"));
        assert_eq!(faster_arch((8, 6), false), None);
        assert_eq!(faster_arch((12, 0), true), None);
        assert_eq!(faster_arch((12, 1), true), None);
        assert_eq!(faster_arch((13, 0), false), None);
    }

    #[test]
    fn native_fp4_follows_a_capability_12_target() {
        assert!(
            !NATIVE_FP4 || BUILD_TARGET.is_some_and(|t| t.starts_with("sm_12")),
            "native FP4 on a build for {BUILD_TARGET:?}"
        );
    }
}

#[cfg(test)]
mod dense_mma_tests {
    use super::dense_mma_on;

    /// The BF16 tile follows the capability's major version: the RTX 5090's
    /// 12.0 and GB10's 12.1 take it, an Ampere card's 8.6 keeps the exact F32
    /// products.
    #[test]
    fn the_dense_tile_runs_on_capability_12_and_not_on_ampere() {
        for (cc, want) in [((8, 6), false), ((12, 0), true), ((12, 1), true)] {
            assert_eq!(dense_mma_on(cc), want, "compute capability {cc:?}");
        }
    }
}

/// The room a device allocation can take on an integrated device: the
/// host's ([`::model::placement::workstation::host_available`]), since
/// `cuMemGetInfo` there leaves out the page cache the kernel gives back to a
/// device allocation. A failed host read is `what`'s error.
fn integrated_room(what: &'static str) -> Result<u64, GpuError> {
    ::model::placement::workstation::host_available()
        .map_err(|e| GpuError::plan(what, format!("an integrated device's room: {e}")))
}

/// The visible devices as this process's driver enumerates them, each read
/// without a context but its free bytes, which the primary context answers:
/// ordinal, name, `cuDeviceTotalMem`, free bytes (on a device that allocates
/// from host memory, the host's room: [`raw_device_free_bytes`]), whether it
/// does, compute capability, allocation granule ([`allocation_granularity`]),
/// UUID and PCI bus id — the census a plan resolves
/// its cards against
/// ([`::model::placement::workstation::resolve`]) and an open checks them
/// against ([`Gpu::open_card`]). No device is an empty census, not an error.
/// The holder list (`DeviceInfo::held_by`) stays empty here; the gates'
/// census ([`bloomery_gpu_gates::census`]) fills what nvidia-smi names.
pub fn census() -> Result<Vec<::model::placement::workstation::DeviceInfo>, GpuError> {
    let n = usize::try_from(cuda_core::Device::device_count()?)
        .map_err(|_| GpuError::shape("census", "negative device count"))?;
    (0..n).map(device_info).collect()
}

/// The driver's minimum VMM allocation granularity on visible device
/// `device`, read once per device without retaining a context or loading a
/// kernel bundle. Both room buffers and their admission plans use it.
pub fn allocation_granularity(device: usize) -> Result<usize, GpuError> {
    static PAGES: Mutex<Vec<Option<usize>>> = Mutex::new(Vec::new());
    let mut pages = PAGES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(Some(page)) = pages.get(device) {
        return Ok(*page);
    }
    let raw = cuda_core::Device::new(device)?.cu_device();
    let page = cuda_core::vmm::allocation_granularity(raw)?;
    if pages.len() <= device {
        pages.resize(device + 1, None);
    }
    pages[device] = Some(page);
    Ok(page)
}

/// The page a room that can back its pages on the host takes on visible
/// device `device` ([`room::host::page_for`]): the least common multiple of
/// the card's and the host's VMM granularities, a size `cuMemCreate` accepts
/// at either location. A plan under `BLOOMERY_KV_HOST` reads it once for its
/// page rounding of the planes; a card-only room keeps the card's own
/// granularity ([`allocation_granularity`]).
pub fn host_page(device: usize) -> Result<usize, GpuError> {
    room::host::page_for(device)
}

/// The census row of the visible device at `ordinal` ([`census`]).
pub(crate) fn device_info(
    ordinal: usize,
) -> Result<::model::placement::workstation::DeviceInfo, GpuError> {
    let dev = cuda_core::Device::new(ordinal)?.cu_device();
    let mut total = 0usize;
    // SAFETY: `total` is a live out-pointer for the call and `dev` a
    // device handle the driver just returned.
    let rc = unsafe { cuda_core::sys::cuDeviceTotalMem_v2(&mut total, dev) };
    graph::cu(rc, "cuDeviceTotalMem")?;
    let mut bus: [std::ffi::c_char; 32] = [0; 32];
    let len = std::ffi::c_int::try_from(bus.len()).expect("32 fits a c_int");
    // SAFETY: `bus` is a live, writable buffer of `len` bytes for the
    // call, and the driver writes at most that many, a NUL included.
    let rc = unsafe { cuda_core::sys::cuDeviceGetPCIBusId(bus.as_mut_ptr(), len, dev) };
    graph::cu(rc, "cuDeviceGetPCIBusId")?;
    let bus: Vec<u8> = bus
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c.to_ne_bytes()[0])
        .collect();
    let integrated = raw_device_integrated(dev)?;
    Ok(::model::placement::workstation::DeviceInfo {
        ordinal: u32::try_from(ordinal)
            .map_err(|_| GpuError::shape("census", "an ordinal past u32"))?,
        name: raw_device_name(dev)?,
        total_bytes: total as u64,
        free_bytes: raw_device_free_bytes(dev, integrated)?,
        integrated,
        compute_capability: Some(raw_device_compute_capability(dev)?),
        granule_bytes: Some(
            u64::try_from(allocation_granularity(ordinal)?)
                .ok()
                .and_then(std::num::NonZeroU64::new)
                .ok_or_else(|| GpuError::shape("census", "an allocation granule of no byte"))?,
        ),
        uuid: raw_device_uuid(dev)?,
        pci_bus: String::from_utf8_lossy(&bus).into_owned(),
        held_by: None,
    })
}

/// A CUDA context on one device ([`Gpu::new`]: device 0; [`Gpu::open_card`]:
/// the device a plan's card is) with this crate's device module loaded and one
/// non-blocking stream that every launch and copy of this engine goes on.
///
/// The stream is a real `cuStreamCreate` stream, not the legacy default: the
/// driver refuses graph capture on the null stream, and `Graph::capture`
/// records whatever is enqueued on `self.stream()` between begin and end.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// A stream no work is ever enqueued on: the frees hold records its
    /// gate's event here ([`Gpu::hold_frees_for_call`]), so the hold waits
    /// on no stream of the engine's.
    quiet: Arc<CudaStream>,
    module: kernels::LoadedModule,
    q4k_sel: q4k_sel::Q4kSelKernels,
    q5: q5::Q5Kernels,
    q8f32: q8f32::Q8F32Kernels,
    elem: elem::ElemKernels,
    flash: flash::FlashKernels,
    router: router::RouterKernels,
    fused: fused::FusedKernels,
    moe_fused: moe_fused::MoeFusedKernels,
    /// The fault word (crate::fault): the allocation's first u32,
    /// [`FAULT_NONE`] while clean. Every launch on this context's stream that
    /// can refuse its input carries a [`FaultSink`] over it. Shared with the
    /// modules given it at load ([`Gpu::fault_word`]), which keep it alive
    /// while they can launch.
    fault: Arc<DeviceBuffer<u32>>,
    /// [`row_prefetch`] of this context's device, for the decode gemvs.
    row_prefetch: bool,
    /// [`beside`] of this context's device, for the dense sites' gemvs.
    beside: Beside,
    /// The device's free bytes read on this context once it opened, before
    /// its first allocation (the fault word): what the card-byte invariant
    /// takes the bytes a run made from ([`card_bytes`]). `None` on an
    /// integrated device, whose reading is the host's room.
    opened_free: Option<u64>,
    /// Whether the placed load that opened this `Gpu` keeps its card segments' file pages
    /// ([`Gpu::drops_card_pages`]); `None` where no placed load opened it.
    card_pages_kept: Option<bool>,
    /// The clock of drafted rounds; empty until [`Gpu::clock_rounds`] starts it.
    rounds: OnceLock<Mutex<round_clock::Clock>>,
    /// The thread that launches the replays a host serves ([`Gpu::start_launcher`]), and how each was launched.
    launches: model::launcher::Launches,
}

/// The sink over a `Gpu`'s fault allocation ([`Gpu::fault_word`]), for
/// launches of `layer`. A layer past [`LAYER_NONE`] has no site mask and is
/// refused by panic: every caller passes a constant or a
/// [`Gpu::layer_sink`]-checked layer.
#[must_use]
pub(crate) fn sink_over(word: &Arc<DeviceBuffer<u32>>, layer: u32) -> FaultSink {
    assert!(
        layer <= LAYER_NONE && word.len() >= FAULT_WORDS,
        "sink_over: layer {layer} over a fault allocation of {} words (want layer <= {LAYER_NONE}, \
         {FAULT_WORDS} words)",
        word.len()
    );
    // SAFETY: `word` holds FAULT_WORDS device u32s of the context the
    // holder's launches run in ([`module_fault_word`] checks both at load,
    // the assert above the length again) and `layer <= LAYER_NONE`; the
    // holder keeps the Arc, so the allocation stays alive while any of its
    // launches can run (its drop synchronizes the context first), and a
    // graph drops before the buffers it addresses.
    unsafe { FaultSink::new(word.cu_deviceptr() as *mut u32, layer) }
}

/// A kernel module's handle on the fault allocation it is loaded with:
/// `word` shared, after checking that it is a buffer of `ctx` (the context
/// the module's launches run in) holding the first-layer word and every site
/// mask ([`FAULT_WORDS`]). Anything else is refused by `what`'s name.
pub(crate) fn module_fault_word(
    ctx: &Arc<CudaContext>,
    word: &Arc<DeviceBuffer<u32>>,
    what: &'static str,
) -> Result<Arc<DeviceBuffer<u32>>, GpuError> {
    if word.len() < FAULT_WORDS || !Arc::ptr_eq(word.context(), ctx) {
        return Err(GpuError::state(
            what,
            "the fault word of the Gpu that owns this context (Gpu::fault_word)",
        ));
    }
    Ok(Arc::clone(word))
}

/// The fault word's allocation, in u32s: one whole 2 MiB allocation granule.
/// A smaller allocation would open, before any model loads, the shared
/// granule a load's small buffers are planned into (`model::placement`'s
/// heap), and every card's planned rounding would be one granule off what the
/// load then takes.
const FAULT_ALLOC_WORDS: usize = (2 << 20) / 4;

// The first-layer word and every layer's site mask fit the granule.
const _: () = assert!(fault::FAULT_WORDS <= FAULT_ALLOC_WORDS);

/// The fault allocation's clean contents: the first-layer word at
/// [`FAULT_NONE`], every site mask (and the unused tail) at 0.
fn clean_fault_words() -> Vec<u32> {
    let mut v = vec![0u32; FAULT_ALLOC_WORDS];
    v[0] = FAULT_NONE;
    v
}

/// Which work a stream carries, and so the priority it is created at.
///
/// On one card the block scheduler places a pending block of a higher
/// priority stream first; between streams of one priority it drains a
/// launched grid's pending blocks in launch order, so a background grid of
/// thousands of blocks holds the engine's next launch until its last block is
/// placed. Every stream the engine's chain runs on is [`StreamRole::Engine`]
/// (one priority, so their relative order is launch order); a stream whose
/// work only has to finish before a later event wait is
/// [`StreamRole::Background`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamRole {
    /// The context's greatest priority.
    Engine,
    /// The context's least priority; refused on a device whose range has one
    /// value, where it could not stay behind the engine.
    Background,
}

/// A stream of `ctx` at `role`'s priority. Load-time only.
pub fn role_stream(ctx: &Arc<CudaContext>, role: StreamRole) -> Result<Arc<CudaStream>, GpuError> {
    let range = ctx.stream_priority_range()?;
    let priority = match role {
        StreamRole::Engine => range.greatest(),
        StreamRole::Background if range.is_supported() => range.least(),
        StreamRole::Background => {
            return Err(GpuError::state(
                "role_stream (Background)",
                "a device with stream priorities",
            ));
        }
    };
    Ok(ctx.new_stream_with_priority(priority)?)
}

/// One retained primary context per device, taken on first use and never
/// released: the process's anchor under every `Gpu`'s own handle.
static ANCHORS: Mutex<Vec<Option<Arc<CudaContext>>>> = Mutex::new(Vec::new());

/// Device `device`'s anchor ([`ANCHORS`]), retained here on first use: the
/// process's handle that outlives every `Gpu`, so no `Gpu`'s drop is the
/// primary context's final release — releasing it mid-run is what crashes
/// (the A6000's final release after the 3090's, once an expert tier had
/// run across the two, faults inside `cuDevicePrimaryCtxRelease` with
/// every stream idle and every free bound to its own context). The anchor
/// makes no stream, so it runs no context-wide synchronize; its handle
/// comes from [`capsync::fresh_context`] with every other fresh handle.
fn anchor(device: usize) -> Result<Arc<CudaContext>, GpuError> {
    let mut held = ANCHORS.lock().unwrap_or_else(PoisonError::into_inner);
    if held.len() <= device {
        held.resize(device + 1, None);
    }
    match &held[device] {
        Some(anchor) => Ok(Arc::clone(anchor)),
        None => {
            let anchor = crate::capsync::fresh_context(device)?;
            held[device] = Some(Arc::clone(&anchor));
            Ok(anchor)
        }
    }
}

/// Whether this process holds visible device `device`'s anchor ([`anchor`]): a card opened here,
/// whose primary context and bundle the census then reads as taken.
#[must_use]
pub fn card_held(device: usize) -> bool {
    ANCHORS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(device)
        .is_some_and(Option::is_some)
}

/// Device `dev`'s free bytes, read on its primary context: the context the
/// load itself will run in, so the reading already carries the context's own
/// creation cost (which a plan's cap adds back,
/// `model::placement::workstation::CONTEXT_SELF`) and every other process's
/// allocations. The context is retained for the read and released after,
/// never held: on a device this process holds, the anchor's retain
/// ([`anchor`]) keeps it, so the pair leaves it as it was; on any other, the
/// context made here runs no work, and the process holds no device it does
/// not open. The calling thread's current context is put back. Every step's
/// failure is the call's error: the restore and the release run whatever came
/// before them, one failure is that driver error, and more than one is a
/// census error naming each. On an `integrated` device the reading is the
/// host's room on that context ([`integrated_room`]), which is what a load
/// can take there.
fn raw_device_free_bytes(dev: cuda_core::sys::CUdevice, integrated: bool) -> Result<u64, GpuError> {
    use cuda_core::sys::{
        cuCtxGetCurrent, cuCtxSetCurrent, cuDevicePrimaryCtxRelease_v2, cuDevicePrimaryCtxRetain,
        cuMemGetInfo_v2,
    };
    let mut before = std::ptr::null_mut();
    // SAFETY: `before` is a live out-pointer for the call.
    let rc = unsafe { cuCtxGetCurrent(&mut before) };
    graph::cu(rc, "cuCtxGetCurrent")?;
    let mut primary = std::ptr::null_mut();
    // SAFETY: `primary` is a live out-pointer and `dev` a device handle the
    // driver returned for this ordinal.
    let rc = unsafe { cuDevicePrimaryCtxRetain(&mut primary, dev) };
    graph::cu(rc, "cuDevicePrimaryCtxRetain")?;
    // SAFETY: `primary` is the context just retained on this device, made
    // current on the calling thread by this call.
    let rc = unsafe { cuCtxSetCurrent(primary) };
    let read = graph::cu(rc, "cuCtxSetCurrent").and_then(|()| {
        if integrated {
            return integrated_room("census");
        }
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: both out-pointers are live locals for the call and the
        // retained context is current on this thread.
        let rc = unsafe { cuMemGetInfo_v2(&mut free, &mut total) };
        graph::cu(rc, "cuMemGetInfo")?;
        u64::try_from(free).map_err(|_| GpuError::shape("census", "a free byte count past u64"))
    });
    // SAFETY: `before` is the context handle `cuCtxGetCurrent` gave; putting
    // it back leaves the thread as it was, primary or none.
    let rc = unsafe { cuCtxSetCurrent(before) };
    let restore = graph::cu(rc, "cuCtxSetCurrent (the census's restore)");
    // SAFETY: the release paired with the retain above.
    let rc = unsafe { cuDevicePrimaryCtxRelease_v2(dev) };
    let release = graph::cu(rc, "cuDevicePrimaryCtxRelease");
    match (read, restore, release) {
        (Ok(free), Ok(()), Ok(())) => Ok(free),
        (Err(e), Ok(()), Ok(())) | (Ok(_), Err(e), Ok(())) | (Ok(_), Ok(()), Err(e)) => Err(e),
        (read, restore, release) => Err(GpuError::shape(
            "census",
            [read.err(), restore.err(), release.err()]
                .into_iter()
                .flatten()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; then "),
        )),
    }
}

/// One embedded bundle's slot: a crate's whole device code on one device.
struct Bundle {
    device: usize,
    name: &'static str,
    /// Its lock is held across a load, so two callers never load one bundle
    /// twice.
    state: Arc<Mutex<BundleState>>,
}

#[derive(Default)]
struct BundleState {
    /// `None` until a load succeeds.
    module: Option<Arc<CudaModule>>,
    /// Loads made: 1 once loaded, more only after a load that failed.
    loads: usize,
}

/// Every bundle a family asked for, one slot per (device, crate bundle).
static BUNDLES: Mutex<Vec<Bundle>> = Mutex::new(Vec::new());

/// The module of embedded bundle `name` on `ctx`'s device, loaded once per
/// process and shared by every `#[cuda_module]` family of that bundle and
/// every `Gpu` on the device ([`shared_module!`]). A family's generated
/// `load` reads its crate's whole bundle, so one module carries every
/// family's entries, and loading it per family repeats the same JIT. `load`
/// runs only for the first caller, on the device's anchor ([`anchor`]): the
/// module outlives every `Gpu`, and the driver errors it records land on
/// the anchor, never on a `Gpu`'s own handle. A bundle whose compiled code
/// the driver refuses loads from its PTX instead ([`load_or_ptx`]). A `ctx`
/// that is not its device's primary context is refused by name, and so is a
/// bundle that would reach a driver whose PTX compiler is defective for the
/// card ([`jit_defect`]): one with no cubin, or whose cubin the driver refuses.
pub fn bundle_module(
    ctx: &Arc<CudaContext>,
    name: &'static str,
    load: impl FnOnce(&Arc<CudaContext>) -> Result<Arc<CudaModule>, cuda_host::EmbeddedModuleError>,
) -> Result<Arc<CudaModule>, GpuError> {
    let device = ctx.ordinal();
    let anchor = anchor(device)?;
    if anchor.cu_ctx() != ctx.cu_ctx() {
        return Err(GpuError::state(
            "bundle_module",
            "a context on its device's primary context",
        ));
    }
    let slot = {
        let mut bundles = BUNDLES.lock().unwrap_or_else(PoisonError::into_inner);
        match bundles
            .iter()
            .find(|b| b.device == device && b.name == name)
        {
            Some(b) => Arc::clone(&b.state),
            None => {
                let state = Arc::new(Mutex::new(BundleState::default()));
                bundles.push(Bundle {
                    device,
                    name,
                    state: Arc::clone(&state),
                });
                state
            }
        }
    };
    let mut state = slot.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(module) = &state.module {
        return Ok(Arc::clone(module));
    }
    state.loads += 1;
    let jit = jit_defect(device)?;
    if let Some(why) = &jit {
        needs_cubin(name, why)?;
    }
    let loaded = load_or_ptx(&anchor, name, load, jit.as_deref(), |name| {
        let exe = std::env::current_exe()
            .map_err(|source| cuda_core::EmbeddedModuleError::CurrentExe { source })?;
        file_ptx(&exe, name)
    })?;
    state.module = Some(Arc::clone(&loaded));
    Ok(loaded)
}

/// The section a GB10 release binary keeps its bundles' PTX in once its
/// `.oxart` carries their cubins (`tools/release/build.sh`).
const PTX_SECTION: &str = ".oxart.ptx";

/// What `load` makes of bundle `name` on `anchor`, unless the driver refuses
/// that code as an image it cannot run ([`refuses_image`]) and `ptx` holds
/// the bundle's PTX: then one line on stderr names the refusal and the PTX
/// loads as cuda-core loads a PTX payload, compiled by the driver for the
/// card. Any other failure, and a refusal with no PTX, is `load`'s error. A
/// refusal under `jit` (why the driver must not compile our PTX for this card,
/// [`jit_defect`]) is refused by name and the PTX is never read.
fn load_or_ptx(
    anchor: &Arc<CudaContext>,
    name: &str,
    load: impl FnOnce(&Arc<CudaContext>) -> Result<Arc<CudaModule>, cuda_host::EmbeddedModuleError>,
    jit: Option<&str>,
    ptx: impl FnOnce(&str) -> Result<Option<Vec<u8>>, cuda_core::EmbeddedModuleError>,
) -> Result<Arc<CudaModule>, GpuError> {
    let refused = match load(anchor) {
        Err(cuda_host::EmbeddedModuleError::Driver(e)) if refuses_image(e) => e,
        loaded => return Ok(loaded?),
    };
    if let Some(why) = jit {
        return Err(GpuError::plan(
            "bundle_module",
            format!("{name}: the driver refused its cubin ({refused}), and {why}"),
        ));
    }
    let Some(text) = ptx(name).map_err(cuda_host::EmbeddedModuleError::Core)? else {
        return Err(cuda_host::EmbeddedModuleError::Driver(refused).into());
    };
    eprintln!(
        "{name}: the driver refused the GPU code compiled for the card ({refused}); loading its \
         PTX, which the driver compiles"
    );
    Ok(anchor
        .load_module_from_image(&text)
        .map_err(cuda_host::EmbeddedModuleError::Driver)?)
}

/// The first driver (`cuDriverGetVersion`, CUDA 13.1) whose PTX compiler keeps
/// a pointer's high word on a cc 12.x card. An older one lowers a parameter
/// pointer plus a shifted index into a uniform add with no carry there, so the
/// kernel reads or writes at the address's low 32 bits
/// (`docs/upstream/nvlabs-ledger.md` #55): on that card a module loads from
/// cubins the toolkit's ptxas compiled (`tools/oxart-pack.sh`), never from PTX
/// that driver compiles.
const SM12X_JIT_FIXED: i32 = 13010;

/// Why device `device`'s driver must not compile our PTX, or `None`
/// ([`jit_defect_of`] of its compute capability and the driver's version).
fn jit_defect(device: usize) -> Result<Option<String>, GpuError> {
    let cc = raw_device_compute_capability(cuda_core::Device::new(device)?.cu_device())?;
    let mut driver = 0;
    // SAFETY: `driver` is a live out-pointer for the call.
    let rc = unsafe { cuda_core::sys::cuDriverGetVersion(&mut driver) };
    graph::cu(rc, "cuDriverGetVersion")?;
    Ok(jit_defect_of(cc, driver))
}

/// Why a driver of version `driver` must not compile our PTX for a card of
/// compute capability `cc`: a cc 12.x card under a driver older than
/// `SM12X_JIT_FIXED`. `None` for every other pair. Public for the tools that
/// hand PTX to the driver themselves (`oxart_jit --cubin`).
pub fn jit_defect_of(cc: (u32, u32), driver: i32) -> Option<String> {
    (cc.0 == 12 && driver < SM12X_JIT_FIXED).then(|| {
        format!(
            "this driver's PTX compiler (CUDA {}.{}) truncates some kernels' addresses on a cc \
             {}.{} card (docs/upstream/nvlabs-ledger.md #55): pack the binary's cubins with \
             tools/oxart-pack.sh <binary>, or run a driver of CUDA 13.1 or later",
            driver / 1000,
            driver % 1000 / 10,
            cc.0,
            cc.1
        )
    })
}

/// Bundle `name` of the running executable (the file cuda-core reads the
/// bundles from), refused by name when it carries no cubin: cuda-core would
/// hand its PTX to a driver that must not compile it, for the reason `why`.
fn needs_cubin(name: &str, why: &str) -> Result<(), GpuError> {
    let bundles = cuda_host::embedded::artifact_bundles_from_current_exe()
        .map_err(cuda_host::EmbeddedModuleError::Core)?;
    let cubin = bundles.iter().find(|b| b.name == name).is_some_and(|b| {
        b.payload(cuda_host::embedded::ArtifactPayloadKind::Cubin)
            .is_some()
    });
    if cubin {
        return Ok(());
    }
    Err(GpuError::plan(
        "bundle_module",
        format!("{name}: the binary carries this bundle as PTX alone, and {why}"),
    ))
}

/// A driver's refusal of a module image as code it cannot run: compiled for
/// another card or machine, or by a newer toolchain than the driver knows.
fn refuses_image(e: cuda_core::DriverError) -> bool {
    use cuda_core::sys;
    matches!(
        e.0,
        sys::cudaError_enum_CUDA_ERROR_INVALID_IMAGE
            | sys::cudaError_enum_CUDA_ERROR_NO_BINARY_FOR_GPU
            | sys::cudaError_enum_CUDA_ERROR_UNSUPPORTED_PTX_VERSION
    )
}

/// The PTX of bundle `name` in the [`PTX_SECTION`] of executable `path`
/// (the running one, the file cuda-core reads the bundles from); `None` when
/// the executable has no such section or the section no such bundle.
fn file_ptx(
    path: &std::path::Path,
    name: &str,
) -> Result<Option<Vec<u8>>, cuda_core::EmbeddedModuleError> {
    use cuda_core::EmbeddedModuleError as Read;
    use object::{Object, ObjectSection};
    use oxide_artifacts::{ArtifactError, ArtifactPayloadKind};

    let bytes = std::fs::read(path).map_err(|source| Read::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let unreadable = |e: object::Error| Read::Artifacts(ArtifactError::Object(e.to_string()));
    let file = object::File::parse(&*bytes).map_err(unreadable)?;
    let Some(section) = file.section_by_name(PTX_SECTION) else {
        return Ok(None);
    };
    let bundles = oxide_artifacts::parse_artifact_section(section.data().map_err(unreadable)?)
        .map_err(Read::Artifacts)?;
    Ok(bundles
        .iter()
        .find(|b| b.name == name)
        .and_then(|b| b.payload(ArtifactPayloadKind::Ptx))
        .map(<[u8]>::to_vec))
}

/// The bundle loads this process made for bundle `name` on device `device`
/// ([`bundle_module`]): 1 once any family of it loaded there.
#[must_use]
pub fn bundle_loads(device: usize, name: &str) -> usize {
    let slot = BUNDLES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .find(|b| b.device == device && b.name == name)
        .map(|b| Arc::clone(&b.state));
    slot.map_or(0, |state| {
        state.lock().unwrap_or_else(PoisonError::into_inner).loads
    })
}

/// `#[cuda_module]` `$module`'s launchers over its crate's bundle, loaded
/// once per device ([`bundle_module`]): the first family of the crate to ask
/// on a device loads it through `$module`'s own generated `load`, every other
/// binds to that module. `Result<$module::LoadedModule, GpuError>`. Inside the
/// `unsafe` block that the generated `load` and `from_module` need: the
/// caller's `SAFETY` covers both, as it covered `load`.
#[macro_export]
macro_rules! shared_module {
    ($module:ident, $ctx:expr) => {
        $crate::bundle_module($ctx, env!("CARGO_PKG_NAME"), |anchor| {
            $module::load(anchor).map(|loaded| loaded.as_cuda_module().clone())
        })
        .and_then(|module| $module::from_module(module).map_err($crate::GpuError::from))
    };
}

impl Gpu {
    /// `with_device(0)`: under the box environment device 0 is the dev card.
    pub fn new() -> Result<Gpu, GpuError> {
        Gpu::with_device(0)
    }

    /// Take a handle of `device`'s own on its primary context with the
    /// engine stream as the handle's first stream, both under the device's
    /// capture lock ([`capsync::fresh_handle`]), and bind the K-quant
    /// module here and one family per kernel file to this crate's bundle
    /// module on the device ([`bundle_module`]), loaded by the first `Gpu`
    /// on it. The handle is the `Gpu`'s own because the driver error a drop
    /// records stays on its handle until that handle's next call: a `Gpu`
    /// never surfaces another's (a tier and a draft share the 3090).
    /// Load-time only.
    pub(crate) fn with_device(device: usize) -> Result<Gpu, GpuError> {
        let (ctx, stream) = capsync::fresh_handle(device, StreamRole::Engine)?;
        say_faster_build(&ctx)?;
        // Before the first allocation: the made bytes are counted from here.
        let opened_free = if raw_device_integrated(ctx.cu_device())? {
            None
        } else {
            ctx.bind_to_thread()?;
            let free = current_mem_info()?.0;
            Some(
                u64::try_from(free)
                    .map_err(|_| GpuError::shape("Gpu::with_device", "free bytes past u64"))?,
            )
        };
        // First: the modules below that raise are given it at load.
        let fault = Arc::new(DeviceBuffer::from_host(&stream, &clean_fault_words())?);
        // SAFETY: this package owns the embedded device bundle produced for
        // the kernels module above; every launcher checks its launch
        // contract before launching.
        let module = unsafe { crate::shared_module!(kernels, &ctx)? };
        let quiet = ctx.new_stream()?;
        Ok(Gpu {
            row_prefetch: row_prefetch(&ctx)?,
            beside: beside(&ctx)?,
            q4k_sel: q4k_sel::Q4kSelKernels::load(&ctx, &fault)?,
            q5: q5::Q5Kernels::load(&ctx, &fault)?,
            q8f32: q8f32::Q8F32Kernels::load(&ctx, &fault)?,
            elem: elem::ElemKernels::load(&ctx, &fault)?,
            flash: flash::FlashKernels::load(&ctx)?,
            router: router::RouterKernels::load(&ctx)?,
            fused: fused::FusedKernels::load(&ctx)?,
            moe_fused: moe_fused::MoeFusedKernels::load(&ctx, &fault)?,
            fault,
            ctx,
            stream,
            quiet,
            module,
            opened_free,
            card_pages_kept: None,
            rounds: OnceLock::new(),
            launches: model::launcher::Launches::default(),
        })
    }

    /// Whether a card beside this one drops its segments' file pages once they are uploaded: the
    /// answer the placed load that opened this `Gpu` gave for all its cards, and `asked` for a `Gpu`
    /// no placed load opened.
    pub(crate) fn drops_card_pages(&self, asked: bool) -> bool {
        self.card_pages_kept.map_or(asked, |kept| !kept)
    }

    /// The device's free bytes when this context opened, before its first
    /// allocation; `None` on an integrated device.
    #[must_use]
    pub fn opened_free(&self) -> Option<u64> {
        self.opened_free
    }

    /// The sink a launch of `layer` raises into: this context's fault word.
    /// [`LAYER_HEAD`] for the output head, [`LAYER_NONE`] for a launch no
    /// layer owns; a model layer comes through [`Gpu::layer_sink`], which
    /// checks that the word can carry it.
    #[must_use]
    pub(crate) fn fault_sink(&self, layer: u32) -> FaultSink {
        sink_over(&self.fault, layer)
    }

    /// This `Gpu`'s fault word, for a kernel module loaded outside the `Gpu`
    /// that raises into it: the module keeps the `Arc` while it can launch.
    #[must_use]
    pub fn fault_word(&self) -> &Arc<DeviceBuffer<u32>> {
        &self.fault
    }

    /// The sink of a launch no layer owns — a gate's direct launch: its
    /// fault reads as [`LAYER_NONE`].
    #[must_use]
    pub fn unlabelled_sink(&self) -> FaultSink {
        self.fault_sink(LAYER_NONE)
    }

    /// [`Gpu::fault_sink`] for model layer `layer`: a layer index the word
    /// cannot carry (at or past [`LAYER_HEAD`]) is refused, not wrapped into
    /// another layer's code.
    pub fn layer_sink(&self, layer: usize) -> Result<FaultSink, GpuError> {
        match u32::try_from(layer) {
            Ok(l) if l < LAYER_HEAD => Ok(self.fault_sink(l)),
            _ => Err(GpuError::shape(
                "Gpu::layer_sink",
                format!("layer {layer} does not fit the fault word (layers below {LAYER_HEAD})"),
            )),
        }
    }

    /// The fault the allocation holds, if any — the first-layer word and
    /// that layer's site mask: the engine stream waited for within
    /// [`host::ENGINE_BOUND`] ([`host::await_done`]), so they see every
    /// launch enqueued before them, then read ([`fault::read`]).
    pub fn fault(&self) -> Result<Option<Fault>, GpuError> {
        host::await_done("Gpu::fault", || self.stream.query())?;
        self.fault_settled()
    }

    /// `e`, the error of `what` after launches that may have raised the
    /// fault word, named by the word: the engine stream waited for, then the
    /// word read. A raised word is the error whatever `e` was, with `e`
    /// behind it, so the fault never outlives the call that raised it — the
    /// next call's readback would name it. A clean word leaves `e`. A failed
    /// wait or read names `e` beside its own error. An error that is a fault
    /// already, and one whose stream is stalled or its release unsettled,
    /// stays as it is: the read would wait that stream out again.
    pub fn fault_behind(&self, what: &'static str, e: GpuError) -> GpuError {
        if let GpuError::Fault { .. } | GpuError::Stalled { .. } | GpuError::Unsettled { .. } = &e {
            return e;
        }
        match self.fault() {
            Ok(Some(fault)) => GpuError::Fault {
                what,
                fault,
                behind: Some(Box::new(e)),
            },
            Ok(None) => e,
            Err(s) => GpuError::shape(
                what,
                format!(
                    "the call failed ({e}), and waiting for its launches or reading the fault \
                     word failed too ({s})"
                ),
            ),
        }
    }

    /// Read the fault word directly after the caller has already waited for
    /// the engine stream to settle.
    pub(crate) fn fault_settled(&self) -> Result<Option<Fault>, GpuError> {
        fault::read(&self.fault)
    }

    /// Put the first-layer word back to [`FAULT_NONE`] and every site mask
    /// to 0, in stream order: every launch enqueued before this may still
    /// raise into what it clears, every launch after it starts clean. Never
    /// inside a capture.
    pub fn clear_fault(&self) -> Result<(), GpuError> {
        self.clear_fault_on(&self.stream)
    }

    /// `stream` belongs to this `Gpu`'s context; a stream of another context
    /// is refused by name. The one owner of the rule, for the contract's calls
    /// ([`crate::device`]) and the engine's.
    pub(crate) fn own_stream(&self, stream: &CudaStream) -> Result<(), GpuError> {
        if stream.context().cu_ctx() != self.ctx.cu_ctx() {
            return Err(GpuError::shape("stream", "a stream of another context"));
        }
        Ok(())
    }

    /// [`Gpu::clear_fault`] in `stream`'s order: the launches enqueued on it
    /// before may still raise into what it clears, those after it start
    /// clean. A stream of another context is refused by name.
    pub(crate) fn clear_fault_on(&self, stream: &CudaStream) -> Result<(), GpuError> {
        self.own_stream(stream)?;
        self.ctx.bind_to_thread()?;
        // SAFETY: both ranges lie inside this Gpu's own live allocation of
        // FAULT_ALLOC_WORDS >= FAULT_WORDS u32s, the stream is one of this
        // Gpu's context (checked above), and this context is current on the
        // calling thread (bound above); the memsets are ordered on that
        // stream like every launch on it that touches the allocation.
        let rc = unsafe {
            cuda_core::sys::cuMemsetD32Async(
                self.fault.cu_deviceptr(),
                FAULT_NONE,
                1,
                stream.cu_stream(),
            )
        };
        graph::cu(rc, "cuMemsetD32Async (fault word)")?;
        // SAFETY: as above; the masks are words 1..FAULT_WORDS.
        let rc = unsafe {
            cuda_core::sys::cuMemsetD32Async(
                self.fault.cu_deviceptr() + 4,
                0,
                FAULT_WORDS - 1,
                stream.cu_stream(),
            )
        };
        graph::cu(rc, "cuMemsetD32Async (fault site masks)")?;
        Ok(())
    }

    /// [`Gpu::fault`], then [`Gpu::clear_fault`]: what a gate that planted
    /// a fault reads, leaving the word clean for its next case.
    pub fn take_fault(&self) -> Result<Option<Fault>, GpuError> {
        let f = self.fault()?;
        self.clear_fault()?;
        Ok(f)
    }

    /// `with_device` on the visible device a plan's card is: its `device`
    /// when the plan resolved one — the census device of that UUID, at the
    /// plan's ordinal, checked against this process's census again — else
    /// the one visible device whose name holds `name`
    /// ([`::model::placement::workstation::device_on_host`]). Never an
    /// ordinal from outside the process. A device not in view, or a name
    /// none or several devices carry, is refused by name with the census.
    pub fn open_card(
        name: &str,
        device: Option<::model::placement::workstation::DeviceId>,
    ) -> Result<Gpu, GpuError> {
        Gpu::with_device(Gpu::resolve_card(name, device)?)
    }

    /// `with_device` on visible device `ordinal` (the driver's, under `CUDA_VISIBLE_DEVICES`): a tool that has no
    /// plan opens the card its `--card N` names. An ordinal no visible device has is refused by name with how many
    /// are visible.
    pub fn open_ordinal(ordinal: usize) -> Result<Gpu, GpuError> {
        let visible = census()?.len();
        if ordinal >= visible {
            return Err(GpuError::shape(
                "Gpu::open_ordinal",
                format!("card {ordinal}: {visible} visible device(s)"),
            ));
        }
        Gpu::with_device(ordinal)
    }

    /// The ordinal of the visible device a plan's card is, with every refusal
    /// of [`Gpu::open_card`] that names a card and none of its context or
    /// module load: what a load checks before it starts work beside the open.
    pub fn resolve_card(
        name: &str,
        device: Option<::model::placement::workstation::DeviceId>,
    ) -> Result<usize, GpuError> {
        let seen = census()?;
        let ordinal = ::model::placement::workstation::device_on_host(name, device, &seen)
            .map_err(|e| GpuError::plan("Gpu::open_card", e))?;
        Ok(usize::try_from(ordinal).expect("a u32 ordinal fits usize"))
    }

    /// [`Gpu::open_card`] for a load whose plan printed its `need` record:
    /// the need hook (`BLOOMERY_NEED_HOOK`) answers first, so a load it
    /// refuses opens no card of its own. A load that prints a `need` and opens its card
    /// itself, a whole model on the one card of a placed plan, opens it here;
    /// `GpuModel::load_placed` consults the same hook before its own open and
    /// times that open apart from the hook's wait. A load with no plan states
    /// no need and opens through [`Gpu::open_card`].
    pub fn open_card_after_hook(
        name: &str,
        device: Option<::model::placement::workstation::DeviceId>,
    ) -> Result<Gpu, GpuError> {
        ::model::placement::need_hook::consult()
            .map_err(|e| GpuError::plan("Gpu::open_card_after_hook", e))?;
        Gpu::open_card(name, device)
    }

    /// Open the visible device a plan's card is ([`Gpu::open_card`]) and
    /// drop the handle, before the host's room is read for the plan: what a
    /// device's first open takes of the host — its primary context, held as
    /// the process's anchor ([`anchor`]), and this crate's bundle, loaded
    /// once on it ([`bundle_module`]), both outliving every `Gpu` — is then
    /// gone from that reading as it is from the load's reading after its own
    /// open, which finds both in place (the census's retain and release leave
    /// neither).
    pub fn hold_card(
        name: &str,
        device: Option<::model::placement::workstation::DeviceId>,
    ) -> Result<(), GpuError> {
        drop(Gpu::open_card(name, device)?);
        Ok(())
    }

    /// This context's device as the census names it: ordinal and UUID.
    pub fn device_id(&self) -> Result<::model::placement::workstation::DeviceId, GpuError> {
        let ordinal = self.ctx.ordinal();
        Ok(::model::placement::workstation::DeviceId {
            ordinal: u32::try_from(ordinal)
                .map_err(|_| GpuError::shape("Gpu::device_id", "an ordinal past u32"))?,
            uuid: raw_device_uuid(self.ctx.cu_device())?,
        })
    }

    /// The device's name as the driver reports it.
    pub fn device_name(&self) -> Result<String, GpuError> {
        Ok(self.ctx.device_name()?)
    }

    /// Whether this context's decode gemvs launch their `_prefetch` entries
    /// ([`row_prefetch`]), the names a launch order then holds.
    pub fn row_prefetch(&self) -> bool {
        self.row_prefetch
    }

    /// How far past one row this context's dense launches read their rows side by side
    /// ([`beside`]): what the rules of [`model::placement::kernels::narrow`] are asked with.
    #[must_use]
    pub fn beside(&self) -> Beside {
        self.beside
    }

    /// The bytes a new allocation on this context's device can take now:
    /// `cuMemGetInfo`'s free bytes ([`Gpu::mem_info`]), or on a device that
    /// allocates from host memory the host's room ([`integrated_room`]), as
    /// the census reads them ([`census`]).
    pub fn alloc_room(&self) -> Result<usize, GpuError> {
        const WHAT: &str = "Gpu::alloc_room";
        if raw_device_integrated(self.ctx.cu_device())? {
            return usize::try_from(integrated_room(WHAT)?)
                .map_err(|_| GpuError::shape(WHAT, "a room past usize"));
        }
        Ok(self.mem_info()?.0)
    }

    /// `(free, total)` device bytes of this context's device, as
    /// `cuMemGetInfo` reports them.
    pub fn mem_info(&self) -> Result<(usize, usize), GpuError> {
        self.ctx.bind_to_thread()?;
        current_mem_info()
    }

    /// Waits until cuda-core's retirement thread has run every cleanup that
    /// was ready when this was called, the `cuMemFree` of a buffer dropped
    /// before it and the context handle a queued copy holds among them: a drop
    /// frees nothing on its own thread, so a caller that reads
    /// [`Gpu::mem_info`] or the context's handle count to see what a drop gave
    /// back settles first. It waits for the work queued on this context's
    /// stream.
    ///
    /// # Errors
    ///
    /// [`GpuError::Retirement`] when the thread ran no marker in `tensor::RETIREMENT_BOUND`
    /// (10 s): it is the process's one thread, behind a backlog of frees or held by another
    /// thread's [`capsync::Frees`]. No serving call makes it (a reset's give-back reads the same
    /// free bytes without it); the gates that read the card after a model's drop do, and a wedged
    /// thread is their named error. A load waits for the same thread between the weights it
    /// rewrites ([`weights::OWED`]) and after the last ([`weights::Weights::derived`]). A thread that
    /// holds frees itself is refused by name.
    pub fn settle_frees(&self) -> Result<(), GpuError> {
        self.ctx.bind_to_thread()?;
        tensor::try_settle_retirements(self.stream())
    }

    /// Hold cuda-core's retirement thread until the guarded engine call this
    /// thread is inside ends ([`watchdog::hold_frees_for_call`]): what a
    /// pass launch whose streams wait on host stores takes first. A free
    /// that started after the launch would wait for those streams with the
    /// driver's lock held, and the call's next driver call before the stores
    /// would never return ([`capsync`]'s doc). The first hold of a call waits
    /// for the cleanups the thread already started, never for this card's
    /// streams; a hold already up and reached costs a lock.
    pub(crate) fn hold_frees_for_call(&self) -> Result<(), GpuError> {
        self.ask_frees_for_call()?;
        capsync::frees_reached()
    }

    /// Ask for the hold the call's pass launches take
    /// (`Gpu::hold_frees_for_call`) without waiting for the retirement
    /// thread: a call that has work on the card before its pass (a drafted
    /// window) asks here, and that thread wakes under the work instead of
    /// before the launch. Nothing when the call's hold is up; refused by
    /// name outside a guarded call.
    ///
    /// # Errors
    ///
    /// The driver's, recording the gate's event.
    pub fn ask_frees_for_call(&self) -> Result<(), GpuError> {
        watchdog::hold_frees_for_call(|| capsync::ask_frees(&self.quiet))
    }

    /// The driver's minimum allocation granularity for device memory on this
    /// device (`cuMemGetAllocationGranularity`): the page size an allocation's
    /// physical backing is counted in.
    pub fn allocation_granularity(&self) -> Result<usize, GpuError> {
        self.ctx.bind_to_thread()?;
        allocation_granularity(self.ctx.ordinal())
    }

    /// Q4_K gemv over expert slots selected on the device (the down shape).
    pub fn q4k_sel(&self) -> &q4k_sel::Q4kSelKernels {
        &self.q4k_sel
    }

    /// Q5_0 / Q5_1 gemv and the 32-value activation quantizer.
    pub fn q5(&self) -> &q5::Q5Kernels {
        &self.q5
    }

    /// Q8_0 and F32 gemv over f32 activations.
    pub fn q8f32(&self) -> &q8f32::Q8F32Kernels {
        &self.q8f32
    }

    /// Element-wise and reduction kernels.
    pub fn elem(&self) -> &elem::ElemKernels {
        &self.elem
    }

    /// KV append and latent flash attention.
    pub fn flash(&self) -> &flash::FlashKernels {
        &self.flash
    }

    /// Router top-6 and the expert offset table.
    pub fn router(&self) -> &router::RouterKernels {
        &self.router
    }

    /// The fused block kernels (P0b): norm+quantize, gate·up·swiglu,
    /// down+residual — bit-identical to the per-op path they replace.
    pub(crate) fn fused(&self) -> &fused::FusedKernels {
        &self.fused
    }

    /// The fused MoE kernels: six experts' gate·up·swiglu in one launch and
    /// the weighted combine (+shexp, +residual) in one — bit-identical to
    /// the per-op `_sel` path they replace.
    pub(crate) fn moe_fused(&self) -> &moe_fused::MoeFusedKernels {
        &self.moe_fused
    }

    /// The CUDA context this device's buffers and modules live in.
    pub fn context(&self) -> &Arc<CudaContext> {
        &self.ctx
    }

    /// The engine stream. Allocations at load time and the per-step
    /// synchronize go here too, so nothing ever orders against the null
    /// stream.
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    /// The engine stream as a shared handle, for a second card's host side
    /// that must wait for this card's stream to drain.
    #[must_use]
    pub fn stream_handle(&self) -> Arc<CudaStream> {
        Arc::clone(&self.stream)
    }

    /// Capture `body`'s enqueues on the engine stream into a replayable
    /// graph. See `Graph::capture` for what the body may not do.
    pub fn capture<F>(&self, body: F) -> Result<Graph, GpuError>
    where
        F: FnOnce(&CudaStream) -> Result<(), GpuError>,
    {
        Graph::capture(&self.stream, body)
    }

    /// Enqueue the q8_1 quantization of `x` (`act.m()` columns of `act.k()`
    /// f32 each) into `act`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_quantize_q8_1(
        &self,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
    ) -> Result<(), GpuError> {
        self.quantize_q8_1_at(x, 0, act, self.unlabelled_sink())
    }

    /// [`Gpu::enqueue_quantize_q8_1`] for a launch of model layer `layer`:
    /// a non-finite value raises the fault word with that layer.
    pub fn enqueue_quantize_q8_1_layer(
        &self,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
        layer: usize,
    ) -> Result<(), GpuError> {
        let sink = self.layer_sink(layer)?;
        self.quantize_q8_1_at(x, 0, act, sink)
    }

    /// [`Gpu::enqueue_quantize_q8_1_layer`] on `stream`, which the caller orders
    /// before the activation's readers, raising into `fault`.
    pub fn enqueue_quantize_q8_1_on(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let m = act.m();
        self.quantize_q8_1_cols_at_(stream, x, 0, act, m, false, fault)
    }

    /// [`Gpu::enqueue_quantize_q8_1_on`] through `q3k_quantize_q8_1_relu_sqr`: the squared
    /// ReLU applied to `x`'s values inside the quantize, on `stream`.
    pub fn enqueue_quantize_q8_1_relu_sqr_on(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let m = act.m();
        self.quantize_q8_1_cols_at_(stream, x, 0, act, m, true, fault)
    }

    /// The head's quantization: [`Gpu::enqueue_quantize_q8_1`] raising with
    /// [`LAYER_HEAD`].
    pub(crate) fn enqueue_quantize_q8_1_head(
        &self,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
    ) -> Result<(), GpuError> {
        self.quantize_q8_1_at(x, 0, act, self.fault_sink(LAYER_HEAD))
    }

    /// [`Gpu::enqueue_quantize_q8_1_layer`] over the first `cols` columns of
    /// `act` alone (`1 ..=` its `m()`), `x` holding at least `cols · k` f32:
    /// each column the bytes the full launch writes it — the quantizer is
    /// column-local — and the columns past `cols` untouched. The per-slot
    /// activation of a prompt pass, quantized for the tokens the pass holds.
    pub fn enqueue_quantize_q8_1_cols(
        &self,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
        cols: usize,
        layer: usize,
    ) -> Result<(), GpuError> {
        self.enqueue_quantize_q8_1_cols_on(&self.stream, x, act, cols, layer)
    }

    /// [`Gpu::enqueue_quantize_q8_1_cols`] on `stream`, ordered by the caller
    /// before its readers.
    pub fn enqueue_quantize_q8_1_cols_on(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
        cols: usize,
        layer: usize,
    ) -> Result<(), GpuError> {
        let sink = self.layer_sink(layer)?;
        self.quantize_q8_1_cols_at_(stream, x, 0, act, cols, false, sink)
    }

    /// The launcher of `q3k_quantize_q8_1` into a [`Q8Act`], raising into
    /// `fault`; [`Gpu::enqueue_quantize_gemm`] is its other launcher, into a
    /// [`gemm::GemmAct`].
    fn quantize_q8_1_at(
        &self,
        x: &DeviceBuffer<f32>,
        x0: usize,
        act: &mut Q8Act,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let m = act.m();
        self.quantize_q8_1_cols_at(x, x0, act, m, fault)
    }

    /// [`Gpu::quantize_q8_1_at`] through `q3k_quantize_q8_1_relu_sqr`: the
    /// squared ReLU applied to `x`'s values inside the quantize, what the up
    /// rows' buffer feeds the down GEMM without the elem pass.
    fn quantize_q8_1_at_relu_sqr(
        &self,
        x: &DeviceBuffer<f32>,
        x0: usize,
        act: &mut Q8Act,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let m = act.m();
        self.quantize_q8_1_cols_at_relu_sqr(x, x0, act, m, fault)
    }

    /// [`Gpu::enqueue_quantize_q8_1_layer`] through
    /// `q3k_quantize_q8_1_relu_sqr` (the step path's up rows).
    pub fn enqueue_quantize_q8_1_layer_relu_sqr(
        &self,
        x: &DeviceBuffer<f32>,
        act: &mut Q8Act,
        layer: usize,
    ) -> Result<(), GpuError> {
        let sink = self.layer_sink(layer)?;
        self.quantize_q8_1_at_relu_sqr(x, 0, act, sink)
    }

    /// [`Gpu::quantize_q8_1_cols_at`] through `q3k_quantize_q8_1_relu_sqr`
    /// (a prompt pass's up rows, its first `m` columns).
    fn quantize_q8_1_cols_at_relu_sqr(
        &self,
        x: &DeviceBuffer<f32>,
        x0: usize,
        act: &mut Q8Act,
        m: usize,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.quantize_q8_1_cols_at_(&self.stream, x, x0, act, m, true, fault)
    }

    /// [`Gpu::quantize_q8_1_at`] over `act`'s first `m` columns, refused
    /// unless `1 <= m <= act.m()`.
    fn quantize_q8_1_cols_at(
        &self,
        x: &DeviceBuffer<f32>,
        x0: usize,
        act: &mut Q8Act,
        m: usize,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        self.quantize_q8_1_cols_at_(&self.stream, x, x0, act, m, false, fault)
    }

    /// The launcher both quantize entries share; `relu_sqr` only picks the
    /// kernel (`q3k_quantize_q8_1_relu_sqr` applies the squared ReLU inside
    /// its load).
    #[allow(
        clippy::too_many_arguments,
        reason = "the stream, the rows, their offset, the activation, the columns, the kernel pick and the sink (rust-quality R8)"
    )]
    fn quantize_q8_1_cols_at_(
        &self,
        stream: &CudaStream,
        x: &DeviceBuffer<f32>,
        x0: usize,
        act: &mut Q8Act,
        m: usize,
        relu_sqr: bool,
        fault: FaultSink,
    ) -> Result<(), GpuError> {
        let n_sb = act.n_sb();
        if !(1..=act.m()).contains(&m) {
            return Err(GpuError::shape(
                "quantize_q8_1_cols_at",
                format!("{m} columns of an activation of {}", act.m()),
            ));
        }
        if x.len() < x0 + m * act.k() {
            return Err(GpuError::shape(
                "quantize_q8_1_cols_at",
                format!(
                    "x.len() {} < x0 + m*k = {} + {}*{}",
                    x.len(),
                    x0,
                    m,
                    act.k()
                ),
            ));
        }
        let what = "quantize_q8_1_cols_at";
        let grid = launch_u32(what, "grid", m * n_sb * 2)?;
        let x0 = launch_u32(what, "x0", x0)?;
        let m = launch_u32(what, "m", m)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        // Prepared per call for now: the prepare step is host-only contract
        // validation, and it is exactly the kind of per-launch host cost a
        // captured graph removes. Caching per shape is P8's business. The
        // two entries take the same arguments; `relu_sqr` only picks the
        // kernel.
        if relu_sqr {
            let prep = self
                .module
                .prepare_q3k_quantize_q8_1_relu_sqr(LaunchConfig1D::new(
                    grid.div_ceil(8),
                    256,
                    0,
                ))?;
            self.module.q3k_quantize_q8_1_relu_sqr(
                stream,
                &prep,
                x,
                x0,
                m,
                n_sb,
                n_sb.div_ceil(2),
                n_sb.div_ceil(4),
                &mut act.q3,
                &mut act.q4,
                &mut act.q6,
                &mut act.s8,
                &mut act.d8,
                fault,
            )?;
        } else {
            let prep = self.module.prepare_q3k_quantize_q8_1(LaunchConfig1D::new(
                grid.div_ceil(8),
                256,
                0,
            ))?;
            self.module.q3k_quantize_q8_1(
                stream,
                &prep,
                x,
                x0,
                m,
                n_sb,
                n_sb.div_ceil(2),
                n_sb.div_ceil(4),
                &mut act.q3,
                &mut act.q4,
                &mut act.q6,
                &mut act.s8,
                &mut act.d8,
                fault,
            )?;
        }
        Ok(())
    }

    /// Whether [`Gpu::enqueue_gemv_q4k_on`]'s two to eight columns take the tensor-core entry
    /// (`q4k_gemv_mma`): a weight of at most [`Q4K_MMA_MAX_ROWS`] rows, whose m-column grid of
    /// eight rows a block leaves the card's SMs idle, and the weight's, the columns' words' and
    /// their sums' bases 16-byte aligned, for the tile's wide loads. Elsewhere the m-column entry
    /// runs, the same bits.
    fn q4k_mma_fits(&self, w: &DeviceTensor<u32>, act: &Q8Act) -> bool {
        w.rows() <= Q4K_MMA_MAX_ROWS
            && [
                w.buf().cu_deviceptr(),
                act.q4.cu_deviceptr(),
                act.s8.cu_deviceptr(),
            ]
            .iter()
            .all(|a| a.is_multiple_of(16))
    }

    /// Enqueue `y = w · act` for a Q4_K weight of `w.rows()` rows — 36 u32
    /// words per super-block, `36 * n_sb` per row — against the quantized
    /// activations in `act`, which supply K. `y` holds `rows * m` f32,
    /// row-major with `m` outputs per row. Asynchronous, allocation-free,
    /// capturable.
    pub fn enqueue_gemv_q4k(
        &self,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_gemv_q4k_on(&self.stream, w, act, y)
    }

    /// [`Gpu::enqueue_gemv_q4k`] on `stream`, which the caller orders before the output's readers.
    pub fn enqueue_gemv_q4k_on(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (n_rows, m) = (w.rows(), act.m());
        let n_sb = act.n_sb();
        if w.cols() != 36 * n_sb {
            return Err(GpuError::shape(
                "enqueue_gemv_q4k",
                format!(
                    "Q4_K rows are 36*{} = {} words at K={}, got {}",
                    n_sb,
                    36 * n_sb,
                    act.k(),
                    w.cols()
                ),
            ));
        }
        if y.len() < n_rows * m {
            return Err(GpuError::shape(
                "enqueue_gemv_q4k",
                format!("y.len() {} < rows*m = {}", y.len(), n_rows * m),
            ));
        }
        let what = "enqueue_gemv_q4k";
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0);
        // One column is the decode entry; more go to the m-column entry,
        // whose column c is the decode entry's launch of column c.
        if m == 1 {
            if self.row_prefetch {
                let prep = self.module.prepare_q4k_gemv_prefetch(cfg)?;
                self.module.q4k_gemv_prefetch(
                    stream,
                    &prep,
                    w.buf(),
                    &act.q4,
                    &act.s8,
                    &act.d8,
                    n_rows,
                    n_sb,
                    n_sb.div_ceil(4),
                    y,
                )?;
            } else {
                let prep = self.module.prepare_q4k_gemv(cfg)?;
                self.module.q4k_gemv(
                    stream,
                    &prep,
                    w.buf(),
                    &act.q4,
                    &act.s8,
                    &act.d8,
                    n_rows,
                    n_sb,
                    n_sb.div_ceil(4),
                    y,
                )?;
            }
        } else if self.q4k_mma_fits(w, act) {
            // The tensor-core entry, each value the m-column entry's bit for bit.
            let m = launch_u32(what, "m", m)?;
            let cfg = LaunchConfig1D::new(n_rows.div_ceil(cores::MMA_TILE_ROWS as u32), 256, 0);
            let prep = self.module.prepare_q4k_gemv_mma(cfg)?;
            self.module.q4k_gemv_mma(
                stream,
                &prep,
                w.buf(),
                &act.q4,
                &act.s8,
                &act.d8,
                n_rows,
                m,
                n_sb,
                n_sb.div_ceil(4),
                y,
            )?;
        } else {
            let m = launch_u32(what, "m", m)?;
            let prep = self.module.prepare_q4k_gemv_mcol(cfg)?;
            self.module.q4k_gemv_mcol(
                stream,
                &prep,
                w.buf(),
                &act.q4,
                &act.s8,
                &act.d8,
                n_rows,
                m,
                n_sb,
                n_sb.div_ceil(4),
                y,
            )?;
        }
        Ok(())
    }

    /// Enqueue `y = res + w · act` for a one-column Q4_K weight in one launch
    /// (`q4k_gemv_w2_add`): bit for bit `enqueue_gemv_q4k` followed by
    /// `elem::add`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q4k_add(
        &self,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        res: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_gemv_q4k_add";
        let (n_rows, m, n_sb) = (w.rows(), act.m(), act.n_sb());
        if m != 1 || w.cols() != 36 * n_sb || res.len() < n_rows || y.len() < n_rows {
            return Err(GpuError::shape(
                what,
                format!(
                    "m={m}, w {}x{} (want cols {}), res.len() {}, y.len() {}",
                    n_rows,
                    w.cols(),
                    36 * n_sb,
                    res.len(),
                    y.len()
                ),
            ));
        }
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let cfg = LaunchConfig1D::new(n_rows.div_ceil(2), 64, 0);
        let prep = self.module.prepare_q4k_gemv_w2_add(cfg)?;
        self.module.q4k_gemv_w2_add(
            &self.stream,
            &prep,
            w.buf(),
            &act.q4,
            &act.s8,
            &act.d8,
            res,
            n_rows,
            n_sb,
            n_sb.div_ceil(4),
            y,
        )?;
        Ok(())
    }

    /// Enqueue `y = w · act` for a Q3_K weight of `w.rows()` rows — 110
    /// bytes per super-block, the rows' byte stream as u32 words, zero-padded
    /// at its end to a whole number of words per row (`CardFormat::KQuant`:
    /// `110 * n_sb / 4` words a row for even n_sb; an odd n_sb starts every
    /// other row on a half word, which the row walk's byte addressing reads)
    /// — against the quantized activations in `act`, which supply K. `y`
    /// holds `rows * m` f32, row-major with `m` outputs per row. The launch
    /// is `q3k_gemv`. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q3k(
        &self,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_gemv_q3k_on(&self.stream, w, act, y)
    }

    /// [`Gpu::enqueue_gemv_q3k`] on `stream`, which the caller orders before the output's readers.
    pub fn enqueue_gemv_q3k_on(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (n_rows, m) = (w.rows(), act.m());
        let n_sb = act.n_sb();
        let words = (n_rows * 110 * n_sb).div_ceil(4).div_ceil(n_rows.max(1));
        if w.cols() != words {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k",
                format!(
                    "Q3_K rows are {} words at K={}, got {}",
                    words,
                    act.k(),
                    w.cols()
                ),
            ));
        }
        if y.len() < n_rows * m {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k",
                format!("y.len() {} < rows*m = {}", y.len(), n_rows * m),
            ));
        }
        let what = "enqueue_gemv_q3k";
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let m = launch_u32(what, "m", m)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let iters = n_sb.div_ceil(2);
        let prep = self
            .module
            .prepare_q3k_gemv(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
        self.module.q3k_gemv(
            stream,
            &prep,
            w.buf(),
            &act.q3,
            &act.d8,
            n_rows,
            m,
            n_sb,
            iters,
            y,
        )?;
        Ok(())
    }

    /// Enqueue `y = w · act` over the column groups `groups` of `act`
    /// ([`ColGroups`]) in one launch: group `g`'s `rows × m` block at `y[rows
    /// · c0 ..]`, bit for bit [`Gpu::enqueue_gemv_q3k`] on an activation of
    /// the group's columns alone. Refused when the groups pass `act`'s
    /// columns or `y` holds fewer than `rows · cols`. Asynchronous,
    /// allocation-free, capturable.
    pub fn enqueue_gemv_q3k_groups(
        &self,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        groups: ColGroups,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let what = "enqueue_gemv_q3k_groups";
        let (n_rows, n_sb) = (w.rows(), act.n_sb());
        let words = (n_rows * 110 * n_sb).div_ceil(4).div_ceil(n_rows.max(1));
        if w.cols() != words {
            return Err(GpuError::shape(
                what,
                format!(
                    "Q3_K rows are {words} words at K={}, got {}",
                    act.k(),
                    w.cols()
                ),
            ));
        }
        let (col0, lead, cols) = (groups.col0(), groups.lead(), groups.cols());
        if col0 + cols > act.m() || y.len() < n_rows * cols {
            return Err(GpuError::shape(
                what,
                format!(
                    "columns {col0}..{} of an activation of {}; y.len() {} (need rows*cols = {})",
                    col0 + cols,
                    act.m(),
                    y.len(),
                    n_rows * cols
                ),
            ));
        }
        let grid = launch_u32(what, "grid", groups.count() * n_rows.div_ceil(8))?;
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let col0 = launch_u32(what, "col0", col0)?;
        let lead = launch_u32(what, "lead", lead)?;
        let cols = launch_u32(what, "cols", cols)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let iters = n_sb.div_ceil(2);
        let cfg = LaunchConfig1D::new(grid, 256, 0);
        let prep = self.module.prepare_q3k_gemv_groups(cfg)?;
        self.module.q3k_gemv_groups(
            &self.stream,
            &prep,
            w.buf(),
            &act.q3,
            &act.d8,
            n_rows,
            col0,
            lead,
            cols,
            n_sb,
            iters,
            y,
        )?;
        Ok(())
    }

    /// Enqueue the device-indirect MoE decode step for a Q3_K expert stack:
    /// one launch computes `n_slots` experts, slot s writing
    /// `y[s*rows_per_expert .. (s+1)*rows_per_expert]` as
    /// `w[sel[s]*rows_per_expert .. +rows_per_expert] · act` — every slot
    /// dots the ONE activation column of `act` (m = 1: gate and up read the
    /// same input). `w` is the full resident stack, `w.rows()` a multiple of
    /// `rows_per_expert` (`n_experts = w.rows()/rows_per_expert`), rows as in
    /// `enqueue_gemv_q3k` (`110 * n_sb / 4` words, even n_sb). `sel` is a
    /// device buffer of at least `n_slots` ids read by the kernel per launch,
    /// so a captured graph replay picks up new ids written between replays;
    /// an id >= n_experts leaves that slot of `y` untouched, and one that is
    /// not [`hybrid::HOST`] raises [`FaultSite::ExpertId`] on this `Gpu`'s
    /// fault word as an unlabelled launch ([`LAYER_NONE`]: the launcher
    /// knows no layer). Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q3k_sel(
        &self,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        sel: &DeviceBuffer<u32>,
        n_slots: usize,
        rows_per_expert: usize,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let n_sb = act.n_sb();
        if act.m() != 1 {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k_sel",
                format!(
                    "m = 1 only (the shared expert input), got act.m() = {}",
                    act.m()
                ),
            ));
        }
        if !n_sb.is_multiple_of(2) {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k_sel",
                format!(
                    "odd super-block count {n_sb} (K={}) leaves rows \
                 unaligned; repack rows at load time",
                    act.k()
                ),
            ));
        }
        if w.cols() != 110 * n_sb / 4 {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k_sel",
                format!(
                    "Q3_K rows are 110*{n_sb}/4 = {} words at K={}, got {}",
                    110 * n_sb / 4,
                    act.k(),
                    w.cols()
                ),
            ));
        }
        if rows_per_expert == 0 || !w.rows().is_multiple_of(rows_per_expert) {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k_sel",
                format!(
                    "w.rows() {} must be a positive multiple of \
                 rows_per_expert {rows_per_expert}",
                    w.rows()
                ),
            ));
        }
        if n_slots == 0 || sel.len() < n_slots {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k_sel",
                format!(
                    "need n_slots >= 1 and sel.len() >= n_slots, got \
                 n_slots {n_slots} sel.len() {}",
                    sel.len()
                ),
            ));
        }
        if y.len() < n_slots * rows_per_expert {
            return Err(GpuError::shape(
                "enqueue_gemv_q3k_sel",
                format!(
                    "y.len() {} < n_slots*rows_per_expert = {}",
                    y.len(),
                    n_slots * rows_per_expert
                ),
            ));
        }
        let what = "enqueue_gemv_q3k_sel";
        let grid = launch_u32(what, "grid", (n_slots * rows_per_expert).div_ceil(8))?;
        let n_experts = launch_u32(what, "n_experts", w.rows() / rows_per_expert)?;
        let rows_per_expert = launch_u32(what, "rows_per_expert", rows_per_expert)?;
        let n_slots = launch_u32(what, "n_slots", n_slots)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        let prep = self
            .module
            .prepare_q3k_gemv_sel(LaunchConfig1D::new(grid, 256, 0))?;
        self.module.q3k_gemv_sel(
            &self.stream,
            &prep,
            w.buf(),
            &act.q3,
            &act.d8,
            sel,
            n_experts,
            rows_per_expert,
            n_slots,
            n_sb,
            n_sb.div_ceil(2),
            self.unlabelled_sink(),
            y,
        )?;
        Ok(())
    }

    /// Enqueue `y = w · act` for a Q6_K weight of `w.rows()` rows — 210
    /// bytes per super-block, the row stream as u32 words with the final
    /// word zero-padded, `210 * n_sb / 4` words per row (an integer only
    /// for even n_sb; an odd n_sb leaves rows unaligned and needs load-time
    /// repacking, rejected here) — against the quantized activations in
    /// `act`, which supply K. `y` holds `rows * m` f32, row-major with `m`
    /// outputs per row. Asynchronous, allocation-free, capturable.
    pub fn enqueue_gemv_q6k(
        &self,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        self.enqueue_gemv_q6k_on(&self.stream, w, act, y)
    }

    /// [`Gpu::enqueue_gemv_q6k`] on `stream`, which the caller orders before the output's readers.
    pub fn enqueue_gemv_q6k_on(
        &self,
        stream: &CudaStream,
        w: &DeviceTensor<u32>,
        act: &Q8Act,
        y: &mut DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let (n_rows, m) = (w.rows(), act.m());
        let n_sb = act.n_sb();
        if !n_sb.is_multiple_of(2) {
            return Err(GpuError::shape(
                "enqueue_gemv_q6k",
                format!(
                    "odd super-block count {n_sb} (K={}) leaves rows \
                 unaligned; repack rows at load time",
                    act.k()
                ),
            ));
        }
        if w.cols() != 210 * n_sb / 4 {
            return Err(GpuError::shape(
                "enqueue_gemv_q6k",
                format!(
                    "Q6_K rows are 210*{n_sb}/4 = {} words at K={}, got {}",
                    210 * n_sb / 4,
                    act.k(),
                    w.cols()
                ),
            ));
        }
        if y.len() < n_rows * m {
            return Err(GpuError::shape(
                "enqueue_gemv_q6k",
                format!("y.len() {} < rows*m = {}", y.len(), n_rows * m),
            ));
        }
        let what = "enqueue_gemv_q6k";
        let n_rows = launch_u32(what, "n_rows", n_rows)?;
        let m = launch_u32(what, "m", m)?;
        let n_sb = launch_u32(what, "n_sb", n_sb)?;
        if self.row_prefetch {
            let prep = self.module.prepare_q6k_gemv_prefetch(LaunchConfig1D::new(
                n_rows.div_ceil(8),
                256,
                0,
            ))?;
            self.module.q6k_gemv_prefetch(
                stream,
                &prep,
                w.buf(),
                &act.q6,
                &act.d8,
                n_rows,
                m,
                n_sb,
                n_sb.div_ceil(2),
                y,
            )?;
        } else {
            let prep =
                self.module
                    .prepare_q6k_gemv(LaunchConfig1D::new(n_rows.div_ceil(8), 256, 0))?;
            self.module.q6k_gemv(
                stream,
                &prep,
                w.buf(),
                &act.q6,
                &act.d8,
                n_rows,
                m,
                n_sb,
                n_sb.div_ceil(2),
                y,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod context_tests {
    use super::Gpu;
    use cuda_core::{DriverError, sys};
    use std::sync::Arc;

    /// Two `Gpu`s on a device hold handles of their own on its one primary
    /// context: the same driver context, and a driver error recorded on one
    /// handle surfaces on that handle alone. After both drop, the context is
    /// still retained and the next `Gpu` gets it again.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_gpus_on_a_device_hold_their_own_handles_on_its_primary_context() {
        let a = Gpu::with_device(0).expect("a Gpu on device 0");
        let b = Gpu::with_device(0).expect("a second Gpu on device 0");
        assert!(
            !Arc::ptr_eq(a.context(), b.context()),
            "two Gpus on device 0 share one context handle"
        );
        assert_eq!(
            a.context().cu_ctx(),
            b.context().cu_ctx(),
            "two Gpus on device 0 hold different driver contexts"
        );
        let raw = a.context().cu_ctx();
        a.context()
            .record_err::<()>(Err(DriverError(sys::cudaError_enum_CUDA_ERROR_UNKNOWN)));
        assert!(
            b.context().check_err().is_ok(),
            "an error recorded on one Gpu's handle surfaced on the other's"
        );
        assert!(
            a.context().check_err().is_err(),
            "an error recorded on a Gpu's handle did not surface on it"
        );
        drop((a, b));
        let c = Gpu::with_device(0).expect("a Gpu on device 0 after both dropped");
        assert_eq!(
            c.context().cu_ctx(),
            raw,
            "a Gpu after the first two dropped got another driver context"
        );
    }

    /// A whole model opened on the one card of a placed plan asks the need
    /// hook before it looks for its card: with the hook set and no plan
    /// having staged a record, the error is the hook's although the card named
    /// is not there. It runs in a process of its own, whose environment names
    /// the hook.
    #[test]
    #[ignore = "needs a CUDA device in view; `just gate-gpu-lib` runs it on the box"]
    fn hw_open_card_after_hook_asks_the_hook_before_it_looks_for_the_card() {
        const NAME: &str =
            "context_tests::hw_open_card_after_hook_asks_the_hook_before_it_looks_for_the_card";
        // The fresh process's own argument: a filter no test's name is.
        const FRESH: &str = "a-fresh-process-for-the-hook-order";
        let exe = std::env::current_exe().expect("the test binary");
        if !std::env::args().any(|a| a == FRESH) {
            let out = std::process::Command::new(&exe)
                .args(["--exact", NAME, FRESH, "--include-ignored", "--nocapture"])
                .env("BLOOMERY_NEED_HOOK", &exe)
                .output()
                .expect("the fresh process");
            assert!(
                out.status.success(),
                "the fresh process: {}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout)
            );
            return;
        }
        let Err(e) = Gpu::open_card_after_hook("no such card", None) else {
            panic!("a card that is not there opened");
        };
        let said = e.to_string();
        assert!(
            said.contains("BLOOMERY_NEED_HOOK"),
            "the open looked for the card before it asked the hook: {said}"
        );
    }

    /// A card held before the host's room is read leaves the room its load
    /// reads after the open: in a fresh process (no other test's `Gpu`
    /// holding the device), `Gpu::hold_card` brings more than
    /// [`HELD_FLOOR`] of the process's own held pages (`os::held_pages_bytes`) — the
    /// first open's, its context and the bundle — and its pages after
    /// `Gpu::open_card` on the held card are the held ones, to within
    /// [`OPEN_BAND`]. Both are read off the process's pages, which no other
    /// process moves. The room is printed and not held: every process on the
    /// machine moves it (2026-12-25: it rose 16,781,312 B over an open that
    /// brought 2,093,056 B of this process's pages).
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_held_card_leaves_the_room_its_open_reads() {
        const NAME: &str = "context_tests::hw_a_held_card_leaves_the_room_its_open_reads";
        // The fresh process's own argument: a filter no test's name is.
        const FRESH: &str = "a-fresh-process-for-the-held-card";
        if !std::env::args().any(|a| a == FRESH) {
            let exe = std::env::current_exe().expect("the test binary");
            let status = std::process::Command::new(exe)
                .args(["--exact", NAME, FRESH, "--include-ignored", "--nocapture"])
                .args(["--test-threads", "1"])
                .status()
                .expect("the fresh process");
            assert!(status.success(), "the fresh process: {status}");
            return;
        }
        let room = || {
            let (bytes, read) =
                ::model::placement::workstation::host_available_read().expect("the host's room");
            assert!(
                !read.is_given(),
                "a given room (BLOOMERY_HOST_ROOM): every reading is the same"
            );
            i128::from(bytes)
        };
        // The process's pages off the host's available memory.
        let pages = || i128::from(os::held_pages_bytes().expect("the process's held pages"));
        let seen = super::census().expect("the census");
        let card = seen.first().expect("a visible device");
        let id = ::model::placement::workstation::DeviceId {
            ordinal: card.ordinal,
            uuid: card.uuid,
        };
        let (room_before, pages_before) = (room(), pages());
        Gpu::hold_card(&card.name, Some(id)).expect("the card held");
        let (room_held, pages_held) = (room(), pages());
        let gpu = Gpu::open_card(&card.name, Some(id)).expect("the card opened");
        let (room_opened, pages_opened) = (room(), pages());
        println!(
            "{}: the hold took {} B of the room and brought {} B of pages; the open after it \
             took {} B of the room and brought {} B of pages",
            card.name,
            room_before - room_held,
            pages_held - pages_before,
            room_held - room_opened,
            pages_opened - pages_held
        );
        drop(gpu);
        assert!(
            pages_held - pages_before > HELD_FLOOR,
            "the hold brought {} B of pages, not the first open's",
            pages_held - pages_before
        );
        assert!(
            (pages_opened - pages_held).abs() < OPEN_BAND,
            "the open brought {} B of pages past the held card's",
            pages_opened - pages_held
        );
    }

    /// Under the host pages a card's context alone holds.
    const HELD_FLOOR: i128 = 32 << 20;

    /// The open's own host bytes past a held card.
    const OPEN_BAND: i128 = 16 << 20;

    /// A device loads this crate's bundle once per process: two `Gpu`s on
    /// device 0 bind to one module, and with the families a model opens
    /// beside them (the grouped GEMM, the three linear-attention families)
    /// the bundle's load count on the device is 1.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_device_loads_its_bundle_once() {
        let a = Gpu::with_device(0).expect("a Gpu on device 0");
        let b = Gpu::with_device(0).expect("a second Gpu on device 0");
        crate::gemm::GemmKernels::load(a.context()).expect("the grouped GEMM on device 0");
        crate::linear::LinearKernels::load(b.context()).expect("the linear families on device 0");
        assert_eq!(
            super::bundle_loads(0, env!("CARGO_PKG_NAME")),
            1,
            "device 0 loaded this crate's bundle more than once"
        );
        assert!(
            Arc::ptr_eq(a.module.as_cuda_module(), b.module.as_cuda_module()),
            "two Gpus on device 0 hold two loads of the bundle"
        );
    }

    /// The binary's bundle and its PTX, by the reader the engine loads with.
    fn this_bundle() -> (oxide_artifacts::OwnedArtifactBundle, Vec<u8>) {
        use oxide_artifacts::ArtifactPayloadKind;

        let name = env!("CARGO_PKG_NAME");
        let bundle = cuda_core::embedded::artifact_bundles_from_current_exe()
            .expect("the test binary's bundles")
            .into_iter()
            .find(|b| b.name == name)
            .expect("this crate's bundle");
        let ptx = bundle
            .payload(ArtifactPayloadKind::Ptx)
            .expect("its PTX")
            .to_vec();
        (bundle, ptx)
    }

    /// What a load does when the driver refuses the bundle's compiled code and
    /// `kept` is the PTX the release binary keeps: it loads from that PTX, every
    /// kernel entry of the bundle resolves in the module, a refusal with no PTX
    /// beside it and a failure that is no refusal stay the load's own error,
    /// and under a JIT defect the PTX is not read. Mutant: `load_or_ptx`
    /// returning `load`'s result as it is fails the first load.
    fn a_refusal_loads_from(kept: Option<Vec<u8>>) {
        use cuda_core::{CudaContext, CudaModule};
        use cuda_host::EmbeddedModuleError;
        use oxide_artifacts::ArtifactEntryKind;

        let name = env!("CARGO_PKG_NAME");
        let (bundle, _) = this_bundle();
        let broken = |_: &Arc<CudaContext>| -> Result<Arc<CudaModule>, EmbeddedModuleError> {
            Err(EmbeddedModuleError::Driver(DriverError(
                sys::cudaError_enum_CUDA_ERROR_NO_BINARY_FOR_GPU,
            )))
        };
        let anchor = super::anchor(0).expect("device 0's anchor");

        let module = super::load_or_ptx(&anchor, name, broken, None, |asked| {
            assert_eq!(asked, name);
            Ok(kept)
        })
        .expect("the bundle's PTX loads after the refusal");
        let kernels: Vec<&str> = bundle
            .entries
            .iter()
            .filter(|e| e.kind == ArtifactEntryKind::Kernel)
            .map(|e| e.symbol.as_str())
            .collect();
        assert!(!kernels.is_empty(), "the bundle names no kernel");
        for k in kernels {
            module
                .load_function(k)
                .unwrap_or_else(|e| panic!("{k} does not resolve: {e}"));
        }

        match super::load_or_ptx(&anchor, name, broken, None, |_| Ok(None)) {
            Err(super::GpuError::Module(e)) => assert!(
                matches!(*e, EmbeddedModuleError::Driver(d) if super::refuses_image(d)),
                "{e}"
            ),
            other => panic!("a refusal with no PTX: {:?}", other.map(|_| ())),
        }
        let other = |_: &Arc<CudaContext>| -> Result<Arc<CudaModule>, EmbeddedModuleError> {
            Err(EmbeddedModuleError::NoModules)
        };
        match super::load_or_ptx(&anchor, name, other, None, |_| {
            panic!("the PTX was read after a failure that is no refusal")
        }) {
            Err(super::GpuError::Module(e)) => {
                assert!(matches!(*e, EmbeddedModuleError::NoModules), "{e}");
            }
            other => panic!("a failure that is no refusal: {:?}", other.map(|_| ())),
        }
        match super::load_or_ptx(&anchor, name, broken, Some("a defective JIT"), |_| {
            panic!("the PTX was read for a driver that must not compile it")
        }) {
            Err(super::GpuError::Plan { what, source }) => assert!(
                what == "bundle_module" && source.to_string().ends_with("a defective JIT"),
                "{what}: {source}"
            ),
            other => panic!("a refusal under a JIT defect: {:?}", other.map(|_| ())),
        }
    }

    /// A bundle whose compiled code the driver refuses (the code a cubin for
    /// another card gets) loads from the PTX a release binary keeps beside it
    /// (`a_refusal_loads_from`). On ELF the release binary is a copy of the test
    /// binary whose `.oxart` is renamed as `tools/release/build.sh` renames it,
    /// and the PTX read from that copy is the bundle's own. Mutant: on ELF,
    /// `file_ptx` reading another section finds no PTX in the copy.
    #[cfg(not(windows))]
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_refused_cubin_loads_its_ptx() {
        let name = env!("CARGO_PKG_NAME");
        let (_, ptx) = this_bundle();
        let exe = std::env::current_exe().expect("the test binary");
        assert_eq!(
            super::file_ptx(&exe, name).expect("the test binary reads"),
            None,
            "a binary with no PTX section"
        );
        let release = std::env::temp_dir().join(format!("bloomery-gpu-ptx-{}", std::process::id()));
        let renamed = std::process::Command::new("objcopy")
            .args(["--rename-section", ".oxart=.oxart.ptx"])
            .arg(&exe)
            .arg(&release)
            .status()
            .expect("objcopy");
        assert!(renamed.success(), "objcopy: {renamed}");
        let kept = super::file_ptx(&release, name).expect("the copy reads");
        std::fs::remove_file(&release).expect("the copy is removed");
        assert!(
            kept.as_deref() == Some(ptx.as_slice()),
            "the copy's PTX of this bundle, {:?} bytes against {}",
            kept.as_ref().map(Vec::len),
            ptx.len()
        );
        a_refusal_loads_from(kept);
    }

    /// The Windows release keeps its PTX as the bundle itself (`.oxart` of the
    /// PE; a COFF section name fits eight bytes, so no `.oxart.ptx` exists and
    /// no pack writes one), so there is no copy to read. This pins what is
    /// left: the PE carries no `.oxart.ptx`, and the bundle's PTX, loaded
    /// after a refusal, resolves every kernel entry
    /// (`a_refusal_loads_from`).
    #[cfg(windows)]
    #[test]
    #[ignore = "needs a CUDA device; run it on the Windows box under the card lock"]
    fn hw_a_refused_cubin_loads_the_bundles_ptx_on_windows() {
        let name = env!("CARGO_PKG_NAME");
        let (_, ptx) = this_bundle();
        let exe = std::env::current_exe().expect("the test binary");
        assert_eq!(
            super::file_ptx(&exe, name).expect("the test binary reads"),
            None,
            "a PE with no `.oxart.ptx`"
        );
        a_refusal_loads_from(Some(ptx));
    }

    /// Under a JIT defect a bundle the binary carries as PTX alone (this test
    /// binary's, which no pack has touched) is refused by name before the
    /// driver sees it, the reason kept. Mutant: `needs_cubin` passing every
    /// bundle fails it.
    #[test]
    fn a_bundle_of_ptx_alone_is_refused_under_a_jit_defect() {
        let name = env!("CARGO_PKG_NAME");
        match super::needs_cubin(name, "a defective JIT") {
            Err(super::GpuError::Plan { what, source }) => {
                let said = source.to_string();
                assert!(
                    what == "bundle_module"
                        && said.starts_with(name)
                        && said.ends_with("a defective JIT"),
                    "{what}: {said}"
                );
            }
            other => panic!("a PTX-only bundle under a JIT defect: {other:?}"),
        }
    }
}

/// `(free, total)` device bytes of the context current on the calling
/// thread, as `cuMemGetInfo` reports them; a thread with no current context
/// gets the driver's error, named.
pub(crate) fn current_mem_info() -> Result<(usize, usize), GpuError> {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: both out-pointers are live locals for the duration of the call;
    // the driver reads no other memory of ours.
    let rc = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    graph::cu(rc, "cuMemGetInfo")?;
    Ok((free, total))
}

/// `(free, total)` device bytes of the CUDA context currently bound to the calling thread.
pub fn current_card_mem_info() -> Result<(usize, usize), GpuError> {
    current_mem_info()
}

#[cfg(test)]
mod q4k_mma_tests {
    use super::{Gpu, cores};
    use crate::tensor::{DeviceTensor, Q8Act};
    use crate::test_gguf::Rng;
    use cuda_core::{DeviceBuffer, LaunchConfig1D};

    /// Random Q4_K rows: finite positive `d` and `dmin` halves, every scale and nibble byte drawn.
    fn q4k_words(rows: usize, n_sb: usize, rng: &mut Rng) -> Vec<u32> {
        let mut words = Vec::with_capacity(rows * 36 * n_sb);
        for _ in 0..rows * n_sb {
            let d = 0x2000 + rng.below(0x0c00) as u32;
            let dmin = 0x1c00 + rng.below(0x0c00) as u32;
            words.push(d | (dmin << 16));
            for _ in 0..35 {
                words.push(rng.next() as u32);
            }
        }
        words
    }

    /// The tensor-core entry is the m-column entry, every value's bits, at two to eight columns:
    /// Glimmer's attention and FFN shapes (k and v, q, the FFN's down at 78 super-blocks, whose
    /// last iteration holds two), rows off the tile's sixteen and one to five super-blocks a row.
    /// The route fires where it should: [`Gpu::enqueue_gemv_q4k_on`] takes the tensor-core entry at
    /// up to [`super::Q4K_MMA_MAX_ROWS`] rows and the m-column entry above, the same bits either
    /// way. Mutants: a sub-block's nibble shift is its sibling's; the split of a pair's first term
    /// is dropped.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_q4k_mma_entry_is_the_mcol_entry_bit_for_bit() {
        let gpu = Gpu::with_device(0).expect("a Gpu on device 0");
        let stream = gpu.stream();
        let mut rng = Rng(0x0d4c_3a11_7e5e_a5ed);
        for (rows, n_sb, ms) in [
            (256usize, 26usize, &[2usize, 8][..]),
            (4096, 26, &[3, 8]),
            (6656, 78, &[8]),
            (100, 1, &[2, 5, 8]),
            (37, 2, &[7]),
            (16, 3, &[4]),
            (300, 5, &[2, 8]),
        ] {
            let k = 256 * n_sb;
            let words = q4k_words(rows, n_sb, &mut rng);
            let w = DeviceTensor::upload(stream, &words, rows, 36 * n_sb).expect("weight");
            for &m in ms {
                let x: Vec<f32> = (0..m * k).map(|_| rng.uni(-3.0, 3.0)).collect();
                let x = DeviceBuffer::from_host(stream, &x).expect("activation rows");
                let mut act = Q8Act::with_k(stream, m, k).expect("q8_1 form");
                gpu.enqueue_quantize_q8_1_on(stream, &x, &mut act, gpu.unlabelled_sink())
                    .expect("quantize");
                assert_eq!(
                    gpu.q4k_mma_fits(&w, &act),
                    rows <= super::Q4K_MMA_MAX_ROWS,
                    "{rows}x{k}: the tensor-core route"
                );
                let mut got = DeviceBuffer::<f32>::zeroed(stream, rows * m).expect("output");
                let mut want = DeviceBuffer::<f32>::zeroed(stream, rows * m).expect("reference");
                let mut routed = DeviceBuffer::<f32>::zeroed(stream, rows * m).expect("routed");
                gpu.enqueue_gemv_q4k_on(stream, &w, &act, &mut routed)
                    .expect("the routed launch");
                let cfg = LaunchConfig1D::new(rows.div_ceil(cores::MMA_TILE_ROWS) as u32, 256, 0);
                let prep = gpu.module.prepare_q4k_gemv_mma(cfg).expect("mma entry");
                gpu.module
                    .q4k_gemv_mma(
                        stream,
                        &prep,
                        w.buf(),
                        &act.q4,
                        &act.s8,
                        &act.d8,
                        rows as u32,
                        m as u32,
                        n_sb as u32,
                        n_sb.div_ceil(4) as u32,
                        &mut got,
                    )
                    .expect("mma launch");
                let cfg = LaunchConfig1D::new(rows.div_ceil(8) as u32, 256, 0);
                let prep = gpu.module.prepare_q4k_gemv_mcol(cfg).expect("mcol entry");
                gpu.module
                    .q4k_gemv_mcol(
                        stream,
                        &prep,
                        w.buf(),
                        &act.q4,
                        &act.s8,
                        &act.d8,
                        rows as u32,
                        m as u32,
                        n_sb as u32,
                        n_sb.div_ceil(4) as u32,
                        &mut want,
                    )
                    .expect("mcol launch");
                stream.synchronize().expect("synchronized");
                let (got, want, routed) = (
                    got.to_host_vec(stream).expect("mma values"),
                    want.to_host_vec(stream).expect("mcol values"),
                    routed.to_host_vec(stream).expect("routed values"),
                );
                assert!(
                    routed
                        .iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{rows}x{k} at {m}: the routed launch against the m-column entry"
                );
                assert!(got.iter().any(|v| *v != 0.0), "{rows}x{k} at {m}: all zero");
                for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{rows}x{k} at {m} columns, row {} column {}: {a} against {b}",
                        i / m,
                        i % m
                    );
                }
            }
        }
    }
}
