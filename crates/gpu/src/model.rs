//! `GpuModel<B>` — the GPU engine; an architecture's CPU `forward::step` is its reference
//! (docs/gpu-design.md decisions 1 and 7). One card holds the model: its
//! weights, the body's resident buffers and the output head live on the device
//! from load, and `step` enqueues one decode step and synchronizes once for
//! the argmax.
//!
//! This file is the part that is the same for every architecture
//! (docs/arch-split.md): the drop order of the captured chains, the graph
//! cache keyed by the rows a chain runs, the rule that a mode change discards
//! a capture, the position and its advance and the single argmax readback.
//! Which weights a model derives at load, what a layer chain enqueues, which
//! rows it appends to which cache and what one step's host input is belong to
//! a [`ChainBody`] under [`crate::arch`], and each model's constructor lives
//! beside its body; `GpuModel` is generic over it and monomorphic at every
//! call site, so nothing on the token path is a virtual call.
//! [`GpuModel::step`] runs the body's whole chain — layer 0 embedding its
//! token, every later layer reading the previous layer's output residual, the
//! `head.rs` output head on the last — and returns the argmax of the last
//! token it was given. The chain submits in one of two modes ([`StepMode`]):
//! eager, which enqueues the body per token, or graph, which captures the
//! body once and replays it. Only the argmax readback synchronizes.
//!
//! What only some bodies can do is a capability trait, and the method that
//! drives it exists only where the body implements it: [`HostServed`] (a host
//! tier inside the step), [`Rows`] (a pass of several rows), [`Rollback`],
//! [`Instrumented`] (a synthetic depth) and [`Probed`] (the node-price probe).

mod errors;
pub(crate) mod fit;
pub(crate) mod kernels;
pub(crate) mod launcher;
pub(crate) mod lookup;
pub(crate) mod probe;
pub(crate) mod slots;

pub use fit::FIT_RESERVE;
pub use kernels::{Q8_0GemvHeadsArgs, StepKernels};
pub(crate) use lookup::f32_gain;
pub use probe::{OpTime, StepProbe, weight_bytes};
pub use slots::{SlotRange, SlotRowOrder, SlotRows, Slots, SlotsOut, slots_a_pass};

use slots::{ParkedSlot, PoisonWhy, SlotFault, SlotGraphs, SlotSet};

use crate::autotune;
use crate::best::{self, Best};
use crate::card_bytes::{PlanCard, card_reading};
use crate::fault::Fault;
use crate::graph::MappedHost;
use crate::head::{Head, HeadNorm, HostHead};
use crate::host::leg_tier;
use crate::host::nvtier::{ArenaKind, ArenaPages, NvTier, PageSource};
use crate::host::refuse_expert_tiers;
use crate::host::run::{HostRun, HostWidths};
use crate::host::swap::{BoundaryAt, MachineCfg, Residency};
use crate::host::swap_source::{FileSwap, ResidencyGlue, ResidencySpec};
use crate::hybrid::{Boundary, BoundaryShape, Chain, HostResidency, Hybrid, Refusal, SlotMap};
use crate::parts::PartsRead;
use crate::watchdog;
use crate::weights::{CardOf, HEAD_TENSOR, StackRooms, Weights, card_ranges, head_tensor};
use crate::{Gpu, GpuError, Graph, NodeInfo, Waits};
use bloomery_device::round::Mark;
use bloomery_levers::{ChurnHosting, HostCfg, NvTierMem};
use cuda_core::{CudaContext, CudaStream, DeviceBuffer};
use engram::direct::DIRECT_ALIGN;
use gguf::Split;
use gguf::shard_dirs::{shard_dirs, sidecar_path};
use model::arch::Arch;
use model::moe::HostLayer;
use model::placement::card_made::{CardPhase, CardReading};
use model::placement::churn::ChurnPool;
use model::placement::heads::HeadLayout;
use model::placement::host_lock::{
    CardPageRoom, CardPages, HostSet, PageDrop, ReadOrder, cache_budget, card_file_bytes,
    card_pages,
};
use model::placement::load_progress::{self, Step};
use model::placement::need_hook;
use model::placement::workstation::{self, ArenaGrant, HostNeed};
use model::placement::{ArenaFloor, ExpertList, HeadSite, Plan};
use model::r8file::{HostR8, R8Source};
use runtime::costs::Store;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

// -------------------------------------------------------------- chain body

/// One architecture's layer chain: what the shared skeleton drives at capture
/// time, and everything the step touches that is shaped by the model rather
/// than by the runtime — the derived weights, the KV row store, the load-time
/// arena, the weight names, the step's own kernels (docs/arch-split.md,
/// 「트레이트 둘」).
///
/// Monomorphic by construction: `GpuModel<B>` names one body, and a binary
/// that can open two architectures branches once, on the enum around the
/// model, never inside a layer. How a body loads is its own constructor's
/// (`open`, `open_hybrid`, `open_placed` beside the body), which returns the
/// resident [`GpuModel`].
pub trait ChainBody: Sized {
    /// The per-replay host values of one step. deepseek2 is the token and the
    /// position; deepseek41 adds the engram rows and the compressed-index
    /// plan, which is why this is a type and not two arguments.
    type Input;

    /// The host service a replay of this body's chain needs ([`HostServed`]):
    /// the body itself when its chain can hold host work, [`NoHost`] when it
    /// runs on the card alone.
    type Host: HostServed;

    /// Whether this body's residency load takes a churn pool it does not
    /// host ([`bloomery_levers::ChurnHosting::Unhosted`] reaching its
    /// [`ResidencySpec`]): an unset residency word's resolution reads it
    /// ([`bloomery_levers::room_for`]), so a body that does not carry the
    /// pool keeps the rule that raises P until the pool fits.
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool;

    /// The architecture this body is the chain of.
    fn arch() -> Arch;

    /// The input of one decode step at `(token, pos)`. A body whose next step
    /// needs work issued ahead of it does that here, not in `refresh`.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<Self::Input, GpuError>;

    /// Back the pages of the live sequence's caches that `rows` rows from
    /// `pos` lie on, before anything of the call that writes them is staged or
    /// launched, so that call's own fit asks nothing. A named
    /// [`GpuError::NoRoom`] leaves the sequence's rows as they were and the
    /// pages it took with the sequence, for its reset to give back. Nothing by
    /// default: a body whose caches were allocated whole at the load, or whose
    /// calls still fit their own rows ([`GpuModel::grow`] then never refuses).
    fn grow(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
        let _ = (pos, rows);
        Ok(())
    }

    /// Have the live sequence's next reset keep no page past what the plan
    /// reserved for it, whatever the load's give-back keeps for the next
    /// sequence, and say how many bytes that gives back: a page it shares with
    /// another sequence is counted, and stays while the other holds it. 0 marks
    /// nothing. The default is 0: a body whose caches were allocated whole at
    /// the load, or whose idle slots keep what they reached.
    fn yield_room(&mut self) -> u64 {
        0
    }

    /// Write `input` into the device buffers the captured graph reads, so one
    /// capture serves every position. Runs before an eager enqueue or a replay
    /// and never inside a capture.
    fn refresh(&mut self, stream: &CudaStream, input: &Self::Input) -> Result<(), GpuError>;

    /// The tapped rows of the last walk's first `rows` positions, on the card, for a block draft of the same card; `None` (the
    /// default) for a body that hands them over through the host alone.
    fn card_taps(
        m: &mut GpuModel<Self>,
        rows: usize,
    ) -> Result<Option<crate::draft_taps::CardTaps<'_>>, GpuError> {
        let _ = (m, rows);
        Ok(None)
    }

    /// The prompt call of `ids` from where the model stands, the tapped rows of its last `window` positions handed to `sink`
    /// on the card as the call launches each unit that holds any of them; its argmax. `None` (the default), nothing run, for
    /// a body that hands a prompt's rows over through the host alone.
    fn prompt_on_card(
        m: &mut GpuModel<Self>,
        ids: &[u32],
        window: usize,
        sink: &mut crate::draft_taps::CardTapsSink<'_>,
    ) -> Result<Option<u32>, GpuError> {
        let _ = (m, ids, window, sink);
        Ok(None)
    }

    /// [`ChainBody::decode_input`] and [`ChainBody::refresh`] of a step at
    /// `pos` whose token is not yet known on the host: the step before's
    /// argmax, word 0 of `token` on the card, copied into the step's input
    /// on the stream behind that step. Whatever the step needs of its token
    /// on the host waits for [`ChainBody::chained_token`], after the replay's
    /// launch and before its host service. `Ok(false)` stages nothing: a
    /// body that cannot take its input from the card (the default).
    fn refresh_chained(
        &mut self,
        stream: &CudaStream,
        pos: u32,
        token: &DeviceBuffer<u32>,
    ) -> Result<bool, GpuError> {
        let _ = (stream, pos, token);
        Ok(false)
    }

    /// The token of the step [`ChainBody::refresh_chained`] launched, once
    /// the readback of the step before named it: what the step needs of it
    /// on the host, done before its replay's host service. `None` when that
    /// readback failed: the body lets the launched step end all the same.
    fn chained_token(&mut self, token: Option<u32>) -> Result<(), GpuError> {
        let _ = token;
        Ok(())
    }

    /// Capture every graph the body keeps beside the chain for the live
    /// sequence (a draft layer's walks) that is not captured yet, so no call
    /// captures one on its first use; how many it captured. Nothing is
    /// launched. Load-time; `Ok(0)` for a body that keeps none (the default).
    fn capture_seq(&mut self, gpu: &Gpu, w: &Weights) -> Result<usize, GpuError> {
        let _ = (gpu, w);
        Ok(0)
    }

    /// Enqueue the whole chain — every resident layer and then `head`.
    /// Asynchronous throughout: no allocation, no synchronization, no host
    /// round trip, so this is both the eager body and what the capture
    /// records.
    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError>;

    /// Rewind every cache to empty. The weights, the arena and any captured
    /// chain stay: none of them depends on the cache contents. The contract
    /// is the load's: every state a call writes and a later call reads before
    /// writing it is back where the load left it, so the next prompt writes
    /// the bits it writes in a fresh process ([`GpuModel::reset`]).
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError>;

    /// What a reset does once [`ChainBody::reset`] has returned `Ok`: the caches are empty and
    /// the model stands at 0, and this work may still fail without making the reset a half one
    /// (the K/V give-back, which restores the experts the ended sequence demoted).
    /// `parked_keep` is the sum of plan-reserved unbacked K/V floor bytes across any parked
    /// slots ([`Slots::parked_unbacked_floor`]) so restoring experts on this slot's reset never
    /// spends another parked slot's unbacked floor room. [`GpuModel::reset`] runs it before it
    /// lifts a refusal's poison, as the tier that is poisoned holds the restore for the next
    /// reset, then completes the model's own reset whatever this returned and returns its error
    /// last. `Ok` by default.
    fn reset_tail(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        let _ = (gpu, parked_keep);
        Ok(())
    }

    /// Give back at least `want` device bytes of elastic expert stacks so a
    /// non-K/V card allocation at `site` (a lazy CUDA graph instantiation, an
    /// output head, or the best-logits readback buffer) can fit after K/V rooms
    /// filled the card. Returns `Ok(false)` on a body with no elastic residency
    /// machine; `Ok(true)` once expert bytes were freed and tallied.
    fn free_card_room(&mut self, _site: &'static str, _want: u64) -> Result<bool, GpuError> {
        Ok(false)
    }

    /// The rms epsilon the output head normalizes with, read from the file at
    /// load by this body's plan.
    fn head_eps(&self) -> f32;

    /// What stands between the output head's input and its projection: the
    /// final RMS norm unless the body's own last launch is the final norm.
    fn head_norm(&self) -> HeadNorm {
        HeadNorm::Rms
    }

    /// The output head's host side, once, when the plan this load opened leaves the head on the
    /// host (no stage card carries it, [`HeadSite::Host`]): the model then builds its one head
    /// from it ([`Head::host`]) where a card head would be, and a body that returns `None` there
    /// is refused by name at the load. `None` (the default) for a body whose card carries the
    /// head, and for a stage card that ends no pipeline.
    fn take_host_head(&mut self) -> Option<HostHead> {
        None
    }

    /// Device bytes this body holds resident: caches, arena, step module.
    fn resident_bytes(&self) -> usize;

    /// The model layers this load carries, in order: its cache slot `i` is
    /// layer `layers().start + i`.
    fn layers(&self) -> Range<usize>;

    /// The host service of this load, `None` when the chain holds no host
    /// work: what a replay is served by and a failed step's refusal is named
    /// from.
    fn host(&mut self) -> Option<&mut Self::Host>;
}

/// A body whose chain holds host work: a host tier computes part of the
/// captured step, and a replay of the chain is served on the calling thread
/// beside its launch ([`GpuModel::step`], [`GpuModel::step_ahead`],
/// [`GpuModel::step_rows`], [`GpuModel::step_slots`]): under the launch call where the card has a
/// launch thread ([`launcher::Launcher`]), behind it otherwise.
pub trait HostServed {
    /// Serve the host's share of the chain `chain` a graph replay just
    /// submitted, in chain order, before anything else waits on the stream:
    /// [`Chain::Step`] for the one-token step, [`Rows::CHAIN`] for a
    /// multi-row pass, [`SlotRows::chain_of`] for a pass of several slots.
    fn serve_captured(&mut self, chain: Chain) -> Result<(), GpuError>;

    /// Whether a replay of `chain` brings the host a service, which a launch on a thread of its own
    /// ([`launcher::Launcher`]) does not hold back. The default has none: its replays are launched on the thread that
    /// serves them.
    fn serves(&self, chain: Chain) -> bool {
        let _ = chain;
        false
    }

    /// Take the word a failed launch on a thread of its own raises ([`launcher::Launcher::failed`]), for the waits of
    /// the services it leaves without a go. A body whose [`HostServed::serves`] answers keeps it.
    fn watch_launch(&mut self, failed: &Arc<AtomicBool>) {
        let _ = failed;
    }

    /// The refusal that failed the step's host service, once
    /// ([`crate::hybrid::Hybrid::take_step_refusal`]): what the step's
    /// failure is named from after the stream has drained.
    fn take_host_refusal(&mut self) -> Option<Refusal>;

    /// Lift the host tier's refusal poison
    /// ([`crate::host::HostTier::lift_refusal`]) on `stream`, which
    /// [`GpuModel::reset`] calls once every slot a refused call ran on has
    /// been reset. A body whose tier lifts a refusal in its own
    /// [`ChainBody::reset`] ([`crate::host::HostTier::reset`], the whole
    /// of it) needs nothing here; a body that only settles its tier on a
    /// reset forwards to its tier.
    fn lift_refusal(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        let _ = stream;
        Ok(())
    }

    /// The refusal the host tier is poisoned by now
    /// ([`crate::host::HostTier::refusal_poison`]): what
    /// [`GpuModel::reset`] asks of a tier refusal the model never recorded,
    /// to poison every slot by. The default is none: a body whose tier
    /// names its refusals in its own [`ChainBody::reset`]
    /// ([`crate::host::HostTier::reset`]) records none for the model.
    fn refusal_poison(&self) -> Option<Refusal> {
        None
    }

    /// What a placed load did to the plan's host set — populated, locked —
    /// held by the host tier for its lifetime ([`GpuModel::load_placed`]);
    /// `None` on any other load.
    fn host_residency(&self) -> Option<&HostResidency>;

    /// `e` with what the host tier's residency machine holds now when it is
    /// a [`GpuError::Stalled`] ([`crate::host::HostTier::noted`]): a body
    /// with a machine forwards to its tier; the default leaves `e` as it is.
    fn noted(&self, e: GpuError) -> GpuError {
        e
    }

    /// The residency boundary at `at` on the engine stream `stream`
    /// ([`crate::host::HostTier::swap_at`]): the flips live there land and
    /// the next ones are issued. Before a launch ([`BoundaryAt::Launch`]) it
    /// takes the boundary made ahead of that pass when there is one, else
    /// makes it; ahead ([`BoundaryAt::Ahead`]) it makes the next pass's
    /// boundary under the rest of the pass before it
    /// ([`crate::host::swap::SwapMachine::boundary_ahead`]). A body with no
    /// residency machine does nothing, the load's slot map for the model's
    /// life.
    ///
    /// The contract a body with a machine relies on: every launch that
    /// reads the slot map has one boundary before it, taken or made at
    /// `Launch` after the chain it launches is known to exist; and every
    /// boundary runs after the last launched pass's host service has
    /// returned, so every host word the engine stream's enqueued work waits
    /// on is written, and after that pass's kept rows
    /// ([`HostServed::keep_rows`]). The callers: `launch_around` (every
    /// replay), and through [`GpuModel::pass_boundary`] an eager step or
    /// pass (`GpuModel::run_tokens`, `GpuModel::run_pass`, a pass of
    /// several slots) and a prompt call, whose caller makes one before it
    /// and none inside it — all at `Launch`; and at `Ahead` the passes whose
    /// kept rows are known before their readback, after those kept rows:
    /// each step of `GpuModel::run_tokens` and a pass of several slots
    /// ([`GpuModel::step_slots`]); and a drafted round's, under its draft
    /// ([`GpuModel::boundary_under_draft`]).
    fn at_boundary(&mut self, stream: &CudaStream, at: BoundaryAt) -> Result<(), GpuError> {
        let _ = (stream, at);
        Ok(())
    }

    /// Whether the next pass's boundary can be made ahead of its launch now
    /// ([`crate::host::HostTier::boundary_due`]). `false` for a body with no
    /// residency machine.
    fn boundary_due(&self) -> bool {
        false
    }

    /// The pass the last boundary opened, a `kind`, keeps `kept` rows: a
    /// step its one row, a verify its accepted rows, a drafted slots pass
    /// each slot's accepted rows, a prompt call none. The
    /// caller that knows the pass's outcome says so before the next
    /// boundary, which refuses a pass with no kept rows by name; rows kept
    /// with no pass open are refused here, the write side of that refusal. A
    /// body with no machine ignores it.
    fn keep_rows(
        &mut self,
        kept: runtime::swaprule::KeptRows,
        kind: crate::host::PassKind,
    ) -> Result<(), GpuError> {
        let _ = (kept, kind);
        Ok(())
    }

    /// The residency back to its seed at a quiet boundary, on `stream`
    /// ([`crate::host::swap::SwapMachine::reset`]); `None` for a body with no
    /// machine.
    fn residency_reset(
        &mut self,
        stream: &CudaStream,
    ) -> Result<Option<crate::host::swap::ResetReport>, GpuError> {
        let _ = stream;
        Ok(None)
    }

    /// The residency to a new seed at a quiet boundary, on `stream`
    /// ([`crate::host::swap::SwapMachine::reseed`]); `None` for a body with
    /// no machine.
    fn residency_reseed(
        &mut self,
        stream: &CudaStream,
        order: &[&[u32]],
    ) -> Result<Option<crate::host::swap::ResetReport>, GpuError> {
        let _ = (stream, order);
        Ok(None)
    }

    /// The residency machine's rule; `None` for a body with no machine.
    fn residency_rule(&self) -> Option<&runtime::swaprule::SwapRule> {
        None
    }

    /// Stop the residency machine before anything of the model is freed
    /// ([`crate::host::HostTier::stop_swap`]): the model's drop calls it
    /// first. A body with no machine does nothing.
    fn stop_residency(&mut self) {}

    /// End the load on every expert tier's node
    /// ([`crate::host::HostTier::close_nodes`]), freeing nothing in this
    /// process. A body whose tier runs on no node does nothing.
    fn close_nodes(&mut self) -> Result<(), GpuError> {
        Ok(())
    }

    /// Start the residency machine the load prepared
    /// ([`crate::host::HostTier::start_swap`]), once the body's pieces are
    /// sized: the machine empties each layer's spare slots, so every piece
    /// that sizes itself from the map's capacity is made first. Load-time
    /// only. A body with no machine does nothing.
    fn start_residency(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let _ = gpu;
        Ok(())
    }
}

/// The host service of a body whose chain runs on the card alone: no value
/// of it exists, so its [`ChainBody::host`] is always `None`.
pub enum NoHost {}

impl HostServed for NoHost {
    fn serve_captured(&mut self, _chain: Chain) -> Result<(), GpuError> {
        match *self {}
    }

    fn take_host_refusal(&mut self) -> Option<Refusal> {
        match *self {}
    }

    fn host_residency(&self) -> Option<&HostResidency> {
        match *self {}
    }
}

/// The most rows a pass of several slots binds, and the captured verify of a
/// body whose kernels take a row at a time.
pub const MAX_PASS_ROWS: usize = 8;

/// The most rows one captured chain runs: the size of the graph cache, and
/// the bound on every body's [`Rows::MAX_ROWS`]. A body goes past
/// [`MAX_PASS_ROWS`] when its verify reads each weight once for that many rows.
pub const MAX_CHAIN_ROWS: usize = 16;

const _: () = assert!(MAX_CHAIN_ROWS == runtime::CHAIN_ROWS);

/// How a pass of [`Rows`] lays its rows over output heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowHeads {
    /// A head of one row a row: row `r` into head `r`, row 0's the step's.
    PerRow,
    /// One head of `m` rows for the whole pass: the lm_head read once for
    /// every row, each row's logits and token bit for bit its one-row
    /// head's (`Head`'s rows are independent).
    One,
}

/// A body that runs several consecutive positions as one pass of `m` rows,
/// bit for bit `m` one-token steps in turn — what a verify of drafted tokens
/// runs.
pub trait Rows: ChainBody {
    /// The most rows one pass takes, 2 to [`MAX_CHAIN_ROWS`]. A pass of more
    /// rows does not compile ([`GpuModel::step_rows`]).
    const MAX_ROWS: usize;

    /// How the pass lays its rows over the chain, as a host tier serves a
    /// replay of it ([`HostServed::serve_captured`]).
    const CHAIN: Chain;

    /// How the pass lays its rows over output heads.
    const HEADS: RowHeads = RowHeads::PerRow;

    /// The most rows a verify window the runtime may name holds (`runtime::Verify::WINDOW_ROWS` of a
    /// session on this body, so the widest draft that fits it): [`Rows::MAX_ROWS`] unless the body
    /// walks a wide window too ([`WideRows`]), whose rows it then is. The windows past
    /// [`Rows::MAX_ROWS`] run as [`Rows::verify_wide`]; no captured pass is built for them.
    const WINDOW_ROWS: usize = Self::MAX_ROWS;

    /// A window of more than [`Rows::MAX_ROWS`] rows and at most [`Rows::WINDOW_ROWS`] from the
    /// model's position: each row's greedy next token, the model standing `tokens.len()`
    /// positions on. A body that walks no wide window ([`WideRows`]) refuses it by name, and the
    /// runtime's window never asks one of it (its [`Rows::WINDOW_ROWS`] is [`Rows::MAX_ROWS`]).
    fn verify_wide(model: &mut GpuModel<Self>, tokens: &[u32]) -> Result<Vec<u32>, GpuError>
    where
        Self: Sized,
    {
        let _ = model;
        Err(GpuError::shape(
            "Rows::verify_wide",
            format!(
                "a wide verify of {} rows on a body that walks none (Rows::MAX_ROWS {})",
                tokens.len(),
                Self::MAX_ROWS
            ),
        ))
    }

    /// The chain a replay of the pass of `m` rows is served as: [`Rows::CHAIN`]
    /// unless the body's chain depends on the rows.
    fn chain_of(m: usize) -> Chain {
        let _ = m;
        Self::CHAIN
    }

    /// The pass's host half: the steps of `tokens[r]` at `pos + r`, planned
    /// in turn and written into the buffers the captured pass reads.
    /// `tokens` holds 2 to [`Rows::MAX_ROWS`] ids. Never inside a capture.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError>;

    /// Enqueue the pass the last [`Rows::plan_rows`] planned, through every
    /// resident layer and row `r` into `heads[r]`, one head a row — or, for
    /// [`RowHeads::One`], every row into `heads[0]`, a head of the pass's
    /// rows. Asynchronous as [`ChainBody::enqueue_chain`] is.
    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError>;
}

/// A body that can verify a window of more rows than the captured chain's [`MAX_PASS_ROWS`]: the
/// window walked as one eager prompt pass, whose head reads every row in groups of the pass's head.
/// A row's argmax is the row the same call keeps through the prompt pass, bit for bit, whatever the
/// window's width and where it starts; it is not the one-token step's row (the pass's kernels sum in
/// another order), so a wide verify is its own greedy path and its entry is named for it
/// ([`GpuModel::step_wide`]). The body lays its rows as one head ([`Rows::HEADS`] is
/// [`RowHeads::One`]).
pub trait WideRows: Rows {
    /// The most rows a wide window holds, more than [`MAX_PASS_ROWS`]. A load takes a window of
    /// fewer when its state cannot take that many positions back.
    const WIDE_ROWS: usize;

    /// Walk `tokens` (more than [`MAX_PASS_ROWS`] ids, at most [`WideRows::WIDE_ROWS`]) from
    /// position `pos` as one prompt pass over the body's every layer, then `head` (the model's head
    /// of [`MAX_PASS_ROWS`] rows) over the rows in groups of its rows, and return each row's
    /// argmax in row order. The body stands `tokens.len()` positions on and its written end moves
    /// as a pass moves it, so a rollback after it is the pass's. Refused by name, before any
    /// launch, a window this load's state cannot take back, forced picks and armed taps, a
    /// position the body does not stand at.
    fn walk_wide(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        head: &mut Head,
        tokens: &[u32],
        pos: u32,
    ) -> Result<Vec<u32>, GpuError>;
}

/// A body that can take positions back.
pub trait Rollback: ChainBody {
    /// Whether the body knows the position its stores stand at, so a take back to the position the
    /// model stands at can be asked of it: nothing where the two agree, and the stores put back
    /// where a call that failed part-way left them elsewhere. `false`: the body would look for a
    /// checkpoint there and refuse a sound model.
    const KNOWS_POS: bool = true;

    /// Take back the positions from `pos` on, so the next step runs at `pos`.
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError>;

    /// [`Rollback::rollback`] with the card at hand, for a body whose take
    /// back enqueues work on the engine stream; what [`GpuModel::rollback`]
    /// calls.
    fn rollback_on(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError> {
        let _ = gpu;
        self.rollback(pos)
    }
}

/// A body that can stand at a synthetic depth.
pub trait Instrumented: ChainBody {
    /// Fill the first `rows` cache rows of every resident layer with the
    /// body's own synthetic pattern — the state a prompt of `rows` tokens
    /// leaves behind, without decoding one. An instrument: the rows are not
    /// what the model would have written.
    fn seed_depth(&mut self, gpu: &Gpu, rows: usize) -> Result<(), GpuError>;
}

/// A body whose chain carries the node-price probe's arms.
pub trait Probed: ChainBody {
    /// Arm (or disarm) the node-price probe on this body's arena, and drop
    /// whatever the body captured itself. The skeleton drops its own
    /// captures.
    fn set_probe(&mut self, probe: StepProbe) -> Result<(), GpuError>;
}

/// What a binary or a gate drives, once per token — the surface that does not
/// name an architecture. Static dispatch only: it exists so `generate` and the
/// gate harnesses can be written once over `impl Engine`, not for virtual
/// calls.
pub trait Engine {
    fn step(&mut self, tokens: &[u32]) -> Result<u32, GpuError>;
    fn reset(&mut self) -> Result<(), GpuError>;
    fn seed_depth(&mut self, rows: usize) -> Result<(), GpuError>;
    fn pos(&self) -> u32;
    fn resident_bytes(&self) -> usize;
    fn arch(&self) -> Arch;
}

/// How [`GpuModel::step`] submits the chain. Both modes run the same body
/// over the same resident buffers; the graph mode records it once and
/// replays, so it pays the host submit of ~700 launches only at capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepMode {
    /// Enqueue the whole body per token.
    Eager,
    /// Capture the body on first use, then replay it per token.
    Graph,
}

/// What a [`GpuModel::step_ahead`] did besides answering.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepAhead {
    /// The token fed was the answer whose step the call before launched:
    /// that step was read back and nothing was fed.
    pub took: bool,
    /// The answer's step was launched before the answer was read back: the
    /// model stands past the answer.
    pub launched: bool,
}

// ------------------------------------------------------------ graph cache

/// The captured chains, one per key: the rows the chain runs — 1 for the
/// one-token step, `m` for a pass of [`Rows`]. Nothing else keys a capture:
/// a chain reads every per-call value (position, live key count, a row's
/// lane) from device buffers refreshed before the replay, so one capture
/// serves every call of its shape.
struct Graphs([Option<Graph>; MAX_CHAIN_ROWS]);

impl Graphs {
    fn new() -> Graphs {
        Graphs([const { None }; MAX_CHAIN_ROWS])
    }

    /// The capture of `rows` rows, if one is held.
    fn get(&self, rows: usize) -> Option<&Graph> {
        self.0.get(rows.wrapping_sub(1)).and_then(Option::as_ref)
    }

    /// The slot of `rows` rows: 1 to [`MAX_CHAIN_ROWS`], else refused.
    fn slot(&mut self, rows: usize, what: &'static str) -> Result<&mut Option<Graph>, GpuError> {
        self.0.get_mut(rows.wrapping_sub(1)).ok_or_else(|| {
            GpuError::shape(
                what,
                format!("a chain of {rows} rows; the cache keys 1 to {MAX_CHAIN_ROWS}"),
            )
        })
    }

    fn any(&self) -> bool {
        self.0.iter().any(Option::is_some)
    }

    fn clear(&mut self) {
        self.0 = [const { None }; MAX_CHAIN_ROWS];
    }
}

/// The captures a call makes on its first use in graph mode, held back while
/// the card is full: the body walks the same launches over the same buffers
/// eager, so a chain with no capture runs all the same, bit for bit, and the
/// host submits its launches on every run instead of once.
///
/// A capture the card has no room for ends no call. It holds back every later
/// one, each of which would record its whole chain to be refused again, until
/// something gives card memory back: a slot's reset ([`GpuModel::reset`]) or
/// the captures dropped ([`GpuModel::drop_captures`]). A capture asked for by
/// name at the load ([`GpuModel::capture_step`],
/// [`GpuModel::capture_slots`]) is its caller's error as ever.
#[derive(Default)]
pub(crate) struct FirstUse {
    held_back: bool,
}

impl FirstUse {
    /// Whether a call captures its graph now.
    fn open(&self) -> bool {
        !self.held_back
    }

    /// The capture a call of `what` made on its first use, or `None` where
    /// the card is full: that call and the later ones with no capture held
    /// run eager, which a line says once.
    fn made<G>(&mut self, what: &str, made: Result<G, Unmade>) -> Result<Option<G>, GpuError> {
        match made {
            Ok(graph) => Ok(Some(graph)),
            Err(Unmade::Failed(e)) => Err(e),
            Err(Unmade::Full(e)) => {
                eprintln!(
                    "{what}: no card memory for a captured graph ({e}): a pass with none held runs eager until a slot is reset"
                );
                self.held_back = true;
                Ok(None)
            }
        }
    }

    /// No capture until card memory comes back: a slot's growth took what
    /// the captures held.
    fn hold_back(&mut self) {
        self.held_back = true;
    }

    /// Card memory may have come back: the next call without a capture tries
    /// one again.
    fn lift(&mut self) {
        self.held_back = false;
    }
}

/// Why a non-K/V card allocation was not made ([`try_card_room`]).
#[derive(Debug)]
pub(crate) enum Unmade {
    /// The card has no room, whatever the body's residency machine gave back.
    Full(GpuError),
    /// Any other failure.
    Failed(GpuError),
}

impl From<GpuError> for Unmade {
    fn from(e: GpuError) -> Unmade {
        Unmade::Failed(e)
    }
}

impl From<Unmade> for GpuError {
    fn from(e: Unmade) -> GpuError {
        match e {
            Unmade::Full(e) | Unmade::Failed(e) => e,
        }
    }
}

// ------------------------------------------------------------------ model

/// Everything one card holds for a model, as the model's constructor hands it
/// to [`GpuModel::new`]: every piece is resident already.
pub struct Resident<B> {
    pub gpu: Gpu,
    pub weights: Weights,
    pub body: B,
    /// The output head, when the load carries it: a load of some blocks has
    /// no logits to take.
    pub head: Option<Head>,
    /// KV rows the resident caches were sized for.
    pub ctx_max: usize,
}

/// The placed load's pieces between its prelude and its body
/// ([`GpuModel::placed_pre`]).
struct PlacedPre {
    gpu: Gpu,
    weights: Weights,
    layers: Range<usize>,
    /// What this card's load does about the output head, the plan's ([`Plan::head_site`]).
    head: HeadSite,
    ctx_max: usize,
    /// The prelude's phases; the body and the head are timed after it.
    times: LoadTimes,
    /// The plan's side of the card the load opened ([`PlanCard`]).
    plan_card: PlanCard,
}

/// The wall of each phase of a placed load ([`GpuModel::load_placed`],
/// [`GpuModel::load_placed_with`]): what it spent on the card's context and
/// device modules, the weights upload, the derived weights, the plan's host
/// set, the body's build and the output head. Each is the wall of the
/// host-side call, so work a phase only enqueues (a cache's zeroing memset)
/// completes inside whichever later phase first waits on the stream. The
/// placement plan's wall is the body's loader's to stamp
/// ([`GpuModel::note_load_plan`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct LoadTimes {
    /// The inputs read and the placement plan, when the loader stamped it.
    pub plan: Option<Duration>,
    /// The card's context, its engine stream and this crate's device modules.
    pub context: Duration,
    /// The card segments' upload: the staging and the host-to-device copies.
    pub upload: Duration,
    /// The architecture's derived weights.
    pub derive: Duration,
    /// The plan's host set: its r8 source, and the populate walk and the
    /// lock when the load ran them. The walk runs on a helper beside the
    /// context, the upload and the derived weights, so this is the wall the
    /// load waited for it after them, not the walk's own (the populate's
    /// record has that).
    pub host_set: Duration,
    /// The body over the weights: the residency glue when the load runs a
    /// machine, the caches, the ring shadows, the chain pieces, the host
    /// tier, and a tier card's load when the plan hangs one under it.
    pub body: Duration,
    /// The output head, when the card carries it.
    pub head: Duration,
    /// What the upload's part source read, for a load of one.
    pub parts: Option<PartsRead>,
}

/// One resident model on one card. Everything `step` touches is allocated at
/// load, never per step. A second card is another `GpuModel` (a draft's).
///
/// Fields drop in declaration order, after the drop has stopped the engine
/// watchdog and then the body's residency machine, and a graph must be
/// destroyed while every buffer it addresses is still alive: the captured
/// chains first — the live slot's, the passes of several slots', then each
/// parked slot's ([`ParkedSlot`]: its graph cache before its sequence) —
/// then the heads, the body (which drops its own captures first, and its
/// host tier's lock over the host set before the mappings under it), the
/// weights they all address, and the card last.
pub struct GpuModel<B: ChainBody> {
    /// The captured chains, keyed by rows: the live slot's cache, exchanged
    /// with the parked slots' on a [`GpuModel::select_slot`].
    graphs: Graphs,
    /// The captured passes of several slots ([`GpuModel::step_slots`]),
    /// model-wide. Declared before `parked`, the heads and the body: a
    /// capture addresses every busy slot's stores, the heads and the
    /// body's arena ([`SlotGraphs`]).
    slot_graphs: SlotGraphs,
    /// The parked slots ([`GpuModel::add_slots`]), one entry a slot past the
    /// first. Declared after `graphs` and before the heads, the body, the
    /// weights and the card: a parked capture addresses those buffers (and
    /// its own sequence's stores, which its entry drops after the capture).
    parked: Vec<ParkedSlot<B>>,
    /// Whether a call may capture its graph on its first use ([`FirstUse`]).
    first_use: FirstUse,
    /// Row `r`'s output head: row 0's is the one-token step's, made at load
    /// when the load carries the head; rows 1 on are made by the first pass
    /// of [`Rows`] that needs them. Empty on a load without the head.
    heads: Vec<Head>,
    /// A [`RowHeads::One`] body's head of `m` rows at `m − 1`, made by the
    /// first pass of `m` rows.
    pass_heads: Vec<Option<Head>>,
    /// The rows of the last call when it was a [`RowHeads::One`] pass: its
    /// logits are that head's, and the step head's readbacks refuse. After a
    /// wide verify ([`GpuModel::step_wide`]) its rows: no head of so many
    /// stands made, and every readback refuses.
    one_pass: Option<usize>,
    /// The rows of a pass launched and not read yet ([`GpuModel::launch_rows`]).
    unread: Option<usize>,
    /// The rows of the last call when it was a pass of several slots: what
    /// [`GpuModel::slots_logits`] reads.
    slot_rows: Option<usize>,
    /// The one head's logits as [`GpuModel::slots_logits_into`] fetched them
    /// to take each row's from; its capacity is grown once and reused.
    logits_stage: Vec<f32>,
    /// The launches that read a pass's rows as their best logits, made by
    /// the first such read ([`GpuModel::pass_best_into`]).
    best: Option<Best>,
    /// The ranges of a pass of several slots' verify rows waiting for
    /// [`GpuModel::commit_slots`] ([`GpuModel::verify_slots`]).
    slots_waiting: Option<Vec<SlotRange>>,
    /// On the heap, so moving the model never moves the body's own state.
    body: Box<B>,
    weights: Weights,
    gpu: Gpu,
    /// KV rows the resident caches were sized for; `step` refuses to grow them.
    ctx_max: usize,
    mode: StepMode,
    /// The slot every later call acts on ([`GpuModel::select_slot`]): 0
    /// until a select moves it, and the live fields hold this slot's
    /// position, captures and sequence.
    selected: usize,
    /// The cache row the next `step` token lands in. Written only through
    /// [`GpuModel::stand_at`].
    pos: u32,
    /// The answer whose step the last [`GpuModel::step_ahead`] launched
    /// before reading it back, the model standing past it. Dropped by any
    /// move of the position or of the slot; a call that makes one without a
    /// readback of its own, or hands the sequence on, reads the step's fault
    /// first ([`GpuModel::settle_ahead`]).
    ahead: Option<u32>,
    /// The fault a call read back (crate::fault) and the slots it ran on:
    /// their caches and rings hold what it condemned, so every later call
    /// refuses until a `reset` of each of those slots.
    poisoned: Option<SlotFault>,
    /// The load's phases, when its load timed them ([`LoadTimes`]); `None`
    /// on a load that timed none.
    load_times: Option<LoadTimes>,
    /// The plan's side of the card a placed load opened ([`PlanCard`]),
    /// what the card-byte invariant reads against; `None` on a load by no
    /// plan of this crate's placed path.
    plan_card: Option<PlanCard>,
    /// The step and pass readbacks begun ([`GpuModel::reads`]): the stamp
    /// every residency boundary carries ([`BoundaryAt`]).
    reads: u64,
    /// The engine thread's progress words ([`crate::watchdog`]), written by
    /// the guarded calls below with relaxed stores only.
    watch: Arc<watchdog::Watch>,
    /// The watchdog thread over `watch`, from `new` to `drop`: a reset
    /// leaves it in place, and the drop stops and joins it before anything
    /// of the model is freed.
    watchdog: watchdog::Watchdog,
}

impl<B: ChainBody> Drop for GpuModel<B> {
    /// The engine watchdog stops and joins first, then the residency machine
    /// ([`HostServed::stop_residency`]): the chains, the heads and the body
    /// free card memory as they drop, and a free waits for a copy the
    /// machine left queued behind a staging word — a wait the watchdog
    /// would otherwise name.
    fn drop(&mut self) {
        self.watchdog.stop();
        if let Some(host) = self.body.host() {
            host.stop_residency();
        }
    }
}

impl<B: ChainBody> GpuModel<B> {
    /// The model over `r`, standing at position 0 in graph mode with nothing
    /// captured, and its engine watchdog started ([`crate::watchdog`]).
    pub fn new(r: Resident<B>) -> GpuModel<B> {
        let Resident {
            gpu,
            weights,
            body,
            head,
            ctx_max,
        } = r;
        let watch = Arc::new(watchdog::Watch::new());
        let watchdog = watchdog::Watchdog::start(Arc::clone(&watch));
        GpuModel {
            graphs: Graphs::new(),
            slot_graphs: SlotGraphs::new(),
            first_use: FirstUse::default(),
            parked: Vec::new(),
            heads: head.into_iter().collect(),
            pass_heads: (0..MAX_CHAIN_ROWS).map(|_| None).collect(),
            one_pass: None,
            unread: None,
            slot_rows: None,
            logits_stage: Vec::new(),
            best: None,
            slots_waiting: None,
            body: Box::new(body),
            weights,
            gpu,
            ctx_max,
            mode: StepMode::Graph,
            selected: 0,
            pos: 0,
            ahead: None,
            poisoned: None,
            load_times: None,
            plan_card: None,
            reads: 0,
            watch,
            watchdog,
        }
    }

    /// Blocks `layers` of the one-shard `file` resident on `gpu`: every
    /// tensor of that range plus the globals in its kernels' device format
    /// ([`Weights::load`]), then what `derive` makes of them, the body `body`
    /// builds over them and, when `head`, the output head
    /// ([`GpuModel::load_over`]).
    /// The geometry checks run before anything is uploaded: a cache of 0
    /// rows, a range outside the file, a file of several shards (a model of
    /// several shards loads by its placement plan, [`GpuModel::load_placed`]).
    /// Public because an architecture crate's whole-card body opens through
    /// it, as the in-crate ones do.
    pub fn load_blocks<D>(
        gpu: Gpu,
        file: &Split,
        ctx_max: usize,
        layers: Range<usize>,
        head: bool,
        derive: impl FnOnce(&CudaStream, &mut Weights) -> Result<D, GpuError>,
        body: impl FnOnce(&Gpu, &Weights, D) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        GpuModel::load_blocks_from(
            gpu,
            file,
            (CardBytes::File, &|_| None),
            ctx_max,
            layers,
            head,
            derive,
            body,
        )
    }

    /// [`GpuModel::load_blocks`] with the card's tensors read from `bytes`: the file's own, or a
    /// part source's when `file` is a checkpoint folder's header ([`CardBytes::Parts`]), each in
    /// the card format `card` gives it (the body's description, `ModelTensors::card_format`, the
    /// format the whole-fit verdict sizes) and in its type's own where `card` gives none. A folder
    /// loads the whole model, every layer and the head: a part of its layers, and a head tied to
    /// the token embedding (which its part load does not alias), are refused by name.
    #[allow(
        clippy::too_many_arguments,
        reason = "the card, the file and where its card bytes come from, the context, the layers, the head and the load's two parts (rust-quality R8)"
    )]
    pub(crate) fn load_blocks_from<D>(
        gpu: Gpu,
        file: &Split,
        (bytes, card): (CardBytes<'_>, CardOf<'_>),
        ctx_max: usize,
        layers: Range<usize>,
        head: bool,
        derive: impl FnOnce(&CudaStream, &mut Weights) -> Result<D, GpuError>,
        body: impl FnOnce(&Gpu, &Weights, D) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        let what = "GpuModel::load_blocks";
        if ctx_max == 0 {
            return Err(GpuError::shape(what, "ctx_max must be >= 1"));
        }
        let n_layers = block_count(file, what)?;
        if layers.start >= layers.end || layers.end > n_layers {
            return Err(GpuError::shape(
                what,
                format!("layer range {layers:?} outside 0..{n_layers}"),
            ));
        }
        one_shard(file, what)?;
        let weights = match bytes {
            CardBytes::File => Weights::load_as(gpu.stream(), file, layers, true, card)?,
            CardBytes::Parts(parts) => {
                refuse_partial_folder(file, &layers, n_layers, head)?;
                parts.load_whole(gpu.stream(), card)?
            }
        };
        GpuModel::load_over((gpu, weights), ctx_max, head, derive, body)
    }

    /// The load of a whole model on one card after the upload of its `weights`, by whatever reader:
    /// the weights `derive` makes of them, with the wait for those it replaced
    /// ([`Weights::derived`]), so the body's free-room readings count none of them unless that wait
    /// runs out of its bound; the body `body` builds over the set and what `derive` handed on — its
    /// caches, its m = 1 arena and its step module; and, when `head`, the output head over the same
    /// weights, normalizing as the body says. A refusal of card memory that no site named is named by its part, as a placed load's is
    /// ([`GpuModel::load_placed`]).
    pub fn load_over<D>(
        (gpu, mut weights): (Gpu, Weights),
        ctx_max: usize,
        head: bool,
        derive: impl FnOnce(&CudaStream, &mut Weights) -> Result<D, GpuError>,
        body: impl FnOnce(&Gpu, &Weights, D) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        load_progress::step(Step::Kv);
        let (body, head) = load_parts(
            "GpuModel::load_over",
            &mut weights,
            |w| w.derived(gpu.stream(), derive),
            |w, made| body(&gpu, w, made),
            |w, body: &B| {
                head.then(|| Head::of(&gpu, w, body.head_eps(), body.head_norm()))
                    .transpose()
            },
        )?;
        Ok(GpuModel::new(Resident {
            gpu,
            weights,
            body,
            head,
            ctx_max,
        }))
    }

    /// Card `card` of `plan` resident: the segments the plan puts on the
    /// card ([`Weights::load_placed`] — whole tensors, and each routed
    /// stack's card `ExpertList` of its layer), the weights `derive` files for the card's layers, and the
    /// body `body` builds over them, which keeps `file` for what the plan
    /// leaves on the host and its host tier the host set's residency; plus
    /// the output head when the card carries it. Between the uploads and the
    /// body the plan's host set is read in and locked as `host` asks
    /// ([`HostResidency::at_load`]), so that no step takes the first touch of
    /// a host expert page; `host` also says whether
    /// the card segments' file pages are released once uploaded. The caches hold the plan's `ctx_max` rows, the
    /// context its budget was made for. The card opens on the device the plan
    /// resolved it to, or by its name on a census-free plan
    /// ([`Gpu::open_card`]), never by an ordinal from outside the process. A load under adaptive
    /// residency goes through [`GpuModel::load_placed_with`], which hands the
    /// body the file as one `Arc` the machine's source shares.
    pub fn load_placed(
        file: Split,
        plan: &Plan<'_>,
        card: usize,
        host: HostCfg,
        derive: impl FnOnce(&CudaStream, &Split, Range<usize>, &mut Weights) -> Result<(), GpuError>,
        body: impl FnOnce(&Gpu, Split, &Weights, HostResidency) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        GpuModel::load_placed_bytes(file, CardBytes::File, plan, card, host, derive, body)
    }

    /// [`GpuModel::load_placed`] with the card's tensors read from `bytes`: the file's own, or a
    /// part source's when `file` is a checkpoint folder's header ([`CardBytes::Parts`]).
    pub fn load_placed_bytes(
        file: Split,
        bytes: CardBytes<'_>,
        plan: &Plan<'_>,
        card: usize,
        host: HostCfg,
        derive: impl FnOnce(&CudaStream, &Split, Range<usize>, &mut Weights) -> Result<(), GpuError>,
        body: impl FnOnce(&Gpu, Split, &Weights, HostResidency) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        let (p, residency) =
            placed_pre(&file, bytes, plan, card, host, (&[], 0), &[], None, derive)?;
        let t_body = Instant::now();
        let body = body(&p.gpu, file, &p.weights, residency)
            .map_err(|e| LoadPart::Body.oom(LOAD_PLACED, e))?;
        placed_done(p, body, t_body.elapsed())
    }

    /// [`GpuModel::load_placed`] under `residency` ([`ResidencySpec`]): the
    /// plan's host set also holds each layer's churn pool — the card's
    /// experts past the pinned ones ([`ChurnPool`]), checked before anything
    /// uploads — and the body is handed the file as one `Arc` the machine's
    /// source shares, the host set, and the [`ResidencyGlue`] that starts the
    /// machine over its slot map ([`HostServed::start_residency`], called
    /// once the body's pieces are sized) and carries its boundary calls.
    #[allow(
        clippy::too_many_arguments,
        reason = "load_placed's arguments and the residency spec (rust-quality R8)"
    )]
    pub fn load_placed_with(
        file: Split,
        plan: &Plan<'_>,
        card: usize,
        host: HostCfg,
        residency: ResidencySpec,
        derive: impl FnOnce(&CudaStream, &Split, Range<usize>, &mut Weights) -> Result<(), GpuError>,
        body: impl FnOnce(
            &Gpu,
            &Arc<Split>,
            &Weights,
            HostResidency,
            ResidencyGlue,
        ) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        GpuModel::load_placed_hosting(file, plan, card, host, residency, (&[], 0), derive, body)
    }

    /// [`GpuModel::load_placed_with`] whose host set also holds `hosted` (its
    /// runs and their file bytes, which the host need counts, and which the
    /// churn pool's check takes out of the plan's host headroom first):
    /// per entry, the experts of the plan's model tensor at that index the
    /// host tier serves though the plan places the tensor nowhere (a draft
    /// layer the body loads beside the plan's own), read in and locked with
    /// the plan's host segments as `host` asks.
    #[allow(
        clippy::too_many_arguments,
        reason = "load_placed_with's arguments and the extra host runs (rust-quality R8)"
    )]
    pub fn load_placed_hosting(
        file: Split,
        plan: &Plan<'_>,
        card: usize,
        host: HostCfg,
        residency: ResidencySpec,
        hosted: (&[(usize, ExpertList)], u64),
        derive: impl FnOnce(&CudaStream, &Split, Range<usize>, &mut Weights) -> Result<(), GpuError>,
        body: impl FnOnce(
            &Gpu,
            &Arc<Split>,
            &Weights,
            HostResidency,
            ResidencyGlue,
        ) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        GpuModel::load_placed_from(
            file,
            CardBytes::File,
            plan,
            card,
            host,
            residency,
            hosted,
            derive,
            body,
        )
    }

    /// [`GpuModel::load_placed_hosting`] with the card's tensors read from `bytes`: the file's
    /// own, or a part source's when `file` is a checkpoint folder's header
    /// ([`CardBytes::Parts`]).
    #[allow(
        clippy::too_many_arguments,
        reason = "load_placed_hosting's arguments and where the card's bytes come from (rust-quality R8)"
    )]
    pub fn load_placed_from(
        file: Split,
        bytes: CardBytes<'_>,
        plan: &Plan<'_>,
        card: usize,
        host: HostCfg,
        residency: ResidencySpec,
        hosted: (&[(usize, ExpertList)], u64),
        derive: impl FnOnce(&CudaStream, &Split, Range<usize>, &mut Weights) -> Result<(), GpuError>,
        body: impl FnOnce(
            &Gpu,
            &Arc<Split>,
            &Weights,
            HostResidency,
            ResidencyGlue,
        ) -> Result<B, GpuError>,
    ) -> Result<GpuModel<B>, GpuError> {
        const WHAT: &str = "GpuModel::load_placed_with";
        let churn = match residency.lever {
            Residency::Off => None,
            Residency::Mid { pinned, .. } => {
                Some(ChurnPool::of(plan, card, pinned).map_err(|e| GpuError::plan(WHAT, e))?)
            }
        };
        // The host set holds `hosted` beside the plan's own segments, out of
        // the same headroom a hosted pool must fit; a pool the set only
        // knows takes none of it.
        if let Some(p) = &churn {
            match residency.pool {
                ChurnHosting::Hosted => p.check_beside(plan, hosted.1),
                ChurnHosting::Unhosted => p.check_known_beside(plan, hosted.1),
            }
            .map_err(|e| GpuError::plan(WHAT, e))?;
        }
        let runs = churn.as_ref().map_or(&[][..], |p| p.runs.as_slice());
        let (pool, known) = match residency.pool {
            ChurnHosting::Hosted => ((runs, churn.as_ref().map_or(0, |p| p.bytes)), &[][..]),
            ChurnHosting::Unhosted => ((&[][..], 0), runs),
        };
        let joined: Vec<(usize, ExpertList)>;
        let extra = if hosted.0.is_empty() {
            pool
        } else {
            joined = pool.0.iter().chain(hosted.0).cloned().collect();
            (&joined[..], pool.1 + hosted.1)
        };
        let file = Arc::new(file);
        // Under a residency machine, the card's routed stacks the file's blocks fill are rooms
        // (`StackRoom`), so a released tail gives its pages back; a load whose card bytes come
        // from a part source keeps plain buffers unless its family lends slots to a bulk prompt
        // ([`FileStacks::part_rooms`]).
        // An elastic load's stacks are reserved for their layer's capacity, the plan's rows
        // backed and the rest left for the machine's fill.
        let roomed = matches!(bytes, CardBytes::File) || residency.stacks.part_rooms();
        let rooms = match &residency.lever {
            Residency::Mid { .. } if roomed => plan.machine.cards.get(card).map(|spec| {
                let mut names = BTreeSet::new();
                let mut capacity = BTreeMap::new();
                for l in spec.layers.clone() {
                    for name in residency.stacks.room_names(l) {
                        if let Some(c) = residency.stacks.capacity(l) {
                            capacity.insert(name.clone(), c);
                        }
                        names.insert(name);
                    }
                }
                (names, capacity)
            }),
            _ => None,
        };
        let (p, set) = placed_pre(&file, bytes, plan, card, host, extra, known, rooms, derive)?;
        let t_body = Instant::now();
        let glue = match residency.lever {
            Residency::Off => ResidencyGlue::off(),
            lever @ Residency::Mid { .. } => {
                let (params, pinned) = lever
                    .params(residency.delay)
                    .ok_or_else(|| GpuError::shape(WHAT, "a residency machine with no rule"))?;
                let source = FileSwap::new(
                    plan,
                    p.layers.clone(),
                    Arc::clone(&file),
                    host.r8,
                    set.set().clone(),
                    set.populated().is_some(),
                    &p.weights,
                    residency.stacks.as_ref(),
                    p.gpu.context(),
                )?;
                ResidencyGlue::new(
                    source,
                    MachineCfg {
                        params,
                        pinned: vec![
                            pinned;
                            residency.stacks.map_layers().unwrap_or(p.layers.len())
                        ],
                        top_k: residency.top_k,
                        max_rows: residency.max_rows,
                        unrouted: residency.stacks.unrouted(),
                        deadline: residency.deadline,
                        lend: bloomery_levers::node_lend().map_err(|e| GpuError::plan(WHAT, e))?,
                    },
                )
            }
        };
        let body = body(&p.gpu, &file, &p.weights, set, glue)
            .map_err(|e| LoadPart::Body.oom(LOAD_PLACED, e))?;
        placed_done(p, body, t_body.elapsed())
    }

    /// What the load did to the plan's host set — populated, locked — on a
    /// placed load ([`GpuModel::load_placed`]), as the body's host tier holds
    /// it ([`HostServed::host_residency`]); `None` on any other.
    pub fn host_residency(&mut self) -> Option<&HostResidency> {
        self.body
            .host()
            .map(|h| &*h)
            .and_then(HostServed::host_residency)
    }

    /// The load's phases, when its load timed them ([`LoadTimes`]); `None`
    /// on a load that timed none.
    #[must_use]
    pub fn load_times(&self) -> Option<&LoadTimes> {
        self.load_times.as_ref()
    }

    /// Stamp the placement plan's wall `plan` into the load's phases,
    /// overwriting one already stamped. A load that timed no phases drops
    /// it: a blocks load has no phases to add it to.
    pub fn note_load_plan(&mut self, plan: Duration) {
        if let Some(times) = &mut self.load_times {
            times.plan = Some(plan);
        }
    }

    /// The card this model runs on.
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The plan's side of the card a placed load opened ([`PlanCard`]);
    /// `None` on a load by no plan of the placed path.
    #[must_use]
    pub fn plan_card(&self) -> Option<&PlanCard> {
        self.plan_card.as_ref()
    }

    /// `bytes` more in the plan's side of this model's card, as reserves: what
    /// a body planned beside the target's totals and then loaded on the same
    /// card (an MTP draft's card bytes and arena). Refused by name on a load by
    /// no plan of the placed path, which has no count to grow.
    pub fn grow_plan_reserve(&mut self, bytes: u64) -> Result<(), GpuError> {
        let on = self.plan_card.as_mut().ok_or_else(|| {
            GpuError::shape(
                "GpuModel::grow_plan_reserve",
                "a load by no plan of the placed path has no card count to grow",
            )
        })?;
        on.totals.grow_reserve(bytes);
        Ok(())
    }

    /// The card-byte invariant's reading of this model's card at `phase`
    /// ([`card_reading`]); `None` on a load by no plan of the placed path.
    pub fn card_reading(&self, phase: CardPhase) -> Result<Option<CardReading>, GpuError> {
        self.plan_card
            .as_ref()
            .map(|on| card_reading(&self.gpu, on, phase))
            .transpose()
    }

    /// The card's free bytes now, as the card-byte invariant reads them
    /// ([`crate::card_bytes::card_free`]); `None` on a load by no plan of the
    /// placed path or a card it does not measure.
    pub fn card_free(&self) -> Result<Option<u64>, GpuError> {
        match &self.plan_card {
            Some(on) => crate::card_bytes::card_free(&self.gpu, on),
            None => Ok(None),
        }
    }

    /// The model's resident weights.
    pub fn weights(&self) -> &Weights {
        &self.weights
    }

    /// The model layers this load carries ([`ChainBody::layers`]).
    pub fn layers(&self) -> Range<usize> {
        self.body.layers()
    }

    /// The positions the resident caches were sized for: the most a
    /// sequence holds.
    pub fn ctx_max(&self) -> usize {
        self.ctx_max
    }

    /// Device bytes of everything this model holds resident: the weights and
    /// the body, plus the heads' scratch — a multi-row pass's heads once one
    /// has run — and every parked slot's sequence
    /// ([`GpuModel::add_slots`]).
    pub fn resident_bytes(&self) -> usize {
        self.weights.resident_bytes()
            + self.body.resident_bytes()
            + self.heads.iter().map(Head::resident_bytes).sum::<usize>()
            + self
                .pass_heads
                .iter()
                .flatten()
                .map(Head::resident_bytes)
                .sum::<usize>()
            + self.parked.iter().map(|p| p.bytes).sum::<usize>()
    }

    /// The cache row the next [`GpuModel::step`] token lands in.
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// Mark the engine thread busy in a prompt call until the returned
    /// guard drops, for the engine watchdog: a
    /// family's prompt walks the body through [`GpuModel::body_parts`], past
    /// the guarded calls, so the session that drives the prompt holds this
    /// mark. `None` while a guarded call of this model runs on this thread.
    /// A prompt parts the drafted rounds around it (`round_clock`).
    #[must_use]
    pub fn prompt_busy(&self) -> Option<crate::EngineBusy> {
        self.gpu.part_rounds();
        watchdog::busy(&self.watch, watchdog::PROMPT, self.reads)
    }

    /// [`GpuModel::prompt_busy`] for a drafted window, whose drafts a family
    /// launches past the guarded calls and whose verify and take-back are
    /// guarded calls inside it. The frees hold a draft asks for
    /// ([`Gpu::ask_frees_for_call`]) lasts to the guard's drop.
    #[must_use]
    pub fn window_busy(&self) -> Option<crate::EngineBusy> {
        watchdog::busy(&self.watch, watchdog::WINDOW, self.reads)
    }

    /// The engine watchdog's progress word ([`crate::watchdog`]): it moves
    /// whenever the engine thread ends a wait on the card, lands a residency
    /// boundary, finishes a token's pass inside a guarded call or ends a
    /// guarded call. A gate's instrument.
    #[must_use]
    pub fn engine_progress(&self) -> u64 {
        self.watch.progress()
    }

    /// The step and pass readbacks begun since the load — one a
    /// [`GpuModel::step`] call, one a [`GpuModel::step_rows`] pass: a
    /// residency boundary's report carries the count it ran after
    /// ([`crate::host::swap::PassReport::reads`]), so a boundary made ahead
    /// of a step's readback carries the count before it.
    #[must_use]
    pub fn reads(&self) -> u64 {
        self.reads
    }

    /// Stand at `pos`: the one write of the position.
    fn stand_at(&mut self, pos: u32) {
        self.pos = pos;
        self.ahead = None;
    }

    /// How the chain submits ([`GpuModel::set_mode`]).
    #[must_use]
    pub fn mode(&self) -> StepMode {
        self.mode
    }

    /// Choose how the chain submits. Changing the mode drops every captured
    /// chain — the parked slots' and the passes of several slots' with the
    /// live one's: a graph is a recording of this body over these buffers,
    /// and a later `Graph` run recaptures rather than replay a stale one.
    pub fn set_mode(&mut self, mode: StepMode) {
        if mode != self.mode {
            self.drop_captures();
        }
        self.mode = mode;
    }

    /// Drop every captured chain, the mode kept — the parked slots' and the
    /// passes of several slots' with the live one's: for a body change that
    /// moves what a capture recorded (the buffers its launches address), so
    /// the next `Graph` run recaptures rather than replay a stale one.
    pub(crate) fn drop_captures(&mut self) {
        self.graphs.clear();
        self.slot_graphs.clear();
        self.first_use.lift();
        for p in &mut self.parked {
            p.graphs.clear();
        }
    }

    /// Whether any chain of the selected slot is captured.
    #[must_use]
    pub fn has_capture(&self) -> bool {
        self.graphs.any()
    }

    /// Whether any chain is captured on the model: the selected slot's, a parked one's or a pass of
    /// several slots'. What a load-time change to the buffers a capture addresses asks.
    #[must_use]
    pub fn holds_capture(&self) -> bool {
        self.graphs.any() || self.slot_graphs.any() || self.parked.iter().any(|p| p.graphs.any())
    }

    /// Rewind to position 0 with empty caches — the fresh-context state for
    /// the next prompt: a prompt after it gives the tokens and logits it
    /// gives in a fresh process right after the load, bit for bit. The
    /// weights, the arena and any captured chain stay (they do not depend on
    /// the cache contents). It rewinds the selected slot's sequence
    /// ([`ChainBody::reset`] sees the live one alone); the parked slots keep
    /// their positions and stores. A poisoning fault names the slots it ran
    /// on (one for a step, every busy slot of a pass of several,
    /// [`GpuModel::step_slots`]): the reset of each takes it off that set,
    /// and the fault word and the poison clear once none is left, or at
    /// once when no other slot is parked — a one-slot model's reset clears a
    /// word whatever raised it; a reset of a slot outside the set rewinds it
    /// and leaves the fault standing, a raised word no call recorded
    /// included. A host service's refusal poisons the slots of its call the
    /// same way, and the host tier's own refusal poison is lifted with it —
    /// a reset of one slot of the set settles the tier and leaves the
    /// refusal standing, so the slots the refused call partly wrote cannot
    /// step again until each has been reset ([`HostServed::lift_refusal`]).
    /// A tier refusal the model never recorded — a service no
    /// recording owner saw, so neither its slots nor its call are known —
    /// poisons every slot at the first reset that meets it, and lifts only
    /// then. A caller that must not continue past one checks
    /// [`GpuModel::poisoned`] first.
    ///
    /// A step launched ahead and not read back yet is read first
    /// ([`GpuModel::settle_ahead`]): its fault is this reset's error, the
    /// slot poisoned by it and not rewound, and the next reset clears it.
    ///
    /// A residency machine's map stays where use has taken it
    /// ([`GpuModel::residency_reset`] is the explicit call).
    ///
    /// The sequence's reset is the first thing and it is whole: once the body's caches are empty
    /// ([`ChainBody::reset`]) the model stands at 0, whatever else the reset then fails at, so a
    /// later request never reads the position the dropped sequence stood at. A body that fails
    /// before it has emptied its caches leaves the model as it was. What the body does after
    /// ([`ChainBody::reset_tail`]) and the lift of the poison are the reset's error only: the
    /// tail's error is returned once the lift has run, and when the lift fails too, both are
    /// named. A tail that broke the residency machine leaves it broken, and every later host
    /// service refuses by name, which poisons the slots of the call that meets it as any broken
    /// machine does; the reset itself poisons nothing.
    pub fn reset(&mut self) -> Result<(), GpuError> {
        const WHAT: &str = "GpuModel::reset";
        let _busy = watchdog::busy(&self.watch, watchdog::RESET, self.reads);
        self.settle_ahead(WHAT)?;
        // The body owns its row store, so it owns what "empty" means there.
        self.body.reset(&self.gpu)?;
        // The sequence's memory past its floor may be the card's again.
        self.first_use.lift();
        // From here the sequence is gone: the position and the calls in flight go with it,
        // before anything that can fail.
        self.one_pass = None;
        self.unread = None;
        self.slot_rows = None;
        // The pass's other slots keep their waiting rows: each is refused by
        // its body until its own commit or reset.
        self.slots_waiting = None;
        self.stand_at(0);
        // Before the lift: a tier whose refusal poison is not lifted yet holds the restore.
        let parked_keep: u64 = self
            .parked
            .iter()
            .map(|p| p.seq.unbacked_floor(&self.body))
            .sum();
        let tail = self.body.reset_tail(&self.gpu, parked_keep);
        match (tail, self.lift_reset_poison()) {
            (Ok(()), lifted) => lifted,
            (Err(tail), Ok(())) => Err(tail),
            (Err(tail), Err(lift)) => Err(GpuError::protocol(
                WHAT,
                format!("{tail}; and the poison's lift after it failed too: {lift}"),
            )),
        }
    }

    /// What a reset lifts once the sequence is gone ([`GpuModel::reset`]): the fault word and the
    /// poison of this slot's sequence, and the host tier's refusal; or, with parked slots still
    /// under a poison, the poison of every slot for a tier refusal this model never recorded.
    fn lift_reset_poison(&mut self) -> Result<(), GpuError> {
        // Empty caches hold nothing a fault condemned — once every slot the
        // fault ran on is reset ([`SlotFault`]), and on a model with no
        // parked slot, whose word no other sequence can have raised.
        let selected = self.selected;
        let lifted = self
            .poisoned
            .as_mut()
            .is_some_and(|p| p.slots.lift(selected));
        if self.parked.is_empty() || lifted {
            self.gpu.clear_fault()?;
            self.poisoned = None;
            self.lift_host_refusal()?;
        } else if self.poisoned.is_none()
            && let Some(refusal) = self.host_refusal()?
        {
            // A tier refusal this model never recorded (a service that
            // reached no recording owner): the slots it ran on are unknown,
            // so every slot is poisoned until each has been reset — this
            // reset's slot has just been rewound — and no one slot's reset
            // lifts the tier.
            let mut poison = SlotFault {
                slots: SlotSet::every(self.parked.len() + 1, "GpuModel::reset")?,
                why: PoisonWhy::Refused(refusal),
            };
            poison.slots.lift(selected);
            self.poisoned = Some(poison);
        }
        Ok(())
    }

    /// Lift the host tier's refusal poison
    /// ([`HostServed::lift_refusal`]): what [`GpuModel::reset`] does once
    /// the slots a refused call ran on have all been reset. Nothing for a
    /// body whose chain holds no host work.
    fn lift_host_refusal(&mut self) -> Result<(), GpuError> {
        let GpuModel { body, gpu, .. } = self;
        match body.host() {
            Some(host) => host.lift_refusal(gpu.stream()),
            None => Ok(()),
        }
    }

    /// The refusal the host tier is poisoned by now
    /// ([`HostServed::refusal_poison`]): an unrecorded tier refusal, what a
    /// reset that meets one poisons every slot by. Nothing for a body whose
    /// chain holds no host work.
    fn host_refusal(&mut self) -> Result<Option<Refusal>, GpuError> {
        Ok(match self.body.host() {
            Some(host) => host.refusal_poison(),
            None => None,
        })
    }

    /// Time the bit-equal ways of the kernel signatures this model's
    /// resident weights reach and install the picks on its card
    /// ([`autotune::tune`], the store's entries under `build`): load-time,
    /// before any capture, so every capture reads them and none changes while
    /// the model serves. A model that holds a capture or a parked slot is
    /// refused by name, and so is a card that holds picks already.
    pub fn autotune(&self, build: &str, store: &Store) -> Result<autotune::Tuned, GpuError> {
        if self.graphs.any() || !self.parked.is_empty() {
            return Err(GpuError::protocol(
                "GpuModel::autotune",
                "the model holds a capture or a parked slot: picks come before both",
            ));
        }
        let tuned = autotune::tune(&self.gpu, &self.weights, build, store)?;
        self.gpu.q8f32().install(tuned.table())?;
        Ok(tuned)
    }

    /// Capture the whole chain — every resident layer plus the head — into
    /// one graph over the resident buffers, key 1, and return its node count.
    /// One graph, not a chain of per-layer graphs: the layers differ only in
    /// which weights and which cache they address, all of them frozen at
    /// load, and a single `cuGraphLaunch` is the whole point of the capture
    /// (a chain of 27 launches would pay 27 host submits per token).
    pub fn capture_step(&mut self) -> Result<usize, GpuError> {
        const WHAT: &str = "GpuModel::capture_step";
        let graph = self.record_step(WHAT)?;
        let nodes = graph.node_count();
        *self.graphs.slot(1, WHAT)? = Some(graph);
        Ok(nodes)
    }

    /// The one-token step recorded, not kept: [`GpuModel::capture_step`]'s
    /// capture.
    fn record_step(&mut self, what: &'static str) -> Result<Graph, Unmade> {
        let GpuModel {
            heads,
            body,
            weights,
            gpu,
            ..
        } = self;
        let head = heads.first_mut().ok_or(no_head(what))?;
        load_progress::step(Step::Graphs);
        let graph = try_card_room(
            body.as_mut(),
            what,
            "capture",
            crate::room::elastic::CARD_ROOM_ASK,
            |body| gpu.capture(|_| body.enqueue_chain(gpu, weights, head)),
        )?;
        launch_beside(gpu, body.as_mut(), Chain::Step)?;
        Ok(graph)
    }

    /// Whether the chain of `rows` rows runs as a replay: graph mode with its
    /// capture held. Every other run of it is eager ([`FirstUse`]).
    fn replays(&self, rows: usize) -> bool {
        self.mode == StepMode::Graph && self.graphs.get(rows).is_some()
    }

    /// Capture the graphs the body keeps beside the chain for the live
    /// sequence that are not captured yet ([`ChainBody::capture_seq`]: a
    /// draft layer's walks), so no call captures one on its first use; how
    /// many it captured. Load-time; graph mode only, an eager model
    /// capturing nothing.
    pub fn capture_seq(&mut self) -> Result<usize, GpuError> {
        if self.mode != StepMode::Graph {
            return Ok(0);
        }
        let GpuModel {
            body, weights, gpu, ..
        } = self;
        body.capture_seq(gpu, weights)
    }

    /// Every node of the captured whole chain, as the driver lists them —
    /// what a structure gate counts the kinds of.
    pub fn step_graph_nodes(&self) -> Result<Vec<NodeInfo>, GpuError> {
        self.graphs
            .get(1)
            .ok_or(GpuError::state(
                "GpuModel::step_graph_nodes",
                "no captured chain",
            ))?
            .nodes()
    }

    /// The most nodes on one dependency path of the captured whole chain
    /// ([`Graph::span`](crate::Graph::span)) — what a structure gate holds a
    /// body's forks to.
    pub fn step_graph_span(&self) -> Result<usize, GpuError> {
        self.graphs
            .get(1)
            .ok_or(GpuError::state(
                "GpuModel::step_graph_span",
                "no captured chain",
            ))?
            .span()
    }

    /// Which of [`GpuModel::step_graph_nodes`] wait for which: where a body's
    /// fork runs a launch beside the chain, and what waits for it.
    pub fn step_graph_waits(&self) -> Result<Waits, GpuError> {
        self.graphs
            .get(1)
            .ok_or(GpuError::state(
                "GpuModel::step_graph_waits",
                "no captured chain",
            ))?
            .waits()
    }

    /// Enqueue the whole chain eagerly on the engine stream. Pure enqueues —
    /// the same body [`GpuModel::capture_step`] records.
    fn enqueue_chain_step(&mut self) -> Result<(), GpuError> {
        let GpuModel {
            heads,
            body,
            weights,
            gpu,
            ..
        } = self;
        let head = heads.first_mut().ok_or(no_head("GpuModel::step"))?;
        body.enqueue_chain(gpu, weights, head)
    }

    /// Feed `tokens` through the chain one position at a time and return the
    /// argmax of the LAST one — the greedy next token. Each token gets its
    /// own parameter refresh (outside any capture) and one body; only the
    /// argmax readback at the end synchronizes the stream, so a prompt of P
    /// tokens is P bodies and one sync, unless the body's refresh waits for
    /// the walk before (a step whose rows arrive after its launch: one sync
    /// a token).
    ///
    /// Positions continue from wherever the model stands: a prompt then its
    /// continuation is `step(&prompt)` followed by one `step(&[tok])` per
    /// generated token. [`GpuModel::reset`] rewinds. A fault any token
    /// raised is the call's error, also when a later token then fails for
    /// another reason ([`GpuModel::note_fault`]). A model that carries the
    /// head carries every layer: each constructor that makes the head loads
    /// the whole chain.
    pub fn step(&mut self, tokens: &[u32]) -> Result<u32, GpuError> {
        let _busy = watchdog::busy(&self.watch, watchdog::STEP, self.reads);
        if tokens.is_empty() {
            return Err(GpuError::shape("GpuModel::step", "empty token slice"));
        }
        self.ready_step("GpuModel::step")?;
        self.grow(tokens.len())?;
        let token = self.run_tokens(tokens);
        self.note_fault("GpuModel::step", token)
    }

    /// The selected slot's caches backed for the next `rows` rows from where
    /// the model stands, at most to the end of its context
    /// ([`ChainBody::grow`]): the one place a slot's growth is refused as the
    /// slot's own, [`GpuError::SlotRoom`]. A step, a step ahead and a prompt
    /// call run it before anything of the call; a caller whose call launches
    /// something before the target's rows (a draft's walks) or runs several
    /// slots ([`GpuModel::grow_slots`]) runs it ahead of the whole call, whose
    /// own fits then ask nothing. A refusal inside a call stays the plain
    /// [`GpuError::NoRoom`], after which what ran is unknown.
    ///
    /// A sequence goes before the passes of several slots captured on their
    /// first use, which no plan counts: a refusal drops them, holds back new
    /// ones ([`FirstUse`]) and asks once more.
    ///
    /// The refusal passes through [`GpuModel::note_fault`] first: a fault an
    /// earlier launch raised is the error and poisons the slot, as at any
    /// other call's end.
    pub fn grow(&mut self, rows: usize) -> Result<(), GpuError> {
        const WHAT: &str = "GpuModel::grow";
        self.refuse_if_poisoned(WHAT)?;
        self.refuse_if_slots_wait(WHAT)?;
        let at = self.pos as usize;
        let rows = rows.min(self.ctx_max.saturating_sub(at));
        if rows == 0 {
            return Ok(());
        }
        let mut grown = self.body.grow(at, rows);
        if let Err(e) = &grown
            && crate::room::elastic::is_card_oom(e)
        {
            let dropped = self.slot_graphs.drop_first_use();
            if dropped > 0 {
                eprintln!(
                    "{WHAT}: slot {}: no card memory for its cache ({e}): {dropped} captured passes of several slots are dropped for it",
                    self.selected
                );
                self.first_use.hold_back();
                grown = self.body.grow(at, rows);
            }
        }
        self.note_fault(WHAT, grown).map_err(|e| match e {
            e @ GpuError::NoRoom { .. } => GpuError::SlotRoom {
                slot: self.selected,
                source: Box::new(e),
            },
            e => e,
        })
    }

    /// Have the live slot's next [`GpuModel::reset`] keep no page past what the
    /// plan reserved for the slot, and the bytes it gives back
    /// ([`ChainBody::yield_room`]). Nothing moves until that reset.
    pub fn yield_room(&mut self) -> u64 {
        self.body.yield_room()
    }

    /// The checks of a one-token step, [`GpuModel::step`]'s and
    /// [`GpuModel::step_ahead`]'s: refused by name on a poisoned model,
    /// while a pass of several slots waits for its commit and with no head;
    /// in graph mode the step captured on its first use, where the card has
    /// room for it ([`FirstUse`]).
    fn ready_step(&mut self, what: &'static str) -> Result<(), GpuError> {
        self.refuse_if_poisoned(what)?;
        self.refuse_if_slots_wait(what)?;
        if self.heads.is_empty() {
            return Err(no_head(what));
        }
        if self.mode == StepMode::Graph && self.graphs.get(1).is_none() && self.first_use.open() {
            let made = self.record_step(what);
            if let Some(graph) = self.first_use.made(what, made)? {
                *self.graphs.slot(1, what)? = Some(graph);
            }
        }
        Ok(())
    }

    /// [`GpuModel::step`]'s tokens once its checks have passed: each
    /// position's refresh and chain, its kept row and then the next pass's
    /// residency boundary made ahead ([`HostServed::at_boundary`] at
    /// [`BoundaryAt::Ahead`]: its host time runs under the rest of the
    /// step, the head's read included), then the head's readback. This, a
    /// pass of several slots ([`GpuModel::step_slots`]) and a draft that runs
    /// before its verify ([`GpuModel::boundary_under_draft`], Mistral 5's
    /// `Body::draft`) are where a boundary runs ahead of its pass. An error here can
    /// follow launches, so the caller passes it through
    /// [`GpuModel::note_fault`]; a boundary that fails leaves the model at
    /// the step's position, as a refused kept row does.
    fn run_tokens(&mut self, tokens: &[u32]) -> Result<u32, GpuError> {
        self.one_pass = None;
        self.slot_rows = None;
        for &token in tokens {
            self.launch_token(token)?;
        }
        self.reads += 1;
        self.heads
            .first()
            .ok_or(no_head("GpuModel::step"))?
            .token(&self.gpu)
    }

    /// One position of [`GpuModel::run_tokens`]: `token`'s refresh and
    /// chain at the model's position, its kept row, the next pass's boundary
    /// made ahead, and the model one position on.
    fn launch_token(&mut self, token: u32) -> Result<(), GpuError> {
        let pos = self.pos;
        self.check_pos(pos, "GpuModel::step")?;
        self.refresh_params(token, pos)?;
        let r = if self.replays(1) {
            self.replay(1, Chain::Step)
        } else {
            self.pass_boundary()
                .and_then(|()| self.enqueue_chain_step())
        };
        self.name_host_refusal(r)?;
        self.keep_rows(
            runtime::swaprule::KeptRows::prefix(1),
            crate::host::PassKind::Step,
        )?;
        self.boundary_at(BoundaryAt::Ahead { reads: self.reads })?;
        self.stand_at(pos + 1);
        watchdog::pass_done();
        Ok(())
    }

    /// [`GpuModel::step`] of one token for a caller that feeds the answer
    /// back unless its generation stops there: the step of `token` (taken as
    /// it runs when it is the answer whose step the last call launched),
    /// then, when the answer's position is below `within` (the positions the
    /// caller holds; 0 for none) and the model can (the step's capture held,
    /// the position inside the cache, a body that takes its input from the card,
    /// [`ChainBody::refresh_chained`]), the step of the answer launched
    /// before the answer is read back ([`GpuModel::launch_chained`]). When
    /// it launched, the model stands past the answer: the next `step_ahead`
    /// of it takes that step, and any other call keeps the answer fed and
    /// follows it on the stream, a call that hands the sequence on or reads
    /// nothing back reading the step's fault first
    /// ([`GpuModel::settle_ahead`]).
    pub fn step_ahead(&mut self, token: u32, within: u32) -> Result<(u32, StepAhead), GpuError> {
        const WHAT: &str = "GpuModel::step_ahead";
        let _busy = watchdog::busy(&self.watch, watchdog::STEP, self.reads);
        self.ready_step(WHAT)?;
        let r = self.run_ahead(token, within);
        self.note_fault(WHAT, r)
    }

    /// [`GpuModel::step_ahead`] once its checks have passed.
    fn run_ahead(&mut self, token: u32, within: u32) -> Result<(u32, StepAhead), GpuError> {
        const WHAT: &str = "GpuModel::step_ahead";
        let took = self.ahead.take() == Some(token);
        if !took {
            self.grow(1)?;
            self.one_pass = None;
            self.slot_rows = None;
            self.launch_token(token)?;
            self.reads += 1;
        }
        let pos = self.pos;
        if pos < within
            && self.replays(1)
            && self.check_pos(pos, WHAT).is_ok()
            && let Some(answer) = self.launch_chained(pos)?
        {
            let launched = true;
            return Ok((answer, StepAhead { took, launched }));
        }
        let head = self.heads.first().ok_or(no_head(WHAT))?;
        let launched = false;
        Ok((head.token(&self.gpu)?, StepAhead { took, launched }))
    }

    /// The step at `pos` chained behind the one just launched, in graph
    /// mode: its input from the head's argmax on the card
    /// ([`ChainBody::refresh_chained`]), the head's readback copied behind
    /// the step before ([`Head::copy_tokens`]), its replay launched, and
    /// beside that launch ([`launch_around`]) the answer read back and handed
    /// to the body ([`ChainBody::chained_token`]), then the replay's host
    /// service; its kept row and the next pass's boundary follow, and the
    /// model stands past it, marked as launched ahead. The copy and its event
    /// are on the stream ahead of the launch, so the read waits for nothing of
    /// it, and the rows the answer names arrive for a flag that the stream
    /// lowered ahead of the copy. Returns
    /// the answer, or `None` when the body stages nothing or the slot's caches
    /// have no page for the step ([`ChainBody::grow`]). Once the replay
    /// is launched the body hears of the answer on every path, a failed
    /// readback included, so the replay ends.
    fn launch_chained(&mut self, pos: u32) -> Result<Option<u32>, GpuError> {
        const WHAT: &str = "GpuModel::step_ahead";
        let GpuModel {
            graphs,
            heads,
            body,
            gpu,
            reads,
            ..
        } = self;
        let head = heads.first_mut().ok_or(no_head(WHAT))?;
        // The step before has launched and its answer is unread: a slot that cannot grow for the
        // step behind it launches none, and the next call's own growth is what is refused.
        match body.grow(pos as usize, 1) {
            Ok(()) => {}
            Err(GpuError::NoRoom { .. }) => return Ok(None),
            Err(e) => return Err(e),
        }
        if !body.refresh_chained(gpu.stream(), pos, head.token_words())? {
            return Ok(None);
        }
        head.copy_tokens(gpu)?;
        let graph = graphs
            .get(1)
            .ok_or(GpuError::state(WHAT, "no captured chain"))?;
        let (answer, served) =
            launch_around(graph, body.as_mut(), gpu, *reads, Chain::Step, |body| {
                let answer = head.copied_token();
                let named = body.chained_token(answer.as_ref().ok().copied());
                answer.and_then(|a| named.map(|()| a))
            })?;
        let answer = answer?;
        self.name_host_refusal(served)?;
        self.keep_rows(
            runtime::swaprule::KeptRows::prefix(1),
            crate::host::PassKind::Step,
        )?;
        self.boundary_at(BoundaryAt::Ahead { reads: self.reads })?;
        self.stand_at(pos + 1);
        self.reads += 1;
        self.ahead = Some(answer);
        watchdog::pass_done();
        Ok(Some(answer))
    }

    /// The fault of the step [`GpuModel::step_ahead`] launched ahead while no
    /// step has read it back: the engine stream waited for and the fault
    /// word read ([`Gpu::fault`]). A call that hands the sequence on (a
    /// save, [`GpuModel::reset`]) or moves it without a readback of its own
    /// ([`GpuModel::rollback`], [`GpuModel::select_slot`]) runs this first,
    /// so the step's fault is that call's error and poisons the slot it ran
    /// on ([`GpuModel::note_fault`]), the step no longer pending. Nothing
    /// when no step is launched ahead, so decode steps wait for nothing more;
    /// a clean word leaves the step to the next `step_ahead` of its answer.
    pub(crate) fn settle_ahead(&mut self, what: &'static str) -> Result<(), GpuError> {
        if self.ahead.is_none() {
            return Ok(());
        }
        let read = self.settle_fault(what);
        if read.is_err() {
            self.ahead = None;
        }
        read
    }

    /// The fault of what `what` enqueued on the live sequence without a readback of its own: the engine
    /// stream waited for and the fault word read ([`Gpu::fault`]), a raised one the call's error and the
    /// slot's poison ([`GpuModel::note_fault`]).
    pub(crate) fn settle_fault(&mut self, what: &'static str) -> Result<(), GpuError> {
        let read = match self.gpu.fault() {
            Ok(Some(fault)) => Err(GpuError::fault(what, fault)),
            r => r.map(drop),
        };
        self.note_fault(what, read)
    }

    /// Launch the captured chain of `rows` rows and serve the host's share
    /// of the replay as `chain` ([`launch_served`]).
    fn replay(&mut self, rows: usize, chain: Chain) -> Result<(), GpuError> {
        let GpuModel {
            graphs,
            body,
            gpu,
            reads,
            ..
        } = self;
        let graph = graphs
            .get(rows)
            .ok_or(GpuError::state("GpuModel::replay", "no captured chain"))?;
        launch_served(graph, body.as_mut(), gpu, *reads, chain)
    }

    /// The residency boundary before a pass the caller enqueues itself (a
    /// prompt call, before its first group and none inside it), and before
    /// every eager step or pass here ([`HostServed::at_boundary`] at
    /// [`BoundaryAt::Launch`]: the boundary a step made ahead of this pass
    /// taken, else made now). Nothing for a body with no host service.
    /// Refused by name first while a pass of several slots waits for its
    /// commit ([`GpuModel::refuse_if_slots_wait`]): no pass opens inside it.
    /// A body with host service holds cuda-core's frees from here to the end
    /// of the guarded call around it ([`Gpu::hold_frees_for_call`]): a
    /// caller that enqueues the pass itself holds that call open over it
    /// ([`GpuModel::prompt_busy`]), or the hold drops on this call's return.
    pub fn pass_boundary(&mut self) -> Result<(), GpuError> {
        self.refuse_if_slots_wait("GpuModel::pass_boundary")?;
        let _busy = watchdog::busy(&self.watch, watchdog::PASS_BOUNDARY, self.reads);
        if self.body.host().is_some() {
            self.gpu.hold_frees_for_call()?;
        }
        self.boundary_at(BoundaryAt::Launch { reads: self.reads })
    }

    /// The next pass's residency boundary made under a draft: called once
    /// the draft's launches are queued and before its ids are waited for, so
    /// the boundary's host time (the rule, the copies' calls) runs under the
    /// draft's card time. The verify's launch takes it, or the next pass's
    /// whatever it is when no verify follows. Nothing unless one is due
    /// ([`HostServed::boundary_due`]): the launch makes it then.
    ///
    /// The caller is the engine thread and its draft reads no seat of the
    /// target's routed experts: the map's words change on the engine stream
    /// behind the last pass, and a seat given up is written again behind that
    /// stream's place here, which orders a draft on another stream after
    /// nothing. A draft waits for its own ids whatever this returns. The
    /// frees hold the boundary's calls need lasts to the end of the guarded
    /// call around this one, as [`GpuModel::pass_boundary`]'s.
    pub fn boundary_under_draft(&mut self) -> Result<(), GpuError> {
        const WHAT: &str = "GpuModel::boundary_under_draft";
        if !self.body.host().is_some_and(|h| h.boundary_due()) {
            return Ok(());
        }
        let _busy = watchdog::busy(&self.watch, watchdog::PASS_BOUNDARY, self.reads);
        let made = self
            .gpu
            .hold_frees_for_call()
            .and_then(|()| self.boundary_at(BoundaryAt::Ahead { reads: self.reads }));
        self.note_fault(WHAT, made)
    }

    /// The host service's residency boundary at `at`; nothing for a body
    /// with no host service.
    fn boundary_at(&mut self, at: BoundaryAt) -> Result<(), GpuError> {
        let GpuModel { body, gpu, .. } = self;
        match body.host() {
            Some(host) => host.at_boundary(gpu.stream(), at),
            None => Ok(()),
        }
    }

    /// The pass the last boundary opened keeps `kept` rows
    /// ([`HostServed::keep_rows`]): what its caller, which knows the pass's
    /// outcome, says before the next pass.
    pub fn keep_rows(
        &mut self,
        kept: runtime::swaprule::KeptRows,
        kind: crate::host::PassKind,
    ) -> Result<(), GpuError> {
        match self.body.host() {
            Some(host) => host.keep_rows(kept, kind),
            None => Ok(()),
        }
    }

    /// The residency back to its seed ([`HostServed::residency_reset`]);
    /// `None` for a body with no machine. Only an explicit call does this:
    /// [`GpuModel::reset`] leaves the residency where use has taken it.
    pub fn residency_reset(&mut self) -> Result<Option<crate::host::swap::ResetReport>, GpuError> {
        let _busy = watchdog::busy(&self.watch, watchdog::RESIDENCY_RESET, self.reads);
        let GpuModel { body, gpu, .. } = self;
        match body.host() {
            Some(host) => host.residency_reset(gpu.stream()),
            None => Ok(None),
        }
    }

    /// End the load on every expert tier's node ([`HostServed::close_nodes`])
    /// and free nothing: what a server that leaves the model to the process
    /// exit calls instead of its Drop, which would close them and then free
    /// the model through the device driver. No call on the model follows.
    pub fn close_nodes(&mut self) -> Result<(), GpuError> {
        match self.body.host() {
            Some(host) => host.close_nodes(),
            None => Ok(()),
        }
    }

    /// The residency to a new seed ([`HostServed::residency_reseed`]),
    /// `order[i]` the ranking of the machine's `i`-th layer, what every later
    /// [`GpuModel::residency_reset`] returns to; `None` for a body with no
    /// machine.
    pub fn residency_reseed(
        &mut self,
        order: &[&[u32]],
    ) -> Result<Option<crate::host::swap::ResetReport>, GpuError> {
        let _busy = watchdog::busy(&self.watch, watchdog::RESIDENCY_RESET, self.reads);
        let GpuModel { body, gpu, .. } = self;
        match body.host() {
            Some(host) => host.residency_reseed(gpu.stream(), order),
            None => Ok(None),
        }
    }

    /// The residency machine's rule ([`HostServed::residency_rule`]): its
    /// layers, seed and usage counts; `None` for a body with no machine.
    pub fn residency_rule(&mut self) -> Option<&runtime::swaprule::SwapRule> {
        self.body.host().and_then(|h| h.residency_rule())
    }

    /// A step's, pass's or prompt call's result, with a host refusal named:
    /// when the body's host service refused input the card should already
    /// have refused, it released every wait of the step, so the call drains,
    /// and the fault word read on the engine stream behind it names the
    /// refusal ([`crate::hybrid::name_refusal`]): the card's fault when the
    /// card raised one at or before that layer, else the host's error. When the word holds a
    /// later layer's fault, the caller's [`GpuModel::note_fault`] returns
    /// that fault with the host's error behind it, so the call ends poisoned
    /// and still names the refusal's layer, which came first. A failed read
    /// names the refusal and the call's error beside its own. Any other
    /// result passes through. An unsettled release keeps its error: the
    /// refusal is taken and poisons the call's slots, and the stream whose
    /// waits still stand is not read.
    ///
    /// On a model that parks another slot the refusal also poisons the slots
    /// the call ran on (`slots`, [`PoisonWhy::Refused`]): the layers before
    /// the refused one had already written their in-place state, so every
    /// later call is refused by name until each of those slots has been
    /// reset, and the tier's own refusal poison is lifted only then
    /// ([`GpuModel::reset`]). A model with no parked slot keeps the load's
    /// own refusal: the tier's, lifted by the load's reset.
    pub(crate) fn name_host_refusal<T>(&mut self, r: Result<T, GpuError>) -> Result<T, GpuError> {
        let slots = SlotSet::one(self.selected);
        self.name_host_refusal_by(r, slots, |_| {})
    }

    /// [`GpuModel::name_host_refusal`] of a call that ran on `slots`, with
    /// the refusal's detail rewritten by `name` first: what a pass whose
    /// rows are not one sequence's positions adds to say whose row it was.
    fn name_host_refusal_by<T>(
        &mut self,
        r: Result<T, GpuError>,
        slots: SlotSet,
        name: impl FnOnce(&mut Refusal),
    ) -> Result<T, GpuError> {
        let (body, parked, poisoned) = (&mut self.body, &self.parked, &mut self.poisoned);
        errors::name_host_refusal(
            r,
            || {
                let mut refusal = body.host().and_then(HostServed::take_host_refusal)?;
                name(&mut refusal);
                if !parked.is_empty() && poisoned.is_none() {
                    *poisoned = Some(SlotFault {
                        slots,
                        why: PoisonWhy::Refused(refusal.clone()),
                    });
                }
                Some(refusal)
            },
            || self.gpu.fault(),
        )
    }

    /// The step head's readback after a [`RowHeads::One`] pass, whose rows
    /// that head never saw, is refused by name.
    fn refuse_one_pass(&self, what: &'static str) -> Result<(), GpuError> {
        match self.one_pass {
            Some(m) if one_head(&self.pass_heads, Some(m), m, what).is_err() => {
                Err(GpuError::shape(
                    what,
                    format!(
                        "the last call was a wide verify of {m} rows, which keeps each row's argmax \
                     id and no logits"
                    ),
                ))
            }
            Some(m) => Err(GpuError::shape(
                what,
                format!(
                    "the last call was a pass of {m} rows into one head of {m} rows; \
                     `rows_logits` (a verify) or `slots_logits` (a pass of several slots) \
                     reads its rows"
                ),
            )),
            None => Ok(()),
        }
    }

    /// Row `r` of the pass `read` describes into `row` (`n_vocab` f32): the
    /// one read of a pass's row that [`GpuModel::pass_row_into`] and
    /// [`GpuModel::slots_logits_into`] take by their body's layout.
    /// [`RowHeads::PerRow`] copies head `r` alone; [`RowHeads::One`] copies
    /// the pass's one head into the stage unless this pass's head is there
    /// already, and takes row `r` from it (`[v·m + r]`). Blocking read.
    /// Refused by name, as `what`, for a row past the pass's rows, a `row`
    /// of another length, and under [`RowHeads::One`] when the last call
    /// was not a pass of those rows.
    fn pass_row(
        &self,
        what: &'static str,
        read: &mut PassRead<'_>,
        r: usize,
        row: &mut [f32],
    ) -> Result<(), GpuError> {
        let m = read.rows;
        if r >= m {
            return Err(GpuError::shape(what, format!("row {r} of a pass of {m}")));
        }
        match read.layout {
            RowHeads::PerRow => self
                .heads
                .get(r)
                .ok_or(GpuError::state(what, "no pass of these rows has run"))?
                .logits_into_host(&self.gpu, row),
            RowHeads::One => {
                let head = one_head(&self.pass_heads, self.one_pass, m, what)?;
                let n_vocab = head.n_vocab();
                if row.len() != n_vocab {
                    return Err(GpuError::shape(
                        what,
                        format!("a row of {} f32 for {n_vocab} logits", row.len()),
                    ));
                }
                if !read.fetched {
                    read.stage.resize(m * n_vocab, 0.0);
                    head.logits_into_host(&self.gpu, read.stage)?;
                    read.fetched = true;
                } else if read.stage.len() != m * n_vocab {
                    return Err(GpuError::shape(
                        what,
                        format!(
                            "a fetched pass of {} f32 for {m} rows of {n_vocab}",
                            read.stage.len()
                        ),
                    ));
                }
                for (o, &v) in row.iter_mut().zip(read.stage.iter().skip(r).step_by(m)) {
                    *o = v;
                }
                Ok(())
            }
        }
    }

    /// Row `r` of the pass `read` describes read as its best logits into
    /// `row` ([`best::ROW_WORDS`] words, [`crate::best`]'s row): the read a
    /// pick that needs only a row's best takes, in place of
    /// [`GpuModel::pass_row`]'s whole row. [`RowHeads::PerRow`] reads head `r`
    /// alone; [`RowHeads::One`] reads every row of the pass's one head into
    /// the stage unless this pass's rows are there already, and takes row
    /// `r`'s words from it. Blocking read. Refused by name, as `what`, as
    /// [`GpuModel::pass_row`] refuses, and for a `row` of another length.
    fn pass_best(
        &mut self,
        what: &'static str,
        read: &mut PassRead<'_, u32>,
        r: usize,
        row: &mut [u32],
    ) -> Result<bool, GpuError> {
        let m = read.rows;
        if r >= m || row.len() != best::ROW_WORDS {
            return Err(GpuError::shape(
                what,
                format!(
                    "row {r} of a pass of {m} into {} words of {}",
                    row.len(),
                    best::ROW_WORDS
                ),
            ));
        }
        let reads_on_host = match read.layout {
            RowHeads::PerRow => self
                .heads
                .get(r)
                .ok_or(GpuError::state(what, "no pass of these rows has run"))?
                .reads_on_host(),
            RowHeads::One => one_head(&self.pass_heads, self.one_pass, m, what)?.reads_on_host(),
        };
        if reads_on_host {
            return Ok(false);
        }
        self.make_best(what)?;
        let launches = self.best.as_mut().expect("best initialized above");
        let at = match read.layout {
            RowHeads::PerRow => {
                let head = self
                    .heads
                    .get(r)
                    .ok_or(GpuError::state(what, "no pass of these rows has run"))?;
                read.stage.resize(best::ROW_WORDS, 0);
                launches.enqueue(&self.gpu, head.logits(), 1)?;
                launches.read(&self.gpu, 1, read.stage)?;
                0
            }
            RowHeads::One => {
                let head = one_head(&self.pass_heads, self.one_pass, m, what)?;
                if !read.fetched {
                    read.stage.resize(m * best::ROW_WORDS, 0);
                    launches.enqueue(&self.gpu, head.logits(), m)?;
                    launches.read(&self.gpu, m, read.stage)?;
                    read.fetched = true;
                }
                r * best::ROW_WORDS
            }
        };
        row.copy_from_slice(&read.stage[at..at + best::ROW_WORDS]);
        Ok(true)
    }

    /// The last single-row `step` or `prompt` logits read as its [`best::BEST`]
    /// best candidates into `row` ([`best::ROW_WORDS`] words) on the card.
    /// Returns `Ok(true)` when the card produced the list, or `Ok(false)` when
    /// the head runs on the host (where the full row already sits in RAM).
    pub fn step_best_into(&mut self, row: &mut [u32]) -> Result<bool, GpuError> {
        const WHAT: &str = "GpuModel::step_best_into";
        self.refuse_one_pass(WHAT)?;
        if row.len() != best::ROW_WORDS {
            return Err(GpuError::shape(
                WHAT,
                format!("a readback of {} words for {}", row.len(), best::ROW_WORDS),
            ));
        }
        let head = self.heads.first().ok_or(no_head(WHAT))?;
        if head.reads_on_host() {
            return Ok(false);
        }
        self.make_best(WHAT)?;
        let launches = self.best.as_mut().expect("best initialized above");
        let head = self.heads.first().ok_or(no_head(WHAT))?;
        launches.enqueue(&self.gpu, head.logits(), 1)?;
        launches.read(&self.gpu, 1, row)?;
        Ok(true)
    }

    /// The buffers the best logits of a pass's rows are read through, made on
    /// their first use, or before one by a load
    /// ([`GpuModel::ready_passes`]).
    fn make_best(&mut self, what: &'static str) -> Result<(), GpuError> {
        if self.best.is_some() {
            return Ok(());
        }
        let n_vocab = self.n_vocab()?;
        let GpuModel { body, gpu, .. } = self;
        let made = with_card_room(
            body.as_mut(),
            what,
            "best",
            crate::room::elastic::CARD_ROOM_ASK,
            |_| Best::new(gpu, n_vocab),
        )?;
        self.best = Some(made);
        Ok(())
    }

    /// The heads a pass of `m` rows laid as `layout` writes: for
    /// [`RowHeads::PerRow`] row `r`'s head for every `r < m` (row 0's is the
    /// load's, the rest made here), for [`RowHeads::One`] one head of `m`
    /// rows; each over the resident weights.
    fn make_heads(
        &mut self,
        m: usize,
        layout: RowHeads,
        what: &'static str,
    ) -> Result<(), GpuError> {
        if self.heads.is_empty() {
            return Err(no_head(what));
        }
        let GpuModel {
            heads,
            pass_heads,
            body,
            weights,
            gpu,
            ..
        } = self;
        match layout {
            RowHeads::PerRow => {
                while heads.len() < m {
                    let head = with_card_room(
                        body.as_mut(),
                        what,
                        "heads",
                        crate::room::elastic::CARD_ROOM_ASK,
                        |body| Head::with_norm(gpu, weights, body.head_eps(), 1, body.head_norm()),
                    )?;
                    head.check_planned(
                        weights,
                        body.head_norm(),
                        HeadLayout::PerRow,
                        heads.len() + 1,
                    )?;
                    heads.push(head);
                }
            }
            RowHeads::One => {
                let slot = pass_heads.get_mut(m.wrapping_sub(1)).ok_or_else(|| {
                    GpuError::shape(what, format!("a head of {m} rows (1..={MAX_CHAIN_ROWS})"))
                })?;
                if slot.is_none() {
                    let head = with_card_room(
                        body.as_mut(),
                        what,
                        "heads",
                        crate::room::elastic::CARD_ROOM_ASK,
                        |body| Head::with_norm(gpu, weights, body.head_eps(), m, body.head_norm()),
                    )?;
                    head.check_planned(weights, body.head_norm(), HeadLayout::One, m)?;
                    *slot = Some(head);
                }
            }
        }
        Ok(())
    }

    /// Refused by name while a pass of several slots' verify rows waits for
    /// its commit ([`GpuModel::verify_slots`]): a select would move a
    /// waiting slot live, and any other call would run on a sequence whose
    /// rows are not yet kept.
    pub(crate) fn refuse_if_slots_wait(&self, what: &'static str) -> Result<(), GpuError> {
        match &self.slots_waiting {
            None => Ok(()),
            Some(ranges) => Err(GpuError::shape(
                what,
                format!(
                    "a call while the pass of slots {:?} waits for its commit \
                     (GpuModel::commit_slots, or reset)",
                    ranges.iter().map(|r| r.slot).collect::<Vec<_>>()
                ),
            )),
        }
    }

    /// Plant `fault` in the card's fault word, ordered on the engine stream:
    /// the next readback carries it ([`GpuError::Fault`]), as a raised word
    /// does — a test seam for the slots harness's poison clauses
    /// (`crates/gpu-gates/src/slots_gate.rs` H5), on any load, whether or
    /// not its chain holds host work. Gate use; never on a serving path.
    pub fn plant_fault(&self, fault: Fault) -> Result<(), GpuError> {
        let word = self.gpu.fault_word();
        let mut words = vec![0u32; word.len()];
        words[0] = fault.word();
        words[crate::fault::mask_index(fault.layer)] = fault.sites;
        // SAFETY: `words` spans the fault allocation's own length, so both
        // the source and the destination ranges lie inside live host and
        // device memory of this context, and the copy is ordered on the
        // engine stream like every launch that touches the allocation
        // ([`Gpu::clear_fault`]).
        let rc = unsafe {
            cuda_core::sys::cuMemcpyHtoDAsync_v2(
                word.cu_deviceptr(),
                words.as_ptr().cast(),
                std::mem::size_of_val(&words[..]),
                self.gpu.stream().cu_stream(),
            )
        };
        crate::graph::cu(rc, "cuMemcpyHtoDAsync_v2 (fault word)")?;
        Ok(())
    }

    /// A step, or a gate/debug instrument's call, on a poisoned model is
    /// refused, naming the fault — and, once the model serves more than one
    /// slot, the slots it ran on that are not reset yet. A host service's
    /// refusal of the call's input and a commit of several slots' rows that
    /// failed partway poison the same way, naming the refusal's layer and
    /// the slot its keep failed at.
    pub(crate) fn refuse_if_poisoned(&self, what: &'static str) -> Result<(), GpuError> {
        let (slots, why) = match &self.poisoned {
            None => return Ok(()),
            Some(p) => (&p.slots, &p.why),
        };
        let (is, which) = if slots.as_slice().len() == 1 {
            ("is", "that slot")
        } else {
            ("are", "each of them")
        };
        match why {
            // The one-sequence refusal stays the load's own: no other slot
            // exists for the fault to name.
            PoisonWhy::Fault(fault) if self.parked.is_empty() => Err(GpuError::Poisoned {
                what,
                fault: *fault,
            }),
            PoisonWhy::Fault(fault) => Err(GpuError::shape(
                what,
                format!(
                    "{} {is} poisoned by an earlier device fault at {fault:#}; select {which} and \
                     reset() to clear it",
                    slots
                ),
            )),
            PoisonWhy::Refused(r) => Err(GpuError::shape(
                what,
                format!(
                    "{} {is} poisoned by the host service's refusal of layer {} ({}); select \
                     {which} and reset() to clear it",
                    slots, r.layer, r.detail
                ),
            )),
            PoisonWhy::SlotKeep { slot, error } => Err(GpuError::shape(
                what,
                format!(
                    "{} {is} poisoned by a commit of several slots' rows that failed at slot \
                     {slot}, after the keeps before it had run ({error}); select {which} and \
                     reset() to clear it",
                    slots
                ),
            )),
        }
    }

    /// Pass through the result of `what`, a call that may have launched,
    /// remembering a fault it carries: the state the faulted call wrote
    /// poisons every later call until [`GpuModel::reset`]. A fault is the
    /// call's error whatever else failed: another error is read behind
    /// ([`Gpu::fault_behind`]) unless its stream is stalled or its
    /// release unsettled. The fault prints its site mask in this
    /// body's step order. A body crate passes its own launches' results
    /// through it — a draft layer's walk poisons the model as a step does.
    pub fn note_fault<T>(
        &mut self,
        what: &'static str,
        r: Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        self.note_fault_in(what, r, SlotSet::one(self.selected))
    }

    /// [`GpuModel::note_fault`] of a call that ran on `slots`: a fault it
    /// carries poisons every one of them.
    fn note_fault_in<T>(
        &mut self,
        what: &'static str,
        r: Result<T, GpuError>,
        slots: SlotSet,
    ) -> Result<T, GpuError> {
        let mut e = match errors::note_fault(r, |e| match e {
            // The stream did not drain within the bound: the fault word's
            // read would wait it out again.
            e @ GpuError::Stalled { .. } => match self.body.host() {
                Some(h) => h.noted(e),
                None => e,
            },
            e => self.gpu.fault_behind(what, e),
        }) {
            Ok(v) => return Ok(v),
            Err(e) => e,
        };
        if let GpuError::Fault { fault, .. } = &mut e {
            *fault = fault.in_order(crate::arch::step_order::of(B::arch()));
            self.poisoned = Some(SlotFault {
                slots,
                why: PoisonWhy::Fault(*fault),
            });
        }
        Err(e)
    }

    /// The fault that poisons this model, if a step has read one back. The
    /// slot it was live on is the refusal's to name
    /// ([`GpuModel::reset`] lifts the fault on that slot alone). `None`
    /// also when the poison is a commit's half-settled keep or a host
    /// service's refusal, which name no device fault: a reader that must
    /// not continue past any poison goes through the model's own refusal
    /// instead.
    #[must_use]
    pub fn poisoned(&self) -> Option<Fault> {
        match &self.poisoned {
            Some(p) => match &p.why {
                PoisonWhy::Fault(fault) => Some(*fault),
                // A half-settled commit or a host refusal names no device
                // fault; a reader that must not continue past any poison goes
                // through the model's own refusal instead.
                PoisonWhy::Refused(_) | PoisonWhy::SlotKeep { .. } => None,
            },
            None => None,
        }
    }

    /// The head's logits of the last `step` (`n_vocab` f32). Blocking read;
    /// gate/debug use. After [`GpuModel::step_rows`] these are row 0's: the
    /// pass writes row 0 through this same head and row `r` through head `r`
    /// ([`GpuModel::rows_logits`]).
    pub fn logits(&self) -> Result<Vec<f32>, GpuError> {
        self.refuse_one_pass("GpuModel::logits")?;
        self.heads
            .first()
            .ok_or(no_head("GpuModel::logits"))?
            .logits_to_host(&self.gpu)
    }

    /// The vocabulary size: the logits a row holds.
    pub fn n_vocab(&self) -> Result<usize, GpuError> {
        Ok(self
            .heads
            .first()
            .ok_or(no_head("GpuModel::n_vocab"))?
            .n_vocab())
    }

    /// [`GpuModel::logits`] into `out` (`n_vocab` f32), for a caller that reads
    /// them every token into one buffer. Blocking read.
    pub fn logits_into(&self, out: &mut [f32]) -> Result<(), GpuError> {
        self.refuse_one_pass("GpuModel::logits_into")?;
        self.heads
            .first()
            .ok_or(no_head("GpuModel::logits_into"))?
            .logits_into_host(&self.gpu, out)
    }

    /// The head's normed rows of the last `step` or prompt call (`result_norm`, `hidden`
    /// f32 a row): the call's last position's row. Blocking read; gate/debug use.
    pub fn head_normed(&self) -> Result<Vec<f32>, GpuError> {
        self.refuse_one_pass("GpuModel::head_normed")?;
        self.heads
            .first()
            .ok_or(no_head("GpuModel::head_normed"))?
            .normed_to_host(&self.gpu)
    }

    // --------------------------------------------- what the body's own impl
    // --------------------------------------------- blocks are handed

    /// The card, the weights and the body — for the body's own instruments,
    /// in whichever crate the body lives. Never fails: a model is resident
    /// from its constructor on. The `Result` and `what` are its callers'
    /// shape.
    pub fn body_parts(
        &mut self,
        _what: &'static str,
    ) -> Result<(&Gpu, &Weights, &mut B), GpuError> {
        Ok((&self.gpu, &self.weights, &mut *self.body))
    }

    /// [`GpuModel::body_parts`] beside the head's normed rows of the last
    /// `step` or prompt call on the card ([`GpuModel::head_normed`]'s rows,
    /// not read back), for a body's launch on the engine stream that reads
    /// them where they sit. Refused as `head_normed` is, and for a head read on the host.
    pub(crate) fn body_parts_normed(
        &mut self,
        what: &'static str,
    ) -> Result<(&Gpu, &Weights, &mut B, &DeviceBuffer<f32>), GpuError> {
        self.refuse_one_pass(what)?;
        let head = self.heads.first().ok_or(no_head(what))?;
        if head.reads_on_host() {
            return Err(GpuError::shape(
                what,
                "the head is read on the host: its normed rows are not on the card",
            ));
        }
        Ok((&self.gpu, &self.weights, &mut *self.body, head.normed()))
    }

    /// The body, for an instrument that only reads it. Never fails, as
    /// [`GpuModel::body_parts`].
    pub fn body(&self, _what: &'static str) -> Result<&B, GpuError> {
        Ok(&*self.body)
    }

    /// Build the body's input for `(token, pos)` and write it to the device.
    /// Runs before an eager enqueue or a graph replay; a captured graph reads
    /// those buffers at run time, which is what lets one graph serve every
    /// position.
    pub(crate) fn refresh_params(&mut self, token: u32, pos: u32) -> Result<(), GpuError> {
        let input = self.body.decode_input(token, pos)?;
        self.body.refresh(self.gpu.stream(), &input)
    }

    /// The slot of layer `l` inside the resident range — the index of its
    /// cache and of its names in the body.
    pub(crate) fn layer_slot(&self, l: usize, what: &'static str) -> Result<usize, GpuError> {
        let layers = self.body.layers();
        if !layers.contains(&l) {
            return Err(GpuError::shape(
                what,
                format!("layer {l} is outside the resident range {layers:?}"),
            ));
        }
        Ok(l - layers.start)
    }

    /// The engine stream — what an instrument synchronizes on after driving
    /// a replay. Never fails, as [`GpuModel::body_parts`].
    pub(crate) fn stage_stream(&self) -> Result<&CudaStream, GpuError> {
        Ok(self.gpu.stream())
    }

    /// Err unless `pos` leaves room for one more row in the resident cache.
    pub(crate) fn check_pos(&self, pos: u32, what: &'static str) -> Result<(), GpuError> {
        if pos as usize + 1 > self.ctx_max {
            return Err(GpuError::shape(
                what,
                format!(
                    "pos {pos} + 1 exceeds the resident cache's {} rows",
                    self.ctx_max
                ),
            ));
        }
        Ok(())
    }

    /// Run `n` positions as one eager pass the body enqueues itself — `pass`
    /// gets the card, the weights, the body, the output head and the first
    /// position — and stand `n` positions on. When `pass` reports that it
    /// enqueued the head, return the head's token (a blocking read); a pass
    /// that does not is not read back. A fault the pass returns, the head's
    /// readback carries, or the word holds behind any other error of the pass
    /// ([`GpuModel::note_fault`]) poisons the model. So does the host
    /// service's refusal of the pass's input, named with the selected
    /// slot — the slot every prompt walk's pass runs on
    /// ([`GpuModel::name_host_refusal`]).
    ///
    /// The prompt call's fault-read contract has two named modes, and each
    /// body runs one:
    /// - **call-end read** (qwen3moe's prefill): only the call's last pass
    ///   enqueues the head, so the word is read once, behind the head at the
    ///   call's end (a call that runs no head, `CallEnd::Unread`, reads the
    ///   word itself at the end of its last pass); a fault an earlier pass
    ///   raised is named there, and the passes between it and the end ran on
    ///   the condemned state.
    /// - **group-end read** (deepseek41's prompt call): every group's pass
    ///   returns `true` only for the group that holds the call's last
    ///   position, and a group that fails is read behind at once
    ///   ([`Gpu::fault_behind`]), so a fault does not cross the failed
    ///   call; the call takes its positions back before it returns the error.
    pub fn run_rows(
        &mut self,
        n: usize,
        what: &'static str,
        pass: impl FnOnce(&Gpu, &Weights, &mut B, &mut Head, u32) -> Result<bool, GpuError>,
    ) -> Result<Option<u32>, GpuError> {
        let _busy = watchdog::busy(&self.watch, watchdog::RUN_ROWS, self.reads);
        self.refuse_if_poisoned(what)?;
        self.refuse_if_slots_wait(what)?;
        if n == 0 {
            return Err(GpuError::shape(what, "a pass needs positions"));
        }
        let (pos, n) = (self.pos, crate::launch_u32(what, "positions", n)?);
        self.check_pos(pos + n - 1, what)?;
        self.one_pass = None;
        self.slot_rows = None;
        let GpuModel {
            heads,
            body,
            weights,
            gpu,
            ..
        } = self;
        let head = heads.first_mut().ok_or(no_head(what))?;
        let token = match pass(gpu, weights, &mut **body, head, pos) {
            Ok(true) => head.token(gpu).map(Some),
            Ok(false) => Ok(None),
            Err(e) => Err(e),
        };
        let token = self.name_host_refusal(token);
        let token = self.note_fault(what, token)?;
        self.stand_at(pos + n);
        Ok(token)
    }
}

/// [`launch_around`] with nothing ahead of the host's service
/// (`GpuModel::replay`, a pass of several slots).
fn launch_served<B: ChainBody>(
    graph: &Graph,
    body: &mut B,
    gpu: &Gpu,
    reads: u64,
    chain: Chain,
) -> Result<(), GpuError> {
    launch_around(graph, body, gpu, reads, chain, |_| ())?.1
}

/// Launch `graph`, a capture of `body`'s, on the engine stream, run `ahead` on
/// the calling thread and then serve the host's share of the replay, as
/// `chain`, when the body has a host service: every replay of a body's chain
/// leaves from here. Returns what `ahead` returned and the service's outcome;
/// an error is the launch's own or of what comes before it. `ahead` is what
/// the service needs and the launch need not wait for
/// (`GpuModel::launch_chained` reads the answer of the step before there): it
/// enqueues nothing on the stream, and it runs whichever thread launches. The
/// host service's residency boundary runs first, stamped with `reads`
/// ([`HostServed::at_boundary`] at [`BoundaryAt::Launch`]): the caller has
/// looked `graph` up, so the boundary runs once the chain is known to exist.
/// Before it, cuda-core's frees are held to the guarded call's end
/// ([`Gpu::hold_frees_for_call`]): the replay's stage card waits on the
/// host's stores while this thread still launches a tier's graph.
///
/// Where the host has a service in the chain the launch call runs on the
/// card's launch thread ([`launcher::Launcher`]) and the service starts under
/// it: the host's clock then reads the hand-over as the launch and the wait
/// for the call behind the service as its own part, and the stream's mark of
/// the verify's end is recorded once the call has answered. One replay is under
/// way at a time: this returns behind both, so the next hand-over finds the
/// launch thread free.
fn launch_around<B: ChainBody, T>(
    graph: &Graph,
    body: &mut B,
    gpu: &Gpu,
    reads: u64,
    chain: Chain,
    ahead: impl FnOnce(&mut B) -> T,
) -> Result<(T, Result<(), GpuError>), GpuError> {
    if let Some(host) = body.host() {
        gpu.hold_frees_for_call()?;
        host.at_boundary(gpu.stream(), BoundaryAt::Launch { reads })?;
    }
    gpu.round_mark(Mark::Launch)?;
    let thread = match body.host() {
        Some(host) => {
            let thread = gpu.launcher().filter(|_| host.serves(chain));
            gpu.count_launch(thread.is_some());
            thread
        }
        None => None,
    };
    let serve = |body: &mut B| {
        gpu.round_read(Mark::Launched);
        let first = ahead(body);
        let served = match body.host() {
            Some(host) => host.serve_captured(chain),
            None => Ok(()),
        };
        gpu.round_read(Mark::Served);
        (first, served)
    };
    let done = match thread {
        Some(thread) => {
            let done = thread.beside(graph, || serve(body))?;
            if done.1.is_ok() {
                gpu.round_event(Mark::Launched)?;
            }
            done
        }
        None => {
            graph.launch(gpu.stream())?;
            gpu.round_event(Mark::Launched)?;
            serve(body)
        }
    };
    gpu.round_read(Mark::Answered);
    Ok(done)
}

/// Have the replays of `chain`, which `body` has just captured, launched on a thread of their own where its host serves
/// them and the calling thread, the one that steps the model, leaves such a thread a place ([`Gpu::start_launcher`]).
/// Run behind every capture: the first of a chain with a service starts the thread, and a load with none has no thread.
fn launch_beside<B: ChainBody>(gpu: &Gpu, body: &mut B, chain: Chain) -> Result<(), GpuError> {
    let Some(host) = body.host() else {
        return Ok(());
    };
    if !host.serves(chain) {
        gpu.no_service_to_launch_beside();
        return Ok(());
    }
    if let Some(thread) = gpu.start_launcher()? {
        host.watch_launch(thread.failed());
    }
    Ok(())
}

/// The pinned host memory `ctx`'s card maps ([`MappedHost::read_in_place`]:
/// write-combined on an integrated device alone) as the NVMe tier's arena
/// pages, which a pin gives the card's address of.
pub(crate) struct PinnedSource<'a>(pub(crate) &'a Arc<CudaContext>);

impl PageSource for PinnedSource<'_> {
    /// `len` bytes from the allocation's first [`DIRECT_ALIGN`]-aligned
    /// byte, which a direct fill's window starts on. `cuMemHostAlloc`
    /// promises no alignment, and a driver can hand a small allocation out of
    /// a chunk it shares with others, off a page boundary, so the allocation
    /// takes [`DIRECT_ALIGN`] bytes more.
    fn alloc(&self, len: usize) -> Result<Box<dyn ArenaPages>, GpuError> {
        let page = MappedHost::read_in_place(
            self.0,
            len + DIRECT_ALIGN,
            "cuMemHostAlloc (the NVMe tier's arena; `BLOOMERY_NVTIER_MEM=anon` takes it \
             from anonymous memory instead)",
        )?;
        let first = page.host_at(0) as usize;
        let skip = first.next_multiple_of(DIRECT_ALIGN) - first;
        Ok(Box::new(PinnedPages { page, skip, len }))
    }
}

/// One allocation of mapped host memory, its arena starting `skip` bytes in.
struct PinnedPages {
    page: MappedHost,
    skip: usize,
    len: usize,
}

impl ArenaPages for PinnedPages {
    fn base(&self) -> *mut u8 {
        self.page.host_at(self.skip)
    }

    fn bytes(&self) -> usize {
        self.len
    }

    fn device_base(&self) -> Option<u64> {
        Some(self.page.dev_at(self.skip))
    }
}

/// The arena `lever` asks for on `source`'s device: pinned pages when the
/// lever pins on a device of that integrated bit ([`NvTierMem::pinned`]), the
/// bit write-combining reads too, else anonymous.
pub(crate) fn arena_kind_of<'a>(
    source: &'a PinnedSource<'_>,
    lever: NvTierMem,
) -> Result<ArenaKind<'a>, GpuError> {
    let integrated = crate::raw_device_integrated(source.0.cu_device())?;
    Ok(if lever.pinned(integrated) {
        ArenaKind::Provided(source)
    } else {
        ArenaKind::Anon
    })
}

/// The NVMe expert tier of a paged load, the common chain's one build
/// every family's host run attaches
/// ([`HostRun::attach_tier`](crate::host::run::HostRun::attach_tier)):
/// the arena `arena` grants (the split dial's `HostTotals::nvme_arena_bytes`,
/// or what the host's reading left of it at load, [`HostResidency::arena`])
/// over `file`'s shards, read `O_DIRECT` or — the lever's fallback —
/// through the page cache, in pinned host memory `ctx`'s card maps or in
/// anonymous memory, as the lever asks of `ctx`'s device: pinned on an
/// integrated device by default ([`bloomery_levers::NvTierMem`]), its
/// victims taken as the lever's rule asks ([`bloomery_levers::NvTierEvict`]). `None`
/// on a plan that pages no routed expert or reserved no arena: the host
/// leg reads the file mapping as it stands — under an r8 pair that reads a
/// sidecar, the sidecar's mapping for the gates and ups, every id alike —
/// (a sidecar listing copies is then named on stderr, [`sidecar_unread_note`]).
/// Refused by name: an arena granted under an r8 pair that reads a sidecar —
/// the slots' bytes follow the sidecar resolution, which the tier's fills do
/// not carry yet.
pub fn nvme_tier(
    ctx: &Arc<CudaContext>,
    plan: &Plan<'_>,
    file: &Arc<Split>,
    r8: bool,
    arena: ArenaGrant,
) -> Result<Option<Arc<NvTier>>, GpuError> {
    const WHAT: &str = "GpuModel::nvme_tier";
    if plan.host.nvme_expert_bytes == 0 {
        return Ok(None);
    }
    if let Some(first) = file.shard_path(0) {
        let dirs = shard_dirs(first).map_err(|e| GpuError::plan(WHAT, e))?;
        if let Some(note) = sidecar_unread_note(
            sidecar_path(first).as_deref(),
            dirs.len(),
            plan.host.nvme_expert_bytes,
            arena.granted,
        ) {
            eprintln!("{note}");
        }
    }
    let windows_note = |direct| {
        model::placement::windows_paging_note(
            cfg!(windows),
            plan.host.nvme_expert_bytes,
            plan.host.expert_bytes,
            arena.granted,
            direct,
        )
    };
    if arena.granted == 0 {
        if let Some(note) = windows_note(false) {
            eprintln!("{note}");
        }
        return Ok(None);
    }
    let levers = bloomery_levers::nvtier_levers().map_err(|e| GpuError::plan(WHAT, e))?;
    if let Some(note) = windows_note(levers.direct) {
        eprintln!("{note}");
    }
    let pair = model::r8file::R8Pair::at_load(Arc::clone(file), r8)
        .map_err(|e| GpuError::plan(WHAT, e))?;
    if pair.source().sidecar().is_some() {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "a paged plan under an r8 pair that reads a sidecar, with an NVMe tier arena of \
                 {} B granted: the arena's slots follow the sidecar's bytes, which the tier does \
                 not fill from yet (`BLOOMERY_R8=off` reads the source: same bits; a plan with \
                 no arena reads the sidecar through its mapping)",
                arena.granted
            ),
        ));
    }
    let source = PinnedSource(ctx);
    let mem = arena_kind_of(&source, levers.mem)?;
    NvTier::of_paged(plan, file, levers.direct, arena, mem, levers.evict).map(|t| t.map(Arc::new))
}

/// The load's line for a mirror sidecar it does not read: `sidecar` lists `copies` directories
/// while the plan pages `paged` routed-expert bytes and the load granted the tier `granted` arena
/// bytes. Only the tier's arena reads the copies, so a paged plan with no arena reads the file
/// mapping and the sidecar stays unread. `None` with no sidecar directory, nothing paged, or an
/// arena granted.
fn sidecar_unread_note(
    sidecar: Option<&Path>,
    copies: usize,
    paged: u64,
    granted: u64,
) -> Option<String> {
    let sidecar = sidecar?;
    (copies > 0 && paged > 0 && granted == 0).then(|| {
        format!(
            "nvtier: {} names {copies} copies, not read: this plan pages through the file \
             mapping (arena=0); the copies are read through the tier's arena (a smaller \
             {}, or {})",
            sidecar.display(),
            bloomery_levers::HOST_ROOM,
            bloomery_levers::NVTIER_BYTES,
        )
    })
}

/// The host leg of a load on `plan`: the routed layers of `set` (the layers
/// that carry a host share, ascending, contiguous or not) built by `layers`,
/// given the NVMe tier's arena `arena` grants when the plan pages routed
/// experts and reserved one, on `ctx`'s card ([`nvme_tier`], then
/// [`HostRun::build_at`], then [`HostRun::attach_tier`], then
/// [`HostRun::start_hints`] for a plan that pages through the mapping). The
/// one owner of a body's host-run build.
#[allow(
    clippy::too_many_arguments,
    reason = "the run's plan, file, layer set, widths and layers, and its tier's card, r8 lever and arena, each named"
)]
pub fn host_run<E>(
    ctx: &Arc<CudaContext>,
    plan: &Plan<'_>,
    file: &Arc<Split>,
    set: impl IntoIterator<Item = usize>,
    r8: bool,
    arena: ArenaGrant,
    widths: HostWidths,
    layers: impl FnOnce(R8Source<'_>) -> Result<Vec<HostLayer>, E>,
) -> Result<HostRun, GpuError>
where
    E: std::error::Error + Send + Sync + 'static,
{
    let arena = nvme_tier(ctx, plan, file, r8, arena)?;
    let arena_granted = arena.is_some();
    let mut run = HostRun::build_at(Arc::clone(file), set, r8, widths, layers)?;
    run.attach_tier(arena)?;
    // Paged experts no arena took are read through the mapping: the read-ahead hints serve them.
    run.start_hints(plan.host.pages_through_mapping(arena_granted))?;
    Ok(run)
}

/// The layers and the context a body that runs every layer on one card with no expert tier loads at: card `card`'s
/// layers of `plan`, which must be `0..n_layers`, and `ctx_max` as a positive `u32` count of positions. Refused by
/// name as `what`'s: a plan of other cards or an expert tier card ([`refuse_expert_tiers`]: a reserve-only member
/// is none), another layer range, a context of no position or past the `u32` the position words count.
pub fn one_card_run(
    what: &'static str,
    plan: &Plan<'_>,
    card: usize,
    n_layers: usize,
) -> Result<(Range<usize>, usize), GpuError> {
    refuse_expert_tiers(what, plan.machine)?;
    stage_run(what, plan, card, n_layers)
}

/// [`one_card_run`] for a body that hangs the plan's expert tier cards under its host tier: the stage card's layers
/// and context, the tier cards the load's own to count ([`crate::host::refuse_tier_count`]). Refused by name as
/// `what`'s: a plan of other than one stage card, another layer range, a context of no position or past the `u32`
/// the position words count.
pub fn stage_run(
    what: &'static str,
    plan: &Plan<'_>,
    card: usize,
    n_layers: usize,
) -> Result<(Range<usize>, usize), GpuError> {
    if plan.machine.cards.len() != 1 {
        return Err(GpuError::shape(
            what,
            format!(
                "a plan of {} cards; the program runs every layer on one stage card",
                plan.machine.cards.len(),
            ),
        ));
    }
    let layers = plan
        .machine
        .cards
        .get(card)
        .map(|c| c.layers.clone())
        .ok_or_else(|| GpuError::shape(what, format!("the plan has no card {card}")))?;
    if layers != (0..n_layers) {
        return Err(GpuError::shape(
            what,
            format!(
                "card {card} runs layers {layers:?}; the program runs every layer (0..{n_layers})"
            ),
        ));
    }
    let ctx = usize::try_from(plan.ctx_max)
        .ok()
        .filter(|&c| c > 0 && u32::try_from(c).is_ok())
        .ok_or_else(|| {
            GpuError::shape(
                what,
                format!(
                    "ctx_max {}: at least 1 and at most the positions a u32 counts",
                    plan.ctx_max
                ),
            )
        })?;
    Ok((layers, ctx))
}

/// What the layers of a description agree on: the first layer's `value` is kept in `first`, and every other layer's
/// must equal it, or the layer is refused by name as `what`'s `owner`.
pub fn agreed<T: PartialEq + std::fmt::Debug>(
    owner: &'static str,
    what: &str,
    l: usize,
    first: &mut Option<T>,
    value: T,
) -> Result<(), GpuError> {
    match first {
        Some(f) if *f != value => Err(GpuError::shape(
            owner,
            format!("layer {l}: {what} is {value:?}, an earlier layer's {f:?}"),
        )),
        _ => {
            first.get_or_insert(value);
            Ok(())
        }
    }
}

/// The host tier of a hybrid body's load over a contiguous `run` of hosted layers that hangs
/// the plan's expert tier cards under the host tier (`hang`, [`leg_tier::hang_tiers`]): they are attached after
/// the [`Hybrid`] is made and before the arena leg, which a tier keeps off. `None` hangs no tier.
#[allow(
    clippy::too_many_arguments,
    reason = "the card, file, plan, run and map, the host levers and set, the glue, widths and rows, the tier hang and the layers' builder, each named"
)]
pub fn hosted_hybrid_tiered<E>(
    (gpu, file, plan): (&Gpu, &Arc<Split>, &Plan<'_>),
    (run, map): (Range<usize>, SlotMap),
    (host, set, glue): (HostCfg, HostResidency, &ResidencyGlue),
    (widths, rows): (HostWidths, usize),
    hang: Option<&leg_tier::Hang<'_>>,
    layers: impl FnOnce(R8Source<'_>) -> Result<Vec<HostLayer>, E>,
) -> Result<Hybrid<HostRun>, GpuError>
where
    E: std::error::Error + Send + Sync + 'static,
{
    let hosted: Vec<usize> = run.clone().collect();
    hosted_hybrid_at(
        (gpu, file, plan),
        (&hosted, run.len(), map),
        (host, set, glue),
        (widths, rows),
        hang,
        layers,
    )
}

/// [`hosted_hybrid_tiered`] over the layers of `hosted` — the model layers that carry a host share, strictly ascending,
/// not necessarily contiguous (a layer whose experts the card holds whole is none) — of a chain of `chain` layers: the
/// host run's views are `layers`' one per hosted layer in order, and the [`Hybrid`] counts the whole chain. A body whose
/// every layer is hosted names `0..chain`, which is [`hosted_hybrid_tiered`]. A row of the boundary holds one column
/// ([`hosted_hybrid_cols`]).
#[allow(
    clippy::too_many_arguments,
    reason = "the card, file, plan, hosted layers, chain and map, the host levers and set, the glue, widths and rows, the tier hang and the layers' builder, each named"
)]
pub fn hosted_hybrid_at<E>(
    (gpu, file, plan): (&Gpu, &Arc<Split>, &Plan<'_>),
    (hosted, chain, map): (&[usize], usize, SlotMap),
    (host, set, glue): (HostCfg, HostResidency, &ResidencyGlue),
    (widths, rows): (HostWidths, usize),
    hang: Option<&leg_tier::Hang<'_>>,
    layers: impl FnOnce(R8Source<'_>) -> Result<Vec<HostLayer>, E>,
) -> Result<Hybrid<HostRun>, GpuError>
where
    E: std::error::Error + Send + Sync + 'static,
{
    hosted_hybrid_cols(
        (gpu, file, plan),
        (hosted, chain, map),
        (host, set, glue),
        (widths, rows, 1),
        hang,
        layers,
    )
}

/// [`hosted_hybrid_at`] whose boundary holds `cols` columns a row (`Boundary::with_cols`): a body that captures passes of
/// up to `cols` consecutive positions, a draft's verify, as one go a layer (`Chain::Cols`). A body that asks for one keeps a
/// page of one, and a wider chain on it is refused by name where it opens. Two parts of the assembly serve one column
/// alone: expert tier cards, refused here by name past it, and the arena leg, which a wider page keeps off (its record says
/// so). The one owner of a body's hybrid assembly after its stores and card experts.
#[allow(
    clippy::too_many_arguments,
    reason = "the card, file, plan, hosted layers, chain and map, the host levers and set, the glue, widths, rows and columns, the tier hang and the layers' builder, each named"
)]
pub fn hosted_hybrid_cols<E>(
    (gpu, file, plan): (&Gpu, &Arc<Split>, &Plan<'_>),
    (hosted, chain, map): (&[usize], usize, SlotMap),
    (host, set, glue): (HostCfg, HostResidency, &ResidencyGlue),
    (widths, rows, cols): (HostWidths, usize, usize),
    hang: Option<&leg_tier::Hang<'_>>,
    layers: impl FnOnce(R8Source<'_>) -> Result<Vec<HostLayer>, E>,
) -> Result<Hybrid<HostRun>, GpuError>
where
    E: std::error::Error + Send + Sync + 'static,
{
    refuse_tier_cols(hang.is_some(), cols)?;
    let boundary = Boundary::with_cols(
        gpu.context(),
        gpu.stream(),
        BoundaryShape {
            hidden: widths.embd,
            n_used: widths.n_used,
        },
        rows,
        cols,
    )?;
    let experts = host_run(
        gpu.context(),
        plan,
        file,
        hosted.iter().copied(),
        host.r8,
        set.arena(),
        widths,
        layers,
    )?;
    glue.attach_tier(experts.tier())?;
    let mut hybrid = Hybrid::new(boundary, map, experts, chain)?;
    hybrid.watch_fault(gpu.fault_word())?;
    hybrid.keep_residency(set);
    if let Some(hang) = hang {
        leg_tier::hang_tiers((gpu, file, plan), hang, &mut hybrid)?;
    }
    // The residency machine frees arena slots between passes, which a card hold keeps: a load that starts one keeps
    // the host leg.
    hybrid.attach_arena_leg(gpu, glue.source().is_some())?;
    Ok(hybrid)
}

/// A host tier of `cols` columns a row that hangs expert tier cards (`tiered`): their step leg carries one column.
fn refuse_tier_cols(tiered: bool, cols: usize) -> Result<(), GpuError> {
    if tiered && cols != 1 {
        return Err(GpuError::shape(
            "hosted_hybrid_cols",
            format!(
                "expert tier cards under a page of {cols} columns a row: their step leg carries one"
            ),
        ));
    }
    Ok(())
}

/// Where a placed load's card tensors come from ([`GpuModel::load_placed_from`]).
pub enum CardBytes<'a> {
    /// The file's own mapped tensors ([`Weights::load_placed`]).
    File,
    /// A part source's, for a file that is a checkpoint folder's header
    /// (`gguf::Split::header_only`): card `card` of `plan` loaded on the stream, each part's file
    /// pages released where the load's `card_pages` line says dropped (`crate::parts::PlacedSource`).
    Parts(&'a dyn PartsLoad),
}

/// A part source's host reservation and load of card `card` of `plan`.
pub trait PartsLoad: Send {
    /// Plan within offered host room, including pinned upload staging.
    fn host_bytes(&self, plan: &Plan<'_>, card: usize, room: u64) -> Result<u64, GpuError>;
    /// Load within the checked peak returned by host_bytes, with what its parts read.
    fn load(
        &self,
        stream: &CudaStream,
        plan: &Plan<'_>,
        card: usize,
        release: bool,
        room: u64,
    ) -> Result<(Weights, PartsRead), GpuError> {
        self.load_roomed(stream, plan, card, release, room, None)
    }

    /// [`PartsLoad::load`] with the stacks `rooms` names held as rooms.
    fn load_roomed(
        &self,
        stream: &CudaStream,
        plan: &Plan<'_>,
        card: usize,
        release: bool,
        room: u64,
        rooms: Option<&StackRooms>,
    ) -> Result<(Weights, PartsRead), GpuError>;

    /// Every tensor the source makes on the card, each whole in the card format `card` gives it
    /// and in its type's own where `card` gives none: the load of a model that sits wholly on
    /// one card, with no plan ([`GpuModel::load_blocks_from`]).
    fn load_whole(&self, stream: &CudaStream, card: CardOf<'_>) -> Result<Weights, GpuError>;

    /// Write what the host reads where the source's located header holds it but the source keeps
    /// in another form (`model::part::Source::make_in_place`), before a host reader takes it.
    fn make_in_place(&self) -> Result<(), GpuError>;

    /// The host admission and exact read peak to pass to load: the reads planned within the room
    /// the need's other terms leave them, `extra` out ([`HostNeed::read_room`]), in place of the
    /// least reads the plan reserved (`workstation::PART_READS`).
    fn host_need(
        &self,
        plan: &Plan<'_>,
        card: usize,
        extra: u64,
        available: u64,
    ) -> Result<(HostNeed, u64), GpuError> {
        let mut need = HostNeed::of(plan, extra);
        let peak = self.host_bytes(plan, card, need.read_room(available))?;
        need.read_ahead = 0;
        if peak > 0 {
            let ring = crate::upload::UploadRing::HOST_MAX;
            need.read_ahead = peak.checked_sub(ring).ok_or_else(|| {
                GpuError::shape("PartsLoad", "read peak is under its staging ring")
            })?;
            need.shadows = need
                .shadows
                .checked_add(ring)
                .ok_or_else(|| GpuError::shape("PartsLoad", "pinned ring bytes pass u64"))?;
        }
        Ok((need, peak))
    }
}

/// The steps of a placed load before its body: the plan's card and context
/// budget, the card, the host's memory against the plan's host need, the
/// card's weights (`bytes`': the file's, or a part source's) with `derive`'s
/// filings, and the plan's host set read in and locked as `host` asks, with
/// `extra`'s runs (of `extra`'s bytes) beside it and `known`'s runs known,
/// neither read in nor locked nor counted ([`HostResidency::at_load_with`]).
/// The pieces, and the host set.
///
/// What waits for what. The refusals that need no read come first and alone —
/// the need hook's (`BLOOMERY_NEED_HOOK`), a plan's card that is not one
/// visible device ([`Gpu::resolve_card`]) and a host whose `MemAvailable` is
/// under the plan's need ([`HostNeed`]) — and the host's reading is taken
/// before anything starts reading, so the host set's pages do not move it.
/// Then the host set's walk (its r8 source, the populate, the lock) starts on
/// a helper, beside the card's context and module load, the weights' upload
/// and `derive`: the drive and the driver's JIT do not share a resource, and
/// the upload's reads of the card segments and the walk's reads of the host
/// segments are different bytes of one drive. The upload releases a card
/// segment's pages as it stages it (whole pages inside the segment only, and
/// none the host set holds: [`load_card_pages`]), so
/// it never drops a page of the host set. The body needs the host set, so the
/// helper is joined before it, and the time that join waits is the load's
/// `host_set` phase. A failure of the card side ends the load only once the
/// walk has ended too: the walk has no cancel. Two loads walk after the
/// upload and derive instead. A plan whose host set also
/// holds experts of card segments (`extra`, the residency machine's churn
/// pool): the walk maps the pages the upload read and left, and the host need
/// counts on that order, as a part source's
/// reads end with the upload, so the need holds them and `extra` never at
/// once ([`HostNeed::read_room`]). And a file on one disk that seeks
/// ([`ReadOrder`]), where the two would take the head from each other.
#[allow(
    clippy::too_many_arguments,
    reason = "the load's file and where its card bytes come from, its plan and card, the host's levers, the extra and known host runs, the stacks held as rooms and the derive (rust-quality R8)"
)]
fn placed_pre(
    file: &Split,
    bytes: CardBytes<'_>,
    plan: &Plan<'_>,
    card: usize,
    host: HostCfg,
    extra: (&[(usize, ExpertList)], u64),
    known: &[(usize, ExpertList)],
    rooms: Option<(BTreeSet<String>, BTreeMap<String, usize>)>,
    derive: impl FnOnce(&CudaStream, &Split, Range<usize>, &mut Weights) -> Result<(), GpuError>,
) -> Result<(PlacedPre, HostResidency), GpuError> {
    let what = LOAD_PLACED;
    let spec = plan
        .machine
        .cards
        .get(card)
        .ok_or_else(|| GpuError::shape(what, format!("the plan has no card {card}")))?;
    let ctx_max = usize::try_from(plan.ctx_max)
        .ok()
        .filter(|&c| c > 0)
        .ok_or_else(|| GpuError::shape(what, format!("the plan's ctx_max {}", plan.ctx_max)))?;
    let layers = spec.layers.clone();
    let plan_card = PlanCard::of(plan, card)?;
    // Refused before the card opens or a byte is read: a plan with no head card that does not
    // leave the head tensors on the host has no head for any body to build.
    let head = plan.head_site(card).map_err(|e| GpuError::plan(what, e))?;
    let (extra, extra_bytes) = extra;
    // The hook answers before the load opens its card or reads a byte in: a
    // broker that refuses the load holds nothing of the load's.
    need_hook::consult().map_err(|e| GpuError::plan(what, e))?;
    let ordinal = Gpu::resolve_card(&spec.name, spec.device)?;
    let reading = workstation::host_available_for_load().map_err(|e| GpuError::plan(what, e))?;
    // A plan with an arena may find the host short of its need by less than
    // the arena's room above its floor: the tier is then built over what
    // the reading leaves, never silently — the `nvtier` record names both.
    let least = if plan.host.nvme_arena_bytes > 0 {
        ArenaFloor::of(plan)
            .map_err(|e| GpuError::plan(what, e))?
            .bytes
    } else {
        0
    };
    let (need, room) = match &bytes {
        CardBytes::File => (HostNeed::of(plan, extra_bytes), 0),
        CardBytes::Parts(parts) => parts.host_need(plan, card, extra_bytes, reading.0)?,
    };
    let grant = need
        .grant(&reading, least)
        .map_err(|e| GpuError::plan(what, format!("{e}{}", plan.host.room_clause())))?;
    let order = ReadOrder::of(file);
    eprintln!("load_reads {order}");
    let in_order = order.in_order();
    // Held to the end of the load, so that the walk reads the sidecar the release was made beside.
    let r8 = (!extra.is_empty())
        .then(|| HostR8::at_load(file, host.r8))
        .transpose()?;
    let spare = match (&bytes, &r8) {
        (CardBytes::File, Some(r8)) => {
            let src = R8Source::of(file, r8)?;
            let set = HostSet::of_with(src, plan, |_| true, extra);
            Some(set.map_err(|e| GpuError::plan(what, e))?)
        }
        _ => None,
    };
    let read = (reading.0, need.bytes());
    let pages = load_card_pages((file, &bytes), plan, host, read, spare.as_ref())?;
    let release = match &bytes {
        CardBytes::File if !pages.keep => Some(match spare {
            Some(set) => PageDrop::sparing(file, set),
            None => PageDrop::new(file),
        }),
        // A part source drops the pages behind its own reads.
        CardBytes::File | CardBytes::Parts(_) => None,
    };
    let walk = || HostResidency::at_load_with(file, plan, |_| true, host, extra, known);
    let card_side = || -> Result<(Gpu, Weights, [Duration; 3], Option<PartsRead>), GpuError> {
        let t = Instant::now();
        let mut gpu = Gpu::with_device(ordinal)?;
        gpu.card_pages_kept = Some(pages.keep);
        let context = t.elapsed();
        let t = Instant::now();
        let rooms = rooms.map(|(names, capacity)| {
            StackRooms::new(names, gpu.stream_handle()).with_capacity(capacity)
        });
        let (mut weights, read) = match bytes {
            CardBytes::File => {
                let w = Weights::load_placed_rooms(
                    gpu.stream(),
                    file,
                    plan,
                    card,
                    release,
                    rooms.as_ref(),
                )?;
                (w, None)
            }
            CardBytes::Parts(parts) => {
                let (stream, release) = (gpu.stream(), !pages.keep);
                let (w, read) =
                    parts.load_roomed(stream, plan, card, release, room, rooms.as_ref())?;
                (w, Some(read))
            }
        };
        let upload = t.elapsed();
        let t = Instant::now();
        weights
            .derived(gpu.stream(), |stream, w| {
                derive(stream, file, layers.clone(), w)
            })
            .map_err(|e| LoadPart::Derived.oom(what, e))?;
        Ok((gpu, weights, [context, upload, t.elapsed()], read))
    };
    let (card_side, host_side, host_set) = if extra.is_empty() && !in_order {
        let (card, host, waited) = beside(what, walk, card_side)?;
        (card, Some(host), waited)
    } else {
        let card = card_side();
        let t = Instant::now();
        let host = card.is_ok().then(walk);
        (card, host, t.elapsed())
    };
    let (gpu, weights, [context, upload, derived], parts) = card_side?;
    let residency = host_side
        .ok_or_else(|| GpuError::shape(what, "the host set's walk did not run"))??
        .with_arena(grant);
    // What `ready` says of the host set, read once the card's part of the load is over too.
    match residency.resident_total(file) {
        Ok(Some((resident, pages))) => load_progress::host_set(resident, pages),
        Ok(None) => {}
        Err(e) => eprintln!("host set: its share resident is not read: {e}"),
    }
    Ok((
        PlacedPre {
            gpu,
            weights,
            layers,
            head,
            ctx_max,
            times: LoadTimes {
                plan: None,
                context,
                upload,
                derive: derived,
                host_set,
                body: Duration::ZERO,
                head: Duration::ZERO,
                parts,
            },
            plan_card,
        },
        residency,
    ))
}

/// Whether the load of `plan` keeps the file pages of its card segments ([`card_pages`] over `room`,
/// the host's reading and the load's need in bytes, the prompt cache's budget and every card's bytes),
/// said on one line with why. It is the load's one answer: the stage card's upload follows it here, and
/// the `Gpu` the load opens carries it to the expert tier cards opened after it, on this machine or on
/// a node ([`Gpu::drops_card_pages`]). `spare` is the host set where it holds experts of card segments
/// too: its pages stay either way, as the walk after the upload maps them, and the bytes they hold are
/// the need's already. A caller whose [`HostCfg`] says no drop, and `BLOOMERY_CARD_DONTNEED` where it
/// is set, are held to.
///
/// A checkpoint folder ([`CardBytes::Parts`]) follows the answer too, and its line says that a restart
/// may read it again all the same: its whole tensors are read past the page cache where the drive
/// takes direct reads.
fn load_card_pages(
    (file, bytes): (&Split, &CardBytes<'_>),
    plan: &Plan<'_>,
    host: HostCfg,
    room: (u64, u64),
    spare: Option<&HostSet>,
) -> Result<CardPages, GpuError> {
    const WHAT: &str = "GpuModel::load_placed";
    let asked = if host.card_dontneed {
        bloomery_levers::Levers::from_env()
            .map_err(|e| GpuError::plan(WHAT, e))?
            .card_dontneed_set()
    } else {
        Some(false)
    };
    let cards = plan.cards.len();
    let card = match spare {
        None => card_file_bytes(plan.model, &plan.rows).map_err(|e| GpuError::plan(WHAT, e))?,
        Some(set) => {
            let mut sum = 0;
            for c in 0..cards {
                for (shard, at) in card_ranges(file, plan, c)? {
                    let out = set.outside(shard, &at);
                    sum += out.iter().map(|r| r.end - r.start).sum::<u64>();
                }
            }
            sum
        }
    };
    let (available, need) = room;
    let pages = card_pages(
        asked,
        CardPageRoom {
            available,
            need,
            cache: cache_budget(),
            card,
        },
    );
    let past = match bytes {
        CardBytes::File => "",
        CardBytes::Parts(_) => {
            "; a checkpoint folder is read past the page cache where its drive takes direct reads"
        }
    };
    eprintln!("card_pages cards={cards} {pages}{past}");
    Ok(pages)
}

/// Run `background` on a helper thread beside `foreground` on this one, and
/// join the helper whichever way `foreground` went: both results, and how long
/// the join waited after `foreground` returned. The helper floats off the
/// caller's cpu mask (`threads::helper::float_caller`), as a binary pins its
/// load thread to one cpu. A panic on the helper is the caller's; a helper that
/// cannot start is `what`'s error and `foreground` does not run.
fn beside<A, B: Send>(
    what: &'static str,
    background: impl FnOnce() -> Result<B, GpuError> + Send,
    foreground: impl FnOnce() -> A,
) -> Result<(A, Result<B, GpuError>, Duration), GpuError> {
    std::thread::scope(|scope| {
        let helper = std::thread::Builder::new()
            .name("load-beside".to_owned())
            .spawn_scoped(scope, move || {
                threads::helper::float_caller().map_err(|e| GpuError::plan(what, e))?;
                background()
            })
            .map_err(|e| GpuError::plan(what, format!("a load helper did not spawn: {e}")))?;
        let done = foreground();
        let t = Instant::now();
        let background = match helper.join() {
            Ok(background) => background,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        Ok((done, background, t.elapsed()))
    })
}

/// Refused by name, as `what`'s, when the load's scratch, `made` device
/// bytes, passes what card `card` of `plan` sets aside for it: the card's
/// `scratch_bytes` term and the stage's position rows the plan counts on that
/// card (`CardTotals::stage_rows_bytes`, the rope tables at the context). The
/// plan counts those bytes by those terms alone, no formula of the body's, so
/// the load holds them to it. `parts` names what the body's scratch holds, for
/// the message.
pub fn refuse_scratch_past(
    what: &'static str,
    plan: &Plan<'_>,
    card: usize,
    made: usize,
    parts: &str,
) -> Result<(), GpuError> {
    let term = plan
        .machine
        .cards
        .get(card)
        .map(|c| c.scratch_bytes)
        .ok_or_else(|| GpuError::shape(what, format!("the plan has no card {card}")))?;
    let rows = stage_rows(what, plan, card)?;
    let term = term + rows;
    if made as u64 > term {
        return Err(GpuError::shape(
            what,
            format!(
                "the load's scratch holds {made} device bytes ({parts}); card {card}'s plan \
                 sets aside {term} for it ({rows} of them the stage's position rows)"
            ),
        ));
    }
    Ok(())
}

/// Refused by name, as `what`'s, when buffers the load made beside the plan's
/// terms, `made` device bytes of `name` (`parts` says what they hold), pass the
/// `reserve` the plan kept for them out of the expert budget
/// (`PlanInputs::prompt_reserve`): the plan counts those bytes by the family's
/// one formula, no sum of the body's, so the load holds them to it.
pub fn refuse_reserve_past(
    what: &'static str,
    name: &str,
    reserve: u64,
    made: u64,
    parts: &str,
) -> Result<(), GpuError> {
    if made > reserve {
        return Err(GpuError::shape(
            what,
            format!(
                "the load's {name} hold {made} device bytes ({parts}); the plan reserves \
                 {reserve} for them"
            ),
        ));
    }
    Ok(())
}

/// Refused by name, as `what`'s, when the stage's position rows the load
/// made, `made` device bytes, pass what card `card` of `plan` counts for them
/// (`CardTotals::stage_rows_bytes`, the rope tables at the context): the check
/// of a body whose scratch the plan holds by a term of its own rather than
/// through [`refuse_scratch_past`].
pub(crate) fn refuse_stage_rows_past(
    what: &'static str,
    plan: &Plan<'_>,
    card: usize,
    made: u64,
) -> Result<(), GpuError> {
    let rows = stage_rows(what, plan, card)?;
    if made > rows {
        return Err(GpuError::shape(
            what,
            format!(
                "the stage's position rows hold {made} device bytes; card {card}'s plan counts \
                 {rows} for them"
            ),
        ));
    }
    Ok(())
}

/// The stage's position rows card `card` of `plan` counts.
fn stage_rows(what: &'static str, plan: &Plan<'_>, card: usize) -> Result<u64, GpuError> {
    plan.cards
        .get(card)
        .map(|c| c.stage_rows_bytes)
        .ok_or_else(|| GpuError::shape(what, format!("the plan totals no card {card}")))
}

/// The entry point a placed load's errors name.
const LOAD_PLACED: &str = "GpuModel::load_placed";

/// A part of a load after its upload: what a refusal of memory that no site named is named by.
#[derive(Clone, Copy, Debug)]
enum LoadPart {
    Derived,
    Body,
    Head,
}

impl LoadPart {
    /// This part's error `e` in the load `what`, by the part's name where it is memory running out
    /// with no buffer named ([`crate::room::elastic::load_oom`]).
    fn oom(self, what: &'static str, e: GpuError) -> GpuError {
        let part = match self {
            LoadPart::Derived => "a derived weight",
            LoadPart::Body => "the body's caches, scratch and graphs",
            LoadPart::Head => "the output head",
        };
        crate::room::elastic::load_oom(what, part, e)
    }
}

/// The parts of the load `what` over its uploaded weights `w`, in order, each part's refusal of
/// memory under its name ([`LoadPart`]): what `derive` makes of the weights, the body over them,
/// and the head over the same weights.
fn load_parts<D, B, H>(
    what: &'static str,
    w: &mut Weights,
    derive: impl FnOnce(&mut Weights) -> Result<D, GpuError>,
    body: impl FnOnce(&Weights, D) -> Result<B, GpuError>,
    head: impl FnOnce(&Weights, &B) -> Result<H, GpuError>,
) -> Result<(B, H), GpuError> {
    let made = derive(w).map_err(|e| LoadPart::Derived.oom(what, e))?;
    let body = body(w, made).map_err(|e| LoadPart::Body.oom(what, e))?;
    let head = head(w, &body).map_err(|e| LoadPart::Head.oom(what, e))?;
    Ok((body, head))
}

/// The placed load after its body, which took `built`: the output head the
/// card carries, over the body's weights, or the host head the body hands over
/// when the plan reads it on the host, and the model over all of it, with the
/// load's phases.
fn placed_done<B: ChainBody>(
    p: PlacedPre,
    mut body: B,
    built: Duration,
) -> Result<GpuModel<B>, GpuError> {
    let PlacedPre {
        gpu,
        weights,
        layers: _,
        head,
        ctx_max,
        mut times,
        plan_card,
    } = p;
    let t = Instant::now();
    let head = match head {
        HeadSite::Card => Some(
            Head::of(&gpu, &weights, body.head_eps(), body.head_norm())
                .map_err(|e| LoadPart::Head.oom(LOAD_PLACED, e))?,
        ),
        HeadSite::Elsewhere => None,
        // The plan reads the head on the host and this load ends the pipeline: a body that hands
        // over no host side would otherwise load whole and fail at its first step's `no_head`.
        HeadSite::Host => {
            let host = body.take_host_head().ok_or_else(|| {
                GpuError::state(
                    "GpuModel::load_placed",
                    "the plan carries the head on no card and this body took no host head to read it",
                )
            })?;
            Some(Head::host(&gpu, host)?)
        }
    };
    times.body = built;
    times.head = t.elapsed();
    let mut model = GpuModel::new(Resident {
        gpu,
        weights,
        body,
        head,
        ctx_max,
    });
    model.load_times = Some(times);
    model.plan_card = Some(plan_card);
    Ok(model)
}

// -------------------------------------------------------- the capabilities

impl<B: Rows> GpuModel<B> {
    /// Run `tokens[r]` at position `pos + r`, for the model's position `pos`,
    /// as one pass of `M` rows ([`Rows::enqueue_rows`]) and return each row's
    /// greedy next token. Bit for bit `M` calls of `step(&[tokens[r]])`; the
    /// model stands `M` positions on. `M` is 2 to the body's
    /// [`Rows::MAX_ROWS`], or the call does not compile. The first pass of
    /// `M` rows makes the heads it needs ([`Rows::HEADS`]), and in graph mode
    /// captures the pass (key `M`), or runs it eager while the card has no
    /// room for the capture ([`FirstUse`]). A caller that does not keep the later
    /// rows takes them back with [`GpuModel::rollback`]. A fault the pass
    /// raised is its error, as [`GpuModel::step`]'s is.
    ///
    /// Every caller says how many rows it keeps ([`GpuModel::keep_rows`])
    /// before the next pass: the host tier refuses the next boundary
    /// without it, with or without a residency machine.
    pub fn step_rows<const M: usize>(&mut self, tokens: [u32; M]) -> Result<[u32; M], GpuError> {
        self.launch_rows(tokens)?;
        self.read_rows()
    }

    /// [`GpuModel::step_rows`] up to its readback: the pass launched, the copy of its ids to the host queued behind it, and
    /// the model `M` positions on. [`GpuModel::read_rows`] of the same `M` is the next call of a pass or a step; between
    /// them the caller may queue work that needs none of the ids (a draft's append of the pass's tapped rows).
    pub fn launch_rows<const M: usize>(&mut self, tokens: [u32; M]) -> Result<(), GpuError> {
        const WHAT: &str = "GpuModel::step_rows";
        const { rows_fit::<B>(M) };
        let _busy = watchdog::busy(&self.watch, watchdog::STEP_ROWS, self.reads);
        self.refuse_if_poisoned(WHAT)?;
        self.refuse_if_slots_wait(WHAT)?;
        let pos = self.pos;
        self.check_pos(pos + crate::launch_u32(WHAT, "rows", M - 1)?, WHAT)?;
        self.make_heads(M, B::HEADS, WHAT)?;
        if self.mode == StepMode::Graph && self.graphs.get(M).is_none() && self.first_use.open() {
            let made = self.record_rows::<M>(WHAT);
            if let Some(graph) = self.first_use.made(WHAT, made)? {
                *self.graphs.slot(M, WHAT)? = Some(graph);
            }
        }
        self.body.plan_rows(self.gpu.stream(), &tokens, pos)?;
        let launched = self.launch_pass::<M>(pos);
        self.note_fault(WHAT, launched)
    }

    /// The ids of the pass [`GpuModel::launch_rows`] launched last, each row's greedy next token; a fault the pass raised is
    /// the error. Refused by name when no pass of `M` rows waits for its read.
    pub fn read_rows<const M: usize>(&mut self) -> Result<[u32; M], GpuError> {
        const WHAT: &str = "GpuModel::step_rows";
        const { rows_fit::<B>(M) };
        let _busy = watchdog::busy(&self.watch, watchdog::STEP_ROWS, self.reads);
        if self.unread.take() != Some(M) {
            return Err(GpuError::state(
                WHAT,
                "no launched pass of these rows waits for its read",
            ));
        }
        let ids = self.read_pass::<M>();
        let ids = self.note_fault(WHAT, ids)?;
        self.gpu.round_mark(Mark::Read)?;
        Ok(ids)
    }

    /// [`GpuModel::launch_rows`]'s pass at `pos` once its rows are planned:
    /// the enqueue or replay, then the copy of every card head's ids. An
    /// error here can follow launches, so the caller passes it through
    /// [`GpuModel::note_fault`].
    fn launch_pass<const M: usize>(&mut self, pos: u32) -> Result<(), GpuError> {
        const WHAT: &str = "GpuModel::step_rows";
        self.one_pass = (B::HEADS == RowHeads::One).then_some(M);
        self.slot_rows = None;
        let r = if self.replays(M) {
            self.replay(M, B::chain_of(M))
        } else {
            self.pass_boundary().and_then(|()| {
                let GpuModel {
                    heads,
                    pass_heads,
                    body,
                    weights,
                    gpu,
                    ..
                } = self;
                let heads = pass_slice(heads, pass_heads, M, B::HEADS, WHAT)?;
                body.enqueue_rows(gpu, weights, heads)
            })
        };
        self.name_host_refusal(r)?;
        self.stand_at(pos + crate::launch_u32(WHAT, "rows", M)?);
        self.reads += 1;
        self.unread = Some(M);
        let heads = pass_slice(&mut self.heads, &mut self.pass_heads, M, B::HEADS, WHAT)?;
        for head in heads.iter_mut().filter(|h| !h.reads_on_host()) {
            head.copy_tokens(&self.gpu)?;
        }
        Ok(())
    }

    /// The ids of the pass [`GpuModel::launch_pass`] launched, in row order: a card head's from the copy it queued, a host
    /// head's from its own read.
    fn read_pass<const M: usize>(&mut self) -> Result<[u32; M], GpuError> {
        const WHAT: &str = "GpuModel::step_rows";
        let mut out = [0u32; M];
        let heads = pass_slice(&mut self.heads, &mut self.pass_heads, M, B::HEADS, WHAT)?;
        let read = |head: &Head| match head.reads_on_host() {
            true => head.tokens(&self.gpu),
            false => head.copied_tokens(),
        };
        match (B::HEADS, &*heads) {
            (RowHeads::PerRow, heads) => {
                for (o, head) in out.iter_mut().zip(heads) {
                    let ids = read(head)?;
                    *o = *ids
                        .first()
                        .ok_or(GpuError::state(WHAT, "the readback holds no tokens"))?;
                }
            }
            (RowHeads::One, [head]) => {
                let tokens = read(head)?;
                if tokens.len() != M {
                    return Err(GpuError::shape(
                        WHAT,
                        format!("{} tokens from a head of {M} rows", tokens.len()),
                    ));
                }
                out.copy_from_slice(&tokens);
            }
            (RowHeads::One, _) => return Err(no_head(WHAT)),
        }
        Ok(out)
    }

    /// Capture the pass of `M` rows into its own graph over the resident
    /// buffers (key `M`), making the heads it needs first, and return its
    /// node count. The one-token step's capture stays.
    pub fn capture_rows<const M: usize>(&mut self) -> Result<usize, GpuError> {
        const WHAT: &str = "GpuModel::capture_rows";
        const { rows_fit::<B>(M) };
        self.make_heads(M, B::HEADS, WHAT)?;
        let graph = self.record_rows::<M>(WHAT)?;
        let nodes = graph.node_count();
        *self.graphs.slot(M, WHAT)? = Some(graph);
        Ok(nodes)
    }

    /// The pass of `M` rows recorded over its heads, which stand made, not
    /// kept: [`GpuModel::capture_rows`]'s capture.
    fn record_rows<const M: usize>(&mut self, what: &'static str) -> Result<Graph, Unmade> {
        let GpuModel {
            heads,
            pass_heads,
            body,
            weights,
            gpu,
            ..
        } = self;
        let heads = pass_slice(heads, pass_heads, M, B::HEADS, what)?;
        let graph = try_card_room(
            body.as_mut(),
            what,
            "capture",
            crate::room::elastic::CARD_ROOM_ASK,
            |body| gpu.capture(|_| body.enqueue_rows(gpu, weights, heads)),
        )?;
        launch_beside(gpu, body.as_mut(), B::chain_of(M))?;
        Ok(graph)
    }

    /// Every node of the captured pass of `M` rows, as the driver lists them.
    pub fn rows_graph_nodes<const M: usize>(&self) -> Result<Vec<NodeInfo>, GpuError> {
        const { rows_fit::<B>(M) };
        self.graphs
            .get(M)
            .ok_or(GpuError::state(
                "GpuModel::rows_graph_nodes",
                "no captured pass of these rows",
            ))?
            .nodes()
    }

    /// [`GpuModel::step_graph_waits`] of the captured pass of `M` rows.
    pub fn rows_graph_waits<const M: usize>(&self) -> Result<Waits, GpuError> {
        const { rows_fit::<B>(M) };
        self.graphs
            .get(M)
            .ok_or(GpuError::state(
                "GpuModel::rows_graph_waits",
                "no captured pass of these rows",
            ))?
            .waits()
    }

    /// Each row's logits of the last [`GpuModel::step_rows`] of `M` rows
    /// (`n_vocab` f32 each), each through [`GpuModel::pass_row_into`], the
    /// read a sampled pass takes its rows by. Blocking read; gate/debug use.
    pub fn rows_logits<const M: usize>(&self) -> Result<[Vec<f32>; M], GpuError> {
        const { rows_fit::<B>(M) };
        let n_vocab = self.n_vocab()?;
        let mut pass = Vec::new();
        let mut out: [Vec<f32>; M] = std::array::from_fn(|_| vec![0.0; n_vocab]);
        for (r, o) in out.iter_mut().enumerate() {
            self.pass_row_into(M, r, &mut pass, r > 0, o)?;
        }
        Ok(out)
    }

    /// Row `r`'s logits of the last [`GpuModel::step_rows`] of `m` rows into
    /// `row` (`n_vocab` f32), the read a sampled pass takes each row by:
    /// [`RowHeads::PerRow`] copies head `r` alone; [`RowHeads::One`] copies
    /// the pass's one head into `pass` (grown to `m · n_vocab` f32 once, then
    /// reused) unless `fetched` says this pass's head is there already, and
    /// takes row `r` from it (`[v·m + r]`). Blocking read. Refused by name
    /// for a row past `m`, a `row` of another length, and under
    /// [`RowHeads::One`] when the last call was not a pass of `m` rows.
    pub fn pass_row_into(
        &self,
        m: usize,
        r: usize,
        pass: &mut Vec<f32>,
        fetched: bool,
        row: &mut [f32],
    ) -> Result<(), GpuError> {
        let mut read = PassRead {
            layout: B::HEADS,
            rows: m,
            stage: pass,
            fetched,
        };
        self.pass_row("GpuModel::pass_row_into", &mut read, r, row)
    }

    /// Row `r` of the last [`GpuModel::step_rows`] of `m` rows read as its
    /// best logits into `row` ([`best::ROW_WORDS`] words): as
    /// [`GpuModel::pass_row_into`], the pass's rows read once into `stage`
    /// unless `fetched` says they are there ([`GpuModel::pass_best`]).
    /// Returns `Ok(false)` when the head runs on the host (where the full row
    /// already sits in RAM).
    pub fn pass_best_into(
        &mut self,
        m: usize,
        r: usize,
        stage: &mut Vec<u32>,
        fetched: bool,
        row: &mut [u32],
    ) -> Result<bool, GpuError> {
        let mut read = PassRead {
            layout: B::HEADS,
            rows: m,
            stage,
            fetched,
        };
        self.pass_best("GpuModel::pass_best_into", &mut read, r, row)
    }
}

/// The read of one pass's rows ([`GpuModel::pass_row`], and as their best
/// logits [`GpuModel::pass_best`]): the pass's `rows`, the `layout` its heads
/// lay them in, and under [`RowHeads::One`] the host copy of its one head
/// (f32), or of its rows' best words (u32) — `stage`, which the first row
/// read fetches (`fetched` from then on) and the rows after it take theirs
/// from.
struct PassRead<'a, T = f32> {
    layout: RowHeads,
    rows: usize,
    stage: &'a mut Vec<T>,
    fetched: bool,
}

/// The [`RowHeads::One`] head of the pass of `m` rows the last call ran:
/// refused by name, as `what`, when the last call (`one_pass`) was another,
/// or no pass of these rows has run.
fn one_head<'a>(
    pass_heads: &'a [Option<Head>],
    one_pass: Option<usize>,
    m: usize,
    what: &'static str,
) -> Result<&'a Head, GpuError> {
    if one_pass != Some(m) {
        return Err(GpuError::state(
            what,
            "the last call was not a pass of these rows",
        ));
    }
    pass_heads
        .get(m.wrapping_sub(1))
        .and_then(Option::as_ref)
        .ok_or(GpuError::state(what, "no pass of these rows has run"))
}

/// The heads a pass of `m` rows laid as `layout` writes: `heads[..m]`, or
/// the one head of `m` rows in `pass` for [`RowHeads::One`]; refused by
/// name before they are made.
fn pass_slice<'a>(
    heads: &'a mut [Head],
    pass: &'a mut [Option<Head>],
    m: usize,
    layout: RowHeads,
    what: &'static str,
) -> Result<&'a mut [Head], GpuError> {
    match layout {
        RowHeads::PerRow => heads.get_mut(..m).ok_or(no_head(what)),
        RowHeads::One => pass
            .get_mut(m.wrapping_sub(1))
            .and_then(Option::as_mut)
            .map(std::slice::from_mut)
            .ok_or(no_head(what)),
    }
}

/// Holds when a pass of `m` rows is one `B` takes: 2 to [`Rows::MAX_ROWS`],
/// which is at most [`MAX_CHAIN_ROWS`]. Evaluated at compile time by every
/// method of [`Rows`]'s skeleton.
const fn rows_fit<B: Rows>(m: usize) {
    assert!(
        B::MAX_ROWS <= MAX_CHAIN_ROWS,
        "a body's Rows::MAX_ROWS is at most MAX_CHAIN_ROWS"
    );
    assert!(
        m >= 2 && m <= B::MAX_ROWS,
        "a pass of this many rows is not one this body takes (Rows::MAX_ROWS)"
    );
}

impl<B: WideRows> GpuModel<B> {
    /// Run `tokens[r]` at position `pos + r`, for the model's position `pos`, as one wide verify
    /// ([`WideRows::walk_wide`]) and return each row's greedy next token: more than
    /// [`MAX_PASS_ROWS`] rows and at most the body's [`WideRows::WIDE_ROWS`]. Each row is the row
    /// the same ids keep through [`GpuModel`]'s prompt pass (bit for bit), not the one-token step's,
    /// and the model stands `tokens.len()` positions on. The walk is eager whatever the mode (no
    /// graph holds a window of this many rows), and it needs the one head of [`MAX_PASS_ROWS`]
    /// rows, made by the first call. The rows' logits are not kept: every logits readback is
    /// refused by name until the next step or pass. A caller that keeps
    /// fewer rows takes the rest back with [`GpuModel::rollback`]; the body's refusal of a window
    /// its stores cannot take back comes before any launch and leaves the model where it stood. A
    /// fault the walk raised is its error, as [`GpuModel::step`]'s is.
    pub fn step_wide(&mut self, tokens: &[u32]) -> Result<Vec<u32>, GpuError> {
        const WHAT: &str = "GpuModel::step_wide";
        const { wide_fit::<B>() };
        let _busy = watchdog::busy(&self.watch, watchdog::STEP_ROWS, self.reads);
        self.refuse_if_poisoned(WHAT)?;
        self.refuse_if_slots_wait(WHAT)?;
        let rows = tokens.len();
        if rows <= MAX_PASS_ROWS || rows > B::WIDE_ROWS {
            return Err(GpuError::shape(
                WHAT,
                format!(
                    "a wide verify of {rows} rows: more than the captured pass's \
                     {MAX_PASS_ROWS} and at most {}",
                    B::WIDE_ROWS
                ),
            ));
        }
        let pos = self.pos;
        let rows_u32 = crate::launch_u32(WHAT, "rows", rows)?;
        self.check_pos(pos + (rows_u32 - 1), WHAT)?;
        self.make_heads(MAX_PASS_ROWS, RowHeads::One, WHAT)?;
        let GpuModel {
            pass_heads,
            body,
            weights,
            gpu,
            ..
        } = self;
        let head = pass_heads
            .get_mut(MAX_PASS_ROWS - 1)
            .and_then(Option::as_mut)
            .ok_or(no_head(WHAT))?;
        let ids = body.walk_wide(gpu, weights, head, tokens, pos);
        let ids = self.name_host_refusal(ids);
        let ids = self.note_fault(WHAT, ids)?;
        // No head holds the window's rows (the one head holds its last group, which the call's
        // ids already say), and the step head holds none of this call's: every readback is
        // refused by name until the next step or pass.
        self.one_pass = Some(rows);
        self.slot_rows = None;
        self.stand_at(pos + rows_u32);
        Ok(ids)
    }
}

/// At most this many elastic give-backs per lazy non-K/V card allocation
/// (`ask`, then `ask * 2` if a large multi-slot graph or multi-row head needs
/// more than one step).
const CARD_ROOM_TRIES: u32 = 2;

/// [`try_card_room`] for an allocation its caller cannot go on without: a
/// full card is the caller's error as any other failure is.
pub(crate) fn with_card_room<B: ChainBody, T>(
    body: &mut B,
    what: &'static str,
    site: &'static str,
    ask: u64,
    op: impl FnMut(&mut B) -> Result<T, GpuError>,
) -> Result<T, GpuError> {
    Ok(try_card_room(body, what, site, ask, op)?)
}

/// Run a non-K/V card allocation `op` (a lazy CUDA graph instantiation, an
/// output head, or the best-logits buffer). On card OOM, ask the body's
/// elastic residency machine for card room ([`ChainBody::free_card_room`]) and
/// retry up to [`CARD_ROOM_TRIES`] times with doubling asks. What is still
/// refused then, and a machine that refuses by name to give back more (a
/// `State` or a `Shape`), is a full card ([`Unmade::Full`]).
pub(crate) fn try_card_room<B: ChainBody, T>(
    body: &mut B,
    what: &'static str,
    site: &'static str,
    ask: u64,
    mut op: impl FnMut(&mut B) -> Result<T, GpuError>,
) -> Result<T, Unmade> {
    let mut err = match op(body) {
        Ok(v) => return Ok(v),
        Err(e) if crate::room::elastic::is_card_oom(&e) => e,
        Err(e) => return Err(Unmade::Failed(e)),
    };
    let mut freed_any = false;
    for attempt in 0..CARD_ROOM_TRIES {
        let want = ask.saturating_mul(1u64 << attempt);
        match body.free_card_room(site, want) {
            Ok(false) => return Err(Unmade::Full(err)),
            Ok(true) => freed_any = true,
            Err(e) => {
                let refused = matches!(e, GpuError::State { .. } | GpuError::Shape { .. });
                let named = GpuError::shape(
                    what,
                    format!(
                        "{site}: out of card memory ({err}) and elastic give-back of {want} B \
                         failed: {e}"
                    ),
                );
                return Err(match refused {
                    true => Unmade::Full(named),
                    false => Unmade::Failed(named),
                });
            }
        }
        match op(body) {
            Ok(v) => return Ok(v),
            Err(e) if crate::room::elastic::is_card_oom(&e) => err = e,
            Err(e) => return Err(Unmade::Failed(e)),
        }
    }
    Err(Unmade::Full(if freed_any {
        GpuError::shape(
            what,
            format!("{site}: still out of card memory after elastic give-back: {err}"),
        )
    } else {
        err
    }))
}

/// Holds when `B` can walk a wide window: more rows than a captured pass takes, read through the
/// pass's one head. Evaluated at compile time by [`GpuModel::step_wide`].
const fn wide_fit<B: WideRows>() {
    assert!(
        B::WIDE_ROWS > MAX_PASS_ROWS,
        "a body's WideRows::WIDE_ROWS is more than MAX_PASS_ROWS"
    );
    assert!(
        matches!(B::HEADS, RowHeads::One),
        "a wide verify reads its rows through the pass's one head (Rows::HEADS is RowHeads::One)"
    );
}

impl<B: Rollback> GpuModel<B> {
    /// Take back the positions from `pos` on ([`Rollback::rollback`]): the
    /// next step runs at `pos`. A step launched ahead is read first
    /// ([`GpuModel::settle_ahead`]): its fault is the call's error.
    pub fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        let _busy = watchdog::busy(&self.watch, watchdog::ROLLBACK, self.reads);
        self.refuse_if_slots_wait("GpuModel::rollback")?;
        self.settle_ahead("GpuModel::rollback")?;
        if pos > self.pos {
            return Err(GpuError::shape(
                "GpuModel::rollback",
                format!("back to position {pos} from {}", self.pos),
            ));
        }
        self.body.rollback_on(&self.gpu, pos)?;
        self.stand_at(pos);
        Ok(())
    }

    /// The model cut to `pos`, for a body whose state holds the position it stands at and its
    /// checkpoints' alone: the empty model at 0 ([`GpuModel::reset`]), else the body's take back
    /// ([`GpuModel::rollback`]), which refuses by name a position that holds neither. The position
    /// the model stands at is the body's to answer too: a call that failed part-way leaves the
    /// model where the call began and the stores elsewhere. Only a body that does not know where
    /// its stores stand ([`Rollback::KNOWS_POS`]) is asked nothing there.
    pub fn cut_checkpointed(&mut self, pos: u32) -> Result<(), GpuError> {
        match pos {
            0 => self.reset(),
            pos if pos == self.pos && !B::KNOWS_POS => Ok(()),
            pos => self.rollback(pos),
        }
    }
}

impl<B: Instrumented> GpuModel<B> {
    /// Fill the first `rows` cache rows of every resident layer and stand at
    /// position `rows` — the state a prompt of `rows` tokens leaves behind,
    /// without decoding one. A prepared cache buys the step shape of a deep
    /// prompt for a copy. This is an instrument: the rows are not what the
    /// model would have written, so the tokens that come out are meaningless.
    ///
    /// It is a step-shape equivalence, not a value one. The step's cost does
    /// not depend on the key values — no kernel branches on them, and the
    /// one value-dependent guard drops keys past the causal limit rather
    /// than reading their size.
    ///
    /// Synchronizes; never inside a capture.
    pub fn seed_depth(&mut self, rows: usize) -> Result<(), GpuError> {
        let _busy = watchdog::busy(&self.watch, watchdog::SEED_DEPTH, self.reads);
        if rows == 0 {
            return Err(GpuError::shape(
                "GpuModel::seed_depth",
                "rows must be at least 1",
            ));
        }
        if rows >= self.ctx_max {
            return Err(GpuError::shape(
                "GpuModel::seed_depth",
                format!(
                    "{rows} seeded rows leave no room for a step in the \
                 resident cache's {} rows",
                    self.ctx_max
                ),
            ));
        }
        let pos = crate::launch_u32("GpuModel::seed_depth", "rows", rows)?;
        self.settle_ahead("GpuModel::seed_depth")?;
        self.body.seed_depth(&self.gpu, rows)?;
        self.stand_at(pos);
        Ok(())
    }
}

impl<B: Probed> GpuModel<B> {
    /// Arm (or disarm) the node-price probe. Like [`GpuModel::set_mode`] this
    /// drops every captured chain — the parked slots' with the live one's —
    /// since the probe changes which launches the
    /// body issues. A probe with either lever set makes the chain a timing
    /// instrument: `skip_quant` leaves activation buffers unwritten, so the
    /// tokens that come out are not the model's answer.
    pub fn set_probe(&mut self, probe: StepProbe) -> Result<(), GpuError> {
        self.body.set_probe(probe)?;
        self.drop_captures();
        Ok(())
    }
}

/// The refusal of a call that needs the output head on a load without it.
fn no_head(what: &'static str) -> GpuError {
    GpuError::state(what, "no output head: this load carries none")
}

/// `block_count` of `file`: the layer count.
pub(crate) fn block_count(file: &Split, what: &'static str) -> Result<usize, GpuError> {
    let n = file
        .arch_get_u64("block_count")
        .ok_or(GpuError::metadata(what, "block_count"))?;
    usize::try_from(n).map_err(|_| GpuError::shape(what, format!("block_count {n}")))
}

/// Refused by name unless the load of the checkpoint folder whose header is `file` is whole: every
/// layer of `0..n_layers` with the head, which the folder holds as a tensor of its own (a head tied
/// to the token embedding is a file's: the part load does not alias it).
fn refuse_partial_folder(
    file: &Split,
    layers: &Range<usize>,
    n_layers: usize,
    head: bool,
) -> Result<(), GpuError> {
    let what = "GpuModel::load_blocks";
    if *layers != (0..n_layers) || !head {
        return Err(GpuError::shape(
            what,
            format!(
                "a checkpoint folder loads the whole model: layers {layers:?} of 0..{n_layers} \
                 with head {head} are a file's"
            ),
        ));
    }
    if head_tensor(file) != HEAD_TENSOR {
        return Err(GpuError::shape(
            what,
            format!(
                "a checkpoint folder with no {HEAD_TENSOR}: a head tied to the token embedding \
                 is a file's"
            ),
        ));
    }
    Ok(())
}

/// The reader of `file`'s one shard, for a caller that reads a single file;
/// a split set of several shards is refused.
pub(crate) fn one_shard<'a>(
    file: &'a Split,
    what: &'static str,
) -> Result<&'a gguf::Gguf, GpuError> {
    match (file.shard_count(), file.shard(0)) {
        (1, Some(g)) => Ok(g),
        (n, _) => Err(GpuError::shape(
            what,
            format!("the file is {n} shards, and this reads one"),
        )),
    }
}

impl<B: Instrumented> Engine for GpuModel<B> {
    fn step(&mut self, tokens: &[u32]) -> Result<u32, GpuError> {
        GpuModel::step(self, tokens)
    }

    fn reset(&mut self) -> Result<(), GpuError> {
        GpuModel::reset(self)
    }

    fn seed_depth(&mut self, rows: usize) -> Result<(), GpuError> {
        GpuModel::seed_depth(self, rows)
    }

    fn pos(&self) -> u32 {
        GpuModel::pos(self)
    }

    fn resident_bytes(&self) -> usize {
        GpuModel::resident_bytes(self)
    }

    fn arch(&self) -> Arch {
        B::arch()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ChainBody, FirstUse, GpuModel, NoHost, PoisonWhy, Resident, Rollback, SlotFault, SlotSet,
        Unmade, beside, load_parts, refuse_partial_folder, refuse_reserve_past, refuse_tier_cols,
        sidecar_unread_note, try_card_room, with_card_room,
    };
    use crate::head::Head;
    use crate::weights::Weights;
    use crate::{Gpu, GpuError};
    use cuda_core::CudaStream;
    use model::arch::Arch;
    use std::ops::Range;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    /// Expert tier cards carry one column a row: a wider page is refused by the count, and one with no tier card is not.
    #[test]
    fn a_page_of_several_columns_hangs_no_tier_card() {
        assert!(refuse_tier_cols(true, 1).is_ok());
        assert!(refuse_tier_cols(false, 8).is_ok());
        let e = refuse_tier_cols(true, 8).expect_err("a tier card under eight columns");
        assert!(e.to_string().contains("8 columns"), "{e}");
    }

    /// A body of no layer whose reset and reset tail each fail on request: what
    /// [`GpuModel::reset`] does around them is the thing under test. It keeps the position its
    /// stores stand at and the take backs asked of it; `KNOWS` is its [`Rollback::KNOWS_POS`].
    /// Its caches grow to `limit` positions (any number without one), each growth kept in `grown`.
    #[derive(Default)]
    struct Toy<const KNOWS: bool = true> {
        fail_reset: bool,
        fail_tail: bool,
        resets: u32,
        tails: u32,
        held: u32,
        cuts: Vec<u32>,
        limit: Option<usize>,
        /// Growths refused whatever the limit, one off each time.
        refusals: usize,
        grown: Vec<(usize, usize)>,
    }

    /// Each sequence is a whole [`Toy`].
    impl super::slots::Slots for Toy {
        type Seq = Toy;

        fn new_seq(&mut self, _: &Gpu) -> Result<Toy, GpuError> {
            Ok(Toy::default())
        }

        fn swap_seq(&mut self, _: &Gpu, seq: &mut Toy) -> Result<(), GpuError> {
            std::mem::swap(self, seq);
            Ok(())
        }

        fn seq_bytes(&self) -> usize {
            0
        }
    }

    impl<const KNOWS: bool> Rollback for Toy<KNOWS> {
        const KNOWS_POS: bool = KNOWS;

        fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
            self.cuts.push(pos);
            self.held = pos;
            Ok(())
        }
    }

    impl<const KNOWS: bool> ChainBody for Toy<KNOWS> {
        type Input = ();
        type Host = NoHost;
        const UNHOSTED_POOL: bloomery_levers::UnhostedPool =
            bloomery_levers::UnhostedPool::NotCarried;

        fn arch() -> Arch {
            Arch::NemotronH
        }

        fn decode_input(&mut self, _: u32, _: u32) -> Result<(), GpuError> {
            Ok(())
        }

        fn grow(&mut self, pos: usize, rows: usize) -> Result<(), GpuError> {
            self.grown.push((pos, rows));
            let refused = self.refusals > 0;
            self.refusals -= usize::from(refused);
            match self.limit {
                limit if refused || limit.is_some_and(|l| pos + rows > l) => {
                    Err(GpuError::NoRoom {
                        what: "the toy's keys",
                        detail: format!("{} positions", pos + rows),
                        source: Box::new(GpuError::state("a page", "card bytes")),
                        asked: 2 << 20,
                        free: Some(0),
                        page: 2 << 20,
                        spill: false,
                    })
                }
                _ => Ok(()),
            }
        }

        fn refresh(&mut self, _: &CudaStream, _: &()) -> Result<(), GpuError> {
            Ok(())
        }

        fn enqueue_chain(&mut self, _: &Gpu, _: &Weights, _: &mut Head) -> Result<(), GpuError> {
            Ok(())
        }

        fn reset(&mut self, _: &Gpu) -> Result<(), GpuError> {
            self.resets += 1;
            if self.fail_reset {
                return Err(GpuError::shape("Toy::reset", "the caches would not clear"));
            }
            Ok(())
        }

        fn reset_tail(&mut self, _: &Gpu, _: u64) -> Result<(), GpuError> {
            self.tails += 1;
            if self.fail_tail {
                return Err(GpuError::shape(
                    "Toy::reset_tail",
                    "the seed would not copy",
                ));
            }
            Ok(())
        }

        fn head_eps(&self) -> f32 {
            1e-6
        }

        fn resident_bytes(&self) -> usize {
            0
        }

        fn layers(&self) -> Range<usize> {
            0..0
        }

        fn host(&mut self) -> Option<&mut NoHost> {
            None
        }
    }

    /// A model over [`Toy`] standing at position 5, its stores at `held`.
    fn toy<const KNOWS: bool>(held: u32) -> GpuModel<Toy<KNOWS>> {
        let mut model = GpuModel::new(Resident {
            gpu: Gpu::new().expect("a Gpu on device 0"),
            weights: Weights::empty(),
            body: Toy {
                held,
                ..Toy::default()
            },
            head: None,
            ctx_max: 16,
        });
        model.stand_at(5);
        model
    }

    /// [`toy`] with one slot poisoned.
    fn toy_at_5() -> GpuModel<Toy> {
        let mut model = toy(5);
        model.poisoned = Some(SlotFault {
            slots: SlotSet::every(1, "test").expect("one slot"),
            why: PoisonWhy::SlotKeep {
                slot: 0,
                error: "planted".to_owned(),
            },
        });
        model
    }

    /// A reset whose body work after the sequence is empty (the K/V give-back's restore and its
    /// seed) fails is a reset of the sequence all the same: the model stands at 0 and lifts its
    /// poison, the error is the tail's by name, and the next reset runs both again. A body that
    /// fails before it has emptied its caches leaves the model where it was and runs no tail.
    /// Mutants: `GpuModel::reset` returning at the tail's error (`?`) before it stands at 0 and
    /// lifts (the position reads 5, the poison stays); the tail run when the body's reset failed
    /// (`tails` reads 1); the reset failing before the body's with the position moved.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_reset_whose_tail_fails_leaves_the_model_at_0() {
        let mut model = toy_at_5();
        model.body.fail_tail = true;
        let e = model.reset().expect_err("the tail's error");
        assert!(
            e.to_string().contains("Toy::reset_tail"),
            "the tail's error, by name: {e}"
        );
        assert_eq!(model.pos(), 0, "the sequence's reset is whole");
        assert!(model.poisoned.is_none(), "the lift ran");
        assert_eq!((model.body.resets, model.body.tails), (1, 1));
        model.stand_at(7);
        model.body.fail_tail = false;
        model.reset().expect("both succeed");
        assert_eq!(
            (model.pos(), model.body.resets, model.body.tails),
            (0, 2, 2)
        );

        let mut model = toy_at_5();
        model.body.fail_reset = true;
        let e = model.reset().expect_err("the body's error");
        assert!(e.to_string().contains("Toy::reset"), "{e}");
        assert_eq!(model.pos(), 5, "a body that did not empty its caches");
        assert!(model.poisoned.is_some(), "and no lift");
        assert_eq!(model.body.tails, 0, "no tail after a failed reset");
    }

    /// A cut to the position the model stands at reaches the body: after a call that failed
    /// part-way the stores stand nowhere while the model stands where the call began, and the cut
    /// puts them back. A body that does not know where its stores stand is asked nothing there,
    /// and is asked for a position below. A cut to 0 is the reset. Mutants: every body asked
    /// nothing at the model's position (the stores stay nowhere); every body asked there.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_cut_to_where_the_model_stands_reaches_the_body() {
        let mut model = toy::<true>(u32::MAX);
        model.cut_checkpointed(5).expect("a cut to the position");
        assert_eq!(model.body.cuts, [5], "the body was asked");
        assert_eq!((model.pos(), model.body.held), (5, 5));
        model.cut_checkpointed(3).expect("a cut below");
        assert_eq!((model.pos(), model.body.held), (3, 3));
        model.cut_checkpointed(0).expect("a cut to 0");
        assert_eq!((model.pos(), model.body.resets), (0, 1));
        assert_eq!(model.body.cuts, [5, 3], "0 is the reset, no take back");

        let mut model = toy::<false>(5);
        model.cut_checkpointed(5).expect("a cut to the position");
        assert!(model.body.cuts.is_empty(), "nothing to ask");
        model.cut_checkpointed(3).expect("a cut below");
        assert_eq!((model.pos(), &model.body.cuts[..]), (3, &[3][..]));
    }

    /// A growth the card has no page for is the selected slot's own error: the slot named over the
    /// room's refusal, the position kept, nothing poisoned. The body is asked for no row past the
    /// context, and for none at its end. Ahead of a round the slots are asked in order up to the
    /// one refused, each at its own position, and the slot selected before is selected after. A
    /// poisoned model is refused as poisoned and asks nothing.
    /// Mutants: `grow` handing the `NoRoom` on; the clamp to the context dropped; `grow_slots`
    /// leaving the refused slot selected, or asking the slots behind it.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_refused_growth_is_the_slots_own() {
        let mut model = toy::<true>(5);
        model.grow(3).expect("three rows");
        model.grow(64).expect("the rows to the context's end");
        model.stand_at(16);
        model.grow(1).expect("no row left to ask for");
        assert_eq!(model.body.grown, [(5, 3), (5, 11)]);

        model.stand_at(5);
        model.add_slots(4).expect("three more slots");
        for (slot, limit) in [(1, 9), (2, 7), (3, 0)] {
            model.select_slot(slot).expect("the slot");
            model.stand_at(7);
            model.body.limit = Some(limit);
        }
        model.select_slot(0).expect("the first slot");
        let e = model
            .grow_slots(&[(0, 1), (1, 2), (2, 1), (3, 1)])
            .expect_err("slot 2 has no page");
        assert!(matches!(e, GpuError::SlotRoom { slot: 2, .. }), "{e}");
        assert!(
            e.to_string().starts_with("slot 2 cannot grow: "),
            "the slot before the room's words: {e}"
        );
        assert!(model.poisoned.is_none(), "nothing ran");
        assert_eq!((model.selected(), model.pos()), (0, 5));
        for (slot, asked) in [(1, &[(7, 2)][..]), (2, &[(7, 1)]), (3, &[])] {
            model.select_slot(slot).expect("the slot");
            assert_eq!((model.pos(), &model.body.grown[..]), (7, asked));
        }

        let mut model = toy_at_5();
        let e = model.grow(1).expect_err("a poisoned model");
        assert!(!matches!(e, GpuError::SlotRoom { .. }), "{e}");
        assert!(model.body.grown.is_empty(), "the body is asked nothing");
    }

    /// A load's parts run in order, each on what the one before made, and a refusal of memory that
    /// no site named says its part's name, whichever part it ends; any other error is as it was.
    ///
    /// FAIL-first: a part without its `oom` in `load_parts` says the driver's code alone.
    #[test]
    fn a_loads_refusal_names_the_part_that_ran_out() {
        let full = || {
            GpuError::from(cuda_core::DriverError(
                cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY,
            ))
        };
        let run = |at: usize, e: &dyn Fn() -> GpuError| {
            let part = |i: usize, made: usize| if at == i { Err(e()) } else { Ok(made + i) };
            load_parts(
                "test",
                &mut Weights::empty(),
                |_| part(1, 0),
                |_, derived| part(2, derived),
                |_, body| part(3, *body),
            )
        };
        assert_eq!(run(0, &full).expect("the load"), (3, 6));
        for (at, part) in [
            (1, "a derived weight"),
            (2, "the body's caches, scratch and graphs"),
            (3, "the output head"),
        ] {
            let e = run(at, &full).expect_err("no memory");
            assert!(crate::is_card_oom(&e), "{e}");
            assert!(e.to_string().contains(&format!(" for {part}: ")), "{e}");
            let e = run(at, &|| GpuError::state("test", "a shape")).expect_err("another");
            assert!(matches!(e, GpuError::State { .. }), "{e}");
        }
    }

    /// A capture the card has no room for ends no call: the call and those after it go on with none
    /// (`None`) and no other is tried until the hold lifts; any other failure is the call's error
    /// and holds nothing back. Mutants: `made` handing [`Unmade::Full`] on as an error; `held_back`
    /// not set.
    #[test]
    fn a_first_use_capture_without_card_room_holds_back_the_next() {
        let full = || Err(Unmade::Full(GpuError::shape("a capture", "a full card")));
        let mut captures = FirstUse::default();
        assert!(captures.open());
        assert_eq!(captures.made("test", Ok(7)).expect("made"), Some(7));
        assert!(captures.open(), "a capture made holds nothing back");
        let none = captures.made::<u32>("test", full()).expect("no error");
        assert_eq!(none, None, "the call runs without it");
        assert!(!captures.open(), "and no later call tries one");
        captures.lift();
        assert!(captures.open());
        let other = Err(Unmade::Failed(GpuError::state("a capture", "other")));
        let e = captures.made::<u32>("test", other).expect_err("the call's");
        assert!(e.to_string().contains("other"), "{e}");
        assert!(captures.open());
    }

    /// A growth the card has no page for takes back the passes of several slots captured on their
    /// first use and asks once more: with one held the growth goes through, the captures of the
    /// load stay and new ones are held back until a reset; with the load's alone the refusal stands
    /// and is asked once. Mutants: `grow` without its second ask; the load's captures dropped too;
    /// `reset` without its lift.
    #[test]
    #[ignore = "needs a CUDA device; `just gate-gpu-lib` runs it on the box"]
    fn hw_a_growth_goes_before_the_first_use_captures() {
        let mut model = toy::<true>(5);
        let empty = model.gpu.capture(|_| Ok(())).expect("an empty graph");
        model.slot_graphs.hold(&[(0, 1), (1, 1)], empty, false);
        let empty = model.gpu.capture(|_| Ok(())).expect("an empty graph");
        model.slot_graphs.hold(&[(1, 1), (2, 1)], empty, true);
        model.body.refusals = 1;
        model.grow(1).expect("the page the dropped capture gave");
        assert_eq!(model.body.grown, [(5, 1), (5, 1)], "asked once more");
        assert_eq!(model.slot_graphs.held(), 1, "the load's stays");
        assert!(!model.first_use.open());

        model.body.refusals = 1;
        let e = model.grow(1).expect_err("nothing left to give");
        assert!(matches!(e, GpuError::SlotRoom { slot: 0, .. }), "{e}");
        assert_eq!(model.body.grown.len(), 3, "asked once");
        assert_eq!(model.slot_graphs.held(), 1);
        model.reset().expect("a reset");
        assert!(model.first_use.open(), "its memory may be the card's again");
    }

    /// A sidecar the load leaves unread is named: no sidecar directory, no paged bytes or an
    /// arena granted say nothing; a sidecar over a paged plan with no arena names its path and
    /// its copy count. Mutant: the arena test dropped, or the copy count left out.
    #[test]
    fn a_sidecar_over_a_plan_with_no_arena_is_named() {
        let side = std::path::Path::new("/m/K.shard-dirs");
        assert_eq!(sidecar_unread_note(None, 0, 100, 0), None);
        assert_eq!(sidecar_unread_note(Some(side), 0, 100, 0), None);
        assert_eq!(sidecar_unread_note(Some(side), 1, 100, 64), None);
        assert_eq!(sidecar_unread_note(Some(side), 1, 0, 0), None);
        let note = sidecar_unread_note(Some(side), 2, 100, 0).expect("a named line");
        assert_eq!(
            note,
            "nvtier: /m/K.shard-dirs names 2 copies, not read: this plan pages through the file \
             mapping (arena=0); the copies are read through the tier's arena (a smaller \
             BLOOMERY_HOST_ROOM, or BLOOMERY_NVTIER_BYTES)"
        );
    }

    /// Buffers at the plan's reserve pass; one byte past it is refused by name with both figures
    /// and what the buffers are. Mutant: the comparison read `>=`, or reversed.
    #[test]
    fn made_bytes_past_the_reserve_are_refused_by_name() {
        refuse_reserve_past("w", "pass buffers", 100, 100, "the rows").expect("at the reserve");
        let err = refuse_reserve_past("w", "pass buffers", 100, 101, "the rows")
            .expect_err("one byte past the reserve")
            .to_string();
        assert_eq!(
            err,
            "w: the load's pass buffers hold 101 device bytes (the rows); the plan reserves 100 \
             for them"
        );
    }

    /// A reserve-only member after the stage card (the card a draft sits on) is no expert tier: a
    /// one-card run passes with it and keeps the stage card's layers and the context. Mutant: the
    /// check read `machine.tiers.is_empty()`.
    #[test]
    fn a_reserve_only_member_passes_the_one_card_run() {
        use model::placement::workstation::{
            A6000, NO_TIER_BATCH, RTX_3090, draft_reserve, plan_holding,
        };
        use model::placement::{Device, KvBytes, ModelTensors, plan_with};
        struct NoKv;
        impl KvBytes for NoKv {
            fn layer_bytes(&self, _: usize, _: u64) -> u64 {
                0
            }
        }
        let model = ModelTensors {
            tensors: Vec::new(),
            layers: 3,
            experts: 8,
            experts_used: 2,
            bf16_words: |_| false,
            dense_slab: None,
        };
        let held = plan_holding(
            3,
            A6000,
            &[],
            &[RTX_3090],
            Some(draft_reserve(Device::Card(1), 7)),
            NO_TIER_BATCH,
        )
        .expect("a holder after the stage card");
        let plan = plan_with(&model, &held, 16, &NoKv, None).expect("the holder's plan");
        let run = super::one_card_run("t", &plan, 0, 3).expect("a holder is no expert tier");
        assert_eq!(run, (0..3, 16));
    }

    /// A folder's part load reads every layer and a head of its own: a part of the layers, no
    /// head, and a head tied to the token embedding are each refused by name, and the whole model
    /// with `output.weight` passes. Mutant: the tied-head comparison dropped, or the layer range
    /// compared with `<`.
    #[test]
    fn a_folder_loads_every_layer_and_a_head_of_its_own() {
        use gguf::Split;
        use gguf::write::{Layout, TensorDecl};
        let header = |names: &[&str]| {
            let tensors = names
                .iter()
                .map(|name| TensorDecl {
                    name: (*name).into(),
                    dims: vec![32],
                    type_id: gguf::GgmlType::F32.as_u32(),
                    nbytes: 128,
                })
                .collect();
            let layout = Layout::new(&[], tensors).expect("a layout");
            Split::header_only(std::env::temp_dir().join("model-folder-toy.gguf"), &layout)
                .expect("a header")
        };
        let own = header(&["token_embd.weight", "output.weight"]);
        let tied = header(&["token_embd.weight"]);
        refuse_partial_folder(&own, &(0..4), 4, true).expect("every layer and its own head");
        for (file, layers, head, want) in [
            (&own, 0..3, true, "layers 0..3 of 0..4"),
            (&own, 0..4, false, "with head false"),
            (&tied, 0..4, true, "a head tied to the token embedding"),
        ] {
            let e = refuse_partial_folder(file, &layers, 4, head)
                .expect_err(want)
                .to_string();
            assert!(e.contains(want), "{e}");
        }
    }
    /// The background of a load runs while its foreground does: the foreground waits for a
    /// flag only the background sets, so a load that ran them one after the other would time
    /// the wait out. Both results come back, the foreground's first. Mutant: `beside` runs
    /// the foreground before it starts the helper.
    #[test]
    fn the_host_set_walk_runs_beside_the_card_side() {
        let started = AtomicBool::new(false);
        let (seen, background, waited) = beside(
            "beside",
            || {
                started.store(true, Ordering::SeqCst);
                Ok(7u32)
            },
            || {
                let until = Instant::now() + Duration::from_secs(10);
                while !started.load(Ordering::SeqCst) {
                    if Instant::now() >= until {
                        return false;
                    }
                    std::thread::yield_now();
                }
                true
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            seen,
            "the background had not started while the foreground ran"
        );
        assert_eq!(background.unwrap_or_else(|e| panic!("{e}")), 7);
        assert!(waited < Duration::from_secs(10), "{waited:?}");
    }

    /// `with_card_room` retries lazy non-K/V card allocations after asking the body's
    /// elastic residency machine for card room (doubling on a second OOM), leaves
    /// non-OOM errors untouched, and passes the original OOM through when the body
    /// holds no elastic machine.
    #[test]
    fn with_card_room_retries_oom_doubles_and_preserves_other_errors() {
        struct ElasticToy {
            has_machine: bool,
            fail_free: bool,
            asks: Vec<(&'static str, u64)>,
        }
        impl ChainBody for ElasticToy {
            type Input = ();
            type Host = NoHost;
            const UNHOSTED_POOL: bloomery_levers::UnhostedPool =
                bloomery_levers::UnhostedPool::NotCarried;
            fn arch() -> Arch {
                Arch::NemotronH
            }
            fn decode_input(&mut self, _: u32, _: u32) -> Result<(), GpuError> {
                Ok(())
            }
            fn refresh(&mut self, _: &CudaStream, _: &()) -> Result<(), GpuError> {
                Ok(())
            }
            fn enqueue_chain(
                &mut self,
                _: &Gpu,
                _: &Weights,
                _: &mut Head,
            ) -> Result<(), GpuError> {
                Ok(())
            }
            fn reset(&mut self, _: &Gpu) -> Result<(), GpuError> {
                Ok(())
            }
            fn head_eps(&self) -> f32 {
                1e-6
            }
            fn resident_bytes(&self) -> usize {
                0
            }
            fn layers(&self) -> Range<usize> {
                0..0
            }
            fn host(&mut self) -> Option<&mut NoHost> {
                None
            }
            fn free_card_room(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
                self.asks.push((site, want));
                if !self.has_machine {
                    return Ok(false);
                }
                if self.fail_free {
                    return Err(GpuError::shape("ElasticToy", "at floor"));
                }
                Ok(true)
            }
        }
        let drv_oom = || GpuError::Driver {
            op: Some("cuGraphInstantiateWithFlags"),
            source: cuda_core::DriverError(cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY),
        };

        // 1. Succeeds on 2nd retry after doubling ask (64 -> 128).
        let mut t = ElasticToy {
            has_machine: true,
            fail_free: false,
            asks: Vec::new(),
        };
        let mut calls = 0usize;
        let got = with_card_room(&mut t, "test", "capture", 64, |_| {
            calls += 1;
            if calls < 3 { Err(drv_oom()) } else { Ok(42) }
        })
        .expect("succeeds after second elastic give-back");
        assert_eq!(got, 42);
        assert_eq!(t.asks, [("capture", 64), ("capture", 128)]);

        // 2. Non-OOM error does not call free_card_room.
        let mut t = ElasticToy {
            has_machine: true,
            fail_free: false,
            asks: Vec::new(),
        };
        let e = with_card_room(&mut t, "test", "capture", 64, |_| -> Result<(), _> {
            Err(GpuError::state("op", "other"))
        })
        .expect_err("non-OOM passes through");
        assert!(e.to_string().contains("other"), "{e}");
        assert!(t.asks.is_empty());

        // 3. Body with no machine returns the original OOM untouched.
        let mut t = ElasticToy {
            has_machine: false,
            fail_free: false,
            asks: Vec::new(),
        };
        let e = with_card_room(&mut t, "test", "heads", 64, |_| -> Result<(), _> {
            Err(drv_oom())
        })
        .expect_err("original OOM stands");
        assert!(matches!(e, GpuError::Driver { .. }), "{e}");
        assert_eq!(t.asks, [("heads", 64)]);

        // The host's memory running out gives no expert back: the error stands, no full card.
        let mut t = ElasticToy {
            has_machine: true,
            fail_free: false,
            asks: Vec::new(),
        };
        let e = try_card_room(&mut t, "test", "best", 64, |_| -> Result<(), _> {
            Err(crate::room::elastic::no_pinned(
                "cuMemAllocHost (the best logits)",
                4096,
                cuda_core::DriverError(cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY),
            ))
        })
        .expect_err("the host's refusal");
        assert!(t.asks.is_empty(), "the machine is not asked: {:?}", t.asks);
        let Unmade::Failed(e) = e else {
            panic!("the card is not full: {e:?}");
        };
        assert!(e.to_string().contains("page-locked host memory"), "{e}");

        // 4. Machine refusal is named alongside the original OOM.
        let mut t = ElasticToy {
            has_machine: true,
            fail_free: true,
            asks: Vec::new(),
        };
        let e = with_card_room(&mut t, "test", "capture", 64, |_| -> Result<(), _> {
            Err(drv_oom())
        })
        .expect_err("machine refusal named");
        let msg = e.to_string();
        assert!(msg.contains("at floor") && msg.contains("capture"), "{msg}");

        // 5. The three refusals above are a full card; any other failure is not.
        for (has_machine, fail_free) in [(false, false), (true, true), (true, false)] {
            let mut t = ElasticToy {
                has_machine,
                fail_free,
                asks: Vec::new(),
            };
            let e = try_card_room(&mut t, "test", "capture", 64, |_| -> Result<(), _> {
                Err(drv_oom())
            })
            .expect_err("no room");
            assert!(
                matches!(e, Unmade::Full(_)),
                "{has_machine} {fail_free}: {e:?}"
            );
        }
        let e = try_card_room(&mut t, "test", "capture", 64, |_| -> Result<(), _> {
            Err(GpuError::state("op", "other"))
        })
        .expect_err("another failure");
        assert!(matches!(e, Unmade::Failed(_)), "{e:?}");
    }
}
