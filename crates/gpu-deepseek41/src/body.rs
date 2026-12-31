//! The DeepSeek-V4.1 chain body ([`Body`], the [`ChainBody`] of
//! [`Deepseek41Model`]): every buffer one decode step reads or writes,
//! allocated once when the body loads by its placement plan and none of them
//! per step, each sized from the file's hyperparameters, never from layer
//! numbers:
//!
//! - per layer, the raw window ring: `min(ctx_max, window)` latent rows in
//!   f16, the row of cell `c` in slot `c % window`;
//! - the rings' shadows, in host memory the card writes ([`Shadows`]: a host
//!   room per layer, backed as far as the positions reached, or on a device
//!   that cannot back a host page one page-locked allocation): per layer
//!   `ctx_max` rows of the same f16 bits, the row of cell `c` in row `c`,
//!   written by the same append and read only when a cut restores the ring
//!   ([`Body::rollback`]);
//! - per layer that owns a compressor, its compressed rows (`⌈ctx_max /
//!   ratio⌉` latent rows in f16) and, above ratio 1, its state: the `ratio`
//!   latest latent projections in f32, values and scores (a ratio-1 group is
//!   its one row: nothing pools); per layer that owns index keys, as many
//!   rows of index key in f16;
//! - the hyper-connection streams and the folded input as ping-pong pairs, so
//!   each sub-layer reads one and writes the other and no copy node sits
//!   between sub-layers;
//! - the device copy of the step image ([`crate::params`]);
//! - the slot map: per layer and expert id, the slot of the card's routed
//!   stack that holds the expert, or [`HOST`](bloomery_gpu::hybrid::HOST) — filled from the plan's
//!   segments, so moving an expert between the card and the host changes
//!   this map and not the code; the chain reads its card copy and the host
//!   tier its host copy ([`SlotMap`]);
//! - per layer that runs the indexer, its list: the compressed rows its
//!   stream's layers attend this step, [`AttnChain::list_len`] entries;
//! - the host tier ([`Hybrid`]): the join buffers, the host experts, the
//!   slot map's host copy, the load's host set and the prompt batch's host
//!   copies;
//! - the three chain pieces ([`crate::chain`]) with their scratch.
//!
//! One step ([`ChainBody::enqueue_chain`]), in the order the dump's nodes
//! fix: the attention piece's gather of the step words; the embedding
//! broadcast into the streams and layer 0's input; then per layer the engram
//! step where the layer carries a site, the attention sub-layer and the MoE
//! sub-layer, whose HC_POST folds the next sub-layer's input except before an
//! engram layer and after the last layer; last the streams' collapse into the
//! head. Each engram site's token-only work runs in the host-leg shadow of the
//! MoE sub-layer before the site's layer: it reads the step image alone, and
//! the site's engram step is its first reader. The host half of a
//! step ([`ChainBody::decode_input`]) plans it, reads its embedding row from
//! the file while a helper thread reads its engram rows ([`StepRows`]), and
//! builds its image; the rows reach the card after the launch
//! ([`RowsArrival`]): the first site's token-only work waits on a host flag
//! and copies them in, and the host delivers them before it serves the
//! replay's host tier ([`HostServed::serve_captured`]).
//!
//! Both the step and the pair pass are one walk of the schedules' overlap
//! (`runtime::sched::walk`) over the layer program in [`program`]. The pair
//! pass ([`Body::enqueue_pair`]) runs two tokens as rows one layer apart on
//! the same launches, so the host tier serves one row's layer while the card
//! runs the other's: each row has its own streams, folds, image
//! copy and lists, and each piece its own row of the buffers a layer leaves
//! for later; the caches are shared, written by row 0 before row 1 reads
//! them. [`Body::rollback`] cuts the positions back to any point
//! [`Body::keep_point`] grants.
//!
//! A draft's feature tap ([`attach_features`]) adds, per row, one launch
//! after the MoE sub-layer of each layer before a tapped layer: the mean of
//! the four streams that layer leaves, into the row's feature buffer, which
//! [`Body::read_features`] brings to the host. Without it the step is the
//! same launches as before, and none of its buffers exist.
//!
//! The body has no synthetic depth (it is not
//! [`bloomery_gpu::model::Instrumented`]): one would have to fill the rings,
//! the compressed rows, the index keys and the states consistently with each
//! other.

use bloomery_gpu::DeviceBufferRaw;
use std::collections::BTreeMap;
use std::convert::Infallible;
use std::mem::ManuallyDrop;
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use bloomery_gpu::head::Head;
use bloomery_gpu::host::node::{NodeFamily, NodeOpen};
use bloomery_gpu::host::nvtier::NvTier;
use bloomery_gpu::host::rank::Sums;
use bloomery_gpu::host::run::HostRun;
use bloomery_gpu::host::served::{ResidencyParts, TierBody};
use bloomery_gpu::host::swap::{PassReport, Residency};
use bloomery_gpu::host::swap_source::{FileSwap, ResidencyGlue, ResidencySpec};
use bloomery_gpu::host::tier::{ReplyRows, TierAct, TierCard, TierSet, TierShape};
use bloomery_gpu::host::{PassKind, refuse_tier_count};
use bloomery_gpu::hybrid::{
    Boundary, BoundaryShape, Chain, HostResidency, Hybrid, SlotMap, refuse_expert_tiers,
};
use bloomery_gpu::model::{ChainBody, HostServed, Resident, Rollback, Rows};
use bloomery_gpu::route_dial::{Beside, DraftRows, RouteDials, RouteSetup};
use bloomery_gpu::weights::Weights;
use bloomery_gpu::{
    CardKeep, DeviceTensor, Elastic, ElasticBody, ElasticStats, FilledBytes, FreedBytes,
    GiveBackState, GivePhases, Gpu, GpuError, GpuModel, HostGrowBook, HostGrowStats, HostYieldMove,
    HostYielder, KvBacking, KvGiveback, KvRoomBody, PartedBuffer, RoomTensor, capturing, fit_rooms,
    free_for_card, give_back_at_reset, kv_backing, window,
};
use bloomery_levers::{BonusPick, ChurnHosting, HostCfg, KvHost, PrefillBulk, ResidencyAt};
use cuda_core::{CudaStream, DeviceBuffer, DeviceCopy, IntoResult, PinnedHostBuffer, sys};
use gguf::Split;
use model::arch::Arch;
use model::arch::deepseek41::host;
use model::arch::deepseek41::hparams::Hparams;
use model::arch::deepseek41::kv::{KEYS, KvLayout, ROWS};
use model::arch::deepseek41::place::PlanInputs;
use model::arch::deepseek41::plan::{Planner, StepPlan};
use model::arch::deepseek41::roles;
use model::arch::deepseek41::tp::{self, TpUnits};
use model::arch::kv_quant::KvSideFmt;
use model::moe::UNION_MAX_COLS;
use model::part::{Source, StoredRows, Take};
use model::placement::accepts::{self, Program};
use model::placement::workstation::{HostRead, load_plan_room};
use model::placement::{
    CardFormat, KvBytes, KvDefault, Machine, ModelTensor, ModelTensors, Plan, PlanLevers, Role,
};
use runtime::reseat::Policy;
use runtime::stores::{Access, PosBuf, PosLayout};

use crate::chain::attn::{
    AttnChain, AttnIo, AttnTaps, Compressed, Selection, SourceIo, join_projections,
};
use crate::chain::ffn::{
    CardStacks, Ds41Tier, FfnIo, FfnPiece, FfnTaps, GoFront, ShadowWork, TierPiece, host_first,
    host_widths,
};
use crate::chain::glue::{EngramKv, EngramStep, Glue, RowsArrival, RowsLevers, StepRows};
use crate::params::{ImageDims, ImageLayout, StepImage, rope_specs};
use crate::swap;
use bloomery_gpu::hc::{HC_STREAMS, HcKernels};

mod ced;
mod prefill;
mod program;
mod seq;
mod slots;
mod snap;
pub use bloomery_gpu::media::MediaSpan;
pub use ced::{CedLayer, CedState, LayerNeed, Need, exact};
use prefill::CallPart;
pub use prefill::{
    BULK_FROM, BatchObserver, BatchSeam, BatchSeamKind, CHUNK, FeatureRows, FeatureSink, MediaKind,
    PrefillMode, PrefillStats, PromptCounts, RouteTap, Span41, T_MAX, batch_count, batches,
    prefill, prefill_media, prefill_media_observed, prefill_observed, prefill_unread, prefill_with,
    prepare_media, prepare_prefill, prompt_part,
};
pub use seq::{KeepLimit, Seq};
use seq::{OpenCall, RowSeqs};
pub use snap::{
    SeqSnapshot, StateFail, check_state_head, restore_state, restore_state_chunked, resume,
    save_state, save_state_chunked, snapshot, snapshot_size,
};

/// The V4.1 engine: the shared skeleton over this body.
pub type Deepseek41Model = GpuModel<Body>;

/// Which call opens on the body ([`Body::admit`]): a step's input, or a
/// prompt group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Step,
    Group,
}

/// What a tiered load's slot-map check before any upload is named as in its
/// refusal ([`Body::open_placed_tiered`]): an expert on two devices, among
/// the rest of [`SlotMap::of_plan`]'s rules.
pub const TIER_MAP_BEFORE_UPLOAD: &str = "deepseek41 Body::open_placed_tiered (before upload)";

/// What a step refused at its entry ([`Body::admit`]) is named as: a step
/// after a failed service, a lost tier card among them, is refused under
/// this name before it enqueues anything.
pub const DECODE_INPUT: &str = "deepseek41 Body::decode_input";

/// Tokens one decode step runs.
pub const STEP_TOKENS: usize = 1;

/// Rows of the pair pass ([`Body::enqueue_pair`]): tokens `t` and `t + 1`
/// one layer apart. The one-token step runs on row 0.
pub const PAIR_ROWS: usize = 2;

/// The V4.1 body's own levers, parsed once by the binary
/// ([`OpenCfg::from_levers`]) and held by the body from its load.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyLevers {
    /// A prompt call runs the CED triangle where the file allows it
    /// (`BLOOMERY_CED`).
    pub ced: bool,
    /// How a binary feeds a prompt (`BLOOMERY_PREFILL`); under the batch
    /// feed a tiered load makes the prompt batch's buffers itself
    /// ([`Body::open_placed_tiered`]).
    pub prefill: PrefillMode,
    /// Batches a prompt group holds, 1 to `bloomery_levers::PREFILL_GROUP_MAX`
    /// (`BLOOMERY_PREFILL_GROUP`); the load refuses any other.
    pub group: usize,
    /// The most positions a bulk prompt pass holds (`BLOOMERY_PREFILL_BULK`):
    /// a load whose lever names them runs them or is refused, an unset one runs
    /// the default's where it can ([`Body::bulk_line`]).
    pub bulk: PrefillBulk,
    /// The fewest ids of a prompt an unset `bulk` runs in a pass, and that
    /// pass's fewest rows: `None` for what the file's experts give, which the
    /// load puts here. A gate names it on a file whose experts' slots lend no
    /// pass of that many rows its room.
    pub bulk_from: Option<usize>,
    /// Positions a prompt batch holds at most, 1 to [`T_MAX`]
    /// (`BLOOMERY_PREFILL_CUT`); the load refuses any other.
    pub cut: usize,
    /// The step rows' levers.
    pub rows: RowsLevers,
    /// The host tier's load settings: what the placed load does to the host
    /// set and the card segments' pages, and whether the host tier reads the
    /// r8 sidecar.
    pub host: HostCfg,
    /// Adaptive expert residency (`BLOOMERY_RESIDENCY`): `off` keeps the
    /// load's slot map; otherwise the load holds the churn pool in its host
    /// set and runs the residency machine over the stage card ([`swap`]).
    pub residency: Residency,
    /// A prompt call streams its hottest host experts into the residency's
    /// pool (`BLOOMERY_HOSTSTREAM`, [`prefill`]); only under a residency.
    pub hoststream: bool,
    /// The pick of the card's experts behind a bulk pass (`BLOOMERY_RESEAT`): unset, the most used of the
    /// call's last rows whatever a move costs, where the calls stream (`hoststream`); `None` for none.
    pub reseat: Option<Policy>,
    /// The router dials of the decode step's front (`BLOOMERY_ROUTE_RESIDENT_BONUS`,
    /// `BLOOMERY_ROUTE_TOPK`): off is the model's own routing, bit for bit; an unset bonus is
    /// resolved where the load knows its slot map ([`FfnPiece::set_route_dials`]).
    pub route: RouteDials,
    /// Storage format of compressed stream rows (`F16` by default; window ring, index keys, and
    /// host shadow stay FP16).
    pub comp_kv: KvSideFmt,
}

impl BodyLevers {
    /// [`BodyLevers::bulk_from`], [`BULK_FROM`] before the load read the file's
    /// experts.
    fn bulk_from_ids(&self) -> usize {
        self.bulk_from.unwrap_or(BULK_FROM)
    }

    /// The levers a load takes together, else refused by name: a feed of one
    /// decode step per prompt id under the residency machine, or beside a bulk
    /// pass. Each such step ends as a decode pass that keeps its row
    /// (`GpuModel::step`), so the rule would count the prompt's positions as
    /// decode rows, where the prompt call keeps 0; and no call runs a bulk pass,
    /// whose room the plan would still take from the card's experts.
    pub fn check(&self) -> Result<(), GpuError> {
        self.check_feed(self.prefill)
    }

    /// The most positions a bulk pass of this load holds, 0 for no pass: with
    /// the residency off no owner lends a slot, so an unset lever runs none.
    #[must_use]
    pub fn bulk_rows(&self) -> usize {
        match (self.bulk, self.residency) {
            (PrefillBulk::Unset, Residency::Off) => 0,
            (bulk, _) => bulk.rows(),
        }
    }

    /// [`BodyLevers::check`] of a load that feeds its prompts by `prefill`.
    fn check_feed(&self, prefill: PrefillMode) -> Result<(), GpuError> {
        refuse_steps_under_residency(prefill, self.residency)?;
        refuse_steps_under_bulk(prefill, self.bulk)
    }
}

/// [`BodyLevers::check`]'s rule over the feed and the bulk pass's lever.
fn refuse_steps_under_bulk(prefill: PrefillMode, bulk: PrefillBulk) -> Result<(), GpuError> {
    let steps = (prefill == PrefillMode::Steps).then_some("BLOOMERY_PREFILL=steps");
    bloomery_levers::bulk_beside_steps(bulk, steps).map_err(|e| GpuError::Shape {
        what: "BLOOMERY_PREFILL",
        detail: e.to_string(),
    })
}

/// [`BodyLevers::check`]'s rule over the feed and the residency.
fn refuse_steps_under_residency(
    prefill: PrefillMode,
    residency: Residency,
) -> Result<(), GpuError> {
    match (prefill, residency) {
        (PrefillMode::Steps, Residency::Mid { .. }) => Err(GpuError::Shape {
            what: "BLOOMERY_PREFILL",
            detail: "steps beside BLOOMERY_RESIDENCY: each prompt id would end a decode pass \
                     the residency rule counts, where the prompt call keeps 0 rows; use \
                     BLOOMERY_PREFILL=batch or BLOOMERY_RESIDENCY=off"
                .to_string(),
        }),
        _ => Ok(()),
    }
}

/// `BLOOMERY_RESEAT` as the load takes it, its prompts' own streaming (`hoststream`) resolved: unset
/// follows it, and a number without a residency is refused by name.
fn reseat_under(
    set: Option<u32>,
    hoststream: bool,
    residency: Residency,
) -> Result<Option<Policy>, GpuError> {
    let Some(tokens) = set else {
        return Ok(hoststream.then_some(Policy::Replace));
    };
    let policy = NonZeroU32::new(tokens).map(|tokens| Policy::Pays { tokens });
    if policy.is_some() && residency == Residency::Off {
        return Err(GpuError::State {
            what: "BLOOMERY_RESEAT",
            missing: "a residency (BLOOMERY_RESIDENCY=mid-p<P>-s<S>), whose machine moves the experts",
        });
    }
    Ok(policy)
}

/// `BLOOMERY_HOSTSTREAM` as the load takes it: unset follows the residency
/// (on under one, off without one), and `on` without one is refused by name.
fn hoststream_under(set: Option<bool>, residency: Residency) -> Result<bool, GpuError> {
    match (set, residency) {
        (Some(true), Residency::Off) => Err(GpuError::State {
            what: "BLOOMERY_HOSTSTREAM=on",
            missing: "a residency (BLOOMERY_RESIDENCY=mid-p<P>-s<S>): the streamed experts go \
                      into its churn pool",
        }),
        (Some(on), _) => Ok(on),
        (None, r) => Ok(r != Residency::Off),
    }
}

/// What [`open`] takes besides the file, the placement and the context: the
/// body's levers and the placement's.
#[derive(Clone, Debug)]
pub struct OpenCfg {
    /// The body's levers, which it holds from its load.
    pub body: BodyLevers,
    /// The placement's levers the plan is made under.
    pub place: PlanLevers,
    /// The page a host-capable room takes ([`PlanInputs::kv_host_page`]), when the binary read
    /// it already; none, and a plan under `spill` or `all` reads it from the stage card
    /// ([`OpenCfg::page_inputs`]).
    pub kv_host_page: Option<u64>,
    /// The host room the plan is made at, with the reading that decided it, stated instead of
    /// read from this machine: a gate's emulation of a smaller host (read
    /// [`HostRead::Given`], a room a plan takes as it is), or the room a seat's own plans were
    /// made at, so the load plans from the room its unset residency word was resolved against
    /// and not from a reading of its own. `None` reads this machine's.
    pub host_room: Option<(u64, HostRead)>,
    /// The bulk pass's plan terms where an earlier plan of this load counted others than the
    /// levers beside them now say ([`OpenCfg::with_bulk_of`]).
    pub plan_bulk: Option<(usize, bool)>,
}

impl OpenCfg {
    /// The open's levers of a binary's one parse (`bloomery_levers::at_main`)
    /// for a load the residency machine does not run over, where
    /// `BLOOMERY_RESIDENCY` unset is `off`.
    pub fn from_levers(levers: &bloomery_levers::Levers) -> Result<OpenCfg, GpuError> {
        OpenCfg::from_levers_at(levers, ResidencyAt::FIXED)
    }

    /// [`OpenCfg::from_levers`] for a load at `at`: `BLOOMERY_RESIDENCY`
    /// unset resolves there (`bloomery_levers::residency_unset`), and
    /// `BLOOMERY_HOSTSTREAM` unset follows what it resolved to.
    pub fn from_levers_at(
        levers: &bloomery_levers::Levers,
        at: ResidencyAt,
    ) -> Result<OpenCfg, GpuError> {
        let residency = Residency::parse(levers.residency_at(at).word)?;
        OpenCfg::from_levers_with(levers, residency)
    }

    /// [`OpenCfg::from_levers_at`] under a residency the caller resolved:
    /// the word it resolved to against the plan the load runs
    /// (`bloomery_levers::residency_at_plan`, called by the V4.1 binaries on
    /// the plan they are about to load by), or the set word as it is;
    /// `BLOOMERY_HOSTSTREAM` unset follows the residency handed in.
    pub fn from_levers_with(
        levers: &bloomery_levers::Levers,
        residency: Residency,
    ) -> Result<OpenCfg, GpuError> {
        const WHAT: &str = "deepseek41 OpenCfg";
        let prefill = PrefillMode::from_name(levers.prefill()).ok_or(GpuError::State {
            what: "BLOOMERY_PREFILL",
            missing: "batch or steps",
        })?;
        let bulk = match levers.prefill_bulk() {
            // No prompt call runs, so the plan counts nothing for one.
            PrefillBulk::Unset if prefill == PrefillMode::Steps => PrefillBulk::Off,
            b => b,
        };
        prefill::check_bulk(bulk)?;
        let hoststream = hoststream_under(levers.hoststream(), residency)?;
        let draft = levers.draft().is_some_and(|w| w != "off");
        // A draft's verify pair takes the bonus row by row as two steps would (`walk_pair` runs each
        // row's `FfnPiece::enqueue_go_front`), so its picks are the plain steps' over the same card
        // experts at the same bonus, set or the family's own. A draft that takes card room leaves
        // fewer of them, which moves the picks under any bonus but 0.
        let route = RouteDials::from_levers(levers);
        let body = BodyLevers {
            ced: levers.ced(),
            prefill,
            group: levers.prefill_group(),
            bulk,
            bulk_from: None,
            cut: levers.prefill_cut(),
            rows: RowsLevers::from_levers(levers),
            host: levers.host(),
            residency,
            hoststream,
            reseat: reseat_under(levers.reseat(), hoststream, residency)?,
            route,
            comp_kv: KvSideFmt::F16,
        };
        let route_files = levers.route_mask().is_some() || levers.route_census().is_some();
        if (body.route.topk().is_some() || route_files) && draft {
            return Err(GpuError::Shape {
                what: "BLOOMERY_ROUTE_*",
                detail: "beside BLOOMERY_DRAFT: no gate holds a verify pair to the step under the \
                         top-k cut, the mask or the census; use BLOOMERY_DRAFT=off or unset them"
                    .to_string(),
            });
        }
        body.check()?;
        Ok(OpenCfg {
            body,
            place: PlanLevers::from_levers(levers).map_err(|e| GpuError::plan(WHAT, e))?,
            kv_host_page: None,
            host_room: None,
            plan_bulk: None,
        })
    }

    /// `self` with the K/V levers `levers` leaves unset taken from a server's `default`
    /// ([`PlanLevers::resolve_kv`]): the floor the experts are spread at and the backing of the
    /// selected rows. The load's rooms take the backing from the plan, so the plan and the
    /// body read one word.
    #[must_use]
    pub fn with_kv_default(self, levers: &bloomery_levers::Levers, default: KvDefault) -> OpenCfg {
        let host = levers.kv_host_set().and_then(KvHost::parse);
        OpenCfg {
            place: self.place.resolve_kv(levers.kv_floor_set(), host, default),
            ..self
        }
    }

    /// `self` with the host-capable room's page a binary read once
    /// ([`PlanInputs::kv_host_page`]), for every plan the load makes.
    #[must_use]
    pub fn with_kv_host_page(self, page: Option<u64>) -> OpenCfg {
        OpenCfg {
            kv_host_page: page,
            ..self
        }
    }

    /// `self` with the plan's host room stated as `room` bytes, taken as given
    /// ([`OpenCfg::host_room`]).
    #[must_use]
    pub fn with_host_room(self, room: u64) -> OpenCfg {
        self.with_host_reading((room, HostRead::Given))
    }

    /// `self` with the plan's host room stated as `reading`, bytes and the reading that decided
    /// them ([`OpenCfg::host_room`]): the room a seat's plans were made at
    /// ([`PlanInputs::room`]).
    #[must_use]
    pub fn with_host_reading(self, reading: (u64, HostRead)) -> OpenCfg {
        OpenCfg {
            host_room: Some(reading),
            ..self
        }
    }

    /// The plan's terms of a bulk pass: [`PlanInputs::prompt_bulk`] and
    /// [`PlanInputs::prompt_bulk_lent`].
    fn bulk_terms(&self) -> (usize, bool) {
        self.plan_bulk
            .unwrap_or((self.body.bulk_rows(), self.body.residency != Residency::Off))
    }

    /// `self` counting a bulk pass in its plans as `planned` did, the cfg of the plan an unset
    /// residency word was resolved against: a word that came to `off` there runs no unset
    /// lever's pass, and the load still places the experts that plan did.
    #[must_use]
    pub fn with_bulk_of(self, planned: &OpenCfg) -> OpenCfg {
        OpenCfg {
            plan_bulk: Some(planned.bulk_terms()),
            ..self
        }
    }

    /// Give `inputs` the host room the cfg states ([`OpenCfg::host_room`]) in place of the one
    /// they read from this machine; with none stated the room is left as it is. The one place a
    /// stated room enters a plan's inputs, and with it the positions of a bulk prompt pass
    /// ([`BodyLevers::bulk_rows`]), whose group and buffers the plan's prompt term counts: every
    /// plan of a load is made from inputs that went through here, so they place the same experts.
    pub fn state_room(&self, inputs: &mut PlanInputs) {
        inputs.room = load_plan_room(self.host_room.as_ref(), inputs.room.clone());
        (inputs.prompt_bulk, inputs.prompt_bulk_lent) = self.bulk_terms();
    }

    /// Give `inputs` the page a plan under `spill` or `all` rounds the host-able rows at: the
    /// one the binary read, else the stage card's (`machine`'s first card) host page. Under
    /// `off` the plan reads none.
    pub fn page_inputs(&self, inputs: &mut PlanInputs, machine: &Machine) -> Result<(), GpuError> {
        if self.place.kv_host == KvHost::Off || inputs.kv_host_page.is_some() {
            return Ok(());
        }
        let page = match self.kv_host_page {
            Some(page) => page,
            None => {
                let stage = machine.cards.first().ok_or(GpuError::State {
                    what: "BLOOMERY_KV_HOST",
                    missing: "a stage card to read the host page from",
                })?;
                let ordinal = Gpu::resolve_card(&stage.name, stage.device)?;
                u64::try_from(bloomery_gpu::host_page(ordinal)?).map_err(|_| GpuError::State {
                    what: "BLOOMERY_KV_HOST",
                    missing: "a host page that fits u64",
                })?
            }
        };
        inputs.kv_host_page = Some(page);
        Ok(())
    }

    /// Store compressed stream rows in `comp_kv` (`f16`, `q8_0`, `hq4_1`, `hq4`, or `hq3`).
    #[must_use]
    pub fn with_comp_kv(mut self, comp_kv: KvSideFmt) -> Self {
        self.body.comp_kv = comp_kv;
        self
    }
}

/// What a placed load hands the V4.1 body ([`Body::open_placed`]): the
/// hyperparameters the plan was made from, and the body's levers.
#[derive(Clone, Debug)]
pub struct BodyMeta {
    pub hp: Hparams,
    pub levers: BodyLevers,
}

/// The whole V4.1 model on this machine's placement `machine`: the file's
/// headers read once ([`Hparams`]), its tensors classified and planned at
/// `ctx_max` positions under `cfg`'s placement levers, and the plan's card
/// loaded with its layers and the head ([`Body::open_placed`]) under
/// `cfg`'s body levers. A plan that breaks its invariants, that spreads
/// the layers over more than one card, or that names an expert tier card
/// (this load hangs none: [`Body::open_placed_tiered`] does) is refused
/// before anything is uploaded.
pub fn open(
    file: Split,
    machine: fn(usize) -> Machine,
    ctx_max: usize,
    cfg: &OpenCfg,
) -> Result<Deepseek41Model, GpuError> {
    const WHAT: &str = "deepseek41 body::open";
    let mut inputs = PlanInputs::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
    cfg.state_room(&mut inputs);
    let machine = machine(inputs.model.layers);
    cfg.page_inputs(&mut inputs, &machine)?;
    refuse_cards(WHAT, &machine)?;
    refuse_expert_tiers(WHAT, &machine)?;
    let plan = inputs
        .plan(&machine, ctx_max as u64, &cfg.place)
        .map_err(|e| GpuError::plan(WHAT, e))?;
    let meta = BodyMeta {
        hp: inputs.hp.clone(),
        levers: cfg.body,
    };
    Body::open_placed(file, &plan, 0, &meta)
}

/// The whole V4.1 model as [`open`] makes it, by a plan that counts `slots`
/// resident sequences of `ctx_max` positions each
/// (`PlanInputs::plan_with_slots`: every one's caches on the card and ring
/// shadows on the host), with the plan's expert tier cards, when `machine`
/// names any, hung under the host tier ([`Body::open_placed_slots`]). The
/// model serves one slot until [`GpuModel::add_slots`] makes the rest.
pub fn open_slots(
    file: Split,
    machine: impl FnOnce(usize) -> Machine,
    ctx_max: usize,
    cfg: &OpenCfg,
    slots: NonZeroUsize,
) -> Result<Deepseek41Model, GpuError> {
    const WHAT: &str = "deepseek41 body::open_slots";
    let mut inputs = PlanInputs::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
    cfg.state_room(&mut inputs);
    let machine = machine(inputs.model.layers);
    cfg.page_inputs(&mut inputs, &machine)?;
    refuse_cards(WHAT, &machine)?;
    let plan = inputs
        .plan_with_slots(&machine, ctx_max as u64, &cfg.place, slots)
        .map_err(|e| GpuError::plan(WHAT, e))?;
    let meta = BodyMeta {
        hp: inputs.hp.clone(),
        levers: cfg.body,
    };
    let tiers = TierOpen::of_machine(plan.machine)?;
    Body::open_placed_slots(file, &plan, 0, tiers, &meta, slots)
}

/// Where a rank of a tensor-parallel load reads ([`open_rank`]): the model's header `file`, the
/// `source` of every tensor the card holds (a GGUF split's own bytes or a checkpoint folder's
/// parts), and the row tables a checkpoint folder stores where they are (`stored`, by header
/// name; `None` for a split's own engram tables).
pub struct RankFrom<'a, S> {
    pub file: Split,
    pub source: &'a S,
    pub stored: Option<&'a BTreeMap<String, StoredRows>>,
}

/// A rank's levers from the caller's `levers`: a prompt fed as steps, each step's sums joining
/// the ranks. A rank holds every expert on its card, so a residency lever, which it would not
/// honor, is refused by name.
fn rank_levers(levers: BodyLevers) -> Result<BodyLevers, GpuError> {
    if levers.residency != Residency::Off {
        return Err(GpuError::Shape {
            what: "BLOOMERY_RESIDENCY",
            detail: "a tensor-parallel rank holds every expert on its card and runs no residency; \
                     use BLOOMERY_RESIDENCY=off"
                .into(),
        });
    }
    let levers = BodyLevers {
        prefill: PrefillMode::Steps,
        ..levers
    };
    if levers.route.any() || RouteSetup::with_env_files(RouteDials::OFF)?.any() {
        return Err(GpuError::Shape {
            what: "BLOOMERY_ROUTE_*",
            detail: "a tensor-parallel rank holds every expert on its card and routes through \
                     no slot map; unset the dials, the mask and the census"
                .to_string(),
        });
    }
    levers.check()?;
    Ok(levers)
}

/// The card format of each routed stack of `tensors`, by name: the format the chain's card leg
/// reads it in, as a placed load's. A rank holds every expert on its card, so a stack no card
/// kernel reads is refused by name.
fn rank_routed_formats<'t>(
    tensors: impl IntoIterator<Item = &'t ModelTensor>,
) -> Result<BTreeMap<&'t str, CardFormat>, GpuError> {
    const WHAT: &str = "deepseek41 body::open_rank";
    let routed = accepts::routed_rule(Program::Deepseek41Chain);
    let mut formats = BTreeMap::new();
    for m in tensors
        .into_iter()
        .filter(|m| m.role == Role::RoutedExperts)
    {
        let f = routed
            .format(m)
            .map_err(|e| GpuError::plan(WHAT, e))?
            .ok_or_else(|| {
                GpuError::shape(
                    WHAT,
                    format!(
                        "{}: no card expert kernel reads a {} routed stack",
                        m.name, m.ty
                    ),
                )
            })?;
        formats.insert(m.name.as_str(), f);
    }
    Ok(formats)
}

/// Rank `rank` of `ranks` of a tensor-parallel load on `gpu` read from `from`, at
/// `ctx_max` positions under `levers`: every tensor the card holds read from
/// the source, the rank's part of it where the model's cut splits it
/// (`model::arch::deepseek41::tp::rank_span`), every routed expert on the card at
/// the rank's part of its inner width, no host tier, and the rank's side of
/// the ranks' sums `sums` (`bloomery_gpu::host::rank::Sums`, of the slots
/// [`crate::chain::join::shapes`] gives) when there is more than one: a
/// loopback's page or a session's. The rank's
/// hyperparameters are the file's with its parts of the query heads, the
/// output groups and the experts' width ([`rank_hparams`]); its head projects
/// its part of the vocabulary, and each engram site's rows are read in the
/// rank's columns (`model::arch::deepseek41::tp::engram_cols`). A count the ranks do not divide is refused
/// by name before anything is uploaded.
pub fn open_rank<S: Source + Sync>(
    gpu: Gpu,
    RankFrom {
        file,
        source,
        stored,
    }: RankFrom<'_, S>,
    (rank, ranks): (usize, usize),
    sums: Option<Sums>,
    ctx_max: usize,
    levers: BodyLevers,
) -> Result<Deepseek41Model, GpuError> {
    const WHAT: &str = "deepseek41 body::open_rank";
    let levers = rank_levers(levers)?;
    let whole = Hparams::read(&file).map_err(|e| GpuError::plan(WHAT, e))?;
    let hp = rank_hparams(&whole, rank, ranks)?;
    let units = TpUnits::of(&whole);
    let cols = tp::engram_cols(&units, rank, ranks).map_err(|e| GpuError::plan(WHAT, e))?;
    let cols = usize::try_from(cols.start).unwrap_or(usize::MAX)
        ..usize::try_from(cols.end).unwrap_or(usize::MAX);
    let shapes = crate::chain::join::shapes(&hp)?;
    let fits = |s: &Sums| {
        let (layout, _) = s.link();
        layout.rank() == rank
            && layout.slots() == shapes.len()
            && (0..shapes.len()).all(|i| layout.shape(i) == shapes[i])
    };
    if (ranks > 1) != sums.is_some() || sums.as_ref().is_some_and(|s| !fits(s)) {
        return Err(GpuError::shape(
            WHAT,
            format!(
                "rank {rank} of {ranks}: sums given {}; a rank of several takes its sums of \
                 {shapes:?} (chain::join::shapes), one rank none",
                sums.is_some()
            ),
        ));
    }
    let tensors = roles::classify(&file, &whole).map_err(|e| GpuError::plan(WHAT, e))?;
    let card: BTreeMap<&str, &ModelTensor> = tensors
        .tensors
        .iter()
        .filter(|t| tp::card_holds(&t.name))
        .map(|t| (t.name.as_str(), t))
        .collect();
    let routed_formats = rank_routed_formats(card.values().copied())?;
    gpu.context().bind_to_thread()?;
    let layers = 0..hp.n_layer;
    let mut w = bloomery_gpu::parts::load(
        gpu.stream(),
        source,
        |name, ty, dims| match card.get(name) {
            Some(_) => match tp::rank_span(name, ty, dims, &units, rank, ranks) {
                Ok(Some((dim, at))) => Ok(Take::Part(dim, at)),
                Ok(None) => Ok(Take::Whole),
                Err(e) => Err(GpuError::plan(WHAT, e)),
            },
            None => Ok(Take::Skip),
        },
        |t| {
            let m = card.get(t.name.as_str())?;
            match m.role {
                Role::RoutedExperts => routed_formats.get(m.name.as_str()).copied(),
                _ => tensors.card_format(m),
            }
        },
        false,
    )?;
    join_projections(gpu.stream(), &hp, layers.clone(), &mut w)?;
    let file = Arc::new(file);
    let host = crate::chain::ffn::host_run(Arc::clone(&file), &hp, layers.end..layers.end, false)?;
    let map = SlotMap::prefix(layers.clone(), hp.experts.n_expert, hp.experts.n_expert)?;
    let kv = KvLayout::from_file(&file, &hp)
        .map_err(|e| GpuError::plan("deepseek41 Body::load_rank", e))?
        .with_comp_kv(levers.comp_kv);
    let meta = BodyMeta { hp, levers };
    let at = Assembly {
        layers,
        ctx_max,
        slots: 1,
        cols,
        join: sums,
        stored,
        kv: (kv, KvHost::Off, CardKeep::default()),
    };
    let mut body = Body::assemble(
        &gpu,
        &file,
        &meta,
        at,
        (map, host),
        ResidencyGlue::off(),
        |_, _| Ok(None),
    )?;
    // A rank's host serves no expert; ranks in one process share the pool.
    body.hybrid_mut().wait_go_alone();
    let head = Head::new(&gpu, &w, meta.hp.rms_eps)?;
    Ok(GpuModel::new(Resident {
        gpu,
        weights: w,
        body,
        head: Some(head),
        ctx_max,
    }))
}

/// The hyperparameters of rank `rank` of `ranks` of the model `hp`
/// describes: its parts of the query heads, of the attention's output groups
/// and of every expert's inner width, the routed and the shared alike; every
/// other width is the model's. A count the ranks do not divide, no rank and a
/// rank past them are refused by name.
pub(crate) fn rank_hparams(hp: &Hparams, rank: usize, ranks: usize) -> Result<Hparams, GpuError> {
    let part = |what: &str, v: usize| -> Result<usize, GpuError> {
        if rank < ranks && v.is_multiple_of(ranks) && v >= ranks {
            Ok(v / ranks)
        } else {
            Err(GpuError::shape(
                "deepseek41 rank_hparams",
                format!("rank {rank} of {ranks}: {v} {what} over the ranks"),
            ))
        }
    };
    let mut r = hp.clone();
    r.n_head = part("query heads", hp.n_head)?;
    r.o_groups = part("output groups", hp.o_groups)?;
    r.experts.ff = part("expert width", hp.experts.ff)?;
    Ok(r)
}

/// A placement that puts the layers on other than one card, refused by name
/// as `what`: the chain runs on one.
fn refuse_cards(what: &'static str, machine: &Machine) -> Result<(), GpuError> {
    if machine.cards.len() == 1 {
        return Ok(());
    }
    Err(GpuError::Shape {
        what,
        detail: format!(
            "the placement puts the layers on {} cards; the chain runs on one",
            machine.cards.len()
        ),
    })
}

/// Build the feature tap a draft reads ([`Body::read_features`]): for every
/// layer of `layers` — a draft's `target_layers`, strictly increasing, each
/// at least 1 and at most the layer count — the mean of the four streams
/// entering it, which the layer before it leaves, per row of the step and of
/// the pair pass. Before any step and any capture: a graph captured without
/// the tap would never write the features its readback returns, so a model
/// that holds one is refused. Load-time only.
pub fn attach_features(m: &mut Deepseek41Model, layers: &[usize]) -> Result<(), GpuError> {
    const WHAT: &str = "deepseek41 attach_features";
    if m.has_capture() {
        return Err(GpuError::State {
            what: WHAT,
            missing: "a model with no captured graph: attach the tap before the first capture",
        });
    }
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.attach_features(gpu, layers)
}

/// One layer's cache and compressor state.
struct LayerKv {
    /// The raw window ring.
    ring: DeviceTensor<u16>,
    /// The compressed rows of the stream the layer's compressor writes, a room: its pages are
    /// backed as far as the positions a step or a call reached.
    rows: Option<RoomTensor<u16>>,
    /// The index keys the layer owns, a room.
    keys: Option<RoomTensor<u16>>,
    /// The compressor's state above ratio 1: its stream's latest
    /// projections, values and scores.
    values: Option<DeviceTensor<f32>>,
    scores: Option<DeviceTensor<f32>>,
}

/// Device bytes of a buffer the layer may not hold.
fn bytes_of<T: DeviceCopy>(t: Option<&DeviceTensor<T>>) -> usize {
    t.map_or(0, |t| t.buf().num_bytes())
}

impl LayerKv {
    /// Every buffer of the layer by name, with its device bytes (0 for one
    /// the layer does not hold), measured from the buffers.
    fn buffers(&self) -> [(&'static str, usize); 5] {
        [
            ("window ring", self.ring.buf().num_bytes()),
            ("compressed rows", bytes_of(self.rows.as_deref())),
            ("index keys", bytes_of(self.keys.as_deref())),
            ("state values", bytes_of(self.values.as_ref())),
            ("state scores", bytes_of(self.scores.as_ref())),
        ]
    }

    /// The fixed buffers zeroed in place: the ring and the compressor's state. The rooms'
    /// pages are not zeroed: a sequence's end gives back every page it did not reach
    /// ([`LayerKv::settle`]), and a row is written by the step that completes it before any
    /// step reads it.
    fn zero(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        self.ring.buf_mut().zero_raw(stream)?;
        for t in [&mut self.values, &mut self.scores].into_iter().flatten() {
            t.buf_mut().zero_raw(stream)?;
        }
        Ok(())
    }
}

impl LayerKv {
    /// Both rooms backed through the first `positions` positions, and every page a write from
    /// `pos` on reaches this sequence's own ([`RoomTensor::fit`], [`RoomTensor::own_from`]).
    /// Never inside a capture.
    fn fit(&mut self, pos: usize, positions: usize) -> Result<(), GpuError> {
        for t in [&mut self.rows, &mut self.keys].into_iter().flatten() {
            t.fit(positions)?;
            t.own_from(pos)?;
        }
        Ok(())
    }

    /// The bytes of new pages a fit through `positions` positions still asks.
    fn asks(&self, positions: usize) -> usize {
        [&self.rows, &self.keys]
            .into_iter()
            .flatten()
            .map(|t| t.asks(positions))
            .sum()
    }

    /// The bytes of new pages a fit through `positions` positions asks of the compressed rows,
    /// the selected buffer `BLOOMERY_KV_HOST` may back on the host (the index keys are read
    /// whole every step, card-only).
    fn host_asks(&self, positions: usize) -> usize {
        self.rows.as_ref().map_or(0, |t| t.asks(positions))
    }

    /// The end of a sequence: every page past the first `within` positions (and past the rows
    /// reached) given back.
    fn settle_within(&mut self, within: usize) -> Result<(), GpuError> {
        for t in [&mut self.rows, &mut self.keys].into_iter().flatten() {
            t.settle_within(within)?;
        }
        Ok(())
    }

    /// Card-backed bytes currently mapped by this layer's rooms.
    fn card_mapped(&self) -> usize {
        [&self.rows, &self.keys]
            .into_iter()
            .flatten()
            .map(|t| t.mapped().0)
            .sum()
    }

    /// Device bytes of unbacked card pages within the first `positions` positions.
    fn unbacked_within(&self, positions: usize) -> u64 {
        [&self.rows, &self.keys]
            .into_iter()
            .flatten()
            .map(|t| t.unbacked_within(positions))
            .sum()
    }
}

/// Where a sequence's by-position stores come from: the declaration the plan read
/// ([`KvBytes::rooms`]), the backing `BLOOMERY_KV_HOST` gives the selected rows, and what a
/// spill room keeps free of the card ([`CardKeep`], [`kv_backing`]).
#[derive(Clone, Debug)]
pub(super) struct KvRooms {
    layout: PosLayout,
    word: KvHost,
    keep: CardKeep,
    comp_kv: KvSideFmt,
}

impl KvRooms {
    /// The rooms of the file's layout `kv` under the lever word `word` and the card's `keep`.
    fn new(kv: &KvLayout, word: KvHost, keep: CardKeep) -> Result<KvRooms, GpuError> {
        let layout = kv.rooms().cloned().ok_or(GpuError::State {
            what: "deepseek41 Body::load_placed",
            missing: "the layout's rooms",
        })?;
        Ok(KvRooms {
            layout,
            word,
            keep,
            comp_kv: kv.comp_kv(),
        })
    }

    /// Layer `l`'s buffer `what` (the layout's name for it) as a room-backed tensor of `ctx`
    /// positions on `stream`, `None` for a layer that declares none; `width` is the row width
    /// the body reads it at, which the declaration must agree with.
    fn tensor(
        &self,
        stream: &Arc<CudaStream>,
        l: usize,
        (what, name): (&str, &'static str),
        (ctx, width): (usize, usize),
    ) -> Result<Option<RoomTensor<u16>>, GpuError> {
        let Some(buf) = self.layout.buffers(l).iter().find(|b| b.what == what) else {
            return Ok(None);
        };
        let backing = kv_backing(self.word, buf.access, self.keep);
        let t = RoomTensor::<u16>::new(stream, buf, ctx, name, backing)?;
        if t.cols() != width {
            return Err(GpuError::Shape {
                what: "deepseek41 Body::load_placed",
                detail: format!(
                    "layer {l}'s {what} are {} values wide in the layout, {width} in the body",
                    t.cols()
                ),
            });
        }
        Ok(Some(t))
    }
}

/// The card's `CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING`.
fn unified_addressing(gpu: &Gpu) -> Result<i32, GpuError> {
    bloomery_gpu::raw_device_attribute(
        gpu.context().cu_device(),
        sys::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING,
        "cuDeviceGetAttribute(UNIFIED_ADDRESSING)",
    )
}

/// One sequence's ring shadows, per layer `rows` rows of the ring's width in
/// f16, the row of position `p` in its row `p`: the append writes them at
/// its host address and a cut copies the rows it needs back into the ring.
enum Shadows {
    /// A host room per layer ([`KvBacking::Host`]): the pages are backed as
    /// far as the positions a step or a call reached, and the card reaches
    /// them through the room's range like any store.
    Room(RoomShadows),
    /// One page-locked host allocation of every layer's `ctx_max` rows
    /// ([`PinnedShadows`]): where the device cannot back a host page.
    Pinned(PinnedShadows),
}

/// The ring shadows as host rooms, one per layer ([`Shadows::Room`]): the
/// append writes a layer's room as it writes any tensor, a restore copies
/// device to device ([`RoomShadows::restore`]), and the host reads and
/// writes rows through an explicit copy ([`Shadows::read_rows`]).
struct RoomShadows {
    layers: Vec<RoomTensor<u16>>,
    rows: usize,
    width: usize,
    /// The card's `CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING`, as the load read it.
    unified_addressing: i32,
}

impl RoomShadows {
    /// `layers` rooms of `rows` rows of `width`, no row backed until a fit
    /// reaches it.
    fn new(gpu: &Gpu, layers: usize, rows: usize, width: usize) -> Result<RoomShadows, GpuError> {
        let stream = gpu.stream_handle();
        let buf = PosBuf {
            what: "ring shadow",
            row: (width * size_of::<u16>()) as u64,
            per: 1,
            runs: 1,
            access: Access::Select { rows: 1 },
        };
        let layers = (0..layers)
            .map(|_| RoomTensor::<u16>::new(&stream, &buf, rows, "ring shadow", KvBacking::Host))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RoomShadows {
            layers,
            rows,
            width,
            unified_addressing: unified_addressing(gpu)?,
        })
    }

    /// Copy layer `i`'s shadow rows of `positions` into their slots of
    /// `ring`, device to device on `stream`: at most two copies (one where
    /// the slots wrap). `positions` ends at most at the shadow's rows and
    /// spans at most the ring's. Both sides are device-accessible; the copy
    /// runs in stream order after every append enqueued before it.
    fn restore(
        &self,
        i: usize,
        ring: &DeviceTensor<u16>,
        stream: &CudaStream,
        positions: Range<usize>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "deepseek41 Body::rollback";
        let (slots, width) = (ring.rows(), ring.cols());
        let shadow = self
            .layers
            .get(i)
            .filter(|_| {
                width == self.width
                    && width > 0
                    && positions.end <= self.rows
                    && positions.len() <= slots
            })
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a restore of positions {positions:?} into shadow {i}: shadows of {} rows of \
                     {}, {} of them; a ring of {slots} rows of {width}",
                    self.rows,
                    self.width,
                    self.layers.len()
                ),
            })?;
        let row = width * size_of::<u16>();
        let mut q = positions.start;
        while q < positions.end {
            let slot = q % slots;
            let n = (positions.end - q).min(slots - slot);
            let dst = ring.buf().cu_deviceptr() + (slot * row) as u64;
            let src = shadow.buf().cu_deviceptr() + (q * row) as u64;
            // SAFETY: both ranges are `n · row` bytes inside their buffers
            // (n <= slots − slot; q + n <= positions.end <= rows), the ring
            // and the shadow are different buffers, and both outlive the
            // copy: the ring is the layer's own, and the shadow's room
            // synchronizes the context before it unmaps.
            unsafe { cuda_core::memory::memcpy_dtod_async(dst, src, n * row, stream.cu_stream()) }
                .map_err(|source| GpuError::Driver {
                    op: Some("cuMemcpyDtoDAsync (the ring restore)"),
                    source,
                })?;
            q += n;
        }
        Ok(())
    }
}

impl Shadows {
    /// `layers` zeroed shadows of `rows` rows of `width` for `gpu`'s card:
    /// host rooms, or, on a device that cannot back a host page, the
    /// page-locked allocation of the whole `rows` (named once on stderr: the
    /// old path is correct, only larger).
    fn new(gpu: &Gpu, layers: usize, rows: usize, width: usize) -> Result<Shadows, GpuError> {
        static NAMED: std::sync::Once = std::sync::Once::new();
        match bloomery_gpu::host_page(gpu.context().ordinal()) {
            Ok(_) => RoomShadows::new(gpu, layers, rows, width).map(Shadows::Room),
            Err(why) => {
                NAMED.call_once(|| {
                    eprintln!(
                        "deepseek41 ring shadows: the card cannot back a host page ({why}); the \
                         shadows are page-locked host memory of the whole {rows} positions, not a \
                         host room"
                    );
                });
                PinnedShadows::new(gpu, layers, rows, width).map(Shadows::Pinned)
            }
        }
    }

    /// Rows of each layer's shadow.
    fn rows(&self) -> usize {
        match self {
            Shadows::Room(r) => r.rows,
            Shadows::Pinned(p) => p.rows,
        }
    }

    /// Values of each row.
    fn width(&self) -> usize {
        match self {
            Shadows::Room(r) => r.width,
            Shadows::Pinned(p) => p.width,
        }
    }

    /// The card's unified addressing, as the load read it.
    fn unified_addressing(&self) -> i32 {
        match self {
            Shadows::Room(r) => r.unified_addressing,
            Shadows::Pinned(p) => p.unified_addressing,
        }
    }

    /// Whether the shadows are host rooms.
    fn roomed(&self) -> bool {
        matches!(self, Shadows::Room(_))
    }

    /// Every layer's shadow, in bytes of address range: the figure the plan
    /// counts at the cap (a room backs pages only as far as a fit reached).
    fn bytes(&self) -> usize {
        match self {
            Shadows::Room(r) => r.layers.len() * r.rows * r.width * size_of::<u16>(),
            Shadows::Pinned(p) => p.host.num_bytes(),
        }
    }

    /// Bytes of one layer's shadow.
    fn layer_bytes(&self) -> usize {
        self.rows() * self.width() * size_of::<u16>()
    }

    /// Layer `i`'s shadow, the tensor the append writes.
    fn layer_mut(&mut self, i: usize) -> Option<&mut DeviceTensor<u16>> {
        match self {
            Shadows::Room(r) => r.layers.get_mut(i).map(|t| &mut **t),
            Shadows::Pinned(p) => p.layer_mut(i),
        }
    }

    /// Every room backed through the first `positions` positions; a refusal
    /// is a host room's, so a fit that ran out of memory cannot be mended by
    /// freeing card bytes ([`GpuError::NoRoom::spill`] says so). Never inside
    /// a capture.
    fn fit(&mut self, positions: usize) -> Result<(), GpuError> {
        let Shadows::Room(r) = self else {
            return Ok(());
        };
        r.layers.iter_mut().try_for_each(|t| {
            t.fit(positions).map_err(|mut e| {
                if let GpuError::NoRoom { spill, .. } = &mut e {
                    *spill = true;
                }
                e
            })
        })
    }

    /// The end of a sequence: every page past `within` positions (and past the rows reached)
    /// given back.
    fn settle_within(&mut self, within: usize) -> Result<(), GpuError> {
        match self {
            Shadows::Room(r) => r
                .layers
                .iter_mut()
                .try_for_each(|t| t.settle_within(within)),
            Shadows::Pinned(_) => Ok(()),
        }
    }

    /// The bytes of new host pages a fit through `positions` positions asks of the rooms; none
    /// of the page-locked allocation, which holds the cap from the load.
    fn asks(&self, positions: usize) -> usize {
        match self {
            Shadows::Room(r) => r.layers.iter().map(|t| t.asks(positions)).sum(),
            Shadows::Pinned(_) => 0,
        }
    }

    /// Bytes of host memory the shadows' rooms back with pages of their own.
    fn host_mapped(&self) -> usize {
        match self {
            Shadows::Room(r) => r.layers.iter().map(|t| t.mapped().1).sum(),
            Shadows::Pinned(p) => p.host.num_bytes(),
        }
    }

    /// Copy layer `i`'s shadow rows of `positions` into their slots of
    /// `ring` on `stream` ([`PinnedShadows::restore`], host to device;
    /// [`RoomShadows::restore`], device to device).
    fn restore(
        &self,
        i: usize,
        ring: &mut DeviceTensor<u16>,
        stream: &CudaStream,
        positions: Range<usize>,
    ) -> Result<(), GpuError> {
        match self {
            Shadows::Room(r) => r.restore(i, ring, stream, positions),
            Shadows::Pinned(p) => p.restore(i, ring, stream, positions),
        }
    }
}

/// The ring shadows of the card's layers, in one page-locked host allocation
/// (`cuMemAllocHost`): layer `i` of the card holds `rows` rows of the ring's
/// width from row `i · rows` on, the row of position `p` in its row `p`. The
/// card reaches page-locked host memory at its host address under unified
/// addressing, which the load checks and without which it refuses — the
/// shadows never move to card memory instead — so the append writes a
/// layer's rows through a window over them ([`PinnedShadows::layer_mut`]) and no
/// card memory holds them. A cut copies the rows it needs back into the ring,
/// host to device ([`PinnedShadows::restore`]).
struct PinnedShadows {
    /// Per layer, a window over its rows of `host`: they free nothing, and
    /// the drop gives them back.
    windows: Vec<ManuallyDrop<DeviceTensor<u16>>>,
    host: PinnedHostBuffer<u16>,
    rows: usize,
    width: usize,
    /// The card's `CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING`, as the load read it.
    unified_addressing: i32,
}

/// Where the ring shadows live ([`Body::shadow_host`]): host rooms the card
/// reaches through their ranges, or, on a device that cannot back a host page,
/// one page-locked host allocation it reaches at its host address.
#[derive(Clone, Copy, Debug)]
pub struct ShadowHost {
    /// Every layer's shadow, in bytes of the full `ctx_max` rows (the room's
    /// address range, the allocation).
    pub bytes: usize,
    /// The card's `CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING` at load.
    pub unified_addressing: i32,
    /// The shadows are host rooms, not the page-locked fallback.
    pub roomed: bool,
}

impl PinnedShadows {
    /// `layers` zeroed shadows of `rows` rows of `width` for `gpu`'s card, or
    /// the refusal: a card without unified addressing, or an allocation the
    /// card reaches at an address other than its host address.
    fn new(gpu: &Gpu, layers: usize, rows: usize, width: usize) -> Result<PinnedShadows, GpuError> {
        const WHAT: &str = "deepseek41 Body::load_placed";
        let ctx = gpu.context();
        let unified_addressing = unified_addressing(gpu)?;
        if unified_addressing != 1 {
            return Err(GpuError::State {
                what: WHAT,
                missing: "unified addressing on the card: the ring shadows are page-locked host \
                          memory the append writes at its host address",
            });
        }
        let len = layers
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!("{layers} ring shadows of {rows} rows of {width} pass usize"),
            })?;
        let host =
            PinnedHostBuffer::<u16>::zeroed(ctx, len).map_err(|source| GpuError::Driver {
                op: Some("cuMemAllocHost (the ring shadows)"),
                source,
            })?;
        let base = if host.is_empty() {
            0
        } else {
            host_address(&host)?
        };
        // Every offset is checked before the first window is made, so no
        // refusal leaves a window owing its release.
        let starts = (0..layers)
            .map(|i| {
                (i * rows * width)
                    .checked_mul(size_of::<u16>())
                    .and_then(|bytes| u64::try_from(bytes).ok())
                    .ok_or_else(|| GpuError::Shape {
                        what: WHAT,
                        detail: format!("ring shadow {i} starts past u64 bytes"),
                    })
            })
            .collect::<Result<Vec<_>, GpuError>>()?;
        let windows = starts
            .into_iter()
            // SAFETY: the window from shadow i's start `at` spans rows
            // i·rows .. (i + 1)·rows of the allocation's layers·rows
            // (i < layers, `i · rows · width` below `len`), which the card reaches
            // from `base` on; the allocation lives in the same value as the
            // window, and the drop gives the window back before it frees
            // the allocation.
            .map(|at| unsafe { DeviceTensor::window(base + at, rows, width, ctx) })
            .collect();
        Ok(PinnedShadows {
            windows,
            host,
            rows,
            width,
            unified_addressing,
        })
    }

    /// Layer `i`'s shadow, the tensor the append writes.
    fn layer_mut(&mut self, i: usize) -> Option<&mut DeviceTensor<u16>> {
        self.windows.get_mut(i).map(|w| &mut **w)
    }

    /// Copy layer `i`'s shadow rows of `positions` into their slots of
    /// `ring`, host to device on `stream`: at most two copies (one where the
    /// slots wrap). `positions` ends at most at the shadow's rows and spans at
    /// most the ring's. The rows are the append's stores to host memory; a
    /// kernel's stores are complete when it completes, and the stream starts
    /// the copy only after every launch enqueued before it, so the copy reads
    /// what every earlier step wrote.
    fn restore(
        &self,
        i: usize,
        ring: &mut DeviceTensor<u16>,
        stream: &CudaStream,
        positions: Range<usize>,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "deepseek41 Body::rollback";
        let (slots, width) = (ring.rows(), ring.cols());
        let layer = self.rows * self.width;
        let shadow = self
            .host
            .get(i * layer..(i + 1) * layer)
            .filter(|_| {
                width == self.width
                    && width > 0
                    && positions.end <= self.rows
                    && positions.len() <= slots
            })
            .ok_or_else(|| GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "a restore of positions {positions:?} into shadow {i}: shadows of {} rows of \
                     {}, {} of them; a ring of {slots} rows of {width}",
                    self.rows,
                    self.width,
                    self.windows.len()
                ),
            })?;
        let bytes = |rows: usize| -> Result<u64, GpuError> {
            u64::try_from(rows * width * size_of::<u16>()).map_err(|_| GpuError::Shape {
                what: WHAT,
                detail: format!("{rows} rows pass u64 bytes"),
            })
        };
        let mut q = positions.start;
        while q < positions.end {
            let slot = q % slots;
            let n = (positions.end - q).min(slots - slot);
            let at = ring.buf().cu_deviceptr() + bytes(slot)?;
            // SAFETY: slots slot .. slot + n lie in the ring (n <= slots − slot),
            // the layer's own allocation, borrowed mutably for the copy; the
            // window is given back below.
            let mut dst = unsafe { window::<u16>(at, n * width, ring.buf().context()) };
            let src = &shadow[q * width..(q + n) * width];
            // SAFETY: `src` is page-locked memory `self` owns, which the host
            // never writes; the refresh that enqueues the copy synchronizes the
            // stream before it returns (the image upload), and the drop waits
            // for the context before it frees the allocation, so the copy
            // completes while `src` lives.
            let copied = unsafe { dst.copy_from_host_async_unchecked(stream, src) };
            drop(ManuallyDrop::into_inner(dst));
            copied?;
            q += n;
        }
        Ok(())
    }
}

impl Drop for PinnedShadows {
    fn drop(&mut self) {
        // The appends write the allocation and a restore reads it, both in
        // stream order: the context finishes that work before `host` frees
        // it. The body's drop has stopped the residency machine first, so no
        // copy waits on a staging word here ([`Hybrid::stop_swap`]). A drop
        // returns no error: a failed synchronize is named on stderr. The
        // synchronize runs under the device's capture lock
        // ([`bloomery_gpu::capsync::ctx_sync_in_drop`], which a drop path
        // calls because it must not panic).
        let ctx = self.host.context();
        if let Err(e) = bloomery_gpu::capsync::ctx_sync_in_drop(ctx, "deepseek41 Body drop") {
            eprintln!(
                "deepseek41 Body drop: the context did not synchronize before the ring shadows \
                 ({} B) were freed: {e}",
                self.host.len() * size_of::<u16>()
            );
        }
        for w in self.windows.drain(..) {
            DeviceTensor::release(w);
        }
    }
}

/// The address the card reaches the page-locked allocation `host` at: its
/// host address, which unified addressing makes it; any other is refused.
fn host_address(host: &PinnedHostBuffer<u16>) -> Result<sys::CUdeviceptr, GpuError> {
    let at = host.as_ptr();
    let mut dev: sys::CUdeviceptr = 0;
    // SAFETY: `at` is a live page-locked allocation of the context its
    // allocation bound to this thread; the call writes the live local `dev`,
    // and the flags must be 0.
    let rc = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, at.cast_mut().cast(), 0) };
    rc.result().map_err(|source| GpuError::Driver {
        op: Some("cuMemHostGetDevicePointer_v2 (the ring shadows)"),
        source,
    })?;
    if u64::try_from(at.addr()).ok() != Some(dev) {
        return Err(GpuError::Shape {
            what: "deepseek41 Body::load_placed",
            detail: format!(
                "the card reaches the ring shadows' page-locked allocation at {dev:#x}, not at its \
                 host address {:#x}",
                at.addr()
            ),
        });
    }
    Ok(dev)
}

/// One layer's cache and compressor buffers, for a caller that writes a
/// state into them itself ([`Body::state_mut`]).
pub struct StateMut<'a> {
    pub ring: &'a mut DeviceTensor<u16>,
    pub rows: Option<&'a mut DeviceTensor<u16>>,
    pub keys: Option<&'a mut DeviceTensor<u16>>,
    pub values: Option<&'a mut DeviceTensor<f32>>,
    pub scores: Option<&'a mut DeviceTensor<f32>>,
}

/// Bytes the live sequence's rooms back ([`Body::rooms_mapped`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoomsMapped {
    /// Backed by card memory.
    pub card: usize,
    /// Backed by host memory.
    pub host: usize,
    /// The exact bytes of the rows the asked positions reach.
    pub reached: usize,
}

/// The compressed rows a layer's attention reads.
#[derive(Clone, Copy, Debug)]
enum RowsOf {
    /// A window-only layer.
    None,
    /// The rows of the layer at this index of the body's layers, which runs
    /// earlier in the step.
    Reads(usize),
    /// Its own compressor's.
    Source,
}

/// The list a layer's attention reads its compressed rows through.
#[derive(Clone, Copy, Debug)]
enum ListOf {
    /// A window-only layer.
    None,
    /// The list at this index of the body's lists, which a layer earlier in
    /// the step wrote.
    Reads(usize),
    /// The layer runs the indexer into the list at this index, scoring the
    /// index keys of the layer at `keys` of the body's layers — `None` when
    /// it owns them.
    Writes { list: usize, keys: Option<usize> },
}

/// What one layer of the step runs besides its two sub-layers' launches,
/// resolved at load.
#[derive(Clone, Copy, Debug)]
struct LayerStep {
    rows: RowsOf,
    list: ListOf,
    /// The layer carries an engram site: the glue's engram step precedes its
    /// attention.
    engram: bool,
    /// The engram site whose token-only work the layer's MoE sub-layer runs
    /// in its host-leg shadow: the site at the next layer.
    shadow_site: Option<usize>,
    /// That work is the step's first reader of the engram rows: the rows'
    /// arrival ([`RowsArrival`]) precedes it.
    arrive: bool,
    /// Its MoE sub-layer folds the next sub-layer's input.
    folds: bool,
}

/// A point of the step, shown to an observer of
/// [`Body::enqueue_observed`] once the launches before it are enqueued:
/// the buffers one piece just wrote. The engine's own step observes nothing.
pub enum Seam<'a> {
    /// Layer `layer`'s attention sub-layer: the new streams, the MoE
    /// sub-layer's folded input, the piece's own buffers, and the list its
    /// attention read the compressed rows through.
    Attn {
        layer: usize,
        streams: &'a DeviceBuffer<f32>,
        fold: &'a DeviceBuffer<f32>,
        taps: AttnTaps<'a>,
        list: Option<&'a DeviceBuffer<u32>>,
    },
    /// The engram step before layer `layer`'s attention: the gated streams
    /// and the attention's folded input.
    Engram {
        layer: usize,
        streams: &'a DeviceBuffer<f32>,
        fold: &'a DeviceBuffer<f32>,
    },
    /// Layer `layer`'s MoE sub-layer: the new streams, the next sub-layer's
    /// folded input where the layer folds, and the piece's own buffers.
    Ffn {
        layer: usize,
        streams: &'a DeviceBuffer<f32>,
        fold: Option<&'a DeviceBuffer<f32>>,
        taps: FfnTaps<'a>,
    },
}

/// The per-step input the body refreshes the card with: the step whose
/// image was built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepInput {
    /// The step's first position.
    pub pos: u32,
}

/// One row's buffers besides the layers' caches and the pieces' own: what
/// a token's step writes and reads again later in the step.
struct Lane {
    /// The hyper-connection streams, ping and pong: `streams` × `n_embd` f32
    /// each.
    hc: [DeviceTensor<f32>; 2],
    /// The folded input a sub-layer reads, ping and pong: `n_embd` f32 each.
    folds: [DeviceBuffer<f32>; 2],
    /// The row's image's device copy, which the captured chain reads.
    params: DeviceBuffer<u32>,
}

impl Lane {
    fn new(stream: &CudaStream, hp: &Hparams, words: usize) -> Result<Lane, GpuError> {
        Ok(Lane {
            hc: [
                DeviceTensor::zeroed(stream, hp.hc.streams, hp.n_embd)?,
                DeviceTensor::zeroed(stream, hp.hc.streams, hp.n_embd)?,
            ],
            folds: [
                DeviceBuffer::zeroed(stream, hp.n_embd)?,
                DeviceBuffer::zeroed(stream, hp.n_embd)?,
            ],
            params: DeviceBuffer::<u32>::zeroed(stream, words)?,
        })
    }
}

/// Which halves of a row's ping-pong pairs the row's next sub-layer reads.
#[derive(Clone, Copy, Debug, Default)]
struct Cursor {
    /// The streams.
    s: usize,
    /// The folded input.
    f: usize,
}

/// The V4.1 chain body: see the module comment.
pub struct Body {
    /// The layers this card runs.
    layers: Range<usize>,
    /// The live sequence: every layer's cache and ring shadow, the token
    /// history and the host's record of them ([`Seq`]). A resident slot past
    /// the first holds its own, exchanged with this one ([`Slots`]).
    seq: Seq,
    /// Where every sequence's by-position stores come from ([`KvRooms`]).
    kv_rooms: KvRooms,
    /// The engine stream as a shared handle: the stream the residency machine frees expert
    /// bytes on for a fit that ran out of card bytes ([`Body::fit_on`]).
    engine: Arc<CudaStream>,
    /// The resident sequences the load's plan counts, and the ones made so
    /// far, the live one included ([`Slots::new_seq`]).
    slots_planned: usize,
    slots_made: usize,
    steps: Vec<LayerStep>,
    /// Per row of the pair pass: its streams, folds and image copy.
    lanes: Vec<Lane>,
    /// Per row, per indexer layer of the card, in layer order: its list. A
    /// row's later layers read the list its indexer layer wrote, and the
    /// pair pass runs the other row's indexer layer between them.
    lists: Vec<Vec<DeviceBuffer<u32>>>,
    image: StepImage,
    /// The slot map's card copy: `layers.len()` rows of `n_expert` slots.
    /// The host tier holds the host copy, and its residency machine, when it
    /// runs one, the second reference: the copy lives until both let go.
    slots: Arc<DeviceTensor<u32>>,
    hybrid: Hybrid<HostRun>,
    attn: AttnChain,
    ffn: FfnPiece,
    glue: Glue,
    /// The step's host half: its plan, its rows and the tokens before it.
    planner: Planner,
    plan: StepPlan,
    rows: StepRows,
    /// How the rows reach each row's image copy after the launch.
    arrival: RowsArrival,
    /// The row whose image copy waits for the rows in flight: refreshed, not
    /// delivered yet ([`Body::arrive`]).
    due: Option<usize>,
    /// Host time in the step's synchronous copy of its parameters to the
    /// card, summed over steps (ns).
    params_ns: u64,
    /// Which positions each layer of a prompt call runs ([`ced`]), and the
    /// live sequence's last call's needs.
    ced: ced::Ced,
    need: Option<Need>,
    /// The part of a longer call the next prompt call is ([`prompt_part`]),
    /// until that call takes it.
    part: Option<CallPart>,
    /// The file, for the tensors the plan leaves on the host: the one
    /// mapping the host tier reads and the load populated.
    file: Arc<Split>,
    eps: f32,
    /// A draft's feature tap, once [`attach_features`] built it.
    tap: Option<FeatureTap>,
    /// The hyperparameters the body was loaded from, for the prompt batch's
    /// buffers.
    hp: Hparams,
    /// The levers the body was loaded with.
    levers: BodyLevers,
    /// The prompt batch's buffers ([`prefill`]), made at load by
    /// [`prefill::prepare_prefill`].
    batch: Option<Box<prefill::Batch>>,
    /// The bulk prompt pass ([`prefill`]), made with the batch's buffers.
    bulk: Option<Box<prefill::Bulk>>,
    /// Why the load runs no bulk pass where its lever is unset, and whether a
    /// reader has seen it ([`Body::take_bulk_refusal`]).
    bulk_off: Option<(String, bool)>,
    /// Why the load fed prompts as steps although the batch feed was asked
    /// for: the refusal of the first layer whose tensors the batch's launches
    /// do not read ([`prefill::prepare_prefill`]).
    batch_refusal: Option<String>,
    /// Whether a layer with card experts runs on the common card leg
    /// ([`CardStacks::fused`] false): the prompt batch makes the leg's
    /// buffers.
    card_leg: bool,
    /// Per layer of `layers`, one bit: whether the group a prompt call is
    /// enqueuing has run its pick there ([`Body::enqueue_group_chain`]).
    /// Zeroed at each group's start; the load refuses more layers than its
    /// bits.
    picked: u64,
    /// The stage card's side of the tier layers, on a load with a tier card
    /// ([`Body::open_placed_tiered`]).
    tier: Option<TierPiece>,
    /// The load's residency side ([`ResidencyGlue`]): the machine's source
    /// and shape, the boundaries' log, the delegation to the host tier.
    residency_glue: ResidencyGlue,
    /// The NVMe expert tier's arena, on a load whose plan paged routed
    /// experts ([`Body::nvme_tier`]).
    nvme_tier: Option<Arc<NvTier>>,
    /// On a rank of a tensor-parallel load, its side of the ranks' sums
    /// (`bloomery_gpu::host::rank::Sums`); `None` on a whole load.
    join: Option<Sums>,
    /// The books of the host K/V's growth ([`HostGrowBook`]), on a placed load whose plan
    /// keeps host experts to yield to it; the host tier's residency yields them.
    host_grow: Option<HostGrowBook>,
    /// The host bytes the plan counts for a bulk prompt pass (`HostTotals::prompt_bytes`): the pass
    /// makes no more. `None` on a load without a plan.
    plan_prompt: Option<u64>,
    /// The K/V floor the plan spread experts at (`Plan::kv_floor`), in positions.
    kv_floor: Option<usize>,
    /// The reset K/V give-back's mode, counters, moves ring, and phase wall timings.
    giveback: GiveBackState,
}

/// A tier card a placed load hangs under the host tier
/// ([`Body::open_placed_tiered`]).
pub use bloomery_gpu::host::tier::TierOpen;

/// `pair[read]` to read and the other to write.
fn ping<T>(pair: &mut [T; 2], read: usize) -> (&T, &mut T) {
    let [a, b] = pair;
    if read == 0 { (&*a, b) } else { (&*b, a) }
}

impl Body {
    /// The layers this body's card runs.
    #[must_use]
    pub fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    /// Layer `layer`'s cache and compressor buffers by name, with their device
    /// bytes; `None` for a layer this card does not run.
    #[must_use]
    pub fn state_buffers(&self, layer: usize) -> Option<[(&'static str, usize); 5]> {
        let i = layer.checked_sub(self.layers.start)?;
        self.seq.kv.get(i).map(LayerKv::buffers)
    }

    /// Layer `layer`'s cache and compressor bytes — the figure `KvLayout`
    /// plans for the layer; `None` for a layer this card does not run.
    #[must_use]
    pub fn state_bytes(&self, layer: usize) -> Option<usize> {
        self.state_buffers(layer)
            .map(|b| b.iter().map(|&(_, n)| n).sum())
    }

    /// Layer `layer`'s ring shadow bytes, in page-locked host memory — the
    /// figure `KvLayout::shadow_bytes` plans for the layer; `None` for a
    /// layer this card does not run.
    #[must_use]
    pub fn shadow_bytes(&self, layer: usize) -> Option<usize> {
        let i = layer.checked_sub(self.layers.start)?;
        self.seq.kv.get(i).map(|_| self.seq.shadows.layer_bytes())
    }

    /// Where the ring shadows live: the page-locked host allocation's bytes
    /// and the card's unified addressing, as the load checked it.
    #[must_use]
    pub fn shadow_host(&self) -> ShadowHost {
        ShadowHost {
            bytes: self.seq.shadows.bytes(),
            unified_addressing: self.seq.shadows.unified_addressing(),
            roomed: self.seq.shadows.roomed(),
        }
    }

    /// Layer `layer`'s cache and compressor buffers, for a caller that writes
    /// a state into them itself; `None` for a layer this card does not run. A caller may write
    /// any row, so the layer's rooms are backed through every position first
    /// ([`Body::fit_on`]).
    pub fn state_mut(&mut self, layer: usize) -> Result<Option<StateMut<'_>>, GpuError> {
        let Some(i) = layer
            .checked_sub(self.layers.start)
            .filter(|&i| i < self.seq.kv.len())
        else {
            return Ok(None);
        };
        let positions = self.positions();
        self.seq.kv[i].fit(0, positions)?;
        let k = &mut self.seq.kv[i];
        Ok(Some(StateMut {
            ring: &mut k.ring,
            rows: k.rows.as_deref_mut(),
            keys: k.keys.as_deref_mut(),
            values: k.values.as_mut(),
            scores: k.scores.as_mut(),
        }))
    }

    /// Bytes of host memory the live sequence's ring shadows back with pages of their own (the
    /// whole allocation under the page-locked fallback).
    #[must_use]
    pub fn shadow_mapped(&self) -> usize {
        self.seq.shadows.host_mapped()
    }

    /// What the live sequence's rooms (compressed rows, index keys) hold: the bytes backed on
    /// the card and on the host, and the bytes the first `positions` positions' rows come to.
    #[must_use]
    pub fn rooms_mapped(&self, positions: usize) -> RoomsMapped {
        let (mut card, mut host) = (0, 0);
        for t in self
            .seq
            .kv
            .iter()
            .flat_map(|l| [&l.rows, &l.keys])
            .flatten()
        {
            let (c, h) = t.mapped();
            (card, host) = (card + c, host + h);
        }
        let reached = self
            .layers
            .clone()
            .map(|l| self.kv_rooms.layout.bytes(l, positions as u64))
            .sum::<u64>();
        RoomsMapped {
            card,
            host,
            reached: usize::try_from(reached).unwrap_or(usize::MAX),
        }
    }

    /// The buffers besides the layers' caches, by name, with their device
    /// bytes, every row's: the pieces' scratch among them.
    #[must_use]
    pub fn step_buffers(&self) -> [(&'static str, usize); 9] {
        let lanes = |f: fn(&Lane) -> usize| self.lanes.iter().map(f).sum::<usize>();
        [
            (
                "hyper-connection streams",
                lanes(|l| l.hc.iter().map(|t| t.buf().num_bytes()).sum()),
            ),
            (
                "folded inputs",
                lanes(|l| l.folds.iter().map(DeviceBuffer::num_bytes).sum()),
            ),
            ("step image", lanes(|l| l.params.num_bytes())),
            (
                "selection lists",
                self.lists
                    .iter()
                    .flatten()
                    .map(DeviceBuffer::num_bytes)
                    .sum(),
            ),
            ("slot map", self.slots.buf().num_bytes()),
            ("join buffers", self.hybrid.boundary().device_bytes()),
            ("attention piece", self.attn.device_bytes()),
            ("ffn piece", self.ffn.device_bytes()),
            ("glue piece", self.glue.device_bytes()),
        ]
    }

    /// The step image's host side, which builds the image from a plan.
    #[must_use]
    pub fn image(&self) -> &StepImage {
        &self.image
    }

    /// The step image's host side, for a caller that builds a step's image
    /// from a plan and rows it holds; [`ChainBody::refresh`] uploads it.
    pub fn image_mut(&mut self) -> &mut StepImage {
        &mut self.image
    }

    /// Row 0's image's device copy, as the captured chain reads it.
    #[must_use]
    pub fn params(&self) -> &DeviceBuffer<u32> {
        &self.lanes[0].params
    }

    /// Row `row`'s buffers as its last step left them: the streams' and the
    /// folds' ping-pong pairs, and its lists in indexer-layer order; `None`
    /// for a row the body does not hold.
    #[must_use]
    pub fn row_buffers(&self, row: usize) -> Option<RowBuffers<'_>> {
        let lane = self.lanes.get(row)?;
        Some(RowBuffers {
            streams: [lane.hc[0].buf(), lane.hc[1].buf()],
            folds: [&lane.folds[0], &lane.folds[1]],
            lists: self.lists.get(row)?,
        })
    }

    /// The tokens decoded so far, one per position.
    #[must_use]
    pub fn history(&self) -> &[u32] {
        self.seq.history.ids()
    }

    /// Device bytes of one row's own buffers — its streams, folds, image
    /// copy and lists — and of one row of each piece's: what a second row
    /// adds. By name.
    #[must_use]
    pub fn row_bytes(&self) -> [(&'static str, usize); 7] {
        let lane = &self.lanes[0];
        [
            (
                "hyper-connection streams",
                lane.hc.iter().map(|t| t.buf().num_bytes()).sum(),
            ),
            (
                "folded inputs",
                lane.folds.iter().map(DeviceBuffer::num_bytes).sum(),
            ),
            ("step image", lane.params.num_bytes()),
            (
                "selection lists",
                self.lists[0].iter().map(DeviceBuffer::num_bytes).sum(),
            ),
            ("attention step words", self.attn.row_bytes()),
            ("ffn row", self.ffn.row_bytes()),
            ("engram site rows", self.glue.row_bytes()),
        ]
    }

    /// The slot map's card copy: `layers().len()` rows of the file's
    /// `n_expert` slots, [`HOST`](bloomery_gpu::hybrid::HOST) where the plan leaves the expert off the
    /// card.
    #[must_use]
    pub fn slots(&self) -> &DeviceTensor<u32> {
        &self.slots
    }

    /// The slot map's host copy, which the host tier serves by.
    #[must_use]
    pub fn slot_map(&self) -> &SlotMap {
        self.hybrid.slots()
    }

    /// The host tier: the boundary and what it has served.
    #[must_use]
    pub fn hybrid(&self) -> &Hybrid<HostRun> {
        &self.hybrid
    }

    /// The host tier, for a caller that attaches or marks its route trace.
    pub fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        &mut self.hybrid
    }

    /// Keep every residency boundary's report from now on, for
    /// [`Body::take_residency_passes`]: a binary that prints the `residency
    /// pass` records asks once, with the boundaries it takes at most between
    /// two takes, `passes`, so a pass logs its report without growing the
    /// log. Nothing is kept until then.
    pub fn log_residency(&mut self, passes: usize) {
        self.residency_glue.log_passes(passes);
    }

    /// The NVMe expert tier's arena, on a load whose plan paged routed
    /// experts: the counters a run reports ([`NvTier::stats`]). `None` on a
    /// load with no tier.
    #[must_use]
    pub fn nvme_tier(&self) -> Option<&Arc<NvTier>> {
        self.nvme_tier.as_ref()
    }

    /// The residency machine's source, when the load runs one.
    #[must_use]
    pub fn residency_source(&self) -> Option<&FileSwap> {
        self.residency_glue.source()
    }

    /// The residency boundaries' reports since the last take, in order,
    /// each with the kind of the pass it ended; the log keeps its capacity.
    pub fn take_residency_passes(&mut self) -> Vec<(PassKind, PassReport)> {
        self.residency_glue.take_passes()
    }

    /// The host experts' yields to the host K/V's growth since the last take, oldest first;
    /// none on a load whose plan keeps no expert to yield.
    pub fn take_host_yields(&mut self) -> Vec<HostYieldMove> {
        self.host_grow
            .as_mut()
            .map_or_else(Vec::new, HostGrowBook::take_moves)
    }

    /// The tallies of the host experts' yields since the load, `None` on a load whose plan keeps
    /// no expert to yield.
    #[must_use]
    pub fn host_grow_stats(&self) -> Option<HostGrowStats> {
        self.host_grow.as_ref().map(HostGrowBook::stats)
    }

    /// The rows the last [`ChainBody::decode_input`] read for its step: its
    /// ids at once, its engram rows once they are delivered (by the replay's
    /// service, an eager chain, or the next step's host half).
    #[must_use]
    pub fn step_rows(&self) -> &StepRows {
        &self.rows
    }

    /// Host time in the steps' synchronous parameter copies since load (ns).
    #[must_use]
    pub fn params_ns(&self) -> u64 {
        self.params_ns
    }

    /// Kernel launches layer `layer`'s MoE sub-layer enqueues, besides its
    /// two memory-operation batches ([`FfnPiece::launches`]).
    #[must_use]
    pub fn ffn_launches(&self, layer: usize) -> Option<usize> {
        self.ffn.launches(layer)
    }

    /// Device bytes of the three pieces' own scratch: attention, MoE, glue.
    #[must_use]
    pub fn piece_bytes(&self) -> [usize; 3] {
        [
            self.attn.device_bytes(),
            self.ffn.device_bytes(),
            self.glue.device_bytes(),
        ]
    }

    /// The positions the caches hold: the plan's `ctx_max`, as the planner
    /// stores it.
    fn positions(&self) -> usize {
        self.planner.ctx_max() as usize
    }

    /// The checks a call on the body makes before anything else, in this
    /// order: first the host tier's poison — after a failed service, a lost
    /// tier card among them, the poison is the call's cause, and a later
    /// check (the history the failed step already grew) would name a
    /// symptom — then the engram rows' failure, then for a step a prompt call
    /// that has parts left ([`OpenCall`]). A prompt group opens its batch
    /// sets here ([`Hybrid::begin_group`], which makes the poison check
    /// first), before it enqueues anything.
    fn admit(&mut self, what: &'static str, entry: Entry) -> Result<(), GpuError> {
        match entry {
            Entry::Step => self.hybrid.refuse_if_poisoned(what)?,
            Entry::Group => self.hybrid.begin_group()?,
        }
        if self.seq.rows_failed {
            return Err(GpuError::State {
                what,
                missing: "a reset: an earlier step's engram rows failed after its launch, and \
                          the card ran that step on stale rows",
            });
        }
        if entry == Entry::Step && self.seq.open.is_some() {
            return Err(GpuError::State {
                what,
                missing: OpenCall::REFUSAL,
            });
        }
        Ok(())
    }

    /// The file the body keeps for the tensors the plan leaves on the host.
    #[must_use]
    pub fn file(&self) -> &Split {
        &self.file
    }

    /// The tokens before the next step, for a caller that has written the
    /// state they leave into the buffers itself ([`Body::state_mut`]): the
    /// next [`ChainBody::decode_input`] runs at position `history.len()`. The
    /// ring shadow holds none of those positions, so no cut reaches a ring
    /// row below them. The history carries no media positions; one whose
    /// state a vision prompt left takes [`Body::set_history_media`].
    pub fn set_history(&mut self, history: &[u32]) -> Result<(), GpuError> {
        self.set_history_media(history, &[])
    }

    /// [`Body::set_history`] with the history's media positions `media`
    /// (ranges of positions of `history`, ascending and disjoint, refused by
    /// name otherwise): the spans of the vision prompts the state holds,
    /// whose positions the steps after it read as dead.
    pub fn set_history_media(
        &mut self,
        history: &[u32],
        media: &[Range<u32>],
    ) -> Result<(), GpuError> {
        if history.len() >= self.positions() {
            return Err(GpuError::Shape {
                what: "deepseek41 Body::set_history",
                detail: format!(
                    "{} tokens leave no position of the {} the caches hold",
                    history.len(),
                    self.positions()
                ),
            });
        }
        self.seq.history.set_media(history, media)?;
        self.seq.holds.known(history.len());
        self.seq.shadow_from = history.len();
        self.seq.holes.clear();
        self.need = None;
        self.seq.restore = false;
        self.seq.open = None;
        Ok(())
    }

    /// The last decode step's engram n-grams ([`StepPlan::engram_window`],
    /// `ngram` entries a token, newest first): what its rows were hashed
    /// from, `None` where the reference's blocked chain pads — before the
    /// sequence's start, and from a media position back.
    #[must_use]
    pub fn step_window(&self) -> &[Option<u32>] {
        &self.plan.engram_window
    }

    /// Whether a prompt call runs the CED triangle ([`prefill`]), and why
    /// not when it does not: the load's decision.
    #[must_use]
    pub fn ced(&self) -> CedState {
        self.ced.state()
    }

    /// How a binary feeds this body a prompt: the `BLOOMERY_PREFILL` it was
    /// loaded with, or the last [`Body::set_prefill_mode`].
    #[must_use]
    pub fn prefill_mode(&self) -> PrefillMode {
        self.levers.prefill
    }

    /// Why the load fed prompts as steps although the batch feed was asked
    /// for, when it did ([`prepare_prefill`]): the refusal that named the
    /// first layer tensor the batch's launches do not read.
    #[must_use]
    pub fn batch_refusal(&self) -> Option<&str> {
        self.batch_refusal.as_deref()
    }

    /// Feed the next prompts as `mode` says, so one load runs both feeds (a
    /// gate holds the steps feed's refusals beside the batched calls). The
    /// batched feed still needs the batch's buffers ([`prepare_prefill`]),
    /// refused by name at the call without them.
    pub fn set_prefill_mode(&mut self, mode: PrefillMode) {
        self.levers.prefill = mode;
    }

    /// The last prompt call's needs: which positions each layer ran.
    #[must_use]
    pub fn prefill_need(&self) -> Option<&Need> {
        self.need.as_ref()
    }

    /// The indexer's `top_k` the step selects with.
    #[must_use]
    pub fn indexer_top_k(&self) -> usize {
        self.attn.top_k()
    }

    /// Select `top_k` compressed rows per stream instead of the file's
    /// `attention.indexer.top_k` — ik's `--override-kv` of that key: at least
    /// 1, at most the file's. Load-time only; a step captured before it must
    /// be captured again ([`AttnChain::set_top_k`]).
    pub fn set_indexer_top_k(&mut self, gpu: &Gpu, top_k: usize) -> Result<(), GpuError> {
        self.attn.set_top_k(gpu, top_k)?;
        match self.batch.as_deref_mut() {
            Some(b) => b.set_top_k(gpu, top_k),
            None => Ok(()),
        }
    }

    /// Arm (`on`) or drop the attention piece's candidate tap
    /// ([`AttnChain::arm_cand_tap`]), for a gate that holds a consumer's list
    /// to its unmasked scores: an observed eager step then shows them at the
    /// consumer's attention seam. Capturing a step while it is armed is
    /// refused by name. Allocates: load-time only.
    pub fn arm_cand_tap(&mut self, gpu: &Gpu, on: bool) -> Result<(), GpuError> {
        self.attn.arm_cand_tap(gpu, on)
    }

    /// Layer `layer`'s ring shadow as the host holds it, once the engine
    /// stream has finished every append enqueued before this call (a
    /// synchronize): the row of position `p` at `p · width`. `None` for a
    /// layer this card does not run.
    pub fn shadow_rows(&self, gpu: &Gpu, layer: usize) -> Result<Option<Vec<u16>>, GpuError> {
        gpu.stream().synchronize()?;
        let Some(i) = layer
            .checked_sub(self.layers.start)
            .filter(|&i| i < self.layers.len())
        else {
            return Ok(None);
        };
        let mut out = Vec::new();
        let rows = self.seq.shadows.rows();
        self.seq.shadows.read_rows_into(gpu, i, 0..rows, &mut out)?;
        Ok(Some(out))
    }

    /// [`attach_features`] on the body: refused once a step has run, and
    /// when a tap exists already.
    fn attach_features(&mut self, gpu: &Gpu, layers: &[usize]) -> Result<(), GpuError> {
        const WHAT: &str = "deepseek41 Body::attach_features";
        if self.tap.is_some() || !self.seq.history.is_empty() {
            return Err(GpuError::State {
                what: WHAT,
                missing: "a fresh body: one tap, attached before the first step",
            });
        }
        self.tap = Some(FeatureTap::new(gpu, &self.layers, layers, self.n_embd())?);
        Ok(())
    }

    /// The layers the feature tap reads the input of, in its order; `None`
    /// without a tap.
    #[must_use]
    pub fn feature_layers(&self) -> Option<&[usize]> {
        self.tap.as_ref().map(|t| t.layers.as_slice())
    }

    /// f32 values of one row's features: tapped layers × `n_embd`; 0 without
    /// a tap.
    #[must_use]
    pub fn feature_width(&self) -> usize {
        self.tap.as_ref().map_or(0, FeatureTap::width)
    }

    /// Device bytes of the feature tap's buffer, every row's; 0 without one.
    #[must_use]
    pub fn feature_bytes(&self) -> usize {
        self.tap.as_ref().map_or(0, |t| t.dev.whole().num_bytes())
    }

    /// Rows `0 .. rows` of the feature tap as the last step or pair pass
    /// left them, copied to the host in one transfer (a blocking read on the
    /// engine stream): row `r` holds the features of position `pos + r`.
    /// Refused without a tap, for a row whose last refresh is not the
    /// position after the row before it (row 1 after a one-row step), and
    /// for a position the history no longer holds (taken back).
    pub fn read_features(&mut self, gpu: &Gpu, rows: usize) -> Result<Features<'_>, GpuError> {
        const WHAT: &str = "deepseek41 Body::read_features";
        let len = self.seq.history.len();
        let tap = self.tap.as_mut().ok_or(GpuError::State {
            what: WHAT,
            missing: "a feature tap (attach_features)",
        })?;
        let first = match tap.pos.first().copied().flatten() {
            Some(p) if (1..=PAIR_ROWS).contains(&rows) => p,
            p => {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!("{rows} rows of {PAIR_ROWS}; row 0 holds position {p:?}"),
                });
            }
        };
        for (r, p) in tap.pos.iter().take(rows).enumerate() {
            let want = first as usize + r;
            if *p != u32::try_from(want).ok() || want >= len {
                return Err(GpuError::Shape {
                    what: WHAT,
                    detail: format!(
                        "row {r} holds position {p:?}, not {want} of a history of {len}: a row \
                         the last pass did not run, or a position taken back"
                    ),
                });
            }
        }
        let w = tap.width();
        let host = &mut tap.host[..rows * w];
        let stream = gpu.stream();
        if rows == 1 {
            tap.dev.part(0).copy_to_host(stream, host)?;
        } else {
            tap.dev.whole().copy_to_host(stream, host)?;
        }
        Ok(Features {
            pos: first,
            width: w,
            values: host,
        })
    }

    /// Enqueue the step as [`ChainBody::enqueue_chain`] does, showing
    /// `observe` each [`Seam`] as its launches are enqueued: a gate reads the
    /// streams there after it synchronizes. Asynchronous apart from what the
    /// observer does and the host tier's service of an eager chain.
    pub fn enqueue_observed(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        head: &mut Head,
        observe: &mut dyn FnMut(&Gpu, Seam<'_>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        self.arrive_eager(gpu.stream())?;
        let (parts, hybrid) = self.parts();
        program::walk_step(gpu, w, parts, hybrid, [Some(head), None], observe)
    }

    /// Enqueue the pair pass: rows 0 and 1 — the two tokens
    /// [`Body::decode_pair`] planned, at `pos` and `pos + 1` — one layer
    /// apart on the one stream, `heads[r]` taking row `r`'s logits. Per
    /// layer `l`, each row in turn joins its layer `l − 1`, runs the engram
    /// step where `l` carries one, its attention and its MoE sub-layer up to
    /// the host leg's shadow; so the host serves row 0's layer `l` while the
    /// card runs row 1's layer `l` up to its go, and row 1's while the card
    /// runs row 0's layer `l + 1`. Row 1's attention at layer `l` reads the
    /// cache row row 0 wrote at `l` just before it; nothing row 1 writes is
    /// read by row 0. Every launch is the one-token step's, in the same
    /// order within its row, so the two rows' logits and every cache, row,
    /// key and state are bit for bit those of two steps in turn.
    /// Asynchronous apart from the host tier's service of an eager chain.
    pub fn enqueue_pair(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        heads: [&mut Head; PAIR_ROWS],
    ) -> Result<(), GpuError> {
        self.arrive_eager(gpu.stream())?;
        let (parts, hybrid) = self.parts();
        walk_pair(
            gpu,
            w,
            parts,
            hybrid,
            heads,
            "deepseek41 Body::enqueue_pair",
        )
    }

    /// The pair pass's host half: the step at `pos` for `tokens[0]` into
    /// row 0's image copy, then the step at `pos + 1` for `tokens[1]` into
    /// row 1's — each planned after the tokens before it, the first of the
    /// two included — with both tokens appended to the history.
    pub fn decode_pair(
        &mut self,
        stream: &CudaStream,
        tokens: [u32; PAIR_ROWS],
        pos: u32,
    ) -> Result<(), GpuError> {
        self.admit("deepseek41 Body::decode_pair", Entry::Step)?;
        if self.lanes.len() < PAIR_ROWS {
            return Err(GpuError::State {
                what: "deepseek41 Body::decode_pair",
                missing: "a second row of buffers",
            });
        }
        for (row, (token, pos)) in tokens.into_iter().zip(pos..).enumerate() {
            let input = self.decode_input(token, pos)?;
            self.refresh_row(stream, &input, row)?;
        }
        Ok(())
    }

    /// The longest prefix of at most `n` positions the caches can be cut back
    /// to ([`Body::rollback`]): every position when `n` reaches them all, 0
    /// when nothing shorter can be kept.
    ///
    /// - A compressed stream of ratio `r` keeps its state ring in slot `p %
    ///   r`, and the group of positions `g .. g + r` (`g` a multiple of `r`)
    ///   reads the ring's rows of the positions before the step that
    ///   completes it. A cut to `n` inside a group (`g < n`) needs those of
    ///   `g .. n`, and a later step of the same residue may have overwritten
    ///   them. So `n` is rounded down until, for every ratio, it starts a
    ///   group or the state ring still holds `g .. n` ([`Holds`]). With
    ///   V4.1's ratios 2 and 1 after a plain run of `len` positions: `n` is
    ///   kept when it is even or `len − 1`, else `n − 1`.
    /// - The raw window ring: the step at `n` reads the rows of `n + 1 −
    ///   slots ..= n − 1`; the slots of those that hold another position's
    ///   row ([`Holds::stale`]) are restored from the shadow, which holds the
    ///   rows of positions from `shadow_from` on. A cut that needs a row below
    ///   that keeps nothing. A prompt call leaves some layers' shadow rows
    ///   unwritten ([`Need::hole`]: the CED triangle writes a layer's rows
    ///   only where a later position reads them): a cut that would restore
    ///   one is moved down to the hole's start, the call's first position,
    ///   whose window reads only rows before it. After one call of `P`
    ///   positions that leaves `0` and the call's last few positions: `P`,
    ///   and those whose window starts at or past the last layer's first
    ///   latent row.
    /// - Compressed rows, index keys and lists are indexed by position and
    ///   written by the step that completes them, and a step reads only the
    ///   ones below its own position, so whatever stands at or past the cut
    ///   is never read before it is written again. The engram history is the
    ///   token history, truncated.
    #[must_use]
    pub fn keep_point(&self, n: usize) -> usize {
        self.keep_why(n).0
    }

    /// `n_embd`, as the planner's image holds it.
    fn n_embd(&self) -> usize {
        self.image.layout().dims().n_embd
    }

    /// Take back the tokens from position `pos` on: the next step runs at
    /// `pos`, and the step there and every step after it write what they
    /// did before, bit for bit. `pos` must be a point [`Body::keep_point`]
    /// grants. The ring slots the step at `pos` reads that hold later rows
    /// are restored from the shadow by the next refresh, host to device on
    /// the engine stream and outside any graph (this call has no stream);
    /// nothing else on the device is touched.
    pub fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        let (to, len) = (pos as usize, self.seq.history.len());
        // A cut inside a media span would keep part of an image: refused
        // where it falls, not moved — the caller cuts at the span's start or
        // end. Named before the keep rule, which would answer with the
        // prompt call's hole and hide it.
        if let Some(span) = self
            .seq
            .history
            .media()
            .iter()
            .find(|r| r.start < pos && pos < r.end)
        {
            return Err(GpuError::Shape {
                what: "deepseek41 Body::rollback",
                detail: format!(
                    "back to position {pos}, inside the media span {span:?}: a cut keeps a \
                     span whole or drops it; cut to {} or {}",
                    span.start, span.end
                ),
            });
        }
        let kept = self.keep_point(to);
        if to > len || kept != to {
            return Err(GpuError::Shape {
                what: "deepseek41 Body::rollback",
                detail: format!(
                    "back to position {pos} after {len} tokens: the caches can be cut back to \
                     {kept} at most there (see Body::keep_point)"
                ),
            });
        }
        // Every hole keeps only its part below the cut, also at `to == len`:
        // a hole that starts at or past it holds no position the history
        // keeps.
        self.seq.holes.retain_mut(|h| {
            h.end = h.end.min(to);
            h.start < h.end
        });
        // Also at `to == len`: a prompt call's media spans join the history
        // before its positions, and a call taken back before any of them
        // landed drops its spans here.
        self.seq.history.truncate(to);
        // The keep rule grants no cut past the start of a call that has parts left.
        self.seq.open = None;
        if to < len {
            self.seq.shadow_from = self.seq.shadow_from.min(to);
            self.seq.restore = self.seq.holds.stale(to).next().is_some();
        }
        Ok(())
    }

    /// One host-to-device copy of the whole image into row `row`'s copy,
    /// which must hold the step `input` names; its rows section is then the
    /// arrival's: the row's flag is lowered, and rows already read (the
    /// helper off, or none in flight) are delivered at once, else once the
    /// helper finishes ([`Body::arrive`]).
    fn refresh_row(
        &mut self,
        stream: &CudaStream,
        input: &StepInput,
        row: usize,
    ) -> Result<(), GpuError> {
        self.refresh_on(stream, None, input, row)
    }

    /// [`Body::refresh_row`] on `seq` — a parked slot's sequence, or the
    /// live one when `None`: that sequence's stale ring slots restored from
    /// its own shadows by its own holds, and its holds' record of the row's
    /// position, before the copy into row `row`'s lane.
    fn refresh_on(
        &mut self,
        stream: &CudaStream,
        seq: Option<&mut Seq>,
        input: &StepInput,
        row: usize,
    ) -> Result<(), GpuError> {
        const WHAT: &str = "deepseek41 Body::refresh";
        if self.image.pos() != Some(input.pos) {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!(
                    "the image holds the step at {:?}, the input names {}",
                    self.image.pos(),
                    input.pos
                ),
            });
        }
        let pos = input.pos as usize;
        let seq = seq.unwrap_or(&mut self.seq);
        seq.restore_before(stream, pos)?;
        seq.holds.wrote(pos);
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: WHAT,
            missing: "the row's buffers",
        })?;
        // Synchronizes the stream: no launched copy of the staging is
        // pending from here on.
        let t0 = std::time::Instant::now();
        lane.params.copy_from_host(stream, self.image.words())?;
        self.params_ns += u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some(tap) = self.tap.as_mut() {
            tap.pos[row] = Some(input.pos);
        }
        self.arrival.clear(row)?;
        self.due = Some(row);
        if !self.rows.in_flight() {
            self.arrive()?;
        }
        Ok(())
    }

    /// Deliver the due row's engram rows: take them back from the helper,
    /// write them into the row's staging and raise its flag. The flag is
    /// raised on every path — a launched arrival waits for it — so a helper
    /// that failed leaves the card on the rows the staging held before, and
    /// the failure is returned and refuses every later step until a reset.
    fn arrive(&mut self) -> Result<(), GpuError> {
        let Some(row) = self.due.take() else {
            return Ok(());
        };
        let rows = &mut self.rows;
        let taken = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rows.finish()));
        let delivered = self.arrival.deliver(row, self.rows.engram());
        let result = match taken {
            Ok(taken) => taken.and(delivered),
            Err(p) => {
                self.seq.rows_failed = true;
                std::panic::resume_unwind(p)
            }
        };
        if result.is_err() {
            self.seq.rows_failed = true;
        }
        result
    }

    /// Before an eager chain (not a capture): the due rows delivered, so the
    /// arrival the chain enqueues passes at once. An eager chain's host tier
    /// is served while it is enqueued, and would otherwise wait for a card
    /// held on the flag.
    fn arrive_eager(&mut self, stream: &CudaStream) -> Result<(), GpuError> {
        if capturing(stream)? {
            return Ok(());
        }
        self.arrive()
    }

    /// [`ChainBody::decode_input`]'s work after its admission, on `seq` — a
    /// parked slot's sequence, or the live one when `None`: the rows due
    /// from before delivered, the position checked against that sequence's
    /// own history, the step planned after its tokens (the planner holds no
    /// sequence's state), its rows begun, the image built without them, and
    /// the token pushed onto that history. Refused as `what`.
    fn decode_on(
        &mut self,
        what: &'static str,
        mut seq: Option<&mut Seq>,
        token: u32,
        pos: u32,
    ) -> Result<(), GpuError> {
        self.arrive()?;
        self.rows.finish()?;
        let positions = self.positions();
        let held = seq.as_deref().unwrap_or(&self.seq).history.len();
        if held != pos as usize || held >= positions {
            return Err(GpuError::Shape {
                what,
                detail: format!(
                    "a step at position {pos} after {held} tokens, in caches of {positions} positions"
                ),
            });
        }
        // The step's rows land on pages of this sequence's own before the step is planned,
        // outside any capture.
        self.fit_on(seq.as_deref_mut(), pos as usize, 1)?;
        let Body {
            seq: live,
            planner,
            plan,
            rows,
            image,
            file,
            ..
        } = self;
        let seq = seq.unwrap_or(live);
        planner
            .plan_dead_into(&[token], pos, seq.history.ids(), seq.history.media(), plan)
            .map_err(|e| GpuError::plan(what, e))?;
        rows.begin(file, plan)?;
        // The rows section is written again by the arrival; what it holds
        // here is never read.
        image.build(plan, rows.embd(), rows.engram())?;
        seq.history.push(token);
        Ok(())
    }

    /// The rooms of `seq` (the live sequence when `None`) backed through `pos + rows` positions
    /// and every page a write from `pos` on reaches its own: a fit that runs out of card bytes
    /// asks the residency machine for the shortfall and fits once more
    /// ([`fit_rooms`]). Before the step or the call stages its rows, outside any capture and
    /// any open prompt call. Refused on a card whose lent slots hold no expert
    /// ([`prefill::Bulk::experts_held`]).
    fn fit_on(&mut self, seq: Option<&mut Seq>, pos: usize, rows: usize) -> Result<(), GpuError> {
        if let Some(b) = self.bulk.as_deref() {
            b.experts_held()?;
        }
        let through = (pos + rows).min(self.positions());
        fit_rooms(&mut FitOn { body: self, seq }, pos, through - pos)
    }

    /// The body's buffers a row's launches borrow, apart from the host half,
    /// and the host tier apart from them: every row bound to the live
    /// sequence.
    fn parts(&mut self) -> (Parts<'_>, &mut Hybrid<HostRun>) {
        let Ok(parts) = self.parts_with(|seq| Ok::<_, Infallible>(RowSeqs::One(seq)));
        parts
    }

    /// [`Body::parts`] with the rows bound to the sequences `bind` makes of
    /// the live one ([`RowSeqs`]); `bind`'s refusal is the call's.
    fn parts_with<'a, E>(
        &'a mut self,
        bind: impl FnOnce(&'a mut Seq) -> Result<RowSeqs<'a>, E>,
    ) -> Result<(Parts<'a>, &'a mut Hybrid<HostRun>), E> {
        let Body {
            layers,
            seq,
            steps,
            lanes,
            lists,
            slots,
            hybrid,
            attn,
            ffn,
            glue,
            tap,
            arrival,
            tier,
            join,
            ..
        } = self;
        Ok((
            Parts {
                layers,
                seqs: bind(seq)?,
                steps,
                lanes,
                lists,
                slots,
                attn,
                ffn,
                glue,
                tap: tap.as_mut(),
                arrival,
                tier: tier.as_mut(),
                join: join.as_mut(),
            },
            hybrid,
        ))
    }
}

/// One sequence's rooms as [`fit_rooms`] fits them: the live sequence's, or a parked slot's.
struct FitOn<'a> {
    body: &'a mut Body,
    seq: Option<&'a mut Seq>,
}

impl KvRoomBody for FitOn<'_> {
    const WHAT: &'static str = "deepseek41 Body::fit_on";

    fn fit_each(&mut self, pos: usize, through: usize) -> Result<(), GpuError> {
        let seq = match self.seq.as_deref_mut() {
            Some(seq) => seq,
            None => &mut self.body.seq,
        };
        seq.fit(pos, through)
    }

    fn asks(&self, through: usize) -> usize {
        self.seq.as_deref().unwrap_or(&self.body.seq).asks(through)
    }

    fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
        let engine = Arc::clone(&self.body.engine);
        let Some(ResidencyParts { glue, hybrid, .. }) = self.body.residency_parts() else {
            return Err(GpuError::State {
                what: Self::WHAT,
                missing: "a residency machine to free expert bytes for the stores",
            });
        };
        let freed = glue.free_bytes(hybrid, &engine, want)?;
        Ok(FreedBytes {
            bytes: freed.bytes,
            slots: freed.k,
            layers: freed.layers.len(),
        })
    }

    fn host_asks(&self, through: usize) -> u64 {
        self.seq
            .as_deref()
            .unwrap_or(&self.body.seq)
            .host_asks(through) as u64
    }

    fn host_grow(&mut self) -> Option<(&mut HostGrowBook, &mut dyn HostYielder)> {
        let Body {
            host_grow, hybrid, ..
        } = &mut *self.body;
        let book = host_grow.as_mut()?;
        let residency = hybrid.residency_mut()?;
        Some((book, residency))
    }

    fn gave_back(&mut self, asked: u64, freed: &FreedBytes) {
        self.body.giveback.stats_mut().gave_back(freed.bytes);
        if self.body.giveback.mode() == KvGiveback::Reset {
            self.body.giveback.push(Elastic::GiveBack {
                site: "fit",
                asked,
                freed: *freed,
            });
        }
    }
}

impl KvRoomBody for Body {
    const WHAT: &'static str = "deepseek41 Body";

    fn fit_each(&mut self, pos: usize, through: usize) -> Result<(), GpuError> {
        self.seq.fit(pos, through)
    }

    fn asks(&self, through: usize) -> usize {
        self.seq.asks(through)
    }

    fn host_asks(&self, through: usize) -> u64 {
        self.seq.host_asks(through) as u64
    }

    fn host_grow(&mut self) -> Option<(&mut HostGrowBook, &mut dyn HostYielder)> {
        let Body {
            host_grow, hybrid, ..
        } = self;
        let book = host_grow.as_mut()?;
        let residency = hybrid.residency_mut()?;
        Some((book, residency))
    }

    fn free_expert_bytes(&mut self, want: u64) -> Result<FreedBytes, GpuError> {
        let engine = Arc::clone(&self.engine);
        let Some(ResidencyParts { glue, hybrid, .. }) = self.residency_parts() else {
            return Err(GpuError::State {
                what: Self::WHAT,
                missing: "a residency machine to free expert bytes for the stores",
            });
        };
        let freed = glue.free_bytes(hybrid, &engine, want)?;
        Ok(FreedBytes {
            bytes: freed.bytes,
            slots: freed.k,
            layers: freed.layers.len(),
        })
    }

    fn gave_back(&mut self, asked: u64, freed: &FreedBytes) {
        self.giveback.stats_mut().gave_back(freed.bytes);
        if self.giveback.mode() == KvGiveback::Reset {
            self.giveback.push(Elastic::GiveBack {
                site: "fit",
                asked,
                freed: *freed,
            });
        }
    }
}

impl ElasticBody for Body {
    fn fill_expert_bytes(&mut self, room: u64) -> Result<FilledBytes, GpuError> {
        let t = Instant::now();
        let Some(ResidencyParts { glue, hybrid, .. }) = self.residency_parts() else {
            return Err(GpuError::State {
                what: "deepseek41 Body",
                missing: "a residency machine to fill expert slots from",
            });
        };
        let filled = glue.fill_bytes(hybrid, room)?;
        self.giveback.phases.fill = t.elapsed();
        if let Some(m) = self.hybrid.swap() {
            self.giveback.phases.fill_phases = m.last_fill_phases();
        }
        Ok(FilledBytes {
            bytes: filled.bytes,
            slots: filled.k,
            layers: filled.layers.len(),
        })
    }

    fn seed_filled(&mut self) -> Result<(), GpuError> {
        let stream = Arc::clone(&self.engine);
        let t = Instant::now();
        let report = HostServed::residency_reset(self, &stream)?;
        self.giveback.phases.seed = t.elapsed();
        if let Some(m) = self.hybrid.swap() {
            self.giveback.phases.seed_phases = m.last_reset_phases();
        }
        let Some(report) = report else {
            return Err(GpuError::State {
                what: "deepseek41 Body",
                missing: "a residency machine to copy the restored slots' experts in",
            });
        };
        self.giveback.add_seeded(report.copies as u64);
        Ok(())
    }

    fn expert_quantum(&self) -> Option<(u64, u64)> {
        self.residency_glue.quantum(&self.hybrid)
    }

    fn withdrawn_slots(&self) -> usize {
        self.residency_glue.withdrawn_slots(&self.hybrid)
    }

    fn withdrawn_most(&self) -> usize {
        self.residency_glue.withdrawn_most(&self.hybrid)
    }

    fn blocked(&self) -> Option<String> {
        self.hybrid.is_poisoned().then(|| {
            "the host tier is poisoned (its refusal lifts after this reset): the restore waits \
             for the next one"
                .to_owned()
        })
    }

    fn elastic_stats(&mut self) -> &mut ElasticStats {
        self.giveback.stats_mut()
    }

    fn take_moves(&mut self) -> Vec<Elastic> {
        self.giveback.take_moves()
    }
}

impl Body {
    /// Whether a reset restores what the sequence it ends demoted ([`KvGiveback`]).
    #[must_use]
    pub fn kv_giveback(&self) -> KvGiveback {
        self.giveback.mode()
    }

    /// Set the K/V give-back mode. [`KvGiveback::Reset`] is refused by name without a K/V floor
    /// or without a residency machine.
    ///
    /// # Errors
    ///
    /// As above.
    pub fn set_kv_giveback(&mut self, mode: KvGiveback) -> Result<(), GpuError> {
        if mode == KvGiveback::Reset {
            if self.kv_floor.is_none() {
                return Err(GpuError::State {
                    what: "deepseek41 Body",
                    missing: "a load planned at a K/V floor for a give-back at a reset",
                });
            }
            if self.expert_quantum().is_none() {
                return Err(GpuError::State {
                    what: "deepseek41 Body",
                    missing: "a residency machine for a give-back at a reset (BLOOMERY_RESIDENCY \
                              off holds none)",
                });
            }
        }
        self.giveback.set_mode(mode);
        Ok(())
    }

    /// The give-back's counters over the load's life ([`ElasticStats`]).
    #[must_use]
    pub fn kv_giveback_stats(&self) -> ElasticStats {
        self.giveback.stats()
    }

    /// Where the last reset's wall went ([`GivePhases`]).
    #[must_use]
    pub fn kv_giveback_phases(&self) -> GivePhases {
        self.giveback.phases
    }

    /// The experts the restores' seeds copied onto the card over the load's life.
    #[must_use]
    pub fn kv_seeded(&self) -> u64 {
        self.giveback.seeded()
    }
}

/// Row `row`'s buffers as [`Body::row_buffers`] shows them.
pub struct RowBuffers<'a> {
    pub streams: [&'a DeviceBuffer<f32>; 2],
    pub folds: [&'a DeviceBuffer<f32>; 2],
    pub lists: &'a [DeviceBuffer<u32>],
}

/// The body's step buffers and pieces, borrowed apart from its host half
/// and its host tier: what one row's launches take besides the tier, which
/// the step's port lends them ([`program`]). Each row's caches and ring
/// shadows are its sequence's (`seqs`).
struct Parts<'a> {
    layers: &'a Range<usize>,
    seqs: RowSeqs<'a>,
    steps: &'a [LayerStep],
    lanes: &'a mut [Lane],
    lists: &'a mut [Vec<DeviceBuffer<u32>>],
    slots: &'a DeviceTensor<u32>,
    attn: &'a mut AttnChain,
    ffn: &'a mut FfnPiece,
    glue: &'a mut Glue,
    tap: Option<&'a mut FeatureTap>,
    arrival: &'a RowsArrival,
    /// The stage card's side of the tier layers, on a load with a tier card.
    tier: Option<&'a mut TierPiece>,
    /// The rank's side of the ranks' sums, on a rank of a tensor-parallel load.
    join: Option<&'a mut Sums>,
}

impl Parts<'_> {
    /// Row `row`'s start: the attention piece's gather of the row's step
    /// words, then the embedding broadcast into the row's streams and layer
    /// 0's input.
    fn begin_row(&mut self, gpu: &Gpu, row: usize, cur: &mut Cursor) -> Result<(), GpuError> {
        let (attn, glue) = (&mut *self.attn, &*self.glue);
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        attn.enqueue_step_of(gpu, &lane.params, row)?;
        let Lane { hc, folds, params } = lane;
        let [s0, _] = hc;
        let [f0, _] = folds;
        glue.enqueue_embed(gpu, params, s0.buf_mut(), f0)?;
        *cur = Cursor::default();
        Ok(())
    }

    /// Row `row`'s engram step before layer `l` (index `i`), where the layer
    /// carries one; whether it does.
    fn engram(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        i: usize,
        l: usize,
        row: usize,
        cur: &mut Cursor,
    ) -> Result<bool, GpuError> {
        if !self.steps[i].engram {
            return Ok(false);
        }
        let (glue, pre) = (&mut *self.glue, self.ffn.taps_of(row)?.hc);
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        let (streams, out) = ping(&mut lane.hc, cur.s);
        let [f0, f1] = &mut lane.folds;
        glue.enqueue_engram_of(
            gpu,
            w,
            (l, row),
            EngramStep {
                streams: streams.buf(),
                pre,
                out: out.buf_mut(),
                input: if cur.f == 0 { f0 } else { f1 },
            },
            self.join.as_deref_mut(),
        )?;
        cur.s ^= 1;
        Ok(true)
    }

    /// Row `row`'s attention sub-layer of layer `l` (index `i`).
    fn attn(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        i: usize,
        l: usize,
        row: usize,
        cur: &mut Cursor,
    ) -> Result<(), GpuError> {
        let step = self.steps[i];
        let lists = self.lists.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's lists",
        })?;
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        let (streams_in, streams_out) = ping(&mut lane.hc, cur.s);
        let (fold_in, fold_out) = ping(&mut lane.folds, cur.f);
        let Seq { kv, shadows, .. } = self.seqs.of(row)?;
        let LayerIo {
            ring,
            shadow,
            compressed,
            selection,
        } = layer_io(kv, shadows, lists, i, &step)?;
        self.attn.enqueue_layer_of(
            gpu,
            w,
            l,
            row,
            AttnIo {
                streams_in: streams_in.buf(),
                fold_in,
                streams_out: streams_out.buf_mut(),
                fold_out,
                ring,
                shadow,
                compressed,
                selection,
            },
            self.join.as_deref_mut(),
        )?;
        cur.s ^= 1;
        cur.f ^= 1;
        Ok(())
    }

    /// Row `row`'s MoE sub-layer of layer `l` (index `i`) up to its host
    /// leg's go; reads the halves `cur` names.
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer, its row and cursor, the weights and the host tier (rust-quality R8)"
    )]
    fn ffn_front<'w>(
        &mut self,
        gpu: &Gpu,
        w: &'w Weights,
        i: usize,
        l: usize,
        row: usize,
        cur: Cursor,
        hybrid: &mut Hybrid<HostRun>,
    ) -> Result<GoFront<'w>, GpuError> {
        let step = self.steps[i];
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        let (streams_in, streams_out) = ping(&mut lane.hc, cur.s);
        let (fold_in, fold_out) = ping(&mut lane.folds, cur.f);
        let io = FfnIo {
            streams: streams_in.buf(),
            fold_in,
            streams_out: streams_out.buf_mut(),
            fold_out: step.folds.then_some(fold_out),
            slots: self.slots,
        };
        match self.tier.as_deref_mut() {
            Some(tier) if hybrid.on_tier(l)? > 0 => self.ffn.enqueue_go_front_tier(
                gpu,
                w,
                CardStacks::of(w, l)?,
                &io,
                hybrid,
                l,
                row,
                tier,
            ),
            _ => self
                .ffn
                .enqueue_go_front(gpu, w, CardStacks::of(w, l)?, &io, hybrid, l, row),
        }
    }

    /// Row `row`'s MoE sub-layer of layer index `i` in its host leg's
    /// shadow, after its [`Parts::ffn_front`] with the same cursor gave `go`:
    /// the piece's own work, then the token-only work of the engram site at
    /// the next layer.
    #[allow(
        clippy::too_many_arguments,
        reason = "the layer, its row, cursor and front, the weights and the host tier (rust-quality R8)"
    )]
    fn ffn_shadow(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        i: usize,
        row: usize,
        cur: Cursor,
        go: GoFront<'_>,
        hybrid: &Hybrid<HostRun>,
    ) -> Result<(), GpuError> {
        let step = self.steps[i];
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        let Lane { hc, folds, params } = lane;
        let (streams_in, streams_out) = ping(hc, cur.s);
        let (fold_in, fold_out) = ping(folds, cur.f);
        let mut engram_kv = step.shadow_site.map(|layer| EngramKv {
            glue: &mut *self.glue,
            w,
            params: &mut *params,
            layer,
            row,
            arrive: step.arrive.then_some(self.arrival),
            join: self.join.as_deref_mut(),
        });
        let mut one: [&mut dyn ShadowWork; 1];
        let shadow: &mut [&mut dyn ShadowWork] = match engram_kv.as_mut() {
            Some(job) => {
                one = [job as &mut dyn ShadowWork];
                &mut one
            }
            None => &mut [],
        };
        self.ffn.enqueue_go_shadow(
            gpu,
            go,
            &FfnIo {
                streams: streams_in.buf(),
                fold_in,
                streams_out: streams_out.buf_mut(),
                fold_out: step.folds.then_some(fold_out),
                slots: self.slots,
            },
            hybrid.boundary(),
            shadow,
        )
    }

    /// Row `row`'s MoE sub-layer of layer `l` (index `i`) from its wait on,
    /// after its [`Parts::ffn_shadow`] with the same cursor.
    fn ffn_join(
        &mut self,
        gpu: &Gpu,
        i: usize,
        l: usize,
        row: usize,
        cur: &mut Cursor,
        hybrid: &mut Hybrid<HostRun>,
    ) -> Result<(), GpuError> {
        let step = self.steps[i];
        let lane = self.lanes.get_mut(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        let (streams_in, streams_out) = ping(&mut lane.hc, cur.s);
        let (fold_in, fold_out) = ping(&mut lane.folds, cur.f);
        let io = FfnIo {
            streams: streams_in.buf(),
            fold_in,
            streams_out: streams_out.buf_mut(),
            fold_out: step.folds.then_some(fold_out),
            slots: self.slots,
        };
        match self.tier.as_deref() {
            Some(tier) if hybrid.on_tier(l)? > 0 => {
                self.ffn
                    .enqueue_join_half_tier(gpu, io, hybrid, l, row, tier)?;
            }
            _ => self
                .ffn
                .enqueue_join_half(gpu, io, hybrid, (l, row), self.join.as_deref_mut())?,
        }
        cur.s ^= 1;
        if step.folds {
            cur.f ^= 1;
        }
        if let Some(tap) = self.tap.as_deref_mut() {
            tap.enqueue(gpu, i, row, lane.hc[cur.s].buf())?;
        }
        Ok(())
    }

    /// Row `row`'s end: its streams' collapse into `head`, and the head.
    fn head(
        &mut self,
        gpu: &Gpu,
        w: &Weights,
        row: usize,
        cur: Cursor,
        head: &mut Head,
    ) -> Result<(), GpuError> {
        let pre = self.ffn.taps_of(row)?.hc;
        let lane = self.lanes.get(row).ok_or(GpuError::State {
            what: "deepseek41 Body::enqueue_chain",
            missing: "the row's buffers",
        })?;
        self.glue
            .enqueue_head(gpu, w, lane.hc[cur.s].buf(), pre, head)
    }
}

/// The pair walk ([`program::walk_step`]) of `parts`' two rows, row `r` into
/// `heads[r]`: the pair pass's and a pass of several slots' alike, so the
/// two share one go order. Refused as `what` without a second row of
/// buffers or a layer.
fn walk_pair(
    gpu: &Gpu,
    w: &Weights,
    parts: Parts<'_>,
    hybrid: &mut Hybrid<HostRun>,
    heads: [&mut Head; PAIR_ROWS],
    what: &'static str,
) -> Result<(), GpuError> {
    if parts.lanes.len() < PAIR_ROWS {
        return Err(GpuError::State {
            what,
            missing: "a second row of buffers",
        });
    }
    if parts.layers.is_empty() {
        return Err(GpuError::State {
            what,
            missing: "a layer",
        });
    }
    let [a, b] = heads;
    program::walk_step(
        gpu,
        w,
        parts,
        hybrid,
        [Some(a), Some(b)],
        &mut |_, _| Ok(()),
    )
}

/// Layer `i`'s window ring and its shadow, the compressed rows its attention
/// reads and the list it reads them through, out of the body's layers `kv`,
/// `shadows` and `lists`.
fn layer_io<'a>(
    kv: &'a mut [LayerKv],
    shadows: &'a mut Shadows,
    lists: &'a mut [DeviceBuffer<u32>],
    i: usize,
    step: &LayerStep,
) -> Result<LayerIo<'a>, GpuError> {
    let refuse = |detail: &'static str| GpuError::State {
        what: "deepseek41 Body::enqueue_chain",
        missing: detail,
    };
    let (before, rest) = kv.split_at_mut(i);
    let selection = match step.list {
        ListOf::None => Selection::None,
        ListOf::Reads(j) => Selection::Read(lists.get(j).ok_or(refuse("the layer's list"))?),
        ListOf::Writes { list, keys } => Selection::Run {
            keys: keys
                .map(|k| {
                    before
                        .get(k)
                        .and_then(|b| b.keys.as_deref())
                        .ok_or(refuse("the key source layer's index keys"))
                })
                .transpose()?,
            list: lists.get_mut(list).ok_or(refuse("the layer's list"))?,
        },
    };
    let LayerKv {
        ring,
        rows,
        keys,
        values,
        scores,
    } = rest.first_mut().ok_or(refuse("the layer's cache"))?;
    let shadow = shadows
        .layer_mut(i)
        .ok_or(refuse("the layer's ring shadow"))?;
    let compressed = match step.rows {
        RowsOf::None => Compressed::None,
        RowsOf::Reads(src) => {
            let rows = before
                .get(src)
                .and_then(|k| k.rows.as_deref())
                .ok_or(refuse("the source layer's compressed rows"))?;
            Compressed::Read(rows)
        }
        RowsOf::Source => {
            let rows = rows
                .as_deref_mut()
                .ok_or(refuse("the layer's own compressed rows"))?;
            let state = match (values.as_mut(), scores.as_mut()) {
                (Some(v), Some(sc)) => Some((v, sc)),
                _ => None,
            };
            Compressed::Source(SourceIo {
                rows,
                keys: keys.as_deref_mut(),
                ring: state,
            })
        }
    };
    Ok(LayerIo {
        ring,
        shadow,
        compressed,
        selection,
    })
}

/// The host's record of which position's row each cache slot that a later
/// position overwrites holds — the raw window ring's `slots` and each
/// compressed stream's state ring of `ratio` — every layer alike, since every
/// step writes every layer's slots. [`Body::keep_point`] reads it.
#[derive(Clone, Hash)]
struct Holds {
    ring: Vec<Option<usize>>,
    /// Per stream of the plan, above ratio 1: its ratio and its slots.
    states: Vec<(usize, Vec<Option<usize>>)>,
}

impl Holds {
    fn new(slots: usize, ratios: &[u32]) -> Holds {
        Holds {
            ring: vec![None; slots],
            states: ratios
                .iter()
                .map(|&r| r as usize)
                .filter(|&r| r > 1)
                .map(|r| (r, vec![None; r]))
                .collect(),
        }
    }

    /// The caches as a run of `len` positions from a reset leaves them.
    fn known(&mut self, len: usize) {
        self.ring.fill(None);
        for (_, s) in &mut self.states {
            s.fill(None);
        }
        let back = self
            .states
            .iter()
            .map(|&(r, _)| r)
            .fold(self.ring.len(), usize::max);
        for q in len.saturating_sub(back)..len {
            self.wrote(q);
        }
    }

    /// The step at `p` writes its ring slot and its state slots.
    fn wrote(&mut self, p: usize) {
        self.ring_wrote(p);
        for (r, s) in &mut self.states {
            s[p % *r] = Some(p);
        }
    }

    fn ring_wrote(&mut self, p: usize) {
        let n = self.ring.len();
        if n > 0 {
            self.ring[p % n] = Some(p);
        }
    }

    /// Whether every state ring still holds the positions the group of `n`
    /// reads from it: those of `g .. n`, `g` the group's start.
    fn state_keeps(&self, n: usize) -> bool {
        self.states.iter().all(|(r, s)| {
            let g = n - n % r;
            (g..n).all(|q| s[q % r] == Some(q))
        })
    }

    /// The positions the step at `n` reads from the ring, `n + 1 − slots ..=
    /// n − 1`, whose slot holds another position's row.
    fn stale(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
        let slots = self.ring.len();
        ((n + 1).saturating_sub(slots)..n).filter(move |&q| self.ring[q % slots] != Some(q))
    }

    /// [`Holds::stale`] as runs of consecutive positions.
    fn stale_runs(&self, n: usize) -> Vec<Range<usize>> {
        let mut runs: Vec<Range<usize>> = Vec::new();
        for q in self.stale(n) {
            match runs.last_mut() {
                Some(r) if r.end == q => r.end = q + 1,
                _ => runs.push(q..q + 1),
            }
        }
        runs
    }
}

/// A layer's caches as [`layer_io`] lends them to its attention.
struct LayerIo<'a> {
    ring: &'a mut DeviceTensor<u16>,
    shadow: &'a mut DeviceTensor<u16>,
    compressed: Compressed<'a>,
    selection: Selection<'a>,
}

/// Rows of features [`Body::read_features`] brought to the host: row `r`
/// is `values[r * width ..][.. width]`, the features of position `pos + r`.
pub struct Features<'a> {
    pub pos: u32,
    pub width: usize,
    pub values: &'a [f32],
}

impl Features<'_> {
    /// Row `r`'s features.
    #[must_use]
    pub fn row(&self, r: usize) -> Option<&[f32]> {
        self.values.get(r * self.width..(r + 1) * self.width)
    }
}

/// The feature tap ([`attach_features`]): per row, the stream means of the
/// tapped layers' inputs, concatenated in the tap's order, on the card and
/// their host copy.
struct FeatureTap {
    hc: HcKernels,
    /// The tapped layers, in order.
    layers: Vec<usize>,
    /// Per layer of the card, by index: the tap slot its streams fill — the
    /// slot of the layer after it.
    after: Vec<Option<usize>>,
    n_embd: usize,
    /// Row `r`'s features: part `r`.
    dev: PartedBuffer<f32, PAIR_ROWS>,
    host: Vec<f32>,
    /// The position each row's last refresh named: the one its features hold
    /// once that step has run.
    pos: [Option<u32>; PAIR_ROWS],
}

impl FeatureTap {
    fn new(
        gpu: &Gpu,
        card: &Range<usize>,
        layers: &[usize],
        n_embd: usize,
    ) -> Result<FeatureTap, GpuError> {
        const WHAT: &str = "deepseek41 FeatureTap::new";
        let increasing = layers.windows(2).all(|w| w[0] < w[1]);
        let mut after = vec![None; card.len()];
        for (k, &l) in layers.iter().enumerate() {
            let i = l
                .checked_sub(1)
                .and_then(|b| b.checked_sub(card.start))
                .filter(|&i| i < card.len() && increasing);
            match i {
                Some(i) => after[i] = Some(k),
                None => {
                    return Err(GpuError::Shape {
                        what: WHAT,
                        detail: format!(
                            "tapped layers {layers:?}: each strictly after the one before, and the \
                             layer before each one on this card's {card:?}"
                        ),
                    });
                }
            }
        }
        let width = layers.len() * n_embd;
        if width == 0 {
            return Err(GpuError::Shape {
                what: WHAT,
                detail: format!("tapped layers {layers:?} of {n_embd} values"),
            });
        }
        Ok(FeatureTap {
            hc: HcKernels::load(gpu.context())?,
            layers: layers.to_vec(),
            after,
            n_embd,
            dev: PartedBuffer::zeroed(gpu.stream(), [width; PAIR_ROWS])?,
            host: bloomery_gpu::host_filled(PAIR_ROWS * width),
            pos: [None; PAIR_ROWS],
        })
    }

    fn width(&self) -> usize {
        self.layers.len() * self.n_embd
    }

    /// Row `row`'s mean of `streams`, the streams layer index `i` of the card
    /// left, where the layer after it is tapped. Asynchronous, capturable.
    fn enqueue(
        &mut self,
        gpu: &Gpu,
        i: usize,
        row: usize,
        streams: &DeviceBuffer<f32>,
    ) -> Result<(), GpuError> {
        let Some(k) = self.after.get(i).copied().flatten() else {
            return Ok(());
        };
        let n = self.n_embd;
        self.hc
            .enqueue_mean(gpu.stream(), streams, n, k * n, self.dev.part_mut(row))
    }
}

impl Body {
    /// Card `card` of `plan` resident ([`GpuModel::load_placed`]): the
    /// card's segments, the joined projections ([`Body::derive`]), the host
    /// set read in, the body over them ([`Body::load_placed`]) sized from
    /// `meta`'s hparams under `meta`'s levers, and the head when the card
    /// carries it. `meta` is what the plan was made from.
    pub fn open_placed(
        file: Split,
        plan: &Plan<'_>,
        card: usize,
        meta: &BodyMeta,
    ) -> Result<Deepseek41Model, GpuError> {
        Body::open_placed_tiered(file, plan, card, None, meta)
    }

    /// [`Body::open_placed`] with the tier cards `tiers` hung under the host
    /// tier, tier `t` the `t`-th: the plan's routed segments on each tier's
    /// card load onto that card ([`Weights::load_placed`]), the slot map
    /// sends their experts to it ([`SlotMap::of_plan_tiers`]), and each layer
    /// that holds one runs as a tier layer ([`crate::chain::ffn`]'s tier
    /// entries), and under the batch feed the prompt batch's buffers are made
    /// here ([`prefill::prepare_prefill`]): making them inside a prompt call
    /// loads modules, which waits on a context whose tier stream a lost card
    /// holds. More tier cards than the host tier serves are refused by name
    /// before anything uploads ([`refuse_tier_count`]). Without a tier it is
    /// [`Body::open_placed`], launch for launch. The plan counts one
    /// sequence: [`Body::open_placed_slots`] loads one that counts more.
    pub fn open_placed_tiered(
        file: Split,
        plan: &Plan<'_>,
        card: usize,
        tiers: impl IntoIterator<Item = TierOpen>,
        meta: &BodyMeta,
    ) -> Result<Deepseek41Model, GpuError> {
        Body::open_placed_slots(file, plan, card, tiers, meta, NonZeroUsize::MIN)
    }

    /// [`Body::open_placed_tiered`] by a plan that counts `slots` resident
    /// sequences (`PlanInputs::plan_with_slots`): the model then makes up to
    /// `slots` of them, the live one included ([`GpuModel::add_slots`]), and
    /// refuses one past them by name ([`Slots::new_seq`]) — a sequence the
    /// plan did not count is card and page-locked host memory nothing
    /// reserved.
    pub fn open_placed_slots(
        file: Split,
        plan: &Plan<'_>,
        card: usize,
        tiers: impl IntoIterator<Item = TierOpen>,
        meta: &BodyMeta,
        slots: NonZeroUsize,
    ) -> Result<Deepseek41Model, GpuError> {
        meta.levers.check()?;
        let tiers: Vec<TierOpen> = tiers.into_iter().collect();
        refuse_tier_count(TIER_MAP_BEFORE_UPLOAD, tiers.len())?;
        if !tiers.is_empty() {
            // The map refuses an expert on two devices before anything
            // uploads, under a name of its own: the load's map is checked again
            // after the uploads (`Body::load_placed`).
            let layers = plan
                .machine
                .cards
                .get(card)
                .ok_or_else(|| GpuError::Shape {
                    what: "deepseek41 Body::open_placed_tiered",
                    detail: format!("the plan has no card {card}"),
                })?
                .layers
                .clone();
            let cards: Vec<usize> = tiers.iter().map(|t| t.card).collect();
            SlotMap::of_plan_tiers(plan, card, &cards, layers, meta.hp.experts.n_expert)
                .map_err(|e| GpuError::plan(TIER_MAP_BEFORE_UPLOAD, e))?;
        }
        let tiered = !tiers.is_empty();
        let residency = ResidencySpec {
            lever: meta.levers.residency,
            pool: ChurnHosting::Hosted,
            delay: swap::LIVE_DELAY,
            deadline: swap::DEADLINE,
            top_k: meta.hp.experts.n_used,
            max_rows: PAIR_ROWS,
            stacks: Arc::new(swap::Ds41Stacks::of(plan)?),
        };
        let mut m = GpuModel::load_placed_with(
            file,
            plan,
            card,
            meta.levers.host,
            residency,
            Body::derive,
            |gpu, file, _w, residency, residency_glue| {
                let on = LoadOn { card, tiers, slots };
                Body::load_placed(gpu, file, plan, on, meta, residency, residency_glue)
            },
        )?;
        // The router levers, set before the first step so the capture holds their launches: the
        // dials as the binary parsed them, the mask and census files from the environment.
        let setup = RouteSetup::with_env_files(meta.levers.route)?;
        if setup.any() || setup.dials.bonus_unset() {
            let (gpu, w, body) = m.body_parts("deepseek41 Body::open_placed_slots")?;
            body.set_route_dials((gpu, w, meta.hp.n_layer), &setup)?;
        }
        if tiered && meta.levers.prefill == PrefillMode::Batch {
            prefill::prepare_prefill(&mut m)?;
        }
        Ok(m)
    }

    /// The router levers of the load (`BLOOMERY_ROUTE_RESIDENT_BONUS`, `BLOOMERY_ROUTE_TOPK`,
    /// `BLOOMERY_ROUTE_MASK`, `BLOOMERY_ROUTE_CENSUS`) over a model of `n_layer` layers
    /// ([`FfnPiece::set_route_dials`]), and the host tier's skip of the slots a cut leaves unrun
    /// (`HostTier::set_route_cut`). Refused by name: a cut above `k`, the dials beside an expert
    /// tier card (its images carry the slot weights the cut zeroes on the stage card only), and
    /// what [`RouteSetup::check`] refuses. An unset bonus is resolved over the load's slot map
    /// ([`FfnPiece::set_route_dials`], [`Body::route_bonus`]). All off leaves the load as it was.
    /// Load-time only.
    pub fn set_route_dials(
        &mut self,
        (gpu, w, n_layer): (&Gpu, &Weights, usize),
        setup: &RouteSetup,
    ) -> Result<(), GpuError> {
        let beside = Beside {
            draft: DraftRows::None,
            tier: self.tier.is_some(),
            softmax: false,
        };
        let cut = self.ffn.set_route_dials((gpu, w, n_layer), setup, beside)?;
        self.hybrid.set_route_cut(cut);
        Ok(())
    }

    /// The resident bonus the load runs and why; `None` where the load's router levers were not
    /// set (no placed load, or a binary that resolved none).
    #[must_use]
    pub fn route_bonus(&self) -> Option<BonusPick> {
        self.ffn.route_bonus()
    }

    /// Write the routing census now; nothing with the census off.
    pub fn flush_census(&self) -> Result<(), GpuError> {
        self.ffn.flush_census()
    }

    /// V4.1 derives no new values at load: it moves the attention's Q3_K
    /// projections that read one activation into row joins
    /// ([`join_projections`]), one launch per join.
    fn derive(
        stream: &CudaStream,
        file: &Split,
        layers: Range<usize>,
        w: &mut Weights,
    ) -> Result<(), GpuError> {
        let hp = Hparams::read(file).map_err(|e| GpuError::plan("deepseek41 Body::derive", e))?;
        join_projections(stream, &hp, layers, w)
    }

    /// The body of card `on.card`: its buffers sized from `meta`'s hparams —
    /// the hyperparameters the plan was made from — at the plan's `ctx_max`,
    /// its slot map from the plan's routed segments on the card, the host
    /// tier over the file holding `residency`, the load's host set, the
    /// three pieces, under `meta`'s levers, and the live sequence of the
    /// `on.slots` the plan counts. `residency_glue` is the load's residency
    /// side ([`ResidencyGlue`]), whose machine the body starts once its
    /// pieces are sized.
    fn load_placed(
        gpu: &Gpu,
        file: &Arc<Split>,
        plan: &Plan<'_>,
        on: LoadOn,
        meta: &BodyMeta,
        residency: HostResidency,
        residency_glue: ResidencyGlue,
    ) -> Result<Body, GpuError> {
        const WHAT: &str = "deepseek41 Body::load_placed";
        let refuse = |detail: String| GpuError::Shape { what: WHAT, detail };
        let (hp, cfg) = (&meta.hp, meta.levers);
        let LoadOn {
            card,
            tiers,
            slots: planned,
        } = on;
        prefill::check_group(cfg.group)?;
        prefill::check_bulk(cfg.bulk)?;
        prefill::check_cut(cfg.cut)?;
        let spec = plan
            .machine
            .cards
            .get(card)
            .ok_or_else(|| refuse(format!("the plan has no card {card}")))?;
        let layers = spec.layers.clone();
        if hp.n_layer != plan.model.layers || layers.end > hp.n_layer {
            return Err(refuse(format!(
                "the card runs layers {layers:?} of a plan of {} layers; the file has {}",
                plan.model.layers, hp.n_layer
            )));
        }
        if layers.len() > usize::BITS as usize {
            return Err(refuse(format!(
                "the card runs {} layers; the group pick flags hold {}",
                layers.len(),
                usize::BITS
            )));
        }
        let ctx_max = usize::try_from(plan.ctx_max)
            .map_err(|_| refuse(format!("ctx_max {} passes usize", plan.ctx_max)))?;
        gpu.context().bind_to_thread()?;
        let tier_cards: Vec<usize> = tiers.iter().map(|t| t.card).collect();
        let map =
            SlotMap::of_plan_tiers(plan, card, &tier_cards, layers.clone(), hp.experts.n_expert)?;
        // The common chain's host-run build: a paged plan's NVMe expert tier
        // is attached before the run's first call.
        let first = host_first(hp, &layers);
        let host = bloomery_gpu::model::host_run(
            gpu.context(),
            plan,
            file,
            first..layers.end,
            cfg.host.r8,
            residency.arena(),
            host_widths(hp),
            |src| host::layers(src, hp, first..layers.end),
        )?;
        residency_glue.attach_tier(host.tier())?;
        let at = Assembly {
            layers,
            ctx_max,
            slots: planned.get(),
            cols: 0..hp.engram()?.rows_per_token(),
            join: None,
            stored: None,
            kv: (
                KvLayout::from_file(file, hp)
                    .map_err(|e| GpuError::plan(WHAT, e))?
                    .with_comp_kv(cfg.comp_kv),
                plan.kv_host,
                CardKeep::of(plan, &plan.machine.cards[card], gpu.opened_free()),
            ),
        };
        // A plan that keeps host experts to yield to its K/V's growth reads that growth in its
        // rooms' host pages, the page read once here.
        let host_grow = HostGrowBook::at_load(plan, gpu.context().ordinal())?;
        let mut body = Body::assemble(
            gpu,
            file,
            meta,
            at,
            (map, host),
            residency_glue,
            |gpu, hybrid| {
                hybrid.keep_residency(residency);
                if tiers.is_empty() {
                    return Ok(None);
                }
                let map = hybrid.slots().clone();
                let tier_cards = tiers
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        open_tier(gpu, file, plan, t, i, hp, &map, cfg.host.card_dontneed)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                hybrid.attach_tiers(tier_cards, gpu)?;
                // The tiers' batch staging is reserved on their cards by the plan,
                // so it is made at load, not at the first prompt.
                hybrid.prepare_batch(gpu.context(), prefill::T_MAX)?;
                hybrid
                    .check_tier_reserves(plan, &tiers.iter().map(|t| t.card).collect::<Vec<_>>())?;
                Ok(Some(TierPiece::new(gpu, hybrid.slots(), PAIR_ROWS)?))
            },
        )?;
        body.host_grow = host_grow;
        body.plan_prompt = Some(plan.host.prompt_bytes);
        body.kv_floor = plan.kv_floor.and_then(|f| usize::try_from(f).ok());
        Ok(body)
    }

    /// The body of `meta`'s hyperparameters on `gpu` over `file`, from what
    /// its load decided (`at`), its slot map and host tier, and its residency
    /// side: the step's host half and image, the three pieces, the host
    /// tier's join, and the live sequence. `tiers` hangs the load's tier
    /// cards, if any, under the host tier once it is made, and gives the stage
    /// card's side of them.
    fn assemble(
        gpu: &Gpu,
        file: &Arc<Split>,
        meta: &BodyMeta,
        at: Assembly<'_>,
        (map, host): (SlotMap, HostRun),
        residency_glue: ResidencyGlue,
        tiers: impl FnOnce(&Gpu, &mut Hybrid<HostRun>) -> Result<Option<TierPiece>, GpuError>,
    ) -> Result<Body, GpuError> {
        const WHAT: &str = "deepseek41 Body::assemble";
        let refuse = |detail: String| GpuError::Shape { what: WHAT, detail };
        let (hp, cfg) = (&meta.hp, meta.levers);
        let Assembly {
            layers,
            ctx_max,
            slots: planned,
            cols,
            join,
            stored,
            kv: (kv, word, keep),
        } = at;
        let stream = gpu.stream();
        let planner =
            Planner::from_file(file, hp, ctx_max as u64).map_err(|e| GpuError::plan(WHAT, e))?;
        let kv_rooms = KvRooms::new(&kv, word, keep)?;
        let seq = Seq::new(
            gpu,
            hp,
            layers.clone(),
            ctx_max,
            (planner.stream_ratios(), &kv_rooms),
        )?;
        let row_bytes = engram_row_bytes(file, hp)?;
        let n_cols = cols.len();
        let rows = StepRows::open(file, hp, STEP_TOKENS, cfg.rows, cols, stored)?;
        if rows.row_bytes() != row_bytes {
            return Err(refuse(format!(
                "the engram tables' rows are {row_bytes} bytes, the step's host half reads {}",
                rows.row_bytes()
            )));
        }
        let mut dims = ImageDims::of(hp, &planner, STEP_TOKENS, row_bytes);
        dims.engram_bytes = hp.engram()?.layer_ids.len() * n_cols * row_bytes;
        let (window, yarn) = rope_specs(hp)?;
        let image = StepImage::new(ImageLayout::new(dims)?, &window, &yarn)?;
        let lanes = (0..PAIR_ROWS)
            .map(|_| Lane::new(stream, hp, image.layout().words()))
            .collect::<Result<Vec<_>, _>>()?;
        let arrival = RowsArrival::new(gpu.context(), PAIR_ROWS, image.layout())?;

        let slots = Arc::new(DeviceTensor::upload(
            stream,
            &map.stage_view(),
            layers.len(),
            hp.experts.n_expert,
        )?);

        let attn = AttnChain::with_rows_kv(
            gpu,
            hp,
            layers.clone(),
            image.layout(),
            &planner,
            PAIR_ROWS,
            cfg.comp_kv,
        )?;
        let mut ffn = FfnPiece::with_rows(gpu, hp, &map, PAIR_ROWS)?;
        let card_leg = hp.on_leg();
        if card_leg {
            ffn.prepare_leg(gpu)?;
        }
        let glue = Glue::with_rows(gpu, hp, image.layout(), PAIR_ROWS)?;
        let steps = layer_steps(hp, &layers, &seq.kv, &ffn, &glue)?;
        let writers = steps
            .iter()
            .filter(|s| matches!(s.list, ListOf::Writes { .. }))
            .count();
        let lists = (0..PAIR_ROWS)
            .map(|_| {
                (0..writers)
                    .map(|_| DeviceBuffer::zeroed(stream, STEP_TOKENS * attn.list_len()))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;

        let boundary = Boundary::with_rows(
            gpu.context(),
            stream,
            BoundaryShape {
                hidden: hp.n_embd,
                n_used: hp.experts.n_used,
            },
            PAIR_ROWS,
        )?;
        let file = Arc::clone(file);
        let nvme_tier = host.tier().cloned();
        let mut hybrid = Hybrid::new(boundary, map, host, layers.len())?;
        hybrid.watch_fault(gpu.fault_word())?;
        let tier = tiers(gpu, &mut hybrid)?;
        let ced = ced::Ced::new(&CedLayer::table(hp), seq.ring_rows(), cfg.ced);

        let mut body = Body {
            layers,
            seq,
            kv_rooms,
            engine: gpu.stream_handle(),
            slots_planned: planned,
            slots_made: 1,
            steps,
            lanes,
            lists,
            image,
            slots,
            hybrid,
            attn,
            ffn,
            glue,
            planner,
            plan: StepPlan::default(),
            rows,
            arrival,
            due: None,
            params_ns: 0,
            ced,
            need: None,
            part: None,
            file,
            eps: hp.rms_eps,
            tap: None,
            hp: hp.clone(),
            levers: cfg,
            batch: None,
            bulk: None,
            bulk_off: None,
            batch_refusal: None,
            card_leg,
            picked: 0,
            tier,
            residency_glue,
            nvme_tier,
            join,
            host_grow: None,
            plan_prompt: None,
            kv_floor: None,
            giveback: GiveBackState::default(),
        };
        // Last: the machine frees each layer's spare slots, and every piece
        // above sized itself from the load's map, capacity = live.
        body.start_residency(gpu)?;
        Ok(body)
    }
}

/// What a load decided that [`Body::assemble`] builds the body at: the layers
/// the card runs, the positions its stores hold, the resident sequences it
/// counts, the columns of each engram site's rows a step reads, and on a rank
/// of a tensor-parallel load its side of the ranks' sums.
struct Assembly<'a> {
    layers: Range<usize>,
    ctx_max: usize,
    slots: usize,
    cols: Range<usize>,
    join: Option<Sums>,
    /// A checkpoint folder's stored row tables ([`RankFrom::stored`]).
    stored: Option<&'a BTreeMap<String, StoredRows>>,
    /// The file's K/V layout, the plan's `BLOOMERY_KV_HOST` word and what the card keeps free:
    /// what the sequences' rooms are built from ([`KvRooms`]).
    kv: (KvLayout, KvHost, CardKeep),
}

/// Where a placed load lands besides its plan ([`Body::load_placed`]): the
/// stage card, the tier cards hung under the host tier, and the resident
/// sequences the plan counts.
struct LoadOn {
    card: usize,
    tiers: Vec<TierOpen>,
    slots: NonZeroUsize,
}

/// V4.1's architecture facts for the common tier node service.
pub const NODE_FAMILY: NodeFamily = NodeFamily {
    word: "deepseek41",
    tensors: node_tensors,
    experts: node_experts,
    host: node_host,
};

fn node_tensors(file: &Split) -> Result<ModelTensors, GpuError> {
    PlanInputs::describe(file)
        .map(|i| i.model)
        .map_err(|e| GpuError::plan("deepseek41 tier", e))
}

fn node_hparams(file: &Split, open: &NodeOpen) -> Result<Hparams, GpuError> {
    let hp = Hparams::read(file).map_err(|e| GpuError::plan("deepseek41 tier", e))?;
    if open.shape
        != (TierShape {
            hidden: hp.n_embd,
            n_used: hp.experts.n_used,
            rows: PAIR_ROWS,
            act: TierAct::Q8,
            reply: ReplyRows::Packed,
        })
        || open.set.n_expert() != hp.experts.n_expert
        || open.layers != hp.n_layer
        || open.cols != 1
    {
        return Err(GpuError::shape(
            "deepseek41 tier",
            "the node tier's shape is not this V4.1 file's",
        ));
    }
    Ok(hp)
}

fn node_experts(
    gpu: &Gpu,
    file: &Split,
    _: &ModelTensors,
    w: &Weights,
    open: &NodeOpen,
) -> Result<Box<dyn bloomery_gpu::host::tier::TierExperts>, GpuError> {
    let hp = node_hparams(file, open)?;
    Ok(Box::new(Ds41Tier::new(gpu, &hp, &open.set, w)?))
}

fn node_host(file: Arc<Split>, open: &NodeOpen) -> Result<HostRun, GpuError> {
    let hp = node_hparams(&file, open)?;
    crate::chain::ffn::host_run(file, &hp, open.set.layers(), false)
}

/// Open the tier's assigned rows through the common node owner. The stage
/// card's context is current again on return.
#[allow(
    clippy::too_many_arguments,
    reason = "the stage card, the file, the plan, the tier and its index, the hparams, the map and the page lever (rust-quality R8)"
)]
fn open_tier(
    stage: &Gpu,
    file: &Arc<Split>,
    plan: &Plan<'_>,
    t: &TierOpen,
    tier: usize,
    hp: &Hparams,
    map: &SlotMap,
    card_dontneed: bool,
) -> Result<TierCard, GpuError> {
    NodeOpen {
        nvme: None,
        family: NODE_FAMILY.word.to_string(),
        name: t.name.clone(),
        device: t.device,
        card: t.card,
        rows: NodeOpen::tier_rows(plan, file, t)?,
        set: TierSet::of_map(map, tier)?,
        shape: TierShape {
            hidden: hp.n_embd,
            n_used: hp.experts.n_used,
            rows: PAIR_ROWS,
            act: TierAct::Q8,
            reply: ReplyRows::Packed,
        },
        cols: 1,
        layers: hp.n_layer,
        block: (0, 0),
    }
    .open_tier(stage, file, plan, t.node, &NODE_FAMILY, card_dontneed)
}

impl ChainBody for Body {
    type Input = StepInput;
    type Host = Body;
    const UNHOSTED_POOL: bloomery_levers::UnhostedPool = bloomery_levers::UnhostedPool::NotCarried;

    fn arch() -> Arch {
        Arch::Deepseek41
    }

    /// The step at `pos` after the tokens decoded so far: its plan, its
    /// embedding row read from the file on this thread while the rows'
    /// helper reads its engram rows ([`StepRows::begin`]), and its image built
    /// without them — they reach the card after the launch
    /// ([`RowsArrival`]). Rows still due from before (a pair's first row, or
    /// a step whose chain never ran) are delivered first. A poisoned host
    /// tier is refused first ([`Body::admit`]); then every step after one
    /// whose rows failed, until a reset, and a position other than the next
    /// one.
    fn decode_input(&mut self, token: u32, pos: u32) -> Result<StepInput, GpuError> {
        const WHAT: &str = DECODE_INPUT;
        self.admit(WHAT, Entry::Step)?;
        self.decode_on(WHAT, None, token, pos)?;
        Ok(StepInput { pos })
    }

    /// One host-to-device copy of the whole image into row 0's copy; the
    /// image must hold the step `input` names.
    fn refresh(&mut self, stream: &CudaStream, input: &StepInput) -> Result<(), GpuError> {
        self.refresh_row(stream, input, 0)
    }

    fn enqueue_chain(&mut self, gpu: &Gpu, w: &Weights, head: &mut Head) -> Result<(), GpuError> {
        self.enqueue_observed(gpu, w, head, &mut |_, _| Ok(()))
    }

    /// The live sequence's every ring, compressed row, index key and
    /// compressor state, the source compressor's pooled rows, and every row's
    /// streams, folds and lists are zeroed in place — a captured chain keeps
    /// their addresses — and its token history is emptied ([`Seq::clear`]);
    /// a parked slot's sequence is not touched. The ring shadows are not: a
    /// cut reads only
    /// shadow rows a step since wrote. Rows due or in flight are taken back
    /// first; a failure there is returned before anything is zeroed, and a
    /// second reset finds nothing in flight. A reset clears what a failed step
    /// left: the rows' refusal, the host tier's poison, and the pooled rows
    /// every later step would re-quantize.
    fn reset(&mut self, gpu: &Gpu) -> Result<(), GpuError> {
        let t0 = Instant::now();
        self.giveback.phases = GivePhases::default();
        self.arrive()?;
        self.rows.finish()?;
        let t_settle = Instant::now();
        self.hybrid.settle(gpu.stream())?;
        self.giveback.phases.settle = t_settle.elapsed();
        self.attn.reset(gpu.stream())?;
        let stream = gpu.stream();
        let within = match self.giveback.mode() {
            KvGiveback::Off => usize::MAX,
            KvGiveback::Reset => self.kv_floor.unwrap_or(usize::MAX),
        };
        let (clear, unmap, unmap_bytes) = self.seq.clear_within(stream, within)?;
        self.giveback.phases.clear = clear;
        self.giveback.phases.unmap = unmap;
        self.giveback.phases.unmap_bytes = unmap_bytes;
        for lane in &mut self.lanes {
            for t in &mut lane.hc {
                t.buf_mut().zero_raw(stream)?;
            }
            for f in &mut lane.folds {
                f.zero_raw(stream)?;
            }
        }
        for l in self.lists.iter_mut().flatten() {
            l.zero_raw(stream)?;
        }
        if let Some(tap) = self.tap.as_mut() {
            tap.pos = [None; PAIR_ROWS];
        }
        self.need = None;
        self.part = None;
        self.giveback.phases.body = t0.elapsed();
        Ok(())
    }

    fn reset_tail(&mut self, gpu: &Gpu, parked_keep: u64) -> Result<(), GpuError> {
        if self.giveback.mode() != KvGiveback::Reset {
            return Ok(());
        }
        let Some(floor) = self.kv_floor else {
            return Ok(());
        };
        let t = Instant::now();
        let keep = self.seq.unbacked_within(floor).saturating_add(parked_keep);
        let done = give_back_at_reset(
            self,
            gpu,
            keep,
            |b, d| b.giveback.phases.card_read = d,
            |b, moved| b.giveback.extend(moved),
        );
        self.giveback.phases.body += t.elapsed();
        done
    }

    fn free_card_room(&mut self, site: &'static str, want: u64) -> Result<bool, GpuError> {
        free_for_card(self, site, want, |b, e| {
            if b.giveback.mode() == KvGiveback::Reset {
                b.giveback.push(e);
            }
        })
    }

    /// `attention.layer_norm_rms_epsilon`: every RMS norm's, the head's
    /// included.
    fn head_eps(&self) -> f32 {
        self.eps
    }

    /// The ring shadows are page-locked host memory, not counted here
    /// ([`Body::shadow_host`]); a feature tap's device buffer is.
    fn resident_bytes(&self) -> usize {
        self.seq.device_bytes()
            + self.step_buffers().iter().map(|&(_, n)| n).sum::<usize>()
            + self.feature_bytes()
            + self.batch_bytes()
            + self.tier.as_ref().map_or(0, TierPiece::device_bytes)
    }

    fn layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    fn host(&mut self) -> Option<&mut Body> {
        Some(self)
    }
}

impl TierBody for Body {
    type Experts = HostRun;

    fn hybrid(&self) -> &Hybrid<HostRun> {
        &self.hybrid
    }

    fn hybrid_mut(&mut self) -> &mut Hybrid<HostRun> {
        &mut self.hybrid
    }

    fn residency_parts(&mut self) -> Option<ResidencyParts<'_, HostRun>> {
        Some(ResidencyParts {
            glue: &mut self.residency_glue,
            hybrid: &mut self.hybrid,
            slots: &self.slots,
        })
    }

    /// The replay's engram rows delivered ([`Body::arrive`]) — row 1's for a
    /// pair, whose row 0's were delivered before the launch — then the host
    /// tier's share of the chain it submitted, served even when the rows
    /// failed, whose error comes back after it. A `Cols` chain's pass of
    /// several slots is served by the union, whose slabs are made here (the
    /// prompt batch's first make holds them already; a decode that runs
    /// neither never holds them), after the rows. The service runs even when
    /// the slabs could not be made: its failure path releases the card's
    /// waits (a union call without its slabs is refused by name), and the
    /// slabs' error comes back first.
    fn serve_chain(&mut self, chain: Chain) -> Result<(), GpuError> {
        let rows = self.arrive();
        let slabs = if matches!(chain, Chain::Cols(_)) {
            self.hybrid.host_mut().prepare_union(UNION_MAX_COLS)
        } else {
            Ok(())
        };
        let served = self.hybrid.serve_captured_of(chain);
        slabs.and(served).and(rows)
    }
}

impl Drop for Body {
    /// The residency machine stops before any field frees card or pinned
    /// memory ([`Hybrid::stop_swap`]): `shadows` synchronizes the context,
    /// and a copy the machine left queued behind a staging word would hold
    /// that wait until the machine's own drop, which comes later. The bulk
    /// pass goes first: its lane's copies end before the slots they fill.
    fn drop(&mut self) {
        self.bulk = None;
        self.hybrid.stop_swap();
    }
}

impl Rows for Body {
    const MAX_ROWS: usize = PAIR_ROWS;
    const CHAIN: Chain = Chain::Pair;

    /// [`Body::decode_pair`] of the pass's two tokens.
    fn plan_rows(&mut self, stream: &CudaStream, tokens: &[u32], pos: u32) -> Result<(), GpuError> {
        let tokens: [u32; PAIR_ROWS] = tokens.try_into().map_err(|_| GpuError::Shape {
            what: "deepseek41 Body::plan_rows",
            detail: format!("{} tokens; the pair pass runs {PAIR_ROWS}", tokens.len()),
        })?;
        Body::decode_pair(self, stream, tokens, pos)
    }

    /// [`Body::enqueue_pair`] into the pass's two heads.
    fn enqueue_rows(&mut self, gpu: &Gpu, w: &Weights, heads: &mut [Head]) -> Result<(), GpuError> {
        let [a, b] = heads else {
            return Err(GpuError::Shape {
                what: "deepseek41 Body::enqueue_rows",
                detail: format!("{} heads; the pair pass runs {PAIR_ROWS}", heads.len()),
            });
        };
        Body::enqueue_pair(self, gpu, w, [a, b])
    }
}

impl Rollback for Body {
    fn rollback(&mut self, pos: u32) -> Result<(), GpuError> {
        Body::rollback(self, pos)
    }
}

/// What each of `layers` runs besides its two sub-layers, checked against the
/// pieces: a reading layer's source runs before it on this card and holds
/// compressed rows; a layer of a stream reads the list of its top-k source,
/// an indexer layer that runs before it (or is it) on this card, and an
/// indexer layer scores the keys of a layer that runs before it (or is it)
/// and holds them; an engram step precedes exactly the layers the glue has
/// sites at, none of them the first, whose attention input the embedding
/// broadcast writes, and the layer before each such site runs the site's
/// token-only work in its MoE sub-layer's shadow; and the MoE sub-layer folds
/// the next input everywhere except before an engram layer and after the last
/// layer, where the glue folds instead.
fn layer_steps(
    hp: &Hparams,
    layers: &Range<usize>,
    kv: &[LayerKv],
    ffn: &FfnPiece,
    glue: &Glue,
) -> Result<Vec<LayerStep>, GpuError> {
    let refuse = |l: usize, detail: String| GpuError::Shape {
        what: "deepseek41 Body::load_placed",
        detail: format!("layer {l}: {detail}"),
    };
    let sites: Vec<usize> = glue.engram_layers().collect();
    let mut steps = Vec::with_capacity(layers.len());
    // The list index of each indexer layer on the card, in layer order.
    let mut writers: Vec<usize> = Vec::new();
    for (i, l) in layers.clone().enumerate() {
        let kind = &hp.layers[l];
        let list = match kind.stream {
            None => ListOf::None,
            Some(st) if kind.indexer => {
                let keys = if st.index_key_source == l {
                    kv[i].keys.is_some().then_some(None)
                } else {
                    st.index_key_source
                        .checked_sub(layers.start)
                        .filter(|&k| k < i && kv[k].keys.is_some())
                        .map(Some)
                }
                .ok_or_else(|| {
                    refuse(
                        l,
                        format!(
                            "it scores the index keys of layer {}, which does not hold them on \
                             this card by then",
                            st.index_key_source
                        ),
                    )
                })?;
                writers.push(l);
                ListOf::Writes {
                    list: writers.len() - 1,
                    keys,
                }
            }
            Some(st) => {
                let j = writers
                    .iter()
                    .position(|&w| w == st.topk_source)
                    .ok_or_else(|| {
                        refuse(
                            l,
                            format!(
                                "its list comes from layer {}, which runs no indexer before it \
                                 on this card",
                                st.topk_source
                            ),
                        )
                    })?;
                ListOf::Reads(j)
            }
        };
        let rows = match (kind.stream, kind.compressor) {
            (None, _) => RowsOf::None,
            (Some(st), Some(_)) if st.kv_source == l => RowsOf::Source,
            (Some(st), None) => {
                let src = st
                    .kv_source
                    .checked_sub(layers.start)
                    .filter(|&s| s < i && kv[s].rows.is_some())
                    .ok_or_else(|| {
                        refuse(
                            l,
                            format!(
                                "its rows come from layer {}, which does not run before it on \
                                 this card with a compressor",
                                st.kv_source
                            ),
                        )
                    })?;
                RowsOf::Reads(src)
            }
            (Some(st), Some(_)) => {
                return Err(refuse(
                    l,
                    format!("owns a compressor and reads layer {}'s rows", st.kv_source),
                ));
            }
        };
        let engram = sites.contains(&l);
        if engram && i == 0 {
            return Err(refuse(
                l,
                "an engram site on the first layer: its input is the embedding row".to_string(),
            ));
        }
        let folds = ffn
            .folds(l)
            .ok_or_else(|| refuse(l, "the ffn piece does not run it".to_string()))?;
        let into_glue = l + 1 == layers.end || sites.contains(&(l + 1));
        if folds == into_glue {
            return Err(refuse(
                l,
                format!(
                    "the ffn piece folds: {folds}; the next sub-layer is {}",
                    if into_glue {
                        "the glue's"
                    } else {
                        "an attention with no engram step"
                    }
                ),
            ));
        }
        steps.push(LayerStep {
            rows,
            list,
            engram,
            shadow_site: (l + 1 < layers.end && sites.contains(&(l + 1))).then_some(l + 1),
            arrive: false,
            folds,
        });
    }
    if let Some(first) = steps.iter_mut().find(|s| s.shadow_site.is_some()) {
        first.arrive = true;
    }
    if hp.hc.streams != HC_STREAMS {
        return Err(GpuError::Shape {
            what: "deepseek41 Body::load_placed",
            detail: format!("{} streams; the chain runs {HC_STREAMS}", hp.hc.streams),
        });
    }
    Ok(steps)
}

/// Layer `l`'s buffers at `ctx_max` positions: its window ring; its
/// compressed rows when it owns a compressor, and its state when that
/// compressor's ratio is above 1; its index keys when it owns them. A
/// compressor or index keys on a layer that attends no stream have no ratio
/// to size them by, and are refused. A latent row is `head_dim` wide (the
/// key length, which the value length equals) and an index key
/// `indexer.head_dim`; `KvLayout` reads both widths off the tensors instead,
/// and the load gate holds the two readings to one byte count.
fn layer_kv(
    stream: &Arc<CudaStream>,
    hp: &Hparams,
    l: usize,
    ctx_max: usize,
    rooms: &KvRooms,
) -> Result<LayerKv, GpuError> {
    let kind = &hp.layers[l];
    let latent = hp.head_dim;
    let ratio = || {
        kind.stream
            .map(|s| s.ratio as usize)
            .ok_or_else(|| GpuError::Shape {
                what: "deepseek41 Body::load_placed",
                detail: format!("layer {l} owns a compressor or index keys and attends no stream"),
            })
    };
    let ring = DeviceTensor::zeroed(stream, ctx_max.min(hp.window), latent)?;
    let room = |what, name, width| {
        rooms
            .tensor(stream, l, (what, name), (ctx_max, width))?
            .ok_or_else(|| GpuError::Shape {
                what: "deepseek41 Body::load_placed",
                detail: format!("layer {l} holds {what} and the layout declares none"),
            })
    };
    let (rows, values, scores) = match kind.compressor {
        Some(_) => {
            let r = ratio()?;
            let comp_u16s =
                rooms
                    .comp_kv
                    .packed_row_u16s(latent)
                    .ok_or_else(|| GpuError::Shape {
                        what: "deepseek41 Body::load_placed",
                        detail: format!("unsupported compressed row format {}", rooms.comp_kv),
                    })?;
            let state = || {
                (r > 1)
                    .then(|| DeviceTensor::zeroed(stream, r, latent))
                    .transpose()
            };
            (
                Some(room(ROWS, "a V4.1 layer's compressed rows", comp_u16s)?),
                state()?,
                state()?,
            )
        }
        None => (None, None, None),
    };
    let keys = if kind.index_keys {
        Some(room(
            KEYS,
            "a V4.1 layer's index keys",
            hp.indexer.head_dim,
        )?)
    } else {
        None
    };
    Ok(LayerKv {
        ring,
        rows,
        keys,
        values,
        scores,
    })
}

/// Bytes of one engram table row: every site's table holds rows of
/// `engram.key_length` values, all in one format. The one owner of the
/// figure: the step image is laid out by it, and the step's host half must
/// read rows of it.
pub fn engram_row_bytes(file: &Split, hp: &Hparams) -> Result<usize, GpuError> {
    let refuse = |detail: String| GpuError::Shape {
        what: "deepseek41 engram_row_bytes",
        detail,
    };
    let mut bytes = None;
    for site in &hp.engram()?.tables.sites {
        let name = &site.tensor;
        let (_, t) = file
            .find(name)
            .ok_or_else(|| refuse(format!("{name} is not in the file")))?;
        let rows: u64 = t.dims.iter().skip(1).product();
        if t.dims.first().copied() != Some(hp.engram()?.key_length as u64)
            || rows == 0
            || !t.nbytes.is_multiple_of(rows)
        {
            return Err(refuse(format!(
                "{name} has dims {:?} and {} bytes: not rows of {} values",
                t.dims,
                t.nbytes,
                hp.engram()?.key_length
            )));
        }
        let row = t.nbytes / rows;
        match bytes {
            Some(b) if b != row => {
                return Err(refuse(format!(
                    "{name} has rows of {row} bytes, another site's are {b}"
                )));
            }
            _ => bytes = Some(row),
        }
    }
    let row = bytes.ok_or_else(|| refuse("the model has no engram site".to_string()))?;
    usize::try_from(row).map_err(|_| refuse(format!("rows of {row} bytes")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rank_feeds_steps_and_refuses_a_residency_lever() {
        let off = BodyLevers {
            ced: false,
            prefill: PrefillMode::Batch,
            group: 1,
            bulk: PrefillBulk::Off,
            bulk_from: None,
            cut: T_MAX,
            rows: RowsLevers {
                helper: true,
                stats: false,
            },
            host: HostCfg {
                populate: false,
                lock: false,
                card_dontneed: false,
                r8: false,
                route_trace: false,
            },
            residency: Residency::Off,
            hoststream: false,
            reseat: None,
            route: RouteDials::OFF,
            comp_kv: KvSideFmt::F16,
        };
        assert_eq!(
            rank_levers(off).expect("no residency").prefill,
            PrefillMode::Steps
        );
        let mid = BodyLevers {
            residency: Residency::mid(4, 1),
            ..off
        };
        let refused = rank_levers(mid).expect_err("a residency lever on a rank");
        let text = refused.to_string();
        assert!(
            text.contains("BLOOMERY_RESIDENCY") && text.contains("tensor-parallel rank"),
            "the refusal names the lever and why a rank takes none: {refused}"
        );
    }

    #[test]
    fn a_ranks_routed_stacks_load_in_the_leg_format_and_an_unread_type_is_refused() {
        use gguf::quant::GgmlType;
        let stack = |name: &str, ty| ModelTensor {
            name: name.to_string(),
            shard: 0,
            layer: Some(0),
            role: Role::RoutedExperts,
            ty,
            dims: vec![256, 64, 8],
            file_bytes: 0,
            gathered_rows: None,
        };
        let shared = ModelTensor {
            role: Role::SharedExpert,
            ..stack("blk.0.ffn_gate_shexp.weight", GgmlType::MXFP8)
        };
        let read = [
            stack("blk.0.ffn_gate_exps.weight", GgmlType::MXFP4),
            stack("blk.0.ffn_up_exps.weight", GgmlType::MXFP4),
            stack("blk.0.ffn_down_exps.weight", GgmlType::MXFP4),
            stack("blk.1.ffn_gate_exps.weight", GgmlType::Q3_K),
            stack("blk.1.ffn_down_exps.weight", GgmlType::Q4_K),
            shared,
        ];
        let got = rank_routed_formats(&read).expect("every stack a card kernel reads");
        let want = [
            ("blk.0.ffn_down_exps.weight", CardFormat::KQuant),
            ("blk.0.ffn_gate_exps.weight", CardFormat::KQuant),
            ("blk.0.ffn_up_exps.weight", CardFormat::KQuant),
            ("blk.1.ffn_down_exps.weight", CardFormat::KQuant),
            ("blk.1.ffn_gate_exps.weight", CardFormat::KQuant),
        ];
        assert_eq!(got.into_iter().collect::<Vec<_>>(), want);
        let unread = [stack("blk.2.ffn_gate_exps.weight", GgmlType::NVFP4)];
        let refused = rank_routed_formats(&unread).expect_err("an NVFP4 routed stack");
        assert!(
            refused.to_string().contains("blk.2.ffn_gate_exps.weight"),
            "the refusal names the stack: {refused}"
        );
    }

    #[test]
    fn a_step_feed_under_residency_is_refused() {
        let mid = Residency::mid(4, 1);
        let refused = refuse_steps_under_residency(PrefillMode::Steps, mid)
            .expect_err("a step feed under the residency machine");
        assert!(
            refused.to_string().contains("BLOOMERY_RESIDENCY"),
            "the refusal names the lever: {refused}"
        );
        for (prefill, residency) in [
            (PrefillMode::Batch, mid),
            (PrefillMode::Steps, Residency::Off),
            (PrefillMode::Batch, Residency::Off),
        ] {
            refuse_steps_under_residency(prefill, residency)
                .unwrap_or_else(|e| panic!("{prefill:?} under {residency:?}: {e}"));
        }
    }

    /// A feed of steps beside a bulk pass is refused with both levers named, a
    /// file's fall back to the steps too ([`BodyLevers::check_feed`]); the batch
    /// feed takes the pass, and the steps feed runs without one.
    #[test]
    fn a_step_feed_beside_a_bulk_pass_is_refused() {
        let rows = PrefillBulk::Rows(16_384);
        let refused = refuse_steps_under_bulk(PrefillMode::Steps, rows)
            .expect_err("a bulk pass no call would run");
        let text = refused.to_string();
        assert!(
            text.contains("BLOOMERY_PREFILL_BULK=16384") && text.contains("BLOOMERY_PREFILL=steps"),
            "the refusal names both levers: {text}"
        );
        for (prefill, bulk) in [
            (PrefillMode::Batch, rows),
            (PrefillMode::Steps, PrefillBulk::Off),
            (PrefillMode::Steps, PrefillBulk::Unset),
            (PrefillMode::Batch, PrefillBulk::Unset),
        ] {
            refuse_steps_under_bulk(prefill, bulk)
                .unwrap_or_else(|e| panic!("{prefill:?} beside {bulk:?}: {e}"));
        }
    }

    /// The serving default is the residency and prompt streaming together:
    /// the word `BLOOMERY_RESIDENCY` unset resolves to under `--place a` and
    /// `bp` parses to a residency, and `BLOOMERY_HOSTSTREAM` unset is on
    /// under it; where it resolves to `off`, streaming is off.
    #[test]
    fn the_serving_default_streams() {
        let serving = ResidencyAt {
            serving_place: true,
            ..ResidencyAt::FIXED
        };
        for (at, stream) in [
            (serving, true),
            (ResidencyAt::FIXED, false),
            (
                ResidencyAt {
                    prefill_steps: true,
                    ..serving
                },
                false,
            ),
        ] {
            let residency = Residency::parse(bloomery_levers::residency_unset(at).word)
                .unwrap_or_else(|e| panic!("{at:?}: {e}"));
            assert_eq!(residency != Residency::Off, stream, "{at:?}");
            assert_eq!(
                hoststream_under(None, residency).ok(),
                Some(stream),
                "{at:?}"
            );
            refuse_steps_under_residency(PrefillMode::Batch, residency)
                .unwrap_or_else(|e| panic!("{at:?}: {e}"));
        }
    }

    #[test]
    fn hoststream_unset_follows_the_residency() {
        let mid = Residency::mid(4, 1);
        for (set, residency, want) in [
            (None, mid, true),
            (None, Residency::Off, false),
            (Some(true), mid, true),
            (Some(false), mid, false),
            (Some(false), Residency::Off, false),
        ] {
            let got = hoststream_under(set, residency)
                .unwrap_or_else(|e| panic!("{set:?} under {residency:?}: {e}"));
            assert_eq!(got, want, "{set:?} under {residency:?}");
        }
        let refused = hoststream_under(Some(true), Residency::Off)
            .expect_err("streaming on without a residency");
        assert!(
            refused.to_string().contains("BLOOMERY_RESIDENCY"),
            "the refusal names the lever: {refused}"
        );
    }

    /// Unset is the pick a streaming load always made; a number is the priced one with or without the
    /// streaming, and needs the machine.
    #[test]
    fn reseat_unset_is_the_most_used_where_the_calls_stream() {
        let mid = Residency::mid(4, 1);
        let pays = NonZeroU32::new(32).map(|tokens| Policy::Pays { tokens });
        for (set, stream, want) in [
            (None, true, Some(Policy::Replace)),
            (None, false, None),
            (Some(0), true, None),
            (Some(32), true, pays),
            (Some(32), false, pays),
        ] {
            let got = reseat_under(set, stream, mid).expect("a residency");
            assert_eq!(got, want, "{set:?} with streaming {stream}");
        }
        assert_eq!(
            reseat_under(Some(0), false, Residency::Off).ok(),
            Some(None)
        );
        let refused = reseat_under(Some(32), false, Residency::Off)
            .expect_err("a number without a residency")
            .to_string();
        assert!(refused.contains("BLOOMERY_RESIDENCY"), "{refused}");
    }
}
