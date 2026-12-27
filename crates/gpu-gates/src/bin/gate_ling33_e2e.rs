//! The Ling 3.3 body (`crates/gpu-ling33`) on the cut's GGUFs, against the publisher's forward.
//!
//! The reference sets (`fx-tf-ling33`, `tools/ref/ling33-dump.sh`) are of the cut: six layers, two of
//! them latent, 64 experts a layer. [`LOADS`] is what runs, each a token a step and in units: every layer's
//! mixer update and row at the dumped positions, the routed picks, the pools each list keeps, the last
//! logits and the greedy ids.
//!
//! - The first file's mixers are the checkpoint's own bytes but for the per-head latent matrices (Q8_0). Its
//!   experts take the widest types the card's leg launches in each role (Q5_K gate and up, Q6_K down), its
//!   dense and shared-expert matrices the shared block's widest (Q8_0). Each file is held to what its types
//!   move ([`WIDE`] this one).
//! - A selection of 64 rows (`mid_k64`) and a clamp of 1 (`mid_c1`) are keys the gate changes before it
//!   plans ([`Load::keys`]): each set is red under the file's own keys, so the selection and the clamp are
//!   read.
//! - A pick the reference chose by less than [`PICK_GAP`], or a pool by less than [`POOL_GAP`], may part, and
//!   the rows after it are then held to [`Bands::parted`].
//!
//! Against itself, on a load of its own each:
//! - Two places of one file's experts ([`PLACES`]) read alike within the legs' rounding; the NVMe tier's arena
//!   to the bits of the host's.
//! - A prompt's units and walks leave the same bits at any width and any group; a cut goes back to a
//!   checkpoint and reads on from there as a model that never left it; a media placeholder is refused by name.
//! - The common residency machine over half of each layer, on both expert mixes ([`residency`]).
//! - The cached rows on the card, on the host and at the served context ([`rooms_read_alike`]).
//! - Host experts streamed to the card ([`prompt_walks`]), and whole layers of them for one walk of 16,384 ids
//!   or shared with the host for a shorter one ([`whole_layers`]).
//! - A long prompt call run a part at a time is the one call: its rows, its checkpoints and the card's experts
//!   behind it ([`parts_are_the_call`]). FAIL-first: a part run as a call of its own (`prompt_body::prompt_call`
//!   without its `part` arm) takes a checkpoint at its end and picks the card's experts there.
//! - Behind a prompt the card holds the experts its last rows call for ([`reseats`], `BLOOMERY_RESEAT`), which a
//!   server of this family does unless it is told not to. The same behind a walk that lent the slots is
//!   `gate_glmloop_e2e`'s: here the card's kernels and the host's part too far for a count to hold.
//!
//! What a band allows is the distance of the file's types, which an independent program measures too: the
//! fork of llama.cpp that agrees with the publisher's forward to 2.4e-6 on f32 weights reads further from the
//! sets on this file's experts than this body does, at every layer's median.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ling33_e2e", gate::run())
}

#[path = "shared/gate_card.rs"]
mod gate_card;
#[allow(
    dead_code,
    reason = "the residency clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/residency_clauses.rs"]
mod residency_clauses;
#[allow(
    dead_code,
    reason = "this family's gate reads no collector and no looped layer"
)]
#[path = "shared/walk_clauses.rs"]
mod walk_clauses;

mod gate {
    use crate::gate_card;
    use crate::walk_clauses::{
        BulkCase, Held, PromptRead, ShareCase, WalkBody, arm_bulk, bulk_prompt, bulk_share,
        first_parted, from_seed, groups_are_units, reseats, resident, streams, unit_widths,
        units_of_any_width,
    };
    use bloomery_gpu::checkpoint::prompt_marked;
    use bloomery_gpu::host::bulk_layers::Seats;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::hybrid::Slot;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::routed_block::RouterEntry as _;
    use bloomery_gpu::tier_rooms::TierRooms;
    use bloomery_gpu::{Gpu, GpuError, GpuModel};
    use bloomery_gpu_deepseek41::prompt_body::{PromptBody, prompt_call, prompt_part};
    use bloomery_gpu_deepseek41::shared_routed::GATED_FROM;
    use bloomery_gpu_gates::generate::stage_pages;
    use bloomery_gpu_gates::prompts::{GreedyRow, compare_forced};
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, RefManifest, bits_equal, checks_failed, verdict};
    use bloomery_gpu_ling33::prefill::{T_MAX, prompt as feed, set_prefill_group};
    use bloomery_gpu_ling33::seq::CHECKPOINT_TAIL;
    use bloomery_gpu_ling33::{Body, Cut, RowTaps, WALK_UNITS};
    use bloomery_levers::{HostCfg, KvHost};
    use gguf::Split;
    use model::arch::kv_quant::KvSideFmt;
    use model::arch::ling33::batch::configure_group;
    use model::arch::ling33::hparams::Hparams;
    use model::arch::ling33::media::MediaTokens;
    use model::arch::ling33::place::PlanInputs;
    use model::placement::{ArenaFloor, PlanLevers, expert_nvme_tier_at, workstation};
    use refset::arch::ling33::fixture::{LONG, MID, MID_C1, MID_K64, SHORT, TF};
    use refset::arch::ling33::set::LingSet;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    const NAME: &str = "gate_ling33_e2e";
    /// Positions of every store: `long`'s 2,300 ids fit.
    const CTX: u64 = 4096;

    type Model = GpuModel<Body<Cut>>;

    /// The cut's layers.
    const LAYERS: usize = 6;

    /// A layer's rows at the dumped positions, relative L2: their median and their largest. The cut stacks
    /// layers from 0 to 71 of the model on each other, so a distance grows from layer to layer and each has
    /// its own.
    type LayerBands = [(f64, f64); LAYERS];

    /// What a load's distance from the reference may be, by clause.
    struct Bands {
        /// A layer's mixer updates and rows, where the model made the reference's choices.
        rows: LayerBands,
        /// The largest of the rows where a pick or a pool parted.
        parted: f64,
        /// The last positions' logits, relative L2.
        logits: f64,
        /// The units' rows from the steps', where the two chose alike.
        units: LayerBands,
        /// The logits at a unit's end from the steps'.
        ends: f64,
        /// The rows from the same file's under another place of the experts, where the two chose alike.
        legs: LayerBands,
        /// The picks of a routed row that may part under [`PICK_GAP`], of the eight.
        picks: usize,
        /// The rows of a list that may under [`POOL_GAP`].
        pools: usize,
        /// The reference margin a greedy step is held to its id at; `None` where the file's types move every
        /// margin the set has.
        greedy: Option<f32>,
    }

    /// A layer whose rows all stand behind a parted choice at some load of the file.
    const UNHELD: (f64, f64) = (f64::INFINITY, f64::INFINITY);
    /// A file one load reads: no other place of its experts to compare.
    const NO_PAIR: LayerBands = [(0.0, 0.0); LAYERS];

    // Each band is a quarter over the largest its clause read on the RTX 5090, 2026-12-26, named beside it
    // as median/largest a layer.
    /// The first file.
    const WIDE: Bands = Bands {
        // Read: 2.4e-3/5.2e-3, 9.3e-3/2.9e-2, 2.1e-2/4.0e-2, 3.5e-2/1.2e-1, 1.2e-1/2.2e-1, 1.1e-1/3.5e-1.
        rows: [
            (3.0e-3, 6.5e-3),
            (1.2e-2, 3.7e-2),
            (2.7e-2, 5.0e-2),
            (4.4e-2, 1.5e-1),
            (1.5e-1, 2.8e-1),
            (1.4e-1, 4.4e-1),
        ],
        // Read: 2.8e-3/4.4e-3, 6.2e-3/1.1e-2, 8.6e-3/1.3e-2, 1.1e-2/2.0e-2, 6.3e-2/9.0e-2, 7.6e-2/1.9e-1.
        units: [
            (3.5e-3, 5.5e-3),
            (7.8e-3, 1.4e-2),
            (1.1e-2, 1.7e-2),
            (1.4e-2, 2.5e-2),
            (7.9e-2, 1.2e-1),
            (9.5e-2, 2.4e-1),
        ],
        // Read: 0.0e0/0.0e0, 5.8e-3/1.2e-2, 8.4e-3/1.3e-2, 1.0e-2/1.5e-2, 5.6e-2/9.8e-2, 4.6e-2/1.9e-1.
        legs: [
            (0.0, 0.0),
            (7.3e-3, 1.5e-2),
            (1.1e-2, 1.7e-2),
            (1.3e-2, 1.9e-2),
            (7.0e-2, 1.3e-1),
            (5.8e-2, 2.4e-1),
        ],
        // Read: 7.3e-1.
        parted: 9.2e-1,
        // Read: 2.1e-1.
        logits: 2.7e-1,
        // Read: 2.6e-1.
        ends: 3.3e-1,
        // Read: 5 of the eight; 24 rows, four a pool.
        picks: 5,
        pools: 24,
        greedy: Some(GAP_FLOOR),
    };
    /// Its load with a cache row of 4 bits a value.
    const HQ4: Bands = Bands {
        // Read: 2.4e-3/4.5e-3, 4.5e-3/2.7e-2, 2.0e-2/3.5e-2, 3.4e-2/5.6e-2, 8.7e-2/1.1e-1, 8.5e-2/1.7e-1.
        rows: [
            (3.0e-3, 5.7e-3),
            (5.7e-3, 3.4e-2),
            (2.5e-2, 4.4e-2),
            (4.3e-2, 7.0e-2),
            (1.1e-1, 1.4e-1),
            (1.1e-1, 2.2e-1),
        ],
        // Read: 2.7e-3/3.9e-3, 5.2e-3/8.8e-3, 7.4e-3/1.2e-2, 9.8e-3/1.6e-2, 5.2e-2/5.6e-2, 5.3e-2/5.3e-2.
        units: [
            (3.4e-3, 4.9e-3),
            (6.5e-3, 1.1e-2),
            (9.3e-3, 1.5e-2),
            (1.3e-2, 2.0e-2),
            (6.5e-2, 7.0e-2),
            (6.7e-2, 6.7e-2),
        ],
        legs: NO_PAIR,
        // Read: 5.3e-1.
        parted: 6.7e-1,
        // Read: 1.2e-1.
        logits: 1.5e-1,
        // Read: 1.7e-1.
        ends: 2.2e-1,
        // Read: 3 of the eight; 0 rows, four a pool.
        picks: 3,
        pools: 0,
        greedy: None,
    };
    /// The cut in Q8_0, its experts too.
    const Q8: Bands = Bands {
        // Read: 8.0e-3/9.2e-3, 8.8e-3/1.4e-2, 1.6e-2/5.9e-2, 3.7e-2/1.1e-1, 1.2e-1/2.4e-1, 1.2e-1/2.5e-1.
        rows: [
            (1.0e-2, 1.2e-2),
            (1.1e-2, 1.8e-2),
            (2.0e-2, 7.4e-2),
            (4.7e-2, 1.4e-1),
            (1.5e-1, 3.0e-1),
            (1.5e-1, 3.2e-1),
        ],
        // Read: 5.7e-3/6.4e-3, 9.0e-3/1.2e-2, 1.0e-2/1.4e-2, 1.2e-2/3.2e-2, 9.8e-2/1.7e-1, 1.1e-1/2.6e-1.
        units: [
            (7.2e-3, 8.0e-3),
            (1.2e-2, 1.5e-2),
            (1.3e-2, 1.8e-2),
            (1.5e-2, 4.0e-2),
            (1.3e-1, 2.2e-1),
            (1.4e-1, 3.3e-1),
        ],
        legs: NO_PAIR,
        // Read: 6.2e-1.
        parted: 7.8e-1,
        // Read: 1.6e-1.
        logits: 2.0e-1,
        // Read: 2.2e-1.
        ends: 2.7e-1,
        // Read: 3 of the eight; 0 rows, four a pool.
        picks: 3,
        pools: 0,
        greedy: None,
    };
    /// IQ3_XXS experts over a 4-bit trunk.
    const IQ3: Bands = Bands {
        // Read: 6.0e-2/6.9e-2, 6.8e-2/1.8e-1, 1.6e-1/2.3e-1, 1.8e-1/3.2e-1, 5.6e-1/6.1e-1, none at every load.
        rows: [
            (7.5e-2, 8.7e-2),
            (8.5e-2, 2.3e-1),
            (2.0e-1, 2.9e-1),
            (2.3e-1, 4.0e-1),
            (7.0e-1, 7.7e-1),
            UNHELD,
        ],
        // Read: 2.1e-3/3.0e-3, 9.6e-3/1.4e-2, 1.2e-2/1.8e-2, 1.5e-2/2.1e-2, 9.8e-2/1.2e-1, 7.3e-2/1.3e-1.
        units: [
            (2.7e-3, 3.8e-3),
            (1.2e-2, 1.8e-2),
            (1.5e-2, 2.3e-2),
            (1.9e-2, 2.7e-2),
            (1.3e-1, 1.5e-1),
            (9.2e-2, 1.7e-1),
        ],
        // Read: 0.0e0/0.0e0, 2.5e-3/4.2e-3, 5.8e-3/8.5e-3, 8.9e-3/1.2e-2, 4.6e-2/6.3e-2, 5.0e-2/1.2e-1.
        legs: [
            (0.0, 0.0),
            (3.2e-3, 5.3e-3),
            (7.3e-3, 1.1e-2),
            (1.2e-2, 1.5e-2),
            (5.8e-2, 7.9e-2),
            (6.3e-2, 1.5e-1),
        ],
        // Read: 1.1e0.
        parted: 1.4e0,
        // Read: 6.0e-1.
        logits: 7.5e-1,
        // Read: 2.6e-1.
        ends: 3.3e-1,
        // Read: 3 of the eight; 0 rows, four a pool.
        picks: 3,
        pools: 0,
        greedy: None,
    };
    /// IQ2_XXS gates and ups with Q3_K downs over a 4-bit trunk.
    const IQ2: Bands = Bands {
        // Read: 6.0e-2/6.9e-2, 7.8e-2/2.7e-1, 2.1e-1/3.5e-1, 3.1e-1/4.2e-1, 7.8e-1/7.8e-1, none at every load.
        rows: [
            (7.5e-2, 8.7e-2),
            (9.8e-2, 3.4e-1),
            (2.7e-1, 4.4e-1),
            (3.9e-1, 5.3e-1),
            (9.8e-1, 9.8e-1),
            UNHELD,
        ],
        // Read: 2.1e-3/3.0e-3, 9.4e-3/1.4e-2, 1.2e-2/1.7e-2, 1.8e-2/3.3e-2, 1.1e-1/1.5e-1, 1.3e-1/1.3e-1.
        units: [
            (2.7e-3, 3.8e-3),
            (1.2e-2, 1.8e-2),
            (1.5e-2, 2.2e-2),
            (2.3e-2, 4.2e-2),
            (1.4e-1, 1.9e-1),
            (1.7e-1, 1.7e-1),
        ],
        // Read: 0.0e0/0.0e0, 2.5e-3/4.3e-3, 6.3e-3/7.9e-3, 9.1e-3/1.2e-2, 5.0e-2/6.1e-2, 4.8e-2/6.2e-2.
        legs: [
            (0.0, 0.0),
            (3.2e-3, 5.4e-3),
            (7.9e-3, 9.9e-3),
            (1.2e-2, 1.5e-2),
            (6.3e-2, 7.7e-2),
            (6.0e-2, 7.8e-2),
        ],
        // Read: 1.2e0.
        parted: 1.6e0,
        // Read: 7.1e-1.
        logits: 9.0e-1,
        // Read: 2.8e-1.
        ends: 3.6e-1,
        // Read: 6 of the eight; 0 rows, four a pool.
        picks: 6,
        pools: 0,
        greedy: None,
    };

    /// Two loads of one arithmetic: every row the same bits.
    const SAME: Bands = Bands {
        rows: NO_PAIR,
        parted: 0.0,
        logits: 0.0,
        units: NO_PAIR,
        ends: 0.0,
        legs: NO_PAIR,
        picks: 0,
        pools: 0,
        greedy: None,
    };

    /// The reference's gap at the edge of a pick, a sigmoid's score, over which no pick parts.
    // PIN(2026-12-26, RTX 5090): a quarter over 4.54e-2, position 3 of `short` at the fifth layer, which
    // four of the loads cross.
    const PICK_GAP: f32 = 5.7e-2;
    /// The same at the edge of a list, an index score.
    // PIN(2026-12-26, RTX 5090): a quarter over 3.39, one pool of position 592 at the fourth layer under
    // `mid_k64`, in units alone; the next is 1.86.
    const POOL_GAP: f32 = 4.3;
    /// Twice the largest margin the first file's loads moved (0.33): 3 of the set's 16 stand over it.
    const GAP_FLOOR: f32 = 6.5e-1;
    /// The greedy steps [`graph_is_eager`] takes after the prompt, and those [`counts`] reads.
    const GRAPH_STEPS: usize = 8;
    /// The experts a layer keeps on the host under [`Experts::Paged`], of 64.
    const PAGED_KEEP: u64 = 32;
    /// The common residency machine, planning at every fourth kept row.
    const RESIDENT: Residency = Residency::mid(0, 1);
    /// The widths of the first units of a prompt whose rows are the same bits: two that end inside a pool,
    /// one that ends at a pool's edge, and the fewest rows the shared expert's GEMM takes.
    const WHOLE_UNITS: [usize; 4] = [130, 127, 67, GATED_FROM];
    /// The units of a prompt walk the plain groups run: `long`'s 2,300 ids are one walk of five.
    const GROUP: usize = 4;
    /// The ids of [`whole_layers`]: one walk of [`WALK_UNITS`].
    const WALK_IDS: usize = WALK_UNITS * T_MAX;
    /// The ids of [`parts_are_the_call`]: a walk of [`WALK_UNITS`] and the start of another.
    const PARTED_IDS: usize = 20_000;
    /// Where a user's message starts in them, inside a walk.
    const PARTED_TURN: u32 = 9_000;
    /// The tokens a move of the card's experts behind them pays back within.
    const PARTED_RESEAT: u32 = 4_096;
    /// The fewest ids it streams whole layers for: over two units, so that the last two of 32 in groups of
    /// three stay the units' own.
    const BULK_LEAST: usize = 1_100;
    /// The positions a server opens by default.
    const SERVED_CTX: u64 = 262_144;
    /// The ids fed again after a cut, which leave a pool unfinished.
    const CUT: usize = 25;
    /// Logits over experts the card reads in place of the host, relative L2: the two legs' rounding, which
    /// moves a pick of the last layers on the way.
    // PIN(2026-12-26, RTX 5090): a quarter over 2.05e-1, 16,384 ids over the host leg against the card's
    // slots; `long` streamed against its host leg reads 1.27e-1. The clauses that read it hold a walk's
    // stores and logits to the bits of one that copies nothing beside it.
    const STREAM_BAND: f64 = 2.6e-1;
    /// The widths of a prompt's first units: one that ends inside a pool, one row, fewer rows than a pool,
    /// and whole pools' rows.
    const FIRST_UNITS: [usize; 4] = [130, 1, 3, 64];

    const HOST_CFG: HostCfg = HostCfg {
        populate: false,
        lock: false,
        card_dontneed: false,
        r8: false,
        route_trace: false,
    };

    /// Where a load's routed experts lie.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Experts {
        Card,
        Host,
        /// Half on each, so a routed row's sum is the two legs'.
        Split,
        /// A sixteenth of each layer on the card: a walk has host experts to stream.
        Few,
        /// Seven eighths of each layer on the card, whose tail slots hold two layers' experts and more: a
        /// long walk borrows them.
        Most,
        /// The first [`PAGED_KEEP`] of each layer on the host, the rest read from the file through the NVMe
        /// tier's arena.
        Paged,
    }

    /// How a load runs beside what it reads.
    struct Run {
        host: HostCfg,
        residency: Residency,
        /// Planned for walks of as many units, with the expert stream's ring.
        group: Option<usize>,
        kv_host: KvHost,
        /// The positions of every store.
        ctx: u64,
    }

    impl Default for Run {
        fn default() -> Run {
            Run {
                host: HOST_CFG,
                residency: Residency::Off,
                group: None,
                kv_host: KvHost::Off,
                ctx: CTX,
            }
        }
    }

    /// The cut's GGUF a load opens, by its types.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum File {
        /// The checkpoint's bytes but for the experts and the per-head latents.
        Wide,
        Q8,
        Iq3,
        Iq2,
    }

    struct Load {
        name: &'static str,
        file: File,
        experts: Experts,
        /// A change of the file's keys the load's sets were dumped under.
        keys: fn(&mut Hparams),
        kv: KvSideFmt,
        bands: &'static Bands,
        sets: &'static [&'static str],
    }

    fn as_filed(_: &mut Hparams) {}

    /// The released model's positions, which the cut's file states fewer of.
    fn long_context(hp: &mut Hparams) {
        hp.n_ctx_train = SERVED_CTX as usize;
    }

    fn select_64(hp: &mut Hparams) {
        hp.indexer.top_k = 64;
    }

    fn clamp_1(hp: &mut Hparams) {
        for v in hp.clamp.iter_mut().chain(&mut hp.clamp_shared) {
            *v = v.min(1.0);
        }
    }

    const LOADS: [Load; 14] = [
        Load {
            name: "card",
            file: File::Wide,
            experts: Experts::Card,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &WIDE,
            sets: &[SHORT, MID, LONG],
        },
        Load {
            name: "card-k64",
            file: File::Wide,
            experts: Experts::Card,
            keys: select_64,
            kv: KvSideFmt::F16,
            bands: &WIDE,
            sets: &[MID_K64],
        },
        Load {
            name: "card-c1",
            file: File::Wide,
            experts: Experts::Card,
            keys: clamp_1,
            kv: KvSideFmt::F16,
            bands: &WIDE,
            sets: &[MID_C1],
        },
        Load {
            name: "host",
            file: File::Wide,
            experts: Experts::Host,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &WIDE,
            sets: &[SHORT, MID],
        },
        Load {
            name: "split",
            file: File::Wide,
            experts: Experts::Split,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &WIDE,
            sets: &[SHORT, MID],
        },
        Load {
            name: "split-c1",
            file: File::Wide,
            experts: Experts::Split,
            keys: clamp_1,
            kv: KvSideFmt::F16,
            bands: &WIDE,
            sets: &[MID_C1],
        },
        Load {
            name: "q8-host",
            file: File::Q8,
            experts: Experts::Host,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &Q8,
            sets: &[SHORT, MID],
        },
        Load {
            name: "card-q8_0",
            file: File::Wide,
            experts: Experts::Card,
            keys: as_filed,
            kv: KvSideFmt::Q8_0,
            bands: &WIDE,
            sets: &[MID],
        },
        Load {
            name: "card-hq4",
            file: File::Wide,
            experts: Experts::Card,
            keys: as_filed,
            kv: KvSideFmt::Hq4,
            bands: &HQ4,
            sets: &[MID],
        },
        Load {
            name: "iq3-host",
            file: File::Iq3,
            experts: Experts::Host,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &IQ3,
            sets: &[MID],
        },
        Load {
            name: "iq3-paged",
            file: File::Iq3,
            experts: Experts::Paged,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &IQ3,
            sets: &[MID],
        },
        Load {
            name: "iq3-split",
            file: File::Iq3,
            experts: Experts::Split,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &IQ3,
            sets: &[SHORT, MID],
        },
        Load {
            name: "iq2-host",
            file: File::Iq2,
            experts: Experts::Host,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &IQ2,
            sets: &[MID],
        },
        Load {
            name: "iq2-split",
            file: File::Iq2,
            experts: Experts::Split,
            keys: as_filed,
            kv: KvSideFmt::F16,
            bands: &IQ2,
            sets: &[SHORT, MID],
        },
    ];

    /// What a set's prompt read of the model: the taps at each dumped position and the logits of the last
    /// ones.
    struct Read {
        taps: Vec<RowTaps>,
        logits: Vec<f32>,
        last: u32,
        /// The logits after each of [`unit_widths`]'s units.
        ends: Vec<Vec<f32>>,
    }

    /// The largest value of a clause and where it was read.
    #[derive(Clone, Default)]
    struct Worst {
        value: f64,
        at: String,
    }

    impl Worst {
        /// A value that is no number is the largest.
        fn add(&mut self, value: f64, at: impl FnOnce() -> String) {
            if self.at.is_empty() || value.is_nan() || value > self.value {
                self.value = value;
                self.at = at();
            }
        }

        fn within(&self, band: f64) -> bool {
            self.at.is_empty() || self.value <= band
        }
    }

    fn gguf_paths() -> Result<[PathBuf; 4], GateError> {
        let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
        args.try_into().map_err(|_| {
            format!(
                "{NAME} takes four arguments, the cut's GGUF of the checkpoint's trunk, its GGUF in Q8_0, \
                 its GGUF of IQ3_XXS experts and that of IQ2_XXS and Q3_K ones"
            )
            .into()
        })
    }

    /// `load` of the file at `path` with every pass's taps.
    fn open(path: &Path, load: &Load) -> Result<Model, GateError> {
        let mut m = open_as(path, load, &Run::default())?;
        Body::arm_taps(&mut m, true)?;
        Body::arm_unit_taps(&mut m, true)?;
        Ok(m)
    }

    fn open_as(path: &Path, load: &Load, run: &Run) -> Result<Model, GateError> {
        let split = Split::open(path).map_err(|e| format!("{NAME}: {}: {e}", path.display()))?;
        Tier::from_env()?.check_file(path, split.iter_kv().map(|(k, _)| k))?;
        let mut hp = Hparams::read(&split)?;
        (load.keys)(&mut hp);
        let mut inputs = PlanInputs::read_as(&split, hp)?;
        inputs.kv = inputs.kv.with_latent_kv(load.kv)?;
        if let Some(g) = run.group {
            configure_group(&mut inputs, g)?;
            inputs = inputs.with_stream()?;
        }
        let routed = runtime::layer::hosted(&inputs.spec.layers).map_err(|e| e.to_string())?;
        let all = inputs.hp.experts.n_expert as u64;
        let levers = PlanLevers {
            card_experts_cap: match load.experts {
                Experts::Card => None,
                Experts::Host | Experts::Paged => Some(0),
                Experts::Split => Some(routed.len() as u64 * all / 2),
                Experts::Few => Some(routed.len() as u64 * all / 16),
                Experts::Most => Some(routed.len() as u64 * all * 7 / 8),
            },
            kv_host: run.kv_host,
            ..PlanLevers::default()
        };
        let card = gate_card::room()?;
        inputs.set_room_pages(stage_pages(card, &levers)?);
        let machine = workstation::plan_on(card, inputs.spec.layers.len());
        let mut plan = inputs.plan(&machine, run.ctx, &levers)?;
        if load.experts == Experts::Paged {
            let (room, slots) = (inputs.room.0, ArenaFloor::of(&plan)?.slots);
            expert_nvme_tier_at(&mut plan, room, (PAGED_KEEP, slots))?;
        }
        let on_card: Vec<u64> = routed
            .map(|l| plan.n_l.get(l).copied().unwrap_or(0))
            .collect();
        let as_named = match load.experts {
            Experts::Card => on_card.iter().all(|&n| n == all),
            Experts::Host | Experts::Paged => on_card.iter().all(|&n| n == 0),
            Experts::Split | Experts::Few | Experts::Most => {
                on_card.iter().all(|&n| 0 < n && n < all)
            }
        };
        let as_named =
            as_named && (plan.host.nvme_expert_bytes > 0) == (load.experts == Experts::Paged);
        println!(
            "opens load={} experts={:?} on_card={on_card:?} of {all} paged_bytes={} ctx={} {}",
            load.name,
            load.experts,
            plan.host.nvme_expert_bytes,
            run.ctx,
            verdict(as_named)
        );
        if !as_named {
            return Err(checks_failed());
        }
        let how = (run.host, run.residency);
        Ok(Body::<Cut>::open_placed_with(
            split, &plan, &inputs, 0, how.0, how.1,
        )?)
    }

    /// `s`'s prompt from position 0, a token a step.
    fn read(m: &mut Model, s: &LingSet<'_>) -> Result<Read, GateError> {
        m.reset()?;
        let from = s.tokens.len() - s.result_output()?.len() / s.vocab;
        let mut out = Read {
            taps: Vec::new(),
            logits: Vec::new(),
            last: 0,
            ends: Vec::new(),
        };
        let mut end = 0;
        let mut ends = unit_widths(&FIRST_UNITS, s.tokens.len());
        for w in &mut ends {
            end += *w;
            *w = end;
        }
        for (p, id) in s.tokens.iter().enumerate() {
            out.last = m.step(&[*id])?;
            if s.positions.contains(&p) {
                let (gpu, _, body) = m.body_parts(NAME)?;
                out.taps
                    .extend(body.row_taps(gpu, (false, p as u32), &[0])?);
            }
            if p >= from {
                out.logits.extend(m.logits()?);
            }
            if ends.contains(&(p + 1)) {
                out.ends.push(m.logits()?);
            }
        }
        Ok(out)
    }

    /// `s`'s prompt from position 0 in [`unit_widths`]'s units, one a call.
    fn read_units(m: &mut Model, s: &LingSet<'_>) -> Result<Read, GateError> {
        m.reset()?;
        let mut out = Read {
            taps: Vec::new(),
            logits: Vec::new(),
            last: 0,
            ends: Vec::new(),
        };
        let mut at = 0;
        for w in unit_widths(&FIRST_UNITS, s.tokens.len()) {
            out.last = feed(m, &s.tokens[at..at + w])?;
            out.ends.push(m.logits()?);
            let held = s.positions.iter().filter(|p| (at..at + w).contains(p));
            let rows: Vec<usize> = held.map(|p| p - at).collect();
            let (gpu, _, body) = m.body_parts(NAME)?;
            out.taps
                .extend(body.row_taps(gpu, (true, at as u32), &rows)?);
            at += w;
        }
        Ok(out)
    }

    /// The middle value, 0 of none.
    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    }

    /// How many of `a` are not in the ascending `b`.
    fn missing(a: &[u32], b: &[u32]) -> usize {
        a.iter().filter(|v| b.binary_search(v).is_err()).count()
    }

    /// A parted choice: the reference's gap, the layer, the position, and how many parted.
    type Crossed = (f32, usize, usize, usize);

    /// The four that crossed the most.
    fn furthest(v: &mut [Crossed]) -> Vec<String> {
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        let line = |(g, l, p, n): &Crossed| format!("{g:.2e} L{l} p{p} n{n}");
        v.iter().take(4).map(line).collect()
    }

    /// Layer by layer, whether the model's choices up to it were the reference's, at each position; and the
    /// clear choices that parted.
    struct Choices {
        alike: Vec<Vec<bool>>,
        picks: Worst,
        pools: Worst,
        /// Each position's first parted choice: its gap, its layer and position, and how much of it parted.
        first_picks: Vec<Crossed>,
        first_pools: Vec<Crossed>,
        /// The choices compared; those that parted by less than its clear gap, and those behind one that had.
        compared: usize,
        near: usize,
        behind: usize,
        /// The most a pick, or a list, parted by under its clear gap.
        near_picks: usize,
        near_pools: usize,
    }

    fn choices(s: &LingSet<'_>, r: &Read) -> Result<Choices, GateError> {
        let n = s.positions.len();
        let mut out = Choices {
            alike: Vec::new(),
            picks: Worst::default(),
            pools: Worst::default(),
            first_picks: Vec::new(),
            first_pools: Vec::new(),
            compared: 0,
            near: 0,
            behind: 0,
            near_picks: 0,
            near_pools: 0,
        };
        let mut so_far = vec![true; n];
        for l in 0..s.layers {
            if s.csa_layers.contains(&l) {
                let (pools, margins) = (s.pools(l)?, s.pool_margin(l)?);
                for (i, &p) in s.positions.iter().enumerate() {
                    let list = r.taps[i].lists[l].as_ref().ok_or("no list tapped")?;
                    let full = (p + 1) / s.index_ratio;
                    let of = |pool: u32| {
                        let first = pool as usize * s.index_ratio;
                        (first..first + s.index_ratio).map(|q| q as u32)
                    };
                    let mut want: Vec<u32> = pools[i].iter().copied().flat_map(of).collect();
                    want.extend((full * s.index_ratio) as u32..=p as u32);
                    let parted = missing(&want, list).max(missing(list, &want));
                    out.compared += 1;
                    if parted > 0 {
                        let at = || format!("layer {l} position {p}");
                        // A list that leaves nothing out has no edge to part at.
                        let whole = margins[i] < 0.0;
                        if so_far[i] && !whole {
                            out.first_pools.push((margins[i], l, p, parted));
                        }
                        if whole || so_far[i] && margins[i] >= POOL_GAP {
                            out.pools.add(parted as f64, at);
                        } else if so_far[i] {
                            out.near_pools = out.near_pools.max(parted);
                            out.near += 1;
                        } else {
                            out.behind += 1;
                        }
                        so_far[i] = false;
                    }
                }
            }
            out.alike.push(so_far.clone());
            if s.moe_layers.contains(&l) {
                let (routes, k) = (s.routes(l)?, s.experts_per_token);
                for (i, &p) in s.positions.iter().enumerate() {
                    let want = &routes.ids[i * k..][..k];
                    let parted = missing(&r.taps[i].picks[l], want);
                    let gaps = &routes.margins[i * 2..][..2];
                    let gap = gaps.iter().copied().filter(|g| *g >= 0.0);
                    let gap = gap.fold(f32::INFINITY, f32::min);
                    out.compared += 1;
                    if parted > 0 {
                        let at = || format!("layer {l} position {p}");
                        if so_far[i] {
                            out.first_picks.push((gap, l, p, parted));
                        }
                        if so_far[i] && gap >= PICK_GAP {
                            out.picks.add(parted as f64, at);
                        } else if so_far[i] {
                            out.near_picks = out.near_picks.max(parted);
                            out.near += 1;
                        } else {
                            out.behind += 1;
                        }
                        so_far[i] = false;
                    }
                }
            }
            out.alike.push(so_far.clone());
        }
        Ok(out)
    }

    /// Whether each layer's median and largest are within `bands`, and their line.
    fn layered(layers: &mut [Vec<f64>], bands: &LayerBands) -> (bool, String) {
        let (mut ok, mut line) = (layers.len() == LAYERS, String::new());
        for (v, (mid, most)) in layers.iter_mut().zip(bands) {
            // A layer without a row is within no band but the one that says so.
            let (m, w) = (median(v), v.last().copied().unwrap_or(f64::INFINITY));
            ok &= m <= *mid && w <= *most;
            line += &format!("{m:.1e}/{w:.1e} (n {}) ", v.len());
        }
        (ok, line)
    }

    /// The four reference clauses of a read: the picks, the pools, the rows and the logits.
    fn reference(
        tag: &str,
        s: &LingSet<'_>,
        (r, bands): (&Read, &Bands),
        last_row_only: bool,
    ) -> Result<bool, GateError> {
        let mut c = choices(s, r)?;
        let mut ok = true;
        for (name, clear, near, most, first) in [
            (
                "picks",
                &c.picks,
                c.near_picks,
                bands.picks,
                &mut c.first_picks,
            ),
            (
                "pools",
                &c.pools,
                c.near_pools,
                bands.pools,
                &mut c.first_pools,
            ),
        ] {
            if tier::run_clause(name, Tag::FixtureOracle)? {
                let pass = clear.at.is_empty() && near <= most && c.compared > 0;
                println!(
                    "{name} {tag} over_the_gap={} {:?} under_it={near} (most {most}) first={:?} compared={} \
                     near={} behind={} {}",
                    clear.value,
                    clear.at,
                    furthest(first),
                    c.compared,
                    c.near,
                    c.behind,
                    verdict(pass)
                );
                ok &= pass;
            }
        }
        if tier::run_clause("rows", Tag::FixtureOracle)? {
            let mut parted = Worst::default();
            let mut layers = vec![Vec::new(); s.layers];
            for l in 0..s.layers {
                let (mixed, outs) = (s.attn_out(l)?, s.l_out(l)?);
                for (i, &p) in s.positions.iter().enumerate() {
                    let t = &r.taps[i];
                    for (what, got, want, alike) in [
                        ("update", &t.mixed[l], &mixed, c.alike[2 * l][i]),
                        ("row", &t.outs[l], &outs, c.alike[2 * l + 1][i]),
                    ] {
                        let far = rel(got, &want[i * s.hidden..][..s.hidden]);
                        if alike {
                            layers[l].push(far);
                        } else {
                            parted.add(far, || format!("{what} of layer {l} position {p}"));
                        }
                    }
                }
            }
            let (within, line) = layered(&mut layers, &bands.rows);
            let pass = within && parted.within(bands.parted);
            println!(
                "rows {tag} median/worst={line}parted={:.3e} at={:?} band={:.1e} {}",
                parted.value,
                parted.at,
                bands.parted,
                verdict(pass)
            );
            ok &= pass;
        }
        if tier::run_clause("logits", Tag::FixtureOracle)? {
            let want = s.result_output()?;
            let (got, want) = if last_row_only {
                let last = r.ends.last().ok_or("no unit ran")?;
                (last.as_slice(), &want[want.len() - s.vocab..])
            } else {
                (r.logits.as_slice(), want.as_slice())
            };
            let far = rel(got, want);
            println!(
                "logits {tag} rel={far:.3e} band={:.1e} {}",
                bands.logits,
                verdict(far <= bands.logits)
            );
            ok &= far <= bands.logits;
        }
        Ok(ok)
    }
    /// The clauses [`reference`] runs.
    const REFERENCE: usize = 4;

    /// Teacher-forced greedy ids after the prompt the model stands at the end of.
    fn greedy(
        tag: &str,
        m: &mut Model,
        s: &LingSet<'_>,
        (last, floor): (u32, f32),
    ) -> Result<bool, GateError> {
        let table = s.greedy()?;
        let mut ours = vec![last];
        for id in &table.ids[..table.ids.len() - 1] {
            ours.push(m.step(&[*id])?);
        }
        let clear = table.margins.iter().filter(|m| **m >= floor).count();
        let row = GreedyRow {
            id: 0,
            n_tokens: s.tokens.len(),
            argmax: table.ids[0],
            top5: Vec::new(),
            gen_ids: table.ids,
            gen_margins: table.margins,
        };
        let (theirs, margins) = (row.gen_ids.clone(), row.gen_margins.clone());
        let report = compare_forced(&[ours.clone()], &[row], floor);
        let pass = report.disagree_ge_floor == 0 && report.positions == theirs.len() && clear > 0;
        println!(
            "greedy {tag} ours={ours:?} reference={theirs:?} margins={margins:.2?} disagree={} of {}, {} of \
             the {clear} at a margin over {floor} {}",
            report.disagree.len(),
            report.positions,
            report.disagree_ge_floor,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Two reads of one prompt by one program: their rows by layer where the two chose alike up to the row,
    /// and the largest where a pick or a list row parted.
    fn between(a: &Read, b: &Read) -> (Vec<Vec<f64>>, Worst) {
        let (mut layers, mut parted) = (vec![Vec::new(); LAYERS], Worst::default());
        for (i, (a, b)) in a.taps.iter().zip(&b.taps).enumerate() {
            let mut alike = true;
            for (l, layer) in layers.iter_mut().enumerate() {
                alike &= a.lists[l] == b.lists[l] && a.picks[l] == b.picks[l];
                let far = rel(&a.outs[l], &b.outs[l]);
                if alike {
                    layer.push(far);
                } else {
                    parted.add(far, || format!("row {i} layer {l}"));
                }
            }
        }
        (layers, parted)
    }

    /// The units' rows are the steps' to the rounding of their projections, and so the logits at each
    /// unit's end.
    fn units_are_steps(
        tag: &str,
        (units, steps): (&Read, &Read),
        bands: &Bands,
    ) -> Result<bool, GateError> {
        tier::sc("units_are_steps")?;
        let (mut layers, parted) = between(units, steps);
        let mut ends = Worst::default();
        for (i, (got, want)) in units.ends.iter().zip(&steps.ends).enumerate() {
            ends.add(rel(got, want), || format!("unit {i}"));
        }
        let whole = units.taps.len() == steps.taps.len() && units.ends.len() == steps.ends.len();
        let (within, line) = layered(&mut layers, &bands.units);
        let pass = whole && within && parted.within(bands.parted) && ends.within(bands.ends);
        println!(
            "units_are_steps {tag} median/worst={line}parted={:.3e} at={:?} band={:.1e} ends={:.3e} at={:?} \
             band={:.1e} units={} {}",
            parted.value,
            parted.at,
            bands.parted,
            ends.value,
            ends.at,
            bands.ends,
            units.ends.len(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The captured chain's ids and logits are the eager chain's, bit for bit, each from a reset.
    fn graph_is_eager(tag: &str, m: &mut Model, prompt: &[u32]) -> Result<bool, GateError> {
        tier::sc("graph_is_eager")?;
        let held = m.mode();
        let mut run = |mode: StepMode| -> Result<(Vec<u32>, Vec<f32>), GateError> {
            m.set_mode(mode);
            m.reset()?;
            let mut ids = vec![m.step(prompt)?];
            for i in 0..GRAPH_STEPS {
                ids.push(m.step(&[ids[i]])?);
            }
            Ok((ids, m.logits()?))
        };
        let (graph, eager) = (run(StepMode::Graph)?, run(StepMode::Eager)?);
        m.set_mode(held);
        let pass = graph.0 == eager.0 && bits_equal(&graph.1, &eager.1);
        println!(
            "graph_is_eager {tag} graph={:?} eager={:?} {}",
            graph.0,
            eager.0,
            verdict(pass)
        );
        Ok(pass)
    }

    /// A step's counts are its picks by where the slot map puts them ([`bloomery_gpu_ling33::StepCounts`]).
    fn counts(tag: &str, m: &mut Model, prompt: &[u32]) -> Result<bool, GateError> {
        tier::sc("counts")?;
        m.reset()?;
        let mut id = m.step(prompt)?;
        let (mut host, mut all) = (0u64, 0u64);
        let before = m.body(NAME)?.step_counts();
        let t0 = Instant::now();
        for _ in 0..GRAPH_STEPS {
            let pos = m.pos();
            id = m.step(&[id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let taps = body.row_taps(gpu, (false, pos), &[0])?;
            let map = body.hybrid().slots();
            for (l, picks) in taps[0].picks.iter().enumerate() {
                all += picks.len() as u64;
                let off = |e: &&u32| !matches!(map.slot(l, **e), Some(Slot::Card(_)));
                host += picks.iter().filter(off).count() as u64;
            }
        }
        let wall = t0.elapsed();
        let c = m.body(NAME)?.step_counts().since(before);
        let pass = c.picks == all && c.host_picks == host && all > 0;
        println!(
            "counts {tag} {} (want {all} picks, {host} of them the host's) {}",
            c.line(GRAPH_STEPS as u64, wall),
            verdict(pass)
        );
        Ok(pass)
    }

    /// What a load read of a set, by steps and by units.
    struct Kept {
        load: &'static str,
        set: &'static str,
        reads: [Read; 2],
    }

    /// The loads of one file that differ in where their experts lie.
    const PLACES: [(&str, &str, &Bands); 6] = [
        ("card", "host", &WIDE),
        ("card", "split", &WIDE),
        ("card-c1", "split-c1", &WIDE),
        ("iq3-host", "iq3-split", &IQ3),
        ("iq3-host", "iq3-paged", &SAME),
        ("iq2-host", "iq2-split", &IQ2),
    ];

    /// One program wherever its experts lie: the rows of two loads of [`PLACES`] over a set both read.
    fn legs_agree(kept: &[Kept]) -> Result<bool, GateError> {
        let mut ok = true;
        for (one, other, bands) in PLACES {
            tier::sc("legs_agree")?;
            let of = |load: &'static str| kept.iter().filter(move |k| k.load == load);
            let mut pairs = 0;
            for a in of(one) {
                for b in of(other).filter(|b| b.set == a.set) {
                    for (way, (a, b)) in ["steps", "units"].iter().zip(a.reads.iter().zip(&b.reads))
                    {
                        let (mut layers, parted) = between(a, b);
                        let (within, line) = layered(&mut layers, &bands.legs);
                        let pass = within && parted.within(bands.parted);
                        println!(
                            "legs_agree {one} {other} {way} median/worst={line}parted={:.3e} at={:?} band={:.1e} {}",
                            parted.value,
                            parted.at,
                            bands.parted,
                            verdict(pass)
                        );
                        ok &= pass;
                        pairs += 1;
                    }
                }
            }
            if pairs == 0 {
                return Err(format!("legs_agree: {one} and {other} read no set both").into());
            }
        }
        Ok(ok)
    }

    impl WalkBody for Body<Cut> {
        const GATE: &'static str = NAME;
        const N_EXPERT: usize = Cut::N_EXPERT;

        fn held_rows(&self, gpu: &Gpu, n: usize) -> Result<Vec<Held>, GpuError> {
            let rows = self.store_rows(gpu, n)?.into_iter();
            Ok(rows
                .map(|r| Held {
                    name: r.name,
                    rows: r.rows,
                    bits: r.bits,
                })
                .collect())
        }

        fn set_group(m: &mut Model, g: usize) -> Result<bool, GpuError> {
            set_prefill_group(m, g)
        }

        fn routed(&self) -> Vec<usize> {
            (0..LAYERS).filter(|&l| self.card_experts(l)).collect()
        }

        fn arm_unit_picks(m: &mut Model, on: bool) -> Result<(), GpuError> {
            Body::arm_unit_taps(m, on)
        }

        fn unit_picks(&self, gpu: &Gpu) -> Result<Vec<Vec<u32>>, GpuError> {
            self.picks(gpu, true)
        }
    }

    /// A load of [`File`] for a clause of its own, no set read.
    fn plain(name: &'static str, file: File, experts: Experts, kv: KvSideFmt) -> Load {
        Load {
            name,
            file,
            experts,
            keys: as_filed,
            kv,
            bands: &SAME,
            sets: &[],
        }
    }

    /// The machine's victims are served from resident pages.
    const POPULATED: HostCfg = HostCfg {
        populate: true,
        ..HOST_CFG
    };

    /// The common residency machine over half of each layer's experts, on both expert mixes ([`resident`]).
    fn residency(files: &[PathBuf], ids: &[u32]) -> Result<bool, GateError> {
        let mut ok = true;
        for (name, file) in [("iq3-resident", File::Iq3), ("iq2-resident", File::Iq2)] {
            println!("residency load={name}");
            let load = plain(name, file, Experts::Split, KvSideFmt::F16);
            let run = Run {
                host: POPULATED,
                residency: RESIDENT,
                ..Run::default()
            };
            ok &= resident(&mut open_as(&files[file as usize], &load, &run)?, ids)?;
        }
        Ok(ok)
    }

    /// The bits a prompt leaves a token a step, in units of a walk each and in walks of [`GROUP`], and the
    /// copies of a layer's rows the units made, before those walks and in them.
    fn each_way(m: &mut Model, ids: &[u32]) -> Result<([PromptRead; 3], [u64; 2]), GateError> {
        m.reset()?;
        m.step(ids)?;
        let logits = m.logits()?;
        let (gpu, _, body) = m.body_parts(NAME)?;
        let steps = (logits, body.held_rows(gpu, ids.len())?);
        let units = from_seed(m, ids)?;
        let alone = m.body(NAME)?.staged_layers();
        set_prefill_group(m, GROUP)?;
        let walks = from_seed(m, ids)?;
        let copies = [alone, m.body(NAME)?.staged_layers() - alone];
        Ok(([steps, units, walks], copies))
    }

    /// The cached rows' rooms, in f16 so that `long` crosses a page of them, read alike wherever their pages lie and whatever the context reserves: the
    /// card's, the host's (`BLOOMERY_KV_HOST=all`), and the card's at [`SERVED_CTX`] leave the same bits by
    /// steps, by units and in walks of several. A room backs what the prompt reached and no more, on the side
    /// its word names; over the host's, a unit reads its rows from a copy on the card, which the units of a
    /// walk share: each brings its own rows to it, and a walk makes fewer copies than its units alone.
    fn rooms_read_alike(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        if !tier::run_clause("rooms_read_alike", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let over = |kv_host, ctx: u64| -> Result<_, GateError> {
            let load = Load {
                keys: long_context,
                ..plain("rooms", File::Wide, Experts::Card, KvSideFmt::F16)
            };
            let run = Run {
                group: Some(GROUP),
                kv_host,
                ctx,
                ..Run::default()
            };
            let mut m = open_as(path, &load, &run)?;
            m.step(&ids[..1])?;
            let first = m.body(NAME)?.room_mapped();
            let (reads, copies) = each_way(&mut m, ids)?;
            Ok((reads, [first, m.body(NAME)?.room_mapped()], copies))
        };
        let (want, card, no_copies) = over(KvHost::Off, CTX)?;
        let mut pass =
            no_copies == [0, 0] && card[0].0 < card[1].0 && card.iter().all(|m| m.1 == 0);
        println!(
            "rooms_read_alike ids={} on the card at {CTX}: (card, host) bytes at 1 and at the end {card:?}, \
             copies {no_copies:?} {}",
            ids.len(),
            verdict(pass)
        );
        for (kv_host, ctx) in [(KvHost::All, CTX), (KvHost::Off, SERVED_CTX)] {
            let (got, at, copies) = over(kv_host, ctx)?;
            let parted: Vec<Vec<String>> = got
                .iter()
                .zip(&want)
                .map(|(a, b)| {
                    let mut p = first_parted(&a.1, &b.1);
                    if !bits_equal(&a.0, &b.0) {
                        p.push("the last logits".to_owned());
                    }
                    p
                })
                .collect();
            let placed = if kv_host == KvHost::All {
                0 < copies[1] && copies[1] < copies[0] && at[0].1 < at[1].1
            } else {
                // The same pages as the smaller context's.
                copies == [0, 0] && at == card
            };
            let ok = placed && parted.iter().all(Vec::is_empty);
            println!(
                "rooms_read_alike kv_host={kv_host:?} ctx={ctx} parted=[steps, units, walks]={parted:?} (card, host) \
                 bytes at 1 and at the end {at:?} copies=[units, walks]={copies:?} {}",
                verdict(ok)
            );
            pass &= ok;
        }
        Ok(pass)
    }

    /// A delta layer's state stands at one position, so a cut goes back to a checkpoint and nowhere else: to
    /// the point a prompt call took where its tail ([`CHECKPOINT_TAIL`]) starts, though a later call fed
    /// two units past it. The ids after it read there what they read on a model that never went on; a cut
    /// to a position between two checkpoints is refused.
    fn cut_restores_a_checkpoint(m: &mut Model, prompt: &[u32]) -> Result<bool, GateError> {
        if !tier::run_clause("cut_restores_a_checkpoint", Tag::SelfConsistency)? {
            return Ok(true);
        }
        // The point stands inside a pool, whose first rows come back with it.
        let (first, rest) = prompt.split_at(2 * T_MAX + T_MAX / 2 + 2);
        let point = first.len() - CHECKPOINT_TAIL as usize;
        let next = &prompt[point..point + CUT];
        let left = |m: &mut Model| -> Result<PromptRead, GateError> {
            let logits = m.logits()?;
            let at = m.pos() as usize;
            let (gpu, _, body) = m.body_parts(NAME)?;
            Ok((logits, body.held_rows(gpu, at)?))
        };
        m.reset()?;
        feed(m, &prompt[..point])?;
        feed(m, next)?;
        let want = left(m)?;
        let same = |m: &mut Model| -> Result<Vec<String>, GateError> {
            let got = left(m)?;
            let mut parted = first_parted(&got.1, &want.1);
            if !bits_equal(&got.0, &want.0) {
                parted.push("the last logits".to_owned());
            }
            Ok(parted)
        };
        m.reset()?;
        prompt_marked(m, first, feed)?;
        prompt_marked(m, rest, feed)?;
        let end = m.pos();
        let kept = m.body(NAME)?.kept(first.len() as u32 - 1, end);
        let between = m.rollback(kept.at + 1).is_err();
        m.rollback(kept.at)?;
        feed(m, next)?;
        let restored = same(m)?;
        // The point stands after the branch that left it: cut to it again and walk the ids as steps, then
        // from the empty model.
        let again = m.body(NAME)?.kept(m.pos() - 1, m.pos()).at;
        m.rollback(again)?;
        feed(m, next)?;
        let twice = same(m)?;
        m.reset()?;
        feed(m, &prompt[..point])?;
        feed(m, next)?;
        let fresh = same(m)?;
        let pass = kept.at as usize == point
            && again == kept.at
            && between
            && [&restored, &twice, &fresh].iter().all(|p| p.is_empty());
        println!(
            "cut_restores_a_checkpoint end={end} asked={} kept={} ({:?}) parted={restored:?} \
             refused_between={between} again={again} parted={twice:?} from_empty={fresh:?} {}",
            kept.asked,
            kept.at,
            kept.why,
            verdict(pass)
        );
        m.reset()?;
        Ok(pass)
    }

    /// A media placeholder's id is refused by name by a step and by a prompt, before either runs: the model
    /// goes on from where it stood.
    fn media_is_refused(m: &mut Model, prompt: &[u32]) -> Result<bool, GateError> {
        tier::sc("media_is_refused")?;
        m.reset()?;
        feed(m, prompt)?;
        let want = m.step(&[prompt[0]])?;
        let split = Split::open(&gguf_paths()?[File::Wide as usize])?;
        let vocab = MediaTokens::read(&split)?;
        let media = (0..m.logits()?.len() as u32)
            .rfind(|&id| vocab.check(&[id]).is_err())
            .ok_or("the vocabulary holds no media placeholder")?;
        m.reset()?;
        let at = prompt.len();
        let prompts = [&[prompt, &[media]].concat()[..], &[media]];
        let mut said = vec![m.step(&[media]).err().map(|e| e.to_string())];
        said.extend(prompts.map(|ids| feed(m, ids).err().map(|e| e.to_string())));
        feed(m, prompt)?;
        said.push(m.step(&[media]).err().map(|e| e.to_string()));
        let goes_on = m.pos() as usize == at && m.step(&[prompt[0]])? == want;
        let named = said.iter().all(|e| {
            e.as_ref()
                .is_some_and(|e| e.contains("a media placeholder"))
        });
        let pass = named && goes_on;
        println!(
            "media_is_refused id={media} said={:?} of {} goes_on={goes_on} {}",
            said.last(),
            said.len(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Prompt walks of several units on a load with a few experts of each layer on the card, planned for
    /// them and for the expert stream's ring, and the pick of the card's experts behind them ([`reseats`]),
    /// which a server makes by default.
    fn prompt_walks(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        let load = plain("iq3-streaming", File::Iq3, Experts::Few, KvSideFmt::F16);
        let run = Run {
            host: POPULATED,
            residency: RESIDENT,
            group: Some(GROUP),
            ..Run::default()
        };
        let mut m = open_as(path, &load, &run)?;
        let units =
            groups_are_units(&mut m, ids, &[2, GROUP])? & reseats(("units", 0), &mut m, ids, 0.0)?;
        Ok(streams(&mut m, ids, (GROUP, STREAM_BAND, 0))? && units)
    }

    /// [`bulk_prompt`]'s sizes.
    fn bulk_case() -> BulkCase {
        BulkCase {
            group: WALK_UNITS,
            least: BULK_LEAST,
            least_of: |_| BULK_LEAST,
            past: 2,
            // Five units are a long walk and a rest under the least; six are two long walks.
            parts: [(2_300, 1_380), (2_800, 2_800)],
            part_group: 3,
            pace: Duration::from_micros(500),
            band: STREAM_BAND,
        }
    }

    /// What a prompt call leaves behind it.
    struct Left {
        logits: Vec<f32>,
        rows: Vec<Held>,
        points: Vec<u32>,
        /// The card's experts, by their bytes.
        card: BTreeMap<(usize, u32), u64>,
        /// The ids a walk that streams whole layers took.
        walked: usize,
        /// Where its parts ended, and how many experts the pick behind each moved to the card, where one was
        /// made.
        parts: Vec<(u32, Option<usize>)>,
    }

    /// A prompt call of [`PARTED_IDS`] ids run a part at a time, each asked for by [`prompt_part`] and told the
    /// whole call's messages as the seat tells it, leaves what the one call leaves, in walks of
    /// [`WALK_UNITS`] and of fewer: the last logits, every row, the checkpoints, the ids streamed and the card's
    /// experts, which are picked once, behind the last part. A second question about one part answers alike.
    ///
    /// The walks borrow the card's slots, so each part is a loan of its own, and every slot is read behind the
    /// last. The pick moves experts there, or the card's would be alike without one.
    fn parts_are_the_call(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        if !tier::run_clause("parts_are_the_call", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ids: Vec<u32> = ids.iter().copied().cycle().take(PARTED_IDS).collect();
        let n = PARTED_IDS as u32;
        let load = Load {
            keys: long_context,
            ..plain("iq3-parts", File::Iq3, Experts::Most, KvSideFmt::Hq4)
        };
        let run = Run {
            host: POPULATED,
            residency: RESIDENT,
            group: Some(WALK_UNITS),
            ctx: 2 * WALK_IDS as u64,
            ..Run::default()
        };
        let mut m = open_as(path, &load, &run)?;
        // The plan prices the walk; the body still runs units of one, which no whole-layer walk is made of.
        set_prefill_group(&mut m, WALK_UNITS)?;
        let word = arm_bulk(&mut m, &bulk_case(), Seats::Lent)?;
        let (gpu, _, body) = m.body_parts(NAME)?;
        body.arm_reseat(gpu, Some(PARTED_RESEAT))?;
        let call = |m: &mut Model, in_parts: bool| -> Result<Left, GateError> {
            m.reset()?;
            m.residency_reset()?;
            m.body_parts(NAME)?.2.take_bulk();
            let (mut at, mut parts) = (0, Vec::new());
            while at < n {
                m.body_parts(NAME)?.2.turns_of(&[PARTED_TURN], (0, n));
                let end = if in_parts {
                    let end = prompt_part(m, 0, (0..n, at))?;
                    if prompt_part(m, 0, (0..n, at))? != end {
                        return Err(format!("the part from {at} ended at {end}, then not").into());
                    }
                    end
                } else {
                    n
                };
                prompt_call(m, &ids[at as usize..end as usize])?;
                let picked = m.body_parts(NAME)?.2.parts().units.take_reseat();
                parts.push((end, picked.map(|did| did.moved)));
                at = end;
            }
            let logits = m.logits()?;
            let points = m.body(NAME)?.checkpoints().positions();
            let (gpu, _, body) = m.body_parts(NAME)?;
            Ok(Left {
                logits,
                rows: body.held_rows(gpu, ids.len())?,
                points,
                card: body.card_digests(gpu)?,
                walked: body.take_bulk().unwrap_or_default().ids,
                parts,
            })
        };
        let mut ok = true;
        for group in [WALK_UNITS, 2 * GROUP] {
            set_prefill_group(&mut m, group)?;
            let (one, got) = (call(&mut m, false)?, call(&mut m, true)?);
            let parted = first_parted(&got.rows, &one.rows);
            let logits = bits_equal(&got.logits, &one.logits);
            let once = got.parts.len() > 1
                && (got.parts.iter()).all(|&(end, moved)| moved.is_some() == (end == n))
                && matches!(one.parts[..], [(end, Some(1..))] if end == n)
                && got.parts.last() == one.parts.last();
            let pass = parted.is_empty()
                && logits
                && once
                && got.points == one.points
                && got.points.contains(&PARTED_TURN)
                && got.card == one.card
                && got.walked == one.walked
                && one.walked > 0;
            println!(
                "parts_are_the_call {word} ids={n} group={group} parts={:?} (one call {:?}) walked={} (one call {}) \
                 parted={parted:?} logits={logits} points={:?} (one call {:?}) card={} {}",
                got.parts,
                one.parts,
                got.walked,
                one.walked,
                got.points,
                one.points,
                got.card == one.card,
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    /// A long prompt's whole-layer copies in one walk of [`WALK_IDS`] ids ([`bulk_prompt`]), and shorter ones
    /// shared with the host ([`bulk_share`]).
    fn whole_layers(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        let ids: Vec<u32> = ids.iter().copied().cycle().take(WALK_IDS).collect();
        let open = |name: &'static str, whole: bool| {
            let experts = if whole { Experts::Card } else { Experts::Few };
            let load = Load {
                keys: long_context,
                ..plain(name, File::Iq3, experts, KvSideFmt::Hq4)
            };
            let run = Run {
                host: POPULATED,
                residency: RESIDENT,
                group: Some(WALK_UNITS),
                // The calls of `parts` start anew, so no call passes the walk's own ids and a heat's steps.
                ctx: 2 * WALK_IDS as u64,
                ..Run::default()
            };
            open_as(path, &load, &run)
        };
        let case = bulk_case();
        let share = ShareCase {
            group: WALK_UNITS,
            past: case.past,
            card_ids: 1_124,
            ids: 2_300,
            narrow: 2 * T_MAX,
            part: (2_300, case.part_group, 1_000),
            pace: case.pace,
            band: STREAM_BAND,
        };
        Ok(bulk_prompt(&open, &ids, &case)? & bulk_share(&open, &ids, &share)?)
    }

    pub(super) fn run() -> Result<(), GateError> {
        if Tier::from_env()? != Tier::Fixture {
            return Err(format!("{NAME} runs on the fixture tier: its sets are the cut's").into());
        }
        let files = gguf_paths()?;
        let (mut ok, mut declared) = (true, 0);
        let mut kept: Vec<Kept> = Vec::new();
        for load in &LOADS {
            let mut m = open(&files[load.file as usize], load)?;
            for name in load.sets {
                let man = RefManifest::open(&tier::fixture_set("reference", &TF, name)?, &TF)?;
                let s = LingSet::read(&man)?;
                let tag = format!("load={} set={name}", load.name);
                let steps = read(&mut m, &s)?;
                ok &= reference(&tag, &s, (&steps, load.bands), false)?;
                declared += REFERENCE;
                if *name == LONG {
                    ok &= units_of_any_width(&mut m, s.tokens, &WHOLE_UNITS)?;
                    ok &= cut_restores_a_checkpoint(&mut m, s.tokens)?;
                }
                if *name == SHORT {
                    m.reset()?;
                    m.step(s.tokens)?;
                    if let Some(floor) = load.bands.greedy {
                        if tier::run_clause("greedy", Tag::FixtureOracle)? {
                            ok &= greedy(&tag, &mut m, &s, (steps.last, floor))?;
                        }
                        declared += 1;
                    }
                }
                let units = read_units(&mut m, &s)?;
                let unit_tag = format!("{tag} units");
                ok &= reference(&unit_tag, &s, (&units, load.bands), true)?;
                declared += REFERENCE;
                ok &= units_are_steps(&unit_tag, (&units, &steps), load.bands)?;
                if *name == SHORT {
                    if let Some(floor) = load.bands.greedy {
                        if tier::run_clause("greedy", Tag::FixtureOracle)? {
                            ok &= greedy(&unit_tag, &mut m, &s, (units.last, floor))?;
                        }
                        declared += 1;
                    }
                    ok &= graph_is_eager(&tag, &mut m, s.tokens)?;
                    if load.name == "card" {
                        ok &= media_is_refused(&mut m, s.tokens)?;
                    }
                    ok &= counts(&tag, &mut m, s.tokens)?;
                }
                kept.push(Kept {
                    load: load.name,
                    set: name,
                    reads: [steps, units],
                });
            }
        }
        ok &= legs_agree(&kept)?;
        drop(kept);
        let ids = |name| -> Result<Vec<u32>, GateError> {
            let man = RefManifest::open(&tier::fixture_set("reference", &TF, name)?, &TF)?;
            Ok(LingSet::read(&man)?.tokens.to_vec())
        };
        let (short, long) = (ids(SHORT)?, ids(LONG)?);
        let iq3 = &files[File::Iq3 as usize];
        ok &= residency(&files, &short)?;
        ok &= rooms_read_alike(&files[File::Wide as usize], &long)?;
        ok &= prompt_walks(iq3, &long)?;
        ok &= whole_layers(iq3, &long)?;
        ok &= parts_are_the_call(iq3, &long)?;
        tier::expect_fixture_oracle(NAME, declared)?;
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }
}
