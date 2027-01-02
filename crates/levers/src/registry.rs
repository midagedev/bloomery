//! The rows: every `BLOOMERY_*` name the repository sets or reads — the
//! levers, the retired names, and the names that are no lever — each once.
//! A lever row with a file that reads it in place (`Site::Direct`, or a
//! non-empty `left`) is also a line of `tools/levers-direct.txt`, the list
//! `tools/check-levers.sh` holds every in-place environment read to; the test
//! `registry_and_allow_list_agree` holds the two to each other. A name that is
//! no lever names its owner (`Site::Env`), and `tools/check-levers.sh` holds
//! every `BLOOMERY_*` name under `tools/`, in the justfile and in `.cargo/` to
//! a row.

use crate::{
    Class, HostLanes, InPlace, Kind, LeverSpec, PassWeights, Phase, Readers, Setter, Site, Unset,
};

pub const THREADS: &str = "BLOOMERY_THREADS";
pub const SPIN: &str = "BLOOMERY_SPIN";
pub const PICK_JOBS: &str = "BLOOMERY_PICK_JOBS";

/// The largest `BLOOMERY_PICK_JOBS`: far past the cores of any workstation, and past what the hub's
/// link carries of the pick's header reads.
pub const PICK_JOBS_MAX: u64 = 64;
pub const CED: &str = "BLOOMERY_CED";
pub const PREFILL: &str = "BLOOMERY_PREFILL";
pub const PREFILL_GROUP: &str = "BLOOMERY_PREFILL_GROUP";
pub const PREFILL_BULK: &str = "BLOOMERY_PREFILL_BULK";
pub const PREFILL_CUT: &str = "BLOOMERY_PREFILL_CUT";
pub const ENGRAM_HELPER: &str = "BLOOMERY_ENGRAM_HELPER";
pub const STEP_STATS: &str = "BLOOMERY_STEP_STATS";
pub const CARD_BUDGET: &str = "BLOOMERY_CARD_BUDGET";
pub const CARD_MARGIN: &str = "BLOOMERY_CARD_MARGIN";
pub const EXPERT_RANK: &str = "BLOOMERY_EXPERT_RANK";
pub const CARD_EXPERTS_CAP: &str = "BLOOMERY_CARD_EXPERTS_CAP";
pub const NL_WEIGHTS: &str = "BLOOMERY_NL_WEIGHTS";
pub const PIN_MAIN: &str = "BLOOMERY_PIN_MAIN";
pub const DRAFT: &str = "BLOOMERY_DRAFT";
pub const CHECK_FINITE: &str = "BLOOMERY_CHECK_FINITE";
pub const HOST_POPULATE: &str = "BLOOMERY_HOST_POPULATE";
pub const HOST_LOCK: &str = "BLOOMERY_HOST_LOCK";
pub const NEED_HOOK: &str = "BLOOMERY_NEED_HOOK";
pub const CARD_DONTNEED: &str = "BLOOMERY_CARD_DONTNEED";
pub const R8: &str = "BLOOMERY_R8";
pub const MTP_HEAD_ROWS: &str = "BLOOMERY_MTP_HEAD_ROWS";
pub const MTP_DRAFT: &str = "BLOOMERY_MTP_DRAFT";
pub const MTP_WINDOWS: &str = "BLOOMERY_MTP_WINDOWS";
pub const MTP_WIDTH: &str = "BLOOMERY_MTP_WIDTH";
pub const RESIDENCY: &str = "BLOOMERY_RESIDENCY";
pub const NODE_LEND: &str = "BLOOMERY_NODE_LEND";
pub const FP4_DENSE: &str = "BLOOMERY_FP4_DENSE";
pub const METAL_BREADCRUMB: &str = "BLOOMERY_METAL_BREADCRUMB";
pub const METAL_MX8: &str = "BLOOMERY_METAL_MX8";
pub const HOSTSTREAM: &str = "BLOOMERY_HOSTSTREAM";
pub const XSTREAM: &str = "BLOOMERY_XSTREAM";
pub const ELASTIC: &str = "BLOOMERY_ELASTIC";
pub const SPLIT_WALK: &str = "BLOOMERY_SPLIT_WALK";
pub const BULK_PROMPT: &str = "BLOOMERY_BULK_PROMPT";
pub const BULK_SHARE: &str = "BLOOMERY_BULK_SHARE";
pub const BULK_WALK: &str = "BLOOMERY_BULK_WALK";
pub const BULK_ROUTE: &str = "BLOOMERY_BULK_ROUTE";
pub const RESEAT: &str = "BLOOMERY_RESEAT";
pub const ROUTE_TRACE: &str = "BLOOMERY_ROUTE_TRACE";
pub const WARM_PROFILE: &str = "BLOOMERY_WARM_PROFILE";
pub const QWEN38_EXPERTS: &str = "BLOOMERY_QWEN38_EXPERTS";
pub const QWEN38_NARROW: &str = "BLOOMERY_QWEN38_NARROW";
pub const QWEN38_HC: &str = "BLOOMERY_QWEN38_HC";
pub const QWEN35_TILE: &str = "BLOOMERY_QWEN35_TILE";
pub const QWEN35_FLASH: &str = "BLOOMERY_QWEN35_FLASH";
pub const QWEN3_KV: &str = "BLOOMERY_QWEN3_KV";
pub const KV_FLOOR: &str = "BLOOMERY_KV_FLOOR";
pub const KV_HOST: &str = "BLOOMERY_KV_HOST";
pub const DRAFT_STORE_CAP: &str = "BLOOMERY_DRAFT_STORE_CAP";
pub const LANE_PREFETCH: &str = "BLOOMERY_LANE_PREFETCH";
pub const HOST_LANES: &str = "BLOOMERY_HOST_LANES";
pub const GEN_SLOTS: &str = "BLOOMERY_GEN_SLOTS";
pub const FORCE_IDS: &str = "BLOOMERY_FORCE_IDS";
pub const HOST_ROOM: &str = "BLOOMERY_HOST_ROOM";
pub const NVTIER_BYTES: &str = "BLOOMERY_NVTIER_BYTES";
pub const NVTIER_READ: &str = "BLOOMERY_NVTIER_READ";
pub const NVTIER_MEM: &str = "BLOOMERY_NVTIER_MEM";
pub const NVTIER_EVICT: &str = "BLOOMERY_NVTIER_EVICT";
pub const TIER_LINK: &str = "BLOOMERY_TIER_LINK";
pub const TIER_NODES: &str = "BLOOMERY_TIER_NODES";
pub const TP_NODES: &str = "BLOOMERY_TP_NODES";
pub const LINK_PUMP: &str = "BLOOMERY_LINK_PUMP";
pub const WORD_OPS: &str = "BLOOMERY_WORD_OPS";
pub const OVERLAP: &str = "BLOOMERY_OVERLAP";
/// Whether the gated hyper-connection mixes have their weights on their way before they wait.
pub const HC_AHEAD: &str = "BLOOMERY_HC_AHEAD";
/// Whether the experts' large products run behind the path beside them ([`crate::behind`]).
pub const BEHIND: &str = "BLOOMERY_BEHIND";
pub const KV_BESIDE: &str = "BLOOMERY_KV_BESIDE";
/// How far past one row a dense product reads its rows side by side.
pub const COLS8: &str = "BLOOMERY_COLS8";
pub const PROMPT_ATTENTION: &str = "BLOOMERY_PROMPT_ATTENTION";
/// The word an unset [`PROMPT_ATTENTION`] stands for.
pub const PROMPT_ATTENTION_UNSET: &str = "rows";
pub const PROMPT_LAST: &str = "BLOOMERY_PROMPT_LAST";
/// The word an unset [`PROMPT_LAST`] stands for.
pub const PROMPT_LAST_UNSET: &str = "pass";
pub const SCREEN: &str = "BLOOMERY_SCREEN";
pub const SCHEMAJUMP: &str = "BLOOMERY_SCHEMAJUMP";
pub const PROMPT_YIELD: &str = "BLOOMERY_PROMPT_YIELD";
pub const PREPARE_Q8: &str = "BLOOMERY_PREPARE_Q8";
pub const MXFP6: &str = "BLOOMERY_MXFP6";
pub const AUTOTUNE: &str = "BLOOMERY_AUTOTUNE";
pub const INK2_DENSE: &str = "BLOOMERY_INK2_DENSE";
pub const INK2_PASSES: &str = "BLOOMERY_INK2_PASSES";
pub const INK2_PASS_ACT: &str = "BLOOMERY_INK2_PASS_ACT";
pub const PROJ_ACT: &str = "BLOOMERY_PROJ_ACT";
pub const PASS_ATTN: &str = "BLOOMERY_PASS_ATTN";
pub const PASS_MLP: &str = "BLOOMERY_PASS_MLP";
pub const PASS_JOIN: &str = "BLOOMERY_PASS_JOIN";
pub const PASS_WEIGHTS: &str = "BLOOMERY_PASS_WEIGHTS";
pub const PASS_ROWS: &str = "BLOOMERY_PASS_ROWS";
pub const SLOT_ROWS: &str = "BLOOMERY_SLOT_ROWS";
pub const REPLAY_POISON: &str = "BLOOMERY_REPLAY_POISON";
pub const ROUTE_RESIDENT_BONUS: &str = "BLOOMERY_ROUTE_RESIDENT_BONUS";
pub const ROUTE_TOPK: &str = "BLOOMERY_ROUTE_TOPK";
pub const ROUTE_MASK: &str = "BLOOMERY_ROUTE_MASK";
pub const ROUTE_CENSUS: &str = "BLOOMERY_ROUTE_CENSUS";

/// The digits `BLOOMERY_ROUTE_RESIDENT_BONUS` takes past its point, and its largest value in units
/// of the last place: 100.
pub const ROUTE_RESIDENT_BONUS_PLACES: u32 = 3;
pub const ROUTE_RESIDENT_BONUS_MAX: u64 = 100_000;

/// The digits `BLOOMERY_NL_WEIGHTS` takes past its point, and its endpoints' range in units of the
/// last place: 0.001 to 100.
pub const NL_WEIGHTS_PLACES: u32 = 3;
pub const NL_WEIGHTS_MIN: u64 = 1;
pub const NL_WEIGHTS_MAX: u64 = 100_000;

/// The largest `BLOOMERY_ROUTE_TOPK`: the widest routed pick of any family (Kimi K3 and Hy4-flash
/// pick 16). A load refuses a count above its own model's `k` by name.
pub const ROUTE_TOPK_MAX: u64 = 16;

/// The largest `BLOOMERY_INK2_PASSES`: the passes the variable-loop checkpoint was trained on, and
/// the range a fixed loop takes (no tensor of the loop is indexed by pass).
pub const INK2_PASSES_MAX: u64 = 5;

pub const INK2_LOOPCD: &str = "BLOOMERY_INK2_LOOPCD";
pub const INK2_LOOPCD_REF: &str = "BLOOMERY_INK2_LOOPCD_REF";

/// The digits `BLOOMERY_INK2_LOOPCD` takes past its point, and its largest value in units of the
/// last place: 2.
pub const INK2_LOOPCD_PLACES: u32 = 3;
pub const INK2_LOOPCD_MAX: u64 = 2000;

pub const RECALL_WIDE: &str = "BLOOMERY_RECALL_WIDE";

/// The widest window `BLOOMERY_RECALL_WIDE` takes, in rows: the Inkling 2 body's wide verify
/// window (`model::arch::inkling2::place::WIDE_VERIFY_ROWS` holds itself equal to it).
pub const RECALL_WIDE_MAX: usize = 32;

/// The largest `BLOOMERY_PREFILL_GROUP`: the batches a V4.1 prompt group
/// holds at most, which the body's buffers are sized for.
pub const PREFILL_GROUP_MAX: u64 = 8;

/// `BLOOMERY_PREFILL_GROUP` unset: the row's default, the group GLM-5.3's
/// plan reserves a prompt batch's units for and MiMo-V2.6-Flash's load runs.
pub const PREFILL_GROUP_DEFAULT: u64 = 2;

/// The most positions `BLOOMERY_PREFILL_BULK` takes: a pass's rows, whose streams and folds the
/// card holds for the pass.
pub const PREFILL_BULK_MAX: u64 = 65_536;

/// The largest `BLOOMERY_BULK_SHARE`: the ids of the widest walk.
pub const BULK_SHARE_MAX: u64 = 16_384;
/// The smallest and the largest `BLOOMERY_BULK_WALK`: the widest ubatch, and the most rows whose slots, ten a
/// row, one route table takes.
pub const BULK_WALK_MIN: u64 = 4_096;
pub const BULK_WALK_MAX: u64 = 40_960;
/// The smallest `BLOOMERY_BULK_ROUTE`, a run of a ubatch's card route; the largest is the widest walk.
pub const BULK_ROUTE_MIN: u64 = 2_048;
pub const BULK_ROUTE_MAX: u64 = BULK_WALK_MAX;
/// The largest `BLOOMERY_QWEN35_TILE`: the rows of the widest pass (`gpu::model::MAX_PASS_ROWS`).
pub const QWEN35_TILE_MAX: u64 = 8;
/// The largest `BLOOMERY_RESEAT`: past an answer's length a move pays for itself on any difference.
pub const RESEAT_MAX: u64 = 4_096;

/// `BLOOMERY_PREFILL_BULK` unset: the most positions a pass holds. A pass
/// borrows its rows for a call, so a load that never sees a long prompt keeps
/// its card experts.
pub const PREFILL_BULK_DEFAULT: usize = 16_384;

/// The largest `BLOOMERY_PREFILL_CUT`, and its default when unset: the
/// positions a V4.1 prompt pass carries at most, which is the host union's
/// column count and what the body's batch buffers are sized for.
pub const PREFILL_CUT_MAX: u64 = 512;

/// `BLOOMERY_LANE_PREFETCH` unset: the row's default, which the host
/// union holds in a binary that does not act on the lever
/// (`model::ops::lane_prefetch`).
pub const LANE_PREFETCH_DEFAULT: bool = false;

/// `BLOOMERY_HOST_LANES` unset: the row's default, which the host tier's row
/// dispatch holds in a binary that does not act on the lever
/// (`model::ops::Lanes::host_tier`).
pub const HOST_LANES_DEFAULT: HostLanes = HostLanes::Ccd;

/// The largest `BLOOMERY_GEN_SLOTS`: one row a slot in a pass of several
/// slots, which holds at most the pass's eight rows.
pub const GEN_SLOTS_MAX: u64 = 8;

/// The rounds that convert the levers still read in place.
const R03: &str = "[03]";
const V2FENCE: &str = "v2fence";
const SESSION: &str = "session";
const ISA_OWNER: &str = "isa-owner";
const Q4PAGE: &str = "q4page";
const CACHE046: &str = "cache046";
const BRIDGE: &str = "bridge";

const OPS: &str = "crates/model/src/ops.rs";
const METAL_STREAM: &str = "crates/metal/src/stream.rs";
const METAL_BREADCRUMB_STAYS: &str = "stays: the Metal crash breadcrumb";
const ATTN: &str = "crates/model/src/arch/deepseek2/attn.rs";
const HYBRID: &str = "crates/gpu/src/hybrid.rs";
const DECODE: &str = "crates/model/src/bin/bloomery-decode.rs";
const QDOT: &str = "crates/qdot/src/lib.rs";
const PAGE_HINT: &str = "crates/gpu/src/host/page_hint.rs";
const LAUNCHER: &str = "crates/gpu/src/model/launcher.rs";
const STEP_PORT: &str = "crates/gpu/src/host/step.rs";
const SEQSTATE: &str = "crates/runtime/src/seqstate.rs";
const CACHETAIL: &str = "crates/serve/src/cachetail.rs";

/// What an unset name that is no lever means.
const OWNERS: Unset = Unset::Means("its owner's default");

/// The row of a path: a name that is no lever and says where a file or a
/// directory is, owned by `script` under `tools/`, or by a harness.
const fn path(name: &'static str, script: Option<&'static str>, doc: &'static str) -> LeverSpec {
    LeverSpec {
        name,
        class: Class::P,
        kind: Kind::Path,
        default: OWNERS,
        doc,
        site: Site::Env { script },
    }
}

/// The row of a runner's or a harness's own variable: a name that is no
/// lever, owned by `script` under `tools/`, or by a harness.
const fn runner(name: &'static str, script: Option<&'static str>, doc: &'static str) -> LeverSpec {
    LeverSpec {
        name,
        class: Class::R,
        kind: Kind::Text,
        default: OWNERS,
        doc,
        site: Site::Env { script },
    }
}

/// Every name, in the order the tables print them: the parsed levers, the
/// ones still read in place, the retired names, the paths, the runners'
/// variables.
pub(crate) static REGISTRY: &[LeverSpec] = &[
    LeverSpec {
        name: THREADS,
        class: Class::C,
        kind: Kind::Count {
            min: 1,
            max: u64::MAX,
            trim: true,
        },
        default: Unset::Means("the physical core count"),
        doc: "Threads of the process-wide worker pool, the calling thread among them; 1 \
              runs every range inline and spawns nothing. Read when the pool is built.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: SPIN,
        class: Class::C,
        kind: Kind::Count {
            min: 0,
            max: u64::MAX,
            trim: true,
        },
        default: Unset::Is("20000"),
        doc: "Spin iterations a waiting pool thread makes before it parks. Read when the \
              pool is built.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PICK_JOBS,
        class: Class::C,
        kind: Kind::Count {
            min: 1,
            max: PICK_JOBS_MAX,
            trim: false,
        },
        default: Unset::Means("a quarter of the physical cores, 1 to 8"),
        doc: "`bloomery-serve --recommend`: the plan children (`--plan --json` runs of the server's \
              own binary, one per probed row) that run at once; 1 runs them one after another, as \
              the pick has always run them. A child costs about one core, and past a quarter of \
              the physical cores the children slow each other more than they overlap. Every \
              child reads the cards as the pick's own process read them once, so a value moves no \
              plan. Read when the pick starts.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: CED,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "V4.1: a prompt call runs each layer only at the positions a later reader \
              needs (the CED triangle, `body/ced.rs`), where the file allows it; `off` runs \
              every layer at every position, the same-binary arm. The `load` line prints \
              `ced=on` or `ced=off (<reason>)`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PREFILL,
        class: Class::M,
        kind: Kind::Words(&["batch", "steps"]),
        default: Unset::Is("batch"),
        doc: "V4.1: how a binary feeds a prompt, in batches (`body::prefill`) or one \
              decode step per id, the feed the batches are bit for bit equal to. The \
              `load` line prints `prefill=`. `bloomery-serve-qwen38`: `batch` is the \
              seat's `auto` path (passes below nine ids, ubatches from nine and for a \
              call that starts or ends on the 4,096-position checkpoint grid), and `steps` \
              one captured step per id (`prefill=step`); a prompt of nine ids or more \
              leaves other bits under the ubatch walk than under steps. Steps are \
              refused by name beside the MTP draft and a `BLOOMERY_RESIDENCY` word other \
              than `off` (unset resolves `off`). `generate_ergo`: `batch` is Ergo's prompt \
              pass (`gpu_ergo::pass`, 512-row units with the plan's prompt reserve), `steps` \
              one decode step per id; `--dump` and `--imatrix` always step.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PREFILL_GROUP,
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: PREFILL_GROUP_MAX,
            trim: false,
        },
        default: Unset::Is("2"),
        doc: "V4.1, GLM-5.3, GLM-5.4, Ling 3.3, MiMo-V2.6-Flash, MiniMax-M3 and Mistral Large 4: the batches a \
              prompt group runs layer by layer, each layer-batch's route enqueued ahead of \
              the previous one's host serve; 1 runs each batch alone, the same-binary arm, \
              and both write the same bits. The `load` line prints `group=`. GLM-5.3's plan \
              reserves the units a group of 2 holds (each about two stream buffers); a group \
              past 2 takes its further units out of the card's margin, refused by name past \
              its free bytes; the `prefill units` line prints what they took and what stayed \
              free. MiMo-V2.6-Flash's plan reserves none: every unit of its group, the \
              default's too, comes out of the card's margin and is refused by name past its \
              free bytes. MiniMax-M3's plan reserves the first unit's buffers; a group past 1 \
              takes its further units out of the card's margin. Mistral Large 4's, GLM-5.4's and Ling 3.3's plans \
              reserve the units, records and lists of the group asked, and a group past that \
              reserve is refused by name. GLM-5.4's unset group is 8, the walk of its bulk \
              prompt; where that is off (`BLOOMERY_BULK_PROMPT`, `BLOOMERY_RESIDENCY`, or a plan \
              whose card experts cannot lend it room) it is 1, and 2 under `BLOOMERY_XSTREAM=split`. \
              Ling 3.3's is 32 by the same rule, past what the lever takes. \
              GLM-5.3, MiMo-V2.6-Flash, MiniMax-M3, Mistral Large 4, GLM-5.4 and Ling 3.3 change it \
              between calls through `set_prefill_group`; V4.1 fixes it at load, so the row's \
              phase is `load` until every family carries a setter.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PREFILL_BULK,
        class: Class::A,
        kind: Kind::CountOr {
            min: 0,
            max: PREFILL_BULK_MAX,
            word: "off",
        },
        default: Unset::Means(
            "passes of up to 16,384 positions where the card's experts can lend a pass its room, \
             else the default groups, the reason printed at the load",
        ),
        doc: "V4.1: the most positions a bulk prompt pass holds, a multiple of 512 from 1024; \
              `off` or 0 runs none. A text prompt of 2048, 4096 or 8192 ids or more (one id \
              for each 50 MB of routed experts the card leaves to the host, the number printed at the \
              load; 2048 under a set lever, or its positions where they are fewer) runs layer by layer over all a pass's \
              batches: a layer's resident experts where they are, and its host experts split by \
              the rows that routed them, the hot ones copied over the link into card segments and \
              read there by the grouped GEMM over the pass's rows, the cold ones summed by the CPU \
              union meanwhile. A shorter call, and one with media, runs in the default groups. The \
              pass's room is the card experts' own slots, lent for the call and filled again at \
              its end, never more than half of a layer's; the residency machine then picks by the \
              call's last rows. Each call plans it anew: a K/V that grew past its floor holds some \
              of those slots, so a pass holds the lever's positions, a half of them, a quarter, \
              down to that least call, the most the slots left can lend, and with too few for the \
              least the call runs in the default groups; the call's line counts both. Unset, the \
              host's half of the pass (pinned staging, the unions' rows), which the plan counts in \
              the host's room, is made at the first call that needs it, and a load that cannot lend runs without the pass: \
              `BLOOMERY_RESIDENCY=off`, an expert tier card, a feed of one step an id, stacks of \
              other types. Set, that half is made at load, and refused by name are the same loads, \
              a value that is no multiple of 512, and one whose room the experts cannot lend; with \
              the residency off the pass keeps a buffer of its own that the plan takes from the \
              card's experts. A copy that fails inside a pass fails that call alone; a give-back \
              that fails refuses every later step and call until the model is loaded again. The \
              logits are the default groups' up to the order of the experts' sums and the card's \
              dot products.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PREFILL_CUT,
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: PREFILL_CUT_MAX,
            trim: false,
        },
        default: Unset::Is("512"),
        doc: "V4.1 `generate_ds41`: the positions a prompt pass carries at most; a call of `n` \
              positions runs `ceil(n / cut)` passes of near-equal size, so a call of 512 under \
              256 is two passes of 256. The group pipeline (`BLOOMERY_PREFILL_GROUP`) overlaps \
              one pass's host serve with the next pass's card route, so a call that is one pass \
              overlaps nothing; cutting it into passes gives the pipeline something to \
              overlap, at the cost of reading each host expert once a pass. Unset is one pass \
              up to 512 positions, the most a pass holds; a value above 512 or 0 is refused by \
              name. `1` runs a pass a position, is no use and is accepted. The cut moves no \
              bits: the prefill gate holds a call to the decode steps' bits under 256 as under \
              the default. The `load` line prints `cut=`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ENGRAM_HELPER,
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "V4.1 `StepRows`: a helper thread reads a step's engram rows while the step \
              thread reads its embedding row; `0` has the step thread read them itself.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: STEP_STATS,
        class: Class::D,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "`generate_ds41`: a `stat step` line per generated step and a `stat summary` \
              (host-tier counters, page faults, free device bytes, engram row timings), \
              the card's time per layer-batch in `stat prefill split`, and the prompt \
              call's queue entries as each site enqueued them, per batch (`stat prefill \
              front`) and per layer-batch (`stat prefill lb`); `gate_deepseek41_prefill`: \
              that split line per case; `generate_qwen3moe` on a qwen4exp file: the \
              ubatch walk's `stat prompt split` and its per layer-batch `stat \
              prompt lb`; the qwen3 seat of `bloomery-serve`: a `slots round` record \
              a round of several slots (its command, rows, the passes the seat ran \
              them as, the slots it serves); the qwen38 seat of `bloomery-serve`: that \
              record, and a `stat round` record a drafted round of one slot (each draft, \
              the verify and the gaps between them on the card, and the engine thread's \
              part of each); the flint seat of `bloomery-serve` \
              (Flint's files and K-EXAONE's): a `stat step` record per pass it runs \
              (wall, host leg and slots, the expert tier's layers, picks and wait, a \
              node link's request-to-answer wall, the NVMe tier's fills, faults), a \
              `stat summary` over the passes since the last one where the next prompt \
              call begins and at the close, and the `slots round` record a round of \
              several slots. Off, nothing is read.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: "BLOOMERY_KLD_FILE",
        class: Class::C,
        kind: Kind::Path,
        default: Unset::Means("the only path"),
        doc: "Was a KLD base file the KLD gate judged instead of its set's.",
        site: Site::Retired {
            why: "V4.1's real-file KLD sets retired with its real-file ik sets; the gate judges its \
                  fixture sets only",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_HOT_LIST",
        class: Class::C,
        kind: Kind::Path,
        default: Unset::Means("the only path"),
        doc: "Was a placement file that ranked each routed layer's card experts by router \
              frequency, learned from the test corpora, in place of the id prefix.",
        site: Site::Retired {
            why: "each routed layer's card keeps the id prefix `[0, n_l)` and adaptive residency \
                  (`BLOOMERY_RESIDENCY`) moves experts at run time; a list learned from the test \
                  corpora ranked them in-sample",
            left: &[],
        },
    },
    LeverSpec {
        name: CARD_BUDGET,
        class: Class::C,
        kind: Kind::CardBytes,
        default: Unset::Means(
            "each card's own usable bytes, or on a unified pool the budget that leaves the NVMe \
             tier's floor",
        ),
        doc: "Placement: a card of a plan plans with `min(usable, budget)` usable bytes, so a \
              large card stands in for a smaller one. One value is every card's budget; \
              `CUDA0=38G,CUDA1=20G` gives each card named its own, by the CUDA ordinal \
              `--list-devices` prints, and a card it does not name plans with its own usable \
              bytes. `CUDA0=3x,CUDA1=1x` gives each card named a share instead: the plan \
              holds the routed experts on the cards in that proportion, as many as the tightest \
              card's room lets it, and the host tier the rest, each card's budget its floor \
              (dense tensors, cache, context, scratch, reserves, margin) and its share; a list \
              is all bytes or all shares. The cards are still `--place`'s (unset: the common \
              rule's), each planned on its budget. Refused by name: an entry that is no \
              `CUDA<N>=<bytes>` or `CUDA<N>=<n>x`, a card named twice, a card the census does \
              not list, a list on a plan whose card came from no census or a tier node's, a \
              budget below a card's floor (with each term), and shares on a plan that places no \
              routed expert on a card, that name none of its cards, or whose named cards cannot \
              hold their floor. `M` and `G` are binary units. The `plan` line prints \
              `card_budget=` in the bytes the plan resolved.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: CARD_MARGIN,
        class: Class::C,
        kind: Kind::CardBytes,
        default: Unset::Means("each card's own margin, 1 GiB on this workstation's plans"),
        doc: "Placement: the bytes a card of a plan keeps free past its context and scratch, \
              which the expert rule never plans into (llama-server's `-fitt`). One value is \
              every card's margin; `CUDA0=1G,CUDA1=2G` gives each card named its own, by the \
              CUDA ordinal `--list-devices` prints, and a card it does not name keeps its own. \
              It replaces the plan's margin and is not a budget: the card's usable bytes stay \
              the budget's. Read where a `--place` is resolved against the census, so every \
              binary acts on it. Refused by name: an entry that is no `CUDA<N>=<bytes>`, a \
              card named twice, a card the census does not list, shares (`<n>x`), a list on a \
              plan whose tier cards are another node's, and a margin that leaves a card no \
              usable byte. `M` and `G` are binary units.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: CARD_EXPERTS_CAP,
        class: Class::C,
        kind: Kind::Count {
            min: 1,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Means(
            "no cap: the card budget alone decides how many experts a card holds",
        ),
        doc: "Placement: the most routed experts a plan's cards hold, all cards together, \
              `BLOOMERY_CARD_EXPERTS_CAP=<n>`. The expert rule hands one expert at a time to the \
              layer with the fewest, the first on a tie, and stops at `n` even where the budget \
              holds more; since the rule's per-layer counts follow from its total, `n` names \
              each layer's id prefix too, so a load at any budget that holds `n` holds the same \
              experts (a static twin of an elastic load and its fill is one use). It caps and \
              never widens: a plan whose cards hold fewer than `n` (the budget, the free \
              reading or the model's experts stop the rule first, or the plan places no routed \
              expert on a card) is refused by name with the count it holds, as is a cap beside \
              explicit node-owned id ranges. A binary whose planner does not take it refuses \
              it by name. The `plan` line prints `card_experts_cap=` when it is set.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NL_WEIGHTS,
        class: Class::C,
        kind: Kind::Ramp {
            places: NL_WEIGHTS_PLACES,
            min: NL_WEIGHTS_MIN,
            max: NL_WEIGHTS_MAX,
        },
        default: Unset::Means("uniform: every eligible layer takes the same weight"),
        doc: "Placement: linear per-layer weights `lo:hi` (e.g. `0.4:1.6`) for the expert spread \
              rule across each card's eligible routed layers, first eligible layer at `lo` to last \
              at `hi`. At each step the spread adds one expert to the eligible layer with the \
              lowest `total / weight` (ascending layer order on a tie) so late layers whose \
              host-leg wait is heavier can hold more resident experts than early layers within \
              the same card byte budget. A 0-KL placement lever: routing, weights and math are \
              unchanged. Unset: uniform weights (legacy spread).",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: EXPERT_RANK,
        class: Class::C,
        kind: Kind::Path,
        default: Unset::Means(
            "id order: the stage card keeps each layer's id prefix and each expert tier the ids \
             after it (generate_mistral5 on the Mistral 5 Nano: the family's shipped rank, \
             `--id-order` for the id order)",
        ),
        doc: "Placement: a router-rank file (`tools/ref/router-rank.py rank`): each routed \
              layer's experts, every id once, hottest first. The stage card's prefix becomes \
              the layer's hottest `n_l` ids and each expert tier's block the layer's coldest \
              ids (tier 0 the coldest `own` ids, the next tier the next-coldest block), the \
              host the middle; the NVMe expert tier, paging what the host cannot hold, takes \
              each layer's coldest host ids (else their id tail). Adaptive residency \
              (`BLOOMERY_RESIDENCY`) still moves experts \
              between the stage card and the host from there. The counts per layer are the \
              plan's, unchanged. The `plan` record names the file (`expert_rank=`) and the \
              paged pick (`nvme=coldest` or `nvme=id-tail`). Refused \
              by name: a file that cannot be read or is not a rank (no final newline, a layer \
              or an id twice, an id past `n_expert`, a layer with other than `n_expert` ids), \
              a rank whose layers or `n_expert` differ from the model's routed layers, a plan \
              that places no routed expert on a card, and explicit node-owned id ranges \
              (`placement::nodes`), which keep their id blocks.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: HOST_ROOM,
        class: Class::C,
        kind: Kind::Bytes,
        default: Unset::Means("the host's available bytes, read from this machine"),
        doc: "Placement: the host's room in bytes (`M` and `G` binary units), read as given \
              instead of from `/proc/meminfo` and the cgroup limits — an emulation of a \
              smaller host and an override of what is free now. A plan takes the room as \
              given, past what the machine has too (planning another host's room is a use; \
              the plan's lines call such a room given above this machine's capacity); a run \
              that loads refuses a room past the machine's capacity, its total memory \
              (`MemTotal`, `hw.memsize`) or the smallest cgroup v2 `memory.max` above the \
              process, naming the value, that figure and where each came from. It reaches \
              every reader of the host's available bytes: the placed loads' host-need check, \
              the residency rules' room and the plans' tiers, where the routed experts a room \
              cannot hold are planned on the NVMe tier; a room under that tier's floor is \
              refused with the room, the floor and the need. The MiMo plan reads it too and serves no NVMe expert tier, \
              so it refuses a room that cannot hold its host experts, naming the room and \
              the need, and its default context is the card's deepest, the floor where the \
              room cannot hold that one. On a device that allocates from host memory it is \
              also the device's free bytes, which the census and the load-time allocation \
              fits read.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NVTIER_BYTES,
        class: Class::C,
        kind: Kind::Bytes,
        default: Unset::Means(
            "the split dial's default: the largest arena the room leaves above the NVMe tier's \
             floor when the room must move over half the host leg's bytes, else no arena (R1's \
             split)",
        ),
        doc: "Placement: the RAM arena the NVMe expert tier fills for the routed experts a \
              room cannot hold, in bytes (`M` and `G` binary units). The arena's bytes come out \
              of the host segments — the split leaves the room less them — and a value that \
              pushes the host segments under the tier's floor is refused by name with the room, \
              the floor and the value. A room the plan's host need already holds plans no \
              arena. Read where the plan is made, beside `BLOOMERY_HOST_ROOM`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NVTIER_READ,
        class: Class::C,
        kind: Kind::Words(&["direct", "buffered"]),
        default: Unset::Is("direct"),
        doc: "The NVMe expert tier's reads: `direct` opens the shards with `O_DIRECT` and \
              proves the mount with one probe read at load — a filesystem without direct IO \
              (a Windows mount under WSL2) is refused by name; `buffered` opts into reads the \
              page cache serves, exact at the same bytes and counted by the tier's stats as \
              buffered — the fallback the probe's refusal names, not a preference. Read where \
              the tier is built.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NVTIER_MEM,
        class: Class::A,
        kind: Kind::Words(&["auto", "anon", "pinned"]),
        default: Unset::Is("auto"),
        doc: "The memory the NVMe expert tier's RAM arena is: `anon` an anonymous mapping, whose \
              slots a landing gives back to the kernel; `pinned` one `cuMemHostAlloc` the card \
              maps, priced at load and never given back, write-combined on an integrated device \
              alone (a discrete card's CPU reads write-combined pages uncached); a step's ids in \
              its slots are read on the card by the step port's card leg where the family \
              attaches it (GLM-5.3-Flash with no residency machine), which quantizes the \
              activation as q8_1 and sums in its own order, and by the host leg as `anon`'s are \
              elsewhere (a prompt's batch, every other load); `auto` is `pinned` on an \
              integrated device and `anon` on a card with its own memory. `anon` and `pinned` are \
              the same-binary arms. Read where the tier is built.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NVTIER_EVICT,
        class: Class::A,
        kind: Kind::Words(&["tick", "heat"]),
        default: Unset::Is("tick"),
        doc: "Which filled slot of the NVMe expert tier's RAM arena a miss takes once no slot is \
              free. Both words take a prompt's transients first, oldest first. `tick` then takes \
              the least recently used hot slot. `heat` takes the hot slot whose expert has the \
              least decayed routing count, the least recently used among equal counts: the \
              tier counts per layer and expert the columns that route it, the prompt's at its \
              union call and a step's at its claim, halved every 32 columns the layer serves. \
              The two words read and compute the same bytes, so a token is the same under \
              either; only the fills differ. `tick` and `heat` are the same-binary arms. Read \
              where the tier is built.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: TIER_LINK,
        class: Class::M,
        kind: Kind::Words(&["shared", "loopback", "rdma", "tcp"]),
        default: Unset::Is("shared"),
        doc: "How the expert tier cards' page crosses between the stage card and the tier \
              cards. `shared` is one host-mapped page every card reaches. `loopback` gives the \
              tier cards a page of their own and a host pump thread that carries each go and \
              done between the two pages as a generation, with the bytes it publishes; the \
              cards' operations, graphs and bits are the shared page's. It checks the relay on \
              one machine (`weekly-gpu-ds41-lost` runs the V4.1 tier gate over it). `rdma` is \
              the loopback's two pages, each held by its own end with its own pump thread and \
              queue pair, the posts sent as RDMA writes between two queue pairs on the \
              machine's first RoCE v2 port for local tiers, or on the control socket's local \
              IPv4 RoCE port for node tiers. It needs `libibverbs.so.1` and an active RoCE port. \
              `tcp` is the loopback's two pages, each held by its own end with its own pump \
              thread, the posts sent as framed writes over one TCP stream between the two ends \
              and landed by a receiver thread on each, with an ack for each post; local tiers \
              meet on the loopback address, a node's tier on the control channel's. It needs no \
              NIC beyond TCP. \
              Each pump spins on one core while the load lives. Read where the host tier takes \
              its tier cards.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: TIER_NODES,
        class: Class::C,
        kind: Kind::Addrs,
        default: Unset::Means("every expert tier card is a card of the loading process"),
        doc: "Where a placed load's expert tiers run: the address of each tier's node, in the \
              plan's tier order, one a tier, where a `tier_server` process serves that tier's \
              card over its control channel. A loopback node can map the stage's file under \
              `/dev/shm`. A private or 198.18.0.0/15 IPv4 node off this host requires `BLOOMERY_TIER_LINK=rdma` \
              or `tcp`: each process holds its own page and exchanges its endpoint on the channel \
              (over `tcp`, the stage's listener on the channel's local address, which the node \
              dials). The \
              channel has no authentication and belongs on a trusted network. The plan takes \
              each tier card from its node's census. \
              Qwen3.8's, Kimi K3's, Muse Spark's, V4.1's, GLM's, Solar-Open2's, Flint's \
              (K-EXAONE-2.0's too) and Mistral Large 4's loads open a tier on a node, which \
              `tier_server` serves when built with that family's feature. \
              Read where a load takes its tier cards.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: TP_NODES,
        class: Class::C,
        kind: Kind::Addrs,
        default: Unset::Means("a `--place tp` run is refused: it has no other rank"),
        doc: "The nodes of a tensor-parallel run (`--place tp`) past this process, which is rank 0: \
              the address of each other rank's node, in rank order, where a `tier_server` \
              process answers that node's census over its control channel. Each rank plans \
              against its own node's pool. A private or 198.18.0.0/15 IPv4 node off this host \
              requires `BLOOMERY_TIER_LINK=rdma`, and `BLOOMERY_TIER_NODES` is not set beside \
              it. GLM-5.3-Flash's `--place tp --plan` reads it. Read where a load takes its \
              placement.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: LINK_PUMP,
        class: Class::A,
        kind: Kind::Words(&["pin", "float"]),
        default: Unset::Is("float"),
        doc: "Where the pump thread of a node tier link runs (`BLOOMERY_TIER_NODES` with \
              `BLOOMERY_TIER_LINK=rdma` or `tcp`; a load with no such link has nothing to place). \
              The pump spins on one logical cpu while the load lives, so on a cpu that shares a \
              core with a worker-pool thread it can slow that thread, and the pool's barrier waits \
              for it. `float` (the default): the worker pool is the one a load with no node link \
              has (`BLOOMERY_THREADS`, else every physical core the cpu mask holds) and the pump \
              floats over the process's cpus. `pin`, the opt-in: the worker pool is \
              planned one physical core smaller than the process's cpu mask holds and the pump is \
              pinned to the core it leaves (that core's cpu and its SMT sibling); with \
              `BLOOMERY_THREADS` set the pool keeps that count and the pump is pinned to a core \
              outside it when the cpu mask has one, else it floats. Measured, K-EXAONE IQ2_XXS, \
              RTX 5090 + one node over RDMA, tg tok/s @ n=127, prompt 4096, third request of a \
              server: float 14.58, pin 14.80, +1.5 % (95 % −1.0..+4.0), 4 paired rounds \
              (docs/cards/pumppin-ab2.card); first requests of a fresh server +5.2 % (95 % \
              +0.7..+9.6) [derived from 8 pairs over two sittings]. Only the pump's place and \
              the pool's size differ, so a token is the same under either. The load prints one \
              `link pump=` line naming where the pump sits and why (`why=link-pump-default-float` \
              with the lever unset); a pin the kernel refuses, a cpu mask of one core and a \
              `BLOOMERY_THREADS` that takes every core each float and the line says so. Read where \
              the worker pool is planned and where a node link's pump starts \
              (`bloomery_levers::link_pump`), below every binary's `main`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: WORD_OPS,
        class: Class::A,
        kind: Kind::Words(&["auto", "memop", "kernel"]),
        default: Unset::Is("auto"),
        doc: "How a card adds to the counting words of the host tier's and the expert tiers' \
              pages (a go, a take-back, a done): `memop` by the driver's atomic-reduction stream \
              memory operation, inside the batch of waits, writes and barriers around it; \
              `kernel` by a one-thread kernel of system-scope adds launched in the batch's place, \
              the waits, writes and barriers staying memory operations. `auto` asks the driver \
              once where a card's words are opened: one atomic-reduction memory operation on a \
              scratch word, `kernel` when the driver refuses it as an invalid value, `memop` when \
              it runs, and any other answer refused by name. The two words give the same bits; \
              a go or a wait is one graph node more on `kernel`. `memop` and `kernel` are the \
              same-binary arms. Read where the host tier's boundary and each tier card open.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: OVERLAP,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "Whether a captured graph's kernels that ask for their weights before they wait are set up before the \
              kernel ahead of them has ended (`crates/gpu/src/overlap.rs` names them): `on` makes the edge into one \
              programmatic where it is its only edge and comes from a kernel, on a build for sm_90 or later; `off` \
              keeps the edges as captured, the same-binary arm. Both write the same bits. Read once, where the first \
              graph is captured.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: HC_AHEAD,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Means(
            "`on` on a card with its own memory in a build for sm_90 or later, else `off`",
        ),
        doc: "Whether a Qwen3.8 or Qwen4 hyper-connection mix over 2 to 8 rows whose down and up are BF16, or on the narrow \
              arm Q8_0, runs the launches that have their weights on their way before the launch ahead of them has ended \
              (`crates/gpu/src/hc_gated/ahead.rs`, `hc_narrow.rs`): `on` is those; `off` the ones that start \
              behind their norm, the same-binary arm. Both write the same bits. A build for an arch below sm_90, where no \
              launch can start before the one ahead of it has ended, always runs `off` and refuses `on` by name when the \
              mix's kernels are loaded, where this is read. BLOOMERY_OVERLAP=off leaves the launches of `on` in place and \
              takes the overlap away: each starts once the one ahead of it has ended. A mix of one row, one of F32-read \
              Q8_0 matrices and a prompt's ubatches run the same launches either way.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: BEHIND,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("off"),
        doc: "Whether, in a captured graph, a routed experts' product of more blocks than the card holds takes the least \
              priority where another path runs beside it (`crates/gpu/src/behind.rs`): `on` lets the other path's \
              launches have the next free slots, `off` places the blocks in launch order, the same-binary arm. Both \
              write the same bits. Read once, where the first graph is captured.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: COLS8,
        class: Class::A,
        kind: Kind::Words(&["on", "off", "none"]),
        default: Unset::Is("on"),
        doc: "Whether a dense product of Q4_K, Q5_K, Q6_K, Q2_K, Q2_0 or a raw i-quant over 5 to 8 rows, a site's own or a \
              one-expert head's, reads the rows side by side, as it does at 2 to 4, IQ2_XS at 3 and 4 \
              (`crates/gpu/src/cols4.rs`): `on` is \
              the entries over two banks of four rows, a warp walking one matrix row or two by the matrix's rows and the \
              card's multiprocessors; `off` the entries that read a row after another, the same-binary arm. Both write \
              the same bits. `none` reads a row after another at 2 to 4 rows too, the same bits, but for a \
              whole-card Qwen3.5-family load's dense blocks, whose rows then go to the BF16 tile from the count \
              `BLOOMERY_QWEN35_TILE` says and not from 5: the same-binary arm of that choice. An integrated device runs \
              as under `none` either way. Read where a card's context is opened.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: KV_BESIDE,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("off"),
        doc: "Whether a verify of 2 to 16 rows runs an attention layer's Q8_0 k and v in the launch of its low-bit q (the \
              Glimmer seat's published low-bit files; `crates/gpu/src/raw_a16.rs`): `on` is one launch for the three, \
              `off` one each. Both write the same bits. A layer whose q is NVFP4, Q4_K or Q8_0, or whose k or v is not \
              Q8_0, runs the same launches either way. Read where an attention scratch is built.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PROMPT_ATTENTION,
        class: Class::A,
        kind: Kind::Words(&["segments", "rows"]),
        default: Unset::Is(PROMPT_ATTENTION_UNSET),
        doc: "How a Hy4 prompt chunk's latent attention runs on the card. `segments` is the decode step's own launches: \
              each query row's keys cut into 64-key segments, a softmax a segment, the segments merged. `rows` is one \
              launch over whole key rows with both products on the tensor cores (`crates/gpu/src/flash_chunk.rs`), \
              the faster one. Both compute the same sums over the same rows in f32, added in another order, so the \
              logits differ by rounding and a greedy token may. `docs/serving.md` gives what each costs. The decode \
              step, a draft's verify and every other family take no part. The pass's plan counts the buffers of the \
              word that runs. Read where the pass's shape is picked.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PROMPT_LAST,
        class: Class::A,
        kind: Kind::Words(&["pass", "step"]),
        default: Unset::Is(PROMPT_LAST_UNSET),
        doc: "Where the last id of a Hy4 prompt runs. `pass` makes it the last row of the prompt pass, which saves \
              one decode step a request. `step` runs it as a decode step after the pass. The pass's kernels round \
              otherwise than the step's, so the logits differ by rounding and a greedy token may. A later request \
              keeps the same ids of the prompt under both words. `docs/serving.md` gives what each costs. Read where \
              the pass's shape is picked.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PIN_MAIN,
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "A binary that owns its main thread pins it to the pool's dispatcher cpu slot; `0` \
              leaves it floating. The same lever pins the `engine` thread a seat of \
              `bloomery-serve` opens on, the thread its step and pass call the pool from (a host \
              leg's step, a pass over the host tier) and its load's reads too: every seat but the \
              host, the decide and the raon1 ones. A seat's `load` line prints the ask and the outcome \
              (`pin_main`, `pinned`).",
        site: Site::Parsed {
            left: &[
                InPlace {
                    file: DECODE,
                    round: V2FENCE,
                },
                InPlace {
                    file: "crates/model/src/bin/bench_v41_host.rs",
                    round: R03,
                },
            ],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: DRAFT,
        class: Class::M,
        kind: Kind::Words(&["lookup", "recall", "dspark", "mtp", "off"]),
        default: Unset::Means(
            "the plain path, one token a step; `generate_qwen3moe` on a qwen4exp file and \
             `bloomery-serve-qwen38` under `--place a`: `mtp` when the MTP draft file is there \
             (on the server, on one slot), else the plain path with a `load draft=off` record \
             naming why; the GLM seat of \
             `bloomery-serve`: `mtp` under `--place a` or `bp` on a file of one next-token layer, else the \
             plain path, with a `draft unset` record naming why (`bloomery_levers::glm_unset`); \
             the Inkling 2 seat of `bloomery-serve`: the DSpark draft where its folder is found, \
             else `recall`, on the whole-card load whose plan holds the draft beside the \
             context, else the plain path, the `draft rule` record naming which and why; \
             `generate_mistral5` on a `--placed` Mistral 5 Nano folder: `mtp` at \
             `DEFAULT_DRAFT_DEPTH` drafts a window where the folder's draft file is found \
             (`$BLOOMERY_DATA/derived/<folder name>.draft.gguf`, `--write-draft`), else the \
             plain path, a `draft:` line naming why; the Flint seat of `bloomery-serve` on an exaone-moe file: `mtp` on one slot where \
             the file has the MTP layer, else the plain path, a `draft unset` record naming why \
             (the plain path on a `flint` file); the Hy4 seat of `bloomery-serve`: the DFly2.1 \
             draft found beside a Hy4.1-flash file on one slot, else the plain path, a `draft unset` \
             record naming why where one was found and not used; the Mistral 5 seat of `bloomery-serve`: \
             the plain path (the seat drafts only under `mtp`: its saved state does not carry \
             the draft's store); `mtp` at `DEFAULT_DRAFT_DEPTH` drafts a window on one slot where the model's \
             next-token block is found (`bloomery_gpu_mistral5::body::walk::draft_source`), with \
             a `load draft=mtp` record, else the plain path; the Glimmer seat of `bloomery-serve`: the \
             DFlash2 draft found beside a GGUF file, on one slot beside a trunk the card holds whole, \
             else the plain path, a `draft unset` record naming why where one was found and not used; \
             the V4.1 seat of `bloomery-serve`: the DSpark draft found beside the model file, on one \
             slot with no image encoder, else the plain path, a `draft unset` or `draft yield` record \
             naming why",
        ),
        doc: "`generate_ds41` and `bloomery-serve-ds41`: `lookup` serves an n-gram lookup \
              draft, `dspark` the DSpark draft (`$BLOOMERY_DSPARK_MODEL`, else the one beside the \
              model file), through the skewed \
              two-row pass, `off` the plain path; the Mistral Large 4 seat of `bloomery-serve`: `lookup` serves the \
              n-gram lookup draft, one context a resident slot, and `dspark` the DSpark draft \
              (`$BLOOMERY_DSPARK_MODEL`, the file whose `target_layers` the target taps) on \
              one slot, each through the body's two-row verify pass, the DSpark draft's bytes \
              reserved on its card by the plan before the context is fitted; the Hy4 seat of `bloomery-serve`: \
              `lookup` serves the n-gram lookup draft on one slot, and `dspark`, or unset, the DFly2.1 block draft \
              found beside a Hy4.1-flash file, on one slot (`--draft-model` names it; `off` leaves it out, `lookup` beside the flag is refused by name); the qwen3 seat of `bloomery-serve` on a \
              qwen35moe or qwen35 file: `dspark` serves the HF DSpark draft \
              (`$BLOOMERY_DSPARK_MODEL`) on a whole-card load of one slot, and `lookup` serves \
              the n-gram lookup draft on the same whole-card verifying load, one context a \
              slot, while `dspark` on a qwen3moe file and on a placed load, `lookup` on a \
              qwen3moe file and on a placed load, and several slots under `dspark` are refused \
              by name, and the seat (not the CLI) takes `off` as the plain path; on the same \
              seat `mtp` serves the file's own next-token layer (`blk.N`, `N` the trunk's layer \
              count: full attention with the trunk's shapes and the trunk's feed-forward kind, \
              the routed experts and shared expert of a qwen35moe file or the dense block of a \
              qwen35 one), its chain proposing up to three ids (the layer's own rows after the \
              first), through a window of up to four rows on a whole-card load of one slot, \
              refused by name beside media, a placed load, several slots, a store too short for \
              one window and a file with no usable layer (stripped, absent, unshaped, a dense \
              tail with no feed-forward tensor, or a tail the reader refuses by tensor), never \
              served plain \
              with a record; unset drafts it under the same conditions (`--place a`, no route \
              trace, one slot, a window that fits `--ctx`) and runs the plain path otherwise, \
              the `load draft=off (<why>)` record naming why, and yields to the context as the \
              Qwen3.8 and GLM seats' unset drafts do (a `draft yield` record where the plain \
              load serves twice the positions or more); a whole-fit verdict, a dense file's and \
              a routed one's, counts the layer's card bytes as a reserve where the draft will \
              open, so its default context is the one the load opens with the layer; \
              `generate_qwen3moe` on a \
              qwen35moe file: `dspark` serves the HF DSpark draft (`$BLOOMERY_DSPARK_MODEL`) \
              on a whole-card load of one slot, while `lookup`, `dspark` on a qwen3moe file and \
              on a placed load, and several slots under it, are refused by name, and the seat \
              (not the CLI) takes `off` as the plain path; `generate_qwen3moe` and \
              `bloomery-serve-qwen38` on a qwen4exp \
              file: `mtp` serves the file's MTP draft (`BLOOMERY_MTP_DRAFT`, else the shared \
              draft file beside the target, its head reduced under `BLOOMERY_MTP_HEAD_ROWS`) \
              through a four-row window; `generate_glm5next` and the GLM seat of `bloomery-serve` on a \
              glm5next file: `mtp` serves the target file's NextN layer as the MTP draft through a \
              two-row window, and `lookup` and `dspark` are refused by name; the greedy ids are the \
              plain run's. A server drafts a request that samples or bans an id on a seat that \
              drafts sampled requests (the Qwen3.8 and GLM seats), alone or beside other busy \
              slots, each kept id its draw from its verified row, and serves it through plain \
              steps otherwise, each step's logits row the target's. `off` is the plain path on a \
              qwen4exp file, the same-binary arm of the unset draft. Unset in \
              `generate_qwen3moe` on a qwen4exp file follows the placement \
              (`bloomery_levers::draft38_unset`): under `--place a` the MTP draft runs when a \
              regular file is where it would be opened (`BLOOMERY_MTP_DRAFT`, else the shared \
              draft beside the target, else the family's path); the plain path runs under \
              `--place gate`, beside `--logits` or `BLOOMERY_ROUTE_TRACE`, with no file there, \
              and when an arm's last four-row window would pass `--ctx` (depth + n + 2 \
              positions) — each printed as a `load draft=off (<why>)` record after the `load` \
              line (`no file at <path>[, <path>…]`, every place the pick looked), never a refusal; with the file \
              there, a target whose `token_embd` or `output` is not Q8_0, the format the draft \
              reads them in, is refused by name before the load. \
              `bloomery-serve-qwen38` follows the same rule, its conditions the seat's: under \
              `--place a` the draft when its file is there; the plain path under `--place gate`, \
              with no file there, with stores too short for one window (`--ctx-size` under \
              5: the server takes a window only while its rows fit), and when the target's \
              `token_embd` or `output` is not Q8_0, the format the draft reads them in (a set \
              `mtp` is refused there by name before the load), with the same record; it \
              has no `--logits` (a request that reads the logits row reads each kept row of \
              its pass) and takes \
              no route trace. The GLM seat of `bloomery-serve` takes `mtp` and `off`; unset \
              (`bloomery_levers::glm_unset`, a `draft unset` record before the plan) it drafts \
              under `--place a` or `bp` on a file of one next-token layer, and runs the plain path under \
              `--place gate`, on any other file and with stores too short for one window (`--ctx` \
              under 3), never a refusal. Drafting, the load carries the NextN layer as \
              `generate_glm5next`'s does, prints a `load draft=mtp` record after the `load` line, \
              and `/props`' `engine.draft` names it; the plain path prints `load draft=off \
              (<why>)`; `mtp` set is refused by name with stores too short for one window. The \
              raon1 seat of `bloomery-serve` takes `dspark` and `off`: `dspark` serves the DFlash2 \
              draft (`$BLOOMERY_DSPARK_MODEL`, else the Q8_0 file of the draft's fixed name \
              beside the target) and drafts every greedy request, the draft's file missing refused by name before the \
              plan; `off` is the plain path; unset opens the draft when its file is there and \
              drafts a request whose prompt call leaves the model inside its think span (the \
              template's thinking-on prompt) while the draft has followed the slot since its \
              reset, each other request running plain steps with no draft work, and runs the \
              plain path when no file is there or the vocabulary holds no think tags; the \
              `draft rule` record before the plan names which and why; `lookup` and `mtp` are \
              refused by name. The Flint seat of `bloomery-serve` on an exaone-moe file takes `mtp` \
              and `off`: `mtp` serves the target file's MTP layer (`nextn`, the file's last \
              layer) as the draft through a two-row window on one slot (`--parallel 1`), refused \
              by name on a file with no MTP layer and beside several slots, its card bytes \
              reserved by the plan before the context is fitted, a `load draft=mtp` record after \
              the `load` line; the greedy ids are the plain run's on the same routed experts on \
              the card: the draft's bytes come out of the expert budget, so the drafted \
              load's `plan` line holds fewer card experts than the plain load's (its \
              `card_experts=`), an expert that moves between the card and the host runs in the \
              other tier's kernel and joins in the other order, and a drafted run's ids part \
              from the plain run's at a near tie; the \
              plain run planned on the budget less the draft's bytes (`BLOOMERY_CARD_BUDGET`) \
              holds the same experts and its ids are the drafted run's. Unset on an exaone-moe \
              file is `mtp` on one slot where the file has the layer; a file without one, \
              `--parallel` above 1 or `auto`, or a plan the draft's reserve leaves short runs \
              the plain path, a `draft unset` record naming why; unset on a `flint` file, and \
              `off`, are the plain path. `recall` serves the recall draft behind the same width chooser: the \
              ids that followed the longest earlier match of the context's tail, as many as the \
              body's verify takes rows less one (7 on an 8-row body), one context a slot, a \
              round of several slots running one slot's pass at a time; the qwen3 seat of \
              `bloomery-serve` on the same whole-card verifying load `lookup` takes, and the \
              Inkling 2 seat's whole-card load, serve it, and the \
              greedy ids are the plain run's. The Inkling 2 seat takes `lookup`, `recall`, \
              `dspark` and `off`; unset serves the DSpark draft where the folder is found as \
              `dspark` finds it and the plan holds it, the recall draft where it is not (it \
              reads no file and sets no bytes aside), and the plain path on a load that is \
              not the whole-card one or a plan with no room for a draft beside the context, \
              each miss named in the `draft rule` record's why; a found checkpoint folder that \
              does not open is refused, as under a set word. `generate_mistral5` on the Mistral \
              5 Nano takes `mtp` and `off`: `mtp` serves the folder's next-token block \
              (`blk.40`, from `--draft-file`, else the derived draft file) through a verify of \
              `K + 1` rows, `--draft-mtp K` naming the drafts a window (`DEFAULT_DRAFT_DEPTH` \
              otherwise), refused by name with no draft file; the greedy ids are the plain run's \
              on the same plan, and the drafted plan holds fewer card experts (the block's bytes \
              come out of the budget), so its ids can part from a plain run's at a near tie; \
              `off` is the plain path. Unset yields to `--probe-host-*`, `--prompt-stats`, \
              `--draft-check` and `BLOOMERY_STEP_STATS`, which read the plain steps. The \
              Mistral 5 seat of `bloomery-serve` takes `mtp` and `off` the same way on one slot \
              (`--parallel 1`), refused by name with no block found: greedy requests pass windows \
              whose ids are the plain ones on the same plan, a request that reads its rows \
              (sampling, `logprobs`, `logit_bias`, `ignore_eos`) or follows a constraint runs \
              plain steps (`/props` `engine.draft.sampled` false, `timings.draft_off`), a window \
              keeps no row past the turn's end id, a bounded answer's last ids are stepped, and a \
              window's rows past an answer a stop string ended are taken back when the next \
              request cuts there. Every other \
              binary and family refuses each word by name, `off` included (the qwen3 and raon1 \
              seats' apart).",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: MTP_HEAD_ROWS,
        class: Class::C,
        kind: Kind::PathOr(&["full", "wide"]),
        default: Unset::Means(
            "the list the model crate ships (Qwen3.8's Korean, Chinese and Japanese list, 76,000 \
             rows) when the target's tokenizer is the one its first line names and a row-list \
             launch reads its `output`'s type (Q8_0, BF16, MXFP8, Q6_K, where a qwen4exp draft \
             scores the 45,829 of them that English, code and Korean use until a text takes \
             others; over Q5_K, Q4_K and \
             IQ4_XS that list widened to 132,956 rows by every id below 100,000); the \
             full head on any other target, the load's `mtp head` record saying why",
        ),
        doc: "Qwen3.8's MTP draft, a qwen4exp file's or the next-token layer in a qwen35moe or \
              qwen35 file: the head its walks score with. Unset is the shipped row list \
              (`crates/model/data/`, built in, its bytes pinned beside it: a list whose bytes \
              are not the pinned ones is refused by name); `full` is every token of the \
              vocabulary; `wide` the shipped list and every id below 100,000 on any target of its \
              tokenizer; any other value is the path of a row list (`tools/ref/draft-vocab.py`; \
              a file named `full` or `wide` is `./full`, `./wide`), scored alone and as it is. A list is the vocabulary ids its head scores, \
              read in place from the target's `output` through the head's map; its first line \
              names the list's vocabulary and the target tokenizer's digest. A given list of \
              another tokenizer, unsorted, with an id repeated or past the vocabulary, or of no \
              row is refused by name, and so is any given list over an `output` of a type no \
              row-list launch reads (Q3_K, IQ3_S, NVFP4); the shipped list on such a target or one of another \
              tokenizer is the full head, said in the `mtp head` record. The load's plan is the full head's, \
              byte for byte (the map is one word a vocabulary id either way), so the target is \
              the full head's target, and a drafted run's ids are its plain run's under any \
              head: the list moves only the drafts' acceptance, and the emitted tokens are the \
              full head's. One exception: a running residency (`BLOOMERY_RESIDENCY`) counts by \
              pass, so a list that moves the acceptance moves the passes, the experts' flips \
              with them, and the target's bits at a near tie.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: MTP_DRAFT,
        class: Class::C,
        kind: Kind::File,
        default: Unset::Means(
            "the shared draft file beside the target, by the name the qwen4exp MTP family's \
             path gives it; with no such file there, that path",
        ),
        doc: "Qwen3.8's MTP draft, when the run drafts (`BLOOMERY_DRAFT=mtp`, or unset in \
              `generate_qwen3moe` and `bloomery-serve-qwen38` under `--place a`): the draft file \
              `generate_qwen3moe` and `bloomery-serve-qwen38` open (and `gate_qwen38_serve`, \
              which starts that server). A path with no regular file is refused at `main`, and \
              the lever set on a run that drafts nothing by each of them, naming why. The MTP \
              draft gate opens the file its reference set states and does not act on it.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: MTP_WINDOWS,
        class: Class::D,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "`generate_qwen3moe` drafting a qwen4exp file (`BLOOMERY_DRAFT=mtp`, or unset \
              under `--place a`): an `mtp window` record a drafted window after the arm's `mtp \
              summary` — its pass, the target's position before it, the proposal's ids, each \
              one's probability among the draft head's rows (from the chain's one readback, \
              which holds them either way) and how many the target kept. Refused by name on a \
              run that drafts nothing. Off, nothing is kept; the tokens are the same either \
              way.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: MTP_WIDTH,
        class: Class::A,
        kind: Kind::Words(&["cost", "fixed"]),
        default: Unset::Means("`cost` on a run that drafts"),
        doc: "A run that drafts (the MTP draft of `generate_qwen3moe`, `generate_glm5next` and \
              their serve seats, and the Flint seat's; the lookup and DSpark drafts of `generate_ds41` and \
              `bloomery-serve-ds41`; the lookup and DSpark drafts of `bloomery-serve`'s qwen3 \
              seat; the DFlash2 draft of `bloomery-serve`'s raon1 seat; the lookup and block drafts of \
              its Hy4 seat; the lookup and MTP drafts of \
              `generate_metal`, the MTP draft of `bloomery-serve-metal`): how \
              many of a proposal's ids a pass verifies. `cost` \
              (unset) puts the draft behind the width chooser (`runtime::width`): each window \
              verifies the width whose expected kept positions over its measured pass wall is \
              highest, and none while no width beats the plain step by its margin. On a \
              Qwen seat wholly on the card a request's first 20 windows run at the widest. A \
              single-sequence pass can cut a full proposal to a prefix. Batched MTP rounds \
              price all active slots together, choose proposal depths before drafting and \
              pack complete windows within the body's row bounds. Where a verify's rows are the \
              step's bit for bit and no expert moves (`BLOOMERY_RESIDENCY=off`) widths never \
              change a generated token. Under adaptive residency a flip lands a fixed number of \
              passes after it is planned, so a width that changes the pass sequence moves the \
              token a flip lands at; and where a served verify rounds its rows to BF16 (the \
              Glimmer seat's) a row's bits follow whether a step or a verify ran it. `cost` reads \
              the wall, so two runs can then part at a near-tie. `fixed` reads no clock and \
              verifies every proposal whole: the same requests run the same passes, the arm to \
              compare texts by. A drafting \
              server prints an `mtp width` record a request under `cost`. Refused by name on a \
              run that drafts nothing. Read once at `main`, the policy every window of the \
              process runs by; no setter changes it between calls.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: WARM_PROFILE,
        class: Class::A,
        kind: Kind::Path,
        default: Unset::Means("no profile: the residency starts from its placement's seed"),
        doc: "`generate_ds41`: the residency's persisted usage profile \
              (`crates/runtime/src/warmprof.rs`, `crates/app/src/warm.rs`), keyed to the model's \
              first shard (path, length, modification time), the placement word and the \
              cards. Read at the load's end, before the first prompt: the residency is \
              reseeded to the profile's rankings (each layer's pinned experts stay, then its \
              most used), which every later reset returns to, and a `warm load` record names \
              the outcome. A missing file, one counted under another key and a corrupt one \
              leave the placement's seed, the record naming why; a file that cannot be read \
              for another reason is refused by name. `--warm-save` also folds the run's \
              usage into the profile at its end (a `warm save` record); without it the file \
              is only read, so the arms of an A/B read one profile. Refused by name on a run \
              with no residency machine.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ROUTE_TRACE,
        class: Class::D,
        kind: Kind::Path,
        default: Unset::Means("no trace"),
        doc: "`bloomery-serve-ds41`, `bloomery-serve-qwen38`, `generate_qwen3moe` (a \
              qwen4exp file) and `generate_glm5next`: the directory, created at `main` as \
              a new directory (an existing path or a missing parent is refused by name), \
              the host tier writes a route trace into \
              (`crates/gpu/src/host/route_trace.rs`): every position's routed ids per \
              layer and the slot each ran in, as a router set, a `call` row per prompt \
              call. On a qwen4exp or glm5next load it keeps every layer's host leg, where \
              the trace is written; a layer that holds every expert on the card keeps no host \
              view, so a load of experts no host kernel reads takes a trace. The \
              servers need `BLOOMERY_PREFILL=steps`, no `BLOOMERY_DRAFT` set, \
              and one resident slot (`--parallel` past 1 is refused; unset serves one); \
              `bloomery-serve-qwen38` also refuses a `BLOOMERY_RESIDENCY` word other than \
              `off`, and its unset draft and residency resolve `off`. The generators \
              need their step feed (`--prefill step` / `--prefill steps`) and refuse \
              `--time`, each refused by name otherwise.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: CHECK_FINITE,
        class: Class::D,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "`generate_ds41`: every position is first stepped eagerly outside the graph \
              with each sub-layer's streams read back, then taken back and stepped through \
              the engine; a `stat finite` line per step names the first non-finite \
              `(layer, site)`. Refused beside `--time`, `BLOOMERY_DRAFT` and \
              `BLOOMERY_STEP_STATS=1`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: HOST_POPULATE,
        class: Class::C,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "Placed load: the plan's host set is read in with `MADV_POPULATE_READ`; `0` \
              leaves it to fault in, the fresh-fault arm.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: HOST_LOCK,
        class: Class::C,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "Placed load: after populating, `mlock` the host set for the model's life; an \
              `RLIMIT_MEMLOCK` refusal is an error that names the limit.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NEED_HOOK,
        class: Class::C,
        kind: Kind::Program,
        default: Unset::Means("no hook: nothing runs"),
        doc: "Placed load: an executable called once per load, after the plan and before the \
              card is opened or the host set read in, with the load's `need` record on its \
              standard input: the line the process printed at plan time (host bytes by page \
              class, the prompt cache, each card's bytes, the pool's threads and cpus). Exit \
              0 goes on; 75 ends the process with 75 naming the hook's last output line; any \
              other status or a hook that cannot start ends the load with a named error. A \
              path that is not absolute, or has no regular file, is refused at `main`. A load \
              that opens a whole model on one card with no plan states no need and consults \
              nothing, saying so on stderr. Read below every binary's `main`, like the host's \
              room.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: CARD_DONTNEED,
        class: Class::C,
        kind: Kind::Flag,
        default: Unset::Means(
            "a placed load keeps the pages where the host's free memory, less the load's need and \
             the prompt cache's budget, covers them and a margin, and drops them otherwise; a \
             draft drops its own",
        ),
        doc: "Placed load: `1` drops each uploaded card segment's file pages right after \
              its upload (`token_embd`, the engram table and every page the host set holds \
              excepted); `0` keeps them in the page cache, where the next start of the same \
              file finds them. One answer holds for every card of the load: the stage card, an \
              expert tier card, a tier node's rows as this machine reads them, and a checkpoint \
              folder's files (read past the page cache where the drive takes direct reads, so a \
              restart reads those again either way). The load prints `card_pages \
              cards=<count>`, then `kept` or `dropped`, and why. A draft (the Qwen3.8 MTP \
              draft, the GLM NextN layer) is not in that count: it drops its pages unless this \
              is `0`, and says so on a line of its own. A tier node drops its own \
              card's pages always: `tier_server` reads no load lever.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: R8,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "V4.1 host tier: its routed gates and ups are read from the r8 sidecar at \
              `r8file::sidecar_path` of the first shard (`just r8-sidecar` writes it) through \
              the row-lane tile, and the load's host set populates and locks those stacks' \
              pages in the sidecar instead of the source; no file there reads the source; a \
              file that does not match the source is its named `R8Error`, never a fall-back. \
              `off` reads the source, the same-binary arm; both write the same bits. Unset, a \
              plan that pages routed experts through the NVMe tier's arena reads the source \
              where a sidecar is beside the file (the arena's fills read the source's bytes; the \
              V4.1 server and `generate_ds41` name it on stderr); set `on`, that pair is refused \
              by name. A plan that pages through the file mappings (no arena) reads the sidecar. \
              The load \
              prints `load host_tier r8=on (<path>)`, `r8=off (BLOOMERY_R8=off)` or `r8=off \
              (no sidecar at <path>; …: write it with bloomery-quantize r8 convert <first shard>)`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: RESIDENCY,
        class: Class::C,
        kind: Kind::Residency,
        default: Unset::Means(
            "V4.1 follows the placement and the plan: `mid-p0-s1` under `--place a` and `bp` \
             where the plan's host takes its churn pool, the first P whose pool fits \
             (`mid-p<P>-s1`) where the plan's host headroom or `MemAvailable` does not, `off` \
             where the card slots leave no room for the word or no churn pool the card side \
             leaves fits; `off` under `gate`, beside \
             `BLOOMERY_CHECK_FINITE=1`, `BLOOMERY_ROUTE_TRACE` or `BLOOMERY_PREFILL=steps`; \
             `generate_qwen3moe` on a qwen4exp file follows its plan: \
             `eager-p<P>-s1` under `--place a`, or `mid-p<P>-s1` where the plan reads experts \
             from the drive, P 0 where the plan's host takes the churn pool \
             and the first P whose pool fits where it does not, `off` under `--place gate`, \
             beside `BLOOMERY_ROUTE_TRACE`, `--prefill step` or `--dump-taps`, on a qwen3moe or \
             qwen35moe file, and on plan (a) when the plan \
             leaves no room for the word, or no churn pool the card side leaves fits its host \
             headroom or `MemAvailable`; `bloomery-serve-qwen38` by the same rule under \
             `--place a` and `off` under `gate`; the GLM seat of `bloomery-serve` `mid-p0-s1` \
             under `--place a` or `bp` where the plan has room, `off` under `gate` \
             (`bloomery_levers::glm_unset`, `glm_residency_at_plan`), with a `residency unset` \
             record; the Mistral Large 4 loads (`Body::open_placed_with`, the gates' seats) by the \
             same pair rule as V4.1 (`bloomery_levers::residency_unset`, `residency_at_plan`): \
             `mid-p0-s1` under `--place a` and `bp` where the plan holds a card expert and a host \
             expert and its fewest card experts a layer leave room (a pinned count they leave, or \
             the first whose churn pool the host takes), `off` under `gate` and beside the step \
             feed; the Inkling 2 seat's mixed load (`Body::open_placed_with`) `mid-p0-s1` by the \
             same pair rule, `off` on a looped trunk, beside `BLOOMERY_HOST_POPULATE=0` and where \
             the plan's card holds no room for the prompt pass's buffers \
             (`docs/cards/inkres-ab.card`: `mid-p0-s1` +30.0 % ± 3.9 % over `off` on the Small at \
             base 10.07 tok/s, D=512, ctx 32768, RTX 5090, 2026-12-06, a host running at half its \
             earlier rate that day for an unknown cause; +23.7 % [derived] at the earlier 21.03 \
             tok/s base); a Mistral 5 placed load (`generate_mistral5 --placed` and the Mistral 5 seat of \
             `bloomery-serve`, `shared/mistral5_levers.rs`) `quick-p0-s2` by the same pair rule, `off` at passes \
             of one row and beside `--draft-check` or `--mtp-check`; `off` in every other binary",
        ),
        doc: "Adaptive expert residency (`host::swap`): `off` keeps the load's slot map for the \
              model's life; `mid-p<P>-s<S>` runs the residency rule's `mid` parameters over the \
              stage card's routed stacks, the first P seed experts of each layer never a victim \
              and S slots a layer freed for flips in flight. The load frees those S slots at its \
              start (their experts go to the host), so a `mid` word begins S experts a layer off \
              the card that `off` keeps there on the same plan: its bits differ from `off`'s \
              before the first flip lands, the host (Q8_2_X4, 32-value activation blocks) and \
              the card (q8_1, 128-value blocks) summing one expert in different orders, and a \
              reply after other traffic can differ from the first at a near-tie. The rule plans \
              every 4 kept rows, \
              not every 4 passes, so a drafted pass of several kept rows swaps at the same \
              kept-token rate a plain one does; the rows past 4 carry to the next plan. \
              `quick-p<P>-s<S>` is the same machine under the rule's second set: a plan at every \
              kept row in place of every 4, an expert admitted at a count of 1 that clears its \
              victim's by 1 in place of 2 and 3, counts that fade over 34 plans in place of 7. It \
              follows a text's experts sooner and copies two to three times as many; Mistral 5 \
              Nano serves by `quick-p0-s2` unset. `eager-p<P>-s<S>` is the third set: a plan at \
              every pass whose experts are on the card at the next one (two passes later under the \
              other sets), up to 48 a plan in place of 24 and at most 200 MB of them (11 a plan at \
              V4.1's 16.85 MB an expert [derived]), every row a pass ran counted, the \
              drafted rows the verify turned down too, and the counts kept when a new request \
              begins; a qwen4exp file with experts on the host and none on the drive serves by \
              `eager-p0-s1` unset. 200 MB are 7 ms of a PCIe 5.0 link; on a slower one they take \
              longer, and the card waits for the copies a pass did not leave time for. \
              `mid`'s cap \
              is a churn guard, not link-sized: the copies one planning pass issues are a few \
              percent of what the card's link and the host's staging land inside the live \
              delay, so the link never sizes it. V4.1 under `--place a` and \
              `bp` (`generate_ds41`, `bloomery-serve-ds41`): the load's host set also holds \
              the churn pool, each layer's stage card experts past the first P, refused by \
              name when the plan's host headroom cannot take it, and prints `residency host`; \
              every pass prints `residency pass`; only an explicit call resets it (an arm's \
              clear, the server's `POST /residency/reset`), with a `residency reset` record. \
              Unset follows the placement (`bloomery_levers::residency_unset`): the serving \
              default `mid-p0-s1` under `--place a` and `bp`, checked against the plan there \
              (`bloomery_levers::residency_at_plan`) — no seed expert pinned, so the churn pool \
              holds every stage card expert, P x layers x expert bytes of host RAM more than a \
              word that pins P (Qwen3.8 at a 22 % card share, 63 pinned a layer: +8.3 GB); the \
              pin is the fallback under host-RAM pressure: the first P whose churn pool fits \
              where the plan's host headroom or `MemAvailable` does not take the pool at 0, \
              `off` where the card slots leave no room for the word or no churn pool the card \
              side leaves fits — and `off` where the machine does not run — \
              `--place gate`, beside `BLOOMERY_CHECK_FINITE=1`, beside \
              `BLOOMERY_ROUTE_TRACE` (a fixed placement's routing) and beside \
              `BLOOMERY_PREFILL=steps` (each prompt id would end a pass the rule counts); both \
              binaries print the word and why as a `residency lever` record before the plan \
              record, the plan-side detail on the line beside it when the plan moved or \
              refused the word. \
              Set, `mid-…` is refused by name under `--place gate`, beside the finite probe, \
              the route trace and the step feed. Qwen3.8 (`generate_qwen3moe` on a qwen4exp \
              file, `--place a` or `gate`, plain or `BLOOMERY_DRAFT=mtp`): unset follows the \
              plan (`bloomery_levers::residency38_unset`, `residency38_at_plan`) — under \
              `--place a` `eager-p<P>-s1`, or `mid-p<P>-s1` where the plan reads experts from the \
              drive (`residency38_set`), P 0 where the host room of the plan the load runs \
              (the plain or the MTP plan, at its `--ctx`) takes the churn pool and the first P \
              whose pool fits where it does not, derived at load so the default always fits the \
              plan; `off` under `--place gate`, beside \
              `BLOOMERY_ROUTE_TRACE`, with `--prefill step`, under `--dump-taps`, on a \
              qwen3moe or qwen35moe file, when the plan holds no card expert, when it leaves \
              no routed expert on the host (the pool would serve none) or its fewest \
              leave no room for one spare and one that moves, and when no churn pool the card \
              side leaves fits the plan's host headroom or what the host's \
              `MemAvailable` leaves past the plan's host need — never a refusal; the word and \
              why print as a `residency unset` record after the `plan` line (on a qwen3moe or \
              qwen35moe file, and under `--dump-taps`, before the load). \
              `mid-p0-s1` is the word a set lever names for the slower rule on plan (a) where its \
              host takes the pool; set, \
              `mid-…` runs the same machine over the card's routed stacks, the load's host set \
              holds the churn pool, refused by name as above, and prints `residency host`, and \
              each arm prints its `residency pass` records after its lines; an arm's clear \
              resets it, with a `residency reset` record; a set word and \
              `why=set` print as a `residency lever` record before the load. A set \
              `mid-p<P>-s<S>-unhosted` (Qwen3.8 only, refused by name on every other family) asks \
              the load to keep P with the churn pool unhosted: the pool is not read in or \
              locked, its victims are served from the file on the token path, and `residency \
              host` prints `hosted=unhosted` — measured −37 % decode on the maintainers' box at \
              plan a, so it is asked for, never a default. There `mid-…` is refused by \
              name beside `BLOOMERY_ROUTE_TRACE` (a fixed placement's routing), with a step-fed \
              prompt (`--prefill step`, at the prompt), on a qwen3moe or qwen35moe file and under \
              `--dump-taps`. `bloomery-serve-qwen38` takes it as `generate_qwen3moe` does, \
              from the same rule and records (its prompt path is never a step feed, and it takes \
              no route trace): unset `eager-p<P>-s1`, or `mid-p<P>-s1` where experts are read from the \
              drive, under `--place a` from the plan it loads, \
              `off` under `--place gate`; running `mid-…` each call prints its `residency pass` \
              records; a request's reset keeps the residency, and only `POST /residency/reset` \
              moves it back to the seed, with a `residency reset` record. `generate_glm5next`: \
              unset is `off`; set, the word runs as given (on plan (a) `mid-p0-s1`, the GLM seat's \
              unset word, and `mid-p33-s1`, P half the fewest card experts a layer, both fit), \
              beside `BLOOMERY_DRAFT=mtp` over the NextN load, refused by name beside `--pair`, \
              `BLOOMERY_ROUTE_TRACE` and `--prefill steps`. The GLM seat of `bloomery-serve` takes \
              it as `generate_glm5next` does, plain or drafted, refused by name beside `--prefill \
              steps`. Unset (`bloomery_levers::glm_unset`, `glm_residency_at_plan`), a \
              `residency unset` record after the `plan` line names the word and why: \
              `mid-p0-s1` under `--place a` or `bp`; `off` under `--place gate`, with stores too short \
              for one window, beside `--prefill steps`, when the plan holds no card expert or its \
              fewest leave no room, and when the churn pool does not fit the plan's host \
              headroom less the NextN layer's host experts or what `MemAvailable` leaves — never \
              a refusal. Running `mid-…` each call \
              prints its `residency pass` records, a request's reset keeps the residency, and \
              `POST /residency/reset` moves it back to the seed with a `residency reset` record. \
              Mistral Large 4 (`Body::open_placed_with`, `gate_mistrallarge4_residency`): the \
              word runs as given over the stage card's routed stacks, each layer's file blocks \
              moving as the card's stack holds them (every stack type of both files, one path); \
              the churn pool is hosted, so a word asking for it unhosted is refused by name. An \
              expert tier card's experts (`--place bp`) stay where the plan put them, and a layer \
              the plan gives no card slot (a Mix-256G layer whose gate and up stacks differ in \
              type) takes no part. A prompt call is one pass that keeps no row, so only the decode \
              steps train the rule (`BLOOMERY_XSTREAM=admit` also trains it from a prompt call's \
              picks). A binary that logs the boundaries (`Body::log_residency`) prints `residency pass`; the `tier \
              census` record's `picks`, `card`, `promote_bytes` and `demote_bytes` read the hit \
              rate and the bytes the machine moved over a span. \
              Inkling 2 (`Body::open_placed_with`, the seat's mixed load: the plan's card share of \
              each layer's experts beside the host's): set, the word runs the machine over the \
              stage card's routed stacks, the fused gate·up stack the card holds as two halves \
              moving as two parts and the down as one, the churn pool hosted beside the plan's \
              host set (a `residency host` record, refused by name when the plan's host cannot \
              take it); a prompt call is one pass that keeps no row, so only decode steps train \
              the rule. Unset is the same pair rule where the load can run the machine, and \
              `off` before any load where it cannot, the `residency lever` record's why naming \
              what holds the machine off (`bloomery_levers::ResidencyHold`): `fixed_stacks`, where the card \
              holds experts the machine cannot move (MXFP8 planes, or blocks a `.scale` beside \
              them folds into); `host_unpopulated`, beside `BLOOMERY_HOST_POPULATE=0` (no expert would be host-resident); `no_pass_buffers`, \
              where the plan's card holds no room for the prompt pass's buffers beside the load \
              (its prompt steps one id at a time, each id a pass the rule counts). A set `mid-…` \
              word is refused by name on each of the three before anything loads, and on the \
              whole-card load and on one that holds no routed expert on the card. On a looped trunk \
              the mixed plan gives a layer card slots by its visits a token and holds the K/V of the \
              whole context (`BLOOMERY_KV_FLOOR` is refused there); `off` spreads the slots \
              evenly over the layers, the placement of a load without the machine. \
              Mistral 5 (`Body::open_placed_with`, `generate_mistral5 --placed` and the Mistral 5 \
              seat of `bloomery-serve`): set, the word runs the machine over the stage card's \
              routed stacks, a host expert staged into the card's MXFP4 blocks (a checkpoint \
              folder's code and scale planes in place, or a `.gguf`'s blocks as the file holds \
              them), the churn pool hosted; the seat prints the `residency lever` record and \
              `residency host`. Unset is `off` and records nothing: the machine is asked for, \
              never a default there. Refused by name: on a plan whose card holds every expert, \
              and beside `BLOOMERY_HOST_POPULATE=0` (no expert would be host-resident). \
              Every other binary refuses it set, by name.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: NODE_LEND,
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Means(
            "on where the load builds a residency machine whose tier experts have a card copy \
             of their places, off where it does not",
        ),
        doc: "Adaptive residency (`BLOOMERY_RESIDENCY=mid-…`): `1` lets the residency rule \
              admit an expert homed on a tier card or a node into the stage card's churn pool \
              like any expert off the card (a lend) and evict it back to its tier slot like \
              any resident; `0` keeps tier experts where the plan put them for the machine's \
              life. A lent expert's bytes are staged from the host's own file like any \
              admit's, the tier keeps its copy and is never read or written, and the card's \
              handoff stops sending the expert to the tier the pass it lands in and sends it \
              again the pass it is evicted in (the tier's place word of the expert is the \
              machine's to write). A prompt call's pick never lends. Unset lends where the \
              machine can: a map with experts homed on a tier, and a card copy of the places \
              of every tier that holds them; a map with no tier expert, or a tier without that \
              copy, keeps its experts where the plan put them, and unset never refuses a \
              load. `1` on a load whose tier experts have no card copy of their places \
              refuses, by name, and every binary that opens no residency machine ignores the \
              lever. Read where a placed load builds its residency machine \
              (`bloomery_levers::node_lend`), below every binary's `main`; the machine takes \
              the asked value as an `Option<bool>` in its config, resolves unset when it \
              holds the map, and spawns the read-ahead threads of a lend only when it \
              lends.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: FP4_DENSE,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "Whether a one-matrix NVFP4 product of many columns runs in blocks of 128 rows by 256 columns, \
              or by 128 in a build whose 256 do not fit the registers (`COLS` in \
              `crates/gpu/src/gemm/fp4_dense.rs`), on a card with the FP4 tensor-core instruction: `on` takes them \
              where the matrix has whole 128-row tiles, K is a multiple of 256 and the columns fill the card's \
              multiprocessors, `off` keeps the routed products' 128 by 64 blocks, the same-binary arm. Both write \
              the same bits. Read where the product kernels are loaded.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: QWEN38_EXPERTS,
        class: Class::A,
        kind: Kind::Words(&["host", "card"]),
        default: Unset::Means("`card` on a qwen4exp file; nothing on another family's"),
        doc: "Qwen3.8 (`generate_qwen3moe`): `card` plans each layer's id prefix on the card \
              as its budget holds \
              (`place::Experts::Card`), run by the step's, the verify's and the pass's card \
              leg and the ubatch walk's card route; `host` plans every routed expert on the \
              host tier, the same-binary arm. Unset is `card` on a qwen4exp file; set to \
              `card`, a qwen3moe or qwen35moe file refuses it by name. The `plan` line prints \
              `experts=`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: QWEN38_NARROW,
        class: Class::A,
        kind: Kind::Words(&["bf16", "f32"]),
        default: Unset::Means(
            "`bf16` on a Qwen4-35B-A3B GGUF that drafts by DFlash 2, `f32` on every other load",
        ),
        doc: "A qwen4exp file's Q8_0 products over BF16 rows in the step, the verify and the eager \
              pass of up to eight rows: `bf16` runs the dense sites (the mixers' projections, \
              the shared expert's) on the BF16 tensor cores (`site::narrow_on`, a row's values \
              split over eight warps), and where a file's hyper-connection matrices are Q8_0 of \
              rank 256 also the mix (`hc_narrow`), whose BF16 rows the sites and the router \
              then read; each operand is rounded to BF16. `f32` runs the f32 gemvs, the exact \
              arm. A verify's rows are bit for bit the steps' of the same load on either; a load \
              on `bf16` and one on `f32` round otherwise, so their texts can part, greedy ones \
              too, unless the lever names one arm for both. The prompt's ubatches run their own GEMMs either \
              way, and a site of another type keeps its launch. `generate_qwen3moe` refuses it \
              set on another family's file by name.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: QWEN38_HC,
        class: Class::A,
        kind: Kind::Words(&["q8_0", "file"]),
        default: Unset::Means("`file`"),
        doc: "The format a qwen4exp load holds its layers' hyper-connection downs and ups in where the \
              file stores them in BF16: `q8_0` requantizes them to Q8_0 planes at load, about half the \
              bytes of matrices every step reads whole, and leaves the card that much more room for \
              experts; `file` keeps the file's BF16 words. The values differ, so texts can part. The \
              plan record lists each tensor under `requantized`. Set to `q8_0` on a file with none in \
              BF16, the load is refused by name.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: QWEN35_TILE,
        class: Class::A,
        kind: Kind::CountOr {
            min: 2,
            max: QWEN35_TILE_MAX,
            word: "off",
        },
        default: Unset::Means(
            "`3` on a dense trunk (Qwen3.8-27B, Qwen3.5-9B) that drafts two ids a round or more on one \
             slot (the file's next-token layer, DSpark, recall) and whose file has a site the tile \
             reads; else `off`, a trunk that routes experts included",
        ),
        doc: "The least rows of a whole-card qwen35 or qwen35moe pass (a verify of drafted rows, a \
              pass of several slots) whose low-bit sites run on the BF16 tensor cores \
              (`site::a16_beside`): each weight is read and decoded once for every row, so a pass's \
              cost hardly depends on its rows. The feed-forward products of a dense trunk read 2 to 4 rows \
              side by side (`BLOOMERY_COLS8`), each row its step's bit for bit, and go to the tile from 5 \
              rows on whatever smaller count is named (IQ2_XS reads 3 and 4 so, and 2 on the tile where \
              the count is 2). The tile rounds a row's values and the weights' \
              scales to BF16 where the gemv rounds the row to q8_1, so a row of such a pass is not \
              its step's bit for bit, and a drafted run's text can part from the plain one's: a mean \
              KL divergence of 0.0013 from the gemv's rows and the same first id on 98.6 % of \
              positions (Qwen3.8-27B IQ3_XXS, 48 documents, 8,695 positions, 4 rows a pass with the \
              feed-forward products on the tile too). On a trunk that routes \
              experts the other rounding can move a pick too, which that number does not cover, so \
              only a set count puts it on the tile. `off` keeps every pass \
              on its q8_1 gemvs, the exact rows. The step, a shorter pass and the prompt's ubatches \
              keep their launches, as a site of a type the tile does not read and one folded into \
              its neighbour's launch do. A set count is refused by name on a placed load, a file \
              with no site the tile reads, and a qwen3moe file; unset, those stay on their gemvs and \
              a drafted load's line says so.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: QWEN35_FLASH,
        class: Class::A,
        kind: Kind::Words(&["rows", "pairs"]),
        default: Unset::Means("`pairs`"),
        doc: "The attention of a qwen35 or qwen35moe file's steps and verifies where the file has six \
              256-wide query heads a key head (Qwen3.8-27B's 24 over 4): `rows` runs the tensor-core \
              pass that takes two rows of a pass a block (`flash_gqa_rows`), so a step reads each key \
              head's K and V once and a verify once for every two rows; `pairs` the scalar pass of two \
              heads a block, which reads them three times a row. `rows` rounds the queries to f16, as \
              the prompt's pass does, so texts can part between the two words; a verify's rows are \
              its steps' bit for bit under either. Refused by name on a file of another head shape \
              and on a q8_0 cache.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: HOSTSTREAM,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Means(
            "V4.1: on under a residency (`BLOOMERY_RESIDENCY` not `off`), off without one",
        ),
        doc: "V4.1 prompt calls under adaptive residency (`BLOOMERY_RESIDENCY=mid-…`): `on` \
              streams each group's hottest host experts into the residency's churn pool at \
              every layer (`host::swap` call mode: a batch's counts pick them, the coldest pool \
              residents go to the host, and the call's picks stay for the decode after it), \
              at or past the prompt length the body names (`body::prefill`'s `STREAM_MIN_P`); \
              the prompt's bits are then the band's, not the decode steps'. `off` keeps a \
              prompt call bit for bit the decode steps' state, the same-binary arm. Unset follows \
              the residency: on under one, off without one. `on` is refused by name at the load \
              beside `BLOOMERY_RESIDENCY=off`. Every pick prints `call \
              stream`, every call `call stream end`. A Qwen3.8 load and a Mistral Large 4 load \
              refuse it set by name and read `BLOOMERY_XSTREAM`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: XSTREAM,
        class: Class::A,
        kind: Kind::Words(&["off", "admit", "split"]),
        default: Unset::Means(
            "Qwen3.8 (`generate_qwen3moe`, `bloomery-serve-qwen38`), and the Muse Spark, \
             MiniMax-M3.1, Mistral Large 4, Hy4-flash and ERNIE 5.5 seats (`bloomery-serve`, \
             MiniMax-M3.1's and Mistral Large 4's gates): `split` under `--place a` with a \
             residency (`admit` when the ring has no room or cannot hold the stack layout, which \
             is ERNIE 5.5's every time), `admit` under `--place bp` with one, `off` everywhere \
             else; the Inkling 2 seat's mixed load and a Mistral 5 placed load \
             (`generate_mistral5 --placed` and the Mistral 5 seat of `bloomery-serve`): `admit` with a \
             residency and the prompt pass (their passes stream no ring, `split` refused by name), `off` \
             otherwise; the GLM-5.4 and Ling 3.3 seats: `off`",
        ),
        doc: "Qwen3.8, Muse Spark, MiniMax-M3.1, Mistral Large 4, GLM-5.4, Ling 3.3, Hy4-flash, ERNIE 5.5, \
              Inkling 2 and Mistral 5 prompt calls fed by ubatches or passes under adaptive residency \
              (`BLOOMERY_RESIDENCY=mid-…`): what each card layer's walk moves before its card \
              route. `admit` moves the residency's pool toward the ubatch's hottest host experts \
              (`host::swap` call mode, a count of at least the walk's floor), and the call's picks \
              stay for the decode after it. `split` admits, then streams the host experts the \
              rule (`runtime::xsplit`) sends to the card through a ring of card slots for the \
              ubatch alone (`host::xstream`): an expert streams when its columns cost the host \
              union more than its copy and the card's columns, at the measured rate of each \
              source (host memory, or the drive under the NVMe tier), kept under the device/host \
              workload key in the cost store (`BLOOMERY_COSTS`) so later loads of the key price alike. \
              The load line prints both the current probe and the priced rate. The rule cuts \
              at the ring's half and where the layer's copies would pass the \
              union it keeps; a ubatch narrower than the rule's least width streams nothing, so \
              decode and short prompts run as under `admit`. The host union leaves the streamed \
              experts out. The prompt's bits are then the band's, not the decode steps'. `off` \
              keeps a prompt call bit for bit the decode steps' state, the same-binary arm. \
              Unset is `split` under `--place a` with a residency (`admit` when the card has no \
              room for the ring or it cannot hold the stack layout, the load line saying so), \
              `admit` under `--place bp` (the ring serves no expert tier), `off` everywhere else, and \
              on GLM-5.4 and Ling 3.3, where the room of `split`'s ring holds card experts a step reads; \
              `admit` and `split` are refused by name beside `BLOOMERY_RESIDENCY=off` and on a \
              qwen3moe or qwen35moe file, `split` on a Qwen3.8 load with an expert tier. The load \
              line prints `xstream=`, every streamed layer an `xstream` record, every call \
              `xstream end`. Every family's ring pass reads the ring's half in its card stacks' \
              forms, the file's blocks or NVFP4 planes (staged from a checkpoint folder's parts), \
              and runs the streamed slots there beside the card's stacks; a MiniMax-M3.1 or \
              Mistral Large 4 load (the gates' seats, `Body::set_xstream`) takes it through the \
              common prompt walk, and a Hy4-flash or ERNIE 5.5 load through its placed prompt pass \
              (a load that runs its prompt stepped streams nothing: `split` set there is refused \
              by name, ERNIE 5.5's `admit` too; ERNIE 5.5's MXFP4 experts have no route GEMM entry, \
              so its `split` is refused by name even with the pass and unset runs `admit`). \
              Mistral Large 4 is the lever's host streaming (`admit`, V4.1's \
              `BLOOMERY_HOSTSTREAM` under another name) and its expert stream (`split`). Beside an \
              expert tier card (`--place bp`) the Muse Spark, MiniMax-M3.1 and Mistral Large 4 \
              loads take `split` set: a tier layer's join sums the streamed experts beside the \
              tier's slots. A Mistral 5 load (`generate_mistral5 --placed`, the Mistral 5 seat of \
              `bloomery-serve`; its placed prompt pass of units) takes `admit`: each unit's pick \
              moves the host experts its rows route to at least 16 times into the card's stacks, \
              on the checkpoint folder in place and on a `.gguf`; its `split` is refused by name \
              (the ring pass has no form for its clamped relu² experts), and `admit` set with no \
              `BLOOMERY_RESIDENCY` word is refused by name at the load.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ELASTIC,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("off"),
        doc: "Qwen3.8 (`bloomery-serve-qwen38`) under a residency machine: `on` reserves each \
              layer's card expert stacks for the slots the plan's assumed terms could hold \
              (`placement::elastic::capacity`), the plan's experts backed and the rest withdrawn, \
              and after the open — captures, drafts, slots, the expert stream's ring, then a worst-case \
              prompt pass (`elastic warm`) — reads the card's free bytes and settles them to the \
              plan's margin (`settle_to_margin`), and again at a quiet boundary (a sequence's end) \
              once a give-back's hold of `FILL_HOLD` boundaries is over (`elastic fill` at site \
              `quiet`); the settle: \
              below it, the coldest experts go back to the host (`elastic give-back`); above it, \
              withdrawn slots fill from the host (`elastic fill`), two quanta kept; a settle that \
              moves nothing says why (`elastic held`), and `stat elastic` counts the moves. `off` \
              loads today's plan, the same-binary arm. Set on a load with no residency machine or \
              another binary, it is refused by name.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: SPLIT_WALK,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Means(
            "Qwen3.8: the width rule's walk on a load whose routed experts sit on the cards and \
             in host memory alone, today's walk on a load with an expert tier or an NVMe-paged \
             plan",
        ),
        doc: "Qwen3.8 prompt calls fed by ubatches: `on` walks a ubatch the width rule \
              (`runtime::splitwalk::pays`) finds wide enough as two units of half its rows — \
              each unit's next front enqueued ahead of the other's card route, so the card runs \
              one unit's front while the host serves the other's union, the layer's fronts in \
              unit order, one residency pick and one expert stream a layer for both units. \
              Unstreamed, a token's bits do not move; streamed, the call's pick and stream are \
              priced from the first unit's routing. `off` walks every ubatch as one unit, the \
              same-binary arm. Unset is `on` on a load whose routed experts sit on the cards \
              and in host memory alone and `off` on a load with an expert tier (`--place bp`) or \
              an NVMe-paged plan, whose costs the rule does not price; `on` there is refused by \
              name at the load.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: BULK_PROMPT,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Means("`on` where the load can run it, else `off`; the load line says why"),
        doc: "Mistral 5 on a placed load (`generate_mistral5 --placed`, the Mistral 5 seat of \
              `bloomery-serve`): `on` runs a long prompt (768 ids and more) as chunks of \
              thousands of rows, layer by layer. A layer's off-card experts are split by the \
              pass's own routing: the ones with many rows are copied into card memory the call \
              borrows from the residency's tail slots, whose own experts are copied back behind \
              the prompt's last launch, and the host sums the rest (`host::bulk`, \
              `host::bulk_share`, `runtime::bulk`). Shorter prompts and the ids past the last \
              bulk pass run as the prompt pass's units under `BLOOMERY_XSTREAM`. The card \
              experts' rows enter their products as MXFP8 where the units' enter as eight-bit \
              integers, so a bulk prompt's bits are the band's, not the units'. `off` runs every \
              prompt as units, the same-binary arm and the way back. Where the load cannot (every \
              expert on the card, no residency machine, a card without the MXFP8 tile, too few \
              card experts to lend, no memory for its buffers) unset runs units and `on` is \
              refused by name. GLM-5.4 (the glmloop seat of `bloomery-serve`): `on` copies whole \
              layers under a prompt walk of 635 ids and more, or 1,267 beside `split`, where it \
              takes less time than the other path: every expert the card does not \
              keep crosses a layer ahead of the walk into room for two layers, borrowed from the \
              residency's tail slots and given back behind the call (`host::bulk_layers`), and \
              the host sums none. A shorter walk runs under `BLOOMERY_XSTREAM`. Unset is off \
              there with no residency machine, too few card experts to lend, experts paged on the \
              drive or no memory for its buffers; `on` is then refused by name. Ling 3.3 (the \
              ling33 seat) runs the same rule on walks of 700 ids and more, or 1,300 beside `split`. \
              Hy4-flash (the Hy4 seat) runs it on calls of 2,077 ids and more, beside any \
              `BLOOMERY_XSTREAM`, in walks of up to 16,384 rows; the rows past the prompt pass's own \
              lie in the borrowed room too, and where the card's experts lend room for the layers alone \
              the walks are the pass's rows. Qwen3.8-Flash-Next and Qwen4 (the qwen38 seat, a `qwen4exp` \
              file with experts on the host) run it beside any `BLOOMERY_XSTREAM`, in walks of up to \
              40,960 rows (`BLOOMERY_BULK_WALK`), on calls of 8,192 ids and more, or more where the host's experts take over \
              1.1 s to cross the link (the load line's `least=`), and on shorter ones whose ubatches \
              would read K/V on the host in place: no expert off the card, a second card's experts, a \
              card that shares the host's memory, `BLOOMERY_PREFILL=steps` and too few card experts to \
              lend leave it off there, and a call that holds an image runs as ubatches.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: BULK_SHARE,
        class: Class::A,
        kind: Kind::CountOr {
            min: 1,
            max: BULK_SHARE_MAX,
            word: "off",
        },
        default: Unset::Means("`6144` on Ling 3.3, no share elsewhere"),
        doc: "Up to how many ids a walk of whole layers (`BLOOMERY_BULK_PROMPT`) shares each layer's \
              experts with the host (`host::bulk_share`), on Ling 3.3: the layer's own picks send the \
              experts many rows use over the link and leave the ones few use to the host, which sums them \
              under the copies, and an expert no row uses is not copied. A longer walk copies whole \
              layers, a layer ahead of the card, as every walk does under `off`, the same-binary arm. A \
              number past the default takes host memory for its rows that the plan does not count. \
              Refused by name: a number under the fewest ids the family shares a walk of (256), and any on a \
              family that prices no such split.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: BULK_WALK,
        class: Class::A,
        kind: Kind::Count {
            min: BULK_WALK_MIN,
            max: BULK_WALK_MAX,
            trim: false,
        },
        default: Unset::Means(
            "the width each call's price asks; the load line's `walk_rows=` is the widest",
        ),
        doc: "The most rows of a walk of whole layers (`BLOOMERY_BULK_PROMPT`) on Qwen3.8-Flash-Next and Qwen4 \
              (the qwen38 seat). Each walk runs the experts once and leaves every expert's last tile part \
              empty, 49 ms a walk of Flash-Next on an RTX 5090, and a row of the widest borrows 170 kB of \
              the card's experts for the call, whose way back is ahead of the second token. Unset a call \
              takes the width where the two cost the least (`runtime::bulk::walk_widths`), or the next one \
              down that the card's experts lend room for. A number sets the width of every call, and half \
              of it where the room is short: `16384` beside `BLOOMERY_BULK_ROUTE=8192` is the same-binary \
              arm. One under the fewest ids a walk pays from leaves the calls whose K/V is on the card to the \
              ubatches, and the load line says so (`least=none`). The answer's bits are the same at every \
              width of a walk.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: BULK_ROUTE,
        class: Class::A,
        kind: Kind::Count {
            min: BULK_ROUTE_MIN,
            max: BULK_ROUTE_MAX,
            trim: false,
        },
        default: Unset::Means("a whole walk's"),
        doc: "How many rows of a walk of whole layers (`BLOOMERY_BULK_PROMPT`) go through the experts at once \
              on Qwen3.8-Flash-Next and Qwen4 (the qwen38 seat): the more, the fewer of the products' tiles \
              are part empty, and about 119 kB a row is borrowed of the card's experts for the call beside \
              the layers. `2048`, what a run of a ubatch takes, borrows none and runs \
              each ubatch's rows on their own, the same-binary arm, as a call does by itself where the \
              card's experts cannot lend the room; the server says so once. The answer's bits are the same \
              at every number.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: RESEAT,
        class: Class::A,
        kind: Kind::CountOr {
            min: 1,
            max: RESEAT_MAX,
            word: "off",
        },
        default: Unset::Means(
            "32 on Ling 3.3 under a residency; `off` on GLM-5.4; on V4.1 the pick behind a bulk pass \
             by the most used, whatever a move costs",
        ),
        doc: "Which routed experts the card holds behind a prompt call that begins a sequence \
              (`runtime::reseat`, `host::reseat`): the experts of each layer are ranked by how many of \
              the call's last 2,048 rows routed to them, half and half with what the decode before the \
              sequence used where there was one, and one off the card takes a seat where the difference \
              pays its copy back within so many tokens. A copy costs what the host spends on 4.5 picks, \
              so 32 moves an expert that is ahead by 14 % of the rows or more, 64 by 7 %. No page is \
              read in for a move: a card expert the host does not hold keeps its seat. `off` leaves the \
              card as the prompt found it, the same-binary arm. A call that goes on with a decoded \
              sequence makes no pick. V4.1 picks behind a bulk pass alone \
              (`BLOOMERY_PREFILL_BULK`), a number there makes that pick this one. Refused by name \
              set to a number with `BLOOMERY_RESIDENCY=off`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: MXFP6,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Means("`on` in a build whose card runs the W8A8 tile, else `off`"),
        doc: "Mistral 5 from its checkpoint folder (`generate_mistral5`, the Mistral 5 seat of \
              `bloomery-serve`): `on` holds the matrices every decode step reads (the \
              delta-product and attention projections, the dense and shared feed-forward, the \
              next-token block's and the output projection) as six-bit words, 25 bytes a 32 \
              weights, fitted at the load from the folder's 16-bit values; `off` holds them as \
              the eight-bit words, 33 bytes, and the output projection by the load's own rule. \
              The two hold different values, so their bits differ. A folder whose params have \
              no `quantization` section, a `.gguf` split, and the file `generate_mistral5` \
              writes keep the words they have either way, and the start names a value that \
              changed nothing.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: QWEN3_KV,
        class: Class::A,
        kind: Kind::Words(&["f16", "q8_0"]),
        default: Unset::Means("`f16`, a GGUF file and a checkpoint folder alike"),
        doc: "Qwen3, Qwen3.6 and Qwen3.8 (`generate_qwen3moe`, `bloomery-serve --model qwen3`, \
              `bloomery-serve --model qwen38`): the format the load holds its K/V cache planes \
              in — `q8_0` the two-plane layout (17/16 B a value against f16's 2, both planes quantized together by the one \
              choice). On Qwen3 and Qwen3.6, a cache half the bytes wide lets the default \
              `--ctx` ladder take a higher rung on the same card. Qwen3.8's index keys stay f16, \
              so its attention store does not shrink by the same factor. Read once at load: the \
              append quantizes each row and the flash reads it through the format's \
              algebra, so a q8_0 run's bits are its own, never an f16 run's; every plan the \
              ladder probes counts the format's bytes. The seat's \
              `--cache-type-k` (llama-server's spelling) wins over the lever, and \
              `--cache-type-v` gives the values a format of their own. Unset, every one of these loads takes `f16` \
              (`bloomery_gpu::kv_format`), whatever the file's container. The Qwen3.8 MTP \
              draft's store takes the same format. The qwen3 seat's `load` \
              line prints `cache=` and `cache_from=`, the Qwen3.8 seat's `setup` line.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: KV_FLOOR,
        class: Class::A,
        kind: Kind::CountOr {
            min: 1,
            max: u32::MAX as u64,
            word: "off",
        },
        default: Unset::Means(
            "the load's own default: the Qwen3.8 server 8,192 positions, or none where the \
             context is no more, and the same on an Inkling 2 server's mixed load under the \
             residency machine (any other Inkling 2 load the whole context) and on a GLM-5.4 \
             or Ling 3.3 server's; `generate_qwen3moe` the whole context, the spread and every other plan term at \
             `ctx_max`",
        ),
        doc: "Placement (Qwen3.8, `generate_qwen3moe`, `bloomery-serve-qwen38` and \
              `bloomery-serve --model qwen38`): the positions a plan spreads its routed experts \
              at, `BLOOMERY_KV_FLOOR=<positions>`, or `off` for the whole context. The plan's \
              every other term stays at the context it is made at (`ctx_max`, the `--ctx` \
              choice): the rooms' reserved range and its page rounding, the stage rows, the \
              scratch. Unset, the Qwen3.8 server spreads at 8,192 positions (a plan whose \
              context is no more has no floor, and a set `BLOOMERY_KV_HOST=all` takes none, \
              which plans at a zero floor itself); unset in `generate_qwen3moe`, and `off` in \
              both, the spread runs at `ctx_max` itself. The Inkling 2 server (`bloomery-serve \
              --model inkling2`) reads it on a mixed load whose residency machine runs, its \
              windowless visits' K and V planes the rooms, and refuses a set count by name on \
              any other of its loads. Only a load whose stores hold their rows in rooms reads \
              it, a family that declares its rooms (`KvBytes::rooms`): the plan of any other load refuses a set count by name \
              (`KvUnroomed`), as every other family's binary and file refuses the lever, `off` \
              too. A floor above the context of a plan made under it is refused by name, and \
              nothing clamps it. On a GLM-5.4 or Ling 3.3 server a set context the card could not reach \
              from the floor as a chat grows is planned whole, as `off` plans it, and the start says so. A sequence that grows past the floor's bytes with a \
              residency machine running (`BLOOMERY_RESIDENCY`) frees card bytes: the machine \
              releases the same top slots of every layer's expert stacks, the fewest that cover \
              the shortfall and one page within the floor of pinned + 1 live a layer, and the \
              fit runs once more; under `BLOOMERY_KV_HOST=spill` the growth is host pages \
              first. A load with no machine, or a floor the machine cannot free enough under, \
              ends in the room fit's named refusal (the store, the bytes the fit asked, the \
              device's free bytes, and the bytes the machine freed). The `plan` line prints \
              `kv_floor=` beside `ctx_max=` when a floor is in force.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: KV_HOST,
        class: Class::A,
        kind: Kind::Words(&["off", "spill", "experts", "all"]),
        default: Unset::Means(
            "the load's own default: the Qwen3.8 server spill, `generate_qwen3moe` and GLM-5.4's tools \
             off, the card's own memory; a family whose stores are not rooms reads it unset, and the \
             GLM-5.4 and Ling 3.3 servers refuse it by name",
        ),
        doc: "Qwen3.8's K/V planes' backing (`generate_qwen3moe`, `bloomery-serve-qwen38` and \
              `bloomery-serve --model qwen38`): where a selecting store's room backs \
              the pages its K/V planes hold. `off` is the card's own memory. `spill` backs a \
              page on the host once the card's free bytes would fall below the plan's card \
              margin by the page (or the driver cannot make the card's for lack of free bytes), \
              and on a load with no residency machine once they would fall below that margin and \
              what the pooled keys may still back \
              — the plan is `off`'s, growth past the floor is host pages once that is \
              reached, and a fit that runs out of host bytes names them \
              (`GpuError::NoRoom`); under `spill` the residency machine's demote-for-bytes never \
              runs for the planes. `experts` is opt-in: it is `spill`, its plan too, but the \
              machine gives up card experts for a page before the page goes to the host, all but \
              one in eight of a layer's; once the K/V has run some 1,024 steps without the room \
              they gave, the next reset gives it back to them. It is refused by name on a load \
              whose experts cannot make that room (another family, `BLOOMERY_RESIDENCY=off`, a card \
              that shares the host's memory, a host K/V that takes host experts' room). Unset, the \
              Qwen3.8 server takes `spill` and \
              `generate_qwen3moe` takes `off`. `all` is opt-in: it holds every plane page on \
              the host: the plan counts the planes at no card position, so the expert spread \
              gets their bytes as `BLOOMERY_KV_FLOOR`'s floor does (the pooled keys and the \
              raw key ring keep their card bytes, and so does the MTP draft's store), and the \
              planes' whole bytes, page-rounded at the page a host-capable room takes, are \
              counted against the plan's host room, refused by name past it. The planes' rows \
              reach the device through the same pointer whatever the backing, so every run's \
              bits are `off`'s. The pooled keys and the ring stay on the card in every setting \
              (the indexer scans the pooled keys every step). Set with a numeric \
              `BLOOMERY_KV_FLOOR`, `all` is refused by name (it already plans at a zero floor; \
              two levers saying where the spread runs is ambiguous), and every load that \
              declares no rooms refuses a set `spill`, `experts` or `all` \
              by name (`KvUnroomed`) where it refuses `BLOOMERY_KV_FLOOR`; unset and `off` pass. The `plan` line prints `kv_host=` beside `kv_floor=`, and \
              the seat's `kv room` line names the host bytes the planes hold \
              (`kv_host_bytes`).",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: DRAFT_STORE_CAP,
        class: Class::D,
        kind: Kind::Count {
            min: 1,
            max: u32::MAX as u64,
            trim: false,
        },
        default: Unset::Means("no cap: the card's free memory is the only limit"),
        doc: "Test seam (`bloomery-serve-qwen38` under the MTP draft): the positions a slot's \
              draft store may back at most. A call that needs the draft's store backed past \
              them is refused as the card refuses memory it has not got: the slot's draft \
              skips for the rest of the sequence (an `mtp prompt` line names why), the call and \
              every later one of the sequence run as plain steps of the target, and the other \
              slots' drafts stand. It forces the condition of a card with no free memory for \
              the draft's pages, which a model that fills the card reaches only past 16,384 \
              positions of several long sequences. Every growth of the store past the cap is \
              refused the same way: the draft's own asks by skipping, and a state's save, \
              restore or share (a door that does not ask first) by name as the request's \
              refusal, not the engine's, so a sequence longer than the cap keeps no \
              end-of-request snapshot while it is set. Unset the engine reads no cap.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: LANE_PREFETCH,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("off"),
        doc: "Host union, a prompt batch's row-lane passes (Q4_K, Q5_K and Q6_K stacks, \
              calls wider than 8 columns): `on` has each 8-row group's pack prefetch the \
              next group of its participant's range toward L2, a slice a super-block \
              (`qdot::pack_lanes`' `next`); `off` packs without it, the same-binary arm. \
              Both write the same bits. `generate_glm5next` acts on it and prints the value \
              the union holds as its `load` record's `lane_prefetch`; every other binary \
              runs the default and refuses the name set.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: HOST_LANES,
        class: Class::A,
        kind: Kind::Words(&["flat", "ccd"]),
        default: Unset::Is("ccd"),
        doc: "Host tier, the decode step's one-column leg and the verify leg's step union: \
              `ccd` lays each pass's units over the pool's CCDs (each CCD's participants \
              take that CCD's share of every matrix, and take from the other CCDs' lanes \
              only once their own are done) where the pool has a CCD map, which takes the \
              calling thread pinned (`BLOOMERY_PIN_MAIN`, default on) and every worker \
              pinned — an unpinned run has none and runs flat whatever this says. `flat` \
              cuts every matrix's units end to end into one lane a participant, the \
              same-binary arm. Both write the same bits. Acted on by the binaries that pin \
              their main thread: `generate_ds41`, `bloomery-chat`, and the ds41, qwen38, \
              glm and mimo2 seats of `bloomery-serve` (`bloomery-serve-ds41`, \
              `bloomery-serve-qwen38`, `bloomery-serve-mimo2`); every other binary that parses its levers runs \
              the default and refuses the name set, and `bloomery-decode` and \
              `bench_v41_host`, which do not read it, run the default.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: GEN_SLOTS,
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: GEN_SLOTS_MAX,
            trim: false,
        },
        default: Unset::Is("1"),
        doc: "`generate_qwen3moe` on a whole-card qwen3moe or qwen35moe file or a qwen4exp file, and \
              `generate_ds41` (V4.1): N streams decoded in one pass (`GpuModel::step_slots`). \
              Each arm's ids are N windows of equal length, window j prefilled into slot j; then \
              `-n` − 1 rounds of one pass of a row a slot, each slot fed its own argmax. Under \
              `--time` a round prints `time pass <r> ms= positions=N kind=slots` (the depth \
              runners' aggregate row: Σ positions / Σ ms). 1 is the one-sequence run, the \
              same-binary arm. N past the body's pass rows (`SlotRows::MAX_ROWS`: 8 for qwen3moe, \
              qwen35moe and qwen4exp, 2 for V4.1) and an id count N does not divide are refused by name. \
              `generate_qwen3moe` prints every slot's ids as `step` lines ending in `slot=<j>`, \
              plans a qwen4exp load for N resident sequences, and refuses N ≥ 2 on a placed \
              qwen3moe or qwen35moe load, a qwen4exp run that drafts \
              (`BLOOMERY_DRAFT=off` runs it plain), and beside `--prompt`, `--seed-depth`, \
              `--last-step`, `--logits`, `--dump-taps`, and on a qwen4exp file \
              `BLOOMERY_STEP_STATS` and `BLOOMERY_ROUTE_TRACE`. `generate_ds41` loads a plan of N \
              resident sequences, runs each slot's window as the plain run's prompt call, prints \
              each slot's records in slot order, and refuses N ≥ 2 beside `BLOOMERY_DRAFT`, \
              `BLOOMERY_CHECK_FINITE`, `BLOOMERY_STEP_STATS` and `--logits`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: FORCE_IDS,
        class: Class::D,
        kind: Kind::FileAt,
        default: Unset::Means("each row's argmax, the greedy ids"),
        doc: "`generate_qwen3moe` on a qwen3moe, qwen35moe or qwen4exp file, greedy, one stream: \
              `<path>:<offset>` takes every generated id from a file of ids, one a line, from the \
              line `offset` on (the file's first `offset` lines are skipped; a corpus runner's \
              `continue` is its prompt's length), whatever the row's argmax. Generated token 0 is \
              the file's first id and every id after it the next, on the plain path and under \
              `BLOOMERY_DRAFT=mtp`, where a proposal is kept exactly while it matches the file, \
              so a drafted run and a plain run decode one id stream and differ only in the \
              passes they run (a verify's batched rows round differently from a one-row step, so \
              their greedy ids part otherwise, and a paged plan's cost of a token depends on its \
              routing). The file holds at least `-n` ids from `offset`, and with a draft the \
              window's rows less one more, or the run is refused by name before the load. Refused \
              by name beside `BLOOMERY_GEN_SLOTS` past 1 (the slots pass takes each slot's \
              argmax) and `--dump-taps`; this CLI has no sampler to refuse. `generate_ds41` takes it \
              on its plain steps, each arm from the line `offset` on, and refuses it by name \
              beside a draft, the finite probe, several slots and `--ignore-eos`. The ids are \
              not the model's: an accuracy or text reading of a forced run is void.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: SCREEN,
        class: Class::C,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "The start screen of `bloomery-serve` (`serve::screen`): `on` draws it on stderr \
              once the server listens, a view for a person over the record lines the start \
              printed (where the model went, its context and slots, the address); `off` \
              leaves the record lines alone. It is drawn only when stderr is a terminal, so \
              piped stderr never shows it, whatever this says. `NO_COLOR` (set and not empty) \
              or `TERM=dumb` draws it without colour; `COLORTERM=truecolor` (or `24bit`) draws \
              its colours in 24 bits, any other terminal in the 256-colour cube; `TERM=dumb` \
              or a locale whose first set variable of `LC_ALL`, `LC_CTYPE` and `LANG` names \
              no UTF-8 draws it in plain ASCII. `on` also lets `d` open the live view \
              (`serve::live`) while the server serves, on the alternate screen, `q` or `Esc` \
              closing it; it takes keys only when stdin and stderr are terminals, the process \
              is the terminal's foreground group and `TERM` is not `dumb`, and only then does \
              a screen name the key. Every seat of `bloomery-serve` acts on it, and so do the \
              per-model binaries that are its seats and `bloomery-serve-metal`, which draws \
              no start screen and names the key on a line of its own.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: SCHEMAJUMP,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "Structured output (`response_format` `json_schema`, a forced `tool_choice`) on a \
              server: `on` feeds each run of ids the program fixes (forced text, the rest of a \
              chosen option) as one prompt call, the jump arm, and reads the next decision from \
              the row of the step that closes the run; `off` is the step arm, one `next` an id. \
              Both arms pick the largest allowed logit at every decision and feed every id they \
              take, so they differ in the engine calls and, by the engine's batch rounding, \
              possibly in the bits of a decision's row. A request that asks for probabilities \
              takes the step arm whatever this says. A request's `timings.constrained` counts \
              the calls of the arm it took. A server takes it as \
              `serve::SlotConfig::schema_jump`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PROMPT_YIELD,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "A server of two slots and more that steps its busy slots together: `on` runs a long \
              prompt that starts beside a slot that is generating or reading a long prompt as \
              several engine calls, one a round over all such prompts in turn, with a decode round \
              of the other slots between two of them. The seat says where a call may be cut: \
              on a grid of positions that leaves the bits (Qwen3.8), or at the ends of the \
              engine's own passes (`serve::Engine::prompt_passes`). `off` runs every prompt as one \
              call, which the other slots wait for, the same-binary arm. A seat that names no cut, \
              and one whose slots take the engine in turns, runs every prompt whole whatever this \
              says. A server takes it as `serve::SlotConfig::prompt_yield`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PREPARE_Q8,
        class: Class::M,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "`prepare`: `1` writes each BF16 or F32 matrix its checkpoint map reads as Q8_0 (the \
              attention and linear-attention projections, the shared expert, the PLE key and \
              value, the hyper-connections' down and up, the head and the token embedding) as \
              ggml's reference Q8_0; `0` keeps each single BF16 matrix as stored and refuses \
              F32 matrices read as Q8_0. BF16 and F32 expert stacks are refused, and the \
              quantized tensors (NVFP4, MXFP8, FP8) keep their stored blocks, under both \
              values. The rewrite is lossy: on \
              `nvidia/Qwen3.8-Flash-Next-NVFP4` at fc694b54, the checkpoint's own f32 forward \
              with its BF16 projections rounded to Q8_0 is at a KL divergence of 4.288e-02 from \
              the forward with them as stored, at the last of the five positions of the \
              batch set, and 4.181e-02 at position 3,000 of the D3K set (refset \
              `hf-qwen4exp-nvfp4`, the `_bf16` sets against the others), so it is asked for, \
              never a default. `--keep-bf16`, which asks for the stored form, is refused \
              beside it.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: AUTOTUNE,
        class: Class::A,
        kind: Kind::OnOff,
        default: Unset::Is("on"),
        doc: "A server's load-time kernel picks (`bloomery_gpu::autotune`): `on` times, after the \
              load and before any capture, the bit-equal ways to run each kernel signature the \
              model's weights reach (today: the MXFP8 gemv at four to eight columns), keeps a way \
              only where it beats today's rule on every repeat by more than the repeats' spread, \
              and keeps each pick in the cost store (`$BLOOMERY_COSTS`) under the card, the \
              driver, the build and the signature, so a later load reads it and times nothing; \
              `off` runs today's rule with no timing and no store read or write. The ways give \
              the same bits. The load prints each pick and the wall; `/props`' `engine.autotune` \
              lists them. A seat's `--autotune` replaces it.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: INK2_DENSE,
        class: Class::A,
        kind: Kind::Words(&["bf16", "q8_0"]),
        default: Unset::Is("q8_0"),
        doc: "Inkling 2's dense weights when the model opens from its official checkpoint \
              folder (`model_hf::folder::open_with`): `bf16` keeps the attention projections, \
              the token embedding and the head as the folder stores them, two bytes a weight, \
              read by the BF16 kernels (`norm_proj_bf16_f32`, `bf16_gemv`, `bf16_mma_gemm`); \
              `q8_0` writes each of them as ggml's reference Q8_0 at load (the rewrite \
              `BLOOMERY_PREPARE_Q8=1` writes), read by the Q8_0 kernels. The rewrite is lossy. \
              The sink and conv projections stay BF16 and the experts keep their stored NVFP4 \
              and MXFP8 blocks under both words; a GGUF file is read as it stores its tensors. \
              `q8_0` is the default, the faster arm on a step that reads its dense weights; `bf16` \
              and `q8_0` are the same-binary arms. Read where the folder opens.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: INK2_PASSES,
        class: Class::C,
        kind: Kind::Count {
            min: 1,
            max: INK2_PASSES_MAX,
            trim: false,
        },
        default: Unset::Means("the checkpoint's own `num_passes`"),
        doc: "The passes Inkling 2's middle layers run, 1 to 5, for the official checkpoint folder \
              and the GGUF file of either loop. The variable-loop research checkpoint \
              (`loop_config.is_varloop: true`, thinkingmachines' `TML-d24-varloop-research`) was \
              trained on those counts and post-trained at 3, its `num_passes`; the card warns of \
              unpredictable output at another count. The fixed loop (the Mini, `num_passes` 3) takes \
              the same range as an experiment: its output at a count other than its own is not \
              guaranteed, and a count that differs from the checkpoint's own is noted on stderr. \
              A pass past the first merges the previous pass's banked blocks into each core \
              sublayer's input through the same message queries and controllers, which no tensor \
              indexes by pass (the two query tables hold two rows a core layer, the controllers \
              sit on the core layers), so every count reads the one set of weights; each pass \
              keeps its own cache slots, so a step walks `12 + 12 · passes` visits and the KV \
              stores and the plan follow the count, and one pass has no message at all. \
              `BLOOMERY_INK2_LOOPCD_REF` is held to the overridden count. Unset runs the \
              checkpoint's own `num_passes`, bit for bit. Read where the folder opens, in the \
              Inkling 2 folder reader, and over the GGUF header in the seat; the `load` line \
              prints `passes=`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: METAL_MX8,
        class: Class::A,
        kind: Kind::Words(&["quads", "rows"]),
        default: Unset::Means("`quads` on an Inkling 2 run"),
        doc: "`generate_metal` and `bloomery-serve-metal` on an Inkling 2 official checkpoint \
              folder: the layout the MXFP8 coda's routed expert stacks (stored layers 20 to 23, \
              the four coda visits of a step) are loaded in. `quads` (unset) holds four groups' \
              codes interleaved a lane (a SIMD group loads 128 contiguous bytes for four \
              groups) and reads them with an integer decode, in the decode mat-vec and the \
              prompt pass's grouped tiles; `rows` is the 33-byte group of the folder's own \
              order and the mat-vec that decodes with `exp2`, the same-binary arm. Same bytes, \
              same launches, the same per-lane sum order: the output bits, the logits and the \
              fault words are the same under both words (a difference is a defect). The stacks \
              are written once at the load, one layout a session, so no setter changes it \
              between calls. Refused by name on a file that is not an Inkling 2 one.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: INK2_PASS_ACT,
        class: Class::A,
        kind: Kind::Words(&["full", "gate-up", "exact"]),
        default: Unset::Is("full"),
        doc: "Inkling 2: the form the prompt pass hands its routed-expert GEMMs on the layers \
              whose experts are NVFP4, on a build with the native FP4 product. `full` (the \
              default, the faster path) quantizes the rows to FP4 (E2M1 codes, one UE4M3 scale \
              a 16 values) before the gate·up and the down GEMMs, which run on the card's FP4 \
              tensor-core product: W4A4. `gate-up` does that for the gate·up GEMM and keeps the \
              down GEMM's rows in 8 bits, W4A8, so it gives back part of the speed for a smaller \
              change to the outputs. `exact` keeps every routed GEMM on 8-bit rows, W4A8, the \
              pass as it ran before the FP4 rows. An accuracy lever, opt-in: the default is the \
              faster path, `full`, whose prompt-pass outputs differ from `exact`'s by FP4's \
              per-block rounding. The cost: one layer's route block against the 8-bit step \
              leg reads rel-L2 1.1 % under `exact`, 14.8 % under `gate-up` and 17.4 % under \
              `full` (gate-inkling2-pp, the fixture's experts, seeded rows: bands that catch a \
              bug, not a quality figure). The speed: `full` is the fastest and `exact` the \
              slowest, `gate-up` between them (its place is derived, not measured). Only the \
              prompt pass reads it, and with it the recall draft's wide window \
              (`BLOOMERY_RECALL_WIDE`, a prompt pass over the window's rows); a decode step, a \
              captured verify's rows (2 to 8) and a layer whose experts are not NVFP4 run the \
              same under every word. Changeable \
              between calls of one loaded model through `GpuModel::<Body>::set_pass_act`, the \
              environment value the initial one. Nothing changes where the build has no native \
              FP4 product.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu/src/arch/inkling2/body.rs",
                    item: "set_pass_act",
                },
            },
        },
    },
    LeverSpec {
        name: PROJ_ACT,
        class: Class::A,
        kind: Kind::Words(&["q8", "fp4"]),
        default: Unset::Means("`fp4` where the load can run it, else `q8`"),
        doc: "The rows a prompt pass hands its NVFP4 attention projections (q, k, v, output gate and \
              O of the 128-wide heads; the Glimmer seat reads it), on a build with the native FP4 \
              product. `fp4` quantizes the rows to FP4 (E2M1 codes, one UE4M3 scale a 16 values, taken \
              from the rows themselves) for the card's FP4 tensor cores, W4A4, the form the dense \
              block's GEMMs of the same pass already read; `q8` keeps the rows in 8 bits on the integer \
              product, W4A8. Unset runs `fp4` where the load can (NVFP4 projections, a build with the \
              FP4 product, a prompt pass) and `q8` elsewhere; the seat's load line names the word that \
              runs (`proj_act`). An accuracy lever: `fp4` is the faster path and rounds the rows more \
              coarsely, so a prompt's first token and the K/V it leaves differ slightly from `q8`'s. \
              Only units past the gemv's 8 rows read it; a decode step and a verify's rows run the same \
              under both words. A named `fp4` stops the load by name where nothing could read it: \
              projections that are not NVFP4 (a GGUF file), a build without the FP4 product, or \
              `BLOOMERY_PREFILL=steps`. Changeable between calls of one loaded model through \
              `bloomery_gpu_glimmer::set_attention_fp4`, the environment value the initial one.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu-glimmer/src/body.rs",
                    item: "set_attention_fp4",
                },
            },
        },
    },
    LeverSpec {
        name: PASS_ROWS,
        class: Class::A,
        kind: Kind::Words(&["512", "1024", "2048"]),
        default: Unset::Means(
            "2048 where `BLOOMERY_PASS_MLP` runs a fused word, else 512; 512 on an integrated card",
        ),
        doc: "The rows a unit of the prompt pass holds (the Glimmer seat reads it). `512` is the common \
              prompt batch, which a window layer's ring keeps room for. A wider unit is \
              appended to the K/V stores and attended in chunks of 512 rows where the layer has a ring, and \
              every matrix product runs over all its rows. Beside `BLOOMERY_PASS_MLP=split` it holds the \
              gate, up and SwiGLU rows of the whole unit, about 430 MB more than 512 rows; beside a fused \
              word it holds none of them and takes less than 512 rows on `split`. Unset is 2,048 rows \
              beside a fused word and 512 beside `split`, and 512 on an integrated card (GB10), where no \
              fused arm has been run; the seat's load line prints the count (`pass_rows`). Refused by name beside host layers and \
              beside `BLOOMERY_PREFILL=steps`.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PASS_WEIGHTS,
        class: Class::A,
        kind: Kind::Words(&[
            "file",
            "fp4",
            "fp8",
            "fp8-shared",
            "int8",
            "fp4-weights",
            "fp4-rows",
        ]),
        default: Unset::Means(match PassWeights::UNSET_QWEN38 {
            PassWeights::Fp8 => {
                "`fp4` where a Glimmer or a Qwen3.8-27B load can run it and no matrix is finer than Q4_K, `fp8` where a \
                 Flash-Next load can run it, else `file`"
            }
            PassWeights::Fp8Shared => {
                "`fp4` where a Glimmer or a Qwen3.8-27B load can run it and no matrix is finer than Q4_K, `fp8-shared` \
                 where a Flash-Next load can run it, else `file`"
            }
            PassWeights::Int8 => {
                "`fp4` where a Glimmer or a Qwen3.8-27B load can run it and no matrix is finer than Q4_K, `int8` where a \
                 Flash-Next load can run it, else `file`"
            }
            _ => {
                "`fp4` where a Glimmer or a Qwen3.8-27B load can run it and no matrix is finer than Q4_K, else `file`"
            }
        }),
        doc: "What the matrix products of a long prompt unit read where a site is a low-bit K- or I-quant or \
              Q2_0 (the Glimmer seat reads it, a dense Qwen3.5 to Qwen3.8 load and a Flash-Next one). `file` reads the file's \
              values, the exact option. `fp4` rounds each such matrix to NVFP4 on the card once a unit of 128 rows \
              or more, into a scratch the layers take turns in, and reads that with FP4 rows: faster, and an \
              accuracy lever, since a prompt's K/V then comes from rounded weights and rows. Steps, short \
              units and verify passes read the file's values under either word, and Q8_0 sites do everywhere. \
              What `fp4` costs, on Muse Glimmer 1.5 GSQ-RCO IQ3_XXS and an RTX 5090: over 30 documents of up to \
              16,384 prompt ids, a mean KL divergence of 0.0100 nat from the exact rows where `file` stands at 0.0014 \
              and a perplexity ratio of 1.0037 +- 0.0025; at 65,536 ids, six documents against `file`, 0.0114 and \
              1.0097 +- 0.0050 (the worst two, technical documents, 0.0161 and 1.024). Against `file` up to 16,384 ids, its \
              IQ2_S file stands at 0.0097 and 1.0062 +- 0.0029, its Q4_K file at 0.0143 and 1.0037 +- 0.0046 (at 65,536, \
              0.0131 and 1.0042 +- 0.0079). \
              `fp8` and `fp8-shared` round a matrix to MXFP8 instead, under 8-bit rows: slower than `fp4`'s product, faster \
              than the file's, and closer to it. A Flash-Next load takes the two and `int8`, and refuses the `fp4` words, which move its \
              answers too far (a mean KL divergence of 0.052 over the mixers alone). `fp8-shared` reads the shared expert's gate \
              and up so, `fp8` the mixers' projections too, each in every unit of 128 rows or more at any prompt length; the \
              other sites read the file. Against `file`, over GSQ-RCO IQ3_XXS: `fp8-shared` 0.0081 nat, `fp8` 0.0169. At units of \
              4,096 rows the first takes about 14 MB of the card and the second 107 MB, which the plan takes from the card's \
              experts. `int8` reads the matrices `fp8` does and the BF16 downs of a layer's two hyper-connections, \
              each value rounded to the nearest of 255 levels of one f32 scale a 256 values, as are the rows they \
              multiply: the product takes `fp8`'s time or less and its codes are off by a fifth as much [measured on \
              an RTX 5090: 444 us against `fp8`'s 471 and the file's 1,360 over 10,240 by 2,560 Q6_K values and 4,096 \
              rows, 0.0068 off the exact product against 0.0341 and 0.0038], but for a block one value stands far \
              over, which a prompt call's `stat int8` line counts. From a BF16 reading of the same 10 prompts, `file` \
              stands at a mean KL divergence of 0.00738 nat, `int8` at 0.00871 (before the connections' downs joined \
              it) and `fp8` at 0.01588. At units of 4,096 rows it takes about 112 MB of the card [derived]. Unset, a \
              Flash-Next load that cannot run the word this row's \
              default names runs `file`, and so does one whose every routed expert is on the card only without the copies \
              (`no-room`); a load with experts on the host keeps the copies, and its load line counts the experts they keep \
              there (`pass_weights_moved`), as it does for a named word, which always takes its room. Qwen4-35B-A3B, which \
              runs the same layers, was not scored under these words and runs `file` unset. Under any word but `file` a \
              prompt's answer depends on where its calls are cut too: a unit under 128 rows reads the file. On a dense \
              Qwen3.5 to Qwen3.8 load `fp8` is `fp4`, and the matrices a prompt past 16,384 ids leaves at the file's values are \
              read as MXFP8, a form not scored; it refuses `fp8-shared` and `int8`. A Glimmer load leaves none and refuses the three. \
              Unset, a Glimmer load runs `fp4` where it can and `file` elsewhere: a build with no native FP4 \
              product, dense blocks that are NVFP4 as they are or of a type with no twin, a projection or a dense block of a \
              type finer than Q4_K (Q5_K, Q6_K; k and v at Q8_0 aside), an integrated card (GB10), a named \
              `BLOOMERY_PASS_MLP=split`, layers on the host, or a card that holds what the start asks for without the \
              scratch alone. The load line says why (`pass_weights_why`). \
              On a dense Qwen3.5 to Qwen3.8 load `fp4` goes by where the prompt ends: up to 16,384 ids every low-bit \
              matrix is read as NVFP4, past it the delta layers' matrices and the attention's k and v keep the file's \
              values in every unit of that prompt. Unset, a Qwen3.8-27B load runs it where it can, held as a Glimmer load is, and \
              any other of those models runs `file`. On Qwen3.8-27B IQ3_XXS against `file`: 0.0104 and 1.0029 +- 0.0026 over 30 \
              documents of up to 16,384 ids; at 65,536 ids, fifteen documents, 0.0064 and 1.0025 +- 0.0026 for a prompt sent \
              at once, 0.0064 and 1.0083 +- 0.0037 for one whose first 16,384 ids an earlier turn read. \
              With `fp4` the dense blocks run the fused launch \
              (`BLOOMERY_PASS_MLP`) and a unit is 2,048 rows unless `BLOOMERY_PASS_ROWS` says otherwise; the scratch \
              is about two dense matrices at 4.5 bits a value. A named `fp4` stops the load by name where the build \
              has no native FP4 product, where a dense site has no such type, beside `BLOOMERY_PASS_MLP=split`, \
              beside host layers, and beside `BLOOMERY_PREFILL=steps`. The seat's load line prints the word \
              (`pass_weights`). Two words measure `fp4`'s two roundings apart and are slower than it, on the \
              split launches and 512-row units: `fp4-weights` reads the NVFP4 matrices with 8-bit rows, `fp4-rows` the \
              file's values with rows rounded to FP4.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: PASS_JOIN,
        class: Class::A,
        kind: Kind::Words(&["split", "fused"]),
        default: Unset::Means(
            "`fused` where the load can run it, else `split`; `split` on an integrated card",
        ),
        doc: "How a prompt pass ends a sub-layer where the next one's NVFP4 products read FP4 rows (the \
              Glimmer seat reads it; units of more than 8 rows). `split` runs the residual join, the next \
              norm and its FP4 rounding as three launches with the normed rows written between them; \
              `fused` runs them as one, which writes the joined rows and the FP4 columns, bit for bit the \
              three launches'. Unset runs `fused` where the load can (a prompt pass, the native FP4 \
              product and NVFP4 at every dense site) on a card with memory of its own, and `split` on an \
              integrated one (GB10), where no fused arm has been run; the seat's load line names the word \
              that runs (`pass_join`). The join before an attention on 8-bit rows \
              (`BLOOMERY_PROJ_ACT=q8`) stays split. A named `fused` stops the load by name where the load \
              cannot run it, and a named word of either kind stops it beside `BLOOMERY_PREFILL=steps`. Changeable between calls of one loaded model through \
              `bloomery_gpu_glimmer::set_pass_join`, the environment value the initial one.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu-glimmer/src/body.rs",
                    item: "set_pass_join",
                },
            },
        },
    },
    LeverSpec {
        name: SLOT_ROWS,
        class: Class::A,
        kind: Kind::Words(&["fast", "exact"]),
        default: Unset::Means("`fast`"),
        doc: "How a pass of several busy slots computes its rows (the Glimmer seat reads it). `fast` runs \
              them on the products that read each weight once for all the rows, whose rounding differs \
              from a one-row step's, so a chat's text can part from the text it gets alone. `exact` runs \
              each row as its step does, bit for bit, at a lower rate the more slots are busy. A round \
              that steps its slots in turn gives the exact rows under either word. Changeable between \
              calls of one loaded model through `bloomery_gpu_glimmer::set_slots_exact`, the environment \
              value the initial one.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu-glimmer/src/body.rs",
                    item: "set_slots_exact",
                },
            },
        },
    },
    LeverSpec {
        name: PASS_MLP,
        class: Class::A,
        kind: Kind::Words(&["split", "fused", "fused-tiles"]),
        default: Unset::Means(
            "`fused` where the load can run it, else `split`; `split` on an integrated card",
        ),
        doc: "How a prompt pass's dense block runs its gate, up and SwiGLU where its sites are NVFP4 and \
              the build has the native FP4 product (the Glimmer seat reads it; units of more than 8 \
              rows). `split` runs the gate GEMM, the up GEMM and the SwiGLU with the down's quantizer as \
              three launches. `fused` runs them as one, which stores the down's \
              FP4 rows alone, its blocks ordered so that each weight byte leaves the card's memory once \
              a unit; `fused-tiles` is the same launch in the order a routed expert block takes, for the \
              A/B. An accuracy lever: the fused launch rounds the same 8-bit SwiGLU rows to FP4 under a \
              power-of-two scale a row, the split one under the row's largest scale, so a prompt's K/V \
              differs slightly. `fused` and `fused-tiles` write the same bytes. Unset runs \
              `fused` where the load can on a card with memory of its own, and `split` on an integrated \
              one (GB10), where no fused arm has been run; low-bit dense blocks take `fused` where the pass reads them \
              as NVFP4 (`BLOOMERY_PASS_WEIGHTS=fp4`). The seat's load line names the word that runs \
              (`pass_mlp`), and why where unset runs `split` (`pass_mlp_why`). A \
              named fused word stops \
              the load by name where the load cannot run it, and any named word beside \
              `BLOOMERY_PREFILL=steps`. Changeable between calls of one loaded \
              model through `bloomery_gpu_glimmer::set_pass_dense`, the environment value the initial one.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu-glimmer/src/body.rs",
                    item: "set_pass_dense",
                },
            },
        },
    },
    LeverSpec {
        name: PASS_ATTN,
        class: Class::A,
        kind: Kind::Words(&["rows", "tiles"]),
        default: Unset::Means("`tiles` where the load can run it, else `rows`"),
        doc: "How a prompt pass's attention walks its keys (layers of 128-wide heads; the Glimmer seat \
              reads it). `tiles` runs units of 48 rows or more on the card's tensor cores, a key read \
              once for 64 query rows; `rows` runs each query row's window by itself, the step's kernel. \
              Unset runs `tiles` where the load can (a prompt pass, and a layer whose heads and key \
              store the walk serves) and `rows` elsewhere; the seat's load line names the word that runs \
              (`pass_attn`). An accuracy lever: `tiles` is the faster path and rounds the query rows and \
              the attention weights to f16, so a prompt's first token and the K/V it leaves differ \
              slightly from `rows`'s, and at a very long context a key whose weight is under 2^-25 of its \
              row's largest counts as zero. Layers with a quantized K/V cache, decode steps and a \
              verify's rows run the same under both words. A named `tiles` stops the load by name beside \
              `BLOOMERY_PREFILL=steps` or where no layer admits the walk. Changeable between calls of one \
              loaded model through `bloomery_gpu_glimmer::set_attention_tiles`, the environment value the \
              initial one.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu-glimmer/src/body.rs",
                    item: "set_attention_tiles",
                },
            },
        },
    },
    LeverSpec {
        name: INK2_LOOPCD,
        class: Class::A,
        kind: Kind::Decimal {
            places: INK2_LOOPCD_PLACES,
            min: 0,
            max: INK2_LOOPCD_MAX,
        },
        default: Unset::Is("0"),
        doc: "Inkling 2: LoopCD-Hidden's strength, the ω of `h' = h + ω (h − h_b)` (arXiv \
              2610.02185, the hidden-state form). Before the coda's first layer reads the stream \
              past the looped core's last pass, the stream becomes `h'`: `h` that stream, `h_b` \
              the core's output after pass `BLOOMERY_INK2_LOOPCD_REF`, saved once at that pass's \
              end. The step, a verify's rows and the prompt pass run the same rule \
              (`arch/inkling2/body.rs`). Off unset and at 0: no copy and no launch of it in any \
              walk. An accuracy lever, opt-in: on, a step adds one copy and one launch over the \
              hidden width, so the default is the faster path. Changeable between calls of one \
              loaded model through `GpuModel::<Body>::set_loopcd`, the environment value the \
              initial one; a captured chain is captured again at the next step. Refused by name \
              where it is read: a value past 2. Refused by name where it is applied: a file whose \
              trunk does not loop, and a reference pass with no pass after it \
              (`BLOOMERY_INK2_PASSES` at or below the reference).",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu/src/arch/inkling2/body.rs",
                    item: "set_loopcd",
                },
            },
        },
    },
    LeverSpec {
        name: INK2_LOOPCD_REF,
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: 2,
            trim: false,
        },
        default: Unset::Is("1"),
        doc: "Inkling 2: the pass whose output is LoopCD-Hidden's reference, `h_b` \
              (`BLOOMERY_INK2_LOOPCD`), pass 1 or 2. Unset, 1. Changeable between calls of one \
              loaded model through the same setter as the strength. A loop of as many passes has \
              no pass after its reference, so the pair is refused by name where it is applied \
              (`BLOOMERY_INK2_PASSES` at or below the reference). It does nothing while the \
              strength is unset or 0.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Runtime {
                setter: Setter {
                    file: "crates/gpu/src/arch/inkling2/body.rs",
                    item: "set_loopcd",
                },
            },
        },
    },
    LeverSpec {
        name: RECALL_WIDE,
        class: Class::A,
        kind: Kind::Words(&["off", "24", "32"]),
        default: Unset::Means(
            "32 where the Inkling 2 seat serves the recall draft on the whole-card load and the \
             card holds the window's rings there and at the context served, the captured \
             verify's 8 elsewhere",
        ),
        doc: "Inkling 2, the recall draft (`BLOOMERY_DRAFT=recall`, or the unset word where it \
              resolves to recall before the plan): the rows of the draft's verify window, `24` \
              or `32`; `off` keeps the captured verify's 8. Unset is `32` on the whole-card \
              load, and the 8 where the card cannot hold the 32-row window's conv rings beside \
              the plan, at the floor context or at the context asked (a `--ctx` the 8-row plan \
              holds and the 32-row plan does not serves the 8; the `draft rule` record names \
              the window it took) or the draft is not recall (DSpark, lookup, off, and an unset \
              word's DSpark draft that yields to recall once the plan is short of the card: \
              that load is planned with no window). A set `24` or `32` beside any other draft \
              word, or with `BLOOMERY_DRAFT` unset (the word that resolves to recall as well), \
              is refused by name, and one the plan at the context asked does not hold is \
              refused naming the lever; `off` is taken beside any word. A window is \
              verified as one eager prompt pass (the prompt pass's kernels, its head over the \
              rows in groups of eight), beside the captured verifies of 2 to 8 rows, and the \
              width chooser rates the widths 1 to 7 ids and the window's, so a proposal that \
              does not pay the window runs a captured verify and a text with no long copy \
              leaves the window. The window's rows are the prompt pass's rows, not the \
              one-token step's: the window is **a different greedy path**, and `off` is the \
              step's own. Measured on teacher-forced rows, a row's argmax departs from the \
              step's on about 1 row in 943 (10 of 9,456 rows at the default `full` pass word; \
              Inkling 2 Mini UD-Q4_K_XL on an RTX 5090, two whole-file rewrite tapes of depth \
              4,360 and 5,095; 0 departures for the captured 8-row verify). That counts the \
              rows the pass itself gets differently; a kept row of the pass also writes its \
              own K and V into the stores, so a served stream departs sooner and by more than \
              the rate says: the later rows read the pass's values, not the step's. The state \
              the windows leave is exactly the state of a pass over the kept rows \
              (`gate-inkling2-pp`), so the departure is the pass's arithmetic and nothing \
              carried across windows. Which rows go through the pass follows the chooser's \
              measured wall, so two runs of one request can differ; `BLOOMERY_MTP_WIDTH=fixed` \
              verifies every proposal as one window and reads no clock. A request that samples \
              runs plain steps. Near the end of the context a window that does not fit gives way \
              to plain steps: up to 31 positions where `off` has up to 7. Each visit's \
              short-conv ring holds the conv's reach and the window (3 + 8 = 11 rows `off`, 27 \
              at `24`, 35 at `32`), so a rollback of up to that many positions below the written \
              end finds every input its next step reads: the seat's rollback and its prefix keep \
              reach that deep, and the plan counts the ring at that size (`off` counts what it \
              always did). The rings cost 20.4 MB (`24`) or 30.7 MB (`32`) of card memory on \
              the Mini [derived: 48 visits · 6,656 channels · 4 B · the rows past 8]. Read where \
              the seat plans and opens the model; refused by name where a word is none of the \
              row's.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ROUTE_RESIDENT_BONUS,
        class: Class::A,
        kind: Kind::DecimalOrRamp {
            places: ROUTE_RESIDENT_BONUS_PLACES,
            min: 0,
            max: ROUTE_RESIDENT_BONUS_MAX,
        },
        default: Unset::Means(
            "0.3 on a DeepSeek V4.1 decode whose layers keep some of their experts on the stage \
             card, with a draft or without (0.1 beside an expert tier card; the ramp 0.15:0.70 on a \
             pyramid file); 0 on a load that keeps all or none of a layer's experts on the stage \
             card, in the other families and in a binary that does not act on the lever",
        ),
        doc: "Routed MoE decode on a load that keeps a hot subset of experts on the card \
              (DeepSeek V4.1's step and pair rows; the decode rows of the bodies on the common \
              routed block that take it, GLM-5.4's and Ling 3.3's; a qwen4exp file's of 512 experts a \
              layer, Qwen3.8-Flash-Next): a bias toward the experts that are on \
              the stage card at that moment. Takes a single decimal λ (0 to 100, at most 3 places) \
              or a linear per-layer ramp `lo:hi` (e.g. `0.15:0.70`, interpolated from the first \
              routed layer at `lo` to the last at `hi`). The rule, per routed layer and decode step: the \
              router's selection value of expert `e` is `score[e] + (file_bias[e] + λ_l · r[e])`, \
              `r[e] = 1` when the layer's stage-card slot map holds `e` in a card slot and 0 \
              otherwise (an expert on a tier card or on the host is 0), and the top-k is taken \
              over those values with the router's own tie rule. A router that keeps the best groups \
              of experts first (Ling 3.3's) chooses the groups by the file's bias alone, and the bonus \
              enters the choice within them: at one KL that moves more picks to the card than a bonus \
              the groups see. The bonus steers the choice \
              only: the picked experts' gate weights are computed from their unbiased scores, \
              renormalized over the picked set, exactly as the model's rule does without it. \
              The bonus is on the selection value (score plus bias), not on the logit; V4.1's \
              score is √softplus, a non-negative number near 0 to a few, so λ of 1 outweighs most \
              of the spread. The map is read on the device each step, so a residency flip \
              (`BLOOMERY_RESIDENCY`) is seen by the next step's router, in a captured graph too. \
              One launch a routed layer a step (n_expert f32 written) on V4.1, one a step for all \
              its layers on the common routed block; on the step, the pair and a draft's verify \
              rows only: the prompt pass, `BLOOMERY_PREFILL=steps` feeds excepted (those are \
              decode steps and take the bonus), keeps the file's bias. Set, it runs beside \
              `BLOOMERY_DRAFT` too: a verify row picks as the step at its position does, so the text is \
              the biased model's whatever the draft proposes. It is refused by name \
              on a router that selects by probability alone (a softmax entry, which has no selection bias: \
              Mistral-Large-4's; ERNIE 5.5's split sigmoid router takes the bias in place). A qwen4exp \
              router is a softmax too, and there λ (0 to 32) is on the logit: a launch behind the \
              router's, in each layer with experts on the card and a host leg, picks again with the \
              probabilities of the experts off the card taken at e^-λ, and weighs the picks by their own. \
              Unset, a V4.1 load takes 0.3 (0.1 beside an expert tier card, the ramp 0.15:0.70 on a \
              pyramid file) when some routed \
              layer keeps some, not all and not none, of its experts on the stage card, beside a \
              draft too; the picks leave the trained router's, more with λ. Unset resolves to \
              0, with no launch and no refusal, \
              on a load whose layers keep every expert or none on the stage card, \
              in every other family (ERNIE 5.5 takes no default: one score only, at one bonus) and in \
              a binary that does not list the lever among those it acts on; the `route bonus` record after the load names λ and why. \
              `0` or `0:0` is off: no launch, today's bias buffer and bits. A decimal or `lo:hi` ramp of at most 3 \
              places, 0 to 100.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ROUTE_TOPK,
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: ROUTE_TOPK_MAX,
            trim: false,
        },
        default: Unset::Means("the model's own k"),
        doc: "Routed MoE decode: the number of experts a decode step runs, k' of the model's k \
              (DeepSeek V4.1: 6). The step's router still ranks its k picks (the rank order is \
              fixed); the first k' of them run and the rest do not: their gate weights are \
              zero, the host leg skips them (no read, no heat in the residency counts, no host \
              pick in the census) and the card sum adds nothing for them. The k' weights are \
              renormalized as the model's rule does for its own k: `score / (Σ_{j<k'} score_j \
              + guard) · scale`, the sum in f64 in slot order, narrowed to f32. The prompt \
              pass keeps the model's k (it is a batch pass, `route_rows`); decode, step and \
              pair rows take k'. The census's `picks` count the picks that ran, so \
              `card` and `file` keep adding up. Refused by name above the model's own k, \
              beside `BLOOMERY_DRAFT`, and on a load with an expert tier card. Unset and k' \
              equal to the model's k: no launch and today's bits. An accuracy lever, opt-in.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ROUTE_MASK,
        class: Class::A,
        kind: Kind::File,
        default: Unset::Means("no expert is banned"),
        doc: "Routed MoE (DeepSeek V4.1, ERNIE 5.5): a sidecar of banned experts. One text line \
              a routed layer, `<layer> <id> <id> ...`; blank lines and `#` lines are skipped; \
              a line with no id, a layer given twice, an id twice in a line, a layer or id out of \
              range and a layer that bans so many that fewer than k remain are refused by name \
              at the load (`tools/route-mask.py` writes one from a census). A banned expert is \
              never picked, in the decode step and the prompt pass alike: its selection value \
              is the file bias plus -1e30, so the router's own top-k leaves it out (the router \
              keeps its values finite) and the gate weights renormalize over the picked set as \
              the model's rule does. The mask is a bias buffer per masked layer made at the \
              load: no launch of its own, and the bonus (`BLOOMERY_ROUTE_RESIDENT_BONUS`) adds \
              to it. A banned expert is never read from the host, never counted by the \
              residency rule and never streamed, because nothing routes to it; the plan still \
              sizes the card and the host for every expert (the host bytes of a mask are not \
              yet cut). Refused beside `BLOOMERY_DRAFT` and on a TP rank (their rows pick \
              without it). An accuracy lever, opt-in. Unset: no buffer, today's bits.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: ROUTE_CENSUS,
        class: Class::D,
        kind: Kind::Path,
        default: Unset::Means("no census"),
        doc: "Routed MoE (DeepSeek V4.1, ERNIE 5.5): the file the engine writes a routing census \
              to, the input of `tools/route-mask.py`. Per (routed layer, expert) the picks that \
              ran and the sum of their gate weights, over the decode steps and the prompt pass \
              both (`crates/gpu/src/route_dial.rs` `RouteCensus`): one added launch a router \
              launch, two device counters (u32 picks, f32 weights, atomic adds), no host lock \
              and no read per step. The table is read back and written (a new file renamed \
              over the old, so a reader never sees half of one) when a prompt call starts \
              and when the model is dropped; the file at any moment holds every call before \
              the last prompt call's start, plus the whole run after a clean exit. Format: `# \
              route-census v1`, `n_layer N`, `n_expert E`, `n_used K`, then `<layer> <expert> \
              <picks> <weight_sum>` for each cell with a pick. Runs add: census files are \
              merged by the tool. Under `BLOOMERY_ROUTE_TOPK` the tail slots are not counted. \
              Unset: no buffer, no launch, no write.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: REPLAY_POISON,
        class: Class::D,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "`gate_nemotron_h_moe_e2e`: its `replay_owns_its_scratch` clause. The captured \
              decode step's plain device allocations are read off its nodes' parameters; each \
              is filled with a poison right before a replay, and the replay's logits and argmax \
              are held bit for bit to the unpoisoned replay's, except a span that is state the \
              step reads before it writes (a scan state, a conv ring, a K or V plane) or a \
              load-time constant, each counted as the file's header derives. A span's non-zero \
              bytes at the load are written back after the poison: an input stays, and a zero \
              the replay reads without writing is shown. Off, nothing is read.",
        site: Site::Parsed {
            left: &[],
            phase: Phase::Load,
        },
    },
    LeverSpec {
        name: "BLOOMERY_POISON",
        class: Class::D,
        kind: Kind::Flag,
        default: Unset::Is("0"),
        doc: "Host tier: every `scratch` block starts as NaN, so a kernel that leaves a \
              cell unwritten fails the gates loudly.",
        site: Site::Direct {
            at: &[InPlace {
                file: OPS,
                round: R03,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_DEFER_QUANT",
        class: Class::T,
        kind: Kind::Flag,
        default: Unset::Means("the only path"),
        doc: "Was the host tier's caller-side quantization pre-pass, the twin the union \
              tests compare against.",
        site: Site::Retired {
            why: "the row dispatch quantizes its activations itself; the caller-side pre-pass \
                  is a test's oracle, picked by `ops::set_defer_quant`",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_STEAL",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "Host tier: a lane steals blocks of other lanes once its own are done; `0` \
              runs whole-lane blocks on home lanes only.",
        site: Site::Direct {
            at: &[InPlace {
                file: OPS,
                round: R03,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_STEAL_BLOCKS",
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: u64::MAX,
            trim: true,
        },
        default: Unset::Means("the only path"),
        doc: "Was the blocks a host-tier lane is cut into for stealing.",
        site: Site::Retired {
            why: "a lane is cut into four blocks, the const `STEAL_BLOCKS` of \
                  `crates/model/src/ops.rs`",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_EXPERT_LOG",
        class: Class::D,
        kind: Kind::Path,
        default: Unset::Means("no log"),
        doc: "CPU MoE: each block's routed expert ids are appended to this file \
              (`tools/ref/expert-union-dump.sh`).",
        site: Site::Direct {
            at: &[InPlace {
                file: "crates/model/src/moe.rs",
                round: R03,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_PROFILE",
        class: Class::D,
        kind: Kind::Count {
            min: 0,
            max: 2,
            trim: true,
        },
        default: Unset::Is("0"),
        doc: "CPU engine profiler: 1 times each call, 2 adds the stage split; \
              `bloomery-decode --profile` sets 1.",
        site: Site::Direct {
            at: &[
                InPlace {
                    file: "crates/model/src/profile.rs",
                    round: V2FENCE,
                },
                InPlace {
                    file: DECODE,
                    round: V2FENCE,
                },
            ],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_FLASH_SIMD",
        class: Class::T,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "CPU flash attention: `0` forces the scalar kernel, the twin the AVX2 kernel \
              is gated against.",
        site: Site::Direct {
            at: &[InPlace {
                file: ATTN,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_QDOT_AVX512",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "Host tier, Q4_K weights: `1` runs the one-column kernel, the tile and the \
              row lanes through their AVX-512 VNNI bodies on a CPU with AVX-512 F, BW and \
              VNNI; `0` keeps the AVX2 bodies, the same-binary arm. Both write the same bits. \
              Read once a process (`qdot::q4k_avx512`).",
        site: Site::Direct {
            at: &[InPlace {
                file: QDOT,
                round: ISA_OWNER,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_KV_PREFETCH",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "CPU flash attention: `0` turns a decode row's key prefetch hint off.",
        site: Site::Direct {
            at: &[InPlace {
                file: ATTN,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_HINT_STEP",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Means(
            "1 on Linux, 0 elsewhere (`STEP_HINT_DEFAULT` in `page_hint.rs`, the one owner)",
        ),
        doc: "Host run of a plan that pages routed experts through the file mapping (paged \
              bytes, no NVMe arena), a decode step's call: `1` hands the call's experts' spans \
              to a hint thread, which queues the pages the cache lacks (`mincore`, then \
              `MADV_WILLNEED` over the absent runs) while the lanes compute; `0` reads them as \
              they fault. Unset it is on where the advice is measured (Linux) and off elsewhere \
              (Windows runs `PrefetchVirtualMemory` over every span, unpriced). A plan that \
              pages nothing starts no thread either way, and neither does a process Linux \
              answers `mincore` falsely for (it neither owns the model file nor may write it): \
              one line says so at the load. The thread's counts are in the `tier census` \
              record (`hint_*`).",
        site: Site::Direct {
            at: &[InPlace {
                file: PAGE_HINT,
                round: Q4PAGE,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_CKPT_BUDGET",
        class: Class::C,
        kind: Kind::Bytes,
        default: Unset::Means("4 GiB (`runtime::seqstate::HOST_BUDGET`)"),
        doc: "Checkpoints: the host bytes one sequence's checkpoints may hold (`M` and `G` \
              binary units), in place of the 4 GiB default, for every price of the process, \
              so the plan's reserve and the body's ledger take the same figure; a smaller \
              budget keeps fewer inner points of a long context and leaves the room to the \
              plan's experts and its context (round q4page, Qwen4-35B-A3B UD-IQ4_NL at \
              `BLOOMERY_CARD_BUDGET=11G BLOOMERY_HOST_ROOM=10G`, `1G`: the paged bytes 6.08 → \
              3.24 GB and the context 122,880 → 266,240, the churn pool still 0).",
        site: Site::Direct {
            at: &[InPlace {
                file: SEQSTATE,
                round: Q4PAGE,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_CACHE_TAIL",
        class: Class::A,
        kind: Kind::Count {
            min: 0,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Is("512"),
        doc: "`bloomery-serve`, a seat with a prompt cache (`--cache-ram`): the most rows of a \
              finished request's state the cache may fail to restore for the state not to be \
              copied. A bulk job (one long prefix, many short items over it) leaves a state \
              the cache restores all but the item's rows of, and the next item waits for the \
              copy of it. The state is not copied when it holds at least 8,192 positions, the \
              cache restores all but at most this many rows of it, no image lies in those \
              rows, and the wait the skip avoids is more than 1.1 times what reading the rows \
              again costs: the wait is the copy's time (the snapshot's bytes at the rate the \
              last copy ran at) less the slot's predicted gap to its next request (the median \
              of its last three, 0 with a request queued) where the copy would run off the \
              request path, the whole copy's time where the request would wait for it; the \
              read is the rows at the prompt rate of the last prompt calls. With a term \
              unknown (no gap, no copy, no prompt call yet) or a copy rate 128 skips old the \
              state is copied. A state handed over or offered without a copy is kept as it is. \
              The state that covers the rest is made the most recent, its idle time begun \
              again, as a take does. A request that wants the rows reads them again. The \
              tokens do not change; `0` copies as before, the same-binary arm. Each skip is a \
              `cache skip` record (`why=tail=<rows> limit=<bound> at=<where> avoided_ms=<ms> \
              reread_ms=<ms> copy_est_ms=<ms>`, where being `seal` or `save_held`) and counts \
              in `/metrics`' `prompt_cache_snapshots_skipped_total`.",
        site: Site::Direct {
            at: &[InPlace {
                file: CACHETAIL,
                round: CACHE046,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_KV_PREFETCH_ROWS",
        class: Class::A,
        kind: Kind::Count {
            min: 0,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Is("16"),
        doc: "CPU flash attention: key rows a decode row prefetches ahead; 0 is off.",
        site: Site::Direct {
            at: &[InPlace {
                file: ATTN,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_FLASH_SEGMENTS",
        class: Class::T,
        kind: Kind::Count {
            min: 1,
            max: 32,
            trim: true,
        },
        default: Unset::Is("32"),
        doc: "CPU flash attention: segments a decode row's keys are cut into for split-K, \
              a function of the visible key count alone; 1 is the single-pass online \
              softmax the split is banded against.",
        site: Site::Direct {
            at: &[InPlace {
                file: ATTN,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_ATTN_BUNDLE",
        class: Class::T,
        kind: Kind::Words(&["1", "8"]),
        default: Unset::Is("8"),
        doc: "CPU flash attention: `1` runs the per-head online segment kernel instead of \
              the 8-head bundle tile, the twin the tile is banded against.",
        site: Site::Direct {
            at: &[InPlace {
                file: ATTN,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_ATTN_HALVES",
        class: Class::A,
        kind: Kind::Words(&["1", "2"]),
        default: Unset::Is("1"),
        doc: "CPU flash attention, multi-query rows: `2` runs each (token, head) row on two \
              threads, each accumulating half the latent; bit-identical and slower.",
        site: Site::Direct {
            at: &[InPlace {
                file: ATTN,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_FLASH_SEG",
        class: Class::A,
        kind: Kind::Multiple { of: 32 },
        default: Unset::Is("64"),
        doc: "V2-Lite GPU flash: keys per segment of the tensor-core split pass. Read at \
              first use; the value fixes a captured graph's grid.",
        site: Site::Direct {
            at: &[InPlace {
                file: "crates/gpu/src/flash.rs",
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_GQA_MMA",
        class: Class::T,
        kind: Kind::Flag,
        default: Unset::Means("the only path"),
        doc: "Was the Qwen3 GQA flash's scalar segment pass.",
        site: Site::Retired {
            why: "the tensor-core segment pass is the only Qwen3 decode flash pass; the scalar \
                  pass is a gate's ruler on an f16 cache, picked by `set_flash_mma`",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_Q3K_SPLIT",
        class: Class::A,
        kind: Kind::Words(&["1", "2", "4", "8"]),
        default: Unset::Means("the only path"),
        doc: "Was the GPU Q3_K gemv's split-K width.",
        site: Site::Retired {
            why: "a Q3_K row runs the one-warp gemv only",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_Q3K_SPLIT_ITERS",
        class: Class::A,
        kind: Kind::Count {
            min: 1,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Means("the only path"),
        doc: "Was the walk length from which the GPU Q3_K gemv split a row.",
        site: Site::Retired {
            why: "a Q3_K row runs the one-warp gemv only",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_HYBRID_NL",
        class: Class::C,
        kind: Kind::Count {
            min: 0,
            max: u64::MAX,
            trim: true,
        },
        default: Unset::Means("every expert on the card"),
        doc: "V2-Lite hybrid MoE: experts `[0, n_l)` of every routed stack stay on the \
              card and the rest run on the host tier inside the captured step.",
        site: Site::Direct {
            at: &[InPlace {
                file: HYBRID,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_HYBRID_OVERLAP",
        class: Class::T,
        kind: Kind::Flag,
        default: Unset::Means("the only path"),
        doc: "Was the hybrid MoE's wait right after each layer's go instead of after the \
              card's experts and the shared expert.",
        site: Site::Retired {
            why: "each hybrid layer's sum follows its wait, the card's experts and the shared expert; where the wait \
                  sits is BLOOMERY_GO_BESIDE's",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_GO_BESIDE",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Means(
            "`1`; `0` on an integrated card and where kernels add to the host page's words (`BLOOMERY_WORD_OPS`), \
             neither measured",
        ),
        doc: "Where a hybrid layer's go to the host tier and the wait for its answer sit in the card's step: `1` puts \
              both on a path of their own beside the card's experts, which then start behind the handoff and are met \
              with the host's sum at the layer's end; `0` keeps them on the step's path, the go ahead of the card's \
              experts and the wait behind them. The same launches over the same values either way. Captured steps \
              alone: an eager one runs as `0`, and so do a chain of two or more goes in flight and a load with an \
              expert tier. A chain's first capture says which on its `host goes of` line.",
        site: Site::Direct {
            at: &[InPlace {
                file: STEP_PORT,
                round: BRIDGE,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_LAUNCH_THREAD",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "A captured step or verify whose layers a host tier serves: `1` issues its \
              `cuGraphLaunch` from a thread of its own on the nearest cpu to the step thread's that \
              no other thread of the engine holds, the SMT sibling first, so the first layer's \
              service does not wait for the call to return; `0` issues it from the step's thread, \
              as does a step thread that is not pinned, a process with no such cpu and a load whose host \
              serves no layer, which starts no thread. No value depends on it. The load says which on its `graph launch:` \
              line, and a drafted round's `host_launch_us` is then the hand-over alone and its `host_answer_us` the wait for the \
              call behind the service.",
        site: Site::Direct {
            at: &[InPlace {
                file: LAUNCHER,
                round: BRIDGE,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    LeverSpec {
        name: "BLOOMERY_QWEN3_UBATCH",
        class: Class::C,
        kind: Kind::Count {
            min: 1,
            max: 4096,
            trim: false,
        },
        default: Unset::Is("4096"),
        doc: "Qwen3 and Qwen3.8 GEMM prefill: tokens per ubatch, read at load (Qwen3.8 sizes \
              its ubatch arena by it); a token's bits do not depend on it. A server's \
              `-ub`/`--ubatch-size`, where its seat takes the flag, replaces it. The `load` \
              line prints `ubatch=`.",
        site: Site::Direct {
            at: &[InPlace {
                file: "crates/gpu/src/arch/qwen3moe/ubatch.rs",
                round: R03,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_POPULATE",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Is("1"),
        doc: "`bloomery-decode`: the weights' mapping is populated at open; `0` keeps it \
              lazy.",
        site: Site::Direct {
            at: &[InPlace {
                file: DECODE,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_WEIGHTS",
        class: Class::A,
        kind: Kind::Words(&["anon", "huge"]),
        default: Unset::Means("the file's own mapping"),
        doc: "`bloomery-decode`: the weights are copied into anonymous memory, 4 KiB pages \
              (`anon`) or transparent 2 MiB pages (`huge`), instead of running off the \
              page cache.",
        site: Site::Direct {
            at: &[InPlace {
                file: DECODE,
                round: V2FENCE,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_DSPARK_CARD",
        class: Class::C,
        kind: Kind::Text,
        default: Unset::Means("the tier card under `bp`, else the smallest visible card"),
        doc: "`generate_ds41`, `bloomery-serve-ds41` and the Mistral Large 4 seat of \
              `bloomery-serve` under `BLOOMERY_DRAFT=dspark`: the \
              card the DSpark draft loads on, one card as a `--place` list word names it (a \
              CUDA ordinal, `1` or `cuda1`, or a card name exactly one visible device \
              carries); it may be the target's own card. Unset, the placement's first expert \
              tier card where it has one (`--place bp`), else the visible device of the \
              fewest usable bytes. The V4.1 plan sets the draft's bytes aside on that card before \
              its experts (the Mistral Large 4 seat's plan sets none aside): on a card of the placement at its place in the plan, on any other \
              visible device as a card that joins the plan to hold the draft and no expert. \
              A word no visible device answers, a name two carry, and a list are refused by \
              name.",
        site: Site::Direct {
            at: &[InPlace {
                file: "crates/gpu-gates/src/bin/shared/ds41_dspark.rs",
                round: SESSION,
            }],
            phase: Phase::Load,
            by: Readers::Named,
        },
    },
    LeverSpec {
        name: "BLOOMERY_CARD_EXPERTS",
        class: Class::A,
        kind: Kind::Words(&["tile", "expert", "slot"]),
        default: Unset::Means("the only path"),
        doc: "Was the V4.1 prompt batch's card expert walk.",
        site: Site::Retired {
            why: "a V4.1 prompt batch runs its card experts one way, by tiles",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_STEP_PAIR",
        class: Class::A,
        kind: Kind::Flag,
        default: Unset::Means("the only path"),
        doc: "Was `generate_ds41`'s forced two-row step.",
        site: Site::Retired {
            why: "`generate_ds41` runs the pair pass under `BLOOMERY_DRAFT` only",
            left: &[],
        },
    },
    LeverSpec {
        name: "BLOOMERY_FLASH_MMA",
        class: Class::T,
        kind: Kind::Flag,
        default: Unset::Means("the only path"),
        doc: "Was the V2-Lite GPU flash's scalar segment pass.",
        site: Site::Retired {
            why: "the tensor-core segment pass is the only V2-Lite segment pass",
            left: &[InPlace {
                file: "crates/gpu/src/flash.rs",
                round: V2FENCE,
            }],
        },
    },
    LeverSpec {
        name: "BLOOMERY_AB_SET",
        class: Class::A,
        kind: Kind::Text,
        default: Unset::Means("the only path"),
        doc: "Was a lever set for `tools/ref/depth-gpu.sh`'s `ab:` arms, which refuses it \
              too.",
        site: Site::Retired {
            why: "`generate --ab` runs the shipped path alone",
            left: &[],
        },
    },
    // ------------------------------------------------------------ the paths
    path(
        "BLOOMERY_ARGMAX_OUT",
        Some("ref/argmax.sh"),
        "The token reference file `tools/ref/argmax.sh` writes, a file under the data \
         directory named by the profile when unset.",
    ),
    path(
        "BLOOMERY_CACHE",
        None,
        "The directory a server's `--hf <repo>[@<rev>][:<quant>]` fetches into, \
         `<dir>/<owner>/<name>[@<rev>]/<file>`; `~/.cache/bloomery/hf` when unset.",
    ),
    path(
        "BLOOMERY_META_CACHE",
        None,
        "The directory the metadata of a pick is kept in: the header-only copies of the rows' \
         files (`headers/`) and the commit-keyed listings (`listings/`). `$BLOOMERY_CACHE` \
         itself when unset, where they have always been, so a folder that holds the models can \
         change without the next `--recommend` reading every header again.",
    ),
    path(
        "BLOOMERY_COSTS",
        None,
        "The directory of the cost store, where a load keeps what it timed for the expert \
         stream and the split walk (the lane's rates, the host union's costs, the host's \
         enqueue cost) under its device/host and workload key (effective host kernels, \
         source layout and probe geometry), and where every later load of the \
         key reads them (`crates/runtime/src/costs.rs`); `~/.cache/bloomery/costs` when unset. \
         A key's first timing stands: delete its file (or the directory) and the next load \
         times again, e.g. after a load timed under `taskset` or a busy host. A load whose \
         stream or split rule needs costs the store cannot keep is refused by name. \
         The split walk requests them at its first rule-driven multi-row ubatch; loads, \
         decode, passes and split-walk `off` request no split-walk costs. \
         The expert stream requests its costs when it starts.",
    ),
    path(
        "BLOOMERY_DATA",
        Some("ref/ref-paths.sh"),
        "The data directory: reference sets, dumps, corpora and the reference binaries. \
         `tools/box.sh` exports `tools/ref/ref-paths.sh`'s into every box command; a \
         caller's own wins.",
    ),
    path(
        "BLOOMERY_DECODE_BIN",
        Some("ref/decode-measure.sh"),
        "The `bloomery-decode` binary the CPU runners (`decode-measure.sh`, \
         `perf-decode.sh`, `profile-measure.sh`) time.",
    ),
    path(
        "BLOOMERY_DEPINFO_REMOTE",
        Some("recipes.py"),
        "Mac side: the box directory whose dep-info `tools/recipes.py affected` reads.",
    ),
    path(
        "BLOOMERY_DSPARK_MODEL",
        Some("ref/timing-card.sh"),
        "The DSpark draft file: the V4.1 profile's `DSPARK_MODEL` \
         (`tools/ref/models/deepseek41.sh`), which the DSpark recipes and \
         `tools/ref/timing-card.sh` export; `generate_ds41` and `bloomery-serve-ds41` \
         under `BLOOMERY_DRAFT=dspark` read it, and a binary that needs it and finds it \
         unset says so. `bloomery-serve`'s raon1 seat reads it as its DFlash2 draft's file \
         before the one beside the target, and refuses a file that is not a DFlash2 draft \
         by name.",
    ),
    path(
        "BLOOMERY_ENGRAM_BIN",
        Some("ref/engram-rate.sh"),
        "The `engram-rate` binary `tools/ref/engram-rate.sh` runs.",
    ),
    path(
        "BLOOMERY_ENV_FILE",
        Some("box.sh"),
        "Local mode (`BLOOMERY_BOX_LOCAL=1`): the environment file `tools/box.sh` sources \
         before the command, `~/bloomery-env.sh` when unset.",
    ),
    path(
        "BLOOMERY_FIXTURE_MODEL",
        Some("box.sh"),
        "The fixture file `tools/box.sh` resolved the fixture tier's model to (the first shard), set only \
         when the tier resolved one. `tools/gpu-gate.sh` takes no V4.1 load lock for a run whose \
         `BLOOMERY_REF_MODEL` is this file and asks for none otherwise.",
    ),
    path(
        "BLOOMERY_FIXTURE_ROOT",
        Some("ref/ref-paths.sh"),
        "Box side: the directory the fixture tier's files live in, one directory a family \
         (`/models/fixtures` when unset); `tools/ref/ref-paths.sh` reads it, and `tools/box.sh` does \
         not carry it from the Mac.",
    ),
    path(
        "BLOOMERY_FIXTURE_VARIANT",
        Some("ref/ref-paths.sh"),
        "The fixture variant, a tag of `tools/fixture-variants.tsv`: the family's fixture requantized to \
         the tag's type map (`just fixture-requant`), whose files live in `fixture-variants/<tag>` beside \
         the fixture root and whose sets carry the tag in their names. `tools/box.sh` reads it from the \
         environment or `BLOOMERY_BOX_ENV` before the profile, as it does `BLOOMERY_TIER`; only the \
         fixture tier has variants (the real tier refuses one, 64), and `tools/ref/ref-paths.sh` refuses \
         a tag the table does not name. refset reads it in place (`fixture::root`).",
    ),
    path(
        "BLOOMERY_GATE_LEDGER",
        Some("gate-batch.sh"),
        "Mac side: the green ledger `tools/gate-batch.sh --ledger` reads and writes.",
    ),
    path(
        "BLOOMERY_GATE_ROUND_LEDGER",
        Some("gate-batch.sh"),
        "Mac side: the rounds' green ledger `tools/gate-batch.sh --round-ledger` writes; every \
         batch reads it, the lead's only under `--trust-rounds`.",
    ),
    path(
        "BLOOMERY_GATE_FAST_LEDGER",
        Some("gate-batch.sh"),
        "Mac side: the fast ledger `tools/gate-batch.sh --fast-ledger` writes (the greens of a \
         `just affected --fast` landing); the lead's `--ledger` reads it only under `--trust-fast`, so a \
         release re-runs what a fast landing trusted.",
    ),
    path(
        "BLOOMERY_GATE_TIMES",
        Some("gate-batch.sh"),
        "Mac side: the gate wall-time file `tools/gate-batch.sh` balances its lanes by.",
    ),
    path(
        "BLOOMERY_GEN_BIN",
        Some("ref/depth-ds41.sh"),
        "The generator binary a GPU runner (the depth, nsys and ncu runners) times, each \
         runner's own when unset.",
    ),
    path(
        "BLOOMERY_IQ3XXS_MODEL",
        Some("ref/build-qdot-ref.sh"),
        "The file IQ3_XXS's qdot harness and gate read, the Qwen3.8 UD-Q3_K_XL second shard when unset.",
    ),
    path(
        "BLOOMERY_LEASE_CARD",
        Some("ref/lease.sh"),
        "The prediction card (`docs/cards/<slug>.card`, format in `tools/ref/card.py`) a \
         run that takes the timing lease carries; `lease_take` refuses a run without one.",
    ),
    path(
        "BLOOMERY_LEASE_HOLDS",
        Some("ref/lease-probe.sh"),
        "The hold files the box guard reads, a glob; the tools' stub tests point it at \
         their own.",
    ),
    path(
        "BLOOMERY_LEASE_LOCK",
        Some("ref/lease-probe.sh"),
        "The timing lease's lock file; the tools' stub tests point it at their own, and \
         `lease_take` refuses another on the box.",
    ),
    path(
        "BLOOMERY_LEASE_PROC",
        Some("ref/lease-probe.sh"),
        "The process tree the lease's holders are read from, `/proc` when unset; the \
         tools' stub tests point it at their own.",
    ),
    path(
        "BLOOMERY_LEASE_TRACE",
        Some("ref/lease.sh"),
        "The lease's trace file, `bloomery-sittings.log` in the lock directory under the \
         machine lease when unset (`/root/bloomery-sittings.log` on the box); the tools' stub \
         tests point it at their own.",
    ),
    path(
        "BLOOMERY_LLAMA_BPE_GGUF",
        None,
        "The reference's vocabulary test file for that pre-tokenizer, its `.inp` and `.out` \
         beside it, whose texts the tokenizer crate's vector gate encodes.",
    ),
    path(
        "BLOOMERY_LOCK_DIR",
        Some("ref/lease-probe.sh"),
        "The directory of the timing lease, the holds and the gate locks, `/root` when \
         unset; `tools/box.sh`'s local mode sets it, `~/.cache/bloomery/locks` by default.",
    ),
    path(
        "BLOOMERY_MM31_FOLDER",
        Some("ref/mm31-dump.sh"),
        "The MiniMax-M3.1-Flash checkpoint folder or its fixture cut: `tools/ref/mm31-dump.sh` \
         dumps it (the tool profile's model when unset) and the folder reader's gate opens it by \
         its map.",
    ),
    path(
        "BLOOMERY_KIMI_K3_HF",
        None,
        "The moonshotai/Kimi-K3 folder whose tokenizer files and config.json the hf crate's Kimi K3 vocabulary gate reads.",
    ),
    path(
        "BLOOMERY_INKLING2_HF",
        None,
        "The Inkling 2 Mini folder whose config.json and mtp.safetensors header the hf crate's Inkling 2 draft gate reads.",
    ),
    path(
        "BLOOMERY_INK2_OFFICIAL",
        None,
        "The official Inkling 2 Mini checkpoint folder (NVFP4 and MXFP8 experts, BF16 dense) the folder reader's gate and the card's official-folder gate open; each gate is deferred by name where it is unset.",
    ),
    path(
        "BLOOMERY_INK2_VARLOOP",
        None,
        "The thinkingmachines `TML-d24-varloop-research` checkpoint folder (the variable-loop sibling of the Mini) the card's official-folder gate also opens, at its own count and at three, two and one passes; the clause is deferred by name where it is unset.",
    ),
    path(
        "BLOOMERY_INK2_GGUF",
        None,
        "The Inkling 2 Mini GGUF twin the folder reader's gate holds the official folder's tensors to; its recipe sets it to the profile's model file.",
    ),
    path(
        "BLOOMERY_KIMI_K3_GGUF",
        None,
        "The K3 GGUF whose first shard's header the hf crate's Kimi K3 vocabulary gate holds the folder's vocabulary to, the box's UD-IQ1_S when unset.",
    ),
    path(
        "BLOOMERY_MM31_HF",
        None,
        "The MiniMax-M3.1-Flash folder whose tokenizer files, config.json and chat template the \
         vocabulary and encode gates of the hf crate read.",
    ),
    path(
        "BLOOMERY_MODEL",
        Some("box.sh"),
        "Mac side, the tool profile a box command runs under (`tools/ref/models/`), which \
         `tools/box.sh` reads and does not export; on the box, the model crate's test \
         harnesses read it as a model file's path.",
    ),
    path(
        "BLOOMERY_MTP_DENSE_MODEL",
        None,
        "The Qwen3.8-27B file that carries the dense model's next-token layer \
         (`Q4_K_M`), which `gate_qwen35moe_mtp` opens after the Qwen3.6 file and pins by its \
         architecture and size; the gate refuses to run without it (the recipe gives the \
         qwen38d profile's file).",
    ),
    path(
        "BLOOMERY_MTP_MODEL",
        None,
        "The Qwen3.6 file that carries the model's next-token layer (unsloth's \
         `UD-Q4_K_M`), which `gate_qwen35moe_mtp` opens and pins by its `general.name` and \
         size; the gate refuses to run without it.",
    ),
    path(
        "BLOOMERY_MXFP4_MODEL",
        Some("ref/build-qdot-ref.sh"),
        "The file MXFP4's qdot harness and gate read, the V4.1 DSpark draft's tl37 file when unset.",
    ),
    path(
        "BLOOMERY_NCU_BIN",
        Some("ref/ncu-gpu.sh"),
        "Another tree's `generate_qwen3moe` (an absolute path under its `target/`) the ncu \
         runner's q3pp form profiles.",
    ),
    path(
        "BLOOMERY_NCU_GEMM_BIN",
        Some("ref/ncu-gpu.sh"),
        "The `gate_p8` binary the ncu runner's gemm form profiles.",
    ),
    path(
        "BLOOMERY_NCU_OUT",
        Some("ref/ncu-gpu.sh"),
        "The directory the ncu runner writes its reports into.",
    ),
    path(
        "BLOOMERY_NCU_TRACE",
        Some("ref/ncu-gpu.sh"),
        "The nsys prefill trace the ncu runner's ds41pp form reads its launch skip from, \
         the newest of its prompt length when unset.",
    ),
    path(
        "BLOOMERY_NSYS_OUT",
        Some("ref/nsys-gpu.sh"),
        "The directory the nsys runners write their traces into.",
    ),
    path(
        "BLOOMERY_PROMPTS",
        Some("ref/argmax.sh"),
        "The prompt file `tools/ref/argmax.sh` takes its prompts from, the profile's when \
         unset.",
    ),
    path(
        "BLOOMERY_Q5K_MODEL",
        Some("ref/build-qdot-ref.sh"),
        "The file q5_K's qdot harness and gate read (the first aligned Q5_K tensor over the shards of its split), the V4.1 first shard when unset.",
    ),
    path(
        "BLOOMERY_QWEN38_FOLDER",
        None,
        "The Qwen3.8-Flash-Next checkpoint folder with its MTP layer that the MTP input gate loads.",
    ),
    path(
        "BLOOMERY_QWEN38_HF",
        None,
        "The checkpoint folder whose tokenizer files the prepare corpus test reads.",
    ),
    path(
        "BLOOMERY_QWEN_Q4_MODEL",
        Some("ref/build-qdot-ref.sh"),
        "The Qwen3.8 UD-Q4_K_XL shard IQ4_NL's qdot harness and gate read, the second shard when unset.",
    ),
    path(
        "BLOOMERY_QWEN_Q3_MODEL",
        Some("ref/build-qdot-ref.sh"),
        "The Qwen3.8 UD-Q3_K_XL shard IQ4_XS's qdot harness and gate read, the second shard when unset; its `.done` \
         sentinel gates the real rows.",
    ),
    path(
        "BLOOMERY_QWEN3MOE_VOCAB",
        None,
        "The Qwen3-MoE file the tokenizer gate reads its vocabulary from, the box's when \
         unset.",
    ),
    path(
        "BLOOMERY_REF_CPU_SET",
        None,
        "The CPU reference set `gate_block` compares against instead of its oracle \
         table's.",
    ),
    path(
        "BLOOMERY_REF_CUDA",
        None,
        "An absolute path to the CUDA reference set the gates read instead of the one \
         `BLOOMERY_REF_SET` or the oracle table names.",
    ),
    path(
        "BLOOMERY_REF_DIR",
        Some("ref/dump.sh"),
        "The directory the C++ dumpers write a reference set into: the staging directory \
         `tools/ref/dump.sh` and `dump-mtp.sh` hand them.",
    ),
    path(
        "BLOOMERY_REF_DSPARK",
        Some("ref/models/mistral-large4.sh"),
        "The Mistral Large 4 DSpark draft file: the profile's `DSPARK` \
         (`tools/ref/models/mistral-large4.sh`), which `tools/ref/dump-ml4-dspark.sh` and \
         `gate-gpu-mistrallarge4-dspark` read; the path is the draft family's identity, so a \
         set dumped from another file is refused by name.",
    ),
    path(
        "BLOOMERY_REF_GGUF_MODEL",
        Some("ref/ref-paths.sh"),
        "The GGUF of the model a profile hosts next to its own checkpoint format \
         (`GGUF_MODEL` in `tools/ref/models/ernie5_5.sh`): `tools/ref/ref-paths.sh` \
         resolves it for the recipes that take a hosted GGUF; a caller's own wins over the \
         tier's file.",
    ),
    path(
        "BLOOMERY_REF_MODEL",
        Some("box.sh"),
        "The model file the gates and the GPU binaries open: `tools/box.sh` exports the \
         tool profile's `MODEL` (`tools/ref/ref-paths.sh`) into every box command; a \
         caller's own wins. `bloomery-serve` reads none of it: its model is `-m`, `--hf` or \
         `--model`; its stand-alone seat binaries (`bloomery-serve-ds41`, \
         `bloomery-serve-qwen38`) have no model flag and open this file.",
    ),
    path(
        "BLOOMERY_REF_SET",
        Some("ref/dump.sh"),
        "The reference set a gate reads instead of its oracle table's, and the one \
         `tools/ref/dump.sh` writes.",
    ),
    path(
        "BLOOMERY_REMOTE",
        Some("box.sh"),
        "Mac side: the box directory `tools/box.sh` syncs a tree into and runs in, a \
         track's own in a parallel round.",
    ),
    path(
        "BLOOMERY_SCALES",
        None,
        "The directory of the scale store, where a load of a checkpoint folder whose NVFP4 \
         experts store their block scales compressed (`csf`, `csf_32x2_v1`, as FP4-Local's do) \
         keeps those scales read back, one file per folder generation, so the host reads its \
         experts in place (`crates/model-hf/src/folder/scales.rs`); `~/.cache/bloomery/scales` \
         when unset. The \
         open sizes the file and writes no scale; the first load whose host reads an expert \
         decodes them, and later loads of the unchanged folder read them as written. A changed \
         folder opens another path; older files stay available to loads holding their paths.",
    ),
    path(
        "BLOOMERY_TOKENIZE_BIN",
        Some("ref/ik-draft.sh"),
        "The `bloomery-tokenize` binary `tools/ref/ik-draft.sh` runs.",
    ),
    path(
        "BLOOMERY_V41_DIR",
        Some("box.sh"),
        "The V4.1 file's directory, exported beside `BLOOMERY_V41_MODEL`.",
    ),
    path(
        "BLOOMERY_V41_ENGRAM",
        None,
        "The V4.1 Engram companion file: a set that stores its Engram tables in a GGUF of their own \
         opens that file as a further shard of the model. The servers' and `generate_ds41`'s `--ple FILE` \
         is the same setting: naming two files is refused. Unset, the open takes the file \
         `deepseek41.engram.file` names, beside the first shard, then in the sibling directory of the \
         file's stem; where the header names none, the one GGUF file beside the first shard that holds \
         the model's tables. Set, this path is taken instead, and a model that needs no companion refuses it.",
    ),
    path(
        "BLOOMERY_V41_MODEL",
        Some("box.sh"),
        "The V4.1 first shard: `tools/box.sh` exports the deepseek41 profile's \
         `V41_MODEL` into every box command whatever profile it picked; a caller's own \
         wins.",
    ),
    path(
        "BLOOMERY_V4_MODEL",
        Some("ref/build-qdot-ref.sh"),
        "Was the one file IQ3_XXS's and MXFP4's qdot harnesses and gates read; the harness \
         script and the gate refuse it when set, and `BLOOMERY_IQ3XXS_MODEL` and \
         `BLOOMERY_MXFP4_MODEL` name a file each.",
    ),
    path(
        "BLOOMERY_VISION_SET",
        Some("ref/vision/dump-vision.sh"),
        "The vision reference set (a directory under `ref-vision`) the vision gates read, \
         and the one `tools/ref/vision/dump-vision.sh` writes.",
    ),
    // ---------------------------------------------- the runners' variables
    runner(
        "BLOOMERY_AB_AA",
        Some("ref/bin-label.sh"),
        "`tools/ref/depth-ds41.sh` and `depth-qwen3moe.sh` (through `tools/ref/bin-label.sh`): `1` \
         declares the run a deliberate A/A -- a bin: arm may then live in the ours tree or share \
         the ours build's sha; any other run is refused before the lease.",
    ),
    runner(
        "BLOOMERY_AB_DEPTH",
        Some("ref/ab-decode.sh"),
        "`tools/ref/ab-decode.sh`: the depth whose prompt is prefilled before each arm is \
         timed.",
    ),
    runner(
        "BLOOMERY_AB_ENVS",
        Some("ref/ab-decode.sh"),
        "The A/B runners: same-binary arms that differ by levers alone, `K=V;K=V`.",
    ),
    runner(
        "BLOOMERY_AB_IK",
        Some("ref/ab-decode.sh"),
        "`tools/ref/ab-decode.sh`: `1` adds the reference engine at its fastest flags as \
         an arm of every round.",
    ),
    runner(
        "BLOOMERY_AB_INNER",
        Some("ref/depth-gpu.sh"),
        "`tools/ref/depth-gpu.sh`: the inner rounds of an `ab:` arm.",
    ),
    runner(
        "BLOOMERY_AB_ORDER",
        Some("ref/cold-blocks.sh"),
        "`tools/ref/depth-ds41.sh` and `depth-qwen3moe.sh` (through `cold-blocks.sh`): `rotate` \
         (unset) runs every arm once a round in rotated order; `blocks` runs each engine's arms \
         together after one discarded process.",
    ),
    runner(
        "BLOOMERY_AB_LOAD",
        Some("ref/load-groups.sh"),
        "`tools/ref/depth-ds41.sh` and `depth-qwen3moe.sh`: `key` (unset) runs a round's arms of \
         one load key in one process, the engine cleared between them; `arm` runs each arm in a \
         process of its own. An arm's own `@BLOOMERY_AB_LOAD=arm` runs that arm alone.",
    ),
    runner(
        "BLOOMERY_AB_ROUNDS",
        Some("ref/ab-decode.sh"),
        "The A/B and depth runners: the rounds each arm runs.",
    ),
    runner(
        "BLOOMERY_AB_WARMUP",
        Some("ref/depth-ds41.sh"),
        "`tools/ref/depth-ds41.sh` and `depth-qwen3moe.sh`: `1` runs the first arm once, \
         discarded, before round 1 under `rotate`, and is the blocks' discards under `blocks`; \
         `0` skips them. Unset is `1` in `depth-ds41.sh`; in `depth-qwen3moe.sh` it is `0` under \
         `rotate` and `1` under `blocks`.",
    ),
    runner(
        "BLOOMERY_ARCH",
        Some("arch.sh"),
        "The CUDA arch the device builds target: `sm_` and the capability's digits, with an \
         optional `a` or `f` (`sm_86`, `sm_121`, `sm_121a`). Unset, `tools/arch.sh` picks it \
         from the visible cards: `sm_120a` when every one is compute capability 12.0, `sm_121a` \
         when every one is 12.1, else `sm_86`. The justfile's `arch` variable reads it for every \
         `--arch`, `tools/arch.sh` parses it for the tools that run on the box, and \
         `tools/box.sh` forwards it there.",
    ),
    runner(
        "BLOOMERY_ARM_BOUND",
        Some("ref/lease.sh"),
        "Seconds one arm of a timed runner may run under the lease before `timeout` ends \
         it.",
    ),
    runner(
        "BLOOMERY_BATCH_OWNER",
        Some("gpu-gate.sh"),
        "The owner of the GPU hold a landing batch put up (letters, digits, `_`): \
         `tools/gate-batch.sh --ledger` exports it into each item's box env, and \
         `tools/gpu-gate.sh` lets a run with this owner pass the hold while every other \
         run waits.",
    ),
    runner(
        "BLOOMERY_BATCH_START_HOOK",
        Some("gate-batch.sh"),
        "Mac side: a command line (split on blanks, no shell syntax) that `tools/gate-batch.sh` \
         starts once in the background at the start of a real run; its output goes to \
         `start-hook.log` and its exit code to `start-hook.rc` in the batch's out directory, and a \
         code other than 0 is one stderr line at the end of the run. It never delays the batch or \
         changes its code. Unset or empty: nothing runs.",
    ),
    runner(
        "BLOOMERY_BOX",
        Some("box.sh"),
        "Mac side: the box's ssh host.",
    ),
    runner(
        "BLOOMERY_BOX_ENV",
        Some("box.sh"),
        "Mac side: `NAME=value` pairs `tools/box.sh` exports into the box command, so a \
         lever reaches a binary through an unchanged recipe.",
    ),
    runner(
        "BLOOMERY_BOX_GET",
        Some("box.sh"),
        "Mac side, with `BLOOMERY_BOX_VIA=pumasi`: files of the tree, split on blanks, that come back \
         when the command ends (`just check`: `Cargo.lock`). Over ssh it does nothing.",
    ),
    runner(
        "BLOOMERY_BOX_LOCAL",
        Some("box.sh"),
        "`1`: `tools/box.sh` runs the command in this tree on this machine, with no ssh and \
         no rsync, for a contributor's Linux machine with a card of its own; its locks live \
         under `BLOOMERY_LOCK_DIR`.",
    ),
    runner(
        "BLOOMERY_BOX_PIDDIR",
        Some("box.sh"),
        "Mac side: a directory `tools/box.sh` files its own pid in (an empty file named for the pid) \
         while it runs, for the caller to end it by: `tools/gate-batch.sh` sets it per item \
         (`lane-<L>.box` under its out directory) and its stop and dead-lane paths send TERM to \
         the pids there that still read as a box.sh. Unset: nothing is filed. Local and queue \
         mode (`BLOOMERY_BOX_LOCAL`, `BLOOMERY_BOX_QUEUE`) file nothing.",
    ),
    runner(
        "BLOOMERY_BOX_QUEUE",
        Some("box.sh"),
        "Mac side: `1` makes a box command a job of the box queue: the tree syncs under the remote \
         directory's lock and `tools/boxq.py` runs the job, which exits with the job's code. A read \
         (`BLOOMERY_BOX_READONLY=1`) never queues; unset or `0` runs the command directly.",
    ),
    runner(
        "BLOOMERY_BOX_READONLY",
        Some("box.sh"),
        "Mac side: `1` runs a read on the box beside a sitting, with no guard and no sync.",
    ),
    runner(
        "BLOOMERY_BOX_VIA",
        Some("box.sh"),
        "Mac side: `pumasi` sends a box command, its working tree with it, through `pumasi run` \
         instead of rsync and ssh; unset or `ssh` is the direct path. A read \
         (`BLOOMERY_BOX_READONLY=1`), a hold owner's call, a release command and a detached one keep \
         to ssh.",
    ),
    runner(
        "BLOOMERY_BOX_WAIT",
        Some("box.sh"),
        "Seconds the box guard waits for the timing lease and the holds before a command \
         gives up; `0` does not wait.",
    ),
    runner(
        "BLOOMERY_BUILD_BOUND",
        Some("ref/build-dump-mtp.sh"),
        "Seconds `tools/ref/build-dump-mtp.sh` lets the reference build run.",
    ),
    runner(
        "BLOOMERY_BUILD_ONLY",
        Some("gate.sh"),
        "`1` ends a gate recipe after its cargo build, before any test, lock or card: the pass \
         `tools/gate-batch.sh`'s build lane runs ahead of the run lanes. Unset or `0` runs the \
         gate.",
    ),
    runner(
        "BLOOMERY_BUNDLE_BAND_DUMP",
        None,
        "The model attention gate's handshake with the child it runs of its own test \
         binary: the file the bundle-band child writes.",
    ),
    runner(
        "BLOOMERY_CARD",
        Some("box.sh"),
        "Mac side: the card a box command runs on, `3090`, `a6000` or `both`; \
         `tools/box.sh` sets `CUDA_VISIBLE_DEVICES` from it.",
    ),
    runner(
        "BLOOMERY_CARD_ALL_EXPERTS",
        Some("ref/needs-env.sh"),
        "Set on a machine whose one card holds every routed expert of Qwen3.8-Flash-Next's NVFP4 split (a GB10 Spark, \
         128 GB): `gate-gpu-qwen4exp-nvfp4` runs only where it is set, and a batch defers it by name elsewhere.",
    ),
    runner(
        "BLOOMERY_CHAIN_ATTN_LAYERS",
        None,
        "`gate_deepseek41_chain_attn`: the layers it checks, all of them when unset.",
    ),
    runner(
        "BLOOMERY_CHAIN_ATTN_MUTATE",
        None,
        "`gate_deepseek41_chain_attn`'s FAIL-first tool: the one thing a pin covers that it \
         breaks.",
    ),
    runner(
        "BLOOMERY_CHECK_TARGET",
        Some("mac-check.sh"),
        "Mac side: the Linux triple `tools/mac-check.sh`'s `check` and `combos` cross-check \
         for, `x86_64-unknown-linux-gnu` when unset; its `lint` and a `combos` ledger refuse \
         another.",
    ),
    runner(
        "BLOOMERY_CPU_BUSY_COMMS",
        Some("ref/lease.sh"),
        "The process names the lease's cpu guard counts as another tenant's work.",
    ),
    runner(
        "BLOOMERY_CPU_BUSY_PCT",
        Some("ref/lease.sh"),
        "The percent of one cpu past which the lease's cpu guard marks a row \
         `[cpu-busy]`.",
    ),
    runner(
        "BLOOMERY_DECODE_N",
        Some("ref/decode-measure.sh"),
        "The CPU and GPU runners: the decode steps each timed run generates.",
    ),
    runner(
        "BLOOMERY_DECODE_TOKENS",
        Some("ref/decode-measure.sh"),
        "The CPU runners: the prompt ids, the profile's `REF_TOKENS` when unset.",
    ),
    runner(
        "BLOOMERY_DEPTHS",
        Some("ref/depth-decode.sh"),
        "`tools/ref/depth-decode.sh`: the depths both engines run at.",
    ),
    runner(
        "BLOOMERY_DRY",
        Some("ref/depth-ds41.sh"),
        "The timing runners: `1` prints each command line (and a derivation) and exits \
         before the lease; the recipes then build nothing.",
    ),
    runner(
        "BLOOMERY_DUMP_BOUND",
        Some("ref/dump.sh"),
        "Seconds the reference dumpers (`tools/ref/dump.sh`, `dump-mtp.sh`) may run.",
    ),
    runner(
        "BLOOMERY_ENGRAM_LEASE",
        Some("ref/engram-rate.sh"),
        "`tools/ref/engram-rate.sh`'s handshake with `engram-rate`: `1` says the run holds \
         the lease; without it every line is stamped outside one.",
    ),
    runner(
        "BLOOMERY_FLASH_SIMD_CHILD_DUMP",
        None,
        "The model attention gate's handshake with the child it runs of its own test \
         binary: the file the lever child writes.",
    ),
    runner(
        "BLOOMERY_FOLLOW_DIR",
        Some("release/pick.sh"),
        "`tools/release/pick.sh`: the directory whose `W` file names the newest commit the daily \
         real-tier pass found green (default `~/.cache/bloomery/follow`).",
    ),
    LeverSpec {
        name: "BLOOMERY_GATE_BOUND",
        class: Class::R,
        kind: Kind::Count {
            min: 1,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Is("900"),
        doc: "Seconds a gate runner (`tools/gate.sh`, `tools/gpu-gate.sh`, \
              `tools/host-gate.sh`) lets its binary run before it kills it: a hung gate \
              ends red. The runners' one parser is `tools/gate-bound.sh`; this row takes \
              what it takes and unset means what it means.",
        site: Site::Env {
            script: Some("gate-bound.sh"),
        },
    },
    LeverSpec {
        name: "BLOOMERY_GATE_BUILD_BOUND",
        class: Class::R,
        kind: Kind::Count {
            min: 1,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Is("2700"),
        doc: "Seconds `tools/gate.sh` lets its cargo build run before it kills it, apart from \
              the test's own bound (`BLOOMERY_GATE_BOUND`): a build that waits on the \
              build-directory lock and compiles a cold cone is slow, not hung. The parser is \
              `tools/gate-bound.sh`'s, as for the test's bound.",
        site: Site::Env {
            script: Some("gate-bound.sh"),
        },
    },
    runner(
        "BLOOMERY_GATE_CARD",
        Some("gpu-gate.sh"),
        "The card a GPU gate runs on and whose gate lock it takes: `3090`, `a6000` or \
         `any`.",
    ),
    runner(
        "BLOOMERY_CARD_HELD",
        Some("gpu-gate.sh"),
        "`1`: the run holds its card, so a card-byte invariant reading past the plan's count, or \
         one that cannot be measured, ends the run by name (`crates/gpu-gates/src/card_bytes.rs`); \
         `tools/gpu-gate.sh` exports it once it holds the gate lock, and the release sitting for \
         the server it times. Unset, each reading is a record line only.",
    ),
    runner(
        "BLOOMERY_CARD_FELLOW",
        None,
        "The pid of the gate that started this server, whose gate lock this run holds too: the \
         server's census (`crates/gpu-gates/src/gpu_census.rs`) leaves the pid out of its holder \
         lists, as its own. `serve_client::serve_cmd` sets it on the child only where \
         `BLOOMERY_CARD_HELD=1`; a value that is not a pid, or a fellow named where the run does \
         not hold its card, is refused by name.",
    ),
    runner(
        "BLOOMERY_PICK_CENSUS",
        None,
        "The cards as the process that runs a pick's plan children read them once (the text \
         `gpu_census::given_text` writes): the server's census (`crates/gpu-gates/src/gpu_census.rs`) \
         answers with it, opening no context and running no `nvidia-smi`. `model_file::pick` sets \
         it on each `--plan --json` child; a value that is not that text is refused by name.",
    ),
    runner(
        "BLOOMERY_GATE_V41_LOAD",
        Some("gpu-gate.sh"),
        "`1`: the run loads the whole V4.1 model, so it also takes the box-wide V4.1 load lock, \
         queued in arrival order and taken before its card lock(s); a recipe in the \
         justfile's `v41-load` group exports it.",
    ),
    runner(
        "BLOOMERY_MAC_REMOTE",
        Some("mac-remote.sh"),
        "`tools/mac-remote.sh`: the alias of the pool Mac to run on, a file of \
         `~/.config/bloomery/mac-remote.d`; unset, the runner picks a free slot across the pool.",
    ),
    runner(
        "BLOOMERY_V41_CLASS",
        Some("gpu-gate.sh"),
        "The V4.1 load queue's class for a loader (`tools/gpu-gate.sh`): `1` the lead's landing \
         batch (`tools/gate-batch.sh --ledger` sets it), `2` round gates (the default), `3` \
         sittings, `4` idle fill. The queue serves (class, arrival) ascending and nothing \
         preempts; any other value is refused (64).",
    ),
    runner(
        "BLOOMERY_V41_PRED_S",
        Some("gpu-gate.sh"),
        "Whole seconds: the calling recipe's median wall, written into a loader's V4.1 queue \
         ticket as `pred_s`; unset, `-`.",
    ),
    runner(
        "BLOOMERY_GATE_STACKS",
        Some("gpu-gate.sh"),
        "Whole seconds: the GPU gate's binary runs under `tools/ref/stack-watch.sh`, which dumps \
         its thread stacks and ends it once its output has stopped that long; unset, no watch.",
    ),
    runner(
        "BLOOMERY_GATE_GDB",
        Some("gpu-gate.sh"),
        "`1`: the GPU gate's binary runs under gdb, which prints every thread's stack when a \
         signal ends it, and the runner exits 128 + the signal; `0` or unset, no gdb.",
    ),
    runner(
        "BLOOMERY_BOX_CARD",
        Some("box.sh"),
        "The card `tools/box.sh` put in view, passed to the box side: `3090`, `a6000`, \
         `both`, or `local` in its local mode; `tools/gpu-gate.sh` takes that card's gate lock \
         (both locks for `both`, the one local lock for `local`), and under `local` \
         `tools/ref/timing-card.sh` times this machine's card.",
    ),
    runner(
        "BLOOMERY_GB10_BOX",
        Some("release/publish.sh"),
        "Mac side: the ssh host of the GB10 that built the release's GB10 archive; \
         `tools/release/publish.sh` verifies, fetches and uploads it from there. Unset: the \
         release carries no GB10 archive.",
    ),
    runner(
        "BLOOMERY_GB10_REMOTE",
        Some("release/publish.sh"),
        "Mac side: the directory on BLOOMERY_GB10_BOX that holds the GB10 archive's tree \
         (`target/release-dist` under it), read by `tools/release/publish.sh` and `tools/release/pick.sh`. \
         Unset: the box's directory, BLOOMERY_REMOTE.",
    ),
    runner(
        "BLOOMERY_GEN_CTX",
        Some("ref/depth-qwen3moe.sh"),
        "The Qwen3 depth, ncu and nsys runners: the context every arm of ours runs at.",
    ),
    runner(
        "BLOOMERY_GEN_WARM",
        Some("ref/depth-ds41.sh"),
        "The depth runners: steps our arm runs before its statistics (`--warm`).",
    ),
    runner(
        "BLOOMERY_GEN_PAIR",
        Some("ref/depth-glm5next.sh"),
        "The GLM depth runner: our arm runs --pair after its steps (the verify's V2/S1).",
    ),
    runner(
        "BLOOMERY_GEN_PLACE",
        Some("ref/depth-ds41.sh"),
        "The depth runners: our arms' `--place` — `a` (plan (a), the A6000; the \
         default), `gate` (the gate plan, the 3090) or `bp` (plan (b′), both cards; only \
         under `BLOOMERY_TIMING_CARDS=a6000+3090`, which refuses `a` and `gate`); anything \
         else is refused.",
    ),
    runner(
        "BLOOMERY_PREHEAT",
        Some("ref/depth-ds41.sh"),
        "The depth runners: `0` turns off the preheat of each reference arm's host \
         set (its same-lease A/B); `1` is the default; anything else is refused.",
    ),
    runner(
        "BLOOMERY_GIT_COMMIT",
        Some("box.sh"),
        "The commit a build names, in `bloomery-serve --version` and `/props` \
         (`serve::COMMIT`, set by the serve crate's build script): `tools/box.sh` exports \
         the synced tree's commit (`-dirty` when the Mac tree held changes) into every box \
         command, and `tools/release/build.sh` sets it for its cargo build; unset, the \
         serve build script reads `git rev-parse --short=8 HEAD`, else `unknown`. \
         `tools/ref/depth-ds41.sh` reads it too. A running binary never reads it.",
    ),
    runner(
        "BLOOMERY_GPU_ARMS",
        Some("ref/depth-gpu.sh"),
        "`tools/ref/depth-gpu.sh`: its arms, in the order a lease runs them.",
    ),
    runner(
        "BLOOMERY_GPU_HOLD_BEAT",
        Some("gate-batch.sh"),
        "Mac side: seconds between `tools/gate-batch.sh --ledger`'s refreshes of its GPU \
         hold on the box (default 60; the box calls a hold stale after 300); the \
         self-test shortens it.",
    ),
    runner(
        "BLOOMERY_HOLD_OWNER",
        Some("box.sh"),
        "The owner of the hold a sitting put up (`/root/bloomery-<owner>-hold`); a box \
         command that names it passes that hold.",
    ),
    runner(
        "BLOOMERY_HOLD_YIELD",
        Some("gpu-gate.sh"),
        "`1`: the run yields to a batch's GPU hold at its first probe (rc 75 naming the \
         hold's owner) instead of waiting for it; `tools/gate-batch.sh --round-ledger` sets it \
         in each item's box env. Unset or `0`: the run waits for the hold, as today.",
    ),
    runner(
        "BLOOMERY_HOST_BOUND",
        Some("ref/host-rate.sh"),
        "Seconds one thread count of `tools/ref/host-rate.sh` may run.",
    ),
    runner(
        "BLOOMERY_HOST_LEASE",
        Some("ref/host-rate.sh"),
        "`tools/ref/host-rate.sh`'s handshake with `bench_v41_host`: `1` says the run \
         holds the lease.",
    ),
    runner(
        "BLOOMERY_IK_CTX",
        Some("ref/ik-draft.sh"),
        "`tools/ref/ik-draft.sh`: both engines' context.",
    ),
    runner(
        "BLOOMERY_IK_DRAFT_PARAMS",
        Some("ref/ik-draft.sh"),
        "`tools/ref/ik-draft.sh`: the reference engine's `--draft-params`.",
    ),
    runner(
        "BLOOMERY_IK_NCMOE",
        Some("ref/ik-draft.sh"),
        "`tools/ref/ik-draft.sh`: replaces `--n-cpu-moe` in the reference engine's GPU \
         flags for one run.",
    ),
    runner(
        "BLOOMERY_IK_SPEC",
        Some("ref/ik-draft.sh"),
        "`tools/ref/ik-draft.sh`: the reference engine's DSpark stage, `dspark[:k=v,...]`.",
    ),
    runner(
        "BLOOMERY_KV_PREFETCH_CHILD",
        None,
        "The model attention gate's handshake with the child it runs of its own test \
         binary: set, the process is the prefetch child.",
    ),
    runner(
        "BLOOMERY_LCPP_NCMOE",
        Some("ref/ik-draft.sh"),
        "`tools/ref/ik-draft.sh`: replaces `--n-cpu-moe` in llama.cpp's flags for one run.",
    ),
    runner(
        "BLOOMERY_LEASE_HELD",
        Some("ref/lease-hold.sh"),
        "The pid of the `tools/ref/lease-hold.sh` a command runs under: `lease_take` \
         refuses a second lease inside it.",
    ),
    runner(
        "BLOOMERY_LEASE_POLL",
        Some("ref/lease-probe.sh"),
        "Seconds between the box guard's polls; the tools' stub tests shorten it.",
    ),
    runner(
        "BLOOMERY_MIN_FREE_GIB",
        Some("gate-batch.sh"),
        "Mac side: the disk floor in GiB `tools/gate-batch.sh` checks before its first lane \
         and `tools/mac-check.sh` before its first cargo command; unset means each script's \
         own constant.",
    ),
    runner(
        "BLOOMERY_MT_CHILD_DUMP",
        None,
        "The model threading gate's handshake with the child it runs of its own test \
         binary: the file the child writes.",
    ),
    runner(
        "BLOOMERY_NIGHT_BOUND",
        Some("nightly-real.sh"),
        "Seconds the night's real-tier batch may run before `tools/nightly-real.sh` stops it; \
         21600 when unset.",
    ),
    runner(
        "BLOOMERY_NIGHT_DIR",
        Some("nightly-real.sh"),
        "Where `tools/nightly-real.sh --pull` puts the night's ledger and report on this machine; \
         `~/.cache/bloomery/night-pull` when unset.",
    ),
    runner(
        "BLOOMERY_NIGHT_HOME",
        Some("nightly-real.sh"),
        "The night run's own directory (its ledger, reports, worktree and lock); \
         `~/.cache/bloomery/night` when unset.",
    ),
    runner(
        "BLOOMERY_NIGHT_LOCK",
        Some("nightly-real.sh"),
        "Set by `tools/nightly-real.sh` for its in-tree pass: the lock file the outer pass holds.",
    ),
    runner(
        "BLOOMERY_NIGHT_NOTIFY",
        Some("nightly-real.sh"),
        "A command `tools/nightly-real.sh` calls as `<command> <state> <report>` when the night ends \
         (green, red, skip or failed); unset, nothing is told.",
    ),
    runner(
        "BLOOMERY_NIGHT_PULL",
        Some("nightly-real.sh"),
        "The night's directory on the gate machine that `tools/nightly-real.sh --pull` reads; \
         `~/.cache/bloomery/night` when unset.",
    ),
    runner(
        "BLOOMERY_NCU_COUNT",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner: launches of each kernel it profiles.",
    ),
    runner(
        "BLOOMERY_NCU_DEPTHS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's depth form: the depths it profiles.",
    ),
    runner(
        "BLOOMERY_NCU_FORM",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's form: `generate`, `gemm`, `ds41pp` or `q3pp`.",
    ),
    runner(
        "BLOOMERY_NCU_GEMM_ARM",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's gemm form: the `gate_p8` grouped-GEMM arm it profiles.",
    ),
    runner(
        "BLOOMERY_NCU_KERNEL",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's q3pp form: the kernel entry it profiles.",
    ),
    runner(
        "BLOOMERY_NCU_KERNELS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner: the kernel names it profiles, a regular expression.",
    ),
    runner(
        "BLOOMERY_NCU_LAYER",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's prompt forms: the layer whose launch it profiles.",
    ),
    runner(
        "BLOOMERY_NCU_METRICS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner: metrics asked for by name instead of the stall reasons.",
    ),
    runner(
        "BLOOMERY_NCU_MODE",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's depth form: `graph` or `eager`.",
    ),
    runner(
        "BLOOMERY_NCU_PER_STEP",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's depth form: launches its filter takes per step, which the \
         launch skip is counted in.",
    ),
    runner(
        "BLOOMERY_NCU_PROMPT",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's prompt forms: the prompt length.",
    ),
    runner(
        "BLOOMERY_NCU_SECTIONS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner: the report sections it asks for.",
    ),
    runner(
        "BLOOMERY_NCU_SKIP",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner: launches it skips before the first it profiles, instead of the \
         skip it derives.",
    ),
    runner(
        "BLOOMERY_NCU_SKIP_STEPS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's depth form: steps past the depth it skips before it profiles.",
    ),
    runner(
        "BLOOMERY_NCU_SOURCE",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's gemm and q3pp forms: `1` adds the per-instruction source page.",
    ),
    runner(
        "BLOOMERY_NCU_STALLS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner: the stall reasons it asks for.",
    ),
    runner(
        "BLOOMERY_NCU_TOTALS",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's summary: set, the kernels' total time, largest first, instead \
         of each kernel's medians.",
    ),
    runner(
        "BLOOMERY_NCU_UNIT",
        Some("ref/ncu-gpu.sh"),
        "The ncu runner's q3pp form: the ubatch it profiles.",
    ),
    runner(
        "BLOOMERY_NSYS_BLOCKED_US",
        Some("ref/nsys-ds41.sh"),
        "`tools/ref/nsys-ds41.sh`: the microseconds past which a host call is tabled as \
         blocked.",
    ),
    runner(
        "BLOOMERY_NSYS_DEPTHS",
        Some("ref/nsys-gpu.sh"),
        "The nsys runner: the depths, or prompt lengths in its prefill form, it traces.",
    ),
    runner(
        "BLOOMERY_NSYS_FORM",
        Some("ref/nsys-gpu.sh"),
        "The nsys runners: `prefill` traces a prompt instead of decode steps.",
    ),
    runner(
        "BLOOMERY_NSYS_LAST",
        Some("ref/nsys-ds41.sh"),
        "`tools/ref/nsys-ds41.sh`: the replays it tables.",
    ),
    runner(
        "BLOOMERY_NSYS_LAYER",
        Some("ref/nsys-ds41.sh"),
        "`tools/ref/nsys-ds41.sh`'s prefill form: the layer-batch it tables alone.",
    ),
    runner(
        "BLOOMERY_NSYS_MARKER",
        Some("ref/nsys-gpu.sh"),
        "`tools/ref/nsys-gpu.sh`: the kernel whose launches cut the trace into steps.",
    ),
    runner(
        "BLOOMERY_NSYS_MODE",
        Some("ref/nsys-gpu.sh"),
        "`tools/ref/nsys-gpu.sh`: `graph` or `eager`.",
    ),
    runner(
        "BLOOMERY_NSYS_N",
        Some("ref/nsys-gpu.sh"),
        "The nsys runners: the steps each traced run generates.",
    ),
    runner(
        "BLOOMERY_NSYS_TOP",
        Some("ref/nsys-gpu.sh"),
        "The nsys runners: the kernel rows they table.",
    ),
    runner(
        "BLOOMERY_OTHER_STRICT",
        Some("ref/lease.sh"),
        "The lease's guards: `1` ends a timed run (75) where another tenant's work would \
         only mark its row.",
    ),
    runner(
        "BLOOMERY_OXIDE_BACKENDS",
        Some("oxide-backend.sh"),
        "The directory the cuda-oxide backends are built into and read from, one \
         `<rev>/` each; unset, `${CARGO_HOME:-~/.cargo}/cuda-oxide-bloomery`.",
    ),
    runner(
        "BLOOMERY_PACK_BUDGET",
        Some("gate-batch.sh"),
        "Mac side: the host byte budget `tools/gate-batch.sh` gives the pack of lane X (bytes, a \
         positive integer); unset means the script's `PACK_BUDGET` constant; the self-test \
         shrinks it.",
    ),
    runner(
        "BLOOMERY_PLACEMENT_TABLE",
        None,
        "The placement gate: `1` prints the per-tensor table too.",
    ),
    runner(
        "BLOOMERY_PROFILE_CHILD_DUMP",
        None,
        "The model profile gate's handshake with the child it runs of its own test \
         binary: the file the child writes.",
    ),
    LeverSpec {
        name: "BLOOMERY_PROFILE_DEPTH",
        class: Class::R,
        kind: Kind::Count {
            min: 0,
            max: u64::MAX,
            trim: false,
        },
        default: Unset::Means("no prompt first"),
        doc: "`tools/ref/profile-measure.sh`: the profiled run first prefills depth-decode's \
              prompt of this depth.",
        site: Site::Env {
            script: Some("ref/profile-measure.sh"),
        },
    },
    runner(
        "BLOOMERY_PROFILE_LEVELS",
        Some("ref/profile-measure.sh"),
        "`tools/ref/profile-measure.sh`: the `BLOOMERY_PROFILE` levels it runs.",
    ),
    runner(
        "BLOOMERY_Q_CARD",
        Some("box.sh"),
        "Mac side, with `BLOOMERY_BOX_QUEUE=1`: the queue lane of the job, `3090`, `a6000`, `both`, \
         `any` (the daemon picks a card; the job reads it from `$SIGNALBOX_CARD`) or `none`. Unset: \
         `BLOOMERY_CARD`, else the card a `BLOOMERY_GATE_CARD` entry of `BLOOMERY_BOX_ENV` names, else `any` for a \
         command whose every device run is an `any`-form `tools/gpu-gate.sh` call, else `3090`; both set to \
         different values is refused.",
    ),
    runner(
        "BLOOMERY_Q_CLASS",
        Some("box.sh"),
        "Mac side, with `BLOOMERY_BOX_QUEUE=1`: the job's class, `lead`, `round`, `sitting` or \
         `fill`, which sets its priority on the daemon; unset means `round`.",
    ),
    runner(
        "BLOOMERY_Q_JOB",
        Some("ref/lease.sh"),
        "The box queue job a runner started under; the lease's trace names it.",
    ),
    runner(
        "BLOOMERY_Q_PRED_S",
        Some("box.sh"),
        "Mac side, with `BLOOMERY_BOX_QUEUE=1`: the job's predicted wall in whole seconds (at \
         least 1); unset prints `predicted unknown` and the job goes without one.",
    ),
    runner(
        "BLOOMERY_RATE_CORE",
        Some("ref/qdot-rate.sh"),
        "`tools/ref/qdot-rate.sh`: the core its bench runs on.",
    ),
    runner(
        "BLOOMERY_REF_BACKEND",
        Some("ref/argmax.sh"),
        "The reference dumpers: `cuda` runs the reference engine's GPU build instead of \
         its CPU one.",
    ),
    runner(
        "BLOOMERY_REF_BATCH_PREFILL",
        Some("ref/argmax.sh"),
        "`tools/ref/argmax.sh`: `1` lets the reference engine prefill in a batch instead \
         of a step per id.",
    ),
    runner(
        "BLOOMERY_REF_BUILD",
        Some("ref/dump.sh"),
        "The reference build a dumper's set records in its manifest; the dump runners \
         hand it to the C++ dumpers.",
    ),
    runner(
        "BLOOMERY_REF_CTX",
        Some("ref/argmax.sh"),
        "`tools/ref/argmax.sh`: the reference engine's context, the profile's when unset.",
    ),
    runner(
        "BLOOMERY_REF_GEN",
        Some("ref/argmax.sh"),
        "`tools/ref/argmax.sh`: greedy steps appended after the prompt's.",
    ),
    runner(
        "BLOOMERY_REF_MODEL_PROFILE",
        Some("box.sh"),
        "The profile `BLOOMERY_REF_MODEL` was exported under: `tools/box.sh` exports it, \
         and `tools/ref/ref-paths.sh` refuses a script that picks another.",
    ),
    runner(
        "BLOOMERY_REF_TOKENS",
        Some("ref/dump.sh"),
        "The token ids `tools/ref/dump.sh` dumps a reference set of, instead of the \
         profile's.",
    ),
    runner(
        "BLOOMERY_REF_TOKENS_SHA256",
        Some("ref/dump.sh"),
        "The sha256 of the ids file a dumper's set names, which the dump runners hand the \
         C++ dumpers.",
    ),
    runner(
        "BLOOMERY_REF_WRITE",
        Some("ref/dump.sh"),
        "The C++ dumpers' write guard: `1` writes the set, `0` or unset refuses; the dump \
         runners set it.",
    ),
    runner(
        "BLOOMERY_RELEASE_TARGET",
        Some("release/build.sh"),
        "`tools/release/build.sh`: `aarch64` builds the GB10 archive cross on an x86_64 \
         machine; unset builds the machine's own archive. Any other value is refused by \
         name (64).",
    ),
    runner(
        "BLOOMERY_ROUTER_BOUND",
        Some("ref/router-trace.sh"),
        "Seconds `tools/ref/router-trace.sh` lets its harness run.",
    ),
    runner(
        "BLOOMERY_ROUTER_IDS_MD5",
        Some("ref/router-trace.sh"),
        "The md5 of the ids a router trace ran over, which `tools/ref/router-trace.sh` \
         hands its harness.",
    ),
    runner(
        "BLOOMERY_ROUTER_WRITE",
        Some("ref/router-trace.sh"),
        "The router trace harness's write guard: `1` writes the set, `0` or unset \
         refuses.",
    ),
    runner(
        "BLOOMERY_SELFTEST_LOAD",
        Some("bloomery/selftest.py"),
        "The self-test's synthetic 1-minute load. `tools/bloomery/selftest.py` reads it \
         instead of the host load, and `tools/boxq.py`'s load-ready case sets it. The \
         shell caller does not.",
    ),
    runner(
        "BLOOMERY_SELFTEST_NCPU",
        Some("bloomery/selftest.py"),
        "The self-test's synthetic CPU count, read with the synthetic load. Unset, the \
         host's CPU count.",
    ),
    runner(
        "BLOOMERY_SPILL_STRICT",
        Some("ptx-spill-check.sh"),
        "`1` makes a binary whose `jit_local` column no pin held (a driver the table's \
         `# jit-driver:` line does not list) a violation in `tools/ptx-spill-check.sh`: rc 1, \
         naming the driver and the next step. Unset or `0` leaves it a counted line and rc 0; \
         the nightly batch and the release batch set it in `tools/gate-batch.sh`'s environment.",
    ),
    runner(
        "BLOOMERY_SPLITK_BAND_DUMP",
        None,
        "The model attention gate's handshake with the child it runs of its own test \
         binary: the file the split-K band child writes.",
    ),
    runner(
        "BLOOMERY_SPLITK_CHILD_DUMP",
        None,
        "The model attention gate's handshake with the child it runs of its own test \
         binary: the file the split-K child writes.",
    ),
    LeverSpec {
        name: "BLOOMERY_TIER",
        class: Class::R,
        kind: Kind::Words(&["real", "fixture"]),
        default: Unset::Is("real"),
        doc: "The tier a box command runs in: `real` is the files the model profiles name, \
              `fixture` the small files `fixture generate` writes, one directory a family. \
              `tools/box.sh` reads it from the environment or `BLOOMERY_BOX_ENV` and resolves the \
              model file and `BLOOMERY_CARD_BUDGET` from the family's fixture \
              (`tools/ref/ref-paths.sh`; a family with none is refused, never run on its real file); \
              `tools/gate-batch.sh --tier` passes it to every item, `tools/gpu-gate.sh` takes no \
              V4.1 load lock for a resolved fixture, and a gate's clauses run by their tag \
              (`crates/gpu-gates/src/tier.rs`). It is part of every ledger key.",
        site: Site::Env {
            script: Some("box.sh"),
        },
    },
    runner(
        "BLOOMERY_TIMING_CARDS",
        Some("ref/timing-card.sh"),
        "`a6000+3090`: a depth runner times both cards for the separate A6000+3090 table \
         (`tools/ref/timing-card.sh`); unset, one card.",
    ),
    runner(
        "BLOOMERY_TIMING_GPU",
        Some("ref/timing-card.sh"),
        "The card a timed run takes, the A6000 when unset; in `tools/box.sh`'s local mode a \
         UUID `nvidia-smi` lists, the machine's one card when unset \
         (`tools/ref/timing-card.sh`).",
    ),
    runner(
        "BLOOMERY_VERIFY_BIN",
        Some("ref/bench-verify-rows.sh"),
        "The verify bench of `target/release` `tools/ref/bench-verify-rows.sh` runs, \
         `bench_verify_rows` when unset (`just bench-hy4-verify` names `bench_hy4_verify`).",
    ),
    runner(
        "BLOOMERY_VISION_BOUND",
        Some("ref/vision/dump-vision.sh"),
        "Seconds each vision dump run may take.",
    ),
    runner(
        "BLOOMERY_WARM_ROWS",
        Some("ref/cold-blocks.sh"),
        "`tools/ref/depth-ds41.sh` and `depth-qwen3moe.sh` (through `cold-blocks.sh`): `1` runs \
         each of our arms once more on the same ids right before its row (a discarded `PRIME` \
         row) and runs a counted row the cold tag marks once more (`COLD`, then its row or `FAIL \
         rc=cold`); `0` (unset) runs and prints as before; anything else is refused.",
    ),
    runner(
        "BLOOMERY_SESSION_URL",
        Some("release/pass_checks.py"),
        "`tools/release/pass_checks.py`: the URL of the live `bloomery-serve` a release sitting's \
         cell checks, when no URL argument is given.",
    ),
    runner(
        "BLOOMERY_SESSION_PID",
        Some("release/pass_checks.py"),
        "`tools/release/pass_checks.py`: the default of `--pid`, that server's process, probed \
         after every check (alive and not a zombie).",
    ),
    runner(
        "BLOOMERY_SESSION_STDERR",
        Some("release/pass_checks.py"),
        "`tools/release/pass_checks.py`: the default of `--stderr`, the file that server's stderr \
         goes to; its `plan` and `load` records and an off cell's refusal are read from it.",
    ),
    runner(
        "BLOOMERY_SESSION_DIR",
        Some("release/pass_checks.py"),
        "`tools/release/pass_checks.py`: the default of `--dir`, where each check's request and \
         reply are kept, one JSON a check.",
    ),
    LeverSpec {
        name: METAL_BREADCRUMB,
        class: Class::D,
        kind: Kind::Path,
        default: Unset::Means("off: no breadcrumb written"),
        doc: "Metal host crash breadcrumb: names a file each driver-facing call class \
              (`queue`, `set`, `event`, `commit`, `wait`, `teardown`) and each e2e-gate clause \
              appends one fsync'd line to before the call, so the file's last line names the call \
              in flight after a kernel panic; unset it is one branch off the step path.",
        site: Site::Direct {
            at: &[InPlace {
                file: METAL_STREAM,
                round: METAL_BREADCRUMB_STAYS,
            }],
            phase: Phase::Load,
            by: Readers::Every,
        },
    },
    runner(
        "BLOOMERY_INK2_FOLD",
        Some("ref/needs-env.sh"),
        "An Inkling 2 Mini UD GGUF as downloaded (an i-quant fused gate·up stack with its per-expert `.scale` tensor beside it) and its scale-folded copy, `<raw file>,<folded copy>`: `gate-inkling2-fold` serves both one after the other and holds them to the same greedy ids, and a batch defers it by name where this is unset.",
    ),
];
