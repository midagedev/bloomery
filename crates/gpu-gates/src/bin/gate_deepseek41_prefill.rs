//! GPU gate for the V4.1 prompt batch (`body::prefill`) on the gate
//! placement (`crate::gate_card::plan_gate`: the 3090's bytes in the real tier, the largest
//! visible card under the header's card budget in the fixture tier): a batched prefill of `P` ids leaves
//! the model where `P` decode steps over the same ids leave it, the route
//! ids and weights bit for bit and the last logits within a band from the
//! error model — the two paths fold the same exact integer block sums and
//! reassociate them in f32, so the batch's logits sit at a pinned distance
//! from the steps', not on their bits — while the calls' own structure
//! (which rows their needs say they wrote, which features they kept, which
//! cuts they grant) is held to the steps exactly.
//!
//! The ids are the first [`ORACLE`] + 1 of `$BLOOMERY_DATA/engram/corpus-prose.ids`
//! (V4.1 text ids, one per line). The feature tap is attached with the DSpark
//! draft's `target_layers` (`$BLOOMERY_DSPARK_MODEL`, header only), and each
//! call keeps the features of its last `attention.sliding_window` positions
//! of that draft — the rows a draft's window-only layers hold.
//!
//! The batch runs the CED triangle (`body::Need`): above the last layer that
//! owns a compressor, a layer runs only the positions a later reader needs,
//! so it writes the ring shadow rows of those positions alone. The contract
//! is therefore not "every shadow row is written" but: the calls' needs name
//! the rows they wrote, and no cut `Body::keep_point` grants restores a row
//! outside those — what the batch leaves unwritten is never claimed. The
//! rows' values are the band's business (they reach the verdict through the
//! logits), not a comparison of their own.
//!
//! - **Clear.** First, right after the load and the step's capture, before
//!   any other call touches the model: three arms through the session
//!   (`app::Session::arms`), each after the first from `Session::clear` —
//!   arm A, a prompt call of the first [`CLEAR_A`] prose ids and its decode
//!   steps; arm B, the code corpus at another length, and its steps; arm A
//!   again. The first A stands in for a fresh process, so the second must
//!   equal it in every field that is not a time: the position it starts at,
//!   its tokens, its last logits (FNV-1a 64), every layer's window ring and
//!   compressor state and the compressed rows and index keys below its end,
//!   the call's needs and queue counts, the prompt stats' counts and the host
//!   tier's integer counters over the arm. A's length is the least that
//!   leaves every kind of call state for its steps to read: past the window
//!   (the ring wraps), not a multiple of any ratio above one (the call leaves
//!   a half group in each compressor state, which its steps complete), past
//!   `top_k` rows at every ratio at the call's last position (every indexer
//!   stream selects inside the call), and more than one batch. Those premises
//!   are checked against the file's hyperparameters and refused by name when
//!   A no longer meets them.
//! - **Attention count.** Then two direct launches of the
//!   attention with a visible count past its source's rows — window keys past
//!   the ring's, compressed rows past the stream's — each raise the fault word
//!   at `attn_count`; a launch within the rows raises nothing.
//! - **Router.** On synthetic rows (384 experts of 256 values, 11 tokens):
//!   the decode shape one token at a time and the batch shape over all
//!   eleven give the same ids and weights bit for bit, and a −inf bias, a
//!   NaN in one expert's row, or one expert's logit overflowing to +inf or
//!   to −inf (the finite weight 1 against activations of `f32::MAX`) raises
//!   the fault word at `router` in both.
//! - **Raise sites.** Launched alone on synthetic inputs, where no route can
//!   send them: `ds41_ffn_places` and `ds41_ffn_handoff` with ids at and
//!   past the stack raise `expert_id` and give those slots HOST (the handoff
//!   still carries the ids as they came), with ids inside it raise nothing.
//!   The same for `ds41_ffn_handoff_8` through the launcher, which picks it
//!   for an 8-slot `PageLayout` (a past id at slot 7 among them), writing no
//!   word of the image but its fields; a handoff of 5 or 7 slots is
//!   refused by name. The same for `ds41_ffn_handoff_9` over a 9-slot
//!   `PageLayout` (past ids at slots 4 and 8), a handoff of 5, 7 or 11 slots
//!   refused by name, and for `ds41_ffn_handoff_10` over a 10-slot
//!   `PageLayout` (past ids at slots 3 and 9), a handoff of 11 slots
//!   refused by name. Then the prompt batch's 8-slot entries through their
//!   launchers: `ds41_ffn_card_acc_8` against the host rule
//!   `runtime::combine::card_sum` bit for bit (the six-slot entry against the
//!   same rule at six and `card_sum_elem`), `ds41_card_gather_8` copying
//!   column `order[j] / 8` and raising `expert_id` for an entry past the
//!   slots, both refusing 5, 7 and 9 slots by name and both free of a local
//!   depot.
//!   Then `ds41_expert_gate_up_tiles` on a layer's card stacks over the tiles
//!   of the table the bucket rule writes for two tokens routed to the same
//!   four card experts and two host slots each: it raises nothing, every card
//!   entry is the step's gate·up (`enqueue_expert_gate_up`) of its slot's
//!   token bit for bit, and the entries past the table's count keep what they
//!   held; over the same tiles with the table's last run ending past the
//!   slots, that run's tile raises `expert_id` and writes none of its entries.
//! - **Projections.** On layer 3's resident weights and synthetic
//!   activations, the batch-wide launches of the attention projections
//!   against the chunk launches they replace: the grouped Q3_K gemv
//!   (`attn_output_b`, columns 3..17 in groups of 5, 8, 1) group by group
//!   against the plain launch on the group's columns alone, and its
//!   token-major copy against the host's; wo_a's grouped block diagonal
//!   (tokens 2..15 in groups of 1, 8, 4) against the m-column launch;
//!   HC_PRE in groups of 3, 8, 8, 1 against the plain launch per group, and
//!   a second grouped launch equal to the first; nothing written past any
//!   output. Then the launchers' refusals: a first group outside
//!   `1..=min(8, cols)`, columns past the activation, an output a column
//!   short, a quantizer past its form's columns, rows past the projection's,
//!   more groups than HC_PRE's scratch. A group that reads its neighbour's
//!   column fails here, before the cases.
//! - **First routed seam.** Then the locator's machinery at each `P` of
//!   [`SEAM_PS`]: the steps' every seam recorded, then the batch of the same
//!   ids with every seam read back. The first seam whose streams leave the
//!   steps' bits must be the FFN seam of a routed layer (the header's layer
//!   table), held per token to max |Δ| at most the derived sum-order band
//!   ([`seam_band`]) times the stream's max |x|, save at most an eighth of
//!   its tokens, each within one requantized code of the down's input more
//!   ([`step_band`], `logits_band::seam_verdict`); every seam before it is the
//!   steps' bits, so a first difference elsewhere is a defect outside the
//!   experts.
//! - **Hosted-expert catcher.** At each `P` of [`CATCHER_PS`], the same
//!   machinery with the batch's default card blocks on the tile path the
//!   steps keep (`Body::set_batch_card_tiles`, the gate's switch alone): the
//!   batch must be the steps bit for bit — no seam differs and the last
//!   logits' fnv64 is the oracle's. The grouped GEMM's sum order is the only
//!   difference the cases' band admits; with it gone, any difference is a
//!   wrong hosted expert, and the clause names the first seam that differs.
//! - **Fault, reset, clean.** A NaN in the scale of every card expert's
//!   first gate row makes a prefill of [`FAULT_P`] ids fault; with the
//!   scales put back and the model reset, a prefill of the smallest case's
//!   `P` must raise nothing and give the oracle's numbers within the cases'
//!   band. Then the same for steps: a poisoned step faults, and after
//!   a reset `P` clean steps give the oracle's logits bit for bit — the
//!   steps' path is the ruler's own. A quantizer that
//!   reads a column its call did not write — a slot the host serves, or one
//!   outside the batch's block — finds the faulted call's NaN there.
//! - **Group fault.** A clean prefill of `group_fault_p` ids (the most, up to
//!   [`GROUP_FAULT_P`] = four whole batches on the real file, at which the call's even batch
//!   split (`body::batches`) has at least three batches and the header's triangle starts a
//!   card layer's block inside the second batch: 2048 there, 1168 on the fixture)
//!   names, through its needs, a layer with card experts whose
//!   block starts inside the second batch; with that layer's card experts
//!   poisoned alone, the same prefill returns the fault at that layer as the
//!   named error — through the host tier's check at a later serve of the
//!   group, or the group's own read at its end — and the model is poisoned
//!   and refuses the next call. Then the same fault followed in its group by
//!   an observer's error at the planted batch's next attention seam, before
//!   any serve can see the fault: the call still returns the fault at the
//!   planted layer, not the observer's error, and the model is poisoned —
//!   a fault never outlives a call that is taken back. After each failed
//!   call the prompt stats (`body::PrefillStats`) hold whole groups only: a
//!   group that failed added nothing, so the waits, copies and union calls
//!   sum to at most the enqueue time, and no layer-batch or queue entry is
//!   counted without its group's batches.
//! - **Oracle, one run.** From a reset, the ids decode-stepped one at a time
//!   through the graph. After the step at each case's position `P − 1` the
//!   gate records the head's logits as bits; after the step at `P`, the
//!   logits again. The steps' record stays exact — it is the ruler the
//!   cases' band measures the batch's distance from.
//! - **Cases.** For each `P` of [`CASES`] and each split of [`SPLITS`] (its
//!   parts as consecutive prefill calls, each call its own triangle): reset,
//!   the calls, then their structure against the oracle — the kept feature
//!   positions are the needs' own, every cut `0 < k <= P` that `keep_point`
//!   grants restores only rows the needs say the calls wrote — and the
//!   logits against the oracle's steps within the band: the call's last
//!   logits and the one step after, top-1 equality at every position whose
//!   steps' top1−top2 margin is at least the case band's margin with at most
//!   `LOGITS_CLEAR_PIN` disagreements, and max and RMS |Δlogit| at most the
//!   band's pins ([`CaseBand`]: the real tier's `HEAD_MARGIN_V41` at 0–1 and
//!   `MARGIN_FLOOR` past them in the shared pins, the fixture's
//!   `PREFILL_MARGIN_V41_FIXTURE` at every position in
//!   `PREFILL_PINS_V41_FIXTURE`), every measured value printed one line a
//!   case. The splits are 700 + 400, and two whose second call sits
//!   on either side of the length where the triangle starts to cut the last
//!   compressor owner's block (`ced_reach`: `CHUNK + window · (layers above the owner)` =
//!   8 + 128 · 19 = 2440 positions from an aligned end on the real file, layer 20 of 40;
//!   8 + 128 · 3 = 392 on the fixture, its layer 5 of 9): on the real file 1800 + 1000
//!   (the total past it, the second call short of it) and 300 + 2700, on the fixture
//!   300 + 200 and 100 + 700. A split list that does not straddle the derived reach is a named
//!   error, and one case measures the engine's block start at the owner against it.
//! - **Wide taps.** `P` = 1100 keeping the features of 300 positions: the
//!   tapped layers' blocks widen past the window the triangle gives them.
//! - **Rollback.** After a prefill of 1100 ids: a cut inside the call is
//!   refused by name (`keep_point` grants less), the call's own tail is
//!   granted, and stepping from there gives the oracle's logits at 1099 and
//!   1100 within the band (the steps run over the call's restored state).
//! - **Take back.** After a prefill of 700 ids, a call of 400 more whose
//!   feature reader fails once the batch has run: the call is taken back to
//!   700, and the same call again gives the oracle's logits at 1099 and 1100
//!   within the band.
//! - **Snapshot.** The body cuts a prompt call of 1100 ids with a mark at 700
//!   there (`Body::prefill_splits`), which then keeps 700; the state saved
//!   (`body::snapshot`), the ids reversed prefilled over it from a reset, the
//!   state put back (`body::resume`): the model stands at 1100 with the ids,
//!   every layer's ring, compressor state, compressed rows and keys are the
//!   saved ones' md5, the saved state and the body grant the same cuts, the
//!   next step gives the oracle's logits at 1100 within the band, and a cut
//!   back to 700 then steps to 1100 give its logits at 1099 the same way
//!   (the ring rows restored from the saved shadow).
//!
//! `--cand` (G2b, weekly — `just weekly-gpu-ds41-cand`; it runs nothing
//! else): after the load and the capture, a prompt call of the first
//! [`CAND_FIRST`] prose ids, whose end `keep_point` grants; then positions
//! [`CAND_FIRST`]`..`[`CAND_END`], across the 16,384 positions past which the
//! candidate mask selects, as one batch call, and — taken back to
//! [`CAND_FIRST`] — as one decode step each: the last logits within the
//! cases' band (top-1 at the clear position, max and RMS |Δlogit| at most
//! the pins), every measured value printed. The batch's chunks keep their
//! candidate blocks per row of words, its steps per pass: the two paths
//! share only the kernels.
//!
//! `--bulk` (under `BLOOMERY_PREFILL_BULK`, and only under it; it runs
//! nothing else): the bulk pass, whose layers stream every routed expert the
//! card does not hold, against the steps. First one call by how a sub-layer moves
//! every position's streams: the first routed experts as plain calls of the same
//! ids move them, at most an eighth of a batch's positions too far off and no
//! whole chunk of them ([`FFN_MOVE`]; damage to fewer is not seen), and with no
//! residency machine the first attention of each kind and every engram past
//! layer 0, batch-wide there alone, as a bulk call with none batch-wide moves
//! them, no position too far off ([`ATTN_MOVE`]); where the slots are lent each live one holds its expert's
//! bytes before a step runs on it. Under a lever of more than 4,096 rows that
//! call's layers join in two chunks, by the share's count. The decode oracle over the prose
//! ids, then [`BULK_CASES`] as one call each and [`BULK_SPLIT`] as two, held
//! to what the cases above are held to — the last logits' band, the taps,
//! the cuts `keep_point` grants — and each to its witness: a call long
//! enough ran layers in bulk, copied experts for them and left others to the
//! host, by the lane's and the share's own counts, in a pass a lever's rows
//! (under 2,048 of them two a call, the late layers without a row in the
//! first); under a set `BLOOMERY_RESIDENCY` word that runs the machine, each
//! call also borrowed slots of the experts' stacks and its pick moved experts,
//! some of them under its last pass wherever it left a slot alone (mutant:
//! `bulk_ends` keeping no policy, whose picks all wait for the pass's end), and
//! every slot the residency ledger calls live then holds its
//! expert's bytes of the file, read back from the card. The model's reset leaves
//! the machine as it stands, so a call may find flips of earlier steps on their
//! way into slots it borrows; one case makes that so: steps, a call that
//! borrowed such a slot (its count is the witness), the steps the flip lands
//! in, and the same reading. Then the
//! fault inside a bulk pass: the named error at the planted layer, the poison,
//! the next call refused, and after a reset the same call in the band. Then the
//! split's second call failing in a pass without a fault, by an observer's error
//! at a middle layer's attention seam and by a copy the lane cannot stage: the
//! error by name, no poison, the model at the call's start with the experts the
//! card held there (mutant: `bulk_close` keeping the moves of a call that
//! failed), every live slot its expert's bytes, and with no reset the same call
//! in the band. A copy's failure
//! is planted three ways: the call's first, recorded whenever its thread gets
//! there; and every copy of a layer, recorded only once the last of them is
//! queued, where no later copy tells of it — the first layer's, which must end
//! the call before the next split reads a pick, and, where the slots are lent,
//! the last layer's, which only the group's end can find. Under a lever of
//! fewer rows than the split's second call, that call run a part at a time
//! ([`bulk_parts_case`]): from the same experts in the same slots, the bits, the
//! cuts and the card's experts the one call leaves, a pick behind the last part
//! alone, and an open call that only its own next part or a cut to its start
//! goes on from (mutants: `lay_seed` without its first reseed, which starts the
//! parts from other slots; `call_ended`
//! giving `bulk_close` `kept` alone, which picks behind every part; `call_of`
//! answering the part's own ids, which plans each part as a call). Last,
//! where the slots are lent, a give-back with a copy that fails: the call's error,
//! then every step and call refused by name, after a reset too. Before
//! them, the plan of the pass on a card too small for it: refused by name with
//! its size. A plan whose card holds every expert streams nothing and is a named error; on a fixture
//! `BLOOMERY_CARD_EXPERTS_CAP` leaves some on the host.
//!
//! `--bulk-grow` (under a set `BLOOMERY_KV_FLOOR` and a residency word that runs
//! the machine, `BLOOMERY_PREFILL_BULK` unset or naming [`P_MAX`] rows; it runs
//! nothing else): the pass as a server runs it, whose K/V grows by taking the
//! experts' slots and gives them back at a reset. The load has made the pass's pinned
//! memory, but under an unset lever where host experts yield to it (mutant:
//! `make_bulk_once` without its `ready`). An unset lever's is its largest pass's, and
//! the first call's pass is a smaller one, which keeps the pass (mutant:
//! `BulkHostMade::most` as the asked size alone, `the pass went off`). One call of [`P_MAX`] ids, or of
//! [`unset_from`] under an unset lever, each
//! time against the same steps and with every live slot read back: on the load's
//! slots; in a second slot, whose first pages the card has no free byte for, so
//! the call itself takes slots before it borrows; in the first slot again, over a
//! room mapped anew, and once more, over the same mapping; under a named lever, with slots left for a pass
//! of half the ids, two passes; with too few for the least pass, in the default
//! groups; after a reset that gives every slot back; and after one that gives a slot back under
//! a room still mapped over fewer. Each call's own counts say how it ran. Then prompts of one id
//! under the fewest the pass takes, of the fewest and of one more: the first in the default groups.
//!
//! `--bulk-yield` (under a set `BLOOMERY_KV_FLOOR` and a residency word, the lever
//! unset; it runs nothing else): the pass's host half against the plan's host
//! room. The plan is made at a room its growth to the cap passes, so the load
//! keeps host experts that yield to it. A call of [`unset_from`] ids makes the half
//! its passes need: the experts yielded cover it, and it is no larger than the
//! plan counts. Then the same call making its half anew against a plan that
//! counts none of it: it runs in the default groups, the reason named. Both
//! against the steps.
//!
//! `--cases a,b,…` runs those `P` only (the oracle then stops at the largest
//! one's `P + 1`); `--split` / `--no-split` turns the splits on or off, and
//! `--no-extra` the wide-taps and rollback cases: the FAIL-first runs use a
//! short subset.
//!
//! The levers it acts on are parsed once, at `main`
//! (`bloomery_levers::at_main`), and the model opens under them; a lever set
//! outside them is refused by name — `BLOOMERY_PREFILL` among them: the gate
//! runs the batched call whatever that lever says. `BLOOMERY_PREFILL_GROUP=n` picks how many
//! batches a group runs layer by layer (default 2; the `loaded` line names
//! it, with the bytes the batches past a group's first hold); 1 and 2 must
//! pass. `BLOOMERY_PREFILL_CUT=n` cuts each call at `n` positions a batch
//! (default 512, which the structure below is written for): the clauses
//! hold a call at any cut to the same bits and band, while the batch counts
//! named here and the clauses that pick a batch by `body::batches` read the
//! default cut. The
//! cases hold calls of
//! one batch, two, three (one group of three under 2), five (a pair, then
//! three) and six. `BLOOMERY_STEP_STATS=1`
//! times each layer's card work with events and prints, after each case, a
//! `stat prefill split` line (`body::PrefillStats`) — with the queue entries
//! the route and the shadow put in a layer-batch (`entries_route=`,
//! `entries_shadow=`), the host tier's batch-excluded slots (`excluded_lb=`)
//! and the batch-wide projections' card time (`card_proj_ms=`,
//! `card_proj_lb=`): runtime values on the gate card, not measurements, and
//! the events' reads add a wait per batch. A case of one call is held to its
//! per-layer-batch times first (`body::PromptCounts::check_split`: the split's
//! union, wait and card times their sums, or a named error).
//!
//! `--seams P` is the locator, not a verdict: `P` eager steps with every
//! seam's streams read back (the finite probe's `observed_step`), then a
//! batch of the same ids with every seam read back (`body::prefill_observed`),
//! and one line per seam — engram, attention, MoE of each layer — with the
//! tokens whose streams differ among those the batch ran and the largest
//! difference, up to the first seams that differ. The same machinery — the
//! steps' record and the batch's read-back, one owner ([`seam_record`]) —
//! also backs the first routed seam clause above.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_deepseek41_prefill", gate::run())
}

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_dspark.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the draft's header only; the loop half serves generate_ds41"
)]
mod dspark;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_finite.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the probe's streams; its non-finite report serves the other bins"
)]
mod finite;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_split.rs"]
mod split;

#[cfg(feature = "deepseek41")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_tier.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the path, the clause tags and the triangle's facts; the levers and the decode-step table serve the other gates"
)]
mod ds41_tier;

#[cfg(feature = "deepseek41")]
mod gate {
    use std::collections::BTreeMap;
    use std::num::NonZeroUsize;
    use std::ops::Range;
    use std::time::Instant;

    use app::Session;
    use bloomery_gpu::hc::{HC_MIX, HC_STREAMS, HcKernels, HcParams, HcPreArgs, HcPreScratch};
    use bloomery_gpu::host::served::prompt_pass;
    use bloomery_gpu::host::swap::SlotState;
    use bloomery_gpu::hybrid::{HOST, HandoffLayout, HandoffTarget, PageLayout, Slot};
    use bloomery_gpu::model::{ChainBody, StepMode};
    use bloomery_gpu::q4k_sel::tile_cap;
    use bloomery_gpu::weights::{DevWeight, Weights};
    use bloomery_gpu::{
        ColGroups, DeviceTensor, Fault, FaultSite, Gpu, GpuError, LAYER_NONE, Q8Act, Window,
        col_group, col_group_of,
    };
    use bloomery_gpu::{ElasticBody as _, KvRoomBody as _};
    use bloomery_gpu_deepseek41::attn::{self, AttnArgs, AttnKernels, LATENT};
    use bloomery_gpu_deepseek41::body::{
        self, Body, CedState, Deepseek41Model, Need, PromptCounts,
    };
    use bloomery_gpu_deepseek41::chain::ffn::{
        CardAcc, CardGather, CardStacks, FfnBatchKernels, FfnKernels, Handoff, Places, TiledGateUp,
        card_sum_elem,
    };
    use bloomery_gpu_deepseek41::dense::{
        DenseKernels, Q3kHeadsGroupsArgs, Q3kHeadsMcolArgs, RowsPart,
    };
    use bloomery_gpu_deepseek41::experts::{ExpertGateUp, ExpertKernels};
    use bloomery_gpu_deepseek41::router::{N_EXPERT, N_USED, RouterKernels, RouterOut};
    use bloomery_gpu_deepseek41::span::span;
    use bloomery_gpu_deepseek41::swap::LIVE_DELAY;
    use bloomery_gpu_gates::logits_band::{
        LOGITS_CLEAR_PIN, LogitsBand, Pins, RowsVerdict, row_distances, rows_within,
        seam_step_tokens, seam_verdict,
    };
    use bloomery_gpu_gates::prompts::{HEAD_MARGIN_V41, MARGIN_FLOOR};
    use bloomery_gpu_gates::{
        Fnv1a64, GateError, NAN_F16, activations, bits_equal, checks_failed, data_dir, kquant_d_at,
        no_local_depot, patch_bytes, record, row_bytes, verdict,
    };
    use bloomery_levers::{
        CARD_BUDGET, CARD_DONTNEED, CARD_EXPERTS_CAP, CED, ENGRAM_HELPER, HOST_LOCK, HOST_POPULATE,
        KV_FLOOR, KvHost, PREFILL_BULK, PREFILL_CUT, PREFILL_GROUP, PrefillBulk, R8, RESEAT,
        RESIDENCY, STEP_STATS,
    };
    use cuda_core::{DeviceBuffer, DeviceCopy};
    use gguf::Split;
    use gguf::quant::GgmlType;
    use model::arch::deepseek41::batch::{BULK_WIDE, CHUNK};
    use model::arch::deepseek41::hparams::{Hparams, LayerKind};
    use model::arch::deepseek41::names;
    use model::arch::deepseek41::place::{PlaceError, PlanInputs};
    use model::arch::names::routed_stacks;
    use model::placement::{HostGrow, Machine, PlanLevers, workstation};
    use runtime::{Target, Want};

    use crate::{dspark, finite, split};
    use bloomery_gpu_gates::kld;
    use bloomery_gpu_gates::rounding::gamma;
    use bloomery_gpu_gates::tier;

    const NAME: &str = "gate_deepseek41_prefill";
    /// Positions the oracle steps at most: the longest `--cases` P and one more. A run walks
    /// `top + 1` of its own cases and splits, 3001 for the default list.
    const ORACLE: usize = 4097;
    /// The longest `--cases` P, and the length of the CED reach case's call.
    const P_MAX: usize = ORACLE - 1;
    /// The prompt lengths: one position (the only one-position call, and the
    /// fault-reset case's clean `P`), the ring's wrap, the ubatch seam, and
    /// several ubatches — five (a pair, then three). Three batches
    /// (a lone last batch joining the group before it) is the wide-taps
    /// case's `P`, a pair with a partial last batch the 1800 + 1000 split's
    /// second call, six the 300 + 2700 split's.
    // PIN(2026-09-30): 2, 5, 1100 and 2600 cut (user-approved): 2 and 5 are
    // held by 1 and 127/129, 1100 by the wide-taps case on the same ids,
    // 2600 by the 1800 + 1000 split and the 2700-id call of 300 + 2700.
    // PIN(2026-10-10): 4096 cut, the oracle's walk 4097 → 3001 steps (52.7 s [derived]: 41.4 s of
    // steps and the case's 11.3 s): the user approved it for train wall; only the batch = step
    // equality at positions 3001–4096 goes. What still reads the depth: the CED reach case's prefill
    // of [`P_MAX`] = 4096 ids (one eight-batch call, needs only, no steps), `--cases 4096` by hand,
    // and the weekly `--cand` and `long --candidates` calls of 16,300 and 16,448 ids as the base of
    // a later comparison; no other landing gate runs a call of more than four batches (tier B7 and
    // B8 one and two, callstream four, the step gate feeds its prompts by steps) and none compares
    // one with steps.
    const CASES: [usize; 8] = [1, 127, 128, 129, 511, 512, 513, 2300];
    /// The splits on the real file: `ids[.. a + b]` as two prefill calls (module doc).
    const SPLITS: [(usize, usize); 3] = [(700, 400), (1800, 1000), (300, 2700)];
    /// The splits on a fixture. PIN(2026-10-08): the real list straddles the real file's reach of
    /// 2440 positions (1800 + 1000: the second call short of it and the total past it; 300 +
    /// 2700: the second call past it); the fixture's reach is 8 + 128 · 3 = 392 (its owner is
    /// layer 5 of 9), where 300 + 200 puts the second call short of it and the total past it,
    /// 100 + 700 the second call past it, and 700 + 400 stays (take-back and snapshot read the
    /// first). [`splits`] holds either list to the derived reach.
    const SPLITS_FIXTURE: [(usize, usize); 3] = [(700, 400), (300, 200), (100, 700)];
    /// The prompt lengths of the first routed seam clause (module doc): the
    /// shortest call, and a many-token one; the second is the longest the
    /// clause reads.
    const SEAM_PS: [usize; 2] = [1, 64];
    /// The hosted-expert catcher's prompt lengths (module doc): the shortest
    /// call, a partial batch, and the seam clause's longest.
    const CATCHER_PS: [usize; 3] = [1, 13, 64];
    /// The wide-taps case: `P` and the features it keeps.
    const WIDE: (usize, usize) = (1100, 300);
    /// The rollback case's `P` and the refused cut inside it.
    const CUT: (usize, usize) = (1100, 600);
    /// G2b's call before the crossing, and the crossing's end (module doc).
    const CAND_FIRST: usize = 16_300;
    const CAND_END: usize = 16_500;
    /// The bulk clause's calls (module doc): five batches and a partial one,
    /// past the least rows a pass streams for on the layers that run every
    /// row, and the longest call the oracle reaches.
    const BULK_CASES: [usize; 2] = [2700, P_MAX];
    /// The ids from which a call runs in bulk under a named lever: a shorter one's passes are 0.
    const BULK_LEAST: usize = 2048;
    /// The same of an unset lever in this gate's loads, and the call of its clauses: the load's
    /// own on a real file. A fixture's one card budget holds 1,745 experts, whose slots lend a pass
    /// of 8,192 rows 0.1 GB too little, so its load is told [`P_MAX`]; the value a load takes by
    /// itself is held by the body's unit tests.
    fn unset_from() -> Result<usize, GateError> {
        Ok(match tier::Tier::from_env()? {
            tier::Tier::Fixture => P_MAX,
            tier::Tier::Real => body::BULK_FROM,
        })
    }
    /// Its split: the first call short of a pass, the second one long enough,
    /// over the first's caches.
    const BULK_SPLIT: (usize, usize) = (700, 2900);
    /// The positions of the plain calls a bulk call's sub-layers are held to
    /// ([`bulk_seam_case`]): a default group of three batches, under
    /// [`BULK_LEAST`].
    const PLAIN_PART: usize = 3 * body::T_MAX;
    /// The sequences [`bulk_grow_cases`] feeds in turn.
    const GROW_SLOTS: NonZeroUsize = NonZeroUsize::new(2).expect("2");
    /// The card's page, the least [`bulk_grow_cases`] leaves none of: with one more
    /// free, slot 1's K/V needs one slot where it needs two, and the step behind its
    /// call takes no mapping down (read 2026-12-23: 12,219 pages taken for 12,220).
    const GROW_PAGE: usize = 2 << 20;
    /// How far a bulk call's routed experts may move a token's streams from
    /// where the plain calls' move them, as a share of that move.
    ///
    /// [derived] The calls run one set of weights through other launches, so
    /// they part by sum order and by the q8_1 codes it tips. Every code of a
    /// normal row rounded afresh is a distance of √2 · (2.9 / 127) / √12 =
    /// 9.3e-3 (2.9 the largest of 128 normal draws over their RMS); the SwiGLU
    /// product of two such rows is 1.6e-2, its own codes (5.4 for 2.9,
    /// [`STEP_BRIDGE`]) 1.7e-2: 2.4e-2 together. One slot of a token's six left
    /// out, beside the shared expert's whole output, is 0.15 of the move,
    /// another token's in its place 0.22. The bound is twice the first.
    /// Written before the first run, which read a median of 1.7e-2 and at most
    /// 18 of a batch's 512 positions over the bound, the farthest at 0.38:
    /// nearly all of them past 0.24 too, the size of another expert in a slot,
    /// so likely positions whose last expert the rounding changed (their routes
    /// were not read).
    const FFN_MOVE: f64 = 0.05;
    /// [`FFN_MOVE`] of an attention sub-layer, between two calls whose streams
    /// before it are the same bits. [derived 2026-12-23] The two paths read one
    /// quantizer's codes through one kernel's integers and part in the order a
    /// projection sums its blocks. Down the sub-layer that offset tips codes: an
    /// offset of δ of a row adds √(0.8 · s · δ), s = 2.9 / 127 a code's step, so
    /// 1e-7 is 4e-5, 9e-4, 4e-3 and 1e-2 after one to four projections, and
    /// never more than every code rounded afresh: 9.3e-3 a projection, 2.1e-2
    /// for the five, 4e-2 with the softmax over two of them. An engram is one
    /// projection under the same bound: a gemv that reads its rows in f32 is
    /// one rounding of the codes away, 6.6e-3. The bound is twice
    /// that most, as [`FFN_MOVE`]'s is; another token's row is √2 of the move.
    /// The clean tree reads medians of 1e-3 and at the farthest 1.5e-2. So no
    /// position may pass it: rounding is all that is left between the two calls
    /// and ends at half of it, and a position past it was computed from other
    /// rows. The experts' calls differ from layer 0 on, where a route may turn
    /// on the rounding, and keep their eighth.
    const ATTN_MOVE: f64 = 0.08;
    /// The landing case ([`bulk_landing_case`]): the steps before each of its
    /// calls, four of the residency rule's plans, and the calls it may take to
    /// find a flip on its way into a lent slot.
    const LANDING_STEPS: usize = 16;
    const LANDING_TRIES: usize = 24;
    /// The fault-reset case's poisoned prefill: one whole batch, every column
    /// of the batch's scratch.
    const FAULT_P: usize = body::T_MAX;
    /// The group-fault case's prefill on the real file, as the literal it was: four whole
    /// batches, two groups of two under the default group. The gate's length is
    /// `ds41_tier::group_fault_p` of the header and the plan under this cap, printed beside it.
    const GROUP_FAULT_P: usize = 4 * body::T_MAX;
    /// What a raise case's outputs hold before the launch, so an output the
    /// kernel leaves alone reads back as these bits.
    const SENT: f32 = 1.0e30;
    const SENT_U32: u32 = 0xdead_beef;
    /// The clear clause's arm A (module doc): the least odd length whose last
    /// position sees more than `top_k` rows at ratio 2, and two steps — the
    /// first completes the half group the call leaves, the second reads a
    /// compressed row a step wrote and opens a new group.
    const CLEAR_A: ClearArm = ClearArm {
        corpus: "prose",
        p: 1027,
        steps: 2,
    };
    /// Arm B: another corpus, another length, parity and batch count.
    const CLEAR_B: ClearArm = ClearArm {
        corpus: "code",
        p: 600,
        steps: 2,
    };

    /// One arm of the clear clause: the first `p` ids of
    /// `corpus-<corpus>.ids` as one prompt call, then `steps` greedy steps.
    #[derive(Clone, Copy)]
    struct ClearArm {
        corpus: &'static str,
        p: usize,
        steps: usize,
    }

    struct Args {
        cases: Vec<usize>,
        split: bool,
        extra: bool,
        seams: Option<usize>,
        cand: bool,
        bulk: bool,
        bulk_grow: bool,
        bulk_yield: bool,
    }

    fn parse_args() -> Result<Args, GateError> {
        const USAGE: &str = "usage: gate_deepseek41_prefill [--cases P,P,…] [--split|--no-split] \
                             [--no-extra] [--seams P] [--cand] \
                             [--bulk | --bulk-grow | --bulk-yield]";
        let mut a = Args {
            cases: CASES.to_vec(),
            split: true,
            extra: true,
            seams: None,
            cand: false,
            bulk: false,
            bulk_grow: false,
            bulk_yield: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            match flag.as_str() {
                "--cases" => {
                    let v = it.next().ok_or(USAGE)?;
                    a.cases = v
                        .split(',')
                        .map(|p| p.trim().parse::<usize>())
                        .collect::<Result<_, _>>()?;
                }
                "--seams" => a.seams = Some(it.next().ok_or(USAGE)?.parse()?),
                "--split" => a.split = true,
                "--no-split" => a.split = false,
                "--no-extra" => a.extra = false,
                "--cand" => a.cand = true,
                "--bulk" => a.bulk = true,
                "--bulk-grow" => a.bulk_grow = true,
                "--bulk-yield" => a.bulk_yield = true,
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        if a.cases.iter().any(|&p| p == 0 || p > P_MAX) {
            return Err(format!("cases {:?}: each in 1..={P_MAX}", a.cases).into());
        }
        Ok(a)
    }

    /// The first `n` ids of `$BLOOMERY_DATA/engram/corpus-<name>.ids`.
    fn corpus(name: &str, n: usize) -> Result<Vec<u32>, GateError> {
        let path = data_dir().join("engram").join(format!("corpus-{name}.ids"));
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let ids = text
            .split_whitespace()
            .take(n)
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()?;
        if ids.len() < n {
            return Err(
                format!("{}: {} ids, the gate reads {n}", path.display(), ids.len()).into(),
            );
        }
        Ok(ids)
    }

    /// What one position `P` leaves, as the oracle recorded it or a case
    /// read it: the clear clause and the snapshot case read every field,
    /// the oracle and the cases the logits alone.
    #[derive(Default, PartialEq)]
    struct Snap {
        /// Per layer: the ring's md5, the compressor state's (None without).
        ring: Vec<Digest>,
        state: Vec<Option<Digest>>,
        /// Per layer, rows below `P`: the compressed rows' and the index
        /// keys' md5 (None without).
        rows: Vec<Option<Digest>>,
        keys: Vec<Option<Digest>>,
        /// The logits after position `P − 1`, and after the step at `P`.
        logits: Vec<u32>,
        next: Option<Vec<u32>>,
    }

    /// What a case's calls wrote and kept: the positions whose features the
    /// reader saw, the needs, and the logits the calls leave.
    struct Case {
        snap: Snap,
        /// A cut `keep_point` grants whose restore reads an unwritten row.
        unclaimed: Option<usize>,
        /// The positions whose features the calls kept, in the order the
        /// reader saw them.
        taps: Vec<usize>,
        taps_want: Vec<usize>,
        needs: Vec<Need>,
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[
            CED,
            PREFILL_GROUP,
            PREFILL_CUT,
            PREFILL_BULK,
            ENGRAM_HELPER,
            STEP_STATS,
            CARD_BUDGET,
            CARD_EXPERTS_CAP,
            KV_FLOOR,
            HOST_POPULATE,
            HOST_LOCK,
            CARD_DONTNEED,
            R8,
            RESIDENCY,
            RESEAT,
        ])?;
        crate::gate_card::init()?;
        record::at_main("gate_deepseek41_prefill", record::GATE_DEEPSEEK41_PREFILL);
        let args = parse_args()?;
        let mut cfg = body::OpenCfg::from_levers(&levers)?;
        let floor = levers.kv_floor();
        let bulk = cfg.body.bulk;
        let named = bulk.named() > 0;
        cfg.body.bulk_from = Some(unset_from()?);
        let taken = match (args.bulk, args.bulk_grow, args.bulk_yield) {
            (bulk, false, false) => named == bulk,
            (false, true, false) => bulk != PrefillBulk::Off,
            (false, false, true) => bulk == PrefillBulk::Unset,
            _ => false,
        };
        if !taken || (args.bulk_grow || args.bulk_yield) != floor.is_some() {
            return Err(format!(
                "{NAME}: {PREFILL_BULK} names a pass's rows with --bulk, may with --bulk-grow and \
                 does not with --bulk-yield, {KV_FLOOR} goes with the last two, one clause a run: \
                 the levers are {bulk:?} and {floor:?}, --bulk {}, --bulk-grow {}, --bulk-yield {}",
                args.bulk, args.bulk_grow, args.bulk_yield
            )
            .into());
        }
        // Every other clause judges the default groups, whose calls the unset lever would run in
        // bulk from its floor on.
        if !(args.bulk || args.bulk_grow || args.bulk_yield) {
            cfg.body.bulk = PrefillBulk::Off;
        }
        let path = crate::ds41_tier::model_path()?;
        let (_, dhp) = dspark::draft_hparams(std::path::Path::new(&path))?;
        let layers = dhp.target_layers.clone();
        let head = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let hp = Hparams::read(&head)?;
        // The draft is read for its header only, so the plan reserves nothing for it.
        cfg.place = PlanLevers {
            kv_floor: floor,
            ..tier::plan_levers(&head, &levers, 0)?
        };
        let mut inputs = PlanInputs::read(&head)?;
        let plan_machine = crate::gate_card::plan_gate(inputs.model.layers);
        if args.bulk_yield {
            cfg.place.kv_host = KvHost::Spill;
            cfg = yield_room(cfg, &mut inputs, &plan_machine)?;
        }
        cfg.state_room(&mut inputs);
        let gate_plan = inputs.plan(&plan_machine, workstation::CTX_MAX, &cfg.place)?;
        drop(head);
        let owner = crate::ds41_tier::last_owner(&hp)?;
        let reach = crate::ds41_tier::ced_reach(&hp)?;
        let group_p = crate::ds41_tier::group_fault_p(&hp, &gate_plan.n_l, GROUP_FAULT_P)?;
        println!(
            "{NAME}: derived from the header: the triangle's last owner is layer {owner} of {}, \
             its reach {reach} positions from an aligned end; the group-fault prefill {group_p} ids",
            hp.n_layer
        );
        let mut pass = tier::witness("the triangle's last owner layer", owner, 20)
            & tier::witness("the triangle's reach (positions)", reach, 8 + 128 * 19)
            & tier::witness("the group-fault prefill (ids)", group_p, GROUP_FAULT_P);
        let split_list = splits(reach)?;
        // The cases' band (module doc, [`CaseBand`]), chosen once from the tier.
        let band = CaseBand::of(tier::Tier::from_env()?);
        let file = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let t = Instant::now();
        let ctx = usize::try_from(workstation::CTX_MAX)?;
        let mut m = if args.bulk_grow {
            body::open_slots(file, crate::gate_card::plan_gate, ctx, &cfg, GROW_SLOTS)?
        } else {
            body::open(file, crate::gate_card::plan_gate, ctx, &cfg)?
        };
        body::attach_features(&mut m, &layers)?;
        m.set_mode(StepMode::Graph);
        body::prepare_prefill(&mut m)?;
        let stats = levers.step_stats();
        if stats {
            let (gpu, _, b) = m.body_parts(NAME)?;
            b.set_prefill_card_timing(gpu, true)?;
        }
        if let Some(p) = args.seams {
            let ids = corpus("prose", p)?;
            return seams(&mut m, &ids);
        }
        m.capture_step()?;
        if args.cand {
            return if cand_case(&mut m, band)? {
                println!("PASSED: {NAME} --cand");
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        if args.bulk {
            pass &= bulk_refusal(&inputs, &plan_machine, &cfg.place)?;
            crate::ds41_tier::sc(
                "bulk pass: a prompt call that streams a layer's experts is the P decode steps in \
                 the last logits' band, its structure exact",
            )?;
            let machine = cfg.body.residency != bloomery_gpu::host::swap::Residency::Off;
            let ok = pass
                & bulk_cases(
                    &mut m,
                    &hp,
                    dhp.window,
                    (owner, band),
                    (machine, bulk.named()),
                )?;
            println!("{NAME}: {}", tier::tally_line());
            return if ok {
                println!("PASSED: {NAME} --bulk");
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        if args.bulk_grow || args.bulk_yield {
            // The clauses below ask what a pass does, so a load without one ends here by its own reason.
            let line = m.body(NAME)?.bulk_line()?.unwrap_or_default();
            println!("{NAME}: {line}");
            if m.body_parts(NAME)?.2.take_bulk_stats().is_none() {
                return Err(
                    format!("{NAME}: premise not met: the load runs no pass: {line}").into(),
                );
            }
        }
        if args.bulk_grow {
            crate::ds41_tier::sc(
                "bulk pass under a growing K/V: a call plans its room over the slots the experts \
                 hold then, and is the P decode steps in the last logits' band",
            )?;
            let mut s = Session::from_model(m, u32::try_from(workstation::CTX_MAX)?);
            let ok = pass & bulk_grow_cases(&mut s, &hp, dhp.window, (owner, band), named)?;
            println!("{NAME}: {}", tier::tally_line());
            return if ok {
                println!("PASSED: {NAME} --bulk-grow");
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        if args.bulk_yield {
            crate::ds41_tier::sc(
                "bulk pass under a tight host room: host experts yield to its host half, and a \
                 call past what the plan counts runs in the default groups by a named reason",
            )?;
            let grow = &gate_plan.host.grow;
            let ok = pass & bulk_yield_cases(&mut m, &hp, dhp.window, (owner, band), grow)?;
            println!("{NAME}: {}", tier::tally_line());
            return if ok {
                println!("PASSED: {NAME} --bulk-yield");
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        let clear_t = Instant::now();
        let mut s = Session::from_model(m, u32::try_from(workstation::CTX_MAX)?);
        crate::ds41_tier::sc(
            "clear: A after B and a clear is A right after the load, every field",
        )?;
        pass &= clear_case(&mut s, &hp)?;
        let clear_wall = clear_t.elapsed();
        let m = s.model_mut();
        let ced = m.body(NAME)?.ced();
        let (group, group_bytes) = m.body(NAME)?.prefill_group().unwrap_or_default();
        crate::ds41_tier::sc(
            "attention count: a count past its source's rows raises the fault word",
        )?;
        pass &= count_cases(m)?;
        crate::ds41_tier::sc("router: the batch shape is the decode shape, a bad row raises")?;
        pass &= router_cases(m)?;
        crate::ds41_tier::sc(
            "raise sites: ids past the stack raise expert_id, the 8 and 10 slot entries",
        )?;
        pass &= raise_cases(m, &hp)?;
        crate::ds41_tier::sc("projections: the batch-wide launches are the chunk launches")?;
        pass &= proj_cases(m, &hp)?;
        let seam_ids = corpus("prose", SEAM_PS[1])?;
        crate::ds41_tier::sc(
            "first routed seam: the batch's first routed FFN stream within the derived sum-order \
             band, every seam before it the steps' bits",
        )?;
        pass &= first_routed_seam_case(m, &hp, &seam_ids)?;
        let splits: Vec<(usize, usize)> = if args.split {
            split_list.to_vec()
        } else {
            vec![]
        };
        let top = args
            .cases
            .iter()
            .copied()
            .chain(splits.iter().map(|&(a, b)| a + b))
            .chain(args.extra.then_some(WIDE.0.max(CUT.0)))
            .chain(CATCHER_PS.iter().copied())
            .max()
            .unwrap_or(1);
        let steps = (top + 1).min(ORACLE);
        let ids = corpus("prose", ORACLE + 1)?;
        println!(
            "{NAME}: loaded in {:.1} s; ced={ced}; group={group}; batch \
             buffers {} B (attention projections {} B, batches past a group's first \
             {group_bytes} B); ids \
             corpus-prose.ids[..{}] first {:?}; tap layers {layers:?}, draft window {}; oracle \
             {steps} steps; cases {:?} splits {splits:?} extra {}",
            (t.elapsed() - clear_wall).as_secs_f64(),
            m.body(NAME)?.batch_bytes(),
            m.body(NAME)?.batch_proj_bytes(),
            ORACLE + 1,
            &ids[..4],
            dhp.window,
            args.cases,
            args.extra
        );
        if ced != CedState::On {
            println!("{NAME}: the triangle is {ced}; the gate pins it on: FAIL");
            pass = false;
        }
        crate::ds41_tier::sc(
            "the CED triangle: the last owner's block starts the header's reach from the end",
        )?;
        pass &= ced_reach_case(m, &ids, owner, reach)?;
        let mut wanted: Vec<usize> = args.cases.clone();
        wanted.extend(splits.iter().map(|&(a, b)| a + b));
        if args.extra {
            wanted.extend([WIDE.0, CUT.0]);
        }
        // The catcher's oracle rows: the steps' logits at its own `P`.
        wanted.extend(CATCHER_PS);
        wanted.sort_unstable();
        wanted.dedup();
        let t = Instant::now();
        let oracle = oracle(m, &ids, steps, &wanted)?;
        println!(
            "{NAME}: oracle {steps} steps in {:.1} s",
            t.elapsed().as_secs_f64()
        );
        let mut runs: Vec<(String, Vec<usize>, usize)> = args
            .cases
            .iter()
            .map(|&p| (format!("P={p}"), vec![p], dhp.window))
            .collect();
        runs.extend(
            splits
                .iter()
                .map(|&(a, b)| (format!("split {a}+{b}"), vec![a, b], dhp.window)),
        );
        if args.extra {
            runs.push((
                format!("wide taps P={} window={}", WIDE.0, WIDE.1),
                vec![WIDE.0],
                WIDE.1,
            ));
        }
        crate::ds41_tier::sc(
            "cases: a prompt call (and its splits) is the P decode steps in the last logits' band, its structure exact",
        )?;
        for (what, parts, window) in &runs {
            let t = Instant::now();
            m.reset()?;
            m.body_parts(NAME)?.2.take_prefill_stats();
            let case = run_case(m, &hp, &ids, parts, *window)?;
            if stats {
                let stats = m.body_parts(NAME)?.2.take_prefill_stats();
                // A split case's stats span its two calls; the counts hold
                // the last one's only.
                let b = m.body(NAME)?;
                let counts = (parts.len() == 1).then(|| b.prefill_counts()).flatten();
                println!("{NAME}: {what} {}", split::split(&stats, counts)?.line());
            }
            let p: usize = parts.iter().sum();
            pass &= compare(what, &case, &oracle[&p], t, owner, p, band);
        }
        crate::ds41_tier::sc(
            "hosted experts: the card blocks on the tile path are the steps' bits, logits and \
             every seam",
        )?;
        pass &= catcher_case(m, &ids, &oracle)?;
        let p_clean = args.cases.iter().copied().min().unwrap_or(1);
        crate::ds41_tier::sc(
            "fault, reset, clean: a poisoned prefill faults, the reset gives the oracle's numbers",
        )?;
        pass &= fault_reset_case(m, &hp, &ids, &oracle, p_clean, dhp.window, band)?;
        crate::ds41_tier::sc(
            "group fault: a fault in a group is the call's named error and poison",
        )?;
        pass &= group_fault_case(m, &hp, &ids, group_p)?;
        if args.extra {
            crate::ds41_tier::sc(
                "rollback: a cut inside the call is refused, the tail is granted",
            )?;
            pass &= rollback_case(m, &ids, &oracle, band)?;
            crate::ds41_tier::sc("take back: a failed call is taken back to its start")?;
            pass &= take_back_case(m, &ids, &oracle, band)?;
            crate::ds41_tier::sc("snapshot: a saved state put back is the call's")?;
            pass &= resume_case(m, &hp, &ids, &oracle, band)?;
        }
        println!("{NAME}: {}", tier::tally_line());
        if !pass {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }

    /// The split list of this tier, held to the derived reach `reach` (module doc): `[1]` has its
    /// second call short of it and its total past it, `[2]` its second call past it.
    fn splits(reach: usize) -> Result<[(usize, usize); 3], GateError> {
        let list = match tier::Tier::from_env()? {
            tier::Tier::Real => SPLITS,
            tier::Tier::Fixture => SPLITS_FIXTURE,
        };
        let (short, past) = (list[1], list[2]);
        if !(short.1 < reach && reach < short.0 + short.1 && past.1 > reach) {
            return Err(format!(
                "{NAME}: the splits {list:?} do not straddle the triangle's reach of {reach}: {}+{} \
                 wants its second call short of it and its total past it, {}+{} its second call \
                 past it",
                short.0, short.1, past.0, past.1
            )
            .into());
        }
        Ok(list)
    }

    /// The triangle's anchor, measured: one prefill of the aligned `P_MAX` ids from a reset runs
    /// the last owner's block from `P_MAX` less the header's reach (`ds41_tier::ced_reach`) and its
    /// latent part from 0, and the last layer's block from the last chunk.
    fn ced_reach_case(
        m: &mut Deepseek41Model,
        ids: &[u32],
        owner: usize,
        reach: usize,
    ) -> Result<bool, GateError> {
        let p = P_MAX;
        if !p.is_multiple_of(body::CHUNK) || p <= reach {
            return Err(format!(
                "{NAME}: the reach case's {p} ids are not chunk-aligned past the reach {reach}"
            )
            .into());
        }
        m.reset()?;
        body::prefill(m, &ids[..p])?;
        let need = m
            .body(NAME)?
            .prefill_need()
            .cloned()
            .ok_or_else(|| format!("{NAME}: a clean prefill of {p} left no needs"))?;
        let last = need.layers.len() - 1;
        let at = |l: usize| need.layers.get(l).map(|n| (n.part, n.full));
        let ok =
            at(owner) == Some((0, p - reach)) && at(last).map(|(_, f)| f) == Some(p - body::CHUNK);
        println!(
            "{NAME}: ced reach: after a prefill of {p} ids layer {owner} (the last owner) runs its \
             latent part from {:?} and its block from {:?} (want 0 and {} = {p} − {reach}), layer \
             {last} its block from {:?} (want {}): {}",
            at(owner).map(|n| n.0),
            at(owner).map(|n| n.1),
            p - reach,
            at(last).map(|n| n.1),
            p - body::CHUNK,
            verdict(ok)
        );
        m.reset()?;
        Ok(ok)
    }

    /// What one arm of the clear clause leaves: every field but its time.
    struct ArmOut {
        /// The position the arm starts at: 0 after a clear.
        pos0: u32,
        /// The call's argmax, then each step's.
        tokens: Vec<u32>,
        /// FNV-1a 64 of the last logits' bits.
        logits: u64,
        need: Option<Need>,
        /// The call's queue counts per batch and layer-batch, without their
        /// times.
        counts: String,
        /// `PrefillStats`' counts: group, batches, layer-batches, those of a
        /// group's first batch, route and shadow entries, excluded slots.
        split: [u64; 7],
        /// The host tier's integer counters over the arm: layers served, host
        /// slots, pair overlap and row-1 slots, batch services, their
        /// columns, host and excluded slots, refusals, resets.
        host: [u64; 10],
        /// Folded md5s of every layer's ring, compressor state, compressed
        /// rows and index keys below the arm's end.
        caches: [Digest; 4],
        secs: f64,
    }

    impl ArmOut {
        /// The names of the fields that differ from `want`'s.
        fn differs(&self, want: &ArmOut) -> Vec<&'static str> {
            [
                ("pos0", self.pos0 == want.pos0),
                ("tokens", self.tokens == want.tokens),
                ("logits", self.logits == want.logits),
                ("need", self.need == want.need),
                ("counts", self.counts == want.counts),
                ("split", self.split == want.split),
                ("host", self.host == want.host),
                ("ring", self.caches[0] == want.caches[0]),
                ("state", self.caches[1] == want.caches[1]),
                ("rows", self.caches[2] == want.caches[2]),
                ("keys", self.caches[3] == want.caches[3]),
            ]
            .into_iter()
            .filter_map(|(name, same)| (!same).then_some(name))
            .collect()
        }
    }

    /// The clear clause (module doc): A's premises against the file, then A,
    /// B and A through `Session::arms`, the last A against the first.
    fn clear_case(s: &mut Session<Body>, hp: &Hparams) -> Result<bool, GateError> {
        let top_k = s.model().body(NAME)?.indexer_top_k();
        let mut ratios: Vec<usize> = hp
            .layers
            .iter()
            .map(|k| usize::try_from(k.ratio()))
            .collect::<Result<_, _>>()?;
        ratios.retain(|&r| r > 0);
        ratios.sort_unstable();
        ratios.dedup();
        let a = CLEAR_A;
        let mut broken = Vec::new();
        if a.p <= hp.window {
            broken.push(format!("P {} is within the window of {}", a.p, hp.window));
        }
        if ratios.is_empty() {
            broken.push("no layer compresses".to_string());
        }
        for &r in &ratios {
            if a.p / r <= top_k {
                broken.push(format!(
                    "at ratio {r} the call's last position sees {} rows, top_k {top_k}",
                    a.p / r
                ));
            }
            if r > 1 && (a.p.is_multiple_of(r) || a.steps < r - a.p % r) {
                broken.push(format!(
                    "at ratio {r} the call leaves no half group its {} steps complete",
                    a.steps
                ));
            }
        }
        if body::batch_count(a.p) < 2 {
            broken.push(format!("P {} is one batch", a.p));
        }
        if s.model().body(NAME)?.prefill_mode() != body::PrefillMode::Batch {
            broken.push("the prompt schedule is not the batched call".to_string());
        }
        if !broken.is_empty() {
            return Err(format!(
                "{NAME}: the clear clause's arm A no longer exercises the call's state: {}",
                broken.join("; ")
            )
            .into());
        }
        println!(
            "{NAME}: clear premises: A = {} P={} + {} steps: past the window {}, a half group \
             at every ratio above 1, rows at the call's last position {:?} at ratios {ratios:?} \
             past top_k {top_k}, {} batches; B = {} P={} + {} steps",
            a.corpus,
            a.p,
            a.steps,
            hp.window,
            ratios.iter().map(|r| a.p / r).collect::<Vec<_>>(),
            body::batch_count(a.p),
            CLEAR_B.corpus,
            CLEAR_B.p,
            CLEAR_B.steps
        );
        let arms = [CLEAR_A, CLEAR_B, CLEAR_A];
        let ids: Vec<Vec<u32>> = arms
            .iter()
            .map(|a| corpus(a.corpus, a.p))
            .collect::<Result<_, _>>()?;
        let mut outs: Vec<ArmOut> = Vec::with_capacity(arms.len());
        s.arms(&arms, |s, i, arm| {
            let out = clear_arm(s, hp, &ids[i], arm.steps)?;
            println!(
                "{NAME}: clear arm {i} of {}: {} P={} + {} steps from position {}: tokens {:?} \
                 logits fnv64 {:016x} | ring md5 {} state {} rows {} keys {} | split {:?} | \
                 host {:?} | {:.1} s (runtime value)",
                arms.len(),
                arm.corpus,
                arm.p,
                arm.steps,
                out.pos0,
                out.tokens,
                out.logits,
                hex(&out.caches[0]),
                hex(&out.caches[1]),
                hex(&out.caches[2]),
                hex(&out.caches[3]),
                out.split,
                out.host,
                out.secs
            );
            outs.push(out);
            Ok::<(), GateError>(())
        })
        .map_err(|f| Box::new(f) as GateError)?;
        let [first, _, again] = outs.as_slice() else {
            return Err(format!("{NAME}: the clear clause ran {} arms of 3", outs.len()).into());
        };
        let off = again.differs(first);
        let ok = off.is_empty();
        println!(
            "{NAME}: clear: arm 2 (A after B and the clear) against arm 0 (A right after the \
             load): {}; {:.1} s (runtime value): {}",
            if ok {
                "every field but the time equal".to_string()
            } else {
                format!("differs in {}", off.join(", "))
            },
            outs.iter().map(|o| o.secs).sum::<f64>(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// One arm: `ids` as one prompt call through the session, then `steps`
    /// greedy steps; what it leaves.
    fn clear_arm(
        s: &mut Session<Body>,
        hp: &Hparams,
        ids: &[u32],
        steps: usize,
    ) -> Result<ArmOut, GateError> {
        let t = Instant::now();
        let pos0 = s.pos();
        s.model_mut().body_parts(NAME)?.2.take_prefill_stats();
        let base = s.model().body(NAME)?.hybrid().stats();
        let mut tokens = vec![s.prompt(ids, Want::Argmax)?.argmax()];
        let st = s.model_mut().body_parts(NAME)?.2.take_prefill_stats();
        let b = s.model().body(NAME)?;
        let need = b.prefill_need().cloned();
        let counts = format!("{:?}", b.prefill_counts().map(PromptCounts::untimed));
        for _ in 0..steps {
            let last = *tokens.last().ok_or("no token")?;
            tokens.push(s.step(last, Want::Argmax)?.argmax());
        }
        let logits = Fnv1a64::default().f32s(&s.model().logits()?).value();
        let h = s.model().body(NAME)?.hybrid().stats();
        let host = [
            h.served - base.served,
            h.host_slots - base.host_slots,
            h.overlap_slots - base.overlap_slots,
            h.pair_row1_slots - base.pair_row1_slots,
            h.batch_served - base.batch_served,
            h.batch_cols - base.batch_cols,
            h.batch_host_slots - base.batch_host_slots,
            h.batch_excluded_slots - base.batch_excluded_slots,
            h.refusals - base.refusals,
            h.resets - base.resets,
        ];
        let end = usize::try_from(s.pos())?;
        let m = s.model_mut();
        let mut snap = live(m)?;
        written_rows(m, hp, end, &mut snap)?;
        let opt = |v: &[Option<Digest>]| -> Vec<Digest> { v.iter().flatten().copied().collect() };
        Ok(ArmOut {
            pos0,
            tokens,
            logits,
            need,
            counts,
            split: [
                u64::try_from(st.group)?,
                st.batches,
                st.layer_batches,
                st.first_layer_batches,
                st.entries_route,
                st.entries_shadow,
                st.excluded_slots,
            ],
            host,
            caches: [
                fold(&snap.ring),
                fold(&opt(&snap.state)),
                fold(&opt(&snap.rows)),
                fold(&opt(&snap.keys)),
            ],
            secs: t.elapsed().as_secs_f64(),
        })
    }

    /// The attention count cases (module doc): the fault each launch leaves
    /// in the word, cleared after each.
    fn count_cases(m: &mut Deepseek41Model) -> Result<bool, GateError> {
        let (gpu, _, _) = m.body_parts(NAME)?;
        let kernels = AttnKernels::load(gpu.context())?;
        let stream = gpu.stream();
        const HEADS: usize = 16;
        const RING: usize = 8;
        const COMP: usize = 4;
        let q = DeviceBuffer::from_host(stream, &vec![0.01f32; HEADS * LATENT])?;
        let ring: DeviceTensor<u16> = DeviceTensor::zeroed(stream, RING, LATENT)?;
        let comp: DeviceTensor<u16> = DeviceTensor::zeroed(stream, COMP, LATENT)?;
        let sinks = DeviceBuffer::from_host(stream, &[0.0f32; HEADS])?;
        let segs = attn::segments(RING, COMP);
        let mut part_v = DeviceBuffer::zeroed(stream, attn::partials_v_len(HEADS, segs))?;
        let mut part_ms = DeviceBuffer::zeroed(stream, attn::partials_ms_len(HEADS, segs))?;
        let mut y = DeviceBuffer::zeroed(stream, HEADS * LATENT)?;
        let mut ok = true;
        let cases: [(&str, [u32; 2], Option<FaultSite>); 3] = [
            ("within the rows", [RING as u32, COMP as u32], None),
            (
                "window keys past the ring",
                [RING as u32 + 1, 0],
                Some(FaultSite::AttnCount),
            ),
            (
                "compressed rows past the stream",
                [1, COMP as u32 + 1],
                Some(FaultSite::AttnCount),
            ),
        ];
        for (what, counts, want) in cases {
            gpu.clear_fault()?;
            let vis = DeviceBuffer::from_host(stream, &counts)?;
            kernels.enqueue(
                stream,
                AttnArgs {
                    q: &q,
                    window: &ring,
                    compressed: Some(&comp),
                    selected: None,
                    vis: &vis,
                    sinks: &sinks,
                    scale: 1.0,
                    tokens: 1,
                    heads: HEADS,
                    part_v: &mut part_v,
                    part_ms: &mut part_ms,
                    y: &mut y,
                    fault: gpu.unlabelled_sink(),
                },
            )?;
            stream.synchronize()?;
            let got = gpu.fault()?;
            let pass = got.and_then(|f| f.site()) == want && got.is_some() == want.is_some();
            ok &= pass;
            println!(
                "{NAME}: attention count {what} {counts:?} of {RING} ring rows and {COMP} \
                 compressed rows: fault {} (want {}): {}",
                got.map_or("none".to_string(), |f| f.to_string()),
                want.map_or("none", FaultSite::name),
                verdict(pass)
            );
        }
        gpu.clear_fault()?;
        Ok(ok)
    }

    /// The router's two shapes (module doc) on synthetic rows: per case, the
    /// decode shape one token at a time and the batch shape over all of them,
    /// their fault sites, and — where no value is undefined — their ids and
    /// weights bit for bit.
    fn router_cases(m: &mut Deepseek41Model) -> Result<bool, GateError> {
        const K: usize = 256;
        const T: usize = 11;
        let (gpu, _, _) = m.body_parts(NAME)?;
        let rk = RouterKernels::load(gpu.context())?;
        let g32 = bloomery_gpu::gemm::Gemm32Kernels::load(gpu.context())?;
        let stream = gpu.stream();
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        let w0: Vec<f32> = (0..N_EXPERT * K).map(|_| rnd()).collect();
        let x: Vec<f32> = (0..T * K).map(|_| rnd()).collect();
        let bias0: Vec<f32> = (0..N_EXPERT).map(|_| 0.1 * rnd()).collect();
        // The overflow cases' activations: `f32::MAX` in two columns of lane 0
        // of every token, 0 elsewhere.
        let x_max: Vec<f32> = (0..T * K)
            .map(|i| {
                if i % K == 0 || i % K == 32 {
                    f32::MAX
                } else {
                    0.0
                }
            })
            .collect();
        let mut out = RouterOut::new(stream)?;
        let mut probs = DeviceBuffer::<f32>::zeroed(stream, N_EXPERT * T)?;
        let mut ids = DeviceBuffer::<u32>::zeroed(stream, N_USED * T)?;
        let mut wts = DeviceBuffer::<f32>::zeroed(stream, N_USED * T)?;
        let mut ok = true;
        // (what, expert whose bias is replaced and by what, expert whose row
        // is poisoned, expert whose logit overflows and its sign: its weight
        // is that sign in the two columns `x_max` holds `f32::MAX` in, every
        // other expert's weight 0)
        type RouterCase = (
            &'static str,
            Option<(usize, f32)>,
            Option<usize>,
            Option<(usize, f32)>,
        );
        let cases: [RouterCase; 5] = [
            ("finite", None, None, None),
            ("a -inf bias", Some((77, f32::NEG_INFINITY)), None, None),
            ("a NaN router row", None, Some(201), None),
            ("a logit overflowing to +inf", None, None, Some((310, 1.0))),
            ("a logit overflowing to -inf", None, None, Some((310, -1.0))),
        ];
        for (what, bias_at, nan_row, overflow_at) in cases {
            let (mut w, mut bias) = (w0.clone(), bias0.clone());
            if let Some((e, v)) = bias_at {
                bias[e] = v;
            }
            if let Some(e) = nan_row {
                w[e * K + 3] = f32::NAN;
            }
            if let Some((e, sign)) = overflow_at {
                w.fill(0.0);
                w[e * K] = sign;
                w[e * K + 32] = sign;
            }
            let x = if overflow_at.is_some() { &x_max } else { &x };
            let x_dev = DeviceBuffer::from_host(stream, x)?;
            let w_dev = DeviceTensor::upload(stream, &w, N_EXPERT, K)?;
            let bias_dev = DeviceBuffer::from_host(stream, &bias)?;
            let want = (bias_at.is_some() || nan_row.is_some() || overflow_at.is_some())
                .then_some(FaultSite::Router);
            gpu.clear_fault()?;
            let (mut step_ids, mut step_wts) = (Vec::new(), Vec::new());
            for t in 0..T {
                let xt = DeviceBuffer::from_host(stream, &x[t * K..(t + 1) * K])?;
                let mut it = DeviceBuffer::<u32>::zeroed(stream, N_USED)?;
                let mut wt = DeviceBuffer::<f32>::zeroed(stream, N_USED)?;
                rk.enqueue_router_into(
                    stream,
                    &w_dev,
                    &xt,
                    &bias_dev,
                    1.5,
                    &mut out,
                    &mut it,
                    &mut wt,
                    gpu.unlabelled_sink(),
                )?;
                step_ids.extend(it.to_host_vec(stream)?);
                step_wts.extend(wt.to_host_vec(stream)?.iter().map(|v| v.to_bits()));
            }
            stream.synchronize()?;
            let step_fault = gpu.fault()?;
            gpu.clear_fault()?;
            rk.enqueue_router_rows(
                stream,
                gpu,
                &g32,
                &w_dev,
                &x_dev,
                &bias_dev,
                1.5,
                T,
                &mut probs,
                &mut ids,
                &mut wts,
                gpu.unlabelled_sink(),
            )?;
            let rows_ids = ids.to_host_vec(stream)?;
            let rows_wts: Vec<u32> = wts
                .to_host_vec(stream)?
                .iter()
                .map(|v| v.to_bits())
                .collect();
            stream.synchronize()?;
            let rows_fault = gpu.fault()?;
            let site = |f: Option<bloomery_gpu::Fault>| f.and_then(|f| f.site());
            let faults = site(step_fault) == want
                && site(rows_fault) == want
                && step_fault.is_some() == want.is_some()
                && rows_fault.is_some() == want.is_some();
            let same = want.is_some() || (step_ids == rows_ids && step_wts == rows_wts);
            let pass = faults && same;
            ok &= pass;
            println!(
                "{NAME}: router {what}, {T} tokens of {K}: step fault {}, rows fault {} (want {}); \
                 ids and weights {}: {}",
                step_fault.map_or("none".to_string(), |f| f.to_string()),
                rows_fault.map_or("none".to_string(), |f| f.to_string()),
                want.map_or("none", FaultSite::name),
                if want.is_some() {
                    "not compared".to_string()
                } else if same {
                    "bit-identical".to_string()
                } else {
                    let first = (0..N_USED * T)
                        .find(|&i| step_ids[i] != rows_ids[i] || step_wts[i] != rows_wts[i]);
                    format!("DIFFER at slot {first:?}")
                },
                verdict(pass)
            );
        }
        gpu.clear_fault()?;
        Ok(ok)
    }

    /// The raise sites (module doc), each launched alone on synthetic inputs;
    /// the fault word cleared after each.
    fn raise_cases(m: &mut Deepseek41Model, hp: &Hparams) -> Result<bool, GateError> {
        let layers = m.body(NAME)?.layers();
        let (gpu, w, _) = m.body_parts(NAME)?;
        let mut ok = places_cases(gpu)?;
        ok &= handoff_cases(gpu)?;
        ok &= handoff8_cases(gpu)?;
        ok &= handoff9_cases(gpu)?;
        ok &= handoff10_cases(gpu)?;
        ok &= batch8_cases(gpu)?;
        ok &= tile_case(gpu, w, layers, hp)?;
        gpu.clear_fault()?;
        Ok(ok)
    }

    /// Whether the fault a direct launch left is `want` (an unlabelled
    /// launch's site, or none), and the two as text.
    fn fault_is(got: Option<Fault>, want: Option<FaultSite>) -> (bool, String) {
        let want = want.map(|s| Fault::at(LAYER_NONE, s));
        let shown = |f: Option<Fault>| f.map_or_else(|| "none".to_string(), |f| f.to_string());
        (
            got == want,
            format!("fault {} (want {})", shown(got), shown(want)),
        )
    }

    /// A synthetic slot map's card copy of two layers' rows: every third
    /// expert on the card, in order, the rest [`HOST`].
    fn synthetic_map() -> Vec<u32> {
        let n = N_EXPERT as u32;
        (0..2 * n)
            .map(|i| {
                let e = i % n;
                if e.is_multiple_of(3) { e / 3 } else { HOST }
            })
            .collect()
    }

    /// The places a map row gives `ids`: [`HOST`] for an id past the stack.
    fn places_of(map: &[u32], row_off: usize, ids: &[u32]) -> Vec<u32> {
        ids.iter()
            .map(|&id| {
                let id = id as usize;
                if id < N_EXPERT {
                    map[row_off + id]
                } else {
                    HOST
                }
            })
            .collect()
    }

    /// `ds41_ffn_places` over twelve ids against the second row of
    /// [`synthetic_map`].
    fn places_cases(gpu: &Gpu) -> Result<bool, GateError> {
        const N: usize = 12;
        let kernels = FfnBatchKernels::load(gpu.context())?;
        let stream = gpu.stream();
        let map = synthetic_map();
        let map_dev = DeviceBuffer::from_host(stream, &map)?;
        let row_off = N_EXPERT;
        let past = N_EXPERT as u32;
        let cases: [(&str, [u32; N], Option<FaultSite>); 2] = [
            (
                "ids inside the stack",
                [0, 3, 5, 6, 383, 381, 9, 12, 1, 2, 300, 303],
                None,
            ),
            (
                "ids at and past the stack",
                [0, 3, past, 6, 383, past + 616, 9, 12, 1, 2, 300, 303],
                Some(FaultSite::ExpertId),
            ),
        ];
        let mut ok = true;
        for (what, ids, want) in cases {
            gpu.clear_fault()?;
            let ids_dev = DeviceBuffer::from_host(stream, &ids)?;
            let mut sel = DeviceBuffer::from_host(stream, &[SENT_U32; N])?;
            let p = Places {
                ids: &ids_dev,
                n: N,
                map: &map_dev,
                row_off,
                n_expert: N_EXPERT,
            };
            kernels.enqueue_places(stream, &p, gpu.unlabelled_sink(), &mut sel)?;
            let got = sel.to_host_vec(stream)?;
            stream.synchronize()?;
            let (fault_ok, fault) = fault_is(gpu.fault()?, want);
            let places_ok = got == places_of(&map, row_off, &ids);
            let pass = fault_ok && places_ok;
            ok &= pass;
            println!(
                "{NAME}: places {what} {ids:?}: {fault}; places {} {got:?}: {}",
                verdict(places_ok),
                verdict(pass)
            );
        }
        gpu.clear_fault()?;
        Ok(ok)
    }

    /// `ds41_ffn_handoff` of one token's six ids against the second row of
    /// [`synthetic_map`], into an image in card memory.
    fn handoff_cases(gpu: &Gpu) -> Result<bool, GateError> {
        const N: usize = 256;
        let kernels = FfnKernels::load(gpu.context())?;
        let stream = gpu.stream();
        let map = synthetic_map();
        let map_dev = DeviceBuffer::from_host(stream, &map)?;
        let row_off = N_EXPERT;
        let layout = HandoffLayout {
            seq: 0,
            ids: 1,
            weights: 1 + N_USED,
            x: 1 + 2 * N_USED,
            n_used: N_USED,
            hidden: N,
        };
        let x: Vec<f32> = (0..N).map(|d| d as f32 * 0.25 - 3.0).collect();
        let x_dev = DeviceBuffer::from_host(stream, &x)?;
        let seq_dev = DeviceBuffer::from_host(stream, &[41u32])?;
        let wts = [0.25f32, 0.125, 0.25, 0.125, 0.125, 0.125];
        let wts_dev = DeviceBuffer::from_host(stream, &wts)?;
        let past = N_EXPERT as u32;
        let cases: [(&str, [u32; N_USED], Option<FaultSite>); 2] = [
            ("ids inside the stack", [0, 3, 5, 383, 9, 12], None),
            (
                "ids at and past the stack",
                [0, past, 5, 383, past + 616, 12],
                Some(FaultSite::ExpertId),
            ),
        ];
        let mut ok = true;
        for (what, ids, want) in cases {
            gpu.clear_fault()?;
            let ids_dev = DeviceBuffer::from_host(stream, &ids)?;
            let mut image = DeviceBuffer::from_host(stream, &vec![SENT_U32; layout.x + N])?;
            let mut sel = DeviceBuffer::from_host(stream, &[SENT_U32; N_USED])?;
            let h = Handoff {
                ids: &ids_dev,
                weights: &wts_dev,
                map: &map_dev,
                row_off,
                n_expert: N_EXPERT,
            };
            let target = HandoffTarget {
                x: &x_dev,
                seq: &seq_dev,
                image: &mut image,
                layout,
            };
            kernels.enqueue_handoff(stream, &h, target, gpu.unlabelled_sink(), &mut sel)?;
            let got_sel = sel.to_host_vec(stream)?;
            let got_image = image.to_host_vec(stream)?;
            stream.synchronize()?;
            let (fault_ok, fault) = fault_is(gpu.fault()?, want);
            let places_ok = got_sel == places_of(&map, row_off, &ids);
            let mut want_image = vec![41u32];
            want_image.extend(ids);
            want_image.extend(wts.iter().map(|w| w.to_bits()));
            want_image.extend(x.iter().map(|v| v.to_bits()));
            let image_ok = got_image == want_image;
            let pass = fault_ok && places_ok && image_ok;
            ok &= pass;
            println!(
                "{NAME}: handoff {what} {ids:?}: {fault}; places {} {got_sel:?}; image (seq, ids \
                 as they came, weights, activation) {}: {}",
                verdict(places_ok),
                verdict(image_ok),
                verdict(pass)
            );
        }
        gpu.clear_fault()?;
        Ok(ok)
    }

    /// Slots a token of the join's second instance (`runtime::combine::Slots`).
    const SLOTS8: usize = 8;

    /// Whether `got` is `what`'s refusal of `n_used` slots by name
    /// (`runtime::combine::SlotsRefused`, the handoff's
    /// `bloomery_gpu::host::handoff::HandoffRefused`), and the result as
    /// text.
    fn refused_by_name(got: Result<(), GpuError>, what: &str, n_used: usize) -> (bool, String) {
        let ok = matches!(
            &got,
            Err(GpuError::Shape { what: w, detail })
                if *w == what && detail.starts_with(&format!("{n_used} routed slots"))
        );
        let text = got
            .err()
            .map_or_else(|| "launched".to_string(), |e| format!("refused ({e})"));
        (ok, text)
    }

    /// `FfnKernels::enqueue_handoff` of eight slots a token against the
    /// second row of [`synthetic_map`], into an image laid out by an 8-slot
    /// `PageLayout`: `ds41_ffn_handoff_8` writes the sequence word, the ids
    /// as they came, the weights and the activation and nothing else of the
    /// image, and every slot's place, the one at slot 7 included; ids at and
    /// past the stack (slots 3 and 7) raise `expert_id` and place [`HOST`].
    /// A handoff of 5 or 7 slots is refused by name, nothing written.
    fn handoff8_cases(gpu: &Gpu) -> Result<bool, GateError> {
        let past = N_EXPERT as u32;
        handoff_slots_cases::<SLOTS8>(
            gpu,
            [0, 3, 5, 383, 9, 12, 300, 6],
            [0, 3, 5, past, 9, 12, 300, past + 616],
            [0.25, 0.125, 0.25, 0.125, 0.0625, 0.0625, 0.0625, 0.0625],
            // PIN(2026-10-16): handoff8/10 stop refusing 9; the built
            // nine-slot entry is checked by handoff9_cases.
            &[5, 7],
        )
    }

    /// Slots a token of the handoff's third entry (Bolt's).
    const SLOTS9: usize = 9;

    /// [`handoff8_cases`] at nine slots: `ds41_ffn_handoff_9` into an image
    /// laid out by a 9-slot `PageLayout`, ids at and past the stack at slots
    /// 4 and 8 (the last); a handoff of 5, 7 or 11 slots is refused by name,
    /// nothing written.
    fn handoff9_cases(gpu: &Gpu) -> Result<bool, GateError> {
        let past = N_EXPERT as u32;
        handoff_slots_cases::<SLOTS9>(
            gpu,
            [0, 3, 5, 383, 9, 12, 300, 6, 200],
            [0, 3, 5, 383, past, 12, 300, 6, past + 616],
            [
                0.25, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625,
            ],
            &[5, 7, 11],
        )
    }

    /// Slots a token of the handoff's fourth entry (Qwen3.8's).
    const SLOTS10: usize = 10;

    /// [`handoff8_cases`] at ten slots: `ds41_ffn_handoff_10` into an image
    /// laid out by a 10-slot `PageLayout`, ids at and past the stack at slots
    /// 3 and 9 (the last); a handoff of 11 slots is refused by name,
    /// nothing written.
    fn handoff10_cases(gpu: &Gpu) -> Result<bool, GateError> {
        let past = N_EXPERT as u32;
        handoff_slots_cases::<SLOTS10>(
            gpu,
            [0, 3, 5, 383, 9, 12, 300, 6, 200, 1],
            [0, 3, 5, past, 9, 12, 300, 6, 200, past + 616],
            [
                0.25, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625,
            ],
            &[11],
        )
    }

    /// `FfnKernels::enqueue_handoff` of `S` slots a token against the second
    /// row of [`synthetic_map`], into an image laid out by an `S`-slot
    /// `PageLayout`, twice: `inside` (every id in the stack, no fault) and
    /// `past` (ids at and past the stack, `expert_id` raised and those slots
    /// placed [`HOST`]); the image holds the sequence word, the ids as they
    /// came, the weights and the activation and nothing else, and `sel`
    /// every slot's place. A handoff of each count in `refuse` is refused by
    /// name, nothing written.
    fn handoff_slots_cases<const S: usize>(
        gpu: &Gpu,
        inside: [u32; S],
        past: [u32; S],
        wts: [f32; S],
        refuse: &[usize],
    ) -> Result<bool, GateError> {
        const N: usize = 256;
        let kernels = FfnKernels::load(gpu.context())?;
        let stream = gpu.stream();
        let map = synthetic_map();
        let map_dev = DeviceBuffer::from_host(stream, &map)?;
        let row_off = N_EXPERT;
        let layout = PageLayout::new(1, 1, N, S)
            .map_err(|e| e.to_string())?
            .handoff();
        let x: Vec<f32> = (0..N).map(|d| d as f32 * 0.25 - 3.0).collect();
        let x_dev = DeviceBuffer::from_host(stream, &x)?;
        let seq_dev = DeviceBuffer::from_host(stream, &[41u32])?;
        let wts_dev = DeviceBuffer::from_host(stream, &wts)?;
        let cases: [(&str, [u32; S], Option<FaultSite>); 2] = [
            ("ids inside the stack", inside, None),
            ("ids at and past the stack", past, Some(FaultSite::ExpertId)),
        ];
        let mut ok = true;
        for (what, ids, want) in cases {
            gpu.clear_fault()?;
            let ids_dev = DeviceBuffer::from_host(stream, &ids)?;
            let mut image = DeviceBuffer::from_host(stream, &vec![SENT_U32; layout.x + N])?;
            let mut sel = DeviceBuffer::from_host(stream, &[SENT_U32; S])?;
            let h = Handoff {
                ids: &ids_dev,
                weights: &wts_dev,
                map: &map_dev,
                row_off,
                n_expert: N_EXPERT,
            };
            let target = HandoffTarget {
                x: &x_dev,
                seq: &seq_dev,
                image: &mut image,
                layout,
            };
            kernels.enqueue_handoff(stream, &h, target, gpu.unlabelled_sink(), &mut sel)?;
            let got_sel = sel.to_host_vec(stream)?;
            let got_image = image.to_host_vec(stream)?;
            stream.synchronize()?;
            let (fault_ok, fault) = fault_is(gpu.fault()?, want);
            let places_ok = got_sel == places_of(&map, row_off, &ids);
            let mut want_image = vec![SENT_U32; layout.x + N];
            want_image[layout.seq] = 41;
            want_image[layout.ids..layout.ids + S].copy_from_slice(&ids);
            for (s, w) in wts.iter().enumerate() {
                want_image[layout.weights + s] = w.to_bits();
            }
            for (d, v) in x.iter().enumerate() {
                want_image[layout.x + d] = v.to_bits();
            }
            let image_ok = got_image == want_image;
            let pass = fault_ok && places_ok && image_ok;
            ok &= pass;
            println!(
                "{NAME}: handoff{S} {what} {ids:?} (ids at {}, weights at {}, x at {}): {fault}; places \
                 {} {got_sel:?}; image (seq, ids as they came, weights, activation, nothing else) \
                 {}: {}",
                layout.ids,
                layout.weights,
                layout.x,
                verdict(places_ok),
                verdict(image_ok),
                verdict(pass)
            );
        }
        gpu.clear_fault()?;
        for &n_used in refuse {
            let ids_dev = DeviceBuffer::from_host(stream, &[0u32; SLOTS10 + 2])?;
            let w_dev = DeviceBuffer::from_host(stream, &[0.0f32; SLOTS10 + 2])?;
            let lay = HandoffLayout {
                seq: 0,
                ids: 1,
                weights: 1 + n_used,
                x: 1 + 2 * n_used,
                n_used,
                hidden: N,
            };
            let mut image = DeviceBuffer::from_host(stream, &vec![SENT_U32; lay.x + N])?;
            let mut sel = DeviceBuffer::from_host(stream, &[SENT_U32; SLOTS10 + 2])?;
            let h = Handoff {
                ids: &ids_dev,
                weights: &w_dev,
                map: &map_dev,
                row_off,
                n_expert: N_EXPERT,
            };
            let target = HandoffTarget {
                x: &x_dev,
                seq: &seq_dev,
                image: &mut image,
                layout: lay,
            };
            let got = kernels.enqueue_handoff(stream, &h, target, gpu.unlabelled_sink(), &mut sel);
            let untouched = image.to_host_vec(stream)?.iter().all(|&v| v == SENT_U32)
                && sel.to_host_vec(stream)?.iter().all(|&v| v == SENT_U32);
            stream.synchronize()?;
            let (refused, text) = refused_by_name(got, "ds41_ffn_handoff", n_used);
            let pass = refused && untouched;
            ok &= pass;
            println!(
                "{NAME}: handoff of {n_used} slots: {text}; image and places untouched {untouched}: {}",
                verdict(pass)
            );
        }
        Ok(ok)
    }

    /// The prompt batch's 8-slot entries through their launchers, which
    /// pick the entry from the slot count, on synthetic inputs:
    /// - `ds41_ffn_card_acc_8`, three tokens of 300 values, against the host
    ///   rule `runtime::combine::card_sum` at eight slots bit for bit — slot 7 on
    ///   the card, NaN in every slot off it, slot `j`'s rows scaled by
    ///   `4^(j mod 4)` so another order rounds differently; the six-slot
    ///   entry on six-slot tokens against the rule at six and V4.1's
    ///   `card_sum_elem`;
    /// - `ds41_card_gather_8`, three token columns of one super-block, over a
    ///   table whose entries name slots 7, 15, 23, 0, 9 and 17: entry `j`
    ///   copies column `order[j] / 8` and nothing raises; the entries past
    ///   the count keep what they held; with the table's last entry naming
    ///   slot 24 (past the slots) that entry raises `expert_id` and writes
    ///   nothing;
    /// - both launchers refuse 5, 7 and 9 slots by name, nothing written;
    /// - both `_8` entries compile with no local depot.
    fn batch8_cases(gpu: &Gpu) -> Result<bool, GateError> {
        const N: usize = 300;
        const M: usize = 3;
        const N_CARD: usize = 6;
        let kernels = FfnBatchKernels::load(gpu.context())?;
        let stream = gpu.stream();
        let mut ok = no_local_depot(&["ds41_ffn_card_acc_8", "ds41_card_gather_8"])?;

        // Per token, the places of its eight slots: slot 7 on the card in
        // every token, HOST off it (a place between the card and HOST raises:
        // card_slots.rs's hw test holds that clause).
        let places: [[u32; SLOTS8]; M] = [
            [0, HOST, 2, 1, HOST, 5, HOST, 3],
            [HOST, 4, 4, 0, 1, HOST, HOST, 5],
            [3, 2, HOST, HOST, 0, 1, 5, 4],
        ];
        for n_used in [SLOTS8, N_USED] {
            let sel: Vec<u32> = (0..M * n_used)
                .map(|s| places[s / n_used][s % n_used])
                .collect();
            let on = |s: usize| (sel[s] as usize) < N_CARD;
            let raw = activations(N, M * n_used, 811);
            let down: Vec<f32> = (0..M * n_used * N)
                .map(|i| {
                    let s = i / N;
                    if on(s) {
                        raw[i] * (1u32 << (2 * (s % n_used % 4))) as f32
                    } else {
                        f32::NAN
                    }
                })
                .collect();
            let wr = activations(M * n_used, 1, 812);
            let w: Vec<f32> = (0..M * n_used)
                .map(|s| if on(s) { wr[s] } else { f32::NAN })
                .collect();
            let (sel_d, down_d, w_d) = (
                DeviceBuffer::from_host(stream, &sel)?,
                DeviceBuffer::from_host(stream, &down)?,
                DeviceBuffer::from_host(stream, &w)?,
            );
            let mut acc = DeviceBuffer::from_host(stream, &[SENT; N * M])?;
            let a = CardAcc {
                down: &down_d,
                w: &w_d,
                sel: &sel_d,
                n: N,
                m: M,
                n_card: N_CARD,
                n_used,
                w_pitch: n_used,
                fault: gpu.unlabelled_sink(),
            };
            kernels.enqueue_card_acc(stream, &a, &mut acc)?;
            let got = acc.to_host_vec(stream)?;
            stream.synchronize()?;
            let rule = |t: usize, d: usize| -> (f32, Option<f32>) {
                let at = |s: usize| t * n_used + s;
                if n_used == SLOTS8 {
                    let card: [bool; SLOTS8] = std::array::from_fn(|s| on(at(s)));
                    let dv: [f32; SLOTS8] = std::array::from_fn(|s| down[at(s) * N + d]);
                    let wv: [f32; SLOTS8] = std::array::from_fn(|s| w[at(s)]);
                    (runtime::combine::card_sum(dv, wv, card), None)
                } else {
                    let card: [bool; N_USED] = std::array::from_fn(|s| on(at(s)));
                    let dv: [f32; N_USED] = std::array::from_fn(|s| down[at(s) * N + d]);
                    let wv: [f32; N_USED] = std::array::from_fn(|s| w[at(s)]);
                    (
                        runtime::combine::card_sum(dv, wv, card),
                        Some(card_sum_elem(dv, wv, card)),
                    )
                }
            };
            let mut bad = 0usize;
            let mut v41_ok = true;
            for (i, g) in got.iter().enumerate() {
                let (want, v41) = rule(i / N, i % N);
                bad += usize::from(g.to_bits() != want.to_bits());
                v41_ok &= v41.is_none_or(|v| v.to_bits() == want.to_bits());
            }
            let pass = bad == 0 && v41_ok;
            ok &= pass;
            println!(
                "{NAME}: card_acc of {n_used} slots, {M} tokens of {N} (card below {N_CARD}): {bad} \
                 values differ from runtime::combine::card_sum; v41_rule {}: {}",
                verdict(v41_ok),
                verdict(pass)
            );
        }
        // PIN(2026-10-16): the card sum stops refusing 9 (`CardSlots::Nine`);
        // the nine-slot entry is checked by gate_hybrid's combine clauses and
        // gate-gpu-lib's places test.
        for n_used in [5, 7] {
            let z = DeviceBuffer::from_host(stream, &vec![0.0f32; SLOTS8 * N * M])?;
            let s = DeviceBuffer::from_host(stream, &[HOST; SLOTS8 * M])?;
            let mut acc = DeviceBuffer::from_host(stream, &[SENT; N * M])?;
            let a = CardAcc {
                down: &z,
                w: &z,
                sel: &s,
                n: N,
                m: M,
                n_card: N_CARD,
                n_used,
                w_pitch: n_used,
                fault: gpu.unlabelled_sink(),
            };
            let got = kernels.enqueue_card_acc(stream, &a, &mut acc);
            let untouched = acc
                .to_host_vec(stream)?
                .iter()
                .all(|v| v.to_bits() == SENT.to_bits());
            stream.synchronize()?;
            let (refused, text) = refused_by_name(got, "ds41_ffn_card_acc", n_used);
            let pass = refused && untouched;
            ok &= pass;
            println!(
                "{NAME}: card_acc of {n_used} slots: {text}; sums untouched {untouched}: {}",
                verdict(pass)
            );
        }

        // The gather: one super-block a column (64 q words, 2 scales).
        const COLS: usize = 3;
        const QC: usize = 64;
        const DC: usize = 2;
        let slots_n = SLOTS8 * COLS;
        let q_in: Vec<u64> = (0..COLS * QC)
            .map(|i| ((i / QC) as u64) << 32 | (i % QC) as u64)
            .collect();
        let d8_in: Vec<f32> = (0..COLS * DC).map(|i| i as f32 + 0.5).collect();
        let (q_in_d, d8_in_d) = (
            DeviceBuffer::from_host(stream, &q_in)?,
            DeviceBuffer::from_host(stream, &d8_in)?,
        );
        let start = DeviceBuffer::from_host(stream, &[0u32, 3, 6])?;
        // A gather's launch result and its two output planes read back.
        type GatherRun = (Result<(), GpuError>, Vec<u64>, Vec<f32>);
        let run = |order: &[u32], n_used: usize| -> Result<GatherRun, GateError> {
            let mut o = order.to_vec();
            o.resize(slots_n, SENT_U32);
            let order_d = DeviceBuffer::from_host(stream, &o)?;
            let mut q_out = DeviceBuffer::from_host(stream, &vec![u64::MAX; slots_n * QC])?;
            let mut d8_out = DeviceBuffer::from_host(stream, &vec![SENT; slots_n * DC])?;
            let g = CardGather {
                q3: &q_in_d,
                d8: &d8_in_d,
                order: &order_d,
                start: &start,
                n_experts: 2,
                n_slots: slots_n,
                col0: 0,
                cols: COLS,
                n_sb: 1,
                n_used,
            };
            let got = kernels.enqueue_card_gather(
                stream,
                &g,
                gpu.unlabelled_sink(),
                &mut q_out,
                &mut d8_out,
            );
            let (q, d) = (q_out.to_host_vec(stream)?, d8_out.to_host_vec(stream)?);
            stream.synchronize()?;
            Ok((got, q, d))
        };
        let gather_cases: [(&str, [u32; 6], Option<FaultSite>); 2] = [
            ("entries inside the slots", [7, 15, 23, 0, 9, 17], None),
            (
                "the last entry past the slots",
                [7, 15, 23, 0, 9, 24],
                Some(FaultSite::ExpertId),
            ),
        ];
        for (what, order, want) in gather_cases {
            gpu.clear_fault()?;
            let (got, q, d) = run(&order, SLOTS8)?;
            got?;
            let (fault_ok, fault) = fault_is(gpu.fault()?, want);
            let mut want_q = vec![u64::MAX; slots_n * QC];
            let mut want_d = vec![SENT; slots_n * DC];
            for (j, &slot) in order.iter().enumerate() {
                let col = slot as usize / SLOTS8;
                if (slot as usize) < slots_n && col < COLS {
                    want_q[j * QC..(j + 1) * QC].copy_from_slice(&q_in[col * QC..(col + 1) * QC]);
                    want_d[j * DC..(j + 1) * DC].copy_from_slice(&d8_in[col * DC..(col + 1) * DC]);
                }
            }
            let cols_ok = q == want_q && bits_equal(&d, &want_d);
            let pass = fault_ok && cols_ok;
            ok &= pass;
            println!(
                "{NAME}: gather of 8 slots, {what} {order:?}: {fault}; columns order[j] / 8, \
                 entries past the count untouched {}: {}",
                verdict(cols_ok),
                verdict(pass)
            );
        }
        gpu.clear_fault()?;
        for n_used in [5, 7, 9] {
            let (got, q, d) = run(&[7, 15, 23, 0, 9, 17], n_used)?;
            let untouched =
                q.iter().all(|&v| v == u64::MAX) && d.iter().all(|v| v.to_bits() == SENT.to_bits());
            let (refused, text) = refused_by_name(got, "ds41_card_gather", n_used);
            let pass = refused && untouched;
            ok &= pass;
            println!(
                "{NAME}: gather of {n_used} slots: {text}; columns untouched {untouched}: {}",
                verdict(pass)
            );
        }
        Ok(ok)
    }

    /// `ds41_expert_gate_up_tiles` on the card stacks of the first of
    /// `layers` whose card holds four experts, over the tiles of the table
    /// the bucket rule writes for two tokens, each routed to those four
    /// experts and to two host slots: every run holds one slot of each
    /// token, so a tile's columns read different activations. Every card
    /// entry must be the step's gate·up (`enqueue_expert_gate_up`) of its
    /// slot's token, bit for bit, the entries past the table's count keep
    /// what they held, and nothing raises. Then the same tiles over the table
    /// with its last run ending past the slots, which the builder would refuse
    /// whole: that run's tile raises `expert_id` and writes none of its
    /// entries, the other tiles write theirs as before.
    fn tile_case(
        gpu: &Gpu,
        w: &Weights,
        layers: Range<usize>,
        hp: &Hparams,
    ) -> Result<bool, GateError> {
        const E: usize = 4;
        const COLS: usize = 2;
        const SLOTS: usize = N_USED * COLS;
        let (ff, k) = (hp.experts.ff, hp.n_embd);
        let mut found = None;
        for l in layers {
            let Some(s) = CardStacks::of(w, l)? else {
                continue;
            };
            if s.gate.rows() >= E * ff {
                found = Some((l, s));
                break;
            }
        }
        let Some((l, s)) = found else {
            return Err(format!("{NAME}: no layer's card holds {E} experts").into());
        };
        let stream = gpu.stream();
        // Slot `N_USED · t + e` of token t is expert e's for e < E, the rest
        // the host's; the bucket rule lists each expert's slots in slot order.
        let sel: Vec<u32> = (0..SLOTS)
            .map(|slot| {
                let e = slot % N_USED;
                if e < E { e as u32 } else { HOST }
            })
            .collect();
        let order: Vec<u32> = (0..E)
            .flat_map(|e| (0..COLS).map(move |t| (N_USED * t + e) as u32))
            .collect();
        let start: Vec<u32> = (0..=E).map(|e| (COLS * e) as u32).collect();
        let x = activations(k, COLS, 4101);
        // The table's entries: entry j is slot order[j]'s token; the entries
        // past the count are zeros, which no launch reads.
        let mut x_ord = vec![0.0f32; SLOTS * k];
        for (j, &slot) in order.iter().enumerate() {
            let t = slot as usize / N_USED;
            x_ord[j * k..(j + 1) * k].copy_from_slice(&x[t * k..(t + 1) * k]);
        }
        let x_ord = DeviceBuffer::from_host(stream, &x_ord)?;
        let mut act_ord = Q8Act::with_slots(stream, SLOTS, k)?;
        gpu.enqueue_quantize_q8_1(&x_ord, &mut act_ord)?;
        let start_dev = DeviceBuffer::from_host(stream, &start)?;
        let mut tiles = DeviceBuffer::from_host(stream, &vec![0u32; tile_cap(SLOTS, E) + 1])?;
        let mut h = DeviceBuffer::from_host(stream, &vec![SENT; SLOTS * ff])?;
        let kernels = FfnBatchKernels::load(gpu.context())?;
        stream.synchronize()?;
        gpu.clear_fault()?;
        gpu.q4k_sel().enqueue_grouped_tiles(
            stream,
            &start_dev,
            E,
            SLOTS,
            gpu.unlabelled_sink(),
            &mut tiles,
        )?;
        let g = TiledGateUp {
            wg: s.gate.buf(),
            wu: s.up.buf(),
            q3: act_ord.q3(),
            d8: act_ord.d8(),
            start: &start_dev,
            tiles: &tiles,
            n_experts: E,
            rows_per_expert: ff,
            n_slots: SLOTS,
            n_sb: k / 256,
            limit: 0.0,
        };
        kernels.enqueue_gate_up_tiles(stream, &g, gpu.unlabelled_sink(), &mut h)?;
        let got = h.to_host_vec(stream)?;
        stream.synchronize()?;
        let (fault_ok, fault) = fault_is(gpu.fault()?, None);
        // The step's gate·up, one token at a time, by slot.
        let experts = ExpertKernels::load(gpu.context())?;
        let mut by_slot = Vec::with_capacity(SLOTS * ff);
        for t in 0..COLS {
            let xt = DeviceBuffer::from_host(stream, &x[t * k..(t + 1) * k])?;
            let mut act = Q8Act::with_k(stream, 1, k)?;
            gpu.enqueue_quantize_q8_1(&xt, &mut act)?;
            let sel_t = DeviceBuffer::from_host(stream, &sel[N_USED * t..N_USED * (t + 1)])?;
            let mut ht = DeviceBuffer::from_host(stream, &vec![SENT; N_USED * ff])?;
            let a = ExpertGateUp {
                wg: s.gate,
                wu: s.up,
                act: &act,
                sel: &sel_t,
                n_slots: N_USED,
                rows_per_expert: ff,
                limit: 0.0,
                fault: gpu.unlabelled_sink(),
            };
            experts.enqueue_expert_gate_up(stream, &a, &mut ht)?;
            by_slot.extend(ht.to_host_vec(stream)?);
        }
        stream.synchronize()?;
        let mut want = vec![SENT; SLOTS * ff];
        for (j, &slot) in order.iter().enumerate() {
            let slot = slot as usize;
            want[j * ff..(j + 1) * ff].copy_from_slice(&by_slot[slot * ff..(slot + 1) * ff]);
        }
        let values_ok = bits_equal(&got, &want);
        let pass = fault_ok && values_ok;
        println!(
            "{NAME}: tile gate·up, layer {l}'s card stacks, the bucket table {start:?} of order \
             {order:?} over {SLOTS} slots: {fault}; card entries the step's gate·up of their \
             slot's token, the rest untouched {}: {}",
            verdict(values_ok),
            verdict(pass)
        );
        let mut past = start.clone();
        past[E] = SLOTS as u32 + 3;
        let past_dev = DeviceBuffer::from_host(stream, &past)?;
        let mut h_past = DeviceBuffer::from_host(stream, &vec![SENT; SLOTS * ff])?;
        stream.synchronize()?;
        gpu.clear_fault()?;
        let g_past = TiledGateUp {
            start: &past_dev,
            ..g
        };
        kernels.enqueue_gate_up_tiles(stream, &g_past, gpu.unlabelled_sink(), &mut h_past)?;
        let got_past = h_past.to_host_vec(stream)?;
        stream.synchronize()?;
        let (fault_ok, fault) = fault_is(gpu.fault()?, Some(FaultSite::ExpertId));
        let written = 0..start[E - 1] as usize;
        let mut want_past = vec![SENT; SLOTS * ff];
        want_past[..written.end * ff].copy_from_slice(&want[..written.end * ff]);
        let past_values_ok = bits_equal(&got_past, &want_past);
        let past_pass = fault_ok && past_values_ok;
        println!(
            "{NAME}: tile gate·up, a last run that ends past the slots {past:?} over the tiles of \
             {start:?}: {fault}; entries {written:?} as above, the rest untouched {}: {}",
            verdict(past_values_ok),
            verdict(past_pass)
        );
        gpu.clear_fault()?;
        Ok(pass && past_pass)
    }

    /// The layer whose resident weights the projection cases read.
    const PROJ_LAYER: usize = 3;

    /// The batch-wide projections' launches (`chain::attn::AttnBatch`)
    /// against the chunk launches they replace, on [`PROJ_LAYER`]'s resident
    /// weights and synthetic activations (module doc): the groups start past
    /// column 0 and have a short group at one end, so a group that reads a
    /// neighbour's column or writes past its block differs from its own
    /// launch; then the refusals.
    fn proj_cases(m: &mut Deepseek41Model, hp: &Hparams) -> Result<bool, GateError> {
        let (gpu, w, _) = m.body_parts(NAME)?;
        let dense = DenseKernels::load(gpu.context())?;
        let hck = HcKernels::load(gpu.context())?;
        gpu.clear_fault()?;
        let mut ok = gemv_groups_case(gpu, w, &dense)?;
        ok &= heads_groups_case(gpu, w, &dense, hp)?;
        ok &= hc_groups_case(gpu, w, &hck, hp)?;
        ok &= proj_refusals(gpu, w, &dense, &hck, hp)?;
        gpu.clear_fault()?;
        Ok(ok)
    }

    /// Resident Q3_K weight `name` and its values a row.
    fn q3k<'w>(w: &'w Weights, name: &str) -> Result<(&'w DeviceTensor<u32>, usize), GateError> {
        match w.get(name) {
            Some(DevWeight::KQuant {
                ty: GgmlType::Q3_K,
                w,
                k,
            }) => Ok((w, *k)),
            _ => Err(format!("{name}: not resident as Q3_K").into()),
        }
    }

    /// Resident F32 vector `name`.
    fn f32s<'w>(w: &'w Weights, name: &str) -> Result<&'w DeviceBuffer<f32>, GateError> {
        match w.get(name) {
            Some(DevWeight::F32 { w, .. }) => Ok(w.buf()),
            _ => Err(format!("{name}: not resident as F32").into()),
        }
    }

    /// `x`'s columns `c0 .. c0 + n` of `k` values in q8_1, alone.
    fn q8_cols(gpu: &Gpu, x: &[f32], k: usize, c0: usize, n: usize) -> Result<Q8Act, GateError> {
        let stream = gpu.stream();
        let dev = DeviceBuffer::from_host(stream, &x[c0 * k..(c0 + n) * k])?;
        let mut act = Q8Act::with_slots(stream, n, k)?;
        gpu.enqueue_quantize_q8_1(&dev, &mut act)?;
        Ok(act)
    }

    /// The column groups' sizes, for the lines.
    fn sizes(g: ColGroups) -> Vec<usize> {
        (0..g.count()).map(|i| g.group(i).1).collect()
    }

    /// The grouped Q3_K gemv on `attn_output_b` over columns `3 .. 17` in
    /// groups of 5, 8, 1: each group's block against the plain launch on
    /// its columns alone, and nothing written past `rows · cols`; then the
    /// token-major copy of rows `7 .. 107` of that output against the same
    /// copy made on the host.
    fn gemv_groups_case(gpu: &Gpu, w: &Weights, dense: &DenseKernels) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let name = names::attn_output_b(PROJ_LAYER);
        let (wt, k) = q3k(w, &name)?;
        let rows = wt.rows();
        let groups = ColGroups::new(3, 5, 14)?;
        let (col0, cols) = (groups.col0(), groups.cols());
        let x = activations(k, col0 + cols, 5101);
        let act = q8_cols(gpu, &x, k, 0, col0 + cols)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; rows * (cols + 1)])?;
        gpu.enqueue_gemv_q3k_groups(wt, &act, groups, &mut y)?;
        let got = y.to_host_vec(stream)?;
        let mut blocks_ok = true;
        for g in 0..groups.count() {
            let (c0, n) = groups.group(g);
            let a = q8_cols(gpu, &x, k, col0 + c0, n)?;
            let mut yg = DeviceBuffer::zeroed(stream, rows * n)?;
            gpu.enqueue_gemv_q3k(wt, &a, &mut yg)?;
            let want = yg.to_host_vec(stream)?;
            blocks_ok &= bits(&want) == bits(&got[rows * c0..rows * (c0 + n)]);
        }
        let past_ok = got[rows * cols..]
            .iter()
            .all(|v| v.to_bits() == SENT.to_bits());
        let part = RowsPart {
            total_rows: rows,
            r0: 7,
            rows: 100,
        };
        let mut dst = DeviceBuffer::from_host(stream, &vec![SENT; part.rows * (cols + 1)])?;
        dense.enqueue_groups_to_tokens(stream, &y, part, groups, &mut dst)?;
        let copied = dst.to_host_vec(stream)?;
        stream.synchronize()?;
        let mut want = vec![SENT; part.rows * (cols + 1)];
        for t in 0..cols {
            let (c0, n) = col_group(col_group_of(t, groups.lead()), groups.lead(), cols);
            for r in 0..part.rows {
                want[t * part.rows + r] = got[rows * c0 + (part.r0 + r) * n + (t - c0)];
            }
        }
        let copy_ok = bits(&copied) == bits(&want);
        let (fault_ok, fault) = fault_is(gpu.fault()?, None);
        let pass = blocks_ok && past_ok && copy_ok && fault_ok;
        println!(
            "{NAME}: grouped Q3_K gemv, {name} ({rows} rows, K {k}), columns {col0}..{} in groups \
             {:?}: each group's block the plain launch on its columns {}, nothing past rows·cols \
             {}; token-major copy of rows {}..{} as the host copies it {}; {fault}: {}",
            col0 + cols,
            sizes(groups),
            verdict(blocks_ok),
            verdict(past_ok),
            part.r0,
            part.r0 + part.rows,
            verdict(copy_ok),
            verdict(pass)
        );
        Ok(pass)
    }

    /// wo_a's grouped block diagonal on `attn_output_a` over tokens `2 ..
    /// 15` in groups of 1, 8, 4: each group's tokens against the m-column
    /// launch on that group's columns alone.
    fn heads_groups_case(
        gpu: &Gpu,
        w: &Weights,
        dense: &DenseKernels,
        hp: &Hparams,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let name = names::attn_output_a(PROJ_LAYER);
        let (wt, k) = q3k(w, &name)?;
        let (heads, rph, n_rows) = (hp.o_groups, hp.o_lora_rank, wt.rows());
        let tokens = ColGroups::new(2, 1, 13)?;
        let (col0, n_tok) = (tokens.col0(), tokens.cols());
        let x = activations(k, (col0 + n_tok) * heads, 5102);
        let act = q8_cols(gpu, &x, k, 0, (col0 + n_tok) * heads)?;
        let mut y = DeviceBuffer::from_host(stream, &vec![SENT; n_rows * (n_tok + 1)])?;
        dense.enqueue_q3k_heads_groups(
            stream,
            Q3kHeadsGroupsArgs {
                w: wt,
                act: &act,
                groups: heads,
                rows_per_head: rph,
                tokens,
                y: &mut y,
            },
        )?;
        let got = y.to_host_vec(stream)?;
        let mut blocks_ok = true;
        for g in 0..tokens.count() {
            let (t0, n) = tokens.group(g);
            let a = q8_cols(gpu, &x, k, (col0 + t0) * heads, n * heads)?;
            let mut yg = DeviceBuffer::zeroed(stream, n_rows * n)?;
            dense.enqueue_q3k_heads_mcol(
                stream,
                Q3kHeadsMcolArgs {
                    w: wt,
                    q3: a.q3(),
                    d8: a.d8(),
                    n_sb: a.n_sb(),
                    groups: heads,
                    rows_per_head: rph,
                    m: n,
                    y: &mut yg,
                },
            )?;
            let want = yg.to_host_vec(stream)?;
            blocks_ok &= bits(&want) == bits(&got[n_rows * t0..n_rows * (t0 + n)]);
        }
        stream.synchronize()?;
        let past_ok = got[n_rows * n_tok..]
            .iter()
            .all(|v| v.to_bits() == SENT.to_bits());
        let (fault_ok, fault) = fault_is(gpu.fault()?, None);
        let pass = blocks_ok && past_ok && fault_ok;
        println!(
            "{NAME}: grouped heads gemv, {name} ({heads} heads of {rph} rows, K {k}), tokens \
             {col0}..{} in groups {:?}: each group's tokens the m-column launch on its columns \
             {}, nothing past tokens·rows {}; {fault}: {}",
            col0 + n_tok,
            sizes(tokens),
            verdict(blocks_ok),
            verdict(past_ok),
            verdict(pass)
        );
        Ok(pass)
    }

    /// HC_PRE in token groups of 3, 8, 8, 1 in one grid on the layer's
    /// attention parameters: each group's mixes and result against the
    /// plain launch over its tokens alone, and a second grouped launch equal
    /// to the first (each group's finish put its ticket back to 0).
    fn hc_groups_case(
        gpu: &Gpu,
        w: &Weights,
        hck: &HcKernels,
        hp: &Hparams,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let l = PROJ_LAYER;
        let params = HcParams {
            w: q3k(w, &names::hc_attn_fn(l))?.0,
            scale: f32s(w, &names::hc_attn_scale(l))?,
            base: f32s(w, &names::hc_attn_base(l))?,
            eps: hp.hc.eps,
            iters: u32::try_from(hp.hc.sinkhorn_iters)?,
        };
        let k = HC_STREAMS * hp.n_embd;
        let groups = ColGroups::new(0, 3, 20)?;
        let n = groups.cols();
        let x = activations(k, n, 5103);
        let x_dev = DeviceBuffer::from_host(stream, &x)?;
        let mut scratch = HcPreScratch::with_groups(stream, k, groups.count())?;
        let mut grouped = |seed: f32| -> Result<(Vec<f32>, Vec<f32>), GateError> {
            let mut mixes = DeviceBuffer::from_host(stream, &vec![seed; HC_MIX * (n + 1)])?;
            let mut hc = DeviceBuffer::from_host(stream, &vec![seed; HC_MIX * (n + 1)])?;
            hck.enqueue_pre_groups(
                stream,
                &HcPreArgs {
                    params: &params,
                    x: &x_dev,
                    tokens: n,
                    rms_eps: hp.rms_eps,
                    fault: gpu.unlabelled_sink(),
                },
                groups.lead(),
                &mut scratch,
                &mut mixes,
                &mut hc,
            )?;
            Ok((mixes.to_host_vec(stream)?, hc.to_host_vec(stream)?))
        };
        let (mixes, hc) = grouped(SENT)?;
        let (mixes2, hc2) = grouped(-SENT)?;
        let mut groups_ok = true;
        for g in 0..groups.count() {
            let (t0, m) = groups.group(g);
            let xg = DeviceBuffer::from_host(stream, &x[t0 * k..(t0 + m) * k])?;
            let mut one = HcPreScratch::new(stream, k)?;
            let mut mg = DeviceBuffer::zeroed(stream, HC_MIX * m)?;
            let mut hg = DeviceBuffer::zeroed(stream, HC_MIX * m)?;
            hck.enqueue_pre(
                stream,
                &HcPreArgs {
                    params: &params,
                    x: &xg,
                    tokens: m,
                    rms_eps: hp.rms_eps,
                    fault: gpu.unlabelled_sink(),
                },
                &mut one,
                &mut mg,
                &mut hg,
            )?;
            let span = HC_MIX * t0..HC_MIX * (t0 + m);
            groups_ok &= bits(&mg.to_host_vec(stream)?) == bits(&mixes[span.clone()])
                && bits(&hg.to_host_vec(stream)?) == bits(&hc[span]);
        }
        stream.synchronize()?;
        let tail = HC_MIX * n..;
        let past_ok = mixes[tail.clone()]
            .iter()
            .chain(&hc[tail])
            .all(|v| v.to_bits() == SENT.to_bits());
        let again_ok = bits(&mixes2[..HC_MIX * n]) == bits(&mixes[..HC_MIX * n])
            && bits(&hc2[..HC_MIX * n]) == bits(&hc[..HC_MIX * n]);
        let (fault_ok, fault) = fault_is(gpu.fault()?, None);
        let pass = groups_ok && past_ok && again_ok && fault_ok;
        println!(
            "{NAME}: grouped HC_PRE, layer {l}'s attention parameters, {n} tokens in groups {:?}: \
             each group the plain launch over its tokens {}, nothing past the tokens {}, a \
             second launch the first {}; {fault}: {}",
            sizes(groups),
            verdict(groups_ok),
            verdict(past_ok),
            verdict(again_ok),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Whether `r` is a refusal, printed.
    fn refused<T>(what: &str, r: Result<T, GpuError>) -> bool {
        let pass = r.is_err();
        println!(
            "{NAME}: {what}: {}: {}",
            r.err()
                .map_or_else(|| "accepted".to_string(), |e| format!("refused ({e})")),
            verdict(pass)
        );
        pass
    }

    /// The shapes the batch-wide launchers refuse before a launch: a lead
    /// outside `1 ..= min(8, cols)`, groups past the activation's columns,
    /// an output a column short, a quantizer over more columns than its
    /// form holds, rows past a projection's, and more groups than HC_PRE's
    /// scratch holds.
    fn proj_refusals(
        gpu: &Gpu,
        w: &Weights,
        dense: &DenseKernels,
        hck: &HcKernels,
        hp: &Hparams,
    ) -> Result<bool, GateError> {
        let stream = gpu.stream();
        let mut ok = refused("column groups led by 0", ColGroups::new(0, 0, 5));
        ok &= refused("column groups led by 9", ColGroups::new(0, 9, 20));
        ok &= refused(
            "column groups led by 6 of 5 columns",
            ColGroups::new(0, 6, 5),
        );
        let (wt, k) = q3k(w, &names::attn_output_b(PROJ_LAYER))?;
        let rows = wt.rows();
        let x = activations(k, 9, 5104);
        let act = q8_cols(gpu, &x, k, 0, 9)?;
        let mut y = DeviceBuffer::zeroed(stream, rows * 9)?;
        ok &= refused(
            "grouped gemv over columns 2..11 of 9",
            gpu.enqueue_gemv_q3k_groups(wt, &act, ColGroups::new(2, 1, 9)?, &mut y),
        );
        let mut short = DeviceBuffer::zeroed(stream, rows * 8)?;
        ok &= refused(
            "grouped gemv of 9 columns into rows·8 values",
            gpu.enqueue_gemv_q3k_groups(wt, &act, ColGroups::new(0, 1, 9)?, &mut short),
        );
        let x_dev = DeviceBuffer::from_host(stream, &x)?;
        let mut act8 = Q8Act::with_slots(stream, 8, k)?;
        ok &= refused(
            "quantizer over 9 columns into a form of 8",
            gpu.enqueue_quantize_q8_1_cols(&x_dev, &mut act8, 9, PROJ_LAYER),
        );
        ok &= refused(
            "quantizer over 0 columns",
            gpu.enqueue_quantize_q8_1_cols(&x_dev, &mut act8, 0, PROJ_LAYER),
        );
        let mut dst = DeviceBuffer::zeroed(stream, 64 * 9)?;
        ok &= refused(
            "token-major copy of rows past the projection's",
            dense.enqueue_groups_to_tokens(
                stream,
                &y,
                RowsPart {
                    total_rows: rows,
                    r0: rows - 32,
                    rows: 64,
                },
                ColGroups::new(0, 1, 9)?,
                &mut dst,
            ),
        );
        let (wa, ka) = q3k(w, &names::attn_output_a(PROJ_LAYER))?;
        let heads = hp.o_groups;
        let xa = activations(ka, 2 * heads, 5105);
        let act_a = q8_cols(gpu, &xa, ka, 0, 2 * heads)?;
        let mut ya = DeviceBuffer::zeroed(stream, 3 * wa.rows())?;
        ok &= refused(
            "grouped heads gemv over tokens 0..3 of an activation of 2",
            dense.enqueue_q3k_heads_groups(
                stream,
                Q3kHeadsGroupsArgs {
                    w: wa,
                    act: &act_a,
                    groups: heads,
                    rows_per_head: hp.o_lora_rank,
                    tokens: ColGroups::new(0, 3, 3)?,
                    y: &mut ya,
                },
            ),
        );
        let l = PROJ_LAYER;
        let params = HcParams {
            w: q3k(w, &names::hc_attn_fn(l))?.0,
            scale: f32s(w, &names::hc_attn_scale(l))?,
            base: f32s(w, &names::hc_attn_base(l))?,
            eps: hp.hc.eps,
            iters: u32::try_from(hp.hc.sinkhorn_iters)?,
        };
        let kh = HC_STREAMS * hp.n_embd;
        let xh = DeviceBuffer::from_host(stream, &activations(kh, 17, 5106))?;
        let mut scratch = HcPreScratch::with_groups(stream, kh, 2)?;
        let mut mixes = DeviceBuffer::zeroed(stream, HC_MIX * 17)?;
        let mut hc = DeviceBuffer::zeroed(stream, HC_MIX * 17)?;
        ok &= refused(
            "grouped HC_PRE of 17 tokens led by 1 (3 groups) into a scratch of 2",
            hck.enqueue_pre_groups(
                stream,
                &HcPreArgs {
                    params: &params,
                    x: &xh,
                    tokens: 17,
                    rms_eps: hp.rms_eps,
                    fault: gpu.unlabelled_sink(),
                },
                1,
                &mut scratch,
                &mut mixes,
                &mut hc,
            ),
        );
        stream.synchronize()?;
        let (fault_ok, fault) = fault_is(gpu.fault()?, None);
        println!("{NAME}: after the refusals, {fault}: {}", verdict(fault_ok));
        Ok(ok && fault_ok)
    }

    /// NaN into the scale of the first super-block of each card expert's
    /// first gate row, on every layer with card experts, so the gate·up of
    /// any card slot is NaN; the bytes it replaced, by layer and byte offset
    /// in that layer's gate stack, to put back with [`put_back`]. The row
    /// width and the scale's place come from the stack's own type and K, and
    /// every write goes through `patch_bytes`, which refuses a span past the
    /// stack's allocation.
    fn poison_card(
        m: &mut Deepseek41Model,
        hp: &Hparams,
    ) -> Result<Vec<(usize, usize, [u8; 2])>, GateError> {
        let layers = m.body(NAME)?.layers();
        poison_layers(m, hp.experts.ff, layers)
    }

    /// [`poison_card`] over `layers`, experts of `ff` rows.
    fn poison_layers(
        m: &mut Deepseek41Model,
        ff: usize,
        layers: Range<usize>,
    ) -> Result<Vec<(usize, usize, [u8; 2])>, GateError> {
        let (gpu, w, _) = m.body_parts(NAME)?;
        let stream = gpu.stream();
        let mut saved = Vec::new();
        for l in layers {
            let Some(s) = CardStacks::of(w, l)? else {
                continue;
            };
            let name = names::ffn_gate_exps(l);
            let Some(DevWeight::KQuant { ty, k, .. }) = w.get(&name) else {
                return Err(format!("{NAME}: poison_card: {name} is not a K-quant stack").into());
            };
            let (row, d_at) = (row_bytes(*ty, *k)?, kquant_d_at(*ty)?);
            if !s.gate.rows().is_multiple_of(ff) {
                return Err(format!(
                    "{NAME}: poison_card: {name} holds {} rows, not whole experts of {ff}",
                    s.gate.rows()
                )
                .into());
            }
            for e in 0..s.gate.rows() / ff {
                let at = e * ff * row + d_at;
                let old = patch_bytes(stream, s.gate.buf(), at, NAN_F16.to_le_bytes())?;
                saved.push((l, at, old));
            }
        }
        Ok(saved)
    }

    /// The bytes [`poison_card`] replaced, put back through the same checked
    /// writer.
    fn put_back(
        m: &mut Deepseek41Model,
        saved: &[(usize, usize, [u8; 2])],
    ) -> Result<(), GateError> {
        let (gpu, w, _) = m.body_parts(NAME)?;
        let stream = gpu.stream();
        for &(l, at, old) in saved {
            let s = CardStacks::of(w, l)?
                .ok_or_else(|| format!("{NAME}: put_back: layer {l} lost its card stacks"))?;
            patch_bytes(stream, s.gate.buf(), at, old)?;
        }
        Ok(())
    }

    /// The fault-reset case (module doc) at `p`, the smallest case.
    fn fault_reset_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        ids: &[u32],
        oracle: &BTreeMap<usize, Snap>,
        p: usize,
        window: usize,
        rule: CaseBand,
    ) -> Result<bool, GateError> {
        let t = Instant::now();
        let shown = |r: &Result<u32, GpuError>| match r {
            Ok(tok) => format!("no fault (token {tok})"),
            Err(e) => e.to_string(),
        };
        m.reset()?;
        let saved = poison_card(m, hp)?;
        let faulted = body::prefill(m, &ids[..FAULT_P]);
        put_back(m, &saved)?;
        let prefill_faulted = matches!(faulted, Err(GpuError::Fault { .. }));
        println!(
            "{NAME}: fault-reset: NaN in {} card experts' gate scale, a prefill of {FAULT_P}: {} {}",
            saved.len(),
            shown(&faulted),
            verdict(prefill_faulted)
        );
        m.reset()?;
        let prefill_clean = match run_case(m, hp, ids, &[p], window) {
            Ok(case) => compare(
                &format!("fault-reset prefill P={p}"),
                &case,
                &oracle[&p],
                t,
                crate::ds41_tier::last_owner(hp)?,
                p,
                rule,
            ),
            Err(e) => {
                println!(
                    "{NAME}: case fault-reset prefill P={p}: the clean call after the reset \
                     failed: {e}: {}",
                    verdict(false)
                );
                false
            }
        };
        m.reset()?;
        let saved = poison_card(m, hp)?;
        let faulted = m.step(&[ids[0]]);
        put_back(m, &saved)?;
        let step_faulted = matches!(faulted, Err(GpuError::Fault { .. }));
        println!(
            "{NAME}: fault-reset: the same NaN, a step of ids[0]: {} {}",
            shown(&faulted),
            verdict(step_faulted)
        );
        m.reset()?;
        let mut stepped = Ok(0);
        for &id in &ids[..p] {
            stepped = m.step(&[id]);
            if stepped.is_err() {
                break;
            }
        }
        let steps_clean = match &stepped {
            Ok(_) => bits(&m.logits()?) == oracle[&p].logits,
            Err(_) => false,
        };
        let ok = prefill_faulted && prefill_clean && step_faulted && steps_clean;
        println!(
            "{NAME}: case fault-reset steps P={p}: {} clean steps after the reset: {} | \
             logits[P-1] {} | {:.1} s: {}",
            p,
            match &stepped {
                Ok(_) => "no fault".to_string(),
                Err(e) => e.to_string(),
            },
            verdict(steps_clean),
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The group-fault cases (module doc): a fault planted in the second
    /// batch of a call's first group ends the call with the named error at
    /// the planted layer and a poisoned model — alone, and followed in its
    /// group by an observer's error at that batch's next attention seam,
    /// which the stream reaches after the planted layer's join under any
    /// group size and before the next serve reads the batch.
    fn group_fault_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        ids: &[u32],
        p: usize,
    ) -> Result<bool, GateError> {
        let t = Instant::now();
        let runs = body::batches(0, p);
        let (Some(b1), Some(b2)) = (runs.get(1).cloned(), runs.get(2)) else {
            return Err(format!("{NAME}: group fault: {p} ids cut into {runs:?}").into());
        };
        m.reset()?;
        body::prefill(m, &ids[..p])?;
        let need =
            m.body(NAME)?.prefill_need().cloned().ok_or_else(|| {
                format!("{NAME}: group fault: a clean prefill of {p} left no needs")
            })?;
        let layer = {
            let (_, w, b) = m.body_parts(NAME)?;
            let mut found = None;
            for (i, l) in b.layers().enumerate() {
                let full = need.layers.get(i).map_or(p, |n| n.full);
                if b1.contains(&full) && full < b2.start && CardStacks::of(w, l)?.is_some() {
                    found = Some(l);
                    break;
                }
            }
            found.ok_or_else(|| {
                format!(
                    "{NAME}: group fault: no layer with card experts runs its block from batch \
                     {b1:?} of a prefill of {p}"
                )
            })?
        };
        let next = layer + 1;
        if !m.body(NAME)?.layers().contains(&next) {
            return Err(format!(
                "{NAME}: group fault: layer {layer} is the last, with no attention seam after it"
            )
            .into());
        }
        let mut ok = true;
        for fail_next in [false, true] {
            m.reset()?;
            let saved = poison_layers(m, hp.experts.ff, layer..layer + 1)?;
            m.body_parts(NAME)?.2.take_prefill_stats();
            let faulted = body::prefill_observed(m, &ids[..p], &mut |_, seam| {
                let batch = seam.first as usize - seam.at;
                if fail_next
                    && seam.kind == body::BatchSeamKind::Attn
                    && seam.layer == next
                    && batch == b1.start
                {
                    return Err(GpuError::State {
                        what: NAME,
                        missing: "an observer that takes the seam (the group-fault case's \
                                  planted error)",
                    });
                }
                Ok(())
            });
            let poisoned = m.poisoned();
            let st = m.body_parts(NAME)?.2.take_prefill_stats();
            put_back(m, &saved)?;
            let named = matches!(
                &faulted,
                Err(GpuError::Fault { fault, .. }) if fault.layer as usize == layer
            );
            let whole = st.union_ns + st.wait_ns + st.copy_ns <= st.chain_ns
                && (st.batches > 0
                    || (st.layer_batches == 0 && st.entries_route == 0 && st.wait_ns == 0));
            let refused = matches!(body::prefill(m, &ids[..1]), Err(GpuError::Poisoned { .. }));
            m.reset()?;
            let pass = named && poisoned.is_some() && refused && whole;
            ok &= pass;
            let then = if fail_next {
                format!(", then an error at layer {next}'s attention seam of that batch")
            } else {
                String::new()
            };
            println!(
                "{NAME}: case group fault P={p}: NaN in layer {layer}'s card experts' gate \
                 scale, whose block starts at {} in batch {b1:?}{then}: {} {} | poisoned {} | \
                 the next call refused {} | stats batches={} layer_batches={} \
                 entries_route={} chain_ms={:.1} union_ms={:.1} wait_ms={:.1} copy_ms={:.1} \
                 {} | {:.1} s: {}",
                need.layers.get(layer).map_or(p, |n| n.full),
                match &faulted {
                    Ok(tok) => format!("no fault (token {tok})"),
                    Err(e) => e.to_string(),
                },
                verdict(named),
                verdict(poisoned.is_some()),
                verdict(refused),
                st.batches,
                st.layer_batches,
                st.entries_route,
                st.chain_ns as f64 / 1e6,
                st.union_ns as f64 / 1e6,
                st.wait_ns as f64 / 1e6,
                st.copy_ns as f64 / 1e6,
                verdict(whole),
                t.elapsed().as_secs_f64(),
                verdict(pass)
            );
        }
        Ok(ok)
    }

    /// The oracle run (module doc): the head's logits, as bits, at each of
    /// `wanted` and the position after it.
    fn oracle(
        m: &mut Deepseek41Model,
        ids: &[u32],
        steps: usize,
        wanted: &[usize],
    ) -> Result<BTreeMap<usize, Snap>, GateError> {
        m.reset()?;
        let mut out: BTreeMap<usize, Snap> = BTreeMap::new();
        for (p, &id) in ids.iter().enumerate().take(steps) {
            m.step(&[id])?;
            if let Some(s) = out.get_mut(&p) {
                s.next = Some(bits(&m.logits()?));
            }
            let at = p + 1;
            if wanted.contains(&at) {
                out.insert(
                    at,
                    Snap {
                        logits: bits(&m.logits()?),
                        ..Snap::default()
                    },
                );
            }
        }
        Ok(out)
    }

    /// One case: `parts` prefill calls over `ids[.. Σ parts]`, each keeping
    /// the features of its last `window` positions, then one step.
    fn run_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        ids: &[u32],
        parts: &[usize],
        window: usize,
    ) -> Result<Case, GateError> {
        // PIN(2026-10-30): the grouped GEMM's sum order moved the step-bit cache and feature-value
        // comparisons, so those clauses are removed; only the tap's positions are taken here, and the
        // logits do not read the tap's rows. gate-gpu-ds41-tier's B8 holds the rows to the steps'.
        let mut taps: Vec<usize> = Vec::new();
        let mut needs = Vec::new();
        let mut at = 0;
        let width = m.body(NAME)?.feature_width();
        for &n in parts {
            let mut feed = |first: u32, rows: &[f32]| -> Result<(), GpuError> {
                let kept = rows.chunks_exact(width).count();
                taps.extend(first as usize..first as usize + kept);
                Ok(())
            };
            let feats = body::FeatureRows {
                window,
                sink: &mut feed,
            };
            prompt_pass(m, |m| body::prefill_with(m, &ids[at..at + n], Some(feats)))?;
            needs.push(
                m.body(NAME)?
                    .prefill_need()
                    .cloned()
                    .ok_or_else(|| format!("{NAME}: no needs after a prefill"))?,
            );
            at += n;
        }
        let taps_want: Vec<usize> = needs.iter().flat_map(|n| n.features..n.end).collect();
        let n_layers = m.body(NAME)?.layers().len();
        let written: Vec<Vec<Range<usize>>> = (0..n_layers)
            .map(|i| needs.iter().map(|n| n.written(i)).collect())
            .collect();
        let unclaimed = claimed(m, hp, at, &written)?;
        let mut snap = Snap {
            logits: bits(&m.logits()?),
            ..Snap::default()
        };
        if at < ORACLE {
            m.step(&[ids[at]])?;
            snap.next = Some(bits(&m.logits()?));
        }
        Ok(Case {
            snap,
            unclaimed,
            taps,
            taps_want,
            needs,
        })
    }

    /// The first cut `0 < k <= p` that `keep_point` grants and whose restore
    /// reads a shadow row outside some layer's `written`: the rows of `k + 1
    /// − W ..= k − 1` the ring no longer holds (it holds the last `W`
    /// positions, `W` its rows).
    fn claimed(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        p: usize,
        written: &[Vec<Range<usize>>],
    ) -> Result<Option<usize>, GateError> {
        let b = m.body(NAME)?;
        let w = hp.window.min(usize::try_from(workstation::CTX_MAX)?);
        let mut granted = Vec::new();
        for k in 1..=p {
            if b.keep_point(k) != k {
                continue;
            }
            granted.push(k);
            let restored = (k + 1).saturating_sub(w)..k.min(p.saturating_sub(w));
            for (l, ranges) in written.iter().enumerate() {
                let covered = restored
                    .clone()
                    .all(|q| ranges.iter().any(|r| r.contains(&q)));
                if !covered {
                    println!(
                        "{NAME}: layer {l}: cut {k} restores {restored:?}, written {ranges:?}"
                    );
                    return Ok(Some(k));
                }
            }
        }
        println!(
            "{NAME}: keep_point grants {} of the cuts 1..={p}: {}",
            granted.len(),
            runs_of(&granted)
        );
        Ok(None)
    }

    /// `v` (increasing) as runs `a..=b`, the middle elided past twelve.
    fn runs_of(v: &[usize]) -> String {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < v.len() {
            let mut j = i;
            while j + 1 < v.len() && v[j + 1] == v[j] + 1 {
                j += 1;
            }
            out.push(if i == j {
                v[i].to_string()
            } else {
                format!("{}..={}", v[i], v[j])
            });
            i = j + 1;
        }
        if out.len() > 12 {
            let tail = out.split_off(out.len() - 6);
            out.truncate(3);
            out.push("…".to_string());
            out.extend(tail);
        }
        out.join(",")
    }

    /// The take-back case (module doc): a call that fails after its batch ran,
    /// and one whose host half fails with its ids in the history already (an
    /// id past the vocabulary, halfway), each leave the model where it found
    /// it, and the same call again gives the oracle's logits.
    fn take_back_case(
        m: &mut Deepseek41Model,
        ids: &[u32],
        oracle: &BTreeMap<usize, Snap>,
        rule: CaseBand,
    ) -> Result<bool, GateError> {
        let t = Instant::now();
        let (a, b) = SPLITS[0];
        m.reset()?;
        body::prefill(m, &ids[..a])?;
        let mut refuse = |_: u32, _: &[f32]| -> Result<(), GpuError> {
            Err(GpuError::State {
                what: NAME,
                missing: "a reader that takes the rows (the take-back case's planted failure)",
            })
        };
        let rows = body::FeatureRows {
            window: 1,
            sink: &mut refuse,
        };
        let failed = body::prefill_with(m, &ids[a..a + b], Some(rows));
        let (pos, len) = (m.pos() as usize, m.body(NAME)?.history().len());
        let mut bad = ids[a..a + b].to_vec();
        bad[b / 2] = u32::try_from(m.n_vocab()?)?;
        let unread = body::prefill(m, &bad);
        let (bad_pos, bad_len) = (m.pos() as usize, m.body(NAME)?.history().len());
        println!(
            "{NAME}: case take back {a}+{b}: id {} at {} of the second call ({}), the model \
             stands at {bad_pos} with {bad_len} tokens",
            bad[b / 2],
            b / 2,
            match &unread {
                Ok(_) => "no error".to_string(),
                Err(e) => e.to_string(),
            }
        );
        let back = failed.is_err()
            && unread.is_err()
            && [pos, len, bad_pos, bad_len].iter().all(|&at| at == a);
        body::prefill(m, &ids[a..a + b])?;
        let mut band = LogitsBand::new();
        band.add_at(&bits(&m.logits()?), &oracle[&(a + b)].logits, rule.rest);
        m.step(&[ids[a + b]])?;
        let want_next = oracle[&(a + b)]
            .next
            .as_deref()
            .ok_or_else(|| format!("{NAME}: the oracle holds no logits past {}", a + b))?;
        band.add_at(&bits(&m.logits()?), want_next, rule.rest);
        let ok = back && rule.ok(&band);
        println!(
            "{NAME}: case take back {a}+{b}: the second call failed ({}), the model stands at \
             {pos} with {len} tokens {} | the call again: logits within the band (clear top-1 {} \
             of {}, max |Δlogit| {:.3e}, rms {:.3e}) {} | {:.1} s: {}",
            failed
                .err()
                .map_or("no error".to_string(), |e| e.to_string()),
            verdict(back),
            band.disagree,
            band.clear,
            band.max,
            band.rms(),
            verdict(rule.ok(&band)),
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The snapshot case (module doc).
    fn resume_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        ids: &[u32],
        oracle: &BTreeMap<usize, Snap>,
        rule: CaseBand,
    ) -> Result<bool, GateError> {
        const MARK_MIN: usize = 64;
        let t = Instant::now();
        let (a, b) = SPLITS[0];
        let p = a + b;
        m.reset()?;
        let cuts = m.body(NAME)?.prefill_splits(0, p, &[a], MARK_MIN);
        body::prefill(m, &ids[..a])?;
        body::prefill(m, &ids[a..p])?;
        let kept_mark = m.body(NAME)?.keep_point(a);
        let grants: Vec<usize> = {
            let b = m.body(NAME)?;
            (0..=p).map(|k| b.keep_point(k)).collect()
        };
        let mut before = live(m)?;
        written_rows(m, hp, p, &mut before)?;
        let saved = body::snapshot(m)?;
        let other: Vec<u32> = ids[..p].iter().rev().copied().collect();
        m.reset()?;
        body::prefill(m, &other)?;
        body::resume(m, &saved)?;
        let mut after = live(m)?;
        written_rows(m, hp, p, &mut after)?;
        let same = before.ring == after.ring
            && before.state == after.state
            && before.rows == after.rows
            && before.keys == after.keys;
        let body_grants: Vec<usize> = {
            let b = m.body(NAME)?;
            (0..=p).map(|k| b.keep_point(k)).collect()
        };
        let saved_grants: Vec<usize> = (0..=p).map(|k| saved.keep_point(k)).collect();
        let stands = m.pos() as usize == p
            && m.body(NAME)?.history() == &ids[..p]
            && body_grants == grants
            && saved_grants == grants;
        m.step(&[ids[p]])?;
        let mut band = LogitsBand::new();
        let want_next = oracle[&p]
            .next
            .as_deref()
            .ok_or_else(|| format!("{NAME}: the oracle holds no logits past {p}"))?;
        band.add_at(&bits(&m.logits()?), want_next, rule.rest);
        m.rollback(u32::try_from(kept_mark)?)?;
        for &id in &ids[kept_mark..p] {
            m.step(&[id])?;
        }
        band.add_at(&bits(&m.logits()?), &oracle[&p].logits, rule.rest);
        let ok = cuts == [a] && kept_mark == a && same && stands && rule.ok(&band);
        println!(
            "{NAME}: case snapshot P={p}: cut at {cuts:?} keeps {kept_mark} {} | saved {} B, \
             resumed over the reversed ids: caches {} | stands at {p} with the ids and the same \
             cuts {} | logits within the band (clear top-1 {} of {}, max |Δlogit| {:.3e}, rms \
             {:.3e}) {} | {:.1} s: {}",
            verdict(cuts == [a] && kept_mark == a),
            saved.bytes(),
            verdict(same),
            verdict(stands),
            band.disagree,
            band.clear,
            band.max,
            band.rms(),
            verdict(rule.ok(&band)),
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The rollback case (module doc).
    fn rollback_case(
        m: &mut Deepseek41Model,
        ids: &[u32],
        oracle: &BTreeMap<usize, Snap>,
        rule: CaseBand,
    ) -> Result<bool, GateError> {
        let t = Instant::now();
        let (p, inside) = CUT;
        m.reset()?;
        body::prefill(m, &ids[..p])?;
        let kept_inside = m.body(NAME)?.keep_point(inside);
        let refused = match m.rollback(inside as u32) {
            Err(e) => {
                let text = e.to_string();
                println!("{NAME}: rollback to {inside} after a prefill of {p}: refused: {text}");
                kept_inside < inside && text.contains("keep_point")
            }
            Ok(()) => {
                println!("{NAME}: rollback to {inside} after a prefill of {p}: granted");
                false
            }
        };
        let tail = m.body(NAME)?.keep_point(p - 1);
        m.rollback(tail as u32)?;
        for &id in &ids[tail..p] {
            m.step(&[id])?;
        }
        let mut band = LogitsBand::new();
        band.add_at(&bits(&m.logits()?), &oracle[&p].logits, rule.rest);
        m.step(&[ids[p]])?;
        let want_next = oracle[&p]
            .next
            .as_deref()
            .ok_or_else(|| format!("{NAME}: the oracle holds no logits past {p}"))?;
        band.add_at(&bits(&m.logits()?), want_next, rule.rest);
        let ok = refused && tail > inside && rule.ok(&band);
        println!(
            "{NAME}: case rollback P={p}: cut {inside} refused (keep_point {kept_inside}) {} | \
             tail cut {tail} granted, stepped to {p}: logits within the band (clear top-1 {} of \
             {}, max |Δlogit| {:.3e}, rms {:.3e}) {} | {:.1} s: {}",
            verdict(refused),
            band.disagree,
            band.clear,
            band.max,
            band.rms(),
            verdict(rule.ok(&band)),
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The plan of a pass, under no cap of the card's experts, on a card that
    /// shrinks by [`REFUSAL_STEP`] until it holds no expert and then not the
    /// pass: refused by name with the bytes the pass takes and the bytes
    /// missing, never a plan without them.
    fn bulk_refusal(
        inputs: &PlanInputs,
        machine: &Machine,
        levers: &PlanLevers,
    ) -> Result<bool, GateError> {
        const REFUSAL_STEP: u64 = 64 << 20;
        // A cap past what the smaller card holds is refused before the pass is.
        let levers = PlanLevers {
            card_experts_cap: None,
            ..levers.clone()
        };
        let mut machine = machine.clone();
        loop {
            let card = &mut machine.cards[0];
            card.usable_bytes = card
                .usable_bytes
                .checked_sub(REFUSAL_STEP)
                .ok_or_else(|| format!("{NAME}: a card of no bytes held the pass's plan"))?;
            let usable = card.usable_bytes;
            let want =
                inputs.prompt_reserve_bytes(&machine.cards[0], workstation::CTX_MAX, false)?;
            let Err(e) = inputs.plan(&machine, workstation::CTX_MAX, &levers) else {
                continue;
            };
            let ok = matches!(&e, PlaceError::BatchOver { batch, left, short, .. }
                if *batch == want && *short == batch - left && (1..=REFUSAL_STEP).contains(short));
            println!(
                "{NAME}: bulk plan: {} rows a pass, lent {}, on a card of {usable} usable bytes: {e}: {}",
                inputs.prompt_bulk,
                inputs.prompt_bulk_lent,
                verdict(ok)
            );
            return Ok(ok);
        }
    }

    /// The bulk clause (module doc) under a lever of `bulk` rows: the cases,
    /// their witness — the passes, and with a residency `machine` the slots
    /// lent and the pick — and the fault inside a pass.
    fn bulk_cases(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        window: usize,
        (owner, rule): (usize, CaseBand),
        (machine, bulk): (bool, usize),
    ) -> Result<bool, GateError> {
        let (a, b) = BULK_SPLIT;
        let path = crate::ds41_tier::model_path()?;
        let file = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let live = machine.then_some(&file);
        let mut pass = bulk_seam_case(m, hp, live, bulk)?;
        let ids = corpus("prose", ORACLE + 1)?;
        let mut wanted = BULK_CASES.to_vec();
        wanted.push(a + b);
        let steps = (wanted.iter().copied().max().unwrap_or(1) + 1).min(ORACLE);
        let t = Instant::now();
        let oracle = oracle(m, &ids, steps, &wanted)?;
        println!(
            "{NAME}: bulk oracle {steps} steps in {:.1} s",
            t.elapsed().as_secs_f64()
        );
        let runs = BULK_CASES
            .iter()
            .map(|&p| (format!("bulk P={p}"), vec![p]))
            .chain([(format!("bulk split {a}+{b}"), vec![a, b])]);
        for (what, parts) in runs {
            let t = Instant::now();
            m.reset()?;
            m.body_parts(NAME)?.2.take_bulk_stats();
            let case = run_case(m, hp, &ids, &parts, window)?;
            let st =
                m.body_parts(NAME)?.2.take_bulk_stats().ok_or_else(|| {
                    format!("{NAME}: the lever is set and the body holds no pass")
                })?;
            let (lane, share) = (st.lane, st.share);
            let loans = st.loans;
            let lent = machine == (loans.lent > 0) && machine == (loans.picked > 0);
            // A slot no call borrowed takes its part of the pick under the last pass.
            let seated = seats(m)?.len() as u64 * loans.calls;
            let under = (loans.under > 0) == (machine && loans.lent < seated);
            // A call the pass takes runs one a lever's rows of its batches.
            let mut at = 0;
            let mut passes = 0;
            for &n in &parts {
                if n >= BULK_LEAST {
                    passes += body::batches(at, n).len().div_ceil(bulk / body::T_MAX) as u64;
                }
                at += n;
            }
            let passed = loans.passes == passes;
            let ran =
                st.layers > 0 && lane.experts > 0 && share.hosted > 0 && lent && under && passed;
            println!(
                "{NAME}: case {what}: {} passes (want {passes}), {} layers in bulk; of their host \
                 experts {} idle, {} summed on the host ({} slots), {} copied ({} B); the pass's \
                 buffers {} B; {} slots lent of {seated}, a flip landing in {} of them, {} experts \
                 picked, {} of them under the last pass: {}",
                loans.passes,
                st.layers,
                share.idle,
                share.hosted,
                share.host_slots,
                lane.experts,
                lane.bytes,
                st.device_bytes,
                loans.lent,
                loans.landing,
                loans.picked,
                loans.under,
                verdict(ran)
            );
            if machine {
                pass &= live_slots_hold(m, &file, &what)?;
            }
            let p: usize = parts.iter().sum();
            pass &= ran & compare(&what, &case, &oracle[&p], t, owner, p, rule);
        }
        let p = BULK_CASES[0];
        if machine {
            pass &= bulk_landing_case(m, &file, &ids[..LANDING_STEPS + p + LIVE_DELAY as usize])?;
        }
        pass &= bulk_fault_case(m, (hp, window), &ids[..=p], &oracle[&p], (owner, rule))?;
        pass &= bulk_error_case(m, live, &ids[..=a + b], &oracle[&(a + b)], rule)?;
        if bulk < b {
            pass &= bulk_parts_case(m, hp, live, &ids[..a + b])?;
        }
        if machine {
            pass &= bulk_owed_case(m, &ids[..=p])?;
        }
        Ok(pass)
    }

    /// The slot of each expert on the card, by its layer and id.
    type Seats = BTreeMap<(usize, u32), u32>;

    fn seats(m: &mut Deepseek41Model) -> Result<Seats, GateError> {
        let slots = m.body(NAME)?.hybrid().slots();
        let all = (slots.layers()).flat_map(|l| (0..N_EXPERT as u32).map(move |e| (l, e)));
        Ok(all
            .filter_map(|(l, e)| match slots.slot(l, e) {
                Some(Slot::Card(s)) => Some(((l, e), s)),
                _ => None,
            })
            .collect())
    }

    /// The experts of `want` that `got` has in another slot or off the card.
    fn elsewhere(got: &Seats, want: &Seats) -> usize {
        want.iter().filter(|&(e, s)| got.get(e) != Some(s)).count()
    }

    /// The card at its seed with each layer's experts in slots 0 up, in the seed's order, whatever
    /// ran before; nothing without a machine. A reset alone brings back the seed's set: it leaves
    /// a seed expert in the slot it stands in and copies the others into the lowest free ones, so
    /// two resets can lay one set out in two ways. So the card takes a set with none of those
    /// experts first, which frees every slot. A layer whose seed is more than half its experts
    /// keeps some of them where they stand.
    fn lay_seed(m: &mut Deepseek41Model) -> Result<(), GateError> {
        if m.residency_reset()?.is_none() {
            return Ok(());
        }
        let rule = m
            .residency_rule()
            .ok_or_else(|| format!("{NAME}: the machine that was reset has no rule"))?;
        let (mut seeds, mut others) = (Vec::new(), Vec::new());
        for i in 0..rule.layers() {
            let seed = rule.seed(i).map_err(|e| e.to_string())?;
            let rest: Vec<u32> = (0..N_EXPERT as u32).filter(|e| !seed.contains(e)).collect();
            others.push([&rest[..], &seed[..]].concat());
            seeds.push([seed, rest].concat());
        }
        for orders in [&others, &seeds] {
            let orders: Vec<&[u32]> = orders.iter().map(Vec::as_slice).collect();
            m.residency_reseed(&orders)?;
        }
        Ok(())
    }

    /// What a call of [`bulk_parts_case`] leaves.
    #[derive(PartialEq)]
    struct Parted {
        /// The last logits, and the digests of every layer's window ring,
        /// compressor state, compressed rows and index keys.
        snap: Snap,
        /// The cuts it grants.
        cuts: Vec<usize>,
        card: Seats,
        /// The experts picked after it.
        picked: u64,
    }

    impl Parted {
        /// Each field that is not `one`'s and how far it is from it, the body's layers counted from
        /// `first`; empty where the two calls left the same.
        fn apart(&self, one: &Parted, first: usize) -> String {
            fn layers<T: PartialEq>(
                what: &str,
                (got, want): (&[T], &[T]),
                first: usize,
            ) -> Option<String> {
                let n = got.len().max(want.len());
                let off: Vec<usize> = (0..n).filter(|&i| got.get(i) != want.get(i)).collect();
                let from = first + off.first()?;
                Some(format!(
                    "{what} of {} of {n} layers from layer {from}",
                    off.len()
                ))
            }
            let (got, want) = (&self.snap, &one.snap);
            let logits = got.logits.iter().zip(&want.logits).filter(|(g, w)| g != w);
            let off = logits.clone().count() + got.logits.len().abs_diff(want.logits.len());
            let most = logits
                .map(|(&g, &w)| (f32::from_bits(g) - f32::from_bits(w)).abs())
                .fold(0.0, f32::max);
            let seat = (one.card.iter()).find(|&(e, s)| self.card.get(e) != Some(s));
            let gone = one.card.keys().filter(|e| !self.card.contains_key(e));
            let gone = gone.count();
            let fields = [
                (off > 0).then(|| {
                    let of = want.logits.len();
                    format!("{off} of {of} logits by at most {most:.3e}")
                }),
                layers("rings", (&got.ring, &want.ring), first),
                layers("compressor states", (&got.state, &want.state), first),
                layers("compressed rows", (&got.rows, &want.rows), first),
                layers("index keys", (&got.keys, &want.keys), first),
                (self.cuts != one.cuts).then(|| format!("cuts {:?} for {:?}", self.cuts, one.cuts)),
                seat.map(|((layer, _), _)| {
                    format!(
                        "{gone} of {} card experts gone and {} in another slot from layer {layer}",
                        one.card.len(),
                        elsewhere(&self.card, &one.card) - gone
                    )
                }),
                (self.card.len() != one.card.len())
                    .then(|| format!("{} card experts", self.card.len())),
                (self.picked != one.picked)
                    .then(|| format!("{} picks for {}", self.picked, one.picked)),
            ];
            let fields: Vec<String> = fields.into_iter().flatten().collect();
            if fields.is_empty() {
                return String::new();
            }
            format!(" (apart: {})", fields.join(", "))
        }
    }

    /// [`BULK_SPLIT`]'s second call run a part at a time ([`body::prompt_part`]),
    /// on a pass that holds fewer rows than it: from the seed's placement every
    /// part runs one pass on slots it borrows and gives back by itself, the
    /// experts are picked behind the last alone, and the parts leave the one
    /// call's bits, cuts and card ([`Parted`]). The slots are part of where a call
    /// starts: a pass borrows the topmost, and a token's sum takes the experts of
    /// the slots it leaves alone before those of the ones it borrowed, so the same
    /// experts in other slots give other bits. Every call here starts from the same
    /// ones ([`lay_seed`]). A cut behind the first part goes
    /// back to the call's start, where the whole call again leaves the same;
    /// a step and a call of the ids left that no part names are refused there.
    fn bulk_parts_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        file: Option<&Split>,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        let (t, first, p) = (Instant::now(), BULK_SPLIT.0, ids.len());
        // Where the call under test finds the card's experts.
        let lead = |m: &mut Deepseek41Model| -> Result<Seats, GateError> {
            m.reset()?;
            lay_seed(m)?;
            prompt_pass(m, |m| body::prefill(m, &ids[..first]))?;
            seats(m)
        };
        // The next part of the call: its end, its passes and the experts picked after it.
        let part = |m: &mut Deepseek41Model| -> Result<(usize, u64, u64), GateError> {
            let at = m.pos() as usize;
            let end = body::prompt_part(m, first..p, at)?;
            m.body_parts(NAME)?.2.take_bulk_stats();
            if end < p {
                prompt_pass(m, |m| body::prefill_unread(m, &ids[at..end]))?;
            } else {
                prompt_pass(m, |m| body::prefill(m, &ids[at..end]))?;
            }
            let (passes, picked) = loans(m)?;
            Ok((end, passes, picked))
        };
        let left = |m: &mut Deepseek41Model, picked: u64| -> Result<Parted, GateError> {
            let mut snap = live(m)?;
            snap.logits = bits(&m.logits()?);
            written_rows(m, hp, p, &mut snap)?;
            let card = seats(m)?;
            let body = m.body(NAME)?;
            Ok(Parted {
                snap,
                cuts: (1..=p).filter(|&k| body.keep_point(k) == k).collect(),
                card,
                picked,
            })
        };
        let whole = |m: &mut Deepseek41Model| -> Result<Parted, GateError> {
            m.body_parts(NAME)?.2.take_bulk_stats();
            prompt_pass(m, |m| body::prefill(m, &ids[first..]))?;
            let (_, picked) = loans(m)?;
            left(m, picked)
        };
        let layer = m.body(NAME)?.layers().start;
        let from = lead(m)?;
        let one = whole(m)?;
        let mut moved = vec![elsewhere(&lead(m)?, &from)];
        let mut parts = Vec::new();
        while (m.pos() as usize) < p {
            parts.push(part(m)?);
        }
        let picked = parts.last().map_or(0, |&(_, _, picked)| picked);
        let ended = left(m, picked)?;
        let same = ended == one;
        let once = parts.len() > 1
            && (parts.iter()).all(|&(end, passes, picked)| {
                passes == 1 && (picked > 0) == (end == p && file.is_some())
            });
        let mut ok = same && once;
        if let Some(file) = file {
            ok &= live_slots_hold(m, file, "bulk parts")?;
        }
        // Back from the first part.
        moved.push(elsewhere(&lead(m)?, &from));
        let (end, ..) = part(m)?;
        let kept = m.body(NAME)?.keep_point(end);
        m.rollback(kept as u32)?;
        let back = (kept == first).then(|| whole(m)).transpose()?;
        let again = back.as_ref() == Some(&one);
        let stood = moved.iter().all(|&n| n == 0);
        lead(m)?;
        let (end, ..) = part(m)?;
        let named = |r: Result<u32, GpuError>, why: &str| match r {
            Ok(_) => false,
            Err(e) => e.to_string().contains(why),
        };
        let step = named(m.step(&[ids[end]]), "body::prompt_part");
        let rest = prompt_pass(m, |m| body::prefill(m, &ids[end..]));
        let call = named(rest, "the call with parts left is");
        m.reset()?;
        ok &= stood && again && step && call;
        println!(
            "{NAME}: case bulk parts {first}+{}: ended, passes, picked {parts:?} {} | the parts and \
             the call again found {moved:?} card experts elsewhere than the one call {} | the one \
             call's bits, {} cuts, {} card experts and {} picks {}{} | a cut behind the first part \
             keeps {kept} (want {first}) and the call runs again {}{} | there a step refused {}, a \
             call refused {} | {:.1} s: {}",
            p - first,
            verdict(once),
            verdict(stood),
            one.cuts.len(),
            one.card.len(),
            one.picked,
            verdict(same),
            ended.apart(&one, layer),
            verdict(again),
            back.map_or_else(String::new, |b| b.apart(&one, layer)),
            verdict(step),
            verdict(call),
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The passes of the calls in bulk since the last reading, and the experts
    /// picked after them.
    fn loans(m: &mut Deepseek41Model) -> Result<(u64, u64), GateError> {
        let did = m.body_parts(NAME)?.2.take_bulk_stats();
        let did = did.ok_or_else(|| format!("{NAME}: the body holds no pass"))?;
        Ok((did.loans.passes, did.loans.picked))
    }

    /// What a call of [`bulk_grow_cases`] is held to beside its logits.
    struct Grow {
        /// The passes it runs, none for a call in the default groups, of up to
        /// `rows` positions.
        passes: u64,
        rows: u64,
        /// Whether it runs in fewer rows than its ids ask, or for too few slots in
        /// the default groups.
        narrow: bool,
        crowded: bool,
        /// Times its room is mapped.
        maps: u64,
        /// The slots the K/V holds after the call beside those before it.
        slots: std::cmp::Ordering,
    }

    /// The card's free bytes taken until the driver refuses a page more. What it gives
    /// says so and not its reading, which counts bytes no allocation gets and can leave out
    /// some that one does.
    ///
    /// # Errors
    ///
    /// The premise by name, where bytes come free as fast as they are taken.
    fn fill_card(m: &Deepseek41Model) -> Result<Vec<DeviceBuffer<u8>>, GateError> {
        const FILLS: usize = 4;
        let gpu = m.gpu();
        let take = |bytes: usize| -> Result<Option<DeviceBuffer<u8>>, GateError> {
            match DeviceBuffer::<u8>::zeroed(gpu.stream(), bytes) {
                Ok(b) => Ok(Some(b)),
                Err(cuda_core::DriverError(
                    cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY,
                )) => Ok(None),
                Err(e) => Err(e.into()),
            }
        };
        gpu.settle_frees()?;
        let (free, _) = gpu.mem_info()?;
        let mut ballast = Vec::new();
        for fill in 1..=FILLS {
            for chunk in [1 << 30, 64 << 20, GROW_PAGE] {
                while let Some(b) = take(chunk)? {
                    ballast.push(b);
                }
            }
            gpu.settle_frees()?;
            if take(GROW_PAGE)?.is_none() {
                let taken: usize = ballast.iter().map(DeviceBuffer::len).sum();
                println!(
                    "{NAME}: case bulk grow, the card filled: {free} B free by its reading, \
                     {taken} B taken in {fill} fills, a page more refused"
                );
                return Ok(ballast);
            }
            gpu.settle_frees()?;
        }
        Err(format!(
            "{NAME}: bulk grow: premise not met: the card gives a page more after each of {FILLS} \
             fills: something outside this load gives memory back"
        )
        .into())
    }

    /// The growing K/V's clause (module doc), under a K/V floor and the lever
    /// unset or `named`: one call of [`unset_from`] ids, or of [`P_MAX`], in two slots, over the
    /// experts' slots as they come and go.
    fn bulk_grow_cases(
        s: &mut Session<Body>,
        hp: &Hparams,
        window: usize,
        (owner, rule): (usize, CaseBand),
        named: bool,
    ) -> Result<bool, GateError> {
        use std::cmp::Ordering::{Equal, Greater};
        let path = crate::ds41_tier::model_path()?;
        let file = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let p = if named { P_MAX } else { unset_from()? };
        let ids = corpus("prose", p + 1)?;
        let oracle = oracle(s.model_mut(), &ids, p + 1, &[p])?;
        let rows = |m: &Deepseek41Model| -> Result<Option<usize>, GateError> {
            Ok(m.body(NAME)?.bulk_rows_now()?)
        };
        let gone = |m: &Deepseek41Model| -> Result<usize, GateError> {
            Ok(m.body(NAME)?.withdrawn_slots())
        };
        let call = |s: &mut Session<Body>, what: &str, want: &Grow| -> Result<bool, GateError> {
            let t = Instant::now();
            let m = s.model_mut();
            m.body_parts(NAME)?.2.take_bulk_stats();
            let before = gone(m)?;
            let case = run_case(m, hp, &ids, &[p], window)?;
            let after = gone(m)?;
            let body = m.body_parts(NAME)?.2;
            if let Some(why) = body.take_bulk_refusal() {
                return Err(format!("{NAME}: bulk grow {what}: the pass went off: {why}").into());
            }
            let l = body
                .take_bulk_stats()
                .ok_or_else(|| format!("{NAME}: bulk grow: the body holds no pass"))?
                .loans;
            let ran = l.passes == want.passes
                && l.calls == u64::from(want.passes > 0)
                && l.rows == want.rows
                && l.narrow == u64::from(want.narrow)
                && l.crowded == u64::from(want.crowded)
                && l.maps == want.maps
                && (l.lent > 0) == (want.passes > 0)
                && after.cmp(&before) == want.slots;
            println!(
                "{NAME}: case bulk grow, {what}: {} passes of up to {} rows (want {} of {}), narrow \
                 {} (want {}), crowded {} (want {}), {} slots lent, the room mapped {} times (want \
                 {}) in {} us, pinned memory made in {} us; slots the K/V holds {before} then \
                 {after} (want {:?}): {}",
                l.passes,
                l.rows,
                want.passes,
                want.rows,
                l.narrow,
                u64::from(want.narrow),
                l.crowded,
                u64::from(want.crowded),
                l.lent,
                l.maps,
                want.maps,
                l.map_us,
                l.ready_us,
                want.slots,
                verdict(ran)
            );
            let hold = live_slots_hold(m, &file, &format!("bulk grow, {what}"))?;
            let near = compare(
                &format!("bulk grow, {what}"),
                &case,
                &oracle[&p],
                t,
                owner,
                p,
                rule,
            );
            Ok(ran & hold & near)
        };
        let whole = Grow {
            passes: 1,
            rows: p as u64,
            narrow: false,
            crowded: false,
            maps: 1,
            slots: Equal,
        };
        let body = s.model_mut().body_parts(NAME)?.2;
        let (made, _) = body.bulk_host_bytes().unwrap_or_default();
        let yields = body.host_grow_stats().is_some();
        let pinned = (made > 0) == (named || !yields);
        println!(
            "{NAME}: case bulk grow, the load: {made} B of the pass's pinned memory made, host \
             experts to yield to it: {yields}: {}",
            verdict(pinned)
        );
        s.add_slots(GROW_SLOTS.get())?;
        s.model_mut().reset()?;
        let mut ok = pinned & call(s, "slot 0, on the load's slots", &whole)?;
        // The card's free bytes taken right before the call: slot 1's first call takes the experts' for its positions, inside the call.
        s.select_slot(1)?;
        let ballast = fill_card(s.model_mut())?;
        let host = bloomery_gpu::host_backed();
        ok &= call(
            s,
            "slot 1, whose K/V takes slots first",
            &Grow {
                slots: Greater,
                ..whole
            },
        )?;
        // More than a page of new ones, no slot and no host page for them: the card
        // gave bytes it had not at the ballast, so the call never met what the clause asks.
        if gone(s.model_mut())? == 0 && bloomery_gpu::host_backed() == host {
            return Err(format!(
                "{NAME}: bulk grow: premise not met: the card refused a page behind the \
                 ballast and gave slot 1's K/V its pages all the same, so it took no slot; \
                 something outside this load gives memory back. Run it again on a card at rest"
            )
            .into());
        }
        // The step behind slot 1's call wrote position `p`, the first of new pages
        // (1,024 B a position of the ratio-1 stream, 512 of a ratio-2 one), and took
        // the mapping down with the slots it took; slot 0's pages are there since its
        // first call.
        s.select_slot(0)?;
        for (what, maps) in [
            ("again, on fewer slots", 1),
            ("once more, nothing moved", 0),
        ] {
            s.model_mut().reset()?;
            ok &= call(s, &format!("slot 0 {what}"), &Grow { maps, ..whole })?;
        }
        // Fewer slots still, as a longer K/V leaves them: a pass of half the ids,
        // which a named lever's least is, then none.
        let half = Grow {
            passes: 2,
            rows: BULK_LEAST as u64,
            narrow: true,
            ..whole
        };
        let none = Grow {
            passes: 0,
            rows: 0,
            crowded: true,
            maps: 0,
            ..whole
        };
        let fewer = [
            (Some(BULK_LEAST), "a pass of half the ids", half),
            (None, "no pass", none),
        ];
        for (left, what, want) in fewer.into_iter().skip(usize::from(!named)) {
            s.model_mut().reset()?;
            let m = s.model_mut();
            while rows(m)? != left {
                if rows(m)?.is_none() {
                    return Err(format!("{NAME}: bulk grow: no slot count holds {what}").into());
                }
                // Any byte is one slot a layer.
                m.body_parts(NAME)?.2.free_expert_bytes(1)?;
            }
            ok &= call(s, &format!("slot 0, slots left for {what}"), &want)?;
        }
        // The slots back at a reset, and a call over all of them again.
        drop(ballast);
        s.model_mut().gpu().settle_frees()?;
        s.model_mut()
            .body_parts(NAME)?
            .2
            .set_kv_giveback(bloomery_gpu::KvGiveback::Reset)?;
        let give_back = |s: &mut Session<Body>| -> Result<bool, GateError> {
            let held = gone(s.model_mut())?;
            for slot in [1, 0] {
                s.select_slot(slot)?;
                s.model_mut().reset()?;
            }
            let left = gone(s.model_mut())?;
            let ok = held > 0 && left == 0;
            println!(
                "{NAME}: case bulk grow, a reset: slots the K/V holds {held} then {left} (want 0): \
                 {}",
                verdict(ok)
            );
            Ok(ok)
        };
        ok &= give_back(s)?;
        ok &= call(s, "slot 0, after the reset gave the slots back", &whole)?;
        // The same with a mapping standing: made over one slot a layer fewer, which the
        // reset gives back under it, so the next call maps the slots there are again.
        s.model_mut().reset()?;
        s.model_mut().body_parts(NAME)?.2.free_expert_bytes(1)?;
        ok &= call(s, "slot 0, one slot a layer fewer", &whole)?;
        ok &= give_back(s)?;
        ok &= call(s, "slot 0, the slot back under a standing room", &whole)?;
        // The prompts around the fewest ids the pass takes. A session steps a prompt's
        // last id by itself, so each call carries one fewer.
        let least = if named { BULK_LEAST } else { p };
        for prompt in [least - 1, least, least + 1] {
            s.model_mut().reset()?;
            let m = s.model_mut();
            m.body_parts(NAME)?.2.take_bulk_stats();
            prompt_pass(m, |m| body::prefill(m, &ids[..prompt - 1]))?;
            let l = m
                .body_parts(NAME)?
                .2
                .take_bulk_stats()
                .ok_or_else(|| format!("{NAME}: bulk grow: the body holds no pass"))?
                .loans;
            let bulk = u64::from(prompt >= least);
            let ran = (l.calls, l.short) == (bulk, 1 - bulk);
            println!(
                "{NAME}: case bulk grow, a prompt of {prompt} ids, its call of {}: {} calls in bulk \
                 (want {bulk}), {} in the default groups for too few ids (want {}): {}",
                prompt - 1,
                l.calls,
                l.short,
                1 - bulk,
                verdict(ran)
            );
            ok &= ran;
        }
        Ok(ok)
    }

    /// `cfg` at the host room [`bulk_yield_cases`] loads under: what the plan needs with
    /// every host expert resident, less its growth from the floor to the cap (or half the
    /// experts, where they are fewer), so the static split pages that much at the cap and the
    /// load keeps it as yields.
    fn yield_room(
        cfg: body::OpenCfg,
        inputs: &mut PlanInputs,
        machine: &Machine,
    ) -> Result<body::OpenCfg, GateError> {
        let ample = cfg.clone().with_host_room(1 << 45);
        ample.state_room(inputs);
        ample.page_inputs(inputs, machine)?;
        let plan = inputs.plan(machine, workstation::CTX_MAX, &cfg.place)?;
        let need = workstation::HostNeed::of(&plan, 0).bytes();
        let grow = plan.host.grow.grow_bytes.min(plan.host.expert_bytes / 2);
        println!(
            "{NAME}: the host room of --bulk-yield: {need} B hold the plan at the cap, {} of them \
             a pass's host half; {grow} B fewer are stated",
            plan.host.prompt_bytes
        );
        Ok(cfg.with_host_room(need.saturating_sub(grow)))
    }

    /// The host half's clause (module doc), on a load whose plan holds `grow`.
    fn bulk_yield_cases(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        window: usize,
        (owner, rule): (usize, CaseBand),
        grow: &HostGrow,
    ) -> Result<bool, GateError> {
        let path = crate::ds41_tier::model_path()?;
        let file = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let p = unset_from()?;
        let ids = corpus("prose", p + 1)?;
        let oracle = oracle(m, &ids, p + 1, &[p])?;
        m.reset()?;
        let what = "bulk yield, a pass's host half";
        // The host bytes the plan and the yields done so far hold.
        let holds = |m: &Deepseek41Model| -> Result<u64, GateError> {
            let done = m.body(NAME)?.host_grow_stats().map_or(0, |s| s.bytes);
            Ok((grow.floor_bytes + grow.grow_bytes + done).saturating_sub(grow.yield_bytes))
        };
        let t = Instant::now();
        let before = holds(m)?;
        m.body_parts(NAME)?.2.take_bulk_stats();
        let case = run_case(m, hp, &ids, &[p], window)?;
        let after = holds(m)?;
        let kv = bloomery_gpu::host_backed();
        let body = m.body_parts(NAME)?.2;
        if let Some(why) = body.take_bulk_refusal() {
            return Err(format!("{NAME}: case {what}: the pass went off: {why}").into());
        }
        let passes = body.take_bulk_stats().map_or(0, |r| r.loans.passes);
        let (made, counted) = body.bulk_host_bytes().unwrap_or_default();
        let counted = counted.unwrap_or(0);
        let ran = passes == 1
            && made > 0
            && made <= counted
            && kv + made > before
            && kv + made <= after.max(grow.floor_bytes);
        println!(
            "{NAME}: case {what}: {passes} passes (want 1), {made} B made beside {kv} B of K/V, the \
             plan counts {counted}; the plan and the yields done held {before} B before the call \
             and hold {after} after ({} B to yield in all): {}",
            grow.yield_bytes,
            verdict(ran)
        );
        let mut ok = ran & live_slots_hold(m, &file, what)?;
        ok &= compare(what, &case, &oracle[&p], t, owner, p, rule);

        let what = "bulk yield, a pass the plan does not count";
        m.reset()?;
        let t = Instant::now();
        m.body_parts(NAME)?.2.count_no_bulk_host();
        let case = run_case(m, hp, &ids, &[p], window)?;
        let body = m.body_parts(NAME)?.2;
        let why = body.take_bulk_refusal();
        let named = why
            .as_ref()
            .is_some_and(|w| w.contains("the plan counts 0"));
        let off = named && body.take_bulk_stats().is_none();
        println!(
            "{NAME}: case {what}: the pass off by {why:?} (want the plan's count named): {}",
            verdict(off)
        );
        ok &= off & compare(what, &case, &oracle[&p], t, owner, p, rule);
        Ok(ok)
    }

    /// A sub-layer whose move of the streams a bulk call is held to: the seam
    /// before it, its own, the bound of the distance, and how many of a batch's
    /// positions may pass it.
    struct SubLayer {
        before: SeamKey,
        after: SeamKey,
        bound: f64,
        allowed: fn(usize) -> usize,
    }

    /// The sub-layers [`bulk_seam_case`] judges, each the first of its kind: the
    /// routed experts of the first layer that has some, where the streams are
    /// nearest the plain calls'; and the attentions past layer 0, whose streams
    /// before no seam shows, of a layer that attends in one launch in a bulk
    /// pass or chunk by chunk (`LayerKind::one_launch`), over a compressed
    /// stream or the window alone. Behind the attentions, every engram past
    /// layer 0.
    fn bulk_sub_layers(hp: &Hparams) -> Result<(SubLayer, Vec<SubLayer>), GateError> {
        use body::BatchSeamKind::{Attn, Engram, Ffn};
        let routed = hp.layers.iter().position(|k| k.routed);
        let routed = routed.ok_or_else(|| format!("{NAME}: bulk seams: no routed layer"))?;
        let experts = SubLayer {
            before: (Attn, routed),
            after: (Ffn, routed),
            bound: FFN_MOVE,
            allowed: seam_step_tokens,
        };
        let kind = |k: &LayerKind| (k.one_launch(), k.compressed());
        let first = |l: usize| {
            let at = hp.layers[1..]
                .iter()
                .position(|k| kind(k) == kind(&hp.layers[l]));
            at == Some(l - 1)
        };
        let mut fronts: Vec<SubLayer> = (1..hp.layers.len())
            .filter(|&l| first(l))
            .map(|l| SubLayer {
                before: match hp.layers[l].engram {
                    Some(_) => (Engram, l),
                    None => (Ffn, l - 1),
                },
                after: (Attn, l),
                bound: ATTN_MOVE,
                allowed: |_| 0,
            })
            .collect();
        let by_chunk = |s: &SubLayer| !hp.layers[s.after.1].one_launch();
        if !(fronts.iter().any(by_chunk) && !fronts.iter().all(by_chunk)) {
            return Err(format!(
                "{NAME}: bulk seams: past layer 0 every layer attends by chunk, or none does"
            )
            .into());
        }
        let sites = (1..hp.layers.len()).filter(|&l| hp.layers[l].engram.is_some());
        fronts.extend(sites.map(|l| SubLayer {
            before: (Ffn, l - 1),
            after: (Engram, l),
            bound: ATTN_MOVE,
            allowed: |_| 0,
        }));
        Ok((experts, fronts))
    }

    /// The engrams of `subs` in a bulk call that reads their rows beside its
    /// layers against one whose images carry them: the same rows through the
    /// same launches, so the same bits. What it does not catch: rows that are
    /// wrong in the ids both paths hash, which the plain calls' seams hold.
    fn rows_beside(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        (ids, width): (&[u32], usize),
        subs: &[SubLayer],
    ) -> Result<bool, GateError> {
        let engram = |s: &&SubLayer| s.after.0 == body::BatchSeamKind::Engram;
        let subs: Vec<SubLayer> = subs
            .iter()
            .filter(engram)
            .map(|s| SubLayer { ..*s })
            .collect();
        let table = hp.rows.engram;
        let can = m.body_parts(NAME)?.2.set_rows_ahead(true);
        if subs.is_empty() || (!can && table != Some(GgmlType::Q8_0)) {
            println!(
                "{NAME}: case bulk seams: {} engrams, tables {table:?}: their rows are read \
                 before the pass",
                subs.len()
            );
            return Ok(true);
        }
        let mut run = |on: bool| -> Result<_, GateError> {
            m.body_parts(NAME)?.2.set_rows_ahead(on);
            m.body_parts(NAME)?.2.take_bulk_stats();
            let moves = stream_moves(m, (ids, width), &[ids.len()], &subs)?;
            let st = m.body_parts(NAME)?.2.take_bulk_stats();
            Ok((moves, st.map_or(0, |s| s.row_reads)))
        };
        let (images, none) = run(false)?;
        let (beside, reads) = run(true)?;
        let mut ok = can && none == 0 && reads > 0;
        for ((sub, a), b) in subs.iter().zip(&images).zip(&beside) {
            let apart = a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits());
            let apart = apart.count();
            ok &= apart == 0;
            println!(
                "{NAME}: case bulk seams: the engram of layer {}: {apart} of {} values apart from \
                 the images' (want 0)",
                sub.after.1,
                a.len()
            );
        }
        println!(
            "{NAME}: case bulk seams: the engram rows beside the layers: {reads} reads (want \
             some), {none} with them in the images (want 0): {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// Calls of `parts` positions over `ids` from a reset: how each of `subs`
    /// moved each position's streams, `width` values a position. A position a
    /// seam did not show once is an error.
    fn stream_moves(
        m: &mut Deepseek41Model,
        (ids, width): (&[u32], usize),
        parts: &[usize],
        subs: &[SubLayer],
    ) -> Result<Vec<Vec<f32>>, GateError> {
        let mut moves = vec![vec![0.0f32; ids.len() * width]; subs.len()];
        let mut seen = vec![[0usize; 2]; subs.len()];
        let mut host: Vec<f32> = Vec::new();
        let mut at = 0;
        m.reset()?;
        for &n in parts {
            prompt_pass(m, |m| {
                body::prefill_observed(m, &ids[at..at + n], &mut |gpu, seam| {
                    let key = (seam.kind, seam.layer);
                    for (i, sub) in subs.iter().enumerate() {
                        let after = key == sub.after;
                        if seam.tokens == 0 || !(after || key == sub.before) {
                            continue;
                        }
                        let stream = gpu.stream();
                        stream.synchronize()?;
                        host.resize(seam.tokens * width, 0.0);
                        span(NAME, seam.streams, seam.at * width, host.len())?
                            .copy_to_host(stream, &mut host)?;
                        let to = &mut moves[i][seam.first as usize * width..][..host.len()];
                        for (to, &x) in to.iter_mut().zip(&host) {
                            *to = if after { x - *to } else { x };
                        }
                        seen[i][usize::from(after)] += seam.tokens;
                    }
                    Ok(())
                })
            })?;
            at += n;
        }
        if at != ids.len() || seen.iter().any(|s| *s != [ids.len(); 2]) {
            return Err(format!(
                "{NAME}: bulk seams: calls of {parts:?} showed {seen:?} positions before and \
                 after each sub-layer, want {} of each",
                ids.len()
            )
            .into());
        }
        Ok(moves)
    }

    /// One line of [`bulk_seam_case`]: how far `got` moved each position's
    /// streams at `sub` from where `want` did, both [`stream_moves`] of
    /// `width` values a position, and whether every batch holds the bound. The
    /// batch with the most positions over it stands for the rest, those
    /// positions named.
    fn moves_within(
        what: &str,
        sub: &SubLayer,
        (got, want): (&[f32], &[f32]),
        width: usize,
    ) -> Result<bool, GateError> {
        let mut far = row_distances(got, want, width);
        let batches = body::batches(0, far.len());
        let held: Vec<RowsVerdict> = batches
            .iter()
            .map(|b| rows_within(&far[b.clone()], sub.bound, (sub.allowed)(b.len()), CHUNK))
            .collect();
        let whole: usize = held.iter().map(|v| v.whole).sum();
        let (at, &RowsVerdict { over, .. }) =
            held.iter()
                .enumerate()
                .max_by_key(|(_, v)| v.over)
                .ok_or_else(|| format!("{NAME}: bulk seams: a call of no batch"))?;
        let batch = batches[at].clone();
        let apart: Vec<usize> = batch.clone().filter(|&p| far[p] > sub.bound).collect();
        let red = held.iter().filter(|v| !v.ok).count();
        far.sort_unstable_by(f64::total_cmp);
        let (kind, layer) = sub.after;
        println!(
            "{NAME}: case bulk seams: {kind:?} layer {layer}, {what}: {over} of {} positions of \
             batch {batch:?} over {:.2} of the move (at most {}), the most of {} batches ({red} \
             red); {whole} whole chunks over it (at most 0); median {:.2e}, largest {:.2e}; at {}",
            batch.len(),
            sub.bound,
            (sub.allowed)(batch.len()),
            batches.len(),
            far[far.len() / 2],
            far[far.len() - 1],
            runs_of(&apart)
        );
        Ok(red == 0)
    }

    /// The first case of a bulk load (module doc), by how a sub-layer moves
    /// each position's streams. The logits' band cannot stand for it: the
    /// fixture's logits are flat, and a sub-layer that reads other tokens' rows
    /// stays inside it.
    ///
    /// The routed experts of a bulk call against plain calls of the same ids;
    /// the call is long enough that a lever of more than [`BULK_WIDE`] rows
    /// joins a layer in two chunks. With `live`, the live slots read back before
    /// anything runs on them. Without it, the attention of each kind and the
    /// engrams, in a bulk call whose batch-wide projections run at that layer
    /// alone against one that runs them at none: the layers before it are one
    /// path's, so the streams it reads are the same bits ([`ATTN_MOVE`]). And
    /// the engrams' rows, read beside the layers against read into the images
    /// before them: one bit of a stream apart is red ([`rows_beside`]). A
    /// residency machine moves experts between two calls, so a load that runs
    /// one is not asked.
    ///
    /// What it does not catch: damage to the experts' rows that reaches under an
    /// eighth of every batch and no whole chunk — one copy of a cold expert with
    /// other bytes, say, some 1.6 % of the positions. With `live` the slots read
    /// back name such an expert in a slot the call lent; a segment's copies, and
    /// all of a load without the machine, have no such reading.
    fn bulk_seam_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        live: Option<&Split>,
        bulk: usize,
    ) -> Result<bool, GateError> {
        let t = Instant::now();
        let (p, two) = if bulk > BULK_WIDE {
            (BULK_WIDE + body::T_MAX, true)
        } else {
            (P_MAX, false)
        };
        let (ids, width) = (corpus("prose", p)?, HC_STREAMS * hp.n_embd);
        let (experts, fronts) = bulk_sub_layers(hp)?;
        let experts = [experts];
        let parts: Vec<usize> = (0..p)
            .step_by(PLAIN_PART)
            .map(|at| PLAIN_PART.min(p - at))
            .collect();
        let plain = stream_moves(m, (&ids, width), &parts, &experts)?;
        let taken = |m: &mut Deepseek41Model| -> Result<_, GateError> {
            let st = m.body_parts(NAME)?.2.take_bulk_stats();
            Ok(st.ok_or_else(|| format!("{NAME}: the lever is set and the body holds no pass"))?)
        };
        let before = taken(m)?.loans.calls;
        let moved = stream_moves(m, (&ids, width), &[p], &experts)?;
        let st = taken(m)?;
        let passes = body::batches(0, p).len().div_ceil(bulk / body::T_MAX) as u64;
        let later = st.share.later;
        let ran =
            before == 0 && st.loans.calls == 1 && st.loans.passes == passes && two == (later > 0);
        // The pass asks for its layers' pages a layer's time before it copies them. A hint is the
        // drive's to take: that each was made of pages of the file, not that it came in time.
        let ahead = st.lane.ahead;
        let asked = ahead.failed == 0 && ahead.queued + ahead.resident > 0;
        println!(
            "{NAME}: case bulk seams P={p}: {} (want pages looked at, none failed): {}",
            st.lane,
            verdict(asked)
        );
        println!(
            "{NAME}: case bulk seams P={p}: {before} of {} plain calls in bulk (want 0), then {} \
             call of {} passes (want 1 of {passes}); the host summed {later} chunks past a \
             layer's first (want {}): {}",
            parts.len(),
            st.loans.calls,
            st.loans.passes,
            if two { "some" } else { "none" },
            verdict(ran)
        );
        let pair = (&moved[0][..], &plain[0][..]);
        let experts = moves_within("against the plain calls", &experts[0], pair, width)?;
        println!(
            "{NAME}: case bulk seams P={p}: the experts: {}",
            verdict(experts)
        );
        let mut ok = ran & asked & experts;
        if let Some(file) = live {
            ok &= live_slots_hold(m, file, "bulk seams, before a step")?;
        } else {
            let mut wide_at = |layers: Range<usize>, subs: &[SubLayer]| -> Result<_, GateError> {
                let set = m.body_parts(NAME)?.2.set_bulk_wide(layers);
                Ok((set, stream_moves(m, (&ids, width), &[p], subs)?))
            };
            let (mut set, by_chunk) = wide_at(0..0, &fronts)?;
            let mut held = true;
            for (sub, none) in fronts.iter().zip(&by_chunk) {
                let layer = sub.after.1;
                let (_, alone) = wide_at(layer..layer + 1, std::slice::from_ref(sub))?;
                // Not one bit apart, the two calls ran one path.
                if alone[0] == *none {
                    let kind = sub.after.0;
                    println!("{NAME}: case bulk seams: {kind:?} layer {layer} ran one path");
                    set = false;
                }
                let what = "batch-wide there alone, against nowhere";
                held &= moves_within(what, sub, (&alone[0], none), width)?;
            }
            m.body_parts(NAME)?.2.set_bulk_wide(0..usize::MAX);
            println!(
                "{NAME}: case bulk seams P={p}: the attention and engram: {}; two paths {}",
                verdict(set & held),
                verdict(set)
            );
            ok &= set & held & rows_beside(m, hp, (&ids, width), &fronts)?;
        }
        println!(
            "{NAME}: case bulk seams P={p}: {:.1} s: {}",
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// Every card slot the residency ledger calls live, read back behind the
    /// engine stream: its gate, up and down are its expert's bytes in `file`.
    /// A slot a flip is landing in is not read; its copy may still run.
    fn live_slots_hold(
        m: &mut Deepseek41Model,
        file: &Split,
        what: &str,
    ) -> Result<bool, GateError> {
        let (gpu, w, b) = m.body_parts(NAME)?;
        let stream = gpu.stream();
        stream.synchronize()?;
        let ledger = b
            .hybrid()
            .swap()
            .ok_or_else(|| format!("{NAME}: live slots: the load runs no residency machine"))?
            .ledger();
        let (mut slots, mut bad) = (0usize, Vec::new());
        let mut got: Vec<u32> = Vec::new();
        for l in b.layers() {
            let (Some(row), Some(s)) = (ledger.row(l), CardStacks::of(w, l)?) else {
                continue;
            };
            let live: Vec<(usize, usize)> = row
                .iter()
                .enumerate()
                .filter_map(|(s, st)| match st {
                    SlotState::Live(e) => Some((s, *e as usize)),
                    _ => None,
                })
                .collect();
            slots += live.len();
            for (name, stack) in routed_stacks(l).iter().zip([s.gate, s.up, s.down]) {
                let whole = file.data(name)?;
                let per = whole.len() / N_EXPERT;
                let words = per / 4;
                if per * N_EXPERT != whole.len() || words * 4 != per {
                    return Err(format!(
                        "{NAME}: live slots: {name} is {} bytes, not whole words of {N_EXPERT} \
                         experts",
                        whole.len()
                    )
                    .into());
                }
                got.resize(words, 0);
                for &(slot, e) in &live {
                    Window::<u32>::of(stack.buf(), slot * per, words)?
                        .copy_to_host(stream, &mut got)?;
                    let (want, _) = whole[e * per..][..per].as_chunks::<4>();
                    let same = want.iter().zip(&got).all(|(f, g)| *f == g.to_le_bytes());
                    if !same {
                        bad.push(format!("{name} slot {slot} expert {e}"));
                    }
                }
            }
        }
        let ok = slots > 0 && bad.is_empty();
        println!(
            "{NAME}: case {what}: {slots} live card slots read back, {} parts not their experts' \
             bytes{}{}: {}",
            bad.len(),
            if bad.is_empty() { "" } else { ": " },
            bad.iter()
                .take(6)
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", "),
            verdict(ok)
        );
        Ok(ok)
    }

    /// A bulk call that borrows a slot a residency flip is still landing in:
    /// [`LANDING_STEPS`] steps and a call over the next of `ids`, again from a
    /// reset, which leaves the machine's flips alone, until the call's count
    /// names such a slot; then the steps every flip in flight lands in, the
    /// last of `ids`, and the live slots read back. A step over a slot the way
    /// back left wrong may fault first: that is the case's failure too.
    fn bulk_landing_case(
        m: &mut Deepseek41Model,
        file: &Split,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        let (before, rest) = ids.split_at(LANDING_STEPS);
        let (call, after) = rest.split_at(rest.len() - LIVE_DELAY as usize);
        let (mut calls, mut landing) = (0, 0);
        while landing == 0 && calls < LANDING_TRIES {
            m.reset()?;
            for &id in before {
                m.step(&[id])?;
            }
            m.body_parts(NAME)?.2.take_bulk_stats();
            prompt_pass(m, |m| body::prefill(m, call))?;
            let st = m.body_parts(NAME)?.2.take_bulk_stats();
            landing = st.map_or(0, |s| s.loans.landing);
            calls += 1;
        }
        let ran = after.iter().try_for_each(|&id| m.step(&[id]).map(|_| ()));
        println!(
            "{NAME}: case bulk landing P={}: call {calls} of at most {LANDING_TRIES} borrowed \
             {landing} slots a flip was landing in {} | the {} steps it lands in {}{}",
            call.len(),
            verdict(landing > 0),
            after.len(),
            match &ran {
                Ok(()) => String::new(),
                Err(e) => format!("{e} "),
            },
            verdict(ran.is_ok()),
        );
        let hold = live_slots_hold(m, file, "bulk landing")?;
        Ok(landing > 0 && ran.is_ok() && hold)
    }

    /// How [`bulk_error_case`]'s call fails without a fault of its own.
    #[derive(Clone, Copy)]
    enum Fails {
        /// The observer returns an error at the layer's attention seam.
        Observer(usize),
        /// The lane's next copy, its failure recorded when its thread gets to it.
        FirstCopy,
        /// Every copy of the first layer from this one on that has some, the
        /// failure recorded behind the last of them.
        Layer(usize),
    }

    /// A call that fails inside a pass with no fault raised: [`BULK_SPLIT`]'s
    /// first call, then its second failing each way of [`Fails`]. The error
    /// comes back by its own name, no split read a pick that a failed copy's bytes
    /// chose, the model is not poisoned and stands where the call found it; under a residency machine every live slot holds
    /// its expert's bytes of `live`; and with no reset the same call again, and
    /// the step after it, are the steps' in the band.
    fn bulk_error_case(
        m: &mut Deepseek41Model,
        live: Option<&Split>,
        ids: &[u32],
        want: &Snap,
        rule: CaseBand,
    ) -> Result<bool, GateError> {
        let (a, b) = BULK_SPLIT;
        let middle = {
            let layers = m.body(NAME)?.layers();
            layers.start + layers.len() / 2
        };
        let next = want
            .next
            .as_deref()
            .ok_or_else(|| format!("{NAME}: the oracle holds no logits past {}", a + b))?;
        const PLANTED: &str = "an observer that takes the seam (the error case's planted error)";
        let mut fails = vec![Fails::Observer(middle), Fails::FirstCopy];
        let layers = m.body(NAME)?.layers();
        fails.push(Fails::Layer(layers.start));
        // The late layers' few rows leave a load with nothing lent no copy there.
        if live.is_some() {
            fails.push(Fails::Layer(layers.end - 1));
        }
        let mut ok = true;
        for fail in fails {
            let t = Instant::now();
            m.reset()?;
            prompt_pass(m, |m| body::prefill(m, &ids[..a]))?;
            let from = seats(m)?;
            let body = m.body_parts(NAME)?.2;
            body.take_bulk_stats();
            let (planted, held) = match fail {
                Fails::Observer(_) => (true, None),
                Fails::FirstCopy => (body.fail_next_bulk_copy(), None),
                Fails::Layer(from) => {
                    let held = body.hold_bulk_failures(from);
                    (held.is_some(), held)
                }
            };
            let mut released = false;
            let failed = prompt_pass(m, |m| {
                body::prefill_observed(m, &ids[a..a + b], &mut |_, seam| {
                    let at = (seam.kind, seam.layer);
                    if matches!(fail, Fails::Observer(l) if at == (body::BatchSeamKind::Attn, l)) {
                        return Err(GpuError::State {
                            what: NAME,
                            missing: PLANTED,
                        });
                    }
                    // The first join of the layer follows its last copy.
                    if let Some(held) = &held
                        && !released
                        && seam.kind == body::BatchSeamKind::Ffn
                        && held.layer() == Some(seam.layer)
                    {
                        held.release();
                        released = true;
                    }
                    Ok(())
                })
            });
            let st = m.body_parts(NAME)?.2.take_bulk_stats().unwrap_or_default();
            // The splits read the picks of the layers up to the failed one's, a
            // chunk each, and none its bytes chose.
            let read = match fail {
                Fails::Layer(from) if from == layers.start => Some(1),
                Fails::Layer(_) => Some(st.share.layers),
                _ => None,
            };
            let opened = st.loans.calls == 1
                && released == held.is_some()
                && read.is_none_or(|n| n > 0 && n == st.share.read);
            let named = planted
                && match (&failed, fail) {
                    (Err(GpuError::State { what, missing }), Fails::Observer(_)) => {
                        *what == NAME && *missing == PLANTED
                    }
                    (
                        Err(GpuError::Protocol { what, detail }),
                        Fails::FirstCopy | Fails::Layer(_),
                    ) => *what == "BulkLane" && detail.contains("planted failure"),
                    _ => false,
                };
            let poisoned = m.poisoned().is_some();
            let (pos, len) = (m.pos() as usize, m.body(NAME)?.history().len());
            let back = !poisoned && pos == a && len == a;
            let now = seats(m)?;
            let gone = from.keys().filter(|e| !now.contains_key(e)).count();
            let stood = gone == 0 && now.len() == from.len();
            println!(
                "{NAME}: case bulk error {a}+{b}: {} in the second call: {} {} | in a bulk call, \
                 the picks of {} chunks read (want {}) {} | not poisoned, at {pos} with {len} \
                 tokens {} | {gone} of the {} card experts gone, {} there {}",
                match fail {
                    Fails::Observer(l) => format!("an error at layer {l}'s attention seam"),
                    Fails::FirstCopy => "the pass's first copy fails".to_string(),
                    Fails::Layer(l) =>
                        format!("layer {l}'s copies fail once the last of them is queued"),
                },
                match &failed {
                    Ok(tok) => format!("no error (token {tok})"),
                    Err(e) => e.to_string(),
                },
                verdict(named),
                st.share.read,
                read.map_or("any".to_string(), |n| n.to_string()),
                verdict(opened),
                verdict(back),
                from.len(),
                now.len(),
                verdict(stood),
            );
            ok &= named & opened & back & stood;
            if poisoned {
                continue;
            }
            if let Some(file) = live {
                ok &= live_slots_hold(m, file, "bulk after the error")?;
            }
            let mut band = LogitsBand::new();
            let at = m.pos() as usize;
            prompt_pass(m, |m| body::prefill(m, &ids[at..a + b]))?;
            band.add_at(&bits(&m.logits()?), &want.logits, rule.rest);
            m.step(&[ids[a + b]])?;
            band.add_at(&bits(&m.logits()?), next, rule.rest);
            println!(
                "{NAME}: case bulk error {a}+{b}: the call again from {at}: logits within the band \
                 (clear top-1 {} of {}, max |Δlogit| {:.3e}, rms {:.3e}) | {:.1} s: {}",
                band.disagree,
                band.clear,
                band.max,
                band.rms(),
                t.elapsed().as_secs_f64(),
                verdict(rule.ok(&band)),
            );
            ok &= rule.ok(&band);
        }
        Ok(ok)
    }

    /// A give-back with a copy that fails: a call of `ids` but the last whose lent
    /// slots were filled leaves the next step running; the same call with the
    /// failure planted in the lane returns it and says what it leaves, and from
    /// then on a step and a call are refused by name, after a reset as before it.
    /// The model runs nothing after this case.
    fn bulk_owed_case(m: &mut Deepseek41Model, ids: &[u32]) -> Result<bool, GateError> {
        let refused = |r: Result<(), GpuError>| match r {
            Err(GpuError::State { what, missing }) => {
                what == PREFILL_BULK && missing.contains("restart it")
            }
            _ => false,
        };
        let (last, ids) = ids
            .split_last()
            .ok_or_else(|| format!("{NAME}: the owed case wants ids"))?;
        m.reset()?;
        prompt_pass(m, |m| body::prefill(m, ids))?;
        let filled = m.step(&[*last]).is_ok();
        m.reset()?;
        let planted = m.body_parts(NAME)?.2.fail_next_give_back();
        let failed = prompt_pass(m, |m| body::prefill(m, ids));
        let named = matches!(
            &failed,
            Err(GpuError::Shape { what, detail })
                if *what == PREFILL_BULK
                    && detail.contains("planted failure")
                    && detail.contains("restart it")
        );
        let step = refused(m.step(&[*last]).map(|_| ()));
        m.reset()?;
        let after = refused(m.step(&[ids[0]]).map(|_| ()));
        let call = refused(prompt_pass(m, |m| body::prefill(m, ids)).map(|_| ()));
        println!(
            "{NAME}: case bulk owed P={}: a step after a filled give-back runs {} | a copy of the \
             next one fails: {} {} | then a step refused {} | after a reset a step refused {}, \
             a call refused {}",
            ids.len(),
            verdict(filled),
            match &failed {
                Ok(tok) => format!("no error (token {tok:?})"),
                Err(e) => e.to_string(),
            },
            verdict(planted && named),
            verdict(step),
            verdict(after),
            verdict(call),
        );
        Ok(filled & planted & named & step & after & call)
    }

    /// A fault planted inside a pass of `ids` but the last, alone and followed
    /// by an observer's error at the next layer's attention seam: the named
    /// error at the planted layer, a poisoned model that refuses the next
    /// call, and after a reset the same call within the band — the pass gave
    /// its room back.
    fn bulk_fault_case(
        m: &mut Deepseek41Model,
        (hp, window): (&Hparams, usize),
        ids: &[u32],
        oracle: &Snap,
        (owner, rule): (usize, CaseBand),
    ) -> Result<bool, GateError> {
        let p = ids.len() - 1;
        let layer = {
            let (_, w, b) = m.body_parts(NAME)?;
            let mut held = Vec::new();
            for l in b.layers() {
                if CardStacks::of(w, l)?.is_some() {
                    held.push(l);
                }
            }
            let last = b.layers().end - 1;
            *held.get(1).filter(|&&l| l < last).ok_or_else(|| {
                format!(
                    "{NAME}: bulk fault: card experts at {held:?}, want a second layer of them \
                     before the last"
                )
            })?
        };
        let mut ok = true;
        for fail_next in [false, true] {
            let t = Instant::now();
            m.reset()?;
            let saved = poison_layers(m, hp.experts.ff, layer..layer + 1)?;
            m.body_parts(NAME)?.2.take_bulk_stats();
            let faulted = prompt_pass(m, |m| {
                body::prefill_observed(m, &ids[..p], &mut |_, seam| {
                    if fail_next
                        && seam.kind == body::BatchSeamKind::Attn
                        && seam.layer == layer + 1
                    {
                        return Err(GpuError::State {
                            what: NAME,
                            missing: "an observer that takes the seam (the fault case's planted \
                                      error)",
                        });
                    }
                    Ok(())
                })
            });
            let poisoned = m.poisoned().is_some();
            let bulk = m.body_parts(NAME)?.2.take_bulk_stats();
            let opened = bulk.is_some_and(|b| b.loans.calls == 1);
            put_back(m, &saved)?;
            let named = matches!(
                &faulted,
                Err(GpuError::Fault { fault, .. }) if fault.layer as usize == layer
            );
            let refused = matches!(body::prefill(m, &ids[..1]), Err(GpuError::Poisoned { .. }));
            println!(
                "{NAME}: case bulk fault P={p}: NaN in layer {layer}'s card experts' gate scale{}: \
                 {} {} | in a bulk call {} | poisoned {} | the next call refused {}",
                if fail_next {
                    ", then an error at the next layer's attention seam"
                } else {
                    ""
                },
                match &faulted {
                    Ok(tok) => format!("no fault (token {tok})"),
                    Err(e) => e.to_string(),
                },
                verdict(named),
                verdict(opened),
                verdict(poisoned),
                verdict(refused),
            );
            m.reset()?;
            let case = run_case(m, hp, ids, &[p], window)?;
            let after = compare("bulk after the fault", &case, oracle, t, owner, p, rule);
            ok &= named & opened & poisoned & refused & after;
        }
        Ok(ok)
    }

    /// G2b (module doc): the crossing as one batch call and as steps from
    /// the same keep point, the last logits within the band.
    fn cand_case(m: &mut Deepseek41Model, rule: CaseBand) -> Result<bool, GateError> {
        let t = Instant::now();
        let ids = corpus("prose", CAND_END)?;
        m.reset()?;
        body::prefill(m, &ids[..CAND_FIRST])?;
        let keep = m.body(NAME)?.keep_point(CAND_FIRST);
        if keep != CAND_FIRST {
            println!(
                "{NAME}: cand: keep_point({CAND_FIRST}) after a call to {CAND_FIRST} is {keep}: FAIL"
            );
            return Ok(false);
        }
        // arms[0] is the batch call's logits, arms[1] the steps'.
        let mut arms: Vec<Vec<u32>> = Vec::new();
        for batch in [true, false] {
            m.rollback(u32::try_from(CAND_FIRST)?)?;
            if batch {
                body::prefill(m, &ids[CAND_FIRST..])?;
            } else {
                for &id in &ids[CAND_FIRST..] {
                    m.step(&[id])?;
                }
            }
            arms.push(bits(&m.logits()?));
        }
        let mut band = LogitsBand::new();
        band.add_at(&arms[0], &arms[1], rule.rest);
        let ok = rule.ok(&band);
        println!(
            "{NAME}: case cand: ids {CAND_FIRST}..{CAND_END} as one batch call ({:?}) against \
             steps from the keep point {CAND_FIRST}: last logits within the band: clear top-1 {} \
             of {} (pin {}, clear = margin >= {}), max |Δlogit| {:.3e} (pin {}), rms {:.3e} (pin \
             {}) | {:.1} s: {}",
            body::batches(CAND_FIRST, CAND_END - CAND_FIRST),
            band.disagree,
            band.clear,
            rule.pins.clear,
            rule.rest,
            band.max,
            rule.pins.max,
            band.rms(),
            rule.pins.rms,
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The ring and the compressor state of every layer, as they stand.
    fn live(m: &mut Deepseek41Model) -> Result<Snap, GateError> {
        let (gpu, _, b) = m.body_parts(NAME)?;
        let stream = gpu.stream();
        let mut s = Snap::default();
        for l in b.layers() {
            let st = b
                .state_mut(l)?
                .ok_or_else(|| format!("{NAME}: no state for layer {l}"))?;
            s.ring.push(md5_of(stream, st.ring, None)?);
            s.state.push(match (st.values, st.scores) {
                (Some(v), Some(sc)) => {
                    let mut h = Md5::new();
                    h.update(&bytes_of(&tensor_host(stream, v, None)?));
                    h.update(&bytes_of(&tensor_host(stream, sc, None)?));
                    Some(h.finish())
                }
                _ => None,
            });
        }
        Ok(s)
    }

    /// The rows below position `p` every layer writes once: its compressed
    /// rows and its index keys (`⌊p / ratio⌋` rows). A layer that holds
    /// either and has no layer entry, or reads ratio 0, is an error: both
    /// would hash zero rows on each side and pass on an unwritten cache.
    fn written_rows(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        p: usize,
        s: &mut Snap,
    ) -> Result<(), GateError> {
        let (gpu, _, b) = m.body_parts(NAME)?;
        let stream = gpu.stream();
        let (mut rows, mut keys) = (Vec::new(), Vec::new());
        for l in b.layers() {
            let st = b
                .state_mut(l)?
                .ok_or_else(|| format!("{NAME}: no state for layer {l}"))?;
            let n = if st.rows.is_some() || st.keys.is_some() {
                let kind = hp.layers.get(l).ok_or_else(|| {
                    format!(
                        "{NAME}: written_rows: layer {l} holds compressed rows or index keys and \
                         has no layer entry ({} entries)",
                        hp.layers.len()
                    )
                })?;
                let ratio = usize::try_from(kind.ratio())?;
                if ratio == 0 {
                    return Err(format!(
                        "{NAME}: written_rows: layer {l} holds compressed rows or index keys and \
                         reads ratio 0"
                    )
                    .into());
                }
                p / ratio
            } else {
                0
            };
            rows.push(match st.rows {
                Some(t) if n > 0 => Some(md5_of(stream, t, Some(n))?),
                Some(_) => Some(Md5::new().finish()),
                None => None,
            });
            keys.push(match st.keys {
                Some(t) if n > 0 => Some(md5_of(stream, t, Some(n))?),
                Some(_) => Some(Md5::new().finish()),
                None => None,
            });
        }
        s.rows = rows;
        s.keys = keys;
        Ok(())
    }

    /// The clarity margin the V4.1 fixture's prompt batch is judged at against its decode steps,
    /// at every position (this gate's cases): [`HEAD_MARGIN_V41`]'s method on the fixture, whose
    /// shift is as large past the head as at it. The batch's grouped GEMM and the
    /// steps' gemv fold the gate·up in other f32 orders, and both quantize the SwiGLU product to
    /// q8_1 for the down, so a value on a code boundary flips a code and each layer's next
    /// quantization compounds it: on the fixture's flat logits (the record's median top-two gap
    /// 0.093, its widest 0.75) the gap shift's RMS is 0.244 and [`MARGIN_FLOOR`] sits at 2 σ of
    /// it. The band is [`PREFILL_PINS_V41_FIXTURE`].
    // PIN(2026-11-18): 2 × 0.6640, the largest |gap shift| over the gate's 624 per-position lines
    // of its fixture runs in the batch logs (split 700+400 and wide taps at position 1100, the base
    // fixture on sm_86; 0.5314 at P=1 position 1, istaglue on the RTX 5090), rounded up to 1.4.
    // The 5090's istaglue run flipped the top-1 at P=1 position 1 (the steps' margin 0.5408, shift
    // −0.5314 to their runner-up), red at the old floor 0.5 with every seam before layer 0's FFN on
    // the steps' bits and the catcher bit for bit; under this floor it is the re-lottery it is.
    const PREFILL_MARGIN_V41_FIXTURE: f32 = 1.4;

    /// The band the V4.1 fixture's prompt batch is held to against its decode steps (this gate's
    /// cases), with [`PREFILL_MARGIN_V41_FIXTURE`] as its clarity margin at every position: the
    /// fixture's logits are flat (the record's widest top-two gap is 0.75), so at that margin no
    /// fixture position is clear and these two pins carry the band. Twice the largest reading of
    /// each over the gate's fixture record, both fixtures and both card generations,
    /// [`bloomery_gpu_gates::logits_band::LOGITS_MAX_PIN`]'s and
    /// [`bloomery_gpu_gates::logits_band::LOGITS_RMS_PIN`]'s method on this pair.
    // PIN(2026-11-18): max 2 × 2.355 (split 700+400, istaglue on the RTX 5090) rounded up to 4.8,
    // rms 2 × 0.4119 (split 700+400, istaglue on the A6000) rounded up to 0.83, over every band
    // line of the gate's fixture runs in the batch logs (the 3090, the A6000, the RTX 5090; the
    // base fixture and istaglue). The shared pins (16, 2.5) carry the real tier's distance.
    const PREFILL_PINS_V41_FIXTURE: Pins = Pins {
        clear: LOGITS_CLEAR_PIN,
        max: 4.8,
        rms: 0.83,
    };

    /// The band a batch's logits are held to against the steps' (module doc, the cases): the
    /// clarity margin at positions 0–1 and past them, and the pins. The real tier's
    /// [`HEAD_MARGIN_V41`] at the head and [`MARGIN_FLOOR`] past it in [`Pins::SHARED`]; the
    /// fixture's [`PREFILL_MARGIN_V41_FIXTURE`] at every position in
    /// [`PREFILL_PINS_V41_FIXTURE`], its flat logits moving the gap as far past the head as at
    /// it. One choice for every case that holds a batch against the steps.
    #[derive(Clone, Copy)]
    struct CaseBand {
        head: f32,
        rest: f32,
        pins: Pins,
    }

    impl CaseBand {
        fn of(tier: tier::Tier) -> CaseBand {
            match tier {
                tier::Tier::Real => CaseBand {
                    head: HEAD_MARGIN_V41,
                    rest: MARGIN_FLOOR,
                    pins: Pins::SHARED,
                },
                tier::Tier::Fixture => CaseBand {
                    head: PREFILL_MARGIN_V41_FIXTURE,
                    rest: PREFILL_MARGIN_V41_FIXTURE,
                    pins: PREFILL_PINS_V41_FIXTURE,
                },
            }
        }

        /// The margin position `pos` is clear at.
        fn floor(self, pos: usize) -> f32 {
            if pos < 2 { self.head } else { self.rest }
        }

        /// Whether `band` sits within the pins.
        fn ok(self, band: &LogitsBand) -> bool {
            band.ok_at(self.pins)
        }
    }

    /// The case against the oracle (module doc): one line, the band's every
    /// measured value in it, and one line a compared position — the steps'
    /// top1−top2 margin there and the batch's, whose difference is the gap
    /// shift the head margin is derived from. The compared rows are the
    /// call's last logits (position `p − 1`) and the step after (position
    /// `p`), each at `rule`'s margin for its position ([`CaseBand::floor`]).
    fn compare(
        what: &str,
        case: &Case,
        want: &Snap,
        t: Instant,
        owner: usize,
        p: usize,
        rule: CaseBand,
    ) -> bool {
        let mut band = LogitsBand::new();
        let fold = |band: &mut LogitsBand, got: &[u32], want: &[u32], pos: usize| {
            let floor = rule.floor(pos);
            band.add_at(got, want, floor);
            let g: Vec<f32> = got.iter().copied().map(f32::from_bits).collect();
            let w: Vec<f32> = want.iter().copied().map(f32::from_bits).collect();
            let (gid, g1, _, g2) = kld::top2(&g);
            let (wid, w1, w2id, w2) = kld::top2(&w);
            println!(
                "{NAME}: case {what} position {pos}: the steps' top1−top2 {:.4} (top1 {wid}, top2 \
                 {w2id}), the batch's {:.4} (top1 {gid}): gap shift {:+.4}, floor {floor}",
                w1 - w2,
                g1 - g2,
                (g1 - g2) - (w1 - w2),
            );
        };
        fold(&mut band, &case.snap.logits, &want.logits, p - 1);
        match (&case.snap.next, &want.next) {
            (Some(g), Some(w)) => fold(&mut band, g, w, p),
            (None, None) => {}
            _ => band.aligned = false,
        }
        let taps = case.taps == case.taps_want;
        let claimed = case.unclaimed.is_none();
        let ok = rule.ok(&band) && taps && claimed;
        let reach = |n: &Need| n.layers.get(owner).map_or(0, |l| l.full - n.first);
        println!(
            "{NAME}: case {what}: taps {} rows from {} {} | granted cuts claimed {} | logits \
             band: clear top-1 {} of {} (pin {}, clear = margin >= {} beyond 0–1, {} at 0–1), \
             max |Δlogit| {:.3e} (pin {}), rms {:.3e} (pin {}) {} | layer {owner} block cut by \
             {:?} | {:.1} s: {}",
            case.taps.len(),
            case.taps
                .first()
                .map_or("-".to_string(), ToString::to_string),
            verdict(taps),
            verdict(claimed),
            band.disagree,
            band.clear,
            rule.pins.clear,
            rule.rest,
            rule.head,
            band.max,
            rule.pins.max,
            band.rms(),
            rule.pins.rms,
            verdict(rule.ok(&band)),
            case.needs.iter().map(reach).collect::<Vec<_>>(),
            t.elapsed().as_secs_f64(),
            verdict(ok)
        );
        ok
    }

    /// A seam of the observed step: the sub-layer kind and the layer.
    type SeamKey = (body::BatchSeamKind, usize);

    /// Each seam's streams, by (kind, layer): one row a position.
    type SeamStreams = Vec<(SeamKey, Vec<Vec<f32>>)>;
    /// Position 0's attention buffers, by layer: each buffer's name and values.
    type AttnBufs = Vec<Vec<(&'static str, Vec<f32>)>>;

    /// The steps' every seam, in seam order: per (kind, layer) each
    /// position's streams, and position 0's attention buffers per layer —
    /// the record a seam comparison reads a batch back against (`--seams`
    /// and the first routed seam clause, one owner). The model is left
    /// reset.
    fn seam_record(
        m: &mut Deepseek41Model,
        ids: &[u32],
    ) -> Result<(SeamStreams, AttnBufs), GateError> {
        let p = ids.len();
        m.reset()?;
        let mut head = {
            let (gpu, w, b) = m.body_parts(NAME)?;
            bloomery_gpu::head::Head::new(gpu, w, b.head_eps())?
        };
        // Per (kind, layer), in seam order: each position's streams.
        let mut rec: Vec<(SeamKey, Vec<Vec<f32>>)> = Vec::new();
        // Position 0's attention buffers per layer, for a one-token batch.
        let mut taps0: Vec<Vec<(&'static str, Vec<f32>)>> = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            let mut i = 0;
            finite::observed_step(m, &mut head, id, pos as u32, &mut |gpu, seam, v| {
                if pos == 0
                    && let body::Seam::Attn { taps, .. } = seam
                {
                    taps0.push(taps_host(gpu, taps)?);
                }
                let key = match seam {
                    body::Seam::Engram { layer, .. } => (body::BatchSeamKind::Engram, *layer),
                    body::Seam::Attn { layer, .. } => (body::BatchSeamKind::Attn, *layer),
                    body::Seam::Ffn { layer, .. } => (body::BatchSeamKind::Ffn, *layer),
                };
                if pos == 0 {
                    rec.push((key, Vec::with_capacity(p)));
                }
                match rec.get_mut(i) {
                    Some((k, vs)) if *k == key => vs.push(v.to_vec()),
                    _ => {
                        return Err(GpuError::State {
                            what: NAME,
                            missing: "the same seams at every position",
                        });
                    }
                }
                i += 1;
                Ok(())
            })?;
        }
        m.reset()?;
        Ok((rec, taps0))
    }

    /// `--seams` (module doc): the record above, then the batch's seams read
    /// back against it, one line a seam.
    fn seams(m: &mut Deepseek41Model, ids: &[u32]) -> Result<(), GateError> {
        let (rec, taps0) = seam_record(m, ids)?;
        m.reset()?;
        let mut off = 0usize;
        // A seam is looked up by its sub-layer and layer: a group shows its
        // batches' seams layer by layer, each batch's own streams.
        body::prefill_observed(m, ids, &mut |gpu, seam| {
            gpu.stream().synchronize()?;
            let n4 = seam.streams.len() / crate::gate::T_MAX_TOKENS;
            let mut host = vec![0.0f32; seam.streams.len()];
            seam.streams.copy_to_host(gpu.stream(), &mut host)?;
            let Some(i) = rec.iter().position(|(k, _)| *k == (seam.kind, seam.layer)) else {
                return Err(GpuError::State {
                    what: NAME,
                    missing: "a recorded seam for every batch seam",
                });
            };
            let (key, want) = &rec[i];
            let mut bad = Vec::new();
            let mut worst = 0.0f32;
            for t in 0..seam.tokens {
                let pos = seam.first as usize + t;
                let got = &host[(seam.at + t) * n4..(seam.at + t + 1) * n4];
                let w = &want[pos];
                let diff = got
                    .iter()
                    .zip(w)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                if diff > 0 {
                    bad.push((pos, diff));
                    worst = got
                        .iter()
                        .zip(w)
                        .map(|(a, b)| (a - b).abs())
                        .fold(worst, f32::max);
                }
            }
            if !bad.is_empty()
                && off == 0
                && seam.tokens == 1
                && let Some(t) = &seam.attn
            {
                let layer_i = rec[..i]
                    .iter()
                    .filter(|(k, _)| k.0 == body::BatchSeamKind::Attn)
                    .count();
                for ((name, got), (_, want)) in taps_host(gpu, t)?.iter().zip(&taps0[layer_i]) {
                    let diff = got
                        .iter()
                        .zip(want)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let worst = got
                        .iter()
                        .zip(want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    println!(
                        "{NAME}: seams | attention layer {} {name}: {diff} of {} differ, max |diff| {worst:e}; first values batch {:?} step {:?}",
                        seam.layer,
                        want.len(),
                        &got[..got.len().min(4)],
                        &want[..want.len().min(4)]
                    );
                }
            }
            if !bad.is_empty() && off < 6 {
                off += 1;
                println!(
                    "{NAME}: seams | {:?} layer {} ({:?} layer {}): {} of {} tokens differ {:?}, max |diff| {worst:e}",
                    seam.kind,
                    seam.layer,
                    key.0,
                    key.1,
                    bad.len(),
                    seam.tokens,
                    &bad[..bad.len().min(8)]
                );
            } else if bad.is_empty() && off == 0 {
                println!(
                    "{NAME}: seams | {:?} layer {}: {} tokens bit-equal",
                    seam.kind, seam.layer, seam.tokens
                );
            }
            Ok(())
        })?;
        Ok(())
    }

    /// The first routed seam's band, relative to the stream's max |x| (module
    /// doc): the two paths fold the same exact integer block sums of the
    /// routed experts' dots and reassociate them in f32 — the gate·up's over
    /// the one q8_1 input both read, the down's while no code of its input
    /// moved ([`step_band`] carries a moved one) — so the seam's distance is
    /// the two orders' rounding counts alone. A dot of `k` terms
    /// — the gate·up's `k = n_embd`, the down's `k = ff` — has `k / 128`
    /// block terms; the step's gemv folds one fma with its scale product a
    /// super-block a lane (`k / 256` super-blocks, lane parity halves them)
    /// and reduces the lanes in the 5-level warp tree, `2·⌈k/512⌉ + 5`
    /// roundings; the GEMM folds a scale product and an fma a 128-value
    /// block, `3·k/128` roundings. Each path's result sits within `γ(n)` of
    /// the exact sum over its block terms' absolute sum, the two orders'
    /// difference within the sum of the two `γ`s, and the block terms'
    /// absolute sum sits `√(k/128)` over the dot's output — the random-walk
    /// estimate over the block sums, the one bridge the model cannot derive
    /// (a dot's cancellation is data). The clamped SwiGLU passes both its
    /// sums' relative errors through (silu's slope at most 1.1, the
    /// product's two factors), so the gate·up's term enters doubled; the
    /// top-k weighted sum passes the per-slot bound (the weights the steps'
    /// bits, their sum at most 1, the shared expert the same dots), and the
    /// sub-layer's output joins the streams linearly — the clause scales by
    /// the stream's own max |x|. Derived for the real file's `n_embd` 5120
    /// and `ff` 2304: `2·(γ(25) + γ(120))·√40 + (γ(15) + γ(54))·√18` ≈
    /// 1.3e-4.
    fn seam_band(hp: &Hparams) -> f64 {
        let dot = |k: usize| {
            let blocks = (k / 128) as f64;
            (gamma(2 * k.div_ceil(512) + 5) + gamma(3 * k / 128)) * blocks.sqrt()
        };
        2.0 * dot(hp.n_embd) + dot(hp.experts.ff)
    }

    /// The bridge [`step_band`] takes: a 128-value block's amax of the SwiGLU product over its
    /// RMS, at most 6.4 (the product of two normal sums is Laplace-tailed: about 5.4 for 128
    /// draws), times a down column's largest of `n_embd` rows over their RMS, at most 5 (about
    /// 4.3 for 5120 normal rows).
    const STEP_BRIDGE: f64 = 6.4 * 5.0;

    /// One requantized code of the down's input, relative to the stream's max |x| (module doc):
    /// the term [`seam_band`] leaves out. Both paths quantize the SwiGLU product `h` of their own
    /// gate·up sums to q8_1 for the down through one owner (`q8_1_quant_vals`, a 128-value
    /// block's scale `d = amax / 127`), so where the two sums put a value of `h` on either side
    /// of a code's half step, the codes differ by one and the down's integer block sums are not
    /// the same integers: the down's row moves by `d·w`. Against the down's output, a random walk
    /// of `ff` products (`√ff · rms(w) · rms(h)`, [`seam_band`]'s bridge), that is
    /// `STEP_BRIDGE / (127 · √ff)`; the top-k sum and the streams' join pass it as they pass the
    /// sum-order term. Derived for the fixture's `ff` 512: 1.1e-2; the real file's 2304: 5.2e-3.
    /// A code moves one token's streams alone (the FFN is per token), so a seam admits it in an
    /// eighth of its tokens (`logits_band::seam_step_tokens`), never in every one.
    // PIN(2026-11-18): the RTX 5090's istaglue run read P=64's first routed seam at 6.658e-4 over
    // the sum-order band 5.865e-4 (ratio 1.135), every other fixture and real-file seam on the
    // 3090, the A6000 and the 5090 at a ratio of 0.002 or less: one moved code (its distance 1 %
    // of this term) against the same experts, kernels and card that read 0.002 on the base
    // fixture. FAIL-first: `logits_band::tests::the_seam_admits_a_requantized_code_not_a_shift`.
    fn step_band(hp: &Hparams) -> f64 {
        STEP_BRIDGE / (127.0 * (hp.experts.ff as f64).sqrt())
    }

    /// The first routed seam clause (module doc): the locator's machinery at
    /// each `P` of [`SEAM_PS`]: the first seam that leaves the steps' bits,
    /// a routed FFN seam within [`seam_band`]. The model is left reset.
    fn first_routed_seam_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        let (rel, step) = (seam_band(hp), step_band(hp));
        let mut ok = true;
        for &p in SEAM_PS.iter() {
            let (rec, _) = seam_record(m, &ids[..p])?;
            m.reset()?;
            // Per recorded seam, in seam order: tokens seen, tokens that differ,
            // each position's largest distance (a NaN read as infinite) and the
            // stream's own scale.
            let mut seen = vec![(0usize, 0usize, vec![0.0f64; p], 0.0f64); rec.len()];
            body::prefill_observed(m, &ids[..p], &mut |gpu, seam| {
                gpu.stream().synchronize()?;
                let n4 = seam.streams.len() / crate::gate::T_MAX_TOKENS;
                let mut host = vec![0.0f32; seam.streams.len()];
                seam.streams.copy_to_host(gpu.stream(), &mut host)?;
                let Some(i) = rec.iter().position(|(k, _)| *k == (seam.kind, seam.layer)) else {
                    return Err(GpuError::State {
                        what: NAME,
                        missing: "a recorded seam for every batch seam",
                    });
                };
                let (_, want) = &rec[i];
                let s = &mut seen[i];
                for t in 0..seam.tokens {
                    let pos = seam.first as usize + t;
                    let got = &host[(seam.at + t) * n4..(seam.at + t + 1) * n4];
                    let w = &want[pos];
                    s.0 += 1;
                    if got.iter().zip(w).any(|(a, b)| a.to_bits() != b.to_bits()) {
                        s.1 += 1;
                    }
                    for (a, b) in got.iter().zip(w) {
                        let d = (f64::from(*a) - f64::from(*b)).abs();
                        let at = &mut s.2[pos];
                        *at = if d.is_nan() { f64::INFINITY } else { at.max(d) };
                        s.3 = s.3.max(f64::from(a.abs())).max(f64::from(b.abs()));
                    }
                }
                Ok(())
            })?;
            // The first seam whose streams leave the steps' bits: every seam
            // before it is bit-equal by construction, and it must be a routed
            // FFN seam within the sum-order bound. None at all is the steps'
            // own bits.
            let Some(i) = seen.iter().position(|s| s.1 > 0) else {
                println!("{NAME}: first routed seam P={p}: no seam differs from the steps: PASS");
                continue;
            };
            let (kind, layer) = rec[i].0;
            let (tokens_n, tokens, per_token, scale) = &seen[i];
            let routed =
                kind == body::BatchSeamKind::Ffn && hp.layers.get(layer).is_some_and(|k| k.routed);
            let bound = rel * scale;
            let read = seam_verdict(per_token, bound, step * scale);
            let seam_ok = routed && read.ok;
            ok &= seam_ok;
            println!(
                "{NAME}: first routed seam P={p}: the first seam that differs is {kind:?} layer \
                 {layer}{}: {tokens} of {tokens_n} tokens differ, max |Δ| {:.3e} over band \
                 {bound:.3e} ({rel:.2e} · max |x| {scale:.3e}), ratio {:.3}; {} of {p} tokens \
                 over it (at most {}, each within {step:.2e} · max |x| more: a requantized code), \
                 the rest at most {:.3e}: {}",
                if routed {
                    ""
                } else {
                    " (not a routed FFN seam)"
                },
                read.max,
                if bound > 0.0 { read.max / bound } else { 0.0 },
                read.over,
                read.allowed,
                read.rest,
                verdict(seam_ok)
            );
        }
        m.reset()?;
        Ok(ok)
    }

    /// The hosted-expert catcher (module doc): the prompt batch at each `P`
    /// of [`CATCHER_PS`] with the default card blocks on the tile path
    /// (`Body::set_batch_card_tiles`), held to the steps bit for bit — every
    /// seam the [`seam_record`]'s bits and the last logits the oracle's. The
    /// model is left reset, the switch off.
    fn catcher_case(
        m: &mut Deepseek41Model,
        ids: &[u32],
        oracle: &BTreeMap<usize, Snap>,
    ) -> Result<bool, GateError> {
        let mut ok = true;
        for &p in CATCHER_PS.iter() {
            let (rec, _) = seam_record(m, &ids[..p])?;
            m.reset()?;
            // Per recorded seam, in seam order: tokens seen, tokens that
            // differ, the largest distance.
            let mut seen = vec![(0usize, 0usize, 0.0f64); rec.len()];
            m.body_parts(NAME)?.2.set_batch_card_tiles(true)?;
            body::prefill_observed(m, &ids[..p], &mut |gpu, seam| {
                gpu.stream().synchronize()?;
                let n4 = seam.streams.len() / crate::gate::T_MAX_TOKENS;
                let mut host = vec![0.0f32; seam.streams.len()];
                seam.streams.copy_to_host(gpu.stream(), &mut host)?;
                let Some(i) = rec.iter().position(|(k, _)| *k == (seam.kind, seam.layer)) else {
                    return Err(GpuError::State {
                        what: NAME,
                        missing: "a recorded seam for every batch seam",
                    });
                };
                let (_, want) = &rec[i];
                let s = &mut seen[i];
                for t in 0..seam.tokens {
                    let pos = seam.first as usize + t;
                    let got = &host[(seam.at + t) * n4..(seam.at + t + 1) * n4];
                    s.0 += 1;
                    if got
                        .iter()
                        .zip(&want[pos])
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                    {
                        s.1 += 1;
                        for (a, b) in got.iter().zip(&want[pos]) {
                            s.2 = s.2.max((f64::from(*a) - f64::from(*b)).abs());
                        }
                    }
                }
                Ok(())
            })?;
            m.body_parts(NAME)?.2.set_batch_card_tiles(false)?;
            let got = bits(&m.logits()?);
            let want = oracle
                .get(&p)
                .map(|s| s.logits.as_slice())
                .ok_or_else(|| format!("{NAME}: the oracle holds no logits at {p}"))?;
            let same = got == want;
            let fnv = |row: &[u32]| Fnv1a64::default().u32s(row).value();
            let off = seen.iter().position(|s| s.1 > 0);
            let seams_ok = off.is_none();
            let pass = same && seams_ok;
            ok &= pass;
            let off_line = off.map_or(String::new(), |i| {
                let (kind, layer) = rec[i].0;
                format!(
                    "; red: the first seam that differs is {kind:?} layer {layer}: {} of {} \
                     tokens, max |Δ| {:.3e}",
                    seen[i].1, seen[i].0, seen[i].2
                )
            });
            println!(
                "{NAME}: catcher P={p}: the card blocks on the tile path: logits fnv64 \
                 {:016x} (the oracle's {:016x}) {} | every seam the steps' bits, {} seams \
                 {}{}: {}",
                fnv(&got),
                fnv(want),
                verdict(same),
                rec.len(),
                verdict(seams_ok),
                off_line,
                verdict(pass)
            );
        }
        m.reset()?;
        Ok(ok)
    }

    /// The attention piece's buffers on the host, by name.
    fn taps_host(
        gpu: &bloomery_gpu::Gpu,
        t: &bloomery_gpu_deepseek41::chain::attn::AttnTaps<'_>,
    ) -> Result<Vec<(&'static str, Vec<f32>)>, GpuError> {
        let bufs: [(&'static str, &cuda_core::DeviceBuffer<f32>); 10] = [
            ("hc", t.hc),
            ("normed", t.normed),
            ("q_a", t.q_a),
            ("q_a_normed", t.q_a_normed),
            ("q", t.q),
            ("kv", t.kv),
            ("kv_row", t.kv_row),
            ("y", t.y),
            ("wo_a", t.wo_a),
            ("out", t.out),
        ];
        bufs.iter()
            .map(|&(name, b)| {
                let mut host = vec![0.0f32; b.len()];
                b.copy_to_host(gpu.stream(), &mut host)?;
                Ok((name, host))
            })
            .collect()
    }

    /// The batch's streams buffer holds this many tokens: [`body::T_MAX`].
    pub(crate) const T_MAX_TOKENS: usize = body::T_MAX;

    /// Rows `0 .. rows` of `t` (all of them with `None`) on the host.
    fn tensor_host<T: DeviceCopy + Default + Clone>(
        stream: &cuda_core::CudaStream,
        t: &DeviceTensor<T>,
        rows: Option<usize>,
    ) -> Result<Vec<T>, GateError> {
        let n = rows.unwrap_or(t.rows()) * t.cols();
        let w = span(NAME, t.buf(), 0, n)?;
        let mut host = vec![T::default(); n];
        w.copy_to_host(stream, &mut host)?;
        Ok(host)
    }

    fn md5_of<T: DeviceCopy + Default + Clone + NeBytes>(
        stream: &cuda_core::CudaStream,
        t: &DeviceTensor<T>,
        rows: Option<usize>,
    ) -> Result<Digest, GateError> {
        let host = tensor_host(stream, t, rows)?;
        let mut h = Md5::new();
        h.update(&bytes_of(&host));
        Ok(h.finish())
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// One value's bytes as the host holds them, for a hash that reads the
    /// memory image the device tap wrote. The gate's taps are u16 and f32.
    trait NeBytes: DeviceCopy {
        /// Append this value's bytes, in host order.
        fn write_ne(&self, out: &mut Vec<u8>);
    }

    impl NeBytes for u16 {
        fn write_ne(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.to_ne_bytes());
        }
    }

    impl NeBytes for f32 {
        fn write_ne(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.to_ne_bytes());
        }
    }

    /// The bytes of `v`, as the host holds them: one `to_ne_bytes` copy per
    /// value, in order.
    fn bytes_of<T: NeBytes>(v: &[T]) -> Vec<u8> {
        let mut out = Vec::with_capacity(std::mem::size_of_val(v));
        for x in v {
            x.write_ne(&mut out);
        }
        out
    }

    /// The md5 of the per-layer md5s, in order: a field's one printed value.
    fn fold(v: &[Digest]) -> Digest {
        let mut h = Md5::new();
        for d in v {
            h.update(d);
        }
        h.finish()
    }

    fn hex(d: &Digest) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    type Digest = [u8; 16];

    /// MD5 (RFC 1321), streaming.
    #[derive(Clone)]
    struct Md5 {
        state: [u32; 4],
        buf: [u8; 64],
        fill: usize,
        len: u64,
    }

    impl Md5 {
        fn new() -> Md5 {
            Md5 {
                state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
                buf: [0; 64],
                fill: 0,
                len: 0,
            }
        }

        fn update(&mut self, mut data: &[u8]) {
            self.len = self.len.wrapping_add(data.len() as u64);
            if self.fill > 0 {
                let take = (64 - self.fill).min(data.len());
                self.buf[self.fill..self.fill + take].copy_from_slice(&data[..take]);
                self.fill += take;
                data = &data[take..];
                if self.fill < 64 {
                    return;
                }
                let block = self.buf;
                self.block(&block);
                self.fill = 0;
            }
            let (blocks, rest) = data.as_chunks::<64>();
            for b in blocks {
                self.block(b);
            }
            self.buf[..rest.len()].copy_from_slice(rest);
            self.fill = rest.len();
        }

        fn finish(mut self) -> Digest {
            let bits = self.len.wrapping_mul(8);
            self.update(&[0x80]);
            while self.fill != 56 {
                self.update(&[0]);
            }
            self.update(&bits.to_le_bytes());
            let mut out = [0u8; 16];
            for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
                o.copy_from_slice(&s.to_le_bytes());
            }
            out
        }

        fn block(&mut self, b: &[u8; 64]) {
            const S: [u32; 64] = [
                7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14,
                20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11,
                16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
            ];
            const K: [u32; 64] = [
                0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
                0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
                0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
                0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
                0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
                0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
                0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
                0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
                0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
                0xeb86d391,
            ];
            let mut m = [0u32; 16];
            for (w, c) in m.iter_mut().zip(b.as_chunks::<4>().0) {
                *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            let [mut a, mut bb, mut c, mut d] = self.state;
            for i in 0..64 {
                let (f, g) = match i / 16 {
                    0 => ((bb & c) | (!bb & d), i),
                    1 => ((d & bb) | (!d & c), (5 * i + 1) % 16),
                    2 => (bb ^ c ^ d, (3 * i + 5) % 16),
                    _ => (c ^ (bb | !d), (7 * i) % 16),
                };
                let f = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
                a = d;
                d = c;
                c = bb;
                bb = bb.wrapping_add(f.rotate_left(S[i]));
            }
            for (s, v) in self.state.iter_mut().zip([a, bb, c, d]) {
                *s = s.wrapping_add(v);
            }
        }
    }
}
