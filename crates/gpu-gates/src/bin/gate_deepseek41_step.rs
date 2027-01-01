//! GPU gate for the assembled V4.1 decode step (`bloomery_gpu_deepseek41::body`,
//! B5 phases 1 and 2: the indexer's selection wired in), on the gate placement
//! (`crate::gate_card::plan_gate`: the 3090's bytes run every layer and the head in the real tier,
//! the largest visible card under the header's card budget in the fixture tier; the host
//! tier the experts the plan leaves off the card). The model is opened through
//! the engine's own entry (`body::open`); what each mode pins is the chain's
//! contract — the pieces' and the ops' values are their own gates'.
//!
//! - `--structure` (G2): the step captured by the engine (`capture_step`)
//!   holds, as kernels, the launches the pieces report — per layer the
//!   attention's by its kind and the MoE sub-layer's by its card experts, the
//!   glue's per step and the attention's gather — two memory-operation
//!   batches per layer, and the engram rows' arrival: one flag wait and the
//!   one copy after it, in the shadow of the layer before the first engram
//!   site, ahead of every reader of the rows; nothing else. A replay of the
//!   captured step on the
//!   step4 set's injected state, and on the d1 and d2 sets' (every indexer
//!   layer selecting; d2 at the file's own `top_k`), is bit-identical to an
//!   eager run of it (the logits and every cache, compressed row, index key
//!   and compressor state). And each
//!   layer's host-leg shadow — the kernels after its go and not behind its
//!   wait, read off a capture of the engine's chain — holds exactly the
//!   MoE piece's own shadow work and, on the layer before each engram site,
//!   that site's token-only work; none of that work runs outside a shadow.
//!   And the engine refuses a step it cannot answer (`bloomery_gpu::fault`):
//!   after a three-token prompt, layer 0's first window-ring row is set to
//!   NaN, so the next step's layer-0 attention reads a NaN key. The engine's
//!   `step` must return the fault at layer 0 instead of a token, the step
//!   after it must refuse as poisoned naming the same fault, and a `reset`
//!   must clear both. The host tier refused the NaN at layer 0 and released
//!   the stream: its words at the fault are the release's arithmetic (the
//!   card's generation one go per layer past the host's services, row 0's
//!   counter the release less one per layer, row 1's the release), and the
//!   reset lifts that poison (one reset counted, the poison kept as refused
//!   at layer 0, the words at rest). The eight steps after it — the prompt
//!   one token a step, then greedy — are each served by the host once per
//!   layer the gate plan places, with the words at rest after every one (a
//!   counter left at the release would let every wait pass with no host
//!   service), and answer, bit for bit, the tokens the same steps answered
//!   from a reset before the fault. And a fault is the step's error even
//!   when the step then fails for another reason: with a NaN in the output
//!   norm's gain, a step of two tokens whose second id is one past the
//!   vocabulary runs the first token's whole chain — the head's q8_1
//!   quantizer raises `quant_column` at the output head (a Q8_0 or BF16
//!   head, which reads f32 rows and has no quantizer, raises `logit` there
//!   from its argmax) — and then refuses
//!   the second id's embedding row on the host, before its launch. The step
//!   must return exactly that fault, with that refusal behind it, and stand
//!   one position on, poisoned by it; with the gain put back, the next step
//!   must refuse as poisoned rather than read the word back as a fault of
//!   its own; and after a reset the prompt answers its clean token again.
//!   And the route trace (`bloomery_gpu::host::route_trace`) holds what the
//!   engine routed: attached to the host tier, it records a prompt call of
//!   five ids through the session's prompt call (`app::Prompt`, under the
//!   step feed this gate loads with), a step on the prompt's sixth id and
//!   three greedy steps — a server's split of a request — through the
//!   captured step. Read while attached, the set holds those 9 positions
//!   and no `# complete`; read after the writer finishes, 9 positions of 40
//!   layers, `# complete` 9, one `call` row (first 0, prompt call 5, end 9,
//!   position 0), and at every position and layer the ids the router wrote
//!   in an eager walk of the same tokens from a reset (its `Seam::Ffn` taps,
//!   read off the card), each slot's kind the one that walk's handoff placed
//!   (`C` card, `T` tier, `H` host) and the slot map's; the walk's argmax
//!   tokens are the traced run's. A second trace recovers: a prompt call of
//!   the id past the vocabulary (refused before it runs an id), then the
//!   five-id call; a step with layer 1's window ring poisoned (refused at
//!   layer 1, after layer 0 was recorded), a reset, then the five-id call
//!   again — each good call answered, and the set 10 positions in two call
//!   rows, the second call's ids and kinds the first's.
//! - `--sets` (G1): the decode-step sets `step4` (position 4) and `d1n`
//!   (position 301, no selection). The state a set's prefill left — each
//!   layer's window ring (the last window of ik's raw cache), each
//!   compressor's rows before the step and, above ratio 1, its ring — is
//!   written into the body's buffers, the set's history seated, and one step
//!   run eagerly; each sub-layer's streams are read where it wrote them. Pins:
//!   the engram row ids exact; the router ids exact, unless a pair of experts
//!   sits within its selection band where the order is decided (the MoE chain
//!   gate's `tie_margin`) while the layer's input is inside its envelope; each
//!   sub-layer's streams inside the envelope below; `result_output`'s argmax
//!   and its logits inside the envelope carried one step on.
//! - `--select` (G1, phase 2): the same on the sets whose streams select,
//!   `d1` (position 301, ik's `top_k` overridden to 64, which the body takes
//!   through `set_indexer_top_k`) and `d2` (position 1,025, the file's
//!   `top_k`); the state includes each key source's index keys. Per indexer
//!   layer whose stream selects, three pins: the list the attention read is
//!   the exact top-k of the layer's own scores (ties to the lower row, the op
//!   gate's `exact_top`); the indexer's query and weights sit inside their
//!   envelope (the fold's carried distance plus ik's quantizer terms, as the
//!   streams' model has them); and the list's symmetric difference with ik's
//!   `lid_top_k-L` holds only rows inside the tie band — the op gate's rule
//!   (`gate_deepseek41_index.rs` `ids_vs_rule`: a row is left out when `|s_t −
//!   s_k| ≤ β_t + β_k`), with `β` the score's spread under those input
//!   distances ([`score_band`]). Where the lists differ, what the swap alone
//!   does to the attention output (ik's queries, keys and sinks over our list
//!   and over ik's) joins that layer's and its readers' envelope terms.
//!   These pins hold past a routing tie that takes the step off ik's path,
//!   where the streams' turn into diagnostics: the exact top-k and each
//!   reader's list are our own step's, and the bands against ik's nodes
//!   are conditioned on the measured distance of the fold the layer reads,
//!   not on a distance carried along ik's path.
//! - `--sets` and `--select` on the fixture file (the fixture tier): the same
//!   steps from ik's dumps of the fixture, `fx_ref_deepseek41_{step4, d1n, d1,
//!   d2}_every_node` (`refset::arch::deepseek41::fixture`), one fixture-oracle
//!   clause a set, each opened through `tier::fixture_set` (missing, stale,
//!   foreign, unfinished and malformed sets end the gate by name). The seams,
//!   the selection pins and the router's tie rule are the real clauses':
//!   their bounds read ik's inputs and our rules, not the weights, so they
//!   hold on any weights. The head's argmax is a tie band (`flip::head_tie`)
//!   where the real clause reads `a == ka`: the fixture's random head leaves
//!   ik's top logits near flat, so a strict equality re-rolls on any rounding
//!   change. The band is `hypot(r_in, joint)`, `r_in` the relative distance
//!   the streams carry into the head and `joint` both sides' worst-case
//!   activation rounding under the head's weight type
//!   (`act_rule::site_rel`), and the cap `6 · band ·` the RMS of ik's row
//!   (`flip::head_cap`); the `logits_rel` pin is unchanged. Past the first
//!   routing tie the step is off ik's path as on the real file, so the head is
//!   held only on a set whose layers all route as ik's do; on another it
//!   prints as a diagnostic, and a `fixture head:` line counts the sets that
//!   held it (it is no verdict). The run closes with
//!   `tier::expect_fixture_oracle` against the clauses it declares (a clause
//!   that did not run, or one it does not declare, ends it by name).
//! - `--kld-walk` (G4, self-consistency): the loss tool's walk (`ppl_ds41`, `kld::write_base` over
//!   `shared/ds41_ppl.rs`, the one decode path of the tool and of this clause) over the first ids of the
//!   prose corpus as [`WALK_CHUNKS`] chunks of [`WALK_CTX`], twice: the two files have the same bytes (the
//!   second walk's first chunk starts where the first walk's last one ended, so a reset that leaves state
//!   behind is a different file), and `kld::score_ppl` of the first against the same model reads KLD within
//!   the band the records' storage derives (each entry above the floor within half its step plus the f32
//!   slack of the exact log-probability, the entries at level 0 by the row's depth below the floor), and
//!   every position's top id the record's unless the row's two best logits lie within the two quantization
//!   steps. Both tiers.
//! - `--skew-structure`, `--skew-sets`, `--skew-api` (C4): the pair pass's
//!   clauses (`shared/ds41_skew.rs`) on the same load, after the clauses
//!   above, from a reset.
//! - `--slots`, alone (the other clauses pin the gate placement of one
//!   sequence; refused by name beside them): the resident slots (`Slots for
//!   Body`) through the slot harness (`bloomery_gpu_gates::slots_gate`: H1
//!   interleave, H2 one pass, H3 bytes, H4 reset, H6 refusals, H7 captures) on a load whose
//!   plan counts two sequences (`body::open_slots`), the residency off as the
//!   gate placement runs it. Its two streams are two prompts of one length
//!   fed as one step, then greedy to [`SLOT_POSITIONS`] positions, past the
//!   window ring's rows and the largest compression ratio (both checked: every
//!   ring wraps, every layer kind writes and reads its compressed rows); a
//!   slot's state is the body's own snapshot, digested (`SeqSnapshot`'s
//!   `Hash`: every part a save copies). Between the harness's halves, the
//!   V4.1 facts: a third sequence past the plan refused by name; the plan of
//!   two counts each sequence's stores on the card (`SeqTerms::plan_kv`) and
//!   its page-locked ring shadows on the host (Σ `KvLayout::shadow_bytes`,
//!   which `Body::seq_shadow_bytes` is); the last slot's state saved
//!   (`body::snapshot`), the slot rewound and run on the other stream's
//!   prompt while slot 0 steps on, then put back (`body::resume`): both
//!   slots continue their solo runs. And the stagger, two slots' rows one
//!   layer apart on the pair pass's walk (`SlotRows for Body`): its captured
//!   node sequence is the verify pair's, twice the step's, captured first so
//!   that H2's captured passes replay it under the pair's go record (G4); a
//!   pass of three rows, a route trace, a pass of one row, a verify of a
//!   stagger (the body keeps a pass's rows whole, so no pass waits for a
//!   commit a snapshot could save) and a feature tap refused by name (G5); after
//!   a cut that leaves stale ring rows in slot 1 only, staggered passes
//!   against each slot's solo run from the same state (G2); a fault in a
//!   stagger poisons both slots, named, each slot's reset lifts its own (G3).
//!
//! The envelope (G1). Each sub-layer adds to the streams its own rule
//! difference from ik's, and carries on the one it read. A rule difference is
//! the rounding of the activations ik quantizes and ours does not, or
//! quantizes otherwise — the relative variance `v` of a quantizer's rounding
//! over the vector it reads, exact for ik's q8_2 (`ik_q8_2`), `d²/12` a value
//! for the q8_K and q8_1 blocks (`d = amax/127`) — carried through each weight
//! as the relative variance of its output (a weight that mixes its inputs
//! evenly: `Σ W²·var / |Wx|²` → `Σ var / Σ x²`). Per attention sub-layer:
//! q_a and kv over the normed input, q_b over its norm, wo_a over the
//! attention output, wo_b over wo_a's (ik's q8_2 each, ours f32 under Q8_0),
//! the compressor's q3_K over the normed input on its layer (ik's q8_K and our
//! q8_1 both), and the attention's own rule — the B4 attention band read as a
//! spread, as the attention piece's gate reads it
//! (`gate_deepseek41_chain_attn.rs`, `ATTN_BAND_*` and `BAND_SIGMAS`). Per MoE
//! sub-layer: the routed gate·up's q3_K over the normed input (both rules),
//! the down's q4_K over h (ik's q8_2, our q8_1), the shared expert's two Q8_0
//! (ik's q8_2). Per engram step: `engram_wkv` over the gathered rows (ik's
//! q8_2). The body's term enters the streams at the sub-layer's share `g =
//! |post|·|y| / |streams|`; its HC_PRE's mixes (q3_K over the normed streams,
//! ik's q8_K and our q8_1) move them through `post` (`g` again) and through
//! `comb`, whose rows sum to one, by the streams' spread about their mean
//! (`κ`). So a seam's own term is `s² = v_body·g² + v_mix·(κ² + g²)`, and the
//! pin is local: `r_k ≤ Z·sqrt(r_{k−1}² + s_k²)`, `r` the measured relative
//! distance of the streams — what the sub-layer read, carried on, plus its
//! own. A wiring fault — a dropped or swapped sub-layer, a wrong stream, an
//! engram step at the wrong layer, the wrong collapse — moves the streams by a
//! sizable fraction of themselves at one seam. Past the first layer whose
//! routed set is a near tie away from ik's the step follows a path the dump
//! does not hold, so the pins stop there and the lines after it print only;
//! what the swap alone does to the streams prints beside the flip.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_deepseek41_step", gate::run())
}

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_finite.rs"]
mod finite;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_nodes.rs"]
#[allow(
    dead_code,
    reason = "the gate prints the table of kinds; the DSpark loop gate reads the node count"
)]
mod nodes;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_ppl.rs"]
mod ppl;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_imatrix.rs"]
mod imx;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_imatrix_gate.rs"]
mod imx_gate;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_shadow.rs"]
mod shadow;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_skew.rs"]
mod skew;

#[cfg(feature = "deepseek41")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_tier.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the path, the clause tags and the decode-step table; the triangle's facts serve the prefill gate"
)]
mod ds41_tier;

#[cfg(feature = "deepseek41")]
mod gate {
    use crate::nodes::ARRIVALS;
    use crate::ppl::Steps;
    use crate::shadow;
    use crate::skew;
    use std::hash::{DefaultHasher, Hash, Hasher};
    use std::num::NonZeroUsize;
    use std::path::PathBuf;
    use std::time::Instant;

    use app::Prompt;
    use bloomery_gpu::head::Head;
    use bloomery_gpu::host::route_trace::{
        KIND_CARD, KIND_HOST, KIND_TIER, RouteTrace, TraceHeader, TraceSet,
    };
    use bloomery_gpu::hybrid::{Chain, HostExperts, PoisonKind, RELEASE, Slot};
    use bloomery_gpu::indexer::{HEAD_DIM as KEY_DIM, HEADS as KEY_HEADS};
    use bloomery_gpu::model::{ChainBody, HostServed, StepMode};
    use bloomery_gpu::weights::{DevWeight, Weights};
    use bloomery_gpu::{FLAG_WAIT_OPS, Fault, FaultSite, Gpu, GpuError, LAYER_HEAD, NodeInfo};
    use bloomery_gpu_deepseek41::body::{self, Body, Deepseek41Model, PrefillMode, Seam};
    use bloomery_gpu_deepseek41::chain::attn::AttnChain;
    use bloomery_gpu_deepseek41::chain::ffn::{FfnPiece, host_run};
    use bloomery_gpu_deepseek41::chain::glue::Glue;
    use bloomery_gpu_deepseek41::router::{N_EXPERT, N_USED};
    use bloomery_gpu_gates::act_rule::{Arm, SiteRel, site_rel};
    use bloomery_gpu_gates::flip::{head_cap, head_gap, head_tie};
    use bloomery_gpu_gates::ik_q8_2::{self, QK};
    use bloomery_gpu_gates::kld::{
        F32_SLACK, FLOOR_NATS, KldBase, PplModel, score_ppl, write_base,
    };
    use bloomery_gpu_gates::nodes::{Captured, StepNode, capture_order, count_kinds, kind_name};
    use bloomery_gpu_gates::slots_gate::{
        self, Derived, Interleaved, Launches, PassAdapter, SlotsAdapter,
    };
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{
        GateError, Layout, NAN_F16, RefManifest, RefRow, RowKind, bits_equal, checks_failed,
        patch_bytes, ref_ints, ref_tensor_logical_in, ref_tensor_of_in, split_f32,
        topk_ids_logical_within, verdict, widened_f16_rows_in,
    };
    use bloomery_levers::{
        CARD_BUDGET, CARD_DONTNEED, ENGRAM_HELPER, HOST_LOCK, HOST_POPULATE, R8,
    };
    use cuda_core::sys;
    use gguf::Split;
    use gguf::quant::{GgmlType, half_to_f32};
    use model::Tensor2;
    use model::arch::Arch;
    use model::arch::deepseek41::hparams::Hparams;
    use model::arch::deepseek41::names;
    use model::arch::deepseek41::place::PlanInputs;
    use model::arch::deepseek41::plan::{Planner, StepPlan};
    use model::placement::{KvBytes, workstation};
    use refset::arch::deepseek41::fixture as fx;

    // ------------------------------------------------------------ constants

    /// The decode-step sets of phase 1: ik's dumps of the fixture file, each the subject of one
    /// fixture-oracle clause.
    const FX_SETS: [&str; 2] = [fx::STEP4, fx::D1N];
    /// The fixture-oracle clauses `--sets` decides (the count of [`FX_SETS`], declared beside it for
    /// `tier::expect_fixture_oracle`).
    const FIXTURE_ORACLE_SETS: usize = 2;
    /// The ids the replay clause steps to each of `ds41_tier::DECODE_SETS`' positions: the prose
    /// corpus, whose first 1,026 ids reach the longest.
    const REPLAY_IDS: usize = 1026;
    /// The decode-step sets whose streams select (phase 2): ik's dumps of the fixture file.
    const FX_SELECT_SETS: [&str; 2] = [fx::D1, fx::D2];
    /// The fixture-oracle clauses `--select` decides (the count of [`FX_SELECT_SETS`]).
    const FIXTURE_ORACLE_SELECT: usize = 2;
    /// f32's unit roundoff.
    const U: f64 = f32::EPSILON as f64 / 2.0;
    /// The score band's width in derived deviations: one row's score against
    /// a normal spread, as the attention gates read a band (`BAND_SIGMAS`).
    const Z_TIE: f64 = 4.5;
    /// Our tensor-core score's distance to its exact dot, in units of `U`
    /// times the products' magnitude (`gate_deepseek41_index.rs`
    /// `TC_UNITS`).
    const TC_UNITS: f64 = 288.0;
    /// The serving context: the gate placement's, and the body's caches'.
    const CTX_MAX: u64 = workstation::CTX_MAX;
    /// The envelope's pin on a relative distance over a whole vector of
    /// streams: the model's slack, the factor the attention piece's gate puts
    /// on its own first-order model (`gate_deepseek41_chain_attn.rs:109-114`,
    /// "the factor 1.5 on top is the model's slack"). Its per-value 5.9
    /// deviations do not apply here: a norm over 20,480 independent roundings
    /// has no spread of its own to speak of, only the model's error.
    const Z: f64 = 1.5;
    /// The B4 attention gate's bands, generic and iqk path, and their reading
    /// as a spread — the attention piece's gate's constants
    /// (`gate_deepseek41_chain_attn.rs:118-126`).
    const ATTN_BAND_GENERIC: f64 = 4.9e-3;
    const ATTN_BAND_IQK: f64 = 9.675e-4;
    const BAND_SIGMAS: f64 = 4.5;
    /// The port's names of the compressed streams, in the planner's order.
    const STREAMS: [&str; 2] = ["csa", "hca"];
    /// `--kld-walk`'s chunks: ids per chunk and chunks, 31 scored positions each (a chunk's second half).
    const WALK_CTX: usize = 64;
    const WALK_CHUNKS: usize = 2;
    /// Selection-band terms the MoE chain gate's `tie_margin` takes
    /// (`gate_deepseek41_chain_ffn.rs`): the device's `expf`/`logf` ulps and
    /// the host's.
    const DEVICE_EXP_ULPS: f64 = 2.5;
    const DEVICE_LOG_ULPS: f64 = 1.0;
    const HOST_EXP_ULPS: f64 = 1.0;
    const HOST_LOG_ULPS: f64 = 1.0;

    struct Args {
        structure: bool,
        sets: bool,
        select: bool,
        kld_walk: bool,
        skew: skew::Clauses,
        slots: bool,
        feed: bool,
        /// `--imatrix DIR`: the importance collection's two walks and their clauses, the files written under `DIR`.
        imatrix: Option<String>,
        /// `--ref` (with `--imatrix`; `just lab-ds41-imatrix-ref`): ik's `llama-imatrix` over the same text, and the
        /// clauses that hold ours to it.
        reference: bool,
    }

    fn parse_args() -> Result<Args, GateError> {
        const USAGE: &str = "usage: gate_deepseek41_step [--structure] [--sets] [--select] [--kld-walk] \
             [--skew-structure] [--skew-sets] [--skew-api] [--slots] [--feed] [--imatrix DIR [--ref]]";
        let mut a = Args {
            structure: false,
            sets: false,
            select: false,
            kld_walk: false,
            skew: skew::Clauses {
                structure: false,
                sets: false,
                api: false,
            },
            slots: false,
            feed: false,
            imatrix: None,
            reference: false,
        };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "--structure" => a.structure = true,
                "--sets" => a.sets = true,
                "--select" => a.select = true,
                "--kld-walk" => a.kld_walk = true,
                "--skew-structure" => a.skew.structure = true,
                "--skew-sets" => a.skew.sets = true,
                "--skew-api" => a.skew.api = true,
                "--slots" => a.slots = true,
                "--feed" => a.feed = true,
                "--imatrix" => {
                    a.imatrix = Some(
                        it.next()
                            .ok_or_else(|| format!("--imatrix needs a directory: {USAGE}"))?,
                    );
                }
                "--ref" => a.reference = true,
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        if a.reference && a.imatrix.is_none() {
            return Err(format!("--ref is a flag of --imatrix: {USAGE}").into());
        }
        let others = a.structure || a.sets || a.select || a.kld_walk || a.skew.any();
        if !(others || a.slots || a.feed || a.imatrix.is_some()) {
            return Err(USAGE.into());
        }
        if a.imatrix.is_some() && (others || a.slots || a.feed) {
            return Err(format!(
                "--imatrix beside another clause: it loads with the prompt triangle off and walks the batch, where \
                 the others pin the steps feed; run it alone: {USAGE}"
            )
            .into());
        }
        if a.feed && (others || a.slots) {
            return Err(format!(
                "--feed beside another clause: it loads at the default levers, where the others \
                 pin the steps feed; run it alone: {USAGE}"
            )
            .into());
        }
        if others && a.slots {
            return Err(format!(
                "--slots beside another clause: its load's plan counts {} sequences, and the \
                 other clauses pin the gate placement of one; run it alone: {USAGE}",
                slots_gate::STREAMS
            )
            .into());
        }
        Ok(a)
    }

    // ------------------------------------------------------------------ run

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[
            ENGRAM_HELPER,
            CARD_BUDGET,
            HOST_POPULATE,
            HOST_LOCK,
            CARD_DONTNEED,
            R8,
        ])?;
        crate::gate_card::init()?;
        bloomery_gpu_gates::pin_step_thread("gate_deepseek41_step")?;
        let args = parse_args()?;
        let mut cfg = body::OpenCfg::from_levers(&levers)?;
        // The route trace's clauses feed their prompts through the session's
        // prompt call, which records the step feed; no other clause reads the
        // body's prompt schedule.
        cfg.body.prefill = PrefillMode::Steps;
        if args.structure {
            for dir in [TRACE_DIR, TRACE_RECOVER_DIR] {
                free_trace_dir(&std::env::current_dir()?.join(dir))?;
            }
        }
        let path = crate::ds41_tier::model_path()?;
        let split = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        cfg.place = tier::plan_levers(&split, &levers, 0)?;
        let hp = Hparams::read(&split)?;
        let inputs = PlanInputs::read(&split)?;
        if let Some(dir) = &args.imatrix {
            let mut imx_cfg = body::OpenCfg::from_levers(&levers)?;
            imx_cfg.place = tier::plan_levers(&split, &levers, 0)?;
            let ok = crate::imx_gate::run(dir, &path, &imx_cfg, args.reference)?;
            tier::expect_fixture_oracle("gate_deepseek41_step", fixture_oracle_declared(&args))?;
            println!("gate_deepseek41_step: {}", tier::tally_line());
            return if ok {
                println!(
                    "PASSED: gate_deepseek41_step --imatrix{}",
                    if args.reference { " --ref" } else { "" }
                );
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        if args.feed {
            crate::ds41_tier::sc(
                "--feed: the file's prompt feed at the default levers, and a refused batch's steps",
            )?;
            let mut feed_cfg = body::OpenCfg::from_levers(&levers)?;
            feed_cfg.place = tier::plan_levers(&split, &levers, 0)?;
            let ok = feed_run(&path, &split, &hp, &feed_cfg)?;
            tier::expect_fixture_oracle("gate_deepseek41_step", fixture_oracle_declared(&args))?;
            println!("gate_deepseek41_step: {}", tier::tally_line());
            return if ok {
                println!("PASSED: gate_deepseek41_step --feed");
                Ok(())
            } else {
                Err(checks_failed())
            };
        }
        if args.slots {
            crate::ds41_tier::sc(
                "--slots: the slot harness's contracts on a load of two sequences",
            )?;
            let r = slots_run(&path, &hp, &inputs, &cfg);
            tier::expect_fixture_oracle("gate_deepseek41_step", fixture_oracle_declared(&args))?;
            println!("gate_deepseek41_step: {}", tier::tally_line());
            return r;
        }
        let machine = crate::gate_card::plan_gate(inputs.model.layers);
        let plan = inputs.plan(&machine, CTX_MAX, &cfg.place)?;
        let planned = &plan.cards[0];
        println!(
            "gate plan of {path}: {} layers, ctx_max {}, scratch {} B, headroom {} B",
            hp.n_layer, plan.ctx_max, planned.scratch_bytes, planned.headroom_bytes
        );

        let t = Instant::now();
        let file = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let mut m = body::open(
            file,
            crate::gate_card::plan_gate,
            usize::try_from(CTX_MAX)?,
            &cfg,
        )?;
        let load_s = t.elapsed().as_secs_f64();
        let mut head = {
            let (gpu, w, body) = m.body_parts("gate_deepseek41_step")?;
            let [a, f, g] = body.piece_bytes();
            let (free, total) = gpu.mem_info()?;
            println!(
                "load: {} B resident in {load_s:.1} s (runtime value); pieces' scratch attn {a} ffn \
                 {f} glue {g} = {} B against the plan's scratch {} B; card {} B free of {total}",
                body.resident_bytes(),
                a + f + g,
                planned.scratch_bytes,
                free
            );
            Head::new(gpu, w, hp.rms_eps)?
        };
        println!("load: engine resident {} B", m.resident_bytes());

        let mut pass = true;
        if args.structure {
            crate::ds41_tier::sc(
                "--structure: the step graph is the predicted nodes, replay = eager, topology",
            )?;
            pass &= structure(&mut m, &mut head, &split, &hp)?;
            crate::ds41_tier::sc(
                "--structure: a card fault is the step's error and poison, a reset lifts it",
            )?;
            pass &= fault_case(&mut m, plan.n_l.len())?;
            crate::ds41_tier::sc("--structure: a fault behind an error is the fault")?;
            pass &= fault_behind_error_case(&mut m, &hp, &split)?;
            crate::ds41_tier::sc("--structure: the route trace is the step's routing")?;
            pass &= route_trace_case(&mut m, &mut head, &hp, &path)?;
            pass &= route_trace_recover_case(&mut m, &hp, &path)?;
            pass &= bloomery_gpu_gates::launches_as_served(m.gpu());
        }
        // The sets' clauses compare the engine with ik's dump of the fixture file, one
        // fixture-oracle clause a set; the real tier leaves them to the fixture tier.
        let mut fixture_head = FixtureHead::default();
        if args.sets {
            let (ok, ran) = fixture_sets(
                &mut m,
                &mut head,
                &split,
                &hp,
                cfg.body.host.r8,
                "--sets: the step's seams against ik's dump on the fixture file",
                &FX_SETS,
            )?;
            pass &= ok;
            fixture_head.add(ran);
        }
        if args.select {
            let (ok, ran) = fixture_sets(
                &mut m,
                &mut head,
                &split,
                &hp,
                cfg.body.host.r8,
                "--select: the indexer's selection against ik's lists on the fixture file",
                &FX_SELECT_SETS,
            )?;
            pass &= ok;
            fixture_head.add(ran);
        }
        if let Some(line) = fixture_head.line() {
            println!("{line}");
        }
        if args.kld_walk {
            crate::ds41_tier::sc(
                "--kld-walk: the loss tool's walk writes the same base twice and scores itself",
            )?;
            pass &= kld_walk(&mut m, &hp)?;
        }
        if args.skew.any() {
            pass &= skew::clauses(&mut m, &split, &hp, &args.skew)?;
        }
        tier::expect_fixture_oracle("gate_deepseek41_step", fixture_oracle_declared(&args))?;
        println!("gate_deepseek41_step: {}", tier::tally_line());
        if !pass {
            return Err(checks_failed());
        }
        println!("PASSED: gate_deepseek41_step");
        Ok(())
    }

    /// The fixture-oracle clauses the run's flags decide: one for each fixture set of `--sets` and of
    /// `--select`, and the one of `--skew-sets`.
    fn fixture_oracle_declared(args: &Args) -> usize {
        usize::from(args.sets) * FIXTURE_ORACLE_SETS
            + usize::from(args.select) * FIXTURE_ORACLE_SELECT
            + usize::from(args.skew.sets)
            + usize::from(args.imatrix.is_some() && args.reference)
                * crate::imx_gate::FIXTURE_ORACLE
    }

    // ------------------------------------------------------------ the feed

    /// The tensors of the file the prompt batch's launches read as Q3_K rows
    /// (`AttnChain::batch_formats`), with their types, where the type is
    /// another: a file with any is fed its prompts as steps.
    fn batch_offenders(split: &Split, hp: &Hparams) -> Result<Vec<(String, GgmlType)>, GateError> {
        let mut out = Vec::new();
        for l in 0..hp.n_layer {
            for name in [
                names::attn_q_a(l),
                names::attn_kv(l),
                names::attn_q_b(l),
                names::attn_output_a(l),
                names::attn_output_b(l),
                names::hc_attn_fn(l),
                names::attn_compressor_kv(l),
                names::attn_compressor_gate(l),
                names::indexer_proj(l),
                names::indexer_attn_q_b(l),
                names::indexer_attn_k(l),
            ] {
                if let Some((_, t)) = split.find(&name)
                    && t.ty != GgmlType::Q3_K
                {
                    out.push((name, t.ty));
                }
            }
        }
        Ok(out)
    }

    /// `--feed`: a load at the default levers feeds prompts as the file allows.
    /// A file whose batch-read tensors are all Q3_K, or in other formats the
    /// batch reads (the ISTA dense types of `BLOOMERY_FIXTURE_VARIANT=istadense`),
    /// is fed by the batch with no refusal, and its prompt call answers the
    /// same last token the ids stepped one by one do ([`call_is_steps`]). A
    /// file with a tensor neither the batch nor the step reads loads, feeds
    /// steps and names the tensor that decided it (`Body::batch_refusal`).
    /// Then the K/V rooms' clauses ([`feed_rooms`]).
    fn feed_run(
        path: &str,
        split: &Split,
        hp: &Hparams,
        cfg: &body::OpenCfg,
    ) -> Result<bool, GateError> {
        const WHAT: &str = "gate_deepseek41_step feed";
        let offenders = batch_offenders(split, hp)?;
        let file = Split::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut m = body::open(
            file,
            crate::gate_card::plan_gate,
            usize::try_from(CTX_MAX)?,
            cfg,
        )?;
        body::prepare_prefill(&mut m)?;
        let (mode, why) = {
            let b = m.body(WHAT)?;
            (b.prefill_mode(), b.batch_refusal().map(str::to_owned))
        };
        let Some((first, ty)) = offenders.first() else {
            let ok = mode == PrefillMode::Batch && why.is_none();
            println!(
                "feed: every batch-read tensor is Q3_K; feed {mode:?}, refusal {why:?}, want Batch \
                 and none: {}",
                verdict(ok)
            );
            return Ok(ok && feed_rooms(&mut m, hp)?);
        };
        if mode == PrefillMode::Batch {
            // The batch reads every format the step reads, so these files are
            // batch-fed too and their call is held to the steps.
            let no_refusal = why.is_none();
            println!(
                "feed: {} batch-read tensors are not Q3_K (first {first} {ty}); feed Batch, \
                 refusal {why:?}, want none: {}",
                offenders.len(),
                verdict(no_refusal)
            );
            let same = call_is_steps(&mut m, &SLOT_PROMPTS[0])?;
            let rooms = feed_rooms(&mut m, hp)?;
            return Ok(no_refusal && same && rooms);
        }
        let named = why
            .as_deref()
            .is_some_and(|w| offenders.iter().any(|(n, _)| w.contains(n.as_str())));
        let steps = mode == PrefillMode::Steps && named;
        println!(
            "feed: {} batch-read tensors are not Q3_K (first {first} {ty}); feed {mode:?}, \
             refusal {why:?}, want Steps and a refusal that names one: {}",
            offenders.len(),
            verdict(steps)
        );
        let same = call_is_steps(&mut m, &SLOT_PROMPTS[0])?;
        let rooms = feed_rooms(&mut m, hp)?;
        Ok(steps && same && rooms)
    }

    /// `--feed`'s shared clause: the loaded feed's prompt call of `ids` and a
    /// step answers the same last token the ids stepped one by one do. The
    /// batch is held to the reference within the prefill oracle's bands, not
    /// to the steps' bits (a prompt's caches differ by design: the chunk's
    /// planned words and the half-groups it leaves are the batch's own), so
    /// the token is the compared value and each side's top-1−top-2 margin is
    /// printed beside it — a differing token on a clear margin is a red, on a
    /// near-tie the oracle's known flip.
    fn call_is_steps(m: &mut Deepseek41Model, ids: &[u32]) -> Result<bool, GateError> {
        let (call, last) = ids.split_at(ids.len() - 1);
        m.reset()?;
        <Body as Prompt>::prompt(m, call)?;
        let called = m.step(last)?;
        let call_margin = top_margin(m)?;
        m.reset()?;
        let mut walked = 0;
        for id in ids {
            walked = m.step(std::slice::from_ref(id))?;
        }
        let walk_margin = top_margin(m)?;
        let same = called == walked;
        println!(
            "feed: the prompt call of {} ids and a step is the {} ids stepped (last token {} / {}, \
             top1-top2 margin {:.3} / {:.3}): {}",
            call.len(),
            ids.len(),
            called,
            walked,
            call_margin,
            walk_margin,
            verdict(same)
        );
        Ok(same)
    }

    /// The step's logits' top-1−top-2 margin, the prefill oracle's ruler of a
    /// compared token.
    fn top_margin(m: &mut Deepseek41Model) -> Result<f64, GateError> {
        let v = m.logits()?;
        let mut top = [0.0f64; 2];
        for x in &v {
            let x = f64::from(*x);
            if x > top[0] {
                top = [x, top[0]];
            } else if x > top[1] {
                top[1] = x;
            }
        }
        Ok(top[0] - top[1])
    }

    /// Positions of the `room` and `reset` clauses' prompt: past one 2 MiB page of the widest
    /// room (a ratio-2 stream's 512 B rows fill a page at 4,096 positions, a ratio-1 stream's
    /// 1,024 B rows at 2,048), inside the gate's `CTX_MAX`.
    const ROOM_WALK: usize = 4_224;

    /// The K/V rooms' clauses of `--feed` on the load `m` holds: `room`, `reset` and `shadow`.
    fn feed_rooms(m: &mut Deepseek41Model, hp: &Hparams) -> Result<bool, GateError> {
        const WHAT: &str = "gate_deepseek41_step feed rooms";
        let vocab = u64::try_from(hp.n_vocab)?;
        let ids: Vec<u32> = (0..ROOM_WALK as u64)
            .map(|i| u32::try_from((i * 7_919 + 13) % vocab))
            .collect::<Result<_, _>>()?;
        m.reset()?;
        <Body as Prompt>::prompt(m, &ids)?;
        // The rooms hold the rows the call reached on backed pages, and the shadows the rows of
        // every position the call wrote; a reset keeps the pages of the sequence it ends, the
        // next one (here empty) gives every page past its own reach back.
        let (held, shadow_held, roomed) = {
            let b = m.body(WHAT)?;
            (
                b.rooms_mapped(ids.len()),
                b.shadow_mapped(),
                b.shadow_host().roomed,
            )
        };
        let backed = held.card + held.host >= held.reached && held.reached > 0;
        m.reset()?;
        m.reset()?;
        let (ended, shadow_ended) = {
            let b = m.body(WHAT)?;
            (b.rooms_mapped(0), b.shadow_mapped())
        };
        let empty = ended.card + ended.host == 0 && (!roomed || shadow_ended == 0);
        println!(
            "feed: the rooms back {} B (card {} B, host {} B) for the {} B of {} ids' rows, the \
             ring shadows {shadow_held} B (rooms: {roomed}); after a reset of an empty sequence \
             {} B and {shadow_ended} B: {}",
            held.card + held.host,
            held.card,
            held.host,
            held.reached,
            ids.len(),
            ended.card + ended.host,
            verdict(backed && empty)
        );
        Ok(backed && empty && feed_shadow(m, hp)?)
    }

    /// `shadow`: a walk of steps past two windows, then a cut a few positions back that restores
    /// ring rows from the shadows: the same answers (each step's, as the first walk gave it) and
    /// the same snapshot as the run that was not cut, and, when the shadows are host rooms, rooms backed for every position walked and for
    /// fewer than the context's rows.
    fn feed_shadow(m: &mut Deepseek41Model, hp: &Hparams) -> Result<bool, GateError> {
        const WHAT: &str = "gate_deepseek41_step feed shadow";
        const BACK: usize = 8;
        let n = 2 * hp.window + 2 * BACK;
        m.reset()?;
        // Each step's answer, in order: the walk feeds a fixed cycle of ids, not its own
        // answers, so the steps after a cut are held to what the same steps answered the first
        // time.
        let mut first = Vec::with_capacity(n);
        for id in SLOT_PROMPTS[0].iter().cycle().take(n) {
            first.push(m.step(std::slice::from_ref(id))?);
        }
        let (ids, cut, held, roomed, full) = {
            let b = m.body(WHAT)?;
            let host = b.shadow_host();
            (
                b.history().to_vec(),
                b.keep_point(n - BACK),
                b.shadow_mapped(),
                host.roomed,
                host.bytes,
            )
        };
        if cut < hp.window || cut + 2 > n {
            return Err(format!(
                "the walk of {n} cuts back to {cut}: the clause needs a cut at or past the window \
                 of {} rows and two positions behind the end",
                hp.window
            )
            .into());
        }
        let before = snap_hash(m)?;
        m.rollback(u32::try_from(cut)?)?;
        let mut out = Vec::with_capacity(n - cut);
        for id in &ids[cut..n] {
            out.push(m.step(std::slice::from_ref(id))?);
        }
        let (fed, same) = (out == first[cut..n], snap_hash(m)? == before);
        let reached = n * hp.n_layer * hp.head_dim * size_of::<u16>();
        let lazy = !roomed || (held >= reached && held < full);
        println!(
            "feed: after {n} steps (ring window {}), a cut to {cut} restores ring rows from the \
             shadows; the {} ids stepped again answer {}, the snapshot {} the uncut run's; \
             shadows {} {held} B of {full} B for the {reached} B of {n} positions: {}",
            hp.window,
            n - cut,
            if fed { "the run's ids" } else { "other ids" },
            if same { "is" } else { "is not" },
            if roomed {
                "rooms back"
            } else {
                "are page-locked, all"
            },
            verdict(fed && same && lazy)
        );
        Ok(fed && same && lazy)
    }

    /// A digest of the model's snapshot, every part a save copies.
    fn snap_hash(m: &mut Deepseek41Model) -> Result<u64, GateError> {
        let mut h = DefaultHasher::new();
        body::snapshot(m)?.hash(&mut h);
        Ok(h.finish())
    }

    // ----------------------------------------------------------- the slots

    /// The two streams' prompts, of one length, each fed as one step.
    const SLOT_PROMPTS: [[u32; 8]; slots_gate::STREAMS] = [
        [4_096, 9_001, 12_345, 2_026, 777, 31_337, 1_234, 56_789],
        [
            10_000, 20_000, 30_000, 40_000, 50_000, 60_000, 70_000, 80_000,
        ],
    ];
    /// The positions each stream holds at the end of the harness's
    /// interleave: past the window ring's rows (the file's
    /// `attention.sliding_window`) and the largest compression ratio, both
    /// checked, so every ring wraps and every layer kind writes and reads its
    /// compressed rows.
    const SLOT_POSITIONS: usize = 160;

    /// The V4.1 body for the slot harness ([`slots_gate`]): the gate
    /// placement's load of `body::open_slots` at the serving context, the
    /// streams' prompts fed as steps, a slot's state the body's own snapshot
    /// digested (every part a save copies). `step_nodes` is the one-token
    /// step's node count once [`stagger_order`] has captured it, which H2's
    /// launch counts read ([`PassAdapter::slots_launches`]).
    struct SlotsV41<'a> {
        path: &'a str,
        inputs: &'a PlanInputs,
        cfg: &'a body::OpenCfg,
        step_nodes: std::cell::Cell<Option<usize>>,
    }

    impl SlotsAdapter for SlotsV41<'_> {
        type Body = Body;

        const STEPS: usize = SLOT_POSITIONS - SLOT_PROMPTS[0].len();
        const TAIL: usize = 8;
        /// `put_back`'s and `snap_cut_after_resume`'s continuations of slot 0:
        /// with the interleave's, H2's and H4's it gives `1 + STEPS + 4·TAIL`
        /// ids, past a solo of `1 + STEPS + 3·TAIL`.
        const CONTINUES: usize = 2;

        fn open(&self, slots: usize) -> Result<Deepseek41Model, GateError> {
            let slots = NonZeroUsize::new(slots).ok_or("a load of no sequence")?;
            let file = Split::open(self.path).map_err(|e| format!("open {}: {e}", self.path))?;
            let ctx = usize::try_from(CTX_MAX)?;
            Ok(body::open_slots(
                file,
                crate::gate_card::plan_gate,
                ctx,
                self.cfg,
                slots,
            )?)
        }

        fn rewind(&self, m: &mut Deepseek41Model) -> Result<(), GateError> {
            Ok(m.reset()?)
        }

        fn prompt(&self, m: &mut Deepseek41Model, stream: usize) -> Result<u32, GateError> {
            let ids = SLOT_PROMPTS.get(stream).ok_or_else(|| {
                format!("the V4.1 slots clauses run streams 0 and 1, not {stream}")
            })?;
            Ok(m.step(ids)?)
        }

        fn state_hash(&self, m: &mut Deepseek41Model) -> Result<u64, GateError> {
            let mut h = DefaultHasher::new();
            body::snapshot(m)?.hash(&mut h);
            Ok(h.finish())
        }

        /// Every layer's cache at the load's context, as `KvLayout` (the
        /// plan's owner of a layer's bytes) gives it.
        fn seq_bytes_derived(&self, _m: &Deepseek41Model) -> Result<Derived, GateError> {
            let layers = self.inputs.model.layers;
            let bytes: u64 = (0..layers)
                .map(|l| self.inputs.kv.layer_bytes(l, CTX_MAX))
                .sum();
            Ok(Derived {
                bytes: usize::try_from(bytes)?,
                terms: format!("Σ KvLayout::layer_bytes over {layers} layers at {CTX_MAX}"),
            })
        }

        fn seq_terms_bytes(&self, _m: &Deepseek41Model) -> Result<Option<usize>, GateError> {
            Ok(Some(usize::try_from(
                self.inputs.seq_terms().bytes(CTX_MAX, 1),
            )?))
        }

        /// H5's planter ([`SlotsAdapter::plant_refusal`]): the tier through
        /// the body's own mut path.
        fn plant_refusal(&self, m: &mut Deepseek41Model) -> Result<bool, GateError> {
            m.body_parts("gate_deepseek41_step slots")?
                .2
                .hybrid_mut()
                .plant_refusal("a planted refusal (the slots harness's seam)");
            Ok(true)
        }

        // H5's round of both slots is the default's, a select and a step a
        // slot: this body refuses a pass of several slots by name (its
        // per-slot host half is not built, `SlotRows::plan_slots`).

        /// H5's window: the tier's own refusal, read through the body's
        /// tier.
        fn tier_poisoned(&self, m: &mut Deepseek41Model) -> Result<bool, GateError> {
            Ok(m.body_parts("gate_deepseek41_step slots")?
                .2
                .hybrid()
                .refuse_if_poisoned("slots H5")
                .is_err())
        }
    }

    /// A pass of several slots on V4.1 is the pair pass's walk with each row
    /// bound to its slot's sequence ([`SlotsV41::step_nodes`]).
    impl PassAdapter for SlotsV41<'_> {
        /// None: a row of another slot binds that slot's stores, and every
        /// row runs the step's launches.
        fn added_slot_launches(&self, _m: &Deepseek41Model) -> Result<Launches, GateError> {
            Ok(Launches {
                n: 0,
                terms: "row 1 binds another slot's stores; the pass adds no launch".to_owned(),
            })
        }

        /// The pass's rows times the one-token step's nodes: every row runs
        /// the step's launches once (the pair pass's count, which the skew
        /// structure clause pins).
        fn slots_launches(
            &self,
            _m: &Deepseek41Model,
            key: &[(usize, usize)],
        ) -> Result<usize, GateError> {
            let step = self
                .step_nodes
                .get()
                .ok_or("the step's node count (stagger_order captures it before H2)")?;
            Ok(key.iter().map(|&(_, rows)| rows).sum::<usize>() * step)
        }
    }

    /// The `--slots` clauses (module header): the harness's contracts on a
    /// load whose plan counts two sequences, the V4.1 facts between its
    /// halves. G4 and G5's refusals before H2 move no slot (a capture runs
    /// nothing, a refusal runs nothing); G2 and G3 run passes and go after
    /// the V4.1 facts, G5's verify between them (a verify that runs is
    /// committed and cut back inside its line), and the feature tap last
    /// before H4, since a tap is never taken off.
    fn slots_run(
        path: &str,
        hp: &Hparams,
        inputs: &PlanInputs,
        cfg: &body::OpenCfg,
    ) -> Result<(), GateError> {
        let ratio = hp
            .layers
            .iter()
            .map(|k| k.ratio() as usize)
            .max()
            .unwrap_or(0);
        if SLOT_POSITIONS <= hp.window.max(ratio) {
            return Err(format!(
                "the slots streams' {SLOT_POSITIONS} positions do not run past the file's window \
                 of {} rows and its largest compression ratio {ratio}",
                hp.window
            )
            .into());
        }
        let adapter = SlotsV41 {
            path,
            inputs,
            cfg,
            step_nodes: std::cell::Cell::new(None),
        };
        // PIN(2026-10-05): the interleave, bytes and reset clauses this gate wrote
        // for V4.1 moved to slots_gate H1/H3/H4; H6/H7 (refusals, captures) are the
        // harness's for every body.
        let mut s = slots_gate::interleave(&adapter)?;
        let mut pass = stagger_line("G4 order", stagger_order(s.model(), &adapter));
        pass &= stagger_refusals(s.model(), hp, path);
        s.one_pass();
        pass &= past_the_plan(s.model())?;
        pass &= slot_plan(s.model(), inputs, cfg)?;
        pass &= put_back(&mut s)?;
        pass &= snap_cut_after_resume(&mut s, &adapter, cfg)?;
        pass &= snap_streamed(&mut s, &adapter)?;
        pass &= snap_refusals(&mut s, &adapter)?;
        pass &= snap_stream_fails(&mut s, &adapter)?;
        pass &= stagger_line("G2 stale ring", stagger_stale_ring(&mut s, hp));
        pass &= stagger_line("G5 verify", stagger_verify_refused(&mut s, &adapter));
        pass &= stagger_line("G3 fault", stagger_fault(&mut s));
        pass &= stagger_line("G5 tap", stagger_tap(&mut s));
        pass &= s.finish()?;
        if !pass {
            return Err(checks_failed());
        }
        println!("PASSED: gate_deepseek41_step");
        Ok(())
    }

    /// A sequence past the ones the load's plan counts, refused by name
    /// (`Slots::new_seq`): card and page-locked host memory nothing reserved.
    fn past_the_plan(m: &mut Deepseek41Model) -> Result<bool, GateError> {
        let n = slots_gate::STREAMS;
        let past = m.add_slots(n + 1);
        let refused = matches!(&past, Err(e) if e.to_string().contains(&format!(
            "of a plan that counts {n} slots"
        ))) && m.slots() == n;
        println!(
            "slots past the plan: add_slots({}) {}; slots {} {}",
            n + 1,
            match &past {
                Ok(()) => "made it".to_string(),
                Err(e) => format!("refused: {e}"),
            },
            m.slots(),
            verdict(refused)
        );
        Ok(refused)
    }

    /// The plan of two sequences against one: the card's kv class is each
    /// sequence's stores (`SeqTerms::plan_kv`), the host's ring shadows each
    /// sequence's page-locked shadows (Σ `KvLayout::shadow_bytes`, which
    /// the load's `Body::seq_shadow_bytes` holds), and one sequence is the
    /// plan every other clause loads by.
    fn slot_plan(
        m: &Deepseek41Model,
        inputs: &PlanInputs,
        cfg: &body::OpenCfg,
    ) -> Result<bool, GateError> {
        let n = slots_gate::STREAMS;
        let machine = crate::gate_card::plan_gate(inputs.model.layers);
        let one = inputs.plan(&machine, CTX_MAX, &cfg.place)?;
        let two = inputs.plan_with_slots(
            &machine,
            CTX_MAX,
            &cfg.place,
            NonZeroUsize::new(n).ok_or("a plan of no sequence")?,
        )?;
        let terms = inputs.seq_terms();
        let shadows: u64 = (0..inputs.model.layers)
            .map(|l| inputs.kv.shadow_bytes(l, CTX_MAX))
            .sum();
        let held = u64::try_from(m.body("gate_deepseek41_step slots")?.seq_shadow_bytes())?;
        let n = n as u64;
        let card = one.cards[0].kv_bytes == terms.plan_kv(CTX_MAX, 1)
            && two.cards[0].kv_bytes == terms.plan_kv(CTX_MAX, n);
        let host = held == shadows
            && one.host.shadow_bytes == shadows
            && two.host.shadow_bytes == n * shadows;
        println!(
            "slots plan: the card's kv class {} of one sequence, {} of {n} (SeqTerms::plan_kv \
             {} and {}); one sequence's page-locked shadows {held} (KvLayout sum {shadows}), \
             the host's {} of one sequence and {} of {n} {}",
            one.cards[0].kv_bytes,
            two.cards[0].kv_bytes,
            terms.plan_kv(CTX_MAX, 1),
            terms.plan_kv(CTX_MAX, n),
            one.host.shadow_bytes,
            two.host.shadow_bytes,
            verdict(card && host)
        );
        Ok(card && host)
    }

    /// The last slot's state saved (`body::snapshot`), the slot rewound and
    /// run on stream 0's prompt while slot 0 steps on, then put back
    /// (`body::resume`): slot 0's continuation and the last slot's are their
    /// solo runs'.
    fn put_back(s: &mut Interleaved<'_, SlotsV41<'_>>) -> Result<bool, GateError> {
        let last = slots_gate::STREAMS - 1;
        let m = s.model();
        m.select_slot(last)?;
        let saved = body::snapshot(m)?;
        m.reset()?;
        m.step(&SLOT_PROMPTS[0])?;
        let beside = s.continues(0)?;
        let m = s.model();
        m.select_slot(last)?;
        body::resume(m, &saved)?;
        let back = s.continues(last)?;
        println!(
            "slots put back: slot {last} saved at {} positions, rewound and run on stream 0's \
             prompt, put back: slot 0's next {} ids {} its solo run's, slot {last}'s next {} \
             ids {} its solo run's {}",
            saved.positions(),
            SlotsV41::TAIL,
            if beside { "are" } else { "are not" },
            SlotsV41::TAIL,
            if back { "are" } else { "are not" },
            verdict(beside && back)
        );
        Ok(beside && back)
    }

    /// The last slot's state through the byte form and a cut after it. At
    /// `n` positions its state hash is noted and its state saved
    /// (`body::save_state`); the slot is rewound and run on stream 0's prompt
    /// and as many greedy steps as reach past every shadow row the cut below
    /// restores, so none of those rows is the slot's own any more; the bytes
    /// are restored (`body::restore_state`): the slot stands at `n` with the
    /// hash before the save and grants the cuts it granted then. Then it is
    /// cut back to `k`, the largest point `Body::keep_why` grants at most
    /// `n − 2` whose step restores ring rows from the shadows of greedy steps
    /// (outside every hole, which the keep rule refuses), and fed its own ids
    /// from `k` to `n` again: they answer the ids its run gave, and the state
    /// hash at `n` is the one before the save. Slot 0's continuation is its
    /// solo run's. The residency is off, as the gate placement runs it: a card
    /// expert and a host expert are not one result bit for bit.
    fn snap_cut_after_resume(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
        cfg: &body::OpenCfg,
    ) -> Result<bool, GateError> {
        let (pass, detail) =
            snap_cut(s, a, cfg).unwrap_or_else(|e| (false, format!("a call failed: {e}")));
        println!("check snap cut after resume: {detail} {}", verdict(pass));
        Ok(pass)
    }

    /// [`snap_cut_after_resume`]'s verdict and its line.
    fn snap_cut(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
        cfg: &body::OpenCfg,
    ) -> Result<(bool, String), GateError> {
        const WHAT: &str = "gate_deepseek41_step snap_cut_after_resume";
        if cfg.body.residency != bloomery_gpu::host::swap::Residency::Off {
            return Err(format!(
                "a cut after a resume compares bits with the residency off; this load runs {:?}",
                cfg.body.residency
            )
            .into());
        }
        let last = slots_gate::STREAMS - 1;
        let next = s.last(last)?;
        let m = s.model();
        m.select_slot(last)?;
        let n = m.pos() as usize;
        let before = a.state_hash(m)?;
        let saved = body::snapshot(m)?;
        let (ids, grants, cut) = {
            let b = m.body(WHAT)?;
            let grants: Vec<usize> = (0..=n).map(|p| b.keep_point(p)).collect();
            (b.history().to_vec(), grants, SnapCut::of(b, &saved, n)?)
        };
        let k = cut.k;
        let reach = cut.restores.last().map_or(0, |r| r.end);
        let steps = reach.saturating_sub(SLOT_PROMPTS[0].len());
        let mut bytes = Vec::new();
        let written = body::save_state(m, &mut bytes)?;
        m.reset()?;
        let mut t = m.step(&SLOT_PROMPTS[0])?;
        for _ in 0..steps {
            t = m.step(&[t])?;
        }
        let over = m.pos() as usize;
        let restored = body::restore_state(m, &mut bytes.as_slice())?;
        if restored != n || m.pos() as usize != n {
            return Ok((
                false,
                format!(
                    "slot {last} saved at {n} positions ({written} B); restore_state put back \
                     {restored} positions and the slot stands at {}",
                    m.pos()
                ),
            ));
        }
        let back = a.state_hash(m)? == before;
        let cuts = {
            let b = m.body(WHAT)?;
            (0..=n).map(|p| b.keep_point(p)).eq(grants.iter().copied())
        };
        m.rollback(u32::try_from(k)?)?;
        let mut out = Vec::with_capacity(n - k);
        for &id in &ids[k..n] {
            out.push(m.step(&[id])?);
        }
        let want: Vec<u32> = ids[k + 1..n].iter().copied().chain([next]).collect();
        let fed = out == want;
        let at_n = m.pos() as usize == n && a.state_hash(m)? == before;
        let beside = s.continues(0)?;
        let rule = cut
            .why
            .map_or_else(|| "granted as asked".to_string(), |w| w.to_string());
        let pass = over >= reach && back && cuts && fed && at_n && beside;
        Ok((
            pass,
            format!(
                "slot {last} at n = {n}: save_state {written} B (SeqSnapshot::bytes {}); rewound, \
                 run on stream 0's prompt and {steps} steps to position {over}, {} the rows the \
                 cut restores (to {reach}); restore_state put back {restored} positions, the \
                 state hash {} the saved one, the cuts granted at 0..={n} {} those before the \
                 save; keep_why({}) = {k} ({rule}): the step at k = {k} restores ring rows {:?} \
                 from the shadows; the slot's ids {k}..{n} fed again answer {}, the \
                 state hash at {n} {} the one before the save; slot 0's next {} ids {} its solo \
                 run's",
                saved.bytes(),
                if over >= reach { "past" } else { "short of" },
                if back { "is" } else { "is not" },
                if cuts { "are" } else { "are not" },
                cut.asked,
                cut.restores,
                if fed {
                    "its run's ids".to_string()
                } else {
                    format!("{out:?}, not its run's {want:?}")
                },
                if at_n { "is" } else { "is not" },
                SlotsV41::TAIL,
                if beside { "are" } else { "are not" },
            ),
        ))
    }

    /// The cut [`snap_cut_after_resume`] makes.
    struct SnapCut {
        /// The point asked of `Body::keep_why`.
        asked: usize,
        /// The point it grants, and the rule that moved it below `asked`.
        k: usize,
        why: Option<body::KeepLimit>,
        /// The positions whose ring rows the step at `k` restores from the
        /// shadows, as runs.
        restores: Vec<std::ops::Range<usize>>,
    }

    impl SnapCut {
        /// On a body of `n` positions whose state `saved` is: walking down
        /// from `n − 2`, the first point `Body::keep_why` grants whose step
        /// restores ring rows, every one a greedy step's (past the prompt).
        fn of(b: &Body, saved: &body::SeqSnapshot, n: usize) -> Result<SnapCut, GateError> {
            let prompt = SLOT_PROMPTS[slots_gate::STREAMS - 1].len();
            let mut asked = n
                .checked_sub(2)
                .ok_or_else(|| format!("a slot of {n} positions has no point at n − 2"))?;
            loop {
                let (k, why) = b.keep_why(asked);
                let restores = saved.restores(k);
                if !restores.is_empty() && restores.iter().all(|r| r.start >= prompt) {
                    return Ok(SnapCut {
                        asked,
                        k,
                        why,
                        restores,
                    });
                }
                asked = k.checked_sub(1).ok_or_else(|| {
                    format!(
                        "no point below {n} whose step restores ring rows of greedy steps past \
                         the prompt's {prompt}"
                    )
                })?;
            }
        }
    }

    /// The byte form's refusals by name, through `body::restore_state` on the
    /// last slot's own saved bytes rewritten: another model file (a byte of
    /// the identity's path), another context (named with both counts),
    /// another slot count, another format, a pending restore that is no flag
    /// (a host part, read before the arrays), a stream one byte short, a byte
    /// past the state. Each is `StateFail::Refused` naming what differs.
    /// PIN(2026-11-27): a refusal in the header or the host parts leaves the
    /// slot at its position and state hash (nothing on the device touched); a
    /// refusal after them, in the arrays or at the stream's end, leaves the
    /// slot reset (position 0, a reset slot's state hash) because the arrays
    /// go to the card as they are read. After each of those the saved bytes
    /// are put back and the slot is the one it was. A resume of a host
    /// snapshot of another identity is the same check (`Body::load` runs it
    /// on the snapshot's header); a snapshot names the model it was taken of,
    /// and no other is made on this load.
    fn snap_refusals(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<bool, GateError> {
        let (pass, detail) =
            snap_refused(s, a).unwrap_or_else(|e| (false, format!("a call failed: {e}")));
        println!("check snap refusals: {detail} {}", verdict(pass));
        Ok(pass)
    }

    /// The saved bytes put back into the selected slot: it stands at `pos`
    /// with state hash `hash`.
    fn snap_put_back(
        m: &mut Deepseek41Model,
        a: &SlotsV41<'_>,
        bytes: &[u8],
        (pos, hash): (u32, u64),
    ) -> Result<bool, GateError> {
        let n = body::restore_state(m, &mut &*bytes)?;
        Ok(n == pos as usize && m.pos() == pos && a.state_hash(m)? == hash)
    }

    /// [`snap_refusals`]'s verdict and its line; a line per case before it.
    fn snap_refused(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<(bool, String), GateError> {
        let last = slots_gate::STREAMS - 1;
        let m = s.model();
        m.select_slot(last)?;
        let (pos, before) = (m.pos(), a.state_hash(m)?);
        let mut bytes = Vec::new();
        body::save_state(m, &mut bytes)?;
        m.reset()?;
        let fresh = a.state_hash(m)?;
        let back = snap_put_back(m, a, &bytes, (pos, before))?;
        let cases = SnapCase::rewrites(&bytes)?;
        let (mut named, mut stood, mut resets, mut again) = (0, 0, 0, 0);
        for SnapCase {
            case,
            bytes: rewritten,
            says,
            stage,
        } in &cases
        {
            let r = body::restore_state(m, &mut rewritten.as_slice());
            let ok = matches!(&r, Err(body::StateFail::Refused(e)) if e.to_string().contains(says));
            named += usize::from(ok);
            let at = (m.pos(), a.state_hash(m)?);
            let (want, how) = match stage {
                Left::Untouched => ((pos, before), "untouched"),
                Left::Reset => ((0, fresh), "reset"),
            };
            stood += usize::from(at == want);
            println!(
                "  snap refusals: {case}: {} {how} {} {}",
                match &r {
                    Ok(p) => format!("accepted, {p} positions put back"),
                    Err(e) => e.to_string(),
                },
                if at == want {
                    "as it must be"
                } else {
                    "NOT as it must be"
                },
                verdict(ok && at == want)
            );
            if matches!(stage, Left::Reset) {
                resets += 1;
                again += usize::from(snap_put_back(m, a, &bytes, (pos, before))?);
            }
        }
        Ok((
            back && named == cases.len() && stood == cases.len() && again == resets,
            format!(
                "slot {last}'s saved bytes rewritten {} ways, {named} refused by name; the slot \
                 stood as the contract says after {stood} (untouched in the header and the host \
                 parts, reset after them); the saved bytes put back after the {resets} resets \
                 {again} times, and into a reset slot {back}",
                cases.len()
            ),
        ))
    }

    // --------------------------------------------------------- the stagger

    /// The stagger's key: slots 0 and 1, one row each.
    const STAGGER: [(usize, usize); 2] = [(0, 1), (1, 1)];
    /// The verify pair's walk as a pass of several slots: slot 0's two rows.
    const SLOT0_PAIR: [(usize, usize); 1] = [(0, 2)];
    /// Where G5's route trace goes, as [`TRACE_DIR`]: it records nothing.
    const TRACE_STAGGER_DIR: &str = "target/route-trace-gate-stagger";

    /// A stagger clause's line, `check slots <name>: <detail> PASS|FAIL`, and
    /// its verdict; a call that failed inside the clause is its red, the error
    /// its detail, so every later clause still prints its line.
    fn stagger_line(name: &str, arm: Result<(bool, String), GateError>) -> bool {
        let (pass, detail) = arm.unwrap_or_else(|e| (false, format!("a call failed: {e}")));
        println!("check slots {name}: {detail} {}", verdict(pass));
        pass
    }

    /// What G4 compares of a captured node: its kind, a host node's sync mode,
    /// a kernel's entry and geometry.
    fn stagger_node(n: &NodeInfo) -> String {
        match &n.kernel {
            Some(k) => format!(
                "{} {} {:?} {:?}",
                kind_name(n.kind),
                k.name,
                k.grid,
                k.block
            ),
            None => format!("{} {:?}", kind_name(n.kind), n.host_sync),
        }
    }

    /// G4: the captured stagger's nodes, in enqueue order, are the captured
    /// one-slot two-row pass's (the verify pair's walk), and both hold twice
    /// the one-token step's (its capture's count, which H2's launch counts
    /// then read). The order of the two captures is load-bearing: the step
    /// port keeps one go record per chain, which each capture of a two-row
    /// pass writes again, so with the verify pair captured last the record is
    /// the pair's when H2's first captured passes replay this stagger capture
    /// — a stagger whose go order is not the pair's is served wrong there.
    fn stagger_order(
        m: &mut Deepseek41Model,
        a: &SlotsV41<'_>,
    ) -> Result<(bool, String), GateError> {
        let step = m.capture_step()?;
        a.step_nodes.set(Some(step));
        let n_stagger = m.capture_slots(&STAGGER)?;
        let n_pair = m.capture_slots(&SLOT0_PAIR)?;
        let stagger: Vec<String> = m
            .slots_graph_nodes(&STAGGER)?
            .iter()
            .map(stagger_node)
            .collect();
        let pair: Vec<String> = m
            .slots_graph_nodes(&SLOT0_PAIR)?
            .iter()
            .map(stagger_node)
            .collect();
        let same = stagger == pair;
        let count = n_stagger == n_pair && n_pair == 2 * step;
        let first = stagger
            .iter()
            .zip(&pair)
            .position(|(x, y)| x != y)
            .map_or_else(String::new, |i| {
                format!(" (first at node {i}: {} against {})", stagger[i], pair[i])
            });
        Ok((
            same && count,
            format!(
                "the captured stagger's {n_stagger} nodes {} the captured one-slot two-row pass's \
                 {n_pair} in order{first}; twice the step's {step} {count}; captured first, so H2's \
                 captured passes replay it under the pair's go record",
                if same { "are" } else { "are not" },
            ),
        ))
    }

    /// What a restore refused leaves of the slot ([`snap_refusals`]).
    #[derive(Clone, Copy)]
    enum Left {
        /// Refused in the header or the host parts: the slot is as it was.
        Untouched,
        /// Refused in the arrays or at the stream's end: the slot is reset.
        Reset,
    }

    /// A case [`snap_refusals`] restores: its bytes, the words its refusal
    /// must hold and what it leaves of the slot.
    struct SnapCase {
        case: &'static str,
        bytes: Vec<u8>,
        says: String,
        stage: Left,
    }

    impl SnapCase {
        /// The cases, each a rewrite of a saved state's `bytes`. The header's
        /// fields are found by walking the byte form's table (`body/snap.rs`):
        /// the tag (8 bytes), the format (u32), the architecture, the model
        /// file and the card (each a u32 length and its bytes), then counts
        /// (u64): the context, the slot count, the positions, the layers'
        /// start and end, five a layer, the shadow's width, the ring's
        /// slots, the state rings (a count, each ratio), the shadow's start,
        /// and three lists of runs; the host parts follow: the history, the
        /// slots' record, the pending restore.
        fn rewrites(bytes: &[u8]) -> Result<Vec<SnapCase>, GateError> {
            let at = |b: &[u8], i: usize, len: usize| -> Result<u64, GateError> {
                let f = b.get(i..i + len).ok_or("a state shorter than its header")?;
                Ok(f.iter().rev().fold(0, |v, &x| (v << 8) | u64::from(x)))
            };
            let put = |b: &mut [u8], i: usize, len: usize, v: u64| {
                b[i..i + len].copy_from_slice(&v.to_le_bytes()[..len]);
            };
            let format = 8;
            let arch = format + 4;
            let file = arch + 4 + usize::try_from(at(bytes, arch, 4)?)?;
            let card = file + 4 + usize::try_from(at(bytes, file, 4)?)?;
            let ctx = card + 4 + usize::try_from(at(bytes, card, 4)?)?;
            let slots = ctx + 8;
            let path = file + 4..card;
            let count =
                |i: usize| -> Result<usize, GateError> { Ok(usize::try_from(at(bytes, i, 8)?)?) };
            let positions = count(slots + 8)?;
            let layers = count(slots + 24)?
                .checked_sub(count(slots + 16)?)
                .ok_or("a state whose layers end before they start")?;
            let width = slots + 32 + 40 * layers;
            let ring = count(width + 8)?;
            let rings = count(width + 16)?;
            let mut slots_held = 0;
            for k in 0..rings {
                slots_held += count(width + 24 + 8 * k)?;
            }
            let mut i = width + 24 + 8 * rings + 8;
            for _ in 0..3 {
                i += 8 + 16 * count(i)?;
            }
            let restore = i + 4 * positions + 8 * (ring + slots_held);
            let mut other_file = bytes.to_vec();
            let end = path.end - 1;
            other_file[end] = if other_file[end] == b'X' { b'Y' } else { b'X' };
            let other_path = String::from_utf8_lossy(&other_file[path]).into_owned();
            let mut other_ctx = bytes.to_vec();
            let c = at(bytes, ctx, 8)? + 1;
            put(&mut other_ctx, ctx, 8, c);
            let mut other_slots = bytes.to_vec();
            let n = at(bytes, slots, 8)? + 1;
            put(&mut other_slots, slots, 8, n);
            let mut other_format = bytes.to_vec();
            let f = at(bytes, format, 4)? + 1;
            put(&mut other_format, format, 4, f);
            let mut no_flag = bytes.to_vec();
            if at(bytes, restore, 1)? > 1 {
                return Err("a pending restore that is already no flag".into());
            }
            no_flag[restore] = 2;
            let short = bytes[..bytes.len() - 1].to_vec();
            let mut long = bytes.to_vec();
            long.push(0);
            let case = |case, bytes, says, stage| SnapCase {
                case,
                bytes,
                says,
                stage,
            };
            Ok(vec![
                case(
                    "another model file",
                    other_file,
                    format!("a state of deepseek41 {other_path} on"),
                    Left::Untouched,
                ),
                case(
                    "another context",
                    other_ctx,
                    format!("a context of {c} positions, the load's {}", c - 1),
                    Left::Untouched,
                ),
                case(
                    "another slot count",
                    other_slots,
                    format!("plan counts {n} slots restored"),
                    Left::Untouched,
                ),
                case(
                    "another format",
                    other_format,
                    format!("format {f};"),
                    Left::Untouched,
                ),
                case(
                    "a pending restore of 2",
                    no_flag,
                    "a pending restore of 2".to_string(),
                    Left::Untouched,
                ),
                case(
                    "a short stream",
                    short,
                    "a short stream".to_string(),
                    Left::Reset,
                ),
                case(
                    "a byte past the state",
                    long,
                    "trailing bytes".to_string(),
                    Left::Reset,
                ),
            ])
        }
    }

    /// A stream that fails, on the last slot: `body::save_state` into a
    /// writer that takes half the state and then fails as a full disk does is
    /// `StateFail::Io`, never `Card`, which a server ends on, and leaves the
    /// model unpoisoned and the slot at its position and state hash, the next
    /// save writing the same bytes; `body::restore_state` from a reader that
    /// hands half the slot's own bytes and then fails as a closed pipe does is
    /// `StateFail::Io` too and leaves the model unpoisoned and reset.
    /// PIN(2026-11-27): the restore leaves the slot reset where it left it at
    /// its position and state hash, because the arrays go to the card as they
    /// are read; the saved bytes put back after it give the slot it was.
    fn snap_stream_fails(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<bool, GateError> {
        let (pass, detail) =
            snap_stream(s, a).unwrap_or_else(|e| (false, format!("a call failed: {e}")));
        println!("check snap stream fails: {detail} {}", verdict(pass));
        Ok(pass)
    }

    /// [`snap_stream_fails`]'s verdict and its line.
    fn snap_stream(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<(bool, String), GateError> {
        let last = slots_gate::STREAMS - 1;
        let m = s.model();
        m.select_slot(last)?;
        let (pos, before) = (m.pos(), a.state_hash(m)?);
        let mut bytes = Vec::new();
        body::save_state(m, &mut bytes)?;
        let half = bytes.len() / 2;
        let io = |r: &Result<(), body::StateFail>, kind: std::io::ErrorKind| matches!(r, Err(body::StateFail::Io(e)) if e.kind() == kind);
        let said = |r: &Result<(), body::StateFail>| match r {
            Ok(()) => "succeeded".to_string(),
            Err(e) => e.to_string(),
        };
        let save = body::save_state(m, &mut SnapFull { left: half }).map(|_| ());
        let saved_io = io(&save, std::io::ErrorKind::StorageFull);
        let healthy = m.poisoned().is_none() && m.pos() == pos && a.state_hash(m)? == before;
        let mut again = Vec::new();
        body::save_state(m, &mut again)?;
        let same = again == bytes;
        m.reset()?;
        let fresh = a.state_hash(m)?;
        let back = snap_put_back(m, a, &bytes, (pos, before))?;
        let broken = &mut SnapBroken {
            bytes: &bytes[..half],
        };
        let restore = body::restore_state(m, broken).map(|_| ());
        let restored_io = io(&restore, std::io::ErrorKind::BrokenPipe);
        let reset = m.poisoned().is_none() && m.pos() == 0 && a.state_hash(m)? == fresh;
        let after = snap_put_back(m, a, &bytes, (pos, before))?;
        Ok((
            saved_io && healthy && same && back && restored_io && reset && after,
            format!(
                "slot {last}'s state of {} B: a save into a writer full after {half} B {}, the \
                 model unpoisoned, at its position and state hash {healthy}, the next save's \
                 bytes the same {same}; a restore from a reader broken after {half} B {}, the \
                 model unpoisoned and reset (position 0, a reset slot's state hash) {reset}; \
                 the saved bytes put back after it give the slot's position {pos} and state \
                 hash {after} (and into a reset slot {back})",
                bytes.len(),
                said(&save),
                said(&restore),
            ),
        ))
    }

    /// A writer that keeps what it is given, counts its writes and the
    /// longest of them.
    #[derive(Default)]
    struct SnapCounted {
        data: Vec<u8>,
        writes: usize,
        longest: usize,
    }

    impl std::io::Write for SnapCounted {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.data.extend_from_slice(buf);
            self.writes += 1;
            self.longest = self.longest.max(buf.len());
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// The byte form streamed off the live slot is the byte form of a held
    /// snapshot of it, at every card chunk, and no write to the stream passes
    /// the writer's buffer; a restore at a chunk of 1002 bytes (seams inside
    /// every array) gives the slot back.
    fn snap_streamed(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<bool, GateError> {
        let (pass, detail) =
            snap_streamed_line(s, a).unwrap_or_else(|e| (false, format!("a call failed: {e}")));
        println!("check snap streamed: {detail} {}", verdict(pass));
        Ok(pass)
    }

    /// [`snap_streamed`]'s verdict and its line.
    fn snap_streamed_line(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<(bool, String), GateError> {
        use bloomery_gpu::checkpoint::bytes::{CARD_CHUNK, CHUNK};
        let last = slots_gate::STREAMS - 1;
        let m = s.model();
        m.select_slot(last)?;
        let (pos, before) = (m.pos(), a.state_hash(m)?);
        let mut oracle = SnapCounted::default();
        body::snapshot(m)?.write_state(&mut oracle)?;
        let mut pass = true;
        let mut rows = Vec::new();
        for chunk in [CARD_CHUNK, 4096, 1002] {
            let mut out = SnapCounted::default();
            let written = body::save_state_chunked(m, &mut out, chunk)?;
            let same = out.data == oracle.data && written == oracle.data.len() as u64;
            let bounded = out.longest <= CHUNK;
            pass &= same && bounded;
            rows.push(format!(
                "chunk {chunk} B: {} B in {} writes, the longest {} B, the snapshot's bytes {same}",
                out.data.len(),
                out.writes,
                out.longest
            ));
        }
        let n = body::restore_state_chunked(m, &mut oracle.data.as_slice(), 1002)?;
        let back = n == pos as usize && m.pos() == pos && a.state_hash(m)? == before;
        pass &= back;
        Ok((
            pass,
            format!(
                "slot {last} at {pos} positions, the snapshot path's {} B (writer buffer {CHUNK} \
                 B): {}; restored at a chunk of 1002 B the slot stands at its position and state \
                 hash {back}",
                oracle.data.len(),
                rows.join("; ")
            ),
        ))
    }

    /// Whether `r` is `entry`'s refusal by shape, its words holding `says`.
    fn stagger_shape_refusal<T>(r: &Result<T, GpuError>, entry: &str, says: &str) -> bool {
        matches!(r, Err(GpuError::Shape { what, detail }) if *what == entry && detail.contains(says))
    }

    /// Whether `r` is `entry`'s refusal by a missing state, naming `says`.
    fn stagger_state_refusal<T>(r: &Result<T, GpuError>, entry: &str, says: &str) -> bool {
        matches!(r, Err(GpuError::State { what, missing }) if *what == entry && missing.contains(says))
    }

    /// G5's refusals that run nothing, one line each: a pass of three rows,
    /// refused by the owner naming the body's bound 2
    /// (`SlotRows::MAX_ROWS`); a pass with a route trace attached (taken off
    /// after); a pass of one row of one slot, outside the two shapes the walk
    /// runs. No slot moves.
    fn stagger_refusals(m: &mut Deepseek41Model, hp: &Hparams, path: &str) -> bool {
        const PLAN: &str = "deepseek41 Body::plan_slots";
        let t = 1;
        let rows = (|| -> Result<(bool, String), GateError> {
            let p = stagger_positions(m)?;
            let r = m.step_slots(&[(0, &[t]), (1, &[t, t])]);
            let named = stagger_shape_refusal(
                &r,
                "GpuModel::step_slots",
                "holds at most 2 (SlotRows::MAX_ROWS)",
            );
            let kept = stagger_positions(m)? == p;
            Ok((
                named && kept,
                format!(
                    "a pass of slot 0's one row and slot 1's two refused naming the bound 2 \
                     {named}, the slots where they stood {kept}"
                ),
            ))
        })();
        let mut pass = stagger_line("G5 rows", rows);
        let trace = (|| -> Result<(bool, String), GateError> {
            let p = stagger_positions(m)?;
            let dir = std::env::current_dir()?.join(TRACE_STAGGER_DIR);
            free_trace_dir(&dir)?;
            attach_trace(m, &dir, hp, path)?;
            let r = m.step_slots(&[(0, &[t]), (1, &[t])]);
            let named = stagger_state_refusal(&r, PLAN, "route trace");
            let off = m
                .body_parts("gate_deepseek41_step stagger trace")?
                .2
                .hybrid_mut()
                .take_route_trace()
                .is_some();
            let kept = stagger_positions(m)? == p;
            Ok((
                named && off && kept,
                format!(
                    "a stagger with a route trace attached refused naming the trace {named}, the \
                     trace taken off {off}, the slots where they stood {kept}"
                ),
            ))
        })();
        pass &= stagger_line("G5 trace", trace);
        let shape = (|| -> Result<(bool, String), GateError> {
            let p = stagger_positions(m)?;
            let r = m.step_slots(&[(0, &[t])]);
            let named = stagger_shape_refusal(
                &r,
                PLAN,
                "two slots of one row each or one slot of two rows",
            );
            let kept = stagger_positions(m)? == p;
            Ok((
                named && kept,
                format!(
                    "a pass of slot 0's one row refused naming the two shapes the walk runs \
                     {named}, the slots where they stood {kept}"
                ),
            ))
        })();
        pass &= stagger_line("G5 shape", shape);
        pass
    }

    /// Both slots' positions, slot 0 selected after.
    fn stagger_positions(m: &mut Deepseek41Model) -> Result<[u32; 2], GateError> {
        m.select_slot(1)?;
        let p1 = m.pos();
        m.select_slot(0)?;
        Ok([m.pos(), p1])
    }

    /// `n` greedy steps on the selected slot from `first`: the ids, and the
    /// last step's logits.
    fn stagger_solo(
        m: &mut Deepseek41Model,
        first: u32,
        n: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), GateError> {
        let mut ids = Vec::with_capacity(n);
        let mut t = first;
        for _ in 0..n {
            t = m.step(&[t])?;
            ids.push(t);
        }
        Ok((ids, m.logits()?))
    }

    /// G2: slot 1 cut back to a point past the window that leaves its ring
    /// slots of the cut's window holding later rows (stale, restored from its
    /// shadows by the next refresh), slot 0 as the harness left it; then
    /// [`SlotsV41::TAIL`] staggered passes, each slot fed its own outputs, and
    /// each slot's solo run from the same state — slot 0 cut back to where it
    /// stood, slot 1 to the cut — gives the same ids and last logits, bit for
    /// bit. Slot 0 ends where the harness's record stands.
    fn stagger_stale_ring(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        hp: &Hparams,
    ) -> Result<(bool, String), GateError> {
        const WHAT: &str = "gate_deepseek41_step stagger_stale_ring";
        let tail = SlotsV41::TAIL;
        let window = hp.window;
        let last0 = s.last(0)?;
        let m = s.model();
        m.select_slot(1)?;
        let hist1 = m.body(WHAT)?.history().to_vec();
        let p1 = hist1.len();
        let cut = m.body(WHAT)?.keep_point(p1.saturating_sub(tail));
        if cut < window || cut + 2 > p1 {
            return Err(format!(
                "slot 1 at {p1} cuts back to {cut}: the clause needs a cut at or past the window \
                 of {window} rows and at least two positions behind"
            )
            .into());
        }
        let first1 = *hist1.get(cut).ok_or("slot 1's token at the cut")?;
        m.rollback(u32::try_from(cut)?)?;
        // The steps from `cut + 1` to `p1 − 1` overwrote the ring slots of
        // the cut's window rows `cut + 1 − window ..= cut − 1` they share.
        let stale = (p1 - cut - 1).min(window - 1);
        m.select_slot(0)?;
        let p0 = m.pos();
        let (mut a, mut b) = (last0, first1);
        let (mut got0, mut got1) = (Vec::with_capacity(tail), Vec::with_capacity(tail));
        for _ in 0..tail {
            let out = m.step_slots(&[(0, &[a]), (1, &[b])])?;
            let [x, y] = out.ids[..] else {
                return Err(format!("a stagger read back {} ids", out.ids.len()).into());
            };
            got0.push(x);
            got1.push(y);
            (a, b) = (x, y);
        }
        let logits = m.slots_logits()?;
        let [l0, l1] = &logits[..] else {
            return Err(format!("a stagger left {} rows of logits", logits.len()).into());
        };
        m.select_slot(0)?;
        m.rollback(p0)?;
        let (solo0, solo_l0) = stagger_solo(m, last0, tail)?;
        m.rollback(p0)?;
        m.select_slot(1)?;
        m.rollback(u32::try_from(cut)?)?;
        let (solo1, solo_l1) = stagger_solo(m, first1, tail)?;
        let ids = got0 == solo0 && got1 == solo1;
        let bits = bits_equal(l0, &solo_l0) && bits_equal(l1, &solo_l1);
        Ok((
            ids && bits,
            format!(
                "slot 1 cut from {p1} to {cut} ({stale} ring slots of its window stale [derived]), \
                 slot 0 at {p0}; {tail} staggered passes against each slot's solo run from \
                 the same state: ids {} and last logits {}",
                if ids { "equal" } else { "differ" },
                if bits { "bit for bit" } else { "differ" },
            ),
        ))
    }

    /// A writer that takes `left` bytes, then fails as a full disk does.
    struct SnapFull {
        left: usize,
    }

    impl std::io::Write for SnapFull {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.left == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::StorageFull,
                    "the disk is full",
                ));
            }
            let n = buf.len().min(self.left);
            self.left -= n;
            Ok(n)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// A reader that hands `bytes`, then fails as a closed pipe does.
    struct SnapBroken<'a> {
        bytes: &'a [u8],
    }

    impl std::io::Read for SnapBroken<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.bytes.is_empty() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "the pipe closed",
                ));
            }
            std::io::Read::read(&mut self.bytes, buf)
        }
    }

    /// G5's verify check: a verify of a stagger (`GpuModel::verify_slots`),
    /// asked with slot 1 selected, refused by name before anything runs —
    /// this body keeps a pass's rows whole (`SlotRows::SETTLES_PARTIAL_KEEP`),
    /// so no pass of several slots ever waits for its commit on it and no
    /// snapshot can save a waiting pass's rows. Slot 1 stays selected, and
    /// both slots stand where they stood with their state hashes. A verify
    /// that ran is committed whole and both slots cut back to where they
    /// stood (a cut of one position is always granted), so its red stays in
    /// this line.
    fn stagger_verify_refused(
        s: &mut Interleaved<'_, SlotsV41<'_>>,
        a: &SlotsV41<'_>,
    ) -> Result<(bool, String), GateError> {
        let (t0, t1) = (s.last(0)?, s.last(1)?);
        let m = s.model();
        let at = stagger_positions(m)?;
        // Both slots' state hashes, slot 1 selected after.
        let hashes = |m: &mut Deepseek41Model| -> Result<[u64; 2], GateError> {
            m.select_slot(0)?;
            let h0 = a.state_hash(m)?;
            m.select_slot(1)?;
            Ok([h0, a.state_hash(m)?])
        };
        let before = hashes(m)?;
        let read = m.verify_slots(&[(0, &[t0]), (1, &[t1])]);
        let named = stagger_shape_refusal(
            &read,
            "GpuModel::verify_slots",
            "SlotRows::SETTLES_PARTIAL_KEEP",
        );
        let selected = m.selected();
        if read.is_ok() {
            m.commit_slots(&[1, 1])?;
            let [p0, p1] = at;
            m.select_slot(1)?;
            m.rollback(p1)?;
            m.select_slot(0)?;
            m.rollback(p0)?;
        }
        let kept = stagger_positions(m)? == at && hashes(m)? == before;
        m.select_slot(0)?;
        Ok((
            named && selected == 1 && kept,
            format!(
                "a verify of slot 0's row and slot 1's on a body that keeps a pass's rows whole \
                 {named} ({}), so no pass waits for a commit a snapshot could save; slot \
                 {selected} selected after it; both slots where they stood with their state \
                 hashes {kept}",
                match &read {
                    Ok(_) => "ran".to_string(),
                    Err(e) => format!("refused: {e}"),
                },
            ),
        ))
    }

    /// G3: slot 0's layer-0 window-ring row of position `p0 − 1`, which the
    /// next step reads, set to NaN; a stagger then returns the fault at layer
    /// 0 and poisons both slots, the next pass refused naming "slots 0 and
    /// 1"; slot 0's reset lifts it from slot 0 alone (the next pass refused
    /// naming "slot 1"), and slot 1's clears the model. Slot 0 is then fed
    /// its history again from the reset: it gives its last id and stands
    /// where the harness's record stands.
    fn stagger_fault(s: &mut Interleaved<'_, SlotsV41<'_>>) -> Result<(bool, String), GateError> {
        const WHAT: &str = "gate_deepseek41_step stagger_fault";
        let (t0, t1) = (s.last(0)?, s.last(1)?);
        let m = s.model();
        m.select_slot(0)?;
        let p0 = m.pos() as usize;
        let hist0 = m.body(WHAT)?.history().to_vec();
        {
            let (gpu, _, body) = m.body_parts(WHAT)?;
            let stream = gpu.stream();
            let ring = body
                .state_mut(0)?
                .ok_or("the body does not run layer 0")?
                .ring;
            let (width, at) = (
                ring.cols(),
                p0.checked_sub(1).ok_or("slot 0 at 0")? % ring.rows(),
            );
            let mut host = ring.buf().to_host_vec(stream)?;
            host[at * width..(at + 1) * width].fill(NAN_F16);
            ring.buf_mut().copy_from_host(stream, &host)?;
        }
        let stagger = [(0, &[t0][..]), (1, &[t1][..])];
        let faulted = m.step_slots(&stagger);
        let layer0 = matches!(&faulted, Err(GpuError::Fault { fault, .. }) if fault.layer == 0);
        let both = matches!(m.step_slots(&stagger), Err(e) if e.to_string().contains("slots 0 and 1 are poisoned"));
        m.select_slot(0)?;
        m.reset()?;
        let one = matches!(m.step_slots(&stagger), Err(e) if e.to_string().contains("slot 1 is poisoned"));
        m.select_slot(1)?;
        m.reset()?;
        let cleared = m.poisoned().is_none() && m.step(&[t1]).is_ok();
        m.select_slot(0)?;
        let rebuilt = m.step(&hist0)? == t0 && m.pos() as usize == p0;
        Ok((
            layer0 && both && one && cleared && rebuilt,
            format!(
                "a stagger over slot 0's NaN ring row {} (the fault at layer 0 {layer0}); the next \
                 pass named slots 0 and 1 {both}; after slot 0's reset it named slot 1 {one}; \
                 after slot 1's the model ran clean {cleared}; slot 0 fed its {p0} tokens again \
                 gave its last id at {p0} {rebuilt}",
                match &faulted {
                    Ok(out) => format!("ran ({:?})", out.ids),
                    Err(e) => format!("returned \"{e}\""),
                },
            ),
        ))
    }

    /// G5's feature tap: slot 1 reset and the captures dropped (a tap goes on
    /// before any step and capture), the tap attached, then a stagger refused
    /// naming the tap with both slots where they stood. Last before H4: a tap
    /// is never taken off, and H4's steps run with it.
    fn stagger_tap(s: &mut Interleaved<'_, SlotsV41<'_>>) -> Result<(bool, String), GateError> {
        let t0 = s.last(0)?;
        let m = s.model();
        m.select_slot(1)?;
        m.reset()?;
        m.set_mode(StepMode::Eager);
        m.set_mode(StepMode::Graph);
        body::attach_features(m, &[1])?;
        let p = stagger_positions(m)?;
        let r = m.step_slots(&[(0, &[t0]), (1, &[t0])]);
        let named = stagger_state_refusal(&r, "deepseek41 Body::plan_slots", "feature tap");
        let kept = stagger_positions(m)? == p;
        Ok((
            named && kept,
            format!(
                "a stagger with a feature tap attached refused naming the tap {named}, the slots \
                 where they stood {kept}"
            ),
        ))
    }

    // ----------------------------------------------------------- the fault

    /// The fault case's prompt, fed one token a step.
    const FAULT_PROMPT: [u32; 3] = [1, 2, 3];
    /// Steps of a fault run: the prompt's, then greedy ones.
    const FAULT_STEPS: usize = 8;

    /// [`FAULT_STEPS`] steps from where the model stands: per step its token,
    /// the host tier's services and whether the tier's words were at rest
    /// after it; the first error ends the run.
    #[derive(Default)]
    struct FaultRun {
        tokens: Vec<u32>,
        served: Vec<u64>,
        rest: Vec<bool>,
        error: Option<String>,
    }

    impl FaultRun {
        /// Every step ran, served `services` layers and left the words at
        /// rest.
        fn served_all(&self, services: usize) -> bool {
            self.error.is_none()
                && self.tokens.len() == FAULT_STEPS
                && self.served.len() == FAULT_STEPS
                && self.served.iter().all(|&s| s == services as u64)
                && self.rest.iter().all(|&r| r)
        }
    }

    fn fault_run(m: &mut Deepseek41Model) -> Result<FaultRun, GateError> {
        const WHAT: &str = "gate_deepseek41_step fault_run";
        let mut run = FaultRun::default();
        let mut next = 0u32;
        for i in 0..FAULT_STEPS {
            let t = FAULT_PROMPT.get(i).copied().unwrap_or(next);
            let s0 = m.body(WHAT)?.hybrid().stats().served;
            let r = m.step(&[t]);
            let h = m.body(WHAT)?.hybrid();
            run.served.push(h.stats().served - s0);
            run.rest.push(h.words().at_rest());
            match r {
                Ok(tok) => {
                    run.tokens.push(tok);
                    next = tok;
                }
                Err(e) => {
                    run.error = Some(e.to_string());
                    break;
                }
            }
        }
        Ok(run)
    }

    /// The engine's step on a condemned state (the module doc's fault case).
    /// `services` is the host services a step makes: the gate plan puts every
    /// layer on the one card, and each layer's FFN piece hands its routed
    /// slots to the host tier once a step — one service per layer the plan
    /// places.
    fn fault_case(m: &mut Deepseek41Model, services: usize) -> Result<bool, GateError> {
        const WHAT: &str = "gate_deepseek41_step fault";
        m.reset()?;
        let fresh = fault_run(m)?;
        m.reset()?;
        let tok = m.step(&FAULT_PROMPT)?;
        {
            let (gpu, _, body) = m.body_parts(WHAT)?;
            let stream = gpu.stream();
            let ring = body
                .state_mut(0)?
                .ok_or("the body does not run layer 0")?
                .ring;
            let width = ring.cols();
            let mut host = ring.buf().to_host_vec(stream)?;
            host[..width].fill(NAN_F16);
            ring.buf_mut().copy_from_host(stream, &host)?;
        }
        let first = m.step(&[tok]);
        let poisoned = m.poisoned();
        let at_fault = m.body(WHAT)?.hybrid().words();
        let second = m.step(&[tok]);
        let resets0 = m.body(WHAT)?.hybrid().stats().resets;
        let reset = m.reset();
        let unpoisoned = m.poisoned().is_none();
        let h = m.body(WHAT)?.hybrid();
        let (st, after_reset) = (h.stats(), h.words());
        let poison = h
            .last_poison()
            .map_or_else(|| "none".to_string(), ToString::to_string);
        let after = fault_run(m)?;
        let faulted = match &first {
            Err(GpuError::Fault { fault, .. }) => Some(*fault),
            _ => None,
        };
        let refused = match (&second, faulted) {
            (Err(GpuError::Poisoned { fault, .. }), Some(f)) => *fault == f,
            _ => false,
        };
        let describe = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        // The refusal at layer 0 serves nothing and releases both rows'
        // counters; every one of the step's waits then drains through row
        // 0's, each taking one back, and the card makes every go.
        let n = u32::try_from(services)?;
        let released = at_fault.generation.wrapping_sub(at_fault.served) == n
            && at_fault.counters[..at_fault.rows]
                .iter()
                .enumerate()
                .all(|(r, &c)| c == if r == 0 { RELEASE - n } else { RELEASE });
        let pass = faulted.is_some_and(|f| f.layer == 0 && f.site().is_some())
            && poisoned == faulted
            && refused
            && released;
        println!(
            "fault nan_key layer=0: step {}; next {}; words at the fault {at_fault} (predicted: \
             generation {services} past served, counters [RELEASE - {services}, RELEASE] with \
             RELEASE = {RELEASE}) {released} {}",
            describe(&first),
            describe(&second),
            verdict(pass)
        );
        let lifted = reset.is_ok()
            && st.resets == resets0 + 1
            && st
                .last_poison
                .is_some_and(|p| p.kind == PoisonKind::Refused && p.layer == 0)
            && after_reset.at_rest()
            && after_reset.generation == at_fault.generation
            && unpoisoned;
        let served = fresh.served_all(services) && after.served_all(services);
        let same = after.tokens == fresh.tokens && after.tokens.get(2) == Some(&tok);
        let reset_pass = lifted && served && same;
        println!(
            "fault reset: {} resets={} last poison \"{poison}\" lifted {lifted}, words after it \
             {after_reset}; {FAULT_STEPS} steps after it served {:?} with the words at rest {:?}{} \
             (want {services} each: the gate plan's {services} layers on the one card, one host \
             service each; the fresh run {:?} {:?}) {served}; tokens {:?} = the fresh run's {:?} \
             bit for bit, token {tok} after the prompt {same} {}",
            match &reset {
                Ok(()) => "Ok".to_string(),
                Err(e) => format!("error \"{e}\""),
            },
            st.resets,
            after.served,
            after.rest,
            after
                .error
                .as_ref()
                .map_or_else(String::new, |e| format!(", then error \"{e}\"")),
            fresh.served,
            fresh.rest,
            after.tokens,
            fresh.tokens,
            verdict(reset_pass)
        );
        Ok(pass && reset_pass)
    }

    // --------------------------------------------------------- route trace

    /// The route trace case's request: a prompt of these ids, the last fed
    /// as a step after a prompt call of the others, then [`TRACE_GREEDY`]
    /// greedy steps.
    const TRACE_PROMPT: [u32; 6] = [1, 7_000, 23, 40_960, 512, 9];
    const TRACE_GREEDY: usize = 3;
    /// Where the case writes its set, beside the tree's build: replaced by
    /// the next run, and read by `tools/bloomery/route_trace.py check`.
    const TRACE_DIR: &str = "target/route-trace-gate";

    /// Where the recovery clause writes its set, as [`TRACE_DIR`].
    const TRACE_RECOVER_DIR: &str = "target/route-trace-gate-recover";
    /// The `# build` line of the sets this gate writes: the one mark by which
    /// it removes an earlier run's set.
    const TRACE_BUILD: &str = "gate_deepseek41_step";

    /// `dir` made free for a new trace: an earlier run's set of this gate —
    /// a route trace whose manifest names [`TRACE_BUILD`] — is removed; any
    /// other path there, one without a manifest, or one whose manifest
    /// cannot be read is refused by name and kept.
    fn free_trace_dir(dir: &std::path::Path) -> Result<(), GateError> {
        if !dir.exists() {
            return Ok(());
        }
        let path = dir.join("MANIFEST.tsv");
        let text = std::fs::read_to_string(&path).map_err(|e| {
            format!(
                "{} exists and its manifest cannot be read ({e}): not removing it",
                dir.display()
            )
        })?;
        let ours = text.starts_with("# router_trace — bloomery engine")
            && text.lines().any(|l| l == format!("# build\t{TRACE_BUILD}"));
        if !ours {
            return Err(format!(
                "{} exists and holds no route trace of this gate (# build {TRACE_BUILD}): not \
                 removing it",
                dir.display()
            )
            .into());
        }
        std::fs::remove_dir_all(dir).map_err(|e| format!("remove {}: {e}", dir.display()))?;
        Ok(())
    }

    /// The route trace's clause (the module doc): the traced run through
    /// the engine's captured step, the eager walk of the same tokens as its
    /// oracle, and the set on disk against both.
    fn route_trace_case(
        m: &mut Deepseek41Model,
        head: &mut Head,
        hp: &Hparams,
        path: &str,
    ) -> Result<bool, GateError> {
        const WHAT: &str = "gate_deepseek41_step route_trace";
        let dir = std::env::current_dir()?.join(TRACE_DIR);
        free_trace_dir(&dir)?;
        let n_layer = hp.n_layer;
        m.reset()?;
        attach_trace(m, &dir, hp, path)?;
        // A server's request: the prompt call (the session's, which marks
        // it), the last prompt id as a step, then greedy steps. The set is
        // read once while the trace is attached, and the trace is taken off
        // on every path.
        let (call, last) = TRACE_PROMPT.split_at(TRACE_PROMPT.len() - 1);
        let traced = (|| -> Result<(Vec<u32>, TraceSet), GateError> {
            <Body as Prompt>::prompt(m, call)?;
            let mut out = vec![m.step(last)?];
            slots_gate::greedy(m, &mut out, TRACE_GREEDY)?;
            Ok((out, TraceSet::read(&dir)?))
        })();
        let detached = m.body_parts(WHAT)?.2.hybrid_mut().take_route_trace();
        let (generated, open) = traced?;
        let written = detached.map_or(Ok(0), RouteTrace::finish)?;
        // The positions' input tokens: the prompt, then every generated
        // token but the last.
        let tokens: Vec<u32> = TRACE_PROMPT
            .iter()
            .copied()
            .chain(generated[..TRACE_GREEDY].iter().copied())
            .collect();

        // The oracle: the same tokens walked eagerly from a reset, the
        // router's own ids and the handoff's card places read at each MoE
        // seam.
        m.reset()?;
        let mut want_ids = vec![Vec::new(); n_layer];
        let mut want_kind = vec![Vec::new(); n_layer];
        let mut walked = Vec::new();
        {
            let (gpu, w, body) = m.body_parts(WHAT)?;
            for (pos, &t) in tokens.iter().enumerate() {
                let input = body.decode_input(t, u32::try_from(pos)?)?;
                body.refresh(gpu.stream(), &input)?;
                let mut seen = 0usize;
                let mut observe = |gpu: &Gpu, seam: Seam<'_>| -> Result<(), GpuError> {
                    if let Seam::Ffn { layer, taps, .. } = seam {
                        let stream = gpu.stream();
                        stream.synchronize()?;
                        let ids = taps.router.ids.to_host_vec(stream)?;
                        let sel = taps.sel.to_host_vec(stream)?;
                        if let (Some(i), Some(s), Some(wi), Some(wk)) = (
                            ids.get(..N_USED),
                            sel.get(..N_USED),
                            want_ids.get_mut(layer),
                            want_kind.get_mut(layer),
                        ) {
                            wi.extend_from_slice(i);
                            wk.extend(s.iter().map(|&p| match Slot::of(p) {
                                Slot::Host => KIND_HOST,
                                Slot::Tier { .. } => KIND_TIER,
                                Slot::Card(_) => KIND_CARD,
                            }));
                            seen += 1;
                        }
                    }
                    Ok(())
                };
                body.enqueue_observed(gpu, w, head, &mut observe)?;
                gpu.stream().synchronize()?;
                if seen != n_layer {
                    return Err(format!(
                        "the eager walk at position {pos} showed {seen} MoE seams, not {n_layer}"
                    )
                    .into());
                }
                walked.push(head.token(gpu)?);
            }
        }
        m.reset()?;
        let slots = m.body(WHAT)?.hybrid().slots();

        let set = TraceSet::read(&dir)?;
        let rows = tokens.len();
        let n = Some(rows as u64);
        let shape = set.tokens == rows as u64
            && set.positions == n
            && set.complete == n
            && written == rows as u64
            && set.n_used == N_USED
            && set.ids.len() == n_layer;
        println!(
            "route trace shape: {} positions on disk (manifest tokens, positions {:?}, complete {:?}, \
             writer {written}) of {} layers x {} ids; want {rows} = prompt call {} + {} steps, \
             {n_layer} x {N_USED} {}",
            set.tokens,
            set.positions,
            set.complete,
            set.ids.len(),
            set.n_used,
            call.len(),
            1 + TRACE_GREEDY,
            verdict(shape)
        );
        let sealed = open.tokens == rows as u64 && open.positions == n && open.complete.is_none();
        println!(
            "route trace complete: attached, the set on disk holds {} positions (# positions {:?}) \
             and # complete {:?}; want {rows} and none until the writer finishes {}",
            open.tokens,
            open.positions,
            open.complete,
            verdict(sealed)
        );
        let want_call = (0u64, call.len() as u64, rows as u64, 0u32);
        let marks = set.calls == [want_call];
        println!(
            "route trace marks: call rows {:?} (first, prompt_call, end, pos0); want [{want_call:?}]: \
             positions 0..{} the prompt call's, {} the prompt's last id as a step, {}..{rows} \
             greedy {}",
            set.calls,
            call.len(),
            call.len(),
            call.len() + 1,
            verdict(marks)
        );
        let mut first_bad = None;
        let mut kinds_bad = None;
        let mut slots_bad = None;
        for l in 0..n_layer.min(set.ids.len()) {
            let (got, kinds) = (&set.ids[l], &set.kinds[l]);
            for p in 0..rows {
                let span = p * N_USED..(p + 1) * N_USED;
                let want: Vec<u16> = want_ids[l]
                    .get(span.clone())
                    .unwrap_or_default()
                    .iter()
                    .map(|&v| u16::try_from(v).unwrap_or(u16::MAX))
                    .collect();
                let g = got.get(span.clone()).unwrap_or_default();
                if first_bad.is_none() && g != want.as_slice() {
                    first_bad = Some(format!(
                        "layer {l} position {p}: trace {g:?}, router {want:?}"
                    ));
                }
                let k = kinds.get(span.clone()).unwrap_or_default();
                let walk = want_kind[l].get(span).unwrap_or_default();
                if kinds_bad.is_none() && k != walk {
                    kinds_bad = Some(format!(
                        "layer {l} position {p}: kinds {k:?}, the walk's handoff {walk:?}"
                    ));
                }
                for (&id, &kind) in g.iter().zip(k) {
                    let by_map = match slots.slot(l, u32::from(id)) {
                        Some(Slot::Card(_)) => Some(KIND_CARD),
                        Some(Slot::Tier { .. }) => Some(KIND_TIER),
                        Some(Slot::Host) => Some(KIND_HOST),
                        None => None,
                    };
                    if slots_bad.is_none() && by_map != Some(kind) {
                        slots_bad = Some(format!(
                            "layer {l} position {p} expert {id}: kind {kind}, slot map {by_map:?}"
                        ));
                    }
                }
            }
        }
        let ids_ok = shape && first_bad.is_none();
        println!(
            "route trace ids: every position x layer = the eager walk's router ids {} {}",
            first_bad.as_deref().unwrap_or("(all equal)"),
            verdict(ids_ok)
        );
        let kinds_ok = shape && kinds_bad.is_none() && slots_bad.is_none();
        println!(
            "route trace slots: each kind the one the walk's handoff placed (C its card, T its tier, H \
             the host), and the slot map's {} {} {}",
            kinds_bad.as_deref().unwrap_or("(handoff places agree)"),
            slots_bad.as_deref().unwrap_or("(slot map agrees)"),
            verdict(kinds_ok)
        );
        let same = walked[TRACE_PROMPT.len() - 1..] == generated[..];
        println!(
            "route trace tokens: traced run {generated:?}, eager walk {:?} {}",
            &walked[TRACE_PROMPT.len() - 1..],
            verdict(same)
        );
        println!("route trace set: {}", dir.display());
        Ok(shape && sealed && marks && ids_ok && kinds_ok && same)
    }

    /// A new route trace of `hp`'s layers into `dir`, attached to the host
    /// tier, its header the gate's.
    fn attach_trace(
        m: &mut Deepseek41Model,
        dir: &std::path::Path,
        hp: &Hparams,
        path: &str,
    ) -> Result<(), GateError> {
        let header = TraceHeader {
            model: PathBuf::from(path),
            arch: "deepseek41".to_owned(),
            build: TRACE_BUILD.to_owned(),
            n_expert: hp.experts.n_expert,
            n_used: hp.experts.n_used,
            first_layer: 0,
            n_layer: hp.n_layer,
            extra: vec![("placement".to_owned(), "gate".to_owned())],
        };
        let trace = RouteTrace::create(dir, header)?;
        m.body_parts("gate_deepseek41_step route_trace")?
            .2
            .hybrid_mut()
            .attach_route_trace(trace)?;
        Ok(())
    }

    /// The layer whose window ring the recovery clause poisons: past layer
    /// 0, so the refused step has served (and recorded) a layer first.
    const RECOVER_LAYER: usize = 1;

    /// The route trace's recovery clause (the module doc): a prompt call a
    /// step refuses before it runs an id, then a good one; a step refused
    /// between two layers, a reset, then a good prompt call. Every call goes
    /// through the session's prompt call; the set holds the two good calls'
    /// positions, the second the first's ids again.
    fn route_trace_recover_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        path: &str,
    ) -> Result<bool, GateError> {
        const WHAT: &str = "gate_deepseek41_step route_trace recover";
        let dir = std::env::current_dir()?.join(TRACE_RECOVER_DIR);
        free_trace_dir(&dir)?;
        let (call, last) = TRACE_PROMPT.split_at(TRACE_PROMPT.len() - 1);
        let bad = u32::try_from(hp.n_vocab)?;
        m.reset()?;
        attach_trace(m, &dir, hp, path)?;
        let describe = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        let run = (|| -> Result<(Vec<String>, bool), GateError> {
            // The id past the vocabulary is refused on the host before its
            // launch: the call runs none of its one id.
            let refused = <Body as Prompt>::prompt(m, &[bad]);
            let after_refused = <Body as Prompt>::prompt(m, call);
            {
                let (gpu, _, body) = m.body_parts(WHAT)?;
                let stream = gpu.stream();
                let ring = body
                    .state_mut(RECOVER_LAYER)?
                    .ok_or("the body does not run the recovery layer")?
                    .ring;
                let width = ring.cols();
                let mut host = ring.buf().to_host_vec(stream)?;
                host[..width].fill(NAN_F16);
                ring.buf_mut().copy_from_host(stream, &host)?;
            }
            let cut = m.step(last);
            let mid = m
                .body(WHAT)?
                .hybrid()
                .stats()
                .last_poison
                .is_some_and(|p| p.kind == PoisonKind::Refused && p.layer == RECOVER_LAYER);
            let reset = m.reset();
            let after_reset = <Body as Prompt>::prompt(m, call);
            let ok = refused.is_err()
                && after_refused.is_ok()
                && cut.is_err()
                && mid
                && reset.is_ok()
                && after_reset.is_ok();
            let lines = vec![
                format!("prompt [{bad}] {}", describe(&refused)),
                format!("then the prompt {}", describe(&after_refused)),
                format!(
                    "a step with layer {RECOVER_LAYER}'s ring poisoned {} (refused at that \
                     layer: {mid})",
                    describe(&cut)
                ),
                match &reset {
                    Ok(()) => "reset Ok".to_owned(),
                    Err(e) => format!("reset error \"{e}\""),
                },
                format!("then the prompt {}", describe(&after_reset)),
            ];
            Ok((lines, ok))
        })();
        let detached = m.body_parts(WHAT)?.2.hybrid_mut().take_route_trace();
        let (lines, ran) = run?;
        let written = detached.map_or(Ok(0), RouteTrace::finish)?;
        m.reset()?;
        println!("route trace recover: {} {}", lines.join("; "), verdict(ran));
        let set = TraceSet::read(&dir)?;
        let k = call.len();
        let rows = 2 * k;
        let want_calls = [
            (0u64, k as u64, k as u64, 0u32),
            (k as u64, k as u64, rows as u64, 0u32),
        ];
        let again = set.ids.len() == hp.n_layer
            && set.ids.iter().zip(&set.kinds).all(|(ids, kinds)| {
                let (a, b) = ids.split_at(ids.len().min(k * N_USED));
                let (c, d) = kinds.split_at(kinds.len().min(k * N_USED));
                a == b && c == d
            });
        let held = set.tokens == rows as u64
            && set.complete == Some(rows as u64)
            && written == rows as u64
            && set.calls == want_calls
            && again;
        println!(
            "route trace recover set: {} positions (complete {:?}, writer {written}), call rows {:?}; \
             want {rows}, [{:?}, {:?}] (the refused call dropped, the cut position never written), \
             the second call's ids and kinds the first's on every layer {again} {}",
            set.tokens,
            set.complete,
            set.calls,
            want_calls[0],
            want_calls[1],
            verdict(held)
        );
        Ok(ran && held)
    }

    /// The output norm's gain, whose first value the fault-behind-an-error
    /// case sets to NaN and puts back.
    const HEAD_GAIN: &str = "output_norm.weight";

    /// Write `bytes` over the first value of [`HEAD_GAIN`] and return the
    /// bytes it replaced.
    fn patch_head_gain(m: &mut Deepseek41Model, bytes: [u8; 4]) -> Result<[u8; 4], GateError> {
        let (gpu, w, _) = m.body_parts("gate_deepseek41_step patch_head_gain")?;
        let Some(DevWeight::F32 { w: gain, .. }) = w.get(HEAD_GAIN) else {
            return Err(format!("{HEAD_GAIN} is not resident as F32").into());
        };
        patch_bytes(gpu.stream(), gain.buf(), 0, bytes)
    }

    /// A step that faults and then fails for another reason (the module
    /// doc's second fault case). `hp.n_vocab` is one past the embedding
    /// table's rows, which the engine's step rows check against it.
    fn fault_behind_error_case(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        split: &Split,
    ) -> Result<bool, GateError> {
        let bad = u32::try_from(hp.n_vocab)?;
        // The NaN norm row reaches the head's q8_1 quantizer, which raises `quant_column`; a
        // head whose gemv reads f32 rows (Q8_0, BF16) has no quantizer, and its argmax raises
        // `logit` on the first non-finite logit.
        let site = match type_of(split, &names::output())? {
            GgmlType::Q8_0 | GgmlType::BF16 => FaultSite::Logit,
            _ => FaultSite::QuantColumn,
        };
        let want = Fault::at(LAYER_HEAD, site);
        m.reset()?;
        let clean = m.step(&FAULT_PROMPT)?;
        m.reset()?;
        let old = patch_head_gain(m, f32::NAN.to_le_bytes())?;
        let first = m.step(&[FAULT_PROMPT[0], bad]);
        let (at, poisoned) = (m.pos(), m.poisoned());
        patch_head_gain(m, old)?;
        let next = m.step(&[FAULT_PROMPT[1]]);
        let reset = m.reset();
        let unpoisoned = m.poisoned().is_none();
        let again = m.step(&FAULT_PROMPT);
        m.reset()?;
        let describe = |r: &Result<u32, GpuError>| match r {
            Ok(t) => format!("token {t}"),
            Err(e) => format!("error \"{e}\""),
        };
        // The fault is the step's error, and the refusal of the second id,
        // which the fault word was read behind, rides along by name.
        let named = matches!(&first, Err(GpuError::Fault { fault, behind: Some(b), .. })
            if *fault == want
                && matches!(**b, GpuError::Shape { what: "StepRows::fill", .. }));
        let refused = matches!(&next, Err(GpuError::Poisoned { fault, .. }) if *fault == want);
        let cleared = reset.is_ok() && unpoisoned && matches!(&again, Ok(t) if *t == clean);
        let pass = named && at == 1 && poisoned == Some(want) && refused && cleared;
        println!(
            "fault behind an error: NaN in {HEAD_GAIN}[0], a step of [{}, {bad}] (want the fault \
             {want} at the first token's head, then the second id refused before its launch, that \
             refusal behind the fault): \
             step {} at position {at} (want 1), poisoned {}; next step with the gain put back {} \
             (want refused as poisoned); reset {}, the prompt again {} (clean token {clean}) {}",
            FAULT_PROMPT[0],
            describe(&first),
            poisoned.map_or_else(|| "none".to_string(), |f| f.to_string()),
            describe(&next),
            match &reset {
                Ok(()) => "Ok".to_string(),
                Err(e) => format!("error \"{e}\""),
            },
            describe(&again),
            verdict(pass)
        );
        Ok(pass)
    }

    // ------------------------------------------------------- the set's state

    /// One decode-step set: its manifest, the step, the host plan of it and
    /// the indexer's `top_k` ik ran with.
    struct Set {
        name: &'static str,
        man: RefManifest,
        pos: u32,
        token: u32,
        before: Vec<u32>,
        plan: StepPlan,
        top_k: usize,
    }

    /// The top-k override in a set's `# flags` — ik's `--override-kv
    /// <arch>.attention.indexer.top_k=int:<n>` — if there is one
    /// (`gate_deepseek41_index.rs` `top_k_override`).
    fn top_k_override(flags: &str) -> Result<Option<usize>, GateError> {
        let key = format!("{}.attention.indexer.top_k=int:", Arch::Deepseek41.name());
        let mut it = flags.split_whitespace();
        let mut found = None;
        while let Some(tok) = it.next() {
            if tok == "--override-kv" {
                let kv = it.next().ok_or("# flags: --override-kv without a value")?;
                if let Some(v) = kv.strip_prefix(key.as_str()) {
                    found = Some(v.parse::<usize>()?);
                }
            }
        }
        Ok(found)
    }

    /// ik's dump of the fixture file `name`, opened through `tier::fixture_set` for the
    /// fixture-oracle clause named; the head's argmax is excused as a tie band.
    fn open_set(
        split: &Split,
        hp: &Hparams,
        name: &'static str,
        clause: &str,
    ) -> Result<Set, GateError> {
        let man = RefManifest::open(&tier::fixture_set(clause, &fx::IK, name)?, &fx::IK)?;
        let (pos, tokens, before) = man.step()?;
        let (tokens, before) = (tokens.to_vec(), before.to_vec());
        let ctx = man
            .header
            .ctx
            .unwrap_or((before.len() + tokens.len()) as u64);
        let planner = Planner::from_file(split, hp, ctx)?;
        let mut plan = StepPlan::default();
        planner.plan_into(&tokens, pos, &before, &mut plan)?;
        if tokens.len() != 1 {
            return Err(format!("{name}: a step of {} tokens", tokens.len()).into());
        }
        let top_k = match man.header.flags.as_deref() {
            Some(flags) => top_k_override(flags)?,
            None => None,
        };
        println!(
            "set {name}: {} (build {}) position {pos} token {} ctx {ctx}{}",
            man.dir.display(),
            man.build.as_deref().unwrap_or("-"),
            tokens[0],
            top_k.map_or(String::new(), |k| format!(" top_k {k} (overridden)"))
        );
        Ok(Set {
            name,
            man,
            pos,
            token: tokens[0],
            before,
            plan,
            top_k: top_k.unwrap_or(hp.indexer.top_k),
        })
    }

    fn f32s(man: &RefManifest, row: &RefRow) -> Result<Vec<f32>, GateError> {
        Ok(ref_tensor_logical_in(&man.dir, row)?)
    }

    fn named(man: &RefManifest, name: &str) -> Result<Vec<f32>, GateError> {
        f32s(man, man.tensor(name, 0)?)
    }

    /// Tensor row `name`/0, made by `op`, with its position.
    fn node<'m>(
        man: &'m RefManifest,
        name: &str,
        op: &str,
    ) -> Result<(usize, &'m RefRow), GateError> {
        let (at, r) = man.tensor_at(name, 0)?;
        if r.op != op {
            return Err(format!("{}: {name} is {}, want {op}", man.dir.display(), r.op).into());
        }
        Ok((at, r))
    }

    /// One layer's state before the step, in the body's layout.
    struct LayerState {
        ring: Vec<u16>,
        rows: Option<Vec<u16>>,
        keys: Option<Vec<u16>>,
        comp: Option<(Vec<f32>, Vec<f32>)>,
    }

    /// A cache of compressed rows or index keys as the set holds it: ik's
    /// cache after its write this step (`write`, a `SET_ROWS`) or, where the
    /// step writes none, the leaf the view `view` reads, before the step;
    /// `None` when the set has neither. The rows the step does not write are
    /// the state before it either way.
    fn cache_rows(
        man: &RefManifest,
        write: &str,
        view: &str,
    ) -> Result<Option<Vec<u16>>, GateError> {
        if let Ok((_, w)) = node(man, write, "SET_ROWS") {
            return Ok(Some(widened_f16_rows_in(&man.dir, w)?));
        }
        match node(man, view, "VIEW") {
            Ok((_, v)) => {
                let leaf = v.src0.as_deref().ok_or("a cache view has no src0")?;
                Ok(Some(widened_f16_rows_in(&man.dir, man.input(leaf, 0)?)?))
            }
            Err(_) => Ok(None),
        }
    }

    /// `n_vis` rows of `width` from `from` into a cache of `cap` rows, every
    /// other row — and the step's written row `written` — f16 NaN.
    fn seat_rows(
        from: &[u16],
        width: usize,
        cap: usize,
        n_vis: usize,
        written: Option<usize>,
    ) -> Vec<u16> {
        let mut rows = vec![NAN_F16; cap * width];
        for r in (0..n_vis).filter(|&r| Some(r) != written) {
            rows[r * width..(r + 1) * width].copy_from_slice(&from[r * width..(r + 1) * width]);
        }
        rows
    }

    /// Every layer's state the set's prefill left: the window ring from
    /// ik's raw cache, a compressor's rows before its write this step, and
    /// above ratio 1 the compressor's ring (the attention piece's gate's
    /// lookups, `gate_deepseek41_chain_attn.rs` `load_case`/`load_comp`).
    fn set_state(set: &Set, hp: &Hparams) -> Result<Vec<LayerState>, GateError> {
        let man = &set.man;
        let width = hp.head_dim;
        let pos = set.pos as usize;
        let len = (set.plan.pos[0] - set.plan.raw_first[0] + 1) as usize;
        let ctx_max = usize::try_from(CTX_MAX)?;
        let ring_rows = hp.window.min(ctx_max);
        let first = pos + 1 - len;
        let mut out = Vec::with_capacity(hp.n_layer);
        for (l, kind) in hp.layers.iter().enumerate() {
            let before = widened_f16_rows_in(&man.dir, man.input(&format!("cache_k_l{l}"), 0)?)?;
            let mut ring = vec![NAN_F16; ring_rows * width];
            for c in first..pos {
                let slot = c % ring_rows;
                ring[slot * width..(slot + 1) * width]
                    .copy_from_slice(&before[c * width..(c + 1) * width]);
            }
            let (rows, keys, comp) = match (kind.stream, kind.compressor) {
                (Some(st), Some(c)) if st.kv_source == l => {
                    let s = stream_index(&set.plan, st.ratio)?;
                    let tag = STREAMS[s];
                    let pst = &set.plan.streams[s];
                    // Where the step selects, `{tag}_k-L` is the gathered
                    // rows, not a view of the cache.
                    let pre = match node(man, &format!("{tag}_k-{l}"), "VIEW") {
                        Ok((_, view)) => {
                            let leaf = view.src0.as_deref().ok_or("the rows view has no src0")?;
                            widened_f16_rows_in(&man.dir, man.input(leaf, 0)?)?
                        }
                        Err(_) => cache_rows(man, &format!("{tag}_k_write-{l}"), "-")?
                            .ok_or_else(|| format!("layer {l}: no cache of compressed rows"))?,
                    };
                    let n_vis = pst.n_visible[0] as usize;
                    let written = pst.state_write.first().map(|&w| w as usize);
                    let cap = ctx_max.div_ceil(st.ratio as usize);
                    let rows = seat_rows(&pre, width, cap, n_vis, written);
                    let keys = if kind.index_keys {
                        cache_rows(man, &format!("lid_k_write-{l}"), &format!("lid_k-{l}"))?
                            .map(|k| seat_rows(&k, hp.indexer.head_dim, cap, n_vis, written))
                    } else {
                        None
                    };
                    let comp = if c.gated && st.ratio > 1 {
                        Some(comp_ring(man, l, tag, st.ratio as usize, width)?)
                    } else {
                        None
                    };
                    (Some(rows), keys, comp)
                }
                _ => (None, None, None),
            };
            out.push(LayerState {
                ring,
                rows,
                keys,
                comp,
            });
        }
        Ok(out)
    }

    /// The plan's stream of ratio `ratio`.
    fn stream_index(plan: &StepPlan, ratio: u32) -> Result<usize, GateError> {
        plan.streams
            .iter()
            .position(|s| s.ratio == ratio)
            .ok_or_else(|| format!("the plan has no stream of ratio {ratio}").into())
    }

    /// A ratio-`r` compressor's ring before the step: the f32 input of its
    /// shape the sources' CONCAT touches first, or the persist's when no
    /// group completes.
    fn comp_ring(
        man: &RefManifest,
        l: usize,
        tag: &str,
        r: usize,
        width: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), GateError> {
        let ring_ne = [width as u64, r as u64, 1, 1];
        let by_src0 = |src0: &str| {
            man.tensors
                .iter()
                .find(|t| t.op == "MUL_MAT" && t.src0.as_deref() == Some(src0))
        };
        let kv = by_src0(&names::attn_compressor_kv(l))
            .ok_or_else(|| format!("layer {l}: no compressor kv projection"))?;
        let sc = by_src0(&names::attn_compressor_gate(l))
            .ok_or_else(|| format!("layer {l}: no compressor gate projection"))?;
        let (at_pk, _) = node(man, &format!("{tag}_k_state_persist-{l}"), "SET_ROWS")?;
        let (at_ps, _) = node(man, &format!("{tag}_score_state_persist-{l}"), "SET_ROWS")?;
        let first = |concat: &str, src1: &str, persist: usize| {
            let by_concat = man.tensors.iter().position(|t| {
                t.op == "CONCAT" && t.name == concat && t.src1.as_deref() == Some(src1)
            });
            by_concat
                .and_then(|c| {
                    man.first_touched_by(c)
                        .into_iter()
                        .find(|i| i.ty == "f32" && i.ne == ring_ne)
                })
                .or_else(|| {
                    man.first_touched_by(persist)
                        .into_iter()
                        .find(|i| i.ty == "f32" && i.ne == ring_ne)
                })
        };
        let v = first(&format!("{tag}_source_kv"), &kv.name, at_pk)
            .ok_or_else(|| format!("layer {l}: no ring of values"))?;
        let s = first(&format!("{tag}_source_score"), &sc.name, at_ps)
            .ok_or_else(|| format!("layer {l}: no ring of scores"))?;
        Ok((
            ref_tensor_of_in(&man.dir, v)?,
            ref_tensor_of_in(&man.dir, s)?,
        ))
    }

    /// Reset the body, write `state` into its buffers and seat the set's
    /// history; the next step is the set's.
    fn inject(
        gpu: &Gpu,
        body: &mut Body,
        set: &Set,
        state: &[LayerState],
    ) -> Result<(), GateError> {
        let stream = gpu.stream();
        body.reset(gpu)?;
        for (l, s) in state.iter().enumerate() {
            let b = body
                .state_mut(l)?
                .ok_or_else(|| format!("the body does not run layer {l}"))?;
            b.ring.buf_mut().copy_from_host(stream, &s.ring)?;
            match (&s.rows, b.rows) {
                (Some(h), Some(d)) => d.buf_mut().copy_from_host(stream, h)?,
                (None, _) => {}
                (Some(_), None) => return Err(format!("layer {l}: the body holds no rows").into()),
            }
            match (&s.keys, b.keys) {
                (Some(h), Some(d)) => d.buf_mut().copy_from_host(stream, h)?,
                (None, _) => {}
                (Some(_), None) => {
                    return Err(format!("layer {l}: the body holds no index keys").into());
                }
            }
            match (&s.comp, b.values, b.scores) {
                (Some((v, sc)), Some(dv), Some(ds)) => {
                    dv.buf_mut().copy_from_host(stream, v)?;
                    ds.buf_mut().copy_from_host(stream, sc)?;
                }
                (None, _, _) => {}
                _ => return Err(format!("layer {l}: the body holds no compressor ring").into()),
            }
        }
        body.set_history(&set.before)?;
        stream.synchronize()?;
        Ok(())
    }

    /// The set's step on the injected state: its host half, the image's
    /// upload, then the chain with `observe` shown each seam.
    fn run_step(
        gpu: &Gpu,
        w: &bloomery_gpu::weights::Weights,
        body: &mut Body,
        head: &mut Head,
        set: &Set,
        observe: &mut dyn FnMut(&Gpu, Seam<'_>) -> Result<(), GpuError>,
    ) -> Result<(), GateError> {
        let input = body.decode_input(set.token, set.pos)?;
        body.refresh(gpu.stream(), &input)?;
        body.enqueue_observed(gpu, w, head, observe)?;
        gpu.stream().synchronize()?;
        Ok(())
    }

    // ------------------------------------------------------------ structure

    /// What the step leaves that a replay must reproduce: the logits and
    /// every layer's caches and compressor state.
    #[derive(PartialEq)]
    struct Outputs {
        logits: Vec<u32>,
        state: Vec<Vec<u16>>,
        comp: Vec<Vec<u32>>,
    }

    fn outputs(
        gpu: &Gpu,
        body: &mut Body,
        head: &Head,
        layers: usize,
    ) -> Result<Outputs, GateError> {
        let stream = gpu.stream();
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        let mut state = Vec::new();
        let mut comp = Vec::new();
        for l in 0..layers {
            let b = body
                .state_mut(l)?
                .ok_or_else(|| format!("the body does not run layer {l}"))?;
            state.push(b.ring.buf().to_host_vec(stream)?);
            for t in [b.rows, b.keys].into_iter().flatten() {
                state.push(t.buf().to_host_vec(stream)?);
            }
            for t in [b.values, b.scores].into_iter().flatten() {
                comp.push(bits(t.buf().to_host_vec(stream)?));
            }
        }
        Ok(Outputs {
            logits: bits(head.logits_to_host(gpu)?),
            state,
            comp,
        })
    }

    /// The fixture tier's replay clause: from a reset, `ids[..at]` stepped in graph mode, the state
    /// saved (`body::snapshot`); the next step (`ids[at]`) run eagerly with the seams unobserved and
    /// its outputs read, the state put back (`body::resume`) and the same step replayed from a
    /// capture of the chain: the two outputs — logits, every cache and compressor state — equal
    /// bit for bit. The real tier runs the same two arms from the sets' injected state.
    fn replay_from_steps(
        m: &mut Deepseek41Model,
        head: &mut Head,
        hp: &Hparams,
        ids: &[u32],
        (name, at, top_k): (&str, usize, usize),
    ) -> Result<bool, GateError> {
        m.set_mode(StepMode::Graph);
        m.reset()?;
        for &id in &ids[..at] {
            m.step(&[id])?;
        }
        let saved = body::snapshot(m)?;
        let token = ids[at];
        let pos = u32::try_from(at)?;
        let (eager, graph) = {
            let (gpu, w, body) = m.body_parts("structure")?;
            body.set_indexer_top_k(gpu, top_k)?;
            let input = body.decode_input(token, pos)?;
            body.refresh(gpu.stream(), &input)?;
            body.enqueue_observed(gpu, w, head, &mut |_, _| Ok(()))?;
            gpu.stream().synchronize()?;
            let eager = outputs(gpu, body, head, hp.n_layer)?;
            let graph = gpu.capture(|_| body.enqueue_chain(gpu, w, head))?;
            (eager, graph)
        };
        body::resume(m, &saved)?;
        let replay = {
            let (gpu, _, body) = m.body_parts("structure")?;
            let input = body.decode_input(token, pos)?;
            body.refresh(gpu.stream(), &input)?;
            graph.launch(gpu.stream())?;
            body.serve_captured(Chain::Step)?;
            gpu.stream().synchronize()?;
            let replay = outputs(gpu, body, head, hp.n_layer)?;
            body.set_indexer_top_k(gpu, hp.indexer.top_k)?;
            replay
        };
        drop(graph);
        let same = replay == eager;
        println!(
            "graph set={name} (position {at} of the corpus) replay_bit_identical_to_eager={same} \
             (logits, {} state buffers, {} compressor buffers): {}",
            eager.state.len(),
            eager.comp.len(),
            verdict(same)
        );
        m.reset()?;
        Ok(same)
    }

    fn structure(
        m: &mut Deepseek41Model,
        head: &mut Head,
        split: &Split,
        hp: &Hparams,
    ) -> Result<bool, GateError> {
        let (want_k, want_m) = {
            let (_, _, body) = m.body_parts("structure")?;
            let p = crate::nodes::predicted(split, hp, body)?;
            p.print();
            (p.kernels, p.memops)
        };
        let nodes = m.capture_step()?;
        let list = m.step_graph_nodes()?;
        let ([kernels, memops, memcpy], other) = count_kinds(
            &list,
            [
                sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_KERNEL,
                sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_BATCH_MEM_OP,
                sys::CUgraphNodeType_enum_CU_GRAPH_NODE_TYPE_MEMCPY,
            ],
        );
        let ok_nodes = kernels == want_k && memops == want_m && memcpy == ARRIVALS && other == 0;
        println!(
            "graph: nodes={nodes} kernels={kernels} memops={memops} memcpy={memcpy} other={other} \
             predicted kernels={want_k} memops={want_m} memcpy={ARRIVALS}: {}",
            verdict(ok_nodes)
        );

        let mut all_same = true;
        // The corpus ids are stepped to each of the decode-step sets' positions and the next step
        // is replayed from the engine's own saved state.
        let ids = bloomery_gpu_gates::prose_ids("engram", REPLAY_IDS)?;
        for (name, at, over) in crate::ds41_tier::DECODE_SETS {
            let top_k = over.unwrap_or(hp.indexer.top_k);
            all_same &= replay_from_steps(m, head, hp, &ids, (name, at as usize, top_k))?;
        }

        let (ok_topo, ok_shadow, ok_arrival) = {
            let (gpu, w, body) = m.body_parts("structure")?;
            let graph = step_graph(gpu, w, body, head)?;
            let beside = body.hybrid().goes_beside();
            let ok_topo = hc_branch(&graph, &body.layers(), split, beside)?;
            let prefetch = gpu.row_prefetch();
            let ok_arrival = rows_arrival(&graph, body, split, hp, prefetch)?;
            (
                ok_topo,
                shadow_sets(&graph, body, split, hp, prefetch)?,
                ok_arrival,
            )
        };

        let (gpu, _, body) = m.body_parts("structure")?;
        piece_modules(gpu, body, hp, split)?;
        Ok(ok_nodes && all_same && ok_topo && ok_shadow && ok_arrival)
    }

    /// Whether node `n` is a go or a wait batch of the host tier — a memop
    /// batch other than the rows' flag wait.
    fn host_batch(n: &StepNode) -> bool {
        matches!(n, StepNode::Memop(c) if *c != FLAG_WAIT_OPS)
    }

    /// The engram rows reach the card after the launch, and before anything
    /// reads them: the step holds one flag wait ([`FLAG_WAIT_OPS`] ops), the
    /// one copy depends on it alone, and the first site's token-only work
    /// (its rows' decode first) depends on the copy — all in the host-leg
    /// shadow of the layer before that site, off the critical path; no rows
    /// decode runs before the copy.
    fn rows_arrival(
        g: &Captured,
        body: &Body,
        split: &Split,
        hp: &Hparams,
        prefetch: bool,
    ) -> Result<bool, GateError> {
        let layers = body.layers();
        let at = regions(g, &layers);
        let waits: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| g.nodes[i] == StepNode::Memop(FLAG_WAIT_OPS))
            .collect();
        let copies: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| matches!(&g.nodes[i], StepNode::Other(k) if k == "memcpy"))
            .collect();
        let first = *hp
            .engram()?
            .layer_ids
            .iter()
            .min()
            .ok_or("the file has no engram site")?;
        let decode = shadow::engram_kv_kernels(split, hp.engram()?, first, prefetch)?[0];
        let decodes: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| {
                g.kernel(i)
                    .is_some_and(|k| k.starts_with("ds41_glue_engram_rows"))
            })
            .collect();
        let (ok, how) = match (waits.as_slice(), copies.as_slice()) {
            (&[w], &[c]) => {
                let next = c + 1;
                let ok_edges = g.deps[c] == [w] && g.deps[next] == [c];
                let ok_next = g.kernel(next) == Some(decode);
                let ok_where = at[w] == Region::Batch
                    && at[c] == Region::Shadow(first - 1)
                    && at[next] == Region::Shadow(first - 1);
                let ok_before = decodes.first().is_some_and(|&d| d > c);
                let how = format!(
                    "wait node {w} (depends on [{}]), copy node {c} (depends on [{}]), then node \
                     {next} [{}] (depends on [{}]); copy in {:?}, want the shadow of layer {} (the \
                     layer before site {first}); first rows decode at node {}",
                    labels(g, &g.deps[w]),
                    labels(g, &g.deps[c]),
                    label(g, next),
                    labels(g, &g.deps[next]),
                    at[c],
                    first - 1,
                    decodes
                        .first()
                        .map_or_else(|| "none".to_string(), ToString::to_string),
                );
                (ok_edges && ok_next && ok_where && ok_before, how)
            }
            _ => (
                false,
                format!(
                    "{} flag waits at [{}], {} copies at [{}], want one of each",
                    waits.len(),
                    bloomery_gpu_gates::comma_list(&waits),
                    copies.len(),
                    bloomery_gpu_gates::comma_list(&copies)
                ),
            ),
        };
        println!("arrival: engram rows {how}: {}", verdict(ok));
        Ok(ok)
    }

    // --------------------------------------------------------- shadow sets

    /// Where a node of the step sits against the layers' go and wait
    /// batches.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Region {
        /// Before the first layer's go.
        Head,
        /// After layer `l`'s go and not behind its wait: the host leg's shadow.
        Shadow(usize),
        /// Behind layer `l`'s wait, before the next go (or the step's end).
        After(usize),
        /// A go or a wait batch itself.
        Batch,
    }

    /// The step's nodes in enqueue order and its edges: the engine's own
    /// chain captured on its stream (the host tier sees a capture and serves
    /// nothing), read back by [`capture_order`] and never instantiated.
    fn step_graph(
        gpu: &Gpu,
        w: &Weights,
        body: &mut Body,
        head: &mut Head,
    ) -> Result<Captured, GateError> {
        capture_order(gpu.stream(), || body.enqueue_chain(gpu, w, head))
    }

    /// A node's name as the topology lines print it.
    fn label(g: &Captured, i: usize) -> String {
        match &g.nodes[i] {
            StepNode::Kernel(k) => k.clone(),
            StepNode::Memop(c) => format!("memop({c})"),
            StepNode::Other(k) => k.clone(),
        }
    }

    fn labels(g: &Captured, ids: &[usize]) -> String {
        ids.iter()
            .map(|&i| label(g, i))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// The attention sub-layer's `ds41_hc_pre` runs on a branch beside the
    /// sub-layer's body, and nothing else in the step does. Per layer, the
    /// one `ds41_hc_pre` between the previous layer's wait (the step's head
    /// for the first layer) and the layer's go is the attention's (the MoE
    /// sub-layer's opens the go's shadow). It has one dependency, which the
    /// body's first kernel shares and depends on alone, and one dependent, a
    /// `ds41_hc_post` before the go with two dependencies. A layer's go and
    /// its wait are the one other branch, on a load that runs them `beside`
    /// its shadow ([`go_path`]). The step holds exactly those forks and as
    /// many joins, and no node has more than two edges on a side.
    fn hc_branch(
        g: &Captured,
        layers: &std::ops::Range<usize>,
        split: &Split,
        beside: bool,
    ) -> Result<bool, GateError> {
        const POST: &str = "ds41_hc_post";
        let mem: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| host_batch(&g.nodes[i]))
            .collect();
        if mem.len() != 2 * layers.len() {
            println!(
                "topology: {} memop batches for {} layers: FAIL",
                mem.len(),
                layers.len()
            );
            return Ok(false);
        }
        let at = regions(g, layers);
        let mut ok = true;
        for (k, l) in layers.clone().enumerate() {
            let opens = match k {
                0 => Region::Head,
                _ => Region::After(l - 1),
            };
            let pre = shadow::hc_pre_kernel(split, &names::hc_attn_fn(l))?;
            let pres: Vec<usize> = (0..mem[2 * k])
                .filter(|&i| at[i] == opens && g.kernel(i) == Some(pre))
                .collect();
            ok &= go_path(g, &at, (l, mem[2 * k], mem[2 * k + 1]), beside);
            let &[a] = pres.as_slice() else {
                println!(
                    "topology layer={l}: {} {pre} between the previous wait and the go, want 1 \
                     (the attention's): FAIL",
                    pres.len()
                );
                ok = false;
                continue;
            };
            let deps = &g.deps[a];
            let after = &g.dependents[a];
            let fork = deps.first().copied();
            let body_first = fork.and_then(|p| match g.dependents[p].as_slice() {
                &[x, b] if deps.len() == 1 && x == a => Some(b),
                _ => None,
            });
            let post = match after.as_slice() {
                &[h] if g.kernel(h) == Some(POST) => Some(h),
                _ => None,
            };
            let ok_body = body_first.zip(fork).is_some_and(|(b, p)| g.deps[b] == [p]);
            let ok_post = post.is_some_and(|h| g.deps[h].len() == 2 && h < mem[2 * k]);
            let good = ok_body && ok_post;
            println!(
                "topology layer={l} attention {pre} (node {a}) depends on [{}], is depended on by \
                 [{}]; body's first kernel [{}] depends on [{}]; {POST} depends on [{}]: {}",
                labels(g, deps),
                labels(g, after),
                body_first.map_or_else(|| "none beside it".to_string(), |b| label(g, b)),
                body_first.map_or_else(String::new, |b| labels(g, &g.deps[b])),
                post.map_or_else(|| "none".to_string(), |h| labels(g, &g.deps[h])),
                verdict(good)
            );
            ok &= good;
        }
        let forks = g.dependents.iter().filter(|d| d.len() > 1).count();
        let joins = g.deps.iter().filter(|d| d.len() > 1).count();
        let wide = g
            .deps
            .iter()
            .chain(&g.dependents)
            .filter(|d| d.len() > 2)
            .count();
        // PIN(2027-01-01): was one a layer; a go and its wait beside the shadow are one fork and
        // one join more a layer.
        let want = layers.len() * (1 + usize::from(beside));
        let ok_count = forks == want && joins == want && wide == 0;
        println!(
            "topology: {} nodes, {forks} forks and {joins} joins (want {want} each: one per \
             attention sub-layer, one per go beside its shadow: {beside}), {wide} nodes with more \
             than two edges on a side: {}",
            g.nodes.len(),
            verdict(ok_count)
        );
        Ok(ok && ok_count)
    }

    /// Where layer `l`'s go (node `go`) and its wait sit against the layer's
    /// shadow. `beside` it: the node ahead of the go has one other dependent,
    /// the shadow's first node, which waits for that node alone; the wait
    /// follows the go alone; and the one node behind the wait also depends on
    /// the shadow's last. Else the go, the shadow and the wait are one path.
    /// Prints a layer that is not so.
    fn go_path(
        g: &Captured,
        at: &[Region],
        (l, go, wait): (usize, usize, usize),
        beside: bool,
    ) -> bool {
        let shadow = |i: usize| match at[i] {
            Region::Shadow(s) => s == l,
            // The rows' flag wait stands in a shadow.
            Region::Batch => i != go && i != wait,
            Region::Head | Region::After(_) => false,
        };
        let other = |ids: &[usize], own: usize| match *ids {
            [a, b] if a == own => Some(b),
            [a, b] if b == own => Some(a),
            _ => None,
        };
        let ok = match (g.deps[go].as_slice(), g.dependents[wait].as_slice()) {
            (&[from], &[sum]) if beside => {
                let first = other(&g.dependents[from], go);
                let last = other(&g.deps[sum], wait);
                g.deps[wait] == [go]
                    && first.is_some_and(|i| shadow(i) && g.deps[i] == [from])
                    && last.is_some_and(shadow)
            }
            (&[from], &[sum]) => {
                g.dependents[from] == [go]
                    && g.deps[sum] == [wait]
                    && g.deps[wait].len() == 1
                    && shadow(g.deps[wait][0])
            }
            _ => false,
        };
        if !ok {
            println!(
                "topology layer={l} go (node {go}) depends on [{}], its wait (node {wait}) on \
                 [{}] and is depended on by [{}]; beside the shadow: {beside}: FAIL",
                labels(g, &g.deps[go]),
                labels(g, &g.deps[wait]),
                labels(g, &g.dependents[wait])
            );
        }
        ok
    }

    /// Each node's region: the host tier's batch `2i` is layer `layers[i]`'s
    /// go and `2i + 1` its wait; the rows' flag wait is a batch that opens no
    /// region. A node enqueued after a layer's go is in its shadow when no
    /// path leads to it from the layer's wait, wherever that wait was
    /// enqueued: a go beside the card's work
    /// ([`bloomery_gpu::host::HostTier::goes_beside`]) has its wait enqueued
    /// with it, ahead of the shadow.
    fn regions(g: &Captured, layers: &std::ops::Range<usize>) -> Vec<Region> {
        let (mut goes, mut waits) = (0usize, 0usize);
        // Per node, the waits up to the last one a path leads from.
        let mut met = vec![0usize; g.nodes.len()];
        let mut at = Vec::with_capacity(g.nodes.len());
        for (i, n) in g.nodes.iter().enumerate() {
            met[i] = g.deps[i].iter().map(|&d| met[d]).max().unwrap_or(0);
            if matches!(n, StepNode::Memop(_)) {
                if host_batch(n) && goes == waits {
                    goes += 1;
                } else if host_batch(n) {
                    waits += 1;
                    met[i] = waits;
                }
                at.push(Region::Batch);
                continue;
            }
            at.push(match goes {
                0 => Region::Head,
                k if met[i] < k => Region::Shadow(layers.start + k - 1),
                k => Region::After(layers.start + k - 1),
            });
        }
        at
    }

    /// Q1: the kernels of each layer's host-leg shadow
    /// ([`Region::Shadow`]) are exactly the table's, in order: the MoE piece's own
    /// ([`shadow::shadow_kernels`], with card experts or without) and, on
    /// the layer before each engram site, that site's token-only work
    /// ([`shadow::engram_kv_kernels`]), which reads the step image alone and is first read
    /// by the site layer's engram step. Also: no engram site's token-only
    /// work runs outside a shadow.
    fn shadow_sets(
        g: &Captured,
        body: &Body,
        split: &Split,
        hp: &Hparams,
        prefetch: bool,
    ) -> Result<bool, GateError> {
        let layers = body.layers();
        let (nodes, at) = (&g.nodes, regions(g, &layers));
        let memops: Vec<u32> = nodes
            .iter()
            .filter_map(|n| match n {
                StepNode::Memop(c) if host_batch(n) => Some(*c),
                _ => None,
            })
            .collect();
        let others: Vec<&str> = nodes
            .iter()
            .filter_map(|n| match n {
                StepNode::Other(k) => Some(k.as_str()),
                _ => None,
            })
            .collect();
        // The rows' arrival copy is the one other node ([`rows_arrival`]).
        let ok_shape = memops.len() == 2 * layers.len() && others == ["memcpy"; ARRIVALS];
        println!(
            "shadow: {} nodes in enqueue order, {} memop batches (ops: go {:?}, wait {:?}), \
             other [{}]: {}",
            nodes.len(),
            memops.len(),
            memops
                .iter()
                .step_by(2)
                .collect::<std::collections::BTreeSet<_>>(),
            memops
                .iter()
                .skip(1)
                .step_by(2)
                .collect::<std::collections::BTreeSet<_>>(),
            others.join(","),
            verdict(ok_shape)
        );
        if !ok_shape {
            return Ok(false);
        }

        let sites = &hp.engram()?.layer_ids;
        let mut kv_lists: Vec<Vec<&str>> = Vec::new();
        for &site in sites {
            let k = shadow::engram_kv_kernels(split, hp.engram()?, site, prefetch)?;
            if !kv_lists.contains(&k) {
                kv_lists.push(k);
            }
        }
        let mut table: Vec<(Vec<&str>, Vec<usize>, bool)> = Vec::new();
        let mut ok_table = true;
        for l in layers {
            let launches = body
                .ffn_launches(l)
                .ok_or_else(|| format!("the ffn piece does not run layer {l}"))?;
            let mut want = shadow::shadow_kernels(
                split,
                l,
                crate::nodes::has_card_experts(launches),
                prefetch,
            )?;
            if sites.contains(&(l + 1)) {
                want.extend(shadow::engram_kv_kernels(
                    split,
                    hp.engram()?,
                    l + 1,
                    prefetch,
                )?);
            }
            let got: Vec<&str> = nodes
                .iter()
                .zip(&at)
                .filter(|&(_, r)| *r == Region::Shadow(l))
                .filter_map(|(n, _)| match n {
                    StepNode::Kernel(k) => Some(k.as_str()),
                    _ => None,
                })
                .collect();
            let same = got == want;
            if !same {
                println!(
                    "shadow layer={l} got=[{}] want=[{}]: FAIL",
                    got.join(","),
                    want.join(",")
                );
            }
            ok_table &= same;
            match table.iter_mut().find(|e| e.0 == want) {
                Some(e) => {
                    e.1.push(l);
                    e.2 &= same;
                }
                None => table.push((want, vec![l], same)),
            }
        }
        for (want, ls, same) in &table {
            println!(
                "shadow set=[{}] layers={}: {}",
                want.join(","),
                bloomery_gpu_gates::comma_list(ls),
                verdict(*same)
            );
        }

        // Each engram site's token-only work, found as the three kernels in a
        // row, and where it runs.
        let names: Vec<Option<&str>> = nodes
            .iter()
            .map(|n| match n {
                StepNode::Kernel(k) => Some(k.as_str()),
                _ => None,
            })
            .collect();
        let mut found = Vec::new();
        let mut kv_len = 0;
        for kv in &kv_lists {
            kv_len = kv.len();
            for i in 0..names.len().saturating_sub(kv.len() - 1) {
                if kv
                    .iter()
                    .zip(&names[i..])
                    .all(|(want, got)| *got == Some(*want))
                {
                    found.push(at[i]);
                }
            }
        }
        let outside = found
            .iter()
            .filter(|r| !matches!(r, Region::Shadow(_)))
            .count();
        let ok_engram = found.len() == sites.len() && outside == 0;
        println!(
            "shadow engram token-only work: {} of {} sites found, at [{}]; kernels outside every \
             shadow: {}: {}",
            found.len(),
            sites.len(),
            found
                .iter()
                .map(|r| match r {
                    Region::Head => "before the first go (critical path)".to_string(),
                    Region::Shadow(l) => format!("layer {l}'s shadow"),
                    Region::After(l) => format!("after layer {l}'s wait (critical path)"),
                    Region::Batch => "a memop batch".to_string(),
                })
                .collect::<Vec<_>>()
                .join("; "),
            outside * kv_len,
            verdict(ok_engram)
        );
        Ok(ok_table && ok_engram)
    }

    /// The device memory a second set of pieces takes beyond its scratch:
    /// what each piece's own kernel modules cost the card, since the pieces
    /// load theirs each. Printed, not pinned.
    fn piece_modules(gpu: &Gpu, body: &Body, hp: &Hparams, split: &Split) -> Result<(), GateError> {
        let planner = Planner::from_file(split, hp, CTX_MAX)?;
        let free = || -> Result<i128, GateError> { Ok(gpu.mem_info()?.0 as i128) };
        let f0 = free()?;
        let attn = AttnChain::new(gpu, hp, body.layers(), body.image().layout(), &planner)?;
        let f1 = free()?;
        let ffn = FfnPiece::new(gpu, hp, body.slot_map())?;
        let f2 = free()?;
        let glue = Glue::new(gpu, hp, body.image().layout())?;
        let f3 = free()?;
        let (a, f, g) = (
            attn.device_bytes() as i128,
            ffn.device_bytes() as i128,
            glue.device_bytes() as i128,
        );
        println!(
            "modules: a second attn piece took {} B ({a} scratch, {} beyond), ffn {} B ({f}, {}), \
             glue {} B ({g}, {}) — the beyond is each piece's loaded modules and allocation rounding",
            f0 - f1,
            f0 - f1 - a,
            f1 - f2,
            f1 - f2 - f,
            f2 - f3,
            f2 - f3 - g
        );
        Ok(())
    }

    // ----------------------------------------------------------------- sets

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Stage {
        Attn,
        Engram,
        Ffn,
    }

    /// What one seam left, read back.
    struct SeamOut {
        stage: Stage,
        layer: usize,
        streams: Vec<f32>,
        fold: Option<Vec<f32>>,
        router: Option<RouterHost>,
        /// At an attention seam of a stream's layer: the list its attention
        /// read, every entry.
        list: Option<Vec<u32>>,
        /// At an indexer layer's attention seam: the indexer's taps.
        index: Option<IndexHost>,
    }

    /// An indexer layer's query after its transform, scaled weights and
    /// scores.
    struct IndexHost {
        q: Vec<f32>,
        w: Vec<f32>,
        scores: Vec<f32>,
    }

    struct RouterHost {
        ids: Vec<u32>,
        weights: Vec<f32>,
        logits: Vec<f32>,
        probs: Vec<f32>,
    }

    /// A reader of every seam into `out`; `indexer[l]` says layer `l` runs
    /// the indexer, whose taps its attention seam reads.
    fn collect<'a>(
        out: &'a mut Vec<SeamOut>,
        indexer: &'a [bool],
    ) -> impl FnMut(&Gpu, Seam<'_>) -> Result<(), GpuError> + 'a {
        move |gpu: &Gpu, seam: Seam<'_>| {
            let stream = gpu.stream();
            stream.synchronize()?;
            let o = match seam {
                Seam::Attn {
                    layer,
                    streams,
                    fold,
                    taps,
                    list,
                } => SeamOut {
                    stage: Stage::Attn,
                    layer,
                    streams: streams.to_host_vec(stream)?,
                    fold: Some(fold.to_host_vec(stream)?),
                    router: None,
                    list: list.map(|l| l.to_host_vec(stream)).transpose()?,
                    index: match (indexer.get(layer), taps.select) {
                        (Some(true), Some(t)) => Some(IndexHost {
                            q: t.q.to_host_vec(stream)?,
                            w: t.w.to_host_vec(stream)?,
                            scores: t.scores.to_host_vec(stream)?,
                        }),
                        _ => None,
                    },
                },
                Seam::Engram {
                    layer,
                    streams,
                    fold,
                } => SeamOut {
                    stage: Stage::Engram,
                    layer,
                    streams: streams.to_host_vec(stream)?,
                    fold: Some(fold.to_host_vec(stream)?),
                    router: None,
                    list: None,
                    index: None,
                },
                Seam::Ffn {
                    layer,
                    streams,
                    fold,
                    taps,
                } => SeamOut {
                    stage: Stage::Ffn,
                    layer,
                    streams: streams.to_host_vec(stream)?,
                    fold: fold.map(|f| f.to_host_vec(stream)).transpose()?,
                    router: Some(RouterHost {
                        ids: taps.router.ids.to_host_vec(stream)?,
                        weights: taps.router.weights.to_host_vec(stream)?,
                        logits: taps.router.logits.to_host_vec(stream)?,
                        probs: taps.router.probs.to_host_vec(stream)?,
                    }),
                    list: None,
                    index: None,
                },
            };
            out.push(o);
            Ok(())
        }
    }

    /// One fixture-oracle clause for each of `names`, `what` naming the comparison it is the fixture
    /// file's twin of: a tier that leaves the clause to the other (the real tier) prints its line and
    /// runs nothing.
    fn fixture_sets(
        m: &mut Deepseek41Model,
        head: &mut Head,
        split: &Split,
        hp: &Hparams,
        r8: bool,
        what: &str,
        names: &[&'static str],
    ) -> Result<(bool, FixtureHead), GateError> {
        let mut pass = true;
        let mut held = FixtureHead::default();
        for &name in names {
            let clause = format!("{what}, set {name}");
            if tier::run_clause(&clause, Tag::FixtureOracle)? {
                let (ok, n) = sets(m, head, split, hp, r8, &[name], &clause)?;
                pass &= ok;
                held.add(FixtureHead { sets: 1, held: n });
            }
        }
        Ok((pass, held))
    }

    /// The fixture sets that ran and on how many the step stayed on ik's path to the head, so the
    /// head's tie rule ran; its line names a head that never ran and is no verdict.
    #[derive(Default)]
    struct FixtureHead {
        sets: usize,
        held: usize,
    }

    impl FixtureHead {
        fn add(&mut self, other: FixtureHead) {
            self.sets += other.sets;
            self.held += other.held;
        }

        /// The `fixture head:` line; `None` when no fixture set ran (the real tier).
        fn line(&self) -> Option<String> {
            (self.sets > 0).then(|| {
                let mut line = format!(
                    "fixture head: held on {} of {} sets (the rest left ik's path before the head)",
                    self.held, self.sets
                );
                if self.held == 0 {
                    line.push_str(" — unexercised: the head_tie rule did not run");
                }
                line
            })
        }
    }

    /// Returns whether every pin passed and on how many of `names` the head was held.
    fn sets(
        m: &mut Deepseek41Model,
        head: &mut Head,
        split: &Split,
        hp: &Hparams,
        r8: bool,
        names: &[&'static str],
        clause: &str,
    ) -> Result<(bool, usize), GateError> {
        let mut pass = true;
        let mut held = 0usize;
        let mut worst = 0.0f64;
        let indexer: Vec<bool> = hp.layers.iter().map(|k| k.indexer).collect();
        let form = head_formats(split)?;
        for &name in names {
            let set = open_set(split, hp, name, clause)?;
            let state = set_state(&set, hp)?;
            let (gpu, w, body) = m.body_parts("sets")?;
            body.set_indexer_top_k(gpu, set.top_k)?;
            inject(gpu, body, &set, &state)?;
            let mut seams = Vec::with_capacity(3 * hp.n_layer);
            run_step(gpu, w, body, head, &set, &mut collect(&mut seams, &indexer))?;
            body.set_indexer_top_k(gpu, hp.indexer.top_k)?;
            pass &= check_ids(&set, hp, body)?;
            let (ok, ratio, acc) = check_seams(&set, split, hp, r8, &seams)?;
            pass &= ok;
            worst = worst.max(ratio);
            let (ok, on_path) = check_head(
                &set,
                &head.logits_to_host(gpu)?,
                (acc, type_of(split, &names::output())?),
                form,
            )?;
            pass &= ok;
            held += usize::from(on_path);
        }
        let over = names.join(", ");
        println!("sets: largest measured/bound ratio pinned over {over} {worst:.3} (pin {Z})");
        Ok((pass, held))
    }

    /// Each engram site's host row ids against the set's `engram_rows-L`.
    fn check_ids(set: &Set, hp: &Hparams, body: &Body) -> Result<bool, GateError> {
        let mut all = true;
        for (s, &l) in hp.engram()?.layer_ids.iter().enumerate() {
            let want = ref_ints(
                &set.man,
                &format!("engram_rows-{l}"),
                0,
                RowKind::Input,
                Layout::Flat,
            )?;
            let got: Vec<i64> = body
                .step_rows()
                .ids(0, s)
                .iter()
                .map(|&v| i64::from(v))
                .collect();
            let same = got == want;
            println!(
                "ids set={} L={l}: {} host row ids equal to engram_rows-{l}: {same} {}",
                set.name,
                got.len(),
                verdict(same)
            );
            all &= same;
        }
        Ok(all)
    }

    /// Relative variance of ik's q8_2 rounding of `x`, exact.
    fn v_q8_2(x: &[f32]) -> f64 {
        let (q, d) = ik_q8_2::quantize(x);
        let (mut e, mut s) = (0.0f64, 0.0f64);
        for (c, &v) in x.iter().enumerate() {
            let r = f64::from(v) - f64::from(q[c]) * f64::from(d[c / QK]);
            e += r * r;
            s += f64::from(v) * f64::from(v);
        }
        if s > 0.0 { e / s } else { 0.0 }
    }

    /// Relative variance of a q8 quantizer with blocks of `block` values,
    /// `d = amax/127`, `d²/12` a value.
    fn v_q8(x: &[f32], block: usize) -> f64 {
        let (mut e, mut s) = (0.0f64, 0.0f64);
        for b in x.chunks(block) {
            let amax = b.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let d = f64::from(amax) / 127.0;
            e += b.len() as f64 * d * d / 12.0;
            s += b.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        }
        if s > 0.0 { e / s } else { 0.0 }
    }

    /// Relative variance of bf16 rounding (to nearest even) of `x`, exact: the
    /// rounding ik applies to the activation of a BF16 weight, where ours
    /// reads the f32 values.
    fn v_bf16(x: &[f32]) -> f64 {
        let (mut e, mut s) = (0.0f64, 0.0f64);
        for &v in x {
            let bits = v.to_bits();
            let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
            let r = f64::from(v) - f64::from(f32::from_bits(rounded));
            e += r * r;
            s += f64::from(v) * f64::from(v);
        }
        if s > 0.0 { e / s } else { 0.0 }
    }

    /// Relative variance of the activation rounding ik applies over `x` beyond
    /// ours at a projection of type `ty`: a q3_K's q8_K against our q8_1 per 256
    /// and 128 values, a BF16's bf16 against our f32, a Q8_0's q8_2 against our
    /// f32 (`q8_0_gemv`). Another type is refused by name: no term is derived
    /// for it.
    fn v_proj_in(ty: GgmlType, x: &[f32]) -> Result<f64, GateError> {
        match ty {
            GgmlType::Q3_K => Ok(v_q8(x, 256) + v_q8(x, 128)),
            GgmlType::BF16 => Ok(v_bf16(x)),
            GgmlType::Q8_0 => Ok(v_q8_2(x)),
            other => Err(format!(
                "no envelope term is derived for a {other} projection over the normed input"
            )
            .into()),
        }
    }

    /// Tensor `name`'s type in `split`.
    fn type_of(split: &Split, name: &str) -> Result<GgmlType, GateError> {
        split
            .find(name)
            .map(|(_, t)| t.ty)
            .ok_or_else(|| format!("{name} is not in the file").into())
    }

    fn sumsq(x: &[f32]) -> f64 {
        x.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
    }

    /// `|a − b| / |b|` over the whole vector.
    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let d: f64 = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
            .sum();
        let n = sumsq(b);
        if a.len() != b.len() {
            f64::INFINITY
        } else if n > 0.0 {
            (d / n).sqrt()
        } else if d == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    }

    /// The HC_PRE a sub-layer runs, found by its scale: its result (`pre`,
    /// `post`, `comb`) and the normed streams its q3_K mix reads.
    fn hc_pre(man: &RefManifest, scale: &str) -> Result<(Vec<f32>, Vec<f32>), GateError> {
        let (at_hc, hc_row) = man
            .tensors
            .iter()
            .enumerate()
            .find(|(_, r)| r.op == "HC_PRE" && r.src1.as_deref() == Some(scale))
            .ok_or_else(|| format!("no HC_PRE reads {scale}"))?;
        let (at_mix, mix_row) = man.last_before(at_hc, hc_row.src0.as_deref())?;
        let (_, hn_row) = man.last_before(at_mix, mix_row.src1.as_deref())?;
        Ok((f32s(man, hc_row)?, f32s(man, hn_row)?))
    }

    /// Relative spread of the four streams about their mean, `κ² = Σ_j
    /// |s_j − s̄|² / Σ_j |s_j|²`: HC_POST's mix has rows that sum to one, so
    /// an error in it moves the streams only by their differences.
    fn spread2(s: &[f32]) -> f64 {
        let n = s.len() / 4;
        let mut d = 0.0f64;
        for i in 0..n {
            let v = [s[i], s[i + n], s[i + 2 * n], s[i + 3 * n]].map(f64::from);
            let m = v.iter().sum::<f64>() / 4.0;
            d += v.iter().map(|x| (x - m) * (x - m)).sum::<f64>();
        }
        d / sumsq(s)
    }

    /// A sub-layer's own term of the envelope, `(v_body·g², v_mix·(κ² +
    /// g²))`, from ik's nodes (module doc): the body's rule differences
    /// entering the streams at the sub-layer's share `g`, and its mixes'
    /// through `comb` (the streams' spread `κ`) and `post` (`g`). `v_swap` is
    /// the relative variance a list swap adds at the attention's output.
    fn term(
        (set, split): (&Set, &Split),
        hp: &Hparams,
        stage: Stage,
        l: usize,
        v_swap: f64,
    ) -> Result<(f64, f64), GateError> {
        let man = &set.man;
        let n = |stem: &str| format!("{stem}-{l}");
        let g2 = |post: &[f32], y: &[f32], s: &[f32]| {
            let p: f64 = post.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            p * sumsq(y) / sumsq(s)
        };
        // The hyper-connection fn's mixes: a q3_K one reads ik's q8_K against our q8_1 of the
        // normed streams, an f32 one both engines' f32 (no rounding differs).
        let mix = |hn: &[f32], name: String| -> Result<f64, GateError> {
            let ty = split
                .find(&name)
                .map(|(_, t)| t.ty)
                .ok_or_else(|| format!("{name} is not in the file"))?;
            match ty {
                GgmlType::Q3_K => Ok(v_q8(hn, 256) + v_q8(hn, 128)),
                GgmlType::F32 => Ok(0.0),
                other => Err(format!("no envelope term is derived for a {other} {name}").into()),
            }
        };
        match stage {
            Stage::Attn => {
                let (hc, hn) = hc_pre(man, &names::hc_attn_scale(l))?;
                let x = named(man, &n("attn_norm"))?;
                let mut v = 2.0 * v_q8_2(&x)
                    + v_q8_2(&named(man, &n("qr_norm"))?)
                    + v_q8_2(&named(man, &n("attn"))?)
                    + v_q8_2(&named(man, &n("attn_wo_a"))?);
                let k = &hp.layers[l];
                if k.compressor.is_some() && k.stream.is_some_and(|s| s.kv_source == l) {
                    let ty = split
                        .find(&names::attn_compressor_kv(l))
                        .map(|(_, t)| t.ty)
                        .ok_or_else(|| {
                            format!("layer {l}: the compressor's kv is not in the file")
                        })?;
                    v += v_proj_in(ty, &x)?;
                }
                let fattn = named(man, &n("fattn"))?;
                let band = if man.tensor(&n("mask_to_idx"), 0).is_ok() {
                    ATTN_BAND_IQK
                } else {
                    ATTN_BAND_GENERIC
                };
                let amax = fattn.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let rms = (sumsq(&fattn) / fattn.len() as f64).sqrt();
                v += (band * f64::from(amax) / (BAND_SIGMAS * rms)).powi(2) + v_swap;
                let y = named(man, &n("attn_out"))?;
                let s = named(man, &n("hc_attn_post"))?;
                let g = g2(&hc[4..8], &y, &s);
                Ok((v * g, mix(&hn, names::hc_attn_fn(l))? * (spread2(&hn) + g)))
            }
            Stage::Ffn => {
                let (hc, hn) = hc_pre(man, &names::hc_ffn_scale(l))?;
                let x = named(man, &n("ffn_norm"))?;
                let h = named(man, &n("ffn_moe_gate_par"))?;
                // The routed gate·up over the normed input: a q3_K reads ik's q8_K and our q8_1, an
                // IQ1_M the same pair (ik's `mul_mat_iq1_m_q8_K`; the card's `iq1_m_gate_up_sel` reads
                // the engine's q8_1), an MXFP4 ik's q8_2 (`Q8_2_X4` on the AVX2 build) and our q8_1
                // (the card's `mxfp4_gate_up_sel` reads the engine's q8_1; the host's fused dot reads
                // 32-value blocks as ik does, inside this).
                let gate_up = match type_of(split, &names::ffn_gate_exps(l))? {
                    GgmlType::Q3_K | GgmlType::IQ1_M => v_q8(&x, 256) + v_q8(&x, 128),
                    GgmlType::MXFP4 => v_q8_2(&x) + v_q8(&x, 128),
                    other => {
                        return Err(format!(
                            "layer {l}: no envelope term is derived for a {other} routed gate·up"
                        )
                        .into());
                    }
                };
                let v = gate_up
                    + v_q8_2(&h)
                    + v_q8(&h, 128)
                    + v_q8_2(&x)
                    + v_q8_2(&named(man, &n("ffn_up_gate"))?);
                let y = named(man, &n("ffn_out"))?;
                let s = named(man, &n("l_out"))?;
                let g = g2(&hc[4..8], &y, &s);
                Ok((v * g, mix(&hn, names::hc_ffn_fn(l))? * (spread2(&hn) + g)))
            }
            Stage::Engram => {
                let rows = named(man, &n("engram_embd"))?;
                let v = v_q8_2(&rows);
                let out = named(man, &n("engram_out"))?;
                let before = named(man, &format!("l_out-{}", l - 1))?;
                let add: Vec<f32> = out.iter().zip(&before).map(|(a, b)| a - b).collect();
                Ok((v * sumsq(&add) / sumsq(&out), 0.0))
            }
        }
    }

    /// ik's streams and fold where the seam wrote ours. After a MoE
    /// sub-layer ik folds when the next attention's input reads `l_out-L`;
    /// into an engram layer and after the last layer it does not.
    fn seam_ref(
        man: &RefManifest,
        stage: Stage,
        l: usize,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), GateError> {
        Ok(match stage {
            Stage::Attn => (
                named(man, &format!("hc_attn_post-{l}"))?,
                Some(named(man, &format!("hc_ffn_pre-{l}"))?),
            ),
            Stage::Engram => (
                named(man, &format!("engram_out-{l}"))?,
                Some(named(man, &format!("hc_attn_pre-{l}"))?),
            ),
            Stage::Ffn => {
                let l_out = format!("l_out-{l}");
                let fold = match man.tensor(&format!("hc_attn_pre-{}", l + 1), 0) {
                    Ok(r) if r.src0.as_deref() == Some(l_out.as_str()) => Some(f32s(man, r)?),
                    _ => None,
                };
                (named(man, &l_out)?, fold)
            }
        })
    }

    /// Every seam against ik's, in step order. The pin at seam `k` is
    /// local: `r_k ≤ Z·sqrt(r_{k−1}² + s_k²)` — the relative distance the
    /// streams carried in, measured at the seam before, and this sub-layer's
    /// own term (`s_k² = v_body·g² + v_mix·(κ² + g²)`, [`term`]). The pins
    /// hold up to the first MoE sub-layer whose routed set differs from ik's
    /// by a near tie: from there the step follows another, legitimate path
    /// the dump does not hold, and every later line — the head's too — is a
    /// diagnostic. Returns the pass, the largest ratio pinned, and the
    /// carried distance at the head (`None` past a divergence).
    fn check_seams(
        set: &Set,
        split: &Split,
        hp: &Hparams,
        r8: bool,
        seams: &[SeamOut],
    ) -> Result<(bool, f64, Option<f64>), GateError> {
        let want = hp.n_layer * 2 + hp.engram()?.layer_ids.len();
        let mut pass = seams.len() == want;
        println!(
            "seams set={}: {} seams, want {want}: {}",
            set.name,
            seams.len(),
            verdict(pass)
        );
        let (mut r_prev, mut worst) = (0.0f64, 0.0f64);
        let mut diverged: Option<usize> = None;
        let mut input_ok = true;
        // The relative distance of the fold the next sub-layer reads.
        let mut fold_prev = 0.0f64;
        let mut sel = SelState::default();
        for o in seams {
            let (s_ref, f_ref) = seam_ref(&set.man, o.stage, o.layer)?;
            let mut v_swap = 0.0;
            if o.stage == Stage::Attn
                && let Some((own, vs_ik, v)) =
                    check_selection(set, split, hp, o, fold_prev, &mut sel)?
            {
                pass &= own && vs_ik;
                v_swap = v;
            }
            if let (Some(a), Some(b)) = (&o.fold, &f_ref) {
                fold_prev = rel(a, b);
            }
            let (body_term, mix_term) = term((set, split), hp, o.stage, o.layer, v_swap)?;
            let r = rel(&o.streams, &s_ref);
            let bound = (r_prev * r_prev + body_term + mix_term).sqrt();
            let ratio = if bound > 0.0 {
                r / bound
            } else {
                f64::INFINITY
            };
            let form_ok = o.fold.is_some() == f_ref.is_some();
            let fold = match (&o.fold, &f_ref) {
                (Some(a), Some(b)) => format!("{:.3e}", rel(a, b)),
                (None, None) => "-".to_string(),
                _ => "form-differs".to_string(),
            };
            let flip = match &o.router {
                Some(rt) if diverged.is_none() => {
                    let (ok, set_differs) =
                        check_router(set, split, hp, r8, o.layer, rt, input_ok)?;
                    pass &= ok;
                    set_differs
                }
                _ => false,
            };
            if flip {
                diverged = Some(o.layer);
            }
            let ok = r.is_finite() && ratio <= Z;
            let pinned = diverged.is_none();
            let tag = if pinned {
                verdict(ok && form_ok)
            } else if flip {
                "diverges here (near tie): diagnostic from here on"
            } else {
                "diagnostic"
            };
            println!(
                "envelope set={} L={} {:?} streams_rel={r:.3e} carried={r_prev:.3e} bound={bound:.3e} \
                 ratio={ratio:.3} (body {:.3e} mix {:.3e}) fold_rel={fold}: {tag}",
                set.name,
                o.layer,
                o.stage,
                body_term.sqrt(),
                mix_term.sqrt()
            );
            if pinned {
                pass &= ok && form_ok;
                worst = worst.max(ratio);
            } else {
                pass &= form_ok;
            }
            if o.stage == Stage::Attn {
                input_ok = ok;
            }
            r_prev = r;
        }
        if let Some(l) = diverged {
            println!(
                "set {}: the step leaves ik's path at layer {l}'s routing (a near tie); the seams \
                 after it and the head are diagnostics",
                set.name
            );
        }
        Ok((pass, worst, diverged.is_none().then_some(r_prev)))
    }

    // ------------------------------------------------------------ selection

    /// What the selection pins carry from one attention seam to the next,
    /// per plan stream: the list its indexer layer wrote, and the relative
    /// spread of the index key its key source wrote this step.
    #[derive(Default)]
    struct SelState {
        lists: Vec<Option<Vec<u32>>>,
        key_rho: Vec<Option<f64>>,
    }

    impl SelState {
        fn slot<T>(v: &mut Vec<Option<T>>, s: usize) -> &mut Option<T> {
            if v.len() <= s {
                v.resize_with(s + 1, || None);
            }
            &mut v[s]
        }
    }

    /// `γ(n) = n·u / (1 − n·u)`.
    fn gamma(n: usize) -> f64 {
        let nu = n as f64 * U;
        nu / (1.0 - nu)
    }

    /// The order-preserving key of a score (the kernels' `order_key`).
    fn key_of(v: f32) -> u32 {
        let b = v.to_bits();
        let b = if b == 0x8000_0000 { 0 } else { b };
        if b & 0x8000_0000 != 0 {
            !b
        } else {
            b | 0x8000_0000
        }
    }

    /// The `k` rows of `scores` with the largest keys, ties to the lower row,
    /// ascending: the list the top-k pass writes (`gate_deepseek41_index.rs`
    /// `exact_top`).
    fn exact_top(scores: &[f32], k: usize) -> Vec<u32> {
        let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
        idx.sort_by(|&a, &b| {
            key_of(scores[b as usize])
                .cmp(&key_of(scores[a as usize]))
                .then(a.cmp(&b))
        });
        let mut top = idx[..k].to_vec();
        top.sort_unstable();
        top
    }

    /// ik's exact scores of rows `0 .. n` and the band each of ours may sit
    /// from it [derived]: `s_t = Σ_h w_h · relu(q_h·k_t)` in f64 at ik's query,
    /// scaled weights and keys; `β_t = Z_TIE·σ_t + ε_t`. `σ_t` is first order
    /// in three independent input errors — each weight off by `ρ_w·rms(w)`,
    /// each query value by `ρ_q·rms(q)` (so `q_h·k_t` by `ρ_q·rms(q)·|k_t|`),
    /// and on the row `written` this step, each key value by `ρ_k·rms(k_t)` —
    /// through the heads whose dot is positive. `ε_t` is the two sides'
    /// roundings: ik's 128-long f32 dots and 32-head sum (`γ(128)`, `γ(32)`)
    /// and our tensor-core dot ([`TC_UNITS`]) over the products' magnitude.
    #[allow(
        clippy::too_many_arguments,
        reason = "one band: ik's three inputs, the three input spreads and the written row"
    )]
    fn score_band(
        q: &[f32],
        w: &[f32],
        keys: &[u16],
        n: usize,
        rho_q: f64,
        rho_w: f64,
        rho_k: f64,
        written: Option<usize>,
    ) -> (Vec<f64>, Vec<f64>) {
        let rms = |v: &[f32]| (sumsq(v) / v.len() as f64).sqrt();
        let (dq, dw) = (rho_q * rms(q), rho_w * rms(w));
        let mut score = Vec::with_capacity(n);
        let mut beta = Vec::with_capacity(n);
        for t in 0..n {
            let k: Vec<f64> = keys[t * KEY_DIM..(t + 1) * KEY_DIM]
                .iter()
                .map(|&b| f64::from(half_to_f32(b)))
                .collect();
            let kn = k.iter().map(|v| v * v).sum::<f64>().sqrt();
            let k_rms = kn / (KEY_DIM as f64).sqrt();
            let (mut sc, mut var, mut mag, mut sum) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (h, &wh) in w.iter().enumerate().take(KEY_HEADS) {
                let qh = &q[h * KEY_DIM..(h + 1) * KEY_DIM];
                let (mut d, mut m, mut qn) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in qh.iter().zip(&k) {
                    let a = f64::from(a);
                    d += a * b;
                    m += (a * b).abs();
                    qn += a * a;
                }
                let wh = f64::from(wh);
                let relu = d.max(0.0);
                sc += wh * relu;
                var += (dw * relu).powi(2);
                if d > 0.0 {
                    var += (wh * dq * kn).powi(2);
                    if Some(t) == written {
                        var += (wh * rho_k * k_rms * qn.sqrt()).powi(2);
                    }
                }
                mag += wh.abs() * m;
                sum += wh.abs() * relu;
            }
            score.push(sc);
            beta.push(
                Z_TIE * var.sqrt() + (gamma(KEY_DIM) + TC_UNITS * U) * mag + gamma(KEY_HEADS) * sum,
            );
        }
        (score, beta)
    }

    /// Our list against ik's under the tie rule of `gate_deepseek41_index.rs`
    /// (`ids_vs_rule`): `s_k` is ik's `k`-th score (ties to the lower row),
    /// and a row of the symmetric difference passes only when `|s_t − s_k| ≤
    /// β_t + β_k`. Returns the rows of the difference, those outside the
    /// band (a row past `n` is always outside), and the rows the band holds.
    fn list_vs_ik(
        ours: &[u32],
        ik: &[u32],
        score: &[f64],
        beta: &[f64],
        k: usize,
    ) -> (usize, usize, usize) {
        let mut order: Vec<usize> = (0..score.len()).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        let kth = order[k - 1];
        let (sk, bk) = (score[kth], beta[kth]);
        let near = |t: usize| (score[t] - sk).abs() <= beta[t] + bk;
        let (mut diff, mut off) = (0usize, 0usize);
        for (a, b) in [(ours, ik), (ik, ours)] {
            for &t in a.iter().filter(|t| !b.contains(t)) {
                diff += 1;
                let t = t as usize;
                off += usize::from(t >= score.len() || !near(t));
            }
        }
        let band = (0..score.len()).filter(|&t| near(t)).count();
        (diff, off, band)
    }

    /// What swapping ik's list for ours alone does to layer `l`'s attention
    /// output: `|y(ours) − y(ik)| / |y(ik)|`, each `y` the attention in f64
    /// at ik's roped queries, its window (`dsv4_raw_k_write-L`, the step's
    /// window rows), the stream's rows the list names (the source layer's
    /// cache after the step's write) and the file's sinks.
    fn swap_attention(
        set: &Set,
        split: &Split,
        hp: &Hparams,
        l: usize,
        s: usize,
        ours: &[u32],
        ik: &[u32],
    ) -> Result<f64, GateError> {
        let man = &set.man;
        let width = hp.head_dim;
        let st = hp.layers[l]
            .stream
            .ok_or("a selecting layer attends no stream")?;
        let q = named(man, &format!("q_rope-{l}"))?;
        let (_, raw) = node(man, &format!("dsv4_raw_k_write-{l}"), "SET_ROWS")?;
        let raw = widened_f16_rows_in(&man.dir, raw)?;
        let rows = cache_rows(
            man,
            &format!("{}_k_write-{}", STREAMS[s], st.kv_source),
            "-",
        )?
        .ok_or_else(|| format!("layer {l}: no cache of its stream's rows after the step"))?;
        let sinks = split_f32(split, &names::attn_sinks(l), hp.n_head)?;
        let pos = set.pos as usize;
        let len = (set.plan.pos[0] - set.plan.raw_first[0] + 1) as usize;
        let widen = |bits: &[u16]| -> Vec<f64> {
            bits.iter().map(|&b| f64::from(half_to_f32(b))).collect()
        };
        let window: Vec<Vec<f64>> = (pos + 1 - len..=pos)
            .map(|c| widen(&raw[c * width..(c + 1) * width]))
            .collect();
        let scale = 1.0 / (width as f64).sqrt();
        let attend = |list: &[u32]| -> Vec<f64> {
            let keys: Vec<Vec<f64>> = window
                .iter()
                .cloned()
                .chain(list.iter().map(|&r| {
                    let r = r as usize;
                    widen(&rows[r * width..(r + 1) * width])
                }))
                .collect();
            let mut y = vec![0.0f64; hp.n_head * width];
            for h in 0..hp.n_head {
                let qh: Vec<f64> = q[h * width..(h + 1) * width]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let logits: Vec<f64> = keys
                    .iter()
                    .map(|k| scale * qh.iter().zip(k).map(|(a, b)| a * b).sum::<f64>())
                    .collect();
                let sink = f64::from(sinks[h]);
                let mx = logits.iter().fold(sink, |a, &b| a.max(b));
                let p: Vec<f64> = logits.iter().map(|&x| (x - mx).exp()).collect();
                let denom = p.iter().sum::<f64>() + (sink - mx).exp();
                let yh = &mut y[h * width..(h + 1) * width];
                for (pi, k) in p.iter().zip(&keys) {
                    for (o, v) in yh.iter_mut().zip(k) {
                        *o += pi * v;
                    }
                }
                for o in yh.iter_mut() {
                    *o /= denom;
                }
            }
            y
        };
        let (a, b) = (attend(ours), attend(ik));
        let d: f64 = a.iter().zip(&b).map(|(x, y)| (x - y).powi(2)).sum();
        let n: f64 = b.iter().map(|y| y * y).sum();
        Ok((d / n).sqrt())
    }

    /// The selection at layer `l`'s attention seam in a set where its stream
    /// selects (`n_vis > top_k`; `None` elsewhere). An indexer layer pins its
    /// list as the exact top-k of its own scores, its query and weights
    /// inside their envelope (`Z·sqrt(r_fold² + v)`, `v` ik's quantizers over
    /// the inputs: q8_2 of `attn_norm` for q_a and of `qr_norm` for the
    /// query's projection, q8_K against our q8_1 of `attn_norm` for the
    /// weights'), and the list against ik's `lid_top_k-L` under
    /// [`list_vs_ik`] with [`score_band`]; a layer that reads another's list
    /// pins that it read that list. Returns the passes of the pins on our
    /// own step (the exact top-k, the list read) and of those against ik's
    /// nodes and, where our list and ik's differ, the swap's relative
    /// variance at the attention output.
    fn check_selection(
        set: &Set,
        split: &Split,
        hp: &Hparams,
        o: &SeamOut,
        r_fold: f64,
        state: &mut SelState,
    ) -> Result<Option<(bool, bool, f64)>, GateError> {
        let l = o.layer;
        let Some(st) = hp.layers[l].stream else {
            return Ok(None);
        };
        let s = stream_index(&set.plan, st.ratio)?;
        let n_vis = set.plan.streams[s].n_visible[0] as usize;
        let k = set.top_k;
        if n_vis <= k {
            return Ok(None);
        }
        let man = &set.man;
        let list = o
            .list
            .as_ref()
            .filter(|v| v.len() >= k)
            .ok_or_else(|| format!("layer {l}: its seam holds no list of {k}"))?;
        let ours = &list[..k];
        let ts = st.topk_source;
        let ik: Vec<u32> = ref_ints(
            man,
            &format!("lid_top_k-{ts}"),
            0,
            RowKind::Tensor,
            Layout::Flat,
        )?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()?;
        let (own, vs_ik, what) = if hp.layers[l].indexer {
            let ix = o
                .index
                .as_ref()
                .ok_or_else(|| format!("layer {l}: its seam holds no indexer taps"))?;
            let exact = ix.scores.len() >= n_vis && ours == exact_top(&ix.scores[..n_vis], k);
            let x = named(man, &format!("attn_norm-{l}"))?;
            let qr = named(man, &format!("qr_norm-{l}"))?;
            let ik_q = named(man, &format!("lid_q_hadamard-{l}"))?;
            let w_name = format!("lid_weights-{l}");
            let ik_w = f32s(
                man,
                man.tensors
                    .iter()
                    .find(|r| r.op == "SCALE" && r.src0.as_deref() == Some(w_name.as_str()))
                    .ok_or_else(|| format!("no SCALE of {w_name}"))?,
            )?;
            let ty_of = |name: String| {
                split
                    .find(&name)
                    .map(|(_, t)| t.ty)
                    .ok_or_else(|| format!("{name} is not in the file"))
            };
            let v_qr = match ty_of(names::indexer_attn_q_b(l))? {
                GgmlType::BF16 => v_bf16(&qr),
                _ => v_q8_2(&qr),
            };
            let v_w = v_proj_in(ty_of(names::indexer_proj(l))?, &x)?;
            let rho_q = Z * (r_fold * r_fold + v_q8_2(&x) + v_qr).sqrt();
            let rho_w = Z * (r_fold * r_fold + v_w).sqrt();
            let (q_rel, w_rel) = (rel(&ix.q, &ik_q), rel(&ix.w, &ik_w));
            let inputs = q_rel <= rho_q && w_rel <= rho_w;
            if st.index_key_source == l {
                *SelState::slot(&mut state.key_rho, s) = Some(std::f64::consts::SQRT_2 * rho_w);
            }
            let rho_k = state
                .key_rho
                .get(s)
                .copied()
                .flatten()
                .unwrap_or(std::f64::consts::SQRT_2 * rho_w);
            let (_, kv) = node(man, &format!("lid_k-{l}"), "VIEW")?;
            let keys = widened_f16_rows_in(&man.dir, kv)?;
            if keys.len() < n_vis * KEY_DIM {
                return Err(format!("lid_k-{l} holds fewer than {n_vis} keys").into());
            }
            let written = set.plan.streams[s].state_write.first().map(|&w| w as usize);
            let (score, beta) =
                score_band(&ik_q, &ik_w, &keys, n_vis, rho_q, rho_w, rho_k, written);
            let (diff, off, band) = list_vs_ik(ours, &ik, &score, &beta, k);
            *SelState::slot(&mut state.lists, s) = Some(ours.to_vec());
            (
                exact,
                inputs && off == 0,
                format!(
                    "exact_top={exact} q_rel={q_rel:.3e} (bound {rho_q:.3e}) w_rel={w_rel:.3e} \
                     (bound {rho_w:.3e}) symdiff={diff} outside_tie_band={off} tie_band_rows={band}"
                ),
            )
        } else {
            let same = state.lists.get(s).and_then(Option::as_deref) == Some(ours);
            (same, true, format!("reads layer {ts}'s list: {same}"))
        };
        let differs = {
            let (mut a, mut b) = (ours.to_vec(), ik.clone());
            a.sort_unstable();
            b.sort_unstable();
            a != b
        };
        let v_swap = if differs {
            swap_attention(set, split, hp, l, s, ours, &ik)?.powi(2)
        } else {
            0.0
        };
        println!(
            "select set={} L={l} n_vis={n_vis} top_k={k} {what} swap_attn_rel={:.3e}: own {}, \
             against ik {}",
            set.name,
            v_swap.sqrt(),
            verdict(own),
            verdict(vs_ik)
        );
        Ok(Some((own, vs_ik, v_swap)))
    }

    // -------------------------------------------------------------- routing

    /// One f32 ulp at `v`.
    fn ulp32(v: f64) -> f64 {
        let a = v.abs() as f32;
        if a < f32::MIN_POSITIVE {
            return f64::from(f32::from_bits(1));
        }
        f64::from(f32::from_bits(a.to_bits() & 0x7f80_0000)) * f64::from(f32::EPSILON)
    }

    /// The exact `sqrt(ln(1 + e^x))`.
    fn softplus64(x: f32) -> f64 {
        let x = f64::from(x);
        if x > 20.0 {
            x.sqrt()
        } else {
            (1.0 + x.exp()).ln().sqrt()
        }
    }

    /// How far one side's f32 score can sit from the exact score at `x`
    /// (the MoE chain gate's `softplus_err`).
    fn softplus_err(x: f32, e_ulps: f64, l_ulps: f64) -> f64 {
        let p = softplus64(x);
        if x > 20.0 {
            return 0.5 * ulp32(p);
        }
        let e = f64::from(x).exp();
        let y = 1.0 + e;
        let sp = y.ln();
        let dy = e_ulps * ulp32(e) + 0.5 * ulp32(y);
        let dsp = dy / (y - dy) + l_ulps * ulp32(sp);
        dsp / p + 0.5 * ulp32(p)
    }

    /// The MoE chain gate's `tie_margin`: the smallest gap over band sum
    /// between an expert of ik's first six and one after it (above 1:
    /// decided).
    fn tie_margin(
        ik_logits: &[f32],
        ik_sel: &[f32],
        logits: &[f32],
        probs: &[f32],
        bias: &[f32],
    ) -> f64 {
        let band: Vec<f64> = (0..N_EXPERT)
            .map(|e| {
                let (lo, lk) = (logits[e], ik_logits[e]);
                let sel_o = f64::from(probs[e] + bias[e]);
                (softplus64(lo) - softplus64(lk)).abs()
                    + softplus_err(lo, DEVICE_EXP_ULPS, DEVICE_LOG_ULPS)
                    + softplus_err(lk, HOST_EXP_ULPS, HOST_LOG_ULPS)
                    + 0.5 * ulp32(sel_o)
                    + 0.5 * ulp32(f64::from(ik_sel[e]))
            })
            .collect();
        let mut order: Vec<usize> = (0..N_EXPERT).collect();
        order.sort_by(|&a, &b| {
            (ik_sel[b] + 0.0)
                .total_cmp(&(ik_sel[a] + 0.0))
                .then(b.cmp(&a))
        });
        let mut worst = f64::INFINITY;
        for p in 0..N_USED {
            let a = order[p];
            for &b in &order[p + 1..] {
                let gap = f64::from(ik_sel[a]) - f64::from(ik_sel[b]);
                worst = worst.min(gap / (band[a] + band[b]));
            }
        }
        worst
    }

    /// Layer `l`'s routed ids against ik's `ffn_moe_topk-L`, in order. A
    /// difference passes only as a near tie (`tie_margin` at most 1) while
    /// the layer's attention output is inside its envelope. Returns the pass
    /// and whether the two sets of experts differ — not only their order,
    /// which moves nothing but a sum's order. Where they differ, what the
    /// swap alone does to the streams prints: the two sides' weighted host
    /// sums of the experts only one side picked, at ik's normed input, carried
    /// through `post` (the ffn HC_PRE's) against ik's `l_out-L`.
    fn check_router(
        set: &Set,
        split: &Split,
        hp: &Hparams,
        r8: bool,
        l: usize,
        rt: &RouterHost,
        input_ok: bool,
    ) -> Result<(bool, bool), GateError> {
        let man = &set.man;
        let topk = man.tensor(&format!("ffn_moe_topk-{l}"), 0)?;
        let ik: Vec<u32> = topk_ids_logical_within(man, topk, u32::try_from(N_EXPERT)?)?
            .iter()
            .map(|&i| i.cast_unsigned())
            .collect();
        if rt.ids == ik {
            return Ok((true, false));
        }
        let (mut a, mut b) = (rt.ids.clone(), ik.clone());
        a.sort_unstable();
        b.sort_unstable();
        let set_differs = a != b;
        let ik_logits = named(man, &format!("ffn_moe_logits-{l}"))?;
        let ik_sel = named(man, &format!("ffn_moe_probs_biased-{l}"))?;
        let bias = split_f32(split, &names::exp_probs_b(l), N_EXPERT)?;
        let margin = tie_margin(&ik_logits, &ik_sel, &rt.logits, &rt.probs, &bias);
        let waived = margin <= 1.0 && input_ok;
        let swap = if set_differs {
            format!("{:.3e}", swap_effect(set, split, hp, r8, l, rt, &ik)?)
        } else {
            "-".to_string()
        };
        println!(
            "router set={} L={l} ids={:?} ik_ids={ik:?} set_differs={set_differs} \
             tie_margin={margin:.3e} input_in_envelope={input_ok} swap_streams_rel={swap}: {}",
            set.name,
            rt.ids,
            if waived { "near tie: waived" } else { "FAIL" }
        );
        Ok((waived, set_differs))
    }

    /// `|post| · |Σ_{ours∖ik} w°·E(x) − Σ_{ik∖ours} wᵏ·E(x)| / |l_out-L|` at
    /// ik's normed input `x`, the experts computed by the host tier's own
    /// code over the file.
    fn swap_effect(
        set: &Set,
        split: &Split,
        hp: &Hparams,
        r8: bool,
        l: usize,
        rt: &RouterHost,
        ik: &[u32],
    ) -> Result<f64, GateError> {
        let man = &set.man;
        let ik_w = named(man, &format!("ffn_moe_weights_scaled-{l}"))?;
        let x = named(man, &format!("ffn_norm-{l}"))?;
        let (hc, _) = hc_pre(man, &names::hc_ffn_scale(l))?;
        let s = named(man, &format!("l_out-{l}"))?;
        let first = split.shard_path(0).ok_or("the file has no shard 0")?;
        let mut host = host_run(std::sync::Arc::new(Split::open(first)?), hp, l..l + 1, r8)?;
        let xt = Tensor2 {
            ne0: x.len(),
            ne1: 1,
            data: x,
        };
        let only = |a: &[u32], w: &[f32], b: &[u32]| -> Vec<(u32, f32)> {
            a.iter()
                .zip(w)
                .filter(|(e, _)| !b.contains(e))
                .map(|(&e, &wv)| (e, wv))
                .collect()
        };
        let mut ours = vec![0.0f32; hp.n_embd];
        let mut theirs = vec![0.0f32; hp.n_embd];
        host.experts_into(l, &xt, &only(&rt.ids, &rt.weights, ik), &mut ours, 1)?;
        host.experts_into(l, &xt, &only(ik, &ik_w, &rt.ids), &mut theirs, 1)?;
        let d: Vec<f32> = ours.iter().zip(&theirs).map(|(a, b)| a - b).collect();
        let p: f64 = hc[4..8].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        Ok((p * sumsq(&d) / sumsq(&s)).sqrt())
    }

    /// The top two of `v` by (value desc, id asc): ids and values.
    fn top2(v: &[f32]) -> (usize, f32, usize, f32) {
        let ahead = |a: usize, b: usize| v[a] > v[b] || (v[a] == v[b] && a < b);
        let (mut best, mut second) = (0usize, usize::MAX);
        for i in 1..v.len() {
            if ahead(i, best) {
                second = best;
                best = i;
            } else if second == usize::MAX || ahead(i, second) {
                second = i;
            }
        }
        (best, v[best], second, v[second])
    }

    /// The head's weight type and both engines' worst-case rounding of the activation it reads: the
    /// argmax is ik's, or ik's own logit at ours lies within `flip::head_cap` of its top.
    #[derive(Clone, Copy)]
    struct HeadForm {
        ty: GgmlType,
        rel: SiteRel,
    }

    /// The head's [`HeadForm`], read from the file: `output.weight`'s type, whose activation both
    /// engines round (`act_rule::site_rel`).
    fn head_formats(split: &Split) -> Result<HeadForm, GateError> {
        let name = names::output();
        let (_, info) = split
            .find(&name)
            .ok_or_else(|| format!("the file has no {name}"))?;
        let rel = site_rel(info.ty, Arm::Gemv).ok_or_else(|| {
            format!(
                "{name} is {}: act_rule::site_rel names no activation rule for it, so the head's \
                 tie band has no terms",
                info.ty
            )
        })?;
        Ok(HeadForm { ty: info.ty, rel })
    }

    /// The head end: the argmax equals `result_output`'s (`argmax`), and the logits sit
    /// inside the envelope carried one step on — the last streams' collapse
    /// keeps their relative error (`acc`, the envelope's variance there), and
    /// the head's Q6_K reads our norm's q8_1 per 128 against ik's q8_2 (a Q8_0 head our f32). A tie band replaces the
    /// strict argmax where ik's top logits are near flat: its band is the carried distance and the
    /// head's two roundings at their worst crest as independent errors. Returns whether the head
    /// passed and whether it was held (the step stayed on ik's path to it) rather than a diagnostic.
    fn check_head(
        set: &Set,
        logits: &[f32],
        (carried, head_ty): (Option<f64>, GgmlType),
        form: HeadForm,
    ) -> Result<(bool, bool), GateError> {
        let want = named(&set.man, "result_output")?;
        let norm = named(&set.man, "result_norm")?;
        let r_in = carried.unwrap_or(f64::NAN);
        // A Q8_0 or BF16 head reads our f32 norm: only ik rounds it.
        let ours = match head_ty {
            GgmlType::Q8_0 | GgmlType::BF16 => 0.0,
            _ => v_q8(&norm, 128),
        };
        let bound = (r_in * r_in + ours + v_q8_2(&norm)).sqrt();
        let r = rel(logits, &want);
        let (a, av, b, bv) = top2(logits);
        let (ka, kav, kb, kbv) = top2(&want);
        let ours = u32::try_from(a)?;
        let joint = form.rel.joint();
        let band = r_in.hypot(joint);
        let rms = (sumsq(&want) / want.len() as f64).sqrt();
        let argmax_ok = head_tie(&want, ours, band);
        let tie = format!(
            ", argmax tie band: ik's logit at ours {:.3e} below its top, cap {:.3e} = \
             6 · band {band:.3e} · rms {rms:.3e} (band = hypot(carried {r_in:.3e}, \
             joint {joint:.3e}); the head's {} activation: ik {:.3e}, ours {:.3e})",
            head_gap(&want, ours),
            head_cap(band, &want),
            form.ty,
            form.rel.ik,
            form.rel.ours
        );
        let ok = argmax_ok && r.is_finite() && r <= Z * bound;
        println!(
            "head set={}: top1 {a} (margin {:.4} over {b}) ik top1 {ka} (margin {:.4} over {kb}), \
             logits_rel={r:.3e} carried={r_in:.3e} bound={bound:.3e} ratio={:.3}{tie}: {}",
            set.name,
            av - bv,
            kav - kbv,
            r / bound,
            if carried.is_some() {
                verdict(ok)
            } else {
                "diagnostic (the step left ik's path)"
            }
        );
        Ok((ok || carried.is_none(), carried.is_some()))
    }

    // ------------------------------------------------------------ kld walk

    /// The loss tool's model behind a read of every row it hands the walk: each scored row's depth (its largest
    /// logit less its smallest) and the gap between its two best logits, in the order the base's records are.
    struct Rows<'a> {
        inner: Steps<'a>,
        depth: Vec<f64>,
        gap: Vec<f64>,
    }

    impl PplModel for Rows<'_> {
        fn reset(&mut self) -> Result<(), GateError> {
            self.inner.reset()
        }

        fn step(&mut self, token: u32) -> Result<(), GateError> {
            self.inner.step(token)
        }

        fn logits(&mut self) -> Result<Vec<f32>, GateError> {
            let row = self.inner.logits()?;
            let min = row.iter().copied().fold(f32::INFINITY, f32::min);
            let (_, best, _, next) = top2(&row);
            self.depth.push(f64::from(best - min));
            self.gap.push(f64::from(best - next));
            Ok(row)
        }
    }

    /// Clause `--kld-walk`: the walk of the loss tool over the prose corpus's first ids, twice, then scored.
    ///
    /// The walks write one file each. Every chunk starts from a reset, so the second walk's first chunk is the
    /// first walk's first chunk again only if the reset left nothing of the chunk before it: the bytes are
    /// equal. The first file scored against the same model (`score_ppl`, the rows read again) has, at every
    /// scored position, a stored log-probability `lp` and the exact `lq` of the row. Above the floor
    /// `|lp − lq| ≤ ε`, `ε` half the record's step plus the f32 slack (`F32_SLACK`: the loss tool's own
    /// records are held to it by `gate_exaone_kld`), so those entries add at most `ε·e^ε` to the position's
    /// KLD `Σ e^lp (lp − lq)`, their stored mass being `e^ε` times the exact one. The `n_f` entries at level 0
    /// hold the mass `M = n_f·e^min_log_prob` between them, each `lp − lq` at least `−ε` and at most the row's
    /// depth below the floor, `max(0, depth − FLOOR_NATS) + ε`, so they add between `−ε·M` and `M·(that)`.
    /// The mean KLD lies within the mean of those bounds. The top id is the record's unless the two best
    /// logits are within `2ε`: a flip needs the stored order of two entries opposite to the exact one, each
    /// off by at most `ε`, so the flips cannot outnumber the positions whose two best logits are that close.
    fn kld_walk(m: &mut Deepseek41Model, hp: &Hparams) -> Result<bool, GateError> {
        let ids = bloomery_gpu_gates::prose_ids("engram", WALK_CTX * WALK_CHUNKS)?;
        let dir = std::env::temp_dir().join(format!(
            "bloomery-gate_deepseek41_step-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        let result = kld_walk_in(m, hp, &ids, &dir);
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    fn kld_walk_in(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        ids: &[u32],
        dir: &std::path::Path,
    ) -> Result<bool, GateError> {
        let (a, b) = (dir.join("a.kld"), dir.join("b.kld"));
        write_base(&mut Steps(&mut *m), ids, WALK_CTX, hp.n_vocab, &a)?;
        write_base(&mut Steps(&mut *m), ids, WALK_CTX, hp.n_vocab, &b)?;
        let same_bytes = std::fs::read(&a)? == std::fs::read(&b)?;
        let base = KldBase::open(&a, hp.n_vocab)?;
        let mut rows = Rows {
            inner: Steps(&mut *m),
            depth: Vec::new(),
            gap: Vec::new(),
        };
        let s = score_ppl(&base, &mut rows)?;
        if rows.depth.len() != s.n || s.n != base.records().len() {
            println!(
                "kld_walk: {} rows read, {} positions scored, {} records FAIL",
                rows.depth.len(),
                s.n,
                base.records().len()
            );
            return Ok(false);
        }
        let (mut band, mut ties) = (0.0f64, 0usize);
        for (r, (&depth, &gap)) in base.records().zip(rows.depth.iter().zip(&rows.gap)) {
            let eps = f64::from(r.scale) / 2.0 + F32_SLACK;
            let at_floor = r.levels().filter(|&q| q == 0).count() as f64;
            let mass = at_floor * f64::from(r.min_log_prob).exp();
            band += eps * eps.exp() + mass * ((depth - f64::from(FLOOR_NATS)).max(0.0) + eps);
            ties += usize::from(gap <= 2.0 * eps);
        }
        band /= s.n as f64;
        let flips = s.n - s.same_top;
        let pass = same_bytes && s.n > 0 && s.kld.abs() <= band && flips <= ties;
        println!(
            "--kld-walk ctx={WALK_CTX} chunks={WALK_CHUNKS} positions={} same_bytes={same_bytes} kld={:.3e} \
             band={band:.3e} same_top={}/{} close_pairs={ties} {}",
            s.n,
            s.kld,
            s.same_top,
            s.n,
            verdict(pass)
        );
        Ok(pass)
    }
}
