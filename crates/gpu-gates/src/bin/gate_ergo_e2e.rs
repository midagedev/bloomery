//! The Amazon Ergo end-to-end gate: the whole decode chain of the Ergo body (`crates/gpu-ergo`) on
//! the cut's fixture GGUF — layer 0's dense squared-ReLU block, layers 1 to 3 routed (256 experts
//! top-8, the card's through the relu² card leg with each expert's own output norm, the rest
//! through the common host tier, the shared expert with its norm), every layer's GQA at head 128
//! (layers 0 to 2 on the 512-key window ring roped in NORM pairs, layer 3 NoPE on a plane) and its
//! two gated residual joins, the head and the argmax — against mainline llama.cpp's frozen node
//! dumps of the same file (`refset::arch::ergo`, sets a to e, `just dump-ref-ergo`).
//!
//! Each prompt is fed one id a step from a reset (the body has no prompt batch, `gpu_ergo::prompt`),
//! and the oracle's reads are the set's own: each layer's output `l_out-L` at the last position of
//! each ubatch the set holds, the last position's logits row `result_output`, its 40 largest
//! logprobs (`topk.tsv`) and the 32 greedy tokens with their margins (`greedy.tsv`).
//!
//! The arms (the placement plans the body runs, one load each):
//! - `full`: every expert on the card (the gate plan on the gate card).
//! - `host`: the card budget the load's own floor and [`HOST_EXTRA`] (the floor read off the refusal of
//!   a budget below it), so about a quarter of each routed layer's experts sit on the card [derived]
//!   and every token's picks reach the host tier.
//! - `perm`: `host`'s plan with each routed layer's card experts the id tail (`256 − n .. 256`) and the
//!   host the head: the card's places are not the ids, so its gain rows are gathered in its stacks'
//!   order at the load (`ErgoBody::gain_gathered`).
//! - `zero`: the card budget the load's floor alone, so no routed layer has an expert on the card: the
//!   step's shadow runs the shared expert only, the back's join takes no card sum, and the load reads
//!   no gain rows (`rows::CardGain::Empty`).
//! - `paged`: `host`'s plan with each routed layer's host ids past its first [`PAGED_KEEP`] (the id
//!   tail, 149 or 150 a layer) on the NVMe tier, read through an arena of the floor's 37 slots a layer
//!   (`placement::expert_nvme_tier_at`: no room pages the cut's three equal routed layers, whose split
//!   floor `base + 3 W` is their need), the path the full file's plan takes (its paged experts 248 or
//!   249 of a layer's 256, through 103 slots).
//!
//! The clauses (each line ends in PASS or FAIL):
//! - `load_<arm>`: the card experts per routed layer are the arm's (256 on `full`, fewer on `host`,
//!   `perm` and `paged`, none on `zero`), the gain rows gathered exactly on `perm`, and an NVMe tier
//!   built exactly on `paged`.
//! - `layers_near_lcpp_<arm>` (sets b to d; set a is printed and held by the next clause): each
//!   layer's output at the last position within [`TAP_CEIL`] of the set's by `‖ours − oracle‖ /
//!   ‖oracle‖`, the first layer past it named, and the logits row within [`LOGITS_REL`].
//! - `free_rows_near_lcpp_<arm>` (set a's free chain, every row the oracle keeps): each exchange of
//!   picks a near tie of the oracle's biased scores ([`flip::Flip::allowed`] at [`ROUTER_BAND`]), at
//!   most [`FREE_FLIPS_MAX`] of them; every row no exchange reaches ([`refset::flip::held_rows`])
//!   within [`TAP_CEIL`] (a NaN row is past it), those rows at least [`FREE_COVER_MIN`] of the rows;
//!   and our router's logits within [`ROUTER_BAND`] of the oracle's over the rows up to the first
//!   exchange.
//! - `forced_layers_near_lcpp_<arm>` (sets a to d): the oracle's routes planted at every routed layer
//!   and step ([`plant_routes`]), so no exchange can part the chain; each layer's output at the last
//!   position within [`TAP_CEIL`], the logits within [`LOGITS_REL`], and the router's picks after every
//!   step the plant's (the plant took). `forced_rows_near_lcpp_full` holds every row of set a on the
//!   planted chain within [`TAP_CEIL`] with no exchange.
//! - `depth_near_lcpp` (`full`, set e, 1,207 ids over three ubatches): the window layers' outputs at
//!   positions 511, 1023 and 1206 and the last layer's and the logits row at 1206, in the same bands:
//!   the ring past its 512 keys.
//! - `greedy_forced_<arm>` (all but `perm`; set a, the captured step): the oracle's 32 greedy tokens
//!   fed as input; our log-softmax at each oracle token within the gross-defect floor [`GREEDY_GROSS`]
//!   of the oracle's logprob. The strict band ([`LP_BAND`], and the argmax at the steps whose margin is
//!   at least `2 · LP_BAND`) is DEFERRED with its reason ([`GREEDY_DEFERRED`]) and printed: the cut's
//!   router sits on near ties, so the free greedy positions exchange picks the forced clause above
//!   holds on the oracle's routes instead.
//! - `greedy_graph_is_eager_<arm>` (all but `perm`; set a and its 32 greedy tokens): the captured
//!   chain's logits after each of the 63 steps equal the eager walk's bit for bit.
//! - `plant_refuses_capture` (`full`): a plant puts the model in eager steps and leaves no capture; a
//!   `Graph` step that would capture with the plant standing is refused by name and poisons nothing;
//!   unplanted, the step captures and replays.
//! - `plant_edges` (`full`, taps armed): picks planted that are not the router's are the picks every
//!   routed layer takes; a `None` entry takes its layer's plant back and leaves the others'; a list
//!   naming an expert twice is refused by name and leaves no plant standing.
//! - `paged_bits_host` (`paged`): set a fed a step at a time gives every step's logits row the `host`
//!   arm's bit for bit: an expert the host leg reads from an arena slot is the expert it reads from
//!   the file mapping.
//! - `tier_paged` (`paged`): the plan pages each routed layer's id tail past [`PAGED_KEEP`] through an
//!   arena of the floor's slots; the load's tier covers each routed layer at those slots and serves
//!   its NVMe ids and none the host keeps; over the arm's run it missed, filled and evicted, and read
//!   no arena id through the file mapping.
//! - `reset_rewinds` (`full`): set a again after a reset gives the same logits bit for bit.
//! - `finite_and_fault_clean`: every row read is finite and the fault word clean, after each arm.
//!
//! The I-quant arms (`--iq PATH`, the file `tools/ref/ergo-iq-fixture.sh` writes: the cut's three routed layers
//! retyped as the 1.8 bpw file's pairs, [`IQ_PAIRS`]): engine invariants over the `host`, `full`, `zero` and `paged`
//! plans of that file, as `iq_arms` lists them (`iq_file`, `iq_load_<arm>`, `iq_graph_is_eager_<arm>`,
//! `iq_<arm>_bits_host`, `tier_paged`). The frozen sets are the cut's MXFP4 dumps and describe
//! no other file, so no clause there compares with another engine.
//!
//! The importance collector's clauses ([`imatrix_clause`], last; `--imatrix DIR` keeps its two files there,
//! `--imatrix-only` runs them alone): the collector `generate_ergo --imatrix` walks with
//! (`bloomery_gpu_ergo::collect`: a load that holds no routed expert on the card, the `zero` plan) over set a's
//! ids fed one step each, with the taps armed.
//! - `imatrix_names`: the file opens through the quantizer's reader (`quantize::imatrix::Imatrix`), every tensor of
//!   it is F32, and it names exactly the weights the step feeds the collector: each layer's four attention
//!   projections and each routed layer's up and down stacks — 22 on the cut (16 and 6). Not the router's: the step's
//!   `RouteBlock::front` feeds the collector no router row, where the batch's `route_rows` does
//!   (`bloomery_gpu::routed_block`; the real file's imatrix holds 382 entries: 64 of each projection, 63 of each
//!   stack, no router). Not the shared
//!   expert's, the dense lead's or the head either (the head as `llama-imatrix` without `--process-output`). A weight
//!   the walk starts or stops collecting turns it red.
//! - `imatrix_counts`: a dense weight's count is the steps walked; every routed stack's counts total the steps times
//!   the picks a step makes, are the picks' own expert by expert (the probes'), and a down's are its up's.
//! - `imatrix_up`: an up entry's sums are the summed squares of the normed rows over each expert's picks — the
//!   rows the probes read back, not the un-normed `ffn_inp` — within [`IMAT_REL`] of the walk's own sum, and an
//!   expert no pick reached holds zeros only.
//! - `imatrix_down`: a down entry's sums are the summed squares of the squared-ReLU rows each pick's down read —
//!   the rows the host leg forms for the same picks and the same normed row through a one-column call of its own
//!   ([`HostScratch::par`]), not the up rows before the squared ReLU (whose distance is printed) — within
//!   [`IMAT_REL`].
//! - `imatrix_repeat`: a second walk from a reset collector writes the first file's bytes.
//!
//! Fixture-only: the family's sets are the fixture GGUF's (`tools/ref/fixture-only.sh`).
//!
//! FAIL-first (the mutants applied on the box, each reverted; the rounds' reports list their runs):
//! the feed-forward join's residual and shared rows swapped: the free, forced and depth clauses go
//! red; the per-expert gain rows read in id order whatever the card's places (`rows::CardGain::of`
//! always `Resident`): `perm` goes red and `host` stays green; the window ring at 511 keys:
//! `gate_ergo_attn` goes red (`depth_near_lcpp` stays under its band); the plant skipped at the
//! router (`routed_block.rs`): the forced clause's `plant took` reads false and goes red; the host
//! tier's enqueue-time state moved by a step (eps + 1 from position 40): `greedy_graph_is_eager`
//! goes red at step 10; the `capturing` refusal removed from the front (`routed_block.rs`) or the
//! eager switch from `plant_routes`: `plant_refuses_capture` goes red; a `None` plant entry that
//! leaves its layer's plant, a refused list that leaves the plants it made, or `RouteBufs::plant`
//! without its duplicate-id refusal: `plant_edges` goes red; `step.rs shadow` without its early
//! return on a card with no experts: the `zero` arm stops at the first step on the card leg's
//! missing stack (`CardGain::of` touching the gain tensor on an empty card stays green: that tensor
//! is resident on the card whatever its experts); a NaN row in the free clause's input (the
//! comparisons `o.2 > TAP_CEIL` and `f64::max` let it pass), the router's band at 1e-4 over the
//! rows up to the first exchange, and a greedy floor of 1e-3 each turn their clause red; the NVMe
//! tier's fill reading each expert's runs one id low (`host/nvtier.rs stack_runs`, round ergo8a):
//! `paged_bits_host` and the `paged` arm's oracle clauses go red, `host` stays green. The
//! last-row gather a batched prompt makes has no counterpart here: the body's prompt is steps,
//! whose one row is the last.
//!
//! FAIL-first of the collector's clauses (round ergo8bfix; each mutant applied on the box, its run red, the source put
//! back and `cmp`'d with its original): the up feed handed the un-normed `ffn_inp` row
//! (`crates/gpu-ergo/src/step.rs`): `imatrix_up` goes red (worst 1.0, 2,686,975 sums past the band), the other four
//! stay green; the up feed `per_pick` over the one normed row (`step.rs`): refused by name at the first step
//! (`imatrix::feed_routed: … x.len() 8192`), the gate red and no clause reached; every pick's expert id read one past
//! its own (`step.rs`): `imatrix_counts` and `imatrix_up` go red, the down clauses green (the host tap reads the
//! router's own ids); the walk collecting the shared expert's up as well (`step.rs`): `imatrix_names` goes red and
//! names the three weights beyond the step's feeds; the host down tap fed the up rows before the squared ReLU
//! (`model::ops`'s `sum_squares`): `imatrix_down` goes red (worst 1.0, 167,936 sums past the band); a collector reset
//! that kept the host side's sums (`imatrix::Collector::reset`): `imatrix_repeat` goes red, the first walk's clauses
//! green.

#[cfg(feature = "ergo")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(feature = "ergo")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "ergo")]
mod gate {
    use crate::gate_card;
    use bloomery_gpu::host::nvtier::{NvTier, NvTierStats};
    use bloomery_gpu::imatrix;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_ergo::{ErgoBody, ErgoModel, Route, plant_routes, set_taps};
    use bloomery_gpu_gates::{
        Fnv1a64, GateError, RefManifest, checks_failed, data_dir, flip, ref_tensor_logical_in,
        verdict,
    };
    use gguf::{GgmlType, Split};
    use model::arch::ergo::host;
    use model::arch::ergo::names;
    use model::arch::ergo::place::{PlaceError, plan_inputs};
    use model::arch::models;
    use model::moe::{HostLayer, HostScratch};
    use model::ops::Tensor2;
    use model::placement::workstation::{HostRead, PLAN_ROOM};
    use model::placement::{
        ArenaFloor, Device, ExpertList, PlacementError, Plan, PlanLevers, arena_slots,
        expert_nvme_tier_at,
    };
    use model::r8file::R8Source;
    use refset::arch::ergo::{self, LCPP};
    use refset::arch::prompt_tables;
    use std::path::{Path, PathBuf};

    pub const NAME: &str = "gate_ergo_e2e";

    /// The positions every load holds: set e's 1,207 ids and its greedy run fit.
    const CTX: usize = 2048;

    /// The card budget the `host` arm takes past the load's own floor, in bytes: a routed layer's
    /// 256 MXFP4 experts are ~1.14 GB on the card (2 · 512 · 8192 values at 4.25 bits a value each)
    /// [derived], so 1 GB past the floor holds about a quarter of the three routed layers' experts.
    const HOST_EXTRA: u64 = 1_000_000_000;

    /// The ceiling of a layer output's relative distance from the oracle's.
    // PIN(2026-12-05): provisional, the K-EXAONE and Kimi K3 fixture e2e gates' first ceiling (5e-2);
    // the parts' measured distances (attention 1.2e-3, card experts 1.6e-3, host experts 7.2e-3,
    // joins 4e-1 of their own bound: ergo4-6) predict 1e-3 to 1e-2 [derived]. Re-pinned from this
    // gate's first box run, which prints every distance, never tuned to pass.
    const TAP_CEIL: f64 = 5.0e-2;

    /// The ceiling of the last position's logits row's relative distance from the oracle's.
    // PIN(2026-12-05): provisional as TAP_CEIL.
    const LOGITS_REL: f64 = 5.0e-2;

    /// The ceiling of `|our log-softmax − the oracle's logprob|` at an oracle greedy token.
    // PIN(2026-12-05): provisional: the logits' relative band times the cut's largest logit
    // magnitude (~4 [derived from the set's logprobs, −3 to −8]) is 0.2; re-pinned from the first run.
    const LP_BAND: f64 = 2.0e-1;

    /// The relative band of the router's input the flip cap is read at ([`flip::flip_cap`]: two
    /// biased scores each moving by about this band times the oracle's score row's RMS, three
    /// deviations each).
    // PIN(2026-12-05): proposed (round ergo7b), from b06's probe of set a on the full arm: the
    // router logits' distance from the oracle's, 1.0e-3 to 3.4e-3 at every routed row before the
    // first exchange and 8.0e-3 at the worst row after one (position 28, layer 2), rounded up. The
    // three exchanges' pair errors (2.1e-3 to 2.9e-3) sit under the cap it gives (6 · 1e-2 · the
    // row's RMS); a broken router moves its scores by order one, far past it.
    const ROUTER_BAND: f64 = 1.0e-2;

    /// The most exchanges of picks set a's free chain may carry over its 63 routed rows the oracle
    /// keeps (31 positions of layers 1 and 2, the last of layer 3).
    // PIN(2026-12-05): proposed (round ergo7b): b06 and b07 measured 3 on each arm (positions 13,
    // 28 and 30); a router with a wrong bias, norm or score picks a set sharing about 8 · 8 / 256 of
    // its experts with the oracle's at every row, so about 63; 8 is under an eighth of the rows.
    const FREE_FLIPS_MAX: usize = 8;

    /// The least share of set a's rows the oracle keeps that the free chain holds once the rows a
    /// near-tie exchange reaches are left out ([`refset::flip::held_rows`]).
    // PIN(2026-12-05): proposed (round ergo7b): b06's three exchanges leave 88 of 94 rows held
    // [derived: refset::flip::held_rows]; half refuses a chain whose exchanges come early and
    // reach most rows.
    const FREE_COVER_MIN: f64 = 0.5;

    /// The gross-defect floor of the deferred teacher-forced greedy clause: `|our log-softmax − the
    /// oracle's logprob|` at an oracle greedy token.
    // PIN(2026-12-05): proposed (round ergo7fix): about twice the largest measured worst, 1.46 on
    // the free chain (b06) and 1.53 with the prompt's routes planted (b07, step 1) [derived: 2 ·
    // 1.53 = 3.06, rounded down to 3.0]; the set's own logprobs span −3 to −8 [derived from its
    // topk.tsv], so a chain whose log-softmax at the oracle's token is wrong by that order (a broken
    // norm, join or head) is past it. It adds a floor the strict band cannot hold (the free routes'
    // near-tie exchanges move a step by ~1.5) and relaxes nothing: the strict band stays deferred.
    const GREEDY_GROSS: f64 = 3.0;

    /// Why the teacher-forced greedy clause is deferred.
    // PIN(2026-12-05): proposed (round ergo7b): deferred, as gate_minimaxm3_e2e's. The cut's router
    // sits on near ties at every few rows (set a's oracle: the eighth-to-ninth biased-score gap's
    // median 3.5e-3 and 4.1e-3 on layers 1 and 2, minimum 5.3e-6) against our scores' error of
    // about 1e-3 a score, so the 32 greedy positions, whose routes the set does not dump, exchange
    // picks a few times (b06: 3 of set a's 63 prompt rows), and an exchange on the last layer
    // moves the step's logits by about 1e-1 (b06, position 30). Measured (b07, prompt routes
    // planted): |Δ logprob| 0.03 at step 0, 1.53 at step 1, 1.05 at step 31; free (b06): worst
    // 1.46. The forced arm holds every layer and the logits on the oracle's routes instead.
    const GREEDY_DEFERRED: &str = "the cut's router sits on near ties every few rows (oracle gaps from 5.3e-6, median 3.5e-3, against our scores' 1e-3), the greedy positions' routes are not in the set, and a last-layer exchange moves a step's logits by ~1e-1: the forced arm holds the layers and logits on the oracle's routes instead";

    /// The host ids each routed layer keeps on the `paged` arm; the rest of the layer's host ids
    /// page through the arena. The `host` arm's card holds 74 or 75 of a layer's 256 experts
    /// (round ergo7's load line), so the host keeps ids 74 or 75 to 105 or 106 and each layer pages
    /// its 149 or 150 ids past them [derived], four times the arena's floor of 37 slots a layer
    /// (`ArenaFloor`: two union batches of 16 and the lane's 5 [derived]), so the steps miss, fill
    /// and evict. The full file's plan pages 248 or 249 of a layer's 256 through 103 slots.
    const PAGED_KEEP: u64 = 32;

    /// The steps the collector clause walks — set a's ids (31) — and so the most picks one expert can have there;
    /// [`imatrix_clause`] refuses a set of another length, the band being derived at this one.
    const IMAT_STEPS: usize = 31;

    /// The relative distance a collected sum may sit from the walk's own: `|ours − want| / max(|ours|, |want|)` over
    /// a sum's magnitude ([`imatrix_clause`]).
    // PIN(2026-12-06): derived, not measured. An up entry is the card kernel's f32 sum of its picks' squares, a pick
    // a rounded square and a rounded add (`imat_routed_sum2`); an expert has at most one pick a step (a step's picks
    // are distinct), so at most IMAT_STEPS = 31, and a sequential f32 sum of n squares sits within 2 · n · 2⁻²⁴ of the
    // f64 sum of the same terms: 62 · 2⁻²⁴ = 3.7e-6 [derived]. A down entry is the host's f64 sum of its picks'
    // squares (a call's one f32 square a pick, `DownStack::add`), rounded once to f32 at the write: 2⁻²⁴ [derived].
    // The band is the wider term; the clause prints the worst distance it reads a stack.
    const IMAT_REL: f64 = (2 * IMAT_STEPS) as f64 / 16_777_216.0;

    /// The sets the layer clauses read, with their short names.
    const SETS: [(&str, &str); 4] = [
        (ergo::A, "a"),
        (ergo::B, "b"),
        (ergo::C, "c"),
        (ergo::D, "d"),
    ];

    /// The placement arm a load runs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Arm {
        Full,
        Host,
        Perm,
        Zero,
        Paged,
    }

    impl Arm {
        fn word(self) -> &'static str {
            match self {
                Arm::Full => "full",
                Arm::Host => "host",
                Arm::Perm => "perm",
                Arm::Zero => "zero",
                Arm::Paged => "paged",
            }
        }
    }

    fn check(ok: &mut bool, name: &str, detail: &str, pass: bool) {
        println!("{name} {detail} {}", verdict(pass));
        *ok &= pass;
    }

    fn rel(ours: &[f32], want: &[f32]) -> f64 {
        let (mut d, mut n) = (0.0f64, 0.0f64);
        for (&a, &b) in ours.iter().zip(want) {
            d += (f64::from(a) - f64::from(b)).powi(2);
            n += f64::from(b).powi(2);
        }
        if ours.len() != want.len() || n == 0.0 {
            return f64::INFINITY;
        }
        (d / n).sqrt()
    }

    fn argmax(row: &[f32]) -> u32 {
        let mut best = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    fn log_softmax_at(row: &[f32], id: u32) -> f64 {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = row
            .iter()
            .map(|&v| (f64::from(v) - f64::from(max)).exp())
            .sum();
        f64::from(row[id as usize]) - f64::from(max) - sum.ln()
    }

    /// What the command line asks for.
    struct Cli {
        /// The cut's GGUF twin, the file the frozen sets were dumped from.
        path: PathBuf,
        /// The cut's arms to run alone; every arm when empty.
        arms: Vec<Arm>,
        /// The I-quant fixture the `iq_*` arms open, none to leave them out.
        iq: Option<PathBuf>,
        /// Run the `iq_*` arms alone, the cut's arms left out.
        iq_only: bool,
        /// The directory the collector clause keeps its two files in; the system's temporary directory, removed
        /// as the clause ends, when absent.
        imatrix_dir: Option<PathBuf>,
        /// Run the collector clause alone, the arms left out (a mutant's run).
        imatrix_only: bool,
    }

    /// The command line: `--gguf PATH`, optionally `--arm full|host|perm|zero|paged` (repeatable) to run
    /// those arms alone, for a mutant's run (the gate's verdict is every arm's: a run of a subset
    /// says so on its last line), `--iq PATH` to add the I-quant fixture's arms (`iq_arms`) and
    /// `--iq-only` to run them without the cut's; `--imatrix DIR` keeps the collector clause's files
    /// under DIR and `--imatrix-only` runs that clause alone. Anything else is refused by name.
    fn args() -> Result<Cli, GateError> {
        const USAGE: &str = "usage: gate_ergo_e2e --gguf PATH [--arm full|host|perm|zero|paged]... [--iq PATH [--iq-only]] [--imatrix DIR] [--imatrix-only] (the cut's GGUF twin, the fixture tier's file: `just gate-gpu-ergo-e2e`; the I-quant fixture: `tools/ref/ergo-iq-fixture.sh`)";
        let mut it = std::env::args().skip(1);
        let mut cli = Cli {
            path: PathBuf::new(),
            arms: Vec::new(),
            iq: None,
            iq_only: false,
            imatrix_dir: None,
            imatrix_only: false,
        };
        let mut path = None;
        while let Some(a) = it.next() {
            match a.as_str() {
                "--gguf" => path = Some(PathBuf::from(it.next().ok_or(USAGE)?)),
                "--iq" => cli.iq = Some(PathBuf::from(it.next().ok_or(USAGE)?)),
                "--iq-only" => cli.iq_only = true,
                "--imatrix" => {
                    cli.imatrix_dir = Some(PathBuf::from(it.next().ok_or(USAGE)?));
                }
                "--imatrix-only" => cli.imatrix_only = true,
                "--arm" => cli.arms.push(match it.next().as_deref() {
                    Some("full") => Arm::Full,
                    Some("host") => Arm::Host,
                    Some("perm") => Arm::Perm,
                    Some("zero") => Arm::Zero,
                    Some("paged") => Arm::Paged,
                    other => return Err(format!("--arm {other:?}: {USAGE}").into()),
                }),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        if cli.iq_only && cli.iq.is_none() {
            return Err(format!("--iq-only names no --iq file: {USAGE}").into());
        }
        cli.path = path.ok_or(USAGE)?;
        Ok(cli)
    }

    /// The arm's plan inputs and plan: the description's own inputs at the workstation's plan room
    /// (no reading of the box's bytes), the gate plan on the gate card; `host` and `perm` at the
    /// load's floor and [`HOST_EXTRA`], `zero` at the floor alone (no byte left for an expert);
    /// `perm` with the card's experts moved to the id tail.
    fn open(
        path: &Path,
        arm: Arm,
    ) -> Result<(ErgoModel, Vec<usize>, Option<PagedPlan>), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        // The file as it is: the gate feeds ids, so the tool-call parser the template asks for
        // (`read_plan` lists it as unimplemented) is not the gate's.
        let mut inputs = plan_inputs(&split)?;
        inputs.room = (PLAN_ROOM, HostRead::Given);
        gate_card::init()?;
        let machine = gate_card::plan_gate(inputs.model.layers);
        let mut place = PlanLevers::from_levers(&levers)?;
        let ctx = CTX as u64;
        if arm != Arm::Full {
            let probe = PlanLevers {
                card_budget_bytes: Some(1u64 << 20).into(),
                ..place.clone()
            };
            let floor = match inputs.plan(&machine, ctx, &probe) {
                Err(PlaceError::Placement(PlacementError::CardBudgetFloor { floor, .. })) => floor,
                Ok(_) => {
                    return Err("a card budget of 1 MiB planned the load: no floor is read".into());
                }
                Err(e) => return Err(format!("the floor probe: {e}").into()),
            };
            let extra = if arm == Arm::Zero { 0 } else { HOST_EXTRA };
            place.card_budget_bytes = Some(floor + extra).into();
        }
        let mut plan = inputs.plan(&machine, ctx, &place)?;
        if arm == Arm::Perm {
            to_the_tail(&mut plan)?;
        }
        let paged = if arm == Arm::Paged {
            Some(page_the_tail(&mut plan)?)
        } else {
            None
        };
        let mut m = ErgoBody::open_placed(split, &plan, &inputs, 0, levers.host())?;
        let card = m.body_parts(NAME)?.2.card_experts();
        Ok((m, card, paged))
    }

    /// What the `paged` arm's plan pages: the routed-expert bytes on the NVMe tier, the arena's bytes
    /// and its slots a layer beside the arena's floor, and each routed layer's ids on the host and on
    /// the NVMe tier, ascending.
    struct PagedPlan {
        bytes: u64,
        arena: u64,
        slots: u64,
        floor: u64,
        homes: Vec<(usize, Vec<u32>, Vec<u32>)>,
    }

    /// Split the plan's host experts at [`PAGED_KEEP`] ids a layer, the id tail paging through an
    /// arena of the floor's slots ([`expert_nvme_tier_at`]: no room pages the cut's three equal routed
    /// layers, whose split floor `base + 3 W` is their need), at the room the plan was made at.
    fn page_the_tail(plan: &mut Plan<'_>) -> Result<PagedPlan, GateError> {
        let room = plan
            .host
            .room
            .as_ref()
            .map(|(_, (planned, _))| *planned)
            .ok_or("the host plan names no room")?;
        let least = ArenaFloor::of(plan)?;
        expert_nvme_tier_at(plan, room, (PAGED_KEEP, least.slots))?;
        let model = plan.model;
        let mut homes: Vec<(usize, Vec<u32>, Vec<u32>)> = Vec::new();
        for row in &plan.rows {
            let t = &model.tensors[row.tensor];
            let Some(l) = (0..model.layers).find(|&l| t.name == names::ffn_up_exps(l)) else {
                continue;
            };
            let ids = |device: Device| -> Vec<u32> {
                row.segments
                    .iter()
                    .filter(|s| s.device == device)
                    .flat_map(|s| s.experts.iter().flat_map(|e| e.ids().to_vec()))
                    .collect()
            };
            homes.push((l, ids(Device::Host), ids(Device::Nvme)));
        }
        homes.sort_unstable_by_key(|h| h.0);
        Ok(PagedPlan {
            bytes: plan.host.nvme_expert_bytes,
            arena: plan.host.nvme_arena_bytes,
            slots: arena_slots(plan)?,
            floor: least.slots,
            homes,
        })
    }

    /// The `paged` arm's tier clause: the plan pages each routed layer's host ids past its first
    /// [`PAGED_KEEP`] (the id tail) through an arena of the floor's slots; the load's tier covers each
    /// routed layer at those slots, its arena serving the layer's NVMe ids and none the host keeps;
    /// and over the arm's run (`before` read at the load) the tier missed, filled and evicted while
    /// no arena id was read through the file mapping.
    fn tier_clause(
        paged: &PagedPlan,
        tier: Option<&NvTier>,
        before: Option<NvTierStats>,
        ok: &mut bool,
    ) {
        let split = paged.bytes > 0
            && paged.homes.len() == ergo::LAYERS as usize - 1
            && paged.homes.iter().all(|(_, host, nvme)| {
                host.len() as u64 == PAGED_KEEP
                    && !nvme.is_empty()
                    && host.last().zip(nvme.first()).is_some_and(|(h, n)| h < n)
            });
        let plan_ok = split && paged.slots == paged.floor && paged.arena > 0;
        let detail = format!(
            "the plan pages {} B through an arena of {} B, {} slots a layer (floor {}), host and NVMe \
             ids a layer {:?}",
            paged.bytes,
            paged.arena,
            paged.slots,
            paged.floor,
            paged
                .homes
                .iter()
                .map(|(l, h, n)| (*l, h.len(), n.len()))
                .collect::<Vec<_>>()
        );
        let (Some(t), Some(before)) = (tier, before) else {
            check(
                ok,
                "tier_paged",
                &format!("{detail}; the load built no tier"),
                false,
            );
            return;
        };
        let after = t.stats();
        let covers = paged.homes.iter().all(|(l, host, nvme)| {
            t.covers(*l)
                && nvme.iter().all(|&id| t.serves(*l, id))
                && !host.iter().any(|&id| t.serves(*l, id))
        });
        let carve = after.slots_per_layer == paged.slots;
        let d = |f: fn(&NvTierStats) -> u64| f(&after).saturating_sub(f(&before));
        let (misses, fills, evictions, mapping, bytes) = (
            d(|s| s.misses),
            d(|s| s.fills),
            d(|s| s.evictions),
            d(|s| s.mapping_reads),
            d(|s| s.fill_bytes),
        );
        let counts = misses > 0 && fills > 0 && evictions > 0 && mapping == 0 && bytes > 0;
        check(
            ok,
            "tier_paged",
            &format!(
                "{detail}; the tier covers and serves each layer's NVMe ids ({covers}), carves {} \
                 slots ({carve}); the run's misses {misses}, fills {fills} ({bytes} B), evictions \
                 {evictions}, mapping reads {mapping} ({counts})",
                after.slots_per_layer
            ),
            plan_ok && covers && carve && counts,
        );
    }

    /// Set a fed from a reset one step each, each step's logits row's FNV-1a 64: the walk the
    /// `paged_bits_host` clause compares between the `host` and `paged` arms.
    fn digests(m: &mut ErgoModel, vocab: usize) -> Result<Vec<u64>, GateError> {
        Ok(walk(m, vocab)?.0)
    }

    /// [`digests`], and whether every row of the walk was finite.
    fn walk(m: &mut ErgoModel, vocab: usize) -> Result<(Vec<u64>, bool), GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        m.reset()?;
        let mut row = vec![0.0f32; vocab];
        let mut out = Vec::with_capacity(ids.len());
        let mut finite = true;
        for &id in &ids {
            m.step(&[id])?;
            m.logits_into(&mut row)?;
            finite &= row.iter().all(|v| v.is_finite());
            out.push(Fnv1a64::default().f32s(&row).value());
        }
        Ok((out, finite))
    }

    /// Move each routed layer's card experts from the id prefix the planner gives (`0 .. n`) to the
    /// id tail (`E − n .. E`), the host the rest: the same counts and bytes, the card's places not
    /// the ids. A plan with an expert on the NVMe tier or a card segment that is not a prefix is
    /// refused by name.
    fn to_the_tail(plan: &mut Plan<'_>) -> Result<(), GateError> {
        let experts = plan.model.experts;
        let model = plan.model;
        for row in &mut plan.rows {
            let name = &model.tensors[row.tensor].name;
            let routed = (0..model.layers)
                .any(|l| *name == names::ffn_up_exps(l) || *name == names::ffn_down_exps(l));
            if !routed {
                continue;
            }
            let n = row
                .segments
                .iter()
                .filter(|s| matches!(s.device, Device::Card(_)))
                .filter_map(|s| s.experts.as_ref())
                .map(|l| l.ids().len() as u64)
                .sum::<u64>();
            let tail = ExpertList::range(experts - n..experts)?;
            let head = tail.complement(experts)?;
            for seg in &mut row.segments {
                match seg.device {
                    Device::Card(_) => {
                        let ids = seg
                            .experts
                            .as_ref()
                            .map(ExpertList::ids)
                            .unwrap_or_default();
                        if ids.iter().enumerate().any(|(p, &e)| e as usize != p) {
                            return Err(format!(
                                "{name}: a card segment that is not the id prefix"
                            )
                            .into());
                        }
                        seg.experts = Some(tail.clone());
                    }
                    Device::Host => seg.experts = Some(head.clone()),
                    Device::Nvme => {
                        return Err(format!("{name}: experts on the NVMe tier; the perm arm moves card and host only").into());
                    }
                    Device::Unused => {}
                }
            }
        }
        Ok(())
    }

    /// The set `set`'s manifest.
    fn set_of(set: &str) -> Result<RefManifest, GateError> {
        Ok(RefManifest::open(&data_dir().join(set), &LCPP)?)
    }

    /// The oracle's `tap` of layer `il` at the last row of occurrence `occ` of a prompt of `tokens`
    /// ids (the head's when `il` is `None`).
    fn oracle_row(
        man: &RefManifest,
        tap: &str,
        il: Option<u32>,
        occ: usize,
        tokens: u64,
    ) -> Result<Vec<f32>, GateError> {
        let t = ergo::tap_named(tap).ok_or_else(|| format!("no tap {tap} in the table"))?;
        let occs = t.occurrences(il, tokens);
        let rows = *occs.get(occ).ok_or_else(|| {
            format!(
                "{tap} of layer {il:?}: no occurrence {occ} of {}",
                occs.len()
            )
        })?;
        let v = ergo::tap_values(man, t, il, occ as u32, rows)?;
        let width = v.len() / rows as usize;
        Ok(v[v.len() - width..].to_vec())
    }

    /// The set's last logits row (`result_output`, its last `vocab` values).
    fn last_logits(man: &RefManifest, vocab: usize) -> Result<Vec<f32>, GateError> {
        let all = ref_tensor_logical_in(&man.dir, man.tensor("result_output", 0)?)?;
        let at = all
            .len()
            .checked_sub(vocab)
            .ok_or("result_output holds no row")?;
        Ok(all[at..].to_vec())
    }

    /// The last call's logits row, every layer's output at its last position, and the model's
    /// health: a non-finite value or a raised fault is an error by name.
    fn read(m: &mut ErgoModel, vocab: usize) -> Result<(Vec<f32>, Vec<f32>), GateError> {
        let mut logits = vec![0.0f32; vocab];
        m.logits_into(&mut logits)?;
        let (gpu, _, body) = m.body_parts(NAME)?;
        let taps = body.taps(gpu)?;
        Ok((logits, taps))
    }

    fn healthy(m: &mut ErgoModel, rows: &[&[f32]]) -> Result<bool, GateError> {
        if let Some(fault) = m.poisoned() {
            println!("  poisoned by {fault:?}");
            return Ok(false);
        }
        let (gpu, _, _) = m.body_parts(NAME)?;
        if let Some(fault) = gpu.fault()? {
            println!("  the fault word holds {fault:?}");
            return Ok(false);
        }
        Ok(rows.iter().all(|r| r.iter().all(|v| v.is_finite())))
    }

    /// Feed `ids` from a reset one step each.
    fn feed(m: &mut ErgoModel, ids: &[u32]) -> Result<(), GateError> {
        m.reset()?;
        bloomery_gpu_ergo::prompt(m, ids)?;
        Ok(())
    }

    /// Feed `ids` from a reset one step each, reading the router's picks after each step: per
    /// position, per layer, the ids in rank order (`None` on the dense layer).
    fn feed_picks(m: &mut ErgoModel, ids: &[u32]) -> Result<Vec<Vec<Option<Vec<u32>>>>, GateError> {
        m.reset()?;
        let mut out = Vec::with_capacity(ids.len());
        for &id in ids {
            m.step(&[id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            out.push(body.picks(gpu)?);
        }
        Ok(out)
    }

    /// The rows of the one occurrence of `tap` at layer `l` for a prompt of `n` ids; a prompt in
    /// more ubatches than one is refused by name (the reads here take one ubatch's rows).
    fn one_ubatch(tap: &ergo::Tap, set: &str, l: u32, n: usize) -> Result<usize, GateError> {
        match tap.occurrences(Some(l), n as u64).as_slice() {
            [rows] => Ok(*rows as usize),
            occs => Err(format!(
                "{set}: layer {l}'s {} in {} occurrences, not one ubatch's",
                tap.name,
                occs.len()
            )
            .into()),
        }
    }

    /// A pick exchange: the position, the routed layer, and the oracle's gap between its eighth
    /// and ninth biased scores there where the set dumps them (`ffn_moe_probs_biased`, set a).
    type Flip = (usize, usize, Option<f32>);

    /// Every position and routed layer of a one-ubatch set where our picks, as a set, are not the
    /// oracle's (`ffn_moe_topk`: every position of a routed layer, the last alone of the last
    /// layer, which the oracle gathers).
    fn pick_flips(
        man: &RefManifest,
        set: &str,
        picks: &[Vec<Option<Vec<u32>>>],
    ) -> Result<Vec<Flip>, GateError> {
        let n = picks.len();
        let used = ergo::N_USED as usize;
        let experts = ergo::N_EXPERT as usize;
        let topk = ergo::tap_named("ffn_moe_topk").ok_or("no ffn_moe_topk tap")?;
        let biased = ergo::tap_named("ffn_moe_probs_biased").filter(|t| t.sets.contains(&set));
        let mut flips = Vec::new();
        for l in (0..ergo::LAYERS as usize).filter(|&l| ergo::is_routed(l as u32)) {
            let il = Some(l as u32);
            let rows = one_ubatch(topk, set, l as u32, n)?;
            let theirs = ergo::tap_ids(man, topk, il, 0, rows as u64)?;
            let scores = biased
                .map(|t| ergo::tap_values(man, t, il, 0, rows as u64))
                .transpose()?;
            for r in 0..rows {
                let pos = n - rows + r;
                let mut ours: Vec<i64> = picks[pos][l]
                    .as_ref()
                    .ok_or_else(|| format!("{set}: no picks at layer {l}"))?
                    .iter()
                    .map(|&e| i64::from(e))
                    .collect();
                let mut want = theirs[r * used..(r + 1) * used].to_vec();
                ours.sort_unstable();
                want.sort_unstable();
                if ours != want {
                    let gap = scores.as_ref().map(|v| {
                        let mut row = v[r * experts..(r + 1) * experts].to_vec();
                        row.sort_by(|a, b| b.total_cmp(a));
                        row[used - 1] - row[used]
                    });
                    flips.push((pos, l, gap));
                }
            }
        }
        Ok(flips)
    }

    /// The first layer whose output at the last position a flip reaches: a flip at the last
    /// position reaches its own layer's output, one at an earlier position the next layer's
    /// (through its attention).
    fn first_reached(flips: &[Flip], n: usize) -> Option<usize> {
        flips
            .iter()
            .map(|&(pos, l, _)| if pos + 1 == n { l } else { l + 1 })
            .min()
    }

    /// The standard deviation of our logits' difference from the oracle's over the vocabulary,
    /// their common shift removed (the log-softmax does not see it): one id's logit deviation
    /// between the two implementations, `prompts::SIGMA_LOGIT_V41`'s quantity.
    fn sigma_hat(ours: &[f32], want: &[f32]) -> f64 {
        let d: Vec<f64> = ours
            .iter()
            .zip(want)
            .map(|(&a, &b)| f64::from(a) - f64::from(b))
            .collect();
        let mean = d.iter().sum::<f64>() / d.len().max(1) as f64;
        (d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d.len().max(1) as f64).sqrt()
    }

    /// The oracle's whole occurrence of `tap` at layer `il` for set `man`'s one ubatch of `n`
    /// ids: its rows (the positions, or the one gathered row of the last layer) and their width.
    fn oracle_all(
        man: &RefManifest,
        tap: &str,
        il: u32,
        n: u64,
    ) -> Result<(Vec<f32>, usize), GateError> {
        let t = ergo::tap_named(tap).ok_or_else(|| format!("no tap {tap} in the table"))?;
        let occs = t.occurrences(Some(il), n);
        let [rows] = occs.as_slice() else {
            return Err(format!(
                "{tap} of layer {il}: {} occurrences, not one ubatch's",
                occs.len()
            )
            .into());
        };
        let v = ergo::tap_values(man, t, Some(il), 0, *rows)?;
        Ok((v, *rows as usize))
    }

    /// What [`probe_set_a`] read: per (position, layer) row the oracle keeps, our layer output's
    /// distance from the oracle's; every exchange of picks with the oracle's biased scores at its
    /// row (the values [`flip::flip_cap`] reads).
    struct Probed {
        outs: Vec<(usize, usize, f64)>,
        /// Per routed row the oracle keeps (position, layer), our router's logits' distance from
        /// the oracle's, in the order the chain walks (position, then layer).
        rlogs: Vec<(usize, usize, f64)>,
        flips: Vec<(flip::Flip, Vec<f32>)>,
    }

    /// The probe of set a: fed a step at a time from a reset and read after each step, every
    /// position's feed-forward input (`ffn_inp`), feed-forward output (`ffn_out`) and layer output
    /// (`l_out`) per layer against the oracle's rows at that position (the last layer's at the last
    /// position alone: the oracle gathers its rows after the attention), the router's logits, and
    /// every exchange of picks with its pairs (`flip::Flip`: ik's gap in the biased scores the pick
    /// ranks by, our two scores' error): where and in which sub-layer the chain first parts from
    /// the oracle. With `planted`, the oracle's routes are planted at every step
    /// ([`oracle_routes`]). Prints `probe` lines and answers what it read ([`Probed`]).
    fn probe_set_a(
        m: &mut ErgoModel,
        (_, _, layers): (usize, usize, usize),
        planted: bool,
    ) -> Result<Probed, GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let n = ids.len();
        let plants = if planted {
            Some(oracle_routes(&man, n, layers)?)
        } else {
            None
        };
        let how = if planted { "planted" } else { "free" };
        let nu = n as u64;
        let used = ergo::N_USED as usize;
        let experts = ergo::N_EXPERT as usize;
        let mut theirs = Vec::new();
        for l in 0..layers as u32 {
            let get = |tap: &str| oracle_all(&man, tap, l, nu);
            let route = if ergo::is_routed(l) {
                let topk = ergo::tap_named("ffn_moe_topk").ok_or("no ffn_moe_topk tap")?;
                let rows = one_ubatch(topk, ergo::A, l, n)? as u64;
                Some((
                    ergo::tap_ids(&man, topk, Some(l), 0, rows)?,
                    get("ffn_moe_logits")?.0,
                    get("ffn_moe_probs")?.0,
                    get("ffn_moe_probs_biased")?.0,
                ))
            } else {
                None
            };
            theirs.push((get("ffn_inp")?, get("ffn_out")?, get("l_out")?, route));
        }
        m.reset()?;
        let (mut flips, mut outs, mut rlogs) = (Vec::new(), Vec::new(), Vec::new());
        for (p, &id) in ids.iter().enumerate() {
            if let Some(r) = &plants {
                plant_routes(m, Some(&r[p]))?;
            }
            m.step(&[id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let taps = body.taps(gpu)?;
            let probes = body.probes(gpu)?;
            let embd = taps.len() / layers;
            let mut line = format!("  probe set a {how} pos {p:>2} id {id:>6}:");
            for l in 0..layers {
                let ((fin, rows), (fout, _), (lout, _), route) = &theirs[l];
                // The oracle's row index of position p: every position, or the last alone.
                let r = if *rows == n {
                    p
                } else if p + 1 == n {
                    0
                } else {
                    line.push_str(&format!(" | L{l} -"));
                    continue;
                };
                let at = |v: &[f32]| v[r * embd..(r + 1) * embd].to_vec();
                let pr = &probes[l];
                let out = rel(&taps[l * embd..(l + 1) * embd], &at(lout));
                outs.push((p, l, out));
                line.push_str(&format!(
                    " | L{l} in {:.1e} ffn {:.1e} out {out:.1e}",
                    rel(&pr.ffn_in, &at(fin)),
                    rel(&pr.ffn_out, &at(fout)),
                ));
                if let (Some(ours), Some((tk, lg, pb, pbb))) = (&pr.route, route) {
                    let row = |v: &[f32]| v[r * experts..(r + 1) * experts].to_vec();
                    let ik_ids: Vec<i32> = tk[r * used..(r + 1) * used]
                        .iter()
                        .map(|&e| e as i32)
                        .collect();
                    let (ik_p, ik_b) = (row(pb), row(pbb));
                    // Our biased scores: our scores plus the bias the oracle's own rows carry.
                    let ours_b: Vec<f32> = ours
                        .probs
                        .iter()
                        .zip(ik_b.iter().zip(&ik_p))
                        .map(|(&o, (&b, &q))| o + (b - q))
                        .collect();
                    let rlog = rel(&ours.logits, &row(lg));
                    rlogs.push((p, l, rlog));
                    line.push_str(&format!(" rlog {rlog:.1e}"));
                    let margin = flip::margin(&ik_b, &ik_ids);
                    if let Some(f) =
                        flip::Flip::between((l, p), (&ours.ids, &ours_b), (&ik_ids, &ik_b), margin)
                    {
                        line.push_str(" X");
                        flips.push((f, ik_b));
                    }
                }
            }
            println!("{line}");
        }
        plant_routes(m, None)?;
        for (f, _) in &flips {
            let pairs: Vec<String> = f
                .pairs
                .iter()
                .map(|(a, b, gap, err)| format!("{a}<-{b} gap {gap:.3e} err {err:.3e}"))
                .collect();
            println!(
                "  probe set a {how} exchange layer {} pos {}: ik margin {:.3e}; {}",
                f.layer,
                f.token,
                f.margin,
                pairs.join(", ")
            );
        }
        println!("  probe set a {how}: {} exchanges", flips.len());
        Ok(Probed { outs, rlogs, flips })
    }

    /// Set a's free chain, every row the oracle keeps ([`probe_set_a`]): each exchange of picks a
    /// near tie (`flip::Flip::allowed`: each pair's gap in the oracle's biased scores within our
    /// two scores' error, the error within [`flip::flip_cap`] at [`ROUTER_BAND`]), at most
    /// [`FREE_FLIPS_MAX`] of them, and every row no such exchange reaches
    /// ([`refset::flip::held_rows`]: the flipped row from its layer on, every later position at the
    /// deeper layers) within [`TAP_CEIL`], those rows at least [`FREE_COVER_MIN`] of the rows. The
    /// rows an exchange reaches (and the last position's logits when it reaches the last layer's
    /// row) are held by the forced arm on the oracle's own routes.
    fn free_set_a_clause(probed: &Probed, arm: Arm, layers: usize, ok: &mut bool) {
        let n = probed.outs.iter().map(|o| o.0 + 1).max().unwrap_or(0);
        let mut allowed = true;
        let route_flips: Vec<refset::flip::RouteFlip> = probed
            .flips
            .iter()
            .map(|(f, ik_b)| {
                let cap = flip::flip_cap(ROUTER_BAND, ik_b);
                let tie = f.allowed(cap);
                allowed &= tie;
                println!("  {}", f.line(arm.word(), cap));
                refset::flip::RouteFlip {
                    layer: f.layer,
                    token: f.token,
                    ours: Vec::new(),
                    theirs: Vec::new(),
                    margin: f.margin as f32,
                    err: f.pairs.iter().map(|p| p.3).fold(0.0, f64::max) as f32,
                    tie,
                }
            })
            .collect();
        let held = refset::flip::held_rows(layers, n, &route_flips);
        let kept: Vec<&(usize, usize, f64)> =
            probed.outs.iter().filter(|o| held[o.1][o.0]).collect();
        // A NaN row is past the ceiling and the worst: `worse` counts it as infinite.
        let worst = kept.iter().map(|o| o.2).fold(0.0, refset::flip::worse);
        let past: Vec<(usize, usize)> = kept
            .iter()
            .filter(|o| o.2.is_nan() || o.2 > TAP_CEIL)
            .map(|o| (o.0, o.1))
            .collect();
        let cover = kept.len() as f64 / probed.outs.len().max(1) as f64;
        // The router's own error: the rows up to the first exchange (inclusive: the exchange's own
        // row still read an undiverged input), where no earlier exchange has moved its input.
        let first = probed.flips.first().map(|(f, _)| (f.token, f.layer));
        let clean: Vec<&(usize, usize, f64)> = probed
            .rlogs
            .iter()
            .filter(|r| first.is_none_or(|f| (r.0, r.1) <= f))
            .collect();
        let rworst = clean.iter().map(|r| r.2).fold(0.0, refset::flip::worse);
        let router_ok = !clean.is_empty() && rworst <= ROUTER_BAND;
        check(
            ok,
            &format!("free_rows_near_lcpp_{}", arm.word()),
            &format!(
                "set a: {} exchanges (at most {FREE_FLIPS_MAX}), every one a near tie: {allowed}; {} of {} rows held (floor {FREE_COVER_MIN}), worst {worst:.3e} (ceiling {TAP_CEIL:e}), past it at (position, layer) {past:?}; the router's logits over its {} rows up to the first exchange: worst {rworst:.3e} (band {ROUTER_BAND:e})",
                route_flips.len(),
                kept.len(),
                probed.outs.len(),
                clean.len()
            ),
            allowed
                && router_ok
                && route_flips.len() <= FREE_FLIPS_MAX
                && cover >= FREE_COVER_MIN
                && past.is_empty(),
        );
    }

    /// The oracle's routes of a one-ubatch set of `n` ids, per position, per layer: on a routed
    /// layer the picks (`ffn_moe_topk`) and their final weights (`ffn_moe_weights_scaled`) at the
    /// position, `None` on the dense layer and on the last layer before the last position (the
    /// oracle gathers that layer's rows after the attention; its route there reaches no later
    /// position or the logits).
    #[allow(
        clippy::type_complexity,
        reason = "per position, per layer, a route: the plant's own shape"
    )]
    fn oracle_routes(
        man: &RefManifest,
        n: usize,
        layers: usize,
    ) -> Result<Vec<Vec<Option<Route>>>, GateError> {
        let used = ergo::N_USED as usize;
        let topk = ergo::tap_named("ffn_moe_topk").ok_or("no ffn_moe_topk tap")?;
        let ws =
            ergo::tap_named("ffn_moe_weights_scaled").ok_or("no ffn_moe_weights_scaled tap")?;
        let mut per_layer = Vec::with_capacity(layers);
        for l in 0..layers as u32 {
            if !ergo::is_routed(l) {
                per_layer.push(None);
                continue;
            }
            let rows = one_ubatch(topk, ergo::A, l, n)?;
            let ids = ergo::tap_ids(man, topk, Some(l), 0, rows as u64)?;
            let w = ergo::tap_values(man, ws, Some(l), 0, rows as u64)?;
            if ids.len() != rows * used || w.len() != rows * used {
                return Err(format!(
                    "layer {l}: {} picks and {} weights for {rows} rows",
                    ids.len(),
                    w.len()
                )
                .into());
            }
            per_layer.push(Some((rows, ids, w)));
        }
        Ok((0..n)
            .map(|p| {
                per_layer
                    .iter()
                    .map(|r| {
                        let (rows, ids, w) = r.as_ref()?;
                        let at = if *rows == n {
                            p
                        } else if p + 1 == n {
                            0
                        } else {
                            return None;
                        };
                        Some((
                            ids[at * used..(at + 1) * used]
                                .iter()
                                .map(|&e| e as u32)
                                .collect(),
                            w[at * used..(at + 1) * used].to_vec(),
                        ))
                    })
                    .collect()
            })
            .collect())
    }

    /// Whether the step just taken ran on the plant `r` ([`plant_routes`]): every routed layer
    /// the plant names picked its ids in its order; a layer it leaves out (`None`: the last
    /// layer before the last position, whose rows the oracle gathers away) keeps the router's
    /// own picks. A plant that never reaches the router reads false at the first position.
    fn plant_took(m: &mut ErgoModel, r: &[Option<Route>]) -> Result<bool, GateError> {
        let (gpu, _, body) = m.body_parts(NAME)?;
        let picks = body.picks(gpu)?;
        Ok(picks.len() == r.len()
            && picks.iter().zip(r).all(|(ours, want)| match (ours, want) {
                (Some(o), Some((w, _))) => o == w,
                (_, None) => true,
                (None, Some(_)) => false,
            }))
    }

    /// The forced arm over sets a to d: each set fed a step at a time from a reset with the
    /// oracle's routes planted at every routed layer and position (`plant_routes`, from
    /// [`oracle_routes`]), so no exchange of picks at a near tie can part the chain; each layer's
    /// output at the last position and the logits row held to the free chain's ceilings, and the
    /// router's picks after every step the plant's (the plant took: [`plant_took`]).
    fn forced_clause(
        m: &mut ErgoModel,
        arm: Arm,
        (embd, vocab, layers): (usize, usize, usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let name = format!("forced_layers_near_lcpp_{}", arm.word());
        for (set, short) in SETS {
            let man = set_of(set)?;
            let ids = prompt_tables::tokens(&man)?.to_vec();
            let n = ids.len();
            let routes = oracle_routes(&man, n, layers)?;
            m.reset()?;
            let mut took = true;
            for (&id, r) in ids.iter().zip(&routes) {
                plant_routes(m, Some(r))?;
                m.step(&[id])?;
                took &= plant_took(m, r)?;
            }
            plant_routes(m, None)?;
            let (logits, taps) = read(m, vocab)?;
            *health &= healthy(m, &[&logits, &taps])?;
            let nu = n as u64;
            let mut first = None;
            let mut line = String::new();
            for l in 0..layers {
                let il = Some(l as u32);
                let occs = ergo::tap_named("l_out")
                    .ok_or("no l_out tap")?
                    .occurrences(il, nu);
                let want = oracle_row(&man, "l_out", il, occs.len() - 1, nu)?;
                let d = rel(&taps[l * embd..(l + 1) * embd], &want);
                line.push_str(&format!(" L{l} {d:.3e}"));
                if d > TAP_CEIL && first.is_none() {
                    first = Some(l);
                }
            }
            let want = last_logits(&man, vocab)?;
            let dl = rel(&logits, &want);
            let top = prompt_tables::topk(&man)?;
            let (ours, theirs) = (argmax(&logits), top.first().map_or(u32::MAX, |t| t.id));
            check(
                ok,
                &name,
                &format!(
                    "set {short} ({n} ids, the oracle's routes planted):{line} logits {dl:.3e} | sigma_hat {:.3} (ceilings {TAP_CEIL:e}, {LOGITS_REL:e}), argmax {ours} vs {theirs}, the plant took: {took}{}",
                    sigma_hat(&logits, &want),
                    first.map_or(String::new(), |l| format!(", first past: layer {l}"))
                ),
                first.is_none() && dl <= LOGITS_REL && took,
            );
        }
        Ok(())
    }

    /// The teacher-forced greedy measure over set a with the oracle's routes planted on the
    /// prompt (the 32 greedy positions route freely: the set dumps no node past the prompt):
    /// each step's `|Δ logprob|` at the oracle's token and its margin, printed; holds nothing.
    fn greedy_planted_probe(
        m: &mut ErgoModel,
        (_, vocab, layers): (usize, usize, usize),
    ) -> Result<(), GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let routes = oracle_routes(&man, ids.len(), layers)?;
        let g = prompt_tables::greedy(&man)?;
        m.reset()?;
        for (&id, r) in ids.iter().zip(&routes) {
            plant_routes(m, Some(r))?;
            m.step(&[id])?;
        }
        plant_routes(m, None)?;
        let mut logits = vec![0.0f32; vocab];
        let mut line = String::new();
        for (s, &want) in g.ids.iter().enumerate() {
            m.logits_into(&mut logits)?;
            let d = log_softmax_at(&logits, want) - g.logprobs[s];
            let mark = if argmax(&logits) == want { "" } else { "*" };
            line.push_str(&format!(" {s}:{d:+.2}{mark}"));
            m.step(&[want])?;
        }
        println!(
            "  probe greedy planted set a (Δ logprob a step, * our argmax not the oracle's):{line}"
        );
        Ok(())
    }

    /// The layer clause of one arm over sets a to d.
    fn layers_clause(
        m: &mut ErgoModel,
        arm: Arm,
        (embd, vocab, layers): (usize, usize, usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let name = format!("layers_near_lcpp_{}", arm.word());
        for (set, short) in SETS {
            let man = set_of(set)?;
            let ids = prompt_tables::tokens(&man)?.to_vec();
            let picks = feed_picks(m, &ids)?;
            let (logits, taps) = read(m, vocab)?;
            *health &= healthy(m, &[&logits, &taps])?;
            let flips = pick_flips(&man, set, &picks)?;
            let reached = first_reached(&flips, ids.len());
            let n = ids.len() as u64;
            let mut first = None;
            let mut line = String::new();
            for l in 0..layers {
                let il = Some(l as u32);
                let occs = ergo::tap_named("l_out")
                    .ok_or("no l_out tap")?
                    .occurrences(il, n);
                let want = oracle_row(&man, "l_out", il, occs.len() - 1, n)?;
                let d = rel(&taps[l * embd..(l + 1) * embd], &want);
                line.push_str(&format!(" L{l} {d:.3e}"));
                if d > TAP_CEIL && first.is_none() {
                    first = Some(l);
                }
            }
            let want = last_logits(&man, vocab)?;
            let dl = rel(&logits, &want);
            let sigma = sigma_hat(&logits, &want);
            line.push_str(&format!(
                " | sigma_hat {sigma:.3}, pick exchanges {} {:?}, first reached layer {reached:?}",
                flips.len(),
                &flips[..flips.len().min(8)]
            ));
            let top = prompt_tables::topk(&man)?;
            let (ours, theirs) = (argmax(&logits), top.first().map_or(u32::MAX, |t| t.id));
            let detail = format!(
                "set {short} ({n} ids):{line} logits {dl:.3e} (ceilings {TAP_CEIL:e}, {LOGITS_REL:e}), argmax {ours} vs {theirs}{}",
                first.map_or(String::new(), |l| format!(", first past: layer {l}"))
            );
            if set == ergo::A {
                // Set a's free chain is held row by row (`free_rows_near_lcpp_*`): its last
                // layer's last row is reached by a near-tie exchange (b06: position 30, layer 3),
                // and the forced arm holds that row and the logits on the oracle's routes.
                println!(
                    "{name} {detail} (printed: free_rows_near_lcpp_{} holds set a)",
                    arm.word()
                );
                continue;
            }
            check(ok, &name, &detail, first.is_none() && dl <= LOGITS_REL);
        }
        Ok(())
    }

    /// The depth clause over set e: the window layers past their 512 keys.
    fn depth_clause(
        m: &mut ErgoModel,
        (embd, vocab, layers): (usize, usize, usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::E)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let n = ids.len() as u64;
        let ends = ergo::ubatch_rows(n);
        m.reset()?;
        let mut at = 0usize;
        for (occ, &rows) in ends.iter().enumerate() {
            let end = at + rows as usize;
            bloomery_gpu_ergo::prompt(m, &ids[at..end])?;
            at = end;
            let (logits, taps) = read(m, vocab)?;
            *health &= healthy(m, &[&logits, &taps])?;
            let last_ubatch = occ + 1 == ends.len();
            let mut line = String::new();
            let mut pass = true;
            for l in 0..layers {
                let il = Some(l as u32);
                if ergo::is_last(l as u32) && !last_ubatch {
                    continue;
                }
                let o = if ergo::is_last(l as u32) { 0 } else { occ };
                let want = oracle_row(&man, "l_out", il, o, n)?;
                let d = rel(&taps[l * embd..(l + 1) * embd], &want);
                line.push_str(&format!(" L{l} {d:.3e}"));
                pass &= d <= TAP_CEIL;
            }
            if last_ubatch {
                let want = last_logits(&man, vocab)?;
                let dl = rel(&logits, &want);
                line.push_str(&format!(" logits {dl:.3e}"));
                pass &= dl <= LOGITS_REL;
            }
            check(
                ok,
                "depth_near_lcpp",
                &format!("set e position {}:{line}", end - 1),
                pass,
            );
        }
        Ok(())
    }

    /// The step's two submit modes over set a and its 32 greedy tokens fed (teacher-forced): the
    /// logits row after every one of the 63 steps on the captured chain equal the eager walk's
    /// bit for bit — the stores, the window ring and the host tier's go and wait across the steps,
    /// one arithmetic in both modes.
    fn graph_is_eager_clause(
        m: &mut ErgoModel,
        arm: Arm,
        vocab: usize,
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let g = prompt_tables::greedy(&man)?;
        let mut rows = Vec::with_capacity(2);
        for mode in [StepMode::Graph, StepMode::Eager] {
            m.set_mode(mode);
            feed(m, &ids)?;
            let mut logits = vec![0.0f32; vocab];
            let mut run = Vec::with_capacity(g.ids.len() + 1);
            for &want in &g.ids {
                m.logits_into(&mut logits)?;
                run.push(logits.clone());
                m.step(&[want])?;
            }
            m.logits_into(&mut logits)?;
            *health &= healthy(m, &[&logits])?;
            run.push(logits.clone());
            rows.push(run);
        }
        let first = rows[0]
            .iter()
            .zip(&rows[1])
            .position(|(a, b)| a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()));
        check(
            ok,
            &format!("greedy_graph_is_eager_{}", arm.word()),
            &format!(
                "set a and its {} greedy tokens fed: the captured chain's logits after each of {} steps the eager walk's bit for bit, the first that is not: {first:?}",
                g.ids.len(),
                rows[0].len()
            ),
            first.is_none(),
        );
        Ok(())
    }

    /// A plant and a graph capture (`full`'s one load, taps unarmed): a captured step, then a plant
    /// ([`plant_routes`]) puts the model in eager steps with no capture left; a `Graph` step that
    /// would capture with the plant standing is refused by name and poisons nothing; with the plant
    /// taken back the same step captures and replays, finite and fault-clean.
    fn plant_capture_clause(
        m: &mut ErgoModel,
        (vocab, layers): (usize, usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let routes = oracle_routes(&man, ids.len(), layers)?;
        plant_routes(m, None)?;
        m.set_mode(StepMode::Graph);
        m.reset()?;
        m.step(&[ids[0]])?;
        let captured = m.has_capture();
        plant_routes(m, Some(&routes[0]))?;
        let eager = m.mode() == StepMode::Eager && !m.has_capture();
        m.set_mode(StepMode::Graph);
        m.reset()?;
        let (refused, why) = match m.step(&[ids[0]]) {
            Err(e) => {
                let why = e.to_string();
                (why.contains("planted route"), why)
            }
            Ok(_) => (false, "the step captured and ran".to_owned()),
        };
        let clean = m.poisoned().is_none() && !m.has_capture();
        plant_routes(m, None)?;
        m.reset()?;
        m.step(&[ids[0]])?;
        let replays = m.has_capture();
        m.step(&[ids[1]])?;
        let mut logits = vec![0.0f32; vocab];
        m.logits_into(&mut logits)?;
        *health &= healthy(m, &[&logits])?;
        check(
            ok,
            "plant_refuses_capture",
            &format!(
                "a captured step: {captured}; a plant then: eager and no capture: {eager}; a Graph step with the plant standing: refused by name: {refused} ({why}), model clean: {clean}; unplanted: captured and replayed: {replays}"
            ),
            captured && eager && refused && clean && replays,
        );
        Ok(())
    }

    /// A plant's edges (`full`, taps armed, set a's first token): picks planted that are not the
    /// router's (ids 0 to 7, equal weights) are the picks every routed layer takes; a `None` entry
    /// takes its layer's plant back and leaves the others'; a list that names an expert twice is
    /// refused by name and leaves no plant standing (not even one it planted before the refusal).
    fn plant_edges_clause(
        m: &mut ErgoModel,
        layers: usize,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::A)?;
        let id = prompt_tables::tokens(&man)?[0];
        let used = ergo::N_USED as usize;
        let routed: Vec<usize> = (0..layers).filter(|&l| ergo::is_routed(l as u32)).collect();
        let odd: Route = ((0..used as u32).collect(), vec![1.0 / used as f32; used]);
        let all_odd: Vec<Option<Route>> = (0..layers)
            .map(|l| routed.contains(&l).then(|| odd.clone()))
            .collect();
        let step_picks = |m: &mut ErgoModel| -> Result<Vec<Option<Vec<u32>>>, GateError> {
            m.reset()?;
            m.step(&[id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            Ok(body.picks(gpu)?)
        };
        plant_routes(m, None)?;
        let own = step_picks(m)?;
        let differs = routed.iter().all(|&l| own[l].as_ref() != Some(&odd.0));
        plant_routes(m, Some(&all_odd))?;
        let planted = step_picks(m)?;
        let took = routed.iter().all(|&l| planted[l].as_ref() == Some(&odd.0));
        let mut one_back = all_odd.clone();
        one_back[routed[0]] = None;
        plant_routes(m, Some(&one_back))?;
        let back = step_picks(m)?;
        let none_takes_back = back[routed[0]] == own[routed[0]]
            && routed[1..]
                .iter()
                .all(|&l| back[l].as_ref() == Some(&odd.0));
        let mut twice = all_odd.clone();
        twice[routed[1]] = Some((vec![0, 0, 1, 2, 3, 4, 5, 6], odd.1));
        let (refused, why) = match plant_routes(m, Some(&twice)) {
            Err(e) => {
                let why = e.to_string();
                (why.contains("planted twice"), why)
            }
            Ok(()) => (false, "the plant was taken".to_owned()),
        };
        let after = step_picks(m)?;
        let none_stand = routed.iter().all(|&l| after[l] == own[l]);
        plant_routes(m, None)?;
        check(
            ok,
            "plant_edges",
            &format!(
                "set a's first token: the router's picks are not 0..{used} on the routed layers: {differs}; the plant took: {took}; a None entry took its layer back and left the others: {none_takes_back}; a list naming an expert twice refused by name: {refused} ({why}), no plant standing after it: {none_stand}"
            ),
            differs && took && none_takes_back && refused && none_stand,
        );
        Ok(())
    }

    /// The teacher-forced greedy clause over set a, on the captured step: `|Δ logprob|` within
    /// [`GREEDY_GROSS`] at every step; the strict band ([`LP_BAND`]) and the margin flips are
    /// printed, deferred ([`GREEDY_DEFERRED`]).
    fn greedy_clause(
        m: &mut ErgoModel,
        arm: Arm,
        vocab: usize,
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let g = prompt_tables::greedy(&man)?;
        feed(m, &ids)?;
        let mut logits = vec![0.0f32; vocab];
        let (mut worst_lp, mut flips, mut bad) = (0.0f64, Vec::new(), Vec::new());
        for (s, &want) in g.ids.iter().enumerate() {
            m.logits_into(&mut logits)?;
            *health &= healthy(m, &[&logits])?;
            let lp = log_softmax_at(&logits, want);
            worst_lp = refset::flip::worse(worst_lp, (lp - g.logprobs[s]).abs());
            let ours = argmax(&logits);
            if ours != want {
                let margin = f64::from(g.margins[s]);
                if margin >= 2.0 * LP_BAND {
                    bad.push((s, ours, want, margin));
                } else {
                    flips.push((s, margin));
                }
            }
            m.step(&[want])?;
        }
        check(
            ok,
            &format!("greedy_forced_{}", arm.word()),
            &format!(
                "set a, {} oracle tokens: worst |Δ logprob| {worst_lp:.3e} within the gross-defect floor {GREEDY_GROSS:e}; the strict band {LP_BAND:e} is DEFERRED ({GREEDY_DEFERRED}): flips under the margin band {}: {flips:?}; flips past it: {bad:?}",
                g.ids.len(),
                2.0 * LP_BAND
            ),
            worst_lp <= GREEDY_GROSS,
        );
        Ok(())
    }

    /// The (up, down) types of the I-quant fixture's three routed layers: the pairs the 1.8 bpw file
    /// holds (`tools/quant-rules/ergo-1p8bpw.rules`: the up IQ2_XXS on layers 1 to 31, the down IQ2_XXS
    /// on layers 1 to 30, every other routed stack IQ1_S — layers 1 to 30 IQ2_XXS and IQ2_XXS, layer 31
    /// IQ2_XXS over IQ1_S, layers 32 to 63 IQ1_S and IQ1_S), written by `tools/ref/ergo-iq-fixture.sh`.
    const IQ_PAIRS: [(GgmlType, GgmlType); 3] = [
        (GgmlType::IQ2_XXS, GgmlType::IQ2_XXS),
        (GgmlType::IQ2_XXS, GgmlType::IQ1_S),
        (GgmlType::IQ1_S, GgmlType::IQ1_S),
    ];

    /// The I-quant fixture's arms (`--iq`), engine invariants on a file the frozen sets do not describe
    /// (they are the cut's MXFP4 dumps): one load each of the `host`, `full`, `zero` and `paged` plans
    /// over the file, set a's ids fed a step at a time.
    /// - `iq_file`: the three routed layers' (up, down) types are [`IQ_PAIRS`], read from the header.
    /// - `iq_load_<arm>`: no routed layer holds an expert on the card, on `full`'s whole-card plan and
    ///   `host`'s quarter alike (the relu² card leg reads MXFP4 alone, `placement::accepts::ergo_leg_card`:
    ///   a layer with a stack it does not read keeps every expert on the host), and an NVMe tier is
    ///   built on `paged` alone.
    /// - `iq_graph_is_eager_<arm>`: the captured chain's logits rows after each of the walk's steps equal
    ///   the eager walk's bit for bit, and every row is finite with the fault word clean.
    /// - `iq_<arm>_bits_host` (`full`, `zero`, `paged`; `tier_paged`'s clause with the last over the
    ///   I-quant stacks' strides): the arm's eager walk equals the `host` arm's bit for bit: an
    ///   I-quant expert the host leg reads is the same read whatever card budget the plan has and
    ///   from an arena slot as from the file mapping.
    ///
    /// The dots' own correctness is `qdot`'s (the f64 bounds of `iq1s_dot_is_within_its_f64_bound` and its
    /// IQ2_XXS twin) and `crates/model/tests/union.rs`'s (the relu² union call bit for bit the
    /// transcription over the three pairs); no oracle dump of the fixture exists, so no clause here
    /// compares with another engine.
    fn iq_arms(iq: &Path, dims: (usize, usize, usize), ok: &mut bool) -> Result<(), GateError> {
        let split = Split::open(iq).map_err(|e| format!("open {}: {e}", iq.display()))?;
        let pairs: Vec<(Option<GgmlType>, Option<GgmlType>)> = (0..dims.2)
            .filter(|&l| ergo::is_routed(l as u32))
            .map(|l| {
                let ty = |name: String| split.find(&name).map(|(_, t)| t.ty);
                (ty(names::ffn_up_exps(l)), ty(names::ffn_down_exps(l)))
            })
            .collect();
        let want: Vec<_> = IQ_PAIRS.iter().map(|&(u, d)| (Some(u), Some(d))).collect();
        check(
            ok,
            "iq_file",
            &format!(
                "{}: the routed layers' (up, down) types {pairs:?}",
                iq.display()
            ),
            pairs == want,
        );
        drop(split);
        let mut host_bits: Option<Vec<u64>> = None;
        for arm in [Arm::Host, Arm::Full, Arm::Zero, Arm::Paged] {
            let (mut m, card, paged) = open(iq, arm)?;
            let tier = m.body_parts(NAME)?.2.hybrid().nvme_tier().cloned();
            let before = tier.as_ref().map(|t| t.stats());
            println!(
                "{NAME}: iq arm {} loaded, {} resident bytes, card experts {card:?}",
                arm.word(),
                m.resident_bytes()
            );
            check(
                ok,
                &format!("iq_load_{}", arm.word()),
                &format!("card experts {card:?}, an NVMe tier {}", tier.is_some()),
                tier.is_some() == (arm == Arm::Paged)
                    && (0..dims.2).all(|l| !ergo::is_routed(l as u32) || card[l] == 0),
            );
            let mut health = true;
            let mut walks = Vec::with_capacity(2);
            for mode in [StepMode::Graph, StepMode::Eager] {
                m.set_mode(mode);
                let (bits, finite) = walk(&mut m, dims.1)?;
                health &= finite && healthy(&mut m, &[])?;
                walks.push(bits);
            }
            let first = walks[0].iter().zip(&walks[1]).position(|(a, b)| a != b);
            check(
                ok,
                &format!("iq_graph_is_eager_{}", arm.word()),
                &format!(
                    "set a's {} steps' logits rows: the captured chain's the eager walk's bit for bit                      (first difference {first:?}), every row finite and the fault word clean ({health})",
                    walks[0].len()
                ),
                first.is_none() && walks[0].len() == walks[1].len() && health,
            );
            let bits = walks.pop().unwrap_or_default();
            match (arm, &host_bits) {
                (Arm::Host, _) => host_bits = Some(bits),
                (_, Some(want)) => {
                    let first = want.iter().zip(&bits).position(|(a, b)| a != b);
                    check(
                        ok,
                        &format!("iq_{}_bits_host", arm.word()),
                        &format!(
                            "set a's {} steps' logits rows against the host arm's {}: first \
                             difference {first:?}",
                            bits.len(),
                            want.len()
                        ),
                        want.len() == bits.len() && first.is_none(),
                    );
                }
                (_, None) => return Err("the iq host arm left no walk to compare with".into()),
            }
            if let Some(paged) = &paged {
                tier_clause(paged, tier.as_deref(), before, ok);
            }
            m.set_mode(StepMode::Eager);
        }
        Ok(())
    }

    /// One weight of the collector's file as [`read_imatrix`] reads it: its name, `ne0`, its matrices
    /// (one a dense weight, an expert each a routed stack), the sums and the counts.
    type Collected = (String, usize, usize, Vec<f32>, Vec<f32>);

    /// Where the collector clause writes its two files: the directory the command line names (kept), or one under the
    /// system's temporary directory, removed as the clause ends however it ended.
    struct ImatrixDir {
        path: PathBuf,
        keep: bool,
    }

    impl ImatrixDir {
        fn make(dir: Option<&Path>) -> Result<Self, GateError> {
            let (path, keep) = match dir {
                Some(d) => (d.to_path_buf(), true),
                None => (
                    std::env::temp_dir()
                        .join(format!("gate_ergo_e2e-imatrix-{}", std::process::id())),
                    false,
                ),
            };
            std::fs::create_dir_all(&path)
                .map_err(|e| format!("the collector clause's directory {}: {e}", path.display()))?;
            Ok(Self { path, keep })
        }

        /// For a clause's line: where the files stayed, nothing when they were removed.
        fn note(&self) -> String {
            if self.keep {
                format!(" (kept under {})", self.path.display())
            } else {
                String::new()
            }
        }
    }

    impl Drop for ImatrixDir {
        fn drop(&mut self) {
            if !self.keep {
                let _ = std::fs::remove_dir_all(&self.path);
            }
        }
    }

    /// What [`collector_walk`] read of each routed layer, in layer order: per expert, in id order.
    struct ImatrixWalk {
        /// The picks each expert had.
        picks: Vec<Vec<u32>>,
        /// The summed squares over an expert's picks of the normed row every pick reads ([`MoeRow::normed`]): what
        /// its up stack's entry holds.
        up: Vec<Vec<f64>>,
        /// The summed squares over an expert's picks of the squared-ReLU row its down read ([`HostScratch::par`]):
        /// what its down stack's entry holds.
        down: Vec<Vec<f64>>,
        /// The same over the up row before the squared ReLU ([`HostScratch::up`]): what the down entry would hold
        /// were its tap fed the rows before the activation.
        pre: Vec<Vec<f64>>,
    }

    /// `ids` fed one step each from a reset, the collector attached and the taps armed: after each step the picks and
    /// the normed row of every routed layer read back through the probes, and the same picks over that row through a
    /// one-column call of the layer's own host leg (`host::layer`, the builder the load reads its layers through), whose
    /// scratch then holds the squared-ReLU row each pick's down read and the up row before it. The leg is the
    /// reference: the step's host tier forms these very rows for the same picks and row (the one-column union
    /// [`HostLayer::experts_union_tapped_into`], whose column is [`HostLayer::experts_into`] bit for bit), and
    /// `gate_ergo_moe` holds the leg's rows to the oracle's.
    fn collector_walk(
        m: &mut ErgoModel,
        ids: &[u32],
        routed: &[usize],
        (legs, split): (&[HostLayer], &Split),
        (embd, experts, used): (usize, usize, usize),
    ) -> Result<ImatrixWalk, GateError> {
        let ff = legs
            .first()
            .ok_or("the collector clause: a file with no routed layer")?
            .ff();
        let mut scratches = legs
            .iter()
            .map(|_| HostScratch::new(embd, ff, used))
            .collect::<Result<Vec<_>, _>>()?;
        let mut walk = ImatrixWalk {
            picks: routed.iter().map(|_| vec![0; experts]).collect(),
            up: routed.iter().map(|_| vec![0.0; experts * embd]).collect(),
            down: routed.iter().map(|_| vec![0.0; experts * ff]).collect(),
            pre: routed.iter().map(|_| vec![0.0; experts * ff]).collect(),
        };
        let mut out = vec![0.0f32; embd];
        m.reset()?;
        for &id in ids {
            m.step(&[id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let probes = body.probes(gpu)?;
            for (k, (leg, scratch)) in legs.iter().zip(scratches.iter_mut()).enumerate() {
                let (Some(route), Some(moe)) = (
                    probes[routed[k]].route.as_ref(),
                    probes[routed[k]].moe.as_ref(),
                ) else {
                    return Err(
                        format!("layer {}: no route in a routed layer's probe", routed[k]).into(),
                    );
                };
                let x = Tensor2::from_vec(embd, 1, moe.normed.clone());
                let picks: Vec<(u32, f32)> = route.ids.iter().map(|&e| (e, 1.0)).collect();
                leg.experts_into(R8Source::rows(split), &x, &picks, &mut out, scratch)?;
                for (j, &(e, _)) in picks.iter().enumerate() {
                    let e = e as usize;
                    walk.picks[k][e] += 1;
                    for (c, &v) in moe.normed.iter().enumerate() {
                        walk.up[k][e * embd + c] += f64::from(v * v);
                    }
                    for (c, &v) in scratch.par(j).data.iter().enumerate() {
                        walk.down[k][e * ff + c] += f64::from(v * v);
                    }
                    for (c, &v) in scratch.up(j).data.iter().enumerate() {
                        walk.pre[k][e * ff + c] += f64::from(v * v);
                    }
                }
            }
        }
        Ok(walk)
    }

    /// Every `<stem>.in_sum2` of an importance matrix with its `.counts`, in name order: a copy of
    /// `gate_kimi_k3_imatrix`'s `read`, guards included (the shared reader behind
    /// `imatrix_walk::resume` is private to the library). An entry that is not F32, or whose sums do not split
    /// over its counts, is refused by name.
    fn read_imatrix(path: &Path) -> Result<Vec<Collected>, GateError> {
        let g = gguf::Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let floats = |name: &str| -> Result<Vec<f32>, GateError> {
            let t = g
                .find(name)
                .ok_or_else(|| format!("{}: no {name}", path.display()))?;
            if t.ty != GgmlType::F32 {
                return Err(format!("{}: {name} is {}, not F32", path.display(), t.ty).into());
            }
            let bytes = g
                .data(t)
                .map_err(|e| format!("{}: {name}: {e}", path.display()))?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect())
        };
        let mut out = Vec::new();
        for t in g.iter_tensors() {
            let Some(stem) = t.name.strip_suffix(".in_sum2") else {
                continue;
            };
            let sums = floats(&format!("{stem}.in_sum2"))?;
            let counts = floats(&format!("{stem}.counts"))?;
            if counts.is_empty() || sums.len() % counts.len() != 0 {
                return Err(format!(
                    "{}: {stem}: {} sums over {} counts do not split evenly",
                    path.display(),
                    sums.len(),
                    counts.len()
                )
                .into());
            }
            out.push((
                stem.to_owned(),
                sums.len() / counts.len(),
                counts.len(),
                sums,
                counts,
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// The stem of a block tensor's name (`blk.3.ffn_up_exps.weight` gives `ffn_up_exps.weight`), the name itself
    /// outside the blocks.
    fn stem(name: &str) -> &str {
        name.strip_prefix("blk.")
            .and_then(|r| r.split_once('.'))
            .map_or(name, |(_, k)| k)
    }

    /// The relative distance of a collected sum from the walk's own: `|ours − want| / max(|ours|, |want|)`, 0 where
    /// both are 0, infinite of a sum that is not finite.
    fn sum_off(ours: f32, want: f64) -> f64 {
        let ours = f64::from(ours);
        if !ours.is_finite() || !want.is_finite() {
            return f64::INFINITY;
        }
        let most = ours.abs().max(want.abs());
        if most == 0.0 {
            0.0
        } else {
            (ours - want).abs() / most
        }
    }

    /// A stack's entry against the walk's account of it, expert by expert in id order: the worst distance of a sum
    /// ([`sum_off`]; a NaN is infinite), how many sums sit past [`IMAT_REL`], and how many experts no pick reached
    /// hold a nonzero sum.
    fn against(sums: &[f32], ne0: usize, account: &[f64], picks: &[u32]) -> (f64, usize, usize) {
        let (mut worst, mut past, mut stray) = (0.0f64, 0usize, 0usize);
        for (e, &n) in picks.iter().enumerate() {
            let (ours, want) = (
                &sums[e * ne0..(e + 1) * ne0],
                &account[e * ne0..(e + 1) * ne0],
            );
            stray += usize::from(n == 0 && ours.iter().any(|&v| v != 0.0));
            for (&a, &b) in ours.iter().zip(want) {
                let d = sum_off(a, b);
                worst = refset::flip::worse(worst, d);
                past += usize::from(d > IMAT_REL);
            }
        }
        (worst, past, stray)
    }

    /// `name`'s entry of a read file.
    fn entry<'a>(entries: &'a [Collected], name: &str) -> Result<&'a Collected, GateError> {
        entries
            .iter()
            .find(|e| e.0 == name)
            .ok_or_else(|| format!("the collector's file holds no {name}").into())
    }

    /// The importance collector's clauses (module doc): set a's ids fed one step each on the `zero` plan with the
    /// collector attached ([`bloomery_gpu_ergo::collect::attach`]) and the taps armed, the file the collector writes
    /// read back by [`read_imatrix`], and the same ids walked again from a reset collector into a second
    /// file. `dir` keeps the two files; without it they go under the system's temporary directory and are removed.
    fn imatrix_clause(
        path: &Path,
        (embd, _, layers): (usize, usize, usize),
        dir: Option<&Path>,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::A)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let n = ids.len();
        if n != IMAT_STEPS {
            return Err(format!(
                "{NAME}: set a holds {n} ids; IMAT_REL is derived for {IMAT_STEPS} steps, one pick an expert a step"
            )
            .into());
        }
        let routed: Vec<usize> = (0..layers).filter(|&l| ergo::is_routed(l as u32)).collect();
        let (experts, used) = (ergo::N_EXPERT as usize, ergo::N_USED as usize);
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let spec = model::arch::spec(&split)?.spec;
        let legs = routed
            .iter()
            .map(|&l| host::layer(R8Source::rows(&split), &spec, l))
            .collect::<Result<Vec<_>, _>>()?;
        let ff = legs.first().map_or(0, HostLayer::ff);
        let (mut m, card, _) = open(path, Arm::Zero)?;
        let collector = bloomery_gpu_ergo::collect::attach(&mut m)?;
        set_taps(&mut m, true)?;
        println!(
            "{NAME}: imatrix: set a's {n} ids on the zero plan (card experts {card:?}), the collector attached"
        );
        let walk = collector_walk(
            &mut m,
            &ids,
            &routed,
            (&legs, &split),
            (embd, experts, used),
        )?;
        let dir = ImatrixDir::make(dir)?;
        let (first, second) = (
            dir.path.join("first.imatrix.gguf"),
            dir.path.join("second.imatrix.gguf"),
        );
        collector.write(&first, (n as u32, 1), ergo::A)?;
        imatrix::attach().reset();
        m.reset()?;
        for &id in &ids {
            m.step(&[id])?;
        }
        collector.write(&second, (n as u32, 1), ergo::A)?;
        let entries = read_imatrix(&first)?;

        // The names: the step's feeds, and those alone.
        let mut want: Vec<String> = (0..layers)
            .flat_map(|l| {
                [
                    names::attn_q(l),
                    names::attn_k(l),
                    names::attn_v(l),
                    names::attn_output(l),
                ]
            })
            .collect();
        want.extend(
            routed
                .iter()
                .flat_map(|&l| [names::ffn_up_exps(l), names::ffn_down_exps(l)]),
        );
        want.sort();
        let mut got: Vec<&str> = entries.iter().map(|e| e.0.as_str()).collect();
        got.sort_unstable();
        let missing: Vec<&str> = want
            .iter()
            .map(String::as_str)
            .filter(|w| !got.contains(w))
            .collect();
        let extra: Vec<&str> = got
            .iter()
            .copied()
            .filter(|g| !want.iter().any(|w| w == g))
            .collect();
        let reader = quantize::imatrix::Imatrix::open(&first.to_string_lossy()).is_ok();
        check(
            ok,
            "imatrix_names",
            &format!(
                "set a's {n} steps: {} weights, every tensor of the file F32; the quantizer's reader opens it ({reader}); missing {missing:?}, beyond the step's feeds {extra:?}{}",
                entries.len(),
                dir.note()
            ),
            reader && missing.is_empty() && extra.is_empty(),
        );

        // The counts: the rows a dense weight read, the picks a routed stack's experts had.
        let mut bad: Vec<String> = Vec::new();
        let mut dense = 0;
        for (name, ne0, n_mat, _, counts) in &entries {
            let width = match stem(name) {
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" => Some(embd),
                "attn_output.weight" => Some(ergo::N_HEAD as usize * ergo::HEAD as usize),
                "ffn_up_exps.weight" | "ffn_down_exps.weight" => None,
                _ => continue, // beyond the step's feeds: the names clause names it
            };
            let Some(width) = width else {
                let Some(k) = routed.iter().position(|&l| {
                    name == &names::ffn_up_exps(l) || name == &names::ffn_down_exps(l)
                }) else {
                    continue;
                };
                let is_up = stem(name) == "ffn_up_exps.weight";
                let total: f64 = counts.iter().map(|&c| f64::from(c)).sum();
                let picks = &walk.picks[k];
                let off = counts
                    .iter()
                    .zip(picks)
                    .position(|(&c, &p)| f64::from(c) != f64::from(p));
                let shape = *ne0 == if is_up { embd } else { ff } && *n_mat == experts;
                let ups = is_up
                    || counts.as_slice()
                        == entry(&entries, &names::ffn_up_exps(routed[k]))?
                            .4
                            .as_slice();
                if total != (n * used) as f64 || off.is_some() || !shape || !ups {
                    bad.push(format!(
                        "{name}: counts total {total}, an expert counted against its picks at {off:?}, {ne0} x {n_mat}, its up's counts {ups}"
                    ));
                }
                continue;
            };
            dense += 1;
            if !(*ne0 == width
                && *n_mat == 1
                && counts.len() == 1
                && f64::from(counts[0]) == n as f64)
            {
                bad.push(format!(
                    "{name}: {ne0} x {n_mat}, counts {counts:?}, for {n} steps"
                ));
            }
        }
        check(
            ok,
            "imatrix_counts",
            &format!(
                "set a's {n} steps x {used} picks: a dense weight's count the steps walked and its width its input's ({dense} weights); every routed stack's counts total {}, each expert's its picks', a down's its up's; outside: {bad:?}",
                n * used
            ),
            bad.is_empty(),
        );

        // The sums: an up entry against the normed rows, a down entry against the squared-ReLU rows, over the picks.
        let mut reached = Vec::with_capacity(routed.len());
        let (mut up_worst, mut down_worst, mut pre_worst) = (0.0f64, 0.0f64, 0.0f64);
        let (mut up_past, mut down_past, mut up_stray, mut down_stray) = (0, 0, 0, 0);
        for (k, &l) in routed.iter().enumerate() {
            let (up, down) = (
                entry(&entries, &names::ffn_up_exps(l))?,
                entry(&entries, &names::ffn_down_exps(l))?,
            );
            if up.1 != embd
                || down.1 != ff
                || up.3.len() != experts * embd
                || down.3.len() != experts * ff
            {
                return Err(format!(
                    "{NAME}: the collector's file holds {} as {} sums of {} x {} and {} as {} of {} x {}; \
                     the walk expected {experts} x {embd} and {experts} x {ff}",
                    up.0,
                    up.3.len(),
                    up.1,
                    up.2,
                    down.0,
                    down.3.len(),
                    down.1,
                    down.2
                )
                .into());
            }
            let (a, b) = (
                against(&up.3, up.1, &walk.up[k], &walk.picks[k]),
                against(&down.3, down.1, &walk.down[k], &walk.picks[k]),
            );
            up_worst = refset::flip::worse(up_worst, a.0);
            down_worst = refset::flip::worse(down_worst, b.0);
            up_past += a.1;
            down_past += b.1;
            up_stray += a.2;
            down_stray += b.2;
            pre_worst = refset::flip::worse(
                pre_worst,
                against(&down.3, down.1, &walk.pre[k], &walk.picks[k]).0,
            );
            reached.push(walk.picks[k].iter().filter(|&&p| p > 0).count());
        }
        check(
            ok,
            "imatrix_up",
            &format!(
                "set a's {n} steps: each up entry the summed squares of the normed rows over its expert's picks (the probes' rows), worst {up_worst:.3e} (band {IMAT_REL:.2e}), sums past it {up_past}, an expert no pick reached holding a nonzero sum {up_stray}; experts reached a routed layer {reached:?} of {experts}"
            ),
            up_worst <= IMAT_REL && up_past == 0 && up_stray == 0,
        );
        check(
            ok,
            "imatrix_down",
            &format!(
                "set a's {n} steps: each down entry the summed squares of the squared-ReLU rows the host leg formed for the same picks and rows, worst {down_worst:.3e} (band {IMAT_REL:.2e}), sums past it {down_past}, an expert no pick reached holding a nonzero sum {down_stray}; the up rows before the squared ReLU would sit {pre_worst:.3e} away"
            ),
            down_worst <= IMAT_REL && down_past == 0 && down_stray == 0,
        );

        // The repeat: the second walk, from a reset collector.
        let (a, b) = (std::fs::read(&first)?, std::fs::read(&second)?);
        let same = a == b;
        check(
            ok,
            "imatrix_repeat",
            &format!(
                "set a's {n} ids walked again from a reset collector: the second file {} the first's {} bytes{}",
                if same { "is" } else { "is NOT" },
                a.len(),
                dir.note()
            ),
            same,
        );
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let Cli {
            path,
            arms: only,
            iq,
            iq_only,
            imatrix_dir,
            imatrix_only,
        } = args()?;
        if path != Path::new(ergo::MODEL) {
            return Err(format!(
                "the sets were dumped from {}, not {}: a set of another file is stale by its `# model` line",
                ergo::MODEL,
                path.display()
            )
            .into());
        }
        let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let spec = model::arch::spec(&split)?.spec;
        if spec.arch != models::Arch::Ergo {
            return Err(format!("{} is {:?}, not ergo", path.display(), spec.arch).into());
        }
        let dims = (spec.hidden as usize, spec.vocab as usize, spec.layers.len());
        if dims.2 != ergo::LAYERS as usize {
            return Err(
                format!("the file has {} layers, the sets {}", dims.2, ergo::LAYERS).into(),
            );
        }
        drop(split);
        let mut ok = true;
        let all = [Arm::Full, Arm::Host, Arm::Perm, Arm::Zero, Arm::Paged];
        let mut host_bits: Option<Vec<u64>> = None;
        let arms: Vec<Arm> = all
            .into_iter()
            .filter(|a| !iq_only && !imatrix_only && (only.is_empty() || only.contains(a)))
            .collect();
        for &arm in &arms {
            let mut health = true;
            let t = std::time::Instant::now();
            let (mut m, card, paged) = open(&path, arm)?;
            let tier = m.body_parts(NAME)?.2.hybrid().nvme_tier().cloned();
            let before = tier.as_ref().map(|t| t.stats());
            println!(
                "{NAME}: arm {} loaded in {:.1} s, {} resident bytes, card experts {card:?}",
                arm.word(),
                t.elapsed().as_secs_f64(),
                m.resident_bytes()
            );
            let gathered: Vec<Option<bool>> = {
                let (_, _, body) = m.body_parts(NAME)?;
                (0..dims.2).map(|l| body.gain_gathered(l)).collect()
            };
            let routed = |l: usize| ergo::is_routed(l as u32);
            let want_n = |n: usize| match arm {
                Arm::Full => n == 256,
                Arm::Host | Arm::Perm | Arm::Paged => n > 0 && n < 256,
                Arm::Zero => n == 0,
            };
            check(
                &mut ok,
                &format!("load_{}", arm.word()),
                &format!(
                    "card experts {card:?}, gain rows gathered {gathered:?}, an NVMe tier {}",
                    tier.is_some()
                ),
                tier.is_some() == (arm == Arm::Paged)
                    && (0..dims.2).all(|l| {
                        !routed(l) || (want_n(card[l]) && gathered[l] == Some(arm == Arm::Perm))
                    }),
            );
            if arm != Arm::Perm {
                // The captured step first: the taps arm eager steps from then on.
                greedy_clause(&mut m, arm, dims.1, &mut ok, &mut health)?;
                graph_is_eager_clause(&mut m, arm, dims.1, &mut ok, &mut health)?;
            }
            if arm == Arm::Full {
                plant_capture_clause(&mut m, (dims.1, dims.2), &mut ok, &mut health)?;
            }
            set_taps(&mut m, true)?;
            if arm == Arm::Full {
                plant_edges_clause(&mut m, dims.2, &mut ok)?;
            }
            let free = probe_set_a(&mut m, dims, false)?;
            free_set_a_clause(&free, arm, dims.2, &mut ok);
            if matches!(arm, Arm::Host | Arm::Paged) {
                let bits = digests(&mut m, dims.1)?;
                match (arm, &host_bits) {
                    (Arm::Host, _) => host_bits = Some(bits),
                    (_, Some(want)) => {
                        let first = want.iter().zip(&bits).position(|(a, b)| a != b);
                        check(
                            &mut ok,
                            "paged_bits_host",
                            &format!(
                                "set a's {} steps' logits rows against the host arm's {}: first \
                                 difference {first:?}",
                                bits.len(),
                                want.len()
                            ),
                            want.len() == bits.len() && first.is_none(),
                        );
                    }
                    (_, None) => println!(
                        "paged_bits_host not judged: the host arm did not run (a mutant's run)"
                    ),
                }
            }
            if arm == Arm::Full {
                let planted = probe_set_a(&mut m, dims, true)?;
                check(
                    &mut ok,
                    "forced_rows_near_lcpp_full",
                    &format!(
                        "set a, the oracle's routes planted: every one of the {} rows the oracle keeps within {TAP_CEIL:e} (worst {:.3e}), {} exchanges",
                        planted.outs.len(),
                        planted.outs.iter().map(|o| o.2).fold(0.0, f64::max),
                        planted.flips.len()
                    ),
                    planted.flips.is_empty() && planted.outs.iter().all(|o| o.2 <= TAP_CEIL),
                );
            }
            layers_clause(&mut m, arm, dims, &mut ok, &mut health)?;
            forced_clause(&mut m, arm, dims, &mut ok, &mut health)?;
            if arm == Arm::Full {
                greedy_planted_probe(&mut m, dims)?;
            }
            if arm == Arm::Full {
                depth_clause(&mut m, dims, &mut ok, &mut health)?;
                let man = set_of(ergo::A)?;
                let ids = prompt_tables::tokens(&man)?.to_vec();
                feed(&mut m, &ids)?;
                let (one, _) = read(&mut m, dims.1)?;
                feed(&mut m, &ids)?;
                let (two, _) = read(&mut m, dims.1)?;
                let same = one
                    .iter()
                    .zip(&two)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                check(
                    &mut ok,
                    "reset_rewinds",
                    "set a twice from a reset: the logits bit for bit",
                    same,
                );
            }
            if let Some(paged) = &paged {
                tier_clause(paged, tier.as_deref(), before, &mut ok);
            }
            m.set_mode(StepMode::Eager);
            check(
                &mut ok,
                "finite_and_fault_clean",
                &format!("arm {}: every row finite, the fault word clean", arm.word()),
                health,
            );
        }
        if let Some(iq) = iq.filter(|_| !imatrix_only) {
            iq_arms(&iq, dims, &mut ok)?;
        }
        if !iq_only {
            imatrix_clause(&path, dims, imatrix_dir.as_deref(), &mut ok)?;
        }
        if arms.len() < all.len() {
            let words: Vec<&str> = arms.iter().map(|a| a.word()).collect();
            println!("{NAME}: arms {words:?} alone (a mutant's run, not the gate's verdict)");
        }
        println!("{NAME}: {}", verdict(ok));
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
}

#[cfg(not(feature = "ergo"))]
fn main() {
    eprintln!("gate_ergo_e2e: built without the `ergo` feature");
    std::process::exit(2);
}
