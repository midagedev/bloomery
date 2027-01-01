//! The `glm_loop` body, a token a step and a prompt in units, end to end on the fixture cut, against the reference sets of the
//! Hugging Face forward (`refset::arch::glm_loop`, CPU f32 over the cut's stored FP8 bits).
//!
//! A set's prompt is fed one token a step, and at each position the set dumps the step's taps are
//! compared: every visit's row, each walk's damp value and committed row, every full layer's list,
//! every routed visit's picks, then the last positions' logits and the greedy ids under the
//! reference's own tokens. The experts are the card's (`card`), the host's (`host`), half of each
//! (`split`), and the card's again at a selection of 64 rows (`card-k64`), the one set whose lists cut a
//! short prompt; a second file, a cut of Q3_K experts, has them on the host (`mix-host`) and read
//! through the NVMe tier for half of each layer (`mix-paged`); a third, the cut in the served file's
//! experts (IQ2_XXS gate and up, Q3_K down), has them on the host (`low-host`) and half on the card
//! (`low-split`); a fourth, the cut in the types published files hold (IQ2_S gate, IQ2_XS up and down,
//! every projection Q6_K, the values' heads too), the same two ways (`pub-host`, `pub-split`). One
//! prompt's last logits are then compared between the loads, the third and fourth files' two loads each
//! visit by visit too ([`visits_agree`]), and the importance collector's counts with the picks the taps
//! saw.
//!
//! The first file's card load runs once more with its cached latents packed in q8_0 (`card-q8_0`): the
//! same sets, clauses and bands as the f16 load's. In hq4 (`card-hq4`) a row's 4 bits a value move it past
//! the first file's bands, so that load has its own ([`HQ4`]). The 3-bit form takes the same path with
//! another word, and the kernels' own test (`kv_quant_mla512`) holds its rows bit for bit.
//!
//! The fourth file is also held in the form llama.cpp's converter writes the same model in
//! (`glm_loop::fixture::write_form`): both forms leave the same bits everywhere a read looks
//! ([`forms_agree`]).
//!
//! The stores lie in rooms, backed as far as a prompt reaches; with the cache rows' pages on the host
//! instead of the card, the longest prompt reads the same bits, a token a step, in units and in a walk of
//! several ([`rooms_read_alike`]).
//!
//! A saved sequence ([`bloomery_gpu_glmloop::seq`]) is held on the first file's card load with a prompt walk of
//! several units ([`states`]): its latents in f16 with their pages on the card, on the host and on both, and in
//! hq4 with them on the card and on the host.
//! - `a_state_put_back_is_the_sequence`: a sequence saved at its prompt's end, behind a cut by position and behind
//!   one to a point goes on as the one nobody saved, after the save and after another prompt took the stores and
//!   the state was put back, from the host into the pages the other prompt left and from its bytes into stores
//!   that hold no page: [`AFTER`] steps' ids, logits and stores. The rooms say on which side every store's pages
//!   lie ([`Stored::lies`]): all on the card, all on the host, or, where the host takes what the card has no room
//!   for ([`Stored::emptied`]), the longest prompt's ([`SPANS`]) on both sides of one store, at the save and behind
//!   each put-back. A state holds the bytes [`seq_save_bytes`] counts without the card, and at most what the
//!   plan's rule does ([`SeqBytes::at`]). Mutants in `crates/gpu-glmloop/src/seq.rs`: `lend` without its
//!   `index.keys` rows; `stand` without its `stand_at`, which the cut one position back sees; `settled` without
//!   its `apply_cut`; `reach` as `self.fit(0, n / 2)`, which the put-back into empty stores sees where a state's
//!   rows pass a store's first page: in f16 at [`SAVED`] and [`SPANS`] ids, in hq4 at [`SPANS_HQ4`] alone. In
//!   `kv_backing` of `crates/gpu/src/room/kv.rs`: the word `all` backed as `spill`, and `spill` as the card.
//! - `a_branch_goes_back_to_a_message`: a prompt told where the users' messages open ([`MESSAGES`]: early in a
//!   unit with two more behind it in its walk, at a unit's end, and in the last walk) reads the logits it reads
//!   untold and keeps a point at each; another text from there on, after a cut of the slot and after a prefix of
//!   the saved state was put back, gives the logits and the stores of that text behind a prompt that ended there.
//!   A message that opens a call, behind a reply, keeps the point the call takes at its start: a save carries it.
//!   Mutants: in `crates/gpu-glmloop/src/prefill.rs`, the points' `copy` ahead of the visit's `append`; in
//!   `crates/gpu-glmloop/src/points.rs`, `open` without its `turn`; in `crates/gpu-glmloop/src/rings.rs`,
//!   `turns_of` without its `insert`.
//! - `a_foreign_state_is_refused`: the bytes of a load of another context, of one whose latents are in another form,
//!   and the load's own cut one byte short, each refused by name, read and put back. Mutant: in
//!   `crates/gpu-glmloop/src/body.rs`, the identity made with `ctx.max(4_096)`.
//! - `a_state_put_back_takes_the_experts_room` ([`resident_states`]): a load as it is served, hq4 rows at a K/V
//!   floor, half of the experts on the card under [`RESIDENT`] and the give-back at a reset, on a card with fewer
//!   pages free ([`LEFT_PAGES`]) than the sequence grows by. A sequence that grew past the floor took experts'
//!   bytes; the reset behind another prompt gives them back to the experts, and what the card has free behind it is
//!   held again, so putting the sequence back sends experts off the card again, from the host and from its bytes.
//!   From the residency's seed at the card slots left, its [`AFTER`] steps read the ids, logits and stores of the
//!   sequence that was kept, and every expert on the card holds the file's bytes. Mutant: in
//!   `crates/gpu-glmloop/src/seq.rs`, `reach` as `bloomery_gpu::KvRoomBody::fit_each(self, 0, n)`, which asks no
//!   expert for room: the gate ends in the rooms' `NoRoom`, and every load with the pages free passes.
//! - `an_uncounted_load_is_refused`: the session's load of a plan whose inputs price no checkpoint, which every load
//!   pins on the host, refused by name before it reads a weight. Mutant: in `crates/app/src/arch/glmloop/mod.rs`,
//!   `planned_pins` with `return Ok(u64::MAX)` for its refusal.
//!
//! Each set's prompt is then fed again in units of rows, cut inside the second walk's window, at its edge
//! and past it ([`unit_widths`]). The units' rows, damp values, lists and picks are held to the same
//! reference bands, and to the steps' own beside the logits at each unit's end and every row a later step
//! reads. From [`GATED_FROM`] rows up a row's bits are the same at any width of its unit, and a unit's
//! collected entries count the unit's own picks.
//!
//! What a band allows is the distance between the two arithmetics, not an error of the program: the
//! kernels quantize each projection's input to 8 bits and read the FP8 values as Q8_0 blocks, where
//! the reference multiplies the FP8 values in f32. The first file's expert types (Q5_K and Q6_K) do not
//! carry it: a file of Q8_0 experts, all of them on the host, reads the same rows (a median of 1.02e-2
//! against 1.04e-2). Each of its bands stands between the largest value that distance reads over the
//! loads and the smallest a wrong program reads in the same clause, both stated beside the value. The
//! other files' projections (4-bit and Q6_K) and 3- and 2-bit experts read further from the reference
//! than some wrong programs read from the first's, so their bands hold the reading of their types; the
//! first file's hold the program, and the two loads of the third and the fourth hold each other to the
//! legs' rounding.
//!
//! Two loads, of the third file and of the fourth (a gate and an up of two types), hold half of the
//! experts on the card under the residency a server runs ([`RESIDENT`]) and take a prompt and
//! [`HIST_STEPS`](crate::walk_clauses::HIST_STEPS) greedy steps each ([`residency`]): the boundaries end in order, flips land, every
//! expert they left on the card holds the file's bytes, and the history repeats bit for bit from the
//! seed the reset restores. FAIL-first: a load that does not tell the tally of the loop's visits is
//! refused at its first step (`noted twice`); a copy job that names the neighbour expert is red in
//! `transform`. The fourth file's load has no bulk prompt and says why, and its plan says the same, so that
//! it keeps no room for one. FAIL-first: a plan that does not read the stacks' types.
//!
//! That load is made again with a prompt group of [`GROUP`] units a walk and the expert stream's ring in its
//! plan. A walk of several units leaves the bits of the units run alone ([`groups_are_units`]); under
//! `BLOOMERY_XSTREAM=split` the call streams experts at both visits of a loop layer, the host leaves out the
//! columns the records name and no others, the run repeats bit for bit, and its last logits stand by the
//! unstreamed run's to the legs' rounding, and so do those of a session's own call, which its checkpoints cut
//! ([`streams`]). FAIL-first: units that share the second walk's list are red in `groups_are_units`; a
//! session's call outside a residency pass is refused in `streams`.
//!
//! Once more over the same file, every expert on the card is what a bulk prompt is held to ([`bulk_prompt`]):
//! a load of a sixteenth of them, which walks the prompt with whole layers of experts copied into segments,
//! leaves the bits of the load that holds them all (its machine's landing slot leaves a layer one expert to
//! copy), last logits and every row a later step reads, since both sum every pick in the card's one kernel, and
//! the host sums none. A last group too short for a bulk walk goes by the units' way, to the legs' rounding, and
//! so does a call none of whose groups is long enough. With the segments lent of the stacks of the load that
//! holds every expert, the walk leaves the same bits, and every slot holds the bytes it held before, also when
//! a call before it was refused with its slots lent (FAIL-first: a refused call that keeps them). On that load a
//! call is also held to the units' walk in more than one walk ([`PARTS`]): a long one with a short rest behind it,
//! which reads the slots the walk lent, and two long ones. The lent slots leave the bits of the card's own
//! (FAIL-first: a rest that does not wait for them). Where the card refuses to map the slots into one span the
//! call is the units' own and says why once, and the next one streams again (FAIL-first: a refusal that ends
//! the call). A long prompt at position 0 clears the heat of the
//! sequence before it, as every other call there does (FAIL-first: a walk that asks for no history).
//! A prompt under the least length reads the units' own bits on
//! that load, copies nothing, and reads them again after a bulk one.
//!
//! The same walk with its experts shared with the host ([`bulk_share`]), which this family's server does not
//! do: a loop layer's second visit splits it anew over the places the first left. FAIL-first: the host's sums
//! left out, an expert summed on both sides, an expert on neither, and a unit's sums taken for another's.
//!
//! Behind a prompt the card holds the experts its last rows call for ([`reseats`], `BLOOMERY_RESEAT`): on a
//! load whose host experts ran in units, and on one that holds seven eighths of them and lends their slots to
//! a bulk walk, no host expert is left whose lead over a card expert, counted off the units' own taps, pays
//! its copy; a prompt fed in two calls counts the rows of both; every expert that took a seat holds the
//! file's bytes; a call behind decoded ids moves none, and one that begins the next sequence weighs them.
//! FAIL-first: a tail that keeps a call's own rows alone, and a pick that does not wait for the lent slots.
//!
//! A list is a cut of a ranking, so two arithmetics part at its edge: the reference states the score
//! gap its cut fell in, and a position whose gap is under [`CLEAR_GAP`] is held to a count of moved
//! rows ([`Bands::swaps`]) instead of the exact list. A gap of zero is a tie the reference itself broke
//! by order, and is not compared.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glmloop_e2e", gate::run())
}

#[path = "shared/gate_card.rs"]
mod gate_card;
#[path = "shared/kv_squeeze.rs"]
mod kv_squeeze;

#[allow(
    dead_code,
    reason = "the residency clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/residency_clauses.rs"]
mod residency_clauses;
#[path = "shared/walk_clauses.rs"]
mod walk_clauses;

mod gate {
    use crate::gate_card;
    use crate::kv_squeeze::squeeze_but;
    use crate::residency_clauses::transform_check;
    use crate::walk_clauses::{
        BULK_SLACK, BulkCase, Held, ShareCase, WalkBody, arm_bulk, bulk_prompt, bulk_share,
        collected, groups_are_units, miscounted, reseats, resident, streams, unit_widths,
        units_of_any_width,
    };
    use bloomery_gpu::checkpoint::bytes::{Put, Take};
    use bloomery_gpu::checkpoint::pointed::{
        seq_put, seq_restore, seq_resume, seq_resume_prefix, seq_save, seq_save_bytes, seq_take,
    };
    use bloomery_gpu::checkpoint::prompt_marked;
    use bloomery_gpu::folder::Model;
    use bloomery_gpu::host::bulk_layers::Seats;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::hybrid::Slot;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::tier_rooms::TierRooms;
    use bloomery_gpu::{Gpu, GpuError, GpuModel, KvGiveback};
    use bloomery_gpu_gates::generate::stage_pages;
    use bloomery_gpu_gates::prompts::{GreedyRow, compare_forced};
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, RefManifest, bits_equal, checks_failed, verdict};
    use bloomery_gpu_glmloop::prefill::{T_MAX, prompt as feed, prompt_call, set_prefill_group};
    use bloomery_gpu_glmloop::rings::CHECKPOINT_TAIL;
    use bloomery_gpu_glmloop::seq::SeqBytes;
    use bloomery_gpu_glmloop::{Body, GATED_FROM, PromptBody, StepTaps, collect, plan_short};
    use bloomery_levers::{HostCfg, KvHost};
    use cuda_core::DeviceBuffer;
    use gguf::Split;
    use model::arch::glm_loop::hparams::{ARCH, ARCH_LLAMA_CPP};
    use model::arch::glm_loop::place::{self, PlanInputs};
    use model::arch::kv_quant::{KvSideFmt, unpack_latent_512_host};
    use model::arch::names;
    use model::placement::{ArenaFloor, PlanLevers, expert_nvme_tier_at, workstation};
    use models::{Mixer, Selector, Visit};
    use refset::arch::glm_loop::fixture::{LONG, MID, MID_K64, SHORT, TF};
    use refset::arch::glm_loop::set::GlmSet;
    use std::collections::BTreeSet;
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    const NAME: &str = "gate_glmloop_e2e";
    /// Positions of every store: `long`'s 2,300 ids fit.
    const CTX: u64 = 4096;

    /// What a load's distance from the reference may be, by clause.
    struct Bands {
        /// A visit's row and a walk's committed row, relative L2, where the model made the reference's
        /// choices.
        row: f64,
        /// The same where a pick or a list row parted.
        parted: f64,
        /// A walk's damp value, absolute: a prompt's mean, and the largest at any one position.
        beta_mean: f64,
        beta: f64,
        /// The last positions' logits, relative L2.
        logits: f64,
        /// What the reference's top-two gap may move by: under [`GAP_FLOOR`] a step the greedy clause holds
        /// keeps its first id. `None` where the load holds no greedy step.
        gap: Option<f64>,
        /// The picks of a routed row that may part, of the eight.
        picks: usize,
        /// The rows of a list a cut in a smaller gap than [`CLEAR_GAP`] may move.
        swaps: usize,
    }

    /// The cut's widest file. Beside each value: the largest the program reads over its loads, then the
    /// smallest a wrong program reads where the clause is what catches it (the ring's rows dropped from
    /// the second walk's list, the two banks' shared positions counted once, gate 0 on both walks, the
    /// shared layers on a list of their own, the picks' weights not renormalized).
    const WIDE: Bands = Bands {
        // 2.31e-2; 5.23e-2 (the banks counted once).
        row: 3.0e-2,
        // 6.38e-2; 1.28e-1 (gate 0 twice).
        parted: 1.0e-1,
        // 5.7e-4; 1.42e-3 (no renormalization).
        beta_mean: 1.0e-3,
        // 3.41e-2, one position of the 64-row load; 5.93e-2 (no renormalization).
        beta: 5.0e-2,
        // 3.07e-2; 5.87e-2 (the banks counted once).
        logits: 4.0e-2,
        gap: Some(GAP_FLOOR as f64),
        // 1; 3 (the shared layers' own list).
        picks: 2,
        // 6; 7 (the shared layers' own list).
        swaps: 6,
    };

    /// The cut in the released mix, whose Q4_K projections and Q3_K experts carry the distance: what it
    /// holds is that every type of that mix is read as what it is, and that the experts a layer pages
    /// are the ones it picked. The cut in the served file's experts is held to it too, over the same
    /// projections: at most 1.29e-1 a row, 2.06e-1 a parted one, 3.46e-3 and 1.09e-2 a damp value,
    /// 2.05e-1 the logits and 2 picks, by its host load and its split one alike.
    const MIX: Bands = Bands {
        row: 1.8e-1,
        parted: 3.5e-1,
        beta_mean: 5.0e-3,
        beta: 5.0e-2,
        logits: 3.2e-1,
        // The mix moves a gap by up to 9.6e-1, past every margin the greedy clause reads.
        gap: None,
        picks: 4,
        swaps: WIDE.swaps,
    };

    /// The widest file with its cached latents in hq4, whose 4 bits a value carry the distance: what it
    /// holds is that a packed row is read as what was packed. Beside each value: the largest the load
    /// reads over its three sets, in steps, in units and between the two, then the largest it reads where
    /// the packer puts every code half a step low. Two of them do not see that program, whose picks part
    /// first: the others do.
    // PIN(2026-12-26, RTX 5090): the first bands of a load in this form.
    const HQ4: Bands = Bands {
        // 1.11e-1; 3.94e-2.
        row: 1.45e-1,
        // 2.18e-1, units against steps; 4.29e-1.
        parted: 3.0e-1,
        // 3.36e-3; 9.81e-3.
        beta_mean: 5.0e-3,
        // 1.52e-2; 2.32e-2.
        beta: 2.5e-2,
        // 6.19e-2; 4.50e-1.
        logits: 8.0e-2,
        // 1.11e-1; 8.00e-1.
        gap: Some(GAP_FLOOR as f64),
        // 3; 6.
        picks: 4,
        // 9; 40.
        swaps: 11,
    };

    /// The host's and the split load's last logits against the card's, relative L2: 9.65e-4; 1.97e-2 (one
    /// layer's host sum left out).
    const LEGS_BAND: f64 = 4.0e-3;
    /// The streamed prompt's last logits against the unstreamed one's over the third file, whose rows part by
    /// the legs' rounding at every visit.
    // PIN(2026-12-25, RTX 5090): 9.93e-3, a session's own call; 1.96e-2 (one of the seven experts the last
    // visit streams copied as its neighbour).
    const STREAM_BAND: f64 = 1.4e-2;
    /// A routed visit's expert sum in a file's split load against its host load's, relative L2, where the
    /// visit picked alike in both: 6.18e-2, the last visit of the third file's units, whose input the
    /// 8-bit rows of the visits before it moved; 5.14e-1 (the second walk on another layer's map row).
    const VISIT_SUM_BAND: f64 = 1.0e-1;
    /// The reference margin a greedy step is held to its id at, over twice what the two arithmetics
    /// move a top-two gap by (1.19e-1). The set's 16 margins are 0.267 and over, so each is held.
    const GAP_FLOOR: f32 = 2.5e-1;
    /// The score gap of a cut both arithmetics place alike: twice the largest gap a list row crossed,
    /// 4.17e-2.
    const CLEAR_GAP: f32 = 1.0e-1;
    /// A collected sum against the same squares in f64: `prompt` f32 additions' rounding.
    const SUM_BAND: f64 = 1.0e-4;
    /// A weight's collected sums over units against the steps', relative L2: 4.05e-2, where a row's pick
    /// moved to another expert; 1.48 (the second walk reading the first's rows).
    const UNIT_SUM_BAND: f64 = 1.0e-1;

    /// The block matrices whose input's f32 row the step does not hold, or which stay Q8_0
    /// (`bloomery_gpu_glmloop::collect`).
    const UNFED: [&str; 4] = [
        "attn_k_b.weight",
        "attn_v_b.weight",
        "ffn_down.weight",
        "ffn_down_shexp.weight",
    ];

    /// The experts a layer keeps on the host under [`Experts::Paged`], of 256.
    const PAGED_KEEP: u64 = 128;

    /// The roped values of a latent row, ahead of the latent.
    const ROPE: usize = 64;

    /// The experts a layer routes over.
    const N_EXPERT: usize = 256;

    /// The greedy steps [`graph_is_eager`] takes after the prompt.
    const GRAPH_STEPS: usize = 8;
    /// The residency a server runs over this body.
    const RESIDENT: Residency = Residency::mid(0, 1);
    /// The units a prompt walk of the streaming load runs: `long`'s 2,300 ids are one walk of five.
    const GROUP: usize = 4;
    /// The fewest ids a walk of [`bulk_prompt`] streams whole layers for.
    const BULK_LEAST: usize = 1024;
    /// The calls of [`bulk_prompt`] in more than one walk, in groups of [`PART_GROUP`]: the ids fed, and those its long
    /// walks take. Five units are a long walk and a rest under [`BULK_LEAST`]; six are two long walks.
    const PARTS: [(usize, usize); 2] = [(2_300, 1_380), (2_800, 2_800)];
    const PART_GROUP: usize = 3;
    /// The words of a load whose stacks no one pass reads, in its line and in its plan's.
    const UNLIKE: &str = "in different forms";
    /// What staging an expert waits there: a layer's 240 take 120 ms at least, where the walk of all seven
    /// routed visits takes 250 with the copies ahead of it.
    const BULK_PACE: Duration = Duration::from_micros(500);
    /// The last card slots a layer of it streams as if they were lent, of the 16 it holds.
    const BULK_PAST: usize = 5;
    /// The ids [`cut_keeps_the_ring`] cuts and feeds again.
    const CUT: usize = 24;
    /// The greedy steps a saved sequence is held to behind its position.
    const AFTER: usize = 6;
    /// The ids of a saved sequence's prompt: five units, four of them the first walk.
    const SAVED: usize = 2_300;
    /// Where the users' messages open in it, each a unit's rows or more past the one before. The first walk ends
    /// at 2,048, where a ring of 639 rows holds nothing below 1,409.
    const MESSAGES: [usize; 3] = [600, 1_536, 2_100];
    /// The ids of a prompt whose f16 rows lie on three pages of every store: a row is 1,152 B, so the pages of
    /// 2 MiB start inside rows 1,820 and 3,640, and a looped layer's ring, from row 4,096, is on the third
    /// [derived].
    const SPANS: usize = 3_900;
    /// The card's pages that the cache rows find on the load whose pages spill ([`Stored::emptied`]). [`SPANS`] ids
    /// ask three pages of each of the six stores. A put-back into empty stores backs one store whole before the
    /// next, so any count under 18 that is no multiple of three leaves one store on both sides: eleven does, and
    /// so do the ten the squeeze may leave. A prompt backs every store's first page and the two rings' before a
    /// second one, so five stores of its six lie on both sides, or six [derived].
    const SPILL_PAGES: usize = 11;
    /// The context and the ids of a prompt whose hq4 rows lie on two pages of every store: a row is 416 B, so the
    /// second page starts inside row 5,041, and a looped layer's ring, from row 8,192, is on it [derived].
    const HQ4_CTX: u64 = 8_192;
    const SPANS_HQ4: usize = 5_300;
    /// The positions a load's plan backs the stores for, its floor: past it, [`SPANS_HQ4`] ids at [`HQ4_CTX`] take the
    /// second page of the cache rows of every layer outside the loop [derived].
    const FLOOR: u64 = 1_024;
    /// The pages [`resident_states`] leaves free on its card. A put-back of [`SPANS_HQ4`] ids asks four past the
    /// floor's, so the fit runs out and asks the experts for what is missing and a page more.
    ///
    /// PIN(2026-12-27): two. A slot less on every layer frees 9 pages (3 each of the layers of 92, 183 and 183
    /// slots, none of the two of 91), which holds the 5 asked with no page free as it does the 3 asked here, so
    /// the slots that go are the same if the driver keeps a page or two of these back. The restore at a reset
    /// takes the same 9 out of 11 [derived].
    const LEFT_PAGES: usize = 2;
    /// The ids of the text a branch goes on with: one unit.
    const BRANCH: usize = 300;
    /// The context of a load whose states are another's.
    const OTHER_CTX: u64 = 2048;

    /// The reference clauses a set has, a token a step: rows, damp values, lists, picks, logits; and in
    /// units, whose logits are the last row's alone, the first four. `short` adds its greedy ids to each.
    const SET_CLAUSES: usize = 9;
    /// The widths of a prompt's first units: one that ends inside the second walk's window of 128 rows,
    /// one at its edge, one a row longer than it, and one row.
    const FIRST_UNITS: [usize; 4] = [100, 28, 129, 1];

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
        /// All on the card.
        Card,
        /// All on the host.
        Host,
        /// Half on each, so a routed row's sum is the two legs'.
        Split,
        /// A sixteenth of them on the card, the rest on the host: fewer than a prompt of the cut routes to a
        /// layer, so its calls have host experts to stream.
        Few,
        /// Seven eighths of them on the card, whose tail slots hold two layers' experts and more.
        Most,
        /// The first [`PAGED_KEEP`] of each layer on the host, the rest read from the file through the
        /// NVMe tier's arena.
        Paged,
    }

    /// The cut's GGUF a load opens, by the types of its experts.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum File {
        /// Q5_K gates and ups, Q6_K downs, every other matrix Q8_0.
        Wide,
        /// Q3_K experts over 4-bit projections.
        Mix,
        /// IQ2_XXS gates and ups, Q3_K downs, over the same projections.
        Low,
        /// IQ2_S gates, IQ2_XS ups and downs, over Q6_K projections with the values' heads among them.
        Published,
        /// [`File::Published`]'s model in llama.cpp's form.
        LlamaCpp,
    }

    impl File {
        /// Whether the greedy ids are held to the reference's: the other two files move the top-two gap past
        /// the margins it decides by.
        fn greedy(self) -> bool {
            self == File::Wide
        }

        fn bands(self) -> &'static Bands {
            match self {
                File::Wide => &WIDE,
                _ => &MIX,
            }
        }
    }

    /// A load: its name, which of the files it opens, where its experts lie, the selection its
    /// indexers make, and the sets it runs.
    struct Load {
        name: &'static str,
        file: File,
        experts: Experts,
        top_k: Option<usize>,
        /// The form the cached latents are stored in.
        kv: KvSideFmt,
        sets: &'static [&'static str],
    }

    impl Load {
        fn bands(&self) -> &'static Bands {
            match self.kv {
                KvSideFmt::Hq4 => &HQ4,
                _ => self.file.bands(),
            }
        }

        /// What the load's units may lie from its own steps ([`units_are_steps`]).
        fn own_bands(&self) -> &'static Bands {
            match self.kv {
                KvSideFmt::Hq4 => &HQ4,
                _ => &WIDE,
            }
        }
    }

    /// The last load is the one the importance collector walks, attached for the rest of the process.
    const LOADS: [Load; 12] = [
        Load {
            name: "card",
            file: File::Wide,
            experts: Experts::Card,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT, MID, LONG],
        },
        Load {
            name: "host",
            file: File::Wide,
            experts: Experts::Host,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT, MID],
        },
        Load {
            name: "split",
            file: File::Wide,
            experts: Experts::Split,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT, MID],
        },
        Load {
            name: "card-k64",
            file: File::Wide,
            experts: Experts::Card,
            top_k: Some(64),
            kv: KvSideFmt::F16,
            sets: &[MID_K64],
        },
        Load {
            name: "card-q8_0",
            file: File::Wide,
            experts: Experts::Card,
            top_k: None,
            kv: KvSideFmt::Q8_0,
            sets: &[SHORT, MID, LONG],
        },
        Load {
            name: "card-hq4",
            file: File::Wide,
            experts: Experts::Card,
            top_k: None,
            kv: KvSideFmt::Hq4,
            sets: &[SHORT, MID, LONG],
        },
        Load {
            name: "low-host",
            file: File::Low,
            experts: Experts::Host,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT],
        },
        Load {
            name: "low-split",
            file: File::Low,
            experts: Experts::Split,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT],
        },
        Load {
            name: "pub-host",
            file: File::Published,
            experts: Experts::Host,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT],
        },
        Load {
            name: "pub-split",
            file: File::Published,
            experts: Experts::Split,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT],
        },
        Load {
            name: "mix-host",
            file: File::Mix,
            experts: Experts::Host,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT],
        },
        Load {
            name: "mix-paged",
            file: File::Mix,
            experts: Experts::Paged,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[SHORT, MID],
        },
    ];

    /// The loads each of the two forms of one model runs ([`forms_agree`]): the experts of both legs, and
    /// a selection that cuts its prompt's lists, so that the order of an index head's values is read.
    const FORMS: [(&str, Experts, Option<usize>, &str); 2] = [
        ("forms-split", Experts::Split, None, SHORT),
        ("forms-k64", Experts::Card, Some(64), MID_K64),
    ];

    /// What a set's prompt read of the model: the taps at each dumped position, the damp values at
    /// every position, and the logits of the last ones.
    struct Read {
        taps: Vec<StepTaps>,
        betas: Vec<Vec<f32>>,
        logits: Vec<f32>,
        last: u32,
        /// The logits after each of [`unit_widths`]'s units, and every store's rows after the prompt.
        ends: Vec<Vec<f32>>,
        stores: Vec<(String, Vec<u16>)>,
        /// The form the stores' latents are in.
        kv: KvSideFmt,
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
            !self.at.is_empty() && self.value <= band
        }
    }

    /// The cut's five GGUFs, the gate's arguments in [`File`]'s order.
    fn gguf_paths() -> Result<[PathBuf; 5], GateError> {
        let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
        args.try_into().map_err(|_| {
            format!(
                "{NAME} takes five arguments, the cut's GGUF, its GGUF of Q3_K experts, its GGUF in the \
                 served file's experts, its GGUF in the published files' types and that one as \
                 llama.cpp's converter writes it"
            )
            .into()
        })
    }

    /// `inputs`' indexers at a selection of `k` rows, the description and the keys alike.
    fn select(inputs: &mut PlanInputs, k: usize) -> Result<(), GateError> {
        inputs.hp.indexer_top_k = k;
        for layer in &mut inputs.spec.layers {
            let Mixer::Latent(latent) = &mut layer.mixer else {
                return Err(format!("{NAME}: a layer with no latent attention").into());
            };
            let Some(Selector::StreamTopK { k: held, .. }) = &mut latent.select else {
                return Err(format!("{NAME}: a layer with no selection").into());
            };
            *held = u32::try_from(k)?;
        }
        Ok(())
    }

    fn open(path: &Path, load: &Load) -> Result<GpuModel<Body>, GateError> {
        open_backed(path, load, (None, KvHost::Off))
    }

    /// [`open`] with the prompt group and the place of the stores' pages of [`open_with`].
    fn open_backed(
        path: &Path,
        load: &Load,
        of: (Option<usize>, KvHost),
    ) -> Result<GpuModel<Body>, GateError> {
        let mut m = open_with(path, load, (HOST_CFG, Residency::Off), of)?;
        Body::arm_taps(&mut m, true)?;
        Body::arm_unit_taps(&mut m, true)?;
        Ok(m)
    }

    /// `load` of `path` under `lever`; with a `group`, planned for a prompt group of as many units beside
    /// the expert stream's ring.
    fn open_with(
        path: &Path,
        load: &Load,
        how: (HostCfg, Residency),
        of: (Option<usize>, KvHost),
    ) -> Result<GpuModel<Body>, GateError> {
        open_at(path, load, (CTX, None), how, of)
    }

    /// [`open_with`] at a context of `ctx` positions, the plan backing the first `floor` of them where one is named.
    fn open_at(
        path: &Path,
        load: &Load,
        (ctx, floor): (u64, Option<u64>),
        (host, lever): (HostCfg, Residency),
        (group, kv_host): (Option<usize>, KvHost),
    ) -> Result<GpuModel<Body>, GateError> {
        let split = Split::open(path).map_err(|e| format!("{NAME}: {}: {e}", path.display()))?;
        Tier::from_env()?.check_file(path, split.iter_kv().map(|(k, _)| k))?;
        let mut inputs = PlanInputs::read(&split)?;
        if let Some(k) = load.top_k {
            select(&mut inputs, k)?;
        }
        inputs.kv = inputs.kv.with_latent_kv(load.kv)?;
        if let Some(g) = group {
            place::configure_group(&mut inputs, g)?;
            inputs = inputs.with_stream()?;
        }
        let routed = runtime::layer::hosted(&inputs.spec.layers).map_err(|e| e.to_string())?;
        let all = inputs.hp.n_expert as u64;
        let cap = match load.experts {
            Experts::Card => None,
            Experts::Host | Experts::Paged => Some(0),
            Experts::Split => Some(routed.len() as u64 * all / 2),
            Experts::Few => Some(routed.len() as u64 * all / 16),
            Experts::Most => Some(routed.len() as u64 * all * 7 / 8),
        };
        let levers = PlanLevers {
            card_experts_cap: cap,
            kv_floor: floor,
            kv_host,
            ..PlanLevers::default()
        };
        let card = gate_card::room()?;
        inputs.set_room_pages(stage_pages(card, &levers)?);
        let machine = workstation::plan_on(card, inputs.spec.layers.len());
        let mut plan = inputs.plan(&machine, ctx, &levers)?;
        if load.experts == Experts::Paged {
            let room = inputs.room.0;
            let slots = ArenaFloor::of(&plan)?.slots;
            expert_nvme_tier_at(&mut plan, room, (PAGED_KEEP, slots))?;
        }
        let on_card: Vec<u64> = routed
            .map(|l| plan.n_l.get(l).copied().unwrap_or(0))
            .collect();
        let as_named = match load.experts {
            Experts::Card => on_card.iter().all(|&n| n == all),
            Experts::Host | Experts::Paged => on_card.iter().all(|&n| n == 0),
            Experts::Split | Experts::Few => on_card.iter().all(|&n| 0 < n && n < all),
            // A layer the loop visits twice may hold them all.
            Experts::Most => on_card.iter().all(|&n| 0 < n) && on_card.iter().any(|&n| n < all),
        };
        let as_named =
            as_named && (plan.host.nvme_expert_bytes > 0) == (load.experts == Experts::Paged);
        println!(
            "opens load={} experts={:?} on_card={on_card:?} of {all} paged_bytes={} {}",
            load.name,
            load.experts,
            plan.host.nvme_expert_bytes,
            verdict(as_named)
        );
        if !as_named {
            return Err(checks_failed());
        }
        Ok(Body::open_placed_with(
            split, &plan, &inputs, 0, host, lever,
        )?)
    }

    /// `s`'s prompt from position 0, a token a step.
    fn read(m: &mut GpuModel<Body>, s: &GlmSet<'_>) -> Result<Read, GateError> {
        m.reset()?;
        let from = s.tokens.len() - s.result_output()?.len() / s.vocab;
        let mut out = Read {
            taps: Vec::new(),
            betas: vec![Vec::new(); s.regions.cycles],
            logits: Vec::new(),
            last: 0,
            ends: Vec::new(),
            stores: Vec::new(),
            kv: m.body(NAME)?.latent_kv(),
        };
        let mut end = 0;
        let ends: Vec<usize> = unit_widths(&FIRST_UNITS, s.tokens.len())
            .into_iter()
            .map(|w| {
                end += w;
                end
            })
            .collect();
        for (p, id) in s.tokens.iter().enumerate() {
            out.last = m.step(&[*id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            for (walk, beta) in body.step_betas(gpu)?.into_iter().enumerate() {
                out.betas[walk].push(beta);
            }
            if s.positions.contains(&p) {
                out.taps.push(body.step_taps(gpu)?);
            }
            if p >= from {
                out.logits.extend(m.logits()?);
            }
            if ends.contains(&(p + 1)) {
                out.ends.push(m.logits()?);
            }
        }
        let (gpu, _, body) = m.body_parts(NAME)?;
        out.stores = body.store_rows(gpu, s.tokens.len())?;
        Ok(out)
    }

    /// `s`'s prompt from position 0 in [`unit_widths`]'s units, one a call.
    fn read_units(m: &mut GpuModel<Body>, s: &GlmSet<'_>) -> Result<Read, GateError> {
        m.reset()?;
        let mut out = Read {
            taps: Vec::new(),
            betas: vec![Vec::new(); s.regions.cycles],
            logits: Vec::new(),
            last: 0,
            ends: Vec::new(),
            stores: Vec::new(),
            kv: m.body(NAME)?.latent_kv(),
        };
        let mut at = 0;
        for w in unit_widths(&FIRST_UNITS, s.tokens.len()) {
            out.last = feed(m, &s.tokens[at..at + w])?;
            out.ends.push(m.logits()?);
            let held = s.positions.iter().filter(|p| (at..at + w).contains(p));
            let rows: Vec<usize> = held.map(|p| p - at).collect();
            let (gpu, _, body) = m.body_parts(NAME)?;
            let (betas, taps) = body.unit_taps(gpu, at as u32, &rows)?;
            out.taps.extend(taps);
            for (all, unit) in out.betas.iter_mut().zip(betas) {
                all.extend(unit);
            }
            at += w;
        }
        let (gpu, _, body) = m.body_parts(NAME)?;
        out.stores = body.store_rows(gpu, at)?;
        Ok(out)
    }

    /// `s`'s prompt from position 0 in one call, whose walks take [`GROUP`] units: the last id and its
    /// logits, and every row a later step reads.
    fn read_walk(m: &mut GpuModel<Body>, s: &GlmSet<'_>) -> Result<Read, GateError> {
        set_prefill_group(m, GROUP)?;
        m.reset()?;
        let last = feed(m, s.tokens)?;
        let logits = m.logits()?;
        let (gpu, _, body) = m.body_parts(NAME)?;
        Ok(Read {
            taps: Vec::new(),
            betas: Vec::new(),
            logits,
            last,
            ends: Vec::new(),
            stores: body.store_rows(gpu, s.tokens.len())?,
            kv: body.latent_kv(),
        })
    }

    /// The values the rows of a store `name` hold: binary16 ones, but for a latent of another form
    /// behind its row's [`ROPE`] rope values.
    fn wide(name: &str, kv: KvSideFmt, v: &[u16]) -> Result<Vec<f32>, GateError> {
        let half =
            |v: &[u16]| -> Vec<f32> { v.iter().map(|&h| gguf::quant::half_to_f32(h)).collect() };
        if name.ends_with(".index_keys") {
            return Ok(half(v));
        }
        let packed = kv.packed_row_u16s(512).ok_or("a latent of whole blocks")?;
        let mut out = Vec::new();
        for row in v.chunks(ROPE + packed) {
            let (rope, latent) = row.split_at(ROPE);
            out.extend(half(rope));
            out.extend(unpack_latent_512_host(kv, latent).ok_or("a store of whole rows")?);
        }
        Ok(out)
    }

    /// A prompt in units leaves what it leaves a token a step: each dumped row of every visit and walk,
    /// each damp value, each list and pick, the logits after each unit, and every row a later step reads.
    /// The two run other kernels (a GEMM's quantized columns, a step's row), each as far from the
    /// reference as from the other, so what parts them is held to the bands that hold each to the
    /// reference: `own`, the first file's ([`WIDE`]) whatever the file, and [`HQ4`] in that form. Read here, and with the second walk reading the first's rows:
    /// a row 6.4e-2, 7.8e-1; the logits 2.7e-2, 4.4e-1; a store 3.1e-2, 2.6e-1; the picks two, five. A damp
    /// value reads 6.2e-3.
    fn units_are_steps(
        tag: &str,
        (units, steps): (&Read, &Read),
        own: &Bands,
    ) -> Result<bool, GateError> {
        if !tier::run_clause("units_are_steps", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let mut rows = Worst::default();
        let (mut lists, mut picks) = (0, 0);
        for (i, (u, s)) in units.taps.iter().zip(&steps.taps).enumerate() {
            let pairs = u
                .outs
                .iter()
                .zip(&s.outs)
                .chain(u.exits.iter().zip(&s.exits));
            for (k, (a, b)) in pairs.enumerate() {
                rows.add(rel(a, b), || format!("dump {i} row {k}"));
            }
            for (a, b) in u.lists.iter().zip(&s.lists) {
                if let (Some(a), Some(b)) = (a, b) {
                    lists = lists.max(missing(a, b).max(missing(b, a)));
                }
            }
            for (a, b) in u.picks.iter().zip(&s.picks) {
                picks = picks.max(missing(a, b));
            }
        }
        let mut betas = Worst::default();
        for (walk, (a, b)) in units.betas.iter().zip(&steps.betas).enumerate() {
            for (p, (a, b)) in a.iter().zip(b).enumerate() {
                betas.add(f64::from((a - b).abs()), || format!("walk {walk} p{p}"));
            }
        }
        let mut logits = Worst::default();
        for (i, (a, b)) in units.ends.iter().zip(&steps.ends).enumerate() {
            logits.add(rel(a, b), || format!("unit {i}"));
        }
        let mut stores = Worst::default();
        for ((name, a), (_, b)) in units.stores.iter().zip(&steps.stores) {
            let off = rel(&wide(name, units.kv, a)?, &wide(name, steps.kv, b)?);
            stores.add(off, || name.clone());
        }
        let shapes = |r: &Read| {
            let lens: Vec<usize> = r.stores.iter().map(|s| s.1.len()).collect();
            let betas: Vec<usize> = r.betas.iter().map(Vec::len).collect();
            (r.taps.len(), betas, r.ends.len(), lens)
        };
        let whole = shapes(units) == shapes(steps);
        let pass = whole
            && rows.within(own.parted)
            && betas.within(own.beta)
            && logits.within(own.logits)
            && stores.within(own.parted)
            && lists <= own.swaps
            && picks <= own.picks;
        println!(
            "units_are_steps {tag} rows={:.3e} at {} betas={:.3e} at {} logits={:.3e} at {} stores={:.3e} \
             at {} lists_moved={lists} picks_moved={picks} whole={whole} {}",
            rows.value,
            rows.at,
            betas.value,
            betas.at,
            logits.value,
            logits.at,
            stores.value,
            stores.at,
            verdict(pass)
        );
        Ok(pass)
    }

    /// The members of `a` that `b` lacks; both ascending.
    fn missing(a: &[u32], b: &[u32]) -> usize {
        a.iter().filter(|v| b.binary_search(v).is_err()).count()
    }

    /// Per dumped position and visit, whether the model made every choice the reference made there up
    /// to that visit: each routed visit's picks and each full layer's list.
    fn alike(s: &GlmSet<'_>, r: &Read) -> Result<Vec<Vec<bool>>, GateError> {
        let mut out = vec![vec![true; s.regions.slots()]; s.positions.len()];
        for slot in 0..s.regions.slots() {
            let picks = if s.moe_slots.contains(&slot) {
                Some(s.moe(slot)?.0)
            } else {
                None
            };
            let lists = if s.full_slots.contains(&slot) {
                Some(s.top_k(slot)?)
            } else {
                None
            };
            for (i, (row, taps)) in out.iter_mut().zip(&r.taps).enumerate() {
                let before = slot == 0 || row[slot - 1];
                let k = s.experts_per_token;
                let picked = picks
                    .as_ref()
                    .is_none_or(|ids| ids[i * k..][..k] == taps.picks[slot]);
                let listed = lists
                    .as_ref()
                    .is_none_or(|l| taps.lists[slot].as_ref() == Some(&l[i]));
                row[slot] = before && picked && listed;
            }
        }
        Ok(out)
    }

    /// Every visit's row and each walk's committed row at the dumped positions.
    fn rows(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let alike = alike(s, r)?;
        let (mut same, mut parted, mut slots) = (Vec::new(), Worst::default(), Vec::new());
        let mut worst = Worst::default();
        let mut hold =
            |name: String, slot: usize, theirs: Vec<f32>, ours: &dyn Fn(&StepTaps) -> Vec<f32>| {
                let mut own = Worst::default();
                for (i, (want, taps)) in theirs.chunks(s.hidden).zip(&r.taps).enumerate() {
                    let (e, p) = (rel(&ours(taps), want), s.positions[i]);
                    own.add(e, || format!("p{p}"));
                    let at = || format!("{name} p{p}");
                    if alike[i][slot] {
                        same.push(e);
                        worst.add(e, at);
                    } else {
                        parted.add(e, at);
                    }
                }
                slots.push(format!("{name}={:.2e}@{}", own.value, own.at));
            };
        for slot in 0..s.regions.slots() {
            hold(format!("l_out-{slot}"), slot, s.l_out(slot)?, &|t| {
                t.outs[slot].clone()
            });
        }
        for walk in 0..s.regions.cycles {
            let last = s.regions.prelude + (walk + 1) * s.regions.body - 1;
            hold(
                format!("loop_exit-{walk}"),
                last,
                s.loop_exit(walk)?,
                &|t| t.exits[walk].clone(),
            );
        }
        same.sort_by(f64::total_cmp);
        let median = same.get(same.len() / 2).copied().unwrap_or(f64::NAN);
        let pass = worst.within(bands.row) && (parted.at.is_empty() || parted.within(bands.parted));
        println!("rows {tag} {}", slots.join(" "));
        println!(
            "rows {tag} alike={} median={median:.3e} worst={:.3e} at {} band={:.1e}; parted \
             worst={:.3e} at {} band={:.1e} {}",
            same.len(),
            worst.value,
            worst.at,
            bands.row,
            parted.value,
            parted.at,
            bands.parted,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Each walk's damp value at every position: the largest distance, and the mean one, which a
    /// position whose choices parted does not carry.
    fn betas(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let (mut worst, mut means, mut pass) = (Worst::default(), Vec::new(), true);
        for (walk, ours) in r.betas.iter().enumerate() {
            let theirs = s.loop_beta(walk)?;
            let mut sum = 0.0;
            for (p, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                let e = f64::from((a - b).abs());
                sum += e;
                worst.add(e, || format!("walk {walk} p{p}"));
            }
            let mean = sum / theirs.len() as f64;
            pass &= ours.len() == theirs.len() && mean <= bands.beta_mean;
            means.push(format!("{mean:.2e}"));
        }
        pass &= worst.within(bands.beta);
        println!(
            "loop_beta {tag} mean={means:?} band={:.1e} worst={:.3e} at {} band={:.1e} {}",
            bands.beta_mean,
            worst.value,
            worst.at,
            bands.beta,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Every full layer's list at the dumped positions: the reference's exactly where nothing was
    /// left out or its cut fell in a clear gap.
    fn lists(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let (mut exact, mut wrong, mut edges, mut ties) = (0, Vec::new(), Vec::new(), 0);
        let mut cut = 0;
        for &slot in &s.full_slots {
            let (theirs, gaps) = (s.top_k(slot)?, s.margin(slot)?);
            for (((want, gap), taps), p) in theirs.iter().zip(gaps).zip(&r.taps).zip(&s.positions) {
                let ours = taps.lists[slot]
                    .as_ref()
                    .ok_or_else(|| format!("{NAME}: visit {slot} ran no indexer"))?;
                let moved = missing(want, ours).max(missing(ours, want));
                if gap == 0.0 {
                    ties += 1;
                } else if gap < 0.0 || gap >= CLEAR_GAP {
                    exact += 1;
                    cut += usize::from(gap > 0.0);
                    if moved > 0 {
                        wrong.push(format!("l{slot} p{p} gap {gap:.2e}: {moved} rows"));
                    }
                } else {
                    edges.push((moved, gap, slot, *p));
                }
            }
        }
        edges.sort_by_key(|e| std::cmp::Reverse(e.0));
        let moved = edges.first().map_or(0, |e| e.0);
        // A set with a position past the selection holds a real cut to the exact list, or says nothing of it.
        let cuts = s.positions.iter().any(|&p| p >= s.index_topk);
        let pass = wrong.is_empty()
            && exact + edges.len() > 0
            && (cut > 0 || !cuts)
            && moved <= bands.swaps;
        println!(
            "lists {tag} exact={}/{exact} (cut in a clear gap {cut}) edges={} most_moved={moved} (cap {}) ties={ties} \
             clear_gap={CLEAR_GAP:.1e} {}",
            exact - wrong.len(),
            edges.len(),
            bands.swaps,
            verdict(pass)
        );
        for w in wrong.iter().take(6) {
            println!("lists {tag} not the reference's: {w}");
        }
        for (moved, gap, slot, p) in edges.iter().filter(|e| e.0 > 0).take(6) {
            println!("lists {tag} edge l{slot} p{p} gap {gap:.2e}: {moved} rows");
        }
        Ok(pass)
    }

    /// Every routed visit's picks at the dumped positions, as sets.
    fn picks(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let (mut rows, mut parted, mut worst) = (0, 0, Worst::default());
        for &slot in &s.moe_slots {
            let (ids, _) = s.moe(slot)?;
            for ((want, taps), p) in ids
                .chunks(s.experts_per_token)
                .zip(&r.taps)
                .zip(&s.positions)
            {
                let moved = missing(want, &taps.picks[slot]);
                rows += 1;
                parted += usize::from(moved > 0);
                worst.add(moved as f64, || format!("slot {slot} p{p}"));
            }
        }
        let pass = worst.within(bands.picks as f64);
        println!(
            "picks {tag} rows={rows} parted={parted} most={} at {} cap={} {}",
            worst.value,
            worst.at,
            bands.picks,
            verdict(pass)
        );
        Ok(pass)
    }

    /// The last positions' logits, and how far they move the reference's top-two gap: what a greedy
    /// step may turn on.
    fn logits(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let theirs = s.result_output()?;
        let (mut worst, mut shift) = (Worst::default(), Worst::default());
        for (i, (want, ours)) in theirs
            .chunks(s.vocab)
            .zip(r.logits.chunks(s.vocab))
            .enumerate()
        {
            worst.add(rel(ours, want), || format!("row {i}"));
            let mut ids: Vec<usize> = (0..want.len()).collect();
            ids.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
            let gap = |v: &[f32]| f64::from(v[ids[0]] - v[ids[1]]);
            shift.add((gap(ours) - gap(want)).abs(), || format!("row {i}"));
        }
        let pass = r.logits.len() == theirs.len()
            && worst.within(bands.logits)
            && bands.gap.is_none_or(|gap| shift.within(gap));
        println!(
            "logits {tag} worst={:.3e} at {} band={:.1e}; top-two gap moved {:.3e} at {} \
             band={:.1e} {}",
            worst.value,
            worst.at,
            bands.logits,
            shift.value,
            shift.at,
            bands.gap.unwrap_or(f64::INFINITY),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The greedy ids, each step fed the reference's token before it. A step whose reference margin is
    /// over [`GAP_FLOOR`] is the reference's id, and the set must hold such a step.
    fn greedy(
        tag: &str,
        m: &mut GpuModel<Body>,
        s: &GlmSet<'_>,
        last: u32,
    ) -> Result<bool, GateError> {
        let table = s.greedy()?;
        let mut ours = vec![last];
        for id in &table.ids[..table.ids.len() - 1] {
            ours.push(m.step(&[*id])?);
        }
        let clear = table.margins.iter().filter(|m| **m >= GAP_FLOOR).count();
        let row = GreedyRow {
            id: 0,
            n_tokens: s.tokens.len(),
            argmax: table.ids[0],
            top5: Vec::new(),
            gen_ids: table.ids,
            gen_margins: table.margins,
        };
        let theirs = row.gen_ids.clone();
        let report = compare_forced(&[ours.clone()], &[row], GAP_FLOOR);
        let pass = report.disagree_ge_floor == 0 && report.positions == theirs.len() && clear > 0;
        println!(
            "greedy {tag} ours={ours:?} reference={theirs:?} disagree={} of {}, {} of the {clear} at a \
             margin over {GAP_FLOOR} {}",
            report.disagree.len(),
            report.positions,
            report.disagree_ge_floor,
            verdict(pass)
        );
        Ok(pass)
    }

    /// The captured chain's ids and logits are the eager chain's, bit for bit, each from a reset.
    fn graph_is_eager(
        tag: &str,
        m: &mut GpuModel<Body>,
        prompt: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause("graph_is_eager", Tag::SelfConsistency)? {
            return Ok(true);
        }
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

    /// One program wherever its experts lie: the wide file's last logits agree between the card, the
    /// host and the split of both to the two legs' own rounding, and the released mix's are the same
    /// bits whether the host holds an expert or reads it through the NVMe tier.
    fn legs_agree(shorts: &[(&str, Vec<f32>)]) -> Result<bool, GateError> {
        if !tier::run_clause("legs_agree", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let of = |name: &str| {
            shorts
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| v.as_slice())
                .ok_or_else(|| GateError::from(format!("{NAME}: no load {name} ran {SHORT}")))
        };
        let card = of("card")?;
        let (host, split) = (rel(of("host")?, card), rel(of("split")?, card));
        let paged = bits_equal(of("mix-paged")?, of("mix-host")?);
        let pass = host <= LEGS_BAND && split <= LEGS_BAND && paged;
        println!(
            "legs_agree host={host:.3e} split={split:.3e} of the card's, band={LEGS_BAND:.1e}; \
             paged_is_host={paged} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    /// What visit `k`'s experts added to its row.
    fn expert_sum(t: &StepTaps, k: usize) -> Vec<f32> {
        t.outs[k]
            .iter()
            .zip(&t.ins[k])
            .map(|(o, i)| o - i)
            .collect()
    }

    /// A file's split load against its host load, visit by visit over the steps and the units: each routed
    /// visit's expert sum at the dumped positions that picked alike in both. The sum is the row a visit
    /// leaves less the row its block read, so what the trunk's rounding moved before the visit reaches it
    /// only through the block's input. A loop layer's two visits read one row of the slot map, so the
    /// clause holds only a prompt whose picks lie on both sides in every visit, and a map whose loop
    /// layers' rows are not the other layers'.
    fn visits_agree(
        load: &str,
        m: &mut GpuModel<Body>,
        split: &[Read; 2],
        host: &[Read; 2],
    ) -> Result<bool, GateError> {
        if !tier::run_clause("visits_agree", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let (_, _, body) = m.body_parts(NAME)?;
        let visits = body.visits().to_vec();
        let map = body.hybrid().slots();
        let on_card = |l: usize, id: u32| matches!(map.slot(l, id), Some(Slot::Card(_)));
        let mut pass = true;
        for (walked, a, b) in [
            ("steps", &split[0], &host[0]),
            ("units", &split[1], &host[1]),
        ] {
            let mut sides = vec![[0usize; 2]; visits.len()];
            let (mut worst, mut parted) = (vec![Worst::default(); visits.len()], 0);
            for (i, (a, b)) in a.taps.iter().zip(&b.taps).enumerate() {
                for (k, v) in visits.iter().enumerate() {
                    for id in &a.picks[k] {
                        sides[k][usize::from(on_card(v.layer as usize, *id))] += 1;
                    }
                    if a.picks[k].is_empty() {
                        continue;
                    }
                    if a.picks[k] == b.picks[k] {
                        worst[k].add(rel(&expert_sum(a, k), &expert_sum(b, k)), || format!("{i}"));
                    } else {
                        parted += 1;
                    }
                }
            }
            let routed: Vec<usize> = (0..visits.len()).filter(|&k| sides[k] != [0, 0]).collect();
            let sums: Vec<String> = routed
                .iter()
                .map(|&k| format!("{:.2e}@{}", worst[k].value, worst[k].at))
                .collect();
            let one = !routed.is_empty()
                && routed.iter().all(|&k| !sides[k].contains(&0))
                && routed.iter().all(|&k| worst[k].within(VISIT_SUM_BAND))
                && a.taps.len() == b.taps.len();
            println!(
                "visits_agree load={load} {walked} sums={sums:?} band={VISIT_SUM_BAND:.1e} parted={parted} \
                 [host, card] picks={sides:?} {}",
                verdict(one)
            );
            pass &= one;
        }
        let rows: Vec<Option<&[u32]>> = visits.iter().map(|v| map.row(v.layer as usize)).collect();
        let second = visits.iter().zip(&rows).filter(|(v, _)| v.pass > 0);
        let own = second.clone().count() > 0
            && second.into_iter().all(|(v, row)| {
                let others = visits
                    .iter()
                    .zip(&rows)
                    .filter(|(o, r)| o.layer != v.layer && r.is_some());
                others.filter(|(o, _)| o.pass == 0).any(|(_, r)| r != row)
            });
        println!(
            "visits_agree load={load} the loop layers' map rows are their own {}",
            verdict(own)
        );
        Ok(pass && own)
    }

    /// Where two reads of one prompt part, by the first value whose bits do; `None` where none does.
    fn parted(a: &Read, b: &Read) -> Option<String> {
        fn floats<'r>(
            what: &str,
            a: impl IntoIterator<Item = &'r Vec<f32>>,
            b: impl IntoIterator<Item = &'r Vec<f32>>,
        ) -> Option<String> {
            let (a, b): (Vec<_>, Vec<_>) = (a.into_iter().collect(), b.into_iter().collect());
            if a.len() != b.len() {
                return Some(format!("{what}: {} of them and {}", a.len(), b.len()));
            }
            let at = a.iter().zip(&b).position(|(a, b)| !bits_equal(a, b))?;
            Some(format!("{what} {at}"))
        }
        let one = |(i, (a, b)): (usize, (&StepTaps, &StepTaps))| {
            let ids = (a.picks != b.picks)
                .then_some("picks")
                .or_else(|| (a.lists != b.lists).then_some("lists"))
                .map(str::to_owned);
            floats("the row of visit", &a.outs, &b.outs)
                .or_else(|| floats("the block's input of visit", &a.ins, &b.ins))
                .or_else(|| floats("the committed row of walk", &a.exits, &b.exits))
                .or_else(|| floats("the damp values", [&a.betas], [&b.betas]))
                .or(ids)
                .map(|at| format!("tap {i}: {at}"))
        };
        (a.taps.len() != b.taps.len())
            .then(|| "the taps' count".to_string())
            .or_else(|| a.taps.iter().zip(&b.taps).enumerate().find_map(one))
            .or_else(|| floats("the damp values of walk", &a.betas, &b.betas))
            .or_else(|| floats("the last logits", [&a.logits], [&b.logits]))
            .or_else(|| floats("the logits after unit", &a.ends, &b.ends))
            .or_else(|| (a.stores != b.stores).then(|| "a store's rows".into()))
            .or_else(|| (a.last != b.last).then(|| "the last id".into()))
    }

    /// The published types' file and the same model in llama.cpp's form, loaded alike and fed the same
    /// prompts by steps and by units: every bit the reads hold is the same. The second file keeps an
    /// index head's roped values first, names and stores the damp gates its own way and holds no
    /// next-token layer, so a load that misses one of them parts here.
    fn forms_agree([ours, theirs]: [&Path; 2]) -> Result<bool, GateError> {
        if !tier::run_clause("forms_agree", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let arch = |p: &Path| -> Result<Option<String>, GateError> {
            Ok(Split::open(p)?.architecture().map(str::to_owned))
        };
        let words = (arch(ours)?, arch(theirs)?);
        let mut pass =
            words.0.as_deref() == Some(ARCH) && words.1.as_deref() == Some(ARCH_LLAMA_CPP);
        println!("forms_agree words={words:?} {}", verdict(pass));
        for (name, experts, top_k, set) in FORMS {
            let man = RefManifest::open(&tier::fixture_set("reference", &TF, set)?, &TF)?;
            let s = GlmSet::read(&man)?;
            let reads = |path, file| -> Result<[Read; 2], GateError> {
                let load = Load {
                    name,
                    file,
                    experts,
                    top_k,
                    kv: KvSideFmt::F16,
                    sets: &[],
                };
                let mut m = open(path, &load)?;
                Ok([read(&mut m, &s)?, read_units(&mut m, &s)?])
            };
            let (a, b) = (
                reads(ours, File::Published)?,
                reads(theirs, File::LlamaCpp)?,
            );
            let at = [parted(&a[0], &b[0]), parted(&a[1], &b[1])];
            // The shortest list of the last position: under the prompt's length, it is a cut.
            let shortest = a[0].taps.last().and_then(|t| {
                let lists = t.lists.iter().flatten();
                lists.map(Vec::len).min()
            });
            let cuts = top_k.is_none_or(|k| shortest == Some(k) && s.tokens.len() > k);
            let one = at == [None, None] && cuts;
            println!(
                "forms_agree load={name} set={set} taps={} list={shortest:?} of {} parted=[steps, units]={at:?} {}",
                a[0].taps.len(),
                s.tokens.len(),
                verdict(one)
            );
            pass &= one;
        }
        Ok(pass)
    }

    /// What a load read of a prompt by steps, by units and in a walk of several; its rooms' (card, host) bytes
    /// at the first position and after all three; and the visits that read a copy, before the walk and in it.
    type OverRooms = ([Read; 3], [(usize, usize); 2], [u64; 2]);

    /// The cache rows' pages on the host read as those on the card do: the first file's card load fed the
    /// longest prompt by steps, by units and in a walk of several units, over rooms of each kind, reads the
    /// same bits. The rooms hold what the prompt reached and no more: over the card's, none on the host; over
    /// the host's, the index keys and the rings alone on the card, and the units read their rows from a copy
    /// there. Mutants: the host's word not passed to the rooms, a room left at the first position a prompt
    /// fits, every room fitted to its context at the load, a unit's own rows left out of the copy, a second
    /// walk's copy left at the positions of the walk's first unit, and the copy kept from one visit to the
    /// next.
    fn rooms_read_alike(path: &Path) -> Result<bool, GateError> {
        if !tier::run_clause("rooms_read_alike", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let man = RefManifest::open(&tier::fixture_set("reference", &TF, LONG)?, &TF)?;
        let s = GlmSet::read(&man)?;
        let over = |kv_host| -> Result<OverRooms, GateError> {
            let load = Load {
                name: "rooms",
                file: File::Wide,
                experts: Experts::Card,
                top_k: None,
                kv: KvSideFmt::F16,
                sets: &[],
            };
            let mut m = open_backed(path, &load, (Some(GROUP), kv_host))?;
            m.step(&s.tokens[..1])?;
            let first = m.body(NAME)?.room_mapped();
            let (steps, units) = (read(&mut m, &s)?, read_units(&mut m, &s)?);
            let alone = m.body(NAME)?.staged_visits();
            let reads = [steps, units, read_walk(&mut m, &s)?];
            let body = m.body(NAME)?;
            let copies = [alone, body.staged_visits() - alone];
            Ok((reads, [first, body.room_mapped()], copies))
        };
        let (card, on_card, no_copies) = over(KvHost::Off)?;
        let (host, on_host, copies) = over(KvHost::All)?;
        let at = [0, 1, 2].map(|i| parted(&card[i], &host[i]));
        let [c, h] = [on_card, on_host].map(|m| m.map(|(card, host)| card + host));
        let grown = c[0] < c[1] && h[0] < h[1];
        let placed = on_card.iter().all(|m| m.1 == 0)
            && on_host.iter().all(|&(card, host)| 0 < card && card < host);
        let copied = no_copies == [0, 0] && copies.iter().all(|&n| n > 0);
        let pass = at == [None, None, None] && grown && placed && copied;
        println!(
            "rooms_read_alike ids={} parted=[steps, units, walk]={at:?} (card, host) bytes at 1 and at the end: \
             off={on_card:?} all={on_host:?} visits read from a copy: {no_copies:?} {copies:?} {}",
            s.tokens.len(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The block matrices of the file at `path` the collector feeds: all of the trunk's but [`UNFED`].
    fn fed_names(path: &Path, layers: usize) -> Result<BTreeSet<String>, GateError> {
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let fed = |t: &gguf::TensorInfo| {
            let block = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
            let trunk = block.is_some_and(|(l, stem)| {
                l.parse::<usize>().is_ok_and(|l| l < layers) && !UNFED.contains(&stem)
            });
            trunk && t.dims.get(1).is_some_and(|&rows| rows > 1)
        };
        let names = split.iter_tensors().filter(|(_, t)| fed(t));
        Ok(names.map(|(_, t)| t.name.clone()).collect())
    }

    /// One row's picks of every visit added to its layer's counts.
    fn count_picks(counts: &mut [Vec<u32>], visits: &[Visit], picks: &[Vec<u32>]) {
        for (v, ids) in visits.iter().zip(picks) {
            for e in ids {
                counts[v.layer as usize][*e as usize] += 1;
            }
        }
    }

    /// The importance collector over `prompt` on the load of `path`: its file names the weights
    /// [`fed_names`] lists, each dense weight counts a row and each expert its picks at every visit of its
    /// layer, so a looped layer's two visits are one entry, and the last layer's gate sums are the squares of
    /// the rows it was handed. Then the same prompt in units: the same entries, each expert's count its picks
    /// over the units' own rows, and each weight's sums the steps' within [`UNIT_SUM_BAND`].
    fn collector_counts_each_visit(
        m: &mut GpuModel<Body>,
        path: &Path,
        prompt: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause("collector_counts_each_visit", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let collector = collect::attach(m)?;
        m.reset()?;
        let visits = m.body(NAME)?.visits().to_vec();
        let layers = m.layers().len();
        let last = layers - 1;
        let mut picks = vec![vec![0u32; N_EXPERT]; layers];
        let mut sums: Vec<f64> = Vec::new();
        for id in prompt {
            m.step(&[*id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let taps = body.step_taps(gpu)?;
            count_picks(&mut picks, &visits, &taps.picks);
            let row = body
                .hybrid()
                .boundary()
                .normed()
                .to_host_vec(gpu.stream())?;
            sums.resize(N_EXPERT * row.len(), 0.0);
            for e in taps.picks.last().into_iter().flatten() {
                for (acc, x) in sums[*e as usize * row.len()..].iter_mut().zip(&row) {
                    *acc += f64::from(*x) * f64::from(*x);
                }
            }
        }
        let entries = collected(collector, (NAME, SHORT), prompt)?;
        collector.reset();
        m.reset()?;
        let (mut unit_picks, mut at) = (vec![vec![0u32; N_EXPERT]; layers], 0);
        for w in unit_widths(&FIRST_UNITS, prompt.len()) {
            feed(m, &prompt[at..at + w])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let every: Vec<usize> = (0..w).collect();
            let (_, taps) = body.unit_taps(gpu, at as u32, &every)?;
            for row in &taps {
                count_picks(&mut unit_picks, &visits, &row.picks);
            }
            at += w;
        }
        let in_units = collected(collector, (NAME, SHORT), prompt)?;

        let named: BTreeSet<String> = entries.iter().map(|e| e.0.clone()).collect();
        let fed = fed_names(path, layers)?;
        let unlike: Vec<&String> = named.symmetric_difference(&fed).collect();
        // The indexer runs on a layer's first visit alone.
        let rows = |name: &str, l: usize| {
            let walks = visits.iter().filter(|v| v.layer as usize == l).count();
            if name.contains(".indexer.") { 1 } else { walks }
        };
        let wrong = miscounted(&entries, rows, prompt.len(), &picks)?;
        let gate = &names::routed_stacks(last)[0];
        let held = entries.iter().find(|e| e.0 == *gate);
        let off = held.map_or(f64::INFINITY, |(_, _, _, held, _)| {
            held.iter()
                .zip(&sums)
                .map(|(a, b)| (f64::from(*a) - b).abs() / b.max(1e-12))
                .fold(0.0, f64::max)
        });
        let uncounted = miscounted(&in_units, rows, prompt.len(), &unit_picks)?;
        let (mut units, mut unfed) = (Worst::default(), Vec::new());
        for (name, _, _, sums, _) in &entries {
            match in_units.iter().find(|e| e.0 == *name) {
                Some(own) => units.add(rel(&own.3, sums), || name.clone()),
                None => unfed.push(name),
            }
        }
        let as_steps = in_units.len() == entries.len()
            && unfed.is_empty()
            && uncounted.is_empty()
            && units.within(UNIT_SUM_BAND);
        let pass = unlike.is_empty() && wrong.is_empty() && off <= SUM_BAND && as_steps;
        println!(
            "collector_counts_each_visit entries={} of the file's {} unlike={unlike:?} miscounted={wrong:?} \
             last gate's sums off by {off:.2e} (band {SUM_BAND:.0e}); in units entries={} \
             unfed={unfed:?} miscounted={uncounted:?} sums off by {:.2e} at {} (band {UNIT_SUM_BAND:.0e}) {}",
            named.len(),
            fed.len(),
            in_units.len(),
            units.value,
            units.at,
            verdict(pass)
        );
        Ok(pass)
    }

    /// A model cut back by [`CUT`] positions and fed the same ids again reads the logits it read
    /// before, and a cut past what the ring keeps is refused. The ids
    /// after the cut read in a unit of their own what they read at the end of a longer one.
    fn cut_keeps_the_ring(m: &mut GpuModel<Body>, prompt: &[u32]) -> Result<bool, GateError> {
        if !tier::run_clause("cut_keeps_the_ring", Tag::SelfConsistency)? {
            return Ok(true);
        }
        m.reset()?;
        m.step(prompt)?;
        let (want, end) = (m.logits()?, m.pos());
        let at = end - CUT as u32;
        let keeps = m.body(NAME)?.kept(at, end).at;
        m.rollback(at)?;
        m.step(&prompt[at as usize..])?;
        let same = bits_equal(&want, &m.logits()?);
        // The same prompt in one call of units, cut back and its end fed again as a unit of its own.
        m.reset()?;
        feed(m, prompt)?;
        let in_units = m.logits()?;
        m.rollback(at)?;
        feed(m, &prompt[at as usize..])?;
        let again = bits_equal(&m.logits()?, &in_units);
        let units = rel(&in_units, &want);
        let deep = m.body(NAME)?.kept(1, end).at;
        let refused = m.rollback(1).is_err();
        let fed = units <= WIDE.logits && again;
        let pass = keeps == at && same && fed && deep == 0 && refused;
        println!(
            "cut_keeps_the_ring end={end} at={at} keepable={keeps} same_bits={same} in_units={units:.3e} \
             band={:.1e} again_same_bits={again} to_1={deep} refused={refused} {}",
            WIDE.logits,
            verdict(pass)
        );
        m.reset()?;
        Ok(pass)
    }

    /// A cut deeper than the ring's reach goes back to the point a prompt call took where its tail
    /// ([`CHECKPOINT_TAIL`]) starts, whose ring rows a later call wrote over: the ids after it read there what they read on a
    /// model that never went past it.
    fn cut_restores_a_checkpoint(
        m: &mut GpuModel<Body>,
        prompt: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause("cut_restores_a_checkpoint", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let (first, rest) = prompt.split_at(2 * T_MAX + T_MAX / 2);
        let point = first.len() - CHECKPOINT_TAIL as usize;
        let next = &prompt[point..point + CUT];
        m.reset()?;
        feed(m, &prompt[..point])?;
        feed(m, next)?;
        let want = m.logits()?;
        m.reset()?;
        prompt_marked(m, first, feed)?;
        prompt_marked(m, rest, feed)?;
        let kept = m.body(NAME)?.kept(first.len() as u32 - 1, m.pos());
        let past = kept.past(prompt.len() as u32);
        m.rollback(kept.at)?;
        feed(m, next)?;
        let same = bits_equal(&want, &m.logits()?);
        // Past the restored point the ring is the new branch's: a cut to where the model stands takes
        // nothing back, one a row past the point goes by position, and the row below it is gone.
        let stands = m.cut_checkpointed(m.pos());
        let near = m.body(NAME)?.kept(kept.at + 1, m.pos()).at;
        let by_position = near == kept.at + 1 && {
            m.rollback(near)?;
            feed(m, &next[1..])?;
            bits_equal(&want, &m.logits()?)
        };
        let below = m.body(NAME)?.kept(kept.at - 1, m.pos()).at;
        let branch = stands.is_ok() && by_position && below < kept.at - 1;
        let pass = kept.at as usize == point && past.is_some() && same && branch;
        println!(
            "cut_restores_a_checkpoint asked={} of {} kept={} ({:?}) past={past:?} same_bits={same} \
             stands={stands:?} by_position={by_position} below={below} {}",
            kept.asked,
            kept.held,
            kept.at,
            kept.why,
            verdict(pass)
        );
        m.reset()?;
        Ok(pass)
    }

    /// Where a sequence stands when it is saved.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Stands {
        /// At its prompt's end.
        Fed,
        /// Behind a cut the ring takes by position.
        CutBack,
        /// Behind a cut to the first message's point, whose ring rows wait for the next launch.
        AtPoint,
    }

    /// The next prompt call of `m`, of `n` ids, opens a user's message at each of `starts`.
    fn told(m: &mut GpuModel<Body>, starts: &[usize], n: usize) -> Result<(), GateError> {
        let starts = starts
            .iter()
            .map(|&p| u32::try_from(p))
            .collect::<Result<Vec<_>, _>>()?;
        let call = (m.pos(), u32::try_from(n)?);
        m.body_parts(NAME)?.2.turns_of(&starts, call);
        Ok(())
    }

    /// `m` fed `ids` from position 0, the messages told, and left as `how` says: its position, and the id a step
    /// takes there.
    fn stand(m: &mut GpuModel<Body>, ids: &[u32], how: Stands) -> Result<(u32, u32), GateError> {
        m.reset()?;
        told(m, &MESSAGES, ids.len())?;
        let last = prompt_marked(m, ids, feed)?;
        let to = match how {
            Stands::Fed => return Ok((m.pos(), last)),
            Stands::CutBack => ids.len() - CUT,
            Stands::AtPoint => MESSAGES[0] + 1,
        };
        let at = m.body(NAME)?.kept(u32::try_from(to)?, m.pos()).at;
        m.rollback(at)?;
        Ok((at, ids[at as usize]))
    }

    /// A prompt call.
    type Call = fn(&mut GpuModel<Body>, &[u32]) -> Result<u32, GpuError>;

    /// The call of a load with no residency machine.
    fn marked(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<u32, GpuError> {
        prompt_marked(m, ids, feed)
    }

    /// Another prompt as long as `ids`, fed by `call`, and its steps over every store of `m`.
    fn another(m: &mut GpuModel<Body>, ids: &[u32], call: Call) -> Result<(), GateError> {
        let other: Vec<u32> = ids.iter().rev().copied().collect();
        m.reset()?;
        told(m, &[], other.len())?;
        let last = call(m, &other)?;
        steps_on(m, last).map(drop)
    }

    /// [`AFTER`] greedy steps, `last` the first one's id: the last id, each step's logits, and every row a later
    /// step reads.
    fn steps_on(m: &mut GpuModel<Body>, mut last: u32) -> Result<Read, GateError> {
        let mut ends = Vec::new();
        for _ in 0..AFTER {
            last = m.step(&[last])?;
            ends.push(m.logits()?);
        }
        let at = m.pos() as usize;
        let (gpu, _, body) = m.body_parts(NAME)?;
        Ok(Read {
            taps: Vec::new(),
            betas: Vec::new(),
            logits: Vec::new(),
            last,
            ends,
            stores: body.store_rows(gpu, at)?,
            kv: body.latent_kv(),
        })
    }

    /// The saved sequence of `m` in its byte form.
    fn saved_bytes(m: &mut GpuModel<Body>) -> Result<Vec<u8>, GateError> {
        let mut bytes = Vec::new();
        let mut w = Put::new(&mut bytes);
        seq_put(m, &mut w)?;
        w.flush()?;
        Ok(bytes)
    }

    /// Every buffer that a call, a step, a save and a put-back make once made on `m`, so that a squeeze behind it
    /// leaves the card's pages to the stores alone.
    fn warmed(m: &mut GpuModel<Body>, ids: &[u32], call: Call) -> Result<(), GateError> {
        m.reset()?;
        told(m, &MESSAGES, ids.len())?;
        let next = call(m, ids)?;
        let (held, bytes) = (seq_save(m)?, saved_bytes(m)?);
        another(m, ids, call)?;
        seq_resume(m, &held)?;
        steps_on(m, next)?;
        seq_restore(m, &mut Take::new(&mut bytes.as_slice()))?;
        steps_on(m, next).map(drop)
    }

    /// What the plan says of a load's stores.
    struct Stored {
        /// Where the cache rows' pages go.
        word: KvHost,
        /// The values of an index key's row, by which its store is told from the cache rows'.
        key: usize,
        /// What the plan's rule counts for a state.
        most: SeqBytes,
    }

    /// The bytes a store backs on the card and on the host.
    type Sides = (usize, usize);

    impl Stored {
        /// The sides of every layer's cache rows, a looped layer's ring with them, and of the index keys together.
        fn sides(&self, body: &Body) -> (Vec<Sides>, Sides) {
            let (mut rows, mut keys) = (Vec::new(), (0, 0));
            body.each_room(&mut |r| {
                let (card, host) = r.mapped();
                if r.cols() == self.key {
                    keys = (keys.0 + card, keys.1 + host);
                } else {
                    rows.push((card, host));
                }
            });
            (rows, keys)
        }

        /// Whether the stores lie where the plan's word puts them, and their sides. The keys are read whole and are
        /// the card's under every word.
        ///
        /// PIN(2026-12-27): under `all` no store lies on both sides. A ring is rows of its layer's cache tensor, one
        /// room of one backing, so its page is the host's with them, and the card bytes of such a load are its keys':
        /// 6,291,456 B, a page of 2 MiB for each of the three indexers [derived]. A store on both sides is what
        /// `spill` leaves: with `across`, a state whose rows lie on every page its stores back, at least one is.
        fn lies(&self, body: &Body, across: bool) -> (bool, (Vec<Sides>, Sides)) {
            let (rows, keys) = self.sides(body);
            let on_both = |&(card, host): &Sides| card > 0 && host > 0;
            let placed = match self.word {
                KvHost::Off => rows.iter().all(|&(card, host)| card > 0 && host == 0),
                KvHost::All => rows.iter().all(|&(card, host)| card == 0 && host > 0),
                KvHost::Spill | KvHost::Experts => !across || rows.iter().any(on_both),
            };
            (placed && keys.0 > 0 && keys.1 == 0, (rows, keys))
        }

        /// `m`'s stores with no page left. A reset keeps the pages its sequence reached; the next one, behind a
        /// sequence that reached none, gives them back. Where the pages spill, the card is then held full, by
        /// buffers that `card` keeps, but for [`SPILL_PAGES`] pages past what a spill leaves free: the card's
        /// margin, and the pages the index keys may still take.
        fn emptied(
            &self,
            m: &mut GpuModel<Body>,
            card: &mut Vec<DeviceBuffer<u32>>,
        ) -> Result<(), GateError> {
            m.reset()?;
            m.reset()?;
            if self.word != KvHost::Spill {
                return Ok(());
            }
            let mut keys = 0;
            m.body(NAME)?.each_room(&mut |r| {
                if r.cols() == self.key {
                    keys += r.unbacked_within(CTX as usize);
                }
            });
            let (gpu, margin) = (m.gpu(), gate_card::room()?.margin());
            gpu.settle_frees()?;
            let (page, found) = (gpu.allocation_granularity()?, gpu.mem_info()?.0);
            let kept = usize::try_from(margin + keys)?.div_ceil(page);
            card.extend(squeeze_but(gpu, kept + SPILL_PAGES)?);
            println!(
                "the card of a load whose pages spill: {found} B free, held to {}: {margin} of margin, {keys} for the \
                 index keys and {SPILL_PAGES} pages of {page} for the cache rows",
                gpu.mem_info()?.0
            );
            Ok(())
        }
    }

    /// Clause `a_state_put_back_is_the_sequence`. All of `ids` are the longest prompt, whose rows lie on every page
    /// its stores back.
    fn a_state_put_back_is_the_sequence(
        load: &str,
        m: &mut GpuModel<Body>,
        ids: &[u32],
        stored: &Stored,
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_state_put_back_is_the_sequence";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let (mut ok, mut card) = (true, Vec::new());
        stored.emptied(m, &mut card)?;
        for (n, how, stands) in [
            (SAVED, Stands::Fed, SAVED),
            (SAVED, Stands::CutBack, SAVED - CUT),
            (SAVED, Stands::AtPoint, MESSAGES[0]),
            (ids.len(), Stands::Fed, ids.len()),
        ] {
            let across = n == ids.len();
            let ids = &ids[..n];
            let (at, next) = stand(m, ids, how)?;
            let want = steps_on(m, next)?;
            stand(m, ids, how)?;
            let (lies, (rows, keys)) = stored.lies(m.body(NAME)?, across);
            ok &= lies;
            let counted = seq_save_bytes(m)?;
            let held = seq_save(m)?;
            let bytes = saved_bytes(m)?;
            let most = stored.most.at(at as usize);
            let sized = at as usize == stands
                && held.positions() == at
                && held.bytes() as u64 == counted
                && counted <= most;
            ok &= sized;
            println!(
                "{CLAUSE} load={load} {how:?} of {n}: at {at}, points {:?}, (card, host) bytes of the cache rows \
                 {rows:?} and of the keys {keys:?}, {} B held, {counted} counted, at most {most} by the plan's rule, \
                 {} B written {}",
                held.points(),
                held.bytes(),
                bytes.len(),
                verdict(sized && lies)
            );
            for way in ["left in the stores", "held", "read back"] {
                match way {
                    "held" => {
                        another(m, ids, marked)?;
                        seq_resume(m, &held)?;
                    }
                    "read back" => {
                        another(m, ids, marked)?;
                        stored.emptied(m, &mut card)?;
                        seq_restore(m, &mut Take::new(&mut bytes.as_slice()))?;
                    }
                    _ => {}
                }
                let back = m.pos();
                let (lies, (rows, _)) = stored.lies(m.body(NAME)?, across);
                // The rings hold the window of the position put back and of none below it.
                let below = m.body(NAME)?.kept(at - 1, back).at;
                let sound = way == "left in the stores" || below < at - 1;
                let parts = parted(&steps_on(m, next)?, &want);
                let good = back == at && lies && sound && parts.is_none();
                ok &= good;
                println!(
                    "{CLAUSE} load={load} {how:?} of {n}, {way}: at {back}, the cache rows at {rows:?}, a cut to {} \
                     keeps {below}, {AFTER} steps part at {parts:?} {}",
                    at - 1,
                    verdict(good)
                );
            }
        }
        m.reset()?;
        // What the load does next, and the next load, find the card's bytes back.
        drop(card);
        m.gpu().settle_frees()?;
        Ok(ok)
    }

    /// Clause `a_branch_goes_back_to_a_message`.
    fn a_branch_goes_back_to_a_message(
        load: &str,
        m: &mut GpuModel<Body>,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_branch_goes_back_to_a_message";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let whole = &ids[..SAVED];
        m.reset()?;
        prompt_marked(m, whole, feed)?;
        let untold = m.logits()?;
        stand(m, whole, Stands::Fed)?;
        let same = bits_equal(&m.logits()?, &untold);
        let held = seq_save(m)?;
        let [first, inner, last] = MESSAGES;
        // A save carries the first point, the last message's and the last: the start of the prompt's tail.
        let carried = [first, last, SAVED - CHECKPOINT_TAIL as usize];
        let points: Vec<usize> = held.points().iter().map(|&p| p as usize).collect();
        let mut ok = same && points == carried;
        println!(
            "{CLAUSE} load={load}: {SAVED} ids, messages at {MESSAGES:?}, the untold prompt's logits {same}, the \
             saved state's points {points:?} {}",
            verdict(ok)
        );
        for (at, saved) in [(first, false), (inner, false), (first, true), (last, true)] {
            let branch: Vec<u32> = whole[at..].iter().rev().copied().take(BRANCH).collect();
            m.reset()?;
            feed(m, &whole[..at])?;
            let next = feed(m, &branch)?;
            let want = steps_on(m, next)?;
            // A request that shares a few ids more than the point holds.
            let shares = u32::try_from(at + 7)?;
            let back = if saved {
                another(m, whole, marked)?;
                seq_resume_prefix(m, &held, shares)?
            } else {
                stand(m, whole, Stands::Fed)?;
                let kept = m.body(NAME)?.kept(shares, m.pos()).at;
                m.rollback(kept)?;
                kept
            };
            let mut parts = Some("the position gone back to".to_owned());
            if back as usize == at {
                told(m, &[at], branch.len())?;
                let next = prompt_marked(m, &branch, feed)?;
                parts = parted(&steps_on(m, next)?, &want);
            }
            let good = branch != whole[at..at + branch.len()] && parts.is_none();
            ok &= good;
            println!(
                "{CLAUSE} load={load} {}: back at {back} of {at}, another text of {} ids, {AFTER} steps part at \
                 {parts:?} {}",
                if saved {
                    "from the saved state"
                } else {
                    "in the slot"
                },
                branch.len(),
                verdict(good)
            );
        }
        // A second message, which opens its call behind a reply: the call's own first point is the message's.
        m.reset()?;
        told(m, &[], first)?;
        let last = prompt_marked(m, &whole[..first], feed)?;
        steps_on(m, last)?;
        let opens = m.pos() as usize;
        told(m, &[opens], first)?;
        prompt_marked(m, &whole[inner..inner + first], feed)?;
        let tail = first - CHECKPOINT_TAIL as usize;
        let points: Vec<usize> = (seq_save(m)?.points().iter().map(|&p| p as usize)).collect();
        let good = points == [tail, opens, opens + tail];
        ok &= good;
        println!(
            "{CLAUSE} load={load} a second message behind a reply, at {opens}: the saved state's points {points:?} {}",
            verdict(good)
        );
        m.reset()?;
        Ok(ok)
    }

    /// Clause `a_foreign_state_is_refused`: `foreign` the bytes of other loads' states, each with what it is and
    /// what its refusal says.
    fn a_foreign_state_is_refused(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        foreign: &[(&str, Vec<u8>, String)],
    ) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_foreign_state_is_refused";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let ids = &ids[..MESSAGES[0]];
        stand(m, ids, Stands::Fed)?;
        let want = m.logits()?;
        let own = saved_bytes(m)?;
        let (_, short) = own.split_last().ok_or("a state of no byte")?;
        let short = (
            "its own, one byte short",
            short.to_vec(),
            "a short stream".to_owned(),
        );
        let mut ok = true;
        for (what, bytes, says) in foreign.iter().chain([&short]) {
            let (stood, _) = stand(m, ids, Stands::Fed)?;
            let put = seq_restore(m, &mut Take::new(&mut bytes.as_slice())).err();
            // A header and a layout are refused ahead of the reset, a stream that ends inside the arrays after it.
            let (at, stands) = (m.pos(), if *what == short.0 { 0 } else { stood });
            let read = match seq_take(m, &mut Take::new(&mut bytes.as_slice())) {
                Ok(state) => seq_resume(m, &state).err().map(|e| e.to_string()),
                Err(e) => Some(e.to_string()),
            };
            let put = put.map(|e| e.to_string());
            let named = [&put, &read]
                .iter()
                .all(|e| e.as_ref().is_some_and(|e| e.contains(says.as_str())));
            let good = named && at == stands;
            ok &= good;
            println!(
                "{CLAUSE}: {what}: put back {put:?}, then at {at}; read {read:?} {}",
                verdict(good)
            );
        }
        stand(m, ids, Stands::Fed)?;
        let good = bits_equal(&m.logits()?, &want);
        println!(
            "{CLAUSE}: the prompt after them reads its logits {}",
            verdict(good)
        );
        m.reset()?;
        Ok(ok && good)
    }

    /// A sequence saved and put back over the first file's card load (the module's doc names the clauses).
    fn states(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        let long: Vec<u32> = ids.iter().copied().cycle().take(SPANS_HQ4).collect();
        let ids = &long[..SPANS];
        let load = |name, kv| Load {
            name,
            file: File::Wide,
            experts: Experts::Card,
            top_k: None,
            kv,
            sets: &[],
        };
        let open = |load: &Load, ctx, kv_host| -> Result<GpuModel<Body>, GateError> {
            let of = (Some(GROUP), kv_host);
            let mut m = open_at(path, load, (ctx, None), (HOST_CFG, Residency::Off), of)?;
            set_prefill_group(&mut m, GROUP)?;
            Ok(m)
        };
        let stored = |kv, word| -> Result<Stored, GateError> {
            let mut inputs = PlanInputs::read(&Split::open(path)?)?;
            inputs.kv = inputs.kv.with_latent_kv(kv)?;
            Ok(Stored {
                word,
                key: inputs.hp.indexer_d,
                most: SeqBytes::of(&inputs)?,
            })
        };
        let clauses =
            |load: &str, m: &mut GpuModel<Body>, stored: &Stored| -> Result<bool, GateError> {
                let back = a_state_put_back_is_the_sequence(load, m, ids, stored)?;
                Ok(a_branch_goes_back_to_a_message(load, m, ids)? && back)
            };
        let alone = &ids[..MESSAGES[0]];
        let packed = load("states-hq4", KvSideFmt::Hq4);
        let mut m = open(&packed, CTX, KvHost::Off)?;
        let mut ok = clauses(packed.name, &mut m, &stored(packed.kv, KvHost::Off)?)?;
        stand(&mut m, alone, Stands::Fed)?;
        let mut foreign = vec![(
            "another form's",
            saved_bytes(&mut m)?,
            "window values a position put back into".to_owned(),
        )];
        drop(m);
        let hosted = load("states-hq4-host", packed.kv);
        let mut m = open(&hosted, HQ4_CTX, KvHost::All)?;
        let on_host = stored(hosted.kv, KvHost::All)?;
        ok &= a_state_put_back_is_the_sequence(hosted.name, &mut m, &long, &on_host)?;
        drop(m);
        let half = load("states", KvSideFmt::F16);
        let mut m = open(&half, OTHER_CTX, KvHost::Off)?;
        stand(&mut m, alone, Stands::Fed)?;
        foreign.push((
            "another context's",
            saved_bytes(&mut m)?,
            format!("at {OTHER_CTX} positions put back on"),
        ));
        drop(m);
        for (name, kv_host) in [("states", KvHost::Off), ("states-host", KvHost::All)] {
            let mut m = open(&half, CTX, kv_host)?;
            ok &= clauses(name, &mut m, &stored(half.kv, kv_host)?)?;
            ok &= a_foreign_state_is_refused(&mut m, ids, &foreign)?;
        }
        let spilled = load("states-spill", half.kv);
        let mut m = open(&spilled, CTX, KvHost::Spill)?;
        let on_both = stored(spilled.kv, KvHost::Spill)?;
        warmed(&mut m, ids, marked)?;
        ok &= a_state_put_back_is_the_sequence(spilled.name, &mut m, ids, &on_both)?;
        drop(m);
        ok &= an_uncounted_load_is_refused(path)?;
        Ok(resident_states(path, &long)? && ok)
    }

    /// Clause `an_uncounted_load_is_refused`.
    fn an_uncounted_load_is_refused(path: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "an_uncounted_load_is_refused";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let split = Split::open(path)?;
        // The prompt group priced, as a session's configuration does, and the checkpoints beside it left out.
        let mut inputs = PlanInputs::read(&split)?;
        place::configure_group(&mut inputs, GROUP)?;
        let (card, levers) = (gate_card::room()?, PlanLevers::default());
        inputs.set_room_pages(stage_pages(card, &levers)?);
        let machine = workstation::plan_on(card, inputs.spec.layers.len());
        let plan = inputs.plan(&machine, CTX, &levers)?;
        let said = <Body as app::arch::Batch>::open_placed(
            Model::Split(split),
            &plan,
            &inputs,
            HOST_CFG,
            Residency::Off,
            NonZeroUsize::MIN,
        )
        .err()
        .map(|e| e.to_string());
        let good = said
            .as_ref()
            .is_some_and(|e| e.contains("counts no checkpoints"));
        println!("{CLAUSE}: {said:?} {}", verdict(good));
        Ok(good)
    }

    /// The experts each layer of the host map holds on the card, ascending.
    fn card_sets(m: &GpuModel<Body>) -> Result<Vec<Vec<u32>>, GateError> {
        let map = m.body(NAME)?.hybrid().slots();
        let on_card = |l: usize| {
            (0..N_EXPERT as u32)
                .filter(|&e| matches!(map.slot(l, e), Some(Slot::Card(_))))
                .collect()
        };
        Ok(map.layers().map(on_card).collect())
    }

    /// Clause `a_state_put_back_takes_the_experts_room`: all of `ids` a sequence of the first file's load as it is
    /// served, saved and put back on a card with [`LEFT_PAGES`] pages free.
    fn resident_states(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        const CLAUSE: &str = "a_state_put_back_takes_the_experts_room";
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(true);
        }
        let load = Load {
            name: "states-resident",
            file: File::Wide,
            experts: Experts::Split,
            top_k: None,
            kv: KvSideFmt::Hq4,
            sets: &[],
        };
        // The machine's victims are served from resident pages.
        let host = HostCfg {
            populate: true,
            ..HOST_CFG
        };
        let of = (Some(GROUP), KvHost::Off);
        let mut m = open_at(path, &load, (HQ4_CTX, Some(FLOOR)), (host, RESIDENT), of)?;
        let m = &mut m;
        set_prefill_group(m, GROUP)?;
        m.body_parts(NAME)?.2.set_kv_giveback(KvGiveback::Reset)?;
        let experts = |sets: &[Vec<u32>]| sets.iter().map(Vec::len).sum::<usize>();
        let fed = |m: &mut GpuModel<Body>| -> Result<u32, GateError> {
            m.reset()?;
            told(m, &MESSAGES, ids.len())?;
            Ok(prompt_call(m, ids)?)
        };
        // The card's free bytes before and behind a squeeze to `LEFT_PAGES`, its buffers added to `full`.
        let mut full = Vec::new();
        let mut hold = |m: &GpuModel<Body>| -> Result<(usize, usize), GateError> {
            let gpu = m.gpu();
            gpu.settle_frees()?;
            let found = gpu.mem_info()?.0;
            full.extend(squeeze_but(gpu, LEFT_PAGES)?);
            Ok((found, gpu.mem_info()?.0))
        };
        // With the card free.
        warmed(m, ids, prompt_call)?;
        m.reset()?;
        m.residency_reset()?
            .ok_or("the load runs no residency machine")?;
        let (planned, floor) = (experts(&card_sets(m)?), m.body(NAME)?.room_mapped().0);
        let (_, free) = hold(m)?;
        let next = fed(m)?;
        let grown = m.body(NAME)?.room_mapped().0;
        let held = seq_save(m)?;
        let bytes = saved_bytes(m)?;
        m.residency_reset()?;
        let seeds = card_sets(m)?;
        let kept = experts(&seeds);
        let want = steps_on(m, next)?;
        let mut ok = floor < grown && 0 < kept && kept < planned;
        println!(
            "{CLAUSE}: {} ids on a card with {free} B free: the rooms grew from {floor} B to {grown}, the card's \
             experts fell from {planned} to {kept} {}",
            ids.len(),
            verdict(ok)
        );
        for way in ["held", "read back"] {
            another(m, ids, prompt_call)?;
            m.reset()?;
            // What the reset gave back, and what the put-back takes again: of the experts, for whatever else the
            // card has free behind the reset is held.
            let back = experts(&card_sets(m)?);
            let (found, free) = hold(m)?;
            let before = m.body(NAME)?.kv_giveback_stats();
            match way {
                "held" => seq_resume(m, &held)?,
                _ => {
                    seq_restore(m, &mut Take::new(&mut bytes.as_slice()))?;
                }
            }
            let after = m.body(NAME)?.kv_giveback_stats();
            let took = after.give_backs - before.give_backs;
            let (at, left) = (m.pos(), experts(&card_sets(m)?));
            m.residency_reset()?;
            let same = card_sets(m)? == seeds;
            let parts = parted(&steps_on(m, next)?, &want);
            let good = at as usize == ids.len()
                && back == planned
                && took > 0
                && left < back
                && same
                && parts.is_none();
            ok &= good;
            println!(
                "{CLAUSE} {way}: a reset left {back} of the {planned} experts on the card and {found} B free, held to \
                 {free}; the put-back to {at} asked for room {took} times and left {left}, the seed's the kept \
                 sequence's: {same}, {AFTER} steps part at {parts:?} {}",
                verdict(good)
            );
        }
        drop(full);
        // Slots given back, filled and given back again: every expert on the card is the file's.
        let (checked, bad) = {
            let body = m.body(NAME)?;
            let machine = body.hybrid().swap().ok_or("the load runs no machine")?;
            let source = body.residency_source().ok_or("the load holds no source")?;
            // No layer's seed is left out: the seeds are what was given back and filled.
            let layers: Vec<(usize, Vec<u32>)> = body
                .hybrid()
                .slots()
                .layers()
                .map(|l| (l, Vec::new()))
                .collect();
            transform_check(m.gpu(), machine, source, &layers)?
        };
        let whole = checked > 0 && bad.is_empty();
        println!(
            "{CLAUSE}: {checked} experts on the card, other bytes than the file's in {bad:?} {}",
            verdict(whole)
        );
        m.reset()?;
        Ok(ok && whole)
    }

    /// The common machine over a load of `path` with half of each layer's experts on the card
    /// ([`RESIDENT`]; the module's doc names the clauses).
    fn residency(
        name: &'static str,
        file: File,
        path: &Path,
        ids: &[u32],
    ) -> Result<bool, GateError> {
        let load = Load {
            name,
            file,
            experts: Experts::Split,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[],
        };
        // The machine's victims are served from resident pages.
        let host = HostCfg {
            populate: true,
            ..HOST_CFG
        };
        println!("residency load={name}");
        let mut m = open_with(path, &load, (host, RESIDENT), (None, KvHost::Off))?;
        let ok = resident(&mut m, ids)?;
        // The first file's stacks are read in one form each; the published mix pairs a gate and an up of
        // two types, which the pass over whole layers has no kernel for.
        let (gpu, w, body) = m.body_parts(NAME)?;
        let (line, planned) = (body.arm_bulk(gpu, w, (None, None))?, planned_short(path)?);
        let off = line.starts_with("bulk_prompt=off (") && line.contains(UNLIKE);
        let unlike = file == File::Published;
        let told = off == unlike && planned.as_ref().is_some_and(|w| w.contains(UNLIKE)) == unlike;
        println!(
            "bulk_reads_one_form load={name} {line}; the plan: {planned:?} {}",
            verdict(told)
        );
        Ok(ok && told)
    }

    /// Why a plan of `path` that holds every expert on the card streams no whole layers
    /// ([`bloomery_gpu_glmloop::plan_short`]).
    fn planned_short(path: &Path) -> Result<Option<String>, GateError> {
        let inputs = PlanInputs::read(&Split::open(path)?)?;
        let machine = workstation::plan_on(gate_card::room()?, inputs.spec.layers.len());
        let plan = inputs.plan(&machine, CTX, &PlanLevers::default())?;
        Ok(plan_short(&plan, &inputs)?)
    }

    /// The load of [`residency`] planned for a prompt group and the stream's ring, over `ids`.
    fn prompt_walks(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        let load = Load {
            name: "low-streaming",
            file: File::Low,
            experts: Experts::Few,
            top_k: None,
            kv: KvSideFmt::F16,
            sets: &[],
        };
        let host = HostCfg {
            populate: true,
            ..HOST_CFG
        };
        let mut m = open_with(path, &load, (host, RESIDENT), (Some(GROUP), KvHost::Off))?;
        let units =
            groups_are_units(&mut m, ids, &[2, GROUP])? & reseats(("units", 0), &mut m, ids, 0.0)?;
        let body = m.body(NAME)?;
        let looped = body.visits().iter().filter(|v| v.pass > 0).count();
        Ok(streams(&mut m, ids, (GROUP, STREAM_BAND, looped))? && units)
    }

    impl WalkBody for Body {
        const GATE: &'static str = NAME;
        const N_EXPERT: usize = N_EXPERT;

        fn held_rows(&self, gpu: &Gpu, n: usize) -> Result<Vec<Held>, GpuError> {
            let rows = self.store_rows(gpu, n)?.into_iter();
            Ok(rows
                .map(|(name, bits)| Held {
                    // A ring's rows are its window's.
                    rows: if name.ends_with(".ring") {
                        n.min(128)
                    } else {
                        n
                    },
                    name,
                    bits,
                })
                .collect())
        }

        fn set_group(m: &mut GpuModel<Body>, g: usize) -> Result<bool, GpuError> {
            set_prefill_group(m, g)
        }

        fn routed(&self) -> Vec<usize> {
            self.routed_visits()
        }

        fn arm_unit_picks(m: &mut GpuModel<Body>, on: bool) -> Result<(), GpuError> {
            Body::arm_unit_taps(m, on)
        }

        fn unit_picks(&self, gpu: &Gpu) -> Result<Vec<Vec<u32>>, GpuError> {
            self.picks(gpu, true)
        }
    }

    /// A long prompt's whole-layer copies on the third file ([`bulk_prompt`]), and the walk that shares them
    /// with the host ([`bulk_share`]).
    fn whole_layers(path: &Path, ids: &[u32]) -> Result<bool, GateError> {
        let host = HostCfg {
            populate: true,
            ..HOST_CFG
        };
        let open = |name: &'static str, experts: Experts| {
            let load = Load {
                name,
                file: File::Low,
                experts,
                top_k: None,
                kv: KvSideFmt::F16,
                sets: &[],
            };
            open_with(path, &load, (host, RESIDENT), (Some(GROUP), KvHost::Off))
        };
        let case = BulkCase {
            group: GROUP,
            least: BULK_LEAST,
            least_of: |_| BULK_LEAST,
            past: BULK_PAST,
            parts: PARTS,
            part_group: PART_GROUP,
            pace: BULK_PACE,
            band: STREAM_BAND,
        };
        let whole_or_few = |name: &'static str, whole: bool| {
            open(name, if whole { Experts::Card } else { Experts::Few })
        };
        let copied = bulk_prompt(&whole_or_few, ids, &case)?;
        let share = ShareCase {
            group: GROUP,
            past: BULK_PAST,
            card_ids: 1_124,
            ids: ids.len(),
            narrow: 2 * T_MAX,
            part: (ids.len(), PART_GROUP, 1_000),
            pace: BULK_PACE,
            band: STREAM_BAND,
        };
        let copied = bulk_share(&whole_or_few, ids, &share)? && copied;
        // Host experts beside slots a call lends: the pick behind it lands in slots on their way back.
        let mut m = open("low-lent", Experts::Most)?;
        set_prefill_group(&mut m, GROUP)?;
        let word = arm_bulk(&mut m, &case, Seats::Lent)?;
        Ok(reseats((&word, ids.len()), &mut m, ids, BULK_SLACK)? && copied)
    }

    pub(super) fn run() -> Result<(), GateError> {
        if Tier::from_env()? != Tier::Fixture {
            return Err(format!("{NAME} runs on the fixture tier: its sets are the cut's").into());
        }
        let files = gguf_paths()?;
        let mut ok = true;
        let mut declared = 0;
        let mut shorts: Vec<(&str, Vec<f32>)> = Vec::new();
        let mut hosts: Vec<(File, [Read; 2])> = Vec::new();
        // Before the loads: the last one attaches the collector, which feeds from one stream alone.
        ok &= forms_agree([File::Published, File::LlamaCpp].map(|f| files[f as usize].as_path()))?;
        ok &= rooms_read_alike(&files[File::Wide as usize])?;
        let man = RefManifest::open(&tier::fixture_set("reference", &TF, SHORT)?, &TF)?;
        let ids = GlmSet::read(&man)?.tokens;
        for (name, file) in [
            ("low-resident", File::Low),
            ("pub-resident", File::Published),
        ] {
            ok &= residency(name, file, &files[file as usize], ids)?;
        }
        let man = RefManifest::open(&tier::fixture_set("reference", &TF, LONG)?, &TF)?;
        ok &= states(&files[File::Wide as usize], GlmSet::read(&man)?.tokens)?;
        ok &= prompt_walks(&files[File::Low as usize], GlmSet::read(&man)?.tokens)?;
        ok &= whole_layers(&files[File::Low as usize], GlmSet::read(&man)?.tokens)?;
        for (i, load) in LOADS.iter().enumerate() {
            let (path, bands) = (&files[load.file as usize], load.bands());
            let mut m = open(path, load)?;
            for name in load.sets {
                let man = RefManifest::open(&tier::fixture_set("reference", &TF, name)?, &TF)?;
                let s = GlmSet::read(&man)?;
                let tag = format!("load={} set={name}", load.name);
                let r = read(&mut m, &s)?;
                for check in [rows, betas, lists, picks, logits] {
                    if tier::run_clause("reference", Tag::FixtureOracle)? {
                        ok &= check(&tag, &s, &r, bands)?;
                    }
                }
                let units = read_units(&mut m, &s)?;
                let unit_tag = format!("{tag} units");
                for check in [rows, betas, lists, picks] {
                    if tier::run_clause("reference", Tag::FixtureOracle)? {
                        ok &= check(&unit_tag, &s, &units, bands)?;
                    }
                }
                ok &= units_are_steps(&unit_tag, (&units, &r), load.own_bands())?;
                declared += SET_CLAUSES;
                if *name == SHORT {
                    if load.file.greedy() {
                        // Over what the units left, then over what the steps leave.
                        if tier::run_clause("greedy", Tag::FixtureOracle)? {
                            ok &= greedy(&unit_tag, &mut m, &s, units.last)?;
                        }
                        m.reset()?;
                        m.step(s.tokens)?;
                        if tier::run_clause("greedy", Tag::FixtureOracle)? {
                            ok &= greedy(&tag, &mut m, &s, r.last)?;
                        }
                        declared += 2;
                    }
                    ok &= graph_is_eager(&tag, &mut m, s.tokens)?;
                    shorts.push((load.name, r.logits.clone()));
                    let reads = [r, units];
                    if load.experts == Experts::Host {
                        hosts.push((load.file, reads));
                    } else if load.experts == Experts::Split {
                        let (_, host) =
                            hosts.iter().find(|(f, _)| *f == load.file).ok_or_else(|| {
                                format!("{NAME}: {} ran before its host load", load.name)
                            })?;
                        ok &= visits_agree(load.name, &mut m, &reads, host)?;
                    }
                }
                if *name == LONG {
                    let [a, b, c, _] = FIRST_UNITS;
                    let first_whole = [a, b, c, GATED_FROM];
                    ok &= cut_keeps_the_ring(&mut m, s.tokens)?;
                    ok &= units_of_any_width(&mut m, s.tokens, &first_whole)?;
                    ok &= cut_restores_a_checkpoint(&mut m, s.tokens)?;
                }
                if i + 1 == LOADS.len() && *name == SHORT {
                    ok &= collector_counts_each_visit(&mut m, path, s.tokens)?;
                }
            }
        }
        ok &= legs_agree(&shorts)?;
        tier::expect_fixture_oracle(NAME, declared)?;
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }
}
