//! The Inkling 2 Small's card-leg gate: the real file (UD-Q2_K_XL, six shards,
//! `refset::arch::inkling2::small::MODEL`) on one card with a share of every layer's routed
//! experts on the card and the rest served by the host tier (`GpuModel::<Body>::open_placed`),
//! against the patched llama.cpp PR #32695 tree's CPU node dumps of that file (refset family
//! `lcpp-inkling2s`, set `d`). Real tier only: the Small's quant mix (IQ2_XS, IQ3_XXS, IQ4_XS
//! experts, q6_K, q8_0 and BF16 attention) has no fixture, so the gate names the file itself and
//! does not read `BLOOMERY_MODEL`.
//!
//! - `small_placement_splits_the_experts`: the plan on the gate card holds experts on the card and
//!   on the host (a card count above 0 and under every expert, the layers' within one), the card's
//!   and the host's bytes are the file's routed bytes, the count is the pin's, and the loaded body
//!   hosts every layer with `n_card` the plan's `n_l`. The card leg's down arm reads the i-quants
//!   at an expert width of whole 256-value super-blocks (`accepts::fused_down_leg`,
//!   `kernels::down_form_runs`): the Small's IQ3_XXS and IQ4_XS downs at 2,304.
//! - `small_decode_is_vendors`: set `d`'s prompt one id a step, the logits row at its last position
//!   within [`LOGITS_BAND`] of the vendor's `result_output` by relative L2 (the Mini's gate's
//!   measure), then the vendor's greedy ids fed back one a step (teacher-forced), our argmax at
//!   each of the greedy table's positions against its id: the disagreements at a vendor margin of
//!   [`MARGIN_FLOOR`] or more are at most the pin the Gaussian error model gives at [`SIGMA`].
//! - `small_route_trace` (opt-in: `BLOOMERY_ROUTE_TRACE=<a new directory>`, its last `-` word `prose`
//!   or `code` naming the corpus): that corpus's 4,096 ids, two contexts of [`TRACE_CHUNK`], each id
//!   one step with the host tier's route trace attached (`HostTier::attach_route_trace` through
//!   `Body::placed_mut`, a call row a context), into the directory: every layer's routed ids a
//!   position in router rank order and the slot each ran in, a router set
//!   `tools/ref/router-coverage.py` reads ([`write_counts`]'s `counts.tsv` beside it). The positions
//!   are the corpus's ids fed, not ids the model generated.
//!
//! - `small_residency_machine` (under a set `BLOOMERY_RESIDENCY=mid-p<P>-s<S>`, and in the default
//!   arm below): the load runs the common residency machine
//!   (`GpuModel::<Body>::open_placed_with`: the fused gate·up stack the card holds as two halves
//!   moves as two parts, the down as one), and the clauses above run on it unchanged
//!   (the same logits band and argmax pin; the load's `S` spare slots a layer begin without an
//!   expert, the host and the card summing one expert in different orders). Then, on the prose
//!   corpus's ids (`$BLOOMERY_DATA/inkling2/corpus-prose.ids`: [`RES_PROMPT`] as one prompt call,
//!   [`RES_STEPS`] decode steps), its verdict lines are:
//!   `small_residency_started` (the machine and its source exist; every layer the plan gives card
//!   experts stages three parts, the gate half, the up half and the down, whose bytes are the
//!   layer's routed bytes an expert from the header, not a pin, the halves equal; each layer's seed
//!   is the plan's card experts less the spares, in id order);
//!   `small_residency_static` after the load and after the reset (every live expert's slot holds,
//!   part by part, the bytes the source holds for it, read back from the card: after the load the
//!   seed experts, which the loader's own `split_fused_w13` uploaded, the one reading that is not
//!   the source's; after the reset the history's admits copied back);
//!   `transform after the history` (every expert the flips left live off its layer's seed holds in
//!   its slot the bytes the source holds for it); `passes` (the prompt call ended a pass of 0 rows
//!   kept, each step one of 1); `small_residency_flips` (flips were made and landed over the
//!   history); `c7` (the reset's diff is 0 and every layer's live set is its seed again).
//!   The hit rate of each [`RES_WINDOW`]-step window (the card's share of the picks, 1 − host slots
//!   over picks) is printed as `small_residency_hit`, judged by no band: the first real run's
//!   values are the `[provisional]` pins. FAIL-first mutants (box): both halves read from the first
//!   half; the staging copy always the gate half; the up half's destination one slot over; the
//!   fused stack read as one part; the halves' addresses swapped; the prompt call not a pass.
//! - `small_xstream` (on the mid load, after the residency clauses): the pass's host streaming
//!   (`BLOOMERY_XSTREAM=admit`, set as the seat sets it) against `off`, [`XS_PROMPT`] prose ids as
//!   one prompt call from the machine's seed ([`xstream_arm`]): `small_xstream_forced` (every
//!   visit's picks forced to eight host experts: `off` serves every slot on the host, `admit`
//!   none, its call kept, each walk's last logits row within [`XS_REL`] of `off`'s, the same id),
//!   `small_xstream_transform` (the admitted experts' slots hold the source's bytes) and
//!   `small_xstream_admit` (the router's own picks: fewer host slots under `admit`, the card's
//!   share printed), then the reset's `small_residency_static`. FAIL-first mutants (box): the
//!   pass's pick skipped (the host serves every forced slot); the slots' places read before the
//!   pick (the admitted experts' rows summed by neither side: the logits row leaves its band).
//! - `small_floor_grows_by_demotion` (on the mid arm, last, the gate's load dropped): the common
//!   K/V floor's growth ([`floor_grows_by_demotion`]): a load planned at a floor holds its
//!   windowless visits' K/V planes in rooms, and a session past the floor on a full card makes
//!   room by giving card experts back (whole: the split halves with the down), its logits row
//!   within the mixed load's band of the load planned at the context. The fixture's NVFP4 gate·up
//!   halves have no residency machine (`swap_source`'s NVFP4 arm reads no halves), so the clause
//!   runs on the real file.
//! - `small_floor_gives_back` (on the mid arm, after the floor's growth, the gate's load dropped): the
//!   K/V give-back ([`floor_gives_back`]): a session past the floor demotes card experts, and a
//!   reset with the give-back on (`Body::set_kv_giveback(KvGiveback::Reset)`) restores them: the
//!   rooms' pages past the floor go back first and the withdrawn slots are backed and seeded, the
//!   pool per layer what the load held, every live expert reading back its source bytes, and a
//!   short request after it runs on that pool with no new demotion and the ids and logits row of
//!   a fresh load's. A reset that meets a poisoned host tier (a refusal planted in the tier, read by
//!   the next step) holds the restore by name and leaves the pool demoted; the reset after it
//!   restores. With the give-back off (the default) the same reset leaves the pool demoted,
//!   the withdrawn slots withdrawn and the pages the sequence reached backed, as before. FAIL-first
//!   mutants (box): no fill at the reset; the fill before the settle (the card has no room for
//!   the slots' pages); the fill held for `FILL_HOLD` boundaries (the constant taken for the
//!   rule's hold); no seed after the fill.
//! - `small_residency_lever` and `small_residency_holds` (the default arm: `BLOOMERY_RESIDENCY`
//!   unset, as `just gate-inkling2-small-host` runs it beside the `off` arm; the arm's load is the
//!   `mid` load of the word the record names, and every clause above and below runs on it): the
//!   word the Inkling 2 seat's mixed load runs with the lever unset, resolved as the seat resolves
//!   it before any load ([`default_word`]). The `residency lever` record prints as the seat prints
//!   it and is read back through its kind: the clause holds when it reads `mid-p0-s1` and `place`,
//!   the serving word the plan keeps. The seat's holds on this plan and on the same plan carrying
//!   each fact: none here; the file's loop set to two passes gives none either, a host set not
//!   read in gives `host_unpopulated`, and a plan with no headroom gives `no_pass_buffers`
//!   ([`holds`]). A red one ends the gate before the load.
//!
//! Before the card loads, a set absent from the box, dumped from another file or build, or
//! unfinished ends the gate by name. A step that raises the fault word ends the gate by name.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_inkling2_small", gate::run())
}

#[cfg(feature = "gpu")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "gpu")]
#[allow(
    dead_code,
    reason = "the residency clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/residency_clauses.rs"]
mod residency_clauses;

#[cfg(feature = "gpu")]
mod gate {
    use crate::gate_card;
    use crate::residency_clauses::{
        c7_clause, layer_seeds, passes_clause, seeds, transform_check, transform_verdict_after,
    };
    use bloomery_gpu::ElasticBody;
    use bloomery_gpu::GpuModel;
    use bloomery_gpu::arch::inkling2::{Body, KvGiveback};
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::route_trace::{RouteTrace, TraceHeader};
    use bloomery_gpu::host::run::HostRun;
    use bloomery_gpu::host::swap::{CallPick, CallReport, Residency, SwapSource};
    use bloomery_gpu::host::xstream::{XMode, XStreamBody};
    use bloomery_gpu::hybrid::Hybrid;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::data_dir;
    use bloomery_gpu_gates::kld::read_ids;
    use bloomery_gpu_gates::prompts::{GreedyRow, MARGIN_FLOOR, compare_forced, std_normal_cdf};
    use bloomery_gpu_gates::record;
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::residency;
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{
        GateError, RefManifest, checks_failed, expect_arch, ref_tensor_logical_in, verdict,
    };
    use bloomery_levers::{
        CARD_BUDGET, CARD_DONTNEED, HOST_LOCK, HOST_POPULATE, HostCfg, Levers, R8, RESIDENCY,
        RESIDENCY_SERVING, ROUTE_TRACE, ResidencyAt, ResidencyHold, ResidencyPick, ResidencyWhy,
        UnhostedPool,
    };
    use gguf::Split;
    use model::arch::Arch;
    use model::arch::inkling2::hparams::{Hparams, Loop};
    use model::arch::inkling2::place::Inputs;
    use model::placement::{Plan, PlanLevers, Role};
    use refset::arch::inkling2::small;
    use refset::arch::prompt_tables::{self, Greedy, Top};
    use std::path::{Path, PathBuf};

    /// The gate's name: the recipe's and the refusals'.
    const NAME: &str = "gate_inkling2_small";
    /// The recipe that runs it.
    const RECIPE: &str = "gate-inkling2-small-host";

    /// Positions of every store: set `d`'s prompt and its greedy ids fit.
    const CTX: usize = 2048;

    /// The positions [`floor_grows_by_demotion`]'s floored plan spreads its experts at.
    const FLOOR: u64 = 64;
    /// The context both of [`floor_grows_by_demotion`]'s loads are planned and opened at.
    const FLOOR_CTX: usize = 32_768;
    /// The ids [`floor_grows_by_demotion`]'s prompt runs before the card is filled.
    const FLOOR_HEAD: usize = 256;
    /// The card bytes [`floor_grows_by_demotion`]'s buffer leaves free: under the rest's first
    /// page set (128 runs of 2 MiB on the Small: 8 windowless visits, K and V, 8 key heads), so
    /// the fit runs short.
    const FLOOR_LEAVE: usize = 64 << 20;
    /// The least share of the given-back slots' card bytes the machine frees: a slot gives its
    /// whole expert back, the split gate and up halves with the down, less each stack's page
    /// rounding [derived: on the Small one slot a layer frees whole 2 MiB pages of the halves'
    /// and the down's tails, about 0.78 of a slot's 10.79 MB at the least; a down alone frees
    /// about 0.45 of it].
    const FLOOR_FREED_SHARE: f64 = 0.6;
    /// The card experts both of [`floor_grows_by_demotion`]'s plans hold, as tenths of what the
    /// plan at [`FLOOR_CTX`] holds uncapped (`PlanLevers::card_experts_cap`, all layers
    /// together): under what either plan holds, so the two loads begin on one placement.
    const FLOOR_CAP_TENTHS: u64 = 9;
    /// The whole prompt [`floor_grows_by_demotion`] runs: two 2 MiB pages of every key head's run
    /// (8,192 positions a page at 128 f16 values a row), so the rest's fit asks one new page a run
    /// after the head, and the first of the [`FLOOR_STEPS`] steps (position 16,384) crosses into a
    /// third: the step's own fit (`Body::step`) backs it, or the row lands on the spare page.
    const FLOOR_PROMPT: usize = 16_384;
    /// The steps [`floor_grows_by_demotion`] reads past the prompt.
    const FLOOR_STEPS: usize = 8;
    /// The ids [`floor_gives_back`]'s long request runs: the first page of every key head's run
    /// (8,192 positions) and [`FLOOR_HEAD`] ids into the second, so the rooms' fit asks one new
    /// page set past the floor and the machine demotes once, as [`floor_grows_by_demotion`]'s
    /// first fit does.
    const GIVE_PROMPT: usize = 8_192 + FLOOR_HEAD;
    /// PIN(2026-12-07) [provisional — the clause's first run]: the relative L2 difference
    /// between the demoted load's and the reference's logits rows after the prompt
    /// ([`rel`]) [`floor_grows_by_demotion`] holds: [`XS_REL`]'s band, the host's dots against the
    /// card's for the same experts, since the demoted experts' sums move from the card to the
    /// host.
    const FLOOR_REL: f64 = XS_REL;
    /// PIN(2026-12-07) [provisional — one run]: the band of the logits row after the last of
    /// [`FLOOR_STEPS`] steps, 1.5 times the first run's 1.780e-2 (the prompt row's 4.721e-3 the
    /// same run): each step's picks of the demoted experts and the two machines' flips, which
    /// differ by the slots given back, add their host-against-card share to the row.
    const FLOOR_STEP_REL: f64 = 2.7e-2;

    /// `small_floor_grows_by_demotion` (the `mid` arm, after the other clauses, the gate's own load
    /// dropped): the Small's mixed load (its card experts capped at [`FLOOR_CAP_TENTHS`] tenths
    /// of the uncapped plan's, the rest on the host, the arm's residency machine) opened twice at
    /// [`FLOOR_CTX`] positions: the reference planned at the context, the other at a K/V floor of
    /// [`FLOOR`] positions (`PlanLevers::kv_floor`; the seat's unset rule plans a mixed load
    /// under the machine at the server's 8,192). The floored load holds its windowless visits'
    /// K/V planes in rooms (`Body::kv_roomed`); the reference holds them flat. The floored load
    /// runs [`FLOOR_HEAD`] ids, then a buffer takes the card's free bytes less [`FLOOR_LEAVE`],
    /// under what the rest of the prompt's pages ask (`Body::kv_asks`), and it runs the rest of
    /// [`FLOOR_PROMPT`]: the rooms' fit runs out of card bytes and the residency machine gives
    /// expert slots back (`Body::kv_gave`): at least once, freeing at least the shortfall, and
    /// every slot given back frees its whole expert, the split gate and up halves with the
    /// down (the freed bytes at least [`FLOOR_FREED_SHARE`] of the slots' card bytes). The
    /// session never fails; every live expert reads back its source bytes after the give-back's
    /// pack ([`static_after`]); and its logits rows after the prompt and after the last of
    /// [`FLOOR_STEPS`] steps are within [`FLOOR_REL`] and [`FLOOR_STEP_REL`] of the reference's,
    /// over the vocabulary's tokens, with the same argmax (or
    /// a reference whose top two lie within twice the rows' largest difference, printed); both
    /// loads' next ids are printed. A give-back takes the coldest live experts
    /// (`SwapMachine::free_bytes`), so the rows may agree to the bit.
    /// FAIL-first (`.mutants/ink2floor-*.patch`): the pass fitting no row (its rows write the
    /// spare page and the machine is never asked), the split halves left plain buffers (a slot
    /// frees its down alone, about 0.4 of its bytes), and a body that frees no expert bytes (the
    /// fit's named `NoRoom`).
    fn floor_grows_by_demotion(
        (inputs, machine): (&Inputs, &model::placement::Machine),
        host: HostCfg,
        residency: Residency,
    ) -> Result<bool, GateError> {
        use app::Prompt;
        use bloomery_gpu::arch::inkling2::KvGave;
        const WHAT: &str = "small_floor_grows_by_demotion";
        let whole = inputs
            .plan(
                machine,
                FLOOR_CTX as u64,
                &PlanLevers::default(),
                bloomery_gpu::NATIVE_FP4,
            )
            .map_err(|e| format!("{WHAT}: the plan: {e}"))?
            .n_l
            .iter()
            .sum::<u64>();
        let cap = whole * FLOOR_CAP_TENTHS / 10;
        println!(
            "{WHAT}: the plan at {FLOOR_CTX} holds {whole} card experts; both loads hold {cap}"
        );
        let at_ctx = PlanLevers {
            card_experts_cap: Some(cap),
            ..PlanLevers::default()
        };
        let floored = PlanLevers {
            kv_floor: Some(FLOOR),
            ..at_ctx.clone()
        };
        let vocab = inputs.hp.n_vocab_unpadded as u64;
        let ids: Vec<u32> = (0..FLOOR_PROMPT as u64)
            .map(|i| ((i * 7_919 + 13) % vocab) as u32)
            .collect();
        let mut ok = true;
        // A logits row as the vocabulary reads it: the padded tail past the file's tokens holds
        // no token and is left out of every judgement.
        let n_vocab = inputs.hp.n_vocab_unpadded;
        let row = |mut v: Vec<f32>| -> Result<Vec<f32>, GateError> {
            if v.len() < n_vocab {
                return Err(format!(
                    "{WHAT}: a logits row of {} values for {n_vocab} tokens",
                    v.len()
                )
                .into());
            }
            v.truncate(n_vocab);
            Ok(v)
        };
        // Each load: its plan, the load, and what it read: the logits rows after the prompt and
        // after the last step, the next ids, the give-backs, whether it held rooms, the bytes the
        // rest's fit asked and, filled, whether every live expert read back after the give-back.
        type Ran = (
            [Vec<f32>; 2],
            Vec<u32>,
            Option<KvGave>,
            bool,
            usize,
            Option<bool>,
        );
        let run = |levers_at: &PlanLevers, fill: bool| -> Result<Ran, GateError> {
            let split =
                Split::open(small::MODEL).map_err(|e| format!("open {}: {e}", small::MODEL))?;
            let plan = inputs
                .plan(
                    machine,
                    FLOOR_CTX as u64,
                    levers_at,
                    bloomery_gpu::NATIVE_FP4,
                )
                .map_err(|e| format!("{WHAT}: the plan: {e}"))?;
            let mut m =
                GpuModel::<Body>::open_placed_with(split, &plan, inputs, 0, host, residency)?;
            let roomed = m.body(WHAT)?.kv_roomed();
            m.reset()?;
            <Body as Prompt>::prompt(&mut m, &ids[..FLOOR_HEAD])?;
            let mut ballast = None;
            let mut asked = 0;
            if fill {
                asked = m.body(WHAT)?.kv_asks(FLOOR_PROMPT);
                m.gpu().settle_frees()?;
                let (free, _) = m.gpu().mem_info()?;
                let take = free.saturating_sub(FLOOR_LEAVE);
                ballast = Some(cuda_core::DeviceBuffer::<u8>::zeroed(
                    m.gpu().stream(),
                    take,
                )?);
                println!(
                    "{WHAT}: a buffer of {take} B leaves {FLOOR_LEAVE} B of the card's {free} B \
                     free under the rest's {asked} B of pages"
                );
            }
            // The session never fails: a fit the machine cannot make room for is the gate's
            // error, named.
            let first = <Body as Prompt>::prompt(&mut m, &ids[FLOOR_HEAD..])
                .map_err(|e| format!("{WHAT}: the prompt past the floor: {e}"))?;
            let logits = row(m.logits()?)?;
            let mut next = vec![first];
            while next.len() < FLOOR_STEPS {
                let last = *next.last().ok_or("an empty answer")?;
                next.push(m.step(&[last])?);
            }
            let stepped = row(m.logits()?)?;
            let gave = m.body(WHAT)?.kv_gave();
            // The give-back packed the live experts into the lower slots: each reads back.
            let packed = if fill {
                Some(static_after(&m, "the floor's give-back")?)
            } else {
                None
            };
            drop(ballast);
            Ok(([logits, stepped], next, gave, roomed, asked, packed))
        };
        let (want, want_ids, _, flat_roomed, _, _) = run(&at_ctx, false)?;
        let (got, got_ids, gave, roomed, asked, packed) = run(&floored, true)?;
        ok &= packed == Some(true);
        let held = roomed && !flat_roomed;
        println!(
            "{WHAT} rooms: the floored load holds its windowless planes in rooms {roomed}, the \
             reference {flat_roomed} {}",
            verdict(held)
        );
        ok &= held;
        let plan = inputs
            .plan(
                machine,
                FLOOR_CTX as u64,
                &floored,
                bloomery_gpu::NATIVE_FP4,
            )
            .map_err(|e| format!("{WHAT}: the plan: {e}"))?;
        let card = &plan.cards[0];
        let per = card.expert_bytes.checked_div(card.experts).unwrap_or(0);
        let demoted = gave.is_some_and(|g| {
            let slots = g.slot_layers as u64;
            g.times > 0
                && g.freed >= g.asked
                && slots > 0
                && g.freed as f64 >= FLOOR_FREED_SHARE * (slots * per) as f64
        });
        println!(
            "{WHAT} demoted: the rest's fit asked {asked} B; the machine gave back {gave:?} at \
             {per} card bytes an expert {}",
            verdict(demoted)
        );
        ok &= demoted;
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |b, (i, &x)| if x > b.1 { (i, x) } else { b },
                )
                .0
        };
        // Each row within the band with the reference's argmax; a reference whose top two
        // logits lie within twice the rows' largest difference is a tie the band allows either
        // way, its margin printed.
        for ((row, band), (want, got)) in
            [("the prompt", FLOOR_REL), ("the last step", FLOOR_STEP_REL)]
                .into_iter()
                .zip(want.iter().zip(&got))
        {
            let diff = want
                .iter()
                .zip(got)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            let rel = rel(got, want);
            let top = argmax(want);
            let margin = want.get(top).map_or(0.0, |&t| {
                t - want
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != top)
                    .fold(f32::NEG_INFINITY, |m, (_, &x)| m.max(x))
            });
            let tie = margin <= 2.0 * diff;
            let same = rel <= band && (top == argmax(got) || tie);
            println!(
                "{WHAT} logits after {row}: rel {rel:.3e} (band {band:.1e}), argmax {top} \
                 and {} (the reference's top-two margin {margin:.3e}, a tie {tie}) {}",
                argmax(got),
                verdict(same)
            );
            ok &= same;
        }
        println!("{WHAT}: next ids {want_ids:?} and {got_ids:?}");
        Ok(ok)
    }

    /// The card experts of each layer of the machine, in layer order: the pool a give-back
    /// restores.
    fn pools(m: &GpuModel<Body>) -> Result<Vec<usize>, GateError> {
        let p = m
            .body(NAME)?
            .placed()
            .ok_or("the load has no placed side")?;
        let slots = p.hybrid().slots();
        let mut out = Vec::new();
        for l in slots.layers() {
            out.push(slots.on_card(l)?);
        }
        Ok(out)
    }

    /// `small_floor_gives_back` (the `mid` arm, after the floor's growth, the gate's own load
    /// dropped): the Small's mixed load planned at the K/V floor, opened three times as
    /// [`floor_grows_by_demotion`] opens its floored one: a fresh load that runs the short
    /// request ([`FLOOR_HEAD`] ids and [`FLOOR_STEPS`] steps) and two that run the long one
    /// ([`GIVE_PROMPT`] ids, a buffer taking the card's free bytes less [`FLOOR_LEAVE`] after the
    /// head so the rooms' fit demotes card experts), reset, and run the short request. The
    /// buffer is held through the reset and the short request: the restore finds the bytes it
    /// needs only in the pages the settle gave back.
    ///
    /// With the give-back on (`KvGiveback::Reset`, the second load): the long request demotes
    /// (`Body::kv_gave`, a withdrawn slot, fewer card experts); a refusal planted in the host
    /// tier poisons it at the next step, and the reset that follows (the model lifts the poison
    /// after the body's reset) holds the restore by name, the pool, the machine and the seed
    /// untouched, one held, the poison lifted after it; the next reset restores: no slot
    /// withdrawn, every layer's card experts the load's own, one fill of the bytes the demotion
    /// freed (`ElasticStats::fill_bytes`), the seed copying at least one expert into every
    /// restored slot (`Body::kv_seeded`), the poisoned reset's one hold the only one, the pages past the floor given back
    /// (`Body::room_mapped` falls), and every live expert reading back its source bytes
    /// ([`static_after`]); the short request then demotes nothing and gives the fresh load's ids,
    /// its logits row within [`FLOOR_REL`] (printed: the seed returns the machine to a fresh
    /// load's state, so the row is expected to agree to the bit).
    ///
    /// With it off (the third load, the default): the same reset leaves the pool as the long
    /// request left it: the same withdrawn slots and card experts, the same pages backed, no
    /// fill, no boundary ticked, nothing seeded.
    /// FAIL-first (box, `.mutants/cache046r3-*.patch`): a reset that fills nothing (the
    /// withdrawn slots stay), the fill before the settle (the room holds one slot of two, the
    /// pool stays under the plan), the rule's hold the constant `FILL_HOLD` (nothing fills at
    /// the boundary after the demotion), and a fill with no seed (the slots hold no expert:
    /// the pool stays under the plan).
    fn floor_gives_back(
        (inputs, machine): (&Inputs, &model::placement::Machine),
        host: HostCfg,
        residency: Residency,
    ) -> Result<bool, GateError> {
        use app::Prompt;
        const WHAT: &str = "small_floor_gives_back";
        let whole = inputs
            .plan(
                machine,
                FLOOR_CTX as u64,
                &PlanLevers::default(),
                bloomery_gpu::NATIVE_FP4,
            )
            .map_err(|e| format!("{WHAT}: the plan: {e}"))?
            .n_l
            .iter()
            .sum::<u64>();
        let floored = PlanLevers {
            card_experts_cap: Some(whole * FLOOR_CAP_TENTHS / 10),
            kv_floor: Some(FLOOR),
            ..PlanLevers::default()
        };
        let vocab = inputs.hp.n_vocab_unpadded as u64;
        let ids: Vec<u32> = (0..GIVE_PROMPT as u64)
            .map(|i| ((i * 7_919 + 13) % vocab) as u32)
            .collect();
        let n_vocab = inputs.hp.n_vocab_unpadded;
        let row = |mut v: Vec<f32>| -> Result<Vec<f32>, GateError> {
            if v.len() < n_vocab {
                return Err(format!(
                    "{WHAT}: a logits row of {} values for {n_vocab} tokens",
                    v.len()
                )
                .into());
            }
            v.truncate(n_vocab);
            Ok(v)
        };
        // What one load read: the short request's logits row and ids, and, for a load that ran
        // the long one, the state before and after the reset between.
        struct Ran {
            short: (Vec<f32>, Vec<u32>),
            long: Option<Long>,
            gave_after: usize,
            packed: Option<bool>,
        }
        struct Long {
            pools: [Vec<usize>; 3],
            withdrawn: [usize; 2],
            mapped: [usize; 2],
            gave: bloomery_gpu::arch::inkling2::KvGave,
            stats: bloomery_gpu::ElasticStats,
            seeded: u64,
            moves: Vec<bloomery_gpu::Elastic>,
            /// The give-back's load, after the long request and before its restoring reset:
            /// a reset that meets a poisoned host tier ([`Walk`]).
            walk: Option<Walk>,
        }
        /// What the reset on a poisoned tier did: the step that met the planted refusal, the
        /// tier before and after, the pool before and after, and the move it kept.
        struct Walk {
            step_err: Option<String>,
            poisoned: [bool; 2],
            withdrawn: [usize; 2],
            stats: bloomery_gpu::ElasticStats,
            seeded: u64,
            moves: Vec<bloomery_gpu::Elastic>,
        }
        let run = |mode: KvGiveback, long: bool| -> Result<Ran, GateError> {
            let split =
                Split::open(small::MODEL).map_err(|e| format!("open {}: {e}", small::MODEL))?;
            let plan = inputs
                .plan(
                    machine,
                    FLOOR_CTX as u64,
                    &floored,
                    bloomery_gpu::NATIVE_FP4,
                )
                .map_err(|e| format!("{WHAT}: the plan: {e}"))?;
            let mut m =
                GpuModel::<Body>::open_placed_with(split, &plan, inputs, 0, host, residency)?;
            if !m.body(WHAT)?.kv_roomed() {
                return Err(format!("{WHAT}: the floored load holds no rooms").into());
            }
            if mode != KvGiveback::Off {
                m.body_parts(WHAT)?.2.set_kv_giveback(mode)?;
            }
            m.reset()?;
            let pool0 = pools(&m)?;
            let mut ballast = None;
            let mut seen = None;
            if long {
                <Body as Prompt>::prompt(&mut m, &ids[..FLOOR_HEAD])?;
                m.gpu().settle_frees()?;
                let (free, _) = m.gpu().mem_info()?;
                ballast = Some(cuda_core::DeviceBuffer::<u8>::zeroed(
                    m.gpu().stream(),
                    free.saturating_sub(FLOOR_LEAVE),
                )?);
                <Body as Prompt>::prompt(&mut m, &ids[FLOOR_HEAD..])
                    .map_err(|e| format!("{WHAT}: the prompt past the floor: {e}"))?;
                let body = m.body(WHAT)?;
                let (pool1, w1, k1) = (pools(&m)?, body.withdrawn_slots(), body.room_mapped());
                // The give-back's load meets a poisoned tier first: a refusal planted in the
                // host service, the step that reads it, the reset the model lifts the poison
                // after. The give-back leaves the machine alone at that reset (held, named) and
                // restores at the next, the one below.
                let walk = if mode == KvGiveback::Reset {
                    tier_of(&mut m)?.plant_refusal(
                        "cache046 give1: the reset's give-back meets a poisoned tier",
                    );
                    let stepped = m.step(&[ids[0]]);
                    let before = tier_of(&mut m)?.is_poisoned();
                    m.reset()?;
                    let body = m.body(WHAT)?;
                    let (withdrawn, stats, seeded) = (
                        body.withdrawn_slots(),
                        body.kv_giveback_stats(),
                        body.kv_seeded(),
                    );
                    let moves = m.body_parts(WHAT)?.2.take_moves();
                    Some(Walk {
                        step_err: stepped.err().map(|e| e.to_string()),
                        poisoned: [before, tier_of(&mut m)?.is_poisoned()],
                        withdrawn: [w1, withdrawn],
                        stats,
                        seeded,
                        moves,
                    })
                } else {
                    None
                };
                m.reset()?;
                let moves = m.body_parts(WHAT)?.2.take_moves();
                let body = m.body(WHAT)?;
                seen = Some(Long {
                    pools: [pool0, pool1, pools(&m)?],
                    withdrawn: [w1, body.withdrawn_slots()],
                    mapped: [k1, body.room_mapped()],
                    gave: body.kv_gave().ok_or("a floored load without its tally")?,
                    stats: body.kv_giveback_stats(),
                    seeded: body.kv_seeded(),
                    moves,
                    walk,
                });
            }
            let packed = if long && mode == KvGiveback::Reset {
                Some(static_after(&m, "the reset's give-back")?)
            } else {
                None
            };
            let first = <Body as Prompt>::prompt(&mut m, &ids[..FLOOR_HEAD])?;
            let mut next = vec![first];
            while next.len() < FLOOR_STEPS {
                let last = *next.last().ok_or("an empty answer")?;
                next.push(m.step(&[last])?);
            }
            let logits = row(m.logits()?)?;
            let gave_after = m.body(WHAT)?.kv_gave().map_or(0, |g| g.times);
            drop(ballast);
            Ok(Ran {
                short: (logits, next),
                long: seen,
                gave_after,
                packed,
            })
        };
        let fresh = run(KvGiveback::Off, false)?;
        let on = run(KvGiveback::Reset, true)?;
        let off = run(KvGiveback::Off, true)?;
        let mut ok = true;
        let (Some(l_on), Some(l_off)) = (on.long.as_ref(), off.long.as_ref()) else {
            return Err(format!("{WHAT}: a load that ran the long request read nothing").into());
        };
        let total = |p: &[usize]| p.iter().sum::<usize>();
        // The long request demoted, on both loads: slots withdrawn, fewer card experts.
        for (name, l) in [("on", l_on), ("off", l_off)] {
            let demoted =
                l.gave.times > 0 && l.withdrawn[0] > 0 && total(&l.pools[1]) < total(&l.pools[0]);
            println!(
                "{WHAT} {name} demoted: gave back {:?}, {} slots a layer withdrawn, card experts \
                    {} of {} {}",
                l.gave,
                l.withdrawn[0],
                total(&l.pools[1]),
                total(&l.pools[0]),
                verdict(demoted)
            );
            ok &= demoted;
        }
        // On: the reset restored the pool, once, by the bytes the demotion freed.
        let restored = l_on.withdrawn[1] == 0
            && l_on.pools[2] == l_on.pools[0]
            && l_on.stats.fills == 1
            && l_on.stats.fill_bytes == l_on.gave.freed
            && l_on.stats.held == 1
            && l_on.seeded >= l_on.gave.slot_layers as u64
            && l_on.mapped[1] < l_on.mapped[0];
        println!(
            "{WHAT} on restored: {} slots a layer withdrawn, card experts {} of {}, stats {:?}, \
                {} experts seeded, rooms mapped {} B after {} B, the demotion freed {} B, moves {:?} {}",
            l_on.withdrawn[1],
            total(&l_on.pools[2]),
            total(&l_on.pools[0]),
            l_on.stats,
            l_on.seeded,
            l_on.mapped[1],
            l_on.mapped[0],
            l_on.gave.freed,
            l_on.moves,
            verdict(restored)
        );
        ok &= restored;
        // The reset that met a poisoned tier: held with its reason, the pool, the machine and the
        // seed as the long request left them, the poison lifted by the model after it; the
        // restore above is the next reset's.
        let Some(w) = l_on.walk.as_ref() else {
            return Err(format!("{WHAT}: the give-back's load ran no poisoned reset").into());
        };
        let waited = w.step_err.is_some()
            && w.poisoned == [true, false]
            && w.withdrawn[1] == w.withdrawn[0]
            && w.stats.fills == 0
            && w.stats.held == 1
            && w.seeded == 0
            && matches!(
                w.moves.last(),
                Some(bloomery_gpu::Elastic::Held { why, .. }) if why.contains("poisoned")
            )
            && !w
                .moves
                .iter()
                .any(|e| matches!(e, bloomery_gpu::Elastic::Fill { .. }));
        println!(
            "{WHAT} on poisoned reset: the step {:?}, tier poisoned before the reset {} and after \
             {}, {} slots a layer withdrawn after it (before {}), stats {:?}, {} seeded, moves {:?} {}",
            w.step_err,
            w.poisoned[0],
            w.poisoned[1],
            w.withdrawn[1],
            w.withdrawn[0],
            w.stats,
            w.seeded,
            w.moves,
            verdict(waited)
        );
        ok &= waited;
        ok &= on.packed == Some(true);
        // Off: the reset left everything as the long request did.
        let kept = l_off.withdrawn[1] == l_off.withdrawn[0]
            && l_off.pools[2] == l_off.pools[1]
            && l_off.stats.fills == 0
            && l_off.stats.held == 0
            && l_off.stats.boundary == 0
            && l_off.seeded == 0
            && l_off.mapped[1] == l_off.mapped[0];
        println!(
            "{WHAT} off kept: {} slots a layer withdrawn after the reset (before {}), card experts \
                {} (before {}), stats {:?}, {} seeded, rooms mapped {} B (before {}) {}",
            l_off.withdrawn[1],
            l_off.withdrawn[0],
            total(&l_off.pools[2]),
            total(&l_off.pools[1]),
            l_off.stats,
            l_off.seeded,
            l_off.mapped[1],
            l_off.mapped[0],
            verdict(kept)
        );
        ok &= kept;
        // The short request after the restore: no new demotion, the fresh load's ids and row.
        let diff = rel(&on.short.0, &fresh.short.0);
        let same =
            on.short.1 == fresh.short.1 && diff <= FLOOR_REL && on.gave_after == l_on.gave.times;
        println!(
            "{WHAT} short after the restore: ids {:?} against the fresh load's {:?}, rel {diff:.3e} \
             (band {FLOOR_REL:.1e}), gave back {} times of the long request's {} {}",
            on.short.1,
            fresh.short.1,
            on.gave_after,
            l_on.gave.times,
            verdict(same)
        );
        ok &= same;
        println!(
            "{WHAT} short with the give-back off (printed, no verdict): ids {:?}, rel {:.3e}",
            off.short.1,
            rel(&off.short.0, &fresh.short.0)
        );
        Ok(ok)
    }

    /// Positions a context of the route trace holds ([`trace`]): a context of the corpus's ids.
    const TRACE_CHUNK: usize = 2048;
    /// The contexts the route trace holds: `$BLOOMERY_DATA/inkling2/corpus-<name>.ids` holds an
    /// ids file of 4,096.
    const TRACE_CHUNKS: usize = 2;

    /// The logits row's relative L2 from the vendor's at the prompt's last position.
    /// PIN(2026-11-23): 1.5 times the first run's 3.06e-2 (set `d`, 5 prompt ids, the Q2_K_XL
    /// mix; the Mini's real band at its Q4_K_XL mix is 1.2e-1).
    const LOGITS_BAND: f64 = 4.6e-2;

    /// The experts the plan keeps on the card at `CTX` on the gate plan ([`placement`]).
    /// PIN(2026-12-04): 1,563 — 33 on layers 0-26, 32 on 27-47 — beside [`HOST_EXPERTS`] on the
    /// host [derived in `crates/model/tests/inkling2_meta.rs`
    /// (`inkling2_small_reads_and_the_card_leg_takes_its_share`), the same machine's plan at this
    /// context: the headroom past the 1 GiB margin and the pass's reserve is 1,957,284 B, under
    /// one expert's 10,203,392 B, so the expert rule's 33rd round stops after layer 26]. The
    /// clause pinned no expert on the card before the down arm read the i-quants.
    const CARD_EXPERTS: u64 = 1_563;
    /// The plan's experts on the host at `CTX` on the gate plan. PIN(2026-12-04), with
    /// [`CARD_EXPERTS`]: 18,432 less the card's 1,563.
    const HOST_EXPERTS: u64 = 16_869;
    /// The plan's host expert bytes at `CTX` on the gate plan. PIN(2026-12-04), with
    /// [`CARD_EXPERTS`]: the file's routed bytes less the card's experts' (1,563 at 10,203,392 B
    /// in layers 0-39 and 13,768,704 B in 40-47).
    const HOST_BYTES: u64 = 182_142_950_400;

    /// The residency arm's history ([`history`]): the prose corpus's first [`RES_PROMPT`] ids as one
    /// prompt call, then [`RES_STEPS`] decode steps over the next ids, in windows of [`RES_WINDOW`]
    /// (the decisive probe's step 96, read in windows of 16).
    const RES_PROMPT: usize = 128;
    const RES_STEPS: usize = 96;
    const RES_WINDOW: usize = 16;

    /// The stream clauses' prompt ([`xstream_arm`]): two of the pass's 512-row walks, so the
    /// second walk meets the pool the first one's pick left.
    const XS_PROMPT: usize = 1024;
    /// The routed experts a visit picks.
    const XS_USED: usize = 8;
    /// The band of the admit call's last logits row against the off call's under the forced host
    /// table, by relative L2: the off call's slots all run on the host's dots and the admit
    /// call's all on the card's route GEMMs, so the rows differ by the host dots' own grid, the
    /// difference `gate_inkling2_mix`'s `PASS_HOST_REL` holds on the Mini's pass (every slot on
    /// the host against every slot on the card, 8.9e-3 to 1.24e-2, pinned at 1.9e-2).
    /// PIN(2026-12-07) [provisional — the Small's first run]: that band, the Small's i-quant mix
    /// not yet measured under it.
    const XS_REL: f64 = 1.9e-2;

    /// One implementation's logit deviation from the other's, in logit units: the σ of the
    /// teacher-forced argmax pin.
    /// PIN(2026-11-23): 1.5 times the first run's σ̂ of 0.190 (set `d`'s greedy table, 31 steps).
    const SIGMA: f64 = 0.285;

    /// One set's prompt, its tables and the vendor's logits at the prompt's last position.
    struct Set {
        prompt: Vec<u32>,
        top: Vec<Top>,
        greedy: Greedy,
        logits: Vec<f32>,
    }

    /// The last row of `n` values of node `name`'s last occurrence (a ubatch an occurrence).
    fn last_row(man: &RefManifest, name: &str, n: usize) -> Result<Vec<f32>, GateError> {
        let mut occ = 0u32;
        while man.tensor(name, occ + 1).is_ok() {
            occ += 1;
        }
        let row = man.tensor(name, occ)?;
        let all = ref_tensor_logical_in(&man.dir, row)?;
        if all.len() < n || !all.len().is_multiple_of(n) {
            return Err(format!("{name} occurrence {occ} is {:?}, not rows of {n}", row.ne).into());
        }
        Ok(all[all.len() - n..].to_vec())
    }

    fn open_set(name: &'static str) -> Result<Set, GateError> {
        let man = RefManifest::open(&small::LCPP.path(name), &small::LCPP)?;
        let prompt: Vec<u32> = prompt_tables::tokens(&man)?.to_vec();
        let vocab = man.tensor("result_output", 0)?.ne[0] as usize;
        let set = Set {
            top: prompt_tables::topk(&man)?,
            greedy: prompt_tables::greedy(&man)?,
            logits: last_row(&man, "result_output", vocab)?,
            prompt,
        };
        if set.greedy.ids.is_empty() || set.greedy.margins.len() != set.greedy.ids.len() {
            return Err(format!(
                "{name}: a greedy table of {} ids and {} margins",
                set.greedy.ids.len(),
                set.greedy.margins.len()
            )
            .into());
        }
        let need = set.prompt.len() + set.greedy.ids.len();
        if need > CTX {
            return Err(format!("{name}: {need} positions, the gate's stores hold {CTX}").into());
        }
        Ok(set)
    }

    /// The expected disagreements at a vendor margin of [`MARGIN_FLOOR`] or more under the
    /// Gaussian model at `sigma`, and the pin: the expectation and three standard deviations.
    fn forced_pin(margins: &[f32], sigma: f64) -> (f64, usize) {
        let sigma_pair = sigma * std::f64::consts::SQRT_2;
        let expected: f64 = margins
            .iter()
            .filter(|&&m| m >= MARGIN_FLOOR)
            .map(|&m| std_normal_cdf(-f64::from(m) / sigma_pair))
            .sum();
        (expected, (expected + 3.0 * expected.sqrt()).ceil() as usize)
    }

    /// The RMS of the two logits rows' difference, in logit units.
    fn sigma_hat(ours: &[f32], theirs: &[f32]) -> f64 {
        let n = theirs.len().max(1) as f64;
        (ours
            .iter()
            .zip(theirs)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / n)
            .sqrt()
    }

    /// Clause `small_placement_splits_the_experts`: the plan's card counts and host bytes against
    /// the pin, and the loaded body's hosted layers and card experts against the plan.
    fn placement(
        inputs: &Inputs,
        plan: &model::placement::Plan<'_>,
        m: Option<&GpuModel<Body>>,
    ) -> Result<bool, GateError> {
        let n_l: u64 = plan.n_l.iter().sum();
        let (lo, hi) = (
            plan.n_l.iter().copied().min().unwrap_or(0),
            plan.n_l.iter().copied().max().unwrap_or(0),
        );
        let routed: u64 = inputs
            .model
            .tensors
            .iter()
            .filter(|t| t.role == Role::RoutedExperts)
            .map(|t| t.file_bytes)
            .sum();
        let host_bytes = plan.host.expert_bytes;
        let card_bytes = routed.saturating_sub(host_bytes);
        let (hosted, on_card) = match m {
            None => (0, 0),
            Some(m) => {
                let p = m
                    .body(NAME)?
                    .placed()
                    .ok_or("the load has no placed side")?;
                (
                    (0..inputs.hp.n_layer).filter(|&l| p.hosted(l)).count(),
                    (0..inputs.hp.n_layer).map(|l| p.n_card(l)).sum::<usize>(),
                )
            }
        };
        let n_expert = inputs.hp.n_expert as u64;
        let split = lo > 0 && hi < n_expert && hi - lo <= 1;
        let pinned =
            (n_l, plan.host.experts, host_bytes) == (CARD_EXPERTS, HOST_EXPERTS, HOST_BYTES);
        let pass = split
            && pinned
            && (m.is_none() || (hosted == inputs.hp.n_layer && on_card as u64 == n_l));
        println!(
            "small_placement_splits_the_experts layers={} n_l={lo}..{hi} of {n_expert} \
             card_experts={n_l} card_expert_bytes={card_bytes} host_expert_bytes={host_bytes} \
             host_experts={} routed_bytes={routed} loaded={} hosted_layers={hosted} {}",
            inputs.hp.n_layer,
            plan.host.experts,
            m.is_some(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause `small_decode_is_vendors` on set `s`.
    fn decode(m: &mut GpuModel<Body>, s: &Set) -> Result<bool, GateError> {
        m.set_mode(StepMode::Graph);
        m.reset()?;
        let t = std::time::Instant::now();
        let first = m.step(&s.prompt)?;
        let prompt_s = t.elapsed().as_secs_f64();
        let logits = m.logits()?;
        let ours = logits
            .get(..s.logits.len())
            .ok_or("the logits row is shorter than the vendor's")?;
        let lr = rel(ours, &s.logits);
        let sigma_hat = sigma_hat(ours, &s.logits);
        let logits_ok = lr <= LOGITS_BAND;
        println!(
            "small_decode_is_vendors ids={} logits_rel={lr:.3e} band={LOGITS_BAND:.1e} \
             sigma_hat={sigma_hat:.3} prompt_s={prompt_s:.1} {}",
            s.prompt.len(),
            verdict(logits_ok)
        );
        let mut table = vec![first];
        let before = m
            .body(NAME)?
            .placed()
            .ok_or("no placed side")?
            .hybrid()
            .stats();
        let t = std::time::Instant::now();
        for &id in &s.greedy.ids[..s.greedy.ids.len() - 1] {
            table.push(m.step(&[id])?);
        }
        let steps = s.greedy.ids.len() - 1;
        let step_s = t.elapsed().as_secs_f64();
        let after = m
            .body(NAME)?
            .placed()
            .ok_or("no placed side")?
            .hybrid()
            .stats();
        // The step's split: the host leg's wall (go seen to signal) against the step's.
        let (served, leg_s) = (
            after.served - before.served,
            (after.leg_ns - before.leg_ns) as f64 * 1e-9,
        );
        println!(
            "small_decode_is_vendors split step_ms={:.1} host_leg_ms={:.1} served_per_step={} \
             leg_ms_per_service={:.3} go_early={}/{} straggle_ms_per_step={:.2}",
            step_s * 1e3 / steps as f64,
            leg_s * 1e3 / steps as f64,
            served / steps as u64,
            leg_s * 1e3 / served.max(1) as f64,
            after.go_early - before.go_early,
            served,
            (after.straggle_ns - before.straggle_ns) as f64 * 1e-6 / steps as f64,
        );
        let vendor = GreedyRow {
            id: 0,
            n_tokens: s.prompt.len(),
            argmax: s.top.first().map_or(u32::MAX, |t| t.id),
            top5: s.top.iter().take(5).map(|t| t.id).collect(),
            gen_ids: s.greedy.ids.clone(),
            gen_margins: s.greedy.margins.clone(),
        };
        let report = compare_forced(&[table], &[vendor], MARGIN_FLOOR);
        let (expected, pin) = forced_pin(&s.greedy.margins, SIGMA);
        let forced_ok = report.disagree_ge_floor <= pin;
        println!(
            "small_decode_is_vendors forced positions={} disagree={} buckets={:?} ge_floor={} \
             expected {expected:.2} pin {pin} steps={steps} step_s={step_s:.2} {}",
            report.positions,
            report.disagree.len(),
            report.buckets,
            report.disagree_ge_floor,
            verdict(forced_ok)
        );
        m.set_mode(StepMode::Eager);
        Ok(logits_ok && forced_ok)
    }

    /// `counts.tsv` of the router set at `dir` (`tools/ref/router_trace.cpp`'s layout, which
    /// `tools/ref/router-coverage.py` reads beside the topk files): `layer expert count` for every
    /// (layer, expert) pair, zeros included, each layer counted from its `topk-<layer>.u16` of
    /// `rows` positions × `used` ids.
    fn write_counts(
        dir: &Path,
        (layers, experts): (usize, usize),
        (rows, used): (u64, usize),
    ) -> Result<(), GateError> {
        let mut text = String::from("# layer\texpert\tcount\n");
        for l in 0..layers {
            let path = dir.join(format!("topk-{l}.u16"));
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            if bytes.len() != rows as usize * used * 2 {
                return Err(format!(
                    "{}: {} bytes, not {rows} positions x {used} ids of u16",
                    path.display(),
                    bytes.len()
                )
                .into());
            }
            let mut counts = vec![0u64; experts];
            for id in bytes.as_chunks::<2>().0 {
                let id = usize::from(u16::from_le_bytes(*id));
                let count = counts.get_mut(id).ok_or_else(|| {
                    format!(
                        "{path}: expert {id} at or past the file's {experts}",
                        path = path.display()
                    )
                })?;
                *count += 1;
            }
            for (e, count) in counts.iter().enumerate() {
                text.push_str(&format!("{l}\t{e}\t{count}\n"));
            }
        }
        let path = dir.join("counts.tsv");
        Ok(std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?)
    }

    /// [`host`] for a scope where a `host` binding shadows it.
    fn tier_of(m: &mut GpuModel<Body>) -> Result<&mut Hybrid<HostRun>, GateError> {
        host(m)
    }

    /// The placed side's host tier of `m`, the tier that writes a route trace.
    fn host(m: &mut GpuModel<Body>) -> Result<&mut Hybrid<HostRun>, GateError> {
        Ok(m.body_parts(NAME)?
            .2
            .placed_mut()
            .ok_or("the load has no placed side")?
            .hybrid_mut())
    }

    /// Clause `small_route_trace`: the corpus `dir`'s last `-` word names (`prose`, `code`) through
    /// [`TRACE_CHUNKS`] contexts of [`TRACE_CHUNK`] ids, each id one step with the host tier's route
    /// trace attached (`HostTier::attach_route_trace` through `Body::placed_mut`, a call row a
    /// context), then the trace finished and [`write_counts`] over its files: a router set
    /// `tools/ref/router-coverage.py` reads. The clause holds when every position is on disk.
    fn trace(m: &mut GpuModel<Body>, dir: &Path, hp: &Hparams) -> Result<bool, GateError> {
        let corpus = dir
            .file_name()
            .and_then(|w| w.to_str())
            .and_then(|w| w.rsplit('-').next())
            .filter(|w| matches!(*w, "prose" | "code"))
            .ok_or_else(|| {
                format!(
                    "{NAME}: BLOOMERY_ROUTE_TRACE={} names no corpus: the set's last word is \
                     `prose` or `code`",
                    dir.display()
                )
            })?;
        let corpus_ids = data_dir()
            .join("inkling2")
            .join(format!("corpus-{corpus}.ids"));
        let ids = read_ids(&corpus_ids, TRACE_CHUNK * TRACE_CHUNKS, hp.n_vocab_unpadded)?;
        let on_card: usize = (0..hp.n_layer)
            .map(|l| -> Result<usize, GateError> {
                Ok(m.body(NAME)?.placed().map_or(0, |p| p.n_card(l)))
            })
            .sum::<Result<usize, GateError>>()?;
        let trace = RouteTrace::create(
            dir,
            TraceHeader {
                model: PathBuf::from(small::MODEL),
                arch: Arch::Inkling2.name().to_owned(),
                build: format!("bloomery-gpu-gates {}", env!("CARGO_PKG_VERSION")),
                n_expert: hp.n_expert,
                n_used: hp.n_used[0],
                first_layer: 0,
                n_layer: hp.n_layer,
                extra: vec![
                    ("ids".to_owned(), corpus_ids.display().to_string()),
                    ("chunk".to_owned(), TRACE_CHUNK.to_string()),
                    ("card_experts".to_owned(), on_card.to_string()),
                ],
            },
        )?;
        host(m)?.attach_route_trace(trace)?;
        m.set_mode(StepMode::Graph);
        let t = std::time::Instant::now();
        for k in 0..TRACE_CHUNKS {
            m.reset()?;
            host(m)?.route_prompt(0, TRACE_CHUNK)?;
            for &id in &ids[k * TRACE_CHUNK..(k + 1) * TRACE_CHUNK] {
                m.step(&[id])?;
            }
        }
        let trace = host(m)?
            .take_route_trace()
            .ok_or("the route trace was detached under the run")?;
        let rows = trace.finish()?;
        let step_ms = t.elapsed().as_secs_f64() * 1e3 / rows as f64;
        m.set_mode(StepMode::Eager);
        write_counts(dir, (hp.n_layer, hp.n_expert), (rows, hp.n_used[0]))?;
        let pass = rows as usize == TRACE_CHUNK * TRACE_CHUNKS;
        println!(
            "small_route_trace dir={} corpus={corpus} contexts={TRACE_CHUNKS} chunk={TRACE_CHUNK} \
             positions={rows} layers={} experts={} used={} card_experts={on_card} \
             step_ms={step_ms:.2} {}",
            dir.display(),
            hp.n_layer,
            hp.n_expert,
            hp.n_used[0],
            verdict(pass)
        );
        Ok(pass)
    }

    /// The routed bytes an expert of layer `l` takes in the file: the layer's routed stacks'
    /// bytes over the experts of a stack, each stack a whole number of experts' bytes.
    fn expert_file_bytes(inputs: &Inputs, l: usize) -> Result<u64, GateError> {
        let n = inputs.hp.n_expert as u64;
        let mut total = 0u64;
        for t in inputs.model.tensors.iter().filter(|t| {
            t.role == Role::RoutedExperts && t.layer == Some(l) && t.name.ends_with("_exps.weight")
        }) {
            if t.file_bytes % n != 0 {
                return Err(format!(
                    "{NAME}: {} is {} B over {n} experts: not a whole number of bytes each",
                    t.name, t.file_bytes
                )
                .into());
            }
            total += t.file_bytes / n;
        }
        Ok(total)
    }

    /// Clause `small_residency_started` on the `mid` load `m` of `plan` under `word`: the machine
    /// and its source exist; every layer the plan gives card experts stages three parts (gate half,
    /// up half, down) that make the layer's routed bytes an expert, the halves equal; each such
    /// layer's seed is the plan's card experts less the spares, in id order.
    fn started(
        m: &GpuModel<Body>,
        inputs: &Inputs,
        plan: &Plan<'_>,
        word: Residency,
    ) -> Result<bool, GateError> {
        let Residency::Mid { spares, .. } = word else {
            return Err(format!("{NAME}: the residency arm runs under a mid word").into());
        };
        let p = m
            .body(NAME)?
            .placed()
            .ok_or("the load has no placed side")?;
        let machine = p.hybrid().swap();
        let source = p.residency_source();
        let (mut layers, mut parts_ok, mut bytes_ok, mut seed_ok) = (0usize, true, true, true);
        if let (Some(machine), Some(source)) = (machine, source) {
            for l in 0..inputs.hp.n_layer {
                let n_l = plan.n_l.get(l).copied().unwrap_or(0) as usize;
                if n_l == 0 {
                    continue;
                }
                layers += 1;
                let parts = source.part_bytes(l);
                parts_ok &= parts.len() == 3 && parts[0] == parts[1];
                bytes_ok &= parts.iter().sum::<usize>() as u64 == expert_file_bytes(inputs, l)?;
                let want: Vec<u32> = (0..n_l.saturating_sub(spares) as u32).collect();
                seed_ok &= machine.seed(l)? == want;
            }
        }
        let pass =
            machine.is_some() && source.is_some() && layers > 0 && parts_ok && bytes_ok && seed_ok;
        println!(
            "small_residency_started machine={} source={} layers={layers} parts_gate_up_down={parts_ok} \
             bytes_are_the_experts={bytes_ok} seed_is_the_prefix_less_spares={seed_ok} {}",
            machine.is_some(),
            source.is_some(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// Clause `small_residency_static` after `after` (`the load`, `the reset`): every live expert's
    /// slot holds, part by part, the bytes the source holds for it ([`transform_check`] over no
    /// seed, so every live expert is read back).
    fn static_after(m: &GpuModel<Body>, after: &str) -> Result<bool, GateError> {
        let p = m
            .body(NAME)?
            .placed()
            .ok_or("the load has no placed side")?;
        let machine = p.hybrid().swap().ok_or("the mid load runs no machine")?;
        let source = p.residency_source().ok_or("the mid load holds no source")?;
        let layers: Vec<(usize, Vec<u32>)> = p
            .hybrid()
            .slots()
            .layers()
            .map(|l| (l, Vec::new()))
            .collect();
        let (checked, bad) = transform_check(m.gpu(), machine, source, &layers)?;
        let ok = transform_verdict_after(after, checked, &bad, true);
        println!(
            "small_residency_static after {after}: {checked} live experts read back {}",
            verdict(ok)
        );
        Ok(ok)
    }

    /// What [`history`] read: the boundaries' (kind, rows kept), the flips the boundaries landed and
    /// made, and each window's host slots computed and layers served.
    struct Hist {
        passes: Vec<(PassKind, usize)>,
        landed: usize,
        made: usize,
        windows: Vec<(u64, u64)>,
    }

    /// The history: the residency and the stores back to their start, the boundaries' log armed,
    /// `ids[..RES_PROMPT]` as one prompt call (the pass), then [`RES_STEPS`] decode steps over the
    /// next ids (teacher-forced on the corpus), the host tier's counters read around each window.
    fn history(m: &mut GpuModel<Body>, ids: &[u32]) -> Result<Hist, GateError> {
        m.residency_reset()?
            .ok_or("the mid load has no machine to reset")?;
        m.reset()?;
        m.body_parts(NAME)?
            .2
            .placed_mut()
            .ok_or("the load has no placed side")?
            .log_residency(RES_STEPS + 8);
        m.set_mode(StepMode::Graph);
        m.prompt_pass(&ids[..RES_PROMPT])?;
        let mut windows = Vec::new();
        for w in 0..RES_STEPS / RES_WINDOW {
            let stats = |m: &GpuModel<Body>| -> Result<_, GateError> {
                Ok(m.body(NAME)?
                    .placed()
                    .ok_or("the load has no placed side")?
                    .hybrid()
                    .stats())
            };
            let before = stats(m)?;
            for &id in &ids[RES_PROMPT + w * RES_WINDOW..][..RES_WINDOW] {
                m.step(&[id])?;
            }
            let after = stats(m)?;
            windows.push((
                after.host_slots - before.host_slots,
                after.served - before.served,
            ));
        }
        m.set_mode(StepMode::Eager);
        let ended = m
            .body_parts(NAME)?
            .2
            .placed_mut()
            .ok_or("the load has no placed side")?
            .take_residency_passes();
        Ok(Hist {
            passes: ended.iter().map(|&(k, r)| (k, r.kept)).collect(),
            landed: ended.iter().map(|(_, r)| r.landed).sum(),
            made: ended.iter().map(|(_, r)| r.made).sum(),
            windows,
        })
    }

    /// The residency clauses after the load's own: `started` and `static` at the load, the history
    /// on the prose corpus's ids, `transform` over what its flips left live, `flips` and the passes
    /// the rule counted, the hit rate of each window printed, then `reset` and `static` again.
    fn residency_arm(
        m: &mut GpuModel<Body>,
        (inputs, plan): (&Inputs, &Plan<'_>),
        word: Residency,
    ) -> Result<bool, GateError> {
        let hp = &inputs.hp;
        let mut ok = started(m, inputs, plan, word)?;
        ok &= static_after(m, "the load")?;
        let corpus = data_dir().join("inkling2").join("corpus-prose.ids");
        let ids = read_ids(&corpus, RES_PROMPT + RES_STEPS, hp.n_vocab_unpadded)?;
        let h = history(m, &ids)?;
        for (w, &(host_slots, served)) in h.windows.iter().enumerate() {
            let picks = served * hp.n_used[0] as u64;
            println!(
                "small_residency_hit window={w} steps={}..{} picks={picks} host_slots={host_slots} \
                 hit={:.3}",
                w * RES_WINDOW,
                (w + 1) * RES_WINDOW,
                1.0 - host_slots as f64 / picks.max(1) as f64
            );
        }
        {
            let p = m
                .body(NAME)?
                .placed()
                .ok_or("the load has no placed side")?;
            let machine = p.hybrid().swap().ok_or("the mid load runs no machine")?;
            let source = p.residency_source().ok_or("the mid load holds no source")?;
            let layers = layer_seeds(machine, p.hybrid().slots().layers())?;
            let (checked, bad) = transform_check(m.gpu(), machine, source, &layers)?;
            ok &= transform_verdict_after("the history", checked, &bad, true);
        }
        let flips = h.made > 0 && h.landed > 0;
        let passes = passes_clause(&h.passes, RES_STEPS);
        println!(
            "small_residency_flips made={} landed={} {}",
            h.made,
            h.landed,
            verdict(flips)
        );
        ok &= flips && passes;
        let report = m
            .residency_reset()?
            .ok_or("the mid load has no machine to reset")?;
        {
            let p = m
                .body(NAME)?
                .placed()
                .ok_or("the load has no placed side")?;
            let machine = p.hybrid().swap().ok_or("the mid load runs no machine")?;
            let layers = seeds(machine, p.hybrid().slots().layers())?;
            ok &= c7_clause(&report, machine, &layers);
        }
        ok &= static_after(m, "the reset")?;
        Ok(ok)
    }

    /// One prompt call of the stream clauses: the logits rows at each walk's last row, the id it
    /// returned, the host tier's batch slots it served, and the stream's picks and end.
    struct XsCall {
        rows: Vec<Vec<f32>>,
        id: u32,
        host_slots: u64,
        picks: Vec<(usize, CallPick)>,
        end: Option<CallReport>,
    }

    /// One visit's picks of `per_visit` (a visit's [`XS_USED`] after another) at each of `rows`
    /// positions, the layout `Body::force_pass_picks` reads.
    fn repeated<T: Copy>(per_visit: &[T], rows: usize) -> Vec<T> {
        per_visit
            .chunks(XS_USED)
            .flat_map(|c| (0..rows).flat_map(move |_| c.iter().copied()))
            .collect()
    }

    /// `ids` as one prompt call from position 0 under the stream word `mode`, the machine back at
    /// its seed first ([`GpuModel::residency_reset`]), every visit's picks forced to `forced` (one
    /// visit's picks, repeated at every position) when given.
    fn xs_call(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        mode: XMode,
        forced: Option<&(Vec<u32>, Vec<f32>)>,
        vocab: usize,
    ) -> Result<XsCall, GateError> {
        m.residency_reset()?
            .ok_or("the mid load has no machine to reset")?;
        m.reset()?;
        {
            let (gpu, _, body) = m.body_parts(NAME)?;
            body.set_xstream(gpu, mode)?;
            if let Some((fids, fw)) = forced {
                let (fids, fw) = (repeated(fids, ids.len()), repeated(fw, ids.len()));
                body.force_pass_picks(gpu, (&fids, &fw), ids.len())?;
            }
        }
        let slots = |m: &GpuModel<Body>| -> Result<u64, GateError> {
            Ok(m.body(NAME)?
                .placed()
                .ok_or("the load has no placed side")?
                .hybrid()
                .stats()
                .batch_host_slots)
        };
        let before = slots(m)?;
        let walk = m.body(NAME)?.pass_rows().max(1);
        let kept: Vec<usize> = (walk - 1..ids.len()).step_by(walk).collect();
        let called = m.prompt_pass_scored(ids, &kept);
        let body = m.body_parts(NAME)?.2;
        body.unforce_pass_picks();
        let (picks, end) = body.take_pick_records();
        let (id, rows) = called?;
        let rows = rows
            .into_iter()
            .map(|r| Ok(r.get(..vocab).ok_or("a short logits row")?.to_vec()))
            .collect::<Result<_, GateError>>()?;
        Ok(XsCall {
            rows,
            id,
            host_slots: slots(m)? - before,
            picks,
            end,
        })
    }

    /// The stream clauses on the mid load (`BLOOMERY_XSTREAM=admit` through
    /// [`XStreamBody::set_xstream`], as the seat sets it): [`XS_PROMPT`] ids of the prose corpus
    /// as one prompt call under `off`, then under `admit`, each from the machine's seed.
    /// - `small_xstream_forced`: every visit's picks forced to the same eight host experts (the
    ///   top ids, which no seed holds): under `off` the host serves every slot of every visit;
    ///   under `admit` the first walk's pick admits them at every layer before its card route, so
    ///   the host serves none, the call keeps its placement (a call from position 0 returns
    ///   nothing), and the logits row at each walk's last row is within [`XS_REL`] of the off
    ///   call's, the call's id the same. The first walk's row is the one a pick that lands after
    ///   its card route would leave wrong (the second walk meets the experts already resident).
    /// - `small_xstream_transform`: after that call every expert its admits left live holds in
    ///   its slot the bytes the source holds for it.
    /// - `small_xstream_admit`: the router's own picks: the admit call serves fewer host slots
    ///   than the off call and admits experts; the card's share of the picks for each, the admits
    ///   and their bytes are printed, judged by no band.
    ///
    /// The machine is reset to its seed after, and the stream set back to `off`.
    fn xstream_arm(m: &mut GpuModel<Body>, hp: &Hparams) -> Result<bool, GateError> {
        let vocab = hp.n_vocab_unpadded;
        let corpus = data_dir().join("inkling2").join("corpus-prose.ids");
        let ids = read_ids(&corpus, XS_PROMPT, vocab)?;
        let visits = m.body(NAME)?.visit_table().len();
        let rows = m.body(NAME)?.pass_rows();
        let all = (ids.len() * visits * XS_USED) as u64;
        let mut ok = true;
        // The forced host table: ids n_expert - 8 .. n_expert at every visit, weights (k + 1) / 36.
        let top = hp.n_expert as u32;
        let table: (Vec<u32>, Vec<f32>) = (
            (0..visits)
                .flat_map(|_| top - XS_USED as u32..top)
                .collect(),
            (0..visits)
                .flat_map(|_| (1..=XS_USED).map(|k| k as f32 / 36.0))
                .collect(),
        );
        let off = xs_call(m, &ids, XMode::Off, Some(&table), vocab)?;
        let on = xs_call(m, &ids, XMode::Admit, Some(&table), vocab)?;
        let admitted: usize = on.picks.iter().map(|(_, p)| p.admitted).sum();
        let kept = on.end.as_ref().is_some_and(|r| r.kept);
        // The largest over the walks' last rows of the two calls' relative L2.
        let worst = |a: &XsCall, b: &XsCall| {
            if a.rows.len() != b.rows.len() || a.rows.is_empty() {
                return f64::INFINITY;
            }
            a.rows
                .iter()
                .zip(&b.rows)
                .map(|(x, y)| rel(x, y))
                .fold(0.0, f64::max)
        };
        let lr = worst(&on, &off);
        let forced = off.host_slots == all
            && on.host_slots == 0
            && admitted > 0
            && kept
            && lr <= XS_REL
            && on.id == off.id;
        println!(
            "small_xstream_forced rows={} pass_rows={rows} host_slots off={} admit={} of {all} \
             admitted={admitted} kept={kept} walk_rows={} max_logits_rel={lr:.3e} \
             band={XS_REL:.1e} id off={} admit={} {}",
            ids.len(),
            off.host_slots,
            on.host_slots,
            on.rows.len(),
            off.id,
            on.id,
            verdict(forced)
        );
        ok &= forced;
        {
            let p = m
                .body(NAME)?
                .placed()
                .ok_or("the load has no placed side")?;
            let machine = p.hybrid().swap().ok_or("the mid load runs no machine")?;
            let source = p.residency_source().ok_or("the mid load holds no source")?;
            let layers = layer_seeds(machine, p.hybrid().slots().layers())?;
            let (checked, bad) = transform_check(m.gpu(), machine, source, &layers)?;
            let t = transform_verdict_after("the forced admit call", checked, &bad, true);
            println!(
                "small_xstream_transform {checked} admitted experts read back {}",
                verdict(t)
            );
            ok &= t;
        }
        let off = xs_call(m, &ids, XMode::Off, None, vocab)?;
        let on = xs_call(m, &ids, XMode::Admit, None, vocab)?;
        let admitted: usize = on.picks.iter().map(|(_, p)| p.admitted).sum();
        let bytes: u64 = on.picks.iter().map(|(_, p)| p.bytes).sum();
        let share = |h: u64| 1.0 - h as f64 / all as f64;
        let natural = on.host_slots < off.host_slots && admitted > 0;
        println!(
            "small_xstream_admit rows={} card_share off={:.3} admit={:.3} host_slots off={} \
             admit={} admitted={admitted} admit_bytes={bytes} picks={} max_logits_rel={:.3e} \
             id off={} admit={} {}",
            ids.len(),
            share(off.host_slots),
            share(on.host_slots),
            off.host_slots,
            on.host_slots,
            on.picks.len(),
            worst(&on, &off),
            off.id,
            on.id,
            verdict(natural)
        );
        ok &= natural;
        let (gpu, _, body) = m.body_parts(NAME)?;
        body.set_xstream(gpu, XMode::Off)?;
        m.residency_reset()?
            .ok_or("the mid load has no machine to reset")?;
        ok &= static_after(m, "the stream clauses' reset")?;
        Ok(ok)
    }

    /// Clause `small_residency_holds`: [`GpuModel::<Body>::residency_hold`] over this gate's plan
    /// answers no hold (so the default word is the pair rule's), and over the same plan carrying
    /// each fact answers that fact's: `inputs` with a loop of two passes over the file's layers
    /// (none: the tally counts each visit), a host tier that does not read its set in (`host_unpopulated`), and a
    /// plan whose stage card has no headroom (`no_pass_buffers`).
    fn holds((inputs, plan): (&Inputs, &Plan<'_>), host: &HostCfg) -> Result<bool, GateError> {
        let hp = &inputs.hp;
        let mut looped = inputs.clone();
        looped.hp.loop_ = Some(Loop {
            core_start: 0,
            core_end: hp.n_layer,
            passes: 2,
            gate_rank: 1,
        });
        let unpopulated = HostCfg {
            populate: false,
            ..*host
        };
        let mut fixed = inputs.clone();
        if let Some(t) = fixed.model.tensors.iter_mut().find(|t| {
            t.role == model::placement::Role::RoutedExperts
                && t.layer
                    .and_then(|l| plan.n_l.get(l))
                    .is_some_and(|&n| n > 0)
        }) {
            t.ty = gguf::GgmlType::MXFP8;
        }
        // No room for the pass: the headroom gone and the prompt term the plan counts the pass's
        // own buffers in ([`Inputs::plan`]) given back to it, so what is left is none.
        let mut tight = plan.clone();
        let stage = tight.cards.first_mut().ok_or("the plan holds no card")?;
        stage.headroom_bytes = -i128::from(stage.prompt_bytes);
        let here = GpuModel::<Body>::residency_hold(inputs, plan, host)?;
        let looped = GpuModel::<Body>::residency_hold(&looped, plan, host)?;
        let fixed = GpuModel::<Body>::residency_hold(&fixed, plan, host)?;
        let unpopulated = GpuModel::<Body>::residency_hold(inputs, plan, &unpopulated)?;
        let tight = GpuModel::<Body>::residency_hold(inputs, &tight, host)?;
        let pass = here.is_none()
            && looped.is_none()
            && fixed == Some(ResidencyHold::FixedStacks)
            && unpopulated == Some(ResidencyHold::HostUnpopulated)
            && tight == Some(ResidencyHold::NoPassBuffers);
        println!(
            "small_residency_holds this_plan={here:?} two_passes={looped:?} \
             fixed_stacks={fixed:?} host_not_read_in={unpopulated:?} no_headroom={tight:?} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    /// The default arm's word: with `BLOOMERY_RESIDENCY` unset, what the Inkling 2 seat's mixed
    /// load of this plan runs, resolved as the seat resolves it before any load (the seat's
    /// `placed_residency`): the first fact that keeps the machine off the load
    /// ([`GpuModel::<Body>::residency_hold`]; under one, `Levers::residency_held`), else the pair
    /// rule's two calls the seat's `tiered::residency_pick` makes — `Levers::residency_at` at a
    /// serving placement, then `residency::at_plan` over the plan. Clause `small_residency_lever`:
    /// the `residency lever` record, printed as the seat prints it and read back through its
    /// kind, says the serving word and `place`. Clause [`holds`] beside it. A red one ends the
    /// gate before the load.
    fn default_word(
        levers: &Levers,
        (inputs, plan): (&Inputs, &Plan<'_>),
    ) -> Result<ResidencyPick, GateError> {
        let host = levers.host();
        let mut ok = true;
        if tier::run_clause("small_residency_holds", Tag::FileBound)? {
            ok &= holds((inputs, plan), &host)?;
        }
        let pick = match GpuModel::<Body>::residency_hold(inputs, plan, &host)? {
            Some(hold) => levers.residency_held(hold)?,
            None => residency::at_plan(
                UnhostedPool::NotCarried,
                plan,
                0,
                levers.residency_at(ResidencyAt {
                    serving_place: true,
                    ..ResidencyAt::FIXED
                }),
            )?,
        };
        let line = record::residency_lever(pick).line();
        println!("{line}");
        if let Some(detail) = pick.why.detail() {
            println!("{detail}");
        }
        if tier::run_clause("small_residency_lever", Tag::FileBound)? {
            let read = record::Log::of(&line, &[&record::RESIDENCY_LEVER])
                .all(&record::RESIDENCY_LEVER)?
                .first()
                .cloned()
                .ok_or("the residency lever record did not read back")?;
            let (word, why) = (read.word("residency")?, read.word("why")?);
            let on = (word, why) == (RESIDENCY_SERVING, ResidencyWhy::Place.name());
            println!(
                "small_residency_lever residency={word} why={why} {}",
                verdict(on)
            );
            ok &= on;
        }
        if !ok {
            return Err(checks_failed());
        }
        Ok(pick)
    }

    pub fn run() -> Result<(), GateError> {
        if !tier::run_clause("small_placement_splits_the_experts", Tag::FileBound)? {
            return Ok(());
        }
        let levers = bloomery_levers::at_main(&[
            CARD_BUDGET,
            HOST_POPULATE,
            HOST_LOCK,
            CARD_DONTNEED,
            R8,
            RESIDENCY,
            ROUTE_TRACE,
        ])?;
        let split = Split::open(small::MODEL).map_err(|e| format!("open {}: {e}", small::MODEL))?;
        expect_arch(&split, Arch::Inkling2, RECIPE)?;
        let inputs = Inputs::read(&split).map_err(|e| format!("{NAME}: the file: {e}"))?;
        let set = open_set(small::D)?;
        gate_card::init()?;
        let machine = gate_card::plan_gate(inputs.model.layers);
        let plan = inputs
            .plan(
                &machine,
                CTX as u64,
                &PlanLevers::default(),
                bloomery_gpu::NATIVE_FP4,
            )
            .map_err(|e| format!("{NAME}: the plan: {e}"))?;
        let mut ok = placement(&inputs, &plan, None)?;
        if !ok {
            return Err(checks_failed());
        }
        let t = std::time::Instant::now();
        // The arm: the lever's word as set, or unset, the seat's default for its mixed load.
        let residency = match levers.residency() {
            Some(word) => Residency::parse(word)?,
            None => {
                let pick = default_word(&levers, (&inputs, &plan))?;
                Residency::parse(pick.word)?
            }
        };
        let mut m = match GpuModel::<Body>::open_placed_with(
            split,
            &plan,
            &inputs,
            0,
            levers.host(),
            residency,
        ) {
            Ok(m) => m,
            Err(e) => {
                println!("opens {e} {}", verdict(false));
                return Err(e.into());
            }
        };
        println!(
            "{NAME}: device {}, resident_bytes={} ctx={CTX}, opened in {:.1} s",
            m.body_parts(NAME)?.0.device_name()?,
            m.resident_bytes(),
            t.elapsed().as_secs_f64()
        );
        ok &= placement(&inputs, &plan, Some(&m))?;
        if tier::run_clause("small_decode_is_vendors", Tag::Oracle)? {
            ok &= decode(&mut m, &set)?;
        }
        if let Some(dir) = levers.route_trace()
            && tier::run_clause("small_route_trace", Tag::FileBound)?
        {
            ok &= trace(&mut m, dir, &inputs.hp)?;
        }
        if matches!(residency, Residency::Mid { .. })
            && tier::run_clause("small_residency_machine", Tag::FileBound)?
        {
            ok &= residency_arm(&mut m, (&inputs, &plan), residency)?;
        }
        if matches!(residency, Residency::Mid { .. })
            && tier::run_clause("small_xstream", Tag::FileBound)?
        {
            ok &= xstream_arm(&mut m, &inputs.hp)?;
        }
        let grows = matches!(residency, Residency::Mid { .. })
            && tier::run_clause("small_floor_grows_by_demotion", Tag::FileBound)?;
        let gives = matches!(residency, Residency::Mid { .. })
            && tier::run_clause("small_floor_gives_back", Tag::FileBound)?;
        if grows || gives {
            // The gate's load leaves the card before the floor clauses' loads take it.
            drop(m);
        }
        if grows {
            ok &= floor_grows_by_demotion((&inputs, &machine), levers.host(), residency)?;
        }
        if gives {
            ok &= floor_gives_back((&inputs, &machine), levers.host(), residency)?;
        }
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: {NAME}: every layer's experts split between the card ({CARD_EXPERTS}) and the \
             host ({HOST_EXPERTS}); set d's logits row within its band and the teacher-forced \
             argmax disagreements within the pin{}{}{}",
            if levers.route_trace().is_some() {
                "; the route trace complete"
            } else {
                ""
            },
            if matches!(residency, Residency::Mid { .. }) {
                "; the residency machine's slots hold the source's bytes after the load, the \
                 history and the reset; the prompt stream's admits take the host's slots to the \
                 card; a session past the K/V floor gives card experts back for its pages"
            } else {
                ""
            },
            if levers.residency().is_none() {
                "; unset, the residency lever record mid-p0-s1 why=place, and the load serves \
                 under that word"
            } else {
                ""
            }
        );
        Ok(())
    }
}
