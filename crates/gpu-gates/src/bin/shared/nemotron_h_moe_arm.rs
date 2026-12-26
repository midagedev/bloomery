//! The arm harness of the nemotron_h_moe card gates (`gate_nemotron_h_moe_card32`,
//! `gate_nemotron_h_moe_folder`): one placed load of a model on one card, its eager walk and its
//! replay, and the readings every arm gets, its last logits against the host arm's
//! ([`near_host`]) and its prompt path against its own steps ([`prompt_arm`]): the pass with its
//! routed act columns at q8, the form the steps read, so the two compare like with like, and where
//! the load holds native FP4 act columns the native pass against that q8 pass. A gate includes it
//! by `#[path]` (as `shared/e2e.rs` is) and holds what differs: where the model comes from, the
//! plan's levers, the cards, and its own clauses.

use crate::e2e::{Run, argmax, cosine, fresh, max_delta, or_fault, same, same_bits, second, walk};
use bloomery_gpu::NemotronHMoeModel;
use bloomery_gpu::model::StepMode;
use bloomery_gpu_gates::tier::Tier;
use bloomery_gpu_gates::{GateError, verdict};
use model::arch::nemotron_h_moe::hparams::Hparams;
use model::arch::nemotron_h_moe::place::{self as moe_place, Experts};
use model::placement::workstation::{self, CardSpec};
use model::placement::{Plan, PlanLevers};

pub type Model = NemotronHMoeModel;

/// The cosine the card arms' logits keep against the host arm's, and the prompt path's against
/// the steps': the e2e gate's floor.
pub const COSINE_FLOOR: f64 = 0.999;

/// The fixture variant that retypes every role a plain Q4_K_M file retypes at once (`cas5`,
/// `tools/fixture-variants.tsv`).
const CAS5: &str = "cas5";

/// The prompt-against-steps floor of the [`CAS5`] variant alone.
///
/// PIN(2026-12-19): the shared floor ([`COSINE_FLOOR`]) holds on each part of the map (cas5a, the
/// token embedding and the Mamba-2 projections, 0.99930; cas5b, the attention, 0.99998; cas5c, the
/// shared expert, 0.99996, all card-arm cosines at passes of 8 rows) and the combined map reads
/// 0.99898 (whole arm, passes of 8 rows) and 0.99896 (whole arm, one pass of the walk's 16 ids),
/// up to 4e-5 under it. Both arms quantize their activations alike (the 32-value blocks' and the
/// 128-value q8_1 blocks' `q8_quad` run the same arithmetic on the same values), so no grouping
/// separates them. They differ by the pass's chunked SSD scan, whose f16 products are within a
/// derived bound of the exact scan and not the steps' bits (`PassScan::Ssd`), and a retyped site's
/// int8 requantization turns that into code flips [derived by simulation: a relative 5e-4 on
/// Gaussian blocks flips codes by 0.27% rms of the block's range at 32 values and 0.31% at 128,
/// against the quantizer's own 0.5% and 0.65%]. The loss the retyped sites add is the same at
/// passes of 8 rows and at one pass of 16 (6.8e-4 and 6.4e-4 over the base fixture's) while the
/// base's own grows tenfold (2.0e-5 to 1.9e-4): a plateau set by the sites'
/// quantization noise, not by the pass's shape, and it grows with the roles retyped (cas5a alone
/// 6.8e-4, all three parts 1.0e-3). On the fixture's random weights (top-1 margins 0.005 to 0.1)
/// the combined map's plateau sits at the shared floor's edge; the floor here is the worst
/// measured loss (1.04e-3) at twice, 2e-3: 0.998. A defect the floor is for (a stale activation
/// form, a wrong group scale) moves the cosine by orders more (the Q4_K sites' q8_1 form left
/// stale on the prompt reads 0.0934 on the card arm and 0.0931 on the whole arm). No other
/// variant, the base fixture included, reads this.
const CAS5_PROMPT_FLOOR: f64 = 0.998;

/// The prompt-against-steps floor of the selected fixture variant `variant`.
fn prompt_floor_of(variant: Option<&str>) -> f64 {
    if variant == Some(CAS5) {
        CAS5_PROMPT_FLOOR
    } else {
        COSINE_FLOOR
    }
}

/// The prompt-against-steps floor of this run (`BLOOMERY_FIXTURE_VARIANT`); a malformed variant
/// reads the shared floor, and the tier's own check names it.
fn prompt_floor() -> f64 {
    let variant = refset::fixture::selected().ok().flatten();
    prompt_floor_of(variant.as_deref())
}

/// Walks the native clause ([`native_near_q8`]) reads at each pass size ([`native_pass`]): the
/// first is the walk every other clause runs.
pub const NATIVE_WALKS: usize = 8;

/// The cosine the median of the native pass's [`NATIVE_WALKS`] readings keeps against the q8
/// pass's at each pass size ([`COLS`] rows and the walk's [`PROMPT_LEN`] in one pass), in the tier
/// `tier`. The FP4 codes round a routed GEMM's input rows at about 15 times the q8 blocks' rms
/// [derived: E2M1 codes under UE4M3 scales a 16 values against q8 blocks of 32, a simulation over
/// 2^16 normal draws, 9.5 % on gate·up rows and 7.6 % on relu² rows against 0.5 % and 0.6 %], and
/// the routers read that noise: near-tied experts of about equal weight swap.
/// PIN(2026-12-19): new clause, measured on the RTX 5090 (sm_120a) at f8d42cde1. Real tier: over
/// 24 walks of 16 ids, passes of 1, 2, 4, 8 and 16 rows, both arms (240 readings), the last row's
/// kept set differs from the q8 pass's in 7.7 of the 23 MoE layers on average (0 to 17; the q8 pass
/// against the steps 0 to 5 on the gate's walk) and 1 - cos grows about 1.12 times a swap (median
/// 4.6e-4 at 0 to 2 swaps, 2.4e-3 at 15 to 17): it is log-normal over the walks, median 1.04e-3,
/// sigma 1.07, p99 1.1e-2, worst 1.58e-2 (cos 0.9842). One reading is therefore no instrument: a
/// 6.25 % error in the act columns' scales reads 1.2e-2 (whole arm) and 4.5e-3 (split arm) a
/// walk, inside that tail. The walks are independent draws, so the clause reads the median of 8
/// at each pass size, passes of [`COLS`] rows and one pass of the walk's 16 ids: per arm its log-sd
/// is 1.2533 sigma / sqrt(8). A second measurement with the 8-row pass added (24 walks a size, 96
/// readings) gives the fit medians and sigmas of one pass of 16 rows 7.8e-4 and 1.5e-3 (sigma 0.97
/// and 1.00, log-sd 0.43 and 0.44) and of passes of 8 rows 8.1e-4 and 1.6e-3 (sigma 1.07 and 0.95,
/// log-sd 0.48 and 0.42), split and whole. The two sizes read one band, so neither has a floor of
/// its own: 1 - 0.994 = 6e-3 sits 4.8 and 3.1 log-sds above the 16-row medians and 4.2 and 3.2
/// above the 8-row ones. The false red is per card and per kernel change, not per run: the walks
/// are fixed ids and a run repeats its readings, so the risk is the draw a changed card or kernel
/// makes anew, 1e-6 and 1e-3 (split, whole) at 16 rows and 1e-5 and 8e-4 at 8 [from the
/// log-normal fit, the RTX 5090 alone]. The defects it must see: act-scale errors of 6.25 % read
/// 1.3e-2 and 8.0e-3 as the median at 16 and at 8 rows on the whole arm (FAIL) and 4.3e-3 and
/// 3.7e-3 on the split arm (inside the band: red on the whole arm only), of 25 % 7.1e-2 at 16 rows
/// and of 2x 3.9e-1 (FAIL on both arms). Fixture tier, one MoE layer and no swap: fit medians
/// 4.8e-4 and 7.3e-4 at 16 rows (sigma 0.67 and 0.52) and 3.4e-4 and 5.8e-4 at 8 (sigma 0.82 and
/// 0.63); 1 - 0.9982 = 1.8e-3 sits 4.4 and 4.0 log-sds above the 16-row medians and 4.6 and 4.1
/// above the 8-row ones, and a 6.25 % scale defect reads 2.6e-3 and 2.5e-3 at 16 and 8 rows (whole
/// arm, FAIL) and 1.2e-3 and 9.7e-4 (split arm, inside the band). A defect inside the noise (a few
/// percent of one layer's scale) is the product kernels' gates: `gate_gemm`'s `nvfp4_native` (the
/// gate·up input's producer and the product, exact sums) and `g32_relu_sqr` (the down input's
/// relu² quantizer and its FP4 planes, bit for bit).
pub const fn native_floor(tier: Tier) -> f64 {
    match tier {
        Tier::Real => 0.994,
        Tier::Fixture => 0.9982,
    }
}

/// The cosine the worst single walk of the native pass keeps against the q8 pass's at each pass
/// size, in the tier `tier`: a floor under every reading beside the median's ([`native_floor`]),
/// for a walk that reads garbage while the others read well. The readings are also all finite: a
/// NaN reading is red whatever the others say.
/// PIN(2026-12-19): the 1e-4 upper tail of the log-normal fit of 1 - cos, z = 3.72 above its
/// median at sigma. Real tier, both arms and sizes pooled: the 240 readings of [`native_floor`]'s
/// fit give median 1.04e-3 and sigma 1.07, so 1 - cos 1.04e-3 exp(1.07 x 3.72) = 5.6e-2, cos 0.944
/// (the 96 readings of the second measurement, median 1.11e-3 and sigma 1.04, give 5.3e-2, cos
/// 0.947). The worst reading of the 240 is 1.6e-2 (cos 0.984) and of the 96 1.2e-2 (cos 0.988),
/// each under a third of it. Fixture tier, the 96 readings of both arms and sizes (median 5.1e-4,
/// sigma 0.72): 7.3e-3, cos 0.9927, floor 0.992; the worst reading is 3.1e-3 (cos 0.9969). The
/// clause reads 32 readings a run (two arms, two sizes, 8 walks), so a changed card or kernel
/// draws a false red 3e-3 of the time on the real tier and 2e-3 on the fixture [from the fit, the
/// RTX 5090 alone]. It does not see a 6.25 % scale defect (the whole arm's worst walk reads cos
/// 0.976 on the real tier and 0.994 on the fixture, above the floors 0.944 and 0.992) and is not
/// meant to: the medians are that defect's instrument. A 25 % defect (a median of 7.1e-2, cos
/// 0.929) and a 2x one are red by it as by the medians, and a walk that reads garbage is red by it
/// alone.
pub const fn native_walk_floor(tier: Tier) -> f64 {
    match tier {
        Tier::Real => 0.944,
        Tier::Fixture => 0.992,
    }
}

/// Tokens of the walk every clause runs.
pub const PROMPT_LEN: usize = 16;

/// Rows of the K/V planes a key head holds beyond the walk.
pub const CTX_SPARE: usize = 16;

/// The prompt path's short passes: the multi-column gemvs' run, below which the IQ2_XXS stacks
/// take their `_sel` fallback and the 32-value and NVFP4 ones still their GEMMs.
pub const COLS: usize = 8;

/// No lever is read: the arms plan and load by their own terms alone, so a lever left in the
/// runner's environment cannot move them.
const HOST: bloomery_levers::HostCfg = bloomery_levers::HostCfg {
    populate: false,
    lock: false,
    card_dontneed: false,
    r8: false,
    route_trace: false,
};

/// Where an arm's model comes from: a fresh [`bloomery_gpu::folder::Model`] each call, a load
/// consuming it.
pub type Source<'a> = &'a dyn Fn() -> Result<bloomery_gpu::folder::Model, GateError>;

/// What an arm's plan must hold for its clause to read anything: the `Split` arm a layer with
/// experts on both sides, the `Whole` arm every expert on the card, the `NoCard` arm (a file no
/// card form runs) every expert on the host under a placed plan.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Premise {
    Host,
    Split,
    Whole,
    NoCard,
}

/// The words an arm's lines are written in.
#[derive(Clone, Copy)]
pub struct Words<'a> {
    /// What the premise and bits lines end in when the arm holds.
    pub pass: &'a str,
    /// What they end in when it does not.
    pub fail: &'a str,
}

impl Words<'_> {
    /// A clause's words: its verdict.
    pub fn clause() -> Self {
        Words {
            pass: verdict(true),
            fail: verdict(false),
        }
    }
}

/// `got`'s last logits against `want`'s: `floor`, and the argmax wherever `want`'s top-1
/// margin passes twice the max |Δ|. One line naming `what`.
pub fn near(clause: &str, what: &str, got: &[f32], want: &[f32], floor: f64) -> bool {
    let cos = cosine(got, want);
    let delta = max_delta(got, want);
    let top = argmax(want);
    let margin = f64::from(want[top as usize] - want[second(want, top) as usize]);
    let decided = margin > 2.0 * delta;
    let argmax_ok = !decided || argmax(got) == top;
    let pass = cos >= floor && argmax_ok;
    println!(
        "{clause}: {what}: cosine {cos:.6} (floor {floor}), max |delta| {delta:.4}, \
         top-1 margin {margin:.4} ({}), argmax {} vs {top} {}",
        if decided {
            "decides"
        } else {
            "within twice the delta"
        },
        argmax(got),
        verdict(pass)
    );
    pass
}

/// The experts the plan of a placed load holds on the card, by routed layer: `(layer, on the card,
/// of the layer)`.
fn card_experts(plan: &Plan<'_>, layers: usize, hp: &Hparams) -> Vec<(usize, u64, u64)> {
    (0..layers)
        .filter_map(|l| Some((l, plan.n_l[l], hp.experts[l]?.n_expert as u64)))
        .collect()
}

/// Whether the plan of a placed load on `spec`'s room holds every routed expert on the card: the
/// `Whole` arm's premise, which a card with less room misses. The gates ask it before the arm
/// runs, so a card too small is a clause left by name ([`bloomery_gpu_gates::tier::room_clause`])
/// and not an arm that prints its premise as missed.
///
/// # Errors
/// The plan's refusal of the room.
pub fn whole_fits(
    inputs: &moe_place::PlanInputs,
    (hp, ctx): (&Hparams, u64),
    spec: CardSpec,
) -> Result<bool, GateError> {
    let layers = inputs.model.layers;
    let machine = workstation::placed_on(spec, layers, workstation::SCRATCH);
    let plan = inputs.plan_with(&machine, ctx, &PlanLevers::default(), Experts::Placed)?;
    Ok(every_expert(&card_experts(&plan, layers, hp)))
}

/// Whether `card` (from [`card_experts`]) holds every expert of every routed layer on the card.
fn every_expert(card: &[(usize, u64, u64)]) -> bool {
    card.iter().all(|&(_, on, of)| on == of)
}

/// One arm: the plan of `premise` on `spec`'s room under `levers`, its placed load of the model
/// `source` gives, the eager walk and its replay. `None` after a line naming the premise the plan
/// misses, the fault a launch raised or the bits that differ; `words` are the words the premise
/// and bits lines are written in: a clause's verdict, or a diagnostic's plain words.
pub fn arm(
    inputs: &moe_place::PlanInputs,
    (hp, ctx): (&Hparams, u64),
    (clause, name, premise, words): (&str, &str, Premise, Words<'_>),
    (spec, levers, source, ids): (CardSpec, PlanLevers, Source<'_>, &[u32]),
) -> Result<Option<(Model, Run)>, GateError> {
    let experts = if premise == Premise::Host {
        Experts::Host
    } else {
        Experts::Placed
    };
    // The planner's layer count: the trunk, not `block_count`, which holds the file's next-token
    // block too.
    let layers = inputs.model.layers;
    let machine = workstation::placed_on(spec, layers, workstation::SCRATCH);
    let plan = inputs.plan_with(&machine, ctx, &levers, experts)?;
    let card = card_experts(&plan, layers, hp);
    println!(
        "{clause}: arm {name} plan on {} bytes: {} experts on the host, card experts by layer \
         (layer, on card, of) {card:?}",
        spec.total_bytes, plan.host.experts
    );
    let holds = match premise {
        Premise::Host => true,
        Premise::Split => {
            card.iter().any(|&(_, on, _)| on > 0) && card.iter().any(|&(_, on, of)| on < of)
        }
        Premise::Whole => every_expert(&card),
        Premise::NoCard => card.iter().all(|&(_, on, _)| on == 0),
    };
    if !holds {
        println!(
            "{clause}: arm {name}: the plan misses the arm's premise (a layer with experts on \
             both sides for the split arm, every expert on the card for `whole`, none on the \
             card for a file no card form runs) {}",
            words.fail
        );
        return Ok(None);
    }
    let mut m = Model::open_placed(source()?, &plan, 0, HOST)?;
    m.set_mode(StepMode::Eager);
    let eager = fresh(clause, "eager", &mut m, ids)?;
    m.set_mode(StepMode::Graph);
    m.capture_step()?;
    let replay = fresh(clause, "replay", &mut m, ids)?;
    let (Some(eager), Some(replay)) = (eager, replay) else {
        return Ok(None);
    };
    let bits = same(&eager, &replay);
    println!(
        "{clause}: arm {name}: eager and replayed walks bit-identical {bits} {}",
        if bits { words.pass } else { words.fail }
    );
    Ok(bits.then_some((m, replay)))
}

/// The last logits of a finished arm, its model released first: no two arms share the card.
pub fn last_logits(run: Option<(Model, Run)>) -> Option<Vec<f32>> {
    run.and_then(|(m, steps)| {
        drop(m);
        steps.logits.last().cloned()
    })
}

/// The `near` reading of arm `name`'s `steps` against the host arm's last logits `host`, and the
/// clause's FAIL line when it does not hold; an arm or a host arm that did not run fails.
pub fn near_host(clause: &str, name: &str, steps: Option<&Run>, host: Option<&[f32]>) -> bool {
    let pass = match (steps, host) {
        (Some(steps), Some(want)) => steps
            .logits
            .last()
            .is_some_and(|got| near(clause, &format!("{name} vs host"), got, want, COSINE_FLOOR)),
        _ => false,
    };
    if !pass {
        println!("clause {clause} FAIL");
    }
    pass
}

/// The prompt clauses on arm `name`'s `run` over `ids`: the prompt path at passes of [`COLS`] rows
/// and at the load's pass rows keeps [`COSINE_FLOOR`] and the argmax band against the arm's own
/// steps, its routed act columns at q8 as the steps read them (`clause`); and, where `native` names
/// a clause and the tier, the native FP4 pass keeps that tier's floors against the q8 pass
/// ([`native_near_q8`]). The model is released at the end; an arm that did not run fails.
pub fn prompt_arm(
    clause: &str,
    name: &str,
    run: Option<(Model, Run)>,
    ids: &[u32],
    native: Option<(&str, Tier)>,
) -> Result<bool, GateError> {
    let (steps_ok, native_ok) = match run {
        Some((mut m, steps)) => {
            let steps_ok = prompt_near_steps(clause, name, &mut m, ids, &steps)?;
            let native_ok = match native {
                Some((nclause, tier)) => native_near_q8(nclause, name, &mut m, tier)?,
                None => true,
            };
            (steps_ok, native_ok)
        }
        None => (false, false),
    };
    if !steps_ok {
        println!("clause {clause} FAIL (arm {name})");
    }
    if let (false, Some((nclause, _))) = (native_ok, native) {
        println!("clause {nclause} FAIL (arm {name})");
    }
    Ok(steps_ok && native_ok)
}

/// What a walk of `ids` ids at passes of `rows` rows is: one pass of the walk when the pass size
/// reaches it, passes of `rows` rows otherwise.
fn passes(rows: usize, ids: usize) -> String {
    if rows >= ids {
        format!("one pass of {ids} rows")
    } else {
        format!("passes of {rows} rows")
    }
}

/// The prompt clause on arm `name`'s model `m`, its steps `steps` over `ids`, with the routed act
/// columns at q8 (`set_pass_native(false)`): the step's gemv reads q8 blocks, so the pass is
/// held to it where it reads the same rounding, whatever the build's native FP4 product does.
fn prompt_near_steps(
    clause: &str,
    name: &str,
    m: &mut Model,
    ids: &[u32],
    steps: &Run,
) -> Result<bool, GateError> {
    let want = steps.logits.last().ok_or("an arm's walk is empty")?;
    let cap = m.pass_rows()?;
    let floor = prompt_floor();
    m.set_pass_native(false)?;
    let mut pass = true;
    for rows in [COLS.min(cap), cap] {
        m.reset()?;
        let Some(_) = or_fault(clause, "the prompt", m.prefill_with(ids, rows))? else {
            pass = false;
            continue;
        };
        let got = m.logits()?;
        pass &= near(
            clause,
            &format!("arm {name}, {}", passes(rows, ids.len())),
            &got,
            want,
            floor,
        );
    }
    Ok(pass)
}

/// The walk `k`: [`NATIVE_WALKS`] walks of [`PROMPT_LEN`] ids over `vocab`, the first the
/// multiplicative walk every gate runs (`e2e::walk`), the others the same walk shifted by 104729 a
/// step of `k` (a prime past the walk's own stride), each a draw of the routers' near-ties.
fn walk_k(k: usize, vocab: usize) -> Vec<u32> {
    if k == 0 {
        return walk(PROMPT_LEN, vocab);
    }
    (0..PROMPT_LEN)
        .map(|i| {
            u32::try_from(1_000 + (i * 7_919 + 13 + 104_729 * k) % (vocab - 1_000)).unwrap_or(1)
        })
        .collect()
}

/// The native clause on arm `name`'s model `m`, on a build with the native FP4 product: at a pass
/// of [`COLS`] rows and at one of the load's pass rows ([`native_pass`]), each over
/// [`NATIVE_WALKS`] walks. A load none of whose routed layers holds native act columns (experts
/// that are not NVFP4, or a width that is not a multiple of 64) fails by name: the gate leaves the
/// clause where the build has no product, so a load without columns here has nothing to read and
/// would otherwise pass with nothing compared.
fn native_near_q8(clause: &str, name: &str, m: &mut Model, tier: Tier) -> Result<bool, GateError> {
    if !m.set_pass_native(true)? {
        println!(
            "{clause}: arm {name}: no routed layer of this load holds native FP4 act columns on a \
             build that has the native FP4 product (experts that are not NVFP4, or a width that is \
             not a multiple of 64), so nothing was compared {}",
            verdict(false)
        );
        return Ok(false);
    }
    let cap = m.pass_rows()?;
    let vocab = m.n_vocab()?;
    let mut sizes = vec![COLS.min(cap)];
    if cap > COLS {
        sizes.push(cap);
    }
    let mut ok = true;
    for rows in sizes {
        ok &= native_pass(clause, name, m, rows, vocab, tier)?;
    }
    m.set_pass_native(true)?;
    Ok(ok)
}

/// One pass size of the native clause: over [`NATIVE_WALKS`] walks at passes of `rows` rows, the
/// cosine of the native FP4 pass's last logits against the q8 pass's. Every reading is finite
/// (a NaN reading is red whatever the others say), the median of the walks keeps
/// [`native_floor`], the worst walk keeps [`native_walk_floor`], and the two passes differ (a
/// native pass bit-equal to the q8 pass did not read the native columns).
fn native_pass(
    clause: &str,
    name: &str,
    m: &mut Model,
    rows: usize,
    vocab: usize,
    tier: Tier,
) -> Result<bool, GateError> {
    let (floor, walk_floor) = (native_floor(tier), native_walk_floor(tier));
    let mut cosines = Vec::with_capacity(NATIVE_WALKS);
    let mut differs = false;
    for k in 0..NATIVE_WALKS {
        let ids = walk_k(k, vocab);
        let mut logits = Vec::with_capacity(2);
        for native in [false, true] {
            m.set_pass_native(native)?;
            m.reset()?;
            if or_fault(clause, "the prompt", m.prefill_with(&ids, rows))?.is_none() {
                return Ok(false);
            }
            logits.push(m.logits()?);
        }
        differs |= !same_bits(&logits[0], &logits[1]);
        cosines.push(cosine(&logits[1], &logits[0]));
    }
    let listed = cosines
        .iter()
        .map(|c| format!("{c:.6}"))
        .collect::<Vec<_>>()
        .join(" ");
    let finite = cosines.iter().all(|c| c.is_finite());
    cosines.sort_by(f64::total_cmp);
    let median = f64::midpoint(cosines[NATIVE_WALKS / 2 - 1], cosines[NATIVE_WALKS / 2]);
    let worst = cosines[0];
    let pass = finite && differs && median >= floor && worst >= walk_floor;
    println!(
        "{clause}: arm {name}, native pass against the q8 pass, {} over {NATIVE_WALKS} walks: \
         cosines {listed} median {median:.6} (floor {floor}), worst {worst:.6} (walk floor \
         {walk_floor}), all finite {finite}, the passes differ {differs} {}",
        passes(rows, PROMPT_LEN),
        verdict(pass)
    );
    Ok(pass)
}
