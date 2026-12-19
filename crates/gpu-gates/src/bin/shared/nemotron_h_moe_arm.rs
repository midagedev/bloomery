//! The arm harness of the nemotron_h_moe card gates (`gate_nemotron_h_moe_card32`,
//! `gate_nemotron_h_moe_folder`): one placed load of a model on one card, its eager walk and its
//! replay, and the readings every arm gets, its last logits against the host arm's
//! ([`near_host`]) and its prompt path against its own steps ([`prompt_arm`]): the pass with its
//! routed act columns at q8, the form the steps read, so the two compare like with like, and where
//! the load holds native FP4 act columns the native pass against that q8 pass. A gate includes it
//! by `#[path]` (as `shared/e2e.rs` is) and holds what differs: where the model comes from, the
//! plan's levers, the cards, and its own clauses.

use crate::e2e::{Run, argmax, cosine, fresh, max_delta, or_fault, same, same_bits, second};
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
/// 0.99898 (whole arm, 8 rows) and 0.99896 (whole arm, 32 rows), up to 4e-5 under it. Both arms
/// quantize their activations alike (the 32-value blocks' and the 128-value q8_1 blocks' `q8_quad`
/// run the same arithmetic on the same values), so no grouping separates them. They differ by the
/// pass's chunked SSD scan, whose f16 products are within a derived bound of the exact scan and not
/// the steps' bits (`PassScan::Ssd`), and a retyped site's int8 requantization turns that into code
/// flips [derived by simulation: a relative 5e-4 on Gaussian blocks flips codes by 0.27% rms of the
/// block's range at 32 values and 0.31% at 128, against the quantizer's own 0.5% and 0.65%]. The
/// loss the retyped sites add is the same at 8 and at 32 rows (6.8e-4 and 6.4e-4 over the base
/// fixture's) while the base's own grows tenfold (2.0e-5 to 1.9e-4): a plateau set by the sites'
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

/// Walks the native clause ([`native_near_q8`]) reads, each a pass of the load's pass size: the
/// first is the walk every other clause runs.
pub const NATIVE_WALKS: usize = 8;

/// The cosine the median of the native pass's [`NATIVE_WALKS`] readings keeps against the q8
/// pass's, in the tier `tier`. The FP4 codes round a routed GEMM's input rows at about 15 times the
/// q8 blocks' rms [derived: E2M1 codes under UE4M3 scales a 16 values against q8 blocks of 32, a
/// simulation over 2^16 normal draws, 9.5 % on gate·up rows and 7.6 % on relu² rows against 0.5 %
/// and 0.6 %], and the routers read that noise: near-tied experts of about equal weight swap.
/// PIN(2026-12-19): new clause, measured on the RTX 5090 (sm_120a) at f8d42cde1. Real tier: over
/// 24 walks of 16 ids, passes of 1, 2, 4, 8 and 16 rows, both arms (240 readings), the last row's
/// kept set differs from the q8 pass's in 7.7 of the 23 MoE layers on average (0 to 17; the q8 pass
/// against the steps 0 to 5 on the gate's walk) and 1 - cos grows about 1.12 times a swap (median
/// 4.6e-4 at 0 to 2 swaps, 2.4e-3 at 15 to 17): it is log-normal over the walks, median 1.04e-3,
/// sigma 1.07, p99 1.1e-2, worst 1.58e-2 (cos 0.9842). One reading is therefore no instrument: a
/// 6.25 % error in the act columns' scales reads 1.2e-2 (whole arm) and 4.5e-3 (split arm) a
/// walk, inside that tail. The walks are independent draws, so the clause reads the median of 8
/// at the pass size: per arm its log-sd is 1.2533 sigma / sqrt(8) = 0.43 (split) and 0.44
/// (whole), over per-walk medians of 7.8e-4 and 1.5e-3, and 1 - 0.994 = 6e-3 sits 4.8 and 3.1 of
/// them above (a false red 1e-6 and 1e-3 a run, from the log-normal fit); the gate's own readings
/// are 6.4e-4 and 1.2e-3. The defects it must see, read by this clause on the whole arm:
/// act-scale errors of 6.25 % 1.3e-2 (FAIL; the split arm reads 4.3e-3 and passes), of 25 % 7.1e-2
/// and of 2x 3.9e-1 (FAIL on both). Fixture tier, one MoE layer and no swap: per-walk medians
/// 4.8e-4 and 7.3e-4, sigma 0.67 and 0.52; 1 - 0.9982 = 1.8e-3 sits 4.4 and 4.0 log-sds
/// above them, the gate reads 3.2e-4 and 5.4e-4, and a 6.25 % scale defect reads 2.6e-3 (whole
/// arm, FAIL). A defect inside the noise (a few percent of one layer's scale) is the product
/// kernels' gate, `gate_gemm`'s `nvfp4_native`, which reads exact sums.
pub const fn native_floor(tier: Tier) -> f64 {
    match tier {
        Tier::Real => 0.994,
        Tier::Fixture => 0.9982,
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
fn near(clause: &str, what: &str, got: &[f32], want: &[f32], floor: f64) -> bool {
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
/// a clause and its floor, the native FP4 pass keeps that floor against the q8 pass
/// ([`native_near_q8`]). The model is released at the end; an arm that did not run fails.
pub fn prompt_arm(
    clause: &str,
    name: &str,
    run: Option<(Model, Run)>,
    ids: &[u32],
    native: Option<(&str, f64)>,
) -> Result<bool, GateError> {
    let (steps_ok, native_ok) = match run {
        Some((mut m, steps)) => {
            let steps_ok = prompt_near_steps(clause, name, &mut m, ids, &steps)?;
            let native_ok = match native {
                Some((nclause, floor)) => native_near_q8(nclause, name, &mut m, floor)?,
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
            &format!("arm {name}, passes of {rows} rows"),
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
    (0..PROMPT_LEN)
        .map(|i| {
            u32::try_from(1_000 + (i * 7_919 + 13 + 104_729 * k) % (vocab - 1_000)).unwrap_or(1)
        })
        .collect()
}

/// The native clause on arm `name`'s model `m`: over [`NATIVE_WALKS`] walks, each at one pass of
/// the load's pass rows, the cosine of the native FP4 pass's last logits against the q8 pass's;
/// the median of the walks keeps `floor` ([`native_floor`]), and the two passes differ (a native
/// pass bit-equal to the q8 pass did not read the native columns). A load none of whose routed
/// layers holds native act columns (a build without the product, or experts that are not NVFP4)
/// has nothing to compare and says so.
fn native_near_q8(clause: &str, name: &str, m: &mut Model, floor: f64) -> Result<bool, GateError> {
    if !m.set_pass_native(true)? {
        println!(
            "{clause}: arm {name}: not run: no routed layer of this load holds native FP4 act \
             columns (a build without the product, or experts that are not NVFP4)"
        );
        return Ok(true);
    }
    let cap = m.pass_rows()?;
    let vocab = m.logits()?.len();
    let mut cosines = Vec::with_capacity(NATIVE_WALKS);
    let mut differs = false;
    for k in 0..NATIVE_WALKS {
        let ids = walk_k(k, vocab);
        let mut logits = Vec::with_capacity(2);
        for native in [false, true] {
            m.set_pass_native(native)?;
            m.reset()?;
            if or_fault(clause, "the prompt", m.prefill_with(&ids, cap))?.is_none() {
                return Ok(false);
            }
            logits.push(m.logits()?);
        }
        differs |= !same_bits(&logits[0], &logits[1]);
        cosines.push(cosine(&logits[1], &logits[0]));
    }
    m.set_pass_native(true)?;
    cosines.sort_by(f64::total_cmp);
    let median = f64::midpoint(cosines[NATIVE_WALKS / 2 - 1], cosines[NATIVE_WALKS / 2]);
    let pass = differs && median >= floor;
    println!(
        "{clause}: arm {name}, native pass against the q8 pass at passes of {cap} rows over {NATIVE_WALKS} \
         walks: cosines {} median {median:.6} (floor {floor}), the passes differ {differs} {}",
        cosines
            .iter()
            .map(|c| format!("{c:.6}"))
            .collect::<Vec<_>>()
            .join(" "),
        verdict(pass)
    );
    Ok(pass)
}
