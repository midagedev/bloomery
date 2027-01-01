//! GPU gate for the DSpark loop's target side: the feature tap
//! (`body::attach_features`, `Body::read_features`) on the gate placement
//! (`crate::gate_card::plan_gate`) with the draft's reserve on its card, as
//! the draft's own run plans it, its layers the draft file's `target_layers`
//! (`$BLOOMERY_DSPARK_MODEL`, header only: no draft is loaded here).
//!
//! - `--structure`: the step and the pair pass captured with the tap hold
//!   exactly the nodes they hold without it plus one kernel per tapped layer
//!   and row; those counts are the step's node count predicted from the file
//!   (`shared/ds41_nodes.rs`, the step gate's own table) plus the taps — twice the plain
//!   step's for the pair — where they were two literals of the real file (1188 and 2376);
//!   in the step's capture each `ds41_hc_mean` depends on
//!   the MoE join (`ds41_ffn_post*`) of the layer before its tapped layer
//!   alone. Without the tap the counts are the plain step's (the step gate
//!   pins those).
//! - `--tap`: from a reset, prompt row 0 (`DS41_PROMPT0`) then greedy steps through the graph
//!   to [`RUN`] positions, each position's features read after its step.
//!   Then at each of [`CHECKS`]: the positions `p` and `p + 1` stepped
//!   eagerly with every sub-layer's streams read back (the finite probe's
//!   `observed_step`), and the mean of the four streams each tapped layer
//!   reads computed on the host, `((s0 + s1) + s2) + s3` then `× 0.25`;
//!   against it, bit for bit: the eager step's features, the graph run's,
//!   and both rows of a pair pass over the same two tokens replayed after a
//!   rollback. A read of row 1 after a one-row step is refused.
//!
//! - `--draft-load LOG`: opens no card. `LOG` is a `generate_ds41` run under
//!   `BLOOMERY_DRAFT=dspark` on a gate card under its gate lock, where no other process runs; its
//!   `load draft=dspark` record is read (`record::Log`) and the card's loss around the load past
//!   the draft's counted buffers, `taken - (resident - working)`, must be within
//!   `SCRATCH_ALLOWANCE` (64 MiB): the captured graphs and the kernel modules fit the allowance
//!   the plan's formula sets aside. The runtime refuses on the load's own count and never on
//!   `taken`, so this clause is where that bound is held. A log with no record, more than one, or
//!   one without `working` or `taken` fails by name.
//!
//! - `--drafts-ahead LOG`: opens no card. `LOG` is a `generate_ds41` run under
//!   `BLOOMERY_DRAFT=dspark BLOOMERY_MTP_WIDTH=fixed` at a serving placement, whose residency machine
//!   runs: every boundary between two drafted rounds was made under the later round's block, ahead of
//!   its verify ([`record::drafted_boundaries`]), and there is at least one. A log with no such pair of
//!   rounds fails, the machine off among its causes, so the clause never passes over nothing.
//!   FAIL-first: a block draft that waits for its ids without making the boundary leaves every one to
//!   the verify's launch.
//!
//! Every clause is self-consistency (the engine against its own prediction and its own eager
//! step), so the fixture tier runs both arms; the prompt's ids and the greedy steps are inputs.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_deepseek41_dsloop", gate::run())
}

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_prompt.rs"]
mod prompt;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_finite.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the probe's streams and token; its non-finite report serves the other bins"
)]
mod finite;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_dspark.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the draft's header only; the loop half serves generate_ds41"
)]
mod dspark;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_nodes.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the predicted node count; the step gate prints the table of kinds"
)]
mod nodes;

#[cfg(feature = "deepseek41")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "deepseek41")]
#[path = "shared/ds41_tier.rs"]
#[allow(
    dead_code,
    reason = "the gate reads the path and the clause tags; the triangle's facts serve the prefill gate"
)]
mod ds41_tier;

#[cfg(feature = "deepseek41")]
mod gate {
    use crate::prompt::DS41_PROMPT0;
    use bloomery_gpu::head::Head;
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::model::{ChainBody, StepMode};
    use bloomery_gpu_deepseek41::body::{self, Deepseek41Model, PAIR_ROWS, Seam};
    use bloomery_gpu_gates::nodes::{Captured, StepNode, capture_order};
    use bloomery_gpu_gates::record::{self, Log};
    use bloomery_gpu_gates::tier;
    use bloomery_gpu_gates::{GateError, checks_failed, verdict};
    use bloomery_levers::{
        CARD_BUDGET, CARD_DONTNEED, ENGRAM_HELPER, HOST_LOCK, HOST_POPULATE, R8,
    };
    use gguf::Split;
    use model::arch::deepseek41::hparams::Hparams;
    use model::arch::dspark::{HeadAt, SCRATCH_ALLOWANCE};
    use model::placement::workstation;
    use model::placement::{Device, Machine};
    use runtime::swaprule::KeptRows;
    use std::sync::OnceLock;

    use crate::{dspark, finite};

    const NAME: &str = "gate_deepseek41_dsloop";
    /// The draft's resident bytes the gate card's plan sets aside
    /// ([`plan_gate_with_draft`]), fixed once from the draft's header before
    /// the load.
    static DRAFT_BYTES: OnceLock<u64> = OnceLock::new();
    /// The step captured with the tl37 draft's tap on the real file, as a literal: the plain
    /// step's nodes as `nodes::predicted` counts them for the real file's tensor types (the
    /// capture equals it) and one `ds41_hc_mean` per tapped layer. The gate's pin is the value
    /// derived from the file ([`structure`]); the real tier prints it beside this.
    /// PIN(2026-11-12): the plain step is 1185 nodes on the 1017-Q3_K_M-r8 file, so 1185 + 3.
    const REAL_TAP_STEP_NODES: usize = 1188;
    /// The pair pass with the same tap on the real file, as a literal: twice the plain step's
    /// nodes (each row runs its own ten candidate launches) and one `ds41_hc_mean` per tapped
    /// layer and row.
    /// PIN(2026-11-12): 2 × 1185 + 6 on the 1017-Q3_K_M-r8 file.
    const REAL_TAP_PAIR_NODES: usize = 2376;
    /// Positions the greedy run stands at before the checks.
    const RUN: u32 = 144;
    /// The positions checked: even, so a rollback to them is granted
    /// (`Body::keep_point` with a ratio-2 stream); one before the window
    /// ring wraps and one after.
    const CHECKS: [u32; 2] = [140, 4];

    struct Args {
        structure: bool,
        tap: bool,
        /// `--draft-load LOG`: the log of a `generate_ds41` DSpark run.
        draft_load: Option<String>,
        /// `--drafts-ahead LOG`: the log of a `generate_ds41` DSpark run whose residency machine ran.
        drafts_ahead: Option<String>,
    }

    fn parse_args() -> Result<Args, GateError> {
        const USAGE: &str = "usage: gate_deepseek41_dsloop [--structure] [--tap] | --draft-load LOG | --drafts-ahead LOG";
        let mut a = Args {
            structure: false,
            tap: false,
            draft_load: None,
            drafts_ahead: None,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--structure" => a.structure = true,
                "--tap" => a.tap = true,
                "--draft-load" => {
                    a.draft_load = Some(
                        args.next()
                            .ok_or_else(|| format!("--draft-load takes a log: {USAGE}"))?,
                    );
                }
                "--drafts-ahead" => {
                    a.drafts_ahead = Some(
                        args.next()
                            .ok_or_else(|| format!("--drafts-ahead takes a log: {USAGE}"))?,
                    );
                }
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        let modes = [
            a.structure || a.tap,
            a.draft_load.is_some(),
            a.drafts_ahead.is_some(),
        ];
        if modes.iter().filter(|&&m| m).count() != 1 {
            return Err(USAGE.into());
        }
        Ok(a)
    }

    /// The card's loss around the load past the draft's counted buffers
    /// (`resident` less the `working` buffers the pass and append hold, which
    /// the scratch allowance covers with the graphs), signed: the allocator
    /// can pack tighter than the plan's model.
    fn past_counted(taken: u64, resident: u64, working: u64) -> Result<i128, GateError> {
        let counted = resident.checked_sub(working).ok_or_else(|| {
            format!("the record's working {working} B is past its resident {resident} B")
        })?;
        Ok(i128::from(taken) - i128::from(counted))
    }

    /// `--draft-load` (module doc): the clause on the `load draft=dspark`
    /// record of `log`.
    fn draft_load(log: &str) -> Result<bool, GateError> {
        crate::ds41_tier::sc(
            "--draft-load: the card's loss past the counted buffers is within the scratch allowance",
        )?;
        let text = std::fs::read_to_string(log).map_err(|e| format!("{log}: {e}"))?;
        let rec = Log::of(&text, record::GENERATE_DS41)
            .named(log)
            .one(&record::LOAD_DRAFT)?;
        let resident = rec.u64("resident")?;
        let working = rec
            .opt_u64("working")?
            .ok_or_else(|| format!("{log}: the load draft record has no working"))?;
        let taken = rec
            .opt_u64("taken")?
            .ok_or_else(|| format!("{log}: the load draft record has no taken"))?;
        let past = past_counted(taken, resident, working)?;
        let ok = past <= i128::from(SCRATCH_ALLOWANCE);
        println!(
            "{NAME}: draft-load | taken {taken} B less the counted buffers {} B (resident \
             {resident} B less working {working} B) = {past} B, at most the scratch allowance \
             {SCRATCH_ALLOWANCE} B: {}",
            resident - working,
            verdict(ok)
        );
        Ok(ok)
    }

    /// `--drafts-ahead` (module doc): the clause on the `residency pass`
    /// records of `log`.
    fn drafts_ahead(log: &str) -> Result<bool, GateError> {
        crate::ds41_tier::sc(
            "--drafts-ahead: a boundary between two drafted rounds is made under the later one's block",
        )?;
        let text = std::fs::read_to_string(log).map_err(|e| format!("{log}: {e}"))?;
        let passes = Log::of(&text, record::GENERATE_DS41)
            .named(log)
            .all(&record::RESIDENCY_PASS)?;
        let (between, ahead) = record::drafted_boundaries(&passes)?;
        let ok = between > 0 && ahead == between;
        println!(
            "{NAME}: drafts-ahead | {} boundaries, {between} between two drafted rounds, {ahead} of \
             them made under the later round's block: {}",
            passes.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let args = parse_args()?;
        let read = match (&args.draft_load, &args.drafts_ahead) {
            (Some(log), _) => Some(draft_load(log)?),
            (None, Some(log)) => Some(drafts_ahead(log)?),
            (None, None) => None,
        };
        if let Some(ok) = read {
            println!("{NAME}: {}", tier::tally_line());
            if !ok {
                return Err(checks_failed());
            }
            println!("PASSED: {NAME}");
            return Ok(());
        }
        let levers = bloomery_levers::at_main(&[
            ENGRAM_HELPER,
            CARD_BUDGET,
            HOST_POPULATE,
            HOST_LOCK,
            CARD_DONTNEED,
            R8,
        ])?;
        crate::gate_card::init()?;
        let mut cfg = body::OpenCfg::from_levers(&levers)?;
        let path = crate::ds41_tier::model_path()?;
        let (draft, dhp) = dspark::draft_hparams(std::path::Path::new(&path))?;
        let layers = dhp.target_layers;
        let split = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let hp = Hparams::read(&split)?;
        // The draft's run holds its bytes on the gate card, so the plan sets them aside there
        // before any expert; the fixture tier's budget carries them ([`tier::plan_levers`]).
        let reserve = dspark::draft_bytes(&draft, std::path::Path::new(&path), HeadAt::Target)?;
        DRAFT_BYTES
            .set(reserve)
            .map_err(|_| "gate_deepseek41_dsloop: the draft's reserve was fixed twice")?;
        cfg.place = tier::plan_levers(&split, &levers, reserve)?;
        premises(&hp, &layers)?;
        let file = Split::open(&path).map_err(|e| format!("open {path}: {e}"))?;
        let mut m = body::open(
            file,
            plan_gate_with_draft,
            usize::try_from(workstation::CTX_MAX)?,
            &cfg,
        )?;
        m.set_mode(StepMode::Graph);
        let ids = DS41_PROMPT0;
        println!(
            "{NAME}: tap layers {layers:?} (the draft's target_layers), {} values each; prompt 0 \
             {ids:?}",
            hp.n_embd
        );
        let mut pass = true;
        let plain = if args.structure {
            Some(plain_counts(&mut m, ids[0], &split, &hp)?)
        } else {
            None
        };
        m.set_mode(StepMode::Eager);
        body::attach_features(&mut m, &layers)?;
        m.set_mode(StepMode::Graph);
        if let Some(plain) = plain {
            crate::ds41_tier::sc(
                "--structure: the tapped step and pair are the plain nodes plus the taps",
            )?;
            pass &= structure(&mut m, &layers, ids[0], plain)?;
        }
        if args.tap {
            crate::ds41_tier::sc("--tap: the features are the host mean, eager, graph and pair")?;
            pass &= tap(&mut m, &hp, &layers, &ids)?;
        }
        println!("{NAME}: {}", tier::tally_line());
        if !pass {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }

    /// The gate placement ([`crate::gate_card::plan_gate`]) with the draft's
    /// [`DRAFT_BYTES`] reserved on its one card, a `fn` for `body::open`.
    fn plan_gate_with_draft(layers: usize) -> Machine {
        let bytes = *DRAFT_BYTES
            .get()
            .expect("the draft's reserve is fixed before the load");
        let mut machine = crate::gate_card::plan_gate(layers);
        machine
            .reserve(workstation::draft_reserve(Device::Card(0), bytes))
            .expect("the gate plan's card is card 0");
        machine
    }

    /// The run's own shape against the file: the two checked positions straddle the window ring's
    /// wrap (the earlier one before it wraps, both pairs inside the run) and the run stands past
    /// the later one; each is the real file's literal at its window of 128 and is printed beside
    /// the header's.
    fn premises(hp: &Hparams, layers: &[usize]) -> Result<(), GateError> {
        let [late, early] = CHECKS;
        let (late, early, run) = (late as usize, early as usize, RUN as usize);
        if !(early + 1 < hp.window && hp.window < late && late + 2 < run) {
            return Err(format!(
                "{NAME}: the checks at {early} and {late} of {run} positions do not straddle the \
                 window of {} rows",
                hp.window
            )
            .into());
        }
        if layers.iter().any(|&l| l >= hp.n_layer || l == 0) {
            return Err(format!(
                "{NAME}: the draft's target layers {layers:?} are not inside the file's {} \
                 layers (the tap reads the MoE join before each, so none is layer 0)",
                hp.n_layer
            )
            .into());
        }
        Ok(())
    }

    /// The step's and the pair's node counts without a tap, and the step's node count predicted
    /// from the file ([`crate::nodes::predicted`]) before the tap is attached.
    fn plain_counts(
        m: &mut Deepseek41Model,
        t: u32,
        split: &Split,
        hp: &Hparams,
    ) -> Result<[usize; 3], GateError> {
        let predicted = {
            let (_, _, body) = m.body_parts(NAME)?;
            crate::nodes::predicted(split, hp, body)?.nodes()
        };
        let step = m.capture_step()?;
        m.step_rows([t, t])?;
        let pair = m.rows_graph_nodes::<PAIR_ROWS>()?.len();
        m.reset()?;
        println!(
            "{NAME}: structure | no tap: step {step} nodes (predicted {predicted}), pair {pair}"
        );
        Ok([step, pair, predicted])
    }

    /// `--structure` (module doc), with the tap attached.
    fn structure(
        m: &mut Deepseek41Model,
        layers: &[usize],
        t: u32,
        [step0, pair0, predicted]: [usize; 3],
    ) -> Result<bool, GateError> {
        let n = layers.len();
        let step = m.capture_step()?;
        m.step_rows([t, t])?;
        let pair = m.rows_graph_nodes::<PAIR_ROWS>()?.len();
        m.reset()?;
        // The pins the real file held as literals: the plain step's predicted nodes and one
        // `ds41_hc_mean` a tapped layer, twice that and one a layer and row for the pair.
        let (pin_step, pin_pair) = (predicted + n, 2 * predicted + 2 * n);
        let moved = tier::witness("tap step nodes", pin_step, REAL_TAP_STEP_NODES)
            & tier::witness("tap pair nodes", pin_pair, REAL_TAP_PAIR_NODES);
        let counts = step == step0 + n
            && pair == pair0 + 2 * n
            && step == pin_step
            && pair == pin_pair
            && moved;
        println!(
            "{NAME}: structure | with the tap: step {step} nodes (plain {step0} + {n}, predicted \
             {pin_step}), pair {pair} (plain {pair0} + {}, predicted {pin_pair}): {}",
            2 * n,
            verdict(counts)
        );
        let g = {
            let (gpu, w, b) = m.body_parts(NAME)?;
            let mut head = Head::new(gpu, w, b.head_eps())?;
            capture_order(gpu.stream(), || b.enqueue_chain(gpu, w, &mut head))?
        };
        Ok(counts & placed(&g, layers))
    }

    /// Each `ds41_hc_mean` of the captured step depends on exactly one node:
    /// the MoE join of layer `layers[k] − 1`, the `layers[k]`-th join in
    /// stream order, for the `k`-th mean.
    fn placed(g: &Captured, layers: &[usize]) -> bool {
        let joins: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| g.kernel(i).is_some_and(|k| k.starts_with("ds41_ffn_post")))
            .collect();
        let means: Vec<usize> = (0..g.nodes.len())
            .filter(|&i| g.kernel(i) == Some("ds41_hc_mean"))
            .collect();
        let mut ok = means.len() == layers.len();
        for (k, &i) in means.iter().enumerate() {
            let want = layers
                .get(k)
                .and_then(|l| l.checked_sub(1))
                .and_then(|l| joins.get(l));
            let good = want.is_some_and(|&j| g.deps[i] == [j]);
            let after = g.deps[i]
                .iter()
                .map(|&j| match &g.nodes[j] {
                    StepNode::Kernel(k) => {
                        let layer = joins.iter().position(|&x| x == j);
                        format!("{k} (layer {layer:?})")
                    }
                    other => format!("{other:?}"),
                })
                .collect::<Vec<_>>()
                .join(", ");
            println!(
                "{NAME}: structure | ds41_hc_mean {k} (tapped layer {:?}) depends on [{after}]: {}",
                layers.get(k),
                verdict(good)
            );
            ok &= good;
        }
        println!(
            "{NAME}: structure | {} ds41_hc_mean nodes for {} tapped layers, {} joins: {}",
            means.len(),
            layers.len(),
            joins.len(),
            verdict(ok)
        );
        ok
    }

    /// `--tap` (module doc).
    fn tap(
        m: &mut Deepseek41Model,
        hp: &Hparams,
        layers: &[usize],
        prompt: &[u32],
    ) -> Result<bool, GateError> {
        let width = layers.len() * hp.n_embd;
        m.reset()?;
        // seq[p] is the token stepped at position p; feats[p] its features.
        let mut seq: Vec<u32> = Vec::with_capacity(RUN as usize + 1);
        let mut feats: Vec<Vec<f32>> = Vec::with_capacity(RUN as usize);
        let mut next = 0;
        for p in 0..RUN as usize {
            let t = prompt.get(p).copied().unwrap_or(next);
            seq.push(t);
            next = m.step(&[t])?;
            let (gpu, _, b) = m.body_parts(NAME)?;
            let f = b.read_features(gpu, 1)?;
            if f.pos as usize != p || f.values.len() != width {
                return Err(format!(
                    "{NAME}: after the step at {p} the features name position {} ({} values)",
                    f.pos,
                    f.values.len()
                )
                .into());
            }
            feats.push(f.values.to_vec());
        }
        seq.push(next);
        let mut head = {
            let (gpu, w, b) = m.body_parts(NAME)?;
            Head::new(gpu, w, b.head_eps())?
        };
        let mut ok = true;
        for p in CHECKS {
            ok &= check_at(m, &mut head, hp, layers, &seq, &feats, p)?;
        }
        Ok(ok)
    }

    /// The host mean of the streams entering each tapped layer, from an
    /// eager step of `token` at `pos` with every seam's streams read back.
    fn observed(
        m: &mut Deepseek41Model,
        head: &mut Head,
        hp: &Hparams,
        layers: &[usize],
        token: u32,
        pos: u32,
    ) -> Result<(Vec<f32>, u32), GateError> {
        let n = hp.n_embd;
        let mut mean = vec![f32::NAN; layers.len() * n];
        let mut seen = vec![false; layers.len()];
        let o = finite::observed_step(m, head, token, pos, &mut |_, seam, v| {
            if let Seam::Ffn { layer, .. } = seam
                && let Some(k) = layers.iter().position(|&l| l == layer + 1)
            {
                for d in 0..n {
                    mean[k * n + d] = (((v[d] + v[n + d]) + v[2 * n + d]) + v[3 * n + d]) * 0.25;
                }
                seen[k] = true;
            }
            Ok(())
        })?;
        if !seen.iter().all(|&s| s) {
            return Err(format!(
                "{NAME}: the eager step at {pos} showed no MoE seam before {layers:?}: {seen:?}"
            )
            .into());
        }
        Ok((mean, o.token()))
    }

    /// Features `got` against the host mean `want`, bit for bit: one line.
    fn same(what: &str, got: &[f32], want: &[f32]) -> bool {
        let diff = got
            .iter()
            .zip(want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let first = got
            .iter()
            .zip(want)
            .position(|(a, b)| a.to_bits() != b.to_bits());
        let ok = got.len() == want.len() && diff == 0;
        println!(
            "{NAME}: tap | {what}: {} values, {diff} differ{}: {}",
            want.len(),
            first.map_or_else(String::new, |i| format!(
                " (first at {i}: {:e} vs {:e})",
                got[i], want[i]
            )),
            verdict(ok)
        );
        ok
    }

    /// The checks at position `p` (module doc).
    #[allow(
        clippy::too_many_arguments,
        reason = "the model, the probe's head and the run's record"
    )]
    fn check_at(
        m: &mut Deepseek41Model,
        head: &mut Head,
        hp: &Hparams,
        layers: &[usize],
        seq: &[u32],
        feats: &[Vec<f32>],
        p: u32,
    ) -> Result<bool, GateError> {
        let (t, t1) = (seq[p as usize], seq[p as usize + 1]);
        m.rollback(p)?;
        let mut ok = true;
        let (h_a, _) = observed(m, head, hp, layers, t, p)?;
        {
            let (gpu, _, b) = m.body_parts(NAME)?;
            let f = b.read_features(gpu, 1)?.values.to_vec();
            ok &= same(&format!("pos {p} eager step"), &f, &h_a);
            let refused = b.read_features(gpu, 2).is_err();
            println!(
                "{NAME}: tap | pos {p}: row 1 read after a one-row step refused: {}",
                verdict(refused)
            );
            ok &= refused;
        }
        let (h_b, _) = observed(m, head, hp, layers, t1, p + 1)?;
        {
            let (gpu, _, b) = m.body_parts(NAME)?;
            let f = b.read_features(gpu, 1)?.values.to_vec();
            ok &= same(&format!("pos {} eager step", p + 1), &f, &h_b);
        }
        ok &= same(&format!("pos {p} graph step"), &feats[p as usize], &h_a);
        ok &= same(
            &format!("pos {} graph step", p + 1),
            &feats[p as usize + 1],
            &h_b,
        );
        m.rollback(p)?;
        let [ta, tb] = m.step_rows([t, t1])?;
        // Both rows stay, as `step_rows` asks of every caller; the next check's pair opens its own call.
        m.keep_rows(KeptRows::prefix(PAIR_ROWS), PassKind::Pair)?;
        let tokens = ta == t1 && tb == seq[p as usize + 2];
        println!(
            "{NAME}: tap | pos {p}: pair over [{t}, {t1}] gives [{ta}, {tb}], the run's [{t1}, {}]: {}",
            seq[p as usize + 2],
            verdict(tokens)
        );
        ok &= tokens;
        let (gpu, _, b) = m.body_parts(NAME)?;
        let f = b.read_features(gpu, 2)?;
        if f.pos != p {
            return Err(format!(
                "{NAME}: the pair's features name position {}, not {p}",
                f.pos
            )
            .into());
        }
        ok &= same(
            &format!("pos {p} pair row A"),
            f.row(0).ok_or("no row 0")?,
            &h_a,
        );
        ok &= same(
            &format!("pos {} pair row B", p + 1),
            f.row(1).ok_or("no row 1")?,
            &h_b,
        );
        Ok(ok)
    }
}
