//! The Amazon Ergo prompt-pass gate: the Ergo body's batched prompt pass (`bloomery_gpu_ergo::pass`:
//! a prompt as units of up to 512 rows, each unit through every layer at once over the host tier's
//! batch port, the routed layers' host experts one union a unit) on the cut's fixture GGUF, against
//! the step path of the same load (`prompt_steps`: one id a step) and against mainline llama.cpp's
//! frozen node dumps (`refset::arch::ergo`, sets b to e, `just dump-ref-ergo`).
//!
//! How the two walks are held. A unit of one row runs the step's own launches (the attention over
//! one row, the router's rows launch "what one call of the step's writes", the by-name sites one
//! column a launch, the card leg over one row's slots, the host's union of one column — the step's
//! one-column service bit for bit, `crate::collect`'s claim). A wider unit runs the attention, the
//! router's scores, the card leg and the host's union over its rows at once, and each of them
//! computes a row as its one-row launch does: on the RTX 5090 (2026-12-05, this gate's first run)
//! units of 512 and of 300 rows left every tap and the logits row of the steps bit for bit on all
//! three arms. So every walk is held bit for bit, the distances printed beside the bits; a kernel
//! that one day computes a row of a wide unit in another order is a re-pin of `pass_is_steps` to a
//! band (the cut's router sits on near ties, the e2e gate's ROUTER_BAND and GREEDY_DEFERRED), never
//! a silent change. The clauses (each line ends in PASS or FAIL):
//!
//! - `load_<arm>`: the card experts per routed layer are the arm's (256 on `full`, fewer on `host`,
//!   none on `zero`).
//! - `pass_reserved_<arm>`: the pass's bytes stand inside what a batched load's plan reserves
//!   ([`prefill_inputs`] at [`PASS_ROWS`] rows, the user path's reserve); the same attach under
//!   inputs that reserve none is refused by name — by the count, before the first buffer is made
//!   (the refusal says so) — and leaves no pass made; the load's resident bytes grow by the pass's.
//! - `units_of_one_are_steps_<arm>` (sets a and e's first [`ONE_IDS`] ids): the pass with units of
//!   one row leaves the steps' logits row and every layer's tap bit for bit, and [`CONT_STEPS`]
//!   steps after it (each fed the argmax) the steps' logits bit for bit: the stores the pass wrote
//!   are the steps'.
//! - `call_cut_is_units_<arm>` (set e, 1,207 ids): one call of three units of 512 rows leaves the
//!   logits row and every tap of three calls of one unit each (cut at 512 and 1,024) bit for bit: a
//!   unit's position inside a call is its position.
//! - `pass_is_steps_<arm>` (sets b to e): units of 512 rows against the steps, the logits row and
//!   each layer's output at the last position bit for bit; and set e in units of [`ODD_ROWS`] rows
//!   (unit edges inside the window, the ring carried across them) against units of 512 bit for bit.
//! - `pass_near_lcpp_<arm>` (sets b to d, and set e at positions 511, 1,023 and 1,206 as three calls
//!   of one unit each, the ring past its 512 keys): each layer's output at the last position within
//!   [`TAP_CEIL`] of the set's and the logits row within [`LOGITS_REL`] (the e2e gate's
//!   `layers_near_lcpp` and `depth_near_lcpp` on the pass).
//! - `pass_is_census_<arm>`: a call of set e's 1,207 ids serves each routed layer once a unit
//!   (`batch_served` = routed layers × 3) over every column (`batch_cols` = routed layers × 1,207),
//!   its host slots every slot on `zero`, none on `full` and between on `host`; it runs no step
//!   service; the steps after it leave the batch counters where they were.
//! - `refusals_<arm>`: an empty prompt, units of 0 rows and of more than the pass holds, and a call
//!   past the stores' positions, each by name; an id past the vocabulary in the third unit of set e
//!   refused by name with no unit served (the batch port's counters unmoved), the prompt with the id
//!   corrected then the fresh run's bits; and the model then steps.
//! - `pass_then_graph_steps_<arm>` (set e): the serving order with the taps off and the captured
//!   chain (`StepMode::Graph`, a load's default) — the pass, then [`CONT_STEPS`] greedy steps on it
//!   — against the steps feed of the same prompt on the captured chain: the logits row after the
//!   prompt and the steps' tokens and logits rows bit for bit; and the pass again after a reset,
//!   its steps replaying the first round's capture, that round's bits. Each walk is the one the host
//!   tier's counters say it was.
//! - `finite_and_fault_clean_<arm>`: every row read is finite and the fault word clean.
//!
//! Fixture-only (`tools/ref/fixture-only.sh`): the sets are the fixture GGUF's.
//!
//! `--real PATH` (not a gate): one untimed development print of the pass on a full file planned on
//! the card in view (`--room given|read`, the workstation's plan room or the host bytes this box has
//! available), its prompt reserve planned, [`REAL_IDS`] ids of set e (`--n-ids N`) through the pass,
//! then [`REAL_STEPS`] greedy steps: the load line, the pass's wall, the census and the NVMe tier's
//! counters. One load, then the process ends. The walls are a development print, not a
//! measurement.
//!
//! FAIL-first (each mutant applied on the box and reverted, the round's report lists the runs): a
//! unit's positions staged one past its key counts (a ring offset): `units_of_one_are_steps`,
//! `call_cut_is_units`, `pass_is_steps`, `pass_near_lcpp`, `refusals` and `pass_then_graph_steps`
//! go red; a unit's first position taken as the call's for every unit (a ubatch boundary):
//! `units_of_one_are_steps`, `call_cut_is_units` and set e's `pass_is_steps` go red; each unit
//! walked twice (the union served twice): `pass_is_census` goes red; the attach's reserve check
//! against no bound: `pass_reserved` goes red; the pass's empty-prompt refusal dropped: `refusals`
//! goes red; the ids checked inside their unit again, after the units before them ran: `refusals`
//! goes red; the attach's reserve check before its first buffer dropped (the made buffers' check
//! refuses in its place): `pass_reserved` goes red; a pass that leaves the load in eager steps:
//! `pass_then_graph_steps` goes red.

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
    use bloomery_gpu::host::HybridStats;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_ergo::{
        ErgoBody, ErgoModel, PASS_ROWS, PrefillMode, attach_pass, prefill_inputs, prompt_steps,
        prompt_units, set_taps,
    };
    use bloomery_gpu_gates::{GateError, RefManifest, data_dir, ref_tensor_logical_in, verdict};
    use gguf::Split;
    use model::arch::ergo::place::{PlaceError, PlanInputs, plan_inputs};
    use model::arch::models;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use model::placement::{PlacementError, PlanLevers};
    use refset::arch::ergo::{self, LCPP};
    use refset::arch::prompt_tables;
    use std::path::{Path, PathBuf};

    pub const NAME: &str = "gate_ergo_prefill";

    /// The positions every load holds: set e's 1,207 ids and the steps after it fit.
    const CTX: usize = 2048;

    /// The card budget the `host` arm takes past the load's own floor (the e2e gate's `HOST_EXTRA`:
    /// about a quarter of the three routed layers' experts on the card [derived]).
    const HOST_EXTRA: u64 = 1_000_000_000;

    /// The ceiling of a layer output's relative distance from the oracle's (the e2e gate's).
    // PIN(2026-12-05): provisional, gate_ergo_e2e's TAP_CEIL (5e-2), which the step path holds on
    // sets b-d; the pass is the steps bit for bit (`pass_is_steps`), so its distances are the steps'
    // (this gate's first run: worst layer 1.68e-2, set e position 511, layer 1).
    const TAP_CEIL: f64 = 5.0e-2;

    /// The ceiling of the last position's logits row's relative distance from the oracle's.
    // PIN(2026-12-05): provisional as TAP_CEIL (first run: worst 2.06e-2, set e, the zero arm).
    const LOGITS_REL: f64 = 5.0e-2;

    /// The ids of a prompt the one-row clause feeds: set e's first, past nothing but the cut's first
    /// window, so the clause's 2 × ONE_IDS steps stay seconds.
    const ONE_IDS: usize = 96;

    /// The steps after a prompt the one-row clause compares.
    const CONT_STEPS: usize = 4;

    /// The rows of the odd cut: unit edges at 300 and 600 sit inside the 512-key window.
    const ODD_ROWS: usize = 300;

    /// The ids of set e the `--real` print feeds, and the greedy steps after them.
    const REAL_IDS: usize = 512;
    const REAL_STEPS: usize = 8;

    /// The sets the frozen-set and the step clauses read, with their short names.
    const SETS: [(&str, &str); 3] = [(ergo::B, "b"), (ergo::C, "c"), (ergo::D, "d")];

    /// The placement arm a load runs.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Arm {
        Full,
        Host,
        Zero,
    }

    impl Arm {
        fn word(self) -> &'static str {
            match self {
                Arm::Full => "full",
                Arm::Host => "host",
                Arm::Zero => "zero",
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

    fn bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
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

    enum Mode {
        Gate(PathBuf, Vec<Arm>),
        Real {
            path: PathBuf,
            room: String,
            n_ids: usize,
        },
    }

    fn args() -> Result<Mode, GateError> {
        const USAGE: &str = "usage: gate_ergo_prefill --gguf PATH [--arm full|host|zero]... (the cut's GGUF twin: `just gate-gpu-ergo-prefill`) | --real PATH [--room given|read] [--n-ids N] (one untimed print)";
        let mut it = std::env::args().skip(1);
        let (mut path, mut real, mut arms) = (None, None, Vec::new());
        let (mut room, mut n_ids) = ("given".to_string(), REAL_IDS);
        while let Some(a) = it.next() {
            match a.as_str() {
                "--gguf" => path = Some(PathBuf::from(it.next().ok_or(USAGE)?)),
                "--real" => real = Some(PathBuf::from(it.next().ok_or(USAGE)?)),
                "--room" => room = it.next().ok_or(USAGE)?,
                "--n-ids" => n_ids = it.next().ok_or(USAGE)?.parse()?,
                "--arm" => arms.push(match it.next().as_deref() {
                    Some("full") => Arm::Full,
                    Some("host") => Arm::Host,
                    Some("zero") => Arm::Zero,
                    other => return Err(format!("--arm {other:?}: {USAGE}").into()),
                }),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        match (path, real) {
            (Some(p), None) => Ok(Mode::Gate(p, arms)),
            (None, Some(path)) => Ok(Mode::Real { path, room, n_ids }),
            _ => Err(USAGE.into()),
        }
    }

    /// The budget of `inputs`' own floor on `machine`, read off the refusal of a budget below it.
    fn floor_of(
        inputs: &PlanInputs,
        machine: &model::placement::Machine,
        place: &PlanLevers,
        ctx: u64,
    ) -> Result<u64, GateError> {
        let probe = PlanLevers {
            card_budget_bytes: Some(1u64 << 20).into(),
            ..place.clone()
        };
        match inputs.plan(machine, ctx, &probe) {
            Err(PlaceError::Placement(PlacementError::CardBudgetFloor { floor, .. })) => Ok(floor),
            Ok(_) => Err("a card budget of 1 MiB planned the load: no floor is read".into()),
            Err(e) => Err(format!("the floor probe: {e}").into()),
        }
    }

    /// The arm's load: the description's inputs at the workstation's plan room with the pass's
    /// bytes as the prompt reserve (the user path's plan, [`prefill_inputs`] under
    /// [`PrefillMode::Batch`]), the gate plan on the gate card (`host` at the load's floor and
    /// [`HOST_EXTRA`], `zero` at the floor alone), the taps armed; the inputs it was planned with.
    fn open(path: &Path, arm: Arm) -> Result<(ErgoModel, PlanInputs), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut inputs = plan_inputs(&split)?;
        inputs.room = (PLAN_ROOM, HostRead::Given);
        let inputs = prefill_inputs(inputs, PrefillMode::Batch, PASS_ROWS)?;
        gate_card::init()?;
        let machine = gate_card::plan_gate(inputs.model.layers);
        let mut place = PlanLevers::from_levers(&levers)?;
        let ctx = CTX as u64;
        if arm != Arm::Full {
            let floor = floor_of(&inputs, &machine, &place, ctx)?;
            let extra = if arm == Arm::Zero { 0 } else { HOST_EXTRA };
            place.card_budget_bytes = Some(floor + extra).into();
        }
        let plan = inputs.plan(&machine, ctx, &place)?;
        let mut m = ErgoBody::open_placed(split, &plan, &inputs, 0, levers.host())?;
        set_taps(&mut m, true)?;
        Ok((m, inputs))
    }

    fn set_of(set: &str) -> Result<RefManifest, GateError> {
        Ok(RefManifest::open(&data_dir().join(set), &LCPP)?)
    }

    /// The oracle's `l_out` of layer `l` at the last row of occurrence `occ` of a prompt of `n` ids.
    fn oracle_row(man: &RefManifest, l: usize, occ: usize, n: u64) -> Result<Vec<f32>, GateError> {
        let t = ergo::tap_named("l_out").ok_or("no l_out tap in the table")?;
        let il = Some(l as u32);
        let occs = t.occurrences(il, n);
        let rows = *occs
            .get(occ)
            .ok_or_else(|| format!("l_out of layer {l}: no occurrence {occ} of {}", occs.len()))?;
        let v = ergo::tap_values(man, t, il, occ as u32, rows)?;
        let width = v.len() / rows as usize;
        Ok(v[v.len() - width..].to_vec())
    }

    /// The occurrences of layer `l`'s `l_out` in a prompt of `n` ids.
    fn occurrences(l: usize, n: u64) -> Result<usize, GateError> {
        Ok(ergo::tap_named("l_out")
            .ok_or("no l_out tap in the table")?
            .occurrences(Some(l as u32), n)
            .len())
    }

    fn last_logits(man: &RefManifest, vocab: usize) -> Result<Vec<f32>, GateError> {
        let all = ref_tensor_logical_in(&man.dir, man.tensor("result_output", 0)?)?;
        let at = all
            .len()
            .checked_sub(vocab)
            .ok_or("result_output holds no row")?;
        Ok(all[at..].to_vec())
    }

    /// The last call's logits row and every layer's tap.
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

    /// What a walk feeds: the steps, or the pass in units of `rows` rows (`rows` the pass's rows
    /// where `None`); `cuts` cuts the ids into calls at those offsets.
    #[derive(Clone, Copy)]
    enum Walk {
        Steps,
        Units(usize),
    }

    /// `ids` from a reset by `walk`, in calls cut at `cuts`; the logits row and taps after it.
    fn feed(
        m: &mut ErgoModel,
        ids: &[u32],
        walk: Walk,
        cuts: &[usize],
        vocab: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), GateError> {
        m.reset()?;
        let mut at = 0;
        for &end in cuts.iter().chain(std::iter::once(&ids.len())) {
            let part = &ids[at..end];
            match walk {
                Walk::Steps => prompt_steps(m, part)?,
                Walk::Units(rows) => prompt_units(m, part, rows)?,
            };
            at = end;
        }
        read(m, vocab)
    }

    /// The per-layer distances of two tap rows, as a line.
    fn tap_line(a: &[f32], b: &[f32], embd: usize, layers: usize) -> String {
        let mut line = String::new();
        for l in 0..layers {
            let d = rel(&a[l * embd..(l + 1) * embd], &b[l * embd..(l + 1) * embd]);
            line.push_str(&format!(" L{l} {d:.3e}"));
        }
        line
    }

    /// Clause `pass_reserved`: the pass's bytes inside the reserve, a reserve of none refused by
    /// name before the first buffer is made (the refusal says so) with no pass made, and the
    /// resident bytes grown by the pass's.
    fn reserved_clause(
        m: &mut ErgoModel,
        inputs: &PlanInputs,
        arm: Arm,
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let before = m.resident_bytes();
        let none = inputs.clone().with_prompt_reserve(0);
        // A pass the reserve of none made is the pass the rest of the gate runs (the clause is
        // FAIL either way), so the load is not attached twice.
        let (refused, early, made_by_none) = match attach_pass(m, &none) {
            Err(e) => {
                let s = e.to_string();
                (
                    s.contains("prompt pass buffers") && s.contains("reserves 0"),
                    s.contains("before the first is made"),
                    false,
                )
            }
            Ok(()) => (false, false, true),
        };
        let unmade = m.resident_bytes() == before;
        if !made_by_none {
            attach_pass(m, inputs)?;
        }
        let after = m.resident_bytes();
        let (made, planned) = {
            let body = m.body_parts(NAME)?.2;
            let p = body.pass().ok_or("the pass was not made")?;
            (p.bytes() as u64, p.planned())
        };
        check(
            ok,
            &format!("pass_reserved_{}", arm.word()),
            &format!(
                "made {made} B, counted {planned} B, reserved {} B; a reserve of none refused by \
                 name {refused}, by the count before the first buffer {early}, leaving the load's \
                 {before} B {unmade}; resident {before} -> {after} B",
                inputs.prompt_reserve
            ),
            made <= planned
                && planned <= inputs.prompt_reserve
                && refused
                && early
                && unmade
                && after == before + made as usize,
        );
        Ok(())
    }

    /// Clause `units_of_one_are_steps`: units of one row against the steps, bit for bit, through
    /// the prompt and [`CONT_STEPS`] steps after it.
    fn one_row_clause(
        m: &mut ErgoModel,
        arm: Arm,
        (vocab, ids): (usize, &[u32]),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let mut rows = Vec::new();
        for walk in [Walk::Steps, Walk::Units(1)] {
            let (logits, taps) = feed(m, ids, walk, &[], vocab)?;
            *health &= healthy(m, &[&logits, &taps])?;
            let mut cont = Vec::with_capacity(CONT_STEPS);
            let mut next = argmax(&logits);
            for _ in 0..CONT_STEPS {
                next = m.step(&[next])?;
                let mut row = vec![0.0f32; vocab];
                m.logits_into(&mut row)?;
                *health &= healthy(m, &[&row])?;
                cont.push(row);
            }
            rows.push((logits, taps, cont));
        }
        let (s, p) = (&rows[0], &rows[1]);
        let cont_bits = s.2.iter().zip(&p.2).all(|(a, b)| bits(a, b));
        let worst =
            s.2.iter()
                .zip(&p.2)
                .map(|(a, b)| rel(a, b))
                .fold(rel(&s.0, &p.0), f64::max);
        check(
            ok,
            &format!("units_of_one_are_steps_{}", arm.word()),
            &format!(
                "{} ids: logits bits {}, taps bits {}, {CONT_STEPS} steps after bits {cont_bits} \
                 (worst distance {worst:.3e})",
                ids.len(),
                bits(&s.0, &p.0),
                bits(&s.1, &p.1)
            ),
            bits(&s.0, &p.0) && bits(&s.1, &p.1) && cont_bits,
        );
        Ok(())
    }

    /// Clauses `call_cut_is_units` and the set-e lines of `pass_is_steps`: set e as one call of
    /// three units, as three calls of one unit, as units of [`ODD_ROWS`], and stepped.
    fn set_e_clauses(
        m: &mut ErgoModel,
        arm: Arm,
        (embd, vocab, layers): (usize, usize, usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::E)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let one = feed(m, &ids, Walk::Units(PASS_ROWS), &[], vocab)?;
        let three = feed(
            m,
            &ids,
            Walk::Units(PASS_ROWS),
            &[PASS_ROWS, 2 * PASS_ROWS],
            vocab,
        )?;
        let odd = feed(m, &ids, Walk::Units(ODD_ROWS), &[], vocab)?;
        let steps = feed(m, &ids, Walk::Steps, &[], vocab)?;
        for r in [&one, &three, &odd, &steps] {
            *health &= healthy(m, &[&r.0, &r.1])?;
        }
        check(
            ok,
            &format!("call_cut_is_units_{}", arm.word()),
            &format!(
                "set e ({} ids): one call against three, logits bits {}, taps bits {} (distance {:.3e})",
                ids.len(),
                bits(&one.0, &three.0),
                bits(&one.1, &three.1),
                rel(&one.0, &three.0)
            ),
            bits(&one.0, &three.0) && bits(&one.1, &three.1),
        );
        let name = format!("pass_is_steps_{}", arm.word());
        for (what, a, b) in [
            ("512 against steps", &one, &steps),
            ("300 against 512", &odd, &one),
        ] {
            let line = tap_line(&a.1, &b.1, embd, layers);
            let dl = rel(&a.0, &b.0);
            let (lb, tb) = (bits(&a.0, &b.0), bits(&a.1, &b.1));
            check(
                ok,
                &name,
                &format!(
                    "set e {what}: logits bits {lb}, taps bits {tb} (distances{line} logits \
                     {dl:.3e}), argmax {} vs {}",
                    argmax(&a.0),
                    argmax(&b.0)
                ),
                lb && tb,
            );
        }
        // The depth against the oracle: three calls of one unit each, read after each.
        m.reset()?;
        let n = ids.len() as u64;
        let ends = ergo::ubatch_rows(n);
        let mut at = 0usize;
        for (occ, &rows) in ends.iter().enumerate() {
            let end = at + rows as usize;
            prompt_units(m, &ids[at..end], PASS_ROWS)?;
            at = end;
            let (logits, taps) = read(m, vocab)?;
            *health &= healthy(m, &[&logits, &taps])?;
            let last = occ + 1 == ends.len();
            let mut line = String::new();
            let mut pass = true;
            for l in 0..layers {
                if ergo::is_last(l as u32) && !last {
                    continue;
                }
                let o = if ergo::is_last(l as u32) { 0 } else { occ };
                let want = oracle_row(&man, l, o, n)?;
                let d = rel(&taps[l * embd..(l + 1) * embd], &want);
                line.push_str(&format!(" L{l} {d:.3e}"));
                pass &= d <= TAP_CEIL;
            }
            if last {
                let dl = rel(&logits, &last_logits(&man, vocab)?);
                line.push_str(&format!(" logits {dl:.3e}"));
                pass &= dl <= LOGITS_REL;
            }
            check(
                ok,
                &format!("pass_near_lcpp_{}", arm.word()),
                &format!("set e position {}:{line}", end - 1),
                pass,
            );
        }
        Ok(())
    }

    /// Clauses `pass_is_steps` and `pass_near_lcpp` over sets b to d.
    fn sets_clause(
        m: &mut ErgoModel,
        arm: Arm,
        (embd, vocab, layers): (usize, usize, usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        for (set, short) in SETS {
            let man = set_of(set)?;
            let ids = prompt_tables::tokens(&man)?.to_vec();
            let n = ids.len() as u64;
            let pass = feed(m, &ids, Walk::Units(PASS_ROWS), &[], vocab)?;
            let steps = feed(m, &ids, Walk::Steps, &[], vocab)?;
            *health &= healthy(m, &[&pass.0, &pass.1, &steps.0])?;
            let line = tap_line(&pass.1, &steps.1, embd, layers);
            let dl = rel(&pass.0, &steps.0);
            let (lb, tb) = (bits(&pass.0, &steps.0), bits(&pass.1, &steps.1));
            check(
                ok,
                &format!("pass_is_steps_{}", arm.word()),
                &format!(
                    "set {short} ({n} ids): logits bits {lb}, taps bits {tb} (distances{line} \
                     logits {dl:.3e})"
                ),
                lb && tb,
            );
            let mut line = String::new();
            let mut first = None;
            for l in 0..layers {
                let want = oracle_row(&man, l, occurrences(l, n)? - 1, n)?;
                let d = rel(&pass.1[l * embd..(l + 1) * embd], &want);
                line.push_str(&format!(" L{l} {d:.3e}"));
                if d > TAP_CEIL && first.is_none() {
                    first = Some(l);
                }
            }
            let dl = rel(&pass.0, &last_logits(&man, vocab)?);
            check(
                ok,
                &format!("pass_near_lcpp_{}", arm.word()),
                &format!(
                    "set {short} ({n} ids):{line} logits {dl:.3e} (ceilings {TAP_CEIL:e}, \
                     {LOGITS_REL:e}){}",
                    first.map_or(String::new(), |l| format!(", first past: layer {l}"))
                ),
                first.is_none() && dl <= LOGITS_REL,
            );
        }
        Ok(())
    }

    fn stats(m: &mut ErgoModel) -> Result<HybridStats, GateError> {
        Ok(m.body_parts(NAME)?.2.hybrid().stats())
    }

    /// Clause `pass_is_census`: one call of set e's ids serves each routed layer once a unit over
    /// every column, its host slots the arm's, and no step service; steps after it leave the batch
    /// counters.
    fn census_clause(
        m: &mut ErgoModel,
        (arm, card): (Arm, &[usize]),
        (vocab, routed): (usize, usize),
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let man = set_of(ergo::E)?;
        let ids = prompt_tables::tokens(&man)?.to_vec();
        let n = ids.len() as u64;
        let units = n.div_ceil(PASS_ROWS as u64);
        m.reset()?;
        let s0 = stats(m)?;
        let next = prompt_units(m, &ids, PASS_ROWS)?;
        let s1 = stats(m)?;
        for _ in 0..CONT_STEPS {
            m.step(&[next])?;
        }
        let s2 = stats(m)?;
        let mut logits = vec![0.0f32; vocab];
        m.logits_into(&mut logits)?;
        let served = s1.batch_served - s0.batch_served;
        let cols = s1.batch_cols - s0.batch_cols;
        let slots = s1.batch_host_slots - s0.batch_host_slots;
        let all = routed as u64 * n * 8;
        let slots_ok = match arm {
            Arm::Zero => slots == all,
            Arm::Full => slots == 0,
            Arm::Host => slots > 0 && slots < all,
        };
        let steps_idle = s1.served == s0.served;
        let batch_idle = s2.batch_served == s1.batch_served && s2.batch_cols == s1.batch_cols;
        check(
            ok,
            &format!("pass_is_census_{}", arm.word()),
            &format!(
                "{n} ids in {units} units over {routed} routed layers (card experts {card:?}): \
                 batch_served {served} (want {}), batch_cols {cols} (want {}), host slots {slots} \
                 of {all}, step services in the call {} (want 0), steps after it moved the batch \
                 counters {} (their own step services {})",
                routed as u64 * units,
                routed as u64 * n,
                s1.served - s0.served,
                !batch_idle,
                s2.served - s1.served
            ),
            served == routed as u64 * units
                && cols == routed as u64 * n
                && slots_ok
                && steps_idle
                && batch_idle,
        );
        Ok(())
    }

    /// Clause `refusals`: an empty prompt, units of 0 rows and of more than the pass holds, a call
    /// past the stores' positions, each by name; an id past the vocabulary in the third unit of a
    /// prompt of `ids` refused by name with no unit served (the batch port's counters unmoved),
    /// and the prompt with the id corrected, continuing from the refusal, the fresh run's bits;
    /// the model then steps.
    fn refusals_clause(
        m: &mut ErgoModel,
        arm: Arm,
        (vocab, ids, routed): (usize, &[u32], usize),
        ok: &mut bool,
    ) -> Result<(), GateError> {
        let cap = m.body_parts(NAME)?.2.pass().map_or(0, |p| p.rows());
        m.reset()?;
        let named = |r: Result<u32, bloomery_gpu::GpuError>, word: &str| match r {
            Err(e) => e.to_string().contains(word),
            Ok(_) => false,
        };
        let empty = named(prompt_units(m, &[], 1), "empty prompt");
        let zero = named(prompt_units(m, &[1], 0), "units of 0 rows");
        let wide = named(
            prompt_units(m, &[1], cap + 1),
            &format!("units of {} rows", cap + 1),
        );
        let past_ids = vec![1u32; CTX + 1];
        let past = named(
            prompt_units(m, &past_ids, cap),
            "exceeds the resident cache",
        );
        m.reset()?;
        // An id one past the vocabulary in the third unit of three: refused before any unit ran,
        // so the batch port served nothing, and the call's ids with it corrected are the fresh
        // run's.
        let third = 2 * cap;
        if ids.len() <= third {
            return Err(format!(
                "refusals: a prompt of {} ids has no third unit of {cap} rows",
                ids.len()
            )
            .into());
        }
        let bad_id = u32::try_from(vocab).map_err(|_| "the vocabulary past u32".to_string())?;
        let mut bad = ids.to_vec();
        bad[third] = bad_id;
        let word = format!("prompt token {bad_id} at index {third} past vocabulary {vocab}");
        let s0 = stats(m)?;
        let bad_refused = named(prompt_units(m, &bad, cap), &word);
        let s1 = stats(m)?;
        let served = s1.batch_served - s0.batch_served;
        let cols = s1.batch_cols - s0.batch_cols;
        prompt_units(m, ids, cap)?;
        let mut cont = vec![0.0f32; vocab];
        m.logits_into(&mut cont)?;
        m.reset()?;
        prompt_units(m, ids, cap)?;
        let mut fresh = vec![0.0f32; vocab];
        m.logits_into(&mut fresh)?;
        let same = bits(&cont, &fresh);
        m.reset()?;
        let stepped = m.step(&[1]).is_ok();
        check(
            ok,
            &format!("refusals_{}", arm.word()),
            &format!(
                "empty {empty}, 0 rows {zero}, {} rows {wide}, past the stores {past}, an id past \
                 the vocabulary in the third unit of three {bad_refused} with {served} batch units \
                 served (want 0; the two units before it {}) and {cols} columns, the prompt \
                 corrected then the fresh run's bits {same}, then a step {stepped}",
                cap + 1,
                routed * 2
            ),
            empty
                && zero
                && wide
                && past
                && bad_refused
                && served == 0
                && cols == 0
                && same
                && stepped,
        );
        Ok(())
    }

    /// One round of clause `pass_then_graph_steps`: a prompt by one walk, then [`CONT_STEPS`] greedy
    /// steps.
    struct Served {
        /// The tokens: the prompt's, then each step's.
        tokens: Vec<u32>,
        /// The logits rows: after the prompt, then after each step.
        rows: Vec<Vec<f32>>,
        /// Whether the steps ran on the captured chain in [`StepMode::Graph`].
        captured: bool,
        /// Whether a capture already stood when the prompt ended (the steps then replayed it).
        replayed: bool,
        /// The host tier over the prompt: step services, batch units, batch columns.
        prompt: (u64, u64, u64),
    }

    /// One round of clause `pass_then_graph_steps` ([`Served`]).
    fn graph_round(
        m: &mut ErgoModel,
        ids: &[u32],
        walk: Walk,
        vocab: usize,
    ) -> Result<Served, GateError> {
        m.reset()?;
        let s0 = stats(m)?;
        let mut next = match walk {
            Walk::Steps => prompt_steps(m, ids)?,
            Walk::Units(rows) => prompt_units(m, ids, rows)?,
        };
        let replayed = m.has_capture();
        let s1 = stats(m)?;
        let mut tokens = vec![next];
        let mut rows = Vec::with_capacity(CONT_STEPS + 1);
        let mut row = vec![0.0f32; vocab];
        m.logits_into(&mut row)?;
        rows.push(row.clone());
        for _ in 0..CONT_STEPS {
            next = m.step(&[next])?;
            m.logits_into(&mut row)?;
            tokens.push(next);
            rows.push(row.clone());
        }
        let captured = m.mode() == StepMode::Graph && m.has_capture();
        Ok(Served {
            tokens,
            rows,
            captured,
            replayed,
            prompt: (
                s1.served - s0.served,
                s1.batch_served - s0.batch_served,
                s1.batch_cols - s0.batch_cols,
            ),
        })
    }

    /// Clause `pass_then_graph_steps` (module doc): with the taps off and the captured chain, the
    /// pass and the steps feed of `ids` (`routed` routed layers), then the pass again.
    fn graph_after_pass_clause(
        m: &mut ErgoModel,
        arm: Arm,
        (vocab, ids, routed): (usize, &[u32], usize),
        ok: &mut bool,
        health: &mut bool,
    ) -> Result<(), GateError> {
        set_taps(m, false)?;
        m.set_mode(StepMode::Graph);
        let walks = [Walk::Units(PASS_ROWS), Walk::Steps, Walk::Units(PASS_ROWS)];
        let mut served = Vec::with_capacity(walks.len());
        for walk in walks {
            served.push(graph_round(m, ids, walk, vocab)?);
            let rows: Vec<&[f32]> = served
                .last()
                .map(|s| s.rows.iter().map(Vec::as_slice).collect())
                .unwrap_or_default();
            *health &= healthy(m, &rows)?;
        }
        let [pass, steps, again] = &served[..] else {
            return Err("pass_then_graph_steps: three rounds were not walked".into());
        };
        let n = ids.len();
        let routed = routed as u64;
        let prompt_bits = bits(&pass.rows[0], &steps.rows[0]);
        let steps_bits = pass.rows[1..]
            .iter()
            .zip(&steps.rows[1..])
            .all(|(a, b)| bits(a, b));
        let tokens = pass.tokens == steps.tokens;
        let again_bits = again.rows.iter().zip(&pass.rows).all(|(a, b)| bits(a, b))
            && again.tokens == pass.tokens;
        // The first round's steps capture (no chain stood when its prompt ended); the later
        // rounds' replay that chain after their prompts, the steps feed's and the pass's.
        let graph = pass.captured
            && steps.captured
            && again.captured
            && !pass.replayed
            && steps.replayed
            && again.replayed;
        let census = pass.prompt == (0, routed * n.div_ceil(PASS_ROWS) as u64, routed * n as u64)
            && steps.prompt.1 == 0;
        check(
            ok,
            &format!("pass_then_graph_steps_{}", arm.word()),
            &format!(
                "set e ({n} ids) with the taps off: the pass ({} batch units and {} step services \
                 over the prompt), then {CONT_STEPS} steps on the captured chain against the steps \
                 feed ({} step services, {} batch units): logits after the prompt bits \
                 {prompt_bits}, the steps' tokens {tokens} and rows bits {steps_bits}; the pass \
                 again after a reset, its steps replaying the first's capture: the first round's \
                 bits {again_bits}; the steps captured in Graph mode {}/{}/{}, a chain \
                 standing when each prompt ended {}/{}/{} (the pass, the steps feed, the pass \
                 again)",
                pass.prompt.1,
                pass.prompt.0,
                steps.prompt.0,
                steps.prompt.1,
                pass.captured,
                steps.captured,
                again.captured,
                pass.replayed,
                steps.replayed,
                again.replayed
            ),
            prompt_bits && steps_bits && tokens && again_bits && graph && census,
        );
        Ok(())
    }

    /// The untimed `--real` print (module doc).
    fn real(path: &Path, room: &str, n_ids: usize) -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[bloomery_levers::CARD_BUDGET])?;
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut inputs = plan_inputs(&split)?;
        inputs.room = match room {
            "given" => (PLAN_ROOM, HostRead::Given),
            "read" => workstation::host_available_read()?,
            other => return Err(format!("--room is given or read, got {other:?}").into()),
        };
        let inputs = prefill_inputs(inputs, PrefillMode::Batch, PASS_ROWS)?;
        let card = gate_card::room()?;
        let machine = workstation::plan_on(card, inputs.model.layers);
        let place = PlanLevers::from_levers(&levers)?;
        let ctx = CTX.max(n_ids + REAL_STEPS + 1);
        let plan = inputs.plan(&machine, ctx as u64, &place)?;
        println!(
            "plan card_experts_per_layer={:?} host_experts={} nvme_bytes={} host_room={} \
             prompt_reserve={}",
            plan.n_l, plan.host.experts, plan.nvme_bytes, inputs.room.0, inputs.prompt_reserve
        );
        let man = set_of(ergo::E)?;
        let all = prompt_tables::tokens(&man)?.to_vec();
        let ids: Vec<u32> = all.iter().copied().cycle().take(n_ids).collect();
        let shard = split
            .shard_path(0)
            .ok_or("the split names no first shard")?
            .to_path_buf();
        let tok = tokenizer::Tokenizer::from_gguf(&shard)
            .map_err(|e| format!("the tokenizer of {}: {e}", shard.display()))?;
        let t = std::time::Instant::now();
        let mut m = ErgoBody::open_placed(split, &plan, &inputs, 0, levers.host())?;
        attach_pass(&mut m, &inputs)?;
        let load_s = t.elapsed().as_secs_f64();
        let experts = m.body_parts(NAME)?.2.card_experts();
        let pass_b = m.body_parts(NAME)?.2.pass().map_or(0, |p| p.bytes());
        println!(
            "load resident_bytes={} pass_bytes={pass_b} card_experts={experts:?} load_s={load_s:.1} \
             (untimed)",
            m.resident_bytes()
        );
        let tier0 = m
            .body_parts(NAME)?
            .2
            .hybrid()
            .nvme_tier()
            .map(|t| t.stats());
        let s0 = stats(&mut m)?;
        let t = std::time::Instant::now();
        let mut next = bloomery_gpu_ergo::prompt(&mut m, &ids)?;
        let pass_s = t.elapsed().as_secs_f64();
        let s1 = stats(&mut m)?;
        println!(
            "pass ids={n_ids} units={} pass_s={pass_s:.1} ids_per_s={:.2} batch_served={} \
             batch_cols={} host_slots={} batch_ns={} (untimed)",
            n_ids.div_ceil(PASS_ROWS),
            n_ids as f64 / pass_s,
            s1.batch_served - s0.batch_served,
            s1.batch_cols - s0.batch_cols,
            s1.batch_host_slots - s0.batch_host_slots,
            s1.batch_ns - s0.batch_ns
        );
        if let (Some(a), Some(t)) = (tier0, m.body_parts(NAME)?.2.hybrid().nvme_tier()) {
            let b = t.stats();
            println!(
                "tier slots_per_layer={} misses={} fills={} fill_bytes={} evictions={} (over the pass)",
                b.slots_per_layer,
                b.misses - a.misses,
                b.fills - a.fills,
                b.fill_bytes - a.fill_bytes,
                b.evictions - a.evictions
            );
        }
        let mut out = vec![next];
        let t = std::time::Instant::now();
        for _ in 0..REAL_STEPS {
            next = m.step(&[next])?;
            out.push(next);
        }
        println!(
            "steps n={REAL_STEPS} mean_s={:.2} tokens {out:?} (untimed)",
            t.elapsed().as_secs_f64() / REAL_STEPS as f64
        );
        println!("text {:?}", tok.decode(&out));
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let (path, only) = match args()? {
            Mode::Real { path, room, n_ids } => return real(&path, &room, n_ids),
            Mode::Gate(path, only) => (path, only),
        };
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
        let routed = (0..dims.2).filter(|&l| ergo::is_routed(l as u32)).count();
        let set_a = prompt_tables::tokens(&set_of(ergo::A)?)?.to_vec();
        let set_e = prompt_tables::tokens(&set_of(ergo::E)?)?.to_vec();
        let mut ok = true;
        let arms: Vec<Arm> = [Arm::Host, Arm::Zero, Arm::Full]
            .into_iter()
            .filter(|a| only.is_empty() || only.contains(a))
            .collect();
        for &arm in &arms {
            let mut health = true;
            let t = std::time::Instant::now();
            let (mut m, inputs) = open(&path, arm)?;
            let card = m.body_parts(NAME)?.2.card_experts();
            println!(
                "{NAME}: arm {} loaded in {:.1} s, {} resident bytes, card experts {card:?}",
                arm.word(),
                t.elapsed().as_secs_f64(),
                m.resident_bytes()
            );
            let want_n = |n: usize| match arm {
                Arm::Full => n == 256,
                Arm::Host => n > 0 && n < 256,
                Arm::Zero => n == 0,
            };
            check(
                &mut ok,
                &format!("load_{}", arm.word()),
                &format!("card experts {card:?}"),
                (0..dims.2).all(|l| !ergo::is_routed(l as u32) || want_n(card[l])),
            );
            reserved_clause(&mut m, &inputs, arm, &mut ok)?;
            one_row_clause(&mut m, arm, (dims.1, &set_a), &mut ok, &mut health)?;
            let head = &set_e[..ONE_IDS.min(set_e.len())];
            one_row_clause(&mut m, arm, (dims.1, head), &mut ok, &mut health)?;
            set_e_clauses(&mut m, arm, dims, &mut ok, &mut health)?;
            sets_clause(&mut m, arm, dims, &mut ok, &mut health)?;
            census_clause(&mut m, (arm, &card), (dims.1, routed), &mut ok)?;
            refusals_clause(&mut m, arm, (dims.1, &set_e, routed), &mut ok)?;
            graph_after_pass_clause(&mut m, arm, (dims.1, &set_e, routed), &mut ok, &mut health)?;
            check(
                &mut ok,
                &format!("finite_and_fault_clean_{}", arm.word()),
                "every row read finite, no fault, not poisoned",
                health,
            );
        }
        if ok {
            println!("{NAME}: PASS");
            Ok(())
        } else {
            Err(format!("{NAME}: a clause failed").into())
        }
    }
}

#[cfg(not(feature = "ergo"))]
fn main() {
    eprintln!("gate_ergo_prefill needs --features ergo");
    std::process::exit(2);
}
