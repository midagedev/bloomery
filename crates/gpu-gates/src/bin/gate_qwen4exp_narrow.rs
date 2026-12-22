//! The Qwen4 family's narrow arm on the shape a DFlash 2 file drafts for: hidden 2,048, mixes of
//! rank 256, and so the tensor-core mix (`bloomery_gpu`'s `hc_narrow`), its pairs held for the
//! block's sites, and the router over them. The e2e gate's fixture has mixes of rank 320, which the
//! arm leaves on the f32 rows.
//!
//! The file is `tools/ref/synth-qwen4.py`'s four layers (three delta layers, one selecting, the PLE
//! site on layer 1), whose bytes the script pins; any `qwen4exp` file with a narrow mix opens, as a
//! DFlash 2 server opens it (its records hold a window of eight rows). Its
//! weights are noise: the clauses are bits of one arm against itself and launches against their own
//! operands, never a distance from a reference.
//!
//! - (s) the captured step and the captured verifies of 2, 4 and 8 rows hold the launches the
//!   header counts ([`Narrow::ran`]): every dense site, three a mix, a router over the pairs behind
//!   each feed-forward mix, and as many nodes as the f32 arm's with the arm's packings.
//! - (l) every dense launch of the steps is the f64 product of its own BF16 operands
//!   ([`narrow38::launches_hold`]).
//! - (v) a verify of 2, 4 and 8 rows, kept whole, gives every row's token and logits and the two
//!   steps after it bit for bit as the steps of those rows; so does one pass of two slots' four
//!   rows each, after different prefixes, against each slot's own steps.
//! - (r) the arm's logits are not the f32 arm's, and turned off the f32 arm's bits are back.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_qwen4exp_narrow", gate::run())
}

#[cfg(feature = "gpu")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "gpu")]
#[path = "shared/narrow38.rs"]
mod narrow38;

#[cfg(feature = "gpu")]
#[path = "shared/q38_arch.rs"]
mod q38_arch;

#[cfg(feature = "gpu")]
#[path = "shared/qwen38_open.rs"]
#[allow(
    dead_code,
    reason = "the e2e gate prints and reads the plan's facts; this gate reads the header's counts"
)]
mod qwen38_open;

#[cfg(feature = "gpu")]
mod gate {
    use crate::narrow38::{self, Narrow};
    use crate::qwen38_open::{Open38, open_split};
    use bloomery_gpu::arch::qwen3moe::Qwen38Model;
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::kv_format::KvQ8;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path, tier, verdict};
    use bloomery_levers::{CARD_BUDGET, KvHost};
    use gguf::Split;
    use model::arch::qwen35moe::place::{Experts, PlanInputs};
    use runtime::swaprule::KeptRows;

    /// Cache rows: the clauses' positions, with room.
    const CTX: usize = 512;
    /// Rows of the widest verify, a DFlash 2 window's, and of a slot's half of it.
    const ROWS: usize = 8;
    const HALF: usize = ROWS / 2;
    /// Positions before a verify, and the ids after its rows that are stepped.
    const PREFIX: usize = 3;
    const AFTER: usize = 2;

    /// The id at position `i` of every run: distinct, inside the vocabulary, no named special.
    fn id(i: usize) -> u32 {
        1000 + 37 * i as u32
    }

    /// Each position's token and logits.
    type Rows = Vec<(u32, Vec<f32>)>;

    fn same(a: &Rows, b: &Rows) -> bool {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|((t, x), (u, y))| t == u && bits(x) == bits(y))
    }

    /// The step of each of `ids` from where the model stands.
    fn steps(m: &mut Qwen38Model, ids: impl Iterator<Item = usize>) -> Result<Rows, GateError> {
        ids.map(|i| Ok((m.step(&[id(i)])?, m.logits()?))).collect()
    }

    /// The steps of positions `from ..` through `rows` rows and [`AFTER`] more, `from` stepped to
    /// from a reset.
    fn want(m: &mut Qwen38Model, from: usize, rows: usize) -> Result<Rows, GateError> {
        m.reset()?;
        steps(m, 0..from)?;
        steps(m, from..from + rows + AFTER)
    }

    /// (v)'s verify of `T` rows after [`PREFIX`] steps, against the steps, and (s)'s of its graph.
    fn verify<const T: usize>(m: &mut Qwen38Model, n: Narrow) -> Result<bool, GateError> {
        let want = want(m, PREFIX, T)?;
        let nodes = m.capture_rows::<T>()?;
        let counted = m.body("verify")?.verify_launches(T);
        let mut ok = n.ran(&format!("verify T={T}"), &m.rows_graph_nodes::<T>()?);
        m.reset()?;
        steps(m, 0..PREFIX)?;
        let tokens = m.step_rows::<T>(std::array::from_fn(|i| id(PREFIX + i)))?;
        let mut got: Rows = tokens
            .into_iter()
            .zip(m.rows_logits::<T>()?.iter().cloned())
            .collect();
        m.rollback((PREFIX + T) as u32)?;
        m.keep_rows(KeptRows::prefix(T), PassKind::Pair)?;
        got.extend(steps(m, PREFIX + T..PREFIX + T + AFTER)?);
        let rows = same(&got[..T].to_vec(), &want[..T].to_vec());
        let after = same(&got, &want);
        ok &= rows && after && nodes == counted;
        println!(
            "verify T={T}: every row's token and logits bit for bit the steps' {rows}, and the \
             {AFTER} steps after {after}; graph_nodes={nodes} (the program counts {counted}) {}",
            verdict(rows && after && nodes == counted)
        );
        Ok(ok)
    }

    /// (v)'s pass of two slots: slot `s` stands `s` ids further than slot 0.
    fn two_slots(m: &mut Qwen38Model) -> Result<bool, GateError> {
        let mut solo = Vec::new();
        for s in 0..2 {
            m.select_slot(s)?;
            solo.push(want(m, PREFIX + s, HALF)?);
        }
        for s in 0..2 {
            m.select_slot(s)?;
            m.reset()?;
            steps(m, 0..PREFIX + s)?;
        }
        let of = |s: usize| -> [u32; HALF] { std::array::from_fn(|i| id(PREFIX + s + i)) };
        let (a, b) = (of(0), of(1));
        let out = m.verify_slots(&[(0, &a), (1, &b)])?;
        let logits = m.slots_logits()?;
        m.commit_slots(&[HALF, HALF])?;
        let mut rows = out.ids.iter().copied().zip(logits);
        let mut ok = true;
        for (s, want) in solo.iter().enumerate() {
            let mut got: Rows = rows.by_ref().take(HALF).collect();
            m.select_slot(s)?;
            let from = PREFIX + s + HALF;
            got.extend(steps(m, from..from + AFTER)?);
            let bits = same(&got, want);
            ok &= bits;
            println!(
                "one pass of two slots' {HALF} rows, slot {s}: its rows and the {AFTER} steps \
                 after bit for bit its own steps' {bits} {}",
                verdict(bits)
            );
        }
        m.select_slot(0)?;
        Ok(ok)
    }

    /// (l): the launches of the first [`PREFIX`]` + 1` steps, position 0's printed one by one.
    fn launches(m: &mut Qwen38Model, file: &Split) -> Result<bool, GateError> {
        m.reset()?;
        m.set_mode(StepMode::Eager);
        m.set_narrow_taps(true)?;
        let mut ok = true;
        for t in 0..=PREFIX {
            m.step(&[id(t)])?;
            let (gpu, _, b) = m.body_parts("launches")?;
            let sites = b.narrow_taps(gpu)?;
            let label = format!("position {t}");
            ok &= narrow38::launches_hold(file, (&label, &sites), t == 0)?;
        }
        m.set_narrow_taps(false)?;
        m.set_mode(StepMode::Graph);
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[CARD_BUDGET])?;
        let path = ref_model_path()?;
        let file = open_split(&path)?;
        let inputs = PlanInputs::describe(&file)?;
        let shape = crate::q38_arch::shape_of(&inputs.spec, &file)?;
        let n = Narrow::of(&shape, &file);
        println!("narrow arm, from the header: {n:?}");
        if n.mixes == 0 || n.routers == 0 {
            return Err(format!(
                "{}: no mix the narrow arm runs (Q8_0 of rank 256), which this gate is for",
                path.display()
            )
            .into());
        }
        let plan_levers = tier::plan_levers(&file, &levers, 0)?;
        let mut m = Open38 {
            card: tier::card(crate::gate_card::card)?,
            ctx: CTX,
            ub: bloomery_gpu::arch::qwen3moe::ubatch::ubatch_for(CTX)?,
            experts: Experts::Card,
            slots: 2,
            plan_levers: &plan_levers,
            host: levers.host(),
            room: None,
            residency: Residency::Off,
            kv: KvQ8::F16,
            kv_host: KvHost::Off,
        }
        .plan(open_split(&path)?)?
        .open_dflash2()?
        .model;
        m.add_slots(2)?;
        m.select_slot(0)?;

        let wide = want(&mut m, PREFIX, ROWS)?;
        let wide_nodes = m.capture_step()?;
        m.set_narrow(true)?;
        let narrow = want(&mut m, PREFIX, ROWS)?;
        let nodes = m.capture_step()?;
        let mut ok = n.ran("step", &m.step_graph_nodes()?) && nodes == n.nodes(wide_nodes);
        println!(
            "narrow step: graph_nodes={nodes} (want the f32 arm's {wide_nodes} and {} packings) {}",
            n.packs,
            verdict(nodes == n.nodes(wide_nodes))
        );
        ok &= launches(&mut m, &file)?;
        ok &= verify::<2>(&mut m, n)?;
        ok &= verify::<4>(&mut m, n)?;
        ok &= verify::<ROWS>(&mut m, n)?;
        ok &= two_slots(&mut m)?;
        let ran = narrow
            .iter()
            .zip(&wide)
            .all(|((_, a), (_, b))| a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()));
        m.set_narrow(false)?;
        let back = same(&want(&mut m, PREFIX, ROWS)?, &wide);
        ok &= ran && back;
        println!(
            "narrow arm: every position's logits differ from the f32 arm's={ran}, off again the \
             f32 arm's bits={back} {}",
            verdict(ran && back)
        );
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
}
