//! The Qwen4 family's narrow arm on the shape a DFlash 2 file drafts for: hidden 2,048, mixes of
//! rank 256, and so the tensor-core mix (`bloomery_gpu`'s `hc_narrow`), its pairs held for the
//! block's sites, and the router over them. The e2e gate's fixture has mixes of rank 320, which the
//! arm leaves on the f32 rows.
//!
//! The file is `tools/ref/synth-qwen4.py`'s four layers (three delta layers, one selecting, the PLE
//! site on layer 1), whose bytes the script pins; any `qwen4exp` file with a narrow mix opens, as a
//! DFlash 2 server opens it (its records hold a window of eight rows). Its
//! weights are noise: the clauses are bits of one arm against itself, launches against their own
//! operands and one walk against another, never a distance from a reference. The recipe runs the bin
//! on the script's `--routed` file too, the same layers with the routed types of the published
//! Qwen4-35B GSQ-RCO files (Q2_0, Q3_K and Q2_K gates and ups in one load), whose card route holds
//! both activation forms.
//!
//! - (s) the captured step and the captured verifies of 2, 4 and 8 rows hold the launches the
//!   header counts ([`Narrow::ran`]): every dense site, three a mix, a router over the pairs behind
//!   each feed-forward mix, and as many nodes as the header's shape says of either arm
//!   (`Shape::folds`).
//! - (e) the steps of both arms and those verifies run the PLE site's key and value products where
//!   the header says, off the graph's edges ([`PleSite::holds`]): in this file, whose two weights
//!   are BF16, ahead of the site's layer, and the site's gate waits for both.
//! - (l) every dense launch of the steps is the f64 product of its own BF16 operands
//!   ([`narrow38::launches_hold`]).
//! - (v) a verify of 2, 4 and 8 rows, kept whole, gives every row's token and logits and the two
//!   steps after it bit for bit as the steps of those rows; so does one pass of two slots' four
//!   rows each, after different prefixes, against each slot's own steps.
//! - (p) a prompt pass of one row that reads no head leaves the target's streams a step of that id
//!   leaves, where a draft and a checkpoint read them.
//! - (g) the ubatch walk of [`WALK`] ids with the steps' routes planted takes their experts at every
//!   layer and leaves every row's final streams within [`walk_band`] of the step's: a routed gate and
//!   up read by the step's launch and by the walk's GEMM, each in its own activation form. A line a
//!   layer says how far the walk's rows stand from the steps' behind it, beside the layer's routed
//!   types, and the first layer past its own band is named.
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
#[path = "shared/ple_site.rs"]
mod ple_site;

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
    use crate::ple_site::PleSite;
    use crate::qwen38_open::{Open38, open_split};
    use bloomery_gpu::arch::qwen3moe::{Prompt38, Qwen38Model, RouteTap, TargetRows};
    use bloomery_gpu::host::PassKind;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::kv_format::KvQ8;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::q38_fixture::Shape;
    use bloomery_gpu_gates::rounding::q8_32_rel;
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path, tier, verdict};
    use bloomery_levers::{CARD_BUDGET, KvHost};
    use gguf::Split;
    use model::arch::dflash2::FeatureTap;
    use model::arch::qwen35moe::names;
    use model::arch::qwen35moe::place::{Experts, PlanInputs};
    use runtime::prompt::CallEnd;
    use runtime::swaprule::KeptRows;

    /// Cache rows: the clauses' positions, with room.
    const CTX: usize = 512;
    /// Rows of the widest verify, a DFlash 2 window's, and of a slot's half of it.
    const ROWS: usize = 8;
    const HALF: usize = ROWS / 2;
    /// Positions before a verify, and the ids after its rows that are stepped.
    const PREFIX: usize = 3;
    const AFTER: usize = 2;
    /// Positions of (g)'s walk: one ubatch, past the rows of an eager pass.
    const WALK: usize = 48;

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

    /// The launches of a walk that holds `served` with every layer's host leg and card leg, on this
    /// gate's plan, which puts every expert on the card: less each layer's go, wait and card sum,
    /// and the shared add of a layer whose down runs it (`Folds::downs`).
    fn own_launches(shape: &Shape, served: usize) -> usize {
        served - shape.memops() - shape.n_layer - shape.folds.downs.len()
    }

    /// (v)'s verify of `T` rows after [`PREFIX`] steps, against the steps, and (s)'s and (e)'s of
    /// its graph, which holds `want_nodes`.
    fn verify<const T: usize>(
        m: &mut Qwen38Model,
        (n, ple, want_nodes): (Narrow, PleSite, usize),
    ) -> Result<bool, GateError> {
        let want = want(m, PREFIX, T)?;
        let nodes = m.capture_rows::<T>()?;
        let counted = m.body("verify")?.verify_launches(T);
        let (label, list) = (format!("verify T={T}"), m.rows_graph_nodes::<T>()?);
        let mut ok = n.ran(&label, &list);
        ok &= ple.holds(&label, m, (&list, &m.rows_graph_waits::<T>()?))?;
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
        let structure = nodes == counted && nodes == want_nodes;
        ok &= rows && after && structure;
        println!(
            "verify T={T}: every row's token and logits bit for bit the steps' {rows}, and the \
             {AFTER} steps after {after}; graph_nodes={nodes} (want {want_nodes}; the program counts \
             {counted}) {}",
            verdict(rows && after && structure)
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

    /// (p): the first id's row and the row after [`PREFIX`] steps.
    fn headless(m: &mut Qwen38Model) -> Result<bool, GateError> {
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let mut ok = true;
        for at in [0, PREFIX] {
            m.reset()?;
            steps(m, 0..=at)?;
            let want = bits(m.target_streams(TargetRows::Step, 1)?);
            m.reset()?;
            steps(m, 0..at)?;
            let mut got = Vec::new();
            let mut sink = |m: &mut Qwen38Model, walk: TargetRows, _: u32, rows: usize| {
                got = m.target_streams(walk, rows)?;
                Ok(())
            };
            m.prompt38_call(&[id(at)], Prompt38::Pass, CallEnd::Unread, Some(&mut sink))?;
            let got = bits(got);
            let same = !got.is_empty() && got == want;
            ok &= same;
            println!(
                "a one-row pass with no head at position {at}: its streams bit for bit the step's \
                 {same} {}",
                verdict(same)
            );
        }
        m.reset()?;
        Ok(ok)
    }

    /// (g)'s band over `n` layers [derived: `gate_qwen4exp_e2e`'s error model with both sides
    /// quantized]. A q8 activation of 32 values moves a dot by at most `q = q8_32_rel` of it, one of
    /// 128 values by `2q` (the largest crest, √128). A layer's mixer and shared expert part the two
    /// walks by `2q` (`gemm_band`); a routed gate, up and down each read an activation of their own
    /// on each side, `√3 · 2q` a side. Independent, `√28 · q` a layer and `√n` of that over the
    /// layers. It holds for stacks whose rows share no mean, as the synthetic files' do
    /// (`tools/ref/synth-qwen4.py`): a mean common to a stack's rows reads the sum of its input, and
    /// so its rounding, in every row at once.
    fn walk_band(n: usize) -> f64 {
        (28.0 * n as f64).sqrt() * q8_32_rel()
    }

    /// How far each row of `got` is from the row of `want`, over the norm of `want`'s: rows of
    /// `width` values. A row that is not finite is infinitely far.
    fn far(got: &[f32], want: &[f32], width: usize) -> Vec<f64> {
        got.chunks_exact(width.max(1))
            .zip(want.chunks_exact(width.max(1)))
            .map(|(g, w)| {
                let (mut e2, mut w2) = (0.0f64, 0.0f64);
                for (&a, &b) in g.iter().zip(w) {
                    e2 += (f64::from(a) - f64::from(b)).powi(2);
                    w2 += f64::from(b).powi(2);
                }
                let rel = (e2 / w2).sqrt();
                if rel.is_finite() { rel } else { f64::INFINITY }
            })
            .collect()
    }

    /// (g)'s record: a line a layer, how far the walk's rows are from the steps' behind it
    /// (`behind[l]`, a row a position) against [`walk_band`] of the layers so far, and the first
    /// layer past its own. The streams' mean stands for them behind every layer but the last, whose
    /// final streams are the clause's own.
    fn by_layer(file: &Split, behind: &[Vec<f64>]) {
        let ty = |name: String| {
            file.find(&name)
                .map_or_else(|| "none".to_string(), |(_, t)| t.ty.to_string())
        };
        let mut first = None;
        for (l, rows) in behind.iter().enumerate() {
            let band = walk_band(l + 1);
            let (at, worst) = rows
                .iter()
                .copied()
                .enumerate()
                .fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
            let mut sorted = rows.clone();
            sorted.sort_by(f64::total_cmp);
            let middle = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
            let mix = [
                names::ffn_gate_exps(l),
                names::ffn_up_exps(l),
                names::ffn_down_exps(l),
            ]
            .map(ty)
            .join(" ");
            if worst > band && first.is_none() {
                first = Some(format!("layer {l} ({mix})"));
            }
            println!(
                "the ubatch walk behind layer {l} (gate, up, down {mix}): the farthest row {worst:.3e} \
                 (position {at}), the middle one {middle:.3e}, of the step's (band {band:.3e})"
            );
        }
        println!(
            "the ubatch walk's first layer past its band: {}",
            first.as_deref().unwrap_or("none")
        );
    }

    /// (g): the ubatch walk's rows against the steps'.
    fn walk(m: &mut Qwen38Model, layers: usize, file: &Split) -> Result<bool, GateError> {
        let ids: Vec<u32> = (0..WALK).map(id).collect();
        m.reset()?;
        m.set_mode(StepMode::Eager);
        m.set_layer_taps(true)?;
        // The streams' mean entering each layer past the first: behind the layer below it.
        m.set_draft_tap_point(Some(FeatureTap::LayerInput))?;
        m.set_draft_taps(&(1..layers).collect::<Vec<_>>())?;
        let mut want_means: Vec<f32> = Vec::new();
        let mut want: Vec<f32> = Vec::new();
        let mut routes: Vec<Vec<RouteTap>> = Vec::with_capacity(WALK);
        for &t in &ids {
            m.step(&[t])?;
            want.extend(m.target_streams(TargetRows::Step, 1)?);
            want_means.extend_from_slice(m.draft_taps(1)?);
            let (gpu, _, b) = m.body_parts("walk")?;
            routes.push(b.route_taps(gpu)?);
        }
        m.set_layer_taps(false)?;
        m.set_mode(StepMode::Graph);
        m.reset()?;
        {
            let (gpu, _, b) = m.body_parts("walk")?;
            b.set_ubatch_route_taps(gpu, WALK)?;
            b.plant_ubatch_routes(gpu, Some((0, &routes)))?;
        }
        let (mut got, mut got_means) = (Vec::new(), Vec::new());
        let mut sink = |m: &mut Qwen38Model, walk: TargetRows, _: u32, rows: usize| {
            got.extend(m.target_streams(walk, rows)?);
            got_means.extend_from_slice(m.draft_taps(rows)?);
            Ok(())
        };
        m.prompt38_call(&ids, Prompt38::Gemm, CallEnd::Unread, Some(&mut sink))?;
        let ran = {
            let (gpu, _, b) = m.body_parts("walk")?;
            let ran = b.ubatch_route_taps(gpu, 0, WALK)?;
            b.set_ubatch_route_taps(gpu, 0)?;
            b.plant_ubatch_routes(gpu, None)?;
            ran
        };
        m.set_draft_taps(&[])?;
        m.reset()?;
        let experts = ran.len() == WALK
            && ran
                .iter()
                .flatten()
                .zip(routes.iter().flatten())
                .all(|(a, b)| a.ids == b.ids);
        let width = want.len() / WALK;
        let whole = width > 0 && got.len() == want.len() && got_means.len() == want_means.len();
        let ends = far(&got, &want, width);
        // A position's row of means is the tapped layers' side by side.
        let mean = want_means.len() / WALK / (layers - 1).max(1);
        let of = |v: &[f32], l: usize| -> Vec<f32> {
            v.chunks_exact(mean.max(1))
                .skip(l)
                .step_by((layers - 1).max(1))
                .flatten()
                .copied()
                .collect()
        };
        let mut behind: Vec<Vec<f64>> = (0..layers - 1)
            .map(|l| far(&of(&got_means, l), &of(&want_means, l), mean))
            .collect();
        behind.push(ends.clone());
        by_layer(file, &behind);
        let worst = ends.iter().copied().fold(0.0, f64::max);
        let band = walk_band(layers);
        let ok = experts && whole && worst <= band;
        println!(
            "the ubatch walk of {WALK} ids on the steps' routes: the steps' experts {experts}, rows \
             {} of {WALK}, the farthest row's streams {worst:.3e} of the step's (band {band:.3e}) {}",
            got.len().checked_div(width).unwrap_or(0),
            verdict(ok)
        );
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let levers = bloomery_levers::at_main(&[CARD_BUDGET])?;
        let path = ref_model_path()?;
        let file = open_split(&path)?;
        let inputs = PlanInputs::describe(&file)?;
        let shape = crate::q38_arch::shape_of(&inputs.spec, &file)?;
        let n = Narrow::of(&shape, &file);
        let ple = PleSite::of(&shape, &file)?;
        println!("narrow arm, from the header: {n:?}; {ple:?}");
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
            mtp: None,
        }
        .plan(open_split(&path)?)?
        .open_dflash2()?
        .model;
        m.add_slots(2)?;
        m.select_slot(0)?;

        let wide = want(&mut m, PREFIX, ROWS)?;
        let wide_nodes = m.capture_step()?;
        let folds = &shape.folds;
        let want_wide =
            own_launches(&shape, shape.nodes_decode_card(shape.n_layer)) - folds.routes.len();
        println!(
            "f32 step: graph_nodes={wide_nodes} (want {want_wide}: {folds:?}) {}",
            verdict(wide_nodes == want_wide)
        );
        let mut ok = ple.holds(
            "f32 step",
            &m,
            (&m.step_graph_nodes()?, &m.step_graph_waits()?),
        )?;
        let streams = headless(&mut m)? & walk(&mut m, shape.n_layer, &file)?;
        // The f32 arm's step folds a mix's norm into its down, runs a selecting layer's input sites
        // as one launch and routes in its gate·up; the narrow arm's does none of the three.
        let own = want_wide + folds.enters + folds.joined + folds.routes.len();
        m.set_narrow(true)?;
        let narrow = want(&mut m, PREFIX, ROWS)?;
        let nodes = m.capture_step()?;
        let list = m.step_graph_nodes()?;
        ok &= n.ran("step", &list) && nodes == n.nodes(own) && wide_nodes == want_wide;
        ok &= ple.holds("narrow step", &m, (&list, &m.step_graph_waits()?))?;
        println!(
            "narrow step: graph_nodes={nodes} (want the f32 arm's {wide_nodes}, {} launches it \
             folds alone and {} packings) {}",
            own - wide_nodes,
            n.packs,
            verdict(nodes == n.nodes(own))
        );
        ok &= launches(&mut m, &file)?;
        // Every layer is without a host leg here.
        let every: Vec<usize> = (0..shape.n_layer).collect();
        let (integrated, beside) = (m.gpu().row_prefetch(), m.gpu().beside());
        let fused = shape.fused_gate_ups(&every, integrated);
        let want_verify = |rows| {
            let card = shape.nodes_verify_card(shape.n_layer) + shape.by_name_copies(rows, beside);
            n.nodes(own_launches(&shape, card) - 2 * fused)
        };
        ok &= verify::<2>(&mut m, (n, ple, want_verify(2)))?;
        ok &= verify::<4>(&mut m, (n, ple, want_verify(4)))?;
        ok &= verify::<ROWS>(&mut m, (n, ple, want_verify(ROWS)))?;
        ok &= two_slots(&mut m)?;
        let ran = narrow
            .iter()
            .zip(&wide)
            .all(|((_, a), (_, b))| a.iter().zip(b).any(|(x, y)| x.to_bits() != y.to_bits()));
        m.set_narrow(false)?;
        let back = same(&want(&mut m, PREFIX, ROWS)?, &wide);
        ok &= ran && back && streams;
        println!(
            "narrow arm: every position's logits differ from the f32 arm's={ran}, off again the \
             f32 arm's bits={back} {}",
            verdict(ran && back)
        );
        if ok { Ok(()) } else { Err(checks_failed()) }
    }
}
