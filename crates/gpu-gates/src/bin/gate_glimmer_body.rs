//! The Muse Glimmer body gate: `bloomery_gpu_glimmer`'s step (one token a launch chain) and prompt pass (units of up to 512 rows)
//! on the cut of the vendor's NVFP4 folder (`tools/fixture-cuts/glimmer-nvfp4.json`, layers 0 to 3) against the frozen f32 forward
//! of that cut (`refset::arch::glimmer::nvfp4::FX`, sets a to e, the W4A16 arm: every activation f32 in the oracle, the body's
//! sites quantize theirs to 8 bits). Each sequence is fed whole, teacher-forced on the ids of its `.full.ids` file, so a tap row
//! is the oracle's row of the same position.
//!
//! The clauses (each line ends in PASS or FAIL):
//!
//! - `taps_<set>_<walk>`: every tap the body keeps (the embedding norm and each layer's output at every position from the set's
//!   first tapped one; the attention's pre-norm rows, its output projection, the join's output, the block's pre-norm rows and its
//!   down rows at layers 0 to 3) within [`TAP_BAND`] of the oracle's row, relative L2 over the row; the walks are the steps
//!   and the pass (the prompt as units of 512 rows, then steps).
//! - `logits_<set>_<walk>`: `result_output` at every row from the prompt's last position within [`LOGITS_BAND`]; the pass
//!   walk's first row is the pass tail's (`Head::enqueue_softcapped`: a tail that skips the epilogue is no softcap of 20).
//! - `join_<set>`: each sandwich join recomputed on the host from the body's own taps (the post norm at the description's epsilon
//!   over the output projection's rows, times the resident gain, added to the layer's input) agrees with the body's join output
//!   within [`JOIN_BAND`]. The post norm's epsilon moves a tap by 4.9e-3 of a row at most on the cut (set e, layer 2), below the
//!   body's own quantization noise against an f32 oracle, so the oracle's taps cannot hold it; this clause does.
//! - `pass_is_steps_<set>`: the pass walk's taps and logits against the steps walk's, within [`WALK_BAND`], bit counts printed.
//! - `wrap_pass_is_steps`: [`WRAP_IDS`] ids (set d's, repeated) past the window ring's physical rows (the cut's `ring_rows(2048,
//!   ctx)`), the pass's last row against the steps' within [`WALK_BAND`].
//! - `graph_is_eager`: the captured step (the graph the seat and the timed row replay, taps off) from position 0 over set a's ids,
//!   each position's logits row against the eager walk's within [`WALK_BAND`], the graph's node count printed.
//! - `refusals`: an id past the vocabulary refused by name before any unit, an empty prompt, and the model steps after them.
//! - `finite_and_fault_clean`: every row read is finite and the fault word clean.
//!
//! Fixture-only here (`tools/ref/fixture-only.sh`): the sets are the cut's.
//!
//! FAIL-first (each mutant of the body applied on the box as a patch file and reverted by it): rope on the full layers, no window
//! on the sliding layers, the join's epsilon read from the pre-norm's (`rms_eps`), the pass tail without the softcap, the step's
//! `checked_sub` guard back (a capture before any token is held), a made gain read back with a NaN (the load's named refusal).

#[cfg(feature = "glimmer")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(feature = "glimmer")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glimmer")]
mod gate {
    use crate::gate_card;
    use bloomery_gpu::folder::Folder;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::{GateError, RefManifest, data_dir, ref_tensor_logical_in, verdict};
    use bloomery_gpu_glimmer::{
        GlimmerBody, GlimmerModel, PASS_ROWS, PrefillMode, Tap, TapKind, attach_pass,
        prefill_inputs, prompt, set_taps, take_taps,
    };
    use model::arch::glimmer::place::{PlanInputs, plan_inputs};
    use model::arch::models::Residual;
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use refset::arch::glimmer::nvfp4::{self, FX, FX_SETS, Seq};
    use std::path::{Path, PathBuf};

    pub const NAME: &str = "gate_glimmer_body";

    /// The relative L2 distance of a tap row from the oracle's the body may keep.
    // PIN(2026-12-19): provisional, derived before the first run. The body's sites quantize their activations to 8 bits in blocks
    // of 128 (dp4a): the relative error of a dot product from that is (amax / rms of the block) / (127 * sqrt(12)), about 6e-3
    // for a Gaussian block (amax / rms = 2.8) and 2.5e-2 on a massive-activation row (amax / rms = 11); over the cut's four
    // layers [derived] 6e-3 to 2e-2 per tap. The band is 3e-2: above that floor, below the recorded effect of the mutants on
    // the taps it covers: rope on the full layers 2.96e-1 at l_out-3 (set a, w4a16), the window dropped 5.20e-2 at l_out-1
    // (set d, position 2,201), both [measured, tools/ref/glimmer-mutants.py on the cut's sets 2026-12-19].
    const TAP_BAND: f64 = 3.0e-2;

    /// The relative L2 distance of a logits row from the oracle's. PIN(2026-12-19): provisional as TAP_BAND (the head
    /// is one more quantized site and a norm; rope on the full layers moves `result_output` 2.96e-1 on set a [measured]).
    const LOGITS_BAND: f64 = 3.0e-2;

    /// The distance of the host's recomputed join from the body's. PIN(2026-12-19): f32 arithmetic of a norm over 6,656 values and
    /// one add [derived: 1e-6 of a row]; the post norm at 1e-5 where the graph reads 1e-8 moves the join by 4.9e-3 of a row
    /// of the delta (set e, layer 2, [measured] by the oracle's mutant), 49 times the band.
    const JOIN_BAND: f64 = 1.0e-4;

    /// The distance of the pass walk from the steps walk. PIN(2026-12-19): provisional [derived]: a wide launch computes a row as
    /// the one-row launch does (the Ergo pass held that bit for bit on the same binding); f32 reorderings would give 1e-6
    /// over four layers, the band is 10 times that.
    const WALK_BAND: f64 = 1.0e-5;

    /// The ids of the wrap clause: set d's 2,208 repeated to this many, past a 2,048-key window ring's physical rows.
    const WRAP_IDS: usize = 3000;

    /// The positions a load holds: [`WRAP_IDS`] and the steps after.
    const CTX: usize = 3072;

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

    fn ids_of(text: &str) -> Vec<u32> {
        text.split_whitespace()
            .map(|t| t.parse().expect("an id of a sequence file"))
            .collect()
    }

    /// The tap rows of a walk by tap name and position.
    type Rows = std::collections::BTreeMap<String, std::collections::BTreeMap<usize, Vec<f32>>>;

    /// The fed rows of one walk: every tap row by name and position, and the logits rows from the prompt's last position.
    struct Fed {
        taps: Rows,
        logits: Vec<Vec<f32>>,
    }

    fn rows_of(taps: &[Tap], hidden: usize) -> Rows {
        let mut rows = Rows::new();
        for t in taps {
            let at = rows.entry(tap_name(t.kind, t.layer)).or_default();
            for (i, row) in t.values.chunks_exact(hidden).enumerate() {
                at.insert(t.pos as usize + i, row.to_vec());
            }
        }
        rows
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Walk {
        Steps,
        Pass,
    }

    impl Walk {
        fn word(self) -> &'static str {
            match self {
                Walk::Steps => "steps",
                Walk::Pass => "pass",
            }
        }
    }

    fn open(folder_path: &Path) -> Result<(GlimmerModel, PlanInputs), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        let opened = bloomery_gpu_gates::model_file::open_folder(folder_path)?;
        let mut inputs = plan_inputs(&opened.header)?;
        inputs.room = (PLAN_ROOM, HostRead::Given);
        let inputs = prefill_inputs(inputs, PrefillMode::Batch, PASS_ROWS)?;
        gate_card::init()?;
        let mut machine = gate_card::plan_gate(inputs.model.layers);
        workstation::token_on_stage(&mut machine);
        let place = PlanLevers::from_levers(&levers)?;
        let plan = inputs.plan(&machine, CTX as u64, &place)?;
        let model = Folder::new(opened.header, opened.source);
        let mut m = GlimmerBody::open_placed(model, &plan, &inputs, 0, levers.host())?;
        attach_pass(&mut m, &inputs)?;
        Ok((m, inputs))
    }

    /// Feed `ids` from position 0 on a reset model: the steps one id each, or the pass over the first `prompt` ids then steps;
    /// the taps from position `from` at the layers `layers`, the logits row of each position from `prompt - 1`.
    fn feed(
        m: &mut GlimmerModel,
        ids: &[u32],
        (prompt_len, from, layers): (usize, u32, &[usize]),
        walk: Walk,
        (vocab, hidden): (usize, usize),
    ) -> Result<Fed, GateError> {
        m.reset()?;
        set_taps(m, true, (layers, from))?;
        take_taps(m)?;
        let mut logits = Vec::new();
        let mut row = |m: &mut GlimmerModel| -> Result<(), GateError> {
            let mut r = vec![0.0f32; vocab];
            m.logits_into(&mut r)?;
            logits.push(r);
            Ok(())
        };
        match walk {
            Walk::Steps => {
                for (i, &id) in ids.iter().enumerate() {
                    m.step(&[id])?;
                    if i + 1 >= prompt_len {
                        row(m)?;
                    }
                }
            }
            Walk::Pass => {
                prompt(m, &ids[..prompt_len])?;
                row(m)?;
                for &id in &ids[prompt_len..] {
                    m.step(&[id])?;
                    row(m)?;
                }
            }
        }
        let taps = rows_of(&take_taps(m)?, hidden);
        Ok(Fed { taps, logits })
    }

    fn oracle(man: &RefManifest, name: &str, width: usize) -> Result<Vec<Vec<f32>>, GateError> {
        let all = ref_tensor_logical_in(&man.dir, man.tensor(name, 0)?)?;
        Ok(all.chunks_exact(width).map(<[f32]>::to_vec).collect())
    }

    fn tap_name(kind: TapKind, layer: usize) -> String {
        match kind {
            TapKind::EmbdNorm => "embd_norm".into(),
            TapKind::AttnNorm => format!("attn_norm-{layer}"),
            TapKind::AttnOProj => format!("attn_o_proj-{layer}"),
            TapKind::FfnInp => format!("ffn_inp-{layer}"),
            TapKind::FfnNorm => format!("ffn_norm-{layer}"),
            TapKind::FfnOut => format!("ffn_out-{layer}"),
            TapKind::LOut => format!("l_out-{layer}"),
        }
    }

    /// The worst row distance of `taps` from the oracle's, by tap name: (distance, position).
    fn tap_distances(
        taps: &Rows,
        man: &RefManifest,
        seq: &Seq,
        hidden: usize,
    ) -> Result<std::collections::BTreeMap<String, (f64, usize)>, GateError> {
        let mut worst = std::collections::BTreeMap::new();
        for (name, rows) in taps {
            let want = oracle(man, name, hidden)?;
            for (&pos, row) in rows {
                let w = seq
                    .tap_row(pos)
                    .and_then(|r| want.get(r))
                    .ok_or_else(|| format!("{name}: no oracle row at position {pos}"))?;
                let d = rel(row, w);
                let e = worst.entry(name.clone()).or_insert((0.0f64, pos));
                if d > e.0 {
                    *e = (d, pos);
                }
            }
        }
        Ok(worst)
    }

    fn logits_distance(
        fed: &Fed,
        man: &RefManifest,
        seq: &Seq,
        vocab: usize,
    ) -> Result<(f64, usize, usize), GateError> {
        let rows = oracle(man, "result_output", vocab)?;
        let (mut worst, mut at, mut agree) = (0.0f64, 0usize, 0usize);
        for (i, got) in fed.logits.iter().enumerate() {
            let want = rows
                .get(i)
                .ok_or_else(|| format!("result_output: no oracle row {i}"))?;
            let d = rel(got, want);
            if d > worst {
                (worst, at) = (d, seq.prompt - 1 + i);
            }
            agree += usize::from(argmax(got) == argmax(want));
        }
        Ok((worst, at, agree))
    }

    fn argmax(row: &[f32]) -> usize {
        let mut best = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        best
    }

    /// The host's recomputed joins of `fed`'s taps, the worst distance from the body's join output: layer `l`'s attention join
    /// is `input + gain * rms_norm(o_proj)` at the description's epsilon, the block's `ffn_inp + gain * rms_norm(down)`.
    fn join_distance(
        m: &mut GlimmerModel,
        inputs: &PlanInputs,
        fed: &Fed,
        layers: &[usize],
        hidden: usize,
    ) -> Result<(f64, String), GateError> {
        let (gpu, w, _) = m.body_parts(NAME)?;
        let mut worst = (0.0f64, String::new());
        for &l in layers {
            let Residual::Sandwich { eps, .. } = inputs.spec.layers[l].residual else {
                return Err(format!("layer {l}: not a sandwich").into());
            };
            let gain = |name: &str| -> Result<Vec<f32>, GateError> {
                Ok(w.f32_buf(NAME, name)?.to_host_vec(gpu.stream())?)
            };
            let attn_gain = gain(&format!("blk.{l}.post_attention_norm.weight"))?;
            let ffn_gain = gain(&format!("blk.{l}.post_ffw_norm.weight"))?;
            let input = if l == 0 {
                "embd_norm".to_string()
            } else {
                format!("l_out-{}", l - 1)
            };
            let get = |name: &str| {
                fed.taps
                    .get(name)
                    .ok_or_else(|| format!("layer {l}: tap {name} is not kept"))
            };
            let join = |branch: &[f32], resid: &[f32], gain: &[f32]| -> Vec<f32> {
                let ms = branch
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / hidden as f64;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                (0..hidden)
                    .map(|i| {
                        (f64::from(branch[i]) * inv * f64::from(gain[i]) + f64::from(resid[i]))
                            as f32
                    })
                    .collect()
            };
            for (what, branch, resid, out, g) in [
                (
                    "attn",
                    format!("attn_o_proj-{l}"),
                    input,
                    format!("ffn_inp-{l}"),
                    &attn_gain,
                ),
                (
                    "ffn",
                    format!("ffn_out-{l}"),
                    format!("ffn_inp-{l}"),
                    format!("l_out-{l}"),
                    &ffn_gain,
                ),
            ] {
                let (branch, resid, out) = (get(&branch)?, get(&resid)?, get(&out)?);
                for (&pos, b) in branch {
                    let (Some(r), Some(o)) = (resid.get(&pos), out.get(&pos)) else {
                        continue;
                    };
                    let d = rel(&join(b, r, g), o);
                    if d > worst.0 {
                        worst = (d, format!("layer {l} {what} join, position {pos}"));
                    }
                }
            }
        }
        Ok(worst)
    }

    /// The worst distance of `pass`'s tap rows and logits rows from `steps`', and how many tap rows are bit for bit the steps'.
    fn walk_distance(steps: &Fed, pass: &Fed) -> (f64, usize, usize) {
        let (mut worst, mut same, mut total) = (0.0f64, 0usize, 0usize);
        for (name, rows) in &steps.taps {
            for (pos, a) in rows {
                let Some(b) = pass.taps.get(name).and_then(|r| r.get(pos)) else {
                    return (f64::INFINITY, same, total);
                };
                worst = worst.max(rel(b, a));
                total += 1;
                same += usize::from(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
            }
        }
        for (a, b) in steps.logits.iter().zip(&pass.logits) {
            worst = worst.max(rel(b, a));
        }
        (worst, same, total)
    }

    pub fn run() -> Result<(), GateError> {
        let folder_path = match std::env::args().nth(1) {
            Some(p) => PathBuf::from(p),
            None => {
                let shard = refset::fixture::first_shard(nvfp4::PROFILE)?;
                Path::new(&shard)
                    .parent()
                    .ok_or_else(|| format!("{shard}: no folder"))?
                    .to_path_buf()
            }
        };
        let (mut m, inputs) = open(&folder_path)?;
        let hidden = inputs.spec.hidden as usize;
        let vocab = inputs.spec.vocab as usize;
        let layers: Vec<usize> = (0..4).collect();
        let mut ok = true;
        println!(
            "{NAME}: {} loaded, resident {} bytes, ctx {CTX}, pass rows {}",
            folder_path.display(),
            m.resident_bytes(),
            m.body(NAME)?.pass().map_or(0, |p| p.rows())
        );
        for set in FX_SETS.iter().filter(|s| s.ends_with("_w4a16")) {
            let Some((_, seq, _)) = nvfp4::parse(set) else {
                return Err(format!("{set}: not a set of the family").into());
            };
            let man = RefManifest::open(&data_dir().join(set), &FX)?;
            let ids = ids_of(seq.ids);
            if ids.len() != seq.tokens {
                return Err(
                    format!("{set}: {} ids, the sequence has {}", ids.len(), seq.tokens).into(),
                );
            }
            let mut walks = Vec::new();
            for walk in [Walk::Steps, Walk::Pass] {
                m.set_mode(StepMode::Eager);
                let fed = feed(
                    &mut m,
                    &ids,
                    (seq.prompt, seq.tap_from as u32, &layers),
                    walk,
                    (vocab, hidden),
                )?;
                let worst = tap_distances(&fed.taps, &man, seq, hidden)?;
                let (name, (dist, pos)) = worst
                    .iter()
                    .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
                    .map(|(n, d)| (n.clone(), *d))
                    .ok_or("no tap kept")?;
                for (n, (d, p)) in &worst {
                    println!(
                        "  {} {} {n}: worst row distance {d:.3e} at position {p}",
                        seq.name,
                        walk.word()
                    );
                }
                check(
                    &mut ok,
                    &format!("taps_{}_{}", seq.name, walk.word()),
                    &format!(
                        "{} taps, worst {name} {dist:.3e} at position {pos} (band {TAP_BAND:.0e})",
                        worst.len()
                    ),
                    dist < TAP_BAND,
                );
                let (d, at, agree) = logits_distance(&fed, &man, seq, vocab)?;
                check(
                    &mut ok,
                    &format!("logits_{}_{}", seq.name, walk.word()),
                    &format!(
                        "{} rows, worst {d:.3e} at position {at}, argmax agrees {agree}/{} (band {LOGITS_BAND:.0e})",
                        fed.logits.len(),
                        fed.logits.len()
                    ),
                    d < LOGITS_BAND,
                );
                if walk == Walk::Steps {
                    let (jd, at) = join_distance(&mut m, &inputs, &fed, &layers, hidden)?;
                    check(
                        &mut ok,
                        &format!("join_{}", seq.name),
                        &format!("worst {jd:.3e} ({at}) (band {JOIN_BAND:.0e})"),
                        jd < JOIN_BAND,
                    );
                }
                walks.push(fed);
            }
            let (steps, pass) = (&walks[0], &walks[1]);
            let (worst, same, total) = walk_distance(steps, pass);
            check(
                &mut ok,
                &format!("pass_is_steps_{}", seq.name),
                &format!(
                    "{same}/{total} tap rows bit for bit, worst distance {worst:.3e} (band {WALK_BAND:.0e})"
                ),
                steps.taps.len() == pass.taps.len() && worst < WALK_BAND,
            );
        }
        // The wrap clause: ids past the ring's physical rows, the pass against the steps at the last row.
        {
            let base = ids_of(nvfp4::SEQS[3].ids);
            let ids: Vec<u32> = base.iter().copied().cycle().take(WRAP_IDS).collect();
            let prompt_len = WRAP_IDS - 8;
            let from = (WRAP_IDS - 1) as u32;
            let steps = feed(
                &mut m,
                &ids,
                (prompt_len, from, &[]),
                Walk::Steps,
                (vocab, hidden),
            )?;
            let pass = feed(
                &mut m,
                &ids,
                (prompt_len, from, &[]),
                Walk::Pass,
                (vocab, hidden),
            )?;
            let (worst, same, total) = walk_distance(&steps, &pass);
            check(
                &mut ok,
                "wrap_pass_is_steps",
                &format!(
                    "{WRAP_IDS} ids, {same}/{total} tap rows bit for bit, {} logits rows, worst {worst:.3e} (band {WALK_BAND:.0e})",
                    steps.logits.len()
                ),
                total > 0 && steps.taps.len() == pass.taps.len() && worst < WALK_BAND,
            );
        }
        // The captured step: the seat and the timed row replay a graph of the chain, which the tapped eager walks above never
        // run. Capture it with the taps off, step set a's ids from position 0, and hold each position's logits row to the eager
        // walk's at the same position.
        {
            let seq = &nvfp4::SEQS[0];
            let ids = ids_of(seq.ids);
            let eager = feed(
                &mut m,
                &ids,
                (1, u32::try_from(ids.len())?, &[]),
                Walk::Steps,
                (vocab, hidden),
            )?;
            set_taps(&mut m, false, (&[], 0))?;
            // The seat captures at load, before any token is held: reset first, so the capture meets the same state.
            m.reset()?;
            m.set_mode(StepMode::Graph);
            let nodes = m.capture_step()?;
            let (mut worst, mut same) = (0.0f64, 0usize);
            for (i, &id) in ids.iter().enumerate() {
                m.step(&[id])?;
                let mut got = vec![0.0f32; vocab];
                m.logits_into(&mut got)?;
                let want = eager
                    .logits
                    .get(i)
                    .ok_or_else(|| format!("no eager row {i}"))?;
                worst = worst.max(rel(&got, want));
                same += usize::from(got == *want);
            }
            check(
                &mut ok,
                "graph_is_eager",
                &format!(
                    "{} positions, {same} logits rows bit for bit, worst {worst:.3e} (band {WALK_BAND:.0e}), {nodes} graph nodes",
                    ids.len()
                ),
                nodes > 0 && worst < WALK_BAND,
            );
        }
        // Refusals.
        {
            m.reset()?;
            let past = vocab as u32;
            let e = prompt(&mut m, &[1, 2, past]).err().map(|e| e.to_string());
            let named = e
                .as_deref()
                .is_some_and(|s| s.contains("past vocabulary") && s.contains("no unit ran"));
            let empty = prompt(&mut m, &[]).is_err();
            let steps_after = m.step(&[1]).is_ok();
            check(
                &mut ok,
                "refusals",
                &format!(
                    "id past vocabulary named {named}, empty prompt refused {empty}, step after {steps_after}"
                ),
                named && empty && steps_after,
            );
        }
        // Health.
        {
            let poisoned = m.poisoned();
            let (gpu, _, _) = m.body_parts(NAME)?;
            let fault = gpu.fault()?;
            check(
                &mut ok,
                "finite_and_fault_clean",
                &format!("poisoned {poisoned:?}, fault word {fault:?}"),
                poisoned.is_none() && fault.is_none(),
            );
        }
        if ok {
            Ok(())
        } else {
            Err("the body gate is red".into())
        }
    }
}

#[cfg(not(feature = "glimmer"))]
fn main() {
    eprintln!("gate_glimmer_body: build with --features glimmer");
    std::process::exit(2);
}
