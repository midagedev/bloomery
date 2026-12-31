//! The teacher-forced logits walk of Muse Glimmer 1.5 for `tools/quality.sh`: every document of `--score-docs` from a reset,
//! its rows written by `shared/score_walk.rs` for `tools/logits-kld.py --boot`. `--score-path warm` runs a document's prompt
//! by the prompt pass and then one step a token, so its rows show what the pass's arms (`BLOOMERY_PROJ_ACT`, `BLOOMERY_PASS_ATTN`,
//! `BLOOMERY_PASS_ROWS`, `BLOOMERY_PASS_MLP`, `BLOOMERY_PASS_JOIN`, `BLOOMERY_PASS_WEIGHTS`, each unset as a load serves it) leave in the K/V; `decode`
//! steps every token. `--rows-exact` holds the pass to the step's arms (`set_rows_exact`, each lever's slower word unless one is
//! named), the reference arm.
//! `--verify-rows` on the warm path runs the ids past the prompt as a draft's verifies of [`VERIFY_ROWS`](bloomery_gpu_glimmer::VERIFY_ROWS)
//! rows, every row kept, and scores each row: what an answer the draft wrote reads its ids off, against the steps of an arm
//! without the flag.
//!
//! PATH is the NVFP4 folder or a GGUF file.
//!
//!     score_glimmer --model PATH --ctx N --score-docs FILE --score-out FILE --score-path warm|decode [--score-top K] [--rows-exact] [--verify-rows]

#[cfg(feature = "glimmer")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("score_glimmer", score::run())
}

#[cfg(not(feature = "glimmer"))]
fn main() {
    eprintln!("score_glimmer needs the glimmer feature");
}

#[cfg(feature = "glimmer")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glimmer")]
#[path = "shared/score_walk.rs"]
mod score_walk;

#[cfg(feature = "glimmer")]
mod score {
    use super::{gate_card, score_walk};
    use bloomery_gpu::GpuModel;
    use bloomery_gpu::folder::{Folder, Model};
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::GateError;
    use bloomery_gpu_glimmer::{
        GlimmerBody, PassShape, VERIFY_ROWS, attach_pass_shaped, pass_shape, prefill_inputs_shaped,
        prompt, set_prompt_arms, set_rows_exact,
    };
    use gguf::Split;
    use model::arch::glimmer::place::plan_inputs;
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use std::path::Path;

    pub fn run() -> Result<(), GateError> {
        let (mut folder, mut ctx, mut docs, mut out, mut path, mut top) =
            (None, None, None, None, None, 1024usize);
        let (mut exact, mut verify) = (false, false);
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
            match a.as_str() {
                "--model" => folder = Some(value()?),
                "--ctx" => ctx = Some(value()?.parse::<usize>()?),
                "--score-docs" => docs = Some(value()?),
                "--score-out" => out = Some(value()?),
                "--score-path" => path = Some(value()?),
                "--score-top" => top = value()?.parse()?,
                "--rows-exact" => exact = true,
                "--verify-rows" => verify = true,
                other => return Err(format!("{other}: no flag of score_glimmer").into()),
            }
        }
        let (Some(folder), Some(ctx), Some(docs), Some(out), Some(path)) =
            (folder, ctx, docs, out, path)
        else {
            return Err(
                "--model, --ctx, --score-docs, --score-out and --score-path are needed".into(),
            );
        };
        if verify && path != "warm" {
            return Err(format!("--verify-rows runs on --score-path warm, got {path:?}").into());
        }
        let docs = score_walk::read_docs(Path::new(&docs))?;
        let levers = bloomery_levers::at_main(&[
            bloomery_levers::PROJ_ACT,
            bloomery_levers::PASS_ATTN,
            bloomery_levers::PASS_ROWS,
            bloomery_levers::PASS_MLP,
            bloomery_levers::PASS_JOIN,
            bloomery_levers::PASS_WEIGHTS,
        ])?;
        let path_of = Path::new(&folder);
        let (mut inputs, file): (_, Model) = if path_of.is_file() {
            let split = Split::open(path_of).map_err(|e| format!("open {folder}: {e}"))?;
            (plan_inputs(&split)?, split.into())
        } else {
            let opened = bloomery_gpu_gates::model_file::open_folder(path_of)?;
            let inputs = plan_inputs(&opened.header)?;
            (inputs, Folder::new(opened.header, opened.source).into())
        };
        inputs.room = (PLAN_ROOM, HostRead::Given);
        // Unset under --rows-exact: the split launches, whose unit holds the step's gate and up rows, over the file's values.
        let named = levers.pass_rows().is_some()
            || levers.pass_mlp().is_some()
            || levers.pass_weights().is_some();
        let shape = if exact && !named {
            PassShape::SPLIT
        } else {
            pass_shape(&levers, &inputs, exact.then_some("rows-exact"))?.0
        };
        let inputs = prefill_inputs_shaped(inputs, shape)?;
        if let Some(d) = docs.iter().find(|d| {
            d.ids.len() > ctx
                || d.ids
                    .iter()
                    .any(|&i| u64::from(i) >= u64::from(inputs.spec.vocab))
        }) {
            return Err(format!(
                "document {}: past {ctx} positions or the vocabulary",
                d.name
            )
            .into());
        }
        gate_card::init()?;
        let mut machine = gate_card::plan_gate(inputs.model.layers);
        workstation::token_on_stage(&mut machine);
        let place = PlanLevers::from_levers(&levers)?;
        let plan = inputs.plan(&machine, ctx as u64, &place)?;
        let mut m = GlimmerBody::open_placed(file, &plan, &inputs, 0, levers.host())?;
        attach_pass_shaped(&mut m, &inputs, shape)?;
        // Unset under --rows-exact: the step's own arms, not the faster ones a load serves.
        let step = exact.then_some(false);
        let arms = set_prompt_arms(
            &mut m,
            levers.proj_act_fp4().or(step),
            levers.pass_attn_tiles().or(step),
            levers.pass_join_fused().or(step),
        )?;
        set_rows_exact(&mut m, exact)?;
        m.set_mode(StepMode::Graph);
        m.capture_step()?;
        let (act, attn) = (arms.proj_act(), arms.pass_attn());
        let head = format!(
            "arch=glimmer model={folder} vocab={} path={path} proj_act={act} pass_attn={attn} pass_rows={} pass_mlp={} pass_join={} pass_weights={} rows_exact={exact} verify_rows={}",
            inputs.spec.vocab,
            shape.rows,
            shape.dense.word(),
            arms.pass_join(),
            shape.weights.as_str(),
            if verify { VERIFY_ROWS } else { 1 }
        );
        println!("score: {head}");
        let mut dump = score_walk::Dump::open(Path::new(&out), &head, top, &docs)?;
        match path.as_str() {
            "decode" => score_walk::walk_decode(&mut m, &docs, &mut dump)?,
            "warm" if verify => {
                m.capture_rows::<VERIFY_ROWS>()?;
                walk_verified(&mut m, &docs, &mut dump)?;
            }
            "warm" => {
                score_walk::walk_warm(&mut m, &docs, &mut dump, |m, ids| Ok(prompt(m, ids)?))?
            }
            other => return Err(format!("--score-path is warm or decode, got {other:?}").into()),
        }
        println!("score: {} documents in {out}", docs.len());
        Ok(())
    }

    /// [`score_walk::walk_warm`] with the ids past the prompt as verifies of [`VERIFY_ROWS`] rows, every row kept and
    /// written, and the ids of a last run of fewer as steps.
    fn walk_verified(
        m: &mut GpuModel<GlimmerBody>,
        docs: &[score_walk::Doc],
        dump: &mut score_walk::Dump,
    ) -> Result<(), GateError> {
        let from = dump.done;
        let mut row = vec![0f32; m.n_vocab()?];
        let mut progress = score_walk::Progress::new(docs, from);
        for (k, d) in docs.iter().enumerate().skip(from) {
            let n = d.prompt_len()?;
            m.reset()?;
            dump.seq(k, &d.ids)?;
            prompt(m, &d.ids[..n])?;
            m.logits_into(&mut row)?;
            dump.row(k, n - 1, &row, d.ids.get(n).copied())?;
            let (windows, rest) = d.ids[n..].as_chunks::<VERIFY_ROWS>();
            let mut pos = n;
            for ids in windows {
                m.step_rows::<VERIFY_ROWS>(*ids)?;
                for row in m.rows_logits::<VERIFY_ROWS>()? {
                    dump.row(k, pos, &row, d.ids.get(pos + 1).copied())?;
                    pos += 1;
                }
            }
            for id in rest {
                m.step(std::slice::from_ref(id))?;
                m.logits_into(&mut row)?;
                dump.row(k, pos, &row, d.ids.get(pos + 1).copied())?;
                pos += 1;
            }
            dump.close_seq()?;
            progress.doc("verified", k, docs);
        }
        Ok(())
    }
}
