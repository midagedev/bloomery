//! The teacher-forced logits walk of Muse Glimmer 1.5 for `tools/quality.sh`: every document of `--score-docs` from a reset,
//! its rows written by `shared/score_walk.rs` for `tools/logits-kld.py --boot`. `--score-path warm` runs a document's prompt
//! by the prompt pass and then one step a token, so its rows show what the pass's arms (`BLOOMERY_PROJ_ACT`, `BLOOMERY_PASS_ATTN`,
//! each unset as a load serves it) leave in the K/V; `decode` steps every token. `--rows-exact` holds the pass to the step's arms
//! (`set_rows_exact`, both levers' slower word unless one is named), the reference arm.
//!
//! PATH is the NVFP4 folder or a GGUF file.
//!
//!     score_glimmer --model PATH --ctx N --score-docs FILE --score-out FILE --score-path warm|decode [--score-top K] [--rows-exact]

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
    use bloomery_gpu::folder::{Folder, Model};
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::GateError;
    use bloomery_gpu_glimmer::{
        GlimmerBody, PASS_ROWS, PrefillMode, attach_pass, prefill_inputs, prompt, set_prompt_arms,
        set_rows_exact,
    };
    use gguf::Split;
    use model::arch::glimmer::place::plan_inputs;
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use std::path::Path;

    pub fn run() -> Result<(), GateError> {
        let (mut folder, mut ctx, mut docs, mut out, mut path, mut top, mut exact) =
            (None, None, None, None, None, 1024usize, false);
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
        let docs = score_walk::read_docs(Path::new(&docs))?;
        let levers =
            bloomery_levers::at_main(&[bloomery_levers::PROJ_ACT, bloomery_levers::PASS_ATTN])?;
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
        let inputs = prefill_inputs(inputs, PrefillMode::Batch, PASS_ROWS)?;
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
        attach_pass(&mut m, &inputs)?;
        // Unset under --rows-exact: the step's own arms, not the faster ones a load serves.
        let step = exact.then_some(false);
        let arms = set_prompt_arms(
            &mut m,
            levers.proj_act_fp4().or(step),
            levers.pass_attn_tiles().or(step),
        )?;
        set_rows_exact(&mut m, exact)?;
        m.set_mode(StepMode::Graph);
        m.capture_step()?;
        let (act, attn) = (arms.proj_act(), arms.pass_attn());
        let head = format!(
            "arch=glimmer model={folder} vocab={} path={path} proj_act={act} pass_attn={attn} rows_exact={exact}",
            inputs.spec.vocab
        );
        println!("score: {head}");
        let mut dump = score_walk::Dump::open(Path::new(&out), &head, top, &docs)?;
        match path.as_str() {
            "decode" => score_walk::walk_decode(&mut m, &docs, &mut dump)?,
            "warm" => {
                score_walk::walk_warm(&mut m, &docs, &mut dump, |m, ids| Ok(prompt(m, ids)?))?
            }
            other => return Err(format!("--score-path is warm or decode, got {other:?}").into()),
        }
        println!("score: {} documents in {out}", docs.len());
        Ok(())
    }
}
