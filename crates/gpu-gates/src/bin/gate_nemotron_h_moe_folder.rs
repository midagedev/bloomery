//! The nemotron_h_moe gate of a checkpoint folder: Nemotron 3.5 Lightning's ModelOpt checkpoint,
//! and Nemotron 3.5 Super VL's (its text model under the omni wrapper), by the profile the box
//! command picked (`BLOOMERY_REF_MODEL_PROFILE`: `nemotron-light-folder`, the default, or
//! `nemotron-super-folder`): routed experts NVFP4 planes with a tensor scale an expert, every dense
//! projection a Q8_0 or NVFP4 site, as `model_hf`'s map reads it) opened as stored and run end to end
//! on the card
//! (`NemotronHMoeModel::open_placed` over a `bloomery_gpu::folder::Model`), where the host tier
//! runs the same experts in relu² from the folder's own bytes. The fixture tier runs the cut of
//! the checkpoint (`nemlightf`, layers 0, 1 and 5 in their stored bits: one Mamba-2, one MoE and
//! one attention layer), or of Super VL's (`nemsvlf`, layers 0, 1 and 7, the latent MoE of 512
//! experts at top 22); the real tier, the folder a contributor names. The folder is the
//! directory `BLOOMERY_REF_MODEL` names; a path that is a file, a folder of another architecture,
//! or one whose routed stacks are not all NVFP4 planes ends the gate by name before the card
//! loads. `--twin <file>` names the GGUF twin (Lightning's UD-Q4_K_XL) the diagnostic reads;
//! without it that clause prints that it compared nothing (the recipe passes none: the twin is a
//! second real file of all 52 layers, which the cut's three are not a twin of).
//!
//! Three placed loads of the folder, one after another on one card, each released before the next
//! opens: `host` (every expert on the host, read from the folder in place: the reference), `split`
//! (the whole plan's card bytes less half of its routed experts', so about half of them stay on the
//! host; on the fixture cut, which is smaller than the card's margin and context, the card's
//! experts capped at half of those a card form runs) and `whole` (the card in view's own room, `gate_card::room`, where the plan holds every
//! expert on the card and every layer runs whole). The `whole` arm needs a card whose plan holds
//! every expert: where the plan of the card in view does not, the clauses that read that arm are
//! left by name (`tier::room_clause`, `no-card-room`) and the other arms run. The 3090's room is
//! not the split's: the design's byte count has the folder whole there, and the run prints whether
//! the 3090's room holds every expert.
//!
//! The band is the card32 gate's: the card's relu² form and the host's differ by their
//! activations' rounding and their sums' order alone, in the folder's NVFP4 planes as in the
//! 32-value stacks, so the floor is [`moe_arm::COSINE_FLOOR`] and the argmax is held wherever the
//! host arm's top-1 margin passes twice the max |Δ| [derived from that precedent, not tuned; the
//! first box run prints each cosine beside the floor]. That holds for the steps and for the prompt
//! pass with its routed act columns at q8, the steps' own rounding. A native FP4 build's prompt
//! pass reads FP4 codes there by default (W4A4), about 15 times that rounding, and the routers
//! of the real folder swap near-tied experts on it, so it is read by its own clause against the
//! q8 pass ([`moe_arm::native_floor`], [`moe_arm::native_walk_floor`]).
//!
//! The clauses, each printing lines ending in PASS or FAIL (a step that raises the card's fault
//! word is a FAIL naming the fault). A mutant that moves every arm's bits alike (a scale the map
//! drops, the host's and the card's relu² together) leaves these clauses green: only
//! `folder_near_twin` sees it, as a number.
//!
//! - `folder_split_near_host` (self-consistency): the `split` plan holds an expert of some routed
//!   layer on the card and leaves one on the host, or the clause fails as vacuous. Each arm's eager
//!   and replayed walks are bit-identical, and the `split` arm's last-position logits keep the
//!   floor against the `host` arm's, the argmax the same wherever the host arm's top-1 margin
//!   passes twice the max |Δ|. Mutant (red, the card side only): the stack's per-expert tensor
//!   scales uploaded as 1.0 (`parts.rs`' part `scale`), or the card leg's relu² read as relu; the
//!   `host` arm, which reads the folder's scales in place and runs the host's relu², does not
//!   move.
//! - `folder_whole_near_host` (self-consistency): the `whole` plan holds every expert on the card
//!   (the plan is read before the arm loads, and a card whose plan keeps an expert on the host
//!   leaves the clause by name, `no-card-room`); its eager and replayed walks are bit-identical and its logits
//!   keep the same floor and argmax band against the `host` arm's. Mutant (red): the same two.
//! - `folder_prompt_near_steps` (self-consistency): on the `split` and `whole` arms, the prompt
//!   path over the walk at passes of [`moe_arm::COLS`] rows and at the load's pass rows (the NVFP4
//!   GEMMs at both, their routed act columns at q8 as the steps read them) keeps the same floor
//!   and argmax band against the arm's own steps. Mutant (red): the prompt route's restore over
//!   the stack's scales given 1.0 while the step keeps them, or the pass's relu² read as relu
//!   where the step reads relu².
//! - `folder_prompt_native_near_q8` (self-consistency): on the same arms, on a build with the
//!   native FP4 product (`bloomery_gpu::NATIVE_FP4`; a build without it leaves the clause by name,
//!   `no-native-fp4`, in either tier, and the PASSED line says so), the prompt pass with its
//!   routed act columns as FP4 codes, at passes of [`moe_arm::COLS`] rows and at the load's pass
//!   rows (one pass of the walk), over eight walks each (one reading of a real-depth load is a
//!   draw of the routers' near-ties): every reading finite, the median keeping
//!   [`moe_arm::native_floor`], the worst walk [`moe_arm::native_walk_floor`], and the pass
//!   differing from the q8 one (a pass bit-equal to it did not read the FP4 codes). A load that
//!   holds no native column on a build with the product fails the clause by name. Mutant (red):
//!   the act columns' scales read 6.25 % high is red on the `whole` arm alone (the `split` arm's
//!   median stays inside the band), 25 % or more on both; the routed scratch holding no native
//!   form, a NaN reading or a walk under its floor, each by name.
//! - `folder_router_ranks` (self-consistency): on the `split` and `whole` arms, every routed layer's
//!   last-position routing holds the top `top_k` of the card's own scores plus the file's bias
//!   (larger id first on a tie) and weights of the kept scores renormalized times the file's
//!   weights scale (512 experts at top 22 in Super VL's cut). Mutant (red): one kept id or one
//!   weight of the card router moved.
//! - `folder_long_pass_near_short` (self-consistency): on the `split` arm, whose load takes
//!   [`LONG_LEN`] rows a pass, one pass of a walk of [`LONG_LEN`] ids (each routed layer's route
//!   table and GEMMs at [`LONG_LEN`] × `top_k` slots) keeps the floor and the argmax band against
//!   passes of [`moe_arm::COLS`] rows, the routed act columns at q8. Mutant (red): the pass's
//!   routed weights halved for the rows from 256 on (`route_body`'s pick), which no step and no
//!   pass of 16 rows reads.
//! - `folder_near_twin` (a diagnostic: it prints and decides nothing): the folder's last-position
//!   logits on the `whole` arm against the twin's on its own whole placed load, over the same ids.
//!   The two files round the same weights differently (NVFP4 against Q5_0, Q5_1 and Q8_0), so no
//!   band is derived: the cosine, the max |Δ| and the two argmaxes are printed. A mutant common to
//!   every arm (an expert scale the map drops, relu² read as relu in both legs) moves the cosine
//!   from its quant-noise level toward 0.

#[cfg(feature = "gpu")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_nemotron_h_moe_folder", gate::run())
}

#[cfg(feature = "gpu")]
#[allow(
    dead_code,
    reason = "the shared runner serves several gates; each takes the helpers it reads"
)]
#[path = "shared/e2e.rs"]
mod e2e;

#[cfg(feature = "gpu")]
#[allow(
    dead_code,
    reason = "the card the gate plans on; the arms read its spec"
)]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "gpu")]
#[allow(
    dead_code,
    reason = "the arm harness the card gates share; each takes the items it reads"
)]
#[path = "shared/nemotron_h_moe_arm.rs"]
mod moe_arm;

#[cfg(feature = "gpu")]
#[allow(
    dead_code,
    reason = "the seats' folder open serves the gates too; the gate opens one folder and its model"
)]
#[path = "shared/serve_seats/folder.rs"]
mod folder;

#[cfg(feature = "gpu")]
mod gate {
    use std::path::{Path, PathBuf};

    use crate::e2e::{argmax, cosine, max_delta, or_fault, walk};
    use crate::moe_arm::{
        self, COLS, COSINE_FLOOR, CTX_SPARE, PROMPT_LEN, Premise, Words, arm, last_logits, near,
        near_host, prompt_arm, whole_fits,
    };
    use crate::{folder, gate_card};
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path, verdict};
    use gguf::Split;
    use model::arch::nemotron_h_moe::hparams::Hparams;
    use model::arch::nemotron_h_moe::place::{self as moe_place, Experts, Forms};
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, CardSpec};

    const NAME: &str = "gate_nemotron_h_moe_folder";

    /// The folders the gate runs: the profile of the folder cut (`tools/fixture-dirs.tsv`, the
    /// fixture tier's folder) and the recipe the errors name.
    const FOLDERS: [(&str, &str); 2] = [
        ("nemotron-light-folder", "gate-gpu-nemotron-h-moe-folder"),
        ("nemotron-super-folder", "gate-gpu-nemotron-super-folder"),
    ];

    /// The folder the box command's profile names (Lightning's when none is set), refused by name
    /// for a profile that is not one of them.
    fn folder_of_env() -> Result<(&'static str, &'static str), GateError> {
        const ENV: &str = "BLOOMERY_REF_MODEL_PROFILE";
        match std::env::var(ENV) {
            Err(std::env::VarError::NotPresent) => Ok(FOLDERS[0]),
            Err(e) => Err(format!("{NAME}: {ENV}: {e}").into()),
            Ok(m) => {
                FOLDERS.iter().copied().find(|f| f.0 == m).ok_or_else(|| {
                    format!("{NAME}: {ENV}={m} names no folder this gate runs").into()
                })
            }
        }
    }

    const SPLIT: &str = "folder_split_near_host";
    const WHOLE: &str = "folder_whole_near_host";
    const PROMPT: &str = "folder_prompt_near_steps";
    /// The prompt clause's part on the `whole` arm, left where the card has no room for the arm.
    const PROMPT_WHOLE: &str = "folder_prompt_near_steps (whole arm)";
    const NATIVE: &str = "folder_prompt_native_near_q8";
    /// The native clause's part on the `whole` arm, left where the card has no room for the arm.
    const NATIVE_WHOLE: &str = "folder_prompt_native_near_q8 (whole arm)";
    const TWIN: &str = "folder_near_twin";
    const ROUTER: &str = "folder_router_ranks";
    const LONG: &str = "folder_long_pass_near_short";

    /// The ids of the long pass clause's walk, and the rows of its one pass: 11,264 routed slots a
    /// layer at top 22.
    const LONG_LEN: usize = 512;

    /// What the split arm is called in the clauses' lines.
    const SPLIT_ARM: &str = "split";

    /// The model at `path`: the checkpoint folder a directory is (the map its config names, held to
    /// this family's architecture), or the GGUF split a file is.
    fn model_at(path: &Path) -> Result<bloomery_gpu::folder::Model, GateError> {
        if path.is_dir() {
            let f = folder::open(path, refset::arch::nemotron_h_moe::ARCH)?;
            return folder::model(f.header, f.source);
        }
        Ok(Split::open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?
            .into())
    }

    /// The header of the model at `path` (a split's first shard, a folder's located header).
    fn header_at(path: &Path) -> Result<Split, GateError> {
        if path.is_dir() {
            return Ok(folder::open(path, refset::arch::nemotron_h_moe::ARCH)?.header);
        }
        Ok(Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?)
    }

    /// The plan levers of the `split` arm. The real tier's room splits the folder by itself: the
    /// card budget is the bytes the whole plan puts on the card less half of its routed experts', so
    /// the plan keeps about half the experts on the card (less the card's margin, which stays free)
    /// and leaves the rest to the host. The fixture tier's cut is smaller than the card's margin and
    /// context, so no budget below its whole plan leaves a plan that loads: the card's experts are
    /// capped at half of those a card form runs (every such layer then keeps half its experts on
    /// each side).
    fn half_room(
        inputs: &moe_place::PlanInputs,
        (header, hp): (&Split, &Hparams),
        spec: CardSpec,
        ctx: u64,
    ) -> Result<PlanLevers, GateError> {
        if Tier::from_env()? == Tier::Fixture {
            return Ok(PlanLevers {
                card_experts_cap: Some(moe_place::card_runs_experts(header, hp) / 2),
                ..PlanLevers::default()
            });
        }
        let machine = workstation::placed_on(spec, inputs.model.layers, workstation::SCRATCH);
        let whole = inputs.plan_with(&machine, ctx, &PlanLevers::default(), Experts::Placed)?;
        let card = whole.cards.first().ok_or("a plan of no card")?;
        Ok(PlanLevers {
            card_budget_bytes: Some(card.bytes() - card.expert_bytes / 2).into(),
            ..PlanLevers::default()
        })
    }

    /// The model a header describes, its `Hparams` and plan inputs, refused by name unless its routed
    /// up stacks all take `want`'s forms (`what` names the file in the refusal).
    fn described(
        header: &Split,
        want: Forms,
        what: &str,
    ) -> Result<(Hparams, moe_place::PlanInputs), GateError> {
        let hp =
            Hparams::read(header).map_err(|e| format!("{what}: nemotron_h_moe header: {e}"))?;
        let forms = moe_place::forms_of(header, &hp);
        if forms != want {
            return Err(format!(
                "{NAME} runs {what} whose routed stacks take {want:?}; this one's are {forms:?}"
            )
            .into());
        }
        let inputs = moe_place::read(header).map_err(|e| format!("{what}: {e}"))?;
        Ok((hp, inputs))
    }

    /// Each routed layer's selection bias, from the folder's own tensor
    /// (`…backbone.layers.{l}.mixer.gate.e_score_correction_bias`), read apart from the engine's
    /// map, which makes the header's `exp_probs_b.bias` from it.
    fn routed_bias(dir: &Path, hp: &Hparams) -> Result<Vec<(usize, Vec<f32>)>, GateError> {
        let folder =
            safetensors::Folder::open(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        hp.experts
            .iter()
            .enumerate()
            .filter_map(|(l, e)| Some((l, e.as_ref()?.n_expert)))
            .map(|(l, n)| {
                let suffix = format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias");
                let name = folder
                    .names()
                    .find(|t| t.ends_with(&suffix))
                    .ok_or_else(|| format!("{}: no tensor *{suffix}", dir.display()))?;
                let raw = folder.raw(name).map_err(|e| format!("{name}: {e}"))?;
                let v = safetensors::f32_values(name, &raw).map_err(|e| format!("{name}: {e}"))?;
                if v.len() != n {
                    return Err(
                        format!("{name}: {} values, the layer's experts {n}", v.len()).into(),
                    );
                }
                Ok((l, v))
            })
            .collect()
    }

    /// Every routed layer's last routing of arm `name`'s model against the host's selection of the
    /// card's own scores: the kept ids are the top `top_k` of score plus the file's bias in rank
    /// order (the larger id first on a tie, the device's rule), and each weight is its id's score
    /// over the kept scores' sum times the weights scale, within 1e-5.
    fn router_ranks(
        m: &moe_arm::Model,
        name: &str,
        hp: &Hparams,
        bias: &[(usize, Vec<f32>)],
    ) -> Result<bool, GateError> {
        let scale = f64::from(hp.weights_scale);
        let mut ok = true;
        for (l, bias) in bias {
            let top_k = hp.experts[*l]
                .as_ref()
                .ok_or("a layer with a bias routes")?
                .top_k;
            let r = m.body(NAME)?.routing(m.gpu().stream(), *l)?;
            let mut sel: Vec<(u32, f32)> = (0..)
                .zip(r.scores.iter().zip(bias))
                .map(|(e, (s, b))| (e, s + b))
                .collect();
            sel.sort_by(|a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
            let want: Vec<u32> = sel.iter().take(top_k).map(|x| x.0).collect();
            let ids = r.scores.len() == bias.len() && r.ids == want;
            let kept: Vec<f64> = r
                .ids
                .iter()
                .map(|&e| f64::from(r.scores[e as usize]))
                .collect();
            let sum = kept.iter().sum::<f64>();
            let off = r
                .weights
                .iter()
                .zip(&kept)
                .map(|(w, s)| (f64::from(*w) - s / sum * scale).abs())
                .fold(0.0, f64::max);
            let weights = r.weights.len() == top_k && off <= 1e-5;
            println!(
                "{ROUTER}: arm {name} layer {l}: the top {top_k} of {} scores plus the bias, in \
                 rank order {ids}, weights the kept scores renormalized times {scale} (largest \
                 error {off:.2e}) {weights} {}",
                r.scores.len(),
                verdict(ids && weights)
            );
            ok &= ids && weights;
        }
        Ok(ok)
    }

    /// One pass of [`LONG_LEN`] ids against passes of [`COLS`] rows of the same walk, the routed
    /// act columns at q8: the last position's logits keep [`COSINE_FLOOR`] and the argmax band.
    fn long_pass(m: &mut moe_arm::Model, name: &str, vocab: usize) -> Result<bool, GateError> {
        let cap = m.pass_rows()?;
        if cap < LONG_LEN {
            println!(
                "{LONG}: arm {name}: the load's passes take {cap} rows, under the {LONG_LEN} the \
                 clause reads {}",
                verdict(false)
            );
            return Ok(false);
        }
        let ids = walk(LONG_LEN, vocab);
        m.set_pass_native(false)?;
        let mut logits = Vec::with_capacity(2);
        for rows in [COLS, LONG_LEN] {
            m.reset()?;
            if or_fault(LONG, "the prompt", m.prefill_with(&ids, rows))?.is_none() {
                return Ok(false);
            }
            logits.push(m.logits()?);
        }
        Ok(near(
            LONG,
            &format!("arm {name}, one pass of {LONG_LEN} rows against passes of {COLS}"),
            &logits[1],
            &logits[0],
            COSINE_FLOOR,
        ))
    }

    /// The path `--twin` names; `None` without the flag. Any other argument is refused by name.
    fn twin_arg() -> Result<Option<PathBuf>, GateError> {
        let mut args = std::env::args().skip(1);
        let mut twin = None;
        while let Some(a) = args.next() {
            match a.as_str() {
                "--twin" if twin.is_none() => {
                    twin = Some(PathBuf::from(
                        args.next().ok_or("--twin takes the twin file's path")?,
                    ));
                }
                other => {
                    return Err(format!(
                        "{NAME}: an argument it does not take: {other} (usage: {NAME} [--twin FILE])"
                    )
                    .into());
                }
            }
        }
        Ok(twin)
    }

    pub fn run() -> Result<(), GateError> {
        let (profile, recipe) = folder_of_env()?;
        let path = match Tier::from_env()? {
            Tier::Real => ref_model_path()?,
            Tier::Fixture => tier::cut(profile)?,
        };
        if !path.is_dir() {
            return Err(format!(
                "{NAME} runs a checkpoint folder; {} is a file: name the folder in \
                 BLOOMERY_REF_MODEL (`just {recipe}`)",
                path.display()
            )
            .into());
        }
        let twin_path = twin_arg()?;
        let folder_forms = Forms {
            iq2: false,
            sel32: true,
            fp4: true,
            kquant: false,
        };
        let header = header_at(&path)?;
        let (hp, inputs) = described(&header, folder_forms, "a folder")?;
        // The twin's header is read before any card work, so a file that is not Lightning's
        // 32-value twin ends the gate here.
        let twin = twin_path
            .map(|p| -> Result<_, GateError> {
                let (thp, tinputs) = described(
                    &header_at(&p)?,
                    Forms {
                        iq2: false,
                        sel32: true,
                        fp4: false,
                        kquant: false,
                    },
                    "a twin",
                )?;
                if thp.n_vocab != hp.n_vocab {
                    return Err(format!(
                        "{NAME}: the twin's vocabulary is {} ids and the folder's {}: they are not \
                         the same model",
                        thp.n_vocab, hp.n_vocab
                    )
                    .into());
                }
                Ok((p, thp, tinputs))
            })
            .transpose()?;
        let ids = walk(PROMPT_LEN, hp.n_vocab);
        let ctx = u64::try_from(PROMPT_LEN + CTX_SPARE)?;
        let split = tier::run_clause(SPLIT, Tag::SelfConsistency)?;
        let prompt = tier::run_clause(PROMPT, Tag::SelfConsistency)?;
        let router = tier::run_clause(ROUTER, Tag::SelfConsistency)?;
        let long = tier::run_clause(LONG, Tag::SelfConsistency)?;
        let bias = routed_bias(&path, &hp)?;
        // The build's fact, read before any load: a build without the native FP4 product holds no
        // column to read and leaves the clause by name; a build with it that loads none fails it.
        let native = tier::native_fp4_clause(NATIVE, bloomery_gpu::NATIVE_FP4)?;
        let gate = gate_card::card()?;
        let room = gate_card::room()?;
        // The `whole` arm's premise, read from the plan before any load: a card whose plan keeps
        // an expert on the host leaves the clauses that read the arm.
        let fits = whole_fits(&inputs, (&hp, ctx), room)?;
        println!(
            "{WHOLE}: the plan of the card in view ({} bytes) holds every expert of the folder on \
             the card: {fits}",
            room.total_bytes
        );
        let whole = tier::room_clause(WHOLE, fits)?;
        if prompt && !fits {
            // The prompt clauses read the `whole` arm too: that part is left by name.
            tier::room_clause(PROMPT_WHOLE, false)?;
        }
        if native && !fits {
            tier::room_clause(NATIVE_WHOLE, false)?;
        }
        let source = || model_at(&path);
        let words = Words::clause();
        // The 3090's room, planned and not loaded: whether it holds every expert of the folder.
        {
            let machine = workstation::placed_on(gate, inputs.model.layers, workstation::SCRATCH);
            match inputs.plan_with(&machine, ctx, &PlanLevers::default(), Experts::Placed) {
                Ok(plan) => println!(
                    "{WHOLE}: the 3090's room ({} bytes) holds every expert of the folder: {} \
                     ({} experts left on the host)",
                    gate.total_bytes,
                    plan.host.experts == 0,
                    plan.host.experts
                ),
                Err(e) => println!(
                    "{WHOLE}: the 3090's room ({} bytes) plans no load of the folder: {e}",
                    gate.total_bytes
                ),
            }
        }
        // Each arm is released before the next opens: no two share the card.
        let host_last = if split || whole {
            last_logits(arm(
                &inputs,
                (&hp, ctx),
                (SPLIT, "host", Premise::Host, words),
                (room, PlanLevers::default(), &source, &ids),
            )?)
        } else {
            None
        };
        let mut ok = true;
        let mut whole_last = None;
        for (clause, name, premise, on) in [
            (SPLIT, SPLIT_ARM, Premise::Split, split),
            (WHOLE, "whole", Premise::Whole, whole),
        ] {
            let arm_runs = premise != Premise::Whole || fits;
            let long = long && premise == Premise::Split;
            if !arm_runs
                || (!on
                    && !prompt
                    && !router
                    && !long
                    && !(twin.is_some() && premise == Premise::Whole))
            {
                continue;
            }
            // The long pass's arm holds the walk of the long clause.
            let ctx = if long {
                u64::try_from(LONG_LEN + CTX_SPARE)?
            } else {
                ctx
            };
            let levers = if premise == Premise::Split {
                half_room(&inputs, (&header, &hp), room, ctx)?
            } else {
                PlanLevers::default()
            };
            let mut run = arm(
                &inputs,
                (&hp, ctx),
                (clause, name, premise, words),
                (room, levers, &source, &ids),
            )?;
            if on {
                ok &= near_host(
                    clause,
                    name,
                    run.as_ref().map(|(_, steps)| steps),
                    host_last.as_deref(),
                );
            }
            if router {
                // The routing of the replayed walk's last position, before a pass overwrites it.
                let pass = match run.as_ref() {
                    Some((m, _)) => router_ranks(m, name, &hp, &bias)?,
                    None => false,
                };
                if !pass {
                    println!("clause {ROUTER} FAIL (arm {name})");
                }
                ok &= pass;
            }
            if long {
                let pass = match run.as_mut() {
                    Some((m, _)) => long_pass(m, name, hp.n_vocab)?,
                    None => false,
                };
                if !pass {
                    println!("clause {LONG} FAIL (arm {name})");
                }
                ok &= pass;
            }
            if premise == Premise::Whole {
                whole_last = run
                    .as_ref()
                    .and_then(|(_, steps)| steps.logits.last().cloned());
            }
            if prompt {
                let native = native.then_some((NATIVE, Tier::from_env()?));
                ok &= prompt_arm(PROMPT, name, run, &ids, native)?;
            }
        }
        match (twin, whole_last) {
            (Some((p, thp, tinputs)), Some(got)) => {
                let twin_source = || model_at(&p);
                let diagnostic = Words {
                    pass: "same",
                    fail: "differ; skipped",
                };
                let run = arm(
                    &tinputs,
                    (&thp, ctx),
                    (TWIN, "twin", Premise::Whole, diagnostic),
                    (room, PlanLevers::default(), &twin_source, &ids),
                )?;
                match last_logits(run) {
                    Some(want) => println!(
                        "{TWIN}: diagnostic, no verdict (the folder's NVFP4 and the twin's 32-value \
                         types round the same weights differently): whole vs twin cosine {:.6}, \
                         max |delta| {:.4}, argmax {} vs {}",
                        cosine(&got, &want),
                        max_delta(&got, &want),
                        argmax(&got),
                        argmax(&want)
                    ),
                    None => println!("{TWIN}: diagnostic, no verdict: the twin arm did not run"),
                }
            }
            (Some(_), None) => {
                println!("{TWIN}: diagnostic, no verdict: the folder's `whole` arm did not run");
            }
            (None, _) => println!("{TWIN}: diagnostic, no verdict: no --twin, nothing compared"),
        }
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        let native_said = if native {
            "and the native FP4 prompt pass keeps its band against the q8 pass"
        } else {
            "and the native FP4 prompt pass was left by name (`no-native-fp4`: this build has no \
             native FP4 product), not run"
        };
        println!(
            "PASSED: {NAME} the checkpoint folder's NVFP4 routed experts: the split and whole arms' \
             logits keep the floor and the argmax band against every expert on the host, each arm's \
             eager and replayed walks are bit-identical, the card router keeps the top of its scores \
             and their weights, the prompt path keeps the floor against each arm's steps and one long \
             pass against short ones, {native_said}"
        );
        Ok(())
    }
}
