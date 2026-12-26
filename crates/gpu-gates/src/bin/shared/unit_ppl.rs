//! The loss tool of a placed family (`ppl_glmloop`, `ppl_ling33`): the engine's own run of a GGUF over a
//! fixed id file, written as an ik KL-divergence base file (`bloomery_gpu_gates::kld`). The binary's own
//! doc says what a family's flags mean. A tool includes it by `#[path]` beside `shared/hybrid_tool.rs`.

use std::marker::PhantomData;

use bloomery_gpu::GpuModel;
use bloomery_gpu::model::StepMode;
use bloomery_gpu::route_dial::RouteDials;
use bloomery_gpu_gates::kld::PplModel;
use bloomery_gpu_gates::kld::cli::{Args, Spec};
use bloomery_gpu_gates::{GateError, ref_model_path};
use bloomery_levers::ROUTE_RESIDENT_BONUS;

use crate::hybrid_tool::{Ask, OPEN_LEVERS, Tool, cache_type, open};

const CACHE_TYPE: &str = "--cache-type-k";
const AHEAD: &str = "--ahead";

struct Walked<T: Tool> {
    m: GpuModel<T::Body>,
    tool: &'static str,
    vocab: usize,
    /// Under `--units`, the ids asked for and not fed: they run at the next read of the logits, more
    /// than one of them as a prompt.
    held: Option<Vec<u32>>,
    /// Under `--ahead`, the ids each chunk still to walk follows, in the order of the walk.
    ahead: Option<std::vec::IntoIter<Vec<u32>>>,
    of: PhantomData<T>,
}

/// The lines of an `--ahead` file; a line of no id and a word that is no id are errors naming the line.
fn read_ahead(tool: &str, path: &str) -> Result<Vec<Vec<u32>>, GateError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{tool}: cannot read {AHEAD} {path}: {e}"))?;
    let line = |(n, line): (usize, &str)| {
        let ids: Result<Vec<u32>, _> = line.split_whitespace().map(str::parse).collect();
        match ids {
            Ok(ids) if !ids.is_empty() => Ok(ids),
            _ => Err(format!("{tool}: {path}:{}: not a line of ids", n + 1).into()),
        }
    };
    text.lines().enumerate().map(line).collect()
}

impl<T: Tool> PplModel for Walked<T> {
    fn reset(&mut self) -> Result<(), GateError> {
        if let Some(held) = &mut self.held {
            held.clear();
            if let Some(ahead) = &mut self.ahead {
                let ids = ahead.next().ok_or_else(|| {
                    format!(
                        "{}: {AHEAD} has fewer lines than the runs have chunks",
                        self.tool
                    )
                })?;
                held.extend(ids);
            }
        }
        Ok(self.m.reset()?)
    }

    fn step(&mut self, token: u32) -> Result<(), GateError> {
        match &mut self.held {
            Some(held) => held.push(token),
            None => {
                self.m.step(&[token])?;
            }
        }
        Ok(())
    }

    fn logits(&mut self) -> Result<Vec<f32>, GateError> {
        if let Some(held) = &mut self.held {
            match held.as_slice() {
                [] => {}
                [one] => {
                    self.m.step(&[*one])?;
                }
                ids => {
                    T::feed(&mut self.m, ids)?;
                }
            }
            held.clear();
        }
        let mut row = vec![0.0; self.vocab];
        self.m.logits_into(&mut row)?;
        Ok(row)
    }
}

/// The run of the binary `tool`.
pub fn run<T: Tool>(tool: &'static str) -> Result<(), GateError> {
    let spec = Spec {
        tool,
        own: &[CACHE_TYPE, AHEAD],
        switches: &["--host-only", "--units"],
        plan_only: None,
    };
    let levers = bloomery_levers::at_main(&OPEN_LEVERS)?;
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = Args::parse(&spec, &raw)?;
    let ids = args.ids()?;
    let ahead = args
        .value(AHEAD)
        .map(|path| read_ahead(tool, path))
        .transpose()?;
    if ahead.is_some() && !args.switch("--units") {
        return Err(format!("{tool}: {AHEAD} is fed in units: give --units with it").into());
    }
    let bonus = RouteDials::from_levers(&levers).pick_set_bonus().lambda;
    if args.switch("--units") && bonus.is_some_and(|b| b > 0.0) {
        return Err(format!(
            "{tool}: --units feeds the text as prompt rows, which take no bonus: \
             {ROUTE_RESIDENT_BONUS} is read on its steps, without --units"
        )
        .into());
    }
    let ask = Ask {
        ctx: args.plan_ctx(),
        mode: StepMode::Graph,
        host_only: args.switch("--host-only"),
        plan_only: false,
        kv: cache_type(args.value(CACHE_TYPE))?,
    };
    let m = open::<T>(&ref_model_path()?, &levers, &ask)?
        .ok_or_else(|| format!("{tool}: the open stopped at its plan"))?
        .into_model();
    let vocab = m.n_vocab()?;
    let held = args.switch("--units").then(Vec::new);
    let ids = ids.for_vocab(vocab)?;
    let past = |&&id: &&u32| id as usize >= vocab;
    if let Some(id) = ahead.iter().flatten().flatten().find(past) {
        return Err(format!("{tool}: {AHEAD}: id {id} is outside 0..{vocab}").into());
    }
    let mut walked = Walked::<T> {
        m,
        tool,
        vocab,
        held,
        ahead: ahead.map(Vec::into_iter),
        of: PhantomData,
    };
    args.walk(&mut walked, &ids, vocab)?;
    match walked.ahead.map_or(0, |left| left.len()) {
        0 => Ok(()),
        n => Err(format!("{tool}: {n} lines of {AHEAD} have no chunk").into()),
    }
}
