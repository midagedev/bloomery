//! Clause (bk-mtp) of the qwen4exp end-to-end gate: an MTP draft behind a long prompt that reads whole layers
//! ([`super`]). The draft walks its store over each of the prompt's units from the target's final rows of that
//! unit ([`Body38::target_streams`]), which a walk of whole layers leaves by another route than a ubatch: the
//! layers but the last run over every unit first, and a unit's last layer and its final rows come when the unit
//! does.
//!
//! Two loads that draft by the shared MTP file beside the fixture, its store walked the same rows at a time on
//! both: one whose card holds every expert, whose prompt is ubatches, and one that leaves a few experts a layer
//! and every K/V plane to the host and lends its slots, whose prompt is two walks. Of each, the prompt twice:
//!
//! - read by a sink of the gate's own: every unit's first position, its rows, and the rows' final streams
//!   ([`Fed`]), the second load's the first's bit for bit;
//! - through the session a server drafts by: the id, the draft's store at every position it holds, and the first
//!   window, its ids and their probabilities, bit for bit; and the ids of the rounds behind it, which the
//!   lending load's target says with a few experts on the host: a greedy run that parts from the whole card's
//!   parts at a near tie of its own logits ([`GREEDY_MARGIN`]).
//!
//! Mutants: the final rows of a walk's units left out behind the first; a unit's rows read from the unit before
//! it.

use std::path::Path;

use app::mtp::{MtpDraft, WindowDraft};
use bloomery_gpu::GpuError;
use bloomery_gpu::arch::qwen3moe::{Body38, Prompt38, Qwen38Model, TargetRows};
use bloomery_gpu::host::swap::Residency;
use bloomery_gpu::model::StepMode;
use bloomery_gpu_gates::flip::head_margin;
use bloomery_gpu_gates::logits_band::gap_is_clear;
use bloomery_gpu_gates::tier::{self, Tier};
use bloomery_gpu_gates::{GREEDY_MARGIN, GateError, verdict};
use bloomery_levers::KvHost;
use gguf::{Gguf, Split};
use model::arch::qwen35moe::place::{Experts, PlanInputs};
use refset::arch::qwen4exp::mtp::{DraftFrom, draft_file};
use runtime::{Advance, Committed, PassSink};

use super::{CTX, FEW, IDS, Load, NARROW, UB, apart, fresh, lent, same_bits};
use crate::quiet::Quiet;
use crate::qwen38_open::open_split;

const CLAUSE: &str = "(bk-mtp) an MTP draft behind whole-layer walks: a whole card's rows after every unit, the draft's store and \
     its first window";
const WHAT: &str = "(bk-mtp)";

/// The walks of the lending load's prompt.
const WALKS: usize = 2;
/// The ids a drafted run makes behind the prompt, the prompt's own among them: a few rounds of windows of three.
const MADE: usize = 12;

/// The bits of the draft's stored keys and values, position-major.
type Rows = (Vec<u16>, Vec<u16>);

/// What a prompt's units leave for a draft, as a sink finds them, and the id it ends in.
struct Fed {
    id: u32,
    /// Each unit's first position and rows, and their final streams.
    units: Vec<((u32, usize), Vec<f32>)>,
}

/// The prompt from a reset model, every unit's final rows read.
fn fed(m: &mut Qwen38Model, ids: &[u32]) -> Result<Fed, GateError> {
    fresh(m)?;
    let mut units = Vec::new();
    let mut sink = |m: &mut Qwen38Model, walk: TargetRows, first: u32, rows: usize| {
        units.push(((first, rows), m.target_streams(walk, rows)?));
        Ok::<(), GpuError>(())
    };
    let id = m.prompt38_with(ids, Prompt38::Auto, Some(&mut sink))?;
    Ok(Fed { id, units })
}

/// The ids of [`MADE`] plain steps behind a prompt that said `id`, each with its logits row's margin.
fn stepped(m: &mut Qwen38Model, id: u32) -> Result<Vec<(u32, f32)>, GateError> {
    let (mut last, mut said) = (id, Vec::with_capacity(MADE));
    loop {
        said.push((last, head_margin(&m.logits()?)?));
        if said.len() == MADE {
            return Ok(said);
        }
        last = m.step(&[last])?;
    }
}

/// What the product's drafted run of the prompt leaves.
struct Drafted {
    id: u32,
    /// The positions the draft's store holds at the prompt's end, and their rows.
    held: usize,
    store: Rows,
    window: Option<WindowDraft>,
    made: Vec<u32>,
    rounds: Rounds,
    /// The walks of whole layers the prompt took, their ids, and why it took others.
    walked: (usize, usize),
    went: Option<String>,
}

/// The passes of a run, and those that verified a proposal.
#[derive(Default)]
struct Rounds {
    passes: usize,
    proposed: usize,
}

impl PassSink<app::Session<Body38>> for Rounds {
    type Error = GateError;

    fn begin(&mut self, _: &app::Session<Body38>) -> Result<(), GateError> {
        Ok(())
    }

    fn pass(
        &mut self,
        _: &app::Session<Body38>,
        c: &Committed,
        _: &[u32],
        _: std::time::Duration,
    ) -> Result<(), GateError> {
        self.passes += 1;
        self.proposed += usize::from(c.proposed);
        Ok(())
    }
}

/// The prompt from a reset model and [`MADE`] ids through the session a server drafts by.
fn drafted(mut m: Qwen38Model, ids: &[u32]) -> Result<(Qwen38Model, Drafted), GateError> {
    fresh(&mut m)?;
    let ctx = u32::try_from(CTX)?;
    let mut s = app::Session::from_model(m, ctx);
    let draft = app::mtp::open_draft(s.model(), Prompt38::Auto, StepMode::Graph)?;
    let mut spec = s.with_draft::<MtpDraft<Body38>, 4>(draft, &mut Quiet)?;
    spec.draft_mut().keep_windows();
    let id = Advance::prompt(&mut spec, &mut s, ids)?;
    let body = s.model_mut().body_parts(WHAT)?.2;
    let (took, went) = (body.take_bulk().unwrap_or_default(), body.bulk_went());
    let m = s.model();
    let draft = m.body(WHAT)?.mtp().ok_or("the load opened no draft")?;
    let held = draft.held();
    let store = draft.store_host(m.gpu().stream(), held)?;
    let mut rounds = Rounds::default();
    let stop = runtime::Stop::new(MADE, ctx)?;
    let out = runtime::generate(&mut s, &mut spec, ids, id, &stop, &mut rounds)?;
    let window = spec.draft_mut().take_windows().into_iter().next();
    Ok((
        s.into_model(),
        Drafted {
            id,
            held,
            store,
            window,
            made: out.tokens,
            rounds,
            walked: (took.ids, took.walks),
            went,
        },
    ))
}

/// The rows of a store of `n` positions in which two reads hold other bits: how many, and the first.
fn rows_apart(ours: &[u16], want: &[u16], n: usize) -> Option<String> {
    if ours.len() != want.len() || n == 0 {
        return Some(format!("{} values for {}", ours.len(), want.len()));
    }
    let row = want.len() / n;
    let off: Vec<usize> = (ours
        .chunks_exact(row)
        .zip(want.chunks_exact(row))
        .enumerate())
    .filter(|(_, (a, b))| a != b)
    .map(|(r, _)| r)
    .collect();
    let first = off.first()?;
    Some(format!("{} of {n} positions, the first {first}", off.len()))
}

impl Drafted {
    /// What parts the prompt's end and the first window from `want`'s.
    fn parted(&self, want: &Drafted) -> Vec<String> {
        let mut parts = Vec::new();
        if self.held != want.held {
            parts.push(format!(
                "a store of {} positions for {}",
                self.held, want.held
            ));
        }
        if self.id != want.id {
            parts.push(format!("id {} for {}", self.id, want.id));
        }
        for (what, ours, theirs) in [
            ("keys", &self.store.0, &want.store.0),
            ("values", &self.store.1, &want.store.1),
        ] {
            if let Some(rows) = rows_apart(ours, theirs, want.held) {
                parts.push(format!("the draft's {what}: {rows}"));
            }
        }
        let bits = |w: &Option<WindowDraft>| {
            (w.as_ref()).map(|w| {
                let p: Vec<u32> = w.p.iter().map(|p| p.to_bits()).collect();
                (w.pos, w.ids.clone(), p)
            })
        };
        if bits(&self.window) != bits(&want.window) {
            parts.push(format!(
                "first window {:?} for {:?}",
                self.window, want.window
            ));
        }
        parts
    }

    /// Whether the run's ids are `plain`'s up to a near tie of it, and the words that say so.
    fn says(&self, plain: &[(u32, f32)]) -> (bool, String) {
        let parted = (self.made.iter().zip(plain)).position(|(a, (b, _))| a != b);
        let near = parted.is_none_or(|i| !gap_is_clear(plain[i].1, GREEDY_MARGIN));
        let enough = self.made.len() >= plain.len();
        let rounds = self.rounds.proposed > 0;
        let at = parted.map_or_else(
            || "the plain run's".to_owned(),
            |i| {
                format!(
                    "the plain run's up to id {i}, whose logits lead by {:.3}",
                    plain[i].1
                )
            },
        );
        let words = format!(
            "{} ids in {} passes, {} of them proposals: {at}",
            self.made.len(),
            self.rounds.passes,
            self.rounds.proposed
        );
        (near && enough && rounds, words)
    }
}

/// The MTP draft beside the fixture at `target`, never the family's real one.
fn draft_beside(target: &Path) -> Result<Split, GateError> {
    let (path, from) = draft_file(None, target);
    if matches!(from, DraftFrom::Family(_)) {
        return Err(format!(
            "{WHAT} no shared MTP draft lies beside {}, and the family's is the real one",
            target.display()
        )
        .into());
    }
    let g = Gguf::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    Tier::from_env()?.check_file(&path, g.iter_kv().map(|(k, _)| k))?;
    Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()).into())
}

/// Clause (bk-mtp) (the module header) on the file `target` names, the prompt `ids`. A fixture variant whose
/// embedding or output the draft cannot read leaves it by name; the plain fixture is one it reads.
pub fn clause(target: &Load<'_>, ids: &[u32]) -> Result<bool, GateError> {
    let borrows = PlanInputs::describe(&open_split(target.path)?)?.mtp_borrows();
    if let (Err(e), None) = (&borrows, refset::fixture::selected()?) {
        return Err(format!("{WHAT} the fixture's draft borrows what it cannot read: {e}").into());
    }
    if !tier::layout_clause(CLAUSE, borrows.is_ok())? {
        return Ok(true);
    }
    let file = draft_beside(target.path)?;
    let all = Load {
        slots: 1,
        mtp: Some(&file),
        ..Load::whole(target.path, target.host)
    };
    let whole = all.facts(Experts::Card)?;
    if whole.host_experts > 0 {
        return Err(format!(
            "{WHAT} the fixture's plan leaves {} experts to the host beside the draft",
            whole.host_experts
        )
        .into());
    }

    let (want, plain, run) = {
        let mut m = all.open(Residency::Off)?;
        let want = fed(&mut m, ids)?;
        let plain = stepped(&mut m, want.id)?;
        let (_, run) = drafted(m, ids)?;
        (want, plain, run)
    };
    let firsts: Vec<(u32, usize)> = want.units.iter().map(|&(at, _)| at).collect();
    let cut: Vec<(u32, usize)> = (0..IDS)
        .step_by(UB)
        .map(|at| Ok((u32::try_from(at)?, UB.min(IDS - at))))
        .collect::<Result<_, GateError>>()?;
    let others = (want.units.windows(2)).all(|w| !same_bits(&w[0].1, &w[1].1));
    let (says, words) = run.says(&plain);
    let mut ok = firsts == cut
        && others
        && says
        && run.id == want.id
        && run.held + 1 >= IDS
        && run.window.as_ref().is_some_and(|w| !w.ids.is_empty())
        && run.walked == (0, 0);
    println!(
        "{WHAT} the ubatches of a whole card: units {firsts:?} (want {cut:?}), each of other rows: {others}; id \
         {} and the session's {}; the draft's store holds {} positions; first window {:?}; {words} {}",
        want.id,
        run.id,
        run.held,
        run.window,
        verdict(ok)
    );

    let (load, facts) = all.leaving(&whole, (FEW, KvHost::All))?;
    let mut m = load.open(Load::residency(&facts.n_l)?)?;
    lent("lent room, a draft beside it", NARROW, WALKS).arm(&mut m)?;
    m.residency_reset()?;
    let got = fed(&mut m, ids)?;
    let body = m.body_parts(WHAT)?.2;
    let (took, went) = (body.take_bulk().unwrap_or_default(), body.bulk_went());
    let off: Vec<String> = (got.units.iter().zip(&want.units))
        .filter(|((at, ours), (to, theirs))| at != to || !same_bits(ours, theirs))
        .map(|((at, ours), (_, theirs))| format!("{at:?}: {}", apart(ours, theirs)))
        .collect();
    let rows = off.is_empty()
        && got.units.len() == want.units.len()
        && got.id == want.id
        && (took.ids, took.walks) == (IDS, WALKS)
        && went.is_none();
    println!(
        "{WHAT} the target's final rows after each unit of {} ids in {} walks (want {IDS} in {WALKS}): {} units \
         (want {}), id {} (want {}), said {went:?}; other bits than the ubatches' in units {off:?} {}",
        took.ids,
        took.walks,
        got.units.len(),
        want.units.len(),
        got.id,
        want.id,
        verdict(rows)
    );
    ok &= rows;

    let (_, ours) = drafted(m, ids)?;
    let parts = ours.parted(&run);
    let behind = parts.is_empty() && ours.walked == (IDS, WALKS) && ours.went.is_none();
    println!(
        "{WHAT} the session's draft behind {} ids in {} walks, said {:?}: apart from the whole card's in {parts:?} \
         {}",
        ours.walked.0,
        ours.walked.1,
        ours.went,
        verdict(behind)
    );
    let (says, words) = ours.says(&plain);
    println!("{WHAT} the rounds behind it: {words} {}", verdict(says));
    ok &= behind && says;
    println!("{CLAUSE} {}", verdict(ok));
    Ok(ok)
}
