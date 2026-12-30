//! A watched reply behind the MTP window of a [`TargetEngine`]: the draft proposes in the free text on both
//! sides of a held call and in the next turn, each of its rows read beside the hidden row of the position
//! before it, though the call's own ids were picked from logits rows.

use std::fmt;

use super::held::{LEAD, answer, call_ids, model, prompt, requests};
use super::*;
use crate::engine::EngineProps;
use crate::target_engine::TargetEngine;
use runtime::mtp::{Chain, Exec, Hidden, Host, HostSink, MtpDraft, Refused, WalkMode};
use runtime::prompt::CallEnd;
use runtime::width::{Chosen, Mode};
use runtime::{Choosing, Out, Speculative, Target, Verify, Want, WidthError};

/// What a [`Rig`] answers a call it cannot run with.
#[derive(Debug)]
struct Fault(String);

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Fault {}

impl From<Refused> for Fault {
    fn from(e: Refused) -> Fault {
        Fault(e.0)
    }
}

impl From<WidthError> for Fault {
    fn from(e: WidthError) -> Fault {
        Fault(e.to_string())
    }
}

/// Where the target's calls leave their hidden rows: a step's one, or a pass's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arena {
    Step,
    Rows,
}

/// The rows of a pass.
const ROWS: usize = 2;

/// What the draft did, by the target's position.
#[derive(Clone, Debug, Default)]
struct Drew {
    /// The rows walked through the store alone, prompts' and steps'.
    stored: Vec<u32>,
    /// The chains, each one proposal.
    chains: Vec<u32>,
}

/// [`Model`] with a draft layer beside it, as a Metal session holds one: a hidden row is the ids it was made
/// from, so a walk that reads a row left by another position, or none, is seen.
struct Rig {
    model: Model,
    ids: Vec<u32>,
    row: Vec<f32>,
    step: Vec<u32>,
    rows: [Vec<u32>; ROWS],
    /// The rows of a verify not committed yet.
    pending: usize,
    /// The draft's store: the token of each position it holds.
    store: Vec<u32>,
    drew: Arc<Mutex<Drew>>,
}

impl Rig {
    /// The row after `ids`: the model's from the prompt's last id on.
    fn row_after(&self, ids: &[u32]) -> Vec<f32> {
        if ids.len() < prompt(0).len() {
            return vec![0.0; self.model.tok.n_vocab()];
        }
        self.model.row(ids)
    }

    fn run(&mut self, id: u32) -> u32 {
        self.ids.push(id);
        self.row = self.row_after(&self.ids);
        sampling::argmax(&self.row)
    }

    /// The rows `tokens` from `pos0` on read what the target left for the position before each.
    fn walk_rows(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        hidden: Hidden<'_, Arena>,
    ) -> Result<(), Fault> {
        let pos0 = pos0 as usize;
        if pos0 > self.store.len() || pos0 + tokens.len() > self.ids.len() + 1 {
            return Err(Fault(format!(
                "a walk of {} rows from {pos0}: the store holds {}, the target {}",
                tokens.len(),
                self.store.len(),
                self.ids.len()
            )));
        }
        for (i, &id) in tokens.iter().enumerate() {
            let at = pos0 + i;
            let read: &[u32] = match hidden {
                Hidden::Host(_) => &[],
                Hidden::Target { walk, first } => match walk {
                    Arena::Step => {
                        assert_eq!(first + i, 0, "a step leaves one row");
                        &self.step
                    }
                    Arena::Rows => &self.rows[first + i],
                },
            };
            if *read != self.ids[..at] {
                return Err(Fault(format!(
                    "the row at {at} reads another position's hidden row"
                )));
            }
            if self.ids.get(at).is_some_and(|&held| held != id) {
                return Err(Fault(format!(
                    "the row at {at} is of id {id}, which is not the sequence's"
                )));
            }
            self.store.truncate(at);
            self.store.push(id);
        }
        Ok(())
    }
}

impl Target for Rig {
    type Error = Fault;

    fn pos(&self) -> u32 {
        u32::try_from(self.ids.len()).expect("a short sequence")
    }
    fn ctx(&self) -> u32 {
        4096
    }
    fn prompt(&mut self, ids: &[u32], _want: Want) -> Result<Out<'_>, Fault> {
        let end = Host::prompt_with(self, ids, (), CallEnd::Argmax, (), None)?;
        Ok(Out::Argmax(end.expect("an argmax")))
    }
    fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, Fault> {
        let argmax = self.run(id);
        self.step.clone_from(&self.ids);
        Ok(match want {
            Want::Argmax => Out::Argmax(argmax),
            Want::Logits => Out::Logits {
                argmax,
                row: &self.row,
            },
        })
    }
    fn keepable(&self, n: u32) -> u32 {
        if n >= self.pos() { self.pos() } else { 0 }
    }
    fn cut(&mut self, n: u32) -> Result<(), Fault> {
        if n == self.pos() {
            return Ok(());
        }
        Err(Fault(format!("a cut to {n}")))
    }
    fn reset(&mut self) -> Result<(), Fault> {
        self.ids.clear();
        self.store.clear();
        Ok(())
    }
}

impl Verify for Rig {
    const MAX_ROWS: usize = ROWS;

    fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], Fault> {
        self.pending = M;
        let mut out = [0; M];
        for (r, id) in rows.into_iter().enumerate() {
            out[r] = self.run(id);
            self.rows[r].clone_from(&self.ids);
        }
        Ok(out)
    }
    fn commit(&mut self, accepted: usize) -> Result<(), Fault> {
        let dropped = std::mem::take(&mut self.pending) - accepted;
        self.ids.truncate(self.ids.len() - dropped);
        Ok(())
    }
}

/// The walks of a prompt call's sink.
struct Walks<'a>(&'a mut Rig);

impl Exec<Arena> for Walks<'_> {
    type Err = Fault;

    fn walk(&mut self, w: &runtime::mtp::Walk<'_, Arena>) -> Result<(), Fault> {
        Host::walk(self.0, w, ())
    }
    fn held(&mut self) -> Result<usize, Fault> {
        Host::held(self.0)
    }
}

impl Host for Rig {
    const WIDTH: usize = ROWS - 1;
    const WALK_ROWS: usize = ROWS;

    type Arena = Arena;
    const STEP_ARENA: Arena = Arena::Step;
    const VERIFY_ARENA: Arena = Arena::Rows;
    type Path = ();
    type Head = ();
    type Cause = Fault;

    fn held(&self) -> Result<usize, Fault> {
        Ok(self.store.len())
    }
    fn walk(&mut self, w: &runtime::mtp::Walk<'_, Arena>, (): ()) -> Result<(), Fault> {
        let rows = w.pos0..w.pos0 + u32::try_from(w.tokens.len()).expect("a few rows");
        self.drew
            .lock()
            .expect("the draft's log")
            .stored
            .extend(rows);
        self.walk_rows(w.tokens, w.pos0, w.hidden)
    }
    /// The target's own next id: a proposal is kept wherever the request takes argmaxes.
    fn chain(
        &mut self,
        c: &Chain<Arena>,
        (): (),
        out: &mut [u32],
        _p: Option<&mut [f32]>,
    ) -> Result<usize, Fault> {
        let r = &c.refresh;
        let hidden = Hidden::Target {
            walk: r.walk,
            first: r.first,
        };
        self.walk_rows(&r.tokens, r.pos0, hidden)?;
        let last = *r.tokens.last().expect("the refresh's last row");
        // What the draft reads is the sequence it proposes for, whole.
        if self.store != [self.ids.as_slice(), &[last]].concat() {
            return Err(Fault("the draft's store is not the sequence".to_owned()));
        }
        out[0] = sampling::argmax(&self.row_after(&self.store));
        self.drew
            .lock()
            .expect("the draft's log")
            .chains
            .push(self.pos());
        Ok(1)
    }
    fn prompt_with(
        &mut self,
        ids: &[u32],
        (): (),
        _end: CallEnd,
        (): (),
        mut sink: Option<&mut HostSink<'_, Self>>,
    ) -> Result<Option<u32>, Fault> {
        let mut argmax = None;
        for unit in ids.chunks(ROWS) {
            let first = self.pos();
            for (r, &id) in unit.iter().enumerate() {
                argmax = Some(self.run(id));
                self.rows[r].clone_from(&self.ids);
            }
            // A unit of one id is a step.
            let arena = if unit.len() == 1 {
                Arena::Step
            } else {
                Arena::Rows
            };
            if arena == Arena::Step {
                self.step.clone_from(&self.ids);
                self.rows[0].clear();
            }
            if let Some(sink) = sink.as_deref_mut() {
                sink(&mut Walks(self), arena, first, unit.len())?;
            }
        }
        Ok(argmax)
    }
    fn retain_prompt_row(&mut self, _: Arena, _: usize, _: u32) -> Result<(), Fault> {
        Err(Fault("one sequence, so no prompt row is kept".to_owned()))
    }
}

type Window = Speculative<Choosing<MtpDraft<Rig>>, ROWS>;

/// A slot over the MTP window of `model`, and what its draft did.
fn slot_over(model: Model, jump: bool) -> (Slot, Arc<Mutex<Drew>>) {
    let drew = Arc::new(Mutex::new(Drew::default()));
    let tok = Arc::clone(&model.tok);
    let rig = Rig {
        model,
        ids: Vec::new(),
        row: Vec::new(),
        step: Vec::new(),
        rows: [const { Vec::new() }; ROWS],
        pending: 0,
        store: Vec::new(),
        drew: Arc::clone(&drew),
    };
    let draft: MtpDraft<Rig> = MtpDraft::new((), (), WalkMode::Eager, 1, ROWS);
    let window: Window =
        Speculative::new(Chosen::<Rig>::choosing(draft, Mode::Fixed).expect("the window's rule"));
    let (n, what) = (tok.n_vocab(), "rig".to_owned());
    let engine = TargetEngine::drafted(rig, window, n, tok, what, EngineProps::default())
        .expect("a head of the vocabulary's rows");
    (Slot::new(Box::new(engine)).schema_jump(jump), drew)
}

/// One turn on `slot`: `ids` answered under `p`, and the positions it started from.
fn turn(slot: &mut Slot, ids: &[u32], p: &GenParams) -> (Vec<u32>, usize) {
    let mut tim = Timings::default();
    let out = generate(
        slot,
        &factory(),
        ids,
        p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut tim,
    )
    .unwrap_or_else(|e| panic!("{e}"));
    (out.tokens, tim.cache_n)
}

/// A greedy watched request is drafted in its free text on both sides of its call, and the next turn on the
/// same sequence from its first pass on, whether the first ended behind the call or was cut inside it, and
/// whether text or the call came first. The draft is on throughout, and each step of the call costs it one row
/// of its store. The answers are the model's own.
///
/// Mutants: `TargetEngine::next` skipping the draft at every row it reads, or at one no pass came before (no
/// proposal after the call); its `before_step` left out of such a step (the window refuses the step after it by
/// name); its `stepped` left out (the draft cannot join the next turn's prompt).
#[test]
fn the_draft_goes_on_after_a_held_call_and_in_the_next_turn() {
    let tok = bytes_tok();
    let [greedy, _] = requests();
    let reply = ids(&tok, "the second answer, long enough for passes.");
    let start = prompt(0).len();
    let at = |i: usize| u32::try_from(start + i).expect("a short sequence");
    let behind_it = " and the text that comes behind the call.";
    for (after, leads) in [("", true), (behind_it, true), (behind_it, false)] {
        // The text before the call, but its opener, where the reply opens with the call.
        let no_lead = if leads { 0 } else { LEAD.len() };
        let whole = [&answer()[no_lead..], &with_eos(&tok, ids(&tok, after))].concat();
        let call_ids = call_ids().start - no_lead..call_ids().end - no_lead;
        let mut model = model();
        model.free[0].drain(..no_lead);
        (model.free).extend([
            with_eos(&tok, ids(&tok, after)),
            with_eos(&tok, reply.clone()),
        ]);
        for jump in [false, true] {
            for limit in [whole.len(), call_ids.start + 40, call_ids.start + 41] {
                let what = format!("jump={jump} limit={limit} {after:?} {leads}");
                let (mut slot, drew) = slot_over(model.clone(), jump);
                let mut p = greedy.clone();
                p.n_predict = i64::try_from(limit).expect("a short limit");
                let (first, _) = turn(&mut slot, &prompt(0), &p);
                assert_eq!(first, whole[..first.len()], "{what}");
                assert!(first.len() + 1 >= limit, "{what}");
                assert_eq!(slot.draft_off_of(0), None, "{what}");
                let one = drew.lock().expect("the log").clone();
                let of = |d: &Drew, of: std::ops::Range<u32>| {
                    d.chains.iter().filter(|at| of.contains(at)).count()
                };
                // A pass keeps two ids where the draft proposes.
                let behind = at(call_ids.end)..at(whole.len());
                if limit == whole.len() {
                    assert!(of(&one, behind) >= after.len() / 2, "{what}: {one:?}");
                }
                assert_eq!(
                    of(&one, at(call_ids.start)..at(call_ids.end - 1)),
                    0,
                    "{what}"
                );

                // The next turn closes what the first left open, so the model answers with its last text.
                let closes = ids(
                    &tok,
                    &CALL_CLOSE.repeat(if limit == whole.len() { 1 } else { 2 }),
                );
                let next = [prompt(0), first, closes].concat();
                let (second, kept) = turn(&mut slot, &next, &greedy);
                assert_eq!(second[..reply.len()], reply, "{what}");
                assert!(kept > start, "{what}: the sequence goes on");
                assert_eq!(slot.draft_off_of(0), None, "{what}");
                let two = drew.lock().expect("the log").clone();
                let from = u32::try_from(next.len() - 1).expect("a short sequence");
                assert!(
                    of(&two, from..u32::MAX) >= reply.len() / 2,
                    "{what}: {two:?}"
                );
                // No row of the draft's store was walked twice.
                let mut stored = two.stored.clone();
                stored.sort_unstable();
                stored.dedup();
                assert_eq!(stored.len(), two.stored.len(), "{what}: {two:?}");
            }
        }
    }
}

/// A request that samples takes no pass, so its steps walk the draft for nothing: the first turns it off, by
/// name, and none after the prompt costs it a row. Mutant: `TargetEngine::next` keeping the draft in every
/// request.
#[test]
fn a_request_that_only_steps_pays_nothing_for_the_draft() {
    let [_, sampled] = requests();
    let (mut slot, drew) = slot_over(model(), true);
    let (out, _) = turn(&mut slot, &prompt(0), &sampled);
    assert_eq!(out[..answer().len()], answer());
    assert_eq!(slot.draft_off_of(0), Some("logits-row"));
    let drew = drew.lock().expect("the log").clone();
    assert!(drew.chains.is_empty(), "{drew:?}");
    let prompt = u32::try_from(prompt(0).len()).expect("a short prompt");
    assert!(drew.stored.iter().all(|&at| at < prompt), "{drew:?}");
}
