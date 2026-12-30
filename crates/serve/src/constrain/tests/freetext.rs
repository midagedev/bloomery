//! A watch's free text costs what the same request costs unwatched: while the
//! walk waits for its call opener the engine is asked for the same work and
//! reads the same logits, and from the opener on every id is the program's
//! pick of its row, whatever the engine had run past it.

use super::super::Draw;
use super::*;
use crate::engine::{Ahead, SamplerFactory, SlotPass};
use crate::genloop::{Gen, Need, sampler_of};
use crate::media::Held;

mod fixed;
pub(crate) mod held;
pub(crate) mod short;
mod window;

/// What an engine declares, and how its draft does.
#[derive(Clone, Copy, Debug, Default)]
struct Can {
    /// The ids a pass proposes; 0 without a draft.
    draft: usize,
    /// Every `miss`-th proposal is not its row's argmax; 0 misses none.
    miss: usize,
    /// [`Engine::drafts_sampled`]; else a pass keeps argmaxes alone.
    sampled: bool,
    /// [`Engine::supports_deferred_logits`].
    late: bool,
    /// [`Engine::next_ahead`] launches the answer's step.
    ahead: bool,
    /// [`Engine::steps_answer_tail`].
    tail: bool,
}

/// One row a call, its logits read with the call where asked for.
const STEPS: Can = Can {
    draft: 0,
    miss: 0,
    sampled: false,
    late: false,
    ahead: false,
    tail: false,
};
const LATE: Can = Can {
    late: true,
    ..STEPS
};
const AHEAD: Can = Can {
    ahead: true,
    ..LATE
};
const DRAFTS: Can = Can {
    draft: 3,
    sampled: true,
    ..STEPS
};
const MISSES: Can = Can { miss: 3, ..DRAFTS };
const GREEDY_DRAFTS: Can = Can {
    sampled: false,
    ..DRAFTS
};
const GREEDY_MISSES: Can = Can {
    miss: 3,
    ..GREEDY_DRAFTS
};

/// The engines a request may meet, each with the fast paths it has.
const ENGINES: [Can; 7] = [
    STEPS,
    LATE,
    AHEAD,
    DRAFTS,
    MISSES,
    GREEDY_DRAFTS,
    GREEDY_MISSES,
];

/// What an engine did on a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Did {
    /// A step of an id: one row run.
    Step,
    /// The step of the answer launched before the answer was given.
    Launched,
    /// The launched step's answer given: no row run.
    Took,
    /// A pass over this many rows.
    Pass(usize),
    /// The end of a pass, which kept the ids of its rows after `from` ids to `to`.
    Kept { from: usize, to: usize },
    /// Ids fed by a prompt call.
    Fed(usize),
    /// The logits of the row after `at` ids read to the host: the `best`
    /// largest, or the whole row.
    Read { at: usize, best: Option<usize> },
}

/// A model scripted on its own text: after `noise` ids drawn from rows with no
/// favourite, it favours `free[k]`, the free text and the opener before its
/// `k`-th call; then, until the text holds that call's `close`, the ids of
/// `call` in a cycle, which no schema here allows as they stand; and the end
/// of generation after the last text, or where `call` is empty. At the answer's
/// ids `deep` it favours the same id under every one that is no digit, sign or
/// control character, so that none of a number's is among the row's best
/// [`HELD_BEST`]; a draft proposes it all the same.
#[derive(Clone)]
struct Model {
    tok: Arc<dyn Tokenizer>,
    noise: usize,
    free: Vec<Vec<u32>>,
    close: Vec<u32>,
    call: Vec<u32>,
    deep: Vec<usize>,
}

impl Model {
    /// The id the model favours after `made`, `None` in the noise.
    fn favours(&self, made: &[u32]) -> Option<u32> {
        let end = self.tok.eos();
        let (mut k, mut from, mut at) = (0, 0, 0);
        while !self.close.is_empty() && at + self.close.len() <= made.len() {
            if made[at..].starts_with(&self.close) {
                at += self.close.len();
                (k, from) = (k + 1, at);
            } else {
                at += 1;
            }
        }
        let i = made.len() - from;
        let i = if k == 0 {
            i.checked_sub(self.noise)?
        } else {
            i
        };
        let Some(free) = self.free.get(k) else {
            return Some(end);
        };
        Some(match free.get(i) {
            Some(&id) => id,
            None if self.call.is_empty() => end,
            None => self.call[(i - free.len()) % self.call.len()],
        })
    }

    /// The answer's ids of `fed`, which the prompt's begin.
    fn made<'a>(&self, fed: &'a [u32]) -> &'a [u32] {
        &fed[self.tok.encode(PROMPT).len()..]
    }

    /// What a draft proposes after `fed`: the row's argmax `g`, but the id favoured
    /// where the row holds it deep.
    fn proposes(&self, fed: &[u32], g: u32) -> u32 {
        let made = self.made(fed);
        let deep = self.deep.contains(&made.len());
        self.favours(made).filter(|_| deep).unwrap_or(g)
    }

    /// The row after `fed`, the prompt's ids first: a function of the ids
    /// alone, whichever calls fed them. Letters are its noise.
    fn row(&self, fed: &[u32]) -> Vec<f32> {
        let hash = fed.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &i| {
            (h ^ u64::from(i)).wrapping_mul(0x0100_0000_01b3)
        });
        let letters = BYTES + u32::from(b'a')..=BYTES + u32::from(b'z');
        let ids = u32::try_from(self.tok.n_vocab()).expect("a vocabulary fits u32");
        let mut row: Vec<f32> = (0..ids)
            .map(|i| {
                let x = (hash ^ u64::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .wrapping_mul(0xff51_afd7_ed55_8ccd);
                let v = ((x >> 40) % 1000) as f32 * 0.002;
                if letters.contains(&i) { v } else { v - 30.0 }
            })
            .collect();
        let made = self.made(fed);
        let mut most = 12.0;
        if self.deep.contains(&made.len()) {
            for id in (0..BYTES + 0x80).filter(|id| !letters.contains(id)) {
                row[id as usize] -= 50.0;
            }
            most = -70.0;
        }
        if let Some(id) = self.favours(made) {
            row[id as usize] = most;
        }
        row
    }
}

/// The ids a slot of a [`Fast`] engine holds and what it did there.
#[derive(Clone, Debug, Default)]
struct OnSlot {
    ids: Vec<u32>,
    did: Vec<Did>,
}

/// [`Model`] behind the fast paths `can` names. A position is run once and
/// holds one id: a call that feeds an id the context holds already is seen in
/// the ids it leaves, and no cut is granted.
struct Fast {
    model: Model,
    can: Can,
    cur: usize,
    /// The answer whose step was launched ahead: the context's last id.
    launched: Option<u32>,
    proposals: Vec<usize>,
    slots: Arc<Mutex<Vec<OnSlot>>>,
}

impl Fast {
    fn with<R>(&self, f: impl FnOnce(&mut OnSlot) -> R) -> R {
        f(&mut self.slots.lock().expect("the slots")[self.cur])
    }

    /// The row after the ids held, its argmax, and the ids' count.
    fn last_row(&self) -> (Vec<f32>, u32, usize) {
        let ids = self.with(|s| s.ids.clone());
        let row = self.model.row(&ids);
        let g = sampling::argmax(&row);
        (row, g, ids.len())
    }

    /// The whole row after the ids held into `out`, where asked for.
    fn read(&self, out: Option<&mut [f32]>) -> u32 {
        let (row, g, at) = self.last_row();
        if let Some(out) = out {
            out.copy_from_slice(&row);
            self.with(|s| s.did.push(Did::Read { at, best: None }));
        }
        g
    }

    /// A pass from `last`: the draft's ids verified with it, a row's id the
    /// argmax or `draw`'s, kept through the first that is not the proposal's
    /// or that ends the pass.
    fn pass(
        &mut self,
        last: u32,
        mut draw: Option<(&mut Sampler, &mut Vec<u32>, Option<usize>)>,
        out: &mut Vec<u32>,
    ) -> Drafted {
        let vocab = u32::try_from(self.model.tok.n_vocab()).expect("a vocabulary fits u32");
        let mut fed = self.with(|s| s.ids.clone());
        let held = fed.len();
        fed.push(last);
        let mut rows = Vec::new();
        for i in 0..=self.can.draft {
            let row = self.model.row(&fed);
            let g = sampling::argmax(&row);
            rows.push((row, g));
            if i < self.can.draft {
                let n = &mut self.proposals[self.cur];
                *n += 1;
                let misses = self.can.miss > 0 && n.is_multiple_of(self.can.miss);
                let id = self.model.proposes(&fed, g);
                fed.push((id + u32::from(misses)) % vocab);
            }
        }
        self.with(|s| s.did.push(Did::Pass(rows.len())));
        let drawn = draw.as_ref().map_or(0, |(_, history, _)| history.len());
        for (i, (row, g)) in rows.iter().enumerate() {
            let at = held + 1 + i;
            let (id, ends) = match draw.as_mut() {
                None => (*g, false),
                Some((sampler, history, best)) => {
                    let id = self.pick(row, *g, at, sampler, history, *best);
                    history.push(id);
                    (id, sampler.ends_pass())
                }
            };
            out.push(id);
            if ends || fed.get(at) != Some(&id) {
                break;
            }
        }
        if let Some((_, history, _)) = draw {
            history.truncate(drawn);
        }
        fed.truncate(held + out.len());
        self.with(|s| {
            s.ids = fed;
            s.did.push(Did::Kept {
                from: held + 1,
                to: held + out.len(),
            });
        });
        Drafted {
            proposed: self.can.draft,
            accepted: out.len() - 1,
        }
    }

    /// `sampler`'s id of a verified row: its argmax `g` unread, or drawn from
    /// the `best` pairs, the row cut to them, or the whole row, that one after the
    /// pairs where they do not decide the id.
    fn pick(
        &self,
        row: &[f32],
        g: u32,
        at: usize,
        sampler: &mut Sampler,
        history: &[u32],
        best: Option<usize>,
    ) -> u32 {
        if sampler.take_argmax(g) {
            return g;
        }
        assert!(self.can.sampled, "a pass of argmaxes alone reads a row");
        self.with(|s| s.did.push(Did::Read { at, best }));
        let Some(k) = best else {
            return sampler.sample_whole(row, history);
        };
        let mut pairs: Vec<(u32, f32)> = (0..).zip(row.iter().copied()).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        pairs.truncate(k);
        if let Some(id) = sampler.sample_best(&pairs, history) {
            return id;
        }
        if sampler.reads_whole() {
            self.with(|s| s.did.push(Did::Read { at, best: None }));
            return sampler.sample_whole(row, history);
        }
        let mut cut = vec![f32::NEG_INFINITY; row.len()];
        for (id, v) in pairs {
            cut[id as usize] = v;
        }
        sampler.sample(&cut, history)
    }
}

impl Engine for Fast {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.model.tok)
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.launched = None;
        self.with(|s| {
            s.ids.extend_from_slice(ids);
            s.did.push(Did::Fed(ids.len()));
        });
        Ok(())
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.launched = None;
        self.with(|s| {
            s.ids.push(last);
            s.did.push(Did::Step);
        });
        Ok(self.read(out))
    }
    fn next_after(&mut self, ids: &[u32], out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.prefill(ids)?;
        Ok(self.read(out))
    }
    fn next_ahead(&mut self, last: u32, ahead: bool) -> Result<(u32, Ahead), EngineError> {
        let took = self.launched.take() == Some(last);
        self.with(|s| {
            if took {
                s.did.push(Did::Took);
            } else {
                s.ids.push(last);
                s.did.push(Did::Step);
            }
        });
        let g = self.read(None);
        let launched = ahead && self.can.ahead;
        if launched {
            self.launched = Some(g);
            self.with(|s| {
                s.ids.push(g);
                s.did.push(Did::Launched);
            });
        }
        Ok((g, Ahead { took, launched }))
    }
    fn supports_deferred_logits(&self) -> bool {
        self.can.late
    }
    fn last_logits(&mut self, out: &mut [f32]) -> Result<(), EngineError> {
        assert_eq!(self.launched, None, "the row of a step not taken yet");
        self.read(Some(out));
        Ok(())
    }
    fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        Ok(self.pass(last, None, out))
    }
    fn advance_rows(&self) -> usize {
        self.can.draft + 1
    }
    fn advance_sampled(
        &mut self,
        last: u32,
        mut history: Vec<u32>,
        mut sampler: Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
        let d = self.pass(last, Some((&mut sampler, &mut history, best)), out);
        (Ok(d), history, sampler)
    }
    fn drafts_sampled(&self) -> bool {
        self.can.draft > 0 && self.can.sampled
    }
    fn steps_answer_tail(&self) -> bool {
        self.can.tail
    }
    fn drafts_watched(&self) -> bool {
        self.can.draft > 0
    }
    fn slots(&self) -> usize {
        self.proposals.len()
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.cur = slot;
        Ok(())
    }
    fn slot_drafts(&self) -> bool {
        true
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.launched = None;
        self.with(|s| *s = OnSlot::default());
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        4096
    }
    fn describe(&self) -> String {
        "fast".to_owned()
    }
}

/// A slot over a [`Fast`] engine of `n` slots, and what each holds.
fn slot_of(model: &Model, can: Can, n: usize, jump: bool) -> (Slot, Arc<Mutex<Vec<OnSlot>>>) {
    let slots = Arc::new(Mutex::new(vec![OnSlot::default(); n]));
    let engine = Fast {
        model: model.clone(),
        can,
        cur: 0,
        launched: None,
        proposals: vec![0; n],
        slots: Arc::clone(&slots),
    };
    let slot = Slot::with_slots(Box::new(engine), n).schema_jump(jump);
    (slot, slots)
}

/// One generation from [`PROMPT`] and what its slot did after the prompt.
struct Made {
    out: Outcome,
    did: Vec<Did>,
}

/// The generation `out` over a slot that did `held`: every position holds the
/// id the answer has there, each run once, and a pass that ran past the
/// answer's end at most its proposals more.
fn made(model: &Model, can: Can, out: Outcome, held: &OnSlot, what: &str) -> Made {
    let prompt = model.tok.encode(PROMPT);
    let answer = [prompt.as_slice(), &out.tokens].concat();
    let n = answer.len().min(held.ids.len());
    assert_eq!(held.ids[..n], answer[..n], "{what}");
    assert!(held.ids.len() <= answer.len() + can.draft, "{what}");
    // The jump arm's lead rides the prompt's own call; a watch has none.
    assert_eq!(held.did[0], Did::Fed(prompt.len() - 1), "{what}");
    Made {
        out,
        did: held.did[1..].to_vec(),
    }
}

/// `p` on `model` behind `can`; the outcome, or the generation's error.
fn try_make(model: &Model, can: Can, jump: bool, p: &GenParams) -> Result<Made, GenError> {
    let (mut slot, held) = slot_of(model, can, 1, jump);
    let out = generate(
        &mut slot,
        &factory(),
        &model.tok.encode(PROMPT),
        p,
        &mut |_| Ok(()),
        &mut |_| {},
        &mut Timings::default(),
    )?;
    let held = held.lock().expect("the slots")[0].clone();
    Ok(made(model, can, out, &held, &format!("{can:?}")))
}

fn make(model: &Model, can: Can, jump: bool, p: &GenParams) -> Made {
    try_make(model, can, jump, p).unwrap_or_else(|e| panic!("{can:?}: {e}"))
}

/// The answer of `p`, a watched request, one id at a time from whole rows with no
/// engine: in free text the request's draw, in a call the walk's pick, the text the
/// program fixes spelled as the model does; and whether one of its ids there is not the
/// program's own.
fn stepped(model: &Model, p: &GenParams) -> (Vec<u32>, bool) {
    let c = p.constraint.as_ref().expect("a watched request");
    let mut walk = Walk::new(c, false);
    let mut sampler = sampler_of(&factory(), p).expect("the sampler takes it");
    let (mut fed, mut masked) = (model.tok.encode(PROMPT), Vec::new());
    let (mut dec, mut out) = (model.tok.decoder(), Vec::new());
    let mut parted = false;
    for _ in 0..p.n_predict {
        let row = model.row(&fed);
        let free = walk.in_free_text();
        let own = walk
            .fixes()
            .then(|| walk.ahead().choose(&[]).expect("an id"));
        let id = match sampler.as_mut() {
            None if free => sampling::argmax(&row),
            Some(sampler) if free => sampler.sample(&row, &out),
            None => (walk.choose_by(&row, &row, &mut Draw::Greedy)).expect("a pick"),
            Some(sampler) => {
                let mut draw = Draw::Sampled {
                    sampler,
                    history: &out,
                    masked: &mut masked,
                };
                walk.choose_by(&row, &row, &mut draw).expect("a pick")
            }
        };
        parted |= own.is_some_and(|own| own != id);
        let text = dec.push(id).unwrap_or_default();
        if free {
            walk.saw(id, &text).expect("the opener is taken");
        }
        fed.push(id);
        out.push(id);
        if model.tok.stops().contains(&id) {
            break;
        }
    }
    (out, parted)
}

/// The sampler the server ships, which draws from a row's best pairs.
fn factory() -> SamplerFactory {
    sampling::sampler_factory()
}

/// One tool whose call takes an array of integers, and no argument of another name, which [`Model::call`]
/// would write without end.
fn edit_tools() -> Value {
    json!([{"type": "function", "function": {"name": "edit", "parameters": {
        "type": "object",
        "properties": {"edits": {"type": "array", "items": {"type": "integer"}}},
        "required": ["edits"], "additionalProperties": false}}}])
}

fn watch(tok: &Arc<dyn Tokenizer>, format: ToolFormat) -> Constraint {
    build(
        tok,
        format,
        &json!({"tools": edit_tools(), "tool_choice": "auto"}),
    )
    .expect("served")
}

/// A greedy request, and one that samples from its rows' best.
fn draws(think: ThinkEntry) -> [(&'static str, GenParams); 2] {
    let greedy = params(None, think);
    let mut sampled = greedy.clone();
    sampled.sampling.temperature = 0.7;
    sampled.sampling.top_k = 20;
    sampled.sampling.seed = 7;
    [("greedy", greedy), ("sampled", sampled)]
}

/// The calls the request's parser reads, each of the tool's schema.
fn calls(tok: &Arc<dyn Tokenizer>, format: ToolFormat, o: &Outcome) -> usize {
    let mut m = parser(format, &edit_tools()).reading_specials(&**tok);
    m.try_push(&o.content, &o.specials)
        .and_then(|_| m.try_finish())
        .unwrap_or_else(|e| panic!("{e}: {}", o.content));
    let m = m.message();
    for call in &m.calls {
        let args: Value = serde_json::from_str(&call.arguments).expect("JSON arguments");
        let edits = args["edits"].as_array().expect("an array");
        // `1e+2` is an integer, as JSON Schema reads one.
        let whole = |v: &Value| v.as_f64().is_some_and(|x| x.fract() == 0.0);
        assert!(edits.iter().all(whole), "{args}");
    }
    m.calls.len()
}

/// Where each call of `tokens` lies: from the id after its opener's last to
/// its close's last.
fn spans(tokens: &[u32], open: &[u32], close: &[u32]) -> Vec<std::ops::RangeInclusive<usize>> {
    let ends = |of: &[u32]| -> Vec<usize> {
        (0..tokens.len())
            .filter(|&i| tokens[..=i].ends_with(of))
            .collect()
    };
    let (opens, closes) = (ends(open), ends(close));
    let mut out: Vec<std::ops::RangeInclusive<usize>> = Vec::new();
    for at in opens {
        if out.last().is_some_and(|s| at <= *s.end()) {
            continue;
        }
        let end = closes.iter().copied().find(|&c| c > at);
        out.push(at + 1..=end.unwrap_or(tokens.len()));
    }
    out
}

/// While its walk waits a watched request asks the engine for the unwatched
/// request's work: the same steps, launches and passes, each reading the same
/// logits of the same rows, and it writes the same ids, whatever the engine
/// has of a draft, a step launched ahead and a row read late, and whatever
/// the request reads: greedy, sampled, with ids banned, lowered or raised,
/// penalties, probabilities, inside its reasoning and after it.
/// Mutants: `best_read` answers `None` for a watch and its passes read whole
/// rows; `passes_of` asks `drafts_sampled` alone and a greedy drafting engine
/// steps; `deferred_logits_step` or `step_ahead` refuses a waiting walk.
#[test]
fn a_waiting_watch_asks_for_the_unwatched_requests_work() {
    let tok = bytes_tok();
    let e = BYTES + u32::from(b'e');
    let mut seen = Vec::new();
    for think in [ThinkEntry::Closed, ThinkEntry::Open] {
        let mut asks: Vec<(String, GenParams)> = Vec::new();
        for (draw, base) in draws(think) {
            let mut ask = |name: &str, change: &dyn Fn(&mut GenParams)| {
                let mut p = base.clone();
                p.n_predict = 60;
                change(&mut p);
                asks.push((format!("{draw} {name}"), p));
            };
            ask("alone", &|_| {});
            ask("ignore_eos", &|p| p.ignore_eos = true);
            ask("lowered", &|p| p.logit_bias = vec![(e, -4.0)]);
            ask("raised", &|p| p.logit_bias = vec![(e, 1.0)]);
            ask("penalized", &|p| p.sampling.repeat_penalty = 1.1);
            ask("whole", &|p| p.sampling.top_k = 0);
            ask("probabilities", &|p| {
                p.logprobs = Some(Probs::new(2, tok.n_vocab()));
            });
            ask("budget", &|p| p.reasoning_budget = Some(12));
        }
        let mut free = if think == ThinkEntry::Open {
            ids(&tok, "plan it</think>")
        } else {
            Vec::new()
        };
        free.extend(ids(&tok, "words enough for several passes, and no call"));
        let model = Model {
            tok: Arc::clone(&tok),
            noise: 9,
            free: vec![free],
            close: Vec::new(),
            call: Vec::new(),
            deep: Vec::new(),
        };
        for can in ENGINES {
            for (name, p) in &asks {
                let what = format!("{think:?} {name} {can:?}");
                let plain = make(&model, can, true, p);
                let mut p = p.clone();
                p.constraint = Some(watch(&tok, QWEN));
                let watched = make(&model, can, true, &p);
                assert_eq!(watched.out.tokens, plain.out.tokens, "{what}");
                assert_eq!(watched.out.stop, plain.out.stop, "{what}");
                assert_eq!(watched.did, plain.did, "{what}");
                seen.extend(plain.did);
            }
        }
    }
    // Every fast path ran.
    for did in [Did::Step, Did::Launched, Did::Took, Did::Pass(4)] {
        assert!(seen.contains(&did), "{did:?}");
    }
    let best = |did: &Did| matches!(did, Did::Read { best: Some(_), .. });
    assert!(seen.iter().any(best));
}

/// Wherever a pass's rows reach the call opener's last id, each of the four rows
/// of a pass in turn, an engine that hands a pass's draw any row goes on past it:
/// the ids up to the opener's are the unwatched request's, the next is the
/// program's pick of the next row of that pass, from the row's best and whole only
/// where those leave it open, and no row of the free text is read whole. On an
/// engine that drafts greedy requests alone the pass keeps nothing after the opener
/// and reads no row, and the next id is a step's. The answer is the one steps alone
/// give, greedy and sampled, on either arm.
/// Mutants: `Gen::lend_out` ends a pass with the opener on every engine; on none,
/// and a pass that holds argmaxes alone is asked for a row.
#[test]
fn a_pass_goes_on_past_the_call_opener_where_its_rows_can_be_read() {
    let tok = bytes_tok();
    let open = ids(&tok, CALL_OPEN);
    let prompt = tok.encode(PROMPT).len();
    let mut rows = std::collections::BTreeSet::new();
    let mut whole = 0;
    for lead in ["a", "ab", "abc", "abcd"] {
        let mut free = ids(&tok, lead);
        free.extend(&open);
        let first = free.len();
        rows.insert(first % 4);
        let model = Model {
            tok: Arc::clone(&tok),
            noise: 0,
            free: vec![free],
            close: ids(&tok, CALL_CLOSE),
            call: cycling(b"[{'a': 1}]", 10),
            deep: Vec::new(),
        };
        for (draw, p) in draws(ThinkEntry::Closed) {
            let mut watched = p.clone();
            watched.constraint = Some(watch(&tok, QWEN));
            for can in ENGINES {
                for jump in [false, true] {
                    let what = format!("{lead} {draw} jump={jump} {can:?}");
                    let steps = make(&model, STEPS, jump, &watched);
                    let made = make(&model, can, jump, &watched);
                    assert_eq!(made.out.tokens, steps.out.tokens, "{what}");
                    assert_eq!(calls(&tok, QWEN, &made.out), 1, "{what}");
                    let plain = make(&model, can, jump, &p);
                    assert_eq!(
                        made.out.tokens[..first],
                        plain.out.tokens[..first],
                        "{what}"
                    );
                    let call = &spans(&made.out.tokens, &open, &model.close)[0];
                    assert_eq!(*call.start(), first, "{what}");
                    // The pass that kept the opener's last id, and where it ended.
                    let opener = prompt + first - 1;
                    let end = made.did.iter().find_map(|d| match *d {
                        Did::Kept { from, to } if (from..=to).contains(&opener) => Some(to),
                        _ => None,
                    });
                    let passes = can.draft > 0 && (can.sampled || draw == "greedy");
                    assert_eq!(end.is_some(), passes, "{what}: {:?}", made.did);
                    if !can.sampled {
                        assert!(end.is_none_or(|to| to == opener), "{what}: {end:?}");
                    } else if can.miss == 0 && !(first - 1).is_multiple_of(4) {
                        // The answer's first id is the prompt's; four a pass follow.
                        assert!(end > Some(opener), "{what}: {end:?}");
                    }
                    for d in &made.did {
                        // The prompt's own step reads its row as any step does.
                        if let Did::Read { at, best } = *d
                            && passes
                            && at > prompt
                        {
                            let held = call.contains(&(at - prompt));
                            assert!(
                                held || (draw, best.is_some()) == ("sampled", true),
                                "{what}"
                            );
                            whole += usize::from(held && best.is_none());
                        }
                    }
                }
            }
        }
    }
    assert_eq!(rows.len(), 4, "each row of a pass");
    assert!(whole > 0, "a row past the opener read whole");
}

/// A step launched ahead of a watch's answer that turns out to be its call
/// opener is the opener's own step: it is taken, its row read whole for the
/// program's first pick, and no position is run twice; with the jump arm on
/// too no run after it is fed. An engine that cannot read a
/// step's row once it ran is asked for no launch while a watch waits.
/// Mutants: `Gen::step` blind to `fed_ahead` feeds the opener's last id twice; a
/// launch asked of an engine with no late read; `Gen::new` arms a watch's jump.
#[test]
fn an_opener_launched_ahead_is_taken_and_its_row_read() {
    let tok = bytes_tok();
    let model = Model {
        tok: Arc::clone(&tok),
        noise: 0,
        free: vec![ids(&tok, "sure. <tool_call>"), ids(&tok, " done")],
        close: ids(&tok, CALL_CLOSE),
        call: cycling(b"[{'a': 1}]", 10),
        deep: Vec::new(),
    };
    let mut p = params(Some(watch(&tok, QWEN)), ThinkEntry::Closed);
    // The arms' first opener, then a run the program fixes and one it picks.
    for format in [QWEN, ToolFormat::Hermes] {
        p.constraint = Some(watch(&tok, format));
        for jump in [false, true] {
            let what = format!("{format:?} jump={jump}");
            let steps = make(&model, STEPS, jump, &p);
            let made = make(&model, AHEAD, jump, &p);
            assert_eq!(made.out.tokens, steps.out.tokens, "{what}");
            assert_eq!(calls(&tok, format, &made.out), 1, "{what}");
            let run = |did: &[Did]| -> usize {
                did.iter()
                    .map(|d| match d {
                        Did::Step | Did::Launched => 1,
                        Did::Fed(_) => panic!("{what}: a run fed: {did:?}"),
                        _ => 0,
                    })
                    .sum()
            };
            // The last id is stepped nowhere; it may have been launched.
            let n = made.out.tokens.len();
            assert!(
                (n..=n + 1).contains(&run(&made.did)),
                "{what}: {:?}",
                made.did
            );
            assert!(made.did.contains(&Did::Launched), "{what}");
            let blind = Can {
                late: false,
                ..AHEAD
            };
            let made = make(&model, blind, jump, &p);
            assert_eq!(made.out.tokens, steps.out.tokens, "{what}");
            assert!(!made.did.contains(&Did::Launched), "{what}");
        }
    }
}

/// The opener in each form a format writes it, on every engine: one special
/// token, text over several tokens, text that ends inside a token which
/// carries the program's own first byte, and DSML's, one special token among
/// ordinary ones. After free text the sampler draws freely, the answer is the
/// one the walk's picks of the whole rows give one at a time, and its call is of
/// the schema.
/// Mutants: `Gen::lend_out` ends no pass with the opener, on an engine whose passes
/// read no row; `Walk::fixed_by` with the program's own id alone.
#[test]
fn every_form_of_the_opener_ends_the_free_text() {
    let split: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&SPLIT_OPENER))));
    let piece = |text: &str| PieceTok(&SPLIT_OPENER).piece(text);
    let split_open = vec![piece("<tool_call"), piece(">\n")];
    let special: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&TAG_PIECES))));
    let special_open = vec![PieceTok(&TAG_PIECES).piece(CALL_OPEN)];
    let marked: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(&[DSML, "</", ">\n"]))));
    let dsml = ToolFormat::Dsml(Spelling::Joined);
    let dsml_open = ids(&marked, "<｜DSML｜tool_calls>");
    let bytes = bytes_tok();
    let bytes_open = ids(&bytes, CALL_OPEN);
    let dsml_close = "</｜DSML｜tool_calls>";
    for (tok, format, open, close) in [
        (&special, ToolFormat::Hermes, special_open, CALL_CLOSE),
        (&bytes, QWEN, bytes_open, CALL_CLOSE),
        (&split, QWEN, split_open, CALL_CLOSE),
        (&marked, dsml, dsml_open, dsml_close),
    ] {
        for noise in [0, 5, 6, 7, 8] {
            let mut free = ids(tok, "ok ");
            free.extend(&open);
            let first = noise + free.len();
            let model = Model {
                tok: Arc::clone(tok),
                noise,
                free: vec![free],
                close: ids(tok, close),
                call: cycling(b"[{'a': 1}]", 10),
                deep: Vec::new(),
            };
            for (draw, p) in draws(ThinkEntry::Closed) {
                let mut watched = p.clone();
                watched.constraint = Some(watch(tok, format));
                for jump in [false, true] {
                    for can in ENGINES {
                        let what = format!("{format:?} noise={noise} {draw} jump={jump} {can:?}");
                        let made = make(&model, can, jump, &watched);
                        let n = calls(tok, format, &made.out);
                        assert!(n >= 1, "{what}: {}", made.out.content);
                        assert_eq!(made.out.tokens, stepped(&model, &watched).0, "{what}");
                        let plain = make(&model, can, jump, &p);
                        assert_eq!(
                            made.out.tokens[..first],
                            plain.out.tokens[..first],
                            "{what}"
                        );
                    }
                }
            }
        }
    }
}

/// Two calls with free text between them: once the first call closes the
/// request reads its free text as it did before it opened, no whole row, and
/// the second opener ends that text as the first did. The rows of a pass that
/// ran through the close are read as the call's are.
/// Mutant: `pass_best` answers `None` once the walk has opened a call.
#[test]
fn the_free_text_after_a_call_is_fast_again() {
    let tok = bytes_tok();
    let (open, close) = (ids(&tok, CALL_OPEN), ids(&tok, CALL_CLOSE));
    let between = "\nthe next one, after a sentence between them. <tool_call>";
    for lead in ["a", "ab", "abc", "abcd"] {
        let model = Model {
            tok: Arc::clone(&tok),
            noise: 0,
            free: vec![
                ids(&tok, &format!("{lead}<tool_call>")),
                ids(&tok, between),
                ids(&tok, "\nthat is all there is to say."),
            ],
            close: close.clone(),
            call: cycling(b"[{'a': 1}]", 10),
            deep: Vec::new(),
        };
        for (draw, mut p) in draws(ThinkEntry::Closed) {
            p.constraint = Some(watch(&tok, QWEN));
            for jump in [false, true] {
                let steps = make(&model, STEPS, jump, &p);
                assert_eq!(calls(&tok, QWEN, &steps.out), 2, "{}", steps.out.content);
                for can in ENGINES {
                    let what = format!("{lead} {draw} jump={jump} {can:?}");
                    let made = make(&model, can, jump, &p);
                    assert_eq!(made.out.tokens, steps.out.tokens, "{what}");
                    let spans = spans(&made.out.tokens, &open, &close);
                    assert_eq!(spans.len(), 2, "{what}");
                    let prompt = tok.encode(PROMPT).len();
                    let mut fast = 0;
                    let mut passed = false;
                    for d in &made.did {
                        let (at, best) = match *d {
                            Did::Read { at, best } => (at, best),
                            d => {
                                passed = matches!(d, Did::Pass(_));
                                continue;
                            }
                        };
                        let i = at - prompt;
                        let held = |s: &std::ops::RangeInclusive<usize>| {
                            (*s.start()..=s.end() + can.draft).contains(&i)
                        };
                        // A sampled step reads its whole row, watched or not.
                        if best.is_none() && (passed || draw == "greedy") {
                            assert!(spans.iter().any(held), "{what}: row {i} of {spans:?}");
                        }
                        fast += usize::from(best.is_some() && !spans.iter().any(held));
                    }
                    if can.sampled && draw == "sampled" {
                        assert!(
                            fast > between.len(),
                            "{what}: {fast} rows cut to their best"
                        );
                    }
                    // A drafting engine passes the text between the calls,
                    // the greedy request on one that drafts nothing else too.
                    if can.draft > 0 && (can.sampled || draw == "greedy") {
                        let after = made.did.iter().rposition(
                            |d| matches!(d, Did::Read { at, .. } if at - prompt <= *spans[0].end()),
                        );
                        let rest = &made.did[after.map_or(0, |k| k + 1)..];
                        let passes = rest.iter().filter(|d| matches!(d, Did::Pass(_))).count();
                        assert!(passes >= between.len() / 4, "{what}: {passes} passes");
                    }
                }
            }
        }
    }
}

/// A token limit inside the opener, on its last id and past it ends the
/// request as steps end it, on every engine, and so does a stop word that
/// matches the opener.
/// Mutant: `Gen::take_back` keeps the pass's `partial`, and the step after it
/// is refused as a pass that went on.
#[test]
fn a_limit_or_a_stop_word_at_the_opener_ends_the_request() {
    let tok = bytes_tok();
    let free = ids(&tok, "sure. <tool_call>");
    let model = Model {
        tok: Arc::clone(&tok),
        noise: 0,
        free: vec![free.clone()],
        close: ids(&tok, CALL_CLOSE),
        call: cycling(b"[{'a': 1}]", 10),
        deep: Vec::new(),
    };
    for (draw, mut p) in draws(ThinkEntry::Closed) {
        p.constraint = Some(watch(&tok, QWEN));
        for can in ENGINES {
            for jump in [false, true] {
                for n in 1..free.len() + 6 {
                    let what = format!("{draw} jump={jump} limit={n} {can:?}");
                    p.n_predict = i64::try_from(n).expect("a short limit");
                    let steps = make(&model, STEPS, jump, &p).out;
                    let made = make(&model, can, jump, &p).out;
                    assert_eq!(made.tokens, steps.tokens, "{what}");
                    assert_eq!(
                        (made.stop, made.tokens.len()),
                        (StopKind::Limit, n),
                        "{what}"
                    );
                }
                let mut stopped = p.clone();
                stopped.n_predict = 60;
                stopped.stop = vec!["<tool_call>".to_owned()];
                let made = make(&model, can, jump, &stopped).out;
                assert_eq!(made.stop, StopKind::Word, "{draw} {can:?}");
                assert_eq!(made.content, "sure. ", "{draw} {can:?}");
            }
        }
    }
}

/// Two watched requests that pass in one call of several slots
/// ([`Engine::advance_slots`]) each go through their own opener into their own
/// call: the answers and the rows read are the ones of each alone.
/// Mutant: `Gen::pass_row` lends the pick with the request's best, not the
/// pass's.
#[test]
fn slots_that_pass_together_hold_their_own_calls() {
    let tok = bytes_tok();
    let model = |lead: &str| Model {
        tok: Arc::clone(&tok),
        noise: 0,
        free: vec![
            ids(&tok, &format!("{lead}<tool_call>")),
            ids(&tok, " done."),
        ],
        close: ids(&tok, CALL_CLOSE),
        call: cycling(b"[{'a': 1}]", 10),
        deep: Vec::new(),
    };
    let model = model("some text first ");
    for can in [DRAFTS, MISSES] {
        let asks = draws(ThinkEntry::Closed).map(|(_, mut p)| {
            p.constraint = Some(watch(&tok, QWEN));
            p
        });
        let (mut slot, held) = slot_of(&model, can, 2, false);
        let prompt = Held::from(tok.encode(PROMPT));
        let mut jobs: Vec<Gen> = Vec::new();
        for (i, p) in asks.iter().enumerate() {
            slot.select(i).expect("a slot");
            let sampler = (p.sampling.temperature > 0.0)
                .then(|| factory()(&p.sampling).expect("the sampler takes it"));
            let mut job = Gen::new(&slot, sampler, prompt.ids.len(), p);
            let kept = job.open(&mut slot, &prompt, p).expect("opened");
            job.prompt_whole(&mut slot, &prompt.ids, &[], kept, p, &mut |_| Ok(()))
                .expect("the prompt");
            jobs.push(job);
        }
        let mut together = 0;
        loop {
            let mut at = Vec::new();
            for (i, job) in jobs.iter_mut().enumerate() {
                match job.pump(&mut |_| Ok(()), &mut |_| {}).expect("pumped") {
                    Need::Sampled(last) => at.push((i, last)),
                    Need::Done => {}
                    _ => panic!("a watched request on a drafting engine passes"),
                }
            }
            if at.is_empty() {
                break;
            }
            together += usize::from(at.len() == 2);
            let mut passes: Vec<SlotPass<'_>> = jobs
                .iter_mut()
                .enumerate()
                .filter_map(|(i, job)| {
                    let (_, last) = at.iter().find(|(k, _)| *k == i)?;
                    Some(job.pass_row(i, *last))
                })
                .collect();
            slot.advance_slots(&mut passes).expect("a round");
            let drafted: Vec<Drafted> = passes.iter().map(|r| r.drafted).collect();
            drop(passes);
            for ((i, _), d) in at.into_iter().zip(drafted) {
                jobs[i].advanced(d);
            }
        }
        assert!(together > 4, "the slots passed together");
        for (i, (mut job, p)) in jobs.into_iter().zip(&asks).enumerate() {
            let out = job.finish(&mut |_| Ok(())).expect("finished");
            let held = held.lock().expect("the slots")[i].clone();
            let made = made(&model, can, out, &held, &format!("slot {i} {can:?}"));
            let alone = make(&model, can, false, p);
            assert_eq!(made.out.tokens, alone.out.tokens, "slot {i} {can:?}");
            assert_eq!(made.did, alone.did, "slot {i} {can:?}");
            assert_eq!(calls(&tok, QWEN, &made.out), 1);
        }
    }
}
