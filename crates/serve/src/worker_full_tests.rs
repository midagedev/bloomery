//! A slot the engine has no memory for ([`crate::Engine::refused_growth`]), through the worker's own steps: a
//! slot nothing runs on gives its memory up for it, its conversation kept in the prompt cache, and the call is
//! made again; with none left to give, that slot's request alone ends, by name, with the slot emptied before
//! any other slot asks again. The round's other requests take the tokens they take when nothing is refused.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use super::part_tests::{round, worker_over};
use super::stale_tests::submit;
use super::{Action, Msg, ParkTable, Pending, Submit, Turns, Worker};
use crate::api::relock;
use crate::constrain::tests::freetext::held::{self, Drafts};
use crate::engine::{
    CacheNote, Drafted, Engine, EngineError, HostReads, RefusedGrowth, RoomAsk, Sampler,
    SamplingParams, Saved, SharedPrefix, SlotPass, SlotRow, StateError, Tokenizer, advance_row,
};
use crate::genloop::{GenError, GenParams, Slot, sampler_of};
use crate::media::{Held, MediaFeed};
use crate::mock::DraftMock;
use crate::sched::{Reserve, Use};
use crate::{MockEngine, Park, SwapEngine, sampling};

/// The ids of a part.
pub(super) const Q: usize = 4;
/// Three prompts whose answers, the mock's echo of them, never end.
pub(super) const PROMPTS: [&[u32]; 3] = [
    &[120, 121, 122, 120, 121, 122, 120, 121],
    &[97, 98, 97, 98, 97, 98, 97, 98, 97, 98],
    &[101, 102, 103, 104, 101, 102, 103, 104, 101, 102, 103, 104],
];
/// The tokens each asks for.
pub(super) const ANSWER: usize = 24;

/// What a [`Paged`] engine did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Did {
    /// The slots of one call found their rows.
    Ran(Vec<usize>),
    /// A call of these slots was refused for the growth of the second.
    Refused(Vec<usize>, usize),
    Reset(usize),
}

/// `inner`, whose slots take their positions from one pool, as slots of one card take its pages: a call asks
/// for every row it will write before any runs, and one the pool has no room for is refused with the slot that
/// could not grow named. A slot keeps what it reached past its reset, for its next sequence, as a card's rooms
/// do; only a slot that was refused, or asked to yield ([`Engine::yield_room`]), gives it back there.
pub(crate) struct Paged {
    inner: Box<dyn Engine>,
    pool: Arc<AtomicUsize>,
    log: Arc<Mutex<Vec<Did>>>,
    cur: usize,
    at: Vec<usize>,
    backed: Vec<usize>,
    /// The slots whose next reset gives their memory back, all but `floor` positions.
    gives: Vec<bool>,
    pub(super) floor: usize,
    refused: Option<RefusedGrowth>,
    /// The slots whose passes run without the draft ([`Engine::plain_passes`]); `None` for an engine that has
    /// no such pass.
    plain: Option<Vec<bool>>,
    /// A prompt's last call runs as a prefill and a step, the step asking for its own row.
    in_two: bool,
    /// Whether any slot says it gives and covers a call, and a pass that it goes plain, whatever they have:
    /// what no engine does.
    pub(super) lies: bool,
    /// The calls refused since one ran, at most [`REFUSED_IN_A_ROW`].
    refusals: usize,
    /// Where the prompt of the next prompt call ends ([`Engine::prompt_ends`]), which that call takes, refused or not.
    told: Option<usize>,
    /// Set, no call is refused: the positions past the pool lie in host memory.
    pub(super) host: Option<HostMemory>,
}

/// The host memory of a [`Paged`] engine. A row reads every position of its slot that lies there; a slot's
/// positions stay where they were put until it starts again from none.
pub(super) struct HostMemory {
    /// The bytes a row reads of one position there, and those a copy of one position's state takes.
    pub link: u64,
    pub state: u64,
    /// The slots' positions there.
    pub at: Vec<usize>,
    /// Whether [`Engine::host_reads`] says there is nothing to gain.
    pub mute: bool,
    /// How long a copy of a state out takes.
    pub takes: Duration,
    pub saw: Arc<Mutex<Saw>>,
    /// The questions since a call ran.
    asked: usize,
}

/// What the calls of a [`Paged`] engine over a [`HostMemory`] cost.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Saw {
    /// The bytes the rows read from host memory.
    pub reads: u64,
    /// The bytes of states copied out and put back.
    pub moved: u64,
    /// The questions [`Engine::host_reads`] was asked.
    pub asked: usize,
    /// Each [`CacheNote::Room`]: the slot emptied, the one it was for, the bytes that saves it.
    pub rooms: Vec<(usize, usize, Option<u64>)>,
}

impl HostMemory {
    pub(super) fn new(slots: usize, link: u64, state: u64) -> HostMemory {
        HostMemory {
            link,
            state,
            at: vec![0; slots],
            mute: false,
            takes: Duration::ZERO,
            saw: Arc::default(),
            asked: 0,
        }
    }
}

/// The refusals in a row past which a [`Paged`] engine panics: more than any test's slots, so that a server
/// that asks without end fails its test instead of taking the machine's memory.
const REFUSED_IN_A_ROW: usize = 32;

impl Paged {
    pub(crate) fn new(
        inner: Box<dyn Engine>,
        pool: usize,
    ) -> (Paged, Arc<AtomicUsize>, Arc<Mutex<Vec<Did>>>) {
        let (pool, log) = (Arc::new(AtomicUsize::new(pool)), Arc::default());
        let n = inner.slots();
        let paged = Paged {
            inner,
            pool: Arc::clone(&pool),
            log: Arc::clone(&log),
            cur: 0,
            at: vec![0; n],
            backed: vec![0; n],
            gives: vec![false; n],
            floor: 0,
            refused: None,
            plain: None,
            in_two: false,
            lies: false,
            refusals: 0,
            told: None,
            host: None,
        };
        (paged, pool, log)
    }

    /// The rows a pass of `slot` may write.
    fn window(&self, slot: usize) -> usize {
        match &self.plain {
            Some(plain) if plain[slot] => 1,
            _ => self.inner.advance_rows(),
        }
    }

    /// The positions a state put back on the selected slot takes, counted from none.
    fn put(&mut self, n: usize) -> Result<(), StateError> {
        self.at[self.cur] = 0;
        if let Some(mut host) = self.host.take() {
            self.spill(&mut host, &[(self.cur, n)], 0);
            relock(&host.saw).moved += n as u64 * host.state;
            self.host = Some(host);
            self.at[self.cur] = n;
            return Ok(());
        }
        let grown = self.grow(&[(self.cur, n)]);
        self.refused = None;
        grown.map_err(|e| StateError::Full(e.0))?;
        self.at[self.cur] = n;
        Ok(())
    }

    /// The positions of `slot` in host memory once it holds `rows` past where it stands, the slots `idle`
    /// having given theirs back.
    fn hosted(&self, host: &HostMemory, slot: usize, rows: usize, idle: &[usize]) -> usize {
        let others: usize = (self.backed.iter().enumerate())
            .filter(|&(s, _)| s != slot)
            .map(|(s, &n)| {
                if idle.contains(&s) {
                    n.min(self.floor)
                } else {
                    n
                }
            })
            .sum();
        let stays = if self.at[slot] == 0 { 0 } else { host.at[slot] };
        let card = self.pool.load(SeqCst).saturating_sub(others);
        let more = (self.at[slot] + rows).saturating_sub(self.backed[slot] + stays);
        stays + more.saturating_sub(card.saturating_sub(self.backed[slot]))
    }

    /// [`Paged::grow`] over `host`, `link` the bytes a row reads of one position there.
    fn spill(&mut self, host: &mut HostMemory, of: &[(usize, usize)], link: u64) {
        host.asked = 0;
        for &(slot, rows) in of {
            let there = self.hosted(host, slot, rows, &[]);
            host.at[slot] = there;
            self.backed[slot] = self.backed[slot].max(self.at[slot] + rows - there);
            relock(&host.saw).reads += (rows * there) as u64 * link;
        }
    }

    /// The positions of each `(slot, rows)` past where it stands.
    fn grow(&mut self, of: &[(usize, usize)]) -> Result<(), EngineError> {
        let slots: Vec<usize> = of.iter().map(|&(slot, _)| slot).collect();
        self.refused = None;
        if let Some(mut host) = self.host.take() {
            let link = host.link;
            self.spill(&mut host, of, link);
            self.host = Some(host);
            relock(&self.log).push(Did::Ran(slots));
            return Ok(());
        }
        for &(slot, rows) in of {
            let want = self.backed[slot].max(self.at[slot] + rows);
            let others: usize = self.backed.iter().sum::<usize>() - self.backed[slot];
            if others + want > self.pool.load(SeqCst) {
                self.refused = Some(RefusedGrowth { slot, unrun: true });
                self.gives[slot] = true;
                self.refusals += 1;
                assert!(
                    self.refusals <= REFUSED_IN_A_ROW,
                    "slot {slot} was refused {} times in a row",
                    self.refusals
                );
                relock(&self.log).push(Did::Refused(slots, slot));
                return Err(EngineError(format!("no page for position {want}")));
            }
            self.backed[slot] = want;
        }
        self.refusals = 0;
        relock(&self.log).push(Did::Ran(slots));
        Ok(())
    }
}

impl Engine for Paged {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.grow(&[(self.cur, ids.len())])?;
        self.at[self.cur] += ids.len();
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.grow(&[(self.cur, 1)])?;
        self.at[self.cur] += 1;
        self.inner.next(last, out)
    }
    fn prompt_ends(&mut self, end: usize) -> Result<(), EngineError> {
        self.told = Some(end);
        Ok(())
    }
    /// A prompt's last call, which the server told its end however often it makes it.
    fn prefill_next(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[usize],
        out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        let end = self.at[self.cur] + ids.len();
        assert_eq!(self.told.take(), Some(end), "the prompt's end, told again");
        if self.in_two {
            let (&last, run) = ids.split_last().expect("a prompt's last id");
            self.prefill(run)?;
            let next = self.next(last, out);
            if let Some(r) = &mut self.refused {
                r.unrun = false;
            }
            return next;
        }
        self.grow(&[(self.cur, ids.len())])?;
        self.at[self.cur] += ids.len();
        self.inner.prefill_next(ids, media, marks, out)
    }
    fn next_after(&mut self, ids: &[u32], out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.grow(&[(self.cur, ids.len())])?;
        self.at[self.cur] += ids.len();
        self.inner.next_after(ids, out)
    }
    fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        let rows = self.window(self.cur);
        self.grow(&[(self.cur, rows)])?;
        let d = if rows == 1 {
            out.push(self.inner.next(last, None)?);
            Drafted::default()
        } else {
            self.inner.advance(last, out)?
        };
        self.at[self.cur] += out.len();
        Ok(d)
    }
    fn advance_rows(&self) -> usize {
        self.inner.advance_rows()
    }
    fn advance_sampled(
        &mut self,
        last: u32,
        history: Vec<u32>,
        mut sampler: Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
        let rows = self.window(self.cur);
        if let Err(e) = self.grow(&[(self.cur, rows)]) {
            return (Err(e), history, sampler);
        }
        let r = if rows == 1 && sampler.takes_argmax() {
            let step = self.inner.next(last, None).map(|id| {
                sampler.took(id);
                out.push(id);
                Drafted::default()
            });
            (step, history, sampler)
        } else if rows == 1 {
            let mut row = vec![0.0; self.inner.tokenizer().n_vocab()];
            let step = self.inner.next(last, Some(&mut row)).map(|g| {
                let id = if sampler.take_argmax(g) {
                    g
                } else {
                    sampler.sample_whole(&row, &history)
                };
                out.push(id);
                Drafted::default()
            });
            (step, history, sampler)
        } else {
            (self.inner).advance_sampled(last, history, sampler, best, out)
        };
        self.at[self.cur] += out.len();
        r
    }
    fn drafts_sampled(&self) -> bool {
        self.inner.drafts_sampled()
    }
    fn drafts_watched(&self) -> bool {
        self.inner.drafts_watched()
    }
    fn slot_drafts(&self) -> bool {
        self.inner.slot_drafts()
    }
    fn slots(&self) -> usize {
        self.inner.slots()
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.cur = slot;
        self.inner.select_slot(slot)
    }
    fn refused_growth(&mut self) -> Option<RefusedGrowth> {
        self.refused.take()
    }
    fn yield_room(&mut self) -> Result<u64, EngineError> {
        if self.lies {
            return Ok(1);
        }
        let past = self.backed[self.cur].saturating_sub(self.floor);
        self.gives[self.cur] |= past > 0;
        Ok(past as u64)
    }
    fn idle_covers(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<bool, EngineError> {
        assert!(self.refusals > 0, "asked with nothing refused");
        if self.lies {
            return Ok(!idle.is_empty());
        }
        let left: usize = (self.backed.iter().enumerate())
            .filter(|&(slot, _)| slot != ask.slot)
            .map(|(slot, &n)| {
                if idle.contains(&slot) {
                    n.min(self.floor)
                } else {
                    n
                }
            })
            .sum();
        let want = self.backed[ask.slot].max(self.at[ask.slot] + ask.rows);
        Ok(left + want <= self.pool.load(SeqCst))
    }
    fn host_reads(&mut self, ask: RoomAsk, idle: &[usize]) -> Result<HostReads, EngineError> {
        let slots = self.backed.len();
        let Some(mut host) = self.host.take() else {
            return Ok(HostReads::default());
        };
        host.asked += 1;
        // Of none, of the first `n` for each slot but the call's, and without each.
        let most = 1 + 2 * (slots - 1);
        assert!(host.asked <= most, "asked {} times", host.asked);
        relock(&host.saw).asked += 1;
        assert!(!idle.contains(&ask.slot), "{ask:?} beside {idle:?}");
        let of = if self.lies {
            HostReads {
                reads: u64::MAX >> idle.len(),
                held: 0,
            }
        } else if host.mute {
            HostReads::default()
        } else {
            let there = self.hosted(&host, ask.slot, ask.rows, idle);
            HostReads {
                reads: (ask.rows * there) as u64 * host.link,
                held: idle.iter().map(|&s| self.at[s] as u64 * host.state).sum(),
            }
        };
        self.host = Some(host);
        Ok(of)
    }
    fn plain_passes(&mut self, slot: usize) -> Result<bool, EngineError> {
        if self.lies {
            return Ok(true);
        }
        let others: usize = self.backed.iter().sum::<usize>() - self.backed[slot];
        let fits = others + self.at[slot] < self.pool.load(SeqCst);
        Ok(match &mut self.plain {
            Some(plain) if fits && !plain[slot] => {
                plain[slot] = true;
                true
            }
            _ => false,
        })
    }
    fn step_slots(&mut self, rows: &mut [SlotRow<'_>]) -> Result<(), EngineError> {
        self.grow(&rows.iter().map(|r| (r.slot, 1)).collect::<Vec<_>>())?;
        self.inner.step_slots(rows)?;
        for r in rows {
            self.at[r.slot] += 1;
        }
        Ok(())
    }
    fn advance_slots(&mut self, rows: &mut [SlotPass<'_>]) -> Result<(), EngineError> {
        let windows: Vec<(usize, usize)> = (rows.iter())
            .map(|r| (r.slot, self.window(r.slot)))
            .collect();
        self.grow(&windows)?;
        if windows.iter().any(|&(_, n)| n == 1) {
            for r in rows {
                self.select_slot(r.slot)?;
                r.drafted = advance_row(self, r)?;
            }
            return Ok(());
        }
        self.inner.advance_slots(rows)?;
        for r in rows {
            self.at[r.slot] += r.out.len();
        }
        Ok(())
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        relock(&self.log).push(Did::Reset(self.cur));
        self.at[self.cur] = 0;
        if std::mem::take(&mut self.gives[self.cur]) {
            self.backed[self.cur] = self.backed[self.cur].min(self.floor);
            if let Some(host) = &mut self.host {
                host.at[self.cur] = 0;
            }
        }
        if let Some(plain) = &mut self.plain {
            plain[self.cur] = false;
        }
        self.inner.reset()
    }
    fn keepable(&self, n: usize) -> usize {
        self.inner.keepable(n)
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.at[self.cur] = n;
        self.inner.cut(n)
    }
    fn ctx_max(&self) -> usize {
        self.inner.ctx_max()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn cache_ram(&self) -> u64 {
        self.inner.cache_ram()
    }
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        if let Some(host) = &self.host {
            relock(&host.saw).moved += self.at[self.cur] as u64 * host.state;
            std::thread::sleep(host.takes);
        }
        self.inner.snapshot()
    }
    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        self.put(state.n_tokens())?;
        self.inner.resume(state)
    }
    fn resume_prefix(&mut self, state: &Arc<dyn Saved>, n: usize) -> Result<usize, StateError> {
        self.put(n)?;
        self.inner.resume_prefix(state, n)
    }
    fn share_keepable(&self, from: usize, n: usize) -> usize {
        self.inner.share_keepable(from, n)
    }
    fn share_prefix(&mut self, from: usize, n: usize) -> Result<SharedPrefix, StateError> {
        self.put(n)?;
        self.inner.share_prefix(from, n)
    }
    fn note(&self, note: &CacheNote) {
        if let (
            Some(host),
            CacheNote::Room {
                slot, to, saves, ..
            },
        ) = (&self.host, note)
        {
            relock(&host.saw).rooms.push((*slot, *to, *saves));
        }
        self.inner.note(note);
    }
    fn prompt_quantum(&self) -> Option<NonZeroUsize> {
        self.inner.prompt_quantum()
    }
    fn prompt_passes(&self) -> Option<NonZeroUsize> {
        self.inner.prompt_passes()
    }
    fn prompt_part(
        &mut self,
        call: Range<usize>,
        at: usize,
        marks: &[usize],
    ) -> Result<usize, EngineError> {
        self.inner.prompt_part(call, at, marks)
    }
}

/// How a request ended, and the ids it generated.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Ended {
    Whole(Vec<u32>),
    /// Refused for its slot's growth.
    Full(usize),
}

/// A request of `ids`, greedy or drawing with a seed of its own, started as the loop starts it.
pub(super) fn start(
    w: &mut Worker,
    ids: &[u32],
    sampled: bool,
) -> (usize, mpsc::Receiver<(usize, Msg)>, bool) {
    let (mut sub, rx) = submit(i64::try_from(ANSWER).expect("a count"));
    if sampled {
        sub.p.sampling = SamplingParams {
            // Every id near as likely as the echo's: the draws are the sampler's own.
            temperature: 1_000.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 7 + u64::from(ids[0]),
            ..SamplingParams::default()
        };
        sub.sampler = sampler_of(&sampling::reference_factory(), &sub.p).expect("a sampler");
    }
    let (slot, held, sub) = admitted(w, ids, sub);
    let ran = w.start(slot, &held, sub);
    (slot, rx, ran.unwrap_or_else(|_| panic!("the server ended")))
}

/// `ids` queued and given its slot.
pub(super) fn admitted(w: &mut Worker, ids: &[u32], sub: Submit) -> (usize, Held, Submit) {
    relock(&w.sh.board)
        .enqueue(Held::from(ids.to_vec()), sub)
        .unwrap_or_else(|_| panic!("the queue refused"));
    let on = w.turns.as_ref().map(|t| t.on);
    let mut got = relock(&w.sh.board).admit(|i| w.slot.held_of(i), on);
    assert_eq!(got.len(), 1, "one request was admitted");
    got.remove(0)
}

/// The end the client of `rx` read, `None` while its request runs.
pub(super) fn ended(rx: &mpsc::Receiver<(usize, Msg)>) -> Option<Ended> {
    rx.try_iter().find_map(|(_, m)| match m {
        Msg::Done(Ok(o)) => Some(Ended::Whole(o.tokens)),
        Msg::Done(Err(GenError::Full(f))) => Some(Ended::Full(f.slot)),
        Msg::Done(Err(e)) => panic!("{e}"),
        _ => None,
    })
}

/// The three requests side by side to their ends, `sampled[i]` of them drawing, over `pool` positions; what
/// the engine did.
fn three(engine: Box<dyn Engine>, sampled: [bool; 3], pool: usize) -> (Vec<Ended>, Vec<Did>) {
    let (engine, _, log) = Paged::new(engine, pool);
    let mut w = worker_over(Box::new(engine), 3);
    let clients: Vec<_> = (PROMPTS.iter().zip(sampled))
        .map(|(ids, sampled)| {
            let (slot, rx, ran) = start(&mut w, ids, sampled);
            assert!(ran, "slot {slot} runs");
            (slot, ids, rx)
        })
        .collect();
    let mut ends: Vec<Option<Ended>> = vec![None, None, None];
    for _ in 0..4 * ANSWER {
        round(&mut w);
        for ((slot, prompt, rx), end) in clients.iter().zip(&mut ends) {
            let Some(e) = ended(rx) else { continue };
            // What the slot holds when its client reads the end: its prompt and answer, but for a last id
            // nothing was fed after; or nothing.
            let held = &w.slot.held_of(*slot).ids;
            let b = relock(&w.sh.board);
            assert_eq!(b.slots()[*slot].state, Use::Free);
            match &e {
                Ended::Whole(ids) => {
                    let all = [**prompt, ids.as_slice()].concat();
                    assert!(all.starts_with(held), "slot {slot}: {held:?} of {all:?}");
                    assert!(
                        held.len() + 1 >= all.len(),
                        "slot {slot}: {held:?} of {all:?}"
                    );
                }
                Ended::Full(_) => {
                    assert!(held.is_empty(), "slot {slot}: {held:?}");
                    assert_eq!(b.slots()[*slot].view.n_past, 0, "slot {slot}'s view");
                }
            }
            *end = Some(e);
        }
    }
    assert!(w.active.is_empty(), "every request ended");
    assert!(relock(&w.sh.fatal).is_none(), "the server is up");
    let lines = w.sh.notes();
    let refused = ends.iter().filter(|e| matches!(e, Some(Ended::Full(_))));
    let said = lines.iter().filter(|l| l.contains("has no memory to grow"));
    assert_eq!(said.count(), refused.count(), "{lines:#?}");
    let ends = ends.into_iter().map(|e| e.expect("an end")).collect();
    let log = relock(&log).clone();
    (ends, log)
}

/// A round of several slots, steps, greedy passes, sampled passes or steps beside passes, that the pool has no
/// room for ends the one request the engine names. Its slot is emptied before the engine is called again, and
/// the two others end with the tokens of a run nothing was refused in.
///
/// Mutants: the refusal fatal ([`crate::Engine::refused_growth`] not asked: the server ends); the refused
/// slot not emptied (the next round is refused again, a second request ends); a refused round that keeps its
/// rows' ids ([`crate::genloop::Slot::unran`] doing nothing: the held counts are short), that drops their
/// needs ([`super::Active::need`] not put back: the pump asks past a call that never ran), or that leaves a
/// sampled row's pick lent ([`crate::genloop::Gen::not_passed`] doing nothing: other draws).
#[test]
fn a_refused_growth_ends_its_request_alone_and_the_round_goes_on() {
    type Make = fn() -> Box<dyn Engine>;
    let mut gave = 0;
    let steps: Make = || Box::new(MockEngine::new(4096).with_slots(3));
    let passes: Make = || Box::new(DraftMock::new(4096).with_slots(3));
    let greedy: Make = || Box::new(DraftMock::new(4096).with_slots(3).without_sampled());
    // The rows of the calls that ended a request over the pools below: a round's steps are a call before its
    // passes', so beside passes a refusal is met before anything of the round ran and after its steps did. A
    // drawing request keeps fewer ids a pass, so the greedy one beside two of them may have ended: its slot
    // then gives its memory up and no request ends.
    for (what, make, sampled, refused) in [
        ("steps", steps, [false; 3], &[3][..]),
        ("sampled steps", steps, [true; 3], &[3]),
        ("passes", passes, [false; 3], &[3]),
        ("sampled passes", passes, [true; 3], &[3]),
        ("passes of both", passes, [true, false, true], &[3]),
        (
            "a step beside passes",
            greedy,
            [true, false, false],
            &[1, 2],
        ),
        ("steps beside a pass", greedy, [true, false, true], &[1, 2]),
    ] {
        let (free, ran) = three(make(), sampled, usize::MAX);
        assert!(!ran.iter().any(|d| matches!(d, Did::Refused(..))));
        for e in &free {
            let whole = matches!(e, Ended::Whole(ids) if ids.len() == ANSWER);
            assert!(whole, "{what}: {e:?}");
        }
        // Room for two answers whole and the rows of their last passes, and for ever more of the third.
        let two = PROMPTS[1].len() + PROMPTS[2].len() + 2 * (ANSWER + 2);
        let mut widths = std::collections::BTreeSet::new();
        for pool in two..two + ANSWER / 2 {
            let (ends, did) = three(make(), sampled, pool);
            let full: Vec<usize> = (ends.iter())
                .filter_map(|e| match e {
                    Ended::Full(slot) => Some(*slot),
                    Ended::Whole(_) => None,
                })
                .collect();
            for (end, free) in ends.iter().zip(&free) {
                if matches!(end, Ended::Whole(_)) {
                    assert_eq!(end, free, "{what}, {pool}: beside a refused slot");
                }
            }
            // What followed each refusal before any call ran: the memory of the slot refused, whose request
            // ended, or of one that ran nothing.
            let mut short = Vec::new();
            for (at, d) in did.iter().enumerate() {
                let Did::Refused(rows, slot) = d else {
                    continue;
                };
                let Some(Did::Reset(back)) = did.get(at + 1) else {
                    panic!("{what}, {pool}: no memory back first: {:?}", &did[at..]);
                };
                if back == slot {
                    short.push(*slot);
                    widths.insert(rows.len());
                } else {
                    assert!(!rows.contains(back), "{what}, {pool}: slot {back} ran");
                    gave += 1;
                }
            }
            assert_eq!(short, full, "{what}, {pool}: the requests that ended");
            assert!(full.len() <= 1, "{what}, {pool}: {ends:?}");
        }
        let widths: Vec<usize> = widths.into_iter().collect();
        assert_eq!(widths, refused, "{what}: the rows of the refused calls");
    }
    assert!(gave > 0, "no slot whose request had ended gave its memory");
}

/// A worker over a [`Paged`] `engine` of its slots with room for `pool` positions, that room and what it did.
fn paged(engine: Box<dyn Engine>, pool: usize) -> (Worker, Arc<AtomicUsize>, Arc<Mutex<Vec<Did>>>) {
    let slots = engine.slots();
    let (engine, pool, log) = Paged::new(engine, pool);
    (worker_over(Box::new(engine), slots), pool, log)
}

/// Rounds until nothing runs, and the end `rx`'s client read.
pub(super) fn run_out(w: &mut Worker, rx: &mpsc::Receiver<(usize, Msg)>) -> Ended {
    while !w.active.is_empty() || !w.prompting.is_empty() {
        round(w);
    }
    assert!(relock(&w.sh.fatal).is_none(), "the server is up");
    ended(rx).expect("an end")
}

/// A greedy request of `ids` run to its end: its slot, and the end its client read.
pub(super) fn ran_on(w: &mut Worker, ids: &[u32]) -> (usize, Ended) {
    let (slot, rx, _) = start(w, ids, false);
    (slot, run_out(w, &rx))
}

/// `n` ids, `seed` the first, that come round every 20: past those the mock's echo does not end by itself.
pub(super) fn prompt(n: usize, seed: usize) -> Vec<u32> {
    (0..n).map(|i| 97 + ((seed + i) % 20) as u32).collect()
}

/// What a request that goes on from `ids` starts from, in positions.
pub(super) fn kept_of(w: &mut Worker, ids: &[u32]) -> usize {
    let (sub, _rx) = submit(1);
    let (slot, held, sub) = admitted(w, &[ids, &prompt(3, 1)].concat(), sub);
    assert!(w.start(slot, &held, sub).is_ok_and(|ran| ran));
    let kept = w.active.last().expect("it runs").job.timings().cache_n;
    while !w.active.is_empty() {
        round(w);
    }
    kept
}

/// The slots reset since the log was last read, in order.
pub(super) fn resets(log: &Mutex<Vec<Did>>) -> Vec<usize> {
    (std::mem::take(&mut *relock(log)).iter())
        .filter_map(|d| match d {
            Did::Reset(slot) => Some(*slot),
            _ => None,
        })
        .collect()
}

/// A request that finds no memory while the conversation of another slot has ended takes that slot's memory
/// instead of a 503: a prompt in one go or in parts, a step or a drafted pass, each with the tokens of a run
/// nothing was refused in. The slot is empty after, on the board too, and free for the next request; its
/// conversation is in the prompt cache, and the request that goes on with it starts from there.
///
/// Mutants: `Slot::room_from_idle` answering false (a `Full` end); `Slot::empty_for` without its
/// `save_replaced` (nothing kept of the conversation); [`super::BoardIdle`]'s `give_back` doing nothing (the
/// slot stays held); `Board::put_free` leaving the slot's view.
#[test]
fn a_slot_nothing_runs_on_gives_its_memory_before_a_request_ends() {
    type Make = fn() -> Box<dyn Engine>;
    let whole: Make = || Box::new(MockEngine::new(4096).with_slots(3).with_cache_ram(1 << 30));
    let parts: Make = || {
        Box::new(
            MockEngine::new(4096)
                .with_slots(3)
                .with_cache_ram(1 << 30)
                .with_prompt_quantum(Q),
        )
    };
    let passes: Make = || Box::new(DraftMock::new(4096).with_slots(3));
    let (talk, long) = (prompt(40, 0), prompt(80, 7));
    // Beside the conversation, room short of the long prompt, or of its answer alone.
    for (what, make, room) in [
        ("a prompt", whole, 60),
        ("a prompt in parts", parts, 60),
        ("a step", whole, 90),
        ("a pass", passes, 90),
    ] {
        let (_, free) = ran_on(&mut paged(make(), usize::MAX).0, &long);
        // A prompt runs in parts beside a stream, which holds its own rows.
        let stream = make().prompt_quantum().map(|_| PROMPTS[0]);
        let beside = stream.map_or(0, |ids| ids.len() + ANSWER);
        let (mut w, _, log) = paged(make(), talk.len() + ANSWER + beside + room);
        let (idle, end) = ran_on(&mut w, &talk);
        assert!(matches!(end, Ended::Whole(_)), "{what}");

        let stream = stream.map(|ids| start(&mut w, ids, false));
        relock(&log).clear();
        let (slot, end) = ran_on(&mut w, &long);
        assert_ne!(slot, idle, "{what}");
        assert_eq!(end, free, "{what}: beside a slot nothing runs on");
        if let Some((_, rx, _)) = stream {
            assert!(matches!(ended(&rx), Some(Ended::Whole(ids)) if ids.len() == ANSWER));
        }
        let of: Vec<Did> = (relock(&log).iter())
            .filter(|d| matches!(d, Did::Refused(..)))
            .cloned()
            .collect();
        assert!(
            matches!(&of[..], [Did::Refused(_, s)] if *s == slot),
            "{what}: refused once: {of:?}"
        );
        assert_eq!(w.slot.held_of(idle).len(), 0, "{what}: the slot gave");
        {
            let b = relock(&w.sh.board);
            assert_eq!(b.slots()[idle].state, Use::Free, "{what}");
            assert_eq!(b.slots()[idle].view.n_past, 0, "{what}: its view");
        }
        let kept = kept_of(&mut w, &talk);
        let cached = make().cache_ram() > 0;
        assert_eq!(kept >= talk.len(), cached, "{what}: {kept} kept");
    }
}

/// A refused request asked again once the others have ended is served, whatever their slots kept: the refusal
/// said so. Asked again while they still run it is refused again. Mutant: `Slot::room_from_idle` answering
/// false (the second answer is the first).
#[test]
fn a_refused_request_asked_again_after_the_others_is_served() {
    let engine = MockEngine::new(4096).with_slots(3);
    let long = prompt(80, 7);
    // Room for the request alone.
    let (mut w, ..) = paged(Box::new(engine), long.len() + ANSWER);
    let others: Vec<_> = (PROMPTS[..2].iter())
        .map(|ids| start(&mut w, ids, false))
        .collect();
    (0..ANSWER / 2).for_each(|_| round(&mut w));
    for _ in 0..2 {
        let (slot, rx, ran) = start(&mut w, &long, false);
        assert!(!ran, "the others run");
        assert_eq!(ended(&rx), Some(Ended::Full(slot)));
        round(&mut w);
    }
    for (_, rx, _) in &others {
        assert!(matches!(run_out(&mut w, rx), Ended::Whole(_)));
    }
    assert!((0..3).any(|i| !w.slot.held_of(i).is_empty()), "they keep");
    let (_, end) = ran_on(&mut w, &long);
    assert!(
        matches!(&end, Ended::Whole(ids) if ids.len() == ANSWER),
        "{end:?}"
    );
}

/// Of the slots nothing runs on, one that holds no conversation gives first, then the one left longest ago,
/// and no more of them than the call needs. One an action holds is left alone, and one with nothing to give
/// keeps its conversation.
///
/// Mutants: the order of [`crate::sched::Board::longest_free`] turned round; `Slot::empty_enough` without its
/// sort by what a slot holds; `Board::take_free` and `longest_free` both blind to the slot's state.
#[test]
fn the_slot_left_longest_ago_gives_first() {
    let engine = || Box::new(MockEngine::new(4096).with_slots(5));
    let talks: Vec<Vec<u32>> = (0..4).map(|i| prompt(30, 4 * i)).collect();
    let each = 30 + ANSWER;
    // Room for the four conversations and a prompt of `long` less `short` positions.
    let full = |short: usize, long: &[u32]| {
        let (mut w, pool, log) = paged(engine(), usize::MAX);
        let slots: Vec<usize> = talks.iter().map(|t| ran_on(&mut w, t).0).collect();
        assert_eq!(slots, [0, 1, 2, 3]);
        // The last id of an answer is never fed.
        pool.store(4 * (each - 1) + long.len() + ANSWER - 1 - short, SeqCst);
        resets(&log);
        (w, log)
    };
    let long = prompt(25, 9);
    let gave = |w: &mut Worker, log: &Mutex<Vec<Did>>| {
        let (slot, end) = ran_on(w, &long);
        assert!(matches!(end, Ended::Whole(_)), "{end:?}");
        assert_eq!(slot, 4, "the slot never used");
        let mut of = resets(log);
        assert_eq!(of.remove(0), slot, "the request's own start");
        of
    };
    let (mut w, log) = full(1, &long);
    assert_eq!(gave(&mut w, &log), [0], "the oldest alone");

    let (mut w, log) = full(each + 1, &long);
    assert_eq!(gave(&mut w, &log), [0, 1], "the next, for what is short");

    // Slot 2's conversation is dropped: its memory stays with the slot.
    let (mut w, log) = full(1, &long);
    w.slot.select(2).expect("a slot");
    w.slot.erase().expect("the reset");
    resets(&log);
    assert_eq!(gave(&mut w, &log), [2], "a slot that holds nothing first");
    let all: Vec<usize> = (0..4).map(|i| w.slot.held_of(i).len()).collect();
    assert_eq!(all, [each - 1, each - 1, 0, each - 1]);

    let (mut w, log) = full(1, &long);
    let action = Action::new(Box::new(|_: &mut Slot| unreachable!("it waits")), false);
    let held = relock(&w.sh.board).reserve(Reserve::One(0), action);
    assert!(held.is_ok(), "an action takes slot 0");
    assert_eq!(gave(&mut w, &log), [1], "not the slot an action holds");
    assert_eq!(w.slot.held_of(0).len(), each - 1);
    assert_eq!(relock(&w.sh.board).slots()[0].state, Use::Held);

    // The engine keeps for every slot as much as the first conversation took.
    let (mut engine, pool, _) = Paged::new(engine(), usize::MAX);
    engine.floor = each;
    let mut w = worker_over(Box::new(engine), 5);
    ran_on(&mut w, &talks[0]);
    pool.store(each + long.len() + 2, SeqCst);
    let (slot, end) = ran_on(&mut w, &long);
    assert_eq!(end, Ended::Full(slot), "none has anything to give");
    assert_eq!(w.slot.held_of(0).len(), each - 1, "it keeps its own");
}

/// What each slot of `w` holds, in positions, and what the board says of it.
pub(super) fn holds(w: &Worker) -> Vec<(usize, usize)> {
    let b = relock(&w.sh.board);
    (0..b.slots().len())
        .map(|i| (w.slot.held_of(i).len(), b.slots()[i].view.n_past))
        .collect()
}

/// A request that the memory of every idle slot together does not hold ends with each idle conversation as it
/// was, with the prompt cache on or off, asked twice, its prompt in one go or in parts: a part the idle slots
/// could hold is refused for the parts after it. The next turn of each starts where it left off.
///
/// Mutants: `Slot::enough_of` without its first question (every slot emptied, nothing kept with the cache
/// off); `Gen::prompt_call` asking for its part alone (emptied a part at a time).
#[test]
fn a_request_that_never_fits_leaves_every_conversation() {
    let talks: Vec<Vec<u32>> = (0..3).map(|i| prompt(30, 4 * i)).collect();
    let long = prompt(400, 7);
    let mock = || MockEngine::new(4096).with_slots(5);
    for (what, engine, parts) in [
        ("cache off", mock(), false),
        ("cache on", mock().with_cache_ram(1 << 30), false),
        ("in parts", mock().with_prompt_quantum(40), true),
        ("in passes", mock().with_prompt_passes(40), true),
    ] {
        // Room for the conversations, the stream, and some of the long prompt's parts.
        let (mut w, ..) = paged(Box::new(engine), 300);
        for t in &talks {
            assert!(matches!(ran_on(&mut w, t).1, Ended::Whole(_)), "{what}");
        }
        let stream = parts.then(|| start(&mut w, PROMPTS[0], false));
        let before = holds(&w);
        for _ in 0..2 {
            let (slot, rx, ran) = start(&mut w, &long, false);
            assert_eq!(ran, parts, "{what}");
            while !w.prompting.is_empty() {
                round(&mut w);
            }
            assert_eq!(ended(&rx), Some(Ended::Full(slot)), "{what}");
            assert_eq!(holds(&w)[..3], before[..3], "{what}");
        }
        if let Some((_, rx, _)) = stream {
            assert!(matches!(run_out(&mut w, &rx), Ended::Whole(_)), "{what}");
        }
        for t in &talks {
            assert_eq!(kept_of(&mut w, t), t.len(), "{what}");
        }
    }
}

/// Of idle slots that cover a call only with the large one among them, the small ones keep their
/// conversations, whoever was left longest ago. Mutant: `Slot::enough_of` returning every slot that covers it.
#[test]
fn a_slot_the_call_does_not_need_keeps_its_conversation() {
    let (large, long) = (prompt(100, 4), prompt(80, 9));
    let (mut w, pool, log) = paged(Box::new(MockEngine::new(4096).with_slots(4)), usize::MAX);
    for t in [&prompt(10, 0), &large, &prompt(10, 14)] {
        ran_on(&mut w, t);
    }
    let before = holds(&w);
    pool.store(before.iter().map(|h| h.0).sum::<usize>() + ANSWER, SeqCst);
    resets(&log);
    let (slot, end) = ran_on(&mut w, &long);
    assert!(matches!(end, Ended::Whole(_)), "{end:?}");
    assert_eq!(resets(&log), [slot, 1], "the large one alone");
    assert_eq!((holds(&w)[0], holds(&w)[2]), (before[0], before[2]));
}

/// A cached conversation that the engine has no memory to put back now stays in the cache: the request that
/// goes on with it ends for want of memory, asked again and again, and once there is room the next one starts
/// from it. Mutant: `Slot::refuse_state` dropping an unnamed state for any refusal (nothing kept).
#[test]
fn a_cached_conversation_outlives_a_full_card() {
    let mock = MockEngine::new(4096).with_slots(3).with_cache_ram(1 << 30);
    let (mut w, pool, log) = paged(Box::new(mock), usize::MAX);
    let talk = prompt(60, 0);
    let (first, _) = ran_on(&mut w, &talk);
    w.slot
        .empty_for(first, first, None)
        .expect("into the cache");
    let next = [talk.as_slice(), &prompt(3, 1)].concat();
    let (_, other, _) = start(&mut w, PROMPTS[0], false);
    pool.store(PROMPTS[0].len() + ANSWER + 20, SeqCst);
    for _ in 0..2 {
        relock(&log).clear();
        let (slot, rx, ran) = start(&mut w, &next, false);
        assert!(!ran, "the other runs");
        assert_eq!(ended(&rx), Some(Ended::Full(slot)));
        let refused = |d: &&Did| matches!(d, Did::Refused(..));
        let refused = relock(&log).iter().filter(refused).count();
        assert_eq!(refused, 2, "the state once, the whole prompt once");
    }
    assert!(matches!(run_out(&mut w, &other), Ended::Whole(_)));
    pool.store(usize::MAX, SeqCst);
    assert_eq!(kept_of(&mut w, &talk), talk.len());
}

/// A call refused after part of the slot's rows ran is not made again, whatever another slot could give: the
/// rows would run twice. Its request ends. Mutant: `Slot::call` retrying whatever [`RefusedGrowth::unrun`]
/// says (the prompt's rows fed again: an answer).
#[test]
fn a_call_part_of_which_ran_is_not_made_again() {
    let talk = prompt(40, 0);
    let long = prompt(80, 7);
    let engine = MockEngine::new(4096).with_slots(2);
    let (mut engine, _, _) = Paged::new(Box::new(engine), talk.len() + ANSWER + long.len() - 2);
    engine.in_two = true;
    let mut w = worker_over(Box::new(engine), 2);
    let (idle, end) = ran_on(&mut w, &talk);
    assert!(matches!(end, Ended::Whole(_)));
    let (slot, end) = ran_on(&mut w, &long);
    assert_eq!(end, Ended::Full(slot));
    assert_ne!(w.slot.held_of(idle).len(), 0, "nothing was asked of it");
}

/// A refused call is made again at most once for every slot, on an engine whose slots say they gave and whose
/// passes say they went plain while nothing was freed: the request ends with its `Full`. So does a state put
/// back. Mutants: `Slot::empty_enough` asking slots `emptied` holds, and `Slot::call` a pass it made plain (each: 33
/// refusals in a row).
#[test]
fn a_refused_call_is_made_again_a_bounded_number_of_times() {
    for (what, engine, calls) in [
        (
            "a step",
            Box::new(MockEngine::new(4096).with_slots(4)) as Box<dyn Engine>,
            1 + 3,
        ),
        (
            "a pass",
            Box::new(DraftMock::new(4096).with_slots(4)),
            1 + 3 + 1,
        ),
    ] {
        let (mut engine, _, log) = Paged::new(engine, PROMPTS[0].len());
        engine.lies = true;
        let mut w = worker_over(Box::new(engine), 4);
        let (slot, end) = ran_on(&mut w, PROMPTS[0]);
        assert_eq!(end, Ended::Full(slot), "{what}");
        let refused = |d: &&Did| matches!(d, Did::Refused(..));
        assert_eq!(relock(&log).iter().filter(refused).count(), calls, "{what}");
    }

    let mock = MockEngine::new(4096).with_slots(4).with_cache_ram(1 << 30);
    let (mut engine, pool, log) = Paged::new(Box::new(mock), usize::MAX);
    engine.lies = true;
    let mut w = worker_over(Box::new(engine), 4);
    let talk = prompt(60, 0);
    let (first, _) = ran_on(&mut w, &talk);
    w.slot
        .empty_for(first, first, None)
        .expect("into the cache");
    pool.store(40, SeqCst);
    relock(&log).clear();
    let (_, end) = ran_on(&mut w, &[talk.as_slice(), &prompt(3, 1)].concat());
    assert!(matches!(end, Ended::Full(_)), "{end:?}");
    // The state with the three other slots, then the prompt from its start with them.
    let refused = |d: &&Did| matches!(d, Did::Refused(..));
    assert_eq!(relock(&log).iter().filter(refused).count(), 2 * (1 + 3));
}

/// A cached conversation, or the prefix another slot holds, that the engine has no memory to put back is put
/// back once a slot nothing runs on gave some, and the request keeps what it would have kept. Mutant:
/// `Slot::put_state` without its loop (the request reads its whole prompt: nothing kept).
#[test]
fn a_state_put_back_takes_an_idle_slots_memory() {
    let talk = prompt(60, 0);
    for share in [false, true] {
        let mock = MockEngine::new(4096).with_slots(3);
        let mock = if share {
            mock.with_shares()
        } else {
            mock.with_cache_ram(1 << 30)
        };
        let (mut w, pool, log) = paged(Box::new(mock), usize::MAX);
        // The conversation runs on in its slot, or gave its memory to the next and is in the cache alone.
        let running = share.then(|| start(&mut w, &talk, false));
        if !share {
            ran_on(&mut w, &talk);
            pool.store(talk.len() + ANSWER + 20, SeqCst);
        }
        let (sub, _rx) = submit(4);
        let (other, held, sub) = admitted(&mut w, &prompt(60, 10), sub);
        assert!(w.start(other, &held, sub).is_ok_and(|ran| ran));
        while relock(&w.sh.board).slots()[other].state != Use::Free {
            round(&mut w);
        }
        let backed = 64 + if share { talk.len() + 8 } else { 0 };
        pool.store(backed + 50, SeqCst);
        resets(&log);
        let kept = kept_of(&mut w, &talk);
        assert_eq!(kept, talk.len(), "share {share}");
        let of = resets(&log);
        assert!(of.contains(&other), "share {share}: {of:?}");
        if let Some((_, rx, _)) = running {
            assert!(matches!(ended(&rx), Some(Ended::Whole(_))), "it went on");
        }
    }
}

/// A drafted pass with memory for its first row alone runs that row when no slot has any to give: the request
/// goes on without its draft to the end it has with memory to spare, and the slot drafts again after its
/// reset. Mutant: `Slot::call` never asking [`Engine::plain_passes`] (a `Full` end a pass early).
#[test]
fn a_pass_with_room_for_one_row_runs_without_its_draft() {
    for sampled in [false, true] {
        let run = |pool: usize, plain: bool| {
            let engine = DraftMock::new(4096).with_slots(2);
            let (mut engine, _, _) = Paged::new(Box::new(engine), pool);
            engine.plain = plain.then(|| vec![false; 2]);
            let mut w = worker_over(Box::new(engine), 2);
            let (_, rx, _) = start(&mut w, PROMPTS[0], sampled);
            run_out(&mut w, &rx)
        };
        // Every row the answer feeds, and none of the window past its end.
        let just = PROMPTS[0].len() + ANSWER - 1;
        let free = run(usize::MAX, true);
        assert!(matches!(&free, Ended::Whole(ids) if ids.len() == ANSWER));
        assert_eq!(run(just, true), free, "sampled {sampled}");
        assert_eq!(run(just, false), Ended::Full(0), "sampled {sampled}");
        assert_eq!(run(just - 1, true), Ended::Full(0), "sampled {sampled}");
    }
}

/// The `i`-th prompt of [`held::engine`] with one of its [`held::requests`], started as the loop starts it.
fn start_held(w: &mut Worker, i: u8, p: &GenParams) -> (usize, mpsc::Receiver<(usize, Msg)>) {
    let (mut sub, rx) = submit(0);
    (sub.p, sub.sampler) = (p.clone(), held::sampler(p));
    let (slot, ids, sub) = admitted(w, &held::prompt(i), sub);
    assert!(w.start(slot, &ids, sub).is_ok_and(|ran| ran), "it runs");
    (slot, rx)
}

/// A worker of `slots` slots over a [`Paged`] [`held::engine`] on the arm `jump` names, its room and what it
/// did.
fn held_over(
    drafts: Drafts,
    slots: usize,
    plain: bool,
    jump: bool,
) -> (Worker, Arc<AtomicUsize>, Arc<Mutex<Vec<Did>>>) {
    let (mut engine, pool, log) = Paged::new(held::engine(drafts, slots), usize::MAX);
    engine.plain = plain.then(|| vec![false; slots]);
    let mut w = worker_over(Box::new(engine), slots);
    w.slot = w.slot.schema_jump(jump);
    (w, pool, log)
}

/// The arms a held call runs on: stepped or drafted, and with the program's runs fed ahead or picked.
fn held_arms() -> impl Iterator<Item = (Drafts, bool)> {
    [Drafts::None, Drafts::Greedy, Drafts::Sampled]
        .into_iter()
        .flat_map(|drafts| [false, true].map(|jump| (drafts, jump)))
}

/// A round refused for one slot's room while each slot has a held call open, its arguments out of the
/// schema's order, ends that slot's request alone. The others' rows are made again and their calls go on as
/// if nothing was refused: the same names, each once, the same values, greedy and sampled.
///
/// Mutant: `Gen::not_passed` doing nothing (the picks lent to the refused round stay out: the other slots'
/// answers end where it was refused).
#[test]
fn a_refused_round_leaves_the_other_slots_held_calls_as_they_were() {
    let (prompt, answer) = (held::prompt(0).len(), held::answer());
    let [greedy, sampled] = held::requests();
    for (drafts, jump) in held_arms() {
        let (mut pools, mut inside) = (0, 0);
        // Room for two answers whole with the rows of a last pass each, and for part of the third's call.
        let two = 2 * (prompt + answer.len() + 3);
        for pool in (two..3 * (prompt + answer.len()) - 12).step_by(7) {
            let what = format!("{drafts:?} jump={jump} pool {pool}");
            let (mut w, room, log) = held_over(drafts, 3, false, jump);
            room.store(pool, SeqCst);
            let clients: Vec<_> = (0..)
                .zip([&greedy, &sampled, &greedy])
                .map(|(i, p)| start_held(&mut w, i, p))
                .collect();
            let mut ends: Vec<Option<Ended>> = vec![None, None, None];
            while !w.active.is_empty() {
                round(&mut w);
                for ((_, rx), end) in clients.iter().zip(&mut ends) {
                    let Some(e) = ended(rx) else { continue };
                    if matches!(e, Ended::Full(_)) {
                        // Where the others' calls stood: the ids their slots hold past the prompt.
                        inside += (w.active.iter())
                            .filter(|a| {
                                let at = w.slot.held_of(a.slot).ids.len() - prompt;
                                held::call_ids().contains(&at)
                            })
                            .count();
                    }
                    *end = Some(e);
                }
            }
            assert!(relock(&w.sh.fatal).is_none(), "{what}: the server is up");
            let whole = |e: &&Option<Ended>| matches!(e, Some(Ended::Whole(ids)) if ids.starts_with(&answer));
            let full = (ends.iter().flatten()).filter(|e| matches!(e, Ended::Full(_)));
            let (whole, full) = (ends.iter().filter(whole).count(), full.count());
            assert_eq!(whole + full, 3, "{what}: {ends:?}");
            assert!(full <= 1, "{what}: {ends:?}");
            let refused = relock(&log).iter().any(|d| matches!(d, Did::Refused(..)));
            assert!(refused || full == 0, "{what}");
            pools += 1;
        }
        // Most refusals found both the others inside their calls, at each of the arms.
        assert!(
            inside > pools,
            "{drafts:?} jump={jump}: {inside} open calls at a refusal in {pools} pools"
        );
    }
}

/// A call refused for room while its request has a held call open is made again once an idle slot gave its
/// memory, wherever in the call that falls, inside a name among them: a step, a drafted pass that draws, and a
/// run the program feeds ahead. The answer is the one a run nothing was refused in gives.
///
/// Mutants: `Slot::call` refusing at once (a `Full` end); `Slot::advance_sampled` keeping the history of a
/// pass that was refused (an empty one lent to the next).
#[test]
fn a_held_call_goes_on_after_an_idle_slot_gave_its_memory() {
    let (prompt, answer) = (held::prompt(0).len(), held::answer());
    // A pass asks for this many rows past the one it feeds.
    let past = 3;
    let requests = held::requests();
    for (drafts, jump) in held_arms() {
        for (p, sampled) in requests.iter().zip([false, true]) {
            for at in held::call_ids().step_by(7) {
                let what = format!("{drafts:?} jump={jump} sampled={sampled} at {at}");
                let (mut w, room, log) = held_over(drafts, 2, false, jump);
                let (idle, rx) = start_held(&mut w, 0, &requests[0]);
                assert!(matches!(run_out(&mut w, &rx), Ended::Whole(_)), "{what}");
                // What the first request left on its slot, at most, and the second's up to `at`.
                room.store(prompt + answer.len() + past + prompt + at, SeqCst);
                let (slot, rx) = start_held(&mut w, 1, p);
                assert_ne!(slot, idle, "{what}");
                relock(&log).clear();
                match run_out(&mut w, &rx) {
                    Ended::Whole(ids) => assert_eq!(ids[..answer.len()], answer, "{what}"),
                    e @ Ended::Full(_) => panic!("{what}: {e:?}"),
                }
                let did = relock(&log).clone();
                let gave: Vec<&Did> = (did.iter())
                    .filter(|d| matches!(d, Did::Refused(..) | Did::Reset(_)))
                    .collect();
                if at + 2 * past < answer.len() {
                    let refused = Did::Refused(vec![slot], slot);
                    assert_eq!(gave, [&refused, &Did::Reset(idle)], "{what}");
                }
            }
        }
    }
}

/// A drafted pass inside a held call with room for its first row alone runs that row, its id the program's
/// pick as in a pass: the call ends as it ends with room to spare. Mutant: `Slot::call` never asking
/// [`Engine::plain_passes`] (a `Full` end).
#[test]
fn a_held_call_ends_without_its_draft_where_one_row_fits() {
    let (prompt, answer) = (held::prompt(0).len(), held::answer());
    for (p, sampled) in held::requests().iter().zip([false, true]) {
        for (pool, plain, whole) in [
            // Every row the answer feeds, and none of a window past its end.
            (prompt + answer.len(), true, true),
            (prompt + answer.len(), false, false),
            (prompt + answer.len() - 1, true, false),
        ] {
            let what = format!("sampled={sampled} pool={pool} plain={plain}");
            let (mut w, room, _) = held_over(Drafts::Sampled, 1, plain, false);
            room.store(pool, SeqCst);
            let (_, rx) = start_held(&mut w, 0, p);
            match run_out(&mut w, &rx) {
                Ended::Whole(ids) if whole => assert_eq!(ids[..answer.len()], answer, "{what}"),
                Ended::Full(0) if !whole => {}
                e => panic!("{what}: {e:?}"),
            }
        }
    }
}

/// A prompt the pool has no room for ends its request, by name and with its slot emptied, whether it runs in
/// one go or in parts beside a slot that generates, which goes on to its own end; the slot serves the next
/// prompt that fits. Mutants: [`Worker::end_request`] leaving the slot's memory with it (no reset); the
/// refusal fatal.
#[test]
fn a_prompt_with_no_memory_ends_alone() {
    let long: Vec<u32> = (0..80).map(|i| 97 + i % 20).collect();
    let short = PROMPTS[1];
    let engines = [
        MockEngine::new(4096).with_slots(2),
        MockEngine::new(4096).with_slots(2).with_prompt_quantum(Q),
        MockEngine::new(4096).with_slots(2).with_prompt_passes(Q),
    ];
    for (i, engine) in engines.into_iter().enumerate() {
        // The stream's rows and the short prompt's, both to their ends.
        let pool = PROMPTS[0].len() + short.len() + 2 * ANSWER;
        let (engine, _, log) = Paged::new(Box::new(engine), pool);
        let mut w = worker_over(Box::new(engine), 2);
        let (stream, tokens, ran) = start(&mut w, PROMPTS[0], false);
        assert!(ran);
        // In parts, some of the prompt ran and holds memory when the next part is refused.
        let (slot, refused, ran) = start(&mut w, &long, false);
        assert_eq!(ran, i > 0, "one call is refused at the start, parts later");
        let mut parts = 0;
        while !w.prompting.is_empty() {
            round(&mut w);
            parts += 1;
        }
        assert!(i == 0 || parts > 1, "the prompt ran in parts: {parts}");
        assert_eq!(ended(&refused), Some(Ended::Full(slot)));
        assert_eq!(w.slot.held_of(slot).len(), 0);
        assert_eq!(relock(&w.sh.board).slots()[slot].view.n_past, 0);
        // The slot's memory is back at once, by one reset: the stream's slot has none.
        let after: Vec<Did> = {
            let log = relock(&log);
            let at = (log.iter()).rposition(|d| matches!(d, Did::Refused(..)));
            let after = log[at.expect("a refusal")..].iter();
            after
                .filter(|d| matches!(d, Did::Reset(_)))
                .cloned()
                .collect()
        };
        assert_eq!(after, [Did::Reset(slot)], "beside slot {stream}");

        let (again, fits, ran) = start(&mut w, short, false);
        assert_eq!((again, ran), (slot, true), "the slot serves on");
        while !w.active.is_empty() || !w.prompting.is_empty() {
            round(&mut w);
        }
        for rx in [&tokens, &fits] {
            assert!(matches!(ended(rx), Some(Ended::Whole(ids)) if ids.len() == ANSWER));
        }
        assert!(relock(&w.sh.fatal).is_none());
    }
}

/// Slots that take one engine in turns, their ids parked: the running request's refused step ends that
/// request, and so does the feeding again of a parked one's ids that finds no room, each naming its own slot
/// though the engine under them has one. The other request goes on. Mutants:
/// [`SwapEngine`]'s `refused_growth` handing on the engine's own slot (slot 1's refusal is slot 0's, which the
/// call did not run: fatal); the ids fed again failing the server ([`Worker::switch`]).
#[test]
fn a_turn_with_no_memory_ends_its_own_request() {
    for refeed in [false, true] {
        let (engine, pool, _) = Paged::new(Box::new(MockEngine::new(4096)), usize::MAX);
        let swap = SwapEngine::new(Box::new(engine), 2, Park::Ids).expect("a swap engine");
        let mut w = worker_over(Box::new(swap), 2);
        w.turns = Some(Turns {
            table: ParkTable::new(Park::Ids, 2),
            on: 0,
            running: None,
            turn_from: 0,
            pending: Vec::new(),
            deferred: Vec::new(),
            stuck: false,
            clock: 0,
            batches: 0,
        });
        let mut clients = Vec::new();
        for ids in &PROMPTS[..2] {
            let (sub, rx) = submit(i64::try_from(ANSWER).expect("a count"));
            let (slot, held, sub) = admitted(&mut w, ids, sub);
            let pending = &mut w.turns.as_mut().expect("turns").pending;
            pending.push(Pending {
                slot,
                held,
                sub,
                batch: 0,
            });
            assert!(w.begin().is_ok());
            assert!(w.step_running().is_ok());
            clients.push((slot, rx));
        }
        let [(first, a), (second, b)] = &clients[..] else {
            unreachable!("two requests");
        };
        assert_eq!((*first, *second), (0, 1));
        let (gone, gone_rx, stays, stays_rx) = if refeed {
            (*first, a, *second, b)
        } else {
            (*second, b, *first, a)
        };
        pool.store(PROMPTS[0].len(), SeqCst);
        if refeed {
            assert!(w.rotate(gone).is_ok(), "the server is up");
        } else {
            assert!(w.step_running().is_ok(), "the server is up");
        }
        assert_eq!(ended(gone_rx), Some(Ended::Full(gone)), "refeed {refeed}");
        assert_eq!(w.t().running, None);
        assert_eq!(w.slot.held_of(gone).len(), 0);

        pool.store(usize::MAX, SeqCst);
        assert!(w.rotate(stays).is_ok());
        for _ in 0..2 * ANSWER {
            assert!(w.step_running().is_ok());
        }
        assert!(
            matches!(ended(stays_rx), Some(Ended::Whole(ids)) if ids.len() == ANSWER),
            "refeed {refeed}: the other request ran to its end"
        );
        assert!(relock(&w.sh.fatal).is_none());
    }
}

/// An engine that names a slot its call did not run has lost count of its slots: the server ends, with both
/// named, and no request is ended for another's memory. Mutant: the slot taken as named.
#[test]
fn a_refusal_for_a_slot_the_call_did_not_run_is_fatal() {
    /// Slot 0's steps are refused in slot 1's name.
    struct Astray(MockEngine);
    impl Engine for Astray {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.0.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.0.prefill(ids)
        }
        fn next(&mut self, _: u32, _: Option<&mut [f32]>) -> Result<u32, EngineError> {
            Err(EngineError("no page".to_owned()))
        }
        fn refused_growth(&mut self) -> Option<RefusedGrowth> {
            Some(RefusedGrowth {
                slot: 1,
                unrun: true,
            })
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.0.reset()
        }
        fn ctx_max(&self) -> usize {
            self.0.ctx_max()
        }
        fn describe(&self) -> String {
            self.0.describe()
        }
    }
    let mut slot = crate::genloop::Slot::new(Box::new(Astray(MockEngine::new(64))));
    let e = slot.next(1, None).expect_err("refused");
    let GenError::Engine(e) = GenError::from(e) else {
        panic!("a request was ended for it");
    };
    assert_eq!(
        e.0,
        "a call of slots [0] was refused for the growth of slot 1: no page"
    );
}
