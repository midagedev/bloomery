//! Slots that take one engine in turns: [`SwapEngine`] serves N logical slots
//! over an engine that holds one sequence, and the engine thread
//! ([`crate::worker`]) moves a slot's state aside when another slot takes the
//! engine.
//!
//! The rules the engine thread runs for such an engine:
//!
//! - Requests that take slots together start shortest prompt first, each
//!   after the one before at its turn boundary (or its end).
//! - A request that takes a slot while one other request decodes preempts it
//!   at the next step: the running request's state goes into the parked table
//!   ([`ParkTable`], never the prompt cache, whose eviction is silent), and the
//!   newcomer's prompt runs, then it decodes.
//! - With two requests or more live, they take the engine in turns of
//!   [`QUANTUM`] tokens, the one that waited longest next; a new prompt starts
//!   only at the running request's turn boundary, or when it ends.
//! - One request uses the engine at a time, so an engine that drafts keeps
//!   drafting.
//! - [`Park::States`]: a slot's state is the engine's snapshot, and the parked
//!   states' bytes stay under the budget the seat states. A live request's
//!   snapshot that fails or does not fit refuses the newcomer by name (a 503
//!   with `Retry-After`) and the running request goes on; at a turn boundary
//!   the running request keeps the engine until a request ends or starts. A
//!   state that does not resume ends its request with a named error.
//! - [`Park::Ids`], for an engine that cannot snapshot: a parked request keeps
//!   its ids, and its next turn feeds them again (re-prefill) before it steps.
//! - The state of an idle slot (its request finished) is parked when it fits
//!   and is the first to leave when a live one needs room. A state that
//!   leaves goes into the prompt cache as it is (no copy), as does one that
//!   found no room to park (its snapshot already taken); the slot then holds
//!   nothing, and a request on it starts from what the prompt cache holds.
//!   A request that starts on a slot whose idle state is parked takes that
//!   state as its slot's own, without a copy: back into the engine only if it
//!   keeps some of it, into the prompt cache as it is where the cache's rule
//!   saves it. Under [`Park::Ids`] an idle slot's state is not kept.
//! - A slot action waits until no request is live: it would move a running
//!   request's state aside.

use std::io::{Read, Write};
use std::sync::Arc;

use crate::api::ServeError;
use crate::engine::{
    CacheNote, Drafted, Engine, EngineError, EngineProps, RefusedGrowth, ResidencyReset, Sampler,
    Saved, SavedState, SlotRow, StateError, Tokenizer, Waits,
};
use crate::media::{MediaFeed, SharedMediaModel};

/// Tokens a request takes on the engine before the next live request's turn:
/// long enough that a turn's steps outweigh the two state copies that end it
/// while the states are a few thousand positions deep, short enough that a
/// parked stream waits at most a turn per live request for its next token.
pub const QUANTUM: usize = 64;

/// How a [`SwapEngine`] keeps the state of a slot the engine leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Park {
    /// The engine's snapshot ([`Engine::snapshot`]), the parked snapshots'
    /// bytes ([`Saved::n_bytes`]) at most `budget`.
    States { budget: u64 },
    /// The slot's ids alone: its next turn feeds them again.
    Ids,
}

/// N logical slots over an engine of one: every call goes to the inner
/// engine, and [`Engine::select_slot`] only names the slot the server's next
/// per-slot calls act on — the engine thread moves the states
/// ([`Engine::turns`]). It never steps two slots in one call.
pub struct SwapEngine {
    inner: Box<dyn Engine>,
    slots: usize,
    /// The slot the inner engine's calls run for ([`Engine::select_slot`]).
    on: usize,
    /// The reply each slot's request told ([`Engine::will_reply`]), told again
    /// when the inner engine turns to the slot.
    replies: Vec<Option<usize>>,
    park: Park,
}

impl SwapEngine {
    /// `inner`, which serves one slot, as `slots` slots that take it in turns.
    /// Refused by name: no slot, an inner engine of several slots or of its
    /// own turns, and a budget of no bytes.
    pub fn new(inner: Box<dyn Engine>, slots: usize, park: Park) -> Result<SwapEngine, ServeError> {
        let refuse = |why: String| Err(ServeError::Slots(why));
        if slots == 0 {
            return refuse("a swap engine of no slots".to_owned());
        }
        if inner.slots() != 1 || inner.turns().is_some() {
            return refuse(format!(
                "a swap engine takes an engine of one slot; this one serves {} slot(s){}",
                inner.slots(),
                if inner.turns().is_some() {
                    " in turns"
                } else {
                    ""
                }
            ));
        }
        if park == (Park::States { budget: 0 }) {
            return refuse("a park budget of 0 bytes parks no state".to_owned());
        }
        Ok(SwapEngine {
            inner,
            slots,
            on: 0,
            replies: vec![Some(0); slots],
            park,
        })
    }
}

impl Engine for SwapEngine {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        self.inner.tokenizer()
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.inner.prefill(ids)
    }
    fn next(&mut self, last: u32, logits_out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        self.inner.next(last, logits_out)
    }
    fn supports_deferred_logits(&self) -> bool {
        self.inner.supports_deferred_logits()
    }
    fn last_logits(&mut self, out: &mut [f32]) -> Result<(), EngineError> {
        self.inner.last_logits(out)
    }
    fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        self.inner.advance(last, out)
    }
    /// The inner engine's pass for the one sampler it may be asked for here:
    /// this engine declares no sampled drafting ([`Engine::drafts_sampled`]'s
    /// default), only the inner engine's [`Engine::drafts_watched`].
    fn advance_sampled(
        &mut self,
        last: u32,
        history: Vec<u32>,
        sampler: Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
        self.inner
            .advance_sampled(last, history, sampler, best, out)
    }
    fn drafts_watched(&self) -> bool {
        self.inner.drafts_watched()
    }
    fn advance_rows(&self) -> usize {
        self.inner.advance_rows()
    }
    fn steps_answer_tail(&self) -> bool {
        self.inner.steps_answer_tail()
    }
    fn slots(&self) -> usize {
        self.slots
    }
    fn select_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot < self.slots {
            if slot != self.on {
                self.on = slot;
                self.inner.will_reply(self.replies[slot]);
            }
            Ok(())
        } else {
            Err(EngineError(format!(
                "slot {slot}: this swap engine serves {} slots",
                self.slots
            )))
        }
    }
    /// The inner engine's one sequence is the selected slot's.
    fn refused_growth(&mut self) -> Option<RefusedGrowth> {
        let RefusedGrowth { unrun, .. } = self.inner.refused_growth()?;
        Some(RefusedGrowth {
            slot: self.on,
            unrun,
        })
    }
    /// The inner engine's one sequence is its slot 0's.
    fn plain_passes(&mut self, _: usize) -> Result<bool, EngineError> {
        self.inner.plain_passes(0)
    }
    fn step_slots(&mut self, rows: &mut [SlotRow<'_>]) -> Result<(), EngineError> {
        Err(EngineError(format!(
            "a step of {} slots: the slots of a swap engine take it in turns, one a call",
            rows.len()
        )))
    }
    fn turns(&self) -> Option<Park> {
        Some(self.park)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.inner.reset()
    }
    fn will_reply(&mut self, tokens: Option<usize>) {
        self.replies[self.on] = tokens;
        self.inner.will_reply(tokens);
    }
    fn keepable(&self, n: usize) -> usize {
        self.inner.keepable(n)
    }
    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        self.inner.cut(n)
    }
    fn ctx_max(&self) -> usize {
        self.inner.ctx_max()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
    fn props_engine(&self) -> EngineProps {
        self.inner.props_engine()
    }
    fn save_state(&self, out: &mut dyn Write) -> Result<SavedState, StateError> {
        self.inner.save_state(out)
    }
    fn restore_state(&mut self, input: &mut dyn Read) -> Result<SavedState, StateError> {
        self.inner.restore_state(input)
    }
    fn keep_limit(&self, n: usize) -> Option<String> {
        self.inner.keep_limit(n)
    }
    fn keep_past(&self, n: usize) -> Option<usize> {
        self.inner.keep_past(n)
    }
    fn cache_ram(&self) -> u64 {
        self.inner.cache_ram()
    }
    fn residency_reset(&mut self) -> Result<Option<ResidencyReset>, EngineError> {
        self.inner.residency_reset()
    }
    fn gave_back_bytes(&self) -> Option<u64> {
        self.inner.gave_back_bytes()
    }
    fn close(&mut self) -> Result<(), EngineError> {
        self.inner.close()
    }
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        self.inner.snapshot()
    }
    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        self.inner.snapshot_size()
    }
    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        self.inner.resume(state)
    }
    fn prefill_splits(&self, first: usize, end: usize, marks: &[usize]) -> Vec<usize> {
        self.inner.prefill_splits(first, end, marks)
    }
    fn prompt_ends(&mut self, end: usize) -> Result<(), EngineError> {
        self.inner.prompt_ends(end)
    }
    fn least_run(&self) -> usize {
        self.inner.least_run()
    }
    /// The inner engine's call with its marks, images and all: an engine that takes images takes
    /// them behind its turns, and one that takes none refuses the call by name as it does alone.
    fn prefill_marked(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[usize],
    ) -> Result<(), EngineError> {
        self.inner.prefill_marked(ids, media, marks)
    }
    fn prefill_media(&mut self, ids: &[u32], media: &[MediaFeed]) -> Result<(), EngineError> {
        self.inner.prefill_media(ids, media)
    }
    fn media_model(&self) -> Option<SharedMediaModel> {
        self.inner.media_model()
    }
    fn media_refusal(&self) -> Option<String> {
        self.inner.media_refusal()
    }
    /// The inner engine's call, its own last row where it has one.
    fn prefill_next(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[usize],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, EngineError> {
        self.inner.prefill_next(ids, media, marks, logits_out)
    }
    fn draft_off(&self) -> Option<&'static str> {
        self.inner.draft_off()
    }
    fn reads_saved(&self) -> bool {
        self.inner.reads_saved()
    }
    fn read_saved(
        &mut self,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        self.inner.read_saved(state, n_tokens)
    }
    fn note(&self, note: &CacheNote) {
        self.inner.note(note);
    }
    fn waits(&self) -> Waits {
        self.inner.waits()
    }
}

/// What `/slots` shows of a slot of an engine whose slots take turns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Turn {
    /// No request holds it.
    Idle,
    /// Its request is on the engine.
    Running,
    /// Its request is live and its state is parked.
    Parked,
    /// Its request took it and waits for its prompt's turn.
    Queued,
}

impl Turn {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Turn::Idle => "idle",
            Turn::Running => "running",
            Turn::Parked => "parked",
            Turn::Queued => "queued",
        }
    }
}

/// A parked slot.
pub(crate) enum Entry {
    /// The engine's snapshot; `live` while its request runs, else the first
    /// to leave for room. `at` orders the idle ones, oldest first.
    State {
        state: Arc<dyn Saved>,
        live: bool,
        at: u64,
    },
    /// The slot's ids are fed again on its next turn ([`Park::Ids`]).
    Ids,
}

/// The states of the slots the engine left, one entry a slot, and their
/// bytes against the budget.
pub(crate) struct ParkTable {
    park: Park,
    entries: Vec<Option<Entry>>,
    bytes: u64,
    clock: u64,
}

/// An idle state that left the table to make room, and its slot
/// ([`ParkTable::room`]).
pub(crate) type LetGo = (usize, Arc<dyn Saved>);

/// Why a state does not fit the table: its bytes, and those the table holds
/// that no eviction can free.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct NoRoom {
    pub need: u64,
    pub pinned: u64,
    pub budget: u64,
}

impl ParkTable {
    pub(crate) fn new(park: Park, slots: usize) -> ParkTable {
        ParkTable {
            park,
            entries: (0..slots).map(|_| None).collect(),
            bytes: 0,
            clock: 0,
        }
    }

    pub(crate) fn park(&self) -> Park {
        self.park
    }

    /// The state parked for `slot`, shared, when the table holds one (a slot parked as ids alone, or
    /// not parked, has none).
    pub(crate) fn state_of(&self, slot: usize) -> Option<&Arc<dyn Saved>> {
        match self.entries.get(slot)? {
            Some(Entry::State { state, .. }) => Some(state),
            Some(Entry::Ids) | None => None,
        }
    }

    /// Whether `slot` is parked as its ids alone, which are fed again on its next turn and which no file keeps.
    pub(crate) fn ids_only(&self, slot: usize) -> bool {
        matches!(self.entries.get(slot), Some(Some(Entry::Ids)))
    }

    /// The parked states' bytes.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Room for a state of `need` bytes: the idle states not in `keep` leave,
    /// oldest first, until it fits; returns them with their slots, for the
    /// prompt cache to take as they are. When even all of them leaving leaves
    /// no room, none leaves.
    ///
    /// # Panics
    ///
    /// Under [`Park::Ids`], which keeps no state.
    pub(crate) fn room(&mut self, need: u64, keep: &[usize]) -> Result<Vec<LetGo>, NoRoom> {
        let Park::States { budget } = self.park else {
            panic!("room for a state in a table of ids");
        };
        let mut idle: Vec<(u64, usize, u64)> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(slot, e)| match e {
                Some(Entry::State {
                    state,
                    live: false,
                    at,
                }) if !keep.contains(&slot) => Some((*at, slot, state.n_bytes())),
                _ => None,
            })
            .collect();
        let freeable: u64 = idle.iter().map(|&(_, _, b)| b).sum();
        let pinned = self.bytes - freeable;
        if pinned.saturating_add(need) > budget {
            return Err(NoRoom {
                need,
                pinned,
                budget,
            });
        }
        idle.sort_unstable();
        let mut gone = Vec::new();
        for (_, slot, _) in idle {
            if self.bytes.saturating_add(need) <= budget {
                break;
            }
            let Some(Entry::State { state, .. }) = self.take(slot) else {
                unreachable!("slot {slot}'s idle state left the table while it made room");
            };
            gone.push((slot, state));
        }
        Ok(gone)
    }

    /// Parks `entry` for `slot`, which holds none; a state's bytes are counted.
    ///
    /// # Panics
    ///
    /// When `slot` holds an entry already: the engine left a slot twice.
    pub(crate) fn put(&mut self, slot: usize, entry: Entry) {
        assert!(
            self.entries[slot].is_none(),
            "slot {slot} parked twice: the engine left it again before it came back"
        );
        let entry = match entry {
            Entry::State { state, live, .. } => {
                self.bytes += state.n_bytes();
                self.clock += 1;
                Entry::State {
                    state,
                    live,
                    at: self.clock,
                }
            }
            Entry::Ids => Entry::Ids,
        };
        self.entries[slot] = Some(entry);
    }

    /// `slot`'s entry, out of the table.
    pub(crate) fn take(&mut self, slot: usize) -> Option<Entry> {
        let e = self.entries[slot].take();
        if let Some(Entry::State { state, .. }) = &e {
            self.bytes -= state.n_bytes();
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use std::any::Any;

    use super::*;
    use crate::MockEngine;

    /// A saved state of no positions, its bytes the value.
    struct Bytes(u64);

    impl Saved for Bytes {
        fn n_tokens(&self) -> usize {
            0
        }
        fn n_bytes(&self) -> u64 {
            self.0
        }
        fn keepable(&self, _n: usize) -> usize {
            0
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    fn state(bytes: u64, live: bool) -> Entry {
        Entry::State {
            state: Arc::new(Bytes(bytes)),
            live,
            at: 0,
        }
    }

    /// [`ParkTable::room`] with each state that left read as its bytes.
    fn room(t: &mut ParkTable, need: u64, keep: &[usize]) -> Result<Vec<(usize, u64)>, NoRoom> {
        t.room(need, keep)
            .map(|gone| gone.iter().map(|(slot, s)| (*slot, s.n_bytes())).collect())
    }

    #[test]
    fn a_state_past_what_no_eviction_frees_is_refused_and_nothing_leaves() {
        let mut t = ParkTable::new(Park::States { budget: 100 }, 4);
        t.put(0, state(60, true));
        t.put(1, state(30, false));
        assert_eq!(
            room(&mut t, 50, &[]),
            Err(NoRoom {
                need: 50,
                pinned: 60,
                budget: 100
            })
        );
        assert_eq!(t.bytes(), 90, "nothing left for a refusal");
    }

    #[test]
    fn idle_states_leave_oldest_first_and_only_as_needed() {
        let mut t = ParkTable::new(Park::States { budget: 100 }, 4);
        t.put(0, state(30, false));
        t.put(1, state(30, false));
        t.put(2, state(30, true));
        assert_eq!(room(&mut t, 10, &[]), Ok(vec![]));
        assert_eq!(
            room(&mut t, 40, &[]),
            Ok(vec![(0, 30)]),
            "slot 0's state, handed out"
        );
        assert_eq!(t.bytes(), 60);
        assert!(t.take(0).is_none(), "slot 0 left the table");
    }

    #[test]
    fn a_kept_idle_state_does_not_leave() {
        let mut t = ParkTable::new(Park::States { budget: 100 }, 4);
        t.put(0, state(30, false));
        t.put(1, state(30, false));
        t.put(2, state(30, false));
        assert_eq!(room(&mut t, 40, &[0]), Ok(vec![(1, 30)]));
        assert!(t.room(80, &[0]).is_err(), "slot 0 is kept: 30 + 80 > 100");
    }

    /// An image of `len` span positions at index `at` of its call.
    fn feed(at: usize, len: usize) -> crate::media::MediaFeed {
        use crate::media::{ImageKey, MediaFeed};
        MediaFeed {
            at,
            key: ImageKey([1; 32]),
            prepared: Arc::new(vision::Prepared::of_grid(
                len,
                vision::Patches {
                    plan: vision::GridPlan {
                        n_llm_h: 1,
                        n_llm_w: len,
                        best_h: 16,
                        best_w: len * 16,
                    },
                    n_vit_h: 1,
                    n_vit_w: len,
                    patch_len: 1,
                    bf16: vec![0; len],
                },
            )),
        }
    }

    /// An engine of images keeps taking them behind its turns: the swap engine names the inner
    /// engine's image model (the server renders and accepts an image part only where there is one)
    /// and hands an image call to the inner engine whole, marks and feeds as the server gave them,
    /// whichever of the three prompt calls carries it. The Mac seats of Inkling 2 and Qwen4 are
    /// such engines under `--parallel N`. Mutant: a swap engine that leaves `media_model` and
    /// `prefill_media` to the trait's defaults, which name no model and refuse the call.
    #[test]
    fn a_swap_engine_gives_the_inner_engines_images_through() {
        use crate::mock::IMAGE_ID;
        let (mock, log) = MockEngine::new(64).with_media();
        let mut e = SwapEngine::new(Box::new(mock), 2, Park::States { budget: 1 << 20 })
            .expect("one slot inside");
        assert!(e.media_model().is_some(), "the inner engine's image model");
        let ids = [40, 41, IMAGE_ID, IMAGE_ID, IMAGE_ID, 42];
        e.prefill_media(&ids, &[feed(2, 3)]).expect("an image call");
        assert_eq!(log.lock().expect("log").len(), 1, "prefill_media");
        e.reset().expect("reset");
        e.prefill_marked(&ids, &[feed(2, 3)], &[])
            .expect("a marked image call");
        assert_eq!(log.lock().expect("log").len(), 2, "prefill_marked");
        e.reset().expect("reset");
        // The last id is the step's: the call before it carries the image.
        let with_step = [40, 41, IMAGE_ID, IMAGE_ID, IMAGE_ID, 42, 43];
        e.prefill_next(&with_step, &[feed(2, 3)], &[], None)
            .expect("a prompt's last call with an image");
        assert_eq!(log.lock().expect("log").len(), 3, "prefill_next");
        let none = SwapEngine::new(Box::new(MockEngine::new(64)), 2, Park::Ids).expect("one slot");
        assert!(
            none.media_model().is_none(),
            "no image model inside, none out"
        );
    }

    /// The inner engine's words about its draft and its cache files reach the server: a draft that
    /// is off for a stated reason (`/slots` and each request's `timings` say it) and the
    /// byte-checked read of a cache file entry (`POST /cache/load`, a slot restore), and the fewest
    /// ids a cut of its prompt calls keeps. An engine that names none of them keeps the trait's
    /// answers. Where a prompt ends reaches it too, and its refusal comes back. Mutants: the four
    /// left to the defaults, which say the draft proposes, read no cache file entry by bytes and cut
    /// at every message start; [`Engine::prompt_ends`] left to its own, which tells nobody.
    #[test]
    fn a_swap_engine_gives_the_inner_engines_draft_word_and_cache_reads_through() {
        struct Probe(MockEngine);
        impl Engine for Probe {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                self.0.tokenizer()
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
                self.0.prefill(ids)
            }
            fn next(
                &mut self,
                last: u32,
                logits_out: Option<&mut [f32]>,
            ) -> Result<u32, EngineError> {
                self.0.next(last, logits_out)
            }
            fn reset(&mut self) -> Result<(), EngineError> {
                self.0.reset()
            }
            fn ctx_max(&self) -> usize {
                self.0.ctx_max()
            }
            fn describe(&self) -> String {
                "the probe".to_owned()
            }
            fn draft_off(&self) -> Option<&'static str> {
                Some("no-side")
            }
            fn prompt_ends(&mut self, end: usize) -> Result<(), EngineError> {
                Err(EngineError(format!("the probe was told {end}")))
            }
            fn reads_saved(&self) -> bool {
                true
            }
            fn least_run(&self) -> usize {
                400
            }
            fn read_saved(
                &mut self,
                _state: Vec<u8>,
                _n_tokens: usize,
            ) -> Result<Arc<dyn Saved>, StateError> {
                Err(StateError::Format("the probe's own refusal".to_owned()))
            }
        }
        let mut e = SwapEngine::new(Box::new(Probe(MockEngine::new(64))), 2, Park::Ids)
            .expect("one slot inside");
        assert_eq!(e.draft_off(), Some("no-side"));
        let told = e.prompt_ends(9).map_err(|EngineError(why)| why);
        assert_eq!(told, Err("the probe was told 9".to_owned()));
        assert!(e.reads_saved());
        assert_eq!(e.least_run(), 400);
        match e.read_saved(vec![1, 2, 3], 3) {
            Err(StateError::Format(why)) => assert_eq!(why, "the probe's own refusal"),
            other => panic!("the inner engine's own read: {:?}", other.map(|_| ())),
        }
        let plain = SwapEngine::new(Box::new(MockEngine::new(64)), 2, Park::Ids).expect("one");
        assert_eq!(plain.draft_off(), None);
        assert!(!plain.reads_saved());
        assert_eq!(plain.least_run(), 0);
    }

    /// The inner engine knows the reply of the request it runs: the one told on a slot is told again when the
    /// engine turns back to it, whatever another slot's request told meanwhile. Mutant: the reply handed on
    /// once, so a slot's request runs under the other's.
    #[test]
    fn a_swap_engine_tells_each_slots_reply_at_its_turn() {
        struct Told(MockEngine, Arc<std::sync::Mutex<Vec<Option<usize>>>>);
        impl Engine for Told {
            fn tokenizer(&self) -> Arc<dyn Tokenizer> {
                self.0.tokenizer()
            }
            fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
                self.0.prefill(ids)
            }
            fn next(
                &mut self,
                last: u32,
                logits_out: Option<&mut [f32]>,
            ) -> Result<u32, EngineError> {
                self.0.next(last, logits_out)
            }
            fn reset(&mut self) -> Result<(), EngineError> {
                self.0.reset()
            }
            fn ctx_max(&self) -> usize {
                self.0.ctx_max()
            }
            fn describe(&self) -> String {
                "told".to_owned()
            }
            fn will_reply(&mut self, tokens: Option<usize>) {
                self.1.lock().expect("the log").push(tokens);
            }
        }
        let log = Arc::default();
        let told = Told(MockEngine::new(64), Arc::clone(&log));
        let mut e = SwapEngine::new(Box::new(told), 2, Park::Ids).expect("one slot inside");
        let ran = || log.lock().expect("the log").last().copied();
        e.select_slot(0).expect("a slot");
        e.will_reply(None);
        assert_eq!(ran(), Some(None));
        e.select_slot(1).expect("a slot");
        assert_eq!(ran(), Some(Some(0)), "a slot no request has told of");
        e.will_reply(Some(7));
        e.select_slot(0).expect("a slot");
        assert_eq!(ran(), Some(None));
        e.select_slot(1).expect("a slot");
        assert_eq!(ran(), Some(Some(7)));
    }

    /// The pass of a request watched for its call opener is the inner engine's:
    /// a swap engine over one that drafts greedy requests declares it
    /// ([`Engine::drafts_watched`]) and hands the pass on, sampler and history
    /// back with its ids; over one with no draft it declares none.
    /// Mutant: either left to the trait's default.
    #[test]
    fn a_swap_engine_hands_a_watched_pass_on() {
        struct Takes;
        impl crate::SamplerDraw for Takes {
            fn takes_argmax(&self) -> bool {
                true
            }
            fn sample(&mut self, _: &[f32], _: &[u32]) -> u32 {
                unreachable!("every row's argmax is taken")
            }
        }
        let plain = SwapEngine::new(Box::new(MockEngine::new(64)), 2, Park::Ids).expect("one");
        assert!(!plain.drafts_watched());
        let drafts = crate::DraftMock::new(64);
        let mut e = SwapEngine::new(Box::new(drafts), 2, Park::Ids).expect("one slot inside");
        assert!(e.drafts_watched() && !e.drafts_sampled());
        e.prefill(&[7, 8, 9, 7]).expect("fits");
        let mut out = Vec::new();
        let (d, history, _) = e.advance_sampled(8, vec![7], Box::new(Takes), Some(1), &mut out);
        assert_eq!(d.expect("a pass").accepted, 1);
        assert_eq!((history, out), (vec![7], vec![9, 7]));
    }

    /// The swap engine answers for its inner engine's K/V give-back: the total goes through as the
    /// inner engine's resets move it, and an inner engine with none stays `None`. A wrapper that
    /// leaves the trait's default would read `None` for a seat that has one, and a clear through
    /// it would say `gave_back: null`. Mutant: the forward dropped.
    #[test]
    fn a_swap_engine_reports_the_inner_engines_give_back() {
        use crate::MockGiveback;
        let with = MockEngine::new(64).with_giveback(MockGiveback::Reset {
            floor: 2,
            bytes: 512,
        });
        let mut e = SwapEngine::new(Box::new(with), 2, Park::Ids).expect("one slot inside");
        assert_eq!(e.gave_back_bytes(), Some(0));
        e.prefill(&[1, 2, 3]).expect("fits");
        e.reset().expect("mock reset");
        assert_eq!(e.gave_back_bytes(), Some(512), "the inner engine's total");
        let none = SwapEngine::new(Box::new(MockEngine::new(64)), 2, Park::Ids).expect("one slot");
        assert_eq!(none.gave_back_bytes(), None);
    }
}
