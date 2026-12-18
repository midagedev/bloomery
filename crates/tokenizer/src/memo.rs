//! A bounded memo of whole text fragments (bytes to ids), so a conversation sent again is not encoded again.
//!
//! A text fragment (what lies between two special tokens) is encoded from its own bytes and nothing
//! else: [`crate::encoder::Encoder::text`] reads no state from the fragments around it, and the ids it
//! appends depend on the fragment and the vocabulary alone. A hit is therefore exact by construction,
//! and a hit is taken only after the whole key compares equal to the fragment, so a hash collision
//! costs a miss and never a wrong id. A chat template puts a special token before and after every
//! message, so a client that sends its history again sends the same fragments again.
//!
//! The memo holds two generations: lookups try the young one, then the old one (a hit there moves the
//! entry up); when the young one reaches half the budget the old one is dropped and the young one
//! becomes old. That keeps what the last `budget/2..budget` bytes of fragments used, with no list to
//! maintain per hit. A fragment shorter than `MIN` bytes is encoded outright: it costs less than the lock.

use std::collections::HashMap;
use std::hash::{BuildHasher, BuildHasherDefault, Hasher, RandomState};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// A fragment of fewer bytes than this is not memoized.
pub(crate) const MIN: usize = 64;

/// What an entry costs besides its bytes: the `Arc`, two boxes and a map slot, so that a budget
/// of many tiny fragments is no larger in memory than it says. The allocator's own headers and
/// rounding come to about 120 to 130 bytes an entry [derived from the allocation sizes, not
/// measured], so a memo full of the smallest entries holds about 10 % more than its budget in
/// memory; larger entries, less.
const ENTRY_OVERHEAD: usize = 96;

/// The budget of a loaded tokenizer, in bytes of keys and ids together.
pub(crate) const DEFAULT_BUDGET: usize = 64 << 20;

/// What the memo has done since it was made, read by [`crate::Tokenizer::fragment_memo_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoStats {
    /// Fragments served from the memo, and the bytes of text they covered.
    pub hits: u64,
    pub hit_bytes: u64,
    /// Fragments of at least `MIN` (64) bytes that were encoded and stored.
    pub misses: u64,
    pub miss_bytes: u64,
    /// What it holds now: entries, and bytes of keys and ids.
    pub entries: usize,
    pub held_bytes: usize,
    /// The most bytes it may hold; 0 is off.
    pub limit_bytes: usize,
}

struct Entry {
    text: Box<[u8]>,
    ids: Box<[u32]>,
}

/// What an entry of a `text`-byte key and `ids` ids costs against the budget.
fn cost_of(text: usize, ids: usize) -> usize {
    ENTRY_OVERHEAD + text + ids * size_of::<u32>()
}

impl Entry {
    fn cost(&self) -> usize {
        cost_of(self.text.len(), self.ids.len())
    }
}

/// The key is already a hash.
#[derive(Default)]
struct Pass(u64);

impl Hasher for Pass {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("the memo's keys are u64");
    }
    fn write_u64(&mut self, h: u64) {
        self.0 = h;
    }
}

type Map = HashMap<u64, Arc<Entry>, BuildHasherDefault<Pass>>;

#[derive(Default)]
struct State {
    young: Map,
    old: Map,
    young_bytes: usize,
    old_bytes: usize,
}

pub(crate) struct FragmentMemo {
    /// The most bytes of keys and ids it holds, 0 for none. Changed under the `state` lock and read
    /// under it wherever an entry is taken or admitted, so a change leaves no entry of the old budget.
    budget: AtomicUsize,
    /// The start of the hash's lanes, random per memo.
    seed: [u64; 4],
    state: Mutex<State>,
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    misses: AtomicU64,
    miss_bytes: AtomicU64,
}

/// A clone of a tokenizer starts with an empty memo of the same budget.
impl Clone for FragmentMemo {
    fn clone(&self) -> Self {
        FragmentMemo::new(self.budget.load(Ordering::Relaxed))
    }
}

impl FragmentMemo {
    pub(crate) fn new(budget: usize) -> FragmentMemo {
        FragmentMemo {
            budget: AtomicUsize::new(budget),
            seed: std::array::from_fn(|i| RandomState::new().hash_one(i)),
            state: Mutex::default(),
            hits: AtomicU64::new(0),
            hit_bytes: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            miss_bytes: AtomicU64::new(0),
        }
    }

    /// The lock, recovered when a thread panicked while holding it (`docs/rust-quality.md` R10 and
    /// R41): the state's counters and maps are consistent between the operations that change them, and
    /// nothing that can panic runs inside one.
    fn locked(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The key of `text`: its hash under this memo's seed.
    fn key(&self, text: &[u8]) -> u64 {
        hash(text, &self.seed)
    }

    /// What each generation may hold. Read with the lock held.
    fn half(&self) -> usize {
        self.budget.load(Ordering::Relaxed) / 2
    }

    pub(crate) fn stats(&self) -> MemoStats {
        let s = self.locked();
        MemoStats {
            hits: self.hits.load(Ordering::Relaxed),
            hit_bytes: self.hit_bytes.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            miss_bytes: self.miss_bytes.load(Ordering::Relaxed),
            entries: s.young.len() + s.old.len(),
            held_bytes: s.young_bytes + s.old_bytes,
            limit_bytes: self.budget.load(Ordering::Relaxed),
        }
    }

    /// Drops everything it holds, and returns the bytes it held. What was served and kept before
    /// stays counted in [`FragmentMemo::stats`].
    pub(crate) fn clear(&self) -> usize {
        let gone = std::mem::take(&mut *self.locked());
        gone.young_bytes + gone.old_bytes
    }

    /// Sets the budget to `budget` bytes (0 turns the memo off) and drops what it held, at once: a
    /// fragment being encoded on another thread is admitted under the new budget or not at all.
    pub(crate) fn set_budget(&self, budget: usize) {
        let gone = {
            let mut s = self.locked();
            self.budget.store(budget, Ordering::Relaxed);
            std::mem::take(&mut *s)
        };
        drop(gone);
    }

    /// Append the ids of `text` to `out`: the memo's, when it holds this exact fragment, else what
    /// `encode` appends, which is then kept.
    pub(crate) fn text(&self, text: &[u8], out: &mut Vec<u32>, encode: impl FnOnce(&mut Vec<u32>)) {
        if text.len() < MIN || self.budget.load(Ordering::Relaxed) == 0 {
            return encode(out);
        }
        let key = self.key(text);
        // What a roll drops is freed here, after the lock: every other thread's encode waits on it.
        let (found, gone) = {
            let mut s = self.locked();
            let half = self.half();
            s.find(key, half)
        };
        drop(gone);
        if let Some(entry) = found
            && *entry.text == *text
        {
            out.extend_from_slice(&entry.ids);
            self.hits.fetch_add(1, Ordering::Relaxed);
            self.hit_bytes
                .fetch_add(text.len() as u64, Ordering::Relaxed);
            return;
        }
        let from = out.len();
        encode(out);
        self.misses.fetch_add(1, Ordering::Relaxed);
        self.miss_bytes
            .fetch_add(text.len() as u64, Ordering::Relaxed);
        let ids = &out[from..];
        if cost_of(text.len(), ids.len()) > self.half() {
            return;
        }
        let entry = Arc::new(Entry {
            text: text.into(),
            ids: ids.into(),
        });
        let gone = {
            let mut s = self.locked();
            let half = self.half();
            // The budget may have been set since the first look.
            (entry.cost() <= half)
                .then(|| s.admit(key, entry, half))
                .flatten()
        };
        drop(gone);
    }
}

impl State {
    /// The entry of `key`, moved to the young generation when it was in the old one, and the old
    /// generation a roll dropped, for the caller to free after the lock.
    fn find(&mut self, key: u64, half: usize) -> (Option<Arc<Entry>>, Option<Map>) {
        if let Some(e) = self.young.get(&key) {
            return (Some(Arc::clone(e)), None);
        }
        let Some(e) = self.old.remove(&key) else {
            return (None, None);
        };
        self.old_bytes -= e.cost();
        let gone = self.admit(key, Arc::clone(&e), half);
        (Some(e), gone)
    }

    /// Keep `entry` young (replacing whatever holds `key`), rolling the generations first when the
    /// young one would pass `half`, the half of the budget: each generation is at most `half`, so
    /// the two together are at most the budget. `entry` costs at most `half`. A roll returns the
    /// generation it dropped, which holds up to `half` bytes of entries: freeing it is the caller's,
    /// outside the lock. The new young map starts at the size of the one it replaces, so that
    /// filling it rehashes nothing under the lock.
    fn admit(&mut self, key: u64, entry: Arc<Entry>, half: usize) -> Option<Map> {
        if let Some(gone) = self.old.remove(&key) {
            self.old_bytes -= gone.cost();
        }
        if let Some(gone) = self.young.remove(&key) {
            self.young_bytes -= gone.cost();
        }
        let mut dropped = None;
        if self.young_bytes + entry.cost() > half {
            let fresh =
                Map::with_capacity_and_hasher(self.young.len(), BuildHasherDefault::default());
            let young = std::mem::replace(&mut self.young, fresh);
            dropped = Some(std::mem::replace(&mut self.old, young));
            self.old_bytes = self.young_bytes;
            self.young_bytes = 0;
        }
        self.young_bytes += entry.cost();
        self.young.insert(key, entry);
        dropped
    }
}

/// A 64-bit hash of `bytes` from the four lanes `seed` starts, so that a long fragment hashes at
/// memory speed. Each lane's step is a bijection in the word it takes, so from outside a collision
/// could be built by solving for two words: the starting lanes are a secret per memo (a random
/// `seed`), and which fragments collide cannot be worked out without them. A hit compares the whole
/// key as well, so a collision costs the entry and never an id.
pub(crate) fn hash(bytes: &[u8], seed: &[u64; 4]) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lane = [
        K ^ seed[0],
        K.rotate_left(16) ^ seed[1],
        K.rotate_left(32) ^ seed[2],
        K.rotate_left(48) ^ seed[3],
    ];
    let (blocks, rest) = bytes.as_chunks::<32>();
    for block in blocks {
        let (words, _) = block.as_chunks::<8>();
        for (l, w) in lane.iter_mut().zip(words) {
            *l = (l.rotate_left(23) ^ u64::from_le_bytes(*w)).wrapping_mul(K);
        }
    }
    let (words, tail) = rest.as_chunks::<8>();
    for (l, w) in lane.iter_mut().zip(words) {
        *l = (l.rotate_left(23) ^ u64::from_le_bytes(*w)).wrapping_mul(K);
    }
    let mut last = [0u8; 8];
    last[..tail.len()].copy_from_slice(tail);
    lane[3] = (lane[3].rotate_left(23) ^ u64::from_le_bytes(last)).wrapping_mul(K);
    let mut h = bytes.len() as u64;
    for l in lane {
        h = (h.rotate_left(27) ^ l).wrapping_mul(K);
    }
    h ^ (h >> 32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids_of(text: &[u8]) -> Vec<u32> {
        text.iter().map(|&b| u32::from(b) + 1).collect()
    }

    fn get(memo: &FragmentMemo, text: &[u8], calls: &mut usize) -> Vec<u32> {
        let mut out = vec![7];
        memo.text(text, &mut out, |o| {
            *calls += 1;
            o.extend(ids_of(text));
        });
        assert_eq!(
            out[0], 7,
            "the memo appends and never touches what is in out"
        );
        out.split_off(1)
    }

    #[test]
    fn a_fragment_is_encoded_once_and_served_after() {
        let memo = FragmentMemo::new(1 << 20);
        let a = vec![b'a'; 400];
        let mut calls = 0;
        assert_eq!(get(&memo, &a, &mut calls), ids_of(&a));
        assert_eq!(get(&memo, &a, &mut calls), ids_of(&a));
        assert_eq!(calls, 1);
        let s = memo.stats();
        assert_eq!((s.hits, s.misses, s.entries), (1, 1, 1));
        assert_eq!(s.held_bytes, ENTRY_OVERHEAD + 400 + 400 * 4);
    }

    #[test]
    fn a_short_fragment_or_a_zero_budget_is_never_kept() {
        let mut calls = 0;
        let memo = FragmentMemo::new(1 << 20);
        let short = vec![b'a'; MIN - 1];
        get(&memo, &short, &mut calls);
        get(&memo, &short, &mut calls);
        assert_eq!((calls, memo.stats().entries), (2, 0));
        let off = FragmentMemo::new(0);
        let long = vec![b'a'; 1000];
        get(&off, &long, &mut calls);
        get(&off, &long, &mut calls);
        assert_eq!((calls, off.stats().entries), (4, 0));
    }

    #[test]
    fn a_hash_collision_is_a_miss_and_never_a_wrong_answer() {
        // Two fragments forced under one key: the memo must compare the bytes.
        let memo = FragmentMemo::new(1 << 20);
        let (a, b) = (vec![b'a'; 300], vec![b'b'; 300]);
        let entry = Arc::new(Entry {
            text: a.clone().into(),
            ids: ids_of(&a).into(),
        });
        memo.locked().admit(memo.key(&b), entry, 1 << 19);
        let mut calls = 0;
        assert_eq!(get(&memo, &b, &mut calls), ids_of(&b));
        assert_eq!(
            calls, 1,
            "the entry under b's key holds a's bytes: b is encoded"
        );
        assert_eq!(get(&memo, &b, &mut calls), ids_of(&b));
        assert_eq!(calls, 1, "and the entry is replaced by b's");
    }

    #[test]
    fn the_memo_stays_inside_its_budget_and_keeps_the_recent() {
        let budget = 64 << 10;
        let memo = FragmentMemo::new(budget);
        let mut calls = 0;
        let frag = |i: u32| -> Vec<u8> { format!("{i:08}").bytes().cycle().take(1000).collect() };
        for i in 0..500 {
            get(&memo, &frag(i), &mut calls);
            assert!(
                memo.stats().held_bytes <= budget,
                "held {} at {i}",
                memo.stats().held_bytes
            );
        }
        assert_eq!(calls, 500);
        let before = calls;
        get(&memo, &frag(499), &mut calls);
        assert_eq!(calls, before, "the newest is still held");
        get(&memo, &frag(0), &mut calls);
        assert_eq!(calls, before + 1, "the oldest is gone");
        let big = vec![b'z'; budget];
        get(&memo, &big, &mut calls);
        get(&memo, &big, &mut calls);
        assert_eq!(
            calls,
            before + 3,
            "a fragment over half the budget is never kept"
        );
    }

    #[test]
    fn an_old_generation_hit_moves_up_and_survives_the_next_roll() {
        // 16 KiB a generation, 5000 bytes an entry: three entries fit young, the fourth rolls.
        let memo = FragmentMemo::new(32 << 10);
        let mut calls = 0;
        let frag = |i: u32| -> Vec<u8> { format!("{i:08}").bytes().cycle().take(1000).collect() };
        for i in 0..5 {
            get(&memo, &frag(i), &mut calls);
        }
        // Now young holds 3 and 4, old holds 0, 1 and 2.
        assert_eq!(calls, 5);
        get(&memo, &frag(0), &mut calls);
        assert_eq!(
            calls, 5,
            "frag 0 is served from the old generation and moves up"
        );
        for i in 5..7 {
            get(&memo, &frag(i), &mut calls);
        }
        // The roll at 5 dropped 1 and 2 and kept 0, 3 and 4 as the old generation.
        assert_eq!(calls, 7);
        get(&memo, &frag(0), &mut calls);
        assert_eq!(calls, 7, "the hit kept frag 0 past the roll");
        get(&memo, &frag(1), &mut calls);
        assert_eq!(
            calls, 8,
            "frag 1 was not hit and went with the old generation"
        );
    }

    #[test]
    fn the_hash_sees_every_byte_and_the_length() {
        let base: Vec<u8> = (0..=255u8).cycle().take(1000).collect();
        let seed = [1, 2, 3, 4];
        let h = hash(&base, &seed);
        for at in [0, 7, 8, 31, 32, 500, 967, 968, 999] {
            let mut m = base.clone();
            m[at] ^= 1;
            assert_ne!(hash(&m, &seed), h, "a flipped bit at {at}");
        }
        assert_ne!(hash(&base[..999], &seed), h);
        assert_ne!(hash(&[0; 300], &seed), hash(&[0; 301], &seed));
    }

    /// Each memo hashes under a seed of its own, so a client that works out which fragments collide
    /// under one hash (the lanes' steps are invertible) cannot use it against another memo or run.
    /// Mutant: a constant seed.
    #[test]
    fn each_memo_hashes_under_a_seed_of_its_own() {
        let text = vec![b'q'; 300];
        let (a, b) = (FragmentMemo::new(1 << 20), FragmentMemo::new(1 << 20));
        assert_eq!(a.key(&text), a.key(&text));
        assert_ne!(a.key(&text), b.key(&text));
        let clone = a.clone();
        assert_ne!(a.key(&text), clone.key(&text), "a clone is seeded afresh");
        assert_ne!(
            hash(&text, &[1, 2, 3, 4]),
            hash(&text, &[1, 2, 3, 5]),
            "every lane's start reaches the hash"
        );
        for lane in 0..4 {
            let mut seed = [7; 4];
            let h = hash(&text, &seed);
            seed[lane] ^= 1;
            assert_ne!(hash(&text, &seed), h, "lane {lane}");
        }
    }

    /// A clear drops every entry and says the bytes it freed, keeps the counters of what was
    /// served, and the next fragment of a cleared text is encoded again. Mutant: a clear that
    /// returns the bytes and leaves the maps.
    #[test]
    fn a_clear_drops_what_it_holds_and_keeps_the_counts() {
        let memo = FragmentMemo::new(1 << 20);
        let mut calls = 0;
        let (a, b) = (vec![b'a'; 300], vec![b'b'; 500]);
        for t in [&a, &b, &a] {
            get(&memo, t, &mut calls);
        }
        assert_eq!(calls, 2);
        let held = memo.stats().held_bytes;
        assert_eq!(held, 2 * ENTRY_OVERHEAD + (300 + 500) * 5);
        assert_eq!(memo.clear(), held);
        let s = memo.stats();
        assert_eq!((s.entries, s.held_bytes), (0, 0));
        assert_eq!((s.hits, s.misses), (1, 2), "the counts are the memo's life");
        get(&memo, &a, &mut calls);
        assert_eq!(calls, 3, "a cleared text is encoded again");
        assert_eq!(memo.clear(), ENTRY_OVERHEAD + 300 * 5);
        assert_eq!(memo.clear(), 0, "a clear of nothing frees nothing");
    }

    /// A budget set at run time applies at once and drops what the old one held: 0 keeps nothing,
    /// and a later budget keeps again. Mutant: a `set_budget` that leaves the entries.
    #[test]
    fn a_budget_set_at_run_time_applies_at_once() {
        let memo = FragmentMemo::new(1 << 20);
        let mut calls = 0;
        let a = vec![b'a'; 400];
        get(&memo, &a, &mut calls);
        memo.set_budget(0);
        let s = memo.stats();
        assert_eq!((s.entries, s.held_bytes, s.limit_bytes), (0, 0, 0));
        get(&memo, &a, &mut calls);
        get(&memo, &a, &mut calls);
        assert_eq!((calls, memo.stats().entries), (3, 0), "off keeps nothing");
        memo.set_budget(1 << 20);
        get(&memo, &a, &mut calls);
        get(&memo, &a, &mut calls);
        assert_eq!((calls, memo.stats().entries), (4, 1), "on keeps again");
        assert_eq!(memo.stats().limit_bytes, 1 << 20);
        assert_eq!(
            memo.clone().stats().limit_bytes,
            1 << 20,
            "a clone has the budget"
        );
    }

    /// The roll hands back the generation it drops, so that the caller frees it after the lock
    /// (up to half the budget of entries, tens of milliseconds of frees that every other thread's
    /// encode would wait on). Mutant: a roll that drops it inside `admit`.
    #[test]
    fn a_roll_hands_back_the_generation_it_drops() {
        let entry = |i: u8| {
            Arc::new(Entry {
                text: vec![i; 100].into(),
                ids: vec![0; 10].into(),
            })
        };
        let half = 3 * entry(0).cost();
        let mut s = State::default();
        for k in 0..3 {
            assert!(s.admit(k, entry(k as u8), half).is_none(), "room for three");
        }
        let first = s.admit(3, entry(3), half).expect("the fourth rolls");
        assert!(first.is_empty(), "the old generation was empty");
        let (found, none) = s.find(0, half);
        assert!(
            found.is_some() && none.is_none(),
            "an old hit moves up, no roll"
        );
        assert!(s.admit(10, entry(10), half).is_none());
        let gone = s.admit(11, entry(11), half).expect("the next roll");
        assert_eq!(
            gone.len(),
            2,
            "the old generation, minus the entry that moved up"
        );
        let held: usize = s
            .young
            .values()
            .chain(s.old.values())
            .map(|e| e.cost())
            .sum();
        assert_eq!(s.young_bytes + s.old_bytes, held);
    }

    /// A thread that panics with the lock held does not stop every later encode: the lock is
    /// recovered (R10, R41). Mutant: `.expect` on the lock.
    #[test]
    fn a_poisoned_lock_is_recovered() {
        let memo = Arc::new(FragmentMemo::new(1 << 20));
        let m = Arc::clone(&memo);
        let died = std::thread::spawn(move || {
            let _held = m.state.lock().unwrap();
            panic!("a panic with the memo's lock held");
        })
        .join();
        assert!(died.is_err() && memo.state.is_poisoned());
        let mut calls = 0;
        let a = vec![b'a'; 300];
        assert_eq!(get(&memo, &a, &mut calls), ids_of(&a));
        assert_eq!(get(&memo, &a, &mut calls), ids_of(&a));
        assert_eq!(calls, 1);
        assert_eq!(memo.stats().entries, 1);
        assert_eq!(memo.clear(), ENTRY_OVERHEAD + 300 * 5);
    }
}
