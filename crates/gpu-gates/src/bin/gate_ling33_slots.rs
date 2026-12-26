//! Ling 3.3's resident sequences: several slots on one load, and one pass over their rows.
//!
//!     gate_ling33_slots <a GGUF of the cut>…
//!
//! Every clause holds the engine to itself: a sequence among others gives the ids and the logits it gives
//! alone, bit for bit, and "alone" is always the same calls on slot 0, a step an id, with no pass run. Three
//! loads of each file, planned for [`SLOTS`] sequences: `split`, half of each layer's experts on the card and
//! the verify's buffers beside the pass; `card`, every expert there and no verify; `steered`, the split under
//! the resident bonus.
//!
//! - `slots_are_alone`: passes of a row a slot over 2, 3 and 4 slots, then of 2 and 3 rows of one slot beside
//!   another's, in the captured graph and eager. Then each slot's own next step, and every store a later call
//!   reads of it. On the steered load the bonus also moves the logits off the split load's: it is on.
//! - `prompts_between_passes`: slots join one after another, one reads its prompt in two calls and one starts
//!   anew, with passes over the others between any two calls.
//! - `a_cut_slot_resumes`: a slot goes back to a checkpoint of its prompt while passes of the others run
//!   before and after the cut, and goes on by an edited prompt call or by the first row of a pass.
//! - `a_parked_slot_stands`: one slot's stores and position are what they were after the others' prompts of
//!   several units, resets and passes.
//! - `a_verify_settles_first` (split): a verify kept in part, then a switch to another slot, or at once a pass
//!   over both in either order, or over the other's rows alone: both go on as their plain steps do.
//! - `a_refused_pass_moves_nothing`: a pass whose last row is no id of the vocabulary, one of more rows than
//!   a pass holds, and a slot past the plan's are refused, every slot stands and goes on.
//! - `a_slot_adds_its_launches`: the nodes of a captured pass. What reads a sequence's stores runs once a
//!   sequence in a unit, and nothing else does: splitting one unit's rows between two slots adds the same count
//!   at any width, and a pass whose units each hold one slot's rows is the pass of one slot's. Of a delta layer
//!   the split adds its conv and no gated norm.
//! - `slots H1` and `H3` to `H7`: the harness every body with slots answers (`bloomery_gpu_gates::slots_gate`),
//!   on a load of two and one of one. Its H2 asks for a body's own count of its launches, which this one has
//!   none of: the first and the last-but-one clause above hold what H2 holds.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ling33_slots", gate::run())
}

#[path = "shared/gate_card.rs"]
#[allow(
    dead_code,
    reason = "the gates' card module; this binary reads the card's own room"
)]
mod gate_card;
#[path = "shared/ling33_open.rs"]
#[allow(dead_code, reason = "the family's opens; this binary runs no draft")]
mod ling33_open;
#[path = "shared/quiet.rs"]
mod quiet;

mod gate {
    use std::num::NonZeroUsize;
    use std::path::{Path, PathBuf};

    use app::{Prompt, Session};
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::hybrid::HOST;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::route_dial::RouteDials;
    use bloomery_gpu::{GpuError, GpuModel};
    use bloomery_gpu_gates::slots_gate::{self, Derived, SlotsAdapter};
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{Fnv1a64, GateError, bits_equal, checks_failed, verdict};
    use bloomery_gpu_ling33::{Body, Cut, price_slots};
    use bloomery_levers::HostCfg;
    use gguf::Split;
    use model::arch::kv_quant::KvPair;
    use model::arch::ling33::batch::LATENT_KV;
    use model::arch::ling33::hparams::Hparams;
    use model::arch::ling33::place::PlanInputs;
    use model::placement::PlanLevers;
    use runtime::{Out, Target, Verify, Want};

    use crate::gate_card;
    use crate::ling33_open::{Ask, resident};

    const NAME: &str = "gate_ling33_slots";
    const CTX: usize = 4096;
    /// The slots a load is planned for: as many as a pass holds rows.
    const SLOTS: usize = 4;
    /// The slots' prompts: inside a unit, past a pool's edge, one id, past a unit.
    const PROMPTS: [usize; SLOTS] = [17, 130, 1, 513];
    /// The passes of a row a slot of `slots_are_alone`.
    const ROUNDS: usize = 6;
    /// The ids a sequence is followed for past its prompt.
    const AFTER: usize = 16;
    /// The prompt a slot goes back into: more than a unit, so its call leaves a checkpoint inside it.
    const CUT_PROMPT: usize = 600;
    /// A prompt of several units, run beside a parked slot.
    const LONG_PROMPT: usize = 1_300;
    /// The steered load's resident bonus, half the span of a router's score.
    const BONUS: f32 = 0.5;

    const HOST_CFG: HostCfg = HostCfg {
        populate: false,
        lock: false,
        card_dontneed: false,
        r8: false,
        route_trace: false,
    };

    type S = Session<Body<Cut>>;
    type Clause = fn(&mut S, &Case) -> Result<bool, GateError>;
    /// A step's id and logits.
    type Row = (u32, Vec<f32>);
    /// A sequence's stores by name, as a later call reads them.
    type Stores = Vec<(String, Vec<u16>)>;
    /// The rows of a pass as `(slot, rows)`, in its order.
    type Key<'a> = &'a [(usize, usize)];

    struct Case {
        load: &'static str,
        vocab: usize,
        /// What the split load gives after [`PROMPTS`]' second, on a load with the bonus.
        plain: Option<Alone>,
    }

    /// The clauses of the loads they run on.
    const CLAUSES: [(&str, &[&str], Clause); 7] = [
        (
            "slots_are_alone",
            &["split", "card", "steered"],
            slots_are_alone,
        ),
        (
            "prompts_between_passes",
            &["split", "card"],
            prompts_between_passes,
        ),
        ("a_cut_slot_resumes", &["split", "card"], a_cut_slot_resumes),
        (
            "a_parked_slot_stands",
            &["split", "card"],
            a_parked_slot_stands,
        ),
        ("a_verify_settles_first", &["split"], a_verify_settles_first),
        (
            "a_refused_pass_moves_nothing",
            &["split", "card"],
            a_refused_pass_moves_nothing,
        ),
        (
            "a_slot_adds_its_launches",
            &["split", "card"],
            a_slot_adds_its_launches,
        ),
    ];

    /// `n` ids of the vocabulary's text, no two neighbours alike, `salt` another walk.
    fn walk(n: usize, vocab: usize, salt: usize) -> Vec<u32> {
        (0..n)
            .map(|i| 1_000 + ((i * 7_919 + 13 + salt) % (vocab.min(100_000) - 1_000)) as u32)
            .collect()
    }

    fn row(out: Out<'_>) -> Result<Row, GateError> {
        match out {
            Out::Logits { argmax, row } => Ok((argmax, row.to_vec())),
            Out::Argmax(_) => Err("a call asked for its logits read its argmax alone".into()),
        }
    }

    fn same(a: &Row, b: &Row) -> bool {
        a.0 == b.0 && bits_equal(&a.1, &b.1)
    }

    /// The selected slot's prompt in `calls`, from where it stands: its last row's id.
    fn prompted(s: &mut S, calls: &[Vec<u32>]) -> Result<u32, GateError> {
        let mut last = None;
        for ids in calls {
            last = Some(s.prompt(ids, Want::Argmax)?.argmax());
        }
        Ok(last.ok_or("a prompt of no call")?)
    }

    /// What a sequence gives alone: `rows[i]` is what `fed[i]`, the greedy id before it, gives after `calls`.
    struct Alone {
        calls: Vec<Vec<u32>>,
        fed: Vec<u32>,
        rows: Vec<Row>,
    }

    impl Alone {
        /// `calls` and then [`AFTER`] greedy steps on slot 0 from an empty sequence.
        fn of(s: &mut S, calls: Vec<Vec<u32>>) -> Result<Alone, GateError> {
            s.select_slot(0)?;
            s.reset()?;
            Alone::from_here(s, calls)
        }

        /// The same from where the selected slot stands.
        fn from_here(s: &mut S, calls: Vec<Vec<u32>>) -> Result<Alone, GateError> {
            let first = prompted(s, &calls)?;
            let mut it = Alone {
                calls,
                fed: vec![first],
                rows: Vec::with_capacity(AFTER),
            };
            for i in 0..AFTER {
                let got = row(s.step(it.fed[i], Want::Logits)?)?;
                it.fed.push(got.0);
                it.rows.push(got);
            }
            Ok(it)
        }
    }

    /// The slots of a clause as they run together, each held to its sequence alone.
    #[derive(Default)]
    struct Together<'a> {
        /// Each slot's sequence and how many of its ids the slot was fed.
        runs: [Option<(&'a Alone, usize)>; SLOTS],
        /// The rows held.
        rows: usize,
        red: Vec<String>,
    }

    impl<'a> Together<'a> {
        fn run(&self, slot: usize) -> Result<(&'a Alone, usize), GateError> {
            Ok(self.runs[slot].ok_or_else(|| format!("slot {slot} runs no sequence"))?)
        }

        fn hold(
            &mut self,
            what: &str,
            slot: usize,
            (at, got): (usize, &Row),
        ) -> Result<(), GateError> {
            let (of, _) = self.run(slot)?;
            let want = &of.rows[at];
            self.rows += 1;
            if !same(got, want) {
                let ids = got.0 == want.0;
                self.red
                    .push(format!("{what}: slot {slot} row {at} (its id {ids})"));
            }
            Ok(())
        }

        /// `slot` prompted with `of`'s calls from where it stands.
        fn prompt(&mut self, s: &mut S, slot: usize, of: &'a Alone) -> Result<(), GateError> {
            s.select_slot(slot)?;
            let first = prompted(s, &of.calls)?;
            self.runs[slot] = Some((of, 0));
            if first != of.fed[0] {
                self.red.push(format!(
                    "slot {slot}'s prompt gives {first}, alone {}",
                    of.fed[0]
                ));
            }
            Ok(())
        }

        /// `slot` emptied and prompted.
        fn open(&mut self, s: &mut S, slot: usize, of: &'a Alone) -> Result<(), GateError> {
            s.select_slot(slot)?;
            s.reset()?;
            self.prompt(s, slot, of)
        }

        /// One pass of the next rows of each `(slot, rows)` of `key`.
        fn pass(&mut self, s: &mut S, key: Key<'_>) -> Result<(), GateError> {
            let mut rows = Vec::with_capacity(key.len());
            let mut of_row = Vec::new();
            for &(slot, n) in key {
                let (of, at) = self.run(slot)?;
                rows.push((slot, &of.fed[at..at + n]));
                of_row.extend((at..at + n).map(|i| (slot, i)));
            }
            let ids = s.step_slots(&rows)?.ids;
            if ids.len() != of_row.len() {
                return Err(format!("a pass {key:?} gave {} rows", ids.len()).into());
            }
            let what = format!("pass {key:?}");
            for (r, (&id, &(slot, at))) in ids.iter().zip(&of_row).enumerate() {
                let got = (id, s.slots_row(r, r > 0)?.to_vec());
                self.hold(&what, slot, (at, &got))?;
                self.runs[slot] = Some((self.run(slot)?.0, at + 1));
            }
            Ok(())
        }

        /// `n` passes of a row of each of `slots`.
        fn rounds(&mut self, s: &mut S, slots: &[usize], n: usize) -> Result<(), GateError> {
            let key: Vec<(usize, usize)> = slots.iter().map(|&slot| (slot, 1)).collect();
            (0..n).try_for_each(|_| self.pass(s, &key))
        }

        /// One plain step of `slot`.
        fn step(&mut self, s: &mut S, slot: usize) -> Result<(), GateError> {
            s.select_slot(slot)?;
            let (of, at) = self.run(slot)?;
            let got = row(s.step(of.fed[at], Want::Logits)?)?;
            self.hold("its own step", slot, (at, &got))?;
            self.runs[slot] = Some((of, at + 1));
            Ok(())
        }

        /// The clause's line and verdict; a clause that held no row is red.
        fn verdict(&self, name: &str, load: &str, more: &str) -> bool {
            let pass = self.red.is_empty() && self.rows > 0;
            println!(
                "{name} {load}{more} rows={} apart={} {}",
                self.rows,
                self.red.len(),
                verdict(pass)
            );
            for line in self.red.iter().take(6) {
                println!("  {line}");
            }
            pass
        }
    }

    /// What a later call reads of the sequence `slot` holds.
    fn stores(s: &mut S, slot: usize) -> Result<Stores, GateError> {
        s.select_slot(slot)?;
        let pos = usize::try_from(s.pos())?;
        let m = s.model();
        let rows = m.body(NAME)?.store_rows(m.gpu(), pos)?;
        Ok(rows.into_iter().map(|r| (r.name, r.bits)).collect())
    }

    /// The first store `a` and `b` part at.
    fn apart(a: &Stores, b: &Stores) -> Option<String> {
        if a.len() != b.len() {
            return Some(format!("{} stores and {}", a.len(), b.len()));
        }
        let off = a.iter().zip(b).find(|(x, y)| x != y);
        off.map(|((name, _), _)| name.clone())
    }

    fn slots_are_alone(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let alone = PROMPTS
            .iter()
            .enumerate()
            .map(|(i, &p)| Alone::of(s, vec![walk(p, case.vocab, 31 * i)]))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ok = true;
        if let Some(plain) = &case.plain {
            let moved = plain.rows.iter().zip(&alone[1].rows);
            let moved = moved.filter(|(a, b)| !same(a, b)).count();
            println!(
                "slots_are_alone {} the bonus moves {moved} of {AFTER} rows {}",
                case.load,
                verdict(moved > 0)
            );
            ok &= moved > 0;
        }
        // Past the rounds of a row a slot, the shapes that part a slot's rows over the units and over a unit.
        let shapes: [&[Key<'_>]; 3] = [
            &[&[(0, 2), (1, 2)], &[(0, 1), (1, 3)], &[(1, 1), (0, 2)]],
            &[
                &[(0, 1), (1, 2), (2, 1)],
                &[(0, 1), (2, 2)],
                &[(2, 1), (1, 2)],
            ],
            &[
                &[(1, 1), (2, 1), (3, 2)],
                &[(0, 1), (3, 3)],
                &[(2, 1), (3, 1)],
            ],
        ];
        for mode in [StepMode::Graph, StepMode::Eager] {
            s.model_mut().set_mode(mode);
            for (k, shapes) in (2..=SLOTS).zip(shapes) {
                let slots: Vec<usize> = (0..k).collect();
                let mut t = Together::default();
                for &slot in &slots {
                    t.open(s, slot, &alone[slot])?;
                }
                t.rounds(s, &slots, ROUNDS)?;
                for key in shapes {
                    t.pass(s, key)?;
                }
                for &slot in &slots {
                    t.step(s, slot)?;
                }
                let held = slots
                    .iter()
                    .map(|&slot| stores(s, slot))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut off = Vec::new();
                for (&slot, held) in slots.iter().zip(&held) {
                    let (of, at) = t.run(slot)?;
                    s.select_slot(0)?;
                    s.reset()?;
                    prompted(s, &of.calls)?;
                    for &id in &of.fed[..at] {
                        s.step(id, Want::Argmax)?;
                    }
                    let by = apart(held, &stores(s, 0)?);
                    off.extend(by.map(|name| format!("slot {slot} {name}")));
                }
                let more = format!(" {mode:?} slots={k} stores_apart={off:?}");
                ok &= t.verdict("slots_are_alone", case.load, &more) && off.is_empty();
            }
        }
        Ok(ok)
    }

    fn prompts_between_passes(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let id = |n, salt| walk(n, case.vocab, salt);
        let a = Alone::of(s, vec![id(40, 0)])?;
        let b = Alone::of(s, vec![id(9, 11)])?;
        let c = Alone::of(s, vec![id(530, 23), id(70, 29)])?;
        let d = Alone::of(s, vec![id(200, 37)])?;
        let anew = Alone::of(s, vec![id(64, 41)])?;
        let mut t = Together::default();
        t.open(s, 0, &a)?;
        t.rounds(s, &[0], 2)?;
        t.open(s, 1, &b)?;
        t.rounds(s, &[0, 1], 2)?;
        // The third slot's prompt in two calls, a pass of the others between them.
        s.select_slot(2)?;
        s.reset()?;
        prompted(s, &c.calls[..1])?;
        t.rounds(s, &[0, 1], 1)?;
        s.select_slot(2)?;
        let first = prompted(s, &c.calls[1..])?;
        t.runs[2] = Some((&c, 0));
        if first != c.fed[0] {
            t.red.push(format!(
                "slot 2's prompt in two calls gives {first}, alone {}",
                c.fed[0]
            ));
        }
        t.rounds(s, &[0, 1, 2], 2)?;
        t.open(s, 3, &d)?;
        t.rounds(s, &[0, 1, 2, 3], 2)?;
        t.step(s, 3)?;
        // The second slot starts anew: empty while the others run, then prompted.
        s.select_slot(1)?;
        s.reset()?;
        t.rounds(s, &[0, 2, 3], 2)?;
        t.open(s, 1, &anew)?;
        t.rounds(s, &[0, 1, 2, 3], 2)?;
        t.step(s, 1)?;
        t.rounds(s, &[1, 3], 2)?;
        Ok(t.verdict("prompts_between_passes", case.load, ""))
    }

    fn a_cut_slot_resumes(s: &mut S, case: &Case) -> Result<bool, GateError> {
        /// The steps a slot takes past its prompt before it goes back.
        const PAST: usize = 3;
        fn back(s: &mut S) -> Result<u32, GateError> {
            let n = u32::try_from(CUT_PROMPT)? - 1;
            let at = s.model().body(NAME)?.kept(n, s.pos()).at;
            s.cut(at)?;
            Ok(at)
        }
        s.model_mut().set_mode(StepMode::Graph);
        let id = |n, salt| walk(n, case.vocab, salt);
        let prompt = id(CUT_PROMPT, 5);
        let first = Alone::of(s, vec![prompt.clone()])?;
        // Alone, the same calls: the prompt, its steps, the cut, and then what follows it.
        let again = |s: &mut S| -> Result<u32, GateError> {
            s.select_slot(0)?;
            s.reset()?;
            prompted(s, &first.calls)?;
            for &id in &first.fed[..PAST] {
                s.step(id, Want::Argmax)?;
            }
            back(s)
        };
        let at = again(s)?;
        let kept = usize::try_from(at)?;
        let inside = 0 < kept && kept < CUT_PROMPT;
        println!(
            "a_cut_slot_resumes {} goes back to {at} of {CUT_PROMPT} {}",
            case.load,
            verdict(inside)
        );
        if !inside {
            return Ok(false);
        }
        let edited = Alone::from_here(s, vec![id(CUT_PROMPT - kept + 20, 43)])?;
        again(s)?;
        // No prompt call after the cut: the prompt's own ids, a step each.
        let mut stepped = Alone {
            calls: Vec::new(),
            fed: prompt[kept..].iter().copied().take(AFTER).collect(),
            rows: Vec::new(),
        };
        for i in 0..stepped.fed.len() {
            stepped
                .rows
                .push(row(s.step(stepped.fed[i], Want::Logits)?)?);
        }
        let others = (0..SLOTS)
            .map(|i| Alone::of(s, vec![id(PROMPTS[i] + 3, 61 + i)]))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ok = true;
        for by_prompt in [true, false] {
            let mut t = Together::default();
            for slot in [0, 2, 3] {
                t.open(s, slot, &others[slot])?;
            }
            t.open(s, 1, &first)?;
            t.rounds(s, &[0, 1, 2, 3], PAST)?;
            t.rounds(s, &[0, 2, 3], 1)?;
            s.select_slot(1)?;
            let to = back(s)?;
            // The cut waits with its sequence while the others run.
            t.rounds(s, &[0, 2, 3], 2)?;
            if by_prompt {
                t.prompt(s, 1, &edited)?;
            } else {
                t.runs[1] = Some((&stepped, 0));
            }
            t.rounds(s, &[0, 1, 2, 3], 4)?;
            t.pass(s, &[(0, 1), (1, 2)])?;
            t.step(s, 1)?;
            if to != at {
                t.red
                    .push(format!("the slot goes back to {to}, alone to {at}"));
            }
            let more = format!(" by_prompt={by_prompt}");
            ok &= t.verdict("a_cut_slot_resumes", case.load, &more);
        }
        Ok(ok)
    }

    fn a_parked_slot_stands(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let id = |n, salt| walk(n, case.vocab, salt);
        let parked = Alone::of(s, vec![id(140, 7)])?;
        let long = Alone::of(s, vec![id(LONG_PROMPT, 19)])?;
        let short = Alone::of(s, vec![id(33, 53)])?;
        let mut t = Together::default();
        t.open(s, 0, &short)?;
        t.open(s, 1, &parked)?;
        t.rounds(s, &[0, 1], 3)?;
        t.step(s, 1)?;
        let (before, pos) = (stores(s, 1)?, s.pos());
        t.open(s, 2, &long)?;
        t.open(s, 3, &short)?;
        t.rounds(s, &[0, 2, 3], 3)?;
        t.open(s, 0, &long)?;
        t.pass(s, &[(0, 2), (2, 1), (3, 1)])?;
        s.select_slot(3)?;
        s.reset()?;
        t.step(s, 2)?;
        let after = stores(s, 1)?;
        let (off, stood) = (apart(&after, &before), s.pos() == pos);
        t.step(s, 1)?;
        t.rounds(s, &[0, 1, 2], 2)?;
        let more = format!(" position={stood} stores_apart={off:?}");
        Ok(t.verdict("a_parked_slot_stands", case.load, &more) && stood && off.is_none())
    }

    fn a_verify_settles_first(s: &mut S, case: &Case) -> Result<bool, GateError> {
        /// The rows of the verify, and those kept of it.
        const ROWS: usize = 4;
        const KEPT: usize = 2;
        s.model_mut().set_mode(StepMode::Graph);
        let id = |n, salt| walk(n, case.vocab, salt);
        let drafted = Alone::of(s, vec![id(66, 3)])?;
        let other = Alone::of(s, vec![id(40, 71)])?;
        let mut ok = true;
        for slot in [0, 1] {
            let beside = 1 - slot;
            let next: [(&str, Key<'_>); 5] = [
                ("switch", &[]),
                ("both", &[(slot, 1), (beside, 1)]),
                ("the_other_first", &[(beside, 1), (slot, 1)]),
                ("the_others_row", &[(beside, 1)]),
                ("the_others_rows", &[(beside, 2)]),
            ];
            for (what, key) in next {
                let mut t = Together::default();
                t.open(s, beside, &other)?;
                t.open(s, slot, &drafted)?;
                let mut ids = [0; ROWS];
                ids[..KEPT].copy_from_slice(&drafted.fed[..KEPT]);
                ids[KEPT..].copy_from_slice(&id(ROWS - KEPT, 5_000));
                let got = s.verify::<ROWS>(ids)?;
                if got[..KEPT] != drafted.fed[1..=KEPT] {
                    t.red
                        .push(format!("the verify's kept rows give {:?}", &got[..KEPT]));
                }
                s.commit(KEPT)?;
                t.runs[slot] = Some((&drafted, KEPT));
                if key.is_empty() {
                    t.step(s, beside)?;
                    t.step(s, slot)?;
                } else {
                    t.pass(s, key)?;
                }
                t.rounds(s, &[0, 1], 3)?;
                t.step(s, slot)?;
                let more = format!(" slot={slot} next={what}");
                ok &= t.verdict("a_verify_settles_first", case.load, &more);
            }
        }
        Ok(ok)
    }

    fn a_refused_pass_moves_nothing(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let none = u32::try_from(case.vocab)?;
        let alone = (0..2)
            .map(|i| Alone::of(s, vec![walk(PROMPTS[i], case.vocab, 83 + i)]))
            .collect::<Result<Vec<_>, _>>()?;
        let mut t = Together::default();
        for (slot, of) in alone.iter().enumerate() {
            t.open(s, slot, of)?;
        }
        t.rounds(s, &[0, 1], 2)?;
        let positions = |s: &mut S| -> Result<Vec<u32>, GateError> {
            let at = |slot| {
                s.select_slot(slot)?;
                Ok(s.pos())
            };
            (0..2).map(at).collect()
        };
        let before = positions(s)?;
        let next = [t.run(0)?, t.run(1)?].map(|(of, at)| &of.fed[at..]);
        let wide = [(0, &next[0][..2]), (1, &next[1][..SLOTS - 1])];
        let bad = [next[0][0], none];
        let refused = [
            (
                "no id of the vocabulary",
                s.step_slots(&[(1, &next[1][..1]), (0, &bad)]).err(),
            ),
            ("more rows than a pass holds", s.step_slots(&wide).err()),
            ("a slot past the plan", s.add_slots(SLOTS + 1).err()),
        ];
        let stood = positions(s)? == before && s.slots() == SLOTS;
        let mut named = true;
        for (what, e) in &refused {
            named &= e.is_some();
            let said = e.as_ref().map(ToString::to_string);
            println!(
                "a_refused_pass_moves_nothing {} {what}: {said:?}",
                case.load
            );
        }
        t.rounds(s, &[0, 1], 2)?;
        t.step(s, 1)?;
        let more = format!(" refused={named} stood={stood}");
        Ok(t.verdict("a_refused_pass_moves_nothing", case.load, &more) && named && stood)
    }

    fn a_slot_adds_its_launches(s: &mut S, case: &Case) -> Result<bool, GateError> {
        /// The entries of a delta layer's conv and of its gated norm.
        const CONV: &str = "kda_conv_prep";
        const NORM: &str = "gdn_norm_gate";
        s.model_mut().set_mode(StepMode::Graph);
        for slot in 0..SLOTS {
            s.select_slot(slot)?;
            s.reset()?;
        }
        let mut nodes = |key: Key<'_>| -> Result<i128, GateError> {
            Ok(i128::try_from(s.model_mut().capture_slots(key)?)?)
        };
        let one = [nodes(&[(0, 2)])?, nodes(&[(0, 3)])?, nodes(&[(0, 4)])?];
        // A unit of two rows shared by two slots.
        let split = nodes(&[(0, 1), (1, 1), (2, 1)])? - one[1];
        let keys: [(Key<'_>, usize, i128); 6] = [
            (&[(0, 1), (1, 1)], 0, 0),
            (&[(0, 1), (1, 2)], 1, 0),
            (&[(0, 2), (1, 1)], 1, 1),
            (&[(0, 2), (1, 2)], 2, 0),
            (&[(0, 1), (1, 3)], 2, 1),
            (&[(0, 1), (1, 1), (2, 1), (3, 1)], 2, 2),
        ];
        let mut ok = split > 0;
        for (key, base, shared) in keys {
            let (got, want) = (nodes(key)?, one[base] + shared * split);
            println!(
                "a_slot_adds_its_launches {} {key:?} nodes={got} want={want} {}",
                case.load,
                verdict(got == want)
            );
            ok &= got == want;
        }
        // Three rows are units of one and two: two gated norms a delta layer whoever's the rows are.
        let launched = |key: Key<'_>, entry: &str| -> Result<usize, GateError> {
            let nodes = s.model().slots_graph_nodes(key)?;
            let of = nodes.iter().filter_map(|n| n.kernel.as_ref());
            Ok(of.filter(|k| k.name.contains(entry)).count())
        };
        let counts = |key| Ok::<_, GateError>([launched(key, CONV)?, launched(key, NORM)?]);
        let ([conv, norm], [conv_each, norm_each]) =
            (counts(&[(0, 3)])?, counts(&[(0, 1), (1, 1), (2, 1)])?);
        let hoisted = conv > 0 && conv == norm && norm_each == norm && 2 * conv_each == 3 * conv;
        println!(
            "a_slot_adds_its_launches {} three rows of one slot: {conv} convs, {norm} gated norms; of three: \
             {conv_each}, {norm_each} {}",
            case.load,
            verdict(hoisted)
        );
        ok &= hoisted;
        println!(
            "a_slot_adds_its_launches {} one slot's 2, 3, 4 rows {one:?}, a shared unit {split} more {}",
            case.load,
            verdict(ok)
        );
        Ok(ok)
    }

    /// The load named `load` of `path` for `slots` sequences, half its experts on the host unless `card`.
    fn ask(path: &Path, load: &str) -> Result<Ask, GateError> {
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Tier::from_env()?.check_file(path, split.iter_kv().map(|(k, _)| k))?;
        let hp = Hparams::read(&split)?;
        let all = ((hp.n_layer - hp.dense_lead) * hp.experts.n_expert) as u64;
        let (cap, kv) = match load {
            "card" => (None, KvPair::F16),
            _ => (Some(all / 2), LATENT_KV),
        };
        let route = match load {
            "steered" => RouteDials::of(Some(BONUS), None),
            _ => RouteDials::OFF,
        };
        Ok(Ask {
            card: gate_card::room()?,
            ctx: CTX,
            place: PlanLevers {
                card_experts_cap: cap,
                ..PlanLevers::default()
            },
            host: HOST_CFG,
            residency: Residency::Off,
            kv,
            route,
            reseat: Some(0),
        })
    }

    /// The experts of `s` that lie on the host.
    fn on_the_host(s: &S) -> Result<usize, GateError> {
        let body = s.model().body(NAME)?;
        let slots = body.hybrid().slots();
        Ok((0..s.model().layers().len())
            .filter_map(|l| slots.row(l))
            .flatten()
            .filter(|&&at| at == HOST)
            .count())
    }

    fn open(path: &Path, load: &str) -> Result<S, GateError> {
        let planned = NonZeroUsize::new(SLOTS).ok_or("no slot")?;
        // The split load holds a verify too, so its pass and the verify share their buffers.
        let mut s = resident::<Cut>(path, ask(path, load)?, (planned, load == "split"))?;
        s.add_slots(SLOTS)?;
        let host = on_the_host(&s)?;
        println!("load {load} slots={} on_the_host={host}", s.slots());
        if (host == 0) != (load == "card") {
            return Err(format!("the {load} load's experts lie elsewhere").into());
        }
        Ok(s)
    }

    /// The common harness on the split load: two streams, one past a unit.
    struct Harness<'a> {
        path: &'a Path,
        prompts: [Vec<u32>; slots_gate::STREAMS],
    }

    impl SlotsAdapter for Harness<'_> {
        type Body = Body<Cut>;
        const STEPS: usize = 8;
        const TAIL: usize = 4;

        fn open(&self, slots: usize) -> Result<GpuModel<Body<Cut>>, GateError> {
            let slots = NonZeroUsize::new(slots).ok_or("a load of no slot")?;
            let s = resident::<Cut>(self.path, ask(self.path, "split")?, (slots, false))?;
            Ok(s.into_model())
        }

        fn rewind(&self, m: &mut GpuModel<Body<Cut>>) -> Result<(), GateError> {
            Ok(m.reset()?)
        }

        fn prompt(&self, m: &mut GpuModel<Body<Cut>>, stream: usize) -> Result<u32, GateError> {
            let ids = self.prompts.get(stream);
            let ids = ids.ok_or_else(|| format!("stream {stream} of the harness's two"))?;
            Ok(<Body<Cut> as Prompt>::prompt(m, ids)?)
        }

        fn state_hash(&self, m: &mut GpuModel<Body<Cut>>) -> Result<u64, GateError> {
            let pos = usize::try_from(m.pos())?;
            let mut h = Fnv1a64::default();
            for r in m.body(NAME)?.store_rows(m.gpu(), pos)? {
                h = r.bits.iter().fold(h, |h, w| h.bytes(&w.to_le_bytes()));
            }
            Ok(h.value())
        }

        /// The plan's words for a sequence: its stores ([`PlanInputs::seq_terms`]) and what [`price_slots`]
        /// counts beside them.
        fn seq_bytes_derived(&self, _m: &GpuModel<Body<Cut>>) -> Result<Derived, GateError> {
            let split =
                Split::open(self.path).map_err(|e| format!("open {}: {e}", self.path.display()))?;
            let mut inputs = PlanInputs::describe(&split)?;
            inputs.kv = inputs.kv.with_cache_kv(LATENT_KV)?;
            price_slots(&mut inputs)?;
            let stores = inputs.seq_terms().bytes(CTX as u64, 1);
            let rings = inputs.slot_reserve.each;
            Ok(Derived {
                bytes: usize::try_from(stores + rings)?,
                terms: format!("the plan's stores {stores} + the raw index rows {rings}"),
            })
        }

        fn plant_refusal(&self, m: &mut GpuModel<Body<Cut>>) -> Result<bool, GateError> {
            let (_, _, body) = m.body_parts(NAME)?;
            body.hybrid_mut()
                .plant_refusal("a planted refusal (the slots harness's seam)");
            Ok(true)
        }

        fn tier_poisoned(&self, m: &mut GpuModel<Body<Cut>>) -> Result<bool, GateError> {
            let (_, _, body) = m.body_parts(NAME)?;
            Ok(body.hybrid().refuse_if_poisoned("slots H5").is_err())
        }

        /// The way a seat steps them: one pass.
        fn step_all(
            &self,
            m: &mut GpuModel<Body<Cut>>,
            last: &[u32],
        ) -> Result<Vec<u32>, GpuError> {
            let rows: Vec<(usize, &[u32])> =
                last.iter().map(std::slice::from_ref).enumerate().collect();
            Ok(m.step_slots(&rows)?.ids)
        }
    }

    pub(super) fn run() -> Result<(), GateError> {
        let files: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
        if files.is_empty() {
            return Err(format!("{NAME} <a GGUF of the cut>…").into());
        }
        let mut ok = true;
        for path in &files {
            println!("file {}", path.display());
            let mut plain = None;
            let mut vocab = 0;
            for load in ["split", "card", "steered"] {
                let mut s = open(path, load)?;
                vocab = s.model().n_vocab()?;
                let steered = load == "steered";
                let case = Case {
                    load,
                    vocab,
                    plain: if steered { plain.take() } else { None },
                };
                for (name, loads, clause) in CLAUSES {
                    if loads.contains(&load) && tier::run_clause(name, Tag::SelfConsistency)? {
                        let pass = clause(&mut s, &case)?;
                        if !pass {
                            println!("clause {name} {load} FAIL");
                        }
                        ok &= pass;
                    }
                }
                if load == "split" {
                    s.model_mut().set_mode(StepMode::Graph);
                    plain = Some(Alone::of(&mut s, vec![walk(PROMPTS[1], vocab, 31)])?);
                }
            }
            if tier::run_clause("slots", Tag::SelfConsistency)? {
                let harness = Harness {
                    path,
                    prompts: [walk(40, vocab, 0), walk(530, vocab, 97)],
                };
                ok &= slots_gate::interleave(&harness)?.finish()?;
            }
        }
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }
}
