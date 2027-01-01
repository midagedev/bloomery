//! What a card's lent expert slots wait for before they hold their experts again.
//!
//! A long prompt borrows slots as plain memory and its launches write over them; the experts come back by copies that are
//! only enqueued when the call ends. Until those have landed the slot map names experts that are not there, so whoever
//! reads or moves the card's experts settles the loan first ([`Owed::settle`]), and is refused where it cannot be.
//!
//! The protocol around it is model checked (`proof/tla/LentSlots.tla`), and the tests here drive this record through every
//! short sequence of calls against the model's invariants.

/// What the lent slots still wait for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Owed {
    /// Nothing: every slot holds the expert the map names.
    #[default]
    Nothing,
    /// The end of the call that borrows them.
    GiveBack,
    /// Copies that are queued and that no wait has covered.
    Copies,
    /// Experts nothing brings back: the way back stopped before every copy was queued.
    Lost(String),
}

/// Why lent slots do not hold their experts.
#[derive(Debug, PartialEq, Eq)]
pub enum Unsettled<'a, E> {
    /// The call that borrows them has not ended.
    Open,
    /// The wait for the copies failed.
    Copies(E),
    /// The way back stopped, for this reason; no wait and no reset mends it.
    Lost(&'a str),
}

impl Owed {
    /// A call borrowed the slots: nothing but its end ([`Owed::gave_back`]) settles them.
    pub fn borrowed(&mut self) {
        *self = Owed::GiveBack;
    }

    /// The call's end `queued` the copies that bring the experts back, or stopped part-way.
    pub fn gave_back<E: ToString>(&mut self, queued: &Result<(), E>) {
        *self = match queued {
            Ok(()) => Owed::Copies,
            Err(e) => Owed::Lost(e.to_string()),
        };
    }

    /// Leave every slot with its expert: `land` waits for the copies on their way, if there are any, and says whether they
    /// did. `true` where it was called. What it refuses it refuses again on the next call, unless `land` then succeeds.
    pub fn settle<E>(
        &mut self,
        land: impl FnOnce() -> Result<(), E>,
    ) -> Result<bool, Unsettled<'_, E>> {
        match self {
            Owed::Nothing => Ok(false),
            Owed::GiveBack => Err(Unsettled::Open),
            Owed::Copies => {
                land().map_err(Unsettled::Copies)?;
                *self = Owed::Nothing;
                Ok(true)
            }
            Owed::Lost(why) => Err(Unsettled::Lost(why)),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

    use super::*;
    use crate::bulk::beside;

    const SLOTS: usize = 3;
    const UNITS: usize = 2;

    /// What a slot holds.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Slot {
        Expert,
        Scratch,
    }

    /// The copy lane: a failure stays on it until a call's end takes it, as `BulkLane` has it.
    #[derive(Default)]
    struct Lane {
        /// The slots whose copies are on their way, and whether each brings its expert.
        queued: Vec<(usize, bool)>,
        failed: bool,
    }

    struct Bulk {
        open: Option<Vec<usize>>,
        owed: Owed,
        lane: Lane,
        slots: [Slot; SLOTS],
    }

    /// A model's body as far as the loan goes. Its methods stand for those of the same names of the card's bodies.
    struct Body {
        bulk: Option<Bulk>,
        /// The stores stand at a position.
        held: bool,
        /// Something has cost the slots for good: an unwind or a failed way back.
        cause: bool,
    }

    /// Where a long prompt goes wrong.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Goes {
        Well,
        /// The slots are not lent.
        NotLent,
        /// Nothing behind the borrow works, ahead of the loan's record.
        NotBegun,
        /// The same, by an unwind.
        UnwindsUnbegun,
        /// The unit fails, or the caller stops the call ahead of it.
        Fails(usize),
        Unwinds(usize),
        /// A copy into a segment fails, which the call's end finds.
        BadCopy,
    }

    /// How the experts go back.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Returns {
        Well,
        /// The way back stops ahead of this slot.
        StopsAt(usize),
        /// This slot's copy fails.
        Fails(usize),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Event {
        /// A step, a pass or ubatches: any launch that reads the card's experts.
        Step,
        Long(Goes, Returns),
        Reset,
    }

    fn events() -> Vec<Event> {
        let goes = [
            Goes::Well,
            Goes::NotBegun,
            Goes::Fails(0),
            Goes::Fails(UNITS - 1),
            Goes::BadCopy,
        ];
        let returns = [
            Returns::Well,
            Returns::StopsAt(0),
            Returns::StopsAt(SLOTS - 2),
            Returns::Fails(SLOTS - 2),
        ];
        let long = goes
            .into_iter()
            .flat_map(|g| returns.map(|r| Event::Long(g, r)));
        // A call that lends nothing or unwinds has no way back.
        let short = [
            Goes::NotLent,
            Goes::UnwindsUnbegun,
            Goes::Unwinds(0),
            Goes::Unwinds(UNITS - 1),
        ]
        .map(|g| Event::Long(g, Returns::Well));
        [Event::Step, Event::Reset]
            .into_iter()
            .chain(short)
            .chain(long)
            .collect()
    }

    impl Bulk {
        fn settle(&mut self) -> Result<(), String> {
            let Bulk {
                owed, lane, slots, ..
            } = self;
            let land = || {
                for (s, good) in lane.queued.drain(..) {
                    if good {
                        slots[s] = Slot::Expert;
                    }
                    lane.failed |= !good;
                }
                if lane.failed { Err("a copy") } else { Ok(()) }
            };
            owed.settle(land)
                .map(drop)
                .map_err(|why| format!("{why:?}"))
        }

        fn end(&mut self, mut ran: Result<(), String>, returns: Returns) -> Result<(), String> {
            let lent = self.open.take().unwrap_or_default();
            if std::mem::take(&mut self.lane.failed) {
                ran = Err("a copy into a segment".to_owned());
            }
            let stops = match returns {
                Returns::StopsAt(i) => i,
                _ => lent.len(),
            };
            let copies = lent.iter().take(stops);
            (self.lane.queued).extend(copies.map(|&s| (s, returns != Returns::Fails(s))));
            let queued = if stops < lent.len() {
                Err("the way back")
            } else {
                Ok(())
            };
            self.owed.gave_back(&queued);
            ran.and(queued.map_err(str::to_owned))
        }
    }

    impl Body {
        fn new() -> Body {
            Body {
                bulk: Some(Bulk {
                    open: None,
                    owed: Owed::default(),
                    lane: Lane::default(),
                    slots: [Slot::Expert; SLOTS],
                }),
                held: true,
                cause: false,
            }
        }

        fn bulk(&mut self) -> &mut Bulk {
            self.bulk.as_mut().expect("the part is in the body")
        }

        fn settle(&mut self) -> Result<(), String> {
            let bulk = self.bulk();
            if bulk.open.is_some() {
                return Err("an open record".to_owned());
            }
            bulk.settle()
        }

        fn step(&mut self) -> Result<(), String> {
            self.settle()?;
            if !self.held {
                return Err("the stores stand nowhere".to_owned());
            }
            assert_eq!(
                self.bulk().slots,
                [Slot::Expert; SLOTS],
                "a launch read a slot that does not hold its expert"
            );
            Ok(())
        }

        fn reset(&mut self) -> Result<(), String> {
            self.settle()?;
            self.held = true;
            Ok(())
        }

        fn unit(&mut self, i: usize, goes: Goes, returns: Returns) -> Result<(), String> {
            let walk = |_: &mut Body, bulk: &mut Bulk| {
                if bulk.open.is_none() {
                    if goes == Goes::NotLent {
                        return Err("no slot".to_owned());
                    }
                    bulk.owed.borrowed();
                    let lent = Vec::from_iter(0..SLOTS - 1);
                    // The first copies go into the span.
                    for &s in &lent {
                        bulk.slots[s] = Slot::Scratch;
                    }
                    match goes {
                        Goes::UnwindsUnbegun => resume_unwind(Box::new(())),
                        Goes::NotBegun => {
                            bulk.open = Some(lent);
                            return bulk.end(Err("the first copies".to_owned()), returns);
                        }
                        _ => bulk.open = Some(lent),
                    }
                }
                let launch = |bulk: &mut Bulk, lent: &mut Vec<usize>| {
                    for &s in &*lent {
                        bulk.slots[s] = Slot::Scratch;
                    }
                    match goes {
                        Goes::Unwinds(at) if at == i => resume_unwind(Box::new(())),
                        Goes::Fails(at) if at == i => Err("a unit".to_owned()),
                        _ => Ok(()),
                    }
                };
                beside(bulk, |b| &mut b.open, launch).expect("the loan is open")?;
                bulk.lane.failed |= goes == Goes::BadCopy;
                Ok(())
            };
            beside(self, |b| &mut b.bulk, walk).expect("the part is in the body")
        }

        fn long(&mut self, goes: Goes, returns: Returns) -> Result<(), String> {
            self.settle()?;
            if !self.held {
                return Err("the stores stand nowhere".to_owned());
            }
            let ran = (0..UNITS).try_for_each(|i| self.unit(i, goes, returns));
            if self.bulk().open.is_none() {
                return ran;
            }
            let ran = self.bulk().end(ran, returns);
            self.held = ran.is_ok();
            ran
        }

        /// The event, and the model's invariants behind it (`proof/tla/LentSlots.tla`).
        fn run(&mut self, event: Event) {
            let gone = self.cause;
            let ran = match event {
                Event::Step => self.step(),
                Event::Reset => self.reset(),
                Event::Long(goes, returns) => {
                    let ran = catch_unwind(AssertUnwindSafe(|| self.long(goes, returns)));
                    let ran = ran.unwrap_or_else(|_| Err("unwound".to_owned()));
                    if ran.is_ok() {
                        // FailureIsTold
                        assert!(
                            goes == Goes::Well && !matches!(returns, Returns::StopsAt(_)),
                            "the call ended well"
                        );
                    }
                    ran
                }
            };
            // A call that lent nothing costs nothing.
            let lent = self.bulk().owed != Owed::Nothing;
            if let Event::Long(goes, returns) = event {
                let unwinds = matches!(goes, Goes::Unwinds(_) | Goes::UnwindsUnbegun);
                self.cause |= lent && (unwinds || returns != Returns::Well);
            }
            if gone {
                assert!(ran.is_err(), "lost slots are refused, by a reset too");
            }
            let bulk = self.bulk.as_ref().expect("the part is back on every path");
            // AllBack
            if bulk.owed == Owed::Nothing && bulk.open.is_none() {
                assert_eq!(bulk.slots, [Slot::Expert; SLOTS], "nothing is owed");
            }
        }

        /// What the next call finds: every slot with its expert, or a refusal that an unwind or a failed way back explains.
        fn at_rest(&mut self) {
            let settled = self.settle();
            // BackOrRefused and OnlyThen
            assert_eq!(settled.is_err(), self.cause, "{settled:?}");
            if settled.is_ok() {
                assert_eq!(self.bulk().slots, [Slot::Expert; SLOTS]);
                self.reset().expect("a reset takes the next sequence");
                self.step().expect("and a step runs");
            }
        }
    }

    /// Every sequence of up to three calls of any outcome keeps the model's invariants, whether or not the next call
    /// follows at once.
    #[test]
    fn every_short_sequence_of_calls_keeps_the_models_invariants() {
        let all = events();
        let mut ran = 0;
        let mut left = vec![Vec::new()];
        while let Some(sequence) = left.pop() {
            let replayed = catch_unwind(|| {
                let mut body = Body::new();
                for &e in &sequence {
                    body.run(e);
                }
                body.at_rest();
            });
            assert!(replayed.is_ok(), "the sequence {sequence:?}");
            ran += 1;
            if sequence.len() < 3 {
                left.extend(all.iter().map(|&e| [&sequence[..], &[e]].concat()));
            }
        }
        let n = all.len();
        assert_eq!(ran, 1 + n + n * n + n * n * n);
    }

    /// Copies that have not landed in time are refused, and settled by a later wait that finds them.
    #[test]
    fn copies_that_land_late_settle_later() {
        let mut owed = Owed::default();
        owed.borrowed();
        assert_eq!(owed.settle(|| Ok::<(), ()>(())), Err(Unsettled::Open));
        owed.gave_back(&Ok::<(), String>(()));
        assert_eq!(owed.settle(|| Err("late")), Err(Unsettled::Copies("late")));
        assert_eq!(owed.settle(|| Ok::<(), ()>(())), Ok(true));
        assert_eq!(owed.settle(|| Ok::<(), ()>(())), Ok(false));
    }
}
