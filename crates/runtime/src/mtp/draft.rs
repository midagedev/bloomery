//! [`MtpDraft`]: the runtime rule's [`Draft`] over a [`Host`]'s draft layer,
//! the window's host policy ([`Policy`]) driving the walks the host runs.

use super::host::{Host, On, Unit};
use super::{Chain, Exec, Fail, Join, Parked, Policy, Refused, Shape, WHAT, WalkMode};
use crate::prompt::CallEnd;
use crate::{Draft, TapNeed};

/// One drafted window as the draft saw it ([`MtpDraft::keep_windows`]): the
/// target's position before its verify, the proposal's ids and each one's
/// probability among the head's rows, how many of those ids the pass
/// verified (the width chooser's cut; the proposal's whole length when
/// nothing cut it) and how many of them the target kept.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowDraft {
    pub pos: u32,
    pub ids: Vec<u32>,
    pub p: Vec<f32>,
    /// The ids the pass verified, at most the proposal's length.
    pub width: usize,
    pub accepted: usize,
}

/// What [`MtpDraft::keep_windows`] keeps: the last proposal until its
/// accept, and every window since the last take.
struct Windows {
    pending: Option<(Vec<u32>, Vec<f32>)>,
    kept: Vec<WindowDraft>,
}

/// The MTP draft over a host's draft layer (the module doc): the host
/// policy of the windows ([`Policy`]: which rows wait, which walks run, the
/// refresh the next chain opens with) and the host that runs the walks —
/// which head its load opened, how the prompt is fed, the walks themselves. A
/// caller drives it as `Speculative<MtpDraft<H>, M>` with `M` = [`Host::WIDTH`]
/// + 1, which the target's `with_draft` holds to the draft's width.
pub struct MtpDraft<H: Host> {
    /// The prompt path.
    path: H::Path,
    head: H::Head,
    /// What the window knows between two calls, and every decision a call
    /// makes of it.
    policy: Policy<H::Arena>,
    /// The windows kept under [`MtpDraft::keep_windows`]; `None`, nothing
    /// is kept.
    windows: Option<Windows>,
    /// The last chain's probabilities, when it read them: a host whose
    /// readback holds them ([`Host::PROBS`]) behind the width chooser, or the
    /// kept windows.
    p: Vec<f32>,
}

impl<H: Host> MtpDraft<H> {
    /// The draft on a host whose load opened `head` (a row list or the full
    /// vocabulary), the prompt fed by `path`, the chains run in `mode`,
    /// `hidden_width` the values of one hidden row a walk reads, `store_rows`
    /// the rows one store walk takes: what the load's arena was made for, more
    /// than a proposal's ids and at most [`Host::STORE_ROWS`]. Load-time only.
    ///
    /// # Panics
    ///
    /// `store_rows` outside that range, by name.
    pub fn new(
        path: H::Path,
        head: H::Head,
        mode: WalkMode,
        hidden_width: usize,
        store_rows: usize,
    ) -> Self {
        let () = H::FITS;
        assert!(
            H::WIDTH < store_rows && store_rows <= H::STORE_ROWS,
            "{WHAT}: a store walk of {store_rows} rows; it takes more than {} and at most {}",
            H::WIDTH,
            H::STORE_ROWS
        );
        MtpDraft {
            path,
            head,
            policy: Policy::new(Shape {
                step: H::STEP_ARENA,
                verify: H::VERIFY_ARENA,
                mode,
                width: H::WIDTH,
                store_rows,
                hidden_width,
            }),
            windows: None,
            p: vec![0.0; H::WIDTH],
        }
    }

    /// Keep every drafted window from here on ([`WindowDraft`]): the chain
    /// hands back each id's probability, which its one readback already
    /// holds. Load-time only.
    pub fn keep_windows(&mut self) {
        self.windows = Some(Windows {
            pending: None,
            kept: Vec::new(),
        });
    }

    /// The windows kept since the last take, in order; empty when
    /// [`MtpDraft::keep_windows`] was never called.
    pub fn take_windows(&mut self) -> Vec<WindowDraft> {
        self.windows
            .as_mut()
            .map(|w| std::mem::take(&mut w.kept))
            .unwrap_or_default()
    }

    /// The join of the last call that continued a held sequence, once: a
    /// second take is `None` until another call joins.
    pub fn take_joined(&mut self) -> Option<Join> {
        self.policy.take_joined()
    }

    /// The head the load opened.
    #[must_use]
    pub fn head(&self) -> H::Head {
        self.head
    }

    /// The draft's own state started over: no refresh waits, no skip, the
    /// target's reset having emptied the draft's store. The session's reset
    /// calls it.
    pub fn restart(&mut self) {
        self.policy.restart();
        if let Some(w) = &mut self.windows {
            w.pending = None;
        }
    }

    /// The draft proposes nothing from the target's position `here` on
    /// ([`Policy::sit_out`]): the target's cache has room for one row there and
    /// not for a window's.
    pub fn sit_out(&mut self, here: u32) {
        self.policy.sit_out(here);
        if let Some(w) = &mut self.windows {
            w.pending = None;
        }
    }

    /// Whether the draft proposes nothing until the next prompt call from
    /// position 0 or a restart ([`Join::skipped`] names why).
    #[must_use]
    pub fn skipping(&self) -> bool {
        self.policy.skipping()
    }

    /// What the draft holds of the target's sequence between two calls, for
    /// the caller's sequence state ([`MtpDraft::unpark`] puts it back): the
    /// rows waiting for its next walk when they sit in the step's or the
    /// verify's arena ([`Host::STEP_ARENA`], [`Host::VERIFY_ARENA`]), or why
    /// it proposes nothing — its own skip, or rows a prompt call's arena
    /// holds, which a sequence state does not keep. The caller's state keeps
    /// the draft's store and those two arenas' rows with the positions they
    /// hold, so the walk after the put-back reads the rows it would have
    /// read; a host whose walk does not refuse an arena that holds other
    /// positions must not park.
    #[must_use]
    pub fn park(&self) -> Parked<H::Arena> {
        self.policy.park()
    }

    /// `p`, which [`MtpDraft::park`] took, back in place once the target's
    /// sequence stands where it stood then (the caller's state put back, the
    /// draft's store and the two arenas with it): the next call walks the
    /// waiting rows as it would have, or skips for the parked why, its
    /// [`Join`] naming it.
    pub fn unpark(&mut self, p: &Parked<H::Arena>) {
        self.policy.unpark(p);
        if let Some(w) = &mut self.windows {
            w.pending = None;
        }
    }

    /// The target cut back to `pos`, or a state put back as its first `pos`
    /// positions, where the host rejoined the draft to the sequence: its
    /// store holds every position below `pos` and the step's arena
    /// ([`Host::STEP_ARENA`]) the target's hidden row at `pos - 1`. The next
    /// call walks that row with the id it feeds at `pos` and drafts on, as
    /// after a plain step at `pos - 1`; nothing is skipped, and the next
    /// [`Join`] is the first since.
    pub fn rejoin(&mut self, pos: u32) {
        self.policy.rejoin(pos);
        if let Some(w) = &mut self.windows {
            w.pending = None;
        }
    }

    /// The target cut back to `pos` where the draft's store still holds the
    /// entry at `pos` itself ([`Policy::rejoin_through`]): the host kept the
    /// store through it, and the next call that stands at `pos` joins with no
    /// row to walk and drafts on from its own units. Nothing is skipped, and
    /// the next [`Join`] is the first since.
    pub fn rejoin_through(&mut self, pos: u32) {
        self.policy.rejoin_through(pos);
        if let Some(w) = &mut self.windows {
            w.pending = None;
        }
    }

    /// The window's policy, for a caller that runs the decisions itself on an
    /// executor of its own (`before_step`, `chain`, `prompt_start`, `unit`):
    /// the state a restart, an unpark or a rejoin also clears from the kept
    /// windows stays with [`MtpDraft`]'s own calls.
    pub fn policy_mut(&mut self) -> &mut Policy<H::Arena> {
        &mut self.policy
    }

    /// Whether the draft keeps its windows ([`MtpDraft::keep_windows`]): a
    /// chain then reads each id's probability.
    #[must_use]
    pub fn keeps_windows(&self) -> bool {
        self.windows.is_some()
    }

    /// The place a chain writes each id's probability to when the draft keeps
    /// its windows; `None` otherwise.
    pub fn kept_probs(&mut self) -> Option<&mut [f32]> {
        self.windows.is_some().then_some(&mut self.p[..])
    }

    /// The proposal `ids` a chain made, its probabilities in the draft's
    /// own `p`, kept until its accept under [`MtpDraft::keep_windows`].
    pub fn proposed(&mut self, ids: &[u32]) {
        if let Some(w) = &mut self.windows {
            w.pending = Some((ids.to_vec(), self.p[..ids.len()].to_vec()));
        }
    }

    /// The prompt call's one core ([`Draft::prompt`], and a host's own call
    /// that walks the draft on an executor of its own, a call with media rows
    /// among them): `x` is the executor of the call's walks, handed back to
    /// `call` — the target's prompt call of `ids` from `start` — with the
    /// sink that walks the draft over each unit as it completes, or `None`
    /// when the draft cannot join and the call is the target's alone. The
    /// join's walk runs on `x` before `call` does.
    ///
    /// # Errors
    ///
    /// The executor's, from the join's walk, a unit's, or `call`'s own.
    pub fn prompt_joined<X, R>(
        &mut self,
        x: &mut X,
        start: u32,
        ids: &[u32],
        call: impl FnOnce(
            &mut X,
            Option<&mut Unit<'_, H::Arena, <X as Exec<H::Arena>>::Err>>,
        ) -> Result<R, <X as Exec<H::Arena>>::Err>,
    ) -> Result<R, <X as Exec<H::Arena>>::Err>
    where
        X: Exec<H::Arena>,
    {
        let Some(mut join) = self.policy.prompt_start(x, start, ids)? else {
            return call(x, None);
        };
        let policy = &mut self.policy;
        let mut sink =
            |u: &mut dyn Exec<H::Arena, Err = <X as Exec<H::Arena>>::Err>,
             walk: H::Arena,
             first: u32,
             rows: usize| { policy.unit(&mut join, u, walk, first, rows) };
        call(x, Some(&mut sink))
    }
}

impl<H: Host> MtpDraft<H> {
    /// Preserve the prompt's waiting row before another resident sequence
    /// can overwrite its shared arena. The target is never run again.
    ///
    /// # Errors
    ///
    /// The host's copy.
    pub fn retain_prompt(&mut self, t: &mut H) -> Result<(), H::Error> {
        let pos = t.pos();
        self.policy
            .retain_prompt(pos, |walk, first, pos| {
                t.retain_prompt_row(walk, first, pos)
            })
            .map_err(Into::into)
    }

    /// [`Draft::prompt`] ending as `end` asks: the draft walked over the
    /// call's units as they complete whatever its end, the argmax after the
    /// last when the call runs the head.
    ///
    /// # Errors
    ///
    /// The host's, from the join's walk, a unit's or the call's own.
    pub fn prompt_call(
        &mut self,
        t: &mut H,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<Option<u32>, H::Error> {
        self.prompt_call_marked(t, ids, &[], end)
    }

    /// [`MtpDraft::prompt_call`] that leaves each of `marks` keepable on the
    /// target ([`Host::prompt_marked_with`]): the draft walks the call's
    /// units as it does with no mark.
    ///
    /// # Errors
    ///
    /// The host's, from the join's walk, a unit's or the call's own.
    pub fn prompt_call_marked(
        &mut self,
        t: &mut H,
        ids: &[u32],
        marks: &[u32],
        end: CallEnd,
    ) -> Result<Option<u32>, H::Error> {
        let (path, head, start) = (self.path, self.head, t.pos());
        t.prompt_scope(|t| {
            self.prompt_joined(&mut On { t, head }, start, ids, |on, sink| {
                on.t.prompt_marked_with(ids, marks, path, end, head, sink)
            })
        })
        .map_err(Into::into)
    }

    /// Before a plain step of `last` at the target's position: a refresh an
    /// earlier step or window left waiting reads an arena the step may
    /// overwrite (its own), so it is walked now, its last row `last` — a
    /// first step that continues the held sequence joins it here. A draft
    /// that cannot walk it skips, the [`Join`] naming why
    /// ([`MtpDraft::take_joined`]). A prompt call's anchor is left for
    /// [`Draft::stepped`]. A server seat calls it before each of its steps,
    /// and the width chooser makes the same walk through
    /// [`Draft::before_plain`] before each pass it holds back.
    ///
    /// # Errors
    ///
    /// The walk's.
    pub fn before_step(&mut self, t: &mut H, last: u32) -> Result<(), H::Error> {
        let pos = t.pos();
        let mut on = On { t, head: self.head };
        self.policy
            .before_step(&mut on, pos, last)
            .map_err(Into::into)
    }

    /// Before a chain at the target's position: the draft's store backed for
    /// the rows the chain writes ([`Host::back`]), asked before the policy
    /// takes the window's refresh. `false` when the store has no room: the
    /// draft skips ([`super::STORE_NO_ROOM`]), the window is as it stood, and
    /// the chain is none. `false` while the draft skips.
    ///
    /// # Errors
    ///
    /// The host's, for any failure that is not the memory running out.
    pub fn back_chain(&mut self, t: &mut H) -> Result<bool, H::Error> {
        let here = t.pos();
        let mut on = On { t, head: self.head };
        self.policy
            .backed_for_chain(&mut on, here)
            .map_err(Into::into)
    }

    /// The refusal the last skip for [`super::STORE_NO_ROOM`] was decided on, once: the card's own
    /// words, for the line that names the skip.
    pub fn take_skip_cause(&mut self) -> Option<String> {
        self.policy.take_skip_cause()
    }

    /// The chain `c` the policy decided, run on the target's selected
    /// sequence ([`Host::chain`]) into `out`, with each id's probability into
    /// the draft's own `p` when `read_p`, and kept ([`MtpDraft::proposed`]).
    ///
    /// # Errors
    ///
    /// The host's.
    pub fn run_chain(
        &mut self,
        t: &mut H,
        c: &Chain<H::Arena>,
        out: &mut [u32],
        read_p: bool,
    ) -> Result<usize, H::Error> {
        let n = t
            .chain(c, self.head, out, read_p.then_some(&mut self.p[..]))
            .map_err(Into::<H::Error>::into)?;
        self.proposed(&out[..n]);
        Ok(n)
    }
}

impl<H: Host> MtpDraft<H>
where
    H::Error: From<Refused>,
{
    /// The next refresh recorded for a verify of `rows` that ran from
    /// position `p0`, keeping its first `accepted` rows, `out` the id the
    /// pass took at each ([`Draft::accept`]), before the commit takes the
    /// rest back: the kept rows at the positions after the verify's first,
    /// each with the hidden row the verify's row before it wrote
    /// ([`Host::VERIFY_ARENA`]), the last row the id the pass took after
    /// the last kept row — the argmax on a greedy pass, the draw on a
    /// sampled one. What [`Draft::accept`] records, `p0` given by the caller
    /// that ran the verify.
    ///
    /// # Errors
    ///
    /// Refused by name: a verify that kept no row, and a window kept whose
    /// proposal the draft did not keep.
    pub fn record(
        &mut self,
        p0: u32,
        rows: &[u32],
        out: &[u32],
        accepted: usize,
    ) -> Result<(), H::Error> {
        self.policy.record(p0, rows, out, accepted)?;
        if let Some(w) = &mut self.windows {
            let (ids, p) = w.pending.take().ok_or_else(|| {
                Refused(format!(
                    "{WHAT}: an accept of a window whose proposal the draft did not keep"
                ))
            })?;
            w.kept.push(WindowDraft {
                pos: p0,
                ids,
                p,
                width: rows.len() - 1,
                accepted: accepted - 1,
            });
        }
        Ok(())
    }

    /// A plain row of `last` that a pass of several slots ran at the target's
    /// position `p0`, `next` the id taken after it, its rows waiting walked
    /// before the pass ([`MtpDraft::before_step`]): `next` at `p0 + 1`, with
    /// the hidden row the pass's row wrote ([`Host::VERIFY_ARENA`]), as
    /// the next refresh, the refresh [`Draft::stepped`] records after a step
    /// of its own arena. A window of depth zero in a pass of several slots
    /// and a seat's round of plain steps run as one pass both end here.
    ///
    /// # Errors
    ///
    /// Refused by name as [`MtpDraft::record`] refuses a verify that kept no
    /// row.
    pub fn passed_plain(&mut self, p0: u32, last: u32, next: u32) -> Result<(), H::Error> {
        Ok(self.policy.record(p0, &[last], &[next], 1)?)
    }

    /// One chain, one readback (the module doc): the recorded refresh's
    /// walk — its last row `last`, the token at the target's position, whose
    /// prediction is the first proposal — then own walks while the verify of
    /// the proposal fits the context and the proposal fits `out`: at most
    /// `out.len()` ids, so a caller caps a window's depth by the room it
    /// hands. No room is refused by name. The refresh's last row is `last`
    /// whatever the call that recorded it took there: a step tells the draft
    /// its argmax, and a sampled request feeds its draw. With `read_p`, each
    /// id's probability as the same readback holds it, into the draft's own
    /// `p`.
    fn chain(
        &mut self,
        t: &mut H,
        last: u32,
        out: &mut [u32],
        read_p: bool,
    ) -> Result<usize, H::Error> {
        if !self.back_chain(t)? {
            return Ok(0);
        }
        match self.policy.chain(t.pos(), t.ctx(), last, out.len())? {
            None => Ok(0),
            Some(c) => self.run_chain(t, &c, out, read_p),
        }
    }
}

impl<H: Host> Draft<H> for MtpDraft<H>
where
    H::Error: From<Refused>,
{
    /// The most ids a proposal holds: the host's [`Host::WIDTH`].
    const WIDTH: usize = H::WIDTH;
    const TAPS: TapNeed = TapNeed::Final;
    /// Each id past the first is one of the chain's own walks, which stop at
    /// the room the proposal is handed.
    const CHAIN: bool = true;

    /// The prompt through the target's own call, the draft walked over its
    /// units as they complete (the module doc): position 0 first — the
    /// target holds no hidden row before it — or, for a call that continues
    /// the held sequence, the rows the last call left waiting, the call's
    /// first id their last ([`Join`]); then every unit's rows from its second
    /// on, each with the hidden row its own arena holds for the position
    /// before it, the last unit's last row left for `begin`. A draft that
    /// cannot join skips: the target's call alone.
    fn prompt(&mut self, t: &mut H, ids: &[u32]) -> Result<u32, H::Error> {
        let next = self.prompt_call(t, ids, CallEnd::Argmax)?;
        Ok(next.ok_or_else(|| {
            Refused(format!(
                "{WHAT}: a prompt call that ends at the argmax gave no head token after the prompt"
            ))
        })?)
    }

    /// The next window's anchor: the target's own token `first` at the
    /// prompt's end, with the hidden row the prompt's last position wrote —
    /// unless a step since the prompt call already recorded one (the
    /// server's cut: the prompt less its last id, then the last id as a
    /// step, [`Draft::stepped`] recording the anchor the step's window
    /// proposes from).
    fn begin(&mut self, t: &H, _prompt: &[u32], first: u32) -> Result<(), H::Error> {
        Ok(self.policy.begin(t.pos(), first)?)
    }

    /// One chain, one readback ([`Host::chain`]); each id's
    /// probability read back only for the kept windows
    /// ([`MtpDraft::keep_windows`]).
    fn propose(&mut self, t: &mut H, last: u32, out: &mut [u32]) -> Result<usize, H::Error> {
        self.chain(t, last, out, self.windows.is_some())
    }

    /// The same chain with each proposed id's probability among the head's
    /// rows written to `p` beside it, from the readback that already holds
    /// it ([`Host::PROBS`]); a host whose readback holds none reports
    /// certainty, every 1.
    fn propose_p(
        &mut self,
        t: &mut H,
        last: u32,
        out: &mut [u32],
        p: &mut [f32],
    ) -> Result<usize, H::Error> {
        let n = self.chain(t, last, out, H::PROBS || self.windows.is_some())?;
        let places = p.len();
        let p = p.get_mut(..n).ok_or_else(|| {
            Refused(format!(
                "{WHAT}: a proposal of {n} ids into {places} probabilities"
            ))
        })?;
        if H::PROBS {
            p.copy_from_slice(&self.p[..n]);
        } else {
            p.fill(1.0);
        }
        Ok(n)
    }

    /// The last proposal was never verified: its kept window, if any, is
    /// dropped, so the next accept records the window that ran.
    fn unproposed(&mut self) {
        if let Some(w) = &mut self.windows {
            w.pending = None;
        }
    }

    /// The next refresh recorded before the commit takes the rejected rows
    /// back ([`MtpDraft::record`]), the verify's first position the one its
    /// rows stood the target past.
    fn accept(
        &mut self,
        t: &mut H,
        rows: &[u32],
        out: &[u32],
        accepted: usize,
    ) -> Result<(), H::Error> {
        self.record(t.pos() - rows.len() as u32, rows, out, accepted)
    }

    /// A plain step on `last`: the rows that waited for the next chain —
    /// the refresh an accept recorded, after a prompt call with no `begin`
    /// the anchor (`last` at the prompt's end), or on a first step at
    /// position 0 its row beside a zero hidden row — walked now, since
    /// the step's row follows them and the store must hold every position
    /// below the next chain's; then `next`, the id taken after the step, at
    /// the position after it, with the hidden row the step wrote
    /// ([`Host::STEP_ARENA`]), as the next refresh, its rows left for
    /// the call that walks them — the width chooser's hook
    /// ([`Draft::before_plain`]) or a seat's step before the next plain
    /// step, the next chain for its head, a continuing prompt's join — so
    /// the store never holds a position past the target's, which a
    /// sequence state needs. Refused by name when the waiting rows read
    /// the step's own arena, which the step has overwritten.
    fn stepped(&mut self, t: &mut H, last: u32, next: u32) -> Result<(), H::Error> {
        let pos = t.pos();
        let mut on = On { t, head: self.head };
        self.policy
            .stepped(&mut on, pos, last, next)
            .map_err(Fail::lift)
    }

    /// The waiting rows walked before the chooser's held pass steps the
    /// target ([`MtpDraft::before_step`]: the step would overwrite the
    /// arena they read); nothing waits, and this does nothing, on every
    /// pass that runs a proposal.
    fn before_plain(&mut self, t: &mut H, last: u32) -> Result<(), H::Error> {
        self.before_step(t, last)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::fmt;
    use std::io::{Read, Write};
    use std::rc::Rc;

    use super::*;
    use crate::mock::{Mock, MockError, rule};
    use crate::mtp::{Hidden, HostSink, Walk, side};
    use crate::seqbytes::StateFault;
    use crate::{Advance, Out, Speculative, Target, Verify, Want};

    /// The arena kinds of a host whose prompt runs through ubatches, its verify
    /// through the pass arena and its plain step through the step's.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Ar {
        Step,
        Pass,
        Ubatch,
    }

    /// The head a host's chains run.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Head(u8);

    /// Where a walk's hidden rows come from, as the host saw them.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Rd {
        /// Rows from the caller: how many values.
        Host(usize),
        /// The arena `walk`'s rows from its row `first` on.
        Target(Ar, usize),
    }

    /// One call a host heard, in order.
    #[derive(Clone, Debug, PartialEq)]
    enum Ev {
        /// The prompt scope entered (`true`) or left (`false`).
        Scope(bool),
        Held,
        Walk {
            head: Option<Head>,
            mode: WalkMode,
            pos0: u32,
            tokens: Vec<u32>,
            hidden: Rd,
        },
        Chain {
            refresh: Vec<u32>,
            own: usize,
            head: Head,
            read_p: bool,
        },
        Prompt {
            ids: usize,
            end: CallEnd,
            sink: bool,
        },
        Retain(Ar, usize, u32),
    }

    fn walk(head: Option<Head>, mode: WalkMode, pos0: u32, tokens: &[u32], hidden: Rd) -> Ev {
        Ev::Walk {
            head,
            mode,
            pos0,
            tokens: tokens.to_vec(),
            hidden,
        }
    }

    const STORE: WalkMode = WalkMode::Store;
    const HEAD: Head = Head(7);
    /// The prompt every test feeds: nine ids at positions 0..9.
    const IDS: [u32; 9] = [10, 11, 12, 13, 14, 15, 16, 17, 18];
    /// Values of one hidden row the host's draft reads.
    const HIDDEN: usize = 2;

    /// What a host's calls fail with before the target wraps it.
    #[derive(Debug, PartialEq)]
    struct Cause(&'static str);

    #[derive(Debug)]
    enum RigError {
        Mock(MockError),
        Refused(String),
        Cause(&'static str),
    }

    impl fmt::Display for RigError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match self {
                RigError::Mock(e) => e.fmt(f),
                RigError::Refused(s) => f.write_str(s),
                RigError::Cause(s) => f.write_str(s),
            }
        }
    }

    impl std::error::Error for RigError {}

    impl From<MockError> for RigError {
        fn from(e: MockError) -> RigError {
            RigError::Mock(e)
        }
    }

    impl From<Refused> for RigError {
        fn from(e: Refused) -> RigError {
            RigError::Refused(e.0)
        }
    }

    impl From<Cause> for RigError {
        fn from(e: Cause) -> RigError {
            RigError::Cause(e.0)
        }
    }

    /// What the host and the executors it hands a prompt call's sink share:
    /// the log of what they heard, the positions the draft's store holds, and
    /// the walk that fails.
    #[derive(Default)]
    struct Shared {
        log: RefCell<Vec<Ev>>,
        store: Cell<usize>,
        fail_walks: Cell<bool>,
        /// The draft layer's rows and the target's arenas, for a rig that models them
        /// ([`Rig::modelled`]); `None` for the rest, whose chain proposes constants.
        model: RefCell<Option<Model>>,
    }

    impl Shared {
        /// A walk as the host runs it: refused when it starts past the store
        /// or when told to fail, else the store holds the positions through
        /// its last row.
        fn walk(&self, head: Option<Head>, w: &Walk<'_, Ar>) -> Result<(), Cause> {
            if self.fail_walks.get() {
                return Err(Cause("the host refused the walk"));
            }
            if w.pos0 as usize > self.store.get() {
                return Err(Cause("a walk from past the draft's store"));
            }
            let hidden = match w.hidden {
                Hidden::Host(v) => Rd::Host(v.len()),
                Hidden::Target { walk, first } => Rd::Target(walk, first),
            };
            self.log
                .borrow_mut()
                .push(walk(head, w.mode, w.pos0, w.tokens, hidden));
            if let Some(m) = self.model.borrow_mut().as_mut() {
                m.walked(w);
            }
            self.store.set(w.pos0 as usize + w.tokens.len());
            Ok(())
        }

        fn take(&self) -> Vec<Ev> {
            std::mem::take(&mut *self.log.borrow_mut())
        }
    }

    /// The walks a prompt call's sink runs on: an executor of one unit.
    struct Unit4(Rc<Shared>);

    impl Exec<Ar> for Unit4 {
        type Err = Cause;

        fn walk(&mut self, w: &Walk<'_, Ar>) -> Result<(), Cause> {
            self.0.walk(None, w)
        }

        fn held(&mut self) -> Result<usize, Cause> {
            Ok(self.0.store.get())
        }
    }

    /// One hidden row of the model below: two integers a float holds exactly.
    type Row = [f32; HIDDEN];

    /// What the draft layer's store holds for one position: the token the position was walked with
    /// and the hidden row it read, as the row's key. A walk writes it and a chain reads every one
    /// below the refresh, as the layer's attention reads its keys and values.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    struct Entry {
        tok: u32,
        hid: u64,
    }

    /// Bytes of one entry in a side: its token and its row's key.
    const ENTRY_BYTES: usize = 4 + 8;

    /// Rows each arena of the model holds.
    const ARENA_ROWS: usize = 8;

    fn mix(a: u64, b: u64) -> u64 {
        let mut z = a
            .wrapping_add(b.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The target's final hidden row after the ids `hist`: a function of all of them, as the
    /// row of a position is of the sequence through it.
    fn row_of(hist: &[u32]) -> Row {
        let h = hist.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &id| {
            (h ^ u64::from(id)).wrapping_mul(0x0100_0000_01b3)
        });
        [(h & 0xFF_FFFF) as f32, ((h >> 24) & 0xFF_FFFF) as f32]
    }

    /// A row as the number it holds.
    fn key(r: &Row) -> u64 {
        (r[0] as u64) | ((r[1] as u64) << 24)
    }

    /// A draft layer that reads what it was given: its store ([`Entry`] a position), the target's
    /// arenas (the hidden row each row of a call left, [`row_of`] of the sequence through it) and
    /// a chain whose proposal is a function of the store, the waiting rows' tokens and hidden
    /// rows and the position. The proposal is the mock target's own next id (`rule`) bent by that
    /// state on about one id in three, so the target keeps some proposals and refuses others,
    /// and a draft restored wrongly proposes other ids than one restored right.
    #[derive(Debug)]
    struct Model {
        kv: Vec<Entry>,
        arena: [Vec<Row>; 3],
        /// Each chain's proposal, in order.
        proposals: Vec<Vec<u32>>,
    }

    impl Model {
        fn new() -> Model {
            Model {
                kv: Vec::new(),
                arena: std::array::from_fn(|_| vec![[0.0; HIDDEN]; ARENA_ROWS]),
                proposals: Vec::new(),
            }
        }

        /// Row `i` of the hidden rows a walk reads.
        fn hidden(&self, h: &Hidden<'_, Ar>, i: usize) -> Row {
            match *h {
                Hidden::Host(v) => {
                    let mut r = [0.0; HIDDEN];
                    if let Some(from) = v.get(i * HIDDEN..(i + 1) * HIDDEN) {
                        r.copy_from_slice(from);
                    }
                    r
                }
                Hidden::Target { walk, first } => self.arena[walk as usize][first + i],
            }
        }

        /// A walk ran: the store holds its rows from `pos0` on.
        fn walked(&mut self, w: &Walk<'_, Ar>) {
            self.kv.truncate(w.pos0 as usize);
            for (i, &tok) in w.tokens.iter().enumerate() {
                let hid = key(&self.hidden(&w.hidden, i));
                self.kv.push(Entry { tok, hid });
            }
        }

        /// The target's call left the hidden rows of positions `first ..` of `hist` in `arena`.
        fn left(&mut self, arena: Ar, hist: &[u32], first: usize, n: usize) {
            for i in 0..n {
                self.arena[arena as usize][i] = row_of(&hist[..=first + i]);
            }
        }

        /// A chain: the refresh walked into the store, then `n` ids from what the store holds.
        fn chain(&mut self, c: &Chain<Ar>, n: usize) -> Vec<u32> {
            let r = &c.refresh;
            self.kv.truncate(r.pos0 as usize);
            for (i, &tok) in r.tokens.iter().enumerate() {
                let hid = key(&self.arena[r.walk as usize][r.first + i]);
                self.kv.push(Entry { tok, hid });
            }
            let digest = self.kv.iter().enumerate().fold(0u64, |d, (p, e)| {
                mix(mix(d, (p as u64) ^ (u64::from(e.tok) << 32)), e.hid)
            });
            let here = self.kv.len();
            let mut a = *r.tokens.last().expect("a refresh of at least one row");
            let mut b = match r.tokens.len().checked_sub(2) {
                Some(i) => r.tokens[i],
                None => r.pos0.checked_sub(1).map_or(0, |p| self.kv[p as usize].tok),
            };
            (0..n)
                .map(|i| {
                    let mut id = rule(here + i, a, b);
                    if mix(digest, i as u64 + 1).is_multiple_of(3) {
                        id = (id + 1) % 5;
                    }
                    (a, b) = (id, a);
                    id
                })
                .collect()
        }
    }

    /// How a modelled rig puts a draft side back: right, or one of the wrong ways a restored
    /// draft has to be told from a right one.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Restore {
        Right,
        /// The waiting rows' hidden rows written one row late.
        RowShifted,
        /// The last position's keys and values not put back, the draft holding its count.
        KvShort,
        /// The draft's store claimed one position past what the side held.
        HeldPlusOne,
    }

    /// The arena codes of a modelled rig's side.
    const STEP_CODE: u8 = 0;
    const PASS_CODE: u8 = 1;

    fn code(a: Ar) -> u8 {
        match a {
            Ar::Step => STEP_CODE,
            Ar::Pass => PASS_CODE,
            Ar::Ubatch => 2,
        }
    }

    fn arena_of(c: u8) -> Option<(Ar, usize)> {
        match c {
            STEP_CODE => Some((Ar::Step, 1)),
            PASS_CODE => Some((Ar::Pass, ARENA_ROWS)),
            _ => None,
        }
    }

    /// The positions a side of `parked` holds for a store of `held` on a sequence of `at`: none
    /// for a draft that is off, never past the sequence.
    fn side_held(parked: &Parked<Ar>, held: usize, at: u32) -> usize {
        if parked.skip.is_some() {
            0
        } else {
            held.min(at as usize)
        }
    }

    /// The rows a side's waiting rows name.
    fn waiting_rows(parked: &Parked<Ar>) -> usize {
        side::waiting(parked).iter().map(|&(_, _, n)| n).sum()
    }

    /// A side read back: the positions it holds, the parked state, the waiting rows' hidden rows
    /// and the store's entries.
    struct SideRead {
        held: usize,
        parked: Parked<Ar>,
        rows: Vec<Row>,
        kv: Vec<Entry>,
    }

    fn read_side(at: u32, r: &mut dyn Read) -> Result<SideRead, StateFault> {
        let mut w = [0u8; 4];
        r.read_exact(&mut w)?;
        let held = u32::from_le_bytes(w);
        if held > at {
            return Err(StateFault::Format(format!(
                "the draft's store holds {held} positions of a sequence of {at}"
            )));
        }
        let parked = side::take(r, at, arena_of)?;
        if parked.skip.is_some() && held != 0 {
            return Err(StateFault::Format(
                "a draft that is off holds a store".to_owned(),
            ));
        }
        let mut rows = Vec::new();
        for _ in 0..waiting_rows(&parked) {
            let mut row = [0.0f32; HIDDEN];
            for v in &mut row {
                r.read_exact(&mut w)?;
                *v = f32::from_le_bytes(w);
            }
            rows.push(row);
        }
        let mut kv = Vec::new();
        for _ in 0..held {
            let mut e = [0u8; ENTRY_BYTES];
            r.read_exact(&mut e)?;
            kv.push(Entry {
                tok: u32::from_le_bytes(e[..4].try_into().expect("four bytes")),
                hid: u64::from_le_bytes(e[4..].try_into().expect("eight bytes")),
            });
        }
        Ok(SideRead {
            held: held as usize,
            parked,
            rows,
            kv,
        })
    }

    /// A host with no card: the mock target (greedy, with a position and a
    /// context) beside a draft whose walks, chains and prompt units are
    /// recorded. `PROBS` is whether its chain's readback holds probabilities.
    struct Rig<const PROBS: bool> {
        target: Mock,
        shared: Rc<Shared>,
        /// A prompt call that ends at the argmax gives none.
        no_token: bool,
        /// How a modelled rig puts a draft side back.
        restore: Restore,
    }

    impl<const PROBS: bool> Rig<PROBS> {
        fn new() -> Self {
            Rig {
                target: Mock::new(),
                shared: Rc::new(Shared::default()),
                no_token: false,
                restore: Restore::Right,
            }
        }

        /// A rig whose draft layer reads what it was given ([`Model`]): its walks write a store
        /// and the target's calls leave hidden rows in arenas, and its chain proposes from them.
        fn modelled() -> Self {
            let rig = Rig::new();
            *rig.shared.model.borrow_mut() = Some(Model::new());
            rig
        }

        /// The target's hidden rows of `n` positions from `first`, left in `arena` by the call
        /// just run (`hist` the ids it holds).
        fn left(&self, arena: Ar, hist: &[u32], first: usize, n: usize) {
            if let Some(m) = self.shared.model.borrow_mut().as_mut() {
                m.left(arena, hist, first, n);
            }
        }

        fn take(&self) -> Vec<Ev> {
            self.shared.take()
        }
    }

    impl<const PROBS: bool> Target for Rig<PROBS> {
        type Error = RigError;

        fn pos(&self) -> u32 {
            self.target.pos()
        }

        fn ctx(&self) -> u32 {
            self.target.ctx()
        }

        fn prompt(&mut self, ids: &[u32], want: Want) -> Result<Out<'_>, RigError> {
            Ok(self.target.prompt(ids, want)?)
        }

        fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, RigError> {
            let mut hist = self.target.history().to_vec();
            hist.push(id);
            self.left(Ar::Step, &hist, hist.len() - 1, 1);
            Ok(self.target.step(id, want)?)
        }

        fn keepable(&self, n: u32) -> u32 {
            self.target.keepable(n)
        }

        fn cut(&mut self, n: u32) -> Result<(), RigError> {
            Ok(self.target.cut(n)?)
        }

        fn reset(&mut self) -> Result<(), RigError> {
            Ok(self.target.reset()?)
        }
    }

    impl<const PROBS: bool> Verify for Rig<PROBS> {
        const MAX_ROWS: usize = 4;

        fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], RigError> {
            let out = self.target.verify(rows)?;
            let hist = self.target.history().to_vec();
            self.left(Ar::Pass, &hist, hist.len() - M, M);
            Ok(out)
        }

        fn commit(&mut self, accepted: usize) -> Result<(), RigError> {
            Ok(self.target.commit(accepted)?)
        }
    }

    impl<const PROBS: bool> Host for Rig<PROBS> {
        const WIDTH: usize = 3;
        const WALK_ROWS: usize = 4;
        const STORE_ROWS: usize = 8;
        const PROBS: bool = PROBS;

        type Arena = Ar;
        const STEP_ARENA: Ar = Ar::Step;
        const VERIFY_ARENA: Ar = Ar::Pass;
        type Path = ();
        type Head = Head;
        type Cause = Cause;

        fn held(&self) -> Result<usize, Cause> {
            self.shared.log.borrow_mut().push(Ev::Held);
            Ok(self.shared.store.get())
        }

        fn walk(&mut self, w: &Walk<'_, Ar>, head: Head) -> Result<(), Cause> {
            self.shared.walk(Some(head), w)
        }

        fn chain(
            &mut self,
            c: &Chain<Ar>,
            head: Head,
            out: &mut [u32],
            p: Option<&mut [f32]>,
        ) -> Result<usize, Cause> {
            let n = 1 + c.own;
            self.shared.log.borrow_mut().push(Ev::Chain {
                refresh: c.refresh.tokens.clone(),
                own: c.own,
                head,
                read_p: p.is_some(),
            });
            if let Some(m) = self.shared.model.borrow_mut().as_mut() {
                if c.refresh.pos0 as usize > self.shared.store.get() {
                    return Err(Cause("a walk from past the draft's store"));
                }
                let ids = m.chain(c, n);
                out[..n].copy_from_slice(&ids);
                self.shared.store.set(m.kv.len());
                m.proposals.push(ids);
            } else {
                for (i, o) in out[..n].iter_mut().enumerate() {
                    *o = 100 + i as u32;
                }
            }
            if let Some(p) = p {
                if !PROBS {
                    return Err(Cause(
                        "a chain's probabilities: the readback holds ids alone",
                    ));
                }
                for (i, v) in p[..n].iter_mut().enumerate() {
                    *v = 0.5 - i as f32 / 10.0;
                }
            }
            Ok(n)
        }

        fn prompt_with(
            &mut self,
            ids: &[u32],
            _path: (),
            end: CallEnd,
            _head: Head,
            sink: Option<&mut HostSink<'_, Self>>,
        ) -> Result<Option<u32>, Cause> {
            self.shared.log.borrow_mut().push(Ev::Prompt {
                ids: ids.len(),
                end,
                sink: sink.is_some(),
            });
            let mut sink = sink;
            let mut argmax = 0;
            for run in ids.chunks(4) {
                let first = self.target.pos();
                argmax = self
                    .target
                    .prompt(run, Want::Argmax)
                    .map_err(|_| Cause("the target's prompt failed"))?
                    .argmax();
                // A run of one id is a decode step of the target, whose row is the step arena's;
                // the modelled rig says so, the other rigs keep their one prompt arena.
                let arena = if run.len() == 1 && self.shared.model.borrow().is_some() {
                    Ar::Step
                } else {
                    Ar::Ubatch
                };
                let hist = self.target.history().to_vec();
                self.left(arena, &hist, first as usize, run.len());
                if let Some(sink) = sink.as_deref_mut() {
                    sink(&mut Unit4(self.shared.clone()), arena, first, run.len())?;
                }
            }
            Ok((end.head() && !self.no_token).then_some(argmax))
        }

        fn retain_prompt_row(&mut self, walk: Ar, first: usize, pos: u32) -> Result<(), Cause> {
            self.shared
                .log
                .borrow_mut()
                .push(Ev::Retain(walk, first, pos));
            if let Some(m) = self.shared.model.borrow_mut().as_mut() {
                m.arena[Ar::Step as usize][0] = m.arena[walk as usize][first];
            }
            Ok(())
        }

        /// The store's entries, the waiting rows' hidden rows and the policy part, for a rig that
        /// models them: the form is a count of positions, the policy part ([`side`]), a row of
        /// [`HIDDEN`] floats a waiting row and an [`ENTRY_BYTES`] entry a position.
        fn side_len(&self, parked: &Parked<Ar>) -> Option<u64> {
            let model = self.shared.model.borrow();
            model.as_ref()?;
            let held = side_held(parked, self.shared.store.get(), self.target.pos());
            Some(
                4 + side::len(parked)
                    + (waiting_rows(parked) * HIDDEN * 4) as u64
                    + (held * ENTRY_BYTES) as u64,
            )
        }

        fn side_save(&self, parked: &Parked<Ar>, out: &mut dyn Write) -> Result<(), StateFault> {
            let model = self.shared.model.borrow();
            let m = model
                .as_ref()
                .ok_or_else(|| StateFault::Engine("an unmodelled rig has no side".to_owned()))?;
            let held = side_held(parked, self.shared.store.get(), self.target.pos());
            out.write_all(&(held as u32).to_le_bytes())?;
            side::put(out, parked, code)?;
            for (arena, first, n) in side::waiting(parked) {
                for r in first..first + n {
                    for v in m.arena[arena as usize][r] {
                        out.write_all(&v.to_le_bytes())?;
                    }
                }
            }
            for p in 0..held {
                let e = m.kv.get(p).copied().unwrap_or_default();
                out.write_all(&e.tok.to_le_bytes())?;
                out.write_all(&e.hid.to_le_bytes())?;
            }
            Ok(())
        }

        fn side_check(&self, at: u32, side: &[u8]) -> Result<(), StateFault> {
            let mut r = side;
            read_side(at, &mut r)?;
            if r.is_empty() {
                Ok(())
            } else {
                Err(StateFault::Format(format!(
                    "{} bytes left after the draft's side",
                    r.len()
                )))
            }
        }

        fn side_restore(
            &mut self,
            at: u32,
            input: &mut dyn Read,
        ) -> Result<Parked<Ar>, StateFault> {
            let read = read_side(at, input)?;
            let mut model = self.shared.model.borrow_mut();
            let m = model
                .as_mut()
                .ok_or_else(|| StateFault::Engine("an unmodelled rig has no side".to_owned()))?;
            let mut kv = read.kv;
            if self.restore == Restore::KvShort
                && let Some(last) = kv.last_mut()
            {
                *last = Entry::default();
            }
            let mut k = 0;
            for (arena, first, n) in side::waiting(&read.parked) {
                for r in first..first + n {
                    let to = r + usize::from(self.restore == Restore::RowShifted);
                    m.arena[arena as usize][to] = read.rows[k];
                    k += 1;
                }
            }
            m.kv = kv;
            let held = read.held + usize::from(self.restore == Restore::HeldPlusOne);
            self.shared.store.set(held);
            Ok(read.parked)
        }

        fn prompt_scope<R>(&mut self, call: impl FnOnce(&mut Self) -> R) -> R {
            self.shared.log.borrow_mut().push(Ev::Scope(true));
            let r = call(self);
            self.shared.log.borrow_mut().push(Ev::Scope(false));
            r
        }
    }

    /// The store rows [`draft`] opens with: narrower than the rig's widest
    /// ([`Host::STORE_ROWS`]).
    const STORE_ROWS_OPENED: usize = 4;

    fn draft<const PROBS: bool>() -> MtpDraft<Rig<PROBS>> {
        MtpDraft::new((), HEAD, WalkMode::Graph, HIDDEN, STORE_ROWS_OPENED)
    }

    /// The walks a prompt of [`IDS`] in units of four rows runs to fill the
    /// store: position 0's row beside the zero row, then every row after it
    /// but the last through the unit that holds its hidden row.
    fn fill() -> Vec<Ev> {
        let w = |pos0, tokens: &[u32]| walk(None, STORE, pos0, tokens, Rd::Target(Ar::Ubatch, 0));
        vec![
            walk(None, STORE, 0, &[10], Rd::Host(HIDDEN)),
            w(1, &[11, 12, 13, 14]),
            w(5, &[15, 16, 17, 18]),
        ]
    }

    /// A draft after the prompt of [`IDS`] and its `begin`, the host's log
    /// taken.
    fn begun<const PROBS: bool>() -> (MtpDraft<Rig<PROBS>>, Rig<PROBS>, u32) {
        let (mut d, mut t) = (draft::<PROBS>(), Rig::<PROBS>::new());
        let first = d.prompt(&mut t, &IDS).unwrap();
        d.begin(&t, &IDS, first).unwrap();
        t.take();
        (d, t, first)
    }

    #[test]
    fn a_prompt_call_walks_the_draft_over_each_unit() {
        let (mut d, mut t) = (draft::<false>(), Rig::<false>::new());
        let first = d.prompt(&mut t, &IDS).unwrap();
        let mut want = vec![
            Ev::Scope(true),
            Ev::Prompt {
                ids: 9,
                end: CallEnd::Argmax,
                sink: true,
            },
        ];
        want.splice(2..2, fill());
        want.push(Ev::Scope(false));
        assert_eq!(t.take(), want);
        let target_alone = Mock::new().prompt(&IDS, Want::Argmax).unwrap().argmax();
        assert_eq!((first, t.pos()), (target_alone, 9));
        d.begin(&t, &IDS, first).unwrap();
    }

    /// A call marked inside it runs a part to the mark on a host that keeps no
    /// point inside a call (the default), the part before the last unread, and
    /// the draft's walks are the unmarked call's; a mark at the call's end is
    /// the end, and no mark is the call of [`Host::prompt_with`].
    ///
    /// Mutant: a part that ends as the call does, a mark at the end cut as a
    /// part of its own, or the sink dropped on the first part.
    #[test]
    fn a_marked_prompt_call_runs_a_part_to_each_mark_and_walks_the_same_units() {
        let (mut d, mut t) = (draft::<false>(), Rig::<false>::new());
        let first = d
            .prompt_call_marked(&mut t, &IDS, &[4, 9], CallEnd::Argmax)
            .unwrap();
        let w = |pos0, tokens: &[u32]| walk(None, STORE, pos0, tokens, Rd::Target(Ar::Ubatch, 0));
        let part = |ids, end| Ev::Prompt {
            ids,
            end,
            sink: true,
        };
        assert_eq!(
            t.take(),
            vec![
                Ev::Scope(true),
                part(4, CallEnd::Unread),
                walk(None, STORE, 0, &[10], Rd::Host(HIDDEN)),
                w(1, &[11, 12, 13, 14]),
                part(5, CallEnd::Argmax),
                w(5, &[15, 16, 17, 18]),
                Ev::Scope(false),
            ]
        );
        let whole = Mock::new().prompt(&IDS, Want::Argmax).unwrap().argmax();
        assert_eq!((first, t.pos()), (Some(whole), 9));
        d.begin(&t, &IDS, whole).unwrap();
        let (mut d, mut t) = (draft::<false>(), Rig::<false>::new());
        assert_eq!(
            d.prompt_call_marked(&mut t, &IDS, &[], CallEnd::Argmax)
                .unwrap(),
            Some(whole)
        );
        let mut want = vec![Ev::Scope(true), part(9, CallEnd::Argmax)];
        want.splice(2..2, fill());
        want.push(Ev::Scope(false));
        assert_eq!(t.take(), want);
    }

    #[test]
    #[should_panic(expected = "marks go ascending")]
    fn a_mark_outside_the_call_is_the_callers_breach() {
        let (mut d, mut t) = (draft::<false>(), Rig::<false>::new());
        let _ = d.prompt_call_marked(&mut t, &IDS, &[10], CallEnd::Argmax);
    }

    #[test]
    fn a_prompt_call_that_ends_unread_gives_no_token_and_still_fills_the_store() {
        let (mut d, mut t) = (draft::<false>(), Rig::<false>::new());
        assert_eq!(d.prompt_call(&mut t, &IDS, CallEnd::Unread).unwrap(), None);
        let log = t.take();
        assert!(log.contains(&Ev::Prompt {
            ids: 9,
            end: CallEnd::Unread,
            sink: true
        }));
        assert_eq!(
            log.iter().filter(|e| matches!(e, Ev::Walk { .. })).count(),
            3
        );
        t.no_token = true;
        let e = draft::<false>().prompt(&mut t, &IDS).unwrap_err();
        assert!(
            matches!(&e, RigError::Refused(s) if s.starts_with("MTP window:") && s.contains("head token")),
            "{e}"
        );
    }

    #[test]
    fn a_held_pass_walks_the_waiting_rows() {
        let (mut d, mut t, first) = begun::<false>();
        d.before_plain(&mut t, first).unwrap();
        assert_eq!(
            t.take(),
            [
                Ev::Held,
                walk(Some(HEAD), STORE, 9, &[first], Rd::Target(Ar::Ubatch, 0))
            ]
        );
        // Nothing waits any more: a second hook walks nothing.
        d.before_plain(&mut t, first).unwrap();
        assert_eq!(t.take(), []);
    }

    #[test]
    fn a_continuing_prompt_joins_the_draft_inside_the_prompt_scope() {
        let (mut d, mut t, first) = begun::<false>();
        let more = [first, 21, 22];
        d.prompt_call(&mut t, &more, CallEnd::Argmax).unwrap();
        assert_eq!(
            t.take(),
            [
                Ev::Scope(true),
                Ev::Held,
                walk(Some(HEAD), STORE, 9, &[first], Rd::Target(Ar::Ubatch, 0)),
                Ev::Prompt {
                    ids: 3,
                    end: CallEnd::Argmax,
                    sink: true
                },
                walk(None, STORE, 10, &[21, 22], Rd::Target(Ar::Ubatch, 0)),
                Ev::Scope(false),
            ]
        );
        let join = d.take_joined().unwrap();
        assert_eq!((join.start, join.caught_up, join.skipped), (9, 1, None));
    }

    #[test]
    fn a_drafted_window_is_kept_with_its_probabilities_and_what_the_target_took() {
        let (mut d, mut t, first) = begun::<true>();
        d.keep_windows();
        let (mut out, mut p) = ([0u32; 3], [0f32; 3]);
        let n = d.propose_p(&mut t, first, &mut out, &mut p).unwrap();
        assert_eq!((n, out, p), (3, [100, 101, 102], [0.5, 0.4, 0.3]));
        assert_eq!(
            t.take(),
            [Ev::Chain {
                refresh: vec![first],
                own: 2,
                head: HEAD,
                read_p: true
            }]
        );
        let rows = [first, 100, 101, 102];
        let taken = t.verify(rows).unwrap();
        d.accept(&mut t, &rows, &taken, 3).unwrap();
        t.commit(3).unwrap();
        assert_eq!(
            d.take_windows(),
            [WindowDraft {
                pos: 9,
                ids: vec![100, 101, 102],
                p: vec![0.5, 0.4, 0.3],
                width: 3,
                accepted: 2,
            }]
        );
        assert!(d.take_windows().is_empty());
        // The window kept is the one the accept saw: an accept with no
        // proposal behind it is refused by name.
        let e = d.accept(&mut t, &[first, 100], &[100, 101], 2).unwrap_err();
        assert!(
            matches!(&e, RigError::Refused(s) if s.contains("proposal the draft did not keep")),
            "{e}"
        );
    }

    #[test]
    fn a_proposal_reads_probabilities_only_where_the_readback_holds_them() {
        let (mut d, mut t, first) = begun::<false>();
        let (mut out, mut p) = ([0u32; 3], [0f32; 3]);
        assert_eq!(d.propose_p(&mut t, first, &mut out, &mut p).unwrap(), 3);
        assert_eq!(p, [1.0; 3]);
        assert!(matches!(
            t.take().as_slice(),
            [Ev::Chain { read_p: false, .. }]
        ));
        let (mut d, mut t, first) = begun::<true>();
        d.propose_p(&mut t, first, &mut out, &mut p).unwrap();
        assert_eq!(p, [0.5, 0.4, 0.3]);
        // The room the caller hands caps the chain's own walks.
        let (mut d, mut t, first) = begun::<true>();
        let mut short = [0u32; 2];
        assert_eq!(d.propose(&mut t, first, &mut short).unwrap(), 2);
        assert!(matches!(t.take().as_slice(), [Ev::Chain { own: 1, .. }]));
        let mut p2 = [0f32; 1];
        let (mut d, mut t, first) = begun::<true>();
        let e = d.propose_p(&mut t, first, &mut short, &mut p2).unwrap_err();
        assert!(
            matches!(&e, RigError::Refused(s) if s.contains("2 ids into 1 probabilities")),
            "{e}"
        );
        // A host whose readback holds ids alone refuses the kept windows' probabilities.
        let (mut d, mut t, first) = begun::<false>();
        d.keep_windows();
        let e = d.propose(&mut t, first, &mut out).unwrap_err();
        assert!(
            matches!(e, RigError::Cause(s) if s.contains("ids alone")),
            "{e}"
        );
    }

    #[test]
    fn a_failed_walk_and_a_refusal_both_end_the_call_as_the_hosts_error() {
        let (mut d, mut t, first) = begun::<false>();
        t.shared.fail_walks.set(true);
        let e = d.before_plain(&mut t, first).unwrap_err();
        assert!(
            matches!(e, RigError::Cause("the host refused the walk")),
            "{e}"
        );
        let (mut d, mut t, first) = begun::<false>();
        t.shared.fail_walks.set(true);
        let e = d.stepped(&mut t, first, 1).unwrap_err();
        assert!(matches!(e, RigError::Cause(_)), "{e}");

        // A refusal of the policy is the host's error through `From<Refused>`.
        let (mut d, mut t) = (draft::<false>(), Rig::<false>::new());
        let e = d.begin(&t, &IDS, 1).unwrap_err();
        assert!(
            matches!(&e, RigError::Refused(s) if s.contains("a prompt the draft never saw")),
            "{e}"
        );
        let first = d.prompt(&mut t, &IDS).unwrap();
        d.begin(&t, &IDS, first).unwrap();
        t.target.step(first, Want::Argmax).unwrap();
        d.stepped(&mut t, first, 4).unwrap();
        t.target.step(4, Want::Argmax).unwrap();
        let e = d.stepped(&mut t, 4, 2).unwrap_err();
        assert!(
            matches!(&e, RigError::Refused(s) if s.contains("the step's own arena")),
            "{e}"
        );
    }

    #[test]
    fn a_parked_draft_keeps_what_waits_and_an_unpark_drops_the_kept_proposal() {
        let (mut d, mut t, first) = begun::<true>();
        d.keep_windows();
        let parked = d.park();
        // A prompt call's anchor sits in a prompt arena, which a park does not keep.
        assert!(parked.next.is_none() && parked.skip.is_some());
        let mut copied = Vec::new();
        d.retain_prompt(&mut t).unwrap();
        copied.extend(t.take());
        assert_eq!(copied, [Ev::Retain(Ar::Ubatch, 0, 9)]);
        let mut out = [0u32; 3];
        let n = d.propose(&mut t, first, &mut out).unwrap();
        assert!(d.keeps_windows());
        assert!(d.windows.as_ref().unwrap().pending.is_some());
        d.unpark(&parked);
        assert!(d.windows.as_ref().unwrap().pending.is_none());
        d.proposed(&out[..n]);
        assert!(d.windows.as_ref().unwrap().pending.is_some());
        d.restart();
        assert!(d.windows.as_ref().unwrap().pending.is_none());
        assert!(d.take_windows().is_empty());
    }

    /// The walks a call's own executor ran, as the host's own sink would see
    /// them: the join's and each unit's, on the one executor.
    struct Own(Vec<Ev>);

    impl Exec<Ar> for Own {
        type Err = Cause;

        fn walk(&mut self, w: &Walk<'_, Ar>) -> Result<(), Cause> {
            let hidden = match w.hidden {
                Hidden::Host(v) => Rd::Host(v.len()),
                Hidden::Target { walk, first } => Rd::Target(walk, first),
            };
            self.0.push(walk(None, w.mode, w.pos0, w.tokens, hidden));
            Ok(())
        }

        fn held(&mut self) -> Result<usize, Cause> {
            Ok(9)
        }
    }

    #[test]
    fn a_call_on_an_executor_of_its_own_joins_and_walks_each_unit_on_it() {
        let mut d = draft::<false>();
        let mut x = Own(Vec::new());
        let ids = [10, 11, 12, 13, 14];
        let ran = d
            .prompt_joined(&mut x, 0, &ids, |x, sink| {
                let sink = sink.expect("a draft at position 0 joins");
                sink(x, Ar::Ubatch, 0, 3)?;
                sink(x, Ar::Ubatch, 3, 2)?;
                Ok(2)
            })
            .unwrap();
        assert_eq!(ran, 2);
        assert_eq!(
            x.0,
            [
                walk(None, STORE, 0, &[10], Rd::Host(HIDDEN)),
                walk(None, STORE, 1, &[11, 12, 13], Rd::Target(Ar::Ubatch, 0)),
                walk(None, STORE, 4, &[14], Rd::Target(Ar::Ubatch, 0)),
            ]
        );
        // A draft that cannot join is handed no sink: the call is the target's alone.
        let mut d = draft::<false>();
        let mut x = Own(Vec::new());
        let none = d
            .prompt_joined(&mut x, 5, &ids, |_, sink| Ok(sink.is_none()))
            .unwrap();
        assert!(none && x.0.is_empty());
    }

    #[test]
    fn a_store_walk_takes_the_rows_the_draft_was_opened_with() {
        let mut d = draft::<false>();
        let mut x = Own(Vec::new());
        let ids: Vec<u32> = (10..20).collect();
        d.prompt_joined(&mut x, 0, &ids, |x, sink| {
            sink.expect("a draft at position 0 joins")(x, Ar::Ubatch, 0, 10)?;
            Ok(())
        })
        .unwrap();
        let w = |pos0, tokens: &[u32], first| {
            walk(None, STORE, pos0, tokens, Rd::Target(Ar::Ubatch, first))
        };
        assert_eq!(
            x.0,
            [
                walk(None, STORE, 0, &[10], Rd::Host(HIDDEN)),
                w(1, &[11, 12, 13, 14], 0),
                w(5, &[15, 16, 17, 18], 4),
                w(9, &[19], 8),
            ]
        );
    }

    #[test]
    #[should_panic(expected = "MTP window: a store walk of 9 rows")]
    fn a_draft_opened_past_the_hosts_widest_store_walk_is_refused_by_name() {
        let _ = MtpDraft::<Rig<false>>::new((), HEAD, WalkMode::Graph, HIDDEN, 9);
    }

    #[test]
    #[should_panic(expected = "MTP window: a store walk of 3 rows")]
    fn a_draft_opened_under_a_proposals_rows_is_refused_by_name() {
        let _ = MtpDraft::<Rig<false>>::new((), HEAD, WalkMode::Graph, HIDDEN, 3);
    }

    // ---- a restored side drafts what a never-saved run drafts ----------------------------------

    /// The window over the modelled rig, as a server drives it: `WIDTH + 1` rows a pass.
    type Window4 = Speculative<MtpDraft<Rig<false>>, 4>;

    /// One pass as a run saw it: where it stood, what the draft proposed, how many of its rows
    /// the target kept and the ids it took.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Pass {
        at: u32,
        proposed: Vec<u32>,
        kept: usize,
        rows: usize,
        taken: Vec<u32>,
    }

    /// How a run goes on from a cut: the next pass from the token waiting, or a prompt call of
    /// that token and these ids first (a request that continues the sequence).
    #[derive(Clone, Copy, Debug)]
    enum Goes {
        Pass,
        Prompt(&'static [u32]),
    }

    /// A drafted run over a modelled rig: the window, the target and the token waiting to be fed.
    struct Run {
        window: Window4,
        t: Rig<false>,
        last: u32,
    }

    /// What a run holds at a cut: the target's half is its ids, the draft's the side it writes.
    struct Cut {
        at: u32,
        last: u32,
        hist: Vec<u32>,
        side: Vec<u8>,
    }

    impl Run {
        /// The prompt of [`IDS`] and the draft's `begin`.
        fn start() -> Run {
            let (mut window, mut t) = (Window4::new(draft::<false>()), Rig::<false>::modelled());
            let first = window.prompt(&mut t, &IDS).unwrap();
            window.begin(&t, &IDS, first).unwrap();
            Run {
                window,
                t,
                last: first,
            }
        }

        fn pass(&mut self) -> Pass {
            let mut taken = Vec::new();
            let c = self
                .window
                .pass(&mut self.t, self.last, &mut taken)
                .unwrap();
            self.last = *taken.last().expect("a pass keeps a row");
            let proposed = if c.proposed {
                let model = self.t.shared.model.borrow();
                model.as_ref().unwrap().proposals.last().unwrap().clone()
            } else {
                Vec::new()
            };
            Pass {
                at: c.pos,
                proposed,
                kept: c.kept,
                rows: c.rows,
                taken,
            }
        }

        fn passes(&mut self, n: usize) -> Vec<Pass> {
            (0..n).map(|_| self.pass()).collect()
        }

        /// The run goes on from a cut for `n` passes.
        fn goes(&mut self, how: Goes, n: usize) -> Vec<Pass> {
            if let Goes::Prompt(more) = how {
                let (ids, first) = self.prompt_call(more);
                self.begin(&ids, first);
            }
            self.passes(n)
        }

        /// A prompt call of the waiting token and `more`, the draft not yet told it ended: the
        /// call's ids and its pick.
        fn prompt_call(&mut self, more: &[u32]) -> (Vec<u32>, u32) {
            let ids: Vec<u32> = [self.last]
                .into_iter()
                .chain(more.iter().copied())
                .collect();
            let first = self.window.prompt(&mut self.t, &ids).unwrap();
            (ids, first)
        }

        /// The draft told the prompt call of `ids` ended on `first`, which waits to be fed.
        fn begin(&mut self, ids: &[u32], first: u32) {
            self.window.begin(&self.t, ids, first).unwrap();
            self.last = first;
        }

        /// The sequence as a state would hold it now: the target's ids and the draft's side.
        fn cut(&self) -> Cut {
            let parked = self.window.draft().park();
            assert!(
                parked.skip.is_none(),
                "a cut where the draft is off: {parked:?}"
            );
            let len = self
                .t
                .side_len(&parked)
                .expect("a modelled rig writes a side");
            let mut side = Vec::new();
            self.t.side_save(&parked, &mut side).unwrap();
            assert_eq!(
                side.len() as u64,
                len,
                "the side's length is what it reports"
            );
            Cut {
                at: self.t.pos(),
                last: self.last,
                hist: self.t.target.history().to_vec(),
                side,
            }
        }

        /// A new window over a new rig put where `cut` stood: the target's ids fed back, the side
        /// checked and restored the way `how` says, the draft taking up what the side parked.
        fn restored(cut: &Cut, how: Restore) -> Run {
            let (mut window, mut t) = (Window4::new(draft::<false>()), Rig::<false>::modelled());
            t.restore = how;
            Target::prompt(&mut t, &cut.hist, Want::Argmax).unwrap();
            t.side_check(cut.at, &cut.side).expect("a side that checks");
            let parked = t.side_restore(cut.at, &mut cut.side.as_slice()).unwrap();
            window.draft_mut().unpark(&parked);
            Run {
                window,
                t,
                last: cut.last,
            }
        }
    }

    /// Where two byte strings first differ, or that one ends first.
    fn first_difference(a: &[u8], b: &[u8]) -> String {
        match a.iter().zip(b).position(|(x, y)| x != y) {
            Some(i) => format!("byte {i}"),
            None => format!("one ends at {}, the other at {}", a.len(), b.len()),
        }
    }

    /// What differs between a run that was never saved and one restored from its cut, going on
    /// by `how` for as many passes as the straight run made: the side the restored run writes
    /// again, and the first pass whose proposal or kept rows differ.
    #[derive(Debug, Default)]
    struct Told {
        resaved: Option<String>,
        pass: Option<String>,
    }

    impl Told {
        fn is_clean(&self) -> bool {
            self.resaved.is_none() && self.pass.is_none()
        }
    }

    /// The straight run to the cut after `before` passes (a prompt's own cut for 0, which keeps
    /// the prompt's waiting row), the cut it holds there and the `tail` passes it makes after.
    fn straight(before: usize, how: Goes, tail: usize) -> (Cut, Vec<Pass>) {
        let mut run = Run::start();
        run.passes(before);
        if before == 0 {
            run.window.draft_mut().retain_prompt(&mut run.t).unwrap();
        }
        let cut = run.cut();
        let after = run.goes(how, tail);
        (cut, after)
    }

    fn told(straight: &(Cut, Vec<Pass>), how: Goes, restore: Restore) -> Told {
        let (cut, want) = straight;
        let mut run = Run::restored(cut, restore);
        let mut told = Told::default();
        let again = run.cut();
        if again.side != cut.side {
            told.resaved = Some(format!(
                "the side saved again after the restore is not the side restored: {}",
                first_difference(&cut.side, &again.side)
            ));
        }
        let got = run.goes(how, want.len());
        if let Some(i) = (0..want.len()).find(|&i| got[i] != want[i]) {
            told.pass = Some(format!(
                "pass {i} after the cut at position {}: the saved run proposed {:?} and kept {} of {} rows, \
                 the restored run proposed {:?} and kept {} of {}",
                cut.at,
                want[i].proposed,
                want[i].kept,
                want[i].rows,
                got[i].proposed,
                got[i].kept,
                got[i].rows
            ));
        }
        told
    }

    /// Passes the runs make after a cut.
    const TAIL: usize = 12;

    /// The cuts the tests use: after the prompt (its waiting row kept), after the first window the
    /// target refused part of, after the first it kept whole, and in the middle of the run.
    fn cuts() -> [(&'static str, usize); 4] {
        let probe = Run::start().passes(24);
        let refused = probe
            .iter()
            .position(|p| p.kept < p.rows)
            .expect("a refused window");
        let whole = probe
            .iter()
            .position(|p| p.kept == p.rows)
            .expect("a kept window");
        [
            ("after the prompt", 0),
            ("after a window the target refused part of", refused + 1),
            ("after a window the target kept whole", whole + 1),
            ("in the middle of the run", 12),
        ]
    }

    /// The modelled draft is right on some ids and wrong on others, or no comparison could tell a
    /// draft from garbage: over the straight run the target kept some of what it proposed and
    /// refused some, and the proposals are not all one id.
    #[test]
    fn the_modelled_draft_is_kept_in_part() {
        let passes = Run::start().passes(24);
        let (proposed, kept): (usize, usize) = passes
            .iter()
            .filter(|p| !p.proposed.is_empty())
            .fold((0, 0), |(n, k), p| (n + p.rows - 1, k + p.kept - 1));
        assert!(
            0 < kept && kept < proposed,
            "{kept} of {proposed} proposed ids kept"
        );
        let ids: std::collections::BTreeSet<u32> = passes
            .iter()
            .flat_map(|p| p.proposed.iter().copied())
            .collect();
        assert!(ids.len() > 1, "proposals of {ids:?}");
        let rows: Vec<usize> = passes.iter().map(|p| p.kept).collect();
        assert!(rows.contains(&1) && rows.contains(&4), "kept rows {rows:?}");
    }

    /// A restored MTP side drafts what a never-saved run drafts: at the cuts of [`cuts`], a
    /// state written by `side_save`, checked, put back into a new rig and taken up by a new
    /// window proposes the same ids and has the target keep the same rows as the straight run,
    /// going on by a pass and by a prompt call that continues the sequence (a request). The
    /// fixture's real draft keeps none of what it proposes, so no gate on a device can tell a
    /// right restore from one whose every proposal is refused; here the target keeps what the
    /// right state proposes and refuses what a wrong state proposes.
    ///
    /// Mutants: the waiting hidden rows written one row late, the last position's keys and
    /// values not put back, the draft's store claimed one position past the side's
    /// ([`a_wrong_restore_is_told_from_a_right_one`]).
    #[test]
    fn a_restored_side_drafts_what_a_never_saved_run_drafts() {
        for how in [Goes::Pass, Goes::Prompt(&[3, 4])] {
            for (when, before) in cuts() {
                let run = straight(before, how, TAIL);
                let t = told(&run, how, Restore::Right);
                assert!(t.is_clean(), "{how:?} {when}: {t:?}");
                assert!(
                    run.1.iter().any(|p| p.kept > 1),
                    "{how:?} {when}: the straight run's tail keeps some proposal"
                );
            }
        }
    }

    /// The comparison is a test of the restore: each wrong way of putting a side back is told
    /// from the right one. The rows written one row late and the last position's keys and values
    /// missing change what the draft proposes (and what the target keeps) at every cut, and the
    /// side saved again shows them. The store claimed one position past the side's is a count the
    /// next walk overwrites, so the draft proposes the same ids; the side saved again shows it
    /// where more than one row waits (the count is held to the sequence's own positions, and with
    /// one waiting row the store already stands at the sequence's last position).
    #[test]
    fn a_wrong_restore_is_told_from_a_right_one() {
        for how in [Goes::Pass, Goes::Prompt(&[3, 4])] {
            for (when, before) in cuts() {
                let run = straight(before, how, TAIL);
                for wrong in [Restore::RowShifted, Restore::KvShort] {
                    let t = told(&run, how, wrong);
                    assert!(
                        t.pass.is_some(),
                        "{how:?} {wrong:?} {when}: the proposals are told: {t:?}"
                    );
                    assert!(
                        t.resaved.is_some(),
                        "{how:?} {wrong:?} {when}: the side saved again is told: {t:?}"
                    );
                }
                let waiting = match before {
                    0 => 1,
                    n => Run::start().passes(n)[n - 1].kept,
                };
                let t = told(&run, how, Restore::HeldPlusOne);
                assert!(
                    t.pass.is_none(),
                    "{how:?} {when}: a count the next walk overwrites: {t:?}"
                );
                assert_eq!(
                    t.resaved.is_some(),
                    waiting > 1,
                    "{how:?} {when}, {waiting} waiting rows: the count past the side shows in the side saved again only with more than one: {t:?}"
                );
            }
        }
    }

    /// A cut where the draft holds only the last unit of a prompt call of one id (a decode step of
    /// the target, in the step arena), no refresh waiting, before the call's `begin`: the policy
    /// part carries the unit, and a restored draft takes it up and drafts what the straight run
    /// drafts. Mutant: `unpark` leaving the last unit out (the restored `begin` finds a prompt the
    /// draft never saw).
    #[test]
    fn a_restored_side_holding_only_a_prompts_last_unit_drafts_what_a_never_saved_run_drafts() {
        let mut run = Run::start();
        run.passes(3);
        let (ids, first) = run.prompt_call(&[]);
        let parked = run.window.draft().park();
        assert!(
            parked.next.is_none() && parked.last_unit == Some((Ar::Step, 1)),
            "a unit and no refresh: {parked:?}"
        );
        let cut = run.cut();
        run.begin(&ids, first);
        let want = run.passes(TAIL);
        assert!(
            want.iter().any(|p| p.kept > 1),
            "the straight run keeps some proposal"
        );
        let mut restored = Run::restored(&cut, Restore::Right);
        restored.begin(&ids, first);
        assert_eq!(restored.passes(TAIL), want);
        let mut wrong = Run::restored(&cut, Restore::RowShifted);
        wrong.begin(&ids, first);
        assert_ne!(
            wrong.passes(TAIL),
            want,
            "a row put back one row late is told"
        );
    }
}
