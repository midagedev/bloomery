//! The seats' MTP drafts, one a resident slot ([`SlotDrafts`]): each slot's
//! prompt, steps, passes and reset through the shared window
//! ([`app::mtp::MtpDraft`]) when the seat drives one, the session's own calls
//! when it does not. A seat holds one [`SlotDrafts`] beside its session and
//! forwards the [`Seat`](bloomery_gpu_gates::bind::Seat) calls that move
//! positions to it, each naming the slot the session has selected: a call
//! acts on that slot's entry alone. A round of several slots' drafted passes
//! takes every busy slot's window out of the table at once
//! (`serve_seats::rounds::pass_rows_one_pass`).
//!
//! The table never selects and nothing in it moves on a select: the seat
//! selects through the session, the draft's device side (its store and the
//! arenas its waiting rows sit in) travelling with the slot's sequence, and
//! the slot's entry stays where it is, so the slot's next call drafts as if
//! no other slot had run. The seat opens each slot's draft (its prompt path
//! and step mode are the seat's), and the table drives it.
//!
//! The draft rejoins a sequence where its last call left it, or where the
//! body kept its side. A seat whose saved state keeps the draft's side (its
//! store and the arenas its waiting rows sit in) parks the slot's draft with
//! the state ([`SlotDrafts::park`]) and puts it back with it
//! ([`SlotDrafts::unpark`]), so a returning sequence drafts as if no other
//! had run. After a cut, or a state put back as its prefix, a seat whose
//! body kept the draft's store below the kept position and the target's
//! hidden row before it rejoins the slot's draft there
//! ([`SlotDrafts::rejoin`]); a seat whose cut keeps the draft's store through the entry at the cut
//! position (the target's own keep is one position less, so the next prompt call re-feeds the id
//! that entry was written for and its pass writes the hidden row the entry after it reads) rejoins
//! through it ([`SlotDrafts::rejoin_through`]), the keep and the cut of that rule one owner here
//! for the qwen3 and hybrid seats ([`SlotDrafts::keep_through`], [`SlotDrafts::cut_through`]);
//! otherwise it turns the slot's draft off
//! ([`SlotDrafts::turn_off`]): every call on that slot is the session's own
//! until the slot's next reset, and each prompt call (or the first step when
//! the call is empty) prints an `mtp prompt` record that names why.
//!
//! The drafts of the token history (`runtime::Lookup`, `BLOOMERY_DRAFT=lookup`,
//! and `runtime::Recall`, `BLOOMERY_DRAFT=recall`) have one owner too,
//! [`HistoryDrafts`]: they need no weights and no draft side in the body, only
//! a body whose session verifies rows, so every seat whose body has a
//! multi-row pass serves one through this one type, the MTP table
//! ([`SlotDrafts::lookup`]) and the served draft (`served::ServedDraft`)
//! alike. The owner drives a draft through [`HistoryDraft`] and holds its
//! pass width as the type of its window, so a history draft is a type and
//! its rule, never a copy of the owner.

use app::mtp::{MtpBody, MtpDraft, Parked, ParkedBytes, SlotWalks, SlotWindow, prompt_media};
use app::{Draw, Keep, Prompt, RoundWindow, RowsLog, Session, SessionError};
use bloomery_gpu::GpuModel;
use bloomery_gpu::best;
use bloomery_gpu::checkpoint::bytes;
use bloomery_gpu::draft::SlotDraft;
use bloomery_gpu::model::{Rollback, Rows, SlotRows, Slots};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_gates::bind::call_token;
use bloomery_gpu_gates::record::{self, Record};
use runtime::prompt::CallEnd;
use runtime::stores::PASS_ROWS;
use runtime::width::{Choosing, Chosen, Clock, Mode as WidthMode, Rule as WidthRule, Wall};
use runtime::{
    Advance, Argmax, BestPick, Committed, Draft, Drawn, HistoryDraft, Lookup, Pick, Plain,
    RowLogits, Rule, Speculative, Target, Verify, Want, WidthError, Widths, Window,
};
use serve::{DraftProps, Drafted, EngineProps, Sampler};

use super::rounds::{RoundDrafts, RoundRow};

/// The rows a lookup pass verifies: the token at the target's position and
/// the lookup's one proposed id (its `WIDTH` + 1, which
/// [`Session::with_draft`] holds it to).
pub(crate) const LOOKUP_ROWS: usize = 2;

/// The selected slot's token history, for a target that keeps one: the ids
/// of the positions before the target's, in order.
pub(crate) type History<T> = fn(&T) -> Option<&[u32]>;

/// How a lookup pass takes each verified row's id.
pub(crate) enum Taking<'a> {
    /// The row's argmax.
    Argmax,
    /// A request's draw ([`Drawn`]): the row's argmax unread where the draw
    /// takes it, else its own id from the row, read as its best logits
    /// (compact pairs when the sampler supports
    /// [`serve::SamplerDraw::sample_best`], falling back to the scattered
    /// best row) where the draw reads only those ([`reads_best`], the second
    /// field), or whole.
    Drawn(&'a mut dyn BestPick, bool),
}

/// Bridges a `serve::Sampler` and its pass `history` to [`runtime::BestPick`]
/// so both single-slot passes ([`SlotDrafts::pass_sampled`]) and multi-slot
/// rounds (`rounds::pass_slots_round`) sample directly from compact best pairs
/// when supported, falling back to the scattered best row, or to the row whole
/// where the sampler asks for it ([`serve::SamplerDraw::reads_whole`]).
pub(crate) struct SampleRow<'a> {
    pub(crate) sampler: &'a mut Sampler,
    pub(crate) history: &'a mut Vec<u32>,
}

impl BestPick for SampleRow<'_> {
    fn takes_argmax(&self) -> bool {
        self.sampler.takes_argmax()
    }

    fn took(&mut self, argmax: u32) {
        self.sampler.took(argmax);
        self.history.push(argmax);
    }

    fn take_argmax(&mut self, argmax: u32) -> bool {
        let takes = self.sampler.take_argmax(argmax);
        if takes {
            self.history.push(argmax);
        }
        takes
    }

    fn ends_pass(&mut self) -> bool {
        self.sampler.ends_pass()
    }

    fn reads_whole(&mut self) -> bool {
        self.sampler.reads_whole()
    }

    fn pick_whole(&mut self, row: &[f32]) -> u32 {
        let id = self.sampler.sample_whole(row, self.history);
        self.history.push(id);
        id
    }

    fn pick_row(&mut self, row: &[f32]) -> u32 {
        let id = self.sampler.sample(row, self.history);
        self.history.push(id);
        id
    }

    fn pick_best(&mut self, pairs: &[(u32, f32)]) -> Option<u32> {
        let id = self.sampler.sample_best(pairs, self.history)?;
        self.history.push(id);
        Some(id)
    }
}

/// Whether a draw that reads at most `best` of a row's best logits
/// (`serve::Engine::advance_sampled`'s `best`) takes each row as the card's
/// best read of it ([`bloomery_gpu::best`]), which holds [`best::BEST`].
pub(crate) fn reads_best(best: Option<usize>) -> bool {
    best.is_some_and(|k| k <= best::BEST)
}

// A pass inside a tool call asks for this many: past the card's list its rows would all be read
// whole.
const _: () = assert!(serve::HELD_BEST <= best::BEST);

/// A slot's history-draft window behind its width chooser, as [`HistoryDrafts`]
/// drives it: a trait object, so the owner is generic over its target alone,
/// whichever draft and pass width the window holds.
trait HistoryWindow<T> {
    fn history(&self) -> &dyn HistoryDraft;
    fn history_mut(&mut self) -> &mut dyn HistoryDraft;
    /// The rows one pass of this window verifies.
    fn rows(&self) -> usize;
    /// The chooser's record of the request before printed
    /// ([`print_widths`]), then its pass in flight discarded.
    fn close(&mut self);
    /// One pass from `last`, its wall landed at its end
    /// ([`Choosing::finish_pass`]): another slot's call before this slot's
    /// next pass is no part of it.
    fn pass(
        &mut self,
        t: &mut T,
        last: u32,
        take: Taking<'_>,
        out: &mut Vec<u32>,
    ) -> Result<Committed, GateError>;
    /// One step of `last`, nothing proposed, its row's id taken by `take`: the
    /// pass of a slot held to one row ([`HistoryDrafts::hold_to_one_row`]).
    fn step(&self, t: &mut T, last: u32, take: Taking<'_>) -> Result<u32, GateError>;
    /// The chooser's mode.
    fn mode(&self) -> WidthMode;
    /// The chooser's acceptance learned from whole-round windows
    /// (`Choosing::batch_profile`).
    fn batch_profile(&self) -> &[f64];
    /// A round of several slots ran this slot's window, the chooser bypassed:
    /// `rows` ran, `kept` were kept (`Choosing::round_ran`).
    fn round_ran(&mut self, rows: usize, kept: usize);
    #[cfg(test)]
    fn gate_state(&self) -> runtime::width::GateState;
    /// The passes the chooser holds no record of yet, taken.
    #[cfg(test)]
    fn unprinted(&mut self) -> u64;
}

impl<T, D, C, const M: usize> HistoryWindow<T> for Speculative<Choosing<D, C>, M>
where
    T: Verify + RowLogits,
    T::Error: From<WidthError> + std::error::Error + 'static,
    D: Draft<T> + HistoryDraft,
    C: Clock,
    Window<M>: Widths,
{
    fn history(&self) -> &dyn HistoryDraft {
        self.draft().draft()
    }

    fn history_mut(&mut self) -> &mut dyn HistoryDraft {
        self.draft_mut().draft_mut()
    }

    fn rows(&self) -> usize {
        M
    }

    fn close(&mut self) {
        print_widths(self);
        self.draft_mut().forget_pass();
    }

    fn pass(
        &mut self,
        t: &mut T,
        last: u32,
        take: Taking<'_>,
        out: &mut Vec<u32>,
    ) -> Result<Committed, GateError> {
        Ok(match take {
            Taking::Argmax => pass_in_turn(self, t, last, &mut Argmax, out),
            Taking::Drawn(draw, best) => {
                pass_in_turn(self, t, last, &mut Drawn { draw, best }, out)
            }
        }?)
    }

    fn step(&self, t: &mut T, last: u32, take: Taking<'_>) -> Result<u32, GateError> {
        let argmax = t.step(last, Want::Argmax)?.argmax();
        Ok(match take {
            Taking::Argmax => argmax,
            Taking::Drawn(draw, best) => Drawn { draw, best }.pick(t, 0, argmax)?,
        })
    }

    fn mode(&self) -> WidthMode {
        self.draft().mode()
    }

    fn batch_profile(&self) -> &[f64] {
        self.draft().batch_profile()
    }

    fn round_ran(&mut self, rows: usize, kept: usize) {
        self.draft_mut().round_ran(rows, kept);
    }

    #[cfg(test)]
    fn gate_state(&self) -> runtime::width::GateState {
        self.draft().gate_state()
    }

    #[cfg(test)]
    fn unprinted(&mut self) -> u64 {
        self.draft_mut().take_tally().passes()
    }
}

/// A single slot's pass, completed before the caller runs another slot.
pub(crate) fn pass_in_turn<T, D, C, P, const M: usize>(
    spec: &mut Speculative<Choosing<D, C>, M>,
    t: &mut T,
    last: u32,
    pick: &mut P,
    out: &mut Vec<u32>,
) -> Result<Committed, T::Error>
where
    T: Verify,
    T::Error: From<WidthError>,
    D: Draft<T>,
    C: Clock,
    P: Pick<T>,
    Window<M>: Widths,
{
    let committed = spec.pass_picking(t, last, pick, out)?;
    spec.draft_mut().finish_pass(t.pos())?;
    Ok(committed)
}

/// A call on a slot's sequence, by what it closes of the slot's chooser
/// ([`HistoryDrafts::at`]).
#[derive(Clone, Copy)]
enum Call {
    /// The window's own pass: nothing closed. The slot's pass before landed
    /// at its end ([`HistoryWindow::pass`]), and every other slot's calls go
    /// to their own chooser.
    Pass,
    /// Any other call that moves or replaces the slot's sequence (a prompt
    /// call, a plain step, a reset, a state put back): the chooser's record
    /// of the request before is printed and the pass in flight discarded,
    /// so no wall that holds the call is read as a pass. Every request
    /// opens with one, its prompt's last id stepped.
    Moved,
}

/// The history draft a seat serves (the lookup of [`LOOKUP_ROWS`] rows, or
/// the recall draft of `recalled::RECALL_ROWS` or of a wider window's rows), its one owner: each resident slot's
/// window over its own context behind its own width chooser, as each slot
/// has its own MTP draft ([`SlotDrafts::open`]), verified by the target's
/// pass of the window's rows ([`HistoryDrafts::rows`]).
///
/// A chooser's acceptance, costs, pass in flight and request record are its
/// slot's alone: slots that take turns neither drop nor mix each other's.
/// Every call reaches a slot's context through [`HistoryDrafts::at`], which
/// closes the slot's chooser for the call's kind ([`Call`]) first.
///
/// A context follows its slot by the positions the calls stand at
/// ([`HistoryDraft::stand`]): a cut back needs nothing told, the next call
/// keeps the context below its position. A slot whose sequence is put back
/// from a saved state is forgotten ([`HistoryDrafts::forget`]) or given the
/// context saved with it ([`HistoryDrafts::unpark`]). On a target that keeps
/// its token history ([`History`]), a context behind the target's position
/// is rebuilt from it, so the positions a round of plain steps ran without
/// the draft come back too.
pub(crate) struct HistoryDrafts<T> {
    /// Each slot's window, by slot.
    windows: Vec<Box<dyn HistoryWindow<T>>>,
    /// The slots whose passes run one row until their next reset or state put
    /// back ([`HistoryDrafts::hold_to_one_row`]), by slot.
    one_row: Vec<bool>,
    history: Option<History<T>>,
    /// The width chooser of a round of several slots' windows verified
    /// together ([`RoundDrafts`]), each slot's own chooser bypassed there.
    batch: runtime::width::Batch,
}

impl<B: Prompt + Keep + Rows + Rollback> HistoryDrafts<Session<B>> {
    /// The lookup draft ([`LOOKUP_ROWS`] rows) on `slots` resident slots
    /// ([`HistoryDrafts::open`]).
    pub(crate) fn lookup(
        s: &mut Session<B>,
        slots: usize,
        mode: WidthMode,
        log: &mut impl RowsLog,
        history: Option<History<Session<B>>>,
    ) -> Result<Self, GateError>
    where
        B: Slots,
        B::Seq: 'static,
    {
        Self::open::<Lookup, LOOKUP_ROWS>(s, slots, mode, log, history, Lookup::new, Lookup::RULE)
    }

    /// `draft` (a fresh one a slot) over `slots` resident slots on `s`, each
    /// behind a width chooser of `mode` by `rule`, its window `M` =
    /// [`Draft::WIDTH`] + 1 rows (held at compile time). Each slot the session serves now opens its
    /// window through [`Session::with_draft`] with that slot selected, which
    /// captures the verify pass of every width on that slot (`log` told of
    /// each), as [`SlotDrafts::open`] does; a slot the seat adds after
    /// captures on its first verify. Slot 0 is selected after. Load-time;
    /// refused by name for no slot and a rule the chooser cannot run by.
    pub(super) fn open<D, const M: usize>(
        s: &mut Session<B>,
        slots: usize,
        mode: WidthMode,
        log: &mut impl RowsLog,
        history: Option<History<Session<B>>>,
        draft: impl Fn() -> D,
        rule: Rule,
    ) -> Result<Self, GateError>
    where
        B: Slots,
        B::Seq: 'static,
        D: Draft<Session<B>> + HistoryDraft + 'static,
        Window<M>: Widths,
    {
        record::require(
            record::groups::drafted::WIDTH,
            "drafted::HistoryDrafts::open",
        );
        const {
            assert!(
                M == <D as Draft<Session<B>>>::WIDTH + 1,
                "a history draft's window verifies its Draft::WIDTH + 1 rows"
            );
        }
        if slots == 0 {
            return Err(format!("the {} draft of no slot", draft().kind()).into());
        }
        // The chooser runs the widths the window `M` keys: every width of a captured window, the
        // narrow ones and the wide one of a wide window (`Choosing::on_window`).
        let choosing = || {
            <D as Chosen<Session<B>>>::choosing_by(draft(), mode, rule, Wall::new())
                .and_then(|c| c.on_window::<M>())
        };
        let mut windows: Vec<Box<dyn HistoryWindow<Session<B>>>> = Vec::with_capacity(slots);
        for slot in 0..slots {
            if slot < s.slots() {
                s.select_slot(slot)?;
                windows.push(Box::new(s.with_draft::<_, M>(choosing()?, log)?));
            } else {
                windows.push(Box::new(Speculative::<_, M>::new(choosing()?)));
            }
        }
        s.select_slot(0)?;
        Ok(HistoryDrafts {
            one_row: vec![false; windows.len()],
            windows,
            history,
            batch: runtime::width::Batch::default(),
        })
    }
}

impl<T> HistoryDrafts<T> {
    /// The rows one pass of the draft verifies: its [`Draft::WIDTH`] + 1.
    pub(crate) fn rows(&self) -> usize {
        self.window(0).rows()
    }

    /// Whether `slot`'s passes run one row ([`HistoryDrafts::hold_to_one_row`]).
    fn held_to_one_row(&self, slot: usize) -> bool {
        self.one_row.get(slot).copied().unwrap_or(false)
    }

    /// The most ids `slot`'s window of a round proposes at `depth`: none for a
    /// slot held to one row; refused by name for a slot past the table.
    fn proposes(&self, slot: usize, depth: usize) -> Result<usize, GateError> {
        match self.windows.get(slot) {
            Some(_) if self.held_to_one_row(slot) => Ok(0),
            Some(_) => Ok(depth),
            None => Err(format!(
                "slot {slot}: the lookup draft holds {} slots",
                self.windows.len()
            )
            .into()),
        }
    }

    /// Whether a pass can take each row's id by a draw from the row's logits
    /// ([`Taking::Drawn`]): a window within the captured pass
    /// ([`PASS_ROWS`] rows) can. A wide window's widest proposal is walked as one wide pass
    /// ([`Verify::verify_wide`]) that keeps no row's logits, only each row's argmax; a proposal of
    /// up to [`PASS_ROWS`] − 1 ids on the same window verifies captured and keeps them. The rule is
    /// the window's, not the proposal's, and conservative: a wide window takes [`Taking::Argmax`]
    /// alone ([`HistoryDrafts::pass`] refuses the others by name, whatever the proposal's length)
    /// and a seat whose window is wide declares no sampled drafting (`Seat::drafts_sampled`).
    pub(crate) fn takes_sampled(&self) -> bool {
        self.rows() <= PASS_ROWS
    }

    /// The draft's name, as `/props` and `BLOOMERY_DRAFT` spell it.
    fn kind(&self) -> &'static str {
        self.window(0).history().kind()
    }

    /// `p` with `engine.draft` the history draft's: its name and the ids a
    /// pass proposes (its rows less the token at the position); no file, no
    /// device bytes.
    pub(crate) fn props(&self, mut p: EngineProps) -> EngineProps {
        let kind = self.kind();
        p.draft = Some(DraftProps {
            model: kind.to_owned(),
            n_max: Some(self.rows() as u64 - 1),
            kind: Some(kind.to_owned()),
            ..DraftProps::default()
        });
        p
    }

    /// A window of the table: every slot's holds the same draft and width,
    /// and the table holds a slot at least ([`HistoryDrafts::open`] refuses none).
    fn window(&self, slot: usize) -> &dyn HistoryWindow<T> {
        self.windows
            .get(slot)
            .expect("a history-draft table holds a window a slot, and a slot at least")
            .as_ref()
    }
}

impl<T: Target> HistoryDrafts<T> {
    /// `slot`'s context, the slot's chooser closed for `call` first: the one
    /// way to a slot's context. Refused by name past the slots.
    fn at(&mut self, slot: usize, call: Call) -> Result<&mut dyn HistoryDraft, GateError> {
        let slots = self.windows.len();
        let w = self
            .windows
            .get_mut(slot)
            .ok_or_else(|| format!("slot {slot}: the lookup draft holds {slots} slots"))?;
        if let Call::Moved = call {
            w.close();
        }
        Ok(w.history_mut())
    }

    /// [`HistoryDrafts::at`], the context rebuilt from the target's history of the
    /// positions before `pos` when it holds fewer and the target keeps one.
    fn before(
        &mut self,
        t: &T,
        slot: usize,
        pos: usize,
        call: Call,
    ) -> Result<&mut dyn HistoryDraft, GateError> {
        let history = self.history.and_then(|h| h(t)).filter(|h| h.len() >= pos);
        let l = self.at(slot, call)?;
        if l.context().len() < pos
            && let Some(h) = history
        {
            l.rebuild(&h[..pos]);
        }
        Ok(l)
    }

    /// The prompt call of `ids` on `slot`, the target's selected one: the
    /// chooser closed for it, then `call` (the seat's own prompt call), then
    /// the call's ids and its argmax into the context, the context first
    /// kept below the call's position: a continued prompt's first id takes
    /// the place of the argmax pushed after the call before. A slot held to
    /// one row has its window back after it ([`HistoryDrafts::hold_to_one_row`]).
    /// Refused by name for no id.
    pub(crate) fn prompt_call(
        &mut self,
        t: &mut T,
        slot: usize,
        ids: &[u32],
        call: impl FnOnce(&mut T) -> Result<u32, GateError>,
    ) -> Result<u32, GateError> {
        let Some((&first, rest)) = ids.split_first() else {
            return Err(format!("slot {slot}: the lookup's prompt call of no id").into());
        };
        let pos = t.pos() as usize;
        let l = self.before(t, slot, pos, Call::Moved)?;
        let next = call(t)?;
        l.stand(pos, first);
        for &id in rest.iter() {
            l.push(id);
        }
        l.push(next);
        self.one_row[slot] = false;
        Ok(next)
    }

    /// The seat's plain step of `last` on `slot`, the target's selected
    /// one, took `next` ([`HistoryDrafts::told`] at the position before the
    /// target's).
    pub(crate) fn stepped(
        &mut self,
        t: &T,
        slot: usize,
        last: u32,
        next: u32,
    ) -> Result<(), GateError> {
        let pos = (t.pos() as usize).saturating_sub(1);
        self.told(t, slot, pos, last, next)
    }

    /// A round of several slots' steps: `slot`'s row of `last` at position
    /// `pos` took `next` ([`HistoryDrafts::told`]), whichever slot the target
    /// selects after. Refused by name on a target that keeps its token
    /// history: a context rebuilt there would read the selected slot's
    /// history, not `slot`'s.
    pub(crate) fn stepped_at(
        &mut self,
        t: &T,
        slot: usize,
        pos: usize,
        last: u32,
        next: u32,
    ) -> Result<(), GateError> {
        if self.history.is_some() {
            return Err(format!(
                "slot {slot}: a round's step on a lookup that rebuilds its context from the \
                 selected slot's history"
            )
            .into());
        }
        self.told(t, slot, pos, last, next)
    }

    /// A plain step of `last` at `slot`'s position `pos` took `next`: the
    /// slot's chooser closed for it, its context stood at `pos` and `next`
    /// pushed.
    fn told(
        &mut self,
        t: &T,
        slot: usize,
        pos: usize,
        last: u32,
        next: u32,
    ) -> Result<(), GateError> {
        let l = self.before(t, slot, pos, Call::Moved)?;
        l.stand(pos, last);
        l.push(next);
        Ok(())
    }

    /// One pass on `slot`, the target's selected one, from `last`: the
    /// context stood at the target's position, then the slot's window's
    /// pass ([`HistoryWindow::pass`]), each row's id taken by `take`; the kept
    /// ids into `out`. Refused by name, before the context or the target moves, for a draw
    /// from the rows' logits on a wide window ([`HistoryDrafts::takes_sampled`]).
    pub(crate) fn pass(
        &mut self,
        t: &mut T,
        slot: usize,
        last: u32,
        take: Taking<'_>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        if !matches!(take, Taking::Argmax) && !self.takes_sampled() {
            return Err(format!(
                "a sampled pass on a window of {} rows: a wide verify keeps no row's logits",
                self.rows()
            )
            .into());
        }
        if self.held_to_one_row(slot) {
            let next = self.windows[slot].step(t, last, take)?;
            out.push(next);
            self.stepped(t, slot, last, next)?;
            return Ok(Drafted::default());
        }
        let pos = t.pos() as usize;
        self.before(t, slot, pos, Call::Pass)?.stand(pos, last);
        Ok(drafted(self.windows[slot].pass(t, last, take, out)?))
    }

    /// `slot`'s passes run one row, nothing proposed, until the slot's next
    /// prompt call ([`HistoryDrafts::prompt_call`]), which its conversation's next
    /// request makes, or until it is reset or given a state
    /// ([`HistoryDrafts::forget`], [`HistoryDrafts::unpark`]): its cache has room
    /// for a row and not for a window's. A window with no room still is held to
    /// one row again by the pass that finds it. The slot's context follows the
    /// steps, so the window that comes back proposes from all of it. Refused by
    /// name past the slots.
    pub(crate) fn hold_to_one_row(&mut self, slot: usize) -> Result<(), GateError> {
        self.at(slot, Call::Moved)?;
        self.one_row[slot] = true;
        Ok(())
    }

    /// `slot`'s sequence is not the one its context followed (a reset, a
    /// state put back): the context starts over, from the target's history
    /// where it keeps one.
    pub(crate) fn forget(&mut self, slot: usize) -> Result<(), GateError> {
        self.at(slot, Call::Moved)?.reset();
        self.one_row[slot] = false;
        Ok(())
    }

    /// `slot`'s context, for a state the seat saves of that slot.
    pub(crate) fn park(&self, slot: usize) -> Result<Vec<u32>, GateError> {
        match self.windows.get(slot) {
            Some(w) => Ok(w.history().context().to_vec()),
            None => Err(format!("slot {slot}: the lookup draft holds no such slot").into()),
        }
    }

    /// `ctx`, which [`HistoryDrafts::park`] took with a state, as `slot`'s context
    /// once that state is put back on the slot.
    pub(crate) fn unpark(&mut self, slot: usize, ctx: &[u32]) -> Result<(), GateError> {
        self.at(slot, Call::Moved)?.rebuild(ctx);
        self.one_row[slot] = false;
        Ok(())
    }

    /// The server's stop: every slot's chooser closed, the record of the
    /// slot's last request printed, since no call follows it.
    pub(crate) fn close(&mut self) {
        self.windows.iter_mut().for_each(|w| w.close());
    }
}

/// A pass's draft counts: the proposal's ids, the ones kept.
pub(crate) fn drafted(c: Committed) -> Drafted {
    if c.proposed {
        Drafted {
            proposed: c.rows - 1,
            accepted: c.kept - 1,
        }
    } else {
        Drafted::default()
    }
}

/// A slot's draft side of a saved sequence ([`SlotDrafts::park`]): what the
/// draft held of it, and why the seat had turned it off, if it had.
#[derive(Clone, Debug)]
pub(crate) struct ParkedDraft<A> {
    draft: Side<A>,
    off: Option<&'static str>,
}

/// What a slot's draft held of a sequence: the MTP draft's side, or the
/// lookup's context.
#[derive(Clone, Debug)]
enum Side<A> {
    Mtp(Parked<A>),
    Lookup(Vec<u32>),
}

impl<A: Copy> ParkedDraft<A> {
    /// A saved state's draft side in a slot file ([`bytes`]): `side` none,
    /// or the MTP draft's ([`Parked::put`], `code` its arenas) or the
    /// lookup's context (an array of ids) after its kind (u8: 0 none, 1 the
    /// MTP draft's, 2 the lookup's), then why the seat turned it off, by its
    /// place in `whys`, the reasons the seat turns a draft off for
    /// ([`bytes::Put::named`]).
    pub(crate) fn put(
        side: Option<&ParkedDraft<A>>,
        w: &mut bytes::Put<'_>,
        code: impl Fn(A) -> u8,
        whys: &[&'static str],
    ) -> Result<(), bytes::Fail> {
        let Some(p) = side else {
            return w.one(0u8);
        };
        match &p.draft {
            Side::Mtp(d) => {
                w.one(1u8)?;
                d.put(w, code)?;
            }
            Side::Lookup(ctx) => {
                w.one(2u8)?;
                w.array(ctx)?;
            }
        }
        w.named(p.off, whys, "the draft's off reason")
    }

    /// What [`ParkedDraft::put`] wrote, `arena` each code's kind and row
    /// capacity, and `whys` the reasons it coded.
    pub(crate) fn take(
        r: &mut bytes::Take<'_>,
        arena: impl Fn(u8) -> Option<(A, usize)>,
        whys: &[&'static str],
    ) -> Result<Option<ParkedDraft<A>>, bytes::Fail> {
        let draft = match r.one::<u8>("the draft's side")? {
            0 => return Ok(None),
            1 => Side::Mtp(Parked::take(r, arena)?),
            2 => Side::Lookup(r.array("the lookup's context")?),
            c => return Err(bytes::refused(format!("a draft's side of code {c}"))),
        };
        let off = r.named(whys, "the draft's off reason")?;
        Ok(Some(ParkedDraft { draft, off }))
    }

    /// Refused by name unless the side can be put back on a state of `pos`
    /// positions of a model of `vocab` ids: every id it holds below `vocab`,
    /// and the MTP draft's waiting rows as [`Parked::check`] checks them,
    /// `rows` checking each walk's target rows against the state.
    pub(crate) fn check(
        &self,
        vocab: usize,
        pos: u32,
        rows: impl Fn(A, (usize, usize), u32) -> Result<(), bytes::Fail>,
    ) -> Result<(), bytes::Fail> {
        let ids = |ts: &[u32]| match ts.iter().find(|&&t| t as usize >= vocab) {
            Some(t) => Err(bytes::refused(format!(
                "a saved draft id {t} past the vocabulary of {vocab}"
            ))),
            None => Ok(()),
        };
        match &self.draft {
            Side::Mtp(d) => d.check(pos, ids, rows),
            Side::Lookup(ctx) => ids(ctx),
        }
    }
}

/// One slot's drafted window over its own [`MtpDraft`] behind the shared
/// width chooser (`runtime::width`), which `fixed` passes through untouched:
/// every family's seat drives the one type.
type Spec<B, const M: usize> = Speculative<Choosing<MtpDraft<B>>, M>;

/// The drafts a seat drives its session's slots with, one a resident slot,
/// `M` = the body's [`MtpBody::VERIFY_ROWS`], or none: every pass a plain
/// step.
pub(crate) struct SlotDrafts<B: MtpBody, const M: usize>
where
    Window<M>: Widths,
{
    /// Each slot's window over its own draft; empty without a draft. An
    /// entry is `None` only while a round holds its window out
    /// ([`RoundDrafts::run`]).
    specs: Vec<Option<Spec<B, M>>>,
    /// The width chooser of a round of several slots' windows verified
    /// together ([`RoundDrafts`]), each slot's own chooser bypassed there.
    batch: runtime::width::Batch,
    /// Why each slot's draft is off until the slot's next reset, and whether
    /// a record has said so since it was turned off; `None` while it drafts.
    off: Vec<Option<(&'static str, bool)>>,
    /// The lookup draft of every slot, in place of the MTP draft
    /// ([`SlotDrafts::lookup`]); `None` otherwise.
    history_drafts: Option<HistoryDrafts<Session<B>>>,
}

impl<B: MtpBody, const M: usize> SlotDrafts<B, M>
where
    Window<M>: Widths,
{
    /// No draft: every call the session's own, every pass one plain step.
    pub(crate) fn none() -> Self {
        SlotDrafts {
            specs: Vec::new(),
            batch: runtime::width::Batch::default(),
            off: Vec::new(),
            history_drafts: None,
        }
    }

    /// The lookup draft on each of `slots` resident slots ([`HistoryDrafts::lookup`]:
    /// each slot's verify pass captured now, `log` told of each, behind the
    /// width chooser of `mode`) in place of the MTP draft: no slot's draft is
    /// ever off, and a cut or a state put back needs no rejoin. Load-time.
    pub(crate) fn lookup(
        s: &mut Session<B>,
        slots: usize,
        mode: WidthMode,
        log: &mut impl RowsLog,
    ) -> Result<Self, GateError>
    where
        B: Slots,
        B::Seq: 'static,
    {
        Ok(SlotDrafts {
            specs: Vec::new(),
            batch: runtime::width::Batch::default(),
            off: Vec::new(),
            history_drafts: Some(HistoryDrafts::lookup(s, slots, mode, log, None)?),
        })
    }

    /// One draft a resident slot, `slots` of them, each opened by the seat's
    /// `open` (the draft's prompt path and step mode are the seat's) and set
    /// behind the width chooser of `mode` and `rule` (`runtime::width`), each driven
    /// through [`Session::with_draft`] with its slot selected, which captures
    /// every width's verify pass on that slot (`log` told of each), and its
    /// draft's walks captured on it ([`GpuModel::capture_seq`]): each slot
    /// keeps its own captures, so no slot's first verify of a width or first
    /// proposal pays one. Slot 0 is selected after. Every slot starts as a
    /// fresh draft: nothing waits, nothing skipped. Load-time, once the
    /// session serves its slots; refused by name for no slot and a rule the
    /// chooser cannot run by.
    pub(crate) fn open(
        s: &mut Session<B>,
        slots: usize,
        (mode, rule): (WidthMode, WidthRule),
        log: &mut impl RowsLog,
        mut open: impl FnMut(&GpuModel<B>) -> Result<MtpDraft<B>, SessionError>,
    ) -> Result<Self, GateError>
    where
        B: Slots,
        B::Seq: 'static,
    {
        record::require(record::groups::drafted::PROMPT, "drafted::SlotDrafts::open");
        record::require(record::groups::drafted::WIDTH, "drafted::SlotDrafts::open");
        if slots == 0 {
            return Err("the MTP drafts of no slot".into());
        }
        let choose = |d: MtpDraft<B>| -> Result<Choosing<MtpDraft<B>>, SessionError> {
            Ok(d.choosing_by(mode, rule, Wall::new())?)
        };
        let mut specs = Vec::with_capacity(slots);
        for slot in 0..slots {
            s.select_slot(slot)?;
            let draft = choose(open(s.model())?)?;
            specs.push(Some(s.with_draft(draft, log)?));
            s.model_mut().capture_seq()?;
        }
        s.select_slot(0)?;
        Ok(SlotDrafts {
            specs,
            batch: runtime::width::Batch::default(),
            off: vec![None; slots],
            history_drafts: None,
        })
    }

    /// Whether a draft runs, the MTP draft or a history draft.
    pub(crate) fn drafts(&self) -> bool {
        !self.specs.is_empty() || self.history_drafts.is_some()
    }

    /// Whether the MTP draft runs: a cut or a state put back rejoins it or
    /// turns it off ([`SlotDrafts::rejoin`], [`SlotDrafts::turn_off`]).
    pub(crate) fn mtp(&self) -> bool {
        !self.specs.is_empty()
    }

    /// Whether a history draft runs ([`SlotDrafts::lookup`] opens the lookup's).
    pub(crate) fn serves_history(&self) -> bool {
        self.history_drafts.is_some()
    }

    /// `p` with `engine.draft` the history draft's ([`HistoryDrafts::props`]);
    /// `p` as it was where the table runs none.
    pub(crate) fn history_props(&self, p: EngineProps) -> EngineProps {
        match &self.history_drafts {
            Some(l) => l.props(p),
            None => p,
        }
    }

    /// Whether `slot` drafts through a window of the table: false with no
    /// draft. Refused by name for a slot past the table, or one whose window
    /// a round holds out.
    fn has(&self, slot: usize) -> Result<bool, GateError> {
        if self.specs.is_empty() {
            return Ok(false);
        }
        match self.specs.get(slot) {
            Some(Some(_)) => Ok(true),
            Some(None) => Err(format!(
                "slot {slot}: its MTP draft is out with a round of several slots"
            )
            .into()),
            None => Err(format!(
                "slot {slot}: the MTP drafts hold {} slots",
                self.specs.len()
            )
            .into()),
        }
    }

    /// `slot`'s window; `None` with no draft, refused as [`SlotDrafts::has`].
    fn spec_mut(&mut self, slot: usize) -> Result<Option<&mut Spec<B, M>>, GateError> {
        Ok(if self.has(slot)? {
            self.specs[slot].as_mut()
        } else {
            None
        })
    }

    /// Whether `slot`'s draft is off until the slot's next reset
    /// ([`SlotDrafts::turn_off`]); false for a slot the table holds no draft
    /// of.
    pub(crate) fn is_off(&self, slot: usize) -> bool {
        self.off.get(slot).is_some_and(Option::is_some)
    }

    /// `slot`'s draft off until the slot's next reset, for `why`: the
    /// session's position moved where the draft holds no rows to rejoin at.
    /// The chooser's passes over the request before are closed out first
    /// (an `mtp width` record under the cost mode): a call the draft sits
    /// out prints none. The draft's own state starts over, so an off draft
    /// holds no rows waiting for a walk ([`MtpDraft::restart`]); its reset or
    /// rejoin sets them anew. Nothing without a draft; refused as
    /// [`SlotDrafts::has`].
    pub(crate) fn turn_off(&mut self, slot: usize, why: &'static str) -> Result<(), GateError> {
        if self.has(slot)? {
            if let Some(spec) = self.specs[slot].as_mut() {
                print_widths(spec);
                spec.draft_mut().draft_mut().restart();
            }
            self.off[slot] = Some((why, false));
        }
        Ok(())
    }

    /// `slot`'s draft rejoined at `pos`, where the body kept its side after a
    /// cut or a state put back as its first `pos` positions
    /// ([`MtpDraft::rejoin`]), and on again: the slot's next call walks the
    /// row before `pos` and drafts from there. Nothing without a draft;
    /// refused as [`SlotDrafts::has`].
    pub(crate) fn rejoin(&mut self, slot: usize, pos: u32) -> Result<(), GateError> {
        if let Some(spec) = self.spec_mut(slot)? {
            spec.draft_mut().draft_mut().rejoin(pos);
            self.off[slot] = None;
        }
        Ok(())
    }

    /// `slot`'s draft rejoined through `pos`, where the body cut the target back to `pos` and kept
    /// the draft's store through the entry at `pos` itself ([`MtpDraft::rejoin_through`]), and on
    /// again: the slot's next call, which stands at `pos` over the id that entry was written for,
    /// joins with no row to walk and its units walk the rows after it. Nothing without a draft;
    /// refused as [`SlotDrafts::has`].
    pub(crate) fn rejoin_through(&mut self, slot: usize, pos: u32) -> Result<(), GateError> {
        if let Some(spec) = self.spec_mut(slot)? {
            spec.draft_mut().draft_mut().rejoin_through(pos);
            self.off[slot] = None;
        }
        Ok(())
    }

    /// The session's cut to `pos` on `slot`, the session's selected one, which
    /// [`SlotDrafts::keep_through`] granted, on a body whose cut keeps the draft's store through
    /// the entry at `pos`: the draft rejoins through it ([`SlotDrafts::rejoin_through`]) where the
    /// cut moves the position. A cut to 0 is the reset ([`SlotDrafts::reset`]).
    #[allow(
        dead_code,
        reason = "the qwen3 and hybrid seats call it; a binary that includes this file and serves neither calls it nowhere"
    )]
    pub(crate) fn cut_through(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        pos: u32,
    ) -> Result<(), GateError> {
        if pos == 0 {
            return self.reset(s, slot);
        }
        let held = s.pos();
        s.cut(pos)?;
        if pos < held {
            self.rejoin_through(slot, pos)?;
        }
        Ok(())
    }

    /// The longest prefix of at most `n` positions [`SlotDrafts::cut_through`] keeps on `s`
    /// (`body` the target's rule), and the rule that kept less. A cut that moves the position
    /// keeps one position less than the target's rule grants: the draft's entry at the first fed
    /// position reads the target's hidden row before it, which a cut takes back, so the prompt
    /// call feeds one more id and its pass writes that row. Nothing is cut when every held
    /// position is kept, from an empty model, or without the MTP draft.
    #[allow(
        dead_code,
        reason = "the qwen3 and hybrid seats call it; a binary that includes this file and serves neither calls it nowhere"
    )]
    pub(crate) fn keep_through(
        &self,
        s: &Session<B>,
        n: usize,
        body: &dyn Fn(usize) -> (usize, Option<String>),
    ) -> (usize, Option<String>) {
        if n == 0 || n >= s.pos() as usize || !self.mtp() {
            return body(n);
        }
        let (k, why) = body(n - 1);
        let why = format!(
            "the MTP draft's entry at the first fed position reads the target's hidden row before \
             it, which a cut takes back, so the prompt call feeds one more id: cut to at most {}{}",
            n - 1,
            why.map(|w| format!(", then {w}")).unwrap_or_default()
        );
        (k, Some(why))
    }

    /// The `mtp prompt` record of a call `slot`'s draft sits out, at the
    /// session's position.
    fn print_off(&mut self, s: &Session<B>, slot: usize) {
        if let Some(Some((why, told))) = self.off.get_mut(slot) {
            *told = true;
            Record::new(&record::MTP_PROMPT)
                .u("slot", slot)
                .u("start", s.pos())
                .u("caught_up", 0)
                .w("skipped", *why)
                .eprint();
        }
    }

    /// The prompt call on `slot`, the session's selected one, ending as `end`
    /// asks ([`CallEnd`]): the chooser's
    /// passes over the request that just left the slot closed out first —
    /// an `mtp width` record under the cost mode, none under `fixed` —
    /// then under the draft the draft's own prompt call, its store walked
    /// over the prompt's units whatever the end, then its join record;
    /// without it, or while it is off, the session's prompt call
    /// ([`Session::prompt_call`]). A closing
    /// call (`serve::Engine::prefill_next` through a seat whose body folds
    /// its last id) anchors the draft's window at the prompt's end
    /// ([`Advance::begin`]) as the step after a call less that id anchors it
    /// ([`Draft::stepped`]). The argmax after the last when the call runs
    /// the head; an unread call's value is unread.
    pub(crate) fn prompt_call(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        ids: &[u32],
        end: CallEnd,
    ) -> Result<u32, GateError> {
        self.prefill_by(
            s,
            slot,
            ids,
            |s| call_token(end, s.prompt_call(ids, end)?),
            |spec, s| {
                let next = spec.draft_mut().prompt_by(|d| d.prompt_call(s, ids, end))?;
                let next = call_token(end, next)?;
                if end == CallEnd::Close {
                    Advance::begin(spec, s, ids, next)?;
                }
                Ok(next)
            },
        )
    }

    /// [`SlotDrafts::prompt_call`] of a prompt that holds an image: `spans` are the
    /// body's spans of the image's rows, spliced in place of their positions'
    /// embeddings. Under the draft the draft's own media prompt call
    /// ([`prompt_media`]: its store walked over the call's units, a
    /// span's positions included), then its join record; without it, or while
    /// it is off, the session's ([`Session::prompt_media`]).
    #[cfg(feature = "vision")]
    pub(crate) fn prefill_media(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        ids: &[u32],
        spans: &[<B as bloomery_gpu::media::MediaBody>::Span<'_>],
    ) -> Result<u32, GateError>
    where
        B: bloomery_gpu::media::MediaBody,
    {
        self.prefill_by(
            s,
            slot,
            ids,
            |s| Ok(s.prompt_media(ids, spans, Want::Argmax)?.argmax()),
            |spec, s| {
                Ok(spec
                    .draft_mut()
                    .prompt_by(|d| prompt_media(d, s, ids, spans))?)
            },
        )
    }

    /// The prompt call's order, the one owner of it: under the lookup
    /// `plain` with its ids fed to the slot's context
    /// ([`HistoryDrafts::prompt_call`]); the off slot's record and the session's
    /// own call, else under the draft the chooser's passes closed out,
    /// `drafted` (the window's prompt call) and the join record, else
    /// `plain`.
    fn prefill_by(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        ids: &[u32],
        plain: impl FnOnce(&mut Session<B>) -> Result<u32, GateError>,
        drafted: impl FnOnce(&mut Spec<B, M>, &mut Session<B>) -> Result<u32, GateError>,
    ) -> Result<u32, GateError> {
        if let Some(l) = &mut self.history_drafts {
            return l.prompt_call(s, slot, ids, plain);
        }
        if self.is_off(slot) {
            self.print_off(s, slot);
            return plain(s);
        }
        let retain = self.specs.len() > 1;
        match self.spec_mut(slot)? {
            Some(spec) => {
                print_widths(spec);
                let next = drafted(spec, s)?;
                // The window's prompt call runs the body's call itself (`Host::prompt_with`),
                // past `Session::prompt_call`'s reading.
                s.card_check(model::placement::card_made::CardPhase::FirstPrompt)?;
                if retain {
                    spec.draft_mut().draft_mut().retain_prompt(s)?;
                }
                print_join(spec, slot);
                Ok(next)
            }
            None => plain(s),
        }
    }

    /// One step on `slot`, the session's selected one; under the draft the
    /// rows it left waiting walked first ([`MtpDraft::before_step`]: a
    /// request that continues the held sequence joins it here when its
    /// prompt call is empty), then the step told to the draft
    /// ([`Draft::stepped`]).
    pub(crate) fn step(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
    ) -> Result<u32, GateError> {
        self.step_reading(s, slot, last, None)
    }

    /// [`SlotDrafts::step`] with the target's logits of the step into `row`
    /// (`n_vocab` f32), read after the target's step and before the step is
    /// told to the draft: whatever the draft's walks write, the row is the
    /// target's.
    pub(crate) fn step_with_row(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
        row: &mut [f32],
    ) -> Result<u32, GateError> {
        self.step_reading(s, slot, last, Some(row))
    }

    /// The step's order, the one owner of it: the draft's waiting rows
    /// ([`SlotDrafts::before_row`]), the target's step, the target's row when
    /// asked, then the draft told.
    fn step_reading(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
        row: Option<&mut [f32]>,
    ) -> Result<u32, GateError> {
        self.before_row(s, slot, last)?;
        let drafting = !self.is_off(slot);
        let next = s.step(last, Want::Argmax)?.argmax();
        if let Some(row) = row {
            s.model()
                .logits_into(row)
                .map_err(|e| format!("logits of the step: {e}"))?;
        }
        if let Some(l) = &mut self.history_drafts {
            l.stepped(s, slot, last, next)?;
        }
        if let Some(spec) = self.spec_mut(slot)?.filter(|_| drafting) {
            Draft::stepped(spec.draft_mut(), s, last, next)?;
        }
        Ok(next)
    }

    /// What a plain step of `last` on `slot`, the session's selected one,
    /// does to the slot's draft before the target runs it (a row of a pass of
    /// several slots gathers instead, [`SlotDrafts::gather_row`]): an off
    /// draft's record, once; under the draft the chooser's passes closed
    /// out, the rows the draft left waiting walked with `last` their last
    /// ([`MtpDraft::before_step`]: the target's call overwrites the arena
    /// they read) and the join record. Refused as [`SlotDrafts::has`].
    pub(crate) fn before_row(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
    ) -> Result<(), GateError> {
        self.before_row_by(s, slot, |d, s| d.before_step(s, last))
    }

    /// [`SlotDrafts::before_row`]'s records around `walk`, the call that
    /// catches the slot's draft up: an off draft's record, once; under the
    /// draft, the chooser's passes closed out, `walk`, then the join record.
    fn before_row_by(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        walk: impl FnOnce(&mut MtpDraft<B>, &mut Session<B>) -> Result<(), SessionError>,
    ) -> Result<(), GateError> {
        if matches!(self.off.get(slot), Some(Some((_, false)))) {
            self.print_off(s, slot);
        }
        let drafting = !self.is_off(slot);
        if let Some(spec) = self.spec_mut(slot)?.filter(|_| drafting) {
            print_widths(spec);
            walk(spec.draft_mut().draft_mut(), s)?;
            print_join(spec, slot);
        }
        Ok(())
    }

    /// `slot`'s plain row of `last`, run from the position `p0` in a pass of
    /// several slots ([`super::rounds::step_rows_drafted`]) after
    /// [`SlotDrafts::before_row`], took `next`: under the draft the row told
    /// to it as a step is ([`MtpDraft::passed_plain`]: its hidden row the
    /// pass's), the chooser's pass in flight and batch acceptance dropped as
    /// for every call of the caller's own (`Choosing::forget_pass`); nothing
    /// while the draft is off. Refused as [`SlotDrafts::has`].
    pub(crate) fn after_row(
        &mut self,
        slot: usize,
        p0: u32,
        last: u32,
        next: u32,
    ) -> Result<(), GateError> {
        let drafting = !self.is_off(slot);
        if let Some(spec) = self.spec_mut(slot)?.filter(|_| drafting) {
            let choosing = spec.draft_mut();
            choosing.forget_pass();
            choosing.draft_mut().passed_plain(p0, last, next)?;
        }
        Ok(())
    }

    /// One greedy pass on `slot`, the session's selected one, from `last`
    /// ([`SlotDrafts::pass_taking`] by each row's argmax).
    pub(crate) fn pass(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        if let Some(l) = &mut self.history_drafts {
            return l.pass(s, slot, last, Taking::Argmax, out);
        }
        self.pass_taking(s, slot, last, &mut Argmax, out)
    }

    /// One sampled pass on `slot`, the session's selected one, from `last`
    /// (`serve::Engine::advance_sampled`): [`SlotDrafts::pass_taking`] with
    /// each row's id taken by `sampler` ([`Drawn`]), given `history` and the
    /// ids this pass took before it; each row read as its best logits when
    /// the sampler reads at most `best` of them and the card's best read
    /// holds that many ([`reads_best`]). `history` comes back as it was given.
    #[allow(
        clippy::too_many_arguments,
        reason = "the sampled pass's operands, as `Seat::pass_sampled` names them"
    )]
    pub(crate) fn pass_sampled(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
        history: &mut Vec<u32>,
        sampler: &mut Sampler,
        best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let (from, best) = (history.len(), reads_best(best));
        let draw = &mut SampleRow { sampler, history };
        let d = match &mut self.history_drafts {
            Some(l) => l.pass(s, slot, last, Taking::Drawn(draw, best), out),
            None => self.pass_taking(s, slot, last, &mut Drawn { draw, best }, out),
        };
        history.truncate(from);
        d
    }

    /// One pass on `slot`, the session's selected one, from `last`, each
    /// row's id taken by `pick`: under the draft one window
    /// ([`Speculative::pass_picking`]), its taken ids and counts; without
    /// it, or while it is off, one step ([`SlotDrafts::step`]: no draft walk
    /// follows it) and its row's id.
    fn pass_taking<P: Pick<Session<B>>>(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
        pick: &mut P,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, GateError> {
        let drafting = !self.is_off(slot);
        match self.spec_mut(slot)?.filter(|_| drafting) {
            Some(spec) => {
                let done = drafted(pass_in_turn(spec, s, last, pick, out)?);
                // A draft that skipped inside this pass (its store had no memory for the rows)
                // says so once, here.
                print_join(spec, slot);
                Ok(done)
            }
            None => {
                let argmax = self.step(s, slot, last)?;
                out.push(pick.pick(s, 0, argmax)?);
                Ok(Drafted::default())
            }
        }
    }

    /// The most positions one pass on `slot` runs: a window's rows while its
    /// draft runs, one step's without it or while it is off.
    pub(crate) fn pass_rows(&self, slot: usize) -> usize {
        if let Some(l) = &self.history_drafts {
            return l.rows();
        }
        match (self.specs.get(slot), self.is_off(slot)) {
            (Some(Some(_)), false) => <Spec<B, M> as Advance<Session<B>>>::ROWS,
            _ => <Plain as Advance<Session<B>>>::ROWS,
        }
    }

    /// The rows a pass on `slot` needs room for now: [`SlotDrafts::pass_rows`],
    /// and one where the slot's draft proposes nothing for the rest of the
    /// request (an MTP draft that skips, a lookup held to one row), whose
    /// window is the row at the slot's position alone.
    #[allow(
        dead_code,
        reason = "the hybrid seat's growth asks it; a binary that includes this file and does not serve that seat calls it nowhere"
    )]
    pub(crate) fn window_rows(&self, slot: usize) -> usize {
        let one = match &self.history_drafts {
            Some(l) => l.held_to_one_row(slot),
            None => self.skipping(slot),
        };
        if one { 1 } else { self.pass_rows(slot) }
    }

    /// `slot`'s draft, the target standing at `pos`, proposes nothing until the
    /// slot's next request from position 0 ([`MtpDraft::sit_out`]), a lookup until
    /// its next prompt call ([`HistoryDrafts::hold_to_one_row`]): its cache has room for one row and
    /// not for a window's. The draft's own rows stay, unlike
    /// [`SlotDrafts::turn_off`]'s, so a later cut the body kept its side at
    /// rejoins it. Refused as [`SlotDrafts::has`].
    #[allow(
        dead_code,
        reason = "the hybrid seat calls it; a binary that includes this file and does not serve that seat calls it nowhere"
    )]
    pub(crate) fn sit_out(&mut self, slot: usize, pos: u32) -> Result<(), GateError> {
        if let Some(l) = &mut self.history_drafts {
            return l.hold_to_one_row(slot);
        }
        if let Some(spec) = self.spec_mut(slot)? {
            print_widths(spec);
            spec.draft_mut().forget_pass();
            spec.draft_mut().draft_mut().sit_out(pos);
            print_join(spec, slot);
        }
        Ok(())
    }

    /// The session's reset, then `slot`'s draft — the session's selected
    /// slot's, the sequence the reset emptied — started over and on again
    /// ([`SlotDrafts::restart`]); every other slot's draft stands as it is.
    /// Refused as [`SlotDrafts::has`] refuses, before the reset.
    pub(crate) fn reset(&mut self, s: &mut Session<B>, slot: usize) -> Result<(), GateError> {
        self.has(slot)?;
        s.reset()?;
        self.restart(slot)
    }

    /// `slot`'s draft started over and on again, for a sequence the model's
    /// reset emptied without the session's ([`SlotDrafts::reset`] is both):
    /// the history draft's context forgotten, the MTP draft's off reason
    /// cleared and its walk restarted. Refused as [`SlotDrafts::has`] refuses.
    pub(crate) fn restart(&mut self, slot: usize) -> Result<(), GateError> {
        let drafting = self.has(slot)?;
        if let Some(l) = &mut self.history_drafts {
            l.forget(slot)?;
        }
        if drafting {
            self.off[slot] = None;
            if let Some(spec) = self.specs[slot].as_mut() {
                print_widths(spec);
                spec.draft_mut().draft_mut().restart();
            }
        }
        Ok(())
    }

    /// The server's stop: the chooser's record of every slot's last request
    /// printed (the MTP draft's or the lookup's), since no call follows it
    /// to close it out.
    pub(crate) fn close(&mut self) {
        for spec in self.specs.iter_mut().flatten() {
            print_widths(spec);
        }
        if let Some(l) = &mut self.history_drafts {
            l.close();
        }
    }

    /// `slot`'s draft side of the session's sequence, for a state the seat
    /// saves of that slot ([`MtpDraft::park`]; the turn-off why with it);
    /// `None` without a draft. The state keeps the draft's store and the
    /// arenas the waiting rows sit in. Refused as [`SlotDrafts::has`].
    pub(crate) fn park(&self, slot: usize) -> Result<Option<ParkedDraft<B::Arena>>, GateError> {
        if let Some(l) = &self.history_drafts {
            return Ok(Some(ParkedDraft {
                draft: Side::Lookup(l.park(slot)?),
                off: None,
            }));
        }
        if !self.has(slot)? {
            return Ok(None);
        }
        Ok(self.specs[slot].as_ref().map(|spec| ParkedDraft {
            draft: Side::Mtp(spec.draft().draft().park()),
            off: self.off[slot].map(|(why, _)| why),
        }))
    }

    /// Refused by name unless a state whose draft's side is `p` fits this
    /// seat: a side of the draft that runs where one does, none where none
    /// does.
    pub(crate) fn takes(&self, p: Option<&ParkedDraft<B::Arena>>) -> Result<(), GateError> {
        if p.is_some() != self.drafts() {
            return Err(format!(
                "a state saved with the MTP draft {} put back with it {}",
                if p.is_some() { "on" } else { "off" },
                if self.drafts() { "on" } else { "off" }
            )
            .into());
        }
        if p.is_some_and(|p| matches!(p.draft, Side::Lookup(_)) != self.history_drafts.is_some()) {
            return Err("a state saved under one draft put back under the other".into());
        }
        Ok(())
    }

    /// `p`, which [`SlotDrafts::park`] took with a state, back in `slot`'s
    /// entry once that state is put back on the slot after the session's
    /// reset: the draft joins the slot's next call where it left it, or
    /// stays off for the parked why. Refused by name as
    /// [`SlotDrafts::takes`] and [`SlotDrafts::has`] refuse.
    pub(crate) fn unpark(
        &mut self,
        slot: usize,
        p: Option<&ParkedDraft<B::Arena>>,
    ) -> Result<(), GateError> {
        self.takes(p)?;
        let Some(p) = p else {
            return Ok(());
        };
        match (&p.draft, &mut self.history_drafts) {
            (Side::Lookup(ctx), Some(l)) => l.unpark(slot, ctx),
            (Side::Mtp(d), None) => {
                if let Some(spec) = self.spec_mut(slot)? {
                    spec.draft_mut().draft_mut().unpark(d);
                    self.off[slot] = p.off.map(|why| (why, false));
                }
                Ok(())
            }
            _ => unreachable!("takes refused a side of the other draft"),
        }
    }

    /// Whether `slot`'s MTP draft proposes nothing until the slot's next
    /// reset ([`MtpDraft::skipping`]); false for a slot the table holds no
    /// MTP draft of.
    pub(crate) fn skipping(&self, slot: usize) -> bool {
        self.specs
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|spec| spec.draft().draft().skipping())
    }

    /// The history draft's table ([`SlotDrafts::lookup`]), for a round of
    /// several slots' windows (`serve_seats::rounds::pass_rows_history`);
    /// `None` under the MTP draft or none.
    pub(crate) fn history_drafts_mut(&mut self) -> Option<&mut HistoryDrafts<Session<B>>> {
        self.history_drafts.as_mut()
    }
}

/// The MTP table's round of several slots' windows: each busy slot's window
/// taken out of the table for the round ([`app::mtp::pass_slots`], which
/// proposes and verifies them) and put back after it, its chooser bypassed.
impl<B, const M: usize> RoundDrafts<B> for SlotDrafts<B, M>
where
    B: MtpBody + SlotRows + SlotDraft<<B as MtpBody>::Arena>,
    B::Seq: 'static,
    Window<M>: Widths,
{
    /// `depth`, or 0 for a skipping draft; refused for a slot with no draft.
    fn width(&self, slot: usize, depth: usize) -> Result<usize, GateError> {
        match self.specs.get(slot) {
            Some(Some(_)) if self.skipping(slot) => Ok(0),
            Some(Some(_)) => Ok(depth),
            _ => Err(format!("slot {slot}: the seat holds no draft of it").into()),
        }
    }

    fn mode(&self, slot: usize) -> WidthMode {
        self.specs
            .get(slot)
            .and_then(Option::as_ref)
            .map_or(WidthMode::Fixed, |spec| spec.draft().mode())
    }

    fn choose(
        &mut self,
        slots: &[usize],
        widths: &mut [usize],
        allowed: std::ops::RangeInclusive<usize>,
        limits: (usize, usize),
    ) -> Result<(), WidthError> {
        let mode = self.mode(slots[0]);
        let specs = &self.specs;
        let profiles = slots.iter().map(|&slot| {
            specs[slot]
                .as_ref()
                .map_or(&[][..], |spec| spec.draft().batch_profile())
        });
        self.batch.choose(mode, profiles, widths, allowed, limits)
    }

    fn run(
        &mut self,
        s: &mut Session<B>,
        round: &mut [RoundRow<'_>],
    ) -> Result<(Vec<Committed>, usize), GateError> {
        let mut taken: Vec<_> = round.iter().map(|r| self.specs[r.slot].take()).collect();
        let run = {
            let mut windows = Vec::with_capacity(round.len());
            let mut missing = None;
            for (r, spec) in round.iter_mut().zip(&mut taken) {
                let Some(spec) = spec.as_mut() else {
                    missing = Some(r.slot);
                    break;
                };
                windows.push(SlotWindow {
                    slot: r.slot,
                    draft: spec.draft_mut().draft_mut(),
                    last: r.last,
                    depth: r.width,
                    out: &mut *r.out,
                    draw: r.draw.as_mut().map(|d| Draw {
                        take: &mut *d.take,
                        best: d.best,
                    }),
                });
            }
            match missing {
                Some(slot) => Err(format!("slot {slot}: the seat holds no draft of it").into()),
                None => app::mtp::pass_slots(s, &mut windows).map_err(GateError::from),
            }
        };
        // A slot whose draft skipped in this round (its store had no memory for the call's
        // rows) says so once, where the round's call decided it.
        for (r, spec) in round.iter().zip(&mut taken) {
            if let Some(spec) = spec {
                print_join(spec, r.slot);
            }
        }
        for (r, spec) in round.iter().zip(taken) {
            self.specs[r.slot] = spec;
        }
        run
    }

    fn ran(&mut self, slot: usize, rows: usize, kept: usize) {
        if let Some(Some(spec)) = self.specs.get_mut(slot) {
            spec.draft_mut().round_ran(rows, kept);
        }
    }

    fn observe(&mut self, rows: &[usize], ms: f64) -> Result<(), WidthError> {
        self.batch.observe(rows.iter().copied(), ms)
    }
}

/// The history draft's round of several slots' windows: each busy slot's
/// context stood at its slot's position and asked for up to the slot's width
/// of ids, then the windows verified together ([`Session::verify_rounds`]),
/// each context given the ids its rows kept, as [`Draft::accept`] and
/// [`Draft::stepped`] give them on one slot. Each slot's chooser is
/// bypassed, as the MTP table's is.
impl<B> RoundDrafts<B> for HistoryDrafts<Session<B>>
where
    B: SlotRows + Prompt + Keep + Rows + Rollback,
    B::Seq: 'static,
{
    /// [`HistoryDrafts::proposes`].
    fn width(&self, slot: usize, depth: usize) -> Result<usize, GateError> {
        self.proposes(slot, depth)
    }

    fn mode(&self, slot: usize) -> WidthMode {
        self.windows
            .get(slot)
            .map_or(WidthMode::Fixed, |w| w.mode())
    }

    fn choose(
        &mut self,
        slots: &[usize],
        widths: &mut [usize],
        allowed: std::ops::RangeInclusive<usize>,
        limits: (usize, usize),
    ) -> Result<(), WidthError> {
        let mode = self.mode(slots[0]);
        let windows = &self.windows;
        let profiles = slots.iter().map(|&slot| windows[slot].batch_profile());
        self.batch.choose(mode, profiles, widths, allowed, limits)
    }

    fn run(
        &mut self,
        s: &mut Session<B>,
        round: &mut [RoundRow<'_>],
    ) -> Result<(Vec<Committed>, usize), GateError> {
        let mut rows = Vec::with_capacity(round.len());
        let mut firsts = Vec::with_capacity(round.len());
        for r in round.iter() {
            s.select_slot(r.slot)?;
            let pos = s.pos();
            let l = self.before(s, r.slot, pos as usize, Call::Pass)?;
            l.stand(pos as usize, r.last);
            let mut ids = vec![r.last; 1 + r.width];
            let n = l.propose_ids(&mut ids[1..]);
            ids.truncate(1 + n);
            rows.push(ids);
            firsts.push(pos);
        }
        let slots: Vec<usize> = round.iter().map(|r| r.slot).collect();
        let mut windows: Vec<RoundWindow<'_>> = round
            .iter_mut()
            .zip(&rows)
            .zip(&firsts)
            .map(|((r, ids), &pos)| RoundWindow {
                slot: r.slot,
                pos,
                rows: ids,
                out: &mut *r.out,
                draw: r.draw.as_mut().map(|d| Draw {
                    take: &mut *d.take,
                    best: d.best,
                }),
            })
            .collect();
        let contexts = &mut self.windows;
        Ok(s.verify_rounds(&mut windows, |i, ids, kept| {
            let l = contexts[slots[i]].history_mut();
            ids[..kept].iter().for_each(|&id| l.push(id));
            Ok(())
        })?)
    }

    fn ran(&mut self, slot: usize, rows: usize, kept: usize) {
        if let Some(w) = self.windows.get_mut(slot) {
            w.round_ran(rows, kept);
        }
    }

    fn observe(&mut self, rows: &[usize], ms: f64) -> Result<(), WidthError> {
        self.batch.observe(rows.iter().copied(), ms)
    }
}

impl<B: MtpBody + Slots, const M: usize> SlotDrafts<B, M>
where
    B::Seq: 'static,
    Window<M>: Widths,
{
    /// [`SlotDrafts::before_row`] on `slot`, the session's selected one, the
    /// draft caught up through [`SlotWalks::gather`]: shared prompt rows
    /// walked now, step and verify rows gathered into `walks` for one store
    /// walk of the round's gathered rows ([`SlotWalks::run`]) before its
    /// pass. Refused as [`SlotDrafts::has`].
    pub(crate) fn gather_row(
        &mut self,
        s: &mut Session<B>,
        slot: usize,
        last: u32,
        walks: &mut SlotWalks<B>,
    ) -> Result<(), GateError> {
        self.before_row_by(s, slot, |d, s| walks.gather(d, s, last))
    }
}

/// The draft's join to the held sequence, when a call made one: how many
/// rows it caught up, or why it skips.
fn print_join<B: MtpBody, const M: usize>(spec: &mut Spec<B, M>, slot: usize) {
    if let Some(j) = spec.draft_mut().draft_mut().take_joined() {
        let record = Record::new(&record::MTP_PROMPT)
            .u("slot", slot)
            .u("start", j.start)
            .u("caught_up", j.caught_up)
            .w("skipped", j.skipped.unwrap_or("none"));
        // A draft that skipped because the card had no memory for its store says what the card
        // answered (the bytes asked, the free bytes, the driver's own words), on the one line.
        match spec.draft_mut().draft_mut().take_skip_cause() {
            Some(cause) => record.w("cause", cause.replace('\n', " ")).eprint(),
            None => record.eprint(),
        }
    }
}

/// A seat that prints the chooser's record ([`print_widths`]) names its group at its
/// start, so a list without it fails before the first drafted request.
pub(crate) fn serves_widths() {
    record::require(record::groups::drafted::WIDTH, "drafted::serves_widths");
}

/// The chooser's passes over the request a slot just finished and its state
/// at the request's end, as its `mtp width` record, printed at the slot's
/// next call that closes it out or at the server's stop: nothing under
/// `fixed`, whose passes are the draft's own, and nothing for a request that
/// ran no pass.
pub(crate) fn print_widths<D, C: Clock, const M: usize>(spec: &mut Speculative<Choosing<D, C>, M>) {
    record::require(record::groups::drafted::WIDTH, "drafted::print_widths");
    let choosing = spec.draft_mut();
    if choosing.mode() != WidthMode::Cost {
        return;
    }
    let t = choosing.take_tally();
    if t.passes() == 0 {
        return;
    }
    let r = Record::new(&record::MTP_WIDTH)
        .u("windows", t.windows)
        .csv("kept", &t.kept)
        .csv("widths", &t.widths)
        .f("e", t.e());
    record::width_gate(r, &choosing.gate_state(), t.closed).eprint();
}

#[cfg(test)]
mod tests {
    use super::*;
    use runtime::{Out, Recall};
    use std::cell::Cell;
    use std::rc::Rc;
    use std::time::Duration;

    /// The window of the recall draft a seat of an eight-row body serves, and
    /// the ids its proposal holds: the table is generic in its window, and
    /// these drive it as that seat's constructor does.
    const RECALL_ROWS: usize = 8;
    const RECALL_WIDTH: usize = RECALL_ROWS - 1;
    /// The rows of the recall draft's wide window on the Inkling 2 seat
    /// (`BLOOMERY_RECALL_WIDE=32`), and the ids its proposal holds.
    const WIDE_ROWS: usize = 32;
    const WIDE_WIDTH: usize = WIDE_ROWS - 1;

    /// A draw takes the card's best read only when it reads no more of a
    /// row's best than the read holds.
    #[test]
    fn a_draw_reads_best_up_to_the_cards_list() {
        let b = best::BEST;
        let cases = [
            (Some(1), true),
            (Some(b), true),
            (Some(b + 1), false),
            (None, false),
        ];
        assert_eq!(cases.map(|(k, _)| reads_best(k)), cases.map(|(_, r)| r));
    }

    /// Each side keeps its kind and bytes, and is taken only under that draft.
    #[test]
    fn parked_sides_keep_their_kind_and_refuse_a_different_draft() {
        use bloomery_gpu::arch::qwen3moe::{Body38, TargetRows};

        let arena = |c| (c == 0).then_some((TargetRows::Step, 1));
        let mut input = &[0u8; 3][..];
        let mtp = ParkedDraft {
            draft: Side::Mtp(Parked::take(&mut bytes::Take::new(&mut input), arena).unwrap()),
            off: None,
        };
        let lookup = ParkedDraft {
            draft: Side::Lookup(vec![2, 5, 7]),
            off: None,
        };
        for (side, tag) in [(None, 0u8), (Some(&mtp), 1), (Some(&lookup), 2)] {
            let mut out = Vec::new();
            let mut w = bytes::Put::new(&mut out);
            ParkedDraft::put(side, &mut w, |_| 0, &[]).unwrap();
            w.flush().unwrap();
            assert_eq!(out[0], tag, "saved files keep each draft kind's tag");
            let mut input = out.as_slice();
            let mut r = bytes::Take::new(&mut input);
            let back = ParkedDraft::take(&mut r, arena, &[]).unwrap();
            r.end().unwrap();
            assert_eq!(
                format!("{back:?}"),
                format!("{side:?}"),
                "the side keeps its kind and context"
            );
        }
        let none = SlotDrafts::<Body38, 2>::none();
        let mut mtp_table = SlotDrafts::<Body38, 2>::none();
        mtp_table.specs.push(None);
        let mut lookup_table = SlotDrafts::<Body38, 2>::none();
        lookup_table.history_drafts = Some(HistoryDrafts {
            windows: Vec::new(),
            one_row: Vec::new(),
            history: None,
            batch: runtime::width::Batch::default(),
        });
        none.takes(None).expect("no draft takes no side");
        mtp_table.takes(Some(&mtp)).expect("MTP takes its own side");
        lookup_table
            .takes(Some(&lookup))
            .expect("lookup takes its own side");
        for (table, side) in [(&mtp_table, &lookup), (&lookup_table, &mtp)] {
            let e = table.takes(Some(side)).expect_err("a different draft");
            assert!(
                e.to_string()
                    .contains("under one draft put back under the other"),
                "{e}"
            );
        }
        for (table, side) in [
            (&none, Some(&lookup)),
            (&mtp_table, None),
            (&lookup_table, None),
        ] {
            table.takes(side).expect_err("a different draft presence");
        }
    }

    /// Every id a saved side holds is checked against the vocabulary, the
    /// MTP draft's refresh as the lookup's context.
    #[test]
    fn parked_sides_refuse_ids_past_the_vocabulary() {
        use bloomery_gpu::arch::qwen3moe::TargetRows;

        let mut b = Vec::new();
        let mut w = bytes::Put::new(&mut b);
        w.one(1u8).unwrap();
        w.array(&[4u32, 9]).unwrap();
        w.one(5u32).unwrap();
        w.one(1u8).unwrap();
        w.count(0).unwrap();
        w.vals(&[0u8; 2]).unwrap(); // No last unit or skip.
        w.flush().unwrap();
        let arena = |c| (c == 1).then_some((TargetRows::Pass, 8));
        let mtp = ParkedDraft {
            draft: Side::Mtp(
                Parked::take(&mut bytes::Take::new(&mut b.as_slice()), arena).unwrap(),
            ),
            off: None,
        };
        let lookup = ParkedDraft {
            draft: Side::Lookup(vec![2, 9]),
            off: None,
        };
        let rows = |_, _, _| Ok(());
        for side in [&mtp, &lookup] {
            side.check(10, 6, rows).expect("ids below the vocabulary");
            let why = side.check(9, 6, rows).unwrap_err().to_string();
            assert!(
                why.contains("a saved draft id 9 past the vocabulary of 9"),
                "{why}"
            );
        }
    }

    /// The walls the target's calls take: a verify of the lookup's two rows
    /// costs 1.35 of the plain step.
    const STEP: Duration = Duration::from_millis(10);
    const VERIFY: Duration = Duration::from_micros(13_500);
    const PROMPT: Duration = Duration::from_millis(40);
    /// What a verified row yields once an earlier row did not hold the
    /// stream's id: an id no stream holds.
    const POISON: u32 = u32::MAX;

    /// A target that walks a fixed id stream, the id at position `i` its
    /// `ids[i % len]` and each call's argmax the id at the position after
    /// the call's last row, each call taking its wall of the clock every
    /// slot's target shares.
    struct Position {
        pos: u32,
        verified: u32,
        verify_wall: Duration,
        ids: Rc<[u32]>,
        clock: Rc<Cell<Duration>>,
    }

    impl Position {
        fn new(ids: &Rc<[u32]>, clock: &Rc<Cell<Duration>>) -> Position {
            Position {
                pos: 0,
                verified: 0,
                verify_wall: VERIFY,
                ids: Rc::clone(ids),
                clock: Rc::clone(clock),
            }
        }

        fn id(&self, at: u32) -> u32 {
            self.ids[at as usize % self.ids.len()]
        }

        fn took(&self, wall: Duration) {
            self.clock.set(self.clock.get() + wall);
        }

        /// The lookup's prompt call on `slot` of the stream's id at the
        /// target's position.
        fn begin(&mut self, l: &mut HistoryDrafts<Position>, slot: usize) {
            let id = self.id(self.pos);
            l.prompt_call(self, slot, &[id], |t| {
                Ok(t.prompt(&[id], Want::Argmax)?.argmax())
            })
            .unwrap();
        }

        /// The lookup's pass on `slot` from the stream's id at the target's
        /// position.
        fn pass(&mut self, l: &mut HistoryDrafts<Position>, slot: usize) {
            let last = self.id(self.pos);
            l.pass(self, slot, last, Taking::Argmax, &mut Vec::new())
                .unwrap();
        }
    }

    impl Target for Position {
        type Error = WidthError;
        fn pos(&self) -> u32 {
            self.pos
        }
        fn ctx(&self) -> u32 {
            1 << 16
        }
        fn prompt(&mut self, ids: &[u32], _: Want) -> Result<Out<'_>, WidthError> {
            self.pos += u32::try_from(ids.len()).unwrap();
            self.took(PROMPT);
            Ok(Out::Argmax(self.id(self.pos)))
        }
        fn step(&mut self, _: u32, _: Want) -> Result<Out<'_>, WidthError> {
            self.pos += 1;
            self.took(STEP);
            Ok(Out::Argmax(self.id(self.pos)))
        }
        fn keepable(&self, n: u32) -> u32 {
            n.min(self.pos)
        }
        fn cut(&mut self, n: u32) -> Result<(), WidthError> {
            self.pos = n;
            Ok(())
        }
        fn reset(&mut self) -> Result<(), WidthError> {
            self.pos = 0;
            Ok(())
        }
    }

    impl Verify for Position {
        const MAX_ROWS: usize = RECALL_ROWS;
        /// The wide window the Inkling 2 seat's recall draft serves ([`WIDE_ROWS`]).
        const WINDOW_ROWS: usize = WIDE_ROWS;
        /// Causal: row `r`'s argmax is the stream's id after position
        /// `at + r` while every row up to it held the stream's own id, and
        /// `POISON` once one did not, so a pass that keeps what stood past a
        /// refused row keeps ids no stream holds.
        fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], WidthError> {
            let at = self.pos;
            self.verified = u32::try_from(M).unwrap();
            self.pos += self.verified;
            self.took(self.verify_wall);
            let mut standing = true;
            Ok(std::array::from_fn(|r| {
                let r = u32::try_from(r).unwrap();
                standing &= rows[r as usize] == self.id(at + r);
                if standing {
                    self.id(at + 1 + r)
                } else {
                    POISON
                }
            }))
        }
        /// A wide window's rows are the same causal walk.
        fn verify_wide<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], WidthError> {
            self.verify(rows)
        }
        fn commit(&mut self, accepted: usize) -> Result<(), WidthError> {
            self.pos -= self.verified - u32::try_from(accepted).unwrap();
            Ok(())
        }
    }

    impl RowLogits for Position {
        fn row_logits(&mut self, _: usize) -> Result<&[f32], WidthError> {
            unreachable!()
        }
    }

    /// The clock the targets' calls move.
    struct Shared(Rc<Cell<Duration>>);
    impl Clock for Shared {
        fn now(&mut self) -> Duration {
            self.0.get()
        }
    }

    /// `slots` windows of the history draft `draft` makes (one a slot), `M`
    /// rows each, under `mode` by `rule`, on `clock`.
    fn table<D, const M: usize>(
        slots: usize,
        draft: impl Fn() -> D,
        (mode, rule): (WidthMode, Rule),
        clock: &Rc<Cell<Duration>>,
    ) -> HistoryDrafts<Position>
    where
        D: Draft<Position> + HistoryDraft + 'static,
        Window<M>: Widths,
    {
        let window = |_| -> Box<dyn HistoryWindow<Position>> {
            Box::new(Speculative::<_, M>::new(
                <D as Chosen<Position>>::choosing_by(draft(), mode, rule, Shared(Rc::clone(clock)))
                    .unwrap(),
            ))
        };
        HistoryDrafts {
            windows: (0..slots).map(window).collect(),
            one_row: vec![false; slots],
            history: None,
            batch: runtime::width::Batch::default(),
        }
    }

    /// The lookup of `slots` slots under the cost mode, by `rule`, on
    /// `clock`.
    fn lookups(slots: usize, rule: Rule, clock: &Rc<Cell<Duration>>) -> HistoryDrafts<Position> {
        table::<Lookup, LOOKUP_ROWS>(slots, Lookup::new, (WidthMode::Cost, rule), clock)
    }

    /// The recall draft of `slots` slots as a seat serves it, every width
    /// verified (`Fixed`), on `clock`.
    fn recalls(slots: usize, clock: &Rc<Cell<Duration>>) -> HistoryDrafts<Position> {
        table::<Recall<RECALL_WIDTH>, RECALL_ROWS>(
            slots,
            Recall::served,
            (WidthMode::Fixed, Recall::<RECALL_WIDTH>::RULE),
            clock,
        )
    }

    /// The recall draft of `slots` slots over the wide window ([`WIDE_ROWS`]) the Inkling 2 seat
    /// serves by default, every width verified (`Fixed`), on `clock`.
    fn wide_recalls(slots: usize, clock: &Rc<Cell<Duration>>) -> HistoryDrafts<Position> {
        table::<Recall<WIDE_WIDTH>, WIDE_ROWS>(
            slots,
            Recall::served,
            (WidthMode::Fixed, Recall::<WIDE_WIDTH>::RULE),
            clock,
        )
    }

    /// What `slot`'s chooser's gate stands on.
    fn gate(l: &HistoryDrafts<Position>, slot: usize) -> runtime::width::GateState {
        l.windows[slot].gate_state()
    }

    /// The medians of a plain step's and a verify's own walls.
    fn walls() -> Vec<Option<f64>> {
        [STEP, VERIFY].map(|w| Some(w.as_secs_f64() * 1e3)).to_vec()
    }

    /// A draft takes a sampled pass while its window is within the captured pass: the lookup's
    /// two rows and the recall draft's eight, not the recall draft's wide window, whose widest
    /// verify keeps no row's logits (`GpuModel::step_wide`).
    #[test]
    fn a_wide_window_takes_no_sampled_pass() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        assert!(lookups(1, Lookup::RULE, &clock).takes_sampled());
        assert!(recalls(1, &clock).takes_sampled());
        assert!(!wide_recalls(1, &clock).takes_sampled());
    }

    /// A draw from the rows' logits on a wide window is refused by name before the target or the
    /// context moves; the same window's greedy pass runs.
    #[test]
    fn a_sampled_pass_on_a_wide_window_is_refused_before_it_runs() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids: Rc<[u32]> = Rc::new([1_u32, 2, 3, 4]);
        let mut t = Position::new(&ids, &clock);
        let mut l = wide_recalls(1, &clock);
        t.begin(&mut l, 0);
        let (pos, context) = (t.pos, l.windows[0].history().context().to_vec());
        let last = t.id(pos);
        let mut out = Vec::new();
        for best in [false, true] {
            let take = Taking::Drawn(&mut NoRow, best);
            let e = l.pass(&mut t, 0, last, take, &mut out).unwrap_err();
            assert_eq!(
                e.to_string(),
                format!(
                    "a sampled pass on a window of {WIDE_ROWS} rows: a wide verify keeps no row's logits"
                )
            );
            assert_eq!(
                (t.pos, &out[..]),
                (pos, &[][..]),
                "the target stands where it stood"
            );
            assert_eq!(l.windows[0].history().context(), &context[..]);
        }
        t.pass(&mut l, 0);
        assert!(t.pos > pos, "the greedy pass ran");
    }

    /// A sampler that takes its rows' argmaxes drafts as the greedy pass does, no row's logits
    /// read, each kept id in its history, and a pass it ends keeps nothing past that id though the
    /// proposal held the next. Mutant: `SampleRow` that leaves `ends_pass` or `takes_argmax` to
    /// [`BestPick`]'s defaults.
    #[test]
    fn a_draw_that_takes_argmaxes_drafts_as_the_greedy_pass() {
        struct Ending {
            ends: u32,
            last: Option<u32>,
        }
        impl serve::SamplerDraw for Ending {
            fn takes_argmax(&self) -> bool {
                true
            }
            fn took(&mut self, argmax: u32) {
                self.last = Some(argmax);
            }
            fn ends_pass(&mut self) -> bool {
                self.last == Some(self.ends)
            }
            fn sample(&mut self, _: &[f32], _: &[u32]) -> u32 {
                unreachable!()
            }
        }
        let pass = |ends: Option<u32>| {
            let clock = Rc::new(Cell::new(Duration::ZERO));
            let ids: Rc<[u32]> = Rc::new([1_u32, 2, 3, 4]);
            let mut t = Position::new(&ids, &clock);
            let mut l = recalls(1, &clock);
            t.begin(&mut l, 0);
            while (t.pos as usize) < 3 * ids.len() {
                t.pass(&mut l, 0);
            }
            let (from, last, mut out) = (t.pos, t.id(t.pos), Vec::new());
            let mut history = vec![9];
            if let Some(ends) = ends {
                let mut sampler: Sampler = Box::new(Ending { ends, last: None });
                let mut row = SampleRow {
                    sampler: &mut sampler,
                    history: &mut history,
                };
                l.pass(&mut t, 0, last, Taking::Drawn(&mut row, true), &mut out)
                    .unwrap();
                assert_eq!(history[1..], out, "the history holds the ids the pass kept");
            } else {
                l.pass(&mut t, 0, last, Taking::Argmax, &mut out).unwrap();
            }
            assert_eq!(t.pos - from, u32::try_from(out.len()).unwrap());
            out
        };
        let greedy = pass(None);
        assert!(greedy.len() > 3, "ids to keep past the end: {greedy:?}");
        assert_eq!(pass(Some(u32::MAX)), greedy);
        assert_eq!(pass(Some(greedy[2])), greedy[..3]);
    }

    /// A draw nothing reads: the wide window's refusal comes before any row is.
    struct NoRow;
    impl BestPick for NoRow {
        fn pick_row(&mut self, _: &[f32]) -> u32 {
            unreachable!()
        }
        fn pick_best(&mut self, _: &[(u32, f32)]) -> Option<u32> {
            unreachable!()
        }
    }

    /// A table of no draft runs every slot's pass as one plain step, none of
    /// its slots off: the condition the Qwen3.8 seat reads a step's PLE rows
    /// ahead on.
    #[test]
    fn a_table_of_no_draft_passes_one_row_on_every_slot() {
        let none = SlotDrafts::<bloomery_gpu::arch::qwen3moe::Body38, 2>::none();
        for slot in 0..3 {
            assert_eq!(none.pass_rows(slot), 1, "slot {slot}");
            assert!(!none.is_off(slot), "slot {slot}");
        }
    }

    /// A pass on a slot whose lookup sits out asks for one row's room, on that slot alone, until
    /// the slot starts over. Mutants: `window_rows` answering the window's rows, `sit_out` holding
    /// no slot, `restart` keeping the hold.
    #[test]
    fn a_slot_whose_lookup_sits_out_needs_room_for_one_row() {
        use bloomery_gpu::arch::qwen3moe::Body38;

        type Target38 = Session<Body38>;
        let window = |_| -> Box<dyn HistoryWindow<Target38>> {
            let choosing =
                <Lookup as Chosen<Target38>>::choosing(Lookup::new(), WidthMode::Fixed).unwrap();
            Box::new(Speculative::<_, LOOKUP_ROWS>::new(choosing))
        };
        let mut table = SlotDrafts::<Body38, 2>::none();
        table.history_drafts = Some(HistoryDrafts {
            windows: (0..2).map(window).collect(),
            one_row: vec![false; 2],
            history: None,
            batch: runtime::width::Batch::default(),
        });
        let rows = |t: &SlotDrafts<Body38, 2>| [0, 1].map(|slot| t.window_rows(slot));
        assert_eq!(rows(&table), [2, 2]);
        table.sit_out(0, 7).unwrap();
        assert_eq!(rows(&table), [1, 2]);
        table.restart(0).unwrap();
        assert_eq!(rows(&table), [2, 2]);
    }

    #[test]
    fn lookup_prompt_discards_the_prior_last_token() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids: Rc<[u32]> = Rc::new([1_u32, 2, 3, 4]);
        let mut t = Position::new(&ids, &clock);
        let mut l = lookups(1, Lookup::RULE, &clock);
        t.begin(&mut l, 0);
        t.begin(&mut l, 0);
        assert_eq!(l.windows[0].history().context(), &ids[..3]);
    }

    /// A slot held to one row takes the stream one id a pass, a window's
    /// accepts none of it, and its context follows, while the other slot's
    /// window runs as before; the conversation's next prompt call gives the
    /// window back with the context whole, and so does a reset. Mutants: the
    /// hold read by no pass (a pass verifies two rows), the step not told to
    /// the context (it stays short of the slot), and the hold kept through the
    /// prompt call or the reset.
    #[test]
    fn a_lookup_held_to_one_row_steps_until_its_slots_next_request() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids: Rc<[u32]> = Rc::new([1_u32, 2, 3, 4]);
        let rule = (WidthMode::Fixed, Lookup::RULE);
        let mut l = table::<Lookup, LOOKUP_ROWS>(2, Lookup::new, rule, &clock);
        let mut two = [Position::new(&ids, &clock), Position::new(&ids, &clock)];
        for (slot, t) in two.iter_mut().enumerate() {
            t.begin(&mut l, slot);
            for _ in 0..8 {
                t.pass(&mut l, slot);
            }
        }
        l.hold_to_one_row(0).unwrap();
        let from = [two[0].pos, two[1].pos];
        for (slot, t) in two.iter_mut().enumerate() {
            t.pass(&mut l, slot);
            t.pass(&mut l, slot);
        }
        assert_eq!([two[0].pos - from[0], two[1].pos - from[1]], [2, 4]);
        let ids_of = |l: &HistoryDrafts<Position>, slot| l.proposes(slot, 1).unwrap();
        assert_eq!([ids_of(&l, 0), ids_of(&l, 1)], [0, 1]);
        let held = l.windows[0].history().context();
        assert_eq!(held.len(), two[0].pos as usize + 1);
        assert_eq!(held.last(), Some(&two[0].id(two[0].pos)));

        two[0].begin(&mut l, 0);
        assert_eq!(ids_of(&l, 0), 1);
        let held = l.windows[0].history().context();
        assert_eq!(held.len(), two[0].pos as usize + 1);

        l.hold_to_one_row(0).unwrap();
        l.forget(0).unwrap();
        assert_eq!(ids_of(&l, 0), 1);
        assert!(l.hold_to_one_row(2).is_err());
    }

    #[test]
    fn a_lookup_prompt_call_of_no_id_is_refused() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids: Rc<[u32]> = Rc::new([1_u32]);
        let mut t = Position::new(&ids, &clock);
        let mut l = lookups(1, Lookup::RULE, &clock);
        let e = l.prompt_call(&mut t, 0, &[], |_| Ok(1)).unwrap_err();
        assert_eq!(e.to_string(), "slot 0: the lookup's prompt call of no id");
    }

    #[test]
    fn turns_land_each_slots_cost_before_the_other_slots_expensive_pass() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids: Rc<[u32]> = Rc::new([7_u32]);
        let mut targets = [Position::new(&ids, &clock), Position::new(&ids, &clock)];
        targets[1].verify_wall = Duration::from_millis(400);
        let mut specs = std::array::from_fn::<_, 2, _>(|slot| {
            let choosing = <Lookup as Chosen<Position>>::choosing_by(
                Lookup::new(),
                WidthMode::Cost,
                Rule {
                    min_timings: 1,
                    ..Lookup::RULE
                },
                Shared(Rc::clone(&clock)),
            )
            .unwrap();
            let mut spec = Speculative::<_, LOOKUP_ROWS>::new(choosing);
            spec.prompt(&mut targets[slot], &[7]).unwrap();
            spec
        });
        for _ in 0..12 {
            for slot in 0..2 {
                let t = &mut targets[slot];
                pass_in_turn(&mut specs[slot], t, 7, &mut Argmax, &mut Vec::new()).unwrap();
            }
        }
        for slot in 0..2 {
            assert_eq!(
                specs[slot].draft().gate_state().costs,
                [STEP, targets[slot].verify_wall].map(|wall| Some(wall.as_secs_f64() * 1e3)),
                "slot {slot}: only its own pass contributes to its cost"
            );
        }
    }

    /// A pass's wall is read as its width's cost, whatever a call between
    /// it and its slot's next pass does ([`HistoryWindow::pass`]), and no
    /// such call's wall is: nothing, a plain step back to where the pass
    /// ended after a cut (a request whose prompt the cache holds but its
    /// last id), a prompt call back to it, a reset or a state put back of
    /// the slot, and another slot's prompt call and pass. Each case's first
    /// pass verifies the warm-up's width 1, its second steps the warm-up's
    /// plain step.
    #[test]
    fn a_pass_reads_its_own_wall_alone() {
        type Between = fn(&mut HistoryDrafts<Position>, &mut Position, &mut Position);
        let cases: [(&str, Between); 6] = [
            ("nothing", |_, _, _| {}),
            ("a plain step", |l, t, _| {
                let end = t.pos();
                t.cut(end - 1).unwrap();
                let last = t.id(end - 1);
                let next = t.step(last, Want::Argmax).unwrap().argmax();
                l.stepped(t, 0, last, next).unwrap();
            }),
            ("a prompt call", |l, t, _| {
                let end = t.pos();
                t.cut(end - 1).unwrap();
                t.begin(l, 0);
            }),
            ("a reset", |l, _, _| l.forget(0).unwrap()),
            ("a state put back", |l, _, _| {
                let ctx = l.park(0).unwrap();
                l.unpark(0, &ctx).unwrap();
            }),
            ("another slot's pass", |l, _, other| {
                other.begin(l, 1);
                other.pass(l, 1);
            }),
        ];
        let ids: Rc<[u32]> = Rc::new([7_u32]);
        let mut wrong = Vec::new();
        for (what, between) in cases {
            let clock = Rc::new(Cell::new(Duration::ZERO));
            let rule = Rule {
                min_timings: 1,
                ..Lookup::RULE
            };
            let mut l = lookups(2, rule, &clock);
            let mut t = Position::new(&ids, &clock);
            let mut other = Position::new(&ids, &clock);
            t.begin(&mut l, 0);
            t.pass(&mut l, 0);
            let end = t.pos();
            between(&mut l, &mut t, &mut other);
            assert_eq!(
                t.pos(),
                end,
                "{what}: the target stands where the pass ended"
            );
            t.pass(&mut l, 0);
            let costs = gate(&l, 0).costs;
            if costs != walls() {
                wrong.push((what, costs));
            }
        }
        assert!(
            wrong.is_empty(),
            "the costs read are not the passes' own walls {:?}: {wrong:?}",
            walls()
        );
    }

    /// The server's stop prints every slot's record of its last request
    /// ([`HistoryDrafts::close`]): no call follows that request to close its
    /// chooser out, and without the stop its passes go unprinted.
    #[test]
    fn the_stop_prints_every_slots_last_request() {
        let ids: Rc<[u32]> = Rc::new([7_u32]);
        let unprinted = |stop: bool| {
            let clock = Rc::new(Cell::new(Duration::ZERO));
            let mut l = lookups(2, Lookup::RULE, &clock);
            for slot in 0..2 {
                let mut t = Position::new(&ids, &clock);
                t.begin(&mut l, slot);
                t.pass(&mut l, slot);
            }
            if stop {
                l.close();
            }
            l.windows
                .iter_mut()
                .map(|w| w.unprinted())
                .collect::<Vec<_>>()
        };
        assert_eq!(unprinted(false), [1, 1], "each slot ran one pass");
        assert_eq!(unprinted(true), [0, 0], "the stop printed every slot's");
    }

    /// Two slots that take turns, each a lookup whose proposals the target
    /// keeps about one in eight while a verify costs 1.35 of the plain step:
    /// each slot's chooser reads every pass at its own wall, so its warm-up
    /// ends, and the gate closes on what the slot's proposals kept.
    #[test]
    fn slots_that_take_turns_each_close_a_lookup_that_does_not_pay() {
        let mut x = 0x2545_f491_u32;
        let ids: Rc<[u32]> = (0..4093)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x % 8
            })
            .collect();
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let mut l = lookups(2, Lookup::RULE, &clock);
        let mut t = [Position::new(&ids, &clock), Position::new(&ids, &clock)];
        for (slot, t) in t.iter_mut().enumerate() {
            t.begin(&mut l, slot);
        }
        for i in 0..400 {
            t[i % 2].pass(&mut l, i % 2);
        }
        for slot in 0..2 {
            let state = gate(&l, slot);
            assert_eq!(state.costs, walls(), "slot {slot}: the warm-up's costs");
            assert_eq!(
                state.width, 0,
                "slot {slot}: the gate stays open, {state:?}"
            );
        }
    }

    /// A stream whose id at position `i` is `phrase[i % phrase.len()]` for
    /// the first `n` positions, then `tail` made after: two such streams
    /// agree below `n` and part there, as a sequence that was cut back and
    /// went on differently does.
    fn stream(phrase: &[u32], n: usize, tail: u32, len: usize) -> Rc<[u32]> {
        (0..len)
            .map(|i| {
                if i < n {
                    phrase[i % phrase.len()]
                } else {
                    tail + u32::try_from(i).unwrap()
                }
            })
            .collect()
    }

    /// One pass on `slot` from the stream's id at the target's position: the
    /// ids it kept and what it drafted.
    fn passed(
        t: &mut Position,
        l: &mut HistoryDrafts<Position>,
        slot: usize,
    ) -> (Drafted, Vec<u32>) {
        let last = t.id(t.pos);
        let mut out = Vec::new();
        let drafted = l.pass(t, slot, last, Taking::Argmax, &mut out).unwrap();
        (drafted, out)
    }

    const PHRASE: [u32; 10] = [7, 3, 9, 4, 8, 1, 6, 2, 5, 0];

    /// The phrase repeated, every `every`th position (the last of each run)
    /// an id the phrase never holds: a stream that a draft of the history
    /// follows for a while and is refused on.
    fn glitched(phrase: &[u32], every: usize, len: usize) -> Rc<[u32]> {
        (0..len)
            .map(|i| {
                if i % every == every - 1 {
                    9000 + u32::try_from(i).unwrap()
                } else {
                    phrase[i % phrase.len()]
                }
            })
            .collect()
    }

    /// The recall draft behind the one owner keeps the target's own ids
    /// whatever it proposed (the kept ids are the plain stream's, pass after
    /// pass, the refused rows' ids never kept), proposes nothing before its
    /// context holds a match, and then proposes its whole width and has it
    /// kept until the stream breaks the phrase, where the pass keeps what
    /// stood and no more. Mutants: a kept id past what the pass verified or
    /// past a refused row, a proposal short of the width, one before any
    /// match.
    #[test]
    fn a_recall_window_keeps_the_streams_own_ids_and_drafts_its_width() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids = glitched(&PHRASE, 23, 4096);
        let mut t = Position::new(&ids, &clock);
        let mut l = recalls(1, &clock);
        t.begin(&mut l, 0);
        assert_eq!(l.rows(), RECALL_ROWS);
        assert_eq!(l.kind(), "recall");
        let (mut got, mut passes, mut drafted_at) = (Vec::new(), 0, Vec::new());
        while got.len() < 200 {
            let (d, out) = passed(&mut t, &mut l, 0);
            drafted_at.push(d);
            got.extend(out);
            passes += 1;
        }
        let want: Vec<u32> = (2..2 + got.len()).map(|i| ids[i]).collect();
        assert_eq!(got, want, "the kept ids are the stream's own");
        assert_eq!(
            drafted_at[0],
            Drafted::default(),
            "no match yet, no proposal"
        );
        let whole = Drafted {
            proposed: RECALL_WIDTH,
            accepted: RECALL_WIDTH,
        };
        assert!(
            drafted_at.contains(&whole),
            "a run of the phrase is matched and its whole width kept: {drafted_at:?}"
        );
        assert!(
            drafted_at
                .iter()
                .any(|d| d.proposed > 0 && d.accepted < d.proposed),
            "the stream breaks the phrase and a proposal is refused: {drafted_at:?}"
        );
        assert!(
            drafted_at.iter().all(|d| d.accepted <= d.proposed),
            "{drafted_at:?}"
        );
        assert!(
            passes * 2 < got.len(),
            "{passes} passes kept {} ids: the draft pays",
            got.len()
        );
    }

    /// A target that is cut back and goes on differently leaves no id of the
    /// tail it left in the draft's context: the context follows the
    /// positions the calls stand at. Mutant: a pass that does not stand its
    /// context at the target's position keeps the old tail.
    #[test]
    fn a_cut_leaves_no_stale_tail_in_a_recall_context() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let cut = 14;
        let first = stream(&PHRASE, usize::MAX, 0, 4096);
        let then = stream(&PHRASE, cut, 1000, 4096);
        let mut t = Position::new(&first, &clock);
        let mut l = recalls(1, &clock);
        t.begin(&mut l, 0);
        while (t.pos() as usize) < cut + 12 {
            passed(&mut t, &mut l, 0);
        }
        t.cut(u32::try_from(cut).unwrap()).unwrap();
        t.ids = Rc::clone(&then);
        let mut got = Vec::new();
        for _ in 0..4 {
            got.extend(passed(&mut t, &mut l, 0).1);
        }
        let ctx = l.windows[0].history().context().to_vec();
        assert_eq!(
            ctx[..],
            then[..ctx.len()],
            "the context is the new sequence"
        );
        assert_eq!(
            got[..],
            then[cut + 1..cut + 1 + got.len()],
            "and its ids kept"
        );
    }

    /// A state put back as a slot's context (a saved side) is the context
    /// the draft then proposes from, whichever history draft saved it: what
    /// the lookup parked puts back under the recall draft and the reverse,
    /// and the table proposes what a fresh one built over the same ids
    /// does. Mutants: a put back that starts the context over; one that
    /// leaves the tables as they were.
    #[test]
    fn a_state_put_back_is_the_context_a_recall_draft_proposes_from() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let ids = stream(&PHRASE, usize::MAX, 0, 4096);
        let mut t = Position::new(&ids, &clock);
        let mut lookup = lookups(1, Lookup::RULE, &clock);
        t.begin(&mut lookup, 0);
        for _ in 0..30 {
            passed(&mut t, &mut lookup, 0);
        }
        let saved = lookup.park(0).unwrap();
        assert!(saved.len() > 30, "the lookup held the sequence");
        let mut recall = recalls(2, &clock);
        // Slot 1 holds another sequence; slot 0 takes the saved state.
        recall.unpark(1, &[1, 2, 3, 1, 2]).unwrap();
        recall.unpark(0, &saved).unwrap();
        assert_eq!(recall.park(0).unwrap(), saved);
        let mut fresh = Recall::<RECALL_WIDTH>::served();
        fresh.rebuild(&saved);
        let (mut want, mut got) = ([0u32; RECALL_WIDTH], [0u32; RECALL_WIDTH]);
        let w = fresh.propose_ids(&mut want);
        let g = recall.windows[0].history().propose_ids(&mut got);
        assert_eq!((g, got), (w, want), "the same ids from the same context");
        assert_eq!(w, RECALL_WIDTH, "the saved sequence is a periodic match");
        assert_eq!(recall.park(1).unwrap(), [1, 2, 3, 1, 2], "slot 1 untouched");
        let back = recall.park(0).unwrap();
        lookup.unpark(0, &back).unwrap();
        assert_eq!(lookup.park(0).unwrap(), saved, "and the other way");
    }

    /// `/props` names the history draft the table holds and its width.
    #[test]
    fn props_name_the_history_draft_and_its_width() {
        let clock = Rc::new(Cell::new(Duration::ZERO));
        let rows = |l: &HistoryDrafts<Position>| (l.kind(), l.rows());
        let (lookup, recall) = (lookups(1, Lookup::RULE, &clock), recalls(1, &clock));
        assert_eq!(rows(&lookup), ("lookup", 2));
        assert_eq!(rows(&recall), ("recall", RECALL_ROWS));
        let drafts = |p: EngineProps| p.draft.unwrap();
        let (lookup, recall) = (
            drafts(lookup.props(EngineProps::default())),
            drafts(recall.props(EngineProps::default())),
        );
        assert_eq!(
            (recall.model.as_str(), recall.kind.as_deref(), recall.n_max),
            ("recall", Some("recall"), Some(7))
        );
        assert_eq!(
            (lookup.model.as_str(), lookup.kind.as_deref(), lookup.n_max),
            ("lookup", Some("lookup"), Some(1))
        );
    }
}
