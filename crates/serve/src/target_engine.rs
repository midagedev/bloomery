//! The server's engine over a generation target: [`TargetEngine`] implements
//! `serve::Engine` over any [`runtime::Target`] beside the file's
//! vocabulary, so a request's ids are the ones the target's own loop picks for
//! the same prompt. Host code, every OS: the Metal session and the host
//! engine are served through it.
//!
//! What it maps:
//!
//! - `prefill` is the target's prompt call, its pick dropped, and one line
//!   on stderr naming its positions, its ids, the marks it kept and its
//!   wall; `next` is one step, [`Want::Argmax`] for a greedy request (the
//!   session chains the pick into the token ahead) and [`Want::Logits`] for
//!   one that samples, the row copied into the server's buffer;
//! - `prefill_marked` is that call with the server's marks handed to the
//!   target ([`Target::prompt_marked`]), and `prefill_splits` cuts nowhere:
//!   the target keeps each mark as a point inside the call, so the start of
//!   each chat message is one without a call of its own. A cut is not
//!   bit-neutral here — a part of at most a step's window steps where the
//!   one call passes — so the server asks for none;
//! - `keepable`, `cut`, `reset` and `ctx_max` are the target's own rules: a
//!   prefix the target cannot keep is a reset, and why is the target's
//!   [`runtime::seqstate::Why`] word.
//!
//! A drafted engine ([`TargetEngine::drafted`]) is the same engine over a
//! [`DraftWindow`]: the prompt call, the steps and the passes go through the
//! window, and `advance` is one pass of it, [`Engine::advance_rows`] rows at
//! most. The window's draft proposes and the target verifies, so a kept id is
//! the target's own argmax and a request's ids are the plain engine's.
//! `advance_sampled` is that pass told to the request's pick, for one that
//! takes the argmaxes alone ([`Engine::drafts_watched`]: a request watched
//! for a call opener, in its free text). The
//! draft joins a sequence only where it holds the rows below the position: a
//! reset starts it over, and a cut to a position the draft rejoins keeps it
//! ([`DraftWindow::rejoins`]: the MTP draft where the checkpoint carries the
//! target's hidden row, the lookup anywhere, its context following the
//! target by positions). A cut to a position it cannot rejoin turns the MTP
//! draft off until the next reset, every call then the target's own.
//!
//! A step that reads the logits row leaves what a greedy one leaves: the
//! target's hidden row of its position, where the draft's next walk reads it.
//! So in a request that takes passes ([`Engine::will_reply`]), a call's steps
//! before, between and behind its free text are told to the draft as greedy
//! steps are, one row of its store walked a step, and the next pass proposes.
//! Without them the draft would need the hidden row of every position of the
//! call, which nothing keeps. In a request that takes none (one that samples)
//! the draft would be walked for nothing: the first such step turns it off
//! until the next reset.
//!
//! An engine built [`TargetEngine::with_media`] takes images: the server
//! renders an image part as the [`MediaTarget`]'s model's placeholder, and a
//! prompt call whose ids carry images is the media target's call
//! ([`MediaTarget::prompt`]), the marks handed on as for a text call. A draft
//! window is told to skip such a call, as for a logits step: its rows hold no
//! image. An engine built without one refuses an image by name.
//!
//! What it refuses, by name: a target whose head rows are not the
//! vocabulary's count, at construction, so a sampled row is never cut or
//! padded.

use std::fmt::Display;
use std::sync::Arc;
use std::time::Instant;

use crate::media::{MediaFeed, SharedMediaModel};
use crate::target_seq;
use crate::{
    Drafted, Engine, EngineError, EngineProps, Sampler, Saved, SavedState, StateBytes, StateError,
    Tokenizer,
};
use runtime::mtp::side as mtp_side;
use runtime::mtp::{Host, MtpDraft, Parked, Refused};
use runtime::prompt::CallEnd;
use runtime::seqbytes::{SeqBytes, StateFault};
use runtime::{
    Choosing, Committed, Draft, Lookup, Out, Picking, Plain, Speculative, Target, Told, Verify,
    Want, WidthError, Widths, Window,
};
use std::io::Write;

/// The draft a [`TargetEngine`] runs beside its target: what the engine's
/// calls do to it and what a pass is. [`Undrafted`] is no draft, one step a
/// pass.
pub trait DraftWindow<T: Target> {
    /// The most rows one pass runs.
    const ROWS: usize;

    /// The prompt call of `ids` from the target's position, a point at each
    /// of `marks` ([`Target::prompt_marked`]'s contract), its pick dropped.
    ///
    /// # Errors
    ///
    /// The target's, or the draft's.
    fn prompt(&mut self, t: &mut T, ids: &[u32], marks: &[u32]) -> Result<(), T::Error>;

    /// Before a plain step of `last`: the rows the draft left waiting, which
    /// the step would overwrite, are walked.
    ///
    /// # Errors
    ///
    /// The target's, or the draft's.
    fn before_step(&mut self, t: &mut T, last: u32) -> Result<(), T::Error>;

    /// After a plain step of `last` that took `next`.
    ///
    /// # Errors
    ///
    /// The target's, or the draft's.
    fn stepped(&mut self, t: &mut T, last: u32, next: u32) -> Result<(), T::Error>;

    /// One greedy pass from `last`, the tokens it keeps appended to `out`:
    /// each kept token told to `hear`, and none kept past one it answers
    /// `true` to ([`Told`]).
    ///
    /// # Errors
    ///
    /// The target's, or the draft's.
    fn pass(
        &mut self,
        t: &mut T,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error>;

    /// The target was reset: the draft starts over and drafts again.
    fn reset(&mut self);

    /// Before the target is cut to `n`, a position below the one it stands
    /// at: whether the draft keeps drafting after the cut. Asked before the
    /// cut moves the target, which a host may need to see as it stands.
    fn rejoins(&self, t: &T, n: u32) -> bool;

    /// The target was cut back to `at`, a position below the one it stood
    /// at: the draft rejoins there when [`DraftWindow::rejoins`] held, and is
    /// off until the next reset otherwise.
    fn cut(&mut self, at: u32, rejoins: bool);

    /// The draft proposes nothing, and every call is the target's own, until
    /// the next reset: a step read the logits row in a request that takes no
    /// pass, or the target moved where the draft holds no rows to rejoin at.
    fn skip(&mut self, why: &'static str);

    /// How the last prompt call joined the draft to the sequence, once.
    fn joined(&mut self) -> Option<String>;

    /// Why the draft proposes nothing for the sequence the target holds, as a word
    /// ([`off_word`]), until the next reset; `None` when it drafts, and for a draft that cannot
    /// be off (the default).
    fn off(&self, t: &T) -> Option<&'static str> {
        let _ = t;
        None
    }

    /// The bytes of the draft's side of the sequence the target holds, which the engine's saved
    /// state carries after the target's own ([`DraftWindow::save_side`]): what a restored sequence
    /// needs for the draft to propose again where the saved one stood. `None` (the default): this
    /// draft keeps no side, and a state is the target's bytes alone.
    fn side_len(&self, t: &T) -> Option<u64> {
        let _ = t;
        None
    }

    /// The draft's side, exactly [`DraftWindow::side_len`] bytes, the draft and the target
    /// unchanged. Called only where `side_len` answered.
    ///
    /// # Errors
    ///
    /// The stream's, or the draft's own.
    fn save_side(&self, t: &T, out: &mut dyn Write) -> Result<(), StateFault> {
        let _ = (t, out);
        Ok(())
    }

    /// A state's draft side held against the draft and the sequence of `at` positions, nothing
    /// touched: a side of the other kind of draft this binary writes is no refusal (it is put back
    /// as no side).
    ///
    /// # Errors
    ///
    /// [`StateFault::Format`] for a side of this kind of draft that does not fit this draft or
    /// this sequence, and for a side of no kind byte or of a kind no draft writes.
    fn check_side(&self, t: &T, at: u32, side: &[u8]) -> Result<(), StateFault> {
        let _ = (t, at, side);
        Ok(())
    }

    /// The target was just restored to `at` positions and the draft reset: the draft's side the
    /// state carried is put back (`None`: it carried none, or none of this kind of draft's), so the
    /// draft proposes again from the next call, or skips for a reason it names.
    ///
    /// # Errors
    ///
    /// [`StateFault::Format`] for a side that does not fit, else the stream's or the draft's own.
    fn restore_side(&mut self, t: &mut T, at: u32, side: Option<&[u8]>) -> Result<(), StateFault> {
        let _ = (t, at, side);
        Ok(())
    }
}

/// No draft: the target's own calls, one step a pass.
#[derive(Clone, Copy, Debug, Default)]
pub struct Undrafted;

impl<T: Target> DraftWindow<T> for Undrafted {
    const ROWS: usize = 1;

    fn prompt(&mut self, t: &mut T, ids: &[u32], marks: &[u32]) -> Result<(), T::Error> {
        t.prompt_marked(ids, marks, Want::Argmax).map(|_| ())
    }

    fn before_step(&mut self, _t: &mut T, _last: u32) -> Result<(), T::Error> {
        Ok(())
    }

    fn stepped(&mut self, _t: &mut T, _last: u32, _next: u32) -> Result<(), T::Error> {
        Ok(())
    }

    fn pass(
        &mut self,
        t: &mut T,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error> {
        Plain.pass_with(t, last, &mut Told::to(hear), out)
    }

    fn reset(&mut self) {}

    fn rejoins(&self, _t: &T, _n: u32) -> bool {
        true
    }

    fn cut(&mut self, _at: u32, _rejoins: bool) {}

    fn skip(&mut self, _why: &'static str) {}

    fn joined(&mut self) -> Option<String> {
        None
    }
}

/// Why a cut leaves the MTP draft off: the draft rejoins a cut only where its
/// store holds the positions below it and the checkpoint there carries the
/// target's hidden row of the position before it.
const CUT_SKIP: &str = "a cut to a position the draft cannot rejoin (the checkpoint there carries no hidden row, or the draft's store stops short of it)";

/// Why a step that reads the logits row leaves the MTP draft off in a request
/// that takes no pass.
const ROW_SKIP: &str = "a step that reads the logits row (a request that samples or asks for probabilities) is not drafted";

/// The MTP window of a [`Host`] behind the width chooser: the draft layer
/// proposes the ids a pass verifies, `M` rows at most.
impl<H, const M: usize> DraftWindow<H> for Speculative<Choosing<MtpDraft<H>>, M>
where
    H: Host,
    H::Error: From<Refused> + From<WidthError>,
    Window<M>: Widths,
{
    const ROWS: usize = M;

    /// The call walks the draft over each unit as it completes
    /// ([`MtpDraft::prompt_call_marked`]), behind the chooser's new
    /// generation.
    fn prompt(&mut self, t: &mut H, ids: &[u32], marks: &[u32]) -> Result<(), H::Error> {
        let pick = self
            .draft_mut()
            .prompt_by(|d| d.prompt_call_marked(t, ids, marks, CallEnd::Argmax))?;
        pick.map(|_| ()).ok_or_else(|| {
            Refused("MTP window: a prompt call that ends at the argmax gave no head token".into())
                .into()
        })
    }

    fn before_step(&mut self, t: &mut H, last: u32) -> Result<(), H::Error> {
        let chooser = self.draft_mut();
        chooser.forget_pass();
        chooser.draft_mut().before_step(t, last)
    }

    fn stepped(&mut self, t: &mut H, last: u32, next: u32) -> Result<(), H::Error> {
        Draft::stepped(self.draft_mut(), t, last, next)
    }

    /// The pass lands at its end, so the time between two of the server's
    /// calls is no part of its wall.
    fn pass(
        &mut self,
        t: &mut H,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Committed, H::Error> {
        let c = self.pass_picking(t, last, &mut Told::to(hear), out)?;
        self.draft_mut().finish_pass(t.pos())?;
        Ok(c)
    }

    fn reset(&mut self) {
        let chooser = self.draft_mut();
        chooser.forget_pass();
        chooser.draft_mut().restart();
    }

    /// The host kept the draft's side of the cut ([`Host::rejoins`]).
    fn rejoins(&self, t: &H, n: u32) -> bool {
        t.rejoins(n)
    }

    /// The next call walks the row the host left in the step arena with its
    /// first id ([`MtpDraft::rejoin`]).
    fn cut(&mut self, at: u32, rejoins: bool) {
        if rejoins {
            let chooser = self.draft_mut();
            chooser.forget_pass();
            chooser.draft_mut().rejoin(at);
        } else {
            self.skip(CUT_SKIP);
        }
    }

    fn skip(&mut self, why: &'static str) {
        let chooser = self.draft_mut();
        chooser.forget_pass();
        chooser.draft_mut().unpark(&Parked {
            next: None,
            last_unit: None,
            skip: Some(why),
        });
    }

    fn off(&self, _t: &H) -> Option<&'static str> {
        self.draft().draft().park().skip.map(off_word)
    }

    fn joined(&mut self) -> Option<String> {
        self.draft_mut()
            .draft_mut()
            .take_joined()
            .map(|j| match j.skipped {
                Some(why) => format!("draft skipped from {}: {why}", j.start),
                None => format!(
                    "draft joined at {} (caught up {} rows)",
                    j.start, j.caught_up
                ),
            })
    }

    /// The side is the host's ([`Host::side_len`]) for the draft's parked state, after the kind
    /// byte [`MTP_SIDE`].
    fn side_len(&self, t: &H) -> Option<u64> {
        t.side_len(&self.draft().draft().park()).map(|n| 1 + n)
    }

    fn save_side(&self, t: &H, out: &mut dyn Write) -> Result<(), StateFault> {
        out.write_all(&[MTP_SIDE])?;
        t.side_save(&self.draft().draft().park(), out)
    }

    fn check_side(&self, t: &H, at: u32, side: &[u8]) -> Result<(), StateFault> {
        match side_body(side, MTP_SIDE)? {
            Some(body) => t.side_check(at, body).map_err(side_defect),
            None => Ok(()),
        }
    }

    /// A state with no side of this draft's kind leaves the draft off, for a reason that names
    /// it; one with a side puts the draft's store back and the draft takes up the waiting rows
    /// ([`MtpDraft::unpark`]), so its next call joins as it would have after no restore.
    fn restore_side(&mut self, t: &mut H, at: u32, side: Option<&[u8]>) -> Result<(), StateFault> {
        let body = side.map(|s| side_body(s, MTP_SIDE)).transpose()?.flatten();
        match (side, body) {
            (_, Some(mut body)) => {
                let parked = t.side_restore(at, &mut body).map_err(side_defect)?;
                if !body.is_empty() {
                    return Err(StateFault::Format(format!(
                        "a draft side with {} bytes left after the draft's",
                        body.len()
                    )));
                }
                let chooser = self.draft_mut();
                chooser.forget_pass();
                chooser.draft_mut().unpark(&parked);
            }
            (Some(_), None) => self.skip(mtp_side::OTHER_KIND),
            (None, None) => self.skip(mtp_side::NO_SIDE),
        }
        Ok(())
    }
}

/// The word a reason the MTP draft is off goes by in `/slots` and `timings` (`draft_why`): the state
/// put back carried no side (`no-side`), the side of another kind of draft (`other-kind`) or one saved
/// with its draft off (`saved-off`); the draft skipped after a cut it cannot rejoin (`cut`), a step
/// that read the logits row in a request that takes no pass (`logits-row`), an image call (`image`), a state saved after the draft's
/// store could not be given memory for its pages (`no-room`) or a join it could not make
/// (`no-join`). The reason's own text goes to the server's log.
fn off_word(why: &'static str) -> &'static str {
    match why {
        w if w == mtp_side::NO_SIDE => "no-side",
        w if w == mtp_side::OTHER_KIND => "other-kind",
        w if w == mtp_side::SAVED_OFF => "saved-off",
        CUT_SKIP => "cut",
        ROW_SKIP => "logits-row",
        IMAGE_SKIP => "image",
        w if w == runtime::mtp::STORE_NO_ROOM => "no-room",
        _ => "no-join",
    }
}

/// What a draft side's kind byte is called in a cache file's listing: `mtp`, `lookup`, or the
/// byte itself for a kind this binary does not write.
pub(crate) fn side_kind_name(kind: u8) -> String {
    match kind {
        MTP_SIDE => "mtp".to_owned(),
        LOOKUP_SIDE => "lookup".to_owned(),
        k => format!("kind {k}"),
    }
}

/// The kind byte of an MTP draft's side.
const MTP_SIDE: u8 = 1;

/// The kind byte of a lookup's side: its context's ids.
const LOOKUP_SIDE: u8 = 2;

/// The kinds of draft side this binary writes and so knows: a state with a side of any other
/// kind byte is damaged.
const SIDE_KINDS: [u8; 2] = [MTP_SIDE, LOOKUP_SIDE];

/// The body of a state's draft side for the draft whose kind byte is `mine`: `Some` for a side of
/// its own kind, `None` for a side of the other kind this binary writes (the state is a good one,
/// saved beside another draft; it is put back as no side). A side with no kind byte or a kind
/// byte no draft writes is refused by name: it is no side, and taking it for none would hide the
/// damage.
///
/// # Errors
///
/// [`StateFault::Format`] for a side of no bytes or of an unknown kind.
fn side_body(side: &[u8], mine: u8) -> Result<Option<&[u8]>, StateFault> {
    let Some((&kind, body)) = side.split_first() else {
        return Err(StateFault::Format(
            "a draft side of no bytes: it has no kind byte".to_owned(),
        ));
    };
    if kind == mine {
        Ok(Some(body))
    } else if SIDE_KINDS.contains(&kind) {
        Ok(None)
    } else {
        Err(StateFault::Format(format!(
            "a draft side of kind {kind}: the kinds a draft writes are {SIDE_KINDS:?}"
        )))
    }
}

/// A draft side read from bytes in hand that ended short is the side's own defect, a refusal by
/// name: a slice holds no stream to fail, so an end of file inside the draft's parts is the bytes'.
fn side_defect(e: StateFault) -> StateFault {
    match e {
        StateFault::Io(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
            StateFault::Format(format!("a draft side that ends inside its parts: {e}"))
        }
        e => e,
    }
}

/// The lookup window of a [`Verify`] target behind the width chooser: the
/// context's n-grams propose the one id a pass verifies, `M` rows at most
/// (`Lookup::WIDTH + 1`). It needs no weights and no draft side, so no call
/// ever turns it off: a context follows the target by the positions the
/// calls stand at ([`Lookup::stand`]), and a cut back, a reset's fresh
/// prompt and a step that reads the logits row (the id the request draws
/// takes the argmax's place) need nothing told.
impl<T, const M: usize> DraftWindow<T> for Speculative<Choosing<Lookup>, M>
where
    T: Verify,
    T::Error: From<WidthError>,
    Window<M>: Widths,
{
    const ROWS: usize = M;

    /// The call's ids enter the context from the call's position, the
    /// context first made what it holds below that position; the call's own
    /// pick is dropped, the step that follows feeds the id the request holds.
    fn prompt(&mut self, t: &mut T, ids: &[u32], marks: &[u32]) -> Result<(), T::Error> {
        let pos = t.pos() as usize;
        self.draft_mut().prompt_by(|lookup| {
            t.prompt_marked(ids, marks, Want::Argmax)?;
            if let Some((&first, rest)) = ids.split_first() {
                lookup.stand(pos, first);
                for &id in rest {
                    lookup.push(id);
                }
            }
            Ok(())
        })
    }

    fn before_step(&mut self, _t: &mut T, _last: u32) -> Result<(), T::Error> {
        self.draft_mut().forget_pass();
        Ok(())
    }

    /// The step ran `last` at the position before the target's: the context
    /// stands there and takes `next`.
    fn stepped(&mut self, t: &mut T, last: u32, next: u32) -> Result<(), T::Error> {
        let lookup = self.draft_mut().draft_mut();
        lookup.stand((t.pos() as usize).saturating_sub(1), last);
        lookup.push(next);
        Ok(())
    }

    /// The context stands at the target's position with `last`, then the
    /// pass lands at its end, so the time between two of the server's calls
    /// is no part of its wall.
    fn pass(
        &mut self,
        t: &mut T,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Committed, T::Error> {
        self.draft_mut().draft_mut().stand(t.pos() as usize, last);
        let c = self.pass_picking(t, last, &mut Told::to(hear), out)?;
        self.draft_mut().finish_pass(t.pos())?;
        Ok(c)
    }

    fn reset(&mut self) {
        let chooser = self.draft_mut();
        chooser.forget_pass();
        chooser.draft_mut().reset();
    }

    /// A context follows the target by position: a cut back is always
    /// rejoined.
    fn rejoins(&self, _t: &T, _n: u32) -> bool {
        true
    }

    fn cut(&mut self, _at: u32, _rejoins: bool) {
        self.draft_mut().forget_pass();
    }

    /// The lookup is never off: a request that reads the logits row is
    /// drafted again from its next greedy call.
    fn skip(&mut self, _why: &'static str) {}

    fn joined(&mut self) -> Option<String> {
        None
    }

    /// The context's ids through the target's position: the kind byte, a count and the ids.
    fn side_len(&self, t: &T) -> Option<u64> {
        Some(1 + 4 + 4 * lookup_ids(self, t).len() as u64)
    }

    fn save_side(&self, t: &T, out: &mut dyn Write) -> Result<(), StateFault> {
        let ids = lookup_ids(self, t);
        let n = u32::try_from(ids.len())
            .map_err(|_| StateFault::Engine(format!("a lookup context of {} ids", ids.len())))?;
        out.write_all(&[LOOKUP_SIDE])?;
        out.write_all(&n.to_le_bytes())?;
        for &id in ids {
            out.write_all(&id.to_le_bytes())?;
        }
        Ok(())
    }

    fn check_side(&self, _t: &T, at: u32, side: &[u8]) -> Result<(), StateFault> {
        match side_body(side, LOOKUP_SIDE)? {
            Some(body) => lookup_ids_of(body, at).map(drop),
            None => Ok(()),
        }
    }

    /// The context is made the ids the saved sequence's lookup held, so the draft proposes from
    /// the restored sequence's n-grams as the saved one did; a state with another kind of side (or
    /// none) leaves the context empty, which the next call's position fills from its own ids.
    fn restore_side(&mut self, _t: &mut T, at: u32, side: Option<&[u8]>) -> Result<(), StateFault> {
        let body = side
            .map(|s| side_body(s, LOOKUP_SIDE))
            .transpose()?
            .flatten();
        if let Some(body) = body {
            let ids = lookup_ids_of(body, at)?;
            let chooser = self.draft_mut();
            chooser.forget_pass();
            chooser.draft_mut().rebuild(&ids);
        }
        Ok(())
    }
}

/// The lookup's context ids the target has run: at most its position, the id waiting to be fed
/// excluded.
fn lookup_ids<'a, T: Verify, const M: usize>(
    window: &'a Speculative<Choosing<Lookup>, M>,
    t: &T,
) -> &'a [u32] {
    let ctx = window.draft().draft().context();
    &ctx[..ctx.len().min(t.pos() as usize)]
}

/// The ids a lookup side carries (its count first), held against a sequence of `at` positions.
fn lookup_ids_of(body: &[u8], at: u32) -> Result<Vec<u32>, StateFault> {
    let bad = |m: String| StateFault::Format(format!("a lookup draft side: {m}"));
    let (n, ids) = body
        .split_first_chunk::<4>()
        .ok_or_else(|| bad("it ends inside its count".to_owned()))?;
    let n = u32::from_le_bytes(*n);
    if n > at || ids.len() != 4 * n as usize {
        return Err(bad(format!(
            "a count of {n} ids with {} bytes after it, on a sequence of {at} positions",
            ids.len()
        )));
    }
    let (words, _) = ids.as_chunks::<4>();
    Ok(words.iter().map(|&w| u32::from_le_bytes(w)).collect())
}

/// What the passes of one request drafted, for the line the next request
/// opens with.
#[derive(Clone, Copy, Debug, Default)]
struct Passes {
    passes: u64,
    proposed: u64,
    kept: u64,
}

/// A target's image input: the model's image input the server renders an
/// image part by, and the prompt call whose ids carry images. A backend that
/// takes images implements it over its target ([`TargetEngine::with_media`]).
pub trait MediaTarget<T>: Send {
    /// The model's image input.
    fn model(&self) -> SharedMediaModel;

    /// Run `ids` from `t`'s position, the images `media` among them (each
    /// feed's `at` an index of `ids`, its span whole inside the call), a
    /// point at each of `marks` ([`Target::prompt_marked`]'s rule); the
    /// target then stands past every id.
    fn prompt(
        &mut self,
        t: &mut T,
        ids: &[u32],
        marks: &[u32],
        media: &[MediaFeed],
    ) -> Result<(), String>;
}

/// What a draft window is told of an image call: its rows hold no image.
const IMAGE_SKIP: &str = "an image call";

/// A target served with its vocabulary, and its draft window when it has one.
pub struct TargetEngine<T, W = Undrafted> {
    target: T,
    window: W,
    media: Option<Box<dyn MediaTarget<T>>>,
    vocab: Arc<dyn Tokenizer>,
    /// What a crash report names before the position: the backend and the
    /// architecture.
    what: String,
    props: EngineProps,
    passes: Passes,
    /// Whether the request told last takes passes ([`Engine::will_reply`]): a
    /// step of it that reads the logits row keeps the draft's rows up for them.
    passing: bool,
    /// The host bytes the server's prompt cache may hold this engine's saved states in; 0 is
    /// off ([`TargetEngine::with_cache_ram`]).
    cache_ram: u64,
}

impl<T: Target> TargetEngine<T> {
    /// `target` served with `vocab`; `head_rows` is the target's logits row
    /// length, refused when it is not the vocabulary's count.
    pub fn new(
        target: T,
        head_rows: usize,
        vocab: Arc<dyn Tokenizer>,
        what: String,
        props: EngineProps,
    ) -> Result<TargetEngine<T>, String> {
        TargetEngine::drafted(target, Undrafted, head_rows, vocab, what, props)
    }
}

impl<T: Target, W: DraftWindow<T>> TargetEngine<T, W> {
    /// [`TargetEngine::new`] with `window` drafting beside the target.
    pub fn drafted(
        target: T,
        window: W,
        head_rows: usize,
        vocab: Arc<dyn Tokenizer>,
        what: String,
        props: EngineProps,
    ) -> Result<TargetEngine<T, W>, String> {
        if head_rows != vocab.n_vocab() {
            return Err(format!(
                "{what}: the head writes {head_rows} logits a row, the vocabulary holds {} ids",
                vocab.n_vocab()
            ));
        }
        Ok(TargetEngine {
            target,
            window,
            media: None,
            vocab,
            what,
            props,
            passes: Passes::default(),
            passing: false,
            cache_ram: 0,
        })
    }

    /// The engine taking images through `media`.
    #[must_use]
    pub fn with_media(mut self, media: Box<dyn MediaTarget<T>>) -> TargetEngine<T, W> {
        self.media = Some(media);
        self
    }

    /// The engine keeping a prompt cache of up to `bytes` host bytes (`--cache-ram`; 0 keeps
    /// none). Refused by name for a target with no byte form of its sequence
    /// ([`Target::seq_bytes`]): the flag is never taken and ignored. A draft takes no part in the
    /// refusal: its side of the sequence rides in the saved state ([`DraftWindow::side_len`]), so a
    /// restored sequence drafts on.
    ///
    /// # Errors
    ///
    /// The engine's target keeps no byte form.
    pub fn with_cache_ram(mut self, bytes: u64) -> Result<TargetEngine<T, W>, String> {
        if bytes > 0 && self.target.seq_bytes().is_none() {
            return Err(format!(
                "{}: this target has no byte form of its sequence, so it keeps no prompt cache",
                self.what
            ));
        }
        self.cache_ram = bytes;
        Ok(self)
    }

    /// The target the engine serves.
    pub fn target(&self) -> &T {
        &self.target
    }

    /// The target's byte form, or the refusal of an engine that has none.
    fn seq(&self) -> Result<&dyn SeqBytes, StateError> {
        self.target
            .seq_bytes()
            .ok_or(StateError::Unsupported("a prompt cache state"))
    }

    /// A prompt call whose ids carry images: the media target's, or a refusal by
    /// name on an engine that takes none.
    fn media_call(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[u32],
    ) -> Result<(), EngineError> {
        let Some(mut m) = self.media.take() else {
            return Err(EngineError(format!(
                "{}: this engine takes no image input",
                self.what
            )));
        };
        self.say_passes();
        self.window.skip(IMAGE_SKIP);
        let from = self.target.pos();
        let t0 = Instant::now();
        let fed = m.prompt(&mut self.target, ids, marks, media);
        self.media = Some(m);
        fed.map_err(|e| EngineError(format!("{}: {e}", self.what)))?;
        eprintln!(
            "{}: image call {from}..{}: {} ids, {} images, points at {marks:?}, in {:.1} ms",
            self.what,
            self.target.pos(),
            ids.len(),
            media.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// The draft window beside the target.
    pub fn window(&self) -> &W {
        &self.window
    }

    /// One pass of the window from `last`, each kept id told to `hear`
    /// ([`DraftWindow::pass`]), counted for [`TargetEngine::say_passes`].
    fn pass(
        &mut self,
        last: u32,
        hear: &mut dyn FnMut(u32) -> bool,
        out: &mut Vec<u32>,
    ) -> Result<Drafted, EngineError> {
        let c = self
            .window
            .pass(&mut self.target, last, hear, out)
            .map_err(engine_error)?;
        let drafted = if c.proposed {
            Drafted {
                proposed: c.rows - 1,
                accepted: c.kept - 1,
            }
        } else {
            Drafted::default()
        };
        self.passes.passes += 1;
        self.passes.proposed += drafted.proposed as u64;
        self.passes.kept += drafted.accepted as u64;
        Ok(drafted)
    }

    /// The line a drafted request's passes leave, printed once as the next
    /// request opens.
    fn say_passes(&mut self) {
        let p = std::mem::take(&mut self.passes);
        if p.passes > 0 {
            eprintln!(
                "{}: draft: {} passes, {} ids proposed, {} kept",
                self.what, p.passes, p.proposed, p.kept
            );
        }
    }
}

fn engine_error(e: impl Display) -> EngineError {
    EngineError(e.to_string())
}

impl<T: Target + Send, W: DraftWindow<T> + Send> Engine for TargetEngine<T, W> {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.vocab)
    }

    fn media_model(&self) -> Option<SharedMediaModel> {
        self.media.as_ref().map(|m| m.model())
    }

    fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
        self.prefill_marked(ids, &[], &[])
    }

    fn prefill_media(&mut self, ids: &[u32], media: &[MediaFeed]) -> Result<(), EngineError> {
        self.prefill_marked(ids, media, &[])
    }

    /// The prompt call with a point at each mark ([`Target::prompt_marked`]).
    /// A mark that is no `u32` position is the server's error, by name; the
    /// target refuses one out of order or outside the call. A call that
    /// carries images is the media target's ([`MediaTarget::prompt`]), with
    /// the same marks; an engine with none refuses it by name.
    fn prefill_marked(
        &mut self,
        ids: &[u32],
        media: &[MediaFeed],
        marks: &[usize],
    ) -> Result<(), EngineError> {
        if ids.is_empty() && media.is_empty() {
            return Ok(());
        }
        let at = marks
            .iter()
            .map(|&u| u32::try_from(u))
            .collect::<Result<Vec<u32>, _>>()
            .map_err(|_| {
                EngineError(format!("{}: a prompt call marked at {marks:?}", self.what))
            })?;
        if !media.is_empty() {
            return self.media_call(ids, media, &at);
        }
        self.say_passes();
        let from = self.target.pos();
        let t0 = Instant::now();
        self.window
            .prompt(&mut self.target, ids, &at)
            .map_err(engine_error)?;
        let joined = self
            .window
            .joined()
            .map_or_else(String::new, |j| format!(", {j}"));
        eprintln!(
            "{}: prompt call {from}..{}: {} ids, points at {at:?}, in {:.1} ms{joined}",
            self.what,
            self.target.pos(),
            ids.len(),
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }

    /// One step, told to the draft after the rows it left waiting are walked.
    /// One that reads the logits row in a request that takes no pass turns the
    /// draft off until the next reset.
    fn next(&mut self, last: u32, logits_out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        let want = match logits_out {
            Some(_) => {
                if !self.passing {
                    self.window.skip(ROW_SKIP);
                }
                Want::Logits
            }
            None => Want::Argmax,
        };
        self.window
            .before_step(&mut self.target, last)
            .map_err(engine_error)?;
        let out = self.target.step(last, want).map_err(engine_error)?;
        let argmax = out.argmax();
        if let (Some(dst), Out::Logits { row, .. }) = (logits_out, &out) {
            if dst.len() != row.len() {
                return Err(EngineError(format!(
                    "{}: a logits buffer of {} for a row of {}",
                    self.what,
                    dst.len(),
                    row.len()
                )));
            }
            dst.copy_from_slice(row);
        }
        self.window
            .stepped(&mut self.target, last, argmax)
            .map_err(engine_error)?;
        Ok(argmax)
    }

    /// One pass of the draft window: `last` and what the draft proposes,
    /// verified together.
    fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
        self.pass(last, &mut |_| false, out)
    }

    /// The pass of a sampler that takes the argmax of every row until it ends
    /// the pass: the window keeps no row's logits, so one that reads a row is
    /// refused by name before anything runs.
    fn advance_sampled(
        &mut self,
        last: u32,
        history: Vec<u32>,
        mut sampler: Sampler,
        _best: Option<usize>,
        out: &mut Vec<u32>,
    ) -> (Result<Drafted, EngineError>, Vec<u32>, Sampler) {
        if !sampler.takes_argmax() {
            let e = format!("{}: the draft keeps no row's logits to sample", self.what);
            return (Err(EngineError(e)), history, sampler);
        }
        let mut hear = |id| {
            sampler.took(id);
            sampler.ends_pass()
        };
        let d = self.pass(last, &mut hear, out);
        (d, history, sampler)
    }

    fn drafts_watched(&self) -> bool {
        W::ROWS > 1
    }

    fn advance_rows(&self) -> usize {
        W::ROWS
    }

    fn will_reply(&mut self, tokens: Option<usize>) {
        self.passing = tokens != Some(0);
    }

    fn reset(&mut self) -> Result<(), EngineError> {
        self.say_passes();
        self.target.reset().map_err(engine_error)?;
        self.window.reset();
        Ok(())
    }

    fn keepable(&self, n: usize) -> usize {
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        self.target.keepable(n) as usize
    }

    fn cut(&mut self, n: usize) -> Result<(), EngineError> {
        let n = u32::try_from(n)
            .map_err(|_| EngineError(format!("{}: a cut to position {n}", self.what)))?;
        let from = self.target.pos();
        let rejoins = self.window.rejoins(&self.target, n);
        self.target.cut(n).map_err(engine_error)?;
        // A cut to the position moves nothing, and a cut to 0 is the reset.
        match self.target.pos() {
            0 => self.window.reset(),
            at if at != from => self.window.cut(at, rejoins),
            _ => {}
        }
        Ok(())
    }

    fn keep_limit(&self, n: usize) -> Option<String> {
        let n = u32::try_from(n).unwrap_or(u32::MAX);
        let kept = self.target.kept(n);
        (kept.at < n).then(|| {
            format!(
                "{} keeps {} of {n} positions: {}",
                self.what,
                kept.at,
                kept.why.code()
            )
        })
    }

    fn ctx_max(&self) -> usize {
        self.target.ctx() as usize
    }

    fn describe(&self) -> String {
        format!("{} at position {}", self.what, self.target.pos())
    }

    fn props_engine(&self) -> EngineProps {
        self.props.clone()
    }

    fn cache_ram(&self) -> u64 {
        self.cache_ram
    }

    fn snapshot_size(&self) -> Result<Option<u64>, StateError> {
        Ok(self
            .target
            .seq_bytes()
            .map(|seq| target_seq::bytes_now(seq, self.window.side_len(&self.target))))
    }

    /// The sequence's bytes, held on the host in a buffer made at their size: its state is
    /// every position it holds, which a cut cannot go below. The draft's side follows the target's
    /// bytes ([`DraftWindow::side_len`]).
    fn snapshot(&self) -> Result<Arc<dyn Saved>, StateError> {
        let len = self.window.side_len(&self.target);
        let write = |out: &mut dyn Write| self.window.save_side(&self.target, out);
        let side = len.map(|len| target_seq::Side { len, write: &write });
        target_seq::snapshot(self.seq()?, self.target.pos() as usize, side)
    }

    fn resume(&mut self, state: &Arc<dyn Saved>) -> Result<(), StateError> {
        let Some(saved) = state.as_any().downcast_ref::<StateBytes>() else {
            return Err(StateError::Format(
                "a saved state this engine did not take".to_owned(),
            ));
        };
        let mut input = saved.bytes();
        let read = self.restore_state(&mut input)?;
        let stands = self.target.pos() as usize;
        if !input.is_empty() || read.n_tokens != state.n_tokens() || stands != state.n_tokens() {
            // A target that answers Ok and stands elsewhere restored nothing the server can use:
            // the state is refused by name, and the slot starts over rather than trust it.
            let _ = self.target.reset();
            return Err(StateError::Format(format!(
                "the target restored {} positions, stands at {stands} and left {} bytes of a state of {} \
                 positions",
                read.n_tokens,
                input.len(),
                state.n_tokens()
            )));
        }
        Ok(())
    }

    fn save_state(&self, out: &mut dyn std::io::Write) -> Result<SavedState, StateError> {
        let len = self.window.side_len(&self.target);
        let write = |out: &mut dyn Write| self.window.save_side(&self.target, out);
        let side = len.map(|len| target_seq::Side { len, write: &write });
        target_seq::save_slot_state(self.seq()?, self.target.pos() as usize, out, side)
    }

    /// The target's bytes first, then the draft's side when the state carries one: the draft starts
    /// over from the restored sequence ([`DraftWindow::reset`]) and takes its side back, so it
    /// proposes again from the next call; a state with no side of this draft's kind leaves it off
    /// for a reason that says so ([`DraftWindow::restore_side`]).
    fn restore_state(&mut self, input: &mut dyn std::io::Read) -> Result<SavedState, StateError> {
        let seq = self
            .target
            .seq_bytes_mut()
            .ok_or(StateError::Unsupported("a prompt cache state"))?;
        let restored = target_seq::restore_state(seq, input);
        self.window.reset();
        let (state, side) = restored?;
        let at = u32::try_from(state.n_tokens)
            .map_err(|_| StateError::Format(format!("a state of {} positions", state.n_tokens)))?;
        match self
            .window
            .restore_side(&mut self.target, at, side.as_deref())
        {
            Ok(()) => Ok(state),
            Err(e) => {
                let _ = self.target.reset();
                self.window.reset();
                Err(match e {
                    StateFault::Format(m) => StateError::Format(m),
                    StateFault::Io(e) => StateError::Io(e),
                    StateFault::Engine(m) => StateError::Engine(EngineError(m)),
                })
            }
        }
    }

    fn reads_saved(&self) -> bool {
        self.target.seq_bytes().is_some()
    }

    fn draft_off(&self) -> Option<&'static str> {
        self.window.off(&self.target)
    }

    fn read_saved(
        &mut self,
        state: Vec<u8>,
        n_tokens: usize,
    ) -> Result<Arc<dyn Saved>, StateError> {
        let (window, target) = (&self.window, &self.target);
        target_seq::read_saved(self.seq()?, state, n_tokens, |at, side| {
            window.check_side(target, at, side)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::{Arc, Mutex};

    use crate::media::{ImageKey, MediaFeed, SharedMediaModel};
    use crate::mock::MockMedia;
    use crate::{Engine, EngineProps, MockTokenizer, Tokenizer};
    use runtime::seqbytes::{SeqBytes, StateFault};
    use runtime::width::{Chosen, Mode};
    use runtime::{Committed, Lookup, Out, Speculative, Target, Verify, Want, WidthError};

    use super::{
        CUT_SKIP, DraftWindow, IMAGE_SKIP, LOOKUP_SIDE, MTP_SIDE, MediaTarget, ROW_SKIP,
        SIDE_KINDS, TargetEngine, off_word, side_body, side_defect, side_kind_name,
    };
    use crate::StateError;

    /// A target whose every step writes a row of `row` zeros and picks 0;
    /// a prompt of no ids is refused, as the session's is. `calls` holds
    /// each prompt's id count.
    struct Rows {
        row: Vec<f32>,
        pos: u32,
        calls: Vec<usize>,
    }

    impl Target for Rows {
        type Error = io::Error;

        fn pos(&self) -> u32 {
            self.pos
        }

        fn ctx(&self) -> u32 {
            64
        }

        fn prompt(&mut self, ids: &[u32], _want: Want) -> Result<Out<'_>, io::Error> {
            if ids.is_empty() {
                return Err(io::Error::other("a prompt of no ids"));
            }
            self.pos += ids.len() as u32;
            self.calls.push(ids.len());
            Ok(Out::Argmax(0))
        }

        fn step(&mut self, _id: u32, want: Want) -> Result<Out<'_>, io::Error> {
            self.pos += 1;
            Ok(match want {
                Want::Argmax => Out::Argmax(0),
                Want::Logits => Out::Logits {
                    argmax: 0,
                    row: &self.row,
                },
            })
        }

        fn keepable(&self, n: u32) -> u32 {
            if n >= self.pos { self.pos } else { 0 }
        }

        fn cut(&mut self, n: u32) -> Result<(), io::Error> {
            self.pos = n;
            Ok(())
        }

        fn reset(&mut self) -> Result<(), io::Error> {
            self.pos = 0;
            Ok(())
        }
    }

    /// A window that tells what the engine called, and runs the target as a
    /// pass of `commit` says: its rows, the rows it kept and whether it
    /// proposed.
    struct Log {
        calls: Vec<String>,
        commit: Committed,
        /// Whether the window rejoins a cut, as a host that kept the draft's
        /// side of it says; asked while the target stands above the cut.
        rejoin: bool,
    }

    impl DraftWindow<Rows> for Log {
        const ROWS: usize = 2;

        fn prompt(&mut self, t: &mut Rows, ids: &[u32], marks: &[u32]) -> Result<(), io::Error> {
            self.calls.push(format!("prompt {} {marks:?}", ids.len()));
            t.prompt(ids, Want::Argmax).map(|_| ())
        }

        fn before_step(&mut self, _t: &mut Rows, last: u32) -> Result<(), io::Error> {
            self.calls.push(format!("before {last}"));
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Rows, last: u32, next: u32) -> Result<(), io::Error> {
            self.calls.push(format!("stepped {last} {next}"));
            Ok(())
        }

        fn pass(
            &mut self,
            t: &mut Rows,
            last: u32,
            _hear: &mut dyn FnMut(u32) -> bool,
            out: &mut Vec<u32>,
        ) -> Result<Committed, io::Error> {
            self.calls.push(format!("pass {last}"));
            t.step(last, Want::Argmax)?;
            out.resize(out.len() + self.commit.kept, 0);
            Ok(self.commit)
        }

        fn reset(&mut self) {
            self.calls.push("reset".to_owned());
        }

        fn rejoins(&self, t: &Rows, n: u32) -> bool {
            self.rejoin && t.pos > n
        }

        fn cut(&mut self, at: u32, rejoins: bool) {
            self.calls.push(format!("cut {at} {rejoins}"));
        }

        fn skip(&mut self, why: &'static str) {
            self.calls.push(format!("skip {}", &why[..5]));
        }

        fn joined(&mut self) -> Option<String> {
            None
        }
    }

    fn drafted(commit: Committed) -> TargetEngine<Rows, Log> {
        let n = MockTokenizer.n_vocab();
        let target = Rows {
            row: vec![0.0; n],
            pos: 0,
            calls: Vec::new(),
        };
        let window = Log {
            calls: Vec::new(),
            commit,
            rejoin: true,
        };
        TargetEngine::drafted(
            target,
            window,
            n,
            Arc::new(MockTokenizer),
            "rows".to_owned(),
            EngineProps::default(),
        )
        .expect("a head of the vocabulary's rows")
    }

    fn committed(kept: usize, rows: usize, proposed: bool) -> Committed {
        Committed {
            pos: 0,
            kept,
            rows,
            proposed,
        }
    }

    /// A drafted engine's prompt call is the window's, its marks handed on in
    /// one call; a step is walked before and told after, except that a step
    /// that reads the logits row in a request that takes no pass turns the
    /// draft off first.
    ///
    /// Mutant: the prompt run on the target alone, a mark dropped, the step
    /// told to the draft before the walk, or the row's step turning the draft
    /// off in a request that takes passes, or left drafting in one that takes
    /// none.
    #[test]
    fn a_drafted_prompt_and_step_go_through_the_window() {
        let mut e = drafted(committed(1, 1, false));
        e.prefill_marked(&[1; 10], &[], &[2, 7])
            .expect("a call marked inside it");
        assert_eq!(e.window.calls, ["prompt 10 [2, 7]"]);
        assert_eq!(
            e.target.calls,
            [10],
            "the window ran the target's call once"
        );
        e.window.calls.clear();
        assert_eq!(e.next(5, None).expect("a greedy step"), 0);
        let mut buf = vec![1.0; MockTokenizer.n_vocab()];
        assert_eq!(e.next(6, Some(&mut buf)).expect("a step with a row"), 0);
        assert_eq!(
            e.window.calls,
            [
                "before 5",
                "stepped 5 0",
                "skip a ste",
                "before 6",
                "stepped 6 0"
            ]
        );
        for (reply, skips) in [(None, false), (Some(0), true), (Some(3), false)] {
            e.will_reply(reply);
            // The reply is told ahead of what starts the sequence over.
            e.reset().expect("a reset");
            e.window.calls.clear();
            e.next(8, Some(&mut buf)).expect("a step with a row");
            let skip = skips.then_some("skip a ste");
            let calls: Vec<&str> = skip
                .into_iter()
                .chain(["before 8", "stepped 8 0"])
                .collect();
            assert_eq!(e.window.calls, calls, "{reply:?}");
        }
        assert_eq!(e.advance_rows(), 2);
        assert_eq!(
            engine(MockTokenizer.n_vocab(), MockTokenizer.n_vocab())
                .unwrap()
                .advance_rows(),
            1
        );
    }

    /// A pass tells the server what its draft proposed and the target kept:
    /// a window kept whole, a window that kept one row, and a pass that
    /// proposed nothing.
    ///
    /// Mutant: the counts off by one, or a pass with no proposal counted as
    /// one.
    #[test]
    fn a_pass_tells_what_the_draft_proposed_and_the_target_kept() {
        let mut out = Vec::new();
        for (c, want) in [
            (committed(2, 2, true), (1, 1, 2)),
            (committed(1, 2, true), (1, 0, 1)),
            (committed(1, 1, false), (0, 0, 1)),
        ] {
            let mut e = drafted(c);
            out.clear();
            let d = e.advance(3, &mut out).expect("a pass");
            assert_eq!((d.proposed, d.accepted, out.len()), want);
            assert_eq!(e.window.calls, ["pass 3"]);
        }
    }

    /// A reset starts the draft over, a cut to the position moves nothing, a
    /// cut to 0 is a reset, and a cut to a position between tells the window
    /// where the target stands now and whether the draft rejoins there, asked
    /// before the target moves.
    ///
    /// Mutant: a cut to the position that reaches the window, a cut to 0 that
    /// does not start it over, the window asked after the cut (the target
    /// then stands at the cut, and the host's own state is gone), or the
    /// answer dropped.
    #[test]
    fn a_reset_restarts_the_draft_and_a_cut_tells_whether_it_rejoins() {
        let mut e = drafted(committed(1, 1, false));
        e.prefill(&[1; 10]).expect("a prompt");
        e.window.calls.clear();
        e.cut(10).expect("a cut to the position");
        assert_eq!(e.window.calls, Vec::<String>::new());
        e.cut(4).expect("a cut inside");
        assert_eq!(e.window.calls, ["cut 4 true"]);
        e.window.calls.clear();
        e.window.rejoin = false;
        e.prefill(&[1; 6]).expect("a prompt");
        e.window.calls.clear();
        e.cut(7)
            .expect("a cut inside, where the draft cannot rejoin");
        assert_eq!(e.window.calls, ["cut 7 false"]);
        e.window.calls.clear();
        e.cut(0).expect("a cut to 0");
        assert_eq!(e.window.calls, ["reset"]);
        e.window.calls.clear();
        e.reset().expect("a reset");
        assert_eq!(e.window.calls, ["reset"]);
    }

    fn engine(head: usize, row: usize) -> Result<TargetEngine<Rows>, String> {
        let target = Rows {
            row: vec![0.0; row],
            pos: 0,
            calls: Vec::new(),
        };
        TargetEngine::new(
            target,
            head,
            Arc::new(MockTokenizer),
            "rows".to_owned(),
            EngineProps::default(),
        )
    }

    #[test]
    fn refusals_by_name() {
        let n = MockTokenizer.n_vocab();
        let e = engine(n + 1, n + 1).err().unwrap_or_default();
        assert!(e.contains("logits a row"), "{e}");

        // A row of another length than the buffer is refused, never cut.
        let mut e = engine(n, n + 1).expect("a head of the vocabulary's rows");
        let mut buf = vec![0.0; n];
        let refused = e.next(1, Some(&mut buf)).expect_err("a row of n + 1");
        assert!(refused.0.contains("a logits buffer"), "{}", refused.0);

        // No ids is no call of the target, whose prompt refuses them.
        e.prefill(&[]).expect("an empty prefill is a no-op");
    }

    #[test]
    fn marks_reach_the_target_in_one_call() {
        let n = MockTokenizer.n_vocab();
        let mut e = engine(n, n).expect("a head of the vocabulary's rows");
        let marks = [2usize, 7];
        assert_eq!(
            Engine::prefill_splits(&e, 0, 10, &marks),
            Vec::<usize>::new()
        );

        // The engine hands the marks to the target's prompt; this target
        // keeps them by the default, a prompt a part.
        e.prefill_marked(&[1; 10], &[], &marks)
            .expect("a call marked inside it");
        assert_eq!(e.target.calls, [2, 5, 3]);
        e.prefill(&[1; 4]).expect("a call with no marks");
        assert_eq!(e.target.calls, [2, 5, 3, 4]);

        // A mark that is no position of the target is the server's error.
        let refused = e
            .prefill_marked(&[1; 3], &[], &[usize::MAX])
            .expect_err("a mark past u32");
        assert!(refused.0.contains("marked at"), "{}", refused.0);
    }

    /// A media target that logs each image call (the target's position, its
    /// id count, its marks and its feeds' spans) and stands the target past
    /// its ids.
    struct Fed(Arc<Mutex<Vec<String>>>);

    impl MediaTarget<Rows> for Fed {
        fn model(&self) -> SharedMediaModel {
            Arc::new(MockMedia)
        }

        fn prompt(
            &mut self,
            t: &mut Rows,
            ids: &[u32],
            marks: &[u32],
            media: &[MediaFeed],
        ) -> Result<(), String> {
            let spans: Vec<(usize, usize)> =
                media.iter().map(|f| (f.at, f.prepared.span_len)).collect();
            self.0.lock().expect("the log").push(format!(
                "{} +{} {marks:?} {spans:?}",
                t.pos,
                ids.len()
            ));
            t.pos += ids.len() as u32;
            Ok(())
        }
    }

    /// An image of `len` span positions at index `at` of its call.
    fn feed(at: usize, len: usize) -> MediaFeed {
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

    /// An engine with no media target refuses an image call by name and runs
    /// nothing; with one, the server reads its model, a text call stays the
    /// target's prompt, and an image call reaches the media target whole,
    /// marks and feeds as the server gave them.
    #[test]
    fn image_calls_reach_the_media_target() {
        let n = MockTokenizer.n_vocab();
        let mut e = engine(n, n).expect("a head of the vocabulary's rows");
        assert!(
            e.media_model().is_none(),
            "a text engine has no image input"
        );
        let refused = e
            .prefill_media(&[1; 6], &[feed(1, 4)])
            .expect_err("an image call on a text engine");
        assert!(refused.0.contains("takes no image input"), "{}", refused.0);
        assert_eq!(e.target.pos, 0, "a refused image call runs nothing");

        let log = Arc::new(Mutex::new(Vec::new()));
        let mut e = e.with_media(Box::new(Fed(Arc::clone(&log))));
        assert!(e.media_model().is_some(), "the media target's model");
        e.prefill(&[1; 3]).expect("a text call");
        e.prefill_marked(&[1; 8], &[feed(1, 4)], &[4, 6])
            .expect("an image call");
        assert_eq!(e.target.calls, [3], "the image call is no text prompt");
        assert_eq!(e.target.pos, 11);
        assert_eq!(*log.lock().expect("the log"), ["3 +8 [4, 6] [(1, 4)]"]);
    }

    /// A target whose argmax after token `x` is `(x + 1) % 5`: the cycle a
    /// lookup learns after one lap.
    struct Cycle {
        pos: u32,
        row: Vec<f32>,
        rows: usize,
    }

    #[derive(Debug)]
    struct CycleError(String);

    impl std::fmt::Display for CycleError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for CycleError {}

    impl From<WidthError> for CycleError {
        fn from(e: WidthError) -> CycleError {
            CycleError(e.to_string())
        }
    }

    fn after(x: u32) -> u32 {
        (x + 1) % 5
    }

    impl Target for Cycle {
        type Error = CycleError;

        fn pos(&self) -> u32 {
            self.pos
        }

        fn ctx(&self) -> u32 {
            64
        }

        fn prompt(&mut self, ids: &[u32], _want: Want) -> Result<Out<'_>, CycleError> {
            self.pos += ids.len() as u32;
            Ok(Out::Argmax(after(ids[ids.len() - 1])))
        }

        fn step(&mut self, id: u32, want: Want) -> Result<Out<'_>, CycleError> {
            self.pos += 1;
            Ok(match want {
                Want::Argmax => Out::Argmax(after(id)),
                Want::Logits => Out::Logits {
                    argmax: after(id),
                    row: &self.row,
                },
            })
        }

        fn keepable(&self, n: u32) -> u32 {
            n.min(self.pos)
        }

        fn cut(&mut self, n: u32) -> Result<(), CycleError> {
            self.pos = n;
            Ok(())
        }

        fn reset(&mut self) -> Result<(), CycleError> {
            self.pos = 0;
            Ok(())
        }
    }

    impl Verify for Cycle {
        const MAX_ROWS: usize = 4;

        fn verify<const M: usize>(&mut self, rows: [u32; M]) -> Result<[u32; M], CycleError> {
            self.pos += M as u32;
            self.rows = M;
            Ok(rows.map(after))
        }

        fn commit(&mut self, accepted: usize) -> Result<(), CycleError> {
            self.pos -= (self.rows - accepted) as u32;
            Ok(())
        }
    }

    /// The lookup window's context follows the target by position through a
    /// prompt call, a greedy step, a kept pass, a cut back, a step that reads
    /// the logits row (the id the request draws takes the argmax's place) and
    /// a reset, and the draft is never turned off: a request cut to a point
    /// proposes as the fresh one did, and a greedy pass after a sampled
    /// request still proposes.
    ///
    /// Mutant: a context that is not stood at the call's position (a prompt
    /// after a cut keeps the cut's tail), a cut or a row step that empties it,
    /// the argmax kept where the request drew another id, a skip that turns
    /// the draft off, or a reset that keeps it.
    #[test]
    fn a_lookup_window_follows_the_target_and_is_never_off() {
        let n = MockTokenizer.n_vocab();
        let window = Speculative::<_, 2>::new(
            Chosen::<Cycle>::choosing(Lookup::new(), Mode::Fixed).expect("the lookup's rule"),
        );
        let target = Cycle {
            pos: 0,
            row: vec![0.0; n],
            rows: 0,
        };
        let mut e = TargetEngine::drafted(
            target,
            window,
            n,
            Arc::new(MockTokenizer),
            "cycle".to_owned(),
            EngineProps::default(),
        )
        .expect("a head of the vocabulary's rows");
        let context = |e: &TargetEngine<Cycle, Speculative<runtime::Choosing<Lookup>, 2>>| {
            e.window.draft().draft().context().to_vec()
        };
        let history = [0, 1, 2, 3, 4, 0, 1, 2];
        let mut out = Vec::new();

        // The server's request: the prompt less its last id, then that id as a step.
        e.prefill(&history).expect("a prompt call");
        assert_eq!(context(&e), history);
        assert_eq!(e.next(3, None).expect("the last id's step"), 4);
        let d = e.advance(4, &mut out).expect("a pass");
        assert_eq!(
            (d.proposed, d.accepted, out.as_slice()),
            (1, 1, &[0, 1][..])
        );
        assert_eq!(context(&e), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1]);

        // A cut back to a point, the call after it from there: the context is the history.
        e.cut(4).expect("a cut to a point");
        e.prefill(&history[4..]).expect("the call after the cut");
        assert_eq!(context(&e), history);
        assert_eq!(e.next(3, None).expect("the last id's step"), 4);
        out.clear();
        let d = e.advance(4, &mut out).expect("a pass after the cut");
        assert_eq!(
            (d.proposed, d.accepted, out.as_slice()),
            (1, 1, &[0, 1][..]),
            "a request cut to a point drafts as the fresh one did"
        );

        // A request that reads the logits row, then draws another id than the argmax.
        e.cut(8).expect("a cut to the point");
        let mut row = vec![0.0; n];
        assert_eq!(e.next(3, Some(&mut row)).expect("a step with a row"), 4);
        assert_eq!(context(&e), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]);
        assert_eq!(e.next(2, None).expect("the drawn id's step"), 3);
        assert_eq!(context(&e), [0, 1, 2, 3, 4, 0, 1, 2, 3, 2, 3]);
        out.clear();
        let d = e.advance(3, &mut out).expect("a pass after a sampled step");
        assert_eq!(d.proposed, 1, "the lookup is not turned off by a row step");

        // A reset empties the context.
        e.reset().expect("a reset");
        assert_eq!(context(&e), Vec::<u32>::new());
    }

    /// A draw that takes every row's argmax, writes each into `took` and ends
    /// the pass with the id `ends`.
    struct Hears {
        ends: u32,
        took: Arc<std::sync::Mutex<Vec<u32>>>,
    }

    impl crate::SamplerDraw for Hears {
        fn takes_argmax(&self) -> bool {
            true
        }
        fn took(&mut self, argmax: u32) {
            self.took.lock().expect("the ids").push(argmax);
        }
        fn ends_pass(&mut self) -> bool {
            self.took.lock().expect("the ids").last() == Some(&self.ends)
        }
        fn sample(&mut self, _: &[f32], _: &[u32]) -> u32 {
            unreachable!("the window keeps no row's logits")
        }
    }

    /// The pass of a draw that takes the argmaxes ([`Engine::drafts_watched`])
    /// is the greedy pass, each kept id told to the draw, and keeps nothing
    /// past the id the draw ends it with, though the draft proposed the next:
    /// the target and the lookup's context stand at that id, and the next
    /// pass goes on from it. A draw that reads a row is refused by name with
    /// the target where it stood. An undrafted engine declares no such pass.
    ///
    /// Mutant: `hear` answers false whatever the draw ends, or a draw that
    /// reads its rows runs the pass.
    #[test]
    fn a_watched_pass_ends_with_the_id_its_draw_ends_it_with() {
        let n = MockTokenizer.n_vocab();
        let window = Speculative::<_, 2>::new(
            Chosen::<Cycle>::choosing(Lookup::new(), Mode::Fixed).expect("the lookup's rule"),
        );
        let target = Cycle {
            pos: 0,
            row: vec![0.0; n],
            rows: 0,
        };
        let mut e = TargetEngine::drafted(
            target,
            window,
            n,
            Arc::new(MockTokenizer),
            "cycle".to_owned(),
            EngineProps::default(),
        )
        .expect("a head of the vocabulary's rows");
        assert!(e.drafts_watched() && !e.drafts_sampled());
        assert!(!engine(n, n).expect("an engine").drafts_watched());
        e.prefill(&[0, 1, 2, 3, 4, 0, 1, 2]).expect("a prompt call");
        assert_eq!(e.next(3, None).expect("the last id's step"), 4);
        let pass = |e: &mut TargetEngine<Cycle, _>, last: u32, ends: u32| {
            let took = Arc::new(std::sync::Mutex::new(Vec::new()));
            let draw = Box::new(Hears {
                ends,
                took: Arc::clone(&took),
            });
            let mut out = Vec::new();
            let (d, history, _) = e.advance_sampled(last, vec![9], draw, Some(1), &mut out);
            let d = d.expect("a pass");
            assert_eq!(history, [9], "the history comes back as it was lent");
            assert_eq!(*took.lock().expect("the ids"), out);
            (d.proposed, d.accepted, out)
        };
        assert_eq!(pass(&mut e, 4, 0), (1, 0, vec![0]));
        assert_eq!(e.target.pos, 10);
        let context = e.window.draft().draft().context().to_vec();
        assert_eq!(context, [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0]);
        assert_eq!(pass(&mut e, 0, u32::MAX), (1, 1, vec![1, 2]));
        assert_eq!(e.target.pos, 12);
        let reads: crate::Sampler = Box::new(|_: &[f32], _: &[u32]| -> u32 { unreachable!() });
        let mut out = Vec::new();
        let (d, history, _) = e.advance_sampled(2, vec![9], reads, Some(1), &mut out);
        let e_name = d.expect_err("no row to sample").0;
        assert!(e_name.contains("keeps no row's logits"), "{e_name}");
        assert_eq!((history, out, e.target.pos), (vec![9], vec![], 12));
    }

    /// A target whose sequence is its ids and whose byte form is those ids as words, 4 bytes
    /// each behind a one-word position. `lie`: its restore answers Ok with the saved position and
    /// keeps nothing, the defect the engine's position check refuses.
    struct Held {
        ids: Vec<u32>,
        lie: bool,
    }

    impl Target for Held {
        type Error = io::Error;

        fn pos(&self) -> u32 {
            self.ids.len() as u32
        }

        fn ctx(&self) -> u32 {
            64
        }

        fn prompt(&mut self, ids: &[u32], _want: Want) -> Result<Out<'_>, io::Error> {
            self.ids.extend_from_slice(ids);
            Ok(Out::Argmax(0))
        }

        fn step(&mut self, id: u32, _want: Want) -> Result<Out<'_>, io::Error> {
            self.ids.push(id);
            Ok(Out::Argmax(0))
        }

        fn keepable(&self, n: u32) -> u32 {
            n.min(self.pos())
        }

        fn cut(&mut self, n: u32) -> Result<(), io::Error> {
            self.ids.truncate(n as usize);
            Ok(())
        }

        fn reset(&mut self) -> Result<(), io::Error> {
            self.ids.clear();
            Ok(())
        }

        fn seq_bytes(&self) -> Option<&dyn SeqBytes> {
            Some(self)
        }

        fn seq_bytes_mut(&mut self) -> Option<&mut dyn SeqBytes> {
            Some(self)
        }
    }

    impl SeqBytes for Held {
        fn format(&self) -> &'static str {
            "held-v1"
        }

        fn bytes_now(&self) -> u64 {
            4 + 4 * self.ids.len() as u64
        }

        fn save(&self, out: &mut dyn io::Write) -> Result<u64, StateFault> {
            out.write_all(&(self.ids.len() as u32).to_le_bytes())?;
            for id in &self.ids {
                out.write_all(&id.to_le_bytes())?;
            }
            Ok(self.bytes_now())
        }

        fn restore(&mut self, input: &mut dyn io::Read) -> Result<u32, StateFault> {
            let mut word = [0u8; 4];
            input.read_exact(&mut word)?;
            let n = u32::from_le_bytes(word);
            let mut ids = Vec::new();
            for _ in 0..n {
                input.read_exact(&mut word)?;
                ids.push(u32::from_le_bytes(word));
            }
            if !self.lie {
                self.ids = ids;
            }
            Ok(n)
        }

        fn peek(&self, state: &[u8]) -> Result<u32, StateFault> {
            let head: [u8; 4] = state
                .get(..4)
                .and_then(|h| h.try_into().ok())
                .ok_or_else(|| StateFault::Format("a state of no position word".to_owned()))?;
            let n = u32::from_le_bytes(head);
            if state.len() as u64 != 4 + 4 * u64::from(n) {
                return Err(StateFault::Format(format!(
                    "a state of {} bytes holds {n} positions",
                    state.len()
                )));
            }
            Ok(n)
        }
    }

    fn held(ids: &[u32], lie: bool) -> TargetEngine<Held> {
        let n = MockTokenizer.n_vocab();
        TargetEngine::new(
            Held {
                ids: ids.to_vec(),
                lie,
            },
            n,
            Arc::new(MockTokenizer),
            "held".to_owned(),
            EngineProps::default(),
        )
        .expect("a head of the vocabulary's rows")
    }

    /// The prompt cache's budget is taken only by an engine whose target keeps a byte form of its
    /// sequence, drafting or not: the flag is never taken and ignored.
    #[test]
    fn a_cache_budget_is_taken_only_by_a_target_with_a_byte_form() {
        let n = MockTokenizer.n_vocab();
        let rows = Rows {
            row: vec![0.0; n],
            pos: 0,
            calls: Vec::new(),
        };
        let e = TargetEngine::new(
            rows,
            n,
            Arc::new(MockTokenizer),
            "rows".to_owned(),
            EngineProps::default(),
        )
        .expect("an engine");
        let err = e.with_cache_ram(1 << 20).err().expect("no byte form");
        assert!(err.contains("no byte form of its sequence"), "{err}");
        let e = held(&[], false)
            .with_cache_ram(1 << 20)
            .expect("a byte form");
        assert_eq!(e.cache_ram(), 1 << 20);
        assert_eq!(held(&[], false).cache_ram(), 0, "no flag, no cache");
        let none = TargetEngine::new(
            Rows {
                row: vec![0.0; n],
                pos: 0,
                calls: Vec::new(),
            },
            n,
            Arc::new(MockTokenizer),
            "rows".to_owned(),
            EngineProps::default(),
        )
        .expect("an engine")
        .with_cache_ram(0)
        .expect("a zero budget needs no byte form");
        assert_eq!(none.cache_ram(), 0);
    }

    /// A snapshot taken, the target reset and the state resumed: the sequence is back, whole.
    /// Mutant: a `resume` that answers Ok without restoring leaves the target empty.
    #[test]
    fn a_resumed_snapshot_restores_the_sequence() {
        let mut e = held(&[5, 6, 7, 8], false);
        assert_eq!(e.snapshot_size().expect("a size"), Some(20));
        let state = e.snapshot().expect("a snapshot");
        assert_eq!(state.n_tokens(), 4);
        e.reset().expect("a reset");
        assert_eq!(e.target().ids, Vec::<u32>::new());
        e.resume(&state).expect("a resume");
        assert_eq!(e.target().ids, [5, 6, 7, 8]);
        assert_eq!(state.keepable(4), 4, "the state's own end is cuttable");
        assert_eq!(state.keepable(3), 0, "nothing below it is");
    }

    /// A target that answers Ok and stands elsewhere restored nothing: the state is refused by
    /// name and the target starts over. Mutant: the engine's position check removed.
    #[test]
    fn a_state_the_target_did_not_restore_is_refused() {
        let state = held(&[5, 6, 7, 8], false).snapshot().expect("a snapshot");
        let mut e = held(&[1], true);
        let err = e.resume(&state).expect_err("a refusal");
        assert!(
            matches!(&err, StateError::Format(m) if m.contains("stands at 1")),
            "{err}"
        );
        assert_eq!(e.target().ids, Vec::<u32>::new(), "the slot starts over");
    }

    /// A file's entry is checked against the target's own shape before it is held: its bytes and
    /// the positions the file says.
    #[test]
    fn a_cache_files_entry_is_checked_before_it_is_held() {
        let mut e = held(&[], false);
        let mut bytes = Vec::new();
        held(&[5, 6, 7], false)
            .save_state(&mut bytes)
            .expect("a save");
        let state = e.read_saved(bytes.clone(), 3).expect("the state");
        e.resume(&state).expect("a resume");
        assert_eq!(e.target().ids, [5, 6, 7]);
        let err = e
            .read_saved(bytes.clone(), 4)
            .err()
            .expect("other positions");
        assert!(
            matches!(&err, StateError::Format(m) if m.contains("the entry says 4")),
            "{err}"
        );
        bytes.pop();
        let err = e.read_saved(bytes, 3).err().expect("a short state");
        assert!(matches!(&err, StateError::Format(_)), "{err}");
    }

    /// A state written to a stream comes back from it: the positions and the bytes counted.
    #[test]
    fn a_saved_state_is_read_back_from_its_stream() {
        let mut bytes = Vec::new();
        let saved = held(&[9, 8, 7, 6, 5], false)
            .save_state(&mut bytes)
            .expect("a save");
        assert_eq!((saved.n_tokens, saved.n_bytes), (5, 24));
        assert_eq!(bytes.len(), 24);
        let mut e = held(&[1, 2], false);
        let read = e.restore_state(&mut bytes.as_slice()).expect("a restore");
        assert_eq!((read.n_tokens, read.n_bytes), (5, 24));
        assert_eq!(e.target().ids, [9, 8, 7, 6, 5]);
    }

    /// A window that keeps a side of its own: a few bytes it saves with the sequence and takes
    /// back, and what it was told on the last restore (`None`: the state carried no side).
    struct Sided {
        mem: Vec<u8>,
        told: Option<Option<Vec<u8>>>,
        /// A restore this window refuses.
        refuse: bool,
    }

    impl DraftWindow<Held> for Sided {
        const ROWS: usize = 2;

        fn prompt(&mut self, t: &mut Held, ids: &[u32], _marks: &[u32]) -> Result<(), io::Error> {
            t.prompt(ids, Want::Argmax).map(|_| ())
        }

        fn before_step(&mut self, _t: &mut Held, _last: u32) -> Result<(), io::Error> {
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Held, _last: u32, _next: u32) -> Result<(), io::Error> {
            Ok(())
        }

        fn pass(
            &mut self,
            t: &mut Held,
            last: u32,
            _hear: &mut dyn FnMut(u32) -> bool,
            _out: &mut Vec<u32>,
        ) -> Result<Committed, io::Error> {
            let pos = t.pos();
            t.step(last, Want::Argmax)?;
            Ok(Committed {
                pos,
                rows: 1,
                kept: 1,
                proposed: false,
            })
        }

        fn reset(&mut self) {
            self.mem.clear();
            self.told = None;
        }

        fn rejoins(&self, _t: &Held, _n: u32) -> bool {
            true
        }

        fn cut(&mut self, _at: u32, _rejoins: bool) {}

        fn skip(&mut self, _why: &'static str) {}

        fn joined(&mut self) -> Option<String> {
            None
        }

        fn side_len(&self, _t: &Held) -> Option<u64> {
            Some(1 + self.mem.len() as u64)
        }

        fn save_side(&self, _t: &Held, out: &mut dyn io::Write) -> Result<(), StateFault> {
            out.write_all(&[7])?;
            out.write_all(&self.mem)?;
            Ok(())
        }

        fn check_side(&self, _t: &Held, at: u32, side: &[u8]) -> Result<(), StateFault> {
            match side.split_first() {
                Some((7, _)) if at > 0 => Ok(()),
                _ => Err(StateFault::Format(
                    "a side that is not this window's".to_owned(),
                )),
            }
        }

        fn restore_side(
            &mut self,
            _t: &mut Held,
            _at: u32,
            side: Option<&[u8]>,
        ) -> Result<(), StateFault> {
            if self.refuse {
                return Err(StateFault::Format("a side that does not fit".to_owned()));
            }
            self.told = Some(side.map(<[u8]>::to_vec));
            if let Some((7, body)) = side.and_then(|s| s.split_first()) {
                self.mem = body.to_vec();
            }
            Ok(())
        }
    }

    fn sided(ids: &[u32], mem: &[u8]) -> TargetEngine<Held, Sided> {
        let n = MockTokenizer.n_vocab();
        TargetEngine::drafted(
            Held {
                ids: ids.to_vec(),
                lie: false,
            },
            Sided {
                mem: mem.to_vec(),
                told: None,
                refuse: false,
            },
            n,
            Arc::new(MockTokenizer),
            "sided".to_owned(),
            EngineProps::default(),
        )
        .expect("a head of the vocabulary's rows")
    }

    /// A drafting engine keeps a prompt cache: the draft's side rides after the target's bytes in
    /// the snapshot, the stream a slot file takes and the size the cache counts, which all agree;
    /// a resume puts the side back into a draft that held nothing.
    /// Mutant: the side left out of the size, the stream or the resume.
    #[test]
    fn a_drafting_engine_keeps_a_prompt_cache_with_the_drafts_side() {
        let e = sided(&[5, 6, 7], b"abc")
            .with_cache_ram(1 << 20)
            .expect("a drafting engine");
        assert_eq!(e.cache_ram(), 1 << 20);
        // The target's 16 bytes, the side's kind byte and 3 bytes, its length and its magic.
        let want = 16 + 4 + 16;
        assert_eq!(e.snapshot_size().expect("a size"), Some(want));
        let state = e.snapshot().expect("a snapshot");
        assert_eq!(state.n_bytes(), want);
        let mut file = Vec::new();
        let saved = e.save_state(&mut file).expect("a save");
        assert_eq!((saved.n_tokens, saved.n_bytes), (3, want));
        let mut written = Vec::new();
        state.write_state(&mut written).expect("a write");
        assert_eq!(written, file, "the snapshot's bytes are the stream's");
        assert!(file.ends_with(b"BLDRAFT1"));

        let mut other = sided(&[1], b"zz");
        other.resume(&state).expect("a resume");
        assert_eq!(other.target().ids, [5, 6, 7]);
        assert_eq!(other.window().mem, b"abc", "the draft's side came back");
        assert_eq!(other.window().told, Some(Some(vec![7, b'a', b'b', b'c'])));
        let read = other
            .restore_state(&mut file.as_slice())
            .expect("a stream restore");
        assert_eq!((read.n_tokens, read.n_bytes), (3, want));

        // A plain engine takes the same state and leaves the side unread.
        let mut plain = held(&[], false);
        plain
            .resume(&state)
            .expect("a plain engine resumes a drafted state");
        assert_eq!(plain.target().ids, [5, 6, 7]);
    }

    /// A state of the target alone (a plain engine's) is put back into a drafting engine with no
    /// side: the window is told so, and the state is no refusal. A side that does not fit leaves
    /// the engine reset and the refusal by name; bytes after the target's that are no side are
    /// refused.
    #[test]
    fn a_state_with_no_side_tells_the_draft_and_one_that_does_not_fit_is_refused() {
        let mut bytes = Vec::new();
        held(&[5, 6, 7], false)
            .save_state(&mut bytes)
            .expect("a save");
        let mut e = sided(&[], b"old");
        e.restore_state(&mut bytes.as_slice())
            .expect("a plain state");
        assert_eq!(
            e.window().told,
            Some(None),
            "told the state carried no side"
        );
        assert!(e.window().mem.is_empty());

        let mut refusing = sided(&[], b"");
        refusing.window.refuse = true;
        let mut drafted_bytes = Vec::new();
        sided(&[5, 6, 7], b"abc")
            .save_state(&mut drafted_bytes)
            .expect("a save");
        let err = refusing
            .restore_state(&mut drafted_bytes.as_slice())
            .expect_err("a side that does not fit");
        assert!(
            matches!(&err, StateError::Format(m) if m.contains("does not fit")),
            "{err}"
        );
        assert_eq!(refusing.target().pos(), 0, "the engine is reset");

        let mut junk = bytes.clone();
        junk.extend_from_slice(b"not a side at all");
        let err = e
            .restore_state(&mut junk.as_slice())
            .expect_err("bytes after the state");
        assert!(
            matches!(&err, StateError::Format(m) if m.contains("no draft side")),
            "{err}"
        );
    }

    /// A cache file's entry is checked with its side: the target's bytes against the target, the
    /// side against the window, before the entry is held. Mutant: the check run over the whole
    /// bytes (the target's peek refuses a state with a side), or the side never checked.
    #[test]
    fn a_cache_files_entry_with_a_side_is_checked_in_both_halves() {
        let mut e = sided(&[], b"");
        let mut bytes = Vec::new();
        sided(&[5, 6, 7], b"abc")
            .save_state(&mut bytes)
            .expect("a save");
        let state = e
            .read_saved(bytes.clone(), 3)
            .expect("an entry with its side");
        e.resume(&state).expect("a resume");
        assert_eq!(e.window().mem, b"abc");
        let at = bytes.len() - 16 - 4;
        let mut bad = bytes.clone();
        bad[at] = 9;
        let err = e.read_saved(bad, 3).err().expect("another kind of side");
        assert!(
            matches!(&err, StateError::Format(m) if m.contains("not this window's")),
            "{err}"
        );
        let mut short = bytes.clone();
        short.remove(2);
        assert!(
            e.read_saved(short, 3).is_err(),
            "a target half one byte short"
        );
        let err = e.read_saved(bytes, 4).err().expect("other positions");
        assert!(
            matches!(&err, StateError::Format(m) if m.contains("the entry says 4")),
            "{err}"
        );
    }

    /// A draft side is read by its kind byte: its own kind gives the body, the other kind a draft
    /// writes is no refusal (a good state saved beside another draft, put back as no side), and no
    /// kind byte or one no draft writes is refused by name, as is a side that ends inside its
    /// parts (a slice holds no stream to fail, so an end of file is the bytes').
    /// Mutant: an unknown kind or an empty side taken as the other kind's; an end of file left as
    /// the stream's fault.
    #[test]
    fn a_side_is_read_by_its_kind_byte_and_a_short_one_is_refused_by_name() {
        fn body(side: &[u8], mine: u8) -> Option<&[u8]> {
            side_body(side, mine).expect("a side of a kind a draft writes")
        }
        assert_eq!(body(&[MTP_SIDE, 7, 8], MTP_SIDE), Some(&[7u8, 8][..]));
        assert_eq!(body(&[MTP_SIDE, 7, 8], LOOKUP_SIDE), None, "the other kind");
        assert_eq!(body(&[LOOKUP_SIDE], LOOKUP_SIDE), Some(&[][..]));
        for (side, says) in [
            (&[][..], "no bytes"),
            (&[0u8, 1][..], "kind 0"),
            (&[3, 1][..], "kind 3"),
            (&[255][..], "kind 255"),
        ] {
            for mine in SIDE_KINDS {
                let e = side_body(side, mine).expect_err("no draft's side");
                assert!(
                    matches!(&e, StateFault::Format(m) if m.contains(says)),
                    "{e:?}"
                );
            }
        }
        let short = StateFault::Io(io::Error::from(io::ErrorKind::UnexpectedEof));
        assert!(matches!(side_defect(short), StateFault::Format(m) if m.contains("ends inside")));
        let other = StateFault::Io(io::Error::other("a disk"));
        assert!(
            matches!(side_defect(other), StateFault::Io(_)),
            "the stream's own stays"
        );
        let engine = StateFault::Engine("a device".to_owned());
        assert!(
            matches!(side_defect(engine), StateFault::Engine(_)),
            "the engine's own stays"
        );
    }

    /// The lookup's side is its context through the position the target stands at (the id waiting
    /// to be fed left out): written, checked against the sequence and put back, it leaves a
    /// fresh window the context the saved one held, so the restored sequence drafts from its own
    /// n-grams. A side that names more ids than the sequence holds, or whose bytes do not fit its
    /// count, is refused; a state with no side leaves the context empty.
    /// Mutant: the context saved whole (the waiting id included), or the ids not put back.
    #[test]
    fn a_lookups_side_is_its_context_through_the_targets_position() {
        let n = MockTokenizer.n_vocab();
        let window = || {
            Speculative::<_, 2>::new(
                Chosen::<Cycle>::choosing(Lookup::new(), Mode::Fixed).expect("the lookup's rule"),
            )
        };
        let mut e = TargetEngine::drafted(
            Cycle {
                pos: 0,
                row: vec![0.0; n],
                rows: 0,
            },
            window(),
            n,
            Arc::new(MockTokenizer),
            "cycle".to_owned(),
            EngineProps::default(),
        )
        .expect("a head of the vocabulary's rows");
        let history = [0, 1, 2, 3, 4, 0, 1, 2];
        e.prefill(&history).expect("a prompt call");
        assert_eq!(e.next(3, None).expect("the last id's step"), 4);
        let at = e.target().pos();
        let ctx = e.window().draft().draft().context().to_vec();
        assert_eq!(
            ctx.len(),
            at as usize + 1,
            "the context holds the id waiting to be fed"
        );
        let len = e
            .window()
            .side_len(e.target())
            .expect("a lookup keeps a side");
        let mut side = Vec::new();
        e.window().save_side(e.target(), &mut side).expect("a save");
        assert_eq!(side.len() as u64, len);
        assert_eq!(side[0], super::LOOKUP_SIDE);
        assert_eq!(
            side[1..5],
            at.to_le_bytes(),
            "a count of the ids the target ran"
        );

        let mut fresh = window();
        let mut target = Cycle {
            pos: at,
            row: vec![0.0; n],
            rows: 0,
        };
        fresh
            .check_side(&target, at, &side)
            .expect("a side that fits");
        fresh
            .restore_side(&mut target, at, Some(&side))
            .expect("a put back");
        assert_eq!(fresh.draft().draft().context(), &ctx[..at as usize]);

        let short = fresh
            .check_side(&target, at - 1, &side)
            .expect_err("more ids than positions");
        assert!(short.to_string().contains("on a sequence of"), "{short}");
        let mut cut = side.clone();
        cut.pop();
        assert!(
            fresh.check_side(&target, at, &cut).is_err(),
            "bytes short of the count"
        );
        let mut other = vec![super::MTP_SIDE];
        other.extend_from_slice(&side[1..]);
        fresh
            .check_side(&target, at, &other)
            .expect("another kind of side is no refusal");
        let mut none = window();
        none.restore_side(&mut target, at, Some(&other))
            .expect("another kind");
        none.restore_side(&mut target, at, None).expect("no side");
        assert!(
            none.draft().draft().context().is_empty(),
            "no lookup side, no context"
        );
    }

    /// Every reason an MTP draft is off for has its own word in `/slots` and `timings`, and the three a
    /// restore leaves it off for (no side, a side of another kind, a side saved off) are told apart
    /// from each other and from a join the draft could not make. The kinds of side a listing names are
    /// the two this binary writes, and a byte no draft writes by its number.
    #[test]
    fn a_draft_that_is_off_has_a_word_for_each_reason_and_a_side_a_name_for_each_kind() {
        use runtime::mtp::{SKIPS, STORE_NO_ROOM, side as mtp_side};
        for (why, word) in [
            (mtp_side::NO_SIDE, "no-side"),
            (mtp_side::OTHER_KIND, "other-kind"),
            (mtp_side::SAVED_OFF, "saved-off"),
            (CUT_SKIP, "cut"),
            (ROW_SKIP, "logits-row"),
            (IMAGE_SKIP, "image"),
            (STORE_NO_ROOM, "no-room"),
        ] {
            assert_eq!(off_word(why), word, "{why}");
        }
        for why in SKIPS.into_iter().filter(|&why| why != STORE_NO_ROOM) {
            assert_eq!(off_word(why), "no-join", "{why}");
        }
        assert_eq!(side_kind_name(MTP_SIDE), "mtp");
        assert_eq!(side_kind_name(LOOKUP_SIDE), "lookup");
        assert_eq!(side_kind_name(9), "kind 9");
    }
}
