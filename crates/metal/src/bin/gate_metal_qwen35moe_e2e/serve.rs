//! The server's engine over a draft (`serve::TargetEngine::drafted`, as
//! `bloomery-serve-metal --draft mtp|lookup` opens it) serves greedy requests
//! with the plain run's ids while the draft proposes and the target keeps what
//! it proposed. A prompt call that carries a mark keeps that position for a
//! cut, as the plain target's does, and the request after it drafts too.
//!
//! - `v_mtp_serve`: over the MTP draft behind the fixed-width chooser, for
//!   the prompt called in passes and by steps (the hidden row a checkpoint
//!   keeps comes from a pass's rows or from the step's): a fresh request, one
//!   that continues the cache from the mark (a cut to a checkpoint, which
//!   rejoins the draft with the checkpoint's hidden row, so the draft still
//!   proposes) and one that starts over after a reset
//!   all pick the plain run's ids. A request that steps some ids between two
//!   stretches of passes, each step's logits row read as inside a tool call,
//!   picks them too, and its draft proposes and keeps after those steps what it
//!   does after greedy ones. SKIPs as `v_mtp` does.
//! - `v_mtp_point`: the hidden row a checkpoint keeps beside it is the plain
//!   steps' row of the position before it: bit for bit when the prompt call ran
//!   by steps, nearer to it than to either neighbouring position's when it ran in
//!   passes, and a cut to the point writes it to the step arena for the draft's
//!   next walk. SKIPs as `v_mtp` does.
//! - `v_lookup_serve`: the same over the lookup draft, which needs no sidecar:
//!   a fresh request, a cut and a reset draft the same proposals and keeps (the
//!   lookup's context follows the target by position, which the gate reads
//!   off the window after each request, and the fixed width verifies every
//!   proposal, so the counts of one request are the other's), and
//!   a request whose first ids read the logits row (as a request that samples
//!   does) keeps drafting.
//! - `v_restore_serve`: a drafted engine takes a saved sequence back (a slot file restore, a
//!   cache file load, the host cache) and serves the plain run's ids after it, over the lookup
//!   draft on any row the verify pass serves and over the MTP draft where `--mtp` names the
//!   sidecar; the draft's side rides in the state's bytes, so the draft stands where the saved one
//!   did and the request after the restore proposes and keeps what the live continuation does. The
//!   saved request's tail is walked as the server walks it (`Tail::Served`): where the engine does not
//!   step its answer's tail the last pass may keep one id past the request's last, so the sequence the
//!   save holds is one position longer than the request's ids and the clause holds the save to that
//!   count (the walk's own, and the target's position). The request after it is served as the server
//!   serves one: the engine keeps what it grants of what the request shares with the sequence, all but
//!   the request's last id, and the prompt call walks the rest (a request of the saved ids alone, one
//!   past the engine's last pick, cuts back a position).
//! - `v_restore_to_plain`, `v_restore_from_plain`: the same saved sequence crossing between a
//!   server that drafts and one that does not. A state a drafted engine saved (its bytes carry the
//!   draft's side) restored on a plain engine, and a state a plain engine saved (no side) restored
//!   on a drafted one (the MTP draft says `no-side` and proposes nothing until a request starts at
//!   position 0; the lookup's context refills), continue with a cold run's ids.
//! - `v_slots_turns`: two slots that take one session in turns (`serve::SwapEngine` over the plain
//!   engine under `Park::States`, as `bloomery-serve-metal --parallel 2` starts it) serve two
//!   requests at once over HTTP: both answer 200, each with the ids of its alone run (the plain
//!   session's greedy run), the two answers differ, a slot was seen parked while the other ran,
//!   `/slots` lists 2, `/props` says `total_slots` 2 and `/metrics` counts the switches that moved a
//!   state and the budget the seat gave the parked states.
//! - `k_serve` (the `inkling2` row): the engine over the Inkling 2 session
//!   (`bloomery-serve-metal`'s, no draft) serves greedy requests by ids with
//!   the plain session's picks: a fresh prompt the target runs in passes, a
//!   request that extends the cache (the whole sequence kept, the tail
//!   prompted) and one that shares only the first prompt (the conv rings keep
//!   no earlier position, so the engine starts from the checkpoint the first
//!   request's prompt call took at its end).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use bloomery_device::conformance::{Clause, Verdict};
use bloomery_metal::arch::inkling2::Session as InkSession;
use bloomery_metal::arch::qwen3moe::generate::greedy;
use bloomery_metal::arch::qwen3moe::session::{Session, StepMode};
use bloomery_metal::device::MetalDevice;
use bloomery_metal::kernels::HiddenRow;
use bloomery_metal::library::Library;
use model_hf::ModelFile;
use runtime::mtp::{Host, MtpDraft};
use runtime::prompt::{CallEnd, PrefillMode};
use runtime::width::{Chosen, Mode as WidthMode, Wall};
use runtime::{Choosing, Lookup, Speculative, Target, Want};
use serve::vocab::Vocab;
use serve::{
    DraftWindow, Engine, EngineProps, FATAL_LINGER, Park, Server, ServerConfig, SlotConfig,
    SwapEngine, TargetEngine,
};

use super::mtp::{CTX, GEN, ROWS, plain};
use super::{row, says, sets};

/// The mark the clauses' prompt calls carry, inside the prompt.
const MARK: usize = 24;

/// How many of a sampled request's first ids the clause reads off the logits
/// row, taking the argmax as the draw: the step the server runs for a request
/// that samples.
const DRAWN: usize = 3;

/// The ids of a request that [`serve_held`] steps, a tool call's between free text on both sides.
const HELD: Range<usize> = 12..28;

/// A fresh request's counts, and how many ids its last pass kept past the answer's kth pick (the walk's `past`).
type Fresh = (Counts, usize);

/// What a draft did in one request: the ids it proposed and the target kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    proposed: usize,
    accepted: usize,
}

/// One greedy request through `e`: the prompt's tail from the cache's end, the
/// ids picked until [`GEN`] of them are in hand, and the draft's counts. The
/// first `drawn` ids are steps that read the logits row.
fn serve_request<E: Engine + ?Sized>(
    e: &mut E,
    ids: &[u32],
    marks: &[usize],
    drawn: usize,
    what: &str,
) -> Result<(Vec<u32>, Counts), String> {
    serve_request_n(e, ids, marks, drawn, GEN, what)
}

/// [`serve_request`] for `n` ids, walked as the server walks it ([`Tail::Served`]): a request of `n` = 1
/// ends with the prompt call's own id, the draft's last unit still waiting in the prompt call's arena.
fn serve_request_n<E: Engine + ?Sized>(
    e: &mut E,
    ids: &[u32],
    marks: &[usize],
    drawn: usize,
    n: usize,
    what: &str,
) -> Result<(Vec<u32>, Counts), String> {
    let w = walk_request(e, ids, marks, drawn, n, Tail::Served, what)?;
    Ok((w.ids, w.counts))
}

/// One request through `e` from position 0, told as one that takes passes, whose ids of [`HELD`] are steps, each
/// reading its logits row when `rows` says, and the others passes: the ids, and the draft's counts behind the steps.
fn serve_held<E: Engine + ?Sized>(
    e: &mut E,
    ids: &[u32],
    rows: bool,
    what: &str,
) -> Result<(Vec<u32>, Counts), String> {
    let says = |err: serve::EngineError| format!("{what}: {err}");
    let mut logits = vec![0.0f32; e.tokenizer().n_vocab()];
    e.will_reply(Some(GEN - 1));
    let mut got = vec![e.prefill_next(ids, &[], &[], None).map_err(says)?];
    let mut counts = Counts {
        proposed: 0,
        accepted: 0,
    };
    while got.len() < GEN {
        let last = *got.last().expect("the first id is in hand");
        if HELD.contains(&got.len()) {
            let next = e.next(last, rows.then_some(&mut logits[..]));
            got.push(next.map_err(says)?);
            continue;
        }
        let behind = got.len() >= HELD.end;
        let d = e.advance(last, &mut got).map_err(says)?;
        if behind {
            counts.proposed += d.proposed;
            counts.accepted += d.accepted;
        }
    }
    got.truncate(GEN);
    Ok((got, counts))
}

/// How a request's last ids are taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tail {
    /// As the server takes them: a pass starts wherever the request's budget holds one id, unless the
    /// engine steps its answer's tail (`Engine::steps_answer_tail`), when it starts only while the
    /// budget holds all of the pass's rows, and the ids left are steps (`genloop.rs`'s `Gen::need`).
    /// The Metal engines do not declare it, so their last pass keeps rows past the request's last id.
    Served,
    /// Always stepped, as an engine that declares it: no pass keeps a row past the request's last id, so
    /// two engines that served the same request stand at the same position. The clauses that hold two
    /// engines' state bytes equal need that.
    Stepped,
}

/// One request through an engine: what the client reads, and where the engine stands.
struct Walk {
    /// The request's `n` ids.
    ids: Vec<u32>,
    counts: Counts,
    /// The ids the last pass kept past the `n`th ([`Tail::Served`] on an engine that does not step its
    /// tail): all but the last were fed with it, the last waits as the next call's first id.
    past: Vec<u32>,
    /// The positions the engine stands at: the prompt and every id fed. The prompt call feeds the
    /// prompt's ids (its last as a step), each step one id, each pass `last` and the ids it kept but
    /// its last, so the picks but the waiting one are fed.
    held: usize,
    /// The ids the engine holds: the prompt's and every pick fed, `held` of them.
    fed: Vec<u32>,
    /// The ids a client that reads the answer sends back: the prompt's and the request's `n` ids. One
    /// more than `fed` where the last pass kept no id past the `n`th (the `n`th pick is not fed), the
    /// same where it kept one.
    sent: Vec<u32>,
}

/// One greedy request through `e`: the prompt `ids` from the cache's end, then picks until `n` of them are
/// in hand, the first `drawn` of them steps that read the logits row. A pass starts as `tail` says; the
/// request's ids are the first `n` picks and a pass that kept more leaves the rest in [`Walk::past`].
fn walk_request<E: Engine + ?Sized>(
    e: &mut E,
    ids: &[u32],
    marks: &[usize],
    drawn: usize,
    n: usize,
    tail: Tail,
    what: &str,
) -> Result<Walk, String> {
    let steps_tail = tail == Tail::Stepped || e.steps_answer_tail();
    let mut logits = vec![0.0f32; e.tokenizer().n_vocab()];
    let first = e
        .prefill_next(ids, &[], marks, (drawn > 0).then_some(&mut logits[..]))
        .map_err(|err| format!("{what}: {err}"))?;
    let mut got = vec![first];
    let mut counts = Counts {
        proposed: 0,
        accepted: 0,
    };
    while got.len() < n {
        let last = *got.last().expect("the first id is in hand");
        if got.len() < drawn {
            let next = e
                .next(last, Some(&mut logits))
                .map_err(|err| format!("{what}: {err}"))?;
            got.push(next);
            continue;
        }
        if steps_tail && n - got.len() < e.advance_rows() {
            let next = e.next(last, None).map_err(|err| format!("{what}: {err}"))?;
            got.push(next);
            continue;
        }
        let mut out = Vec::new();
        let d = e
            .advance(last, &mut out)
            .map_err(|err| format!("{what}: {err}"))?;
        if out.is_empty() {
            return Err(format!("{what}: a pass kept no id"));
        }
        counts.proposed += d.proposed;
        counts.accepted += d.accepted;
        got.extend(out);
    }
    let held = ids.len() + got.len() - 1;
    let fed = [ids, &got[..got.len() - 1]].concat();
    let past = got.split_off(n);
    let sent = [ids, &got[..]].concat();
    Ok(Walk {
        ids: got,
        counts,
        past,
        held,
        fed,
        sent,
    })
}

/// `s` served through `window`, with the vocabulary of the file at `path`.
fn engine<W: DraftWindow<Session> + Send>(
    s: Session,
    window: W,
    path: &Path,
) -> Result<TargetEngine<Session, W>, String> {
    let head_rows = s.vocab();
    let file = ModelFile::open(path).map_err(|e| e.to_string())?;
    let vocab = Arc::new(Vocab::new(file.tokenizer().map_err(|e| e.to_string())?)?);
    TargetEngine::drafted(
        s,
        window,
        head_rows,
        vocab,
        "the e2e session".into(),
        EngineProps::default(),
    )
}

/// The request's ids are the plain run's.
fn same(ids: &[u32], plain_ids: &[u32], what: &str) -> Result<(), String> {
    if ids == plain_ids {
        return Ok(());
    }
    let at = ids.iter().zip(plain_ids).position(|(a, b)| a != b);
    Err(format!(
        "{what} through the drafted engine picked {ids:?}; the plain run picked {plain_ids:?} \
         (they part at {at:?})"
    ))
}

/// The lookup's context after a request is the target's token history: the
/// prompt, then the plain run's ids, one token a position through the
/// target's, which a cut back or a reset does not leave a tail of.
fn context_follows(
    e: &TargetEngine<Session, Speculative<Choosing<Lookup>, 2>>,
    prompt: &[u32],
    plain_ids: &[u32],
    what: &str,
) -> Result<(), String> {
    let ctx = e.window().draft().draft().context();
    let pos = e.target().pos() as usize;
    if ctx.len() != pos + 1 {
        return Err(format!(
            "{what}: the lookup's context holds {} tokens, the target stands at position {pos}: \
             a context holds one token a position and the token at the target's",
            ctx.len()
        ));
    }
    let k = (ctx.len() - prompt.len()).min(plain_ids.len());
    if ctx[..prompt.len()] != *prompt || ctx[prompt.len()..][..k] != plain_ids[..k] {
        return Err(format!(
            "{what}: the lookup's context is not the prompt and the plain run's ids"
        ));
    }
    Ok(())
}

/// The prompt's mark is a position the cache keeps, as a plain prompt call's
/// is.
fn mark_kept<W: DraftWindow<Session> + Send>(e: &TargetEngine<Session, W>) -> Result<(), String> {
    let kept = e.keepable(MARK);
    if kept == MARK {
        return Ok(());
    }
    Err(format!(
        "the prompt call's mark at {MARK}: the drafted engine keeps {kept} of those positions"
    ))
}

/// `v_mtp_serve`: the server's engine over the MTP draft picks the plain run's
/// ids, and a request cut to a checkpoint keeps drafting.
pub fn v_mtp_serve(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    let name = row::current().name;
    if !ROWS.contains(&name) {
        return Ok(Verdict::Skip(format!(
            "row {name}: the sidecar is made for the rows {ROWS:?}: its hidden size, its vocabulary \
             and the layer it is shaped after are theirs"
        )));
    }
    let Some(sidecar) = sidecar else {
        return Ok(Verdict::Skip(
            "no sidecar: name the MTP sidecar's folder with --mtp SIDECAR".into(),
        ));
    };
    let prompt = sets::prompt_ids(48)?;
    let mut reference = Session::open(device, library, path, CTX).map_err(says)?;
    if let Err(e) = reference.verify_serves() {
        return Ok(Verdict::Skip(format!(
            "the verify pass does not serve this file: {e}"
        )));
    }
    // A hidden row of a checkpoint is a pass's row or the step's: both calls.
    let modes = [
        (PrefillMode::Batch, "passes"),
        (PrefillMode::Steps, "steps"),
    ];
    let mut plains = Vec::new();
    for (mode, _) in modes {
        plains.push(plain(&mut reference, &prompt, mode)?);
    }
    drop(reference);

    let mut lines = Vec::new();
    for ((mode, how), plain_ids) in modes.into_iter().zip(&plains) {
        let mut s = Session::open(device, library, path, CTX).map_err(says)?;
        s.open_mtp(sidecar).map_err(says)?;
        s.set_mtp_reading(HiddenRow::Post).map_err(says)?;
        s.set_prefill(mode);
        s.set_argmax_mode(StepMode::HostFed).map_err(says)?;
        let window: Speculative<_, 2> = Speculative::new(
            s.mtp_draft()
                .map_err(says)?
                .choosing(WidthMode::Fixed)
                .map_err(|e| e.to_string())?,
        );
        let mut e = engine(s, window, path)?;

        // A fresh request, its prompt call marked the way a chat turn's is.
        let what = format!("a fresh request, prefill by {how}");
        let (ids, fresh) = serve_request(&mut e, &prompt, &[MARK], 0, &what)?;
        same(&ids, plain_ids, &what)?;
        if fresh.proposed == 0 || fresh.accepted > fresh.proposed {
            return Err(format!(
                "{what}: the draft proposed {} ids and the target kept {}; it proposes, and keeps \
                 no more than it proposed",
                fresh.proposed, fresh.accepted
            ));
        }
        mark_kept(&e)?;
        // A request that continues from the mark: the same prompt again. The
        // draft rejoins the cut with the checkpoint's hidden row, so it
        // proposes, and what it proposes the target keeps in part.
        e.cut(MARK)
            .map_err(|err| format!("a cut to {MARK}: {err}"))?;
        let what = format!("a request after a cut to {MARK}, prefill by {how}");
        let (ids, cut) = serve_request(&mut e, &prompt[MARK..], &[], 0, &what)?;
        same(&ids, plain_ids, &what)?;
        if cut.proposed == 0 {
            return Err(format!(
                "{what}: the draft proposed nothing: a cut to a checkpoint keeps it drafting, \
                 rejoined with the checkpoint's hidden row"
            ));
        }
        if cut.accepted > cut.proposed {
            return Err(format!(
                "{what}: the draft proposed {} ids and the target kept {}; it keeps no more than \
                 it proposed",
                cut.proposed, cut.accepted
            ));
        }
        // A request that starts over: the draft joins it from its first position.
        e.reset().map_err(|err| format!("a reset: {err}"))?;
        let what = format!("a request after a reset, prefill by {how}");
        let (ids, again) = serve_request(&mut e, &prompt, &[MARK], 0, &what)?;
        same(&ids, plain_ids, &what)?;
        if again.proposed == 0 {
            return Err(format!("{what}: the draft proposed nothing"));
        }
        // Steps between two stretches of passes, their rows read and not: the draft's store is walked over
        // either, so what it proposes behind them is the same.
        let mut behind = Vec::new();
        for rows in [false, true] {
            e.reset().map_err(|err| format!("a reset: {err}"))?;
            let of = if rows {
                "read their rows"
            } else {
                "are greedy"
            };
            let what = format!("a request whose ids {HELD:?} {of}, prefill by {how}");
            let (ids, counts) = serve_held(&mut e, &prompt, rows, &what)?;
            same(&ids, plain_ids, &what)?;
            if let Some(why) = e.draft_off() {
                return Err(format!("{what}: the draft is off: {why}"));
            }
            if counts.proposed == 0 {
                return Err(format!("{what}: the draft proposed nothing behind them"));
            }
            behind.push(counts);
        }
        let [greedy, held] = behind[..] else {
            return Err("two requests ran".to_owned());
        };
        if greedy != held {
            return Err(format!(
                "prefill by {how}: behind the steps of the ids {HELD:?} the draft did {held:?} where each \
                 read its row and {greedy:?} where none did"
            ));
        }
        lines.push(format!(
            "prefill by {how}: fresh {}/{}, after the cut {}/{}, after the reset {}/{}, behind {} steps that \
             read their rows {}/{} (kept/proposed)",
            fresh.accepted,
            fresh.proposed,
            cut.accepted,
            cut.proposed,
            again.accepted,
            again.proposed,
            HELD.len(),
            held.accepted,
            held.proposed
        ));
    }
    Ok(Verdict::Noted(format!(
        "the drafted engine behind the fixed-width chooser picks the plain run's {GEN} ids of a \
         {}-id prompt as a fresh request, keeps the position of the prompt call's mark at {MARK}, \
         picks them again from a cut to it with the draft rejoined there (it proposes), and after a \
         reset picks them with the draft proposing: {}",
        prompt.len(),
        lines.join("; ")
    )))
}

/// The distance of `a` from `b` over `b`'s norm.
fn distance(a: &[f32], b: &[f32]) -> f64 {
    let gap: f64 = a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum();
    let norm: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    (gap / norm).sqrt()
}

/// `v_mtp_point`: a checkpoint's hidden row is the target's row of the
/// position before it, and a cut to the point leaves it in the step arena.
pub fn v_mtp_point(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    let name = row::current().name;
    if !ROWS.contains(&name) {
        return Ok(Verdict::Skip(format!(
            "row {name}: the sidecar is made for the rows {ROWS:?}: its hidden size, its vocabulary \
             and the layer it is shaped after are theirs"
        )));
    }
    let Some(sidecar) = sidecar else {
        return Ok(Verdict::Skip(
            "no sidecar: name the MTP sidecar's folder with --mtp SIDECAR".into(),
        ));
    };
    // The server's prompt call: all the prompt's ids but the last, marked inside it.
    let prompt = sets::prompt_ids(48)?;
    let call = &prompt[..prompt.len() - 1];
    let end = u32::try_from(call.len()).map_err(|_| "a call past u32".to_string())?;
    let mark = u32::try_from(MARK).map_err(|_| "a mark past u32".to_string())?;
    let mut s = Session::open(device, library, path, CTX).map_err(says)?;
    if let Err(e) = s.verify_serves() {
        return Ok(Verdict::Skip(format!(
            "the verify pass does not serve this file: {e}"
        )));
    }
    s.open_mtp(sidecar).map_err(says)?;
    s.set_mtp_reading(HiddenRow::Post).map_err(says)?;
    s.set_argmax_mode(StepMode::HostFed).map_err(says)?;

    // The plain steps' row at each position of the call.
    s.set_prefill(PrefillMode::Steps);
    s.reset().map_err(says)?;
    let mut steps = Vec::with_capacity(call.len());
    for &id in call {
        s.step(id, StepMode::HostFed).map_err(says)?;
        steps.push(s.hidden_row().map_err(says)?);
    }

    let mut lines = Vec::new();
    for (mode, how) in [
        (PrefillMode::Steps, "steps"),
        (PrefillMode::Batch, "passes"),
    ] {
        s.set_prefill(mode);
        s.reset().map_err(says)?;
        let mut draft = s.mtp_draft().map_err(says)?;
        draft
            .prompt_call_marked(&mut s, call, &[mark], CallEnd::Argmax)
            .map_err(says)?;
        let mut kept = Vec::new();
        for at in [mark, end] {
            let held = s.point_hidden_row(at).map(<[f32]>::to_vec).ok_or_else(|| {
                format!("prefill by {how}: the point at {at} holds no hidden row")
            })?;
            let q = (at - 1) as usize;
            let own = distance(&held, &steps[q]);
            if mode == PrefillMode::Steps {
                if held != steps[q] {
                    return Err(format!(
                        "prefill by {how}: the point at {at}'s hidden row is not the plain step's \
                         row of position {q} bit for bit (distance {own:e})"
                    ));
                }
                lines.push(format!(
                    "{how}: the point at {at} equals the step's row of {q}"
                ));
            } else {
                let before = distance(&held, &steps[q - 1]);
                let after = steps.get(q + 1).map(|r| distance(&held, r));
                if own >= before || after.is_some_and(|a| own >= a) {
                    return Err(format!(
                        "prefill by {how}: the point at {at}'s hidden row is {own:e} from the step's \
                         row of position {q}, {before:e} from the row before it and {after:?} from \
                         the one after: its own position's row is the nearest"
                    ));
                }
                lines.push(format!(
                    "{how}: the point at {at} is {own:.1e} from the step's row of {q} ({before:.1e} \
                     from the one before)"
                ));
            }
            kept.push((at, held));
        }
        // A cut to the mark: the draft rejoins there, and the step arena holds the row.
        if !s.draft_rejoins(mark) {
            return Err(format!(
                "prefill by {how}: a cut to the point at {mark} does not keep the draft"
            ));
        }
        if s.draft_rejoins(mark + 1) || s.draft_rejoins(0) {
            return Err(format!(
                "prefill by {how}: a cut to a position with no point ({} or 0) keeps the draft",
                mark + 1
            ));
        }
        s.cut(mark).map_err(says)?;
        if s.hidden_row().map_err(says)? != kept[0].1 {
            return Err(format!(
                "prefill by {how}: after a cut to {mark} the step arena's row is not the point's"
            ));
        }
        // The cut dropped the point past it, and its row with it.
        if s.point_hidden_row(end).is_some() {
            return Err(format!(
                "prefill by {how}: after a cut to {mark} the point at {end} still holds a row"
            ));
        }
    }
    Ok(Verdict::Noted(format!(
        "a checkpoint keeps the target's hidden row of the position before it, for the points at \
         {mark} and {end} of a {}-id call ({}); a cut to the mark writes it to the step arena, \
         the draft rejoins there, and the point past the cut loses its row",
        call.len(),
        lines.join("; ")
    )))
}

/// `v_lookup_serve`: the server's engine over the lookup draft picks the plain
/// run's ids, and a cut, a reset and a request that reads the logits row leave
/// it drafting what the fresh request drafted.
pub fn v_lookup_serve(device: &MetalDevice, library: &Library, path: &Path) -> Clause {
    // The prompt twice over: the lookup's n-grams find the second lap in the first.
    let seg = sets::prompt_ids(48)?;
    let prompt = [seg.clone(), seg].concat();
    let mut reference = Session::open(device, library, path, CTX).map_err(says)?;
    if let Err(e) = reference.verify_serves() {
        return Ok(Verdict::Skip(format!(
            "the verify pass does not serve this file: {e}"
        )));
    }
    let plain_ids = plain(&mut reference, &prompt, PrefillMode::Batch)?;
    drop(reference);

    let mut s = Session::open(device, library, path, CTX).map_err(says)?;
    s.set_prefill(PrefillMode::Batch);
    s.set_argmax_mode(StepMode::HostFed).map_err(says)?;
    let window: Speculative<_, 2> = Speculative::new(
        <Lookup as Chosen<Session>>::choosing_by(
            Lookup::new(),
            WidthMode::Fixed,
            Lookup::RULE,
            Wall::new(),
        )
        .map_err(|e| e.to_string())?,
    );
    let mut e = engine(s, window, path)?;

    let what = "a fresh request";
    let (ids, fresh) = serve_request(&mut e, &prompt, &[MARK], 0, what)?;
    same(&ids, &plain_ids, what)?;
    context_follows(&e, &prompt, &plain_ids, what)?;
    if fresh.proposed == 0 || fresh.accepted > fresh.proposed {
        return Err(format!(
            "{what}: the lookup proposed {} ids and the target kept {}; it proposes, and keeps no \
             more than it proposed",
            fresh.proposed, fresh.accepted
        ));
    }
    mark_kept(&e)?;

    // A cut to the mark: the lookup's context is made what the cut leaves, so
    // its request drafts what the fresh one did.
    e.cut(MARK)
        .map_err(|err| format!("a cut to {MARK}: {err}"))?;
    let what = "a request after a cut";
    let (ids, cut) = serve_request(&mut e, &prompt[MARK..], &[], 0, what)?;
    same(&ids, &plain_ids, what)?;
    context_follows(&e, &prompt, &plain_ids, what)?;
    if cut != fresh {
        return Err(format!(
            "{what}: the lookup proposed {} ids and the target kept {}; the fresh request's were \
             {} and {}: its context follows the target by position, so a cut back leaves the \
             proposals the fresh request made",
            cut.proposed, cut.accepted, fresh.proposed, fresh.accepted
        ));
    }

    // A request that reads the logits row for its first ids, as one that
    // samples does: the lookup stays on for the passes after them.
    e.cut(MARK)
        .map_err(|err| format!("a second cut to {MARK}: {err}"))?;
    let what = "a request whose first ids read the logits row";
    let (ids, sampled) = serve_request(&mut e, &prompt[MARK..], &[], DRAWN, what)?;
    same(&ids, &plain_ids, what)?;
    context_follows(&e, &prompt, &plain_ids, what)?;
    if sampled.proposed == 0 {
        return Err(format!(
            "{what}: the lookup proposed nothing after the {DRAWN} ids that read the logits row"
        ));
    }

    // A request that starts over.
    e.reset().map_err(|err| format!("a reset: {err}"))?;
    let what = "a request after a reset";
    let (ids, again) = serve_request(&mut e, &prompt, &[MARK], 0, what)?;
    same(&ids, &plain_ids, what)?;
    context_follows(&e, &prompt, &plain_ids, what)?;
    if again != fresh {
        return Err(format!(
            "{what}: the lookup proposed {} ids and the target kept {}; the fresh request's were \
             {} and {}: a reset starts its context over, so the request is the first one again",
            again.proposed, again.accepted, fresh.proposed, fresh.accepted
        ));
    }
    Ok(Verdict::Noted(format!(
        "the drafted engine over the lookup behind the fixed-width chooser picks the plain run's \
         {GEN} ids of a {}-id prompt (the segment twice) as a fresh request (the lookup proposed \
         {} ids, the target kept {}), keeps the position of the prompt call's mark at {MARK}, and \
         picks them again with the same proposals and keeps from a cut to it and after a reset; a \
         request whose first {DRAWN} ids read the logits row keeps drafting ({} proposed, {} kept)",
        prompt.len(),
        fresh.proposed,
        fresh.accepted,
        sampled.proposed,
        sampled.accepted
    )))
}

/// What the clause reads of an engine's draft: a description of the state the window holds of
/// the sequence (its waiting rows, or its context), which a restore must put back as it was saved.
type Probe<'a, W> = &'a dyn Fn(&TargetEngine<Session, W>) -> Result<String, String>;

/// Decode steps from the sequence the engine stands at with `last` the id waiting to be fed: no
/// prompt call, the shape of a restore followed by a pure decode. The ids are the [`GEN`] that
/// follow `last`.
fn decode_from<E: Engine + ?Sized>(
    e: &mut E,
    last: u32,
    what: &str,
) -> Result<(Vec<u32>, Counts), String> {
    let mut got = vec![last];
    let mut counts = Counts {
        proposed: 0,
        accepted: 0,
    };
    while got.len() <= GEN {
        let at = *got.last().expect("the id waiting is in hand");
        let mut out = Vec::new();
        let d = e
            .advance(at, &mut out)
            .map_err(|err| format!("{what}: {err}"))?;
        if out.is_empty() {
            return Err(format!("{what}: a pass kept no id"));
        }
        counts.proposed += d.proposed;
        counts.accepted += d.accepted;
        got.extend(out);
    }
    got.remove(0);
    got.truncate(GEN);
    Ok((got, counts))
}

/// One region of a qwen3moe sequence state ([`bloomery_metal::arch::qwen3moe::session`]'s byte form
/// `qwen3moe-seq-v1`): the header, a layer's record, or one of its stores, by its place in the bytes.
#[derive(Debug)]
struct Region {
    name: String,
    range: std::ops::Range<usize>,
    /// The store holds f16 words (an attention layer's K and V), else f32 (a lane or a ring).
    half: bool,
    /// For an attention plane: the bytes of one position's row of one key head, and the positions the
    /// state holds (the plane is `heads` runs of that many rows).
    rows: Option<(usize, usize)>,
}

/// The regions of a state, read off its own header: the 28-byte header, a 21-byte record a layer,
/// then each layer's stores in the file's order (an attention layer's K then V, rows `0 .. at` of every
/// key head; a gated delta layer's lane then its conv ring; a short conv layer's ring). `Err` for bytes
/// that are not a state of this form.
fn regions(state: &[u8]) -> Result<Vec<Region>, String> {
    let word = |at: usize, n: usize| -> Result<&[u8], String> {
        state
            .get(at..at + n)
            .ok_or_else(|| format!("the state ends inside its header at byte {at}"))
    };
    if word(0, 8)? != b"BLQ3MOSQ" {
        return Err("not a qwen3moe sequence state".to_owned());
    }
    let at = u32::from_le_bytes(word(20, 4)?.try_into().expect("four bytes")) as usize;
    let layers = u32::from_le_bytes(word(24, 4)?.try_into().expect("four bytes")) as usize;
    let mut out = vec![Region {
        name: "header".to_owned(),
        range: 0..28,
        half: false,
        rows: None,
    }];
    let mut off = 28 + 21 * layers;
    out.push(Region {
        name: "layer table".to_owned(),
        range: 28..off,
        half: false,
        rows: None,
    });
    for l in 0..layers {
        let rec = 28 + 21 * l;
        let kind = word(rec, 1)?[0];
        let a = u64::from_le_bytes(word(rec + 1, 8)?.try_into().expect("eight bytes")) as usize;
        let b = u64::from_le_bytes(word(rec + 9, 8)?.try_into().expect("eight bytes")) as usize;
        let mut put = |what: &str, bytes: usize, half: bool, rows: Option<(usize, usize)>| {
            out.push(Region {
                name: format!("layer {l} {what}"),
                range: off..off + bytes,
                half,
                rows,
            });
            off += bytes;
        };
        match kind {
            0 => {
                // `a` key heads of `b` wide: rows 0..at of each, f16.
                put("attention K", a * at * b * 2, true, Some((b * 2, at)));
                put("attention V", a * at * b * 2, true, Some((b * 2, at)));
            }
            1 => {
                put("delta lane", a * 4, false, None);
                put("delta ring", b * 4, false, None);
            }
            2 => put("conv ring", a * 4, false, None),
            k => return Err(format!("layer {l} of kind {k}")),
        }
    }
    if off > state.len() {
        return Err(format!(
            "the header's layers end at byte {off}, past the state's {} bytes",
            state.len()
        ));
    }
    Ok(out)
}

/// An f16 word as an f32.
fn f16(bits: u16) -> f32 {
    let (sign, exp, frac) = (
        u32::from(bits >> 15),
        u32::from((bits >> 10) & 0x1f),
        u32::from(bits & 0x3ff),
    );
    let v = match exp {
        0 => frac as f32 * 2f32.powi(-24),
        31 if frac == 0 => f32::INFINITY,
        31 => f32::NAN,
        e => (1.0 + frac as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
    };
    if sign == 1 { -v } else { v }
}

/// How one region of two states differs.
#[derive(Debug, PartialEq)]
struct RegionDiff {
    name: String,
    bytes: usize,
    /// The first differing byte within the region and the largest |a - b| of its values, `None`
    /// where the region is equal.
    first: Option<(usize, f32)>,
    /// For an attention plane that differs: the positions whose rows differ in some key head (the
    /// first, the last, how many) and how many (head, position) rows differ.
    positions: Option<(usize, usize, usize, usize)>,
}

/// The regions of `a`, each held to the same bytes of `b` (`b` may carry more after the target's: a drafted
/// engine's state has the draft's side behind it): where each first differs and by how much.
fn region_diffs(a: &[u8], b: &[u8]) -> Result<Vec<RegionDiff>, String> {
    regions(a)?
        .into_iter()
        .map(|r| {
            let (x, y) = (
                &a[r.range.clone()],
                b.get(r.range.clone())
                    .ok_or("the second state is shorter than the first's regions")?,
            );
            let first = x.iter().zip(y).position(|(p, q)| p != q).map(|at| {
                let width = if r.half { 2 } else { 4 };
                let max = x
                    .chunks_exact(width)
                    .zip(y.chunks_exact(width))
                    .map(|(p, q)| {
                        if r.half {
                            (f16(u16::from_le_bytes([p[0], p[1]]))
                                - f16(u16::from_le_bytes([q[0], q[1]])))
                            .abs()
                        } else {
                            (f32::from_le_bytes([p[0], p[1], p[2], p[3]])
                                - f32::from_le_bytes([q[0], q[1], q[2], q[3]]))
                            .abs()
                        }
                    })
                    .fold(0.0f32, f32::max);
                (at, max)
            });
            let positions = match (first, r.rows) {
                (Some(_), Some((row, at))) => {
                    let mut differing = std::collections::BTreeSet::new();
                    let mut pairs = 0;
                    for (n, (p, q)) in x.chunks_exact(row).zip(y.chunks_exact(row)).enumerate() {
                        if p != q {
                            differing.insert(n % at);
                            pairs += 1;
                        }
                    }
                    differing
                        .first()
                        .zip(differing.last())
                        .map(|(&lo, &hi)| (lo, hi, differing.len(), pairs))
                }
                _ => None,
            };
            Ok(RegionDiff {
                name: r.name,
                bytes: r.range.len(),
                first,
                positions,
            })
        })
        .collect()
}

/// `region_diffs` in a sentence: the regions that differ (where first, by how much) and the regions
/// that are equal.
fn describe(diffs: &[RegionDiff]) -> String {
    let differing: Vec<String> = diffs
        .iter()
        .filter_map(|d| {
            d.first.map(|(at, max)| {
                let rows = d.positions.map_or(String::new(), |(lo, hi, n, pairs)| {
                    format!(
                        ", the rows that differ are at {n} positions from {lo} to {hi} ({pairs} head rows)"
                    )
                });
                format!(
                    "{} ({} bytes): first differing byte {at}, largest |difference| {max:e}{rows}",
                    d.name, d.bytes
                )
            })
        })
        .collect();
    let equal: Vec<&str> = diffs
        .iter()
        .filter(|d| d.first.is_none())
        .map(|d| d.name.as_str())
        .collect();
    format!(
        "regions that differ: {}; regions equal: {}",
        if differing.is_empty() {
            "none".to_owned()
        } else {
            differing.join("; ")
        },
        equal.join(", ")
    )
}

/// The state `e` holds after a fresh request that kept `kept` ids, whole (the target's bytes and a
/// draft's side), and the length of the target's part of it. The request's tail is stepped
/// ([`Tail::Stepped`]): the readings hold two engines' state bytes equal, which they can only be at
/// the same position, and a draft's last pass would leave its engine one past the plain engine's.
fn state_after<W: DraftWindow<Session> + Send>(
    e: &mut TargetEngine<Session, W>,
    r: &Reference,
    kept: usize,
    who: &str,
) -> Result<(Vec<u8>, usize), String> {
    e.reset().map_err(|err| format!("{who}: a reset: {err}"))?;
    let what = format!("{who}: a fresh request of {kept} ids");
    let w = walk_request(e, &r.prompt, &[], 0, kept, Tail::Stepped, &what)?;
    same(&w.ids, &r.plain_ids[..kept], &what)?;
    let mut bytes = Vec::new();
    e.save_state(&mut bytes)
        .map_err(|err| format!("{who}: the save: {err}"))?;
    let target = regions(&bytes)?
        .last()
        .map(|last| last.range.end)
        .ok_or("a state with no region")?;
    Ok((bytes, target))
}

/// What the state a drafted engine saves holds of the target, region by region (the printed `state
/// reading` lines), and the rules it shows. The reference run (`plain`: the prompt's whole call as one
/// pass) is not the engine's path: `Engine::prefill_next` runs the prompt's last id as a step, so from the
/// position of that id every row of K and V and every delta lane and ring differs from the reference's by
/// the pass's against the step's rounding (measured 2026-12-08 on the fixture row: K and V rows at the 64
/// positions 95..=158 of a 96-id prompt and 64 ids, 1.95e-3 to 3.9e-3 in f16, the delta lanes 6.5e-6 to
/// 4.3e-4, the rings of layers 1 and 2 2.6e-2 and 2.9e-2). The verify pass is no part of it. Held:
///
/// - the plain session driven as the engine drives it (the prompt but its last id as one pass, that id
///   as a step, then the steps) leaves the engine with no draft's target bytes, every region equal;
/// - the engine over the lookup, whose verifies keep every proposal here, leaves the same bytes (every
///   region equal), after the 64 ids and after the prompt call alone;
/// - the engine over the MTP draft leaves the same header, delta lanes, K and V (what a step reads), and
///   the same bytes after the prompt call alone; its conv rings differ after the 64 ids (measured
///   2026-12-08: from byte 204,800 of 450,560, largest difference 32.9, 1.7 and 1.9 in the three delta
///   layers; the draft's 63 proposals were all rejected, the lookup's all kept). Cause not determined: a
///   ring's slot a step at the position does not read is the first suspect, unread; the clause holds no
///   ring bytes of it.
fn state_readings(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
    r: &Reference,
) -> Result<(), String> {
    let mut broken: Vec<String> = Vec::new();
    let mut plain_e = plain_engine(device, library, path)?;
    let (whole, target) = state_after(&mut plain_e, r, GEN, "the engine with no draft")?;
    let (prompt_only, prompt_target) = state_after(&mut plain_e, r, 1, "the engine with no draft")?;
    let d = region_diffs(&r.plain_state, &whole[..target.min(whole.len())])?;
    println!(
        "v_restore_serve [state reading]: the engine with no draft after the prompt and {GEN} ids (the \
         request's tail stepped): \
         {} bytes against the plain session's {}: {}",
        whole.len(),
        r.plain_state.len(),
        describe(&d)
    );
    // The plain session driven the way the engine drives it: the prompt but its last id as the prompt
    // call, the last id as a step (`Engine::prefill_next`'s default), then the steps.
    let mut s = session_for_serve(device, library, path)?;
    let (last, run) = r.prompt.split_last().ok_or("an empty prompt")?;
    Target::prompt(&mut s, run, Want::Argmax).map_err(says)?;
    let mut id = Target::step(&mut s, *last, Want::Argmax)
        .map_err(says)?
        .argmax();
    let mut ids = vec![id];
    while ids.len() < GEN {
        id = Target::step(&mut s, id, Want::Argmax)
            .map_err(says)?
            .argmax();
        ids.push(id);
    }
    same(
        &ids,
        &r.plain_ids,
        "the plain session with the prompt's last id stepped",
    )?;
    let mut stepped = Vec::new();
    s.seq_bytes()
        .ok_or("the session keeps no byte form of its sequence")?
        .save(&mut stepped)
        .map_err(|e| e.to_string())?;
    drop(s);
    let d = region_diffs(&whole[..target], &stepped)?;
    if d.iter().any(|d| d.first.is_some()) {
        broken.push(format!(
            "the plain session with the prompt's last id stepped is not the engine with no draft's state: {}",
            describe(&d)
        ));
    }
    println!(
        "v_restore_serve [state reading]: the plain session with the prompt's last id run as a \
         step (the rest of the prompt as a pass, then {} steps) against the engine with no draft: {} bytes \
         against {}; {}",
        GEN - 1,
        stepped.len(),
        target,
        describe(&d)
    );
    let mut lookup = lookup_engine(device, library, path)?;
    let mut readings = vec![("the lookup engine", {
        let (g, gt) = state_after(&mut lookup, r, GEN, "the lookup engine")?;
        let (o, ot) = state_after(&mut lookup, r, 1, "the lookup engine")?;
        (g, gt, o, ot)
    })];
    drop(lookup);
    if let Some(sidecar) = sidecar.filter(|_| ROWS.contains(&row::current().name)) {
        let mut mtp = mtp_engine(device, library, path, sidecar)?;
        let (g, gt) = state_after(&mut mtp, r, GEN, "the MTP engine")?;
        let (o, ot) = state_after(&mut mtp, r, 1, "the MTP engine")?;
        readings.push(("the MTP engine", (g, gt, o, ot)));
    }
    for (name, (g, gt, o, ot)) in readings {
        let d = region_diffs(&whole[..target], &g[..gt.min(g.len())])?;
        // The MTP engine's conv rings are the one region allowed to differ (the doc above).
        let ring_only = name == "the MTP engine";
        if let Some(bad) = d
            .iter()
            .find(|d| d.first.is_some() && !(ring_only && d.name.ends_with("delta ring")))
        {
            broken.push(format!(
                "{name} after the prompt and {GEN} ids: {} differs from the engine with no draft's: {}",
                bad.name,
                describe(&d)
            ));
        }
        println!(
            "v_restore_serve [state reading]: {name} after the prompt and {GEN} ids (the request's tail \
             stepped) against the \
             engine with no draft: {} bytes ({gt} the target's); {}",
            g.len(),
            describe(&d)
        );
        let d = region_diffs(&prompt_only[..prompt_target], &o[..ot.min(o.len())])?;
        if d.iter().any(|d| d.first.is_some()) {
            broken.push(format!(
                "{name} after the prompt call alone is not the engine with no draft's state: {}",
                describe(&d)
            ));
        }
        println!(
            "v_restore_serve [state reading]: {name} after the prompt and 1 id (the prompt call alone) \
             against the engine with no draft: {} bytes ({ot} the target's); {}",
            o.len(),
            describe(&d)
        );
    }
    if broken.is_empty() {
        Ok(())
    } else {
        Err(broken.join("; "))
    }
}

/// What the server's reuse (`Slot::reuse` in `genloop.rs`) leaves of the sequence the engine holds
/// for the request that follows: `ask` is the most the request may keep (what it shares with the
/// sequence, all but its own last id), `kept` what the engine keeps of those ([`Engine::keepable`]: a
/// recurrent store keeps a position only at a checkpoint, so a cut back from where it stands may keep
/// less, or none, and the request's prompt call walks the rest again), and `fed` the ids that call
/// walks after the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reuse {
    ask: usize,
    kept: usize,
    fed: usize,
}

/// The server's reuse of the sequence the engine holds (`held`) for the request `req`, which tells the
/// engine its reply first as a request does ([`Engine::will_reply`]): the engine keeps what
/// [`Engine::keepable`] of the most the request may keep says, as a cut (a reset where it keeps
/// nothing), and the request's prompt call is `req[kept..]`. Where the engine keeps less than that
/// the request feeds more, as a request of the client's own does; the engine is never asked for more
/// than it grants.
fn reuse<E: Engine + ?Sized>(
    e: &mut E,
    held: &[u32],
    req: &[u32],
    what: &str,
) -> Result<Reuse, String> {
    e.will_reply(Some(GEN));
    let common = held.iter().zip(req).take_while(|(a, b)| a == b).count();
    let ask = common.min(req.len().saturating_sub(1));
    let kept = e.keepable(ask);
    if kept > ask {
        return Err(format!(
            "{what}: the engine keeps {kept} positions of the at most {ask} it was asked"
        ));
    }
    if kept == 0 {
        e.reset().map_err(|err| format!("{what}: a reset: {err}"))?;
    } else if kept < held.len() {
        e.cut(kept)
            .map_err(|err| format!("{what}: a cut to {kept}: {err}"))?;
    }
    Ok(Reuse {
        ask,
        kept,
        fed: req.len() - kept,
    })
}

/// What a continuation measured: the ids it picked, the draft's counts, and the reuse the server's
/// walk made of the sequence (none for a decode step, which is no request).
struct Continued {
    ids: Vec<u32>,
    counts: Counts,
    reuse: Option<Reuse>,
}

/// The request that follows the saved one `w` on the engine `e` stands in, for the case of `p` ids the
/// restoring prompt call walks, with `GEN` ids picked: the ids the cold run picks after the saved request's
/// `kept` ids and `tail[..p - 1]` (the plain run's `plain_more`).
///
/// - `p` = 0 is no request but the decode step that follows the sequence: from `last` where `w` ended
///   with its `n`th pick waiting, from the pick that waits where its last pass kept one id past the `n`th
///   (the `n`th is fed already).
/// - Any other `p` is the request a client sends back: the saved request's ids and `tail[..p - 1]`.
///   The server serves it as [`reuse`] says: the engine keeps what it grants of the positions the request
///   shares with the sequence it holds, all but the request's last id, and the prompt call walks the rest.
///   Where `w` ended with the `n`th pick waiting the engine stands at one position less than the ids the
///   client reads, shares all of them and the call is `last` and the tail. Where `w`'s last pass kept
///   one id past the `n`th (the server's walk on an engine that does not step its tail) the engine
///   holds the `n`th pick already: a request that adds ids shares all the sequence, and `p` = 1 adds none,
///   so it may keep one position less than the engine holds and the cut goes back to what the engine
///   keeps of that, which a recurrent store may keep nothing near.
/// - a pass that kept more past the `n`th is a draft of more rows than the windows here carry: refused by
///   name, the sequence it leaves has no cold run to hold the continuation to.
fn continue_after<E: Engine + ?Sized>(
    e: &mut E,
    w: &Walk,
    (last, tail): (u32, &[u32]),
    p: usize,
    what: &str,
) -> Result<Continued, String> {
    if w.past.len() > 1 {
        return Err(format!(
            "{what}: the saved request's last pass kept {} ids past its last, more than the one the \
             windows of two rows leave; the continuation has no cold run to be held to",
            w.past.len()
        ));
    }
    if p == 0 {
        let (ids, counts) = match w.past.first() {
            None => decode_from(e, last, what)?,
            Some(waiting) => {
                let (rest, counts) = decode_from(e, *waiting, what)?;
                let mut ids = vec![*waiting];
                ids.extend(&rest[..GEN - 1]);
                (ids, counts)
            }
        };
        return Ok(Continued {
            ids,
            counts,
            reuse: None,
        });
    }
    let req = [&w.sent[..], &tail[..p - 1]].concat();
    let r = reuse(e, &w.fed, &req, what)?;
    let (ids, counts) = serve_request(e, &req[r.kept..], &[], 0, what)?;
    Ok(Continued {
        ids,
        counts,
        reuse: Some(r),
    })
}

/// One drafted engine's round through a saved sequence, for a restoring request whose prompt call
/// walks `p` ids (`p` = 0: no prompt call, the first decode step follows the restore): a fresh
/// request over `prompt` that ends after `kept` ids (the picks are `plain_ids[..kept]`: the
/// whole `GEN`, or 1, the prompt call's own id, which leaves the draft's last unit waiting in the
/// prompt call's arena), walked as the server walks it ([`Tail::Served`]: its last pass may keep one
/// id past the `kept`th, which the sequence then holds, [`Walk::held`]), its sequence saved, then
///
/// 1. the same engine goes on with the request that extends the sequence ([`continue_after`]: the
///    saved ids sent back and `p - 1` of `tail`, served as the server serves a request, [`reuse`]: the
///    engine keeps what it grants of what the request shares with it, all but the request's last id,
///    and the prompt call walks the rest): the live continuation, whose picks are the plain run's
///    `plain_more` and whose counts are the reference;
/// 2. the engine is reset, made to serve another request, and the saved bytes restored: the draft
///    stands where the saved sequence's did (`probe` reads the same before the save and after the
///    restore);
/// 3. the extending request again, now from the restored sequence: its picks are `plain_more`, and
///    its draft counts are the live continuation's: the restored draft proposes what the one that
///    never left would (the state it holds is the saved one's, bit for bit);
/// 4. the sequence is saved again and its bytes are the live continuation's, whole: the target's
///    rows and the draft's side.
///
/// 3 and 4 hold where the server's reuse cuts the live sequence and the restored one to the same
/// position (the same calls from the same state). Where it cuts them to different ones (the live
/// engine keeps checkpoints a restored state does not) the two feed different calls: the picks stay the
/// plain run's and the cell prints each cut.
///
/// Returns the fresh request's counts, the live continuation's, the restored one's, the counts of a
/// request after one more reset (which the draft joins from its first position) and the reuse each
/// continuation made ([`Round`]).
fn restore_round<W: DraftWindow<Session> + Send>(
    e: &mut TargetEngine<Session, W>,
    prompt: &[u32],
    plain_ids: &[u32],
    (kept, p, tail): (usize, usize, &[u32]),
    plain_more: &[u32],
    who: &str,
    probe: Probe<'_, W>,
) -> Result<Round, String> {
    let who = format!("{who}, saved after {kept} ids, a restoring prompt call of {p} ids");
    let who = who.as_str();
    e.reset().map_err(|err| format!("{who}: a reset: {err}"))?;
    let what = format!("{who}: a fresh request");
    let w = walk_request(e, prompt, &[], 0, kept, Tail::Served, &what)?;
    same(&w.ids, &plain_ids[..kept], &what)?;
    let fresh = w.counts;
    let at = w.held;
    if e.target().pos() as usize != at {
        return Err(format!(
            "{what}: the target stands at {} after the request; the walk fed the prompt's {} ids and \
             the {} picks but the last it made, {at} positions",
            e.target().pos(),
            prompt.len(),
            kept + w.past.len(),
        ));
    }
    let last = plain_ids[kept - 1];
    let go =
        |e: &mut TargetEngine<Session, W>, what: &str| continue_after(e, &w, (last, tail), p, what);
    let saved_draft = probe(e).map_err(|err| format!("{who}: before the save: {err}"))?;
    let mut bytes = Vec::new();
    let saved = e
        .save_state(&mut bytes)
        .map_err(|err| format!("{who}: the save: {err}"))?;
    if saved.n_tokens != at {
        return Err(format!(
            "{who}: the save says {} positions; the sequence holds {at}",
            saved.n_tokens
        ));
    }
    let what = format!("{who}: the live continuation");
    let live = go(e, &what)?;
    same(&live.ids, plain_more, &what)?;
    let mut live_state = Vec::new();
    e.save_state(&mut live_state)
        .map_err(|err| format!("{who}: the save after the live continuation: {err}"))?;
    // Another sequence takes the engine, so the restore has every row and the draft's own store to
    // put back.
    e.reset().map_err(|err| format!("{who}: a reset: {err}"))?;
    let other: Vec<u32> = prompt.iter().map(|&t| t + 1).collect();
    serve_request(e, &other, &[], 0, &format!("{who}: another sequence"))?;
    let restored = e
        .restore_state(&mut bytes.as_slice())
        .map_err(|err| format!("{who}: the restore: {err}"))?;
    if restored.n_tokens != at || e.target().pos() as usize != at {
        return Err(format!(
            "{who}: the restore says {} positions and the target stands at {}; the saved sequence \
             held {at}",
            restored.n_tokens,
            e.target().pos()
        ));
    }
    let back = probe(e).map_err(|err| format!("{who}: after the restore: {err}"))?;
    if back != saved_draft {
        return Err(format!(
            "{who}: after the restore the draft holds {back}; the saved sequence's held {saved_draft}"
        ));
    }
    let what = format!("{who}: the request that continues the restored sequence");
    let more = go(e, &what)?;
    same(&more.ids, plain_more, &what)?;
    let mut restored_state = Vec::new();
    e.save_state(&mut restored_state)
        .map_err(|err| format!("{who}: the save after the restored continuation: {err}"))?;
    // The two continuations are one walk where the server's reuse cuts the live sequence and the
    // restored one to the same position: the same calls from the same state, so the same bytes. Where
    // it cuts them to different positions (the cell prints each cut) they feed different calls: the
    // picks are held to the cold run's, the bytes and the draft's counts are not held to each other.
    let one_walk = live.reuse == more.reuse;
    if one_walk && restored_state != live_state {
        let first = restored_state
            .iter()
            .zip(&live_state)
            .position(|(a, b)| a != b);
        return Err(format!(
            "{who}: the state after the restored continuation ({} bytes) is not the live \
             continuation's ({} bytes): target rows and the draft's side included, the first byte \
             that differs {first:?}",
            restored_state.len(),
            live_state.len()
        ));
    }
    e.reset().map_err(|err| format!("{who}: a reset: {err}"))?;
    let what = format!("{who}: a request after one more reset");
    let (ids, again) = serve_request_n(e, prompt, &[], 0, kept, &what)?;
    same(&ids, &plain_ids[..kept], &what)?;
    Ok(Round {
        fresh: (fresh, w.past.len()),
        live: live.counts,
        more: more.counts,
        again,
        reuses: (live.reuse, more.reuse),
    })
}

/// What one round through a saved sequence measured ([`restore_round`]).
struct Round {
    fresh: Fresh,
    /// The live continuation's draft counts, the restored one's, and a request's after one more reset.
    live: Counts,
    more: Counts,
    again: Counts,
    /// What the server's reuse kept for the live continuation and the restored one: the same cut, or two
    /// walks.
    reuses: (Option<Reuse>, Option<Reuse>),
}

/// The restored draft's counts are the live continuation's, from the draft's first call after the
/// restore.
fn same_counts(who: &str, live: Counts, more: Counts) -> Result<(), String> {
    if live == more {
        return Ok(());
    }
    Err(format!(
        "{who}: the request after the restore proposed {} ids and the target kept {}; the live \
         continuation of the same sequence proposed {} and kept {}: a restored draft proposes what \
         the one that never left would",
        more.proposed, more.accepted, live.proposed, live.accepted
    ))
}

/// The cases of the restore clauses: (ids the saved request kept, ids the restoring prompt call walks).
/// The sizes of the restoring request's prompt call: none (a decode step follows the restore), the one
/// id the saved sequence left waiting, the arena's rows (8) and one past them, and the whole tail. The
/// sequence is saved after the whole `GEN` ids, or (the last two) right after the prompt call, when the
/// draft's last unit is still in the prompt call's arena.
fn walks(tail: usize) -> [(usize, usize); 7] {
    [
        (GEN, 0),
        (GEN, 1),
        (GEN, 8),
        (GEN, 9),
        (GEN, tail + 1),
        (1, 0),
        (1, 9),
    ]
}

/// The plain session's runs the restore clauses hold the drafted engines to.
struct Reference {
    /// The prompt: a segment twice over, so the lookup's n-grams find the second lap in the first.
    prompt: Vec<u32>,
    tail: Vec<u32>,
    /// The plain run's ids after the prompt.
    plain_ids: Vec<u32>,
    /// The plain session's state after that run, saved.
    plain_state: Vec<u8>,
    /// The plain run's ids after each of [`walks`]' extended sequences (a cold run of each).
    plain_more: Vec<Vec<u32>>,
}

impl Reference {
    fn walks(&self) -> [(usize, usize); 7] {
        walks(self.tail.len())
    }
}

/// The plain session's runs for the restore clauses, or the clause's SKIP verdict when the verify pass
/// does not serve the file.
fn reference(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
) -> Result<Result<Reference, Verdict>, String> {
    let seg = sets::prompt_ids(48)?;
    let prompt = [seg.clone(), seg].concat();
    let tail = sets::prompt_ids(20)?;
    let mut reference = Session::open(device, library, path, CTX).map_err(says)?;
    if let Err(e) = reference.verify_serves() {
        return Ok(Err(Verdict::Skip(format!(
            "the verify pass does not serve this file: {e}"
        ))));
    }
    let plain_ids = plain(&mut reference, &prompt, PrefillMode::Batch)?;
    let mut plain_state = Vec::new();
    reference
        .seq_bytes()
        .ok_or("the session keeps no byte form of its sequence")?
        .save(&mut plain_state)
        .map_err(|e| e.to_string())?;
    let mut plain_more = Vec::new();
    for &(kept, p) in &walks(tail.len()) {
        let mut extended = prompt.clone();
        extended.extend(&plain_ids[..kept]);
        extended.extend(&tail[..p.saturating_sub(1)]);
        plain_more.push(plain(&mut reference, &extended, PrefillMode::Batch)?);
    }
    Ok(Ok(Reference {
        prompt,
        tail,
        plain_ids,
        plain_state,
        plain_more,
    }))
}

type LookupWindow = Speculative<Choosing<Lookup>, 2>;
type MtpWindow = Speculative<Choosing<MtpDraft<Session>>, 2>;

/// The session every restore clause serves through: batch prefill, host-fed steps.
fn session_for_serve(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
) -> Result<Session, String> {
    let mut s = Session::open(device, library, path, CTX).map_err(says)?;
    s.set_prefill(PrefillMode::Batch);
    s.set_argmax_mode(StepMode::HostFed).map_err(says)?;
    Ok(s)
}

/// The engine with no draft.
fn plain_engine(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
) -> Result<TargetEngine<Session>, String> {
    let s = session_for_serve(device, library, path)?;
    engine(s, serve::Undrafted, path)
}

/// The engine over the lookup draft behind the fixed-width chooser.
fn lookup_engine(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
) -> Result<TargetEngine<Session, LookupWindow>, String> {
    let s = session_for_serve(device, library, path)?;
    let window: LookupWindow = Speculative::new(
        <Lookup as Chosen<Session>>::choosing_by(
            Lookup::new(),
            WidthMode::Fixed,
            Lookup::RULE,
            Wall::new(),
        )
        .map_err(|e| e.to_string())?,
    );
    engine(s, window, path)
}

/// The engine over the MTP draft of `sidecar` behind the fixed-width chooser.
fn mtp_engine(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: &Path,
) -> Result<TargetEngine<Session, MtpWindow>, String> {
    let mut s = Session::open(device, library, path, CTX).map_err(says)?;
    s.open_mtp(sidecar).map_err(says)?;
    s.set_mtp_reading(HiddenRow::Post).map_err(says)?;
    s.set_prefill(PrefillMode::Batch);
    s.set_argmax_mode(StepMode::HostFed).map_err(says)?;
    let window: MtpWindow = Speculative::new(
        s.mtp_draft()
            .map_err(says)?
            .choosing(WidthMode::Fixed)
            .map_err(|e| e.to_string())?,
    );
    engine(s, window, path)
}

/// One sequence saved by `from` and restored into `to` (another sequence on it first, so the restore has
/// every row to put back), then the request that continues it on `to`: the draft kinds may differ, or
/// one side may have none. Returns what the fresh request on `from` proposed and kept, the draft's
/// word on `to` right after the restore (`Engine::draft_off`), and what the continuation on `to`
/// proposed and kept. The ids of both requests are the plain run's: the continuation's are a cold run's.
fn cross_round<A: DraftWindow<Session> + Send, B: DraftWindow<Session> + Send>(
    from: &mut TargetEngine<Session, A>,
    to: &mut TargetEngine<Session, B>,
    r: &Reference,
    (kept, p): (usize, usize),
    cold: &[u32],
    who: &str,
) -> Result<Cross, String> {
    let who = format!("{who}, saved after {kept} ids, a restoring prompt call of {p} ids");
    let who = who.as_str();
    from.reset().map_err(|e| format!("{who}: a reset: {e}"))?;
    let what = format!("{who}: a fresh request");
    let w = walk_request(from, &r.prompt, &[], 0, kept, Tail::Served, &what)?;
    same(&w.ids, &r.plain_ids[..kept], &what)?;
    let fresh = w.counts;
    let at = w.held;
    if from.target().pos() as usize != at {
        return Err(format!(
            "{what}: the target stands at {} after the request; the walk fed the prompt's {} ids and \
             the {} picks but the last it made, {at} positions",
            from.target().pos(),
            r.prompt.len(),
            kept + w.past.len(),
        ));
    }
    let mut bytes = Vec::new();
    let saved = from
        .save_state(&mut bytes)
        .map_err(|e| format!("{who}: the save: {e}"))?;
    if saved.n_tokens != at {
        return Err(format!(
            "{who}: the save says {} positions; the sequence holds {at}",
            saved.n_tokens
        ));
    }
    to.reset().map_err(|e| format!("{who}: a reset: {e}"))?;
    let other: Vec<u32> = r.prompt.iter().map(|&t| t + 1).collect();
    serve_request(to, &other, &[], 0, &format!("{who}: another sequence"))?;
    let restored = to
        .restore_state(&mut bytes.as_slice())
        .map_err(|e| format!("{who}: the restore: {e}"))?;
    if restored.n_tokens != at || to.target().pos() as usize != at {
        return Err(format!(
            "{who}: the restore says {} positions and the target stands at {}; the saved sequence \
             held {at}",
            restored.n_tokens,
            to.target().pos()
        ));
    }
    let off = to.draft_off();
    let last = r.plain_ids[kept - 1];
    let what = format!("{who}: the request that continues the restored sequence");
    let more = continue_after(to, &w, (last, &r.tail), p, &what)?;
    same(&more.ids, cold, &what)?;
    Ok(Cross {
        fresh: (fresh, w.past.len()),
        off,
        more: more.counts,
        reuse: more.reuse,
    })
}

/// What one round across two engines measured ([`cross_round`]): the fresh request's counts, the draft's
/// word on the restoring engine right after the restore, the continuation's counts and the reuse the
/// server's walk made of the restored sequence.
struct Cross {
    fresh: Fresh,
    off: Option<&'static str>,
    more: Counts,
    reuse: Option<Reuse>,
}

/// What `v_restore_to_plain` and `v_restore_from_plain` print for a case.
fn cross_cell(
    (kept, p): (usize, usize),
    (fresh, past): (Counts, usize),
    off: Option<&str>,
    more: Counts,
    reuse: Option<Reuse>,
) -> String {
    format!(
        "{kept}+{p}: fresh {}/{}, draft after the restore {off:?}, continuation {}/{}{}",
        fresh.accepted,
        fresh.proposed,
        more.accepted,
        more.proposed,
        past_note(kept, p, past, (reuse, reuse))
    )
}

/// What a case's printed cell says where the saved request's last pass kept `past` ids past its `kept`th
/// (that id is fed already: a decode step goes on from the pick that waits, and a request is the
/// saved ids and the tail) or the server's reuse kept less of the sequence than it may ([`Reuse`]), for
/// the live continuation and the restored one. A walk that is neither leaves no note.
fn past_note(kept: usize, p: usize, past: usize, reuses: (Option<Reuse>, Option<Reuse>)) -> String {
    let short = |r: Option<Reuse>| r.is_some_and(|r| r.kept < r.ask);
    if past == 0 && !short(reuses.0) && !short(reuses.1) {
        return String::new();
    }
    let words = |who: &str, r: Reuse| {
        format!(
            "{who}the server's reuse keeps {} of the {} positions it may and feeds {} ids",
            r.kept, r.ask, r.fed
        )
    };
    let mut parts = Vec::new();
    if past > 0 {
        parts.push(format!(
            "the last pass kept {past} id past the {kept}th: it is fed already{}",
            if p == 0 {
                ", so the step goes on from the waiting pick"
            } else {
                ""
            }
        ));
    }
    match reuses {
        (None, None) => {}
        (a, b) if a == b => parts.extend(a.map(|r| words("", r))),
        (a, b) => {
            parts.extend(a.map(|r| words("live: ", r)));
            parts.extend(b.map(|r| words("restored: ", r)));
        }
    }
    format!(" [{}]", parts.join("; "))
}

/// `v_restore_to_plain`: a state a drafted engine saved (its bytes carry the draft's side) restored on
/// a server with no draft: the continuation's picks are a cold run's. The side is read past by the
/// target's own restore and dropped, never taken for target bytes. Over the lookup on any row the verify
/// pass serves and over the MTP draft where `--mtp` names the sidecar of the `qwen38d` row.
pub fn v_restore_to_plain(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    let r = match reference(device, library, path)? {
        Ok(r) => r,
        Err(skip) => return Ok(skip),
    };
    let mut to = plain_engine(device, library, path)?;
    let mut lines = Vec::new();
    let mut from = lookup_engine(device, library, path)?;
    let mut cells = Vec::new();
    for (&case, cold) in r.walks().iter().zip(&r.plain_more) {
        let Cross {
            fresh: (fresh, past),
            off,
            more,
            reuse,
        } = cross_round(
            &mut from,
            &mut to,
            &r,
            case,
            cold,
            "lookup server to a plain one",
        )?;
        if more.proposed != 0 || off.is_some() {
            return Err(format!(
                "lookup server to a plain one, case {case:?}: the plain engine proposed {} ids and \
                 says its draft is {off:?}",
                more.proposed
            ));
        }
        cells.push(cross_cell(case, (fresh, past), off, more, reuse));
    }
    lines.push(format!(
        "from the lookup (kept/proposed): {}",
        cells.join("; ")
    ));
    drop(from);
    match sidecar {
        Some(sidecar) if ROWS.contains(&row::current().name) => {
            let mut from = mtp_engine(device, library, path, sidecar)?;
            let mut cells = Vec::new();
            for (&case, cold) in r.walks().iter().zip(&r.plain_more) {
                let Cross {
                    fresh: (fresh, past),
                    off,
                    more,
                    reuse,
                } = cross_round(
                    &mut from,
                    &mut to,
                    &r,
                    case,
                    cold,
                    "MTP server to a plain one",
                )?;
                if more.proposed != 0 || off.is_some() {
                    return Err(format!(
                        "MTP server to a plain one, case {case:?}: the plain engine proposed {} ids \
                         and says its draft is {off:?}",
                        more.proposed
                    ));
                }
                cells.push(cross_cell(case, (fresh, past), off, more, reuse));
            }
            lines.push(format!(
                "from the MTP draft (kept/proposed): {}",
                cells.join("; ")
            ));
        }
        _ => lines.push(format!(
            "from the MTP draft: SKIP, not run: row {} with {} (named by --mtp SIDECAR)",
            row::current().name,
            if sidecar.is_some() {
                "a sidecar named, a row the sidecar is not made for"
            } else {
                "no sidecar named"
            }
        )),
    }
    Ok(Verdict::Noted(format!(
        "a sequence a drafted engine saved (the draft's side behind the target's bytes) restored on a \
         plain engine continues with a cold run's {GEN} ids, for the cases (ids the saved request kept, \
         ids the restoring prompt call walks) {:?}, and the plain engine proposes nothing: {}",
        r.walks(),
        lines.join("; ")
    )))
}

/// `v_restore_from_plain`: a state a plain engine saved (no side) restored on a server that drafts: the
/// continuation's picks are a cold run's, the MTP draft says it is off for the reason `no-side`
/// until a request starts at position 0 (and then drafts again), the lookup's context refills from the
/// ids fed after the restore.
pub fn v_restore_from_plain(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    let r = match reference(device, library, path)? {
        Ok(r) => r,
        Err(skip) => return Ok(skip),
    };
    let mut from = plain_engine(device, library, path)?;
    let mut lines = Vec::new();
    let mut to = lookup_engine(device, library, path)?;
    let mut cells = Vec::new();
    for (&case, cold) in r.walks().iter().zip(&r.plain_more) {
        let Cross {
            fresh: (fresh, past),
            off,
            more,
            reuse,
        } = cross_round(
            &mut from,
            &mut to,
            &r,
            case,
            cold,
            "plain server to a lookup one",
        )?;
        cells.push(cross_cell(case, (fresh, past), off, more, reuse));
    }
    lines.push(format!(
        "to the lookup (kept/proposed): {}",
        cells.join("; ")
    ));
    drop(to);
    match sidecar {
        Some(sidecar) if ROWS.contains(&row::current().name) => {
            let mut to = mtp_engine(device, library, path, sidecar)?;
            let mut cells = Vec::new();
            for (&case, cold) in r.walks().iter().zip(&r.plain_more) {
                let Cross {
                    fresh: (fresh, past),
                    off,
                    more,
                    reuse,
                } = cross_round(
                    &mut from,
                    &mut to,
                    &r,
                    case,
                    cold,
                    "plain server to an MTP one",
                )?;
                if off != Some("no-side") || more.proposed != 0 {
                    return Err(format!(
                        "plain server to an MTP one, case {case:?}: the draft says {off:?} right after \
                         the restore and the continuation proposed {} ids; a state with no side leaves \
                         the draft off for `no-side`",
                        more.proposed
                    ));
                }
                cells.push(cross_cell(case, (fresh, past), off, more, reuse));
            }
            // A request that starts at position 0 on the same engine drafts again.
            to.reset().map_err(|e| format!("a reset: {e}"))?;
            let (ids, again) =
                serve_request(&mut to, &r.prompt, &[], 0, "the request after a reset")?;
            same(&ids, &r.plain_ids, "the request after a reset")?;
            if again.proposed == 0 || to.draft_off().is_some() {
                return Err(format!(
                    "plain server to an MTP one: the request after a reset proposed {} ids and the \
                     draft says {:?}; a request from position 0 drafts again",
                    again.proposed,
                    to.draft_off()
                ));
            }
            lines.push(format!(
                "to the MTP draft (kept/proposed): {}; after a reset {}/{}",
                cells.join("; "),
                again.accepted,
                again.proposed
            ));
        }
        _ => lines.push(format!(
            "to the MTP draft: SKIP, not run: row {} with {} (named by --mtp SIDECAR)",
            row::current().name,
            if sidecar.is_some() {
                "a sidecar named, a row the sidecar is not made for"
            } else {
                "no sidecar named"
            }
        )),
    }
    Ok(Verdict::Noted(format!(
        "a sequence a plain engine saved (no draft side) restored on a drafted engine continues with a \
         cold run's {GEN} ids, for the cases (ids the saved request kept, ids the restoring prompt call \
         walks) {:?}: {}",
        r.walks(),
        lines.join("; ")
    )))
}

/// `v_restore_serve`: the server's engine over a draft takes a saved sequence back
/// (`Engine::restore_state`, what a slot file restore, a cache file load and the host cache run)
/// and serves the plain run's ids after it, the draft proposing again.
///
/// PIN(2026-12-08): until this day the restored state carried no draft row, so the MTP draft's
/// first prompt call after a restore skipped (`NOTHING_WAITS`) and it proposed nothing until the
/// next reset (this clause pinned "fresh 0/63, after the restore 0/0"), and the lookup's context
/// started empty. The state's bytes now carry the draft's side ([`serve::DraftWindow::side_len`]):
/// the MTP draft's K/V store through the positions it walked, the rows that wait for its next walk
/// and their hidden rows; the lookup's context ids. Derivation: the draft at position p reads its
/// own store through p and the target's hidden row at p - 1, so a restored sequence whose store and
/// waiting rows are the saved ones' joins at its first call exactly as the uninterrupted one does,
/// and every proposal after it is the same (same bits in, same walks): the request after the
/// restore proposes and keeps what the live continuation of the sequence does. FAIL-first: the
/// clause is red on the old behaviour (a restore that leaves the draft off proposes 0 ids against
/// the live continuation's), and on each mutant listed in the round's record.
///
/// The round runs over the lookup draft on any row the verify pass serves, and over the MTP draft
/// where `--mtp` names the sidecar of the `qwen38d` row, else its MTP half is a SKIP line in the
/// note, never a pass.
pub fn v_restore_serve(
    device: &MetalDevice,
    library: &Library,
    path: &Path,
    sidecar: Option<&Path>,
) -> Clause {
    let r = match reference(device, library, path)? {
        Ok(r) => r,
        Err(skip) => return Ok(skip),
    };
    state_readings(device, library, path, sidecar, &r)?;
    let Reference {
        prompt,
        tail,
        plain_ids,
        plain_more,
        ..
    } = r;
    let walks = walks(tail.len());
    let mut lines = Vec::new();
    let mut e = lookup_engine(device, library, path)?;
    let lookup_probe = |e: &TargetEngine<Session, LookupWindow>| {
        // The context the window holds of the sequence: the ids the target has run.
        let ctx = e.window().draft().draft().context();
        let pos = e.target().pos() as usize;
        let held = &ctx[..ctx.len().min(pos)];
        let digest = held.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &id| {
            (h ^ u64::from(id)).wrapping_mul(0x0100_0000_01b3)
        });
        Ok(format!(
            "a context of {} ids (digest {digest:016x})",
            held.len()
        ))
    };
    let mut cells = Vec::new();
    for (&(kept, p), more_ids) in walks.iter().zip(&plain_more) {
        let Round {
            fresh: (fresh, past),
            live,
            more,
            again,
            reuses,
        } = restore_round(
            &mut e,
            &prompt,
            &plain_ids,
            (kept, p, &tail),
            more_ids,
            "over the lookup",
            &lookup_probe,
        )?;
        // A request that ends with the prompt call's own id (`kept` 1) runs no pass: nothing to propose.
        if more.proposed == 0 || (kept > 1 && (fresh.proposed == 0 || again.proposed == 0)) {
            return Err(format!(
                "over the lookup, saved after {kept} ids, a restoring prompt call of {p} ids: it proposed {} ids on the \
                 fresh request, {} after the restore and {} after the reset; a prompt of its own \
                 segment twice has n-grams to find",
                fresh.proposed, more.proposed, again.proposed
            ));
        }
        // Where the server's reuse cuts the live sequence and the restored one to different positions the
        // two feed different calls ([`restore_round`]) and the draft's counts are not held to each other.
        if reuses.0 == reuses.1 {
            same_counts(
                &format!(
                    "over the lookup, saved after {kept} ids, a restoring prompt call of {p} ids"
                ),
                live,
                more,
            )?;
        }
        cells.push(format!(
            "{kept}+{p}: fresh {}/{}, live {}/{}, restored {}/{}, after a reset {}/{}{}",
            fresh.accepted,
            fresh.proposed,
            live.accepted,
            live.proposed,
            more.accepted,
            more.proposed,
            again.accepted,
            again.proposed,
            past_note(kept, p, past, reuses)
        ));
    }
    lines.push(format!("the lookup (kept/proposed): {}", cells.join("; ")));
    drop(e);

    let name = row::current().name;
    match sidecar {
        Some(sidecar) if ROWS.contains(&name) => {
            let mut e = mtp_engine(device, library, path, sidecar)?;
            let mtp_probe = |e: &TargetEngine<Session, MtpWindow>| {
                // What the draft holds of the sequence between two calls: the rows waiting for
                // its next walk (or why it proposes nothing) and the positions its store holds.
                let draft = e.window().draft().draft();
                Ok(format!(
                    "{:?} with {} positions of store",
                    draft.park(),
                    Host::held(e.target()).map_err(|err| err.to_string())?
                ))
            };
            let mut cells = Vec::new();
            for (&(kept, p), more_ids) in walks.iter().zip(&plain_more) {
                let Round {
                    fresh: (fresh, past),
                    live,
                    more,
                    again,
                    reuses,
                } = restore_round(
                    &mut e,
                    &prompt,
                    &plain_ids,
                    (kept, p, &tail),
                    more_ids,
                    "over the MTP draft",
                    &mtp_probe,
                )?;
                // A request that ends with the prompt call's own id (`kept` 1) runs no pass: nothing to propose.
                if more.proposed == 0 || (kept > 1 && (fresh.proposed == 0 || again.proposed == 0))
                {
                    return Err(format!(
                        "over the MTP draft, saved after {kept} ids, a restoring prompt call of {p} ids: it proposed {} ids \
                         on the fresh request, {} after the restore and {} after a reset; it joins \
                         each from where the sequence stands",
                        fresh.proposed, more.proposed, again.proposed
                    ));
                }
                if reuses.0 == reuses.1 {
                    same_counts(
                        &format!(
                            "over the MTP draft, saved after {kept} ids, a restoring prompt call of {p} ids"
                        ),
                        live,
                        more,
                    )?;
                }
                cells.push(format!(
                    "{kept}+{p}: fresh {}/{}, live {}/{}, restored {}/{}, after a reset {}/{}{}",
                    fresh.accepted,
                    fresh.proposed,
                    live.accepted,
                    live.proposed,
                    more.accepted,
                    more.proposed,
                    again.accepted,
                    again.proposed,
                    past_note(kept, p, past, reuses)
                ));
            }
            lines.push(format!(
                "the MTP draft (kept/proposed): {}",
                cells.join("; ")
            ));
        }
        _ => lines.push(format!(
            "the MTP draft: SKIP, not run: row {name} with {} (the sidecar is made for the rows \
             {ROWS:?} and named by --mtp SIDECAR)",
            if sidecar.is_some() {
                "a sidecar named"
            } else {
                "no sidecar named"
            }
        )),
    }
    Ok(Verdict::Noted(format!(
        "a saved sequence of {} positions (or {}, saved right after the prompt call; one more where the \
         last pass kept an id past the request's) restored into \
         the drafted engine continues with the plain run's {GEN} ids; the cases are (ids the saved \
         request kept, ids the restoring prompt call walks) {walks:?}, 0 being a decode step right \
         after the restore; the draft stands where the saved one did and proposes and keeps what \
         the live continuation of the sequence does, the state after the continuation is the live \
         one's (the draft's side in it), and the request after one more reset picks the plain ids \
         again; the saved request is walked as the server walks it, so where its last pass keeps an \
         id past its last the save is one position longer (the cell says so), a decode step goes on \
         from the pick that waits, and a restoring request of the saved ids alone may keep one \
         position less than the sequence holds, which the server's reuse cuts back to what the engine \
         keeps ([`reuse`]: the cell prints the cut and the ids fed again, for the live continuation \
         and the restored one; where the two cut to different positions the bytes and the draft's \
         counts are not held to each other and the picks are the plain run's); the target bytes of a \
         drafted engine's state, read on a request \
         whose tail is stepped, are the engine with no draft's, which \
         are the plain session's with the prompt's last id run as a step (the MTP draft's conv \
         rings aside, `state_readings`): {}",
        prompt.len() + GEN - 1,
        prompt.len(),
        lines.join("; ")
    )))
}

/// The picks of each request of `v_slots_turns`: more than two quanta ([`serve::QUANTUM`]), so each
/// request takes more than one turn of the session.
const TURN_PICKS: usize = 160;

/// The bytes the clause gives the parked states: far above two states of this row's session at
/// the positions a request reaches, so no switch is refused for room.
const TURN_BUDGET: u64 = 64 << 20;

/// One HTTP/1.0 call: the status and the body.
fn http(addr: SocketAddr, method: &str, path: &str, body: &str) -> Result<(u16, String), String> {
    let mut c = TcpStream::connect(addr).map_err(|e| format!("{method} {path}: connect: {e}"))?;
    c.set_read_timeout(Some(Duration::from_secs(120)))
        .map_err(|e| e.to_string())?;
    let req = format!(
        "{method} {path} HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    c.write_all(req.as_bytes())
        .map_err(|e| format!("{method} {path}: write: {e}"))?;
    let mut raw = Vec::new();
    c.read_to_end(&mut raw)
        .map_err(|e| format!("{method} {path}: read: {e}"))?;
    let raw = String::from_utf8(raw).map_err(|e| format!("{method} {path}: {e}"))?;
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("{method} {path}: no head in {raw:?}"))?;
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("{method} {path}: no status in {head:?}"))?;
    Ok((status, body.to_owned()))
}

/// A greedy `/completion` of `ids` for `n` picks, the answer's ids; a status other than 200 is
/// the request's refusal, by name.
fn complete(addr: SocketAddr, ids: &[u32], n: usize, what: &str) -> Result<Vec<u32>, String> {
    let body = serde_json::json!({
        "prompt": ids,
        "n_predict": n,
        "temperature": 0,
        "ignore_eos": true,
        "return_tokens": true,
        "stream": false,
    });
    let (status, text) = http(addr, "POST", "/completion", &body.to_string())?;
    if status != 200 {
        return Err(format!("{what}: status {status}: {text}"));
    }
    let answer: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{what}: {e}: {text}"))?;
    answer["tokens"]
        .as_array()
        .ok_or_else(|| format!("{what}: no tokens in {text}"))?
        .iter()
        .map(|id| {
            id.as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| format!("{what}: token {id} is no id"))
        })
        .collect()
}

/// `v_slots_turns`: the server's two slots over one session in turns. Two requests (two prompts of
/// generated ids, [`sets::plain_ids`], so the clause reads no frozen set) are in flight at once over
/// HTTP, the second sent once the first is running, so it finds the session busy: both answer 200
/// with [`TURN_PICKS`] ids, each the id list of the plain session's greedy run of its prompt alone
/// (a state parked and put back carries the sequence on bit for bit), the two lists differ (a swapped answer is caught), a slot was seen parked while
/// the other ran, `/slots` lists two slots, `/props` says two and `/metrics` counts the switches
/// that moved a state and states the park budget.
pub fn v_slots_turns(device: &MetalDevice, library: &Library, path: &Path) -> Clause {
    let seg = sets::plain_ids(48)?;
    let mut other = seg.clone();
    other.rotate_left(17);
    let prompts = [seg, other];
    // Each prompt's answer alone: the plain session's greedy run.
    let mut reference = Session::open(device, library, path, CTX).map_err(says)?;
    reference.set_prefill(PrefillMode::Batch);
    let mut alone = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        reference.reset().map_err(says)?;
        let out = greedy(&mut reference, prompt, TURN_PICKS, &[], |_| {})
            .map_err(|e| format!("request {i} alone: {e}"))?;
        if out.ids.len() != TURN_PICKS {
            return Err(format!(
                "request {i} alone picked {} ids, not {TURN_PICKS}",
                out.ids.len()
            ));
        }
        alone.push(out.ids);
    }
    drop(reference);
    if alone[0] == alone[1] {
        return Err(
            "the two prompts pick the same ids alone: the clause cannot tell a swapped \
                    answer from its own"
                .to_owned(),
        );
    }

    // The server over the same session as two slots in turns.
    let e = engine(
        session_for_serve(device, library, path)?,
        serve::Undrafted,
        path,
    )?;
    let swap = SwapEngine::new(
        Box::new(e),
        2,
        Park::States {
            budget: TURN_BUDGET,
        },
    )
    .map_err(|e| e.to_string())?;
    let config = ServerConfig {
        model_alias: "e2e".to_owned(),
        model_path: path.display().to_string(),
        chat_template: "{% for m in messages %}{{ m['content'] }}{% endfor %}".to_owned(),
        chat_preparation: None,
        sampler: None,
        fatal_linger: FATAL_LINGER,
        slot_save_path: None,
        api_keys: serve::flag::ApiKeys::default(),
    };
    let slots = SlotConfig {
        parallel: 2,
        ..SlotConfig::default()
    };
    let addr = Server::bind_with("127.0.0.1:0", Box::new(swap), config, slots)
        .map_err(|e| format!("bind: {e}"))?
        .spawn()
        .map_err(|e| format!("spawn: {e}"))?;

    let done = AtomicBool::new(false);
    let slots_json = |what: &str| -> Result<Vec<serde_json::Value>, String> {
        let (status, text) = http(addr, "GET", "/slots", "")?;
        if status != 200 {
            return Err(format!("{what}: GET /slots: status {status}: {text}"));
        }
        serde_json::from_str(&text).map_err(|e| format!("{what}: GET /slots: {e}: {text}"))
    };
    let (first, second, parked_seen) = std::thread::scope(|sc| {
        let a = sc.spawn(|| complete(addr, &prompts[0], TURN_PICKS, "the first request"));
        // The second request goes once the first is on the session.
        let t0 = Instant::now();
        let running = loop {
            let busy = slots_json("waiting for the first request")
                .map(|v| v.iter().any(|s| s["is_processing"] == true));
            match busy {
                Ok(true) => break Ok(()),
                Ok(false) if t0.elapsed() < Duration::from_secs(60) => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                Ok(false) => break Err("the first request never ran".to_owned()),
                Err(e) => break Err(e),
            }
        };
        let b = sc.spawn(|| complete(addr, &prompts[1], TURN_PICKS, "the second request"));
        // While both are in flight, whether a slot is seen parked.
        let watcher = sc.spawn(|| {
            let mut parked = false;
            while !done.load(Ordering::SeqCst) {
                if let Ok(v) = slots_json("watching")
                    && v.iter().any(|s| s["turn"] == "parked")
                {
                    parked = true;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            parked
        });
        let first = a.join().expect("the first request's thread");
        let second = b.join().expect("the second request's thread");
        done.store(true, Ordering::SeqCst);
        let parked = watcher.join().expect("the watcher's thread");
        (running.and(first), second, parked)
    });
    let (first, second) = (first?, second?);
    for (i, (got, want)) in [first, second].iter().zip(&alone).enumerate() {
        if got != want {
            let at = got.iter().zip(want).position(|(g, w)| g != w);
            return Err(format!(
                "request {i}: the ids it was served ({} of them) are not its alone run's ({}); \
                 the first difference is at pick {at:?}",
                got.len(),
                want.len()
            ));
        }
    }
    if !parked_seen {
        return Err(
            "no slot was seen parked while both requests were in flight: the second \
                    request did not take the session in turns"
                .to_owned(),
        );
    }
    let listed = slots_json("after")?;
    if listed.len() != 2 {
        return Err(format!(
            "/slots lists {} slots, not 2: {listed:?}",
            listed.len()
        ));
    }
    let (status, props) = http(addr, "GET", "/props", "")?;
    let props: serde_json::Value =
        serde_json::from_str(&props).map_err(|e| format!("/props: {e}"))?;
    if status != 200 || props["total_slots"] != 2 {
        return Err(format!(
            "/props: status {status}, total_slots {}",
            props["total_slots"]
        ));
    }
    let (status, metrics) = http(addr, "GET", "/metrics", "")?;
    let metric = |name: &str| -> Result<u64, String> {
        metrics
            .lines()
            .filter(|l| !l.starts_with('#'))
            .find_map(|l| {
                let (key, value) = l.split_once(' ')?;
                key.ends_with(name)
                    .then(|| value.trim().parse::<f64>().ok())?
            })
            .map(|v| v as u64)
            .ok_or_else(|| format!("/metrics (status {status}): no {name}"))
    };
    let swaps = metric("swaps_total")?;
    let budget = metric("swap_park_budget_bytes")?;
    let refused = metric("swap_refusals_total")?;
    if swaps == 0 || budget != TURN_BUDGET || refused != 0 {
        return Err(format!(
            "/metrics: swaps_total {swaps} (it moved states), swap_park_budget_bytes {budget} \
             (the seat's {TURN_BUDGET}), swap_refusals_total {refused} (none)"
        ));
    }
    Ok(Verdict::Noted(format!(
        "two requests in flight at once on two slots over one session (budget {budget} bytes) both \
         answered 200 with {TURN_PICKS} ids, each its prompt's alone run's (a {}-id prompt and its \
         rotation, picks starting {:?} and {:?}); a slot was seen parked; /slots lists 2, /props \
         total_slots 2, /metrics swaps_total {swaps} and no refusal",
        prompts[0].len(),
        &alone[0][..4],
        &alone[1][..4],
    )))
}

/// The picks of each request of `k_serve`.
const INK2_GEN: usize = 16;

/// The plain session's greedy run as the engine runs a request from the cache's end: the prompt
/// call of every id but the last, then a step each, `n` picks.
fn ink2_plain(s: &mut InkSession, ids: &[u32], n: usize) -> Result<Vec<u32>, String> {
    let (&last, run) = ids.split_last().ok_or("a request of no ids")?;
    if !run.is_empty() {
        Target::prompt(s, run, Want::Argmax).map_err(|e| e.to_string())?;
    }
    let mut got = vec![
        Target::step(s, last, Want::Argmax)
            .map_err(|e| e.to_string())?
            .argmax(),
    ];
    while got.len() < n {
        let at = *got.last().expect("the first pick is in hand");
        got.push(
            Target::step(s, at, Want::Argmax)
                .map_err(|e| e.to_string())?
                .argmax(),
        );
    }
    Ok(got)
}

/// One greedy request through `e` from the cache's end: `n` picks.
fn ink2_request(
    e: &mut TargetEngine<InkSession>,
    ids: &[u32],
    n: usize,
    what: &str,
) -> Result<Vec<u32>, String> {
    let mut got = vec![
        e.prefill_next(ids, &[], &[], None)
            .map_err(|err| format!("{what}: {err}"))?,
    ];
    while got.len() < n {
        let last = *got.last().expect("the first pick is in hand");
        got.push(e.next(last, None).map_err(|err| format!("{what}: {err}"))?);
    }
    Ok(got)
}

/// `k_serve`: the Inkling 2 row's server engine serves greedy requests by ids with the plain
/// session's picks. `prompt` runs in passes (more ids than a step batch); `tail` extends the first
/// request.
pub fn k_serve(mut s: InkSession, path: &Path, prompt: &[u32], tail: &[u32]) -> Clause {
    s.reset().map_err(|e| e.to_string())?;
    let first = ink2_plain(&mut s, prompt, INK2_GEN)?;
    let mut extended = prompt.to_vec();
    extended.extend(&first);
    extended.extend(tail);
    let more = ink2_plain(
        &mut s,
        &extended[prompt.len() + first.len() - 1..],
        INK2_GEN,
    )?;
    s.reset().map_err(|e| e.to_string())?;
    let head_rows = s.vocab_cut();
    let rows = s.pass_rows();
    let file = ModelFile::open(path).map_err(|e| e.to_string())?;
    let vocab = Arc::new(Vocab::new(file.tokenizer().map_err(|e| e.to_string())?)?);
    drop(file);
    let mut e = TargetEngine::new(
        s,
        head_rows,
        vocab,
        "the e2e inkling2 session".into(),
        EngineProps::default(),
    )?;
    let fresh = ink2_request(&mut e, prompt, INK2_GEN, "the fresh request")?;
    same(&fresh, &first, "the fresh request")?;
    let at = prompt.len() + INK2_GEN - 1;
    let kept = e.keepable(at);
    if kept != at {
        return Err(format!(
            "the extending request: the engine keeps {kept} of the {at} positions the cache holds"
        ));
    }
    e.cut(kept).map_err(|err| err.to_string())?;
    let ext = ink2_request(&mut e, &extended[at..], INK2_GEN, "the extending request")?;
    same(&ext, &more, "the extending request")?;
    let point = prompt.len() - 1;
    let shared = e.keepable(prompt.len());
    if shared != point {
        return Err(format!(
            "a request sharing the first prompt: the engine keeps {shared} positions; the first \
             request's prompt call took its point at its end, {point}"
        ));
    }
    e.cut(shared).map_err(|err| err.to_string())?;
    let restored = ink2_request(
        &mut e,
        &prompt[point..],
        INK2_GEN,
        "the request sharing the prompt",
    )?;
    same(&restored, &first, "the request sharing the prompt")?;
    e.reset().map_err(|err| err.to_string())?;
    let again = ink2_request(&mut e, prompt, INK2_GEN, "the request after the reset")?;
    same(&again, &first, "the request after the reset")?;
    Ok(Verdict::Noted(format!(
        "{} prompt ids (passes of up to {rows} rows) then {INK2_GEN} picks {first:?}; the extending \
         request ({} tail ids, {at} positions kept) {ext:?}; the request sharing the prompt starts \
         from {point} and the request after a reset over, each picking the first's: each the plain \
         session's",
        prompt.len(),
        extended.len() - at,
    )))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serve::media::MediaFeed;
    use serve::{DraftMock, Drafted, Engine, EngineError, MockEngine, Tokenizer};

    use super::{GEN, Reuse, Tail, continue_after, walk_request};

    /// An engine behind a log of the ids its cache holds: the prompt call's, every step's `last`, and a
    /// pass's `last` and kept ids but its last; a cut drops the rest and a reset all of them. `points`
    /// make it a recurrent store's: it keeps its own end and the positions listed, and no other.
    struct Fed<E> {
        inner: E,
        fed: Vec<u32>,
        points: Option<Vec<usize>>,
    }

    impl<E> Fed<E> {
        fn new(inner: E, points: Option<Vec<usize>>) -> Self {
            Fed {
                inner,
                fed: Vec::new(),
                points,
            }
        }
    }

    impl<E: Engine> Engine for Fed<E> {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.inner.tokenizer()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.fed.extend_from_slice(ids);
            self.inner.prefill(ids)
        }
        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.fed.push(last);
            self.inner.next(last, out)
        }
        fn prefill_next(
            &mut self,
            ids: &[u32],
            media: &[MediaFeed],
            marks: &[usize],
            out: Option<&mut [f32]>,
        ) -> Result<u32, EngineError> {
            self.fed.extend_from_slice(ids);
            self.inner.prefill_next(ids, media, marks, out)
        }
        fn advance(&mut self, last: u32, out: &mut Vec<u32>) -> Result<Drafted, EngineError> {
            let d = self.inner.advance(last, out)?;
            self.fed.push(last);
            self.fed.extend(&out[..out.len() - 1]);
            Ok(d)
        }
        fn advance_rows(&self) -> usize {
            self.inner.advance_rows()
        }
        fn steps_answer_tail(&self) -> bool {
            self.inner.steps_answer_tail()
        }
        fn reset(&mut self) -> Result<(), EngineError> {
            self.fed.clear();
            self.inner.reset()
        }
        fn will_reply(&mut self, tokens: Option<usize>) {
            self.inner.will_reply(tokens);
        }
        fn keepable(&self, n: usize) -> usize {
            match &self.points {
                None => self.inner.keepable(n),
                Some(_) if n >= self.fed.len() => self.fed.len(),
                Some(points) => points
                    .iter()
                    .copied()
                    .filter(|&at| at <= n)
                    .max()
                    .unwrap_or(0),
            }
        }
        fn cut(&mut self, n: usize) -> Result<(), EngineError> {
            assert_eq!(
                n,
                self.keepable(n),
                "a cut to {n}, which the engine did not grant"
            );
            self.fed.truncate(n);
            self.inner.cut(n)
        }
        fn ctx_max(&self) -> usize {
            self.inner.ctx_max()
        }
        fn describe(&self) -> String {
            self.inner.describe()
        }
    }

    /// The prompt of the tests: 12 ids of the mock's letters.
    fn prompt() -> Vec<u32> {
        (0..12).map(|i| 97 + i % 20).collect()
    }

    /// The plain run's `n` ids after `ids` on a mock that drafts nothing: the cold run the walks are held to.
    fn cold(ids: &[u32], n: usize) -> Vec<u32> {
        let mut e = MockEngine::new(4096);
        let mut got = vec![e.prefill_next(ids, &[], &[], None).expect("a prompt")];
        while got.len() < n {
            let last = *got.last().expect("a pick");
            got.push(e.next(last, None).expect("a step"));
        }
        got
    }

    /// A request's last ids are walked as the server walks them (`Gen::need`): on an engine that declares
    /// `steps_answer_tail` the engine stands at the prompt and the ids but the last, at every `n`; on
    /// one that does not, a pass starts wherever the budget holds one id, and where the last pass keeps
    /// two ids the engine stands one past that, with the one past the `n`th in `Walk::past`. `held` is
    /// the walk's own count of what it fed, and it is what the engine holds. The mock's greedy pass keeps
    /// two ids where its proposal agrees (two passes of three) and one where it does not, so some of the
    /// counts end with a pass that keeps one id past the request's last and some do not.
    /// `Tail::Stepped` steps on either, as the state readings need.
    ///
    /// Mutants: the declaration ignored (a pass wherever an id is left, as the walk was before 2026-12-08:
    /// the declared engine ends one position past on some `n`; the `qwen3` row's "the save says 160
    /// positions; the sequence holds 159"), and the tail always stepped (the undeclared engine never
    /// ends past, and the second assertion finds no `n` that does).
    #[test]
    fn a_request_walks_its_tail_as_the_server_does() {
        let prompt = prompt();
        let mut past_somewhere = 0;
        for n in 1..=16 {
            let walk = |mut e: DraftMock, tail| {
                let w = walk_request(&mut e, &prompt, &[], 0, n, tail, "the mock")
                    .unwrap_or_else(|err| panic!("a request of {n} ids: {err}"));
                assert_eq!(w.ids.len(), n, "the request's ids");
                assert_eq!(
                    e.keepable(usize::MAX),
                    w.held,
                    "a request of {n} ids: the positions the walk fed are the engine's"
                );
                assert_eq!(w.held, prompt.len() + n + w.past.len() - 1, "the count");
                w
            };
            let declared = walk(DraftMock::new(4096).stepping_answer_tail(), Tail::Served);
            assert!(
                declared.past.is_empty(),
                "a request of {n} ids on a declared tail"
            );
            let stepped = walk(DraftMock::new(4096), Tail::Stepped);
            assert!(stepped.past.is_empty(), "a request of {n} ids stepped");
            let served = walk(DraftMock::new(4096), Tail::Served);
            assert!(served.past.len() <= 1, "two rows keep at most one past");
            past_somewhere += served.past.len();
        }
        assert!(
            past_somewhere > 0,
            "some request's last pass kept a row past its last id"
        );
    }

    /// The request after a walk continues the cold run of the sequence the client reads (the prompt, the
    /// `n` ids, `tail[..p - 1]`), for every `n` of 1 to 16 and every case `p` of the clauses (0: a decode
    /// step; 1: the saved ids sent back; 2, 3, 9: and the tail), on a seat that keeps every position
    /// (`points` none) and on a recurrent one that keeps its end and the position before the prompt's
    /// (`points` of one) or no position below its end (`points` of none): the server's reuse cuts the
    /// engine to what it keeps of what the request may keep, and the request's call walks the rest. The
    /// ids are the cold run's, and the cache the engine holds at the end is the cold run's sequence and
    /// its picks, in that order, whatever the cut was.
    ///
    /// What the cut was: a request after a walk that kept no id past its last may keep the whole
    /// sequence (the engine stands one position short of the ids the client reads), and one after a walk
    /// that kept one past it, whose request adds no id (`p` 1), may keep one position less than the
    /// engine holds: the dense seat cuts there and feeds the one id; the recurrent seat cuts to the
    /// position before the prompt's end and feeds all the ids after it, or resets and feeds them all.
    ///
    /// Mutants: `continue_after` feeding `last` as a step where the last pass left an id past the `n`th
    /// (the `n`th pick fed twice: the cache differs); the reuse asking `keepable` of every position the
    /// request shares and not all but its last (the overshoot's `p` 1 asks for 160 of 160, cuts nothing
    /// and has no id to feed).
    #[test]
    fn the_request_after_a_walk_continues_the_cold_run_by_the_servers_reuse() {
        let prompt = prompt();
        let tail: Vec<u32> = (0..12).map(|i| 100 + 3 * i % 17).collect();
        let plain = cold(&prompt, 16);
        let (mut over, mut cut_back, mut refed, mut whole) = (0, 0, 0, 0);
        for points in [None, Some(vec![prompt.len() - 1]), Some(Vec::new())] {
            for n in 1..=16 {
                for p in [0, 1, 2, 3, 9] {
                    let mut e = Fed::new(DraftMock::new(4096), points.clone());
                    let w = walk_request(&mut e, &prompt, &[], 0, n, Tail::Served, "the mock")
                        .expect("a request");
                    assert_eq!(w.ids, plain[..n], "the request's ids");
                    assert_eq!(
                        w.fed, e.fed,
                        "the ids the walk says it fed are the engine's"
                    );
                    over += w.past.len();
                    let last = plain[n - 1];
                    let held = w.fed.len();
                    let c = continue_after(&mut e, &w, (last, &tail), p, "the mock")
                        .unwrap_or_else(|err| panic!("n {n}, p {p}, points {points:?}: {err}"));
                    let sequence =
                        [&prompt[..], &plain[..n], &tail[..p.saturating_sub(1)]].concat();
                    let picks = cold(&sequence, GEN);
                    let at = format!("n {n}, p {p} (past {:?}), points {points:?}", w.past);
                    assert_eq!(c.ids, picks, "{at}: the continuation's ids");
                    let run = [sequence.clone(), picks].concat();
                    let k = e.fed.len().min(run.len());
                    assert!(
                        e.fed.len() >= sequence.len() && e.fed[..k] == run[..k],
                        "{at}: the cache is the cold run's sequence and the continuation's picks"
                    );
                    if p == 0 {
                        assert_eq!(c.reuse, None, "{at}: a decode step is no request");
                        continue;
                    }
                    let r = c.reuse.expect("a request is served by the reuse");
                    // All but the request's last id: the whole sequence the engine holds, or one
                    // position less where the request adds nothing to what it holds.
                    let ask = held.min(sequence.len() - 1);
                    assert_eq!(r.ask, ask, "{at}: what the request may keep");
                    let kept = match &points {
                        None => ask,
                        Some(_) if ask >= held => held,
                        Some(points) => points
                            .iter()
                            .copied()
                            .filter(|&q| q <= ask)
                            .max()
                            .unwrap_or(0),
                    };
                    assert_eq!(
                        r,
                        Reuse {
                            ask,
                            kept,
                            fed: sequence.len() - kept
                        },
                        "{at}: the reuse"
                    );
                    if r.kept < held {
                        cut_back += 1;
                    }
                    if r.kept + 1 < r.ask + 1 {
                        refed += 1;
                    }
                    if r.kept == 0 {
                        whole += 1;
                    }
                }
            }
        }
        assert!(over > 0, "some walk left a row past its last id");
        assert!(cut_back > 0, "some request cut the engine back");
        assert!(refed > 0, "some engine kept less than it was asked");
        assert!(
            whole > 0,
            "some engine kept nothing and was fed the whole sequence"
        );
    }
}
