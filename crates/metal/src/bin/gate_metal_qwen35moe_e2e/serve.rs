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
//!   all pick the plain run's ids. SKIPs as `v_mtp` does.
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
//!   did and the request after the restore proposes and keeps what the live continuation does.
//! - `k_serve` (the `inkling2` row): the engine over the Inkling 2 session
//!   (`bloomery-serve-metal`'s, no draft) serves greedy requests by ids with
//!   the plain session's picks: a fresh prompt the target runs in passes, a
//!   request that extends the cache (the whole sequence kept, the tail
//!   prompted) and one that shares only the first prompt (the conv rings keep
//!   no earlier position, so the engine starts from the checkpoint the first
//!   request's prompt call took at its end).

use std::path::Path;
use std::sync::Arc;

use bloomery_device::conformance::{Clause, Verdict};
use bloomery_metal::arch::inkling2::Session as InkSession;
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
use serve::{DraftWindow, Engine, EngineProps, TargetEngine};

use super::mtp::{CTX, GEN, ROWS, plain};
use super::{row, says, sets};

/// The mark the clauses' prompt calls carry, inside the prompt.
const MARK: usize = 24;

/// How many of a sampled request's first ids the clause reads off the logits
/// row, taking the argmax as the draw: the step the server runs for a request
/// that samples.
const DRAWN: usize = 3;

/// What a draft did in one request: the ids it proposed and the target kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Counts {
    proposed: usize,
    accepted: usize,
}

/// One greedy request through `e`: the prompt's tail from the cache's end, the
/// ids picked until [`GEN`] of them are in hand, and the draft's counts. The
/// first `drawn` ids are steps that read the logits row.
fn serve_request<W: DraftWindow<Session> + Send>(
    e: &mut TargetEngine<Session, W>,
    ids: &[u32],
    marks: &[usize],
    drawn: usize,
    what: &str,
) -> Result<(Vec<u32>, Counts), String> {
    serve_request_n(e, ids, marks, drawn, GEN, what)
}

/// [`serve_request`] for `n` ids: a request of `n` = 1 ends with the prompt call's own id, the
/// draft's last unit still waiting in the prompt call's arena.
fn serve_request_n<W: DraftWindow<Session> + Send>(
    e: &mut TargetEngine<Session, W>,
    ids: &[u32],
    marks: &[usize],
    drawn: usize,
    n: usize,
    what: &str,
) -> Result<(Vec<u32>, Counts), String> {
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
    got.truncate(n);
    Ok((got, counts))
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
        lines.push(format!(
            "prefill by {how}: fresh {}/{}, after the cut {}/{}, after the reset {}/{} \
             (kept/proposed)",
            fresh.accepted,
            fresh.proposed,
            cut.accepted,
            cut.proposed,
            again.accepted,
            again.proposed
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
fn decode_from<W: DraftWindow<Session> + Send>(
    e: &mut TargetEngine<Session, W>,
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

/// One drafted engine's round through a saved sequence, for a restoring request whose prompt call
/// walks `p` ids (`p` = 0: no prompt call, the first decode step follows the restore): a fresh
/// request over `prompt` that ends after `kept` ids (the picks are `plain_ids[..kept]`: the
/// whole `GEN`, or 1, the prompt call's own id, which leaves the draft's last unit waiting in the
/// prompt call's arena), its sequence saved, then
///
/// 1. the same engine goes on with the request that extends the sequence (its prompt call walks
///    the id the fresh request left waiting and `p - 1` of `tail`): the live continuation, whose
///    picks are the plain run's `plain_more` and whose counts are the reference;
/// 2. the engine is reset, made to serve another request, and the saved bytes restored: the draft
///    stands where the saved sequence's did (`probe` reads the same before the save and after the
///    restore);
/// 3. the extending request again, now from the restored sequence: its picks are `plain_more`, and
///    its draft counts are the live continuation's: the restored draft proposes what the one that
///    never left would (the state it holds is the saved one's, bit for bit);
/// 4. the sequence is saved again and its bytes are the live continuation's, whole: the target's
///    rows and the draft's side.
///
/// Returns the fresh request's counts, the live continuation's, the restored one's and the counts
/// of a request after one more reset, which the draft joins from its first position.
fn restore_round<W: DraftWindow<Session> + Send>(
    e: &mut TargetEngine<Session, W>,
    prompt: &[u32],
    plain_ids: &[u32],
    (kept, p, tail): (usize, usize, &[u32]),
    (plain_more, plain_state): (&[u32], &[u8]),
    who: &str,
    probe: Probe<'_, W>,
) -> Result<(Counts, Counts, Counts, Counts), String> {
    let who = format!("{who}, saved after {kept} ids, a restoring prompt call of {p} ids");
    let who = who.as_str();
    e.reset().map_err(|err| format!("{who}: a reset: {err}"))?;
    let what = format!("{who}: a fresh request");
    let (ids, fresh) = serve_request_n(e, prompt, &[], 0, kept, &what)?;
    same(&ids, &plain_ids[..kept], &what)?;
    let at = prompt.len() + kept - 1;
    if e.target().pos() as usize != at {
        return Err(format!(
            "{what}: the target stands at {} after the request; a sequence of the prompt's {} ids and \
             the {kept} picks but the last holds {at}",
            e.target().pos(),
            prompt.len(),
        ));
    }
    let last = plain_ids[kept - 1];
    let ids_of_call: Vec<u32> = std::iter::once(last)
        .chain(tail.iter().copied())
        .take(p)
        .collect();
    let go = |e: &mut TargetEngine<Session, W>, what: &str| {
        if p == 0 {
            decode_from(e, last, what)
        } else {
            serve_request(e, &ids_of_call, &[], 0, what)
        }
    };
    let saved_draft = probe(e).map_err(|err| format!("{who}: before the save: {err}"))?;
    let mut bytes = Vec::new();
    let saved = e
        .save_state(&mut bytes)
        .map_err(|err| format!("{who}: the save: {err}"))?;
    if kept == GEN && p == 0 {
        // A side reading, not a clause: the drafted engine's target rows against the plain
        // session's after the same ids, before any restore is in play. The verify pass writes
        // its rows with the two-row kernels, the plain step with the one-row ones.
        let n = plain_state.len().min(bytes.len());
        let first = bytes[..n].iter().zip(plain_state).position(|(a, b)| a != b);
        println!(
            "v_restore_serve [side reading, no clause]: {who}: the drafted engine's state after the fresh \
             request is {} bytes (the target's {} of them), the plain session's {}; the first byte \
             that differs from the plain session's: {first:?}",
            bytes.len(),
            plain_state.len(),
            plain_state.len()
        );
    }
    if saved.n_tokens != at {
        return Err(format!(
            "{who}: the save says {} positions; the sequence holds {at}",
            saved.n_tokens
        ));
    }
    let what = format!("{who}: the live continuation");
    let (ids, live) = go(e, &what)?;
    same(&ids, plain_more, &what)?;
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
    let (ids, more) = go(e, &what)?;
    same(&ids, plain_more, &what)?;
    let mut restored_state = Vec::new();
    e.save_state(&mut restored_state)
        .map_err(|err| format!("{who}: the save after the restored continuation: {err}"))?;
    if restored_state != live_state {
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
    Ok((fresh, live, more, again))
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
    // The prompt twice over: the lookup's n-grams find the second lap in the first.
    let seg = sets::prompt_ids(48)?;
    let prompt = [seg.clone(), seg].concat();
    let tail = sets::prompt_ids(20)?;
    let mut reference = Session::open(device, library, path, CTX).map_err(says)?;
    if let Err(e) = reference.verify_serves() {
        return Ok(Verdict::Skip(format!(
            "the verify pass does not serve this file: {e}"
        )));
    }
    let plain_ids = plain(&mut reference, &prompt, PrefillMode::Batch)?;
    let mut plain_state = Vec::new();
    reference
        .seq_bytes()
        .ok_or("the session keeps no byte form of its sequence")?
        .save(&mut plain_state)
        .map_err(|e| e.to_string())?;
    // The sizes of the restoring request's prompt call: none (a decode step follows the restore),
    // the one id the saved sequence left waiting, the arena's rows (8) and one past them, and the
    // whole tail. The plain run's ids after each.
    // The sequence is saved after the whole `GEN` ids, or (the last two) right after the prompt
    // call, when the draft's last unit is still in the prompt call's arena.
    let walks = [
        (GEN, 0),
        (GEN, 1),
        (GEN, 8),
        (GEN, 9),
        (GEN, tail.len() + 1),
        (1, 0),
        (1, 9),
    ];
    let mut plain_more = Vec::new();
    for &(kept, p) in &walks {
        let mut extended = prompt.clone();
        extended.extend(&plain_ids[..kept]);
        extended.extend(&tail[..p.saturating_sub(1)]);
        plain_more.push(plain(&mut reference, &extended, PrefillMode::Batch)?);
    }
    drop(reference);

    let mut lines = Vec::new();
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
    let lookup_probe = |e: &TargetEngine<Session, Speculative<Choosing<Lookup>, 2>>| {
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
        let (fresh, live, more, again) = restore_round(
            &mut e,
            &prompt,
            &plain_ids,
            (kept, p, &tail),
            (more_ids, &plain_state),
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
        same_counts(
            &format!("over the lookup, saved after {kept} ids, a restoring prompt call of {p} ids"),
            live,
            more,
        )?;
        cells.push(format!(
            "{kept}+{p}: fresh {}/{}, live {}/{}, restored {}/{}, after a reset {}/{}",
            fresh.accepted,
            fresh.proposed,
            live.accepted,
            live.proposed,
            more.accepted,
            more.proposed,
            again.accepted,
            again.proposed
        ));
    }
    lines.push(format!("the lookup (kept/proposed): {}", cells.join("; ")));
    drop(e);

    let name = row::current().name;
    match sidecar {
        Some(sidecar) if ROWS.contains(&name) => {
            let mut s = Session::open(device, library, path, CTX).map_err(says)?;
            s.open_mtp(sidecar).map_err(says)?;
            s.set_mtp_reading(HiddenRow::Post).map_err(says)?;
            s.set_prefill(PrefillMode::Batch);
            s.set_argmax_mode(StepMode::HostFed).map_err(says)?;
            let window: Speculative<_, 2> = Speculative::new(
                s.mtp_draft()
                    .map_err(says)?
                    .choosing(WidthMode::Fixed)
                    .map_err(|e| e.to_string())?,
            );
            let mut e = engine(s, window, path)?;
            let mtp_probe =
                |e: &TargetEngine<Session, Speculative<Choosing<MtpDraft<Session>>, 2>>| {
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
                let (fresh, live, more, again) = restore_round(
                    &mut e,
                    &prompt,
                    &plain_ids,
                    (kept, p, &tail),
                    (more_ids, &plain_state),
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
                same_counts(
                    &format!(
                        "over the MTP draft, saved after {kept} ids, a restoring prompt call of {p} ids"
                    ),
                    live,
                    more,
                )?;
                cells.push(format!(
                    "{kept}+{p}: fresh {}/{}, live {}/{}, restored {}/{}, after a reset {}/{}",
                    fresh.accepted,
                    fresh.proposed,
                    live.accepted,
                    live.proposed,
                    more.accepted,
                    more.proposed,
                    again.accepted,
                    again.proposed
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
        "a saved sequence of {} positions (or {}, saved right after the prompt call) restored into \
         the drafted engine continues with the plain run's {GEN} ids; the cases are (ids the saved \
         request kept, ids the restoring prompt call walks) {walks:?}, 0 being a decode step right \
         after the restore; the draft stands where the saved one did and proposes and keeps what \
         the live continuation of the sequence does, the state after the continuation is the live \
         one's (the draft's side in it), and the request after one more reset picks the plain ids \
         again: {}",
        prompt.len() + GEN - 1,
        prompt.len(),
        lines.join("; ")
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
