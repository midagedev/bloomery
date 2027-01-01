//! The Mistral 5 sequence state on the host ([`Seq5`], over the shared
//! `bloomery_gpu::checkpoint::saved`): what a server's prompt cache, a slot file and a cache
//! file hold of a sequence, put back on the slot that resumes it.
//!
//! The parts, each forced by a fact of the architecture:
//! - every DSA block's rows of the held positions: the indexer's key words and the K and V
//!   planes' q8_0 codes and scales, each growing with the positions ([`Mixers::lend`]), so a
//!   prefix of a state moves only its own rows;
//! - every GDP block's conv ring and recurrent state at the held position, and at each point
//!   the checkpoints' pick carries ([`Checkpoints::save_points`]: the first point and the last
//!   one below the position, the call starts and ends the body takes), so a later request that
//!   shares only a prefix cuts to the nearest of them: a GDP block keeps no earlier position but
//!   a copy;
//! - under an armed draft, the next-token block's rows of the same positions, after the trunk's:
//!   it is one DSA block, nothing recurrent. The last position's row waits for the token after it
//!   when a state is taken, so a put-back zeroes it; the draft only proposes, so the row costs
//!   acceptance, never an id.
//!
//! A save off the request path ([`seq_save_async`]) reads first what the sequence writes again as it
//! goes on: the recurrent stores, and the rows from one position below the last point on, the draft's
//! row there being the one that waits for its token. A call that keeps the sequence to the last point,
//! where a chat's next prompt goes back to, waits for that part alone, and any other for what the copy
//! reads of the card: the points' host slots are read beside it, and a checkpoint taken into one of
//! them waits for that.
//!
//! What a state does not carry: the wide residual's three streams (a step's input, written by
//! the step), the GDP blocks' lane word (always 0, one lane), the row states of the last verify
//! (that verify's alone) and the host tier's expert placement (the model's, which a resume runs
//! on as it stands). A save, a put and a restore between a verify and its take-back
//! ([`GpuModel::rollback`], also one that keeps every row) are refused by name.
//!
//! A resume onto another model, card or context, onto another store layout (a state taken with a
//! draft on a load without one, or the reverse), or onto a model that is not empty is refused by
//! name, nothing copied.

use std::sync::Arc;

use bloomery_gpu::checkpoint::Checkpoints;
use bloomery_gpu::checkpoint::bytes::{Fail, Put, Take};
use bloomery_gpu::checkpoint::restore::restore_streamed;
use bloomery_gpu::checkpoint::saved::{
    Front, Identity, Lent, Live, Pending, SaveLane, SeqState, SeqView, Spans, Streams,
};
use bloomery_gpu::checkpoint::staging::NoRoom;
use bloomery_gpu::flash_gqa::HEAD_256;
use bloomery_gpu::indexer_fp8::KEY_WORDS_M5;
use bloomery_gpu::{Gpu, GpuError, GpuModel};
use cuda_core::{CudaStream, DeviceBuffer};
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::spec::Mixer as MixerKind;

use super::Body;
use super::draft::Draft;
use crate::mixer::{Mixers, gdp_shape};

/// What this file's errors name.
const WHAT: &str = "mistral5 sequence state";

/// The checkpoints a save carries beside the state's own position: the first point and the last
/// below the position (a prompt call's start and end; [`super::seat::CHECKPOINT_EVERY`] 0 keeps
/// no anchor), the most [`Checkpoints::save_points`] picks.
pub const SAVED_POINTS: usize = 2;

fn shape(detail: impl Into<String>) -> GpuError {
    GpuError::shape(WHAT, detail)
}

/// A Mistral 5 sequence state on the host ([`seq_save`]): the shared state of the module doc's
/// rows and stores.
pub struct Seq5 {
    state: Arc<SeqState<()>>,
}

impl Seq5 {
    /// The positions it holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.state.positions()
    }

    /// The host bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.state.bytes()
    }

    /// The positions of the points it carries, ascending.
    #[must_use]
    pub fn points(&self) -> Vec<u32> {
        self.state.points()
    }

    /// The longest prefix of at most `n` positions a model holds right after the state is put
    /// back ([`SeqState::keep_point`]): its own position, or the nearest carried point below `n`.
    #[must_use]
    pub fn keep_point(&self, n: u32) -> u32 {
        self.state.keep_point(n)
    }

    /// The state in the byte form of [`bloomery_gpu::checkpoint::bytes`] ([`SeqState::put`]),
    /// which [`seq_take`] reads back.
    pub fn put(&self, w: &mut Put<'_>) -> Result<(), Fail> {
        self.state.put(w)
    }
}

impl SeqView for Seq5 {
    fn positions(&self) -> u32 {
        Seq5::positions(self)
    }

    fn bytes(&self) -> usize {
        Seq5::bytes(self)
    }

    fn keep_point(&self, n: u32) -> u32 {
        Seq5::keep_point(self, n)
    }
}

/// What a state of `n` positions copies: the trunk's rows and recurrent stores ([`Mixers::lend`])
/// and, after the trunk's rows, the armed draft's ([`Draft::lend`]).
#[allow(
    clippy::type_complexity,
    reason = "the pair `Mixers::lend` lends, as `Lent` takes it"
)]
fn lend<'a>(
    mixers: &'a mut Mixers,
    draft: &'a mut Option<Draft>,
    n: usize,
) -> Result<(Vec<Spans<'a>>, Vec<&'a mut DeviceBuffer<f32>>), GpuError> {
    let (mut rows, recurrent) = mixers.lend(n)?;
    if let Some(d) = draft {
        rows.extend(d.lend(n)?);
    }
    Ok((rows, recurrent))
}

impl Body {
    /// Refused by name: a state between a verify and its take-back (the stores stand past the
    /// committed position, and the residency rule has not been told the rows kept).
    fn refuse_state(&self, what: &str) -> Result<(), GpuError> {
        if self.unkept.is_some() {
            return Err(shape(format!(
                "{what} between a verify and its take-back: the stores stand past the committed \
                 position"
            )));
        }
        Ok(())
    }

    /// What a state of this load belongs to, refused by name where the file named no first shard.
    fn identity(&self) -> Result<&Identity, GpuError> {
        self.who
            .as_ref()
            .ok_or_else(|| shape("this load's file names no first shard to identify a state by"))
    }

    /// What every save takes before its copy: the refusals above, the stores standing at `pos`
    /// (a call that failed part-way leaves them elsewhere), the checkpoints' pick for `pos` as
    /// the points, the stores lent, and `take` (the copy) run on them.
    fn take_state<R>(
        &mut self,
        pos: u32,
        take: impl FnOnce(
            &Identity,
            &Lent<'_, '_, '_>,
            Vec<(u32, ())>,
            &Checkpoints,
        ) -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        self.refuse_state("a snapshot")?;
        if pos == 0 {
            return Err(shape("a sequence of 0 positions has no state to save"));
        }
        if self.held != pos {
            return Err(shape(format!(
                "a snapshot at {pos} on stores that hold {} (a call failed part-way: cut back to \
                 a checkpoint or reset first)",
                if self.held == u32::MAX {
                    "no position".to_owned()
                } else {
                    format!("{} positions", self.held)
                }
            )));
        }
        let points: Vec<(u32, ())> = self
            .ckpt
            .save_points(pos)
            .into_iter()
            .map(|p| (p, ()))
            .collect();
        let Body {
            mixers,
            draft,
            ckpt,
            who,
            ..
        } = self;
        let who = who
            .as_ref()
            .ok_or_else(|| shape("this load's file names no first shard to identify a state by"))?;
        let (mut positional, mut recurrent) = lend(mixers, draft, pos as usize)?;
        let lent = Lent {
            positional: &mut positional,
            recurrent: &mut recurrent,
        };
        take(who, &lent, points, ckpt)
    }

    /// The first `ask` positions of `s` (or the nearest point below, `at`:
    /// [`SeqState::keep_point`]) put back on the empty model ([`SeqState::load_prefix`]): the
    /// state a whole put-back and a cut to `at` leave. Only the rows of the first `at`
    /// positions go to the card, the points up to `at` are the checkpoints'. Returns `at`.
    /// Refused by name, nothing copied, for another model's state or layout and onto a model
    /// that is not empty.
    fn load_state(&mut self, gpu: &Gpu, s: &Seq5, ask: u32) -> Result<u32, GpuError> {
        self.refuse_state("a resume")?;
        if self.held != 0 {
            return Err(shape(format!(
                "a resume onto stores at {}: reset first",
                self.held
            )));
        }
        let n = s.positions();
        let Body {
            mixers,
            draft,
            ckpt,
            who,
            ..
        } = self;
        let who = who
            .as_ref()
            .ok_or_else(|| shape("this load's file names no first shard to identify a state by"))?;
        let at = {
            let (mut positional, mut recurrent) = lend(mixers, draft, n as usize)?;
            let mut lent = Lent {
                positional: &mut positional,
                recurrent: &mut recurrent,
            };
            s.state
                .load_prefix(gpu.stream(), who, &mut lent, ckpt, ask)?
                .at
        };
        self.stand(gpu, at)?;
        Ok(at)
    }

    /// The model standing at `at` positions its rows and stores were just put on. With
    /// [`skip_gdp`] set the GDP blocks' rings and states are zeroed again: the FAIL-first of a
    /// restore that left them out. An armed draft's last row is zeroed ([`Draft::clear_last`]).
    fn stand(&mut self, gpu: &Gpu, at: u32) -> Result<(), GpuError> {
        if self.skip_gdp {
            self.mixers.reset(gpu)?;
        }
        if let Some(d) = self.draft.as_mut() {
            let all = if self.skip_draft { at as usize } else { 1 };
            d.clear_last(gpu.stream(), (at as usize, all))?;
        }
        self.held = at;
        self.verified = None;
        Ok(())
    }
}

/// A gate's FAIL-first: with `skip` a state's put-back leaves each GDP block's conv ring and
/// recurrent state zeroed, a fresh sequence's, where its rows are the state's.
pub fn skip_gdp(m: &mut GpuModel<Body>, skip: bool) -> Result<(), GpuError> {
    m.body_parts(WHAT)?.2.skip_gdp = skip;
    Ok(())
}

/// A gate's FAIL-first: with `skip` a state's put-back leaves every row of the armed draft's cache
/// zeroed, where its rows are the state's.
pub fn skip_draft(m: &mut GpuModel<Body>, skip: bool) -> Result<(), GpuError> {
    m.body_parts(WHAT)?.2.skip_draft = skip;
    Ok(())
}

/// The armed draft's row of the model's last position zeroed, as a put-back leaves it: what a gate
/// does to the walk that never stopped before it compares the two. Refused by name with no draft.
pub fn clear_draft_last(m: &mut GpuModel<Body>) -> Result<(), GpuError> {
    let pos = m.pos() as usize;
    let (gpu, _, body) = m.body_parts(WHAT)?;
    body.draft_mut()?.clear_last(gpu.stream(), (pos, 1))
}

/// Refused by name on a poisoned model.
fn healthy(m: &GpuModel<Body>) -> Result<(), GpuError> {
    match m.poisoned() {
        Some(fault) => Err(GpuError::Poisoned { what: WHAT, fault }),
        None => Ok(()),
    }
}

/// The sequence state on the host ([`Seq5`], the module doc): the rows below `m`'s position, the
/// GDP stores there and at the checkpoints' points, copied on the engine stream. Refused by name
/// on a poisoned model, at 0 positions, between a verify and its take-back, and after a call that
/// failed part-way.
pub fn seq_save(m: &mut GpuModel<Body>) -> Result<Seq5, GpuError> {
    healthy(m)?;
    let pos = m.pos();
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let stream = gpu.stream();
    let state = body.take_state(pos, |who, lent, points, ckpt| {
        SeqState::save(stream, who.clone(), pos, lent, (), points, ckpt)
    })?;
    Ok(Seq5 {
        state: Arc::new(state),
    })
}

/// A state [`seq_save_async`] saved with the copy still in flight, or [`NoRoom`].
pub type SavedAsync = Result<(Seq5, Pending<()>), NoRoom>;

/// [`seq_save`] whose copy runs on `lane`'s stream into its pinned staging and whose call returns
/// once it is enqueued ([`SeqState::save_async`]): the state and its copy in flight, whose front
/// (the module doc) a call that keeps the sequence to its last point waits for, and any other for
/// what it reads of the card; or [`NoRoom`], nothing begun, when the staging holds no free extent for it. Refused
/// by name as [`seq_save`] refuses.
pub fn seq_save_async(m: &mut GpuModel<Body>, lane: &SaveLane) -> Result<SavedAsync, GpuError> {
    healthy(m)?;
    let pos = m.pos();
    let (gpu, _, body) = m.body_parts(WHAT)?;
    let engine = gpu.stream();
    let pending = body.take_state(pos, |who, lent, points, ckpt| {
        let keeps = points.last().map_or(pos, |&(at, ())| at);
        let streams = Streams {
            lane,
            engine,
            front: Some(Front {
                keeps,
                rows: keeps.saturating_sub(1),
            }),
        };
        SeqState::save_async(streams, who.clone(), pos, lent, (), points, ckpt)
    })?;
    Ok(pending.map(|pending| {
        let state = pending.shared();
        (Seq5 { state }, pending)
    }))
}

/// A save lane on `m`'s card sized to `limit` pinned bytes of states ([`SaveLane::new`]):
/// load-time only.
pub fn seq_lane(m: &mut GpuModel<Body>, limit: u64) -> Result<SaveLane, GpuError> {
    let (gpu, _, _) = m.body_parts(WHAT)?;
    SaveLane::new(gpu.context(), limit)
}

/// The sequence state of `m` written to `w` in the byte form [`Seq5::put`] writes, straight from
/// the card and the checkpoints' host slots, a bounded chunk at a time ([`SeqState::put_save`]):
/// no copy of the state is held on the host, and the model is as it was. Everything
/// [`seq_save`] refuses is refused before the first byte.
pub fn seq_put(m: &mut GpuModel<Body>, w: &mut Put<'_>) -> Result<(), Fail> {
    healthy(m).map_err(Fail::card)?;
    let pos = m.pos();
    let (gpu, _, body) = m.body_parts(WHAT).map_err(Fail::card)?;
    let stream: &CudaStream = gpu.stream();
    body.take_state(pos, |who, lent, points, ckpt| {
        let live = Live {
            current: &(),
            points: &points,
            ckpt,
        };
        Ok(SeqState::put_save(w, stream, who, pos, lent, live, |_| {
            Ok(())
        }))
    })
    .map_err(Fail::card)?
}

/// The state [`Seq5::put`] or [`seq_put`] wrote, read for `m`'s load and the model untouched:
/// refused by name for a state of another model, card or context ([`Identity`]) and for a stream
/// that is not one. The layout against the model's own stores is [`seq_resume_prefix`]'s to
/// check.
pub fn seq_take(m: &GpuModel<Body>, r: &mut Take<'_>) -> Result<Seq5, Fail> {
    let who = m
        .body(WHAT)
        .and_then(Body::identity)
        .map_err(Fail::Refused)?;
    SeqState::<()>::take(r, who).map(|state| Seq5 {
        state: Arc::new(state),
    })
}

/// The state [`Seq5::put`] or [`seq_put`] wrote, read from `r` and put into `m`'s sequence as it
/// is read, a bounded chunk at a time ([`SeqState::take_state_head`],
/// [`bloomery_gpu::checkpoint::saved::StateHead::take_arrays`]): no copy of the state is held on
/// the host. The skeleton of [`restore_streamed`]: the header and the layout against the model's
/// stores are read and checked first, a refusal or a failure of the stream there leaving the
/// model untouched; then the model is reset and the arrays go to the card as they are read; the
/// model stands at the state's positions only after the stream ended where it must. The
/// positions put back.
pub fn seq_restore(m: &mut GpuModel<Body>, r: &mut Take<'_>) -> Result<u32, Fail> {
    restore_streamed(
        m,
        r,
        |m, r| {
            healthy(m).map_err(Fail::card)?;
            let (_, _, body) = m.body_parts(WHAT).map_err(Fail::card)?;
            body.refuse_state("a restore").map_err(Fail::Refused)?;
            let who = body.identity().map_err(Fail::Refused)?.clone();
            let head = SeqState::<()>::take_state_head(r, &who)?;
            let Body {
                mixers,
                draft,
                ckpt,
                ..
            } = body;
            let (mut positional, mut recurrent) =
                lend(mixers, draft, head.positions() as usize).map_err(Fail::Refused)?;
            let lent = Lent {
                positional: &mut positional,
                recurrent: &mut recurrent,
            };
            head.check(&lent, ckpt).map_err(Fail::Refused)?;
            Ok(head)
        },
        |m, r, head| {
            let (gpu, _, body) = m.body_parts(WHAT).map_err(Fail::card)?;
            let Body {
                mixers,
                draft,
                ckpt,
                ..
            } = body;
            let (mut positional, mut recurrent) =
                lend(mixers, draft, head.positions() as usize).map_err(Fail::card)?;
            let mut lent = Lent {
                positional: &mut positional,
                recurrent: &mut recurrent,
            };
            head.take_arrays(r, gpu.stream(), &mut lent, ckpt)
        },
        |m, head, ()| {
            let n = head.positions();
            m.run_rows(n as usize, WHAT, |gpu, _, body, _, _| {
                body.stand(gpu, n)?;
                Ok(false)
            })
            .map_err(Fail::card)?;
            Ok(n)
        },
    )
}

/// The host bytes a sequence save would hold, without reading the card.
pub fn seq_save_bytes(m: &mut GpuModel<Body>) -> Result<u64, GpuError> {
    let pos = m.pos();
    let (_, _, body) = m.body_parts(WHAT)?;
    let points = body.ckpt.save_points(pos).len();
    let Body { mixers, draft, .. } = body;
    let (mut positional, mut recurrent) = lend(mixers, draft, pos as usize)?;
    Lent {
        positional: &mut positional,
        recurrent: &mut recurrent,
    }
    .bytes(points)
}

/// Replace `m`'s sequence with `s`, which [`seq_save`] took of this load: [`seq_resume_prefix`]
/// of every position.
pub fn seq_resume(m: &mut GpuModel<Body>, s: &Seq5) -> Result<(), GpuError> {
    seq_resume_prefix(m, s, s.positions()).map(drop)
}

/// [`seq_resume`] of the first `n` positions of `s` the state can be cut to
/// ([`Seq5::keep_point`]): the model stands at that many, which it returns, as a whole resume
/// and a cut to it leave it, with only those positions' rows moved to the card. The model is
/// reset first unless it is empty. Refused by name as the module doc says, and for a prefix of
/// no positions (reset the model instead). `s`'s copy must have landed.
pub fn seq_resume_prefix(m: &mut GpuModel<Body>, s: &Seq5, n: u32) -> Result<u32, GpuError> {
    healthy(m)?;
    let at = s.keep_point(n);
    if at == 0 {
        return Err(shape(format!(
            "a prefix of 0 positions of a state of {} (asked {n}): reset the model instead",
            s.positions()
        )));
    }
    if m.pos() != 0 {
        m.reset()?;
    }
    m.run_rows(at as usize, WHAT, |gpu, _, body, _, _| {
        let put = body.load_state(gpu, s, n)?;
        if put != at {
            return Err(shape(format!(
                "a prefix of {at} positions put back as {put}"
            )));
        }
        Ok(false)
    })?;
    Ok(at)
}

/// The host bytes a state of `positions` positions with `points` carried points holds on a load
/// of the model `hp` describes ([`Seq5::bytes`]'s terms at plan time): every DSA block's rows of
/// the positions (the indexer's key words, the K and V planes' codes and scales) and the GDP
/// blocks' conv ring and recurrent state, once for the state's own position and once a point. Under
/// a `draft` the next-token block's rows too, one DSA block more.
pub fn seq_bytes(
    hp: &Hparams,
    positions: usize,
    (points, draft): (usize, bool),
) -> Result<u64, GpuError> {
    let g = gdp_shape(
        hp.gdp.n_v_heads,
        (hp.gdp.qk_dim, hp.gdp.v_dim),
        hp.gdp.steps,
    )?;
    let (mut gdp, mut dsa) = (0u64, u64::from(draft));
    for b in hp.layout.blocks() {
        match b.mixer {
            MixerKind::Gdp => gdp += 1,
            MixerKind::Dsa => dsa += 1,
        }
    }
    let word = size_of::<u32>() as u64;
    let half = size_of::<u16>() as u64;
    let row = KEY_WORDS_M5 as u64 * word
        + 2 * ((HEAD_256 / 4) as u64 * word + (HEAD_256 / 32) as u64 * half);
    let one = gdp * (g.ring_len() + g.state_len()) as u64 * size_of::<f32>() as u64;
    Ok(dsa * positions as u64 * row + one * (1 + points as u64))
}
