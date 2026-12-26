//! The sequence state of a body that can be cut at its checkpoints alone ([`PointSeq`]): what a server's
//! prompt cache holds for a session it switches away from, and puts back when the session returns.
//!
//! Such a body keeps stores of one position (a recurrent state, a conv ring) and the last rows of a ring
//! ([`super::RingWindow`]) beside its rows by position. The body lists them ([`PointBody::lend`]) and says
//! what readies its by-position stores and what follows a put-back; this owner copies them through the
//! shared state ([`SeqState`]'s windowed entries, [`super::saved::window`]) and holds the rules every such
//! body shares, as [`super::planes`] does for a body of planes alone:
//! - a save is refused by name on a poisoned model, at 0 positions and on stores a failed call left between
//!   positions; a cut that still waits for its copy is carried out first, so the stores hold the state's
//!   position; a device fault that work or the copy raised is the save's error and the model's poison, read
//!   after the copy, so no state of faulted stores is kept;
//! - it carries the points a later request is likely to go back to ([`super::Checkpoints::save_points`]:
//!   the first, each anchor, the start of the last user's turn and the last), so another conversation under
//!   the same opening can start from it, and an edit of the last message too;
//! - a put-back is refused by name, nothing copied, for another model's state, another layout, or a prefix
//!   under every point; the model is reset first unless it is empty, then stands at the position put back.

use std::marker::PhantomData;
use std::sync::Arc;

use cuda_core::DeviceBuffer;

use super::Checkpoints;
use super::bytes::{Fail, Put, Take};
use super::restore::restore_streamed;
use super::saved::window::WindowRows;
use super::saved::{Identity, Lent, SeqState, SeqView, Spans};
use crate::model::ChainBody;
use crate::{Gpu, GpuError, GpuModel};

/// A body's stores of one sequence, lent for one call, in an order that is the body's alone and the same
/// on every call.
pub struct PointStores<'a> {
    /// What a state of this load belongs to.
    pub who: &'a Identity,
    /// The rows of the first positions asked for of every store by position.
    pub rows: Vec<Spans<'a>>,
    /// The checkpoints' stores ([`Checkpoints::lens`]).
    pub recurrent: Vec<&'a mut DeviceBuffer<f32>>,
    /// The rings whose last rows a point keeps, whole.
    pub planes: Vec<&'a mut DeviceBuffer<u16>>,
    pub ckpt: &'a mut Checkpoints,
}

/// What a body gives for its sequence to be saved and put back.
pub trait PointBody: ChainBody + 'static {
    /// What the state's refusals name.
    const WHAT: &'static str;

    /// Refused by name unless the stores hold `pos` positions once every waiting cut is carried out, which
    /// this does.
    fn settled(&mut self, gpu: &Gpu, pos: u32) -> Result<(), GpuError>;

    /// The stores by position backed for the first `n` positions, ahead of a put-back of that many.
    fn reach(&mut self, n: usize) -> Result<(), GpuError>;

    /// The stores, the rows of the first `n` positions of those by position. Refused by name when one is
    /// shorter.
    fn lend(&mut self, n: usize) -> Result<PointStores<'_>, GpuError>;

    /// After `n` positions were put back on an empty model: the body's own record stands at `n`.
    fn stand(&mut self, gpu: &Gpu, n: u32) -> Result<(), GpuError>;
}

/// A sequence state of the body `B` on the host ([`seq_save`]). Its kind is the body's.
pub struct PointSeq<B> {
    state: Arc<SeqState<WindowRows>>,
    body: PhantomData<fn() -> B>,
}

impl<B> PointSeq<B> {
    fn new(state: SeqState<WindowRows>) -> PointSeq<B> {
        PointSeq {
            state: Arc::new(state),
            body: PhantomData,
        }
    }

    /// The positions it holds.
    #[must_use]
    pub fn positions(&self) -> u32 {
        self.state.positions()
    }

    /// The host bytes it holds, the points' window rows with the arrays.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.state.bytes() + self.state.window_bytes()
    }

    /// The positions of the points it carries, ascending.
    #[must_use]
    pub fn points(&self) -> Vec<u32> {
        self.state.points()
    }

    /// The longest prefix of at most `n` positions a model holds right after the state is put back: its own
    /// position, or the nearest carried point at or below `n`, or none.
    #[must_use]
    pub fn keep_point(&self, n: u32) -> u32 {
        self.state.keep_point(n)
    }

    /// The state in the byte form of [`super::bytes`], which [`seq_take`] reads back.
    pub fn put(&self, w: &mut Put<'_>) -> Result<(), Fail> {
        self.state.put(w)
    }
}

impl<B: 'static> SeqView for PointSeq<B> {
    fn positions(&self) -> u32 {
        PointSeq::positions(self)
    }

    fn bytes(&self) -> usize {
        PointSeq::bytes(self)
    }

    fn keep_point(&self, n: u32) -> u32 {
        PointSeq::keep_point(self, n)
    }
}

fn shape<B: PointBody>(detail: impl Into<String>) -> GpuError {
    GpuError::shape(B::WHAT, detail)
}

fn healthy<B: PointBody>(m: &GpuModel<B>) -> Result<(), GpuError> {
    match m.poisoned() {
        Some(fault) => Err(GpuError::Poisoned {
            what: B::WHAT,
            fault,
        }),
        None => Ok(()),
    }
}

/// What every save does around its copy ([module doc](self)): the model's position, the points it carries
/// and the stores lent for them, handed to `copy` with the card, then the fault word read behind it.
fn take<B: PointBody, R>(
    m: &mut GpuModel<B>,
    copy: impl FnOnce(&Gpu, u32, &[u32], PointStores<'_>) -> Result<R, Fail>,
) -> Result<R, Fail> {
    m.settle_ahead(B::WHAT).map_err(Fail::card)?;
    healthy(m).map_err(Fail::card)?;
    let pos = m.pos();
    if pos == 0 {
        return Err(Fail::Refused(shape::<B>(
            "a sequence of 0 positions has no state to save",
        )));
    }
    let (gpu, _, body) = m.body_parts(B::WHAT).map_err(Fail::card)?;
    body.settled(gpu, pos).map_err(Fail::card)?;
    let stores = body.lend(pos as usize).map_err(Fail::card)?;
    let points = stores.ckpt.save_points(pos);
    let copied = copy(gpu, pos, &points, stores)?;
    m.settle_fault(B::WHAT).map_err(Fail::card)?;
    Ok(copied)
}

/// The sequence state on the host: the rows below `m`'s position and the stores there and at the points it
/// carries, copied on the engine stream. Refused by name as the module doc says.
pub fn seq_save<B: PointBody>(m: &mut GpuModel<B>) -> Result<PointSeq<B>, GpuError> {
    take(m, |gpu, pos, points, mut s| {
        let lent = Lent {
            positional: &mut s.rows,
            recurrent: &mut s.recurrent,
        };
        let on = (gpu.stream(), &mut s.planes[..]);
        SeqState::save_windowed(on, s.who.clone(), pos, &lent, points, s.ckpt).map_err(Fail::card)
    })
    .map(PointSeq::new)
    .map_err(|e| match e {
        Fail::Refused(e) | Fail::Card(e) => e,
        e => shape::<B>(e.to_string()),
    })
}

/// The sequence state of `m` written to `w` in the byte form [`PointSeq::put`] writes, the arrays straight
/// from the card and the checkpoints' slots a bounded chunk at a time, and the model as it was. Everything
/// [`seq_save`] refuses is refused before the first byte, but a device fault, read after the last one: what
/// `w` holds is no state then, as after any other error.
pub fn seq_put<B: PointBody>(m: &mut GpuModel<B>, w: &mut Put<'_>) -> Result<(), Fail> {
    take(m, |gpu, pos, points, mut s| {
        let lent = Lent {
            positional: &mut s.rows,
            recurrent: &mut s.recurrent,
        };
        let on = (gpu.stream(), &mut s.planes[..]);
        SeqState::put_save_windowed(w, on, s.who, pos, &lent, points, s.ckpt)
    })
}

/// The state [`PointSeq::put`] or [`seq_put`] wrote, read for `m`'s load and the model untouched: refused by
/// name for a state of another model, card or context and for a stream that is not one. The layout against
/// the model's own stores is [`seq_resume_prefix`]'s to check.
pub fn seq_take<B: PointBody>(m: &mut GpuModel<B>, r: &mut Take<'_>) -> Result<PointSeq<B>, Fail> {
    let (_, _, body) = m.body_parts(B::WHAT).map_err(Fail::Refused)?;
    let who = body.lend(0).map_err(Fail::Refused)?.who.clone();
    SeqState::<WindowRows>::take(r, &who).map(PointSeq::new)
}

/// The state [`PointSeq::put`] or [`seq_put`] wrote, read from `r` and put into `m`'s sequence as it is
/// read, a bounded chunk at a time: no copy of the state is held on the host. The positions put back.
///
/// The skeleton of [`restore_streamed`]: the header and the layout against the model's stores are read and
/// checked first, a refusal or a failure of the stream there leaving the model untouched; then the model is
/// reset, its stores backed for the state's positions and the arrays put there; the model stands only after
/// the stream ended where it must.
pub fn seq_restore<B: PointBody>(m: &mut GpuModel<B>, r: &mut Take<'_>) -> Result<u32, Fail> {
    restore_streamed(
        m,
        r,
        |m, r| {
            healthy(m).map_err(Fail::card)?;
            let (_, _, body) = m.body_parts(B::WHAT).map_err(Fail::card)?;
            let who = body.lend(0).map_err(Fail::Refused)?.who.clone();
            let head = SeqState::<WindowRows>::take_state_head(r, &who)?;
            let mut s = body
                .lend(head.positions() as usize)
                .map_err(Fail::Refused)?;
            let lent = Lent {
                positional: &mut s.rows,
                recurrent: &mut s.recurrent,
            };
            head.check_windowed(&lent, s.ckpt).map_err(Fail::Refused)?;
            Ok(head)
        },
        |m, r, head| {
            let n = head.positions() as usize;
            let (gpu, _, body) = m.body_parts(B::WHAT).map_err(Fail::card)?;
            body.reach(n).map_err(Fail::card)?;
            let mut s = body.lend(n).map_err(Fail::card)?;
            let mut lent = Lent {
                positional: &mut s.rows,
                recurrent: &mut s.recurrent,
            };
            let on = (gpu.stream(), &mut s.planes[..]);
            head.take_arrays_windowed(r, on, &mut lent, s.ckpt)?;
            let carried: Vec<u32> = head.points().iter().map(|&(p, _)| p).collect();
            s.ckpt.turn_carried(&carried).map_err(Fail::card)
        },
        |m, head, ()| {
            let n = head.positions();
            m.run_rows(n as usize, B::WHAT, |gpu, _, body, _, _| {
                body.stand(gpu, n)?;
                Ok(false)
            })
            .map_err(Fail::card)?;
            Ok(n)
        },
    )
}

/// The host bytes a sequence save would hold ([`PointSeq::bytes`]), without reading the card.
pub fn seq_save_bytes<B: PointBody>(m: &mut GpuModel<B>) -> Result<u64, GpuError> {
    let pos = m.pos();
    let (_, _, body) = m.body_parts(B::WHAT)?;
    let mut s = body.lend(pos as usize)?;
    let points = s.ckpt.save_points(pos).len();
    let rows = s.ckpt.window_bytes() * (1 + points as u64);
    Lent {
        positional: &mut s.rows,
        recurrent: &mut s.recurrent,
    }
    .bytes(points)
    .map(|n| n + rows)
}

/// Replace `m`'s sequence with `s`, which [`seq_save`] took of this load: [`seq_resume_prefix`] of every
/// position.
pub fn seq_resume<B: PointBody>(m: &mut GpuModel<B>, s: &PointSeq<B>) -> Result<(), GpuError> {
    seq_resume_prefix(m, s, s.positions()).map(drop)
}

/// [`seq_resume`] of the first `n` positions of `s` it can be cut to ([`PointSeq::keep_point`]): the model
/// stands at that many, which it returns, as a whole resume and a cut to it leave it, with those positions'
/// rows alone moved to the card. Refused by name as the module doc says.
pub fn seq_resume_prefix<B: PointBody>(
    m: &mut GpuModel<B>,
    s: &PointSeq<B>,
    n: u32,
) -> Result<u32, GpuError> {
    healthy(m)?;
    let at = s.keep_point(n);
    if at == 0 {
        return Err(shape::<B>(format!(
            "a prefix of 0 positions of a state of {} (asked {n}): reset the model instead",
            s.positions()
        )));
    }
    if m.pos() != 0 {
        m.reset()?;
    }
    m.run_rows(at as usize, B::WHAT, |gpu, _, body, _, _| {
        body.reach(at as usize)?;
        let mut on_card = body.lend(s.positions() as usize)?;
        let mut lent = Lent {
            positional: &mut on_card.rows,
            recurrent: &mut on_card.recurrent,
        };
        let on = (gpu.stream(), &mut on_card.planes[..]);
        let put = s
            .state
            .load_prefix_windowed(on, on_card.who, &mut lent, on_card.ckpt, n)?;
        if put != at {
            return Err(shape::<B>(format!(
                "a prefix of {at} positions put back as {put}"
            )));
        }
        on_card.ckpt.turn_carried(&s.points())?;
        body.stand(gpu, at)?;
        Ok(false)
    })?;
    Ok(at)
}
