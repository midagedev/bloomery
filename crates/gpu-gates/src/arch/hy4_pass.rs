//! The placed prompt pass a Hy4-flash placed load opens beside its step: the widest of the body's
//! pass shapes (on a load that keeps every routed expert on the card of [`whole_shapes`]; else of
//! [`SHAPES`]: the widest walk of several units, then fewer units, then one unit of
//! fewer rows) whose bytes the stage card's room holds as the prompt reserve; a load whose prompt
//! calls stream their host experts (`BLOOMERY_XSTREAM=split`) reserves the stream's ring at its
//! floor beside it: inputs that carry the ring ([`with_ring`]) keep it in every shape's inputs
//! ([`inputs_for`]), and plain inputs take it by [`streaming_for`].
//! `bloomery-serve --model hy4` and `gate_hy4_pp` pick their shape here ([`pick`]'s `attempt` is the
//! caller's plan of a shape). The family hangs no expert tier card, so every shape plans on one
//! machine. The chunks' attention is `BLOOMERY_PROMPT_ATTENTION`'s ([`bloomery_levers::prompt_attention`]),
//! so a shape's bytes are those of the launches that run.

use bloomery_gpu_hy4::{PassShape, SHAPES, pass_bytes, pass_host_bytes, whole_shapes};
use model::arch::hy4::place::{PlaceError, PlanInputs, stream_ring};
use model::placement::Machine;

use crate::GateError;
use crate::pass_pick;

/// The shape a plan holds, and the narrowest wider shape refused with the bytes it fell short by
/// (`None` when the widest shape fit).
pub type Picked = pass_pick::Picked<PassShape>;

/// Why no shape is picked.
pub use pass_pick::NoShape;

/// `inputs` for the plan of a pass of `shape` at `ctx` positions: the shape's bytes
/// ([`pass_bytes`]) the prompt reserve, its page-locked bytes ([`pass_host_bytes`]) the host's
/// prompt term, and the stream's ring where `inputs` carry one ([`PlanInputs::with_pass_reserve`]).
pub fn inputs_for(
    inputs: &PlanInputs,
    ctx: usize,
    shape: PassShape,
) -> Result<PlanInputs, GateError> {
    Ok(inputs
        .clone()
        .with_pass_reserve(pass_bytes(&inputs.hp, ctx, shape)?)
        .with_prompt_host(pass_host_bytes(&inputs.hp, ctx, shape)?))
}

/// `inputs` for a load whose prompt calls stream their host experts: the stream's ring at its
/// floor ([`stream_ring`], [`PlanInputs::streaming`]), which the pass's inputs keep ([`inputs_for`]).
pub fn with_ring(inputs: PlanInputs) -> Result<PlanInputs, GateError> {
    let ring = stream_ring(&inputs)?;
    Ok(inputs.streaming(ring))
}

/// [`inputs_for`] for a load whose prompt calls stream their host experts: the stream's ring at
/// its floor beside the pass's bytes, `inputs` plain.
pub fn streaming_for(
    inputs: &PlanInputs,
    ctx: usize,
    shape: PassShape,
) -> Result<PlanInputs, GateError> {
    inputs_for(&with_ring(inputs.clone())?, ctx, shape)
}

/// A shape's name in the pick's lines: its rows, its units when a walk holds several, and the word of
/// its attention.
#[must_use]
pub fn shape_name(s: PassShape) -> String {
    let attention = s.attention.word();
    match s.units {
        1 => format!("{} rows, attention {attention}", s.rows),
        u => format!("{u} units of {} rows, attention {attention}", s.rows),
    }
}

/// The widest of [`whole_shapes`] the plan holds with every routed expert on the card
/// ([`PlanInputs::card_whole`]); else the widest of [`SHAPES`] whose pass the plan holds at `ctx` on
/// `machine` ([`pass_pick::pick`]): each shape's [`inputs_for`], planned by `attempt`. What refused a
/// whole load's shape is no refusal of the pick: a plan that cannot stand is named by the shapes
/// after it.
pub fn pick(
    inputs: &PlanInputs,
    ctx: usize,
    machine: &Machine,
    attempt: &dyn Fn(&PlanInputs, &Machine) -> Result<(), PlaceError>,
) -> Result<Result<Picked, NoShape>, GateError> {
    let attention = bloomery_levers::prompt_attention()?;
    let mut wider = None;
    let shapes = whole_shapes(machine.unified().is_some());
    for shape in shapes.map(|s| s.attending(attention)) {
        let whole = inputs_for(inputs, ctx, shape)?.card_whole();
        match attempt(&whole, machine) {
            Ok(()) => return Ok(Ok(Picked { shape, wider })),
            // The experts the shape's bytes would send to the host are what the card is short of.
            Err(PlaceError::HostExperts { host: short } | PlaceError::PromptOver { short, .. }) => {
                wider = Some((shape, short));
            }
            Err(_) => {}
        }
    }
    pass_pick::pick(
        SHAPES.map(|s| s.attending(attention)),
        ctx,
        &shape_name,
        &|s| Ok((inputs_for(inputs, ctx, s)?, machine.clone())),
        attempt,
    )
}
