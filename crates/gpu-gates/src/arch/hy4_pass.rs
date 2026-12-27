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

use bloomery_gpu_hy4::{
    PASS_ROWS, PassShape, SHAPES, WIDE_SHAPE, pass_bytes, pass_host_bytes, whole_shapes,
};
use bloomery_levers::{Levers, PromptAttention, PromptLast};
use model::arch::hy4::bulk::bulk_host_bytes;
use model::arch::hy4::place::{PlaceError, PlanInputs, stream_ring};
use model::placement::Machine;

use crate::GateError;
use crate::pass_pick;

/// The shape a plan holds.
#[derive(Clone, Debug)]
pub struct Picked {
    pub shape: PassShape,
    /// The narrowest wider shape refused, with the bytes it fell short by (`None` when the widest
    /// shape fit).
    pub wider: Option<(PassShape, u64)>,
    /// The line a load prints where the machine's widest unit ([`WIDE_SHAPE`]) was given up: the unit
    /// and what refused it. `None` where the pick is that unit, and on a card with its own memory,
    /// which is never offered it.
    pub given_up: Option<String>,
}

/// Why no shape is picked.
pub use pass_pick::NoShape;

/// `inputs` for the plan of a pass of `shape` at `ctx` positions: the shape's bytes
/// ([`pass_bytes`]) the prompt reserve, its page-locked bytes ([`pass_host_bytes`]) and those of a long
/// prompt's walks ([`bulk_staging`]) the host's prompt term, and the stream's ring where `inputs` carry
/// one ([`PlanInputs::with_pass_reserve`]).
pub fn inputs_for(
    inputs: &PlanInputs,
    ctx: usize,
    shape: PassShape,
) -> Result<PlanInputs, GateError> {
    let staged = pass_host_bytes(&inputs.hp, ctx, shape)? + bulk_staging(inputs, shape)?;
    Ok(inputs
        .clone()
        .with_pass_reserve(pass_bytes(&inputs.hp, ctx, shape)?)
        .with_prompt_host(staged))
}

/// The host bytes a load of `shape` holds for the walks of whole layers ([`bulk_host_bytes`]): 0 under
/// `BLOOMERY_BULK_PROMPT=off`, and for a shape of units no host union reads, which only a load with every
/// routed expert on the card takes.
pub fn bulk_staging(inputs: &PlanInputs, shape: PassShape) -> Result<u64, GateError> {
    let levers = Levers::from_env().map_err(|e| e.to_string())?;
    if shape.rows > PASS_ROWS || levers.bulk_prompt() == Some(false) {
        return Ok(0);
    }
    Ok(bulk_host_bytes(inputs)?)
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

/// A shape's name in the pick's lines: its rows, its units when a walk holds several, the word of its
/// attention, and the prompt's last id where it runs as a step of its own.
#[must_use]
pub fn shape_name(s: PassShape) -> String {
    let attention = s.attention.word();
    let units = match s.units {
        1 => String::new(),
        u => format!("{u} units of "),
    };
    let last = match s.last {
        PromptLast::Pass => "",
        PromptLast::Step => ", last id in a step of its own",
    };
    format!("{units}{} rows, attention {attention}{last}", s.rows)
}

/// The widest of [`whole_shapes`] the plan holds with every routed expert on the card
/// ([`PlanInputs::card_whole`]); else the widest of [`SHAPES`] whose pass the plan holds at `ctx` on
/// `machine` ([`pass_pick::pick`]): each shape's [`inputs_for`], planned by `attempt`. What refused a
/// whole load's shape is no refusal of the pick: a plan that cannot stand is named by the shapes
/// after it. The words of the shape are the process's (`BLOOMERY_PROMPT_ATTENTION`,
/// `BLOOMERY_PROMPT_LAST`).
pub fn pick(
    inputs: &PlanInputs,
    ctx: usize,
    machine: &Machine,
    attempt: &dyn Fn(&PlanInputs, &Machine) -> Result<(), PlaceError>,
) -> Result<Result<Picked, NoShape>, GateError> {
    let words = (
        bloomery_levers::prompt_attention()?,
        bloomery_levers::prompt_last()?,
    );
    pick_worded(words, inputs, ctx, machine, attempt)
}

/// [`pick`] under the given words: every shape it tries carries both.
pub fn pick_worded(
    (attention, last): (PromptAttention, PromptLast),
    inputs: &PlanInputs,
    ctx: usize,
    machine: &Machine,
    attempt: &dyn Fn(&PlanInputs, &Machine) -> Result<(), PlaceError>,
) -> Result<Result<Picked, NoShape>, GateError> {
    let (mut wider, mut given_up) = (None, None);
    let worded = |s: PassShape| s.attending(attention).ending(last);
    for shape in whole_shapes(machine.unified().is_some()).map(worded) {
        let whole = inputs_for(inputs, ctx, shape)?.card_whole();
        let refused = match attempt(&whole, machine) {
            Ok(()) => {
                return Ok(Ok(Picked {
                    shape,
                    wider,
                    given_up,
                }));
            }
            Err(e) => e,
        };
        if shape.rows == WIDE_SHAPE.rows {
            given_up = Some(format!(
                "prompt pass: units of {} rows given up: {refused}",
                shape.rows
            ));
        }
        // The experts the shape's bytes would send to the host are what the card is short of.
        if let PlaceError::HostExperts { host: short } | PlaceError::PromptOver { short, .. } =
            refused
        {
            wider = Some((shape, short));
        }
    }
    let picked = pass_pick::pick(
        SHAPES.map(worded),
        ctx,
        &shape_name,
        &|s| Ok((inputs_for(inputs, ctx, s)?, machine.clone())),
        attempt,
    )?;
    Ok(picked.map(|pass_pick::Picked { shape, wider }| Picked {
        shape,
        wider,
        given_up,
    }))
}
