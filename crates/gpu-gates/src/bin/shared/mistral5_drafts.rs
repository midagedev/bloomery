//! The drafted greedy walk the Mistral 5 runners share (`gate_mistral5_body` on the cut, `gate_mistral5_real` on the whole
//! model, `generate_mistral5 --draft-check`): a greedy walk taken again as verifies of `k + 1` rows ([`Body::verify`]) whose
//! drafts are the walk's own next ids with some made wrong on a fixed pattern ([`wrong`]), each verify taken back to the rows
//! it earned ([`GpuModel::rollback`]). With the verify the steps' arithmetic and the take-back exact, the walk's ids are the
//! plain walk's and the step after them is bit for bit the plain walk's.

use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_mistral5::body::Body;

/// How a walk starts: the model reset and the prompt run (as steps or as the load's pass), its argmax returned. The plain
/// walk and the drafted walk it is judged against start the same way.
pub type Start<'a> = &'a mut dyn FnMut(&mut GpuModel<Body>) -> Result<u32, GpuError>;

/// A greedy walk from a prompt: its ids (the prompt's argmax first), the logits of the step of its last id, and for a
/// drafted walk its windows and how many kept each count of rows (index = rows kept, `0 ..= k + 1`).
pub struct Greedy {
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub windows: usize,
    pub kept: Vec<usize>,
}

/// Draft `j` of the window whose first id is output `i` is made wrong: `(5 i + j) mod 11 = 0`. A window of up to six drafts
/// may be all right, so every row count up to seven is earned on a long enough walk; one of a single draft is wrong at
/// every eleventh output.
#[must_use]
pub fn wrong(i: usize, j: usize) -> bool {
    (5 * i + j).is_multiple_of(11)
}

/// The walk's `start`, greedy steps to `n` ids, then the step of the last id.
pub fn greedy_steps(
    model: &mut GpuModel<Body>,
    start: Start<'_>,
    n: usize,
) -> Result<Greedy, GpuError> {
    let mut out = vec![start(model)?];
    while out.len() < n {
        let next = model.step(&[out[out.len() - 1]])?;
        out.push(next);
    }
    model.step(&[out[n - 1]])?;
    Ok(Greedy {
        ids: out,
        logits: model.logits()?,
        windows: 0,
        kept: Vec::new(),
    })
}

/// The walk's `start`, then `plain`'s ids walked as verifies of `k + 1` rows: the last id and `k`
/// drafts, `plain`'s next ids with the [`wrong`] ones made wrong (the id with its low bit flipped); each verify taken back
/// to the rows it earned, never past `plain`'s count; then the step of the last id. The model needs verifies of `k + 1`
/// rows armed ([`Body::arm_verify`]).
pub fn greedy_drafted(
    model: &mut GpuModel<Body>,
    start: Start<'_>,
    plain: &[u32],
    k: usize,
) -> Result<Greedy, GpuError> {
    let n = plain.len();
    let mut out = vec![start(model)?];
    let (mut windows, mut kept) = (0, vec![0; k + 2]);
    while out.len() < n {
        let i = out.len() - 1;
        let mut rows = vec![out[i]];
        for j in 0..k {
            let id = plain.get(i + 1 + j).copied().unwrap_or(0);
            rows.push(if wrong(i, j) { id ^ 1 } else { id });
        }
        let p0 = model.pos();
        let best = Body::verify(model, &rows)?;
        let mut earned = 1;
        while earned < rows.len() && best[earned - 1] == rows[earned] {
            earned += 1;
        }
        let take = earned.min(n - 1 - i);
        model.rollback(p0 + take as u32)?;
        out.extend_from_slice(&best[..take]);
        kept[earned] += 1;
        windows += 1;
    }
    model.step(&[out[n - 1]])?;
    Ok(Greedy {
        ids: out,
        logits: model.logits()?,
        windows,
        kept,
    })
}
