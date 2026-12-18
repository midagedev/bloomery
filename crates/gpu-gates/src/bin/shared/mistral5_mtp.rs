//! The next-token draft's greedy walk the Mistral 5 runners share (`gate_mistral5_real`, `generate_mistral5 --draft-mtp`):
//! windows of the file's next-token block's drafts ([`Body::draft`]) verified by the trunk ([`Body::verify`]) and taken back to
//! the rows they earned ([`GpuModel::rollback`]), with the drafts kept at each depth. With the verify and the take-back exact,
//! the walk's ids are the plain walk's whatever the drafts, and the step after them bit for bit the plain walk's.

use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_mistral5::body::Body;

use crate::mistral5_drafts::{Greedy, Start};

/// The drafts a walk proposed and kept at each depth (index `j`: the window's draft `j + 1`).
#[derive(Clone, Debug, Default)]
pub struct Acceptance {
    pub proposed: Vec<usize>,
    pub kept: Vec<usize>,
}

impl Acceptance {
    /// The share of depth `j`'s proposals kept (0 where none was proposed).
    #[must_use]
    pub fn rate(&self, j: usize) -> f64 {
        match (self.proposed.get(j), self.kept.get(j)) {
            (Some(&p), Some(&k)) if p > 0 => k as f64 / p as f64,
            _ => 0.0,
        }
    }

    /// One line of the rates by depth, `d1=0.712 d2=0.501 ...`.
    #[must_use]
    pub fn line(&self) -> String {
        (0..self.proposed.len())
            .map(|j| format!("d{}={:.3}", j + 1, self.rate(j)))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// The next-token draft's windows over a greedy walk ([`Body::draft`], [`Body::verify`]): each
/// window refreshes the draft's rows the last verify kept (the prompt's last row at first), takes
/// its drafts, verifies them with the last id and keeps the rows they earned.
pub struct MtpWalk {
    /// The first position of the rows to refresh and the token after each.
    refresh: (u32, Vec<u32>),
    pub windows: usize,
    /// Windows by rows kept (index = rows kept, `0 ..= k + 1`).
    pub kept: Vec<usize>,
    pub acc: Acceptance,
}

impl MtpWalk {
    /// The walk after a prompt whose argmax is `first`: the prompt's last row waits for it.
    #[must_use]
    pub fn after_prompt(model: &GpuModel<Body>, first: u32, k: usize) -> MtpWalk {
        MtpWalk {
            refresh: (model.pos().saturating_sub(1), vec![first]),
            windows: 0,
            kept: vec![0; k + 2],
            acc: Acceptance {
                proposed: vec![0; k],
                kept: vec![0; k],
            },
        }
    }

    /// One window after the walk's last id `last`: `k` drafts (at most `room`, the ids still owed),
    /// the verify of `last` and the drafts, the take-back to the rows they earned. The ids it
    /// earned, `1 ..= k + 1` of them, at most `room`. The model needs verifies of `k + 1` rows
    /// armed ([`Body::arm_verify`]) and the draft ([`Body::arm_draft`]).
    pub fn window(
        &mut self,
        model: &mut GpuModel<Body>,
        last: u32,
        (k, room): (usize, usize),
    ) -> Result<Vec<u32>, GpuError> {
        let kk = k.min(room);
        if kk == 0 {
            return Err(GpuError::shape(
                "mistral5_drafts::MtpWalk",
                "a window of no drafts (no ids owed)",
            ));
        }
        let drafts = Body::draft(model, self.refresh.0, &self.refresh.1, kk)?;
        let mut rows = Vec::with_capacity(kk + 1);
        rows.push(last);
        rows.extend_from_slice(&drafts);
        let p0 = model.pos();
        let best = Body::verify(model, &rows)?;
        let mut earned = 1;
        while earned < rows.len() && best[earned - 1] == rows[earned] {
            earned += 1;
        }
        for j in 0..kk {
            self.acc.proposed[j] += 1;
            if j + 1 < earned {
                self.acc.kept[j] += 1;
            }
        }
        let take = earned.min(room);
        model.rollback(p0 + take as u32)?;
        self.kept[earned] += 1;
        self.windows += 1;
        self.refresh = (p0, best[..take].to_vec());
        Ok(best[..take].to_vec())
    }
}

/// The walk's `start`, then greedy windows of the next-token draft's `k` drafts to `n` ids, then
/// the step of the last id: with the verify and the take-back exact, the ids are the plain walk's
/// whatever the drafts, and the step after them bit for bit the plain walk's.
pub fn greedy_mtp(
    model: &mut GpuModel<Body>,
    start: Start<'_>,
    n: usize,
    k: usize,
) -> Result<(Greedy, Acceptance), GpuError> {
    let mut out = vec![start(model)?];
    let mut walk = MtpWalk::after_prompt(model, out[0], k);
    while out.len() < n {
        let got = walk.window(model, out[out.len() - 1], (k, n - out.len()))?;
        out.extend_from_slice(&got);
    }
    model.step(&[out[n - 1]])?;
    Ok((
        Greedy {
            ids: out,
            logits: model.logits()?,
            windows: walk.windows,
            kept: walk.kept,
        },
        walk.acc,
    ))
}
