//! The next-token draft's windows over one sequence ([`MtpWalk`]): the drafts of the file's
//! next-token block ([`Body::draft`]) verified by the trunk ([`Body::verify`]) and taken back to the
//! rows they earned ([`GpuModel::rollback`]), with the drafts kept at each depth ([`Acceptance`]).
//! With the verify and the take-back exact, a walk's ids are the plain walk's whatever the drafts,
//! and the step after them bit for bit the plain walk's. The runners (`generate_mistral5`,
//! `gate_mistral5_real`) and the server's seat walk the same windows.
//!
//! The draft refreshes its rows from the last trunk pass's readout rows (the rows a verify kept,
//! a step's row, or a prompt's last row), so the walk follows every trunk call of the sequence:
//! after a prompt ([`MtpWalk::prompted`]), a plain step ([`MtpWalk::stepped`]) or a cut
//! ([`MtpWalk::forget`], no row to refresh until the next trunk call). The draft only proposes:
//! a stale row of its own cache lowers what it earns, never what a window keeps.

use std::path::{Path, PathBuf};

use bloomery_gpu::{GpuError, GpuModel};
use gguf::Split;
use model::arch::mistral5::hparams::Hparams;

use super::Body;

/// What this file's errors name.
const WHAT: &str = "mistral5::MtpWalk";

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

/// The ids a window keeps of the verify's argmaxes `best` over the rows `rows` (`[last,
/// draft…]`): `earned`, one more than the drafts that match the argmax before them, and `take`,
/// the ids it hands on: at most `earned` and `room`, and none past the first id in `ends` (an
/// answer that ends there leaves the sequence its steps leave: the end id is never fed).
#[must_use]
pub fn kept_of(rows: &[u32], best: &[u32], room: usize, ends: &[u32]) -> (usize, usize) {
    let mut earned = 1;
    while earned < rows.len() && best[earned - 1] == rows[earned] {
        earned += 1;
    }
    let mut take = earned.min(room);
    if let Some(i) = best[..take].iter().position(|t| ends.contains(t)) {
        take = i + 1;
    }
    (earned, take)
}

/// The next-token draft's windows over a sequence ([`Body::draft`], [`Body::verify`]): each
/// window refreshes the draft's rows the last trunk call left (a verify's kept rows, a step's
/// row, the prompt's last row), takes its drafts, verifies them with the last id and keeps the
/// rows they earned.
pub struct MtpWalk {
    /// The first position of the rows to refresh and the token after each; `None` after a cut
    /// (no trunk call since whose rows the draft may read).
    refresh: Option<(u32, Vec<u32>)>,
    /// The ids an answer ends on: a window keeps no row past one ([`kept_of`]).
    ends: Vec<u32>,
    pub windows: usize,
    /// Windows by rows kept (index = rows kept, `0 ..= k + 1`).
    pub kept: Vec<usize>,
    pub acc: Acceptance,
}

impl MtpWalk {
    /// A walk of up to `k` drafts a window with no row to refresh yet.
    #[must_use]
    pub fn new(k: usize) -> MtpWalk {
        MtpWalk {
            refresh: None,
            ends: Vec::new(),
            windows: 0,
            kept: vec![0; k + 2],
            acc: Acceptance {
                proposed: vec![0; k],
                kept: vec![0; k],
            },
        }
    }

    /// The walk after a prompt whose argmax is `first`: the prompt's last row waits for it.
    #[must_use]
    pub fn after_prompt(model: &GpuModel<Body>, first: u32, k: usize) -> MtpWalk {
        let mut walk = MtpWalk::new(k);
        walk.prompted(model, first);
        walk
    }

    /// The ids an answer ends on: a window keeps no row past one ([`kept_of`]).
    pub fn set_ends(&mut self, ends: &[u32]) {
        self.ends = ends.to_vec();
    }

    /// After a prompt call whose argmax is `first`: the call's last row waits for it.
    pub fn prompted(&mut self, model: &GpuModel<Body>, first: u32) {
        self.refresh = Some((model.pos().saturating_sub(1), vec![first]));
    }

    /// After a plain step at position `pos` whose argmax is `next`: the step's row waits for it.
    pub fn stepped(&mut self, pos: u32, next: u32) {
        self.refresh = Some((pos, vec![next]));
    }

    /// After a cut or a reset: no row to refresh until the next trunk call.
    pub fn forget(&mut self) {
        self.refresh = None;
    }

    /// Whether a window can draft now: a row to refresh, at the position the model stands at
    /// (its last row is the one before the model's position), inside the last trunk pass.
    #[must_use]
    pub fn ready(&self, model: &GpuModel<Body>) -> bool {
        let Some((pos, next)) = self.refresh.as_ref() else {
            return false;
        };
        let Ok(body) = model.body(WHAT) else {
            return false;
        };
        let (p0, m) = body.last_pass;
        let end = *pos as usize + next.len();
        end == model.pos() as usize && *pos >= p0 && end <= p0 as usize + m
    }

    /// One window after the walk's last id `last`: `k` drafts (at most `room`, the ids still
    /// owed), the verify of `last` and the drafts, the take-back to the rows they earned. The ids
    /// it keeps, `1 ..= k + 1` of them, at most `room`, none past an end id
    /// ([`MtpWalk::set_ends`]). The model needs verifies of `k + 1`
    /// rows armed ([`Body::arm_verify`]) and the draft ([`Body::arm_draft`]); refused by name with
    /// no row to refresh ([`MtpWalk::ready`]).
    pub fn window(
        &mut self,
        model: &mut GpuModel<Body>,
        last: u32,
        (k, room): (usize, usize),
    ) -> Result<Vec<u32>, GpuError> {
        let kk = k.min(room);
        if kk == 0 {
            return Err(GpuError::shape(WHAT, "a window of no drafts (no ids owed)"));
        }
        let Some((rpos, rnext)) = self.refresh.take() else {
            return Err(GpuError::shape(
                WHAT,
                "a window with no row to refresh (a cut since the last trunk call)",
            ));
        };
        let drafts = Body::draft(model, rpos, &rnext, kk)?;
        let mut rows = Vec::with_capacity(kk + 1);
        rows.push(last);
        rows.extend_from_slice(&drafts);
        let p0 = model.pos();
        let best = Body::verify(model, &rows)?;
        let (earned, take) = kept_of(&rows, &best, room, &self.ends);
        for j in 0..kk {
            self.acc.proposed[j] += 1;
            if j + 1 < earned {
                self.acc.kept[j] += 1;
            }
        }
        model.rollback(p0 + take as u32)?;
        self.kept[earned] += 1;
        self.windows += 1;
        self.refresh = Some((p0, best[..take].to_vec()));
        Ok(best[..take].to_vec())
    }
}

// STUB(chonk-draftdir): the lead swaps this block (to the line `pub fn arm_source` and the
// `&source.split` in it) for `pub use super::draft::{draft_source, DraftSource};` and
// `Body::arm_draft(model, (hp, source), (ctx, reserve))` (round chonk-draftdir reads the block
// from the folder in place). Until then the source is the derived draft file
// `generate_mistral5 --write-draft` makes, found where `generate_mistral5` finds it.

/// Where the next-token block of a model is read from (STUB: the derived draft file).
pub struct DraftSource {
    path: PathBuf,
    split: Split,
}

impl DraftSource {
    /// The source as a log line names it.
    #[must_use]
    pub fn describe(&self) -> String {
        format!("the file {}", self.path.display())
    }
}

/// The next-token block of the model at `model_path` (STUB): the derived draft file
/// `$BLOOMERY_DATA/derived/<folder name>.draft.gguf` where it is a file, else `None`.
pub fn draft_source(model_path: &Path) -> Result<Option<DraftSource>, GpuError> {
    let name = model_path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let path = std::env::var("BLOOMERY_DATA")
        .map_or_else(|_| PathBuf::from("/root/bloomery-data"), PathBuf::from)
        .join("derived")
        .join(format!("{name}.draft.gguf"));
    if !path.is_file() {
        return Ok(None);
    }
    let split = Split::open(&path)
        .map_err(|e| GpuError::shape(WHAT, format!("the draft file {}: {e}", path.display())))?;
    Ok(Some(DraftSource { path, split }))
}

/// Arm the draft of `source` ([`Body::arm_draft`]) on the model of header `hp` for the context
/// its state was opened at, within the plan's `reserve` (STUB).
pub fn arm_source(
    model: &mut GpuModel<Body>,
    source: &DraftSource,
    hp: &Hparams,
    reserve: u64,
) -> Result<(), GpuError> {
    let ctx = model.body(WHAT)?.mixers.ctx();
    Body::arm_draft(model, (hp, &source.split), (ctx, reserve))
}

/// The card bytes of the armed draft and the verify heads; 0 for the draft where none is armed.
pub fn draft_bytes(model: &GpuModel<Body>) -> Result<usize, GpuError> {
    let body = model.body(WHAT)?;
    Ok(body.draft.as_ref().map_or(0, super::draft::Draft::bytes) + body.verify_head_bytes())
}
