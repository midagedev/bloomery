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

use std::time::{Duration, Instant};

use bloomery_gpu::draft::DraftHead;
use bloomery_gpu::{GpuError, GpuModel};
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

/// [`kept_of`] of a request that samples: row `r`'s id is `pick(r)`'s, asked in row order and never past
/// the first id that is not the next draft, the last id wanted, an end id or one the pick ends the
/// window with (its answer's second part), so each id is one draw from its own row, as its steps would
/// draw it. The ids.
fn kept_by<E>(
    rows: &[u32],
    room: usize,
    ends: &[u32],
    mut pick: impl FnMut(usize) -> Result<(u32, bool), E>,
) -> Result<Vec<u32>, E> {
    let mut ids = Vec::with_capacity(rows.len());
    loop {
        let r = ids.len();
        let (id, last) = pick(r)?;
        ids.push(id);
        if last || ids.len() >= room || ends.contains(&id) || rows.get(r + 1) != Some(&id) {
            return Ok(ids);
        }
    }
}

/// When a window stops: on the product of its drafts' probabilities, the chance the draft's own head
/// gives that the trunk keeps them all.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sure {
    /// Another draft is taken while the product is at least this.
    pub draft: f32,
    /// A draft is verified while the product up to it is at least this; a window with none is a step.
    pub verify: f32,
}

/// The stop a walk starts with. A draft in hand is worth its row (0.8 ms of a verify, beside 5.0 ms for the first) from
/// a chance of 0.3 on, and one not yet taken its own 0.5 ms too; the head reads a little sure of itself (kept 0.47 of
/// the time at 0.4 to 0.6, 0.49 at 0.6 to 0.8).
/// PIN(2026-12-23): 0.7 and 0.4, from a replay of 551 windows of five drafts over a conversation, a structured and a
/// prose answer at those prices and at most three drafts: within 3 % of the best stop of each text, 3 to 4 % over 0.5
/// and 0.5 at two [derived]. The mixers' own stream and the host leg's vector lanes moved the prices (2026-12-22's were
/// 5.5 ms the first row and 1.8 to 2.6 another).
pub const SURE: Sure = Sure {
    draft: 0.7,
    verify: 0.4,
};

/// The product of the probabilities `p`; 1 for a draft whose head gives none.
fn joint(p: &[Option<f32>]) -> f32 {
    p.iter().map(|p| p.unwrap_or(1.0)).product()
}

impl Sure {
    /// How many of the drafts of probabilities `p` are verified.
    fn verified(self, p: &[Option<f32>]) -> usize {
        (1..=p.len())
            .take_while(|&j| joint(&p[..j]) >= self.verify)
            .count()
    }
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
    /// When a window stops short of its `k` drafts ([`SURE`] at first); `None` always takes and
    /// verifies all.
    pub sure: Option<Sure>,
    /// A window's drafts' probabilities and the rows it kept, one entry a window, while kept.
    pub trace: Option<Vec<(Vec<Option<f32>>, usize)>>,
    /// The windows' host wall: the drafts (with the refresh of the rows before them), the verifies
    /// (a window of no drafts its step), the take-backs.
    pub spent: [Duration; 3],
    /// The drafts the last window's verify held: at most its `k`, fewer under [`MtpWalk::sure`], 0 for
    /// a window that was a step.
    pub verified: usize,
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
            sure: Some(SURE),
            trace: None,
            spent: [Duration::ZERO; 3],
            verified: 0,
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
    /// no row to refresh ([`MtpWalk::ready`]). Under [`MtpWalk::sure`] it takes and verifies fewer
    /// drafts, or none: then it is a step of `last`.
    pub fn window(
        &mut self,
        model: &mut GpuModel<Body>,
        last: u32,
        (k, room): (usize, usize),
    ) -> Result<Vec<u32>, GpuError> {
        self.window_by(model, last, (k, room), None::<fn(&mut _, _, _) -> _>)
    }

    /// [`MtpWalk::window`] whose ids are `pick(model, (m, r), argmax)` at row `r` of the pass of `m`
    /// rows that just ran (a step's one, or a verify's before its take-back, whose logits the model
    /// still holds), asked in row order up to the first that is not the next draft or that the pick
    /// says ends the window (its answer's second part); `None` keeps the argmaxes. A pick that draws
    /// from its row leaves the distribution its steps leave.
    pub fn window_by<E: From<GpuError>>(
        &mut self,
        model: &mut GpuModel<Body>,
        last: u32,
        (k, room): (usize, usize),
        mut pick: Option<
            impl FnMut(&mut GpuModel<Body>, (usize, usize), u32) -> Result<(u32, bool), E>,
        >,
    ) -> Result<Vec<u32>, E> {
        let kk = k.min(room);
        if kk == 0 {
            return Err(GpuError::shape(WHAT, "a window of no drafts (no ids owed)").into());
        }
        let Some((rpos, mut rnext)) = self.refresh.take() else {
            return Err(GpuError::shape(
                WHAT,
                "a window with no row to refresh (a cut since the last trunk call)",
            )
            .into());
        };
        // The token after the last row is the one the caller goes on from: a prompt's or a step's
        // argmax may not be the id a sampler drew.
        if let Some(t) = rnext.last_mut() {
            *t = last;
        }
        // One guarded call over the drafts, the verify and the take-back: the frees hold asked for
        // under the first draft is the verify's.
        let _call = model.window_busy();
        let sure = self.sure;
        let t0 = Instant::now();
        let (mut drafts, p) = Body::draft_while(model, rpos, &rnext, kk, |p| {
            sure.is_none_or(|s| joint(p) >= s.draft)
        })?;
        drafts.truncate(sure.map_or(drafts.len(), |s| s.verified(&p)));
        let kk = drafts.len();
        self.verified = kk;
        let p0 = model.pos();
        let t1 = Instant::now();
        self.spent[0] += t1 - t0;
        if kk == 0 {
            let mut next = model.step(&[last])?;
            self.spent[1] += t1.elapsed();
            if let Some(pick) = pick.as_mut() {
                (next, _) = pick(model, (1, 0), next)?;
            }
            self.kept[1] += 1;
            self.windows += 1;
            self.refresh = Some((p0, vec![next]));
            if let Some(t) = self.trace.as_mut() {
                t.push((p, 1));
            }
            return Ok(vec![next]);
        }
        let mut rows = Vec::with_capacity(kk + 1);
        rows.push(last);
        rows.extend_from_slice(&drafts);
        let best = Body::verify(model, &rows)?;
        let t2 = Instant::now();
        self.spent[1] += t2 - t1;
        let (earned, ids) = match pick.as_mut() {
            None => {
                let (earned, take) = kept_of(&rows, &best, room, &self.ends);
                (earned, best[..take].to_vec())
            }
            Some(pick) => {
                let m = rows.len();
                let ids = kept_by(&rows, room, &self.ends, |r| pick(model, (m, r), best[r]))?;
                (ids.len(), ids)
            }
        };
        for j in 0..kk {
            self.acc.proposed[j] += 1;
            if j + 1 < earned {
                self.acc.kept[j] += 1;
            }
        }
        model.rollback(p0 + ids.len() as u32)?;
        self.spent[2] += t2.elapsed();
        self.kept[earned] += 1;
        self.windows += 1;
        if let Some(t) = self.trace.as_mut() {
            t.push((p, earned));
        }
        self.refresh = Some((p0, ids.clone()));
        Ok(ids)
    }
}

/// Where the next-token block of a model is read from: the model folder in place, or a file
/// (`draft::draft_source`, round chonk-draftdir).
pub use super::draft::{DraftSource, draft_source};

/// Arm the draft of `source` ([`Body::arm_draft`]) on the model of header `hp` for the context
/// its state was opened at, within the plan's `reserve`: its load line's words, where it has any.
pub fn arm_source(
    model: &mut GpuModel<Body>,
    source: &DraftSource,
    hp: &Hparams,
    reserve: u64,
) -> Result<Option<String>, GpuError> {
    let ctx = model.body(WHAT)?.mixers.ctx();
    Body::arm_draft(model, (hp, source), (ctx, reserve))
}

/// The head the armed draft scores with: `rows` (its listed ids) or `full`; `none` where none is armed.
pub fn draft_head(model: &GpuModel<Body>) -> Result<&'static str, GpuError> {
    let head = model
        .body(WHAT)?
        .draft
        .as_ref()
        .map(super::draft::Draft::head);
    Ok(match head {
        Some(DraftHead::Rows) => "rows",
        Some(DraftHead::Full) => "full",
        None => "none",
    })
}

/// The card bytes of the armed draft and the verify heads; 0 for the draft where none is armed.
pub fn draft_bytes(model: &GpuModel<Body>) -> Result<usize, GpuError> {
    let body = model.body(WHAT)?;
    Ok(body.draft.as_ref().map_or(0, super::draft::Draft::bytes) + body.verify_head_bytes())
}

#[cfg(test)]
mod tests {
    use super::{Sure, kept_by};

    #[test]
    fn a_window_verifies_its_drafts_up_to_the_first_unsure_one() {
        let sure = Sure {
            draft: 0.4,
            verify: 0.4,
        };
        let p = |v: &[f32]| v.iter().map(|&p| Some(p)).collect::<Vec<_>>();
        assert_eq!(sure.verified(&p(&[0.9, 0.5, 0.5])), 2, "0.9, 0.45, 0.225");
        assert_eq!(
            sure.verified(&p(&[0.3, 1.0])),
            0,
            "an unsure first draft is a step"
        );
        assert_eq!(sure.verified(&p(&[0.4])), 1, "at the bound is verified");
        assert_eq!(
            sure.verified(&[None, None, None]),
            3,
            "a head that gives no probability stops nothing"
        );
    }

    #[test]
    fn a_sampled_window_keeps_draws_up_to_the_first_that_leaves_the_drafts() {
        // Rows of `last` 10 and the drafts 11, 12; each script entry is the draw at that row.
        let of = |draws: &[u32], room: usize, ends: &[u32]| {
            let mut asked = 0;
            let ids = kept_by(&[10, 11, 12], room, ends, |r| {
                assert_eq!(r, asked, "rows are asked in order, each once");
                asked += 1;
                Ok::<_, ()>((draws[r], false))
            });
            (ids.expect("the draws refuse nothing"), asked)
        };
        assert_eq!(of(&[11, 12, 13], 9, &[]), (vec![11, 12, 13], 3), "all kept");
        assert_eq!(of(&[11, 40, 13], 9, &[]), (vec![11, 40], 2), "row 2 unread");
        assert_eq!(of(&[40, 12, 13], 9, &[]), (vec![40], 1), "no draft kept");
        assert_eq!(
            of(&[11, 12, 13], 2, &[]),
            (vec![11, 12], 2),
            "no id past the room"
        );
        assert_eq!(
            of(&[11, 12, 13], 9, &[11]),
            (vec![11], 1),
            "none past an end id"
        );
        let mut asked = 0;
        let ended = kept_by(&[10, 11, 12], 9, &[], |r| {
            asked += 1;
            Ok::<_, ()>(([11, 12, 13][r], r == 0))
        });
        assert_eq!(
            (ended, asked),
            (Ok(vec![11]), 1),
            "none past an id the pick ends the window with, though the draft held the next"
        );
        let refused = kept_by(&[10, 11], 9, &[], |r| {
            if r == 0 { Ok((11, false)) } else { Err("nan") }
        });
        assert_eq!(refused, Err("nan"), "a refused draw ends the window");
    }

    /// Windows whose rows each draw once from one generator walk the ids the steps draw, whatever was
    /// drafted: the toy target's row is a function of the id before it, as a verified row is of the
    /// ids before it.
    #[test]
    fn sampled_windows_walk_the_ids_the_steps_draw() {
        let turn = |x: &mut u32| {
            *x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *x >> 16
        };
        let drawn = |last: u32, u: u32| (last * 3 + u % 4) % 7;
        const N: usize = 2000;
        let (mut steps, mut g) = (vec![5_u32], 77);
        while steps.len() < N {
            let last = steps[steps.len() - 1];
            steps.push(drawn(last, turn(&mut g)));
        }
        let (mut ids, mut g, mut guess) = (vec![5_u32], 77, 3);
        let mut kept = [0_usize; 3];
        while ids.len() < N {
            let last = ids[ids.len() - 1];
            let rows = [last, turn(&mut guess) % 7, turn(&mut guess) % 7];
            let took = kept_by(&rows, 9, &[], |r| {
                Ok::<_, ()>((drawn(rows[r], turn(&mut g)), false))
            })
            .expect("the draws refuse nothing");
            kept[took.len() - 1] += 1;
            ids.extend(took);
        }
        assert_eq!(ids[..N], steps[..N]);
        assert!(
            kept.iter().all(|&n| n > 0),
            "windows of every length ran: {kept:?}"
        );
    }
}
