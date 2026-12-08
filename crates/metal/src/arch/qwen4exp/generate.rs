//! Greedy generation over a Qwen4 (`qwen4exp`) Metal session: plain, lookup,
//! and official MTP speculative loops.

use runtime::width::{Chosen, Mode, Wall};
use runtime::{Choosing, Draft, Lookup, Speculative};

use super::check::VERIFY_ROWS;
use super::session::{Session, SessionError};

pub use crate::session::generate::{
    Counted, GenError, Generated, PassTally, WidthAccount, greedy, greedy_with,
};

impl From<SessionError> for GenError<SessionError> {
    fn from(e: SessionError) -> Self {
        GenError::Session(e)
    }
}

/// Greedy generation over the n-gram lookup draft (`VERIFY_ROWS = 4`).
pub fn greedy_lookup<F>(
    s: &mut Session,
    prompt: &[u32],
    budget: usize,
    eog: &[u32],
    width: Mode,
    on_id: F,
) -> Result<Generated, GenError<SessionError>>
where
    F: FnMut(u32),
{
    let draft =
        <Lookup as Chosen<Session>>::choosing_by(Lookup::new(), width, Lookup::RULE, Wall::new())?;
    greedy_drafted::<_, 2, _>(s, draft, prompt, budget, eog, on_id)
}

/// Greedy generation over the opened Qwen4 MTP draft (`WIDTH = 3`, `VERIFY_ROWS = 4`).
pub fn greedy_mtp<F>(
    s: &mut Session,
    prompt: &[u32],
    budget: usize,
    eog: &[u32],
    width: Mode,
    on_id: F,
) -> Result<Generated, GenError<SessionError>>
where
    F: FnMut(u32),
{
    let draft = s.mtp_draft()?.choosing(width)?;
    greedy_drafted::<_, VERIFY_ROWS, _>(s, draft, prompt, budget, eog, on_id)
}

fn greedy_drafted<D, const M: usize, F>(
    s: &mut Session,
    draft: Choosing<D>,
    prompt: &[u32],
    budget: usize,
    eog: &[u32],
    on_id: F,
) -> Result<Generated, GenError<SessionError>>
where
    D: Draft<Session>,
    runtime::Window<M>: runtime::Widths,
    F: FnMut(u32),
{
    let mut advance = Speculative::<_, M>::new(draft);
    let mut g = greedy_with(s, &mut advance, prompt, budget, eog, on_id)?;
    let account = WidthAccount::read(advance.draft_mut(), &g.commits)?;
    g.width = Some(account);
    Ok(g)
}
