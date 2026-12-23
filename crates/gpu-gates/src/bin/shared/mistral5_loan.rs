//! The clauses of a bulk prompt's loan, shared by the Mistral 5 gates that arm the bulk prompt (`gate_mistral5_stream` over
//! the cut, one lending block; `gate_mistral5_real` over the file, a loan of many): the slots it gave back, a copy that fails
//! late, and a loan that stops part-way.
//!
//! - `bulk_loan_slots`: from the seed after the gate's bulk prompts, the card holds the experts it was loaded with, each
//!   expert's slot byte for byte. FAIL-first: a give-back that copies one expert's bytes to its neighbour's slot, which no
//!   logits of the cut read, turns it red.
//! - `bulk_loan_owed`: a one-pass prompt returns with its way back queued and not waited for. A stack that asks for pages of
//!   the lent slots then ([`Body::release_lent`], what a growing K/V does) is refused by name and frees nothing, and from the
//!   seed every expert is in its slot byte for byte. FAIL-first: a give-back that ends the loan's hold on the pages itself
//!   lets the release run under the copies.
//! - `bulk_copy_fails_late_first`, `bulk_copy_fails_late_last`: every copy of one block fails after the block's last copy is
//!   queued ([`Body::hold_bulk_failures`]), so no later copy's check stands between it and what the block's launches wrote; the
//!   first block with a copy, which the split of the block after it (over the cut, of the second pass) asks for, and the last
//!   block of a one-pass prompt, which only the call's end does. The staged bytes are no number, so the card raises a fault on
//!   them. The prompt is refused by the lane's name and the block's, the model is not poisoned, and from the seed the same
//!   prompt reads the logits it read before, bit for bit. FAIL-first: a call's end that does not ask the lane
//!   (`BulkLane::end_pass`) ends both in the device fault, the model poisoned.
//! - `bulk_loan_open_fails`: the loan's open stops at a lender ([`LoanStep::Open`]); the prompt is refused by name, and from
//!   the seed again ([`from_seed`]) the same prompt opens it and reads the logits it read before, bit for bit.
//! - `bulk_loan_way_back_fails`: the give-back stops at a lender ([`LoanStep::GiveBack`]); the prompt is refused by name, and
//!   the reset and a prompt too short for a bulk pass after it are refused by the name of the experts that are owed. FAIL-first:
//!   a settle that takes a stopped way back for done lets that prompt read the call's scratch as experts.

use std::collections::BTreeMap;

use bloomery_gpu::host::bulk::LoanStep;
use bloomery_gpu::{GpuError, GpuModel};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_mistral5::body::Body;

use crate::mistral5_taps::Checks;

/// `m` at position 0 with the load's own experts on the card, where every walk held to another bit for bit starts.
/// [`GpuModel::reset`] leaves the experts where use took them, and one the other side sums reads other bits. A live expert's
/// slot is not written again, so a slot a loan left wrong stays wrong.
pub fn from_seed(m: &mut GpuModel<Body>) -> Result<(), GpuError> {
    m.residency_reset()?;
    m.reset()
}

/// The seed's experts on the card, each slot's bytes as a digest by (layer, expert): read once before the first bulk prompt,
/// for [`loan_clauses`]. The bulk prompt is armed.
pub fn seed_experts(m: &mut GpuModel<Body>) -> Result<BTreeMap<(usize, u32), u64>, GateError> {
    from_seed(m)?;
    let (gpu, _, body) = m.body_parts("seed_experts")?;
    Ok(body.card_digests(gpu)?)
}

/// The clauses (module doc) on `m`, whose bulk prompt takes `ids` and whose card read `loaded` before the first one, with the
/// failures at the loan's lender `at` and a prompt of the first `short` ids after the second. The load runs nothing after
/// them. The first `one` of `ids` are one bulk pass.
pub fn loan_clauses(
    ck: &mut Checks,
    m: &mut GpuModel<Body>,
    loaded: &BTreeMap<(usize, u32), u64>,
    (ids, one, short): (&[u32], usize, usize),
    at: usize,
) -> Result<(), GateError> {
    let now = seed_experts(m)?;
    let wrong: Vec<_> = (loaded.iter().filter(|(k, v)| now.get(k) != Some(v)))
        .map(|(k, _)| k)
        .collect();
    ck.line(
        "bulk_loan_slots",
        !loaded.is_empty() && now.len() == loaded.len() && wrong.is_empty(),
        &format!(
            "{} experts on the card, {} at the load; not the load's bytes: {} {:?}",
            now.len(),
            loaded.len(),
            wrong.len(),
            &wrong[..wrong.len().min(4)]
        ),
    );
    from_seed(m)?;
    Body::prompt(m, &ids[..one])?;
    let owed = (m.body("loan_clauses")?.release_lent()).ok_or("the load has no loan")?;
    let refused = matches!(&owed, Err(e) if e.to_string().contains("the settle of a prompt call"));
    let whole = seed_experts(m)? == now;
    ck.line(
        "bulk_loan_owed",
        refused && whole,
        &format!(
            "a release behind {one} ids, their way back owed: {:?}; every expert whole from the seed {whole}",
            owed.map_err(|e| e.to_string())
        ),
    );
    let blocks = m.body("loan_clauses")?.hosted_blocks();
    let (Some(&first), Some(&last)) = (blocks.first(), blocks.last()) else {
        return Err("the load has no block whose experts the host shares".into());
    };
    copy_fails_late(ck, m, ("first", ids), first)?;
    copy_fails_late(ck, m, ("last", &ids[..one]), last)?;
    from_seed(m)?;
    let want = (Body::prompt(m, ids)?, m.logits()?);
    let plant = |m: &mut GpuModel<Body>, step| -> Result<String, GateError> {
        from_seed(m)?;
        if !m.body_parts("loan_failures")?.2.fail_next_loan(step, at) {
            return Err("the load has no loan to fail".into());
        }
        Ok(said(Body::prompt(m, ids)))
    };
    let open = plant(m, LoanStep::Open)?;
    from_seed(m)?;
    let again = (Body::prompt(m, ids)?, m.logits()?);
    ck.line(
        "bulk_loan_open_fails",
        open.contains("the planted failure") && again == want,
        &format!(
            "lender {at}: {open:?}; the prompt from the seed after it reads the same logits {}",
            again == want
        ),
    );
    let back = plant(m, LoanStep::GiveBack)?;
    let reset = m.reset().map(|_| 0);
    let after = said(reset.and_then(|_| Body::prompt(m, &ids[..short])));
    ck.line(
        "bulk_loan_way_back_fails",
        back.contains("the planted failure") && after.contains("their way back failed"),
        &format!("lender {at}: {back:?}; a reset and {short} ids after it: {after:?}"),
    );
    Ok(())
}

/// Clause `bulk_copy_fails_late_<case>` (module doc) on `m`: the bulk prompt `ids`, block `block`'s copies failing.
fn copy_fails_late(
    ck: &mut Checks,
    m: &mut GpuModel<Body>,
    (case, ids): (&str, &[u32]),
    block: usize,
) -> Result<(), GateError> {
    from_seed(m)?;
    let want = (Body::prompt(m, ids)?, m.logits()?);
    from_seed(m)?;
    let held = (m.body_parts("copy_fails_late")?.2)
        .hold_bulk_failures(block)
        .ok_or("the load has no bulk prompt whose copies fail")?;
    let failed = Body::prompt(m, ids);
    let named = matches!(&failed, Err(GpuError::Protocol { what: "BulkLane", detail })
        if detail.starts_with(&format!("staging layer {block} expert ")) && detail.contains("planted failure, held"));
    let (at, poison) = (held.layer(), m.poisoned());
    from_seed(m)?;
    let again = (Body::prompt(m, ids)?, m.logits()?);
    ck.line(
        &format!("bulk_copy_fails_late_{case}"),
        named && at == Some(block) && poison.is_none() && again == want,
        &format!(
            "{} ids, block {block}, held at {at:?}: {:?}; poisoned by {poison:?}; the prompt from the seed after it reads \
             the same logits {}",
            ids.len(),
            said(failed),
            again == want
        ),
    );
    Ok(())
}

/// The error's text, or what ran.
fn said(r: Result<u32, GpuError>) -> String {
    r.map_or_else(|e| e.to_string(), |id| format!("ran, id {id}"))
}
