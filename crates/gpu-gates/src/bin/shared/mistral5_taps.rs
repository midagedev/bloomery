//! The measures and the clause ledger the Mistral 5 tap gates share (`gate_mistral5_body` on the cut, `gate_mistral5_real`
//! on the whole model): the host forward's gate's definitions (`crates/model-hf/tests/mistral5_host.rs`), and the drafted
//! walks' clauses ([`drafted_clauses`], over `mistral5_drafts`).

use std::time::Instant;

use super::mistral5_drafts::{greedy_drafted, greedy_steps};
use bloomery_gpu::GpuModel;
use bloomery_gpu_gates::{GateError, verdict};
use bloomery_gpu_mistral5::body::Body;

/// The larger of `m` and a distance; `f64::max` drops a NaN, so a value with no distance is infinitely far.
pub fn farther(m: f64, d: f64) -> f64 {
    if d.is_nan() { f64::INFINITY } else { m.max(d) }
}

/// `max |a - b| / max |b|` and `|a - b|_2 / |b|_2`; rows of two lengths, and rows with a NaN, are infinitely apart.
pub fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    if a.len() != b.len() {
        return (f64::INFINITY, f64::INFINITY);
    }
    let (mut dmax, mut bmax, mut d2, mut b2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        dmax = farther(dmax, d.abs());
        bmax = bmax.max(f64::from(y).abs());
        d2 += d * d;
        b2 += f64::from(y) * f64::from(y);
    }
    (
        dmax / bmax.max(1e-30),
        farther(0.0, (d2 / b2.max(1e-30)).sqrt()),
    )
}

/// One row's picks against the reference's, both in any order: `None` where they are two sets, else the largest difference of
/// a pick's weight.
pub fn pick_weights<T: Copy + Ord>(
    (ids, weights): (&[T], &[f32]),
    (want_ids, want_weights): (&[T], &[f32]),
) -> Option<f64> {
    let sorted = |ids: &[T], weights: &[f32]| {
        let mut row: Vec<(T, f32)> = ids.iter().copied().zip(weights.iter().copied()).collect();
        row.sort_by_key(|&(id, _)| id);
        row
    };
    let (mine, want) = (sorted(ids, weights), sorted(want_ids, want_weights));
    let same = mine.len() == want.len() && mine.iter().zip(&want).all(|(a, b)| a.0 == b.0);
    same.then(|| {
        mine.iter()
            .zip(&want)
            .map(|(a, b)| f64::from((a.1 - b.1).abs()))
            .fold(0.0, farther)
    })
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += f64::from(x) * f64::from(y);
        aa += f64::from(x) * f64::from(x);
        bb += f64::from(y) * f64::from(y);
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// The ids of the 20 largest logits, largest first, ties to the lower id.
pub fn top20(logits: &[f32]) -> Vec<i32> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    order.truncate(20);
    order.into_iter().map(|i| i as i32).collect()
}

/// The bits of `a` and `b` equal, and the largest difference.
pub fn bits(a: &[f32], b: &[f32]) -> (bool, f64) {
    let same = a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
    let d = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, farther);
    (same, d)
}

/// The largest `|a - b|`.
pub fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from((x - y).abs()))
        .fold(0.0, farther)
}

/// The clause ledger.
#[derive(Default)]
pub struct Checks {
    /// Before every clause's name: the arm the clauses belong to, empty on a gate's one arm.
    pub arm: &'static str,
    pub failed: usize,
    pub clauses: usize,
    pub maxima: std::collections::BTreeMap<String, f64>,
}

impl Checks {
    pub fn line(&mut self, name: &str, pass: bool, detail: &str) {
        self.clauses += 1;
        if !pass {
            self.failed += 1;
        }
        println!("{}{name}: {detail} {}", self.arm, verdict(pass));
    }

    pub fn max(&mut self, class: &str, v: f64) {
        let m = self.maxima.entry(class.to_string()).or_insert(0.0);
        *m = farther(*m, v);
    }

    /// A clause `name` with value `v` and band `band` (at most), its class's maximum kept.
    pub fn band(&mut self, name: &str, class: &str, v: f64, band: f64) -> bool {
        self.max(class, v);
        let ok = v <= band;
        self.line(name, ok, &format!("{v:.3e} (band {band:.2e})"));
        ok
    }

    /// The maxima by class, then the count line.
    pub fn summary(&self, secs: f64) {
        println!("measured maxima by class:");
        for (class, v) in &self.maxima {
            println!("  {class}: {v:.3e}");
        }
        println!(
            "{} clauses, {} failed, {secs:.1} s",
            self.clauses, self.failed
        );
    }
}

/// A drafted walk's clauses (`mistral5_drafts`: its ids, the logits of the step after them, how many windows kept each
/// count of rows) against the walk as steps (`want`): the ids equal, that step bit for bit (a verify of at most eight rows
/// is the steps' arithmetic, as a pass of at most eight rows is), and a take-back that ran (a window that kept fewer rows
/// than it verified).
pub fn judge_drafted(
    ck: &mut Checks,
    at: &str,
    (ids, logits, kept): (&[u32], &[f32], &[usize]),
    (want_ids, want_logits): (&[u32], &[f32]),
) {
    let diff = ids.iter().zip(want_ids).position(|(a, b)| a != b);
    ck.line(
        &format!("{at}_greedy"),
        diff.is_none() && ids.len() == want_ids.len(),
        &format!(
            "{} ids against {}, first off at {diff:?}",
            ids.len(),
            want_ids.len()
        ),
    );
    let (same, d) = bits(logits, want_logits);
    ck.line(
        &format!("{at}_next_step_bits"),
        same,
        &format!("the step after the walk bit for bit (max |delta| {d:.2e})"),
    );
    let rows = kept.len().saturating_sub(1);
    let short: usize = kept[..rows].iter().sum();
    let windows: usize = kept.iter().sum();
    ck.line(
        &format!("{at}_took_back"),
        short > 0,
        &format!("{short} of {windows} windows kept fewer than {rows} rows"),
    );
}

/// The drafted walks' clauses both gates run: the prompt `ids`'s greedy walk (the prompt as steps) of `n` ids taken again as verifies of `k + 1`
/// rows for each `k` of `ks` (`mistral5_drafts::greedy_drafted`) against the walk as steps ([`judge_drafted`]); then the
/// FAIL-first, the take-back's row-state copy skipped (`Body::skip_take_back`), which must turn the step after the walk
/// red. The model has verifies of the largest `k + 1` rows armed (`Body::arm_verify`); `what` names the caller.
pub fn drafted_clauses(
    ck: &mut Checks,
    model: &mut GpuModel<Body>,
    (name, ids): (&str, &[u32]),
    (n, ks): (usize, &[usize]),
    what: &'static str,
) -> Result<(), GateError> {
    let mut start = |m: &mut GpuModel<Body>| {
        m.reset()?;
        m.step(ids)
    };
    let plain = greedy_steps(model, &mut start, n)?;
    for &k in ks {
        let t = Instant::now();
        let got = greedy_drafted(model, &mut start, &plain.ids, k)?;
        println!(
            "{name}: drafted walk k={k} in {:.2} s: windows {} kept {:?}",
            t.elapsed().as_secs_f64(),
            got.windows,
            got.kept
        );
        judge_drafted(
            ck,
            &format!("draft_{name}_k{k}"),
            (&got.ids, &got.logits, &got.kept),
            (&plain.ids, &plain.logits),
        );
    }
    let k = *ks.first().ok_or("drafted_clauses: no draft length")?;
    model.body_parts(what)?.2.skip_take_back(true);
    let got = greedy_drafted(model, &mut start, &plain.ids, k);
    model.body_parts(what)?.2.skip_take_back(false);
    let got = got?;
    let (same, d) = bits(&got.logits, &plain.logits);
    let diff = got.ids.iter().zip(&plain.ids).position(|(a, b)| a != b);
    ck.line(
        &format!("failfirst_draft_{name}_take_back_skipped"),
        !same,
        &format!(
            "k={k}, the GDP row state not copied back: the step after the walk max |delta| {d:.3e} red, first id off at \
             {diff:?}"
        ),
    );
    Ok(())
}
