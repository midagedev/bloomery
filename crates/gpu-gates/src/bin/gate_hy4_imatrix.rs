//! `gate_hy4_imatrix` — the importance collection of Hy4-flash (`bloomery_gpu_hy4::collect`) on the
//! fixture file, its two walks held against the file's own weights and against each other.
//!
//!     gate_hy4_imatrix --dir <dir>
//!
//! `generate_hy4 --imatrix` (beside this binary) walks [`CHUNKS`] chunks of [`CTX`] ids of one fixed
//! text ([`TEXT`]) twice, by the placed prompt pass and one id at a time (`--steps`): two
//! programs that feed the collector at their own sites. The clauses, on both files where one is named:
//!
//! - `names`: the quantizer's reader opens the file, and the weights in it are the fixture's own weights
//!   the family's sites read ([`collected`]), none missing and none beside.
//! - `counts`: a dense weight's count is the rows walked; a routed stack's counts total [`N_USED`] picks a
//!   row, and the gate's, the up's and the down's counts of a layer are the same, expert by expert (the
//!   gate and up are fed on the card, the down by the host tier).
//! - `sums`: finite, none negative, and an expert's sums are zero where its count is.
//! - `walks`: per weight, the pass's total over the steps' within [`TOTAL_BAND`], and a dense weight's
//!   columns correlate at [`COLUMN_CORR`] or more ([`ROUTED_SUM_CORR`] where the row is the routed sum).
//!   The walks' activations differ by the pass's int8 input rounding and by the picks it turns (gate_hy4_pp's doc), which a sum over the rows averages out;
//!   a site that feeds another site's rows, a unit's rows twice or a scale does not.

use bloomery_gpu_gates::imatrix_walk::{Entry, read};
use bloomery_gpu_gates::{GateError, beside, die_with_parent, open_split, verdict};
use gguf::GgmlType;
use gguf::arch::hy_v4_flash::allowed_types;
use model::arch::Arch;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The recipe that runs the gate.
const RECIPE: &str = "gate-gpu-hy4-imatrix";
/// Ids a chunk, and chunks.
const CTX: usize = 256;
const CHUNKS: usize = 2;
/// Experts a row picks.
const N_USED: usize = 16;

/// The widest relative difference of a weight's total sum between the walks.
/// PIN(2026-12-24): 7.212e-3 read on the fixture (`blk.3.ffn_down_shexp`); a unit's rows fed twice
/// read 1.0 and more.
const TOTAL_BAND: f64 = 1.0e-2;
/// The lowest correlation of a dense weight's columns between the walks.
/// PIN(2026-12-24): 0.98589 read on the fixture (`blk.4.ffn_down_shexp`).
const COLUMN_CORR: f64 = 0.98;
/// [`COLUMN_CORR`] of the site that reads a row's weighted sum of routed experts. The fixture's columns
/// differ there by sampling alone (a spread of 0.066, where 512 rows of noise leave √(2/512) = 0.063),
/// so the correlation reads how much of the rows' energy the walks share, and the picks they turn, half
/// a pick a row in the first routed layer and one in the last, take theirs away.
/// PIN(2026-12-24): 0.86, 0.78, 0.67 and 0.564 read over the routed layers; the same columns one or more
/// places off read 0.08 at most.
const ROUTED_SUM_CORR: f64 = 0.5;

/// The text, a file no other use edits, longer than the chunks: the bands above are read on its ids.
const TEXT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/ref/data/hy4/imatrix.txt"
);

type Weights = BTreeMap<String, Entry>;

/// Whether the family's collector owes `name` an entry: a weight of a block whose site takes a K type,
/// and the indexer's head weights, which run as a site and stay wide. Neither the embedding nor the head
/// is a block's.
fn collected(name: &str) -> bool {
    let stem = name
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .map(|(_, stem)| stem);
    stem == Some("indexer.proj.weight")
        || stem
            .and_then(allowed_types)
            .is_some_and(|types| types.contains(&GgmlType::Q4_K))
}

fn total(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x)).sum()
}

/// The correlation of two weights' columns.
fn corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (total(a) / n, total(b) / n);
    let dot = |x: &[f32], mx: f64, y: &[f32], my: f64| -> f64 {
        let pairs = x.iter().zip(y);
        pairs
            .map(|(&p, &q)| (f64::from(p) - mx) * (f64::from(q) - my))
            .sum()
    };
    dot(a, ma, b, mb) / (dot(a, ma, a, ma) * dot(b, mb, b, mb)).sqrt()
}

/// One walk's file under `dir`, by weight.
fn walk(dir: &Path, tag: &str, flags: &[&str]) -> Result<(PathBuf, Weights), GateError> {
    let out = dir.join(format!("{tag}.gguf"));
    let mut cmd = Command::new(beside("generate_hy4")?);
    cmd.arg("--imatrix").arg(&out).args(["--text", TEXT]);
    cmd.args(["--ctx", &CTX.to_string(), "--chunks", &CHUNKS.to_string()]);
    cmd.args(flags);
    die_with_parent(&mut cmd);
    let ran = cmd.output()?;
    if !ran.status.success() {
        let err = String::from_utf8_lossy(&ran.stderr);
        return Err(format!("the {tag} walk: {}: {}", ran.status, err.trim()).into());
    }
    let (chunks, rows) = read(&out)?;
    if chunks != CHUNKS {
        return Err(format!("the {tag} walk's file ends at chunk {chunks}, not {CHUNKS}").into());
    }
    Ok((out, rows.into_iter().map(|e| (e.0.clone(), e)).collect()))
}

/// The clauses of one walk's file, each a printed line.
fn alone(tag: &str, path: &Path, got: &Weights, want: &BTreeSet<String>) -> bool {
    let rows = (CTX * CHUNKS) as f64;
    let opened = quantize::imatrix::Imatrix::open(&path.to_string_lossy()).is_ok();
    let missing: Vec<&String> = want.iter().filter(|n| !got.contains_key(*n)).collect();
    let beside: Vec<&String> = got.keys().filter(|n| !want.contains(*n)).collect();
    let names = opened && missing.is_empty() && beside.is_empty();
    println!(
        "{} names [{tag}]: the quantizer's reader opens the file ({opened}); {} weights of the fixture's {}; missing {missing:?}, beside {beside:?}",
        verdict(names),
        got.len(),
        want.len()
    );
    let miscounted: Vec<&String> = got
        .iter()
        .filter(|(name, (_, _, experts, _, counts))| {
            let whole = if *experts == 1 {
                rows
            } else {
                rows * N_USED as f64
            };
            let gate = name.replace("ffn_up_exps", "ffn_gate_exps");
            let gate = gate.replace("ffn_down_exps", "ffn_gate_exps");
            total(counts) != whole || got.get(&gate).is_none_or(|g| g.4 != *counts)
        })
        .map(|(name, _)| name)
        .collect();
    println!(
        "{} counts [{tag}]: {rows} rows a dense weight, {N_USED} picks a row the same on a layer's three stacks; outside: {miscounted:?}",
        verdict(miscounted.is_empty())
    );
    let bad: Vec<&String> = got
        .values()
        .filter(|(_, width, _, sums, counts)| {
            sums.iter().any(|s| !s.is_finite() || *s < 0.0)
                || sums
                    .chunks(*width)
                    .zip(counts)
                    .any(|(s, &c)| (total(s) > 0.0) != (c > 0.0))
        })
        .map(|(name, ..)| name)
        .collect();
    println!(
        "{} sums [{tag}]: finite, none negative, zero where no row was counted; outside: {bad:?}",
        verdict(bad.is_empty())
    );
    names && miscounted.is_empty() && bad.is_empty()
}

fn gate() -> Result<(), GateError> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let [flag, dir] = &argv[..] else {
        return Err("gate_hy4_imatrix --dir <dir>".into());
    };
    if flag != "--dir" {
        return Err(format!("unknown flag {flag}: gate_hy4_imatrix --dir <dir>").into());
    }
    let dir = PathBuf::from(dir);
    let split = open_split(Arch::Hy4, RECIPE)?;
    let want: BTreeSet<String> = split
        .iter_tensors()
        .filter(|(_, t)| collected(&t.name))
        .map(|(_, t)| t.name.clone())
        .collect();
    let (pass_file, pass) = walk(&dir, "pass", &[])?;
    let (steps_file, steps) = walk(&dir, "steps", &["--steps"])?;
    let mut ok = alone("pass", &pass_file, &pass, &want);
    ok &= alone("steps", &steps_file, &steps, &want);
    let (mut worst_total, mut worst_corr, mut worst_sum) = ((0.0, ""), (1.0, ""), (1.0, ""));
    for (name, a) in &pass {
        let Some(b) = steps.get(name) else { continue };
        let off = (total(&a.3) / total(&b.3) - 1.0).abs();
        if off.is_nan() || off > worst_total.0 {
            worst_total = (off, name);
        }
        let c = corr(&a.3, &b.3);
        let worst = if name.ends_with(".ffn_routed_up.weight") {
            &mut worst_sum
        } else {
            &mut worst_corr
        };
        if a.2 == 1 && (c.is_nan() || c < worst.0) {
            *worst = (c, name);
        }
    }
    let agree = worst_total.0 <= TOTAL_BAND
        && worst_corr.0 >= COLUMN_CORR
        && worst_sum.0 >= ROUTED_SUM_CORR;
    println!(
        "{} walks: the pass's totals within {:.3e} of the steps' (worst {}; band {TOTAL_BAND}), a dense weight's columns correlate at {:.5} or more (worst {}; band {COLUMN_CORR}), a routed sum's at {:.5} (worst {}; band {ROUTED_SUM_CORR})",
        verdict(agree),
        worst_total.0,
        worst_total.1,
        worst_corr.0,
        worst_corr.1,
        worst_sum.0,
        worst_sum.1
    );
    if ok && agree {
        println!("gate_hy4_imatrix: ok");
        Ok(())
    } else {
        Err("gate_hy4_imatrix: FAILED".into())
    }
}

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_hy4_imatrix", gate())
}
