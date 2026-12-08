//! The `qwen38` row: the Qwen4 (`qwen4exp`, Qwen4-35B-A3B) family's session
//! (`bloomery_metal::arch::qwen4exp`) on a GGUF file, `--model PATH` or the first shard of
//! `<fixture root>/qwen4exp-mlxsplit`. The row holds the clauses of the family's sequence byte form
//! (`qwen4exp-seq-v1`) and its server:
//!
//! - `k_state`: the form carries a sequence whole. At each position of [`PROBE`] (the four
//!   residues of the token pool of 4, the raw key ring of 11 and the PLE ring of 17 wrapped, a
//!   position past the checkpoint spacing, and one past the 8192 positions where the indexer's
//!   selection starts and the pooled keys decide what attention reads) a prompt is saved, a straight run of [`STEPS`] steps
//!   follows, the session is reset and the bytes restored, and the same steps run again: the picks
//!   and every logits row are bit equal to the straight run's, and a second save of the restored
//!   state is the first save's bytes. A state refused by name is untouched.
//! - `k_cache`: the server's prompt cache over the session, through its HTTP surface (`cache.rs`),
//!   the clause the Inkling 2 row runs: a hit restores the entry's positions and prompts only the
//!   tail to the plain session's picks, a clear empties the cache, a saved file loaded into the
//!   emptied server restores, a slot file round trip below and past the rings returns the same
//!   bytes, and a restore resets the session before it writes.
//!
//! The file's weights are the file's own: the clauses compare the session with itself (a restored
//! sequence against the straight run), so no reference pin is read and any weights that run finite
//! are a model for them; the prompts are ids a fixed generator draws (`Prompt::Generated`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use bloomery_device::DeviceError;
use bloomery_device::conformance::{Clause, Report, Verdict};
use bloomery_metal::arch::qwen4exp::Session;
use bloomery_metal::device::MetalDevice;
use model_hf::ModelFile;
use runtime::seqbytes::{SeqBytes, StateFault};
use runtime::{Out, Target, Want};

use super::{GATE, cache, flag, mlx_split, sets};

/// The row's clauses, in the order they run.
pub const NAMES: [&str; 2] = ["k_state", "k_cache"];

/// The cache rows the row's session holds: the long sequence of `k_cache` (one past the checkpoint
/// spacing) and its picks fit with room, and the probe's longest prompt (12001) is past the 8192
/// positions where the indexer's selection starts: it keeps 2048 pools of 4, so up to 8192 positions
/// attention reads every pool and no pooled key decides anything.
const CTX: usize = 16384;

/// The picks after the saved position that `k_state` compares.
const STEPS: usize = 6;

/// The probe's prompt lengths: 601..=604 are the four residues of the pool of 4 (a complete pool
/// at 604, three keys of the next in the raw ring at 603), all past the ring of 11 and the PLE ring
/// of 17; 4097 is one past the checkpoint spacing (4096), a position the checkpoint ledger has
/// passed; 4100 is a pool edge past it. 12001 holds 3000 complete pools and one key of the next in
/// the raw ring: the selection drops about a quarter of the pools by their scores, so a pooled row
/// the restore wrote wrongly, or not at all, picks other positions and the logits part from the
/// straight run's. (Below 8192 positions a pooled row is written and never read.)
const PROBE: [usize; 7] = [601, 602, 603, 604, 4097, 4100, 12001];

/// The ids the long sequence of `k_cache` runs past the checkpoint spacing: one more than a pool
/// edge plus two rings' worth, so that the saved position (the ids and the picks) is not a multiple
/// of anything the form rounds at.
const PAST_SPACING: usize = 7;

/// How many times the distance of the two float paths at a pick's contenders (the gate measures it on
/// the chip it runs on: one logits row of a step against the same row of a prompt call, at the ids that
/// are each feed's two largest) the gap of that pick must be (`cache::Seat::tie_factor`).
/// PIN(2026-12-08): 8. A pick's gap moves between two feeds by the sum of two differences, at most twice
/// the distance, so a gap of 2x or less can flip; 8 is four times that bound, so a chip or a kernel
/// whose paths are four times further apart than this M1 Pro's still cannot flip a pick. Measured on
/// that chip (`--only k_cache --row qwen38`, request C after the clear, 16 picks): seed 2 (the pin of
/// `tools/ref/synth-qwen4.py`) has its tightest pick at 133x, seed 3 at 27x, and seed 1, the one that
/// failed, at 0.44x (a gap of 7.5e-5 at pick 1, its contenders 1.7e-4 apart).
const TIE_FACTOR: f32 = 8.0;

/// What `k_cache` asks of the Qwen4 session (`cache::Seat`).
struct Qwen4;

impl cache::Seat for Qwen4 {
    type S = Session;
    const NAME: &'static str = "qwen4exp";

    fn vocab_cut(s: &Session) -> usize {
        s.vocab_cut()
    }

    fn identity(
        path: &std::path::Path,
        ctx: usize,
        head_rows: usize,
        s: &Session,
    ) -> Result<::serve::cachefile::Identity, String> {
        let file = ModelFile::open(path).map_err(|e| e.to_string())?;
        bloomery_metal::agent::cacheid::identity_of_model(
            path,
            file.header(),
            bloomery_metal::arch::qwen4exp::ARCH,
            ctx,
            head_rows,
            s,
        )
    }

    fn tie_factor() -> Option<f32> {
        Some(TIE_FACTOR)
    }

    fn deep(s: &Session, ctx: usize) -> Result<cache::Deep, String> {
        let spacing = s.checkpoint_every() as usize;
        if spacing + PAST_SPACING >= ctx {
            return Err(format!(
                "a cache of {ctx} rows holds no sequence past the checkpoint spacing {spacing}: \
                 the clause cannot pass what the family's checkpoints keep"
            ));
        }
        Ok(cache::Deep {
            len: spacing + PAST_SPACING,
            passes: format!(
                "the checkpoint spacing {spacing}, the PLE ring of 17 rows, the raw key ring of 11 \
                 and the pool of 4"
            ),
        })
    }
}

/// The picks and logits rows of `STEPS` greedy steps from `first`.
fn steps(s: &mut Session, first: u32) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
    let (mut picked, mut rows) = (Vec::new(), Vec::new());
    let mut at = first;
    for _ in 0..STEPS {
        match Target::step(s, at, Want::Logits).map_err(|e| e.to_string())? {
            Out::Logits { argmax, row } => {
                if let Some(i) = row.iter().position(|v| !v.is_finite()) {
                    return Err(format!(
                        "a logit of the step at position {} is not finite (row {i}): the file's \
                         weights are no model for a clause that compares bits",
                        s.pos()
                    ));
                }
                picked.push(argmax);
                rows.push(row.to_vec());
                at = argmax;
            }
            Out::Argmax(_) => return Err("a logits step answered an argmax".to_owned()),
        }
    }
    Ok((picked, rows))
}

/// `k_state`: see the module's doc.
fn k_state(s: &mut Session, ids: &[u32]) -> Clause {
    let mut said = Vec::new();
    for &p in &PROBE {
        let prompt: Vec<u32> = ids.iter().copied().cycle().take(p).collect();
        s.reset().map_err(|e| e.to_string())?;
        let t = Instant::now();
        let first = Target::prompt(s, &prompt, Want::Argmax)
            .map_err(|e| e.to_string())?
            .argmax();
        let prefill_ms = t.elapsed().as_secs_f64() * 1e3;
        if s.pos() as usize != p {
            return Err(format!("P={p}: the prompt left the session at {}", s.pos()));
        }
        let predicted = s.bytes_now();
        let mut bytes = Vec::with_capacity(predicted as usize);
        let t = Instant::now();
        let wrote = s.save(&mut bytes).map_err(|e| e.to_string())?;
        let save_ms = t.elapsed().as_secs_f64() * 1e3;
        if wrote != predicted || bytes.len() as u64 != predicted {
            return Err(format!(
                "P={p}: bytes_now says {predicted}; save wrote {wrote} ({} in hand)",
                bytes.len()
            ));
        }
        if s.peek(&bytes).map_err(|e| e.to_string())? as usize != p {
            return Err(format!("P={p}: peek of the saved bytes is not {p}"));
        }
        let (ids_a, rows_a) = steps(s, first)?;
        // The planes' rows survive a reset, so a restore that wrote fewer rows than a save took
        // would read the straight run's own rows back and pass. Other ids over the same positions
        // and the picks' (every row the restore must write is now another sequence's) take the
        // session before the restore, as another request takes the slot.
        s.reset().map_err(|e| e.to_string())?;
        let vocab = u32::try_from(s.vocab_cut()).map_err(|e| e.to_string())?;
        let other: Vec<u32> = ids
            .iter()
            .copied()
            .cycle()
            .take(p + STEPS)
            .map(|t| (t + 1) % vocab)
            .collect();
        Target::prompt(s, &other, Want::Argmax).map_err(|e| e.to_string())?;
        let t = Instant::now();
        let at = s
            .restore(&mut bytes.as_slice())
            .map_err(|e| e.to_string())?;
        let restore_ms = t.elapsed().as_secs_f64() * 1e3;
        if at as usize != p || s.pos() as usize != p {
            return Err(format!(
                "P={p}: the restore answered {at} and left the session at {}",
                s.pos()
            ));
        }
        let mut again = Vec::with_capacity(bytes.len());
        s.save(&mut again).map_err(|e| e.to_string())?;
        if again != bytes {
            let at = again.iter().zip(&bytes).position(|(x, y)| x != y);
            return Err(format!(
                "P={p}: save, restore, save is not the same bytes ({} against {}; the first byte \
                 that differs is {at:?})",
                again.len(),
                bytes.len()
            ));
        }
        let (ids_b, rows_b) = steps(s, first)?;
        if ids_a != ids_b {
            return Err(format!(
                "P={p}: the restored run picked {ids_b:?}; the straight run {ids_a:?}"
            ));
        }
        let parted = rows_a
            .iter()
            .zip(&rows_b)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .filter(|(x, y)| x.to_bits() != y.to_bits())
                    .count()
            })
            .sum::<usize>();
        if parted > 0 {
            return Err(format!(
                "P={p}: {parted} logits of the restored run part from the straight run's, bit for \
                 bit"
            ));
        }
        // A state another shape wrote is refused by name, and the refusal leaves the session where
        // it stood.
        let mut bad = bytes.clone();
        bad[3] ^= 0xFF;
        let before = s.pos();
        if !matches!(s.peek(&bad), Err(StateFault::Format(_)))
            || !matches!(
                s.peek(&bytes[..bytes.len() - 1]),
                Err(StateFault::Format(_))
            )
            || !matches!(s.restore(&mut bad.as_slice()), Err(StateFault::Format(_)))
            || s.pos() != before
        {
            return Err(format!(
                "P={p}: a state with a wrong tag, or one byte short, was not refused by name, or \
                 the refusal moved the session"
            ));
        }
        println!(
            "k_state P={p}: {predicted} bytes, picks {ids_a:?} equal, {} logits rows bit equal; \
             save {save_ms:.1} ms, restore {restore_ms:.1} ms, prefill {prefill_ms:.1} ms \
             [side reading, no lease]",
            rows_a.len()
        );
        said.push(format!("{p}:{predicted}"));
    }
    Ok(Verdict::Noted(format!(
        "at {} prompt lengths (position:bytes {}), a restored sequence's {STEPS} picks and logits \
         rows are the straight run's bit for bit, a save of it is the first save's bytes, and a \
         state with a wrong tag or one byte short is refused by name",
        PROBE.len(),
        said.join(" ")
    )))
}

/// The row's run: the open, then the clauses `only` leaves.
pub fn run(args: &[String], only: Option<&str>) -> ExitCode {
    if let Some(name) = only
        && !NAMES.contains(&name)
    {
        println!("{GATE}: row qwen38 has no clause named {name}; its clauses are {NAMES:?}");
        return ExitCode::from(64);
    }
    let path = match flag(args, "--model") {
        Some(p) => Ok(PathBuf::from(p)),
        None => mlx_split::path(super::row::current().arch),
    };
    let path = match path {
        Ok(p) => p,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let file = match ModelFile::open(&path) {
        Ok(f) => f,
        Err(e) => {
            println!("clause open: FAIL ({}: {e})", path.display());
            return ExitCode::FAILURE;
        }
    };
    let instance = match Session::instance_of(&file, CTX) {
        Ok(i) => i,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    drop(file);
    let device = match MetalDevice::open(instance) {
        Ok(d) => d,
        Err(e @ DeviceError::Unsupported { .. }) => {
            println!("clause open: REFUSED ({e})");
            return ExitCode::from(78);
        }
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let t = Instant::now();
    let open =
        || Session::open(&device, device.library(), &path, CTX, None).map_err(|e| e.to_string());
    let mut session = match open() {
        Ok(s) => s,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "session: {} ({} layers, ctx {CTX}) open in {:.1} s; row qwen38, instance {}",
        path.display(),
        session.checked().layers.len(),
        t.elapsed().as_secs_f64(),
        instance.name,
    );
    let ids = match sets::prompt_ids(64) {
        Ok(ids) => ids
            .into_iter()
            .map(|t| t % u32::try_from(session.vocab_cut()).expect("a vocabulary fits u32"))
            .collect::<Vec<u32>>(),
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let mut report = Report::new();
    if only.is_none_or(|o| o == "k_state") {
        bloomery_metal::stream::breadcrumb_clause("k_state");
        report.clause("k_state", k_state(&mut session, &ids));
    }
    // The server's engine takes a session of its own: this one is let go first, since a second
    // session does not fit beside the first on the gate's Mac.
    drop(session);
    if only.is_none_or(|o| o == "k_cache") {
        bloomery_metal::stream::breadcrumb_clause("k_cache");
        report.clause("k_cache", cache::k_cache::<Qwen4>(&open, &path, CTX, &ids));
    }
    let scope = match only {
        Some(name) => format!(" (row qwen38, only {name})"),
        None => " (row qwen38)".to_string(),
    };
    report.finish(&format!("{GATE}{scope}"))
}
