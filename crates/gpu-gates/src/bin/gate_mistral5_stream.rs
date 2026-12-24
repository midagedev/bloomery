//! GPU gate for the Mistral 5 prompt stream's `admit` on a placed load (`crates/gpu-mistral5`, the body's `stream`
//! module and [`Body::open_placed_with`]) over the cut fixture (`/models/fixtures/mistral5-cut`, `M-M-M*E`: one `E` block
//! of 512 experts). Fixture tier only. No live tree is read.
//!
//! It places the folder in place, as users load it, with [`CARD_EXPERTS`] of the block's experts on the card and the rest on
//! the host, passes of [`PASS_ROWS`] rows, the machine at [`RESIDENT`]: the machine's source stages a host expert's MXFP4
//! rows from their code and scale planes into the card's MXFP4 blocks. [`COPY_CASE`] runs once more on the cut written as
//! one GGUF file (the writer `generate_mistral5 --write-split` runs, `shared/mistral5_split.rs`) to a scratch path it
//! removes after, whose blocks the source stages as the file holds them.
//!
//! - `stream_split_refused`: `split` is refused in the form refusal (`XSTREAM_FORM`) the unset rule answers with `admit`.
//! - `stream_admit_<case>_matches_off`, each of [`CASES`] on a fresh load (an admit call keeps its placement): one id fed
//!   the case's count of times (every row of a unit routes alike, so the pick's counts pass the admit floor) as a prompt
//!   and [`STEPS`] steps, with the stream `off`, then `admit` fed the `off` run's ids. The premise that keeps it from
//!   proving nothing: the `admit` call admitted an expert. The `off` call picked none; each
//!   admit moved [`ADMIT_BYTES`] (an expert's up and down blocks); in the unit whose pick moved them, the host's union
//!   listed fewer slots than `off`'s (the moved experts serve that unit's rows from the card); every logits row is within
//!   [`LOGITS_BAND`] of the `off` run's and its argmax the `off` run's wherever that row's margin is [`MARGIN_FLOOR`] or
//!   more.
//! - `bulk_<arm>_matches_units`, each of [`BULK_ARMS`] on one load of [`BULK_CARD_EXPERTS`] on the card: the taps' `p300`
//!   ids run on to [`BULK_IDS`] as a prompt and [`STEPS`] steps, first in the load's small passes, then as bulk passes fed
//!   the same ids: `c1` two passes of one chunk of [`BULK_ROWS`] rows, `c2` one pass of two (the prompt's rest stays with
//!   the small passes). The premises: the lane copied experts (the loan's, off the card for the call) and the host summed
//!   some. Every logits row is within [`BULK_BAND`] of the small passes' and its argmax theirs under the same margin rule.
//!   After each arm the small passes run again and read their own first rows bit for bit: the loan gave back every slot
//!   they read. Every walk starts from the load's card set (`from_seed`): the steps of the one before move experts.
//! - `bulk_<arm>_shape`: the cut's one `E` block lends alone, and `c1` runs [`BULK_ARMS`]' two passes: the case where a
//!   pass's first copies follow its last ones in the call's order with no other block between, so a feed that reads on
//!   past its pass takes the next pass's copies (a device fault in block 3).
//! - `bulk_tight_*`, the clauses of an arm, on a load of its own of [`TIGHT_CARD_EXPERTS`]: [`TIGHT_CHUNKS`] chunks a pass
//!   asked of it with copies of [`TIGHT_PART`] experts, narrowed to what its experts lend ([`Body::fit_bulk`]), so chunks
//!   drop and the block's experts pass as many copies as the ring's three hold in turns. Mutant: a copy's places counted
//!   over the block's lent experts modulo the family's copy size, not from the copy's start, which only small copies
//!   show.
//! - `bulk_unset_says_why`, on that load, whose one lending block cannot lend the family's own pass its room: the lever unset
//!   ([`Body::arm_bulk`] of `None`) makes no buffers, lends nothing and says so with the reason, and the prompt reads the small
//!   passes' rows bit for bit; `on` is refused by name with the same reason, and `off` says it was set.
//! - `bulk_floor_is_units`: with the bulk prompt armed, a prompt one id under its least length reads the small passes' rows bit
//!   for bit and the lane copies nothing; one of that length copies.
//! - `bulk_two_slots_<slot>_prompt`, `bulk_two_slots_<slot>_steps_logit_max_abs`, on a load of its own: two texts prompted in bulk
//!   one after the other, each in its slot, then stepped in turns. Each prompt's last row is the one-slot walk's bit for bit (the
//!   prompts count for no residency move); a step's row is within [`LOGITS_BAND`] of it, since the other slot's steps move
//!   experts too. FAIL-first: a slot change that leaves the GDP state where it stands turns the first slot's steps red.
//! - `bulk_loan_slots`, `bulk_loan_owed`, `bulk_copy_fails_late_first` and `_last`, `bulk_loan_open_fails`, `bulk_loan_way_back_fails`, last on that load
//!   (`shared/mistral5_loan.rs`):
//!   every slot the loans gave back, a way back a stack may not cut short, and a loan that stops part-way, at its first lender.
//!
//! FAIL-first (by hand, in the round's report): the shadow's places read before the pick (the card's places name the host
//! for the experts the pick moved, which the host's moved map leaves out, so nobody serves those rows of the pick's unit)
//! turns the `u1` and `m24` logits rows red; the machine's source leaving the down uncopied turns the logits rows red; a
//! floor no unit reaches turns the premises, the bytes and `serves_its_unit` red.

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_taps.rs"]
#[allow(
    dead_code,
    reason = "the taps helpers serve several gates; this one reads the ledger alone"
)]
mod mistral5_taps;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_drafts.rs"]
#[allow(
    dead_code,
    reason = "shared by the Mistral 5 gates; the taps module names it"
)]
mod mistral5_drafts;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_loan.rs"]
mod mistral5_loan;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_split.rs"]
mod mistral5_split;

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(not(all(feature = "mistral5", feature = "hf")))]
fn main() {
    eprintln!("gate_mistral5_stream needs the mistral5 and hf features");
    std::process::exit(2);
}

#[cfg(all(feature = "mistral5", feature = "hf"))]
mod gate {
    use bloomery_gpu::folder::{Folder, Model};
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::host::xstream::{XMode, XSTREAM_FORM, XStreamBody};
    use bloomery_gpu::{GpuError, GpuModel};
    use bloomery_gpu_gates::{GateError, checks_failed};
    use bloomery_gpu_mistral5::body::Body;
    use model::placement::{PlanLevers, workstation};
    use model_hf::arch::mistral5::Checkpoint;
    use model_hf::folder::{self, Ask};
    use refset::arch::mistral5::{self as taps, TapSet};
    use runtime::bulk::BulkLimits;
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use super::gate_card;
    use super::mistral5_loan::{from_seed, loan_clauses, seed_experts};
    use super::mistral5_split::write_split;
    use super::mistral5_taps::{Checks, max_abs};

    pub const NAME: &str = "gate_mistral5_stream";

    /// Positions the state holds: the skewed prompt and its steps.
    const CTX: usize = 512;
    /// Rows a pass takes.
    const PASS_ROWS: usize = 64;
    /// The cut block's experts on the card (of 512): the id prefix, the rest the host's.
    const CARD_EXPERTS: u64 = 256;
    /// The machine a server runs by default (as ERNIE 5.5's gate): no pinned expert, one spare slot a block.
    const RESIDENT: Residency = Residency::mid(0, 1);
    /// The prompts, one id repeated (every row of a unit routes alike, so a unit's count of each of its experts is near
    /// its rows, past the family's admit floor, 16): `u1` one unit of [`PASS_ROWS`] rows, its last row in the unit whose
    /// pick moved the experts (the card's GEMM form); `u2` two units, the second's rows served by the experts the first
    /// unit's pick moved; `m24` 24 rows, under the GEMM form's 32 (the card's per-row form).
    const CASES: [(&str, usize); 3] = [("u1", PASS_ROWS), ("u2", 2 * PASS_ROWS), ("m24", 24)];
    /// The case on the cut written as one GGUF file: `u2`'s prompt.
    const COPY_CASE: (&str, usize) = ("copy_u2", 2 * PASS_ROWS);
    /// The bulk clause's experts on the card: half of them are the most the block lends, room for three copies of 64.
    const BULK_CARD_EXPERTS: u64 = 480;
    /// Rows of a bulk pass's chunk (one tile of the wide products' columns).
    const BULK_ROWS: usize = 192;
    /// The bulk clause's prompt: two passes and 40 rows the small passes take.
    const BULK_IDS: usize = 2 * BULK_ROWS + 40;
    /// The arms: chunks a pass, and the passes they make of [`BULK_IDS`].
    const BULK_ARMS: [(&str, (usize, usize)); 2] = [("c1", (1, 2)), ("c2", (2, 1))];
    /// The tight arm's card experts, whose upper halves lend about 160 MB of the block's stacks. [derived]
    const TIGHT_CARD_EXPERTS: u64 = 96;
    /// The chunks a pass the tight arm asks for, more than its experts lend room to.
    const TIGHT_CHUNKS: usize = 8;
    /// The experts of the tight arm's copies, far under [`TIGHT_CARD_EXPERTS`]'s lent half so the ring turns over.
    const TIGHT_PART: usize = 4;
    /// The logits of a bulk prompt against the small passes', max |delta|. PIN(2026-12-22): twice 0.116, the largest the same
    /// cut's one-step walk moves over 15 lengths of 32 to 428 ids when its GDP projections go from BF16 to MXFP8
    /// activations: the two ways part by which rows share a scale, in the experts' activations and in those projections'.
    const BULK_BAND: f64 = 0.232;
    /// Greedy steps after the prompt.
    const STEPS: usize = 4;
    /// The bytes one admit moves: an expert's up (4096 rows of 768) and down (768 rows of 4096) as MXFP4 blocks, 17 bytes a
    /// 32 values [derived: 2 x 4096 x 768 / 32 x 17].
    const ADMIT_BYTES: u64 = 2 * 4096 * 768 / 32 * 17;
    /// The logits of the `admit` run against the `off` run's, max |delta|: the moved experts computed on the card's MXFP4
    /// leg where the host's leg computed them, the two tiers' rounding of the same experts.
    /// PIN(2026-12-18): 2^-8. Measured on the prompt's row 2.598e-3 (`u1`), 1.024e-3 (`u2`), 1.686e-3 (`m24`) and 0 on every
    /// step's (RTX 5090; no step routes a moved expert), so the band is 1.5x the largest; the places read before the pick
    /// read 8.325e-3 (`u1`) and 1.306e-2 (`m24`), a down left uncopied 9.795e-3 to 1.264e-2, each 2.1x the band or more.
    const LOGITS_BAND: f64 = 1.0 / 256.0;
    /// A logits row whose top-1 margin is this or more must keep its argmax: twice the band, since a shift of at most the
    /// band on every logit moves the margin by at most twice it.
    const MARGIN_FLOOR: f32 = (2.0 * LOGITS_BAND) as f32;

    /// The cut written as one GGUF file at `out` (the folder's MXFP4 rows made ggml's blocks).
    fn write_cut(out: &Path) -> Result<(), GateError> {
        let opened =
            folder::open_untokenized::<Checkpoint>(Path::new(taps::MODEL), Ask::default())?;
        write_split(&opened.header, &opened.source, out, &|_| true)
    }

    /// The cut at `path` (the folder, or the written file) placed with `card` experts on the card, under `residency`.
    fn open(path: &Path, card: u64, residency: Residency) -> Result<GpuModel<Body>, GateError> {
        let (header, source) = if path.extension().is_some_and(|e| e == "gguf") {
            let split =
                gguf::Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            (split, None)
        } else {
            let opened = folder::open_untokenized::<Checkpoint>(path, Ask::default())?;
            (opened.header, Some(opened.source))
        };
        let mut inputs = model::arch::mistral5::place::plan_inputs(&header, PASS_ROWS)?;
        inputs.room = workstation::host_available_read()?;
        let machine = workstation::plan_on(gate_card::room()?, inputs.model.layers);
        let place = PlanLevers {
            card_experts_cap: Some(card),
            ..PlanLevers::default()
        };
        let plan = inputs.plan(&machine, CTX as u64, &place)?;
        let host = bloomery_levers::HostCfg {
            populate: residency != Residency::Off,
            ..bloomery_levers::at_main(&[])?.host()
        };
        let load: Model = match source {
            Some(source) => Folder::new(header, source).into(),
            None => header.into(),
        };
        Ok(Body::open_placed_with(
            load,
            (&plan, &inputs),
            0,
            host,
            (CTX, PASS_ROWS, residency),
        )?)
    }

    /// What one run reads: the argmax and the logits row after the prompt and after each step, the prompt call's picks,
    /// admitted experts and their bytes, and the host slots and experts its union listed in the prompt's first unit.
    struct Run {
        tokens: Vec<u32>,
        rows: Vec<Vec<f32>>,
        picks: usize,
        admitted: usize,
        bytes: u64,
        first_unit: (u64, usize),
    }

    /// `ids` as a prompt from a reset with the stream at `mode`, then [`STEPS`] steps fed `forced`'s ids, or each step's own
    /// greedy id where `forced` is `None`.
    fn run_at(
        m: &mut GpuModel<Body>,
        mode: XMode,
        ids: &[u32],
        forced: Option<&[u32]>,
    ) -> Result<Run, GateError> {
        {
            let (gpu, _, body) = m.body_parts(NAME)?;
            body.set_xstream(gpu, mode)?;
            body.set_prompt_stats(gpu, true)?;
        }
        m.reset()?;
        let mut tokens = vec![Body::prompt(m, ids)?];
        let mut rows = vec![m.logits()?];
        let body = m.body_parts(NAME)?.2;
        let (records, _) = body.take_stream_records();
        let stats = body
            .take_prompt_stats()
            .ok_or("the armed prompt timing recorded no pass")?;
        let first_unit = stats
            .rows
            .iter()
            .filter(|r| r.b == 0)
            .fold((0, 0), |(s, e), r| (s + r.slots, e + r.experts));
        let admitted = records.iter().map(|(_, p)| p.admitted).sum();
        let bytes = records.iter().map(|(_, p)| p.bytes).sum();
        while tokens.len() <= STEPS {
            let at = tokens.len() - 1;
            let id = forced.map_or(tokens[at], |f| f[at]);
            tokens.push(m.step(&[id])?);
            rows.push(m.logits()?);
        }
        Ok(Run {
            tokens,
            rows,
            picks: records.iter().filter(|(_, p)| p.admitted > 0).count(),
            admitted,
            bytes,
            first_unit,
        })
    }

    /// A logits row's largest value less its second largest.
    fn margin(row: &[f32]) -> f32 {
        let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &v in row {
            if v > first {
                second = first;
                first = v;
            } else if v > second {
                second = v;
            }
        }
        first - second
    }

    /// Clause `stream_admit_<case>_matches_off` (module doc) on `m`, its stream `off` again after.
    fn admit_matches_off(
        ck: &mut Checks,
        m: &mut GpuModel<Body>,
        id: u32,
        (case, n): (&str, usize),
    ) -> Result<(), GateError> {
        let ids = vec![id; n];
        let off = run_at(m, XMode::Off, &ids, None)?;
        let on = run_at(m, XMode::Admit, &ids, Some(&off.tokens[..STEPS]));
        {
            let (gpu, _, body) = m.body_parts(NAME)?;
            body.set_xstream(gpu, XMode::Off)?;
            body.set_prompt_stats(gpu, false)?;
        }
        let on = on?;
        ck.line(
            &format!("stream_admit_{case}_premise"),
            on.admitted > 0,
            &format!(
                "the admit call admitted {} experts in {} picks (the skewed prompt's counts)",
                on.admitted, on.picks
            ),
        );
        ck.line(
            &format!("stream_off_{case}_picks_none"),
            off.picks == 0 && off.admitted == 0,
            &format!("off picks {} admitted {}", off.picks, off.admitted),
        );
        ck.line(
            &format!("stream_admit_{case}_serves_its_unit"),
            on.first_unit.0 < off.first_unit.0,
            &format!(
                "the first unit's union listed {} host slots over {} experts under admit, {} over {} off",
                on.first_unit.0, on.first_unit.1, off.first_unit.0, off.first_unit.1
            ),
        );
        let want = on.admitted as u64 * ADMIT_BYTES;
        ck.line(
            &format!("stream_admit_{case}_bytes"),
            on.admitted > 0 && on.bytes == want,
            &format!(
                "{} B for {} admits; an expert's up and down blocks are {ADMIT_BYTES} B ({want} B)",
                on.bytes, on.admitted
            ),
        );
        for (k, (a, b)) in on.rows.iter().zip(&off.rows).enumerate() {
            ck.band(
                &format!("stream_admit_{case}_matches_off_row{k}_logit_max_abs"),
                "admit logit max |delta|",
                max_abs(a, b),
                LOGITS_BAND,
            );
            let judged = margin(b) >= MARGIN_FLOOR;
            ck.line(
                &format!("stream_admit_{case}_matches_off_row{k}_argmax"),
                on.tokens[k] == off.tokens[k] || !judged,
                &format!(
                    "admit {} off {} (off's margin {:.3}, judged {judged})",
                    on.tokens[k],
                    off.tokens[k],
                    margin(b)
                ),
            );
        }
        Ok(())
    }

    /// The argmax and the logits row after `ids` as a prompt from a reset and after each of [`STEPS`] steps, fed `forced`'s
    /// ids or each step's own.
    fn walk(
        m: &mut GpuModel<Body>,
        ids: &[u32],
        forced: Option<&[u32]>,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), GateError> {
        from_seed(m)?;
        let mut tokens = vec![Body::prompt(m, ids)?];
        let mut rows = vec![m.logits()?];
        while tokens.len() <= STEPS {
            let at = tokens.len() - 1;
            let id = forced.map_or(tokens[at], |f| f[at]);
            tokens.push(m.step(&[id])?);
            rows.push(m.logits()?);
        }
        Ok((tokens, rows))
    }

    /// The bulk prompt on `m`, a pass of one chunk.
    fn arm_bulk(m: &mut GpuModel<Body>) -> Result<(), GateError> {
        let (gpu, w, body) = m.body_parts(NAME)?;
        body.set_bulk(gpu, w, Some(bulk_limits(1)))?
            .map_err(|why| format!("the bulk prompt's buffers: {why}").into())
    }

    /// Clause `bulk_unset_says_why` (module doc) on `m`.
    fn bulk_unset_says_why(
        ck: &mut Checks,
        m: &mut GpuModel<Body>,
        ids: &[u32],
    ) -> Result<(), GateError> {
        const WHY: &str = "too few experts on the card to lend a pass its room";
        let units = walk(m, ids, None)?;
        let (off, line, bytes, on) = {
            let (gpu, w, body) = m.body_parts(NAME)?;
            let off = body.arm_bulk(gpu, w, Some(false))?;
            let line = body.arm_bulk(gpu, w, None)?;
            let on = body.arm_bulk(gpu, w, Some(true)).map_err(|e| e.to_string());
            (off, line, body.bulk_bytes(), on)
        };
        let same = walk(m, ids, None)? == units;
        let none = m.body_parts(NAME)?.2.take_bulk_stats().is_none();
        ck.line(
            "bulk_unset_says_why",
            line == format!("bulk_prompt=off ({WHY})")
                && off == "bulk_prompt=off (set)"
                && matches!(&on, Err(e) if e.contains("BLOOMERY_BULK_PROMPT=on") && e.contains(WHY))
                && bytes == (0, 0)
                && none
                && same,
            &format!(
                "unset {line:?}, off {off:?}, on {on:?}; {bytes:?} B held and lent; no bulk record {none}; the small passes' \
                 rows {same}"
            ),
        );
        Ok(())
    }

    /// Clause `bulk_floor_is_units` (module doc) on `m`, whose bulk prompt is off, and armed after.
    fn bulk_floor_is_units(
        ck: &mut Checks,
        m: &mut GpuModel<Body>,
        ids: &[u32],
    ) -> Result<(), GateError> {
        let least = bulk_limits(1).least;
        let units = walk(m, &ids[..least - 1], None)?;
        arm_bulk(m)?;
        let mut copied = |ids: &[u32]| -> Result<_, GateError> {
            let read = walk(m, ids, None)?;
            let stats = m.body_parts(NAME)?.2.take_bulk_stats();
            Ok((
                read,
                stats.ok_or("the bulk prompt kept no record")?.0.experts,
            ))
        };
        let (under, none) = copied(&ids[..least - 1])?;
        let (_, some) = copied(&ids[..least])?;
        ck.line(
            "bulk_floor_is_units",
            under == units && none == 0 && some > 0,
            &format!(
                "{} ids: the small passes' rows {}, {none} experts copied; {least} ids: {some}",
                least - 1,
                under == units
            ),
        );
        Ok(())
    }

    /// Clauses `bulk_two_slots_*` (module doc) on `m`, a load of its own of one sequence.
    fn bulk_two_slots(
        ck: &mut Checks,
        m: &mut GpuModel<Body>,
        ids: &[u32],
    ) -> Result<(), GateError> {
        // Another text: the first slot's from its middle on, whole bulk passes.
        let turned: Vec<u32> = (ids[ids.len() / 2..].iter().chain(ids).copied())
            .take(2 * BULK_ROWS)
            .collect();
        let texts = [ids, &turned];
        arm_bulk(m)?;
        let alone = [walk(m, texts[0], None)?, walk(m, texts[1], None)?];
        let copied = m.body_parts(NAME)?.2.take_bulk_stats();
        m.add_slots(2)?;
        m.residency_reset()?;
        let mut rows = [Vec::new(), Vec::new()];
        for s in [1, 0] {
            m.select_slot(s)?;
            m.reset()?;
        }
        for (s, ids) in texts.into_iter().enumerate() {
            m.select_slot(s)?;
            Body::prompt(m, ids)?;
            rows[s].push(m.logits()?);
        }
        for k in 0..STEPS {
            for (s, rows) in rows.iter_mut().enumerate() {
                m.select_slot(s)?;
                m.step(&[alone[s].0[k]])?;
                rows.push(m.logits()?);
            }
        }
        for (s, (rows, (_, want))) in rows.iter().zip(&alone).enumerate() {
            ck.line(
                &format!("bulk_two_slots_{s}_prompt"),
                rows[0] == want[0] && copied.is_some_and(|c| c.0.experts > 0),
                &format!(
                    "{} ids in slot {s} of 2, max |delta| of the last row to the one-slot walk {:.3e}",
                    texts[s].len(),
                    max_abs(&rows[0], &want[0])
                ),
            );
            let worst = (rows[1..].iter().zip(&want[1..]))
                .map(|(a, b)| max_abs(a, b))
                .fold(0.0, f64::max);
            ck.band(
                &format!("bulk_two_slots_{s}_steps_logit_max_abs"),
                "logit max |delta| of the steps taken in turns to the one-slot walk's",
                worst,
                LOGITS_BAND,
            );
        }
        Ok(())
    }

    /// The limits of a pass of `chunks` chunks.
    fn bulk_limits(chunks: usize) -> BulkLimits {
        BulkLimits {
            chunk_rows: BULK_ROWS,
            pass_rows: chunks * BULK_ROWS,
            grain: BULK_ROWS,
            least: BULK_ROWS / 2,
        }
    }

    /// Clause `bulk_<arm>_matches_units` (module doc) on `m`, its bulk prompt off again after: `chunks` chunks a pass
    /// asked, with copies of `part` experts where given, which the card's experts narrow to fewer, and `passes` passes.
    fn bulk_matches_units(
        ck: &mut Checks,
        m: &mut GpuModel<Body>,
        ids: &[u32],
        (arm, chunks, part, passes): (&str, usize, Option<usize>, usize),
    ) -> Result<(), GateError> {
        let asked = bulk_limits(chunks);
        let lenders = m.body(NAME)?.hosted_blocks();
        if m.body(NAME)?.bulk_bytes() != (0, 0) {
            return Err(
                format!("{NAME}: {arm}: the bulk prompt is armed before the units' walk").into(),
            );
        }
        let units = walk(m, ids, None)?;
        let armed = {
            let (gpu, w, body) = m.body_parts(NAME)?;
            body.fit_bulk(gpu, w, asked, part)?
                .map_err(|why| format!("the bulk prompt's buffers: {why}"))?
        };
        let runs = runtime::bulk::passes(ids.len(), &armed).len();
        ck.line(
            &format!("bulk_{arm}_shape"),
            runs == passes
                && lenders.len() == 1
                && (armed.pass_rows < asked.pass_rows) == part.is_some(),
            &format!(
                "{runs} passes (want {passes}) of {} rows of {} asked; lending blocks {lenders:?}",
                armed.pass_rows, asked.pass_rows
            ),
        );
        let bulk = walk(m, ids, Some(&units.0[..STEPS]));
        let stats = {
            let (gpu, w, body) = m.body_parts(NAME)?;
            let stats = body.take_bulk_stats();
            // Refused by name, as asked.
            let _ = body.set_bulk(gpu, w, None)?;
            stats
        };
        let (tokens, rows) = bulk?;
        let (lane, share) = stats.ok_or("the bulk prompt kept no record")?;
        ck.line(
            &format!("bulk_{arm}_premise"),
            lane.experts > 0 && share.hosted > 0,
            &format!(
                "the lane copied {} experts, the host summed {} over {} slots",
                lane.experts, share.hosted, share.host_slots
            ),
        );
        for (k, (a, b)) in rows.iter().zip(&units.1).enumerate() {
            ck.band(
                &format!("bulk_{arm}_matches_units_row{k}_logit_max_abs"),
                "bulk logit max |delta|",
                max_abs(a, b),
                BULK_BAND,
            );
            let judged = f64::from(margin(b)) >= 2.0 * BULK_BAND;
            ck.line(
                &format!("bulk_{arm}_matches_units_row{k}_argmax"),
                tokens[k] == units.0[k] || !judged,
                &format!(
                    "bulk {} units {} (the units' margin {:.3}, judged {judged})",
                    tokens[k],
                    units.0[k],
                    margin(b)
                ),
            );
        }
        let again = walk(m, ids, None)?;
        ck.line(
            &format!("bulk_{arm}_gives_back"),
            again == units,
            &format!(
                "the small passes after it read {:?}, before it {:?}",
                again.0, units.0
            ),
        );
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let t0 = Instant::now();
        let mut ck = Checks::default();
        let set = TapSet::named(&taps::TAPS, taps::CUT)?;
        let id = *set
            .prompt("p8")?
            .ids("prompt_ids")?
            .last()
            .ok_or("the cut's p8 holds no id")?;

        let folder = Path::new(taps::MODEL);
        let mut m = open(folder, CARD_EXPERTS, RESIDENT)?;
        println!(
            "{NAME}: the folder placed in {:.1} s: card experts {:?}, hosted blocks {:?}, xstream={}",
            t0.elapsed().as_secs_f64(),
            m.body(NAME)?.card_experts(),
            m.body(NAME)?.hosted_blocks(),
            m.body(NAME)?.xstream_word()
        );
        let split = {
            let (gpu, _, body) = m.body_parts(NAME)?;
            body.set_xstream(gpu, XMode::Split)
        };
        ck.line(
            "stream_split_refused",
            matches!(
                &split,
                Err(GpuError::Shape {
                    what: XSTREAM_FORM,
                    ..
                })
            ),
            &format!("{split:?}"),
        );
        drop(m);
        for case in CASES {
            // A fresh load a case: the admit call keeps its placement, which the next case's `off` would start from.
            let mut m = open(folder, CARD_EXPERTS, RESIDENT)?;
            admit_matches_off(&mut ck, &mut m, id, case)?;
        }

        {
            let mut m = open(folder, BULK_CARD_EXPERTS, RESIDENT)?;
            let p300 = set.prompt("p300")?.ids("prompt_ids")?;
            let ids: Vec<u32> = p300.iter().copied().cycle().take(BULK_IDS).collect();
            arm_bulk(&mut m)?;
            let loaded = seed_experts(&mut m)?;
            {
                let (gpu, w, body) = m.body_parts(NAME)?;
                // Refused by name, as asked.
                let _ = body.set_bulk(gpu, w, None)?;
            }
            for (arm, (chunks, passes)) in BULK_ARMS {
                bulk_matches_units(&mut ck, &mut m, &ids, (arm, chunks, None, passes))?;
            }
            bulk_unset_says_why(&mut ck, &mut m, &ids)?;
            bulk_floor_is_units(&mut ck, &mut m, &ids)?;
            loan_clauses(&mut ck, &mut m, &loaded, (&ids, BULK_ROWS, 8), 0)?;
            drop(m);
            let mut m = open(folder, BULK_CARD_EXPERTS, RESIDENT)?;
            bulk_two_slots(&mut ck, &mut m, &ids)?;
            drop(m);
            let mut m = open(folder, TIGHT_CARD_EXPERTS, RESIDENT)?;
            let tight = ("tight", TIGHT_CHUNKS, Some(TIGHT_PART), 1);
            bulk_matches_units(&mut ck, &mut m, &ids, tight)?;
        }

        let path: PathBuf =
            std::env::temp_dir().join(format!("{NAME}-{}.gguf", std::process::id()));
        let t = Instant::now();
        write_cut(&path)?;
        println!(
            "{NAME}: the cut written to {} in {:.1} s",
            path.display(),
            t.elapsed().as_secs_f64()
        );
        let judged = (|| -> Result<(), GateError> {
            let mut m = open(&path, CARD_EXPERTS, RESIDENT)?;
            admit_matches_off(&mut ck, &mut m, id, COPY_CASE)
        })();
        let removed = std::fs::remove_file(&path);
        judged?;
        removed.map_err(|e| format!("remove {}: {e}", path.display()))?;
        ck.summary(t0.elapsed().as_secs_f64());
        if ck.failed > 0 {
            return Err(checks_failed());
        }
        println!("{NAME}: PASS");
        Ok(())
    }
}
