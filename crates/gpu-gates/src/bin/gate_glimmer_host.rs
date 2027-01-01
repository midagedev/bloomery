//! The Muse Glimmer host layers' gate: a trunk whose first [`HOST`] layers run on the host (`bloomery_gpu_glimmer::host`, what
//! `--host-layers` serves) against the same file whole on the card and against mainline llama.cpp. The file is a cut of Meta's
//! Q4_K GGUF (`tools/ref/glimmer-q4k-cut.py --layers 10`, `<fixture root>/glimmer-q4k/`): layers 0 to 9 in the file's stored
//! bytes, so that the host's five and the card's five each hold sliding layers and a full one (3 and 7). Layer l of the cut is
//! layer l of the file, so the frozen node dumps of the whole file (`refset::arch::glimmer::LCPP`, sets a to d) hold its taps.
//!
//! A split load taps the rows its first walked layer reads and every card layer's output, compared by the layer the rows enter. Two arms run a prompt's units: `units`, the host layers on the host, and `stream`, the host layers on the
//! card through one layer's room (`bloomery_gpu_glimmer::stream`). A step always runs them on the host.
//!
//! The clauses (each line ends in PASS or FAIL):
//!
//! - `taps_{a,b,c}_{steps,units}`, `taps_d_{units,stream}`: the taps within [`TAP_BAND`] of the node dumps' rows. Sets a to c are
//!   shorter than a streamed unit; set d's prompt is units and its one dumped position, 2,199, a step on the keys they left.
//! - `{units,stream}_is_whole`, `stream_tiles_is_whole`: [`WRAP_IDS`] ids, past the card rings' rows, as a prompt and
//!   [`TAIL`] steps against the whole-card load's: the taps from [`TAPS_FROM`] and the tail's logits within [`WHOLE_BAND`], a
//!   unit's attention a row at a time (`BLOOMERY_PASS_ATTN=rows`), and on the tensor cores as a load serves it with no lever set.
//! - `stream_ran`: the `stream` arm's prompt walked layer 0 on the card, and its logits are not the `units` arm's bits.
//! - `{units,stream}_draft_taps`: the rows a block draft reads at a host layer and a card layer ([`DRAFT_LAYERS`]), of a
//!   prompt's last positions, against the whole-card load's within [`WHOLE_BAND`].
//! - `graph_is_eager`: the captured step, which replays the copy of the host's rows, against the eager one, bit for bit.
//! - `rollback`: [`DEEP_IDS`] ids, past where the host drops a sliding layer's oldest keys, taken back [`REACH`] positions and
//!   continued by steps and by a streamed unit, against a fresh run, within [`WALK_BAND`].
//! - `mark_rollback`, `mark_resume`: a reply past the rings' slack, then the cut back to where the prompt ended: in place, and
//!   from a saved state after another prompt ran. Each continued as above, against a fresh run.
//! - `refusals`: a second host part, a trunk split at or past its last layer, and an id past the vocabulary, each by name; the
//!   model steps after them.
//! - `fault_clean`: no load is poisoned and the fault words are clean. A value that is not finite is at distance infinity.
//!
//! Mutants, each applied to `crates/gpu-glimmer`, run on an RTX 3060 and reverted, and what went red:
//! - the host's rope one position late past position 0: `taps_{a,b,c}_steps` (1.226e-1 to 3.306e-1), `units_is_whole`,
//!   `taps_d_stream` (2.690e-1), `stream_is_whole`, `stream_tiles_is_whole`.
//! - the window dropped on the host's sliding layers: `units_is_whole` (3.639e-1), `stream_is_whole`, `stream_tiles_is_whole`, then
//!   a panic in the rollback clause, whose dropped keys it reads.
//! - a sliding layer's first position one short after its oldest keys are dropped: a panic in the rollback clause.
//! - a saved state's host layers not put back: the resume refused by name.
//! - no unit streamed: `stream_ran`, `stream_is_whole`, `stream_tiles_is_whole`.
//! - a streamed unit's keys read back one row early: `taps_d_stream` (4.289e-1), `stream_is_whole` (6.069e-1), `stream_tiles_is_whole`.
//!
//! Fixture-only (`tools/ref/fixture-only.sh`): the clauses are written for the cut.

#[cfg(feature = "glimmer")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(feature = "glimmer")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glimmer")]
mod gate {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use crate::gate_card;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::{
        GateError, RefManifest, bits_equal, data_dir, ref_tensor_logical_in, verdict,
    };
    use bloomery_gpu_glimmer::{
        GlimmerBody, GlimmerModel, HostHead, PassShape, STREAM_ROWS, TapKind, attach_host,
        attach_pass_shaped, attach_stream, host, prefill_inputs_shaped, prompt, prompt_tapped,
        seq_mark, seq_prompt_end, seq_resume_prefix, seq_save, set_draft_taps, set_prompt_arms,
        set_taps, stream_bytes, take_taps,
    };
    use gguf::Split;
    use model::arch::glimmer::place::{PlanInputs, plan_inputs};
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use refset::arch::glimmer::{self as sets, LCPP, nvfp4};
    use refset::arch::prompt_tables;

    pub const NAME: &str = "gate_glimmer_host";

    /// The cut's place under the fixture root and its name (`tools/ref/glimmer-q4k-cut.py`).
    const CUT_DIR: &str = "glimmer-q4k";
    const CUT_FILE: &str = "Muse-Glimmer-1.5-30B-INT4-Q4_K-cut10.gguf";
    const LAYERS: usize = 10;
    const HIDDEN: usize = sets::HIDDEN as usize;
    /// The layers the host runs of them.
    const HOST: usize = 5;

    /// The positions a load holds: [`DEEP_IDS`] and a continuation.
    const CTX: usize = 13_312;
    /// The ids of the whole-card clauses, past a card ring's 2,560 rows.
    const WRAP_IDS: usize = 3000;
    /// The steps that end them.
    const TAIL: usize = 8;
    /// The first position they tap.
    const TAPS_FROM: u32 = 2400;
    /// The ids of the rollback clause: a sliding host layer drops keys at 2 * (2,048 + 4,096) = 12,288 positions held.
    const DEEP_IDS: usize = 12_800;
    /// The deepest cut a card ring of 2,560 rows under a window of 2,048 keeps.
    const REACH: usize = 513;
    /// Where the mark clauses' prompt ends: their reply runs to [`WRAP_IDS`], past [`REACH`].
    const MARK_AT: usize = 2200;
    /// The ids a continuation runs, by steps and then as one unit wide enough to stream.
    const CONT_STEPS: usize = 4;
    const CONT_UNIT: usize = 32;

    /// The layers whose entering rows the draft taps read: one of the host's, one of the card's.
    const DRAFT_LAYERS: [usize; 2] = [2, 7];
    /// The last positions of a prompt whose draft taps are read, and the prompt.
    const DRAFT_ROWS: usize = 64;
    const DRAFT_IDS: usize = 600;

    /// The relative L2 distance of a tap row from llama.cpp's. PIN(2026-12-23): `gate_glimmer_body`'s band of the same dumps;
    /// [measured, RTX 3060] worst 2.786e-2 (set b, the last layer's output), the smallest mutant's 1.226e-1.
    const TAP_BAND: f64 = 5.0e-2;
    /// The distance of a split load's rows from the whole-card load's: the host's kernels and the card's round their activations
    /// apart. PIN(2026-12-23): [measured, RTX 3060] worst 3.342e-2 (`units_is_whole`), the smallest mutant's 1.280e-1.
    const WHOLE_BAND: f64 = 5.0e-2;
    /// The distance of a continuation after a cut from a fresh run's. PIN(2026-12-23): [measured, RTX 3060] every row bit for bit;
    /// the band is `gate_glimmer_body`'s for two walks of the same kernels.
    const WALK_BAND: f64 = 1.0e-6;

    /// Tap rows by the trunk's layer they enter ([`LAYERS`]: the head's norm) and their position.
    type Rows = BTreeMap<(usize, u32), Vec<f32>>;

    /// One run's tap rows and logits rows.
    struct Run {
        taps: Rows,
        logits: Vec<Vec<f32>>,
    }

    /// The clauses so far.
    struct Clauses(bool);

    impl Clauses {
        fn check(&mut self, name: &str, detail: &str, pass: bool) {
            println!("{name} {detail} {}", verdict(pass));
            self.0 &= pass;
        }

        /// `got`'s rows within `band` of `want`'s, row for row.
        fn near(&mut self, name: &str, got: &Run, want: &Run, band: f64) {
            // The split load's walks leave the rows entering fewer layers than the whole trunk's.
            let common = want.taps.iter().filter(|(at, _)| got.taps.contains_key(at));
            let keyed = common.clone().count() == got.taps.len();
            let taps = rows_distance(got.taps.values(), common.map(|(_, row)| row));
            let logits = rows_distance(&got.logits, &want.logits);
            self.check(
                name,
                &format!(
                    "{} tap rows {} bit for bit worst {:.3e}, {} logits rows {} bit for bit worst {:.3e} (band {band:.1e})",
                    got.taps.len(),
                    taps.1,
                    taps.0,
                    want.logits.len(),
                    logits.1,
                    logits.0
                ),
                keyed && !want.logits.is_empty() && taps.0 < band && logits.0 < band,
            );
        }
    }

    /// The worst distance of `got`'s rows from `want`'s and how many are the same bits.
    fn rows_distance<'a>(
        got: impl IntoIterator<Item = &'a Vec<f32>>,
        want: impl IntoIterator<Item = &'a Vec<f32>>,
    ) -> (f64, usize) {
        let (mut got, mut want) = (got.into_iter(), want.into_iter());
        let (mut worst, mut same) = (0.0f64, 0);
        loop {
            match (got.next(), want.next()) {
                (None, None) => return (worst, same),
                (Some(a), Some(b)) => {
                    worst = worst.max(rel(a, b));
                    same += usize::from(bits_equal(a, b));
                }
                _ => return (f64::INFINITY, same),
            }
        }
    }

    fn cut() -> Result<PathBuf, GateError> {
        let path = Path::new(&refset::fixture::root()?)
            .join(CUT_DIR)
            .join(CUT_FILE);
        if !path.is_file() {
            return Err(format!(
                "{}: no cut of Meta's Q4_K file; write it with `PYTHONPATH=<llama.cpp>/gguf-py python3 \
                 tools/ref/glimmer-q4k-cut.py <the GGUF> <fixture root>/{CUT_DIR} --layers {LAYERS}`",
                path.display()
            )
            .into());
        }
        Ok(path)
    }

    fn split_of(path: &Path) -> Result<Split, GateError> {
        Ok(Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?)
    }

    /// The cut with its first `on_host` layers on the host and the prompt pass made, and the plan's inputs. The card side of the
    /// host layers is the caller's to attach: the plan holds its bytes.
    fn open(path: &Path, on_host: usize) -> Result<(GlimmerModel, PlanInputs), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        gate_card::init()?;
        let whole = split_of(path)?;
        let stream = stream_bytes(&whole, on_host, CTX)?;
        let file = if on_host == 0 {
            whole
        } else {
            whole.tail(on_host as u64)?
        };
        let mut inputs = plan_inputs(&file)?;
        inputs.room = (PLAN_ROOM, HostRead::Given);
        // What a load with host layers serves with nothing set, and the only width it takes; the whole one beside it the same.
        let pass = PassShape::SPLIT;
        let inputs = prefill_inputs_shaped(inputs, pass)?;
        let reserve = inputs.prompt_reserve + stream;
        let inputs = inputs.with_prompt_reserve(reserve);
        let mut machine = gate_card::plan_gate(inputs.model.layers);
        workstation::token_on_stage(&mut machine);
        let place = PlanLevers::from_levers(&levers)?;
        let plan = inputs.plan(&machine, CTX as u64, &place)?;
        let mut m = GlimmerBody::open_placed(file, &plan, &inputs, 0, levers.host())?;
        if on_host > 0 {
            attach_host(&mut m, HostHead::open(split_of(path)?, on_host)?)?;
        }
        attach_pass_shaped(&mut m, &inputs, pass)?;
        tiles(&mut m, false)?;
        println!(
            "{NAME}: {on_host} layers on the host, {} on the card, resident {} bytes",
            inputs.model.layers,
            m.resident_bytes()
        );
        Ok((m, inputs))
    }

    /// A unit's attention on the tensor cores, or a row at a time.
    fn tiles(m: &mut GlimmerModel, on: bool) -> Result<(), GateError> {
        set_prompt_arms(m, None, Some(on), None)?;
        Ok(())
    }

    fn logits(m: &GlimmerModel) -> Result<Vec<f32>, GateError> {
        let mut row = vec![0.0f32; sets::VOCAB as usize];
        m.logits_into(&mut row)?;
        Ok(row)
    }

    /// `ids` from position 0, the first `by_prompt` as one prompt call and the rest by steps: the taps from position `from`, by the
    /// trunk's layers, and the logits after the prompt and after each step. `streams`: the prompt's units run the host layers on the card.
    fn feed(
        m: &mut GlimmerModel,
        ids: &[u32],
        (by_prompt, streams): (usize, bool),
        from: u32,
    ) -> Result<Run, GateError> {
        m.reset()?;
        set_taps(m, true, (&[], from))?;
        let mut rows = Vec::new();
        if by_prompt > 0 {
            prompt(m, &ids[..by_prompt])?;
            rows.push(logits(m)?);
        }
        for &id in &ids[by_prompt..] {
            m.step(&[id])?;
            rows.push(logits(m)?);
        }
        let first = m.body(NAME)?.host_layers();
        let mut taps = Rows::new();
        for t in take_taps(m)? {
            let enters = match t.kind {
                TapKind::LOut => first + t.layer + 1,
                // A streamed unit walks the trunk from layer 0, every other walk from the card's first.
                TapKind::EmbdNorm if streams && (t.pos as usize) < by_prompt => 0,
                TapKind::EmbdNorm => first,
                _ => continue,
            };
            for (i, row) in t.values.as_chunks::<HIDDEN>().0.iter().enumerate() {
                taps.insert((enters, t.pos + i as u32), row.to_vec());
            }
        }
        set_taps(m, false, (&[], 0))?;
        Ok(Run { taps, logits: rows })
    }

    /// The taps of `run`, a run of `set`, against the node dump's rows.
    fn oracle_clause(
        c: &mut Clauses,
        (set, arm): (&str, &str),
        man: &RefManifest,
        run: &Run,
        rows: usize,
    ) -> Result<(), GateError> {
        let mut worst = (0.0f64, (0, 0));
        let mut want = BTreeMap::new();
        for enters in HOST..=LAYERS {
            let all =
                ref_tensor_logical_in(&man.dir, man.tensor(&format!("l_out-{}", enters - 1), 0)?)?;
            want.insert(enters, all);
        }
        for (&(enters, pos), row) in &run.taps {
            // Set d dumps one position, the others every one.
            let at = if rows == 1 { 0 } else { pos as usize };
            let oracle = want[&enters]
                .get(at * HIDDEN..(at + 1) * HIDDEN)
                .ok_or_else(|| {
                    format!("{set}: no row entering layer {enters} at position {pos}")
                })?;
            let d = rel(row, oracle);
            if d >= worst.0 {
                worst = (d, (enters, pos));
            }
        }
        let (d, (enters, pos)) = worst;
        let held = rows * (LAYERS - HOST + 1);
        c.check(
            &format!("taps_{}_{arm}", set.trim_start_matches("ref_glimmer_")),
            &format!(
                "{} of {held} rows, worst entering layer {enters} {d:.3e} at position {pos} (band {TAP_BAND:.1e})",
                run.taps.len()
            ),
            run.taps.len() == held && d < TAP_BAND,
        );
        Ok(())
    }

    /// The split load against the node dumps: `streams` where its prompt units run the host layers on the card.
    fn oracle_clauses(
        c: &mut Clauses,
        m: &mut GlimmerModel,
        streams: bool,
    ) -> Result<(), GateError> {
        let arm = if streams { "stream" } else { "units" };
        for &set in sets::SETS {
            let deep = set == sets::D;
            if streams && !deep {
                continue;
            }
            let dir = data_dir().join(set);
            LCPP.check_set(&dir)?;
            let man = RefManifest::open(&dir, &LCPP)?;
            let ids = prompt_tables::tokens(&man)?.to_vec();
            if deep {
                let last = ids.len() - 1;
                let run = feed(m, &ids, (last, streams), last as u32)?;
                oracle_clause(c, (set, arm), &man, &run, 1)?;
            } else {
                let run = feed(m, &ids, (0, false), 0)?;
                oracle_clause(c, (set, "steps"), &man, &run, ids.len())?;
                let run = feed(m, &ids, (ids.len(), false), 0)?;
                oracle_clause(c, (set, arm), &man, &run, ids.len())?;
            }
        }
        Ok(())
    }

    /// What the whole-card clauses compare of one load.
    struct Compared {
        rows: Run,
        /// `None` on the `units` arm: the switch moves no launch of the host's.
        tiles: Option<Run>,
        /// The draft taps' rows of a prompt's last positions, a row a position and layer.
        draft: Vec<Vec<f32>>,
    }

    fn compared(
        m: &mut GlimmerModel,
        ids: &[u32],
        (streams, with_tiles): (bool, bool),
    ) -> Result<Compared, GateError> {
        let ids = &ids[..WRAP_IDS];
        let rows = feed(m, ids, (WRAP_IDS - TAIL, streams), TAPS_FROM)?;
        let tiled = if with_tiles {
            tiles(m, true)?;
            let run = feed(m, ids, (WRAP_IDS - TAIL, streams), TAPS_FROM)?;
            tiles(m, false)?;
            Some(run)
        } else {
            None
        };
        m.reset()?;
        set_draft_taps(m, &DRAFT_LAYERS)?;
        let mut draft = Vec::new();
        prompt_tapped(m, &ids[..DRAFT_IDS], DRAFT_ROWS, &mut |_, rows| {
            draft.extend(rows.as_chunks::<HIDDEN>().0.iter().map(|row| row.to_vec()));
            Ok(())
        })?;
        set_draft_taps(m, &[])?;
        Ok(Compared {
            rows,
            tiles: tiled,
            draft,
        })
    }

    fn whole_clauses(c: &mut Clauses, arm: &str, got: &Compared, whole: &Compared) {
        c.near(
            &format!("{arm}_is_whole"),
            &got.rows,
            &whole.rows,
            WHOLE_BAND,
        );
        if let (Some(got), Some(whole)) = (&got.tiles, &whole.tiles) {
            c.near(&format!("{arm}_tiles_is_whole"), got, whole, WHOLE_BAND);
        }
        let (worst, same) = rows_distance(&got.draft, &whole.draft);
        let held = DRAFT_ROWS * DRAFT_LAYERS.len();
        c.check(
            &format!("{arm}_draft_taps"),
            &format!(
                "{} of {held} rows entering layers {DRAFT_LAYERS:?}, {same} bit for bit, worst {worst:.3e} (band {WHOLE_BAND:.1e})",
                got.draft.len()
            ),
            got.draft.len() == held && worst < WHOLE_BAND,
        );
    }

    /// The logits rows of a continuation from where `m` stands: steps, then one streamed unit. Its ids are none the positions held.
    fn continued(m: &mut GlimmerModel, ids: &[u32]) -> Result<Run, GateError> {
        let cont = &ids[700..700 + CONT_STEPS + CONT_UNIT];
        let mut rows = Vec::new();
        for &id in &cont[..CONT_STEPS] {
            m.step(&[id])?;
            rows.push(logits(m)?);
        }
        prompt(m, &cont[CONT_STEPS..])?;
        rows.push(logits(m)?);
        Ok(Run {
            taps: Rows::new(),
            logits: rows,
        })
    }

    /// The cuts a chat's next turn makes, each continued against a fresh run of the ids below it.
    fn cut_clauses(c: &mut Clauses, m: &mut GlimmerModel, ids: &[u32]) -> Result<(), GateError> {
        const { assert!(CONT_UNIT >= STREAM_ROWS && WRAP_IDS - MARK_AT > REACH) };
        let fresh = |m: &mut GlimmerModel, at: usize| {
            m.reset()?;
            prompt(m, &ids[..at])?;
            continued(m, ids)
        };
        let at = DEEP_IDS - REACH;
        let want = fresh(m, at)?;
        m.reset()?;
        prompt(m, &ids[..DEEP_IDS])?;
        m.rollback(at as u32)?;
        let got = continued(m, ids)?;
        c.near("rollback", &got, &want, WALK_BAND);

        let want = fresh(m, MARK_AT)?;
        m.reset()?;
        prompt(m, &ids[..MARK_AT])?;
        seq_prompt_end(m)?;
        seq_mark(m, None)?;
        prompt(m, &ids[MARK_AT..WRAP_IDS])?;
        let (saved, _) = seq_save(m, None)?;
        let beside = host::save(m)?.ok_or("a split load saved no host layers")?;
        m.rollback(MARK_AT as u32)?;
        let got = continued(m, ids)?;
        c.near("mark_rollback", &got, &want, WALK_BAND);
        m.reset()?;
        prompt(m, &ids[1000..1000 + DRAFT_IDS])?;
        let stands = seq_resume_prefix(m, &saved, MARK_AT as u32)?;
        host::restore(m, &beside)?;
        if stands as usize != MARK_AT {
            return Err(format!("the saved state resumed at {stands}, not at {MARK_AT}").into());
        }
        let got = continued(m, ids)?;
        c.near("mark_resume", &got, &want, WALK_BAND);
        Ok(())
    }

    /// The captured step from position 0 against the eager one.
    fn graph_clause(c: &mut Clauses, m: &mut GlimmerModel, ids: &[u32]) -> Result<(), GateError> {
        let ids = &ids[..16];
        let walk = |m: &mut GlimmerModel| -> Result<Run, GateError> {
            let mut rows = Vec::new();
            for &id in ids {
                m.step(&[id])?;
                rows.push(logits(m)?);
            }
            Ok(Run {
                taps: Rows::new(),
                logits: rows,
            })
        };
        m.reset()?;
        m.set_mode(StepMode::Eager);
        let eager = walk(m)?;
        m.reset()?;
        m.set_mode(StepMode::Graph);
        let nodes = m.capture_step()?;
        let graph = walk(m)?;
        m.set_mode(StepMode::Eager);
        let (worst, same) = rows_distance(&graph.logits, &eager.logits);
        c.check(
            "graph_is_eager",
            &format!(
                "{same}/{} logits rows bit for bit, worst {worst:.3e}, {nodes} graph nodes",
                ids.len()
            ),
            nodes > 0 && same == ids.len(),
        );
        Ok(())
    }

    fn refusal_clause(c: &mut Clauses, m: &mut GlimmerModel, path: &Path) -> Result<(), GateError> {
        let named = |e: Option<String>, word: &str| e.is_some_and(|e| e.contains(word));
        let second = attach_host(m, HostHead::open(split_of(path)?, HOST)?).err();
        let second = named(second.map(|e| e.to_string()), "host layers");
        let past = split_of(path)?.tail(LAYERS as u64).err();
        let past = named(past.map(|e| e.to_string()), &LAYERS.to_string());
        m.reset()?;
        let id = prompt(m, &[1, 2, sets::VOCAB as u32]).err();
        let id = named(id.map(|e| e.to_string()), "past vocabulary");
        let stands = m.pos() == 0 && m.step(&[1]).is_ok();
        c.check(
            "refusals",
            &format!(
                "a second host part named {second}, a split past the trunk named {past}, an id past the vocabulary named {id}, \
                 the model steps after {stands}"
            ),
            second && past && id && stands,
        );
        Ok(())
    }

    fn healthy(m: &mut GlimmerModel) -> Result<bool, GateError> {
        Ok(m.poisoned().is_none() && m.body_parts(NAME)?.0.fault()?.is_none())
    }

    pub fn run() -> Result<(), GateError> {
        let path = cut()?;
        let mut c = Clauses(true);
        let ids: Vec<u32> = {
            let base: Vec<u32> = nvfp4::SEQS[3]
                .ids
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            base.iter().copied().cycle().take(DEEP_IDS).collect()
        };
        // One load at a time: the whole trunk's rows are kept on the host.
        let (whole, whole_healthy) = {
            let (mut m, inputs) = open(&path, 0)?;
            if inputs.model.layers != LAYERS {
                return Err(format!(
                    "{}: {} layers, the clauses are written for {LAYERS}",
                    path.display(),
                    inputs.model.layers
                )
                .into());
            }
            let whole = compared(&mut m, &ids, (false, true))?;
            (whole, healthy(&mut m)?)
        };
        let (mut m, inputs) = open(&path, HOST)?;
        oracle_clauses(&mut c, &mut m, false)?;
        let units = compared(&mut m, &ids, (false, false))?;
        whole_clauses(&mut c, "units", &units, &whole);
        if !attach_stream(&mut m, &inputs, CTX)? {
            return Err("the host layers have no card side on the cut".into());
        }
        oracle_clauses(&mut c, &mut m, true)?;
        let stream = compared(&mut m, &ids, (true, true))?;
        whole_clauses(&mut c, "stream", &stream, &whole);
        // The rows entering layer 0, which `stream_is_whole` holds to the whole trunk's: the card walked it.
        let prompt_rows = WRAP_IDS - TAIL - TAPS_FROM as usize;
        let from_0 = stream.rows.taps.keys().filter(|(l, _)| *l == 0).count();
        let bits = |run: &Run| {
            run.logits[0]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        let moved = bits(&stream.rows) != bits(&units.rows);
        c.check(
            "stream_ran",
            &format!("{from_0} of {prompt_rows} rows entering layer 0, the prompt's logits not the host arm's {moved}"),
            from_0 == prompt_rows && moved,
        );
        graph_clause(&mut c, &mut m, &ids)?;
        cut_clauses(&mut c, &mut m, &ids)?;
        refusal_clause(&mut c, &mut m, &path)?;
        let split_healthy = healthy(&mut m)?;
        c.check(
            "fault_clean",
            &format!("whole {whole_healthy}, split {split_healthy}"),
            whole_healthy && split_healthy,
        );
        if c.0 {
            Ok(())
        } else {
            Err("the host layers' gate is red".into())
        }
    }
}

#[cfg(not(feature = "glimmer"))]
fn main() {
    eprintln!("gate_glimmer_host: build with --features glimmer");
    std::process::exit(2);
}
