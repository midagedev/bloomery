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
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use super::gate_card;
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
    const RESIDENT: Residency = Residency::Mid {
        pinned: 0,
        spares: 1,
    };
    /// The prompts, one id repeated (every row of a unit routes alike, so a unit's count of each of its experts is near
    /// its rows, past the family's admit floor, 16): `u1` one unit of [`PASS_ROWS`] rows, its last row in the unit whose
    /// pick moved the experts (the card's GEMM form); `u2` two units, the second's rows served by the experts the first
    /// unit's pick moved; `m24` 24 rows, under the GEMM form's 32 (the card's per-row form).
    const CASES: [(&str, usize); 3] = [("u1", PASS_ROWS), ("u2", 2 * PASS_ROWS), ("m24", 24)];
    /// The case on the cut written as one GGUF file: `u2`'s prompt.
    const COPY_CASE: (&str, usize) = ("copy_u2", 2 * PASS_ROWS);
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

    /// The cut at `path` (the folder, or the written file) placed with [`CARD_EXPERTS`] on the card, under `residency`.
    fn open(path: &Path, residency: Residency) -> Result<GpuModel<Body>, GateError> {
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
            card_experts_cap: Some(CARD_EXPERTS),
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
        let mut m = open(folder, RESIDENT)?;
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
            let mut m = open(folder, RESIDENT)?;
            admit_matches_off(&mut ck, &mut m, id, case)?;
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
            let mut m = open(&path, RESIDENT)?;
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
