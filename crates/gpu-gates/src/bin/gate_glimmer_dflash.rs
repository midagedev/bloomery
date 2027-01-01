//! Muse Glimmer 1.5's drafted decode through the common drafted path: the body's verify of
//! [`VERIFY_ROWS`] rows (`bloomery_gpu_glimmer::rows`) behind `Session<GlimmerBody>`, and Meta's
//! DFlash2 draft (`app::dspark::CardDspark` over the common dense layers) beside the target on its
//! card: the GGUF file (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, its matrices Q8_0 on the
//! card) or the NVFP4 assistant folder (`Muse-Glimmer-1.5-30B-NVFP4-assistant`, its projections
//! and fc W4A16 products, `bloomery_gpu::dspark::w4a16`).
//!
//! The verify runs the served arms (the wide ones at its rows, `bloomery_gpu_glimmer::set_rows_exact` off) unless a clause
//! names the twin (`set_rows_exact` on: each verify row the step's row bit for bit), on which every `ids identical` clause
//! runs: the wide arms' rows are not the step's bits, so their argmax may differ where two logits nearly tie.
//!
//! 0. `served_near_twin` (any target): on the plain run's load, the plain run's own next [`VERIFY_ROWS`] ids verified at
//!    [`NEAR_WALKS`] depths on the twin and on the served arms, each row's logits against the twin's by cosine: the
//!    median row keeps [`NEAR_FLOOR`], every row [`NEAR_WORST`]. The served NVFP4 verify reads its rows as BF16 on the
//!    tensor cores at every NVFP4 projection and the head (W4A16), and this is its quality clause.
//! 1. `replay` (any target, the fixture's cut included, on the twin): the verify keeps the plain run's ids.
//!    A plain greedy run of `n` ids, then a drafted run whose draft proposes that run's own next
//!    ids, one of them wrong every third pass (so rows past a rejection run and are taken back).
//!    The drafted ids equal the plain ones: `replay: ids identical <n>`, or the first divergence.
//!    Every pass but the corrupted ones keeps all its rows, so the line also counts the passes and
//!    the ids they kept.
//! 2. `dflash2` (`--draft`, a GGUF file or an NVFP4 assistant folder; a GGUF target or a checkpoint
//!    folder): Meta's draft proposes. On the twin the
//!    drafted ids equal the plain run's (`dflash2: ids identical <n>`) and the passes keep at least
//!    [`TAU_FLOOR`] ids each on average (`dflash2_tau`), and the last block's head scores its rows as
//!    the host's twin of its projection does (`dflash2_head`, within [`HEAD_BAND`]: the head's normed
//!    rows times the target's output rows decoded on the host); then on the served arms the same run
//!    prints how far its ids agree with the plain run's (`dflash2 served: ...`, no verdict) and keeps
//!    the floor (`dflash2_tau_served`), and the split of a served drafted pass is printed: the draft's
//!    proposal (`Draft::propose`: the taps' read, the context append, the block, the head and the
//!    selector, the readback), the rest of the pass (the verify of the window, the pick, the accept,
//!    the commit), and the verify alone, timed after the run on the same load at the same depth
//!    (verify [`VERIFY_ROWS`] rows, keep 1, 16 times; then the same at 2, 4 and 8 rows), and the same
//!    rows as a prompt continuation (the pass with a head of its last row); the accepted ids per pass; both runs' decode rates.
//!
//!     gate_glimmer_dflash [--target PATH] [--draft GGUF|FOLDER] [--prompt-ids FILE] [--tau-floor F] [-n N] [--ctx C]
//!
//! `--target` defaults to the NVFP4 fixture's cut folder (the body gate's), `--prompt-ids` to the
//! fixture's sequence `a` prompt (its first 16 ids); a file holds whitespace-separated ids. Times
//! are wall clock around blocking calls on an untimed card: development numbers, not published ones.
//!
//! The prompt runs on the arms a load serves (`bloomery_gpu_glimmer::set_prompt_arms`). Sequence `a` is shorter than a tiled unit, so the
//! recipe runs the gate again on sequence `d` (2,208 ids, past the window). The rows the tiled pass itself writes are `gate_glimmer_body`'s.
//!
//! Mutants, applied to the tree on the box, run on the real files (code prompt, 215 ids, `-n 256`)
//! and reverted:
//! - the verify-width route off (`attention_h128.rs`, `Scratch::narrow_takes` true at one row
//!   only): `replay` and `dflash2` red, first divergence at 79 on the Q4_K file (plain 13940,
//!   drafted 2963) and at 160 on the NVFP4 folder (plain 163636, drafted 5707).
//! - the NVFP4 head's layout copy skipped (the gemv's token-major columns read as the selector's
//!   row-major logits): `dflash2_tau` red, 1.00 ids a pass against the floor, drafted 18.5 tok/s.
//! - the Q4_K head quantizing and multiplying one column at every width (`head.rs`, its in-place
//!   arm's activation `acts[0]`), alone: `dflash2_tau` red, 1.00 ids a pass on the Q4_K file, ids
//!   still identical (the verify keeps the target's), drafted 30.5 tok/s.
//! - the NVFP4 folder's host embedding decode (`dflash2_open.rs`, `nvfp4_rows_bf16`) with each unit's
//!   nibble halves swapped: `dflash2_tau` red, 1.10 ids a pass, drafted 29.2 tok/s. With the two
//!   sub-blocks' scale bytes swapped instead `dflash2_tau` stayed green (4.32 ids a pass against
//!   4.47); `dflash2_head` is red, 1.642e-1 against its band of 4e-3 (the twin decodes the head's
//!   rows by the same function).
//! - the Q4_K head quantizing the block's rows before the draft's norm: `dflash2_tau` stayed green
//!   (3.74 ids a pass against 4.94, with the first mutant on); `dflash2_head` is red, 3.368e2.
//!   `dflash2_tau` holds a head that scores the wrong rows, `dflash2_head` one that scores the right
//!   rows a little worse.
//! - the draft's block GEMM with its gate and up products swapped (`dspark/dense.rs`, `BlockGemm`):
//!   `dflash2_tau` red, 1.00 ids a pass on both targets (with the two head mutants on); the hw test
//!   `hw_dflash2_layers_are_the_host_network` red alone.
//! - the served verify's wide MLP with its gate and up sites swapped (`gpu-glimmer/src/wide.rs`):
//!   the body gate's served clauses red (`gate_glimmer_body`).
//! - the W4A16 products' code words packed with each byte's nibbles swapped (`dspark/w4a16.rs`,
//!   `tiles`): the hw test `hw_w4a16_is_the_host_product` red (`64 x 64, m 1, col 0, row 0: card
//!   16.436726 host -16.805149`).
//! - the layers' K|V store with each K pair's two lanes swapped (`dspark/kv_planes.rs`): the hw test
//!   `hw_dflash2_layers_are_the_host_network` red on the Q8_0 layers (`layer 0: the cached context row
//!   0 after 5 rows`) and on the NVFP4 ones.
//! - the NVFP4 assistant's gate and up products swapped at load (`dspark/dense.rs`, `assemble`):
//!   the hw test `hw_dflash2_nv4_layers_are_the_host_network` red (`layer 1: the block's row 0 after
//!   5 rows`); on the real folder with the per-prompt floor (`code` = 3.00) both `dflash2_tau`
//!   (2.09 against 3.00) and `dflash2_tau_served` (2.19 against 3.00) are red (drafted 110.2 tok/s
//!   against 237.1, exit 1).

#[cfg(feature = "glimmer")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(not(feature = "glimmer"))]
fn main() {
    eprintln!("gate_glimmer_dflash needs the glimmer feature");
}

#[cfg(feature = "glimmer")]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(feature = "glimmer")]
#[path = "shared/dflash2_open.rs"]
#[allow(
    dead_code,
    reason = "the gate opens the draft; the seats' plan reserve is not read here"
)]
mod dflash2_open;

#[cfg(feature = "glimmer")]
mod gate {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use app::PhaseBytes;
    use app::{RowsLog, Session, SessionError};
    use bloomery_gpu::folder::Folder;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::{GateError, verdict};
    use bloomery_gpu_glimmer::{
        DenseArm, GlimmerBody, GlimmerModel, PassShape, VERIFY_ROWS, attach_pass_shaped,
        prefill_inputs_shaped, set_pass_dense, set_prompt_arms, set_rows_exact,
    };
    use gguf::Split;
    use model::arch::glimmer::place::{PlanInputs, plan_inputs};
    use model::placement::PlanLevers;
    use model::placement::workstation::{self, HostRead, PLAN_ROOM};
    use refset::arch::glimmer::nvfp4;
    use runtime::{Advance, Draft, RowLogits, TapNeed, Target, Verify, Want};

    use crate::{dflash2_open, gate_card};

    pub const NAME: &str = "gate_glimmer_dflash";

    /// Ids each run decodes unless `-n` says otherwise.
    const DECODE: usize = 64;

    /// The positions a load holds unless `--ctx` says otherwise.
    const CTX: usize = 4096;

    /// Every this many passes the replay draft proposes one wrong id.
    const MISS_EVERY: usize = 3;

    /// The verifies the split's verify-alone line times.
    const VERIFY_REPS: usize = 16;
    /// The fewest ids a drafted pass keeps on average for `dflash2` on an unknown prompt: a head or selector that
    /// scores the wrong rows keeps the bonus id alone, 1 a pass. Known sitting prompts take their own tighter floor
    /// ([`PROMPT_TAU_FLOORS`]) unless `--tau-floor` overrides it.
    const TAU_FLOOR: f64 = 1.5;

    /// Per-prompt tau floors for the three museinf sitting prompts (prose, code, agentic), keyed by `(len, fnv64)` of
    /// the tokenized prompt ids. PIN(2026-12-20): [measured] g5fdraft leased sitting (`docs/cards/g5fdraft-sitting.card`,
    /// RTX 5090 sm_120a, n=512, both NVFP4 and Q4_K targets, both NVFP4 and Q8_0 drafters, twin and served — 8 cells a
    /// prompt):
    /// - prose (190 ids): 2.36..2.75 (min 2.36 NVFP4 twin Q8_0, NVFP4 drafter 2.52/2.57); floor 2.00 = 85 % of 2.36.
    /// - code (215 ids): 3.72..4.36 at n=512 (5.00 twin / 4.73 served at n=256); floor 3.00 = 81 % of 3.72.
    /// - agentic (786 ids): 3.62..4.22 (min 3.62 NVFP4 served Q8_0, NVFP4 drafter 4.22/3.87); floor 2.90 = 80 % of 3.62.
    ///
    /// Derivation: ~15-20 % headroom below the lowest clean cell across targets/drafters (matching `gate_inkling2_draft`'s
    /// 15 % band), while killing a half-broken drafter such as the NVFP4 gate/up load swap (code n=256: twin 2.09, served
    /// 2.19 against 5.00/4.73 — both red under 3.00).
    const PROMPT_TAU_FLOORS: &[(&str, usize, u64, f64)] = &[
        ("prose", 190, 0x1586_f18f_26ac_722a, 2.0),
        ("code", 215, 0x8533_4c31_4139_c088, 3.0),
        ("agentic", 786, 0x1861_c817_ee13_de10, 2.9),
    ];

    fn prompt_fnv64(ids: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &id in ids {
            for b in id.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    fn tau_floor_for(prompt: &[u32], override_floor: Option<f64>) -> (f64, &'static str) {
        if let Some(f) = override_floor {
            return (f, "flag");
        }
        let h = prompt_fnv64(prompt);
        for &(name, len, want, floor) in PROMPT_TAU_FLOORS {
            if prompt.len() == len && h == want {
                return (floor, name);
            }
        }
        (TAU_FLOOR, "default")
    }

    /// The draft head's logits against the host's product of its normed rows with the target's output rows (decoded on the
    /// host from the resident matrix), relative L2 over [`HEAD_IDS`] ids and the head's rows. PIN(2026-12-19): [derived] the
    /// card's product reads the normed rows as q8_1 blocks of 32, each value rounded by at most half a step of its block's
    /// max / 127, about 1e-3 of a row's norm as a relative L2; the host's NVFP4 rows round to bf16 (2^-9 a weight, averaged
    /// over 6,656). [measured, the round's run, code prompt n=256] 6.902e-4 (Q4_K file), 7.867e-4 (NVFP4 folder); the band
    /// is 4e-3, 5 times the worst. [measured, FAIL-first 2026-12-19] the Q4_K head fed the rows before its norm reads
    /// 3.368e2; the NVFP4 decode's two sub-block scale bytes swapped (the embedding's decode, which the twin shares)
    /// 1.642e-1, 41 times the band.
    const HEAD_BAND: f64 = 4.0e-3;

    /// Ids a row of [`HEAD_BAND`]'s twin scores beyond each row's argmax: spread evenly over the vocabulary.
    const HEAD_IDS: usize = 24;

    type Seat = Session<GlimmerBody>;

    /// No line for the verify's captures.
    struct Quiet;

    impl RowsLog for Quiet {
        fn capture_rows(
            &mut self,
            _rows: usize,
            _nodes: usize,
            _bytes: PhaseBytes,
        ) -> Result<(), SessionError> {
            Ok(())
        }
    }

    struct Args {
        target: PathBuf,
        draft: Option<PathBuf>,
        prompt: Vec<u32>,
        tau_floor: Option<f64>,
        n: usize,
        ctx: usize,
    }

    fn ids_of(text: &str) -> Result<Vec<u32>, GateError> {
        text.split_whitespace()
            .map(|t| t.parse().map_err(|e| format!("an id {t:?}: {e}").into()))
            .collect()
    }

    fn args() -> Result<Args, GateError> {
        let mut it = std::env::args().skip(1);
        let (mut target, mut draft, mut prompt, mut tau_floor, mut n, mut ctx) =
            (None, None, None, None, DECODE, CTX);
        while let Some(a) = it.next() {
            let mut val = || it.next().ok_or_else(|| format!("{a} takes a value"));
            match a.as_str() {
                "--target" => target = Some(PathBuf::from(val()?)),
                "--draft" => draft = Some(PathBuf::from(val()?)),
                "--prompt-ids" => {
                    let p = val()?;
                    let text = std::fs::read_to_string(&p).map_err(|e| format!("{p}: {e}"))?;
                    prompt = Some(ids_of(&text)?);
                }
                "--tau-floor" => {
                    let v: f64 = val()?.parse().map_err(|e| format!("--tau-floor: {e}"))?;
                    if !v.is_finite() || v < 1.0 {
                        return Err(format!(
                            "{NAME}: --tau-floor must be finite and >= 1.0, got {v}"
                        )
                        .into());
                    }
                    tau_floor = Some(v);
                }
                "-n" => n = val()?.parse().map_err(|e| format!("-n: {e}"))?,
                "--ctx" => ctx = val()?.parse().map_err(|e| format!("--ctx: {e}"))?,
                other => return Err(format!("{NAME}: unknown flag {other}").into()),
            }
        }
        let target = match target {
            Some(t) => t,
            None => {
                let shard = refset::fixture::first_shard(nvfp4::PROFILE)?;
                Path::new(&shard)
                    .parent()
                    .ok_or_else(|| format!("{shard}: no folder"))?
                    .to_path_buf()
            }
        };
        let prompt = match prompt {
            Some(p) => p,
            None => {
                let seq = &nvfp4::SEQS[0];
                ids_of(seq.ids)?[..seq.prompt].to_vec()
            }
        };
        if prompt.is_empty() || n < 2 {
            return Err(format!("{NAME}: a prompt of at least one id and -n of at least 2").into());
        }
        Ok(Args {
            target,
            draft,
            prompt,
            tau_floor,
            n,
            ctx,
        })
    }

    /// The model at `path` (a GGUF file or a checkpoint folder) on the gate card, the prompt pass
    /// made, in graph mode with its step captured; and its vocabulary.
    fn open(path: &Path, ctx: usize) -> Result<(GlimmerModel, u32), GateError> {
        let levers = bloomery_levers::at_main(&[])?;
        let (inputs, model): (PlanInputs, bloomery_gpu::folder::Model) = if path.is_dir() {
            let opened = bloomery_gpu_gates::model_file::open_folder(path)?;
            let inputs = plan_inputs(&opened.header)?;
            (inputs, Folder::new(opened.header, opened.source).into())
        } else {
            let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
            (plan_inputs(&split)?, split.into())
        };
        let vocab = inputs.spec.vocab;
        let mut inputs = inputs;
        inputs.room = (PLAN_ROOM, HostRead::Given);
        // The served unit and arms on a load that also holds the split launches' rows: the twin (`exact`) runs the step's arms,
        // which write a whole unit's gate and up rows and read the file's weights. A load made for the fused launch alone is
        // `gate_glimmer_body`'s `wide_unit_*_fused`, one over NVFP4 made of a low-bit file its `mixed_twin_*`.
        let served = PassShape::served_over(
            &inputs,
            Some(bloomery_levers::PassWeights::File),
            None,
            None,
        )?;
        let shape = PassShape {
            dense: DenseArm::Split,
            ..served
        };
        let inputs = prefill_inputs_shaped(inputs, shape)?;
        gate_card::init()?;
        let mut machine = gate_card::plan_gate(inputs.model.layers);
        workstation::token_on_stage(&mut machine);
        let place = PlanLevers::from_levers(&levers)?;
        let plan = inputs.plan(&machine, ctx as u64, &place)?;
        let mut m = GlimmerBody::open_placed(model, &plan, &inputs, 0, levers.host())?;
        attach_pass_shaped(&mut m, &inputs, shape)?;
        set_prompt_arms(&mut m, None, None, None)?; // the arms a load serves
        set_pass_dense(&mut m, served.dense)?;
        println!(
            "pass: {} rows a unit, {:?}, {:?}",
            served.rows,
            served.dense,
            m.body(NAME)?.pass().map(|p| p.shape())
        );
        m.set_mode(StepMode::Graph);
        m.capture_step()?;
        Ok((m, vocab))
    }

    /// `n` greedy ids from `prompt` by plain steps, from a reset model, and the decode's wall.
    fn plain(seat: &mut Seat, prompt: &[u32], n: usize) -> Result<(Vec<u32>, Duration), GateError> {
        Target::reset(seat)?;
        let first = Target::prompt(seat, prompt, Want::Argmax)?.argmax();
        let t = Instant::now();
        let mut ids = vec![first];
        while ids.len() < n {
            let last = ids[ids.len() - 1];
            ids.push(seat.model_mut().step(&[last])?);
        }
        Ok((ids, t.elapsed()))
    }

    /// The verify's rows held to the step's (`on`, the twin) or on the served arms, the step's capture made again.
    fn exact(seat: &mut Seat, on: bool) -> Result<(), GateError> {
        set_rows_exact(seat.model_mut(), on)?;
        seat.model_mut().capture_step()?;
        Ok(())
    }

    /// The drafted ids' first divergence from the plain ones, printed as the clause's line.
    fn same(clause: &str, plain: &[u32], drafted: &[u32], n: usize) -> bool {
        match (0..n).find(|&i| plain.get(i) != drafted.get(i)) {
            None => {
                println!("{clause}: ids identical {n} {}", verdict(true));
                true
            }
            Some(i) => {
                println!(
                    "{clause}: first divergence at {i} (plain {:?} drafted {:?}) {}",
                    plain.get(i),
                    drafted.get(i),
                    verdict(false)
                );
                false
            }
        }
    }

    /// Verify windows [`served_near_twin`] reads, spread over the plain run.
    const NEAR_WALKS: usize = 8;

    /// The cosine the median row of [`served_near_twin`] keeps against the twin's, both tiers: the floor of the NVFP4
    /// native product against the q8 pass (`nemotron_h_moe_arm::native_floor`'s form and its real tier's value).
    /// PIN(2026-12-20): new clause, measured on the RTX 5090 (sm_120a) on the g5d tree. Real tier, the NVFP4 folder, the
    /// museinf prose, code and agentic prompts at n=512 (192 rows): 1 - cos is log-normal over the rows with medians
    /// 3.18e-4, 1.93e-4 and 1.69e-4 (sigma 0.49, 0.72, 0.66), the worst row 1.78e-3 (cos 0.99822), the argmax shared in
    /// 187 of 192 rows; the Q4_K file's served verify is the twin's bit for bit (cos 1, 192 of 192). The median of 64
    /// readings has a log-sd of at most 1.2533 x 0.72 / 8 = 0.11 (the widest sigma), and 1 - 0.994 = 6e-3 sits
    /// ln(6e-3 / 3.18e-4) / 0.11 = 26 of them above the widest median: a defect must raise the W4A4 rows' error about 20
    /// times to be red here. Fixture tier, the cut of four layers, sequence a's 16-id prompt at n=64: median 2.05e-3
    /// (sigma 0.19), worst 3.8e-3 (cos 0.9962), argmax shared in 59 of 64; 6e-3 is 2.9 times the median, 36 log-sds of
    /// it. The wide arm's gate and up sites swapped read a median of 0.930 (real, code) and 0.698 (fixture), red; a few
    /// percent of one scale is not (the body gate's served bands and `gate_gemm`'s `nvfp4_native` hold those).
    const NEAR_FLOOR: f64 = 0.994;

    /// The cosine every row of [`served_near_twin`] keeps, both tiers: a row that reads garbage while the median reads
    /// well. PIN(2026-12-20): the measurements of [`NEAR_FLOOR`]: 1 - 0.99 = 1e-2 is 5.5 sigma above the code prompt's
    /// median at its sigma (ln(1e-2 / 1.93e-4) / 0.72, the widest), a 2e-8 tail a row, and 8.3 sigma above the fixture's
    /// (ln(1e-2 / 2.05e-3) / 0.19); the worst rows read 1.78e-3 (real) and 3.8e-3 (fixture).
    const NEAR_WORST: f64 = 0.99;

    /// Clause `served_near_twin`: on the load the plain run left (the twin's steps), a verify of the plain run's own next
    /// [`VERIFY_ROWS`] ids at [`NEAR_WALKS`] depths spread over the run, deepest first (a verify writes only past its
    /// window's start, so each window's context is the steps'), on the twin and then on the served arms, every row's logits
    /// against the twin's by cosine: the median of the rows keeping [`NEAR_FLOOR`], every row [`NEAR_WORST`] and finite.
    /// The rows whose argmax the two arms share and the log-normal fit of 1 - cos are printed beside it.
    fn served_near_twin(
        seat: &mut Seat,
        prompt_len: usize,
        plain_ids: &[u32],
    ) -> Result<bool, GateError> {
        let n = plain_ids.len();
        let Some(span) = n.checked_sub(VERIFY_ROWS + 1) else {
            println!("served_near_twin: a plain run of {n} ids holds no verify window: not read");
            return Ok(true);
        };
        let mut cos = Vec::with_capacity(NEAR_WALKS * VERIFY_ROWS);
        let (mut same_argmax, mut finite) = (0usize, true);
        for w in (0..NEAR_WALKS).rev() {
            let k = w * span / (NEAR_WALKS - 1);
            let p = u32::try_from(prompt_len + k).map_err(|_| "a window past u32")?;
            let rows: [u32; VERIFY_ROWS] = plain_ids[k..k + VERIFY_ROWS]
                .try_into()
                .map_err(|_| "a verify window of other than VERIFY_ROWS ids")?;
            let mut arms: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
            for (arm, on) in arms.iter_mut().zip([true, false]) {
                exact(seat, on)?;
                Target::cut(seat, p)?;
                let _ = Verify::verify::<VERIFY_ROWS>(seat, rows)?;
                for r in 0..VERIFY_ROWS {
                    arm.push(RowLogits::row_logits(seat, r)?.to_vec());
                }
                Verify::commit(seat, 1)?;
            }
            Target::cut(seat, p)?;
            for (t, s) in arms[0].iter().zip(&arms[1]) {
                finite &= s.iter().all(|v| v.is_finite());
                let (mut dot, mut tt, mut ss) = (0f64, 0f64, 0f64);
                for (&a, &b) in t.iter().zip(s) {
                    dot += f64::from(a) * f64::from(b);
                    tt += f64::from(a) * f64::from(a);
                    ss += f64::from(b) * f64::from(b);
                }
                cos.push(dot / (tt.sqrt() * ss.sqrt()));
                let top = |v: &[f32]| {
                    v.iter()
                        .enumerate()
                        .max_by(|x, y| x.1.total_cmp(y.1))
                        .map(|(i, _)| i)
                };
                same_argmax += usize::from(top(t) == top(s));
            }
        }
        exact(seat, true)?;
        let mut sorted = cos.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let worst = sorted[0];
        let logs: Vec<f64> = cos.iter().map(|c| (1.0 - c).max(1e-12).ln()).collect();
        let mean = logs.iter().sum::<f64>() / logs.len() as f64;
        let sd =
            (logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / (logs.len() - 1) as f64).sqrt();
        let ok = finite && median >= NEAR_FLOOR && worst >= NEAR_WORST;
        println!(
            "served_near_twin: {} rows at {NEAR_WALKS} depths, cosine median {median:.6} (floor {NEAR_FLOOR}) worst {worst:.6} (floor {NEAR_WORST}), \
             1 - cos log-normal median {:.3e} sigma {sd:.2}, argmax shared {same_argmax} of {}, finite {finite} {}",
            cos.len(),
            mean.exp(),
            cos.len(),
            verdict(ok)
        );
        Ok(ok)
    }

    /// The replay draft: the plain run's own next ids, one wrong every [`MISS_EVERY`] passes.
    struct Replay {
        ids: Vec<u32>,
        /// The plain run's index of the id after the last committed one.
        next: usize,
        passes: usize,
        vocab: u32,
    }

    impl Draft<Seat> for Replay {
        const WIDTH: usize = VERIFY_ROWS - 1;
        const TAPS: TapNeed = TapNeed::None;

        fn begin(&mut self, _t: &Seat, _prompt: &[u32], _first: u32) -> Result<(), SessionError> {
            self.next = 1;
            self.passes = 0;
            Ok(())
        }

        fn propose(
            &mut self,
            _t: &mut Seat,
            _last: u32,
            out: &mut [u32],
        ) -> Result<usize, SessionError> {
            let left = self.ids.len().saturating_sub(self.next);
            let k = out.len().min(left);
            out[..k].copy_from_slice(&self.ids[self.next..self.next + k]);
            self.passes += 1;
            if k > 0 && self.passes.is_multiple_of(MISS_EVERY) {
                let r = self.passes % k;
                out[r] = (out[r] + 1) % self.vocab;
            }
            Ok(k)
        }

        fn accept(
            &mut self,
            _t: &mut Seat,
            _rows: &[u32],
            _out: &[u32],
            accepted: usize,
        ) -> Result<(), SessionError> {
            self.next += accepted;
            Ok(())
        }

        fn stepped(&mut self, _t: &mut Seat, _last: u32, _next: u32) -> Result<(), SessionError> {
            self.next += 1;
            Ok(())
        }
    }

    /// `dflash2_head`: the last block's head logits against a host twin. The twin reads the head's own normed rows (so a head
    /// fed other rows than its norm's is caught) and decodes the target's output rows from the resident matrix on the host
    /// (Q4_K by the GGUF reader's rule, NVFP4 by `dflash2_open`'s decode, the one the NVFP4 folder's embedding takes, so a
    /// fault in that decode is caught too). Each row's argmax and [`HEAD_IDS`] ids spread over the ones the head scored are held.
    fn head_twin(
        target: &GlimmerModel,
        draft: &mut dflash2_open::Dflash2Draft,
    ) -> Result<bool, GateError> {
        let app::dspark::HeadRead {
            normed,
            logits,
            ids: scored,
            rows: m,
        } = draft.head_to_host()?;
        target.gpu().context().bind_to_thread()?;
        let name = model::arch::names::output();
        let w = target
            .weights()
            .get(&name)
            .ok_or_else(|| format!("dflash2_head: the target holds no {name}"))?;
        let hidden = normed.len() / m;
        let n = scored.len();
        // Rows of the logits: some spread over what the head scored, and each column's largest.
        let mut at: Vec<usize> = (0..HEAD_IDS).map(|i| i * (n / HEAD_IDS) + 7).collect();
        for c in 0..m {
            let top = (0..n)
                .max_by(|&a, &b| logits[a * m + c].total_cmp(&logits[b * m + c]))
                .unwrap_or(0);
            at.push(top);
        }
        at.sort_unstable();
        at.dedup();
        let ids: Vec<usize> = at.iter().map(|&v| scored[v] as usize).collect();
        let rows = dflash2_open::host_rows(target, w, &ids, hidden)?;
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (j, &v) in at.iter().enumerate() {
            let row = &rows[j * hidden..][..hidden];
            for c in 0..m {
                let x = &normed[c * hidden..][..hidden];
                let want: f64 = x
                    .iter()
                    .zip(row)
                    .map(|(&a, &b)| f64::from(a) * f64::from(b))
                    .sum();
                let got = f64::from(logits[v * m + c]);
                num += (got - want).powi(2);
                den += want.powi(2);
            }
        }
        let dist = (num / den.max(f64::MIN_POSITIVE)).sqrt();
        let held = dist < HEAD_BAND;
        println!(
            "dflash2_head: {} ids of {n} scored x {m} rows against the host twin, distance {dist:.3e} (band {HEAD_BAND:.0e}) {}",
            ids.len(),
            verdict(held)
        );
        Ok(held)
    }

    /// A draft with its proposals timed: the wall of every [`Draft::propose`] call.
    struct Timed<D> {
        d: D,
        propose: Duration,
        calls: usize,
        /// Whether the draft hears of a verify only once it is read, so its append waits for the kept rows.
        late: bool,
        /// Every proposal's ids, in turn.
        proposed: Vec<u32>,
    }

    impl<D: Draft<Seat>> Draft<Seat> for Timed<D> {
        const WIDTH: usize = D::WIDTH;
        const TAPS: TapNeed = D::TAPS;
        const CHAIN: bool = D::CHAIN;

        fn widest(&self) -> usize {
            self.d.widest()
        }

        fn prompt(&mut self, t: &mut Seat, ids: &[u32]) -> Result<u32, SessionError> {
            self.d.prompt(t, ids)
        }

        fn begin(&mut self, t: &Seat, prompt: &[u32], first: u32) -> Result<(), SessionError> {
            self.d.begin(t, prompt, first)
        }

        fn propose(
            &mut self,
            t: &mut Seat,
            last: u32,
            out: &mut [u32],
        ) -> Result<usize, SessionError> {
            let at = Instant::now();
            let n = self.d.propose(t, last, out);
            self.propose += at.elapsed();
            self.calls += 1;
            self.proposed
                .extend(out.iter().take(*n.as_ref().unwrap_or(&0)));
            n
        }

        fn propose_p(
            &mut self,
            t: &mut Seat,
            last: u32,
            out: &mut [u32],
            p: &mut [f32],
        ) -> Result<usize, SessionError> {
            let at = Instant::now();
            let n = self.d.propose_p(t, last, out, p);
            self.propose += at.elapsed();
            self.calls += 1;
            self.proposed
                .extend(out.iter().take(*n.as_ref().unwrap_or(&0)));
            n
        }

        fn unproposed(&mut self) {
            self.d.unproposed();
        }

        fn launched(&mut self, t: &mut Seat, rows: usize) -> Result<(), SessionError> {
            match self.late {
                true => Ok(()),
                false => self.d.launched(t, rows),
            }
        }

        fn accept(
            &mut self,
            t: &mut Seat,
            rows: &[u32],
            out: &[u32],
            accepted: usize,
        ) -> Result<(), SessionError> {
            self.d.accept(t, rows, out, accepted)
        }

        fn stepped(&mut self, t: &mut Seat, last: u32, next: u32) -> Result<(), SessionError> {
            self.d.stepped(t, last, next)
        }

        fn held(&mut self, t: &mut Seat, last: u32, next: u32) -> Result<(), SessionError> {
            self.d.held(t, last, next)
        }

        fn before_plain(&mut self, t: &mut Seat, last: u32) -> Result<(), SessionError> {
            self.d.before_plain(t, last)
        }
    }

    /// What a drafted run decoded and how its passes went.
    struct Run {
        ids: Vec<u32>,
        wall: Duration,
        passes: usize,
        kept: usize,
    }

    /// `n` drafted ids from `prompt` through `spec`, from a reset model.
    fn drafted<A: Advance<Seat>>(
        spec: &mut A,
        seat: &mut Seat,
        prompt: &[u32],
        n: usize,
    ) -> Result<Run, GateError> {
        Target::reset(seat)?;
        let first = Advance::prompt(spec, seat, prompt)?;
        Advance::begin(spec, seat, prompt, first)?;
        let t = Instant::now();
        let mut ids = vec![first];
        let (mut passes, mut kept) = (0, 0);
        while ids.len() < n {
            let before = ids.len();
            let last = ids[before - 1];
            let c = Advance::pass(spec, seat, last, &mut ids)?;
            if ids.len() - before != c.kept {
                return Err(
                    format!("a pass kept {} and appended {}", c.kept, ids.len() - before).into(),
                );
            }
            passes += 1;
            kept += c.kept;
        }
        Ok(Run {
            ids,
            wall: t.elapsed(),
            passes,
            kept,
        })
    }

    fn ms(d: Duration) -> f64 {
        d.as_secs_f64() * 1e3
    }

    /// Clause 1 on `seat`.
    fn replay(
        seat: &mut Seat,
        plain_ids: &[u32],
        (prompt, n, vocab): (&[u32], usize, u32),
    ) -> Result<bool, GateError> {
        let draft = Replay {
            ids: plain_ids.to_vec(),
            next: 1,
            passes: 0,
            vocab,
        };
        let mut spec = seat.with_draft::<Replay, VERIFY_ROWS>(draft, &mut Quiet)?;
        let run = drafted(&mut spec, seat, prompt, n)?;
        println!(
            "replay: {} passes kept {} ids (a wrong id every {MISS_EVERY} passes)",
            run.passes, run.kept
        );
        Ok(same("replay", plain_ids, &run.ids, n))
    }

    /// The wall of [`VERIFY_REPS`] verifies of `M` rows of the id `last`, one kept each, the seat put back where it stood
    /// after each. The first call at a width captures its graph: one verify runs before the clock starts.
    fn verify_wall<const M: usize>(seat: &mut Seat, last: u32) -> Result<Duration, GateError> {
        let mut wall = Duration::ZERO;
        for i in 0..=VERIFY_REPS {
            let t = Instant::now();
            let _ = Verify::verify::<M>(seat, [last; M])?;
            if i > 0 {
                wall += t.elapsed();
            }
            Verify::commit(seat, 1)?;
            let back = seat.model().pos() - 1;
            Target::cut(seat, back)?;
        }
        Ok(wall)
    }

    /// Clause 2 on `seat`, Meta's draft at `draft` beside the GGUF target at `target`.
    fn dflash2(
        seat: &mut Seat,
        (target, draft): (&Path, &Path),
        (plain_ids, plain_wall): (&[u32], Duration),
        (prompt, n, ctx, tau_floor): (&[u32], usize, usize, (f64, &'static str)),
    ) -> Result<bool, GateError> {
        let card = gate_card::init()?;
        let gpu = bloomery_gpu::Gpu::open_card(card.name, card.device)?;
        let t = Instant::now();
        let (hp, spark) = dflash2_open::open(gpu, draft, target, seat.model(), ctx, card.name)?;
        println!(
            "dflash2: draft loaded in {:.1} s: block {} taps {:?} feature width {} resident {} B taken {} B",
            t.elapsed().as_secs_f64(),
            hp.block_size,
            hp.target_layers,
            hp.fc_in(),
            spark.resident_bytes(),
            spark.taken_bytes()
        );
        seat.model().gpu().context().bind_to_thread()?;
        bloomery_gpu_glimmer::set_draft_taps(seat.model_mut(), &hp.target_layers)?;
        seat.model_mut().capture_step()?;
        let timed = Timed {
            d: spark,
            propose: Duration::ZERO,
            calls: 0,
            late: false,
            proposed: Vec::new(),
        };
        let mut spec =
            seat.with_draft::<Timed<dflash2_open::Dflash2Draft>, VERIFY_ROWS>(timed, &mut Quiet)?;
        exact(seat, true)?;
        let run = drafted(&mut spec, seat, prompt, n)?;
        spec.draft_mut().d.check_fault()?;
        let mut ok = same("dflash2", plain_ids, &run.ids, n);
        ok &= head_twin(seat.model(), &mut spec.draft_mut().d)?;
        let (floor, floor_src) = tau_floor;
        let tau = run.kept as f64 / run.passes.max(1) as f64;
        let kept = tau >= floor;
        println!(
            "dflash2_tau: {tau:.2} ids a pass, the floor {floor:.2} ({floor_src}) {}",
            verdict(kept)
        );
        ok &= kept;
        // The rows appended behind the verify and cut, against the kept rows appended once they are known: one context, so one
        // list of proposals.
        let early = std::mem::take(&mut spec.draft_mut().proposed);
        spec.draft_mut().late = true;
        let run = drafted(&mut spec, seat, prompt, n)?;
        spec.draft_mut().late = false;
        let late = std::mem::take(&mut spec.draft_mut().proposed);
        let first = early.iter().zip(&late).position(|(a, b)| a != b);
        let held = early == late;
        println!(
            "dflash2_early: {} proposed ids early, {} late over {} passes, first difference {first:?} {}",
            early.len(),
            late.len(),
            run.passes,
            verdict(held)
        );
        ok &= held;
        // The served arms: the same run, its agreement with the plain ids printed, the floor kept, and the timings below.
        exact(seat, false)?;
        spec.draft_mut().propose = Duration::ZERO;
        spec.draft_mut().calls = 0;
        let run = drafted(&mut spec, seat, prompt, n)?;
        spec.draft_mut().d.check_fault()?;
        let first = (0..n)
            .find(|&i| plain_ids.get(i) != run.ids.get(i))
            .unwrap_or(n);
        let equal = (0..n)
            .filter(|&i| plain_ids.get(i) == run.ids.get(i))
            .count();
        println!(
            "dflash2 served: the first {first} of {n} ids the plain run's, {equal} of {n} equal at their position (the \
             wide arms' rows are not the step's bits)"
        );
        let tau = run.kept as f64 / run.passes.max(1) as f64;
        let kept = tau >= floor;
        println!(
            "dflash2_tau_served: {tau:.2} ids a pass, the floor {floor:.2} ({floor_src}) {}",
            verdict(kept)
        );
        ok &= kept;
        let (propose, calls) = (spec.draft().propose, spec.draft().calls);
        // The verify alone, on the load the run left, at its depth, 1 row kept each time.
        let last = run.ids[run.ids.len() - 1];
        let rows = [last; VERIFY_ROWS];
        let verify = verify_wall::<VERIFY_ROWS>(seat, last)?;
        let by_rows = [
            (2, verify_wall::<2>(seat, last)?),
            (4, verify_wall::<4>(seat, last)?),
            (8, verify_wall::<8>(seat, last)?),
            (VERIFY_ROWS, verify),
        ];
        // The same rows as a prompt continuation at the same depth: the pass of the verify's rows with a head of
        // its last one, beside the verify's head of all of them.
        let mut prompt = Duration::ZERO;
        for _ in 0..VERIFY_REPS {
            let back = seat.model().pos();
            let t = Instant::now();
            let _ = Target::prompt(seat, &rows, Want::Argmax)?.argmax();
            prompt += t.elapsed();
            Target::cut(seat, back)?;
        }
        let per = |d: Duration, k: usize| ms(d) / k.max(1) as f64;
        let pass = per(run.wall, run.passes);
        let draft_ms = per(propose, calls);
        let verify_ms = per(verify, VERIFY_REPS);
        println!(
            "dflash2: {} passes, {} ids kept, {:.2} ids a pass (tau); {} proposals",
            run.passes,
            run.kept,
            run.kept as f64 / run.passes.max(1) as f64,
            calls
        );
        println!(
            "dflash2 split: T_round {pass:.2} ms = draft {draft_ms:.2} + verify {verify_ms:.2} \
             [verify alone, {VERIFY_REPS} at depth {}] + host {:.2} [the rest]",
            seat.model().pos(),
            pass - draft_ms - verify_ms
        );
        println!(
            "dflash2 verify: {verify_ms:.2} ms as the verify (head of {VERIFY_ROWS} rows), {:.2} ms as a \
             prompt continuation of the same rows (head of 1 row)",
            per(prompt, VERIFY_REPS)
        );
        println!(
            "dflash2 verify by rows: {}",
            by_rows
                .map(|(rows, d)| format!("{rows} rows {:.2} ms", per(d, VERIFY_REPS)))
                .join(", ")
        );
        println!(
            "dflash2 rate: plain {:.1} tok/s ({:.2} ms a step), drafted {:.1} tok/s over {} ids",
            (plain_ids.len() - 1) as f64 / plain_wall.as_secs_f64(),
            per(plain_wall, plain_ids.len() - 1),
            (run.ids.len() - 1) as f64 / run.wall.as_secs_f64(),
            run.ids.len() - 1
        );
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let a = args()?;
        let (m, vocab) = open(&a.target, a.ctx)?;
        let ctx = u32::try_from(a.ctx).map_err(|_| "a context past u32")?;
        let mut seat = Session::from_model(m, ctx);
        // The plain run on the twin: its prompt pass is the drafted twin's, so the two runs' rows are the step's bit for bit.
        exact(&mut seat, true)?;
        let (plain_ids, plain_wall) = plain(&mut seat, &a.prompt, a.n)?;
        println!(
            "plain: {} ids from a prompt of {} ({:.2} ms a step)",
            plain_ids.len(),
            a.prompt.len(),
            ms(plain_wall) / (plain_ids.len() - 1) as f64
        );
        let mut ok = served_near_twin(&mut seat, a.prompt.len(), &plain_ids)?;
        ok &= replay(&mut seat, &plain_ids, (&a.prompt, a.n, vocab))?;
        if let Some(draft) = &a.draft {
            let floor = tau_floor_for(&a.prompt, a.tau_floor);
            ok &= dflash2(
                &mut seat,
                (&a.target, draft),
                (&plain_ids, plain_wall),
                (&a.prompt, a.n, a.ctx, floor),
            )?;
        }
        if ok {
            println!("{NAME}: PASS");
            Ok(())
        } else {
            Err(format!("{NAME}: FAIL").into())
        }
    }
}
