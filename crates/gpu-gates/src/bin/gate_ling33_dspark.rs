//! Ling 3.3's verify of a block draft's rows, and the publisher's DSpark draft on the whole file.
//!
//!     gate_ling33_dspark cut <a GGUF of the cut>…
//!     gate_ling33_dspark real --target T --draft D --text NAME=FILE … (`shared/ling33_drafted.rs`)
//!
//! `cut` runs the body's verify (`bloomery_gpu_ling33::draft::pass`: 2 to 4 rows in two units one layer
//! apart) through the session, on two loads of each file: half of each layer's experts on the card, and all of
//! them there. Every clause holds the engine to itself, in the captured graph and eager:
//!
//! - `rows_are_steps`: at prompts of 1, 17, 130 and 513 ids, a verify of 2, 3 and 4 rows gives each row the
//!   id and the logits of a plain step of the same ids, bit for bit, whether the ids after the first are the
//!   plain run's or others.
//! - `commit_restores`: every width and every count kept from 1 to it, the refused rows' ids others; then a
//!   second verify of 4 rows at once, which reads what the first left, and plain steps. The ids, the last
//!   logits and every delta layer's state and conv ring are the plain run's, bit for bit.
//! - `prompt_follows_verify`: a prompt call after a verify, kept whole or in part, gives the logits it gives
//!   after the plain steps of the same ids, and the checkpoint at its start holds what a call from there
//!   reads of their stores, bit for bit.
//! - `features_are_steps`: the rows a verify taps for a draft are the steps', bit for bit.
//! - `prompt_taps_are_plain`: a tapped prompt call is the plain one, hands over the window's positions once
//!   each in order, the same rows whatever the window, and at each tapped layer the steps' rows within [`TAP_BANDS`].
//! - `drafted_is_plain`: a draft that proposes 1 to 3 ids and is wrong at every place in turn leaves the
//!   plain run's ids.
//! - `lookup_is_plain`: so does the lookup draft, over the prompt's ids and over the answer's, where its
//!   proposals are right.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ling33_dspark", run())
}

fn run() -> Result<(), bloomery_gpu_gates::GateError> {
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("cut") => cut::run(args.map(std::path::PathBuf::from).collect()),
        Some("real") => ling33_drafted::run(args),
        other => Err(format!("gate_ling33_dspark {other:?}: cut or real").into()),
    }
}

#[path = "shared/gate_card.rs"]
#[allow(
    dead_code,
    reason = "the gates' card module; this binary reads the card's own room"
)]
mod gate_card;
#[path = "shared/ling33_drafted.rs"]
mod ling33_drafted;
#[path = "shared/ling33_open.rs"]
#[allow(
    dead_code,
    reason = "the family's opens; this binary holds one sequence"
)]
mod ling33_open;
#[path = "shared/quiet.rs"]
mod quiet;

mod cut {
    use std::path::{Path, PathBuf};

    use app::Session;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::host::swap::Residency;
    use bloomery_gpu::hybrid::HOST;
    use bloomery_gpu::linear::{CONV_ROWS, RING_ROWS};
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu::route_dial::RouteDials;
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, checks_failed, verdict};
    use bloomery_gpu_ling33::draft::pass::MAX_ROWS;
    use bloomery_gpu_ling33::{Body, Cut};
    use bloomery_levers::HostCfg;
    use gguf::Split;
    use model::arch::kv_quant::KvPair;
    use model::arch::ling33::batch::LATENT_KV;
    use model::arch::ling33::hparams::Hparams;
    use model::placement::PlanLevers;
    use runtime::{
        Advance, Draft, Lookup, Out, RowLogits, Speculative, TapNeed, Tapped, TappedPrompt, Target,
        Verify, Want,
    };

    use crate::gate_card;
    use crate::ling33_open::{Ask, verifying};
    use crate::quiet::Quiet;

    const NAME: &str = "gate_ling33_dspark";
    const CTX: usize = 4096;
    /// The prompts of `rows_are_steps`: one id, inside a unit, past a pool's edge, past a unit.
    const PROMPTS: [usize; 4] = [1, 17, 130, 513];
    /// The prompt of the commits, and the positions past it every run of them reaches: past the first
    /// verify, the second and a whole conv ring.
    const COMMIT_PROMPT: usize = 66;
    const AFTER: usize = 24;
    /// The prompt call after a verify: more than a unit, so it takes a checkpoint of its own.
    const SECOND_CALL: usize = 600;
    /// The tapped prompts (the last over more than a unit) and the windows asked of them.
    const TAPPED: [usize; 2] = [40, 1100];
    const WINDOWS: [usize; 2] = [8, 700];
    /// A tapped row of the prompt's walk against the step's, relative L2, the median over the rows of each
    /// tapped layer. PIN(2026-12-26): twice the largest median `gate_ling33_e2e`'s `units_are_steps` read of the
    /// same rows over the cut's files: 5.7e-3 behind layer 0, 1.0e-2 behind layer 2, 1.1e-1 behind layer 5, whose
    /// router and list part on a small distance (one band of 2.0e-2 over all three was a derivation; the first
    /// run read 0.09 to 0.22). A neighbouring layer's row, or position's, is off by its whole update, which the
    /// first two taps show.
    const TAP_BANDS: [f64; 3] = [1.2e-2, 2.0e-2, 2.2e-1];
    /// The ids of `drafted_is_plain`.
    const GEN: usize = 64;
    const REJECT: u32 = 1_000;

    const HOST_CFG: HostCfg = HostCfg {
        populate: false,
        lock: false,
        card_dontneed: false,
        r8: false,
        route_trace: false,
    };

    const MODES: [StepMode; 2] = [StepMode::Graph, StepMode::Eager];

    type S = Session<Body<Cut>>;
    type Clause = fn(&mut S, &Case) -> Result<bool, GateError>;

    const CLAUSES: [(&str, Clause); 7] = [
        ("rows_are_steps", rows_are_steps),
        ("commit_restores", commit_restores),
        ("prompt_follows_verify", prompt_follows_verify),
        ("features_are_steps", features_are_steps),
        ("prompt_taps_are_plain", prompt_taps_are_plain),
        ("drafted_is_plain", drafted_is_plain),
        ("lookup_is_plain", lookup_is_plain),
    ];

    struct Case {
        load: &'static str,
        vocab: usize,
        /// The values of one position's tapped rows.
        width: usize,
    }

    /// `n` ids of the vocabulary's text, no two neighbours alike, `salt` another walk.
    fn walk(n: usize, vocab: usize, salt: usize) -> Vec<u32> {
        (0..n)
            .map(|i| 1_000 + ((i * 7_919 + 13 + salt) % (vocab.min(100_000) - 1_000)) as u32)
            .collect()
    }

    fn other(id: u32) -> u32 {
        if id == REJECT { REJECT + 1 } else { REJECT }
    }

    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// A step's id and logits.
    type Row = (u32, Vec<f32>);

    fn row(out: Out<'_>) -> Result<Row, GateError> {
        match out {
            Out::Logits { argmax, row } => Ok((argmax, row.to_vec())),
            Out::Argmax(_) => Err("a call asked for its logits read its argmax alone".into()),
        }
    }

    fn prompted(s: &mut S, prompt: &[u32]) -> Result<u32, GateError> {
        s.reset()?;
        Ok(s.prompt(prompt, Want::Argmax)?.argmax())
    }

    fn steps(s: &mut S, ids: &[u32]) -> Result<Vec<Row>, GateError> {
        ids.iter()
            .map(|&id| row(s.step(id, Want::Logits)?))
            .collect()
    }

    /// `n` greedy ids from `first` at the session's position, and the last one's logits.
    fn greedy(s: &mut S, first: u32, n: usize) -> Result<(Vec<u32>, Vec<f32>), GateError> {
        let (mut ids, mut last, mut id) = (Vec::with_capacity(n), Vec::new(), first);
        for _ in 0..n {
            (id, last) = row(s.step(id, Want::Logits)?)?;
            ids.push(id);
        }
        Ok((ids, last))
    }

    /// A verify of `ids`, each row's id and logits; the caller commits.
    fn verify(s: &mut S, ids: &[u32]) -> Result<Vec<Row>, GateError> {
        fn of<const M: usize>(s: &mut S, ids: &[u32]) -> Result<Vec<u32>, GateError> {
            Ok(s.verify::<M>(ids.try_into()?)?.to_vec())
        }
        let got = match ids.len() {
            2 => of::<2>(s, ids),
            3 => of::<3>(s, ids),
            4 => of::<4>(s, ids),
            m => Err(format!("a verify of {m} rows").into()),
        }?;
        got.into_iter()
            .enumerate()
            .map(|(r, id)| Ok((id, s.row_logits(r)?.to_vec())))
            .collect()
    }

    fn states(s: &mut S) -> Result<Vec<Vec<f32>>, GateError> {
        let (gpu, _, body) = s.model_mut().body_parts(NAME)?;
        Ok(body.delta_stores(gpu)?)
    }

    /// The delta layers' stores cut to what a call from `at` reads of them: each state whole, and of its
    /// conv ring the rows of the [`CONV_ROWS`] positions before `at`. A refused row's input stays in the
    /// ring past them, where plain steps leave an older position's.
    fn read_from(stores: &[Vec<f32>], at: u32) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(stores.len());
        for pair in stores.as_chunks::<2>().0 {
            let (state, ring) = (&pair[0], &pair[1]);
            let row = ring.len() / RING_ROWS;
            let rows = (at as usize - CONV_ROWS..at as usize)
                .flat_map(|p| &ring[p % RING_ROWS * row..][..row]);
            out.extend([state.clone(), rows.copied().collect()]);
        }
        out
    }

    /// The first store of `a` that is not `b`'s, bit for bit.
    fn apart(a: &[Vec<f32>], b: &[Vec<f32>]) -> Option<usize> {
        if a.len() != b.len() {
            return Some(a.len().min(b.len()));
        }
        a.iter().zip(b).position(|(x, y)| !same(x, y))
    }

    fn rows_are_steps(s: &mut S, case: &Case) -> Result<bool, GateError> {
        let mut ok = true;
        for mode in MODES {
            s.model_mut().set_mode(mode);
            for p in PROMPTS {
                let prompt = walk(p, case.vocab, 0);
                let t0 = prompted(s, &prompt)?;
                let (next, _) = greedy(s, t0, MAX_ROWS)?;
                for kept in [true, false] {
                    let mut ids = vec![t0];
                    ids.extend(next.iter().map(|&id| if kept { id } else { other(id) }));
                    ids.truncate(MAX_ROWS);
                    prompted(s, &prompt)?;
                    let want = steps(s, &ids)?;
                    for m in 2..=MAX_ROWS {
                        prompted(s, &prompt)?;
                        let got = verify(s, &ids[..m])?;
                        s.commit(m)?;
                        let off = got
                            .iter()
                            .zip(&want)
                            .position(|(g, w)| g.0 != w.0 || !same(&g.1, &w.1));
                        let pass = off.is_none() && got.len() == m;
                        println!(
                            "rows_are_steps {} {mode:?} P={p} m={m} kept={kept} first_apart={off:?} {}",
                            case.load,
                            verdict(pass)
                        );
                        ok &= pass;
                    }
                }
            }
        }
        Ok(ok)
    }

    fn commit_restores(s: &mut S, case: &Case) -> Result<bool, GateError> {
        let prompt = walk(COMMIT_PROMPT, case.vocab, 0);
        let mut ok = true;
        for mode in MODES {
            s.model_mut().set_mode(mode);
            let t0 = prompted(s, &prompt)?;
            let (plain, last) = greedy(s, t0, AFTER)?;
            let want = states(s)?;
            for m in 2..=MAX_ROWS {
                for kept in 1..=m {
                    // `run[i]` is the id at the i-th position past the prompt.
                    let mut run = vec![t0];
                    run.extend(&plain);
                    prompted(s, &prompt)?;
                    let first: Vec<u32> = (0..m)
                        .map(|r| if r < kept { run[r] } else { other(run[r]) })
                        .collect();
                    let mut ids: Vec<u32> = verify(s, &first)?.iter().map(|r| r.0).collect();
                    ids.truncate(kept);
                    s.commit(kept)?;
                    let second = verify(s, &run[kept..kept + MAX_ROWS])?;
                    ids.extend(second.iter().map(|r| r.0));
                    s.commit(MAX_ROWS)?;
                    let at = kept + MAX_ROWS;
                    let (rest, end) = greedy(s, run[at], AFTER - at)?;
                    ids.extend(rest);
                    let store = apart(&states(s)?, &want);
                    let pass = ids == plain && same(&end, &last) && store.is_none();
                    println!(
                        "commit_restores {} {mode:?} m={m} kept={kept} ids={} logits={} \
                         store_apart={store:?} {}",
                        case.load,
                        ids == plain,
                        same(&end, &last),
                        verdict(pass)
                    );
                    ok &= pass;
                }
            }
        }
        Ok(ok)
    }

    fn prompt_follows_verify(s: &mut S, case: &Case) -> Result<bool, GateError> {
        /// The prompt call's id and logits, the position a cut back to its start keeps, and what a call from
        /// there reads of the stores.
        type Call = (Row, u32, Vec<Vec<f32>>);
        fn call(s: &mut S, more: &[u32]) -> Result<Call, GateError> {
            let at = s.pos();
            let got = row(s.prompt(more, Want::Logits)?)?;
            let back = s.model().body(NAME)?.kept(at, s.pos()).at;
            s.cut(back)?;
            Ok((got, back, read_from(&states(s)?, back)))
        }
        let prompt = walk(COMMIT_PROMPT, case.vocab, 0);
        let more = walk(SECOND_CALL, case.vocab, 31);
        s.model_mut().set_mode(StepMode::Graph);
        let t0 = prompted(s, &prompt)?;
        let mut run = vec![t0];
        run.extend(greedy(s, t0, MAX_ROWS)?.0);
        let mut ok = true;
        for (m, kept) in [(2, 1), (MAX_ROWS, 1), (MAX_ROWS, MAX_ROWS)] {
            prompted(s, &prompt)?;
            steps(s, &run[..kept])?;
            let (want, at, from) = call(s, &more)?;
            prompted(s, &prompt)?;
            let ids: Vec<u32> = (0..m)
                .map(|r| if r < kept { run[r] } else { other(run[r]) })
                .collect();
            verify(s, &ids)?;
            s.commit(kept)?;
            let (got, back, states) = call(s, &more)?;
            let store = apart(&states, &from);
            let taken = at as usize == COMMIT_PROMPT + kept && back == at;
            let pass = got.0 == want.0 && same(&got.1, &want.1) && taken && store.is_none();
            println!(
                "prompt_follows_verify {} m={m} kept={kept} logits={} checkpoint={back} (steps' {at}) \
                 store_apart={store:?} {}",
                case.load,
                same(&got.1, &want.1),
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    fn features_are_steps(s: &mut S, case: &Case) -> Result<bool, GateError> {
        let mut ok = s.tap_width() == case.width;
        for mode in MODES {
            s.model_mut().set_mode(mode);
            for p in [1, 130] {
                let prompt = walk(p, case.vocab, 0);
                let mut ids = vec![prompted(s, &prompt)?];
                let mut want: Vec<Vec<f32>> = Vec::new();
                for r in 0..MAX_ROWS {
                    ids.push(s.step(ids[r], Want::Argmax)?.argmax());
                    want.push(s.taps(1)?.to_vec());
                }
                let lit = want
                    .iter()
                    .all(|t| t.iter().all(|v| v.is_finite()) && t.iter().any(|v| *v != 0.0));
                let parted = want.windows(2).all(|w| !same(&w[0], &w[1]));
                for m in 2..=MAX_ROWS {
                    prompted(s, &prompt)?;
                    verify(s, &ids[..m])?;
                    let got = s.taps(m)?.to_vec();
                    s.commit(m)?;
                    let rows = got.chunks_exact(case.width).zip(&want);
                    let off = rows.clone().position(|(g, w)| !same(g, w));
                    let pass = got.len() == m * case.width && off.is_none() && lit && parted;
                    println!(
                        "features_are_steps {} {mode:?} P={p} m={m} first_apart={off:?} lit={lit} \
                         rows_differ={parted} {}",
                        case.load,
                        verdict(pass)
                    );
                    ok &= pass;
                }
            }
        }
        Ok(ok)
    }

    /// The median over the rows of `width` values of each tap's distance between `got` and `want`.
    fn tap_medians(got: &[f32], want: &[f32], width: usize) -> [f64; TAP_BANDS.len()] {
        let one = width / TAP_BANDS.len();
        std::array::from_fn(|k| {
            let at = k * one..(k + 1) * one;
            let rows = got.chunks_exact(width).zip(want.chunks_exact(width));
            let mut off: Vec<f64> = rows
                .map(|(g, w)| rel(&g[at.clone()], &w[at.clone()]))
                .collect();
            off.sort_by(f64::total_cmp);
            off[off.len() / 2]
        })
    }

    fn prompt_taps_are_plain(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let mut ok = true;
        for p in TAPPED {
            let prompt = walk(p, case.vocab, 0);
            s.reset()?;
            let want = row(s.prompt(&prompt, Want::Logits)?)?;
            let store = states(s)?;
            // The steps' taps of the last positions.
            let tail = WINDOWS[0].min(p - 1);
            s.reset()?;
            s.prompt(&prompt[..p - tail], Want::Argmax)?;
            let mut stepped = Vec::new();
            for &id in &prompt[p - tail..] {
                s.step(id, Want::Argmax)?;
                stepped.extend_from_slice(s.taps(1)?);
            }
            let mut last: Option<Vec<f32>> = None;
            for window in WINDOWS {
                s.reset()?;
                let (mut at, mut rows) = (None, Vec::new());
                let mut in_order = true;
                let next = s.prompt_tapped(&prompt, window, &mut |first, got| {
                    in_order &= at.is_none_or(|a| a == first);
                    at = Some(first + (got.len() / case.width) as u32);
                    rows.extend_from_slice(got);
                    Ok(())
                })?;
                let mut logits = vec![0.0; case.vocab];
                s.model().logits_into(&mut logits)?;
                let whole =
                    in_order && at == Some(p as u32) && rows.len() == window.min(p) * case.width;
                let plain = next == want.0
                    && same(&logits, &want.1)
                    && apart(&states(s)?, &store).is_none();
                let end = &rows[rows.len().saturating_sub(tail * case.width)..];
                let off = tap_medians(end, &stepped, case.width);
                let alike = last.as_ref().is_none_or(|l| same(l, end));
                let pass =
                    whole && plain && alike && off.iter().zip(TAP_BANDS).all(|(&o, b)| o <= b);
                println!(
                    "prompt_taps_are_plain {} P={p} window={window} rows_whole={whole} \
                     plain_call={plain} same_rows={alike} against_steps={off:.4?} (at most \
                     {TAP_BANDS:?}) {}",
                    case.load,
                    verdict(pass)
                );
                ok &= pass;
                last = Some(end.to_vec());
            }
        }
        Ok(ok)
    }

    /// A draft of the plain run's own ids, wrong from a place the pass's turn fixes: over
    /// [`Scripted::CYCLE`] passes every width of 1 to 3 ids is refused at each of its places and kept whole.
    struct Scripted {
        run: Vec<u32>,
        /// The ids of `run` the target has taken.
        taken: usize,
        pass: usize,
    }

    impl<T: Verify> Draft<T> for Scripted {
        const WIDTH: usize = MAX_ROWS - 1;
        const TAPS: TapNeed = TapNeed::None;

        fn begin(&mut self, _t: &T, _prompt: &[u32], _first: u32) -> Result<(), T::Error> {
            (self.taken, self.pass) = (1, 0);
            Ok(())
        }

        fn propose(&mut self, _t: &mut T, _last: u32, out: &mut [u32]) -> Result<usize, T::Error> {
            let widest = <Scripted as Draft<T>>::WIDTH;
            let n = 1 + self.pass % widest;
            let right = self.pass / widest % (n + 1);
            self.pass += 1;
            for (i, o) in out[..n].iter_mut().enumerate() {
                let id = self.run[self.taken + i];
                *o = if i < right { id } else { other(id) };
            }
            Ok(n)
        }

        fn accept(
            &mut self,
            _t: &mut T,
            _rows: &[u32],
            _out: &[u32],
            accepted: usize,
        ) -> Result<(), T::Error> {
            self.taken += accepted;
            Ok(())
        }

        fn stepped(&mut self, _t: &mut T, _last: u32, _next: u32) -> Result<(), T::Error> {
            self.taken += 1;
            Ok(())
        }
    }

    fn drafted_is_plain(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let mut ok = true;
        for salt in [0, 57] {
            let prompt = walk(COMMIT_PROMPT, case.vocab, salt);
            let first = prompted(s, &prompt)?;
            let mut run = vec![first];
            run.extend(greedy(s, first, GEN + 2 * MAX_ROWS)?.0);
            s.reset()?;
            let draft = Scripted {
                run: run.clone(),
                taken: 0,
                pass: 0,
            };
            let mut spec: Speculative<Scripted, MAX_ROWS> = s.with_draft(draft, &mut Quiet)?;
            let first = Advance::prompt(&mut spec, s, &prompt)?;
            Advance::begin(&mut spec, s, &prompt, first)?;
            let mut ids = vec![first];
            let mut kept = [0usize; MAX_ROWS];
            while ids.len() < GEN {
                let last = ids[ids.len() - 1];
                let c = Advance::pass(&mut spec, s, last, &mut ids)?;
                kept[c.kept - 1] += 1;
            }
            let pass = ids[..] == run[..ids.len()] && kept.iter().all(|&n| n > 0);
            println!(
                "drafted_is_plain {} salt={salt} ids={} equal={} passes_by_kept={kept:?} {}",
                case.load,
                ids.len(),
                ids[..] == run[..ids.len()],
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    fn lookup_is_plain(s: &mut S, case: &Case) -> Result<bool, GateError> {
        s.model_mut().set_mode(StepMode::Graph);
        let prompt = walk(24, case.vocab, 0).repeat(3);
        let first = prompted(s, &prompt)?;
        let mut run = vec![first];
        run.extend(greedy(s, first, GEN)?.0);
        // The answer ahead of the prompt in the draft's context makes its proposals right.
        let told = [&run[..], &prompt[..]].concat();
        let mut spec: Speculative<Lookup, 2> = s.with_draft(Lookup::new(), &mut Quiet)?;
        let mut ok = true;
        for (context, least, from) in [(&prompt, 0, "prompt"), (&told, GEN / 4, "answer")] {
            s.reset()?;
            let first = Advance::prompt(&mut spec, s, &prompt)?;
            Advance::begin(&mut spec, s, context, first)?;
            let mut ids = vec![first];
            let (mut proposed, mut kept) = (0, 0);
            while ids.len() < GEN {
                let (last, held) = (ids[ids.len() - 1], ids.len());
                let done = Advance::pass(&mut spec, s, last, &mut ids)?;
                proposed += usize::from(done.proposed);
                kept += usize::from(ids.len() > held + 1);
            }
            let same = ids[..] == run[..ids.len()];
            let pass = same && proposed > 0 && kept >= least;
            println!(
                "lookup_is_plain {} from={from} ids={} equal={same} proposed={proposed} kept={kept} (at least \
                 {least}) {}",
                case.load,
                ids.len(),
                verdict(pass)
            );
            ok &= pass;
        }
        Ok(ok)
    }

    fn open(path: &Path, load: &'static str) -> Result<(S, Case), GateError> {
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        Tier::from_env()?.check_file(path, split.iter_kv().map(|(k, _)| k))?;
        let hp = Hparams::read(&split)?;
        let all = ((hp.n_layer - hp.dense_lead) * hp.experts.n_expert) as u64;
        let (cap, kv) = match load {
            "split" => (Some(all / 2), LATENT_KV),
            _ => (None, KvPair::F16),
        };
        let ask = Ask {
            card: gate_card::room()?,
            ctx: CTX,
            place: PlanLevers {
                card_experts_cap: cap,
                ..PlanLevers::default()
            },
            host: HOST_CFG,
            residency: Residency::Off,
            kv,
            route: RouteDials::OFF,
            reseat: Some(0),
        };
        // The row entering layer 1, the middle's, and the last layer's output.
        let taps = [1, hp.n_layer / 2, hp.n_layer];
        let s = verifying::<Cut>(path, ask, &taps)?;
        let vocab = s.model().n_vocab()?;
        let slots = s.model().body(NAME)?.hybrid().slots();
        let host = (hp.dense_lead..hp.n_layer)
            .filter_map(|l| slots.row(l))
            .flatten()
            .filter(|&&at| at == HOST)
            .count() as u64;
        println!("load {load} kv={kv} experts={all} on_the_host={host}");
        let as_named = match load {
            "split" => 0 < host && host < all,
            _ => host == 0,
        };
        if !as_named {
            return Err(format!("the {load} load's experts lie elsewhere").into());
        }
        Ok((
            s,
            Case {
                load,
                vocab,
                width: taps.len() * hp.n_embd,
            },
        ))
    }

    pub(super) fn run(files: Vec<PathBuf>) -> Result<(), GateError> {
        if files.is_empty() {
            return Err("cut <a GGUF of the cut>…".into());
        }
        let mut ok = true;
        for path in &files {
            println!("file {}", path.display());
            for load in ["split", "card"] {
                let (mut s, case) = open(path, load)?;
                for (name, clause) in CLAUSES {
                    if tier::run_clause(name, Tag::SelfConsistency)? {
                        let pass = clause(&mut s, &case)?;
                        if !pass {
                            println!("clause {name} {load} FAIL");
                        }
                        ok &= pass;
                    }
                }
            }
        }
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME} cut");
        Ok(())
    }
}
