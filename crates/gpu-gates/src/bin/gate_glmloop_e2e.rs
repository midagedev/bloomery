//! The `glm_loop` one-token body end to end on the fixture cut, against the reference sets of the
//! Hugging Face forward (`refset::arch::glm_loop`, CPU f32 over the cut's stored FP8 bits).
//!
//! A set's prompt is fed one token a step, and at each position the set dumps the step's taps are
//! compared: every visit's row, each walk's damp value and committed row, every full layer's list,
//! every routed visit's picks, then the last positions' logits and the greedy ids under the
//! reference's own tokens. The experts are the card's (`card`), the host's (`host`), half of each
//! (`split`), and the card's again at a selection of 64 rows (`card-k64`), the one set whose lists cut a
//! short prompt; a second file, the cut in the released file's mix, has them on the host (`mix-host`)
//! and read through the NVMe tier for half of each layer (`mix-paged`). One prompt's last logits are
//! then compared between the loads, and the importance collector's counts with the picks the taps saw.
//!
//! What a band allows is the distance between the two arithmetics, not an error of the program: the
//! kernels quantize each projection's input to 8 bits and read the FP8 values as Q8_0 blocks, where
//! the reference multiplies the FP8 values in f32. The first file's expert types (Q5_K and Q6_K) do not
//! carry it: a file of Q8_0 experts, all of them on the host, reads the same rows (a median of 1.02e-2
//! against 1.04e-2). Each of its bands stands between the largest value that distance reads over the
//! loads and the smallest a wrong program reads in the same clause, both stated beside the value. The
//! second file's 4-bit projections and 3-bit experts read further from the reference than some wrong
//! programs read from the first's, so its bands hold the reading of its types and the first file's hold
//! the program.
//!
//! A list is a cut of a ranking, so two arithmetics part at its edge: the reference states the score
//! gap its cut fell in, and a position whose gap is under [`CLEAR_GAP`] is held to a count of moved
//! rows ([`EDGE_SWAPS`]) instead of the exact list. A gap of zero is a tie the reference itself broke
//! by order, and is not compared.

fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_glmloop_e2e", gate::run())
}

#[path = "shared/gate_card.rs"]
mod gate_card;

mod gate {
    use crate::gate_card;
    use bloomery_gpu::GpuModel;
    use bloomery_gpu::host::served::TierBody;
    use bloomery_gpu::model::StepMode;
    use bloomery_gpu_gates::imatrix_walk;
    use bloomery_gpu_gates::prompts::{GreedyRow, compare_forced};
    use bloomery_gpu_gates::rel::rel;
    use bloomery_gpu_gates::tier::{self, Tag, Tier};
    use bloomery_gpu_gates::{GateError, RefManifest, bits_equal, checks_failed, verdict};
    use bloomery_gpu_glmloop::{Body, StepTaps, collect};
    use bloomery_levers::HostCfg;
    use gguf::Split;
    use model::arch::glm_loop::place::PlanInputs;
    use model::arch::names;
    use model::placement::{ArenaFloor, PlanLevers, expert_nvme_tier_at, workstation};
    use models::{Mixer, Selector};
    use refset::arch::glm_loop::fixture::{LONG, MID, MID_K64, SHORT, TF};
    use refset::arch::glm_loop::set::GlmSet;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    const NAME: &str = "gate_glmloop_e2e";
    /// Positions of every store: `long`'s 2,300 ids fit.
    const CTX: u64 = 4096;

    /// What a load's distance from the reference may be, by clause.
    struct Bands {
        /// A visit's row and a walk's committed row, relative L2, where the model made the reference's
        /// choices.
        row: f64,
        /// The same where a pick or a list row parted.
        parted: f64,
        /// A walk's damp value, absolute: a prompt's mean, and the largest at any one position.
        beta_mean: f64,
        beta: f64,
        /// The last positions' logits, relative L2.
        logits: f64,
        /// What the reference's top-two gap may move by: under [`GAP_FLOOR`] a step the greedy clause holds
        /// keeps its first id. `None` where the load holds no greedy step.
        gap: Option<f64>,
        /// The picks of a routed row that may part, of the eight.
        picks: usize,
    }

    /// The cut's widest file. Beside each value: the largest the program reads over its loads, then the
    /// smallest a wrong program reads where the clause is what catches it (the ring's rows dropped from
    /// the second walk's list, the two banks' shared positions counted once, gate 0 on both walks, the
    /// shared layers on a list of their own, the picks' weights not renormalized).
    const WIDE: Bands = Bands {
        // 2.31e-2; 5.23e-2 (the banks counted once).
        row: 3.0e-2,
        // 6.38e-2; 1.28e-1 (gate 0 twice).
        parted: 1.0e-1,
        // 5.7e-4; 1.42e-3 (no renormalization).
        beta_mean: 1.0e-3,
        // 3.41e-2, one position of the 64-row load; 5.93e-2 (no renormalization).
        beta: 5.0e-2,
        // 3.07e-2; 5.87e-2 (the banks counted once).
        logits: 4.0e-2,
        gap: Some(GAP_FLOOR as f64),
        // 1; 3 (the shared layers' own list).
        picks: 2,
    };

    /// The cut in the released mix, whose Q4_K projections and Q3_K experts carry the distance: what it
    /// holds is that every type of that mix is read as what it is, and that the experts a layer pages
    /// are the ones it picked.
    const MIX: Bands = Bands {
        row: 1.8e-1,
        parted: 3.5e-1,
        beta_mean: 5.0e-3,
        beta: 5.0e-2,
        logits: 3.2e-1,
        // The mix moves a gap by up to 9.6e-1, past every margin the greedy clause reads.
        gap: None,
        picks: 4,
    };

    /// The host's and the split load's last logits against the card's, relative L2: 9.65e-4; 1.97e-2 (one
    /// layer's host sum left out).
    const LEGS_BAND: f64 = 4.0e-3;
    /// The reference margin a greedy step is held to its id at, over twice what the two arithmetics
    /// move a top-two gap by (1.19e-1). The set's 16 margins are 0.267 and over, so each is held.
    const GAP_FLOOR: f32 = 2.5e-1;
    /// The score gap of a cut both arithmetics place alike: twice the largest gap a list row crossed,
    /// 4.17e-2.
    const CLEAR_GAP: f32 = 1.0e-1;
    /// The rows of a list a cut in a smaller gap may move: 5; 7 (the shared layers on a list of their own).
    const EDGE_SWAPS: usize = 6;
    /// A collected sum against the same squares in f64: `prompt` f32 additions' rounding.
    const SUM_BAND: f64 = 1.0e-4;

    /// The block matrices whose input's f32 row the step does not hold, or which stay Q8_0
    /// (`bloomery_gpu_glmloop::collect`).
    const UNFED: [&str; 4] = [
        "attn_k_b.weight",
        "attn_v_b.weight",
        "ffn_down.weight",
        "ffn_down_shexp.weight",
    ];

    /// The experts a layer keeps on the host under [`Experts::Paged`], of 256.
    const PAGED_KEEP: u64 = 128;

    /// The experts a layer routes over.
    const N_EXPERT: usize = 256;

    /// The greedy steps [`graph_is_eager`] takes after the prompt.
    const GRAPH_STEPS: usize = 8;
    /// The ids [`cut_keeps_the_ring`] cuts and feeds again.
    const CUT: usize = 24;

    /// The reference clauses a set has: rows, damp values, lists, picks, logits; `short` adds its
    /// greedy ids.
    const SET_CLAUSES: usize = 5;

    const HOST_CFG: HostCfg = HostCfg {
        populate: false,
        lock: false,
        card_dontneed: false,
        r8: false,
        route_trace: false,
    };

    /// Where a load's routed experts lie.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Experts {
        /// All on the card.
        Card,
        /// All on the host.
        Host,
        /// Half on each, so a routed row's sum is the two legs'.
        Split,
        /// The first [`PAGED_KEEP`] of each layer on the host, the rest read from the file through the
        /// NVMe tier's arena.
        Paged,
    }

    /// A load: its name, which of the two files it opens, where its experts lie, the selection its
    /// indexers make, and the sets it runs.
    struct Load {
        name: &'static str,
        released_mix: bool,
        experts: Experts,
        top_k: Option<usize>,
        sets: &'static [&'static str],
    }

    /// The last load is the one the importance collector walks, attached for the rest of the process.
    const LOADS: [Load; 6] = [
        Load {
            name: "card",
            released_mix: false,
            experts: Experts::Card,
            top_k: None,
            sets: &[SHORT, MID, LONG],
        },
        Load {
            name: "host",
            released_mix: false,
            experts: Experts::Host,
            top_k: None,
            sets: &[SHORT, MID],
        },
        Load {
            name: "split",
            released_mix: false,
            experts: Experts::Split,
            top_k: None,
            sets: &[SHORT, MID],
        },
        Load {
            name: "card-k64",
            released_mix: false,
            experts: Experts::Card,
            top_k: Some(64),
            sets: &[MID_K64],
        },
        Load {
            name: "mix-host",
            released_mix: true,
            experts: Experts::Host,
            top_k: None,
            sets: &[SHORT],
        },
        Load {
            name: "mix-paged",
            released_mix: true,
            experts: Experts::Paged,
            top_k: None,
            sets: &[SHORT, MID],
        },
    ];

    /// What a set's prompt read of the model: the taps at each dumped position, the damp values at
    /// every position, and the logits of the last ones.
    struct Read {
        taps: Vec<StepTaps>,
        betas: Vec<Vec<f32>>,
        logits: Vec<f32>,
        last: u32,
    }

    /// The largest value of a clause and where it was read.
    #[derive(Default)]
    struct Worst {
        value: f64,
        at: String,
    }

    impl Worst {
        /// A value that is no number is the largest.
        fn add(&mut self, value: f64, at: impl FnOnce() -> String) {
            if self.at.is_empty() || value.is_nan() || value > self.value {
                self.value = value;
                self.at = at();
            }
        }

        fn within(&self, band: f64) -> bool {
            !self.at.is_empty() && self.value <= band
        }
    }

    /// The cut's two GGUFs, the gate's two arguments: the widest types, then the released mix.
    fn gguf_paths() -> Result<[PathBuf; 2], GateError> {
        let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
        args.try_into().map_err(|_| {
            format!("{NAME} takes two arguments, the cut's GGUF and its GGUF in the released mix")
                .into()
        })
    }

    /// `inputs`' indexers at a selection of `k` rows, the description and the keys alike.
    fn select(inputs: &mut PlanInputs, k: usize) -> Result<(), GateError> {
        inputs.hp.indexer_top_k = k;
        for layer in &mut inputs.spec.layers {
            let Mixer::Latent(latent) = &mut layer.mixer else {
                return Err(format!("{NAME}: a layer with no latent attention").into());
            };
            let Some(Selector::StreamTopK { k: held, .. }) = &mut latent.select else {
                return Err(format!("{NAME}: a layer with no selection").into());
            };
            *held = u32::try_from(k)?;
        }
        Ok(())
    }

    fn open(path: &Path, load: &Load) -> Result<GpuModel<Body>, GateError> {
        let split = Split::open(path).map_err(|e| format!("{NAME}: {}: {e}", path.display()))?;
        Tier::from_env()?.check_file(path, split.iter_kv().map(|(k, _)| k))?;
        let mut inputs = PlanInputs::read(&split)?;
        if let Some(k) = load.top_k {
            select(&mut inputs, k)?;
        }
        let routed = runtime::layer::hosted(&inputs.spec.layers).map_err(|e| e.to_string())?;
        let all = inputs.hp.n_expert as u64;
        let cap = match load.experts {
            Experts::Card => None,
            Experts::Host | Experts::Paged => Some(0),
            Experts::Split => Some(routed.len() as u64 * all / 2),
        };
        let levers = PlanLevers {
            card_experts_cap: cap,
            ..PlanLevers::default()
        };
        let machine = workstation::plan_on(gate_card::room()?, inputs.spec.layers.len());
        let mut plan = inputs.plan(&machine, CTX, &levers)?;
        if load.experts == Experts::Paged {
            let room = inputs.room.0;
            let slots = ArenaFloor::of(&plan)?.slots;
            expert_nvme_tier_at(&mut plan, room, (PAGED_KEEP, slots))?;
        }
        let on_card: Vec<u64> = routed
            .map(|l| plan.n_l.get(l).copied().unwrap_or(0))
            .collect();
        let as_named = match load.experts {
            Experts::Card => on_card.iter().all(|&n| n == all),
            Experts::Host | Experts::Paged => on_card.iter().all(|&n| n == 0),
            Experts::Split => on_card.iter().all(|&n| 0 < n && n < all),
        };
        let as_named =
            as_named && (plan.host.nvme_expert_bytes > 0) == (load.experts == Experts::Paged);
        println!(
            "opens load={} experts={:?} on_card={on_card:?} of {all} paged_bytes={} {}",
            load.name,
            load.experts,
            plan.host.nvme_expert_bytes,
            verdict(as_named)
        );
        if !as_named {
            return Err(checks_failed());
        }
        let mut m = Body::open_placed(split, &plan, &inputs, 0, HOST_CFG)?;
        Body::arm_taps(&mut m, true)?;
        Ok(m)
    }

    /// `s`'s prompt from position 0, a token a step.
    fn read(m: &mut GpuModel<Body>, s: &GlmSet<'_>) -> Result<Read, GateError> {
        m.reset()?;
        let from = s.tokens.len() - s.result_output()?.len() / s.vocab;
        let mut out = Read {
            taps: Vec::new(),
            betas: vec![Vec::new(); s.regions.cycles],
            logits: Vec::new(),
            last: 0,
        };
        for (p, id) in s.tokens.iter().enumerate() {
            out.last = m.step(&[*id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            for (walk, beta) in body.step_betas(gpu)?.into_iter().enumerate() {
                out.betas[walk].push(beta);
            }
            if s.positions.contains(&p) {
                out.taps.push(body.step_taps(gpu)?);
            }
            if p >= from {
                out.logits.extend(m.logits()?);
            }
        }
        Ok(out)
    }

    /// The members of `a` that `b` lacks; both ascending.
    fn missing(a: &[u32], b: &[u32]) -> usize {
        a.iter().filter(|v| b.binary_search(v).is_err()).count()
    }

    /// Per dumped position and visit, whether the model made every choice the reference made there up
    /// to that visit: each routed visit's picks and each full layer's list.
    fn alike(s: &GlmSet<'_>, r: &Read) -> Result<Vec<Vec<bool>>, GateError> {
        let mut out = vec![vec![true; s.regions.slots()]; s.positions.len()];
        for slot in 0..s.regions.slots() {
            let picks = if s.moe_slots.contains(&slot) {
                Some(s.moe(slot)?.0)
            } else {
                None
            };
            let lists = if s.full_slots.contains(&slot) {
                Some(s.top_k(slot)?)
            } else {
                None
            };
            for (i, (row, taps)) in out.iter_mut().zip(&r.taps).enumerate() {
                let before = slot == 0 || row[slot - 1];
                let k = s.experts_per_token;
                let picked = picks
                    .as_ref()
                    .is_none_or(|ids| ids[i * k..][..k] == taps.picks[slot]);
                let listed = lists
                    .as_ref()
                    .is_none_or(|l| taps.lists[slot].as_ref() == Some(&l[i]));
                row[slot] = before && picked && listed;
            }
        }
        Ok(out)
    }

    /// Every visit's row and each walk's committed row at the dumped positions.
    fn rows(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let alike = alike(s, r)?;
        let (mut same, mut parted, mut slots) = (Vec::new(), Worst::default(), Vec::new());
        let mut worst = Worst::default();
        let mut hold =
            |name: String, slot: usize, theirs: Vec<f32>, ours: &dyn Fn(&StepTaps) -> Vec<f32>| {
                let mut own = Worst::default();
                for (i, (want, taps)) in theirs.chunks(s.hidden).zip(&r.taps).enumerate() {
                    let (e, p) = (rel(&ours(taps), want), s.positions[i]);
                    own.add(e, || format!("p{p}"));
                    let at = || format!("{name} p{p}");
                    if alike[i][slot] {
                        same.push(e);
                        worst.add(e, at);
                    } else {
                        parted.add(e, at);
                    }
                }
                slots.push(format!("{name}={:.2e}@{}", own.value, own.at));
            };
        for slot in 0..s.regions.slots() {
            hold(format!("l_out-{slot}"), slot, s.l_out(slot)?, &|t| {
                t.outs[slot].clone()
            });
        }
        for walk in 0..s.regions.cycles {
            let last = s.regions.prelude + (walk + 1) * s.regions.body - 1;
            hold(
                format!("loop_exit-{walk}"),
                last,
                s.loop_exit(walk)?,
                &|t| t.exits[walk].clone(),
            );
        }
        same.sort_by(f64::total_cmp);
        let median = same.get(same.len() / 2).copied().unwrap_or(f64::NAN);
        let pass = worst.within(bands.row) && (parted.at.is_empty() || parted.within(bands.parted));
        println!("rows {tag} {}", slots.join(" "));
        println!(
            "rows {tag} alike={} median={median:.3e} worst={:.3e} at {} band={:.1e}; parted \
             worst={:.3e} at {} band={:.1e} {}",
            same.len(),
            worst.value,
            worst.at,
            bands.row,
            parted.value,
            parted.at,
            bands.parted,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Each walk's damp value at every position: the largest distance, and the mean one, which a
    /// position whose choices parted does not carry.
    fn betas(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let (mut worst, mut means, mut pass) = (Worst::default(), Vec::new(), true);
        for (walk, ours) in r.betas.iter().enumerate() {
            let theirs = s.loop_beta(walk)?;
            let mut sum = 0.0;
            for (p, (a, b)) in ours.iter().zip(&theirs).enumerate() {
                let e = f64::from((a - b).abs());
                sum += e;
                worst.add(e, || format!("walk {walk} p{p}"));
            }
            let mean = sum / theirs.len() as f64;
            pass &= ours.len() == theirs.len() && mean <= bands.beta_mean;
            means.push(format!("{mean:.2e}"));
        }
        pass &= worst.within(bands.beta);
        println!(
            "loop_beta {tag} mean={means:?} band={:.1e} worst={:.3e} at {} band={:.1e} {}",
            bands.beta_mean,
            worst.value,
            worst.at,
            bands.beta,
            verdict(pass)
        );
        Ok(pass)
    }

    /// Every full layer's list at the dumped positions: the reference's exactly where nothing was
    /// left out or its cut fell in a clear gap.
    fn lists(tag: &str, s: &GlmSet<'_>, r: &Read, _bands: &Bands) -> Result<bool, GateError> {
        let (mut exact, mut wrong, mut edges, mut ties) = (0, Vec::new(), Vec::new(), 0);
        let mut cut = 0;
        for &slot in &s.full_slots {
            let (theirs, gaps) = (s.top_k(slot)?, s.margin(slot)?);
            for (((want, gap), taps), p) in theirs.iter().zip(gaps).zip(&r.taps).zip(&s.positions) {
                let ours = taps.lists[slot]
                    .as_ref()
                    .ok_or_else(|| format!("{NAME}: visit {slot} ran no indexer"))?;
                let moved = missing(want, ours).max(missing(ours, want));
                if gap == 0.0 {
                    ties += 1;
                } else if gap < 0.0 || gap >= CLEAR_GAP {
                    exact += 1;
                    cut += usize::from(gap > 0.0);
                    if moved > 0 {
                        wrong.push(format!("l{slot} p{p} gap {gap:.2e}: {moved} rows"));
                    }
                } else {
                    edges.push((moved, gap, slot, *p));
                }
            }
        }
        edges.sort_by_key(|e| std::cmp::Reverse(e.0));
        let moved = edges.first().map_or(0, |e| e.0);
        // A set with a position past the selection holds a real cut to the exact list, or says nothing of it.
        let cuts = s.positions.iter().any(|&p| p >= s.index_topk);
        let pass = wrong.is_empty()
            && exact + edges.len() > 0
            && (cut > 0 || !cuts)
            && moved <= EDGE_SWAPS;
        println!(
            "lists {tag} exact={}/{exact} (cut in a clear gap {cut}) edges={} most_moved={moved} (cap {EDGE_SWAPS}) ties={ties} \
             clear_gap={CLEAR_GAP:.1e} {}",
            exact - wrong.len(),
            edges.len(),
            verdict(pass)
        );
        for w in wrong.iter().take(6) {
            println!("lists {tag} not the reference's: {w}");
        }
        for (moved, gap, slot, p) in edges.iter().filter(|e| e.0 > 0).take(6) {
            println!("lists {tag} edge l{slot} p{p} gap {gap:.2e}: {moved} rows");
        }
        Ok(pass)
    }

    /// Every routed visit's picks at the dumped positions, as sets.
    fn picks(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let (mut rows, mut parted, mut worst) = (0, 0, Worst::default());
        for &slot in &s.moe_slots {
            let (ids, _) = s.moe(slot)?;
            for ((want, taps), p) in ids
                .chunks(s.experts_per_token)
                .zip(&r.taps)
                .zip(&s.positions)
            {
                let moved = missing(want, &taps.picks[slot]);
                rows += 1;
                parted += usize::from(moved > 0);
                worst.add(moved as f64, || format!("slot {slot} p{p}"));
            }
        }
        let pass = worst.within(bands.picks as f64);
        println!(
            "picks {tag} rows={rows} parted={parted} most={} at {} cap={} {}",
            worst.value,
            worst.at,
            bands.picks,
            verdict(pass)
        );
        Ok(pass)
    }

    /// The last positions' logits, and how far they move the reference's top-two gap: what a greedy
    /// step may turn on.
    fn logits(tag: &str, s: &GlmSet<'_>, r: &Read, bands: &Bands) -> Result<bool, GateError> {
        let theirs = s.result_output()?;
        let (mut worst, mut shift) = (Worst::default(), Worst::default());
        for (i, (want, ours)) in theirs
            .chunks(s.vocab)
            .zip(r.logits.chunks(s.vocab))
            .enumerate()
        {
            worst.add(rel(ours, want), || format!("row {i}"));
            let mut ids: Vec<usize> = (0..want.len()).collect();
            ids.sort_by(|&a, &b| want[b].total_cmp(&want[a]));
            let gap = |v: &[f32]| f64::from(v[ids[0]] - v[ids[1]]);
            shift.add((gap(ours) - gap(want)).abs(), || format!("row {i}"));
        }
        let pass = r.logits.len() == theirs.len()
            && worst.within(bands.logits)
            && bands.gap.is_none_or(|gap| shift.within(gap));
        println!(
            "logits {tag} worst={:.3e} at {} band={:.1e}; top-two gap moved {:.3e} at {} \
             band={:.1e} {}",
            worst.value,
            worst.at,
            bands.logits,
            shift.value,
            shift.at,
            bands.gap.unwrap_or(f64::INFINITY),
            verdict(pass)
        );
        Ok(pass)
    }

    /// The greedy ids, each step fed the reference's token before it. A step whose reference margin is
    /// over [`GAP_FLOOR`] is the reference's id, and the set must hold such a step.
    fn greedy(
        tag: &str,
        m: &mut GpuModel<Body>,
        s: &GlmSet<'_>,
        last: u32,
    ) -> Result<bool, GateError> {
        let table = s.greedy()?;
        let mut ours = vec![last];
        for id in &table.ids[..table.ids.len() - 1] {
            ours.push(m.step(&[*id])?);
        }
        let clear = table.margins.iter().filter(|m| **m >= GAP_FLOOR).count();
        let row = GreedyRow {
            id: 0,
            n_tokens: s.tokens.len(),
            argmax: table.ids[0],
            top5: Vec::new(),
            gen_ids: table.ids,
            gen_margins: table.margins,
        };
        let theirs = row.gen_ids.clone();
        let report = compare_forced(&[ours.clone()], &[row], GAP_FLOOR);
        let pass = report.disagree_ge_floor == 0 && report.positions == theirs.len() && clear > 0;
        println!(
            "greedy {tag} ours={ours:?} reference={theirs:?} disagree={} of {}, {} of the {clear} at a \
             margin over {GAP_FLOOR} {}",
            report.disagree.len(),
            report.positions,
            report.disagree_ge_floor,
            verdict(pass)
        );
        Ok(pass)
    }

    /// The captured chain's ids and logits are the eager chain's, bit for bit, each from a reset.
    fn graph_is_eager(
        tag: &str,
        m: &mut GpuModel<Body>,
        prompt: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause("graph_is_eager", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let held = m.mode();
        let mut run = |mode: StepMode| -> Result<(Vec<u32>, Vec<f32>), GateError> {
            m.set_mode(mode);
            m.reset()?;
            let mut ids = vec![m.step(prompt)?];
            for i in 0..GRAPH_STEPS {
                ids.push(m.step(&[ids[i]])?);
            }
            Ok((ids, m.logits()?))
        };
        let (graph, eager) = (run(StepMode::Graph)?, run(StepMode::Eager)?);
        m.set_mode(held);
        let pass = graph.0 == eager.0 && bits_equal(&graph.1, &eager.1);
        println!(
            "graph_is_eager {tag} graph={:?} eager={:?} {}",
            graph.0,
            eager.0,
            verdict(pass)
        );
        Ok(pass)
    }

    /// One program wherever its experts lie: the wide file's last logits agree between the card, the
    /// host and the split of both to the two legs' own rounding, and the released mix's are the same
    /// bits whether the host holds an expert or reads it through the NVMe tier.
    fn legs_agree(shorts: &[(&str, Vec<f32>)]) -> Result<bool, GateError> {
        if !tier::run_clause("legs_agree", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let of = |name: &str| {
            shorts
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, v)| v.as_slice())
                .ok_or_else(|| GateError::from(format!("{NAME}: no load {name} ran {SHORT}")))
        };
        let card = of("card")?;
        let (host, split) = (rel(of("host")?, card), rel(of("split")?, card));
        let paged = bits_equal(of("mix-paged")?, of("mix-host")?);
        let pass = host <= LEGS_BAND && split <= LEGS_BAND && paged;
        println!(
            "legs_agree host={host:.3e} split={split:.3e} of the card's, band={LEGS_BAND:.1e}; \
             paged_is_host={paged} {}",
            verdict(pass)
        );
        Ok(pass)
    }

    /// The block matrices of the file at `path` the collector feeds: all of the trunk's but [`UNFED`].
    fn fed_names(path: &Path, layers: usize) -> Result<BTreeSet<String>, GateError> {
        let split = Split::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let fed = |t: &gguf::TensorInfo| {
            let block = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.'));
            let trunk = block.is_some_and(|(l, stem)| {
                l.parse::<usize>().is_ok_and(|l| l < layers) && !UNFED.contains(&stem)
            });
            trunk && t.dims.get(1).is_some_and(|&rows| rows > 1)
        };
        let names = split.iter_tensors().filter(|(_, t)| fed(t));
        Ok(names.map(|(_, t)| t.name.clone()).collect())
    }

    /// The importance collector over `prompt` on the load of `path`: its file names the weights
    /// [`fed_names`] lists, each dense weight counts a row and each expert its picks at every visit of its
    /// layer, so a looped layer's two visits are one entry, and the last layer's gate sums are the squares of
    /// the rows it was handed.
    fn collector_counts_each_visit(
        m: &mut GpuModel<Body>,
        path: &Path,
        prompt: &[u32],
    ) -> Result<bool, GateError> {
        if !tier::run_clause("collector_counts_each_visit", Tag::SelfConsistency)? {
            return Ok(true);
        }
        let collector = collect::attach(m)?;
        m.reset()?;
        let visits = m.body(NAME)?.visits().to_vec();
        let layers = m.layers().len();
        let last = layers - 1;
        let mut picks = vec![vec![0u32; N_EXPERT]; layers];
        let mut sums: Vec<f64> = Vec::new();
        for id in prompt {
            m.step(&[*id])?;
            let (gpu, _, body) = m.body_parts(NAME)?;
            let taps = body.step_taps(gpu)?;
            for (v, ids) in visits.iter().zip(&taps.picks) {
                for e in ids {
                    picks[v.layer as usize][*e as usize] += 1;
                }
            }
            let row = body
                .hybrid()
                .boundary()
                .normed()
                .to_host_vec(gpu.stream())?;
            sums.resize(N_EXPERT * row.len(), 0.0);
            for e in taps.picks.last().into_iter().flatten() {
                for (acc, x) in sums[*e as usize * row.len()..].iter_mut().zip(&row) {
                    *acc += f64::from(*x) * f64::from(*x);
                }
            }
        }
        let dir = std::env::temp_dir().join(format!("{NAME}.{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let out = dir.join("imatrix.gguf");
        collector.write(&out, (prompt.len() as u32, 1), SHORT)?;
        let (_, entries) = imatrix_walk::read(&out)?;
        std::fs::remove_dir_all(&dir)?;

        let named: BTreeSet<String> = entries.iter().map(|e| e.0.clone()).collect();
        let fed = fed_names(path, layers)?;
        let unlike: Vec<&String> = named.symmetric_difference(&fed).collect();
        let mut wrong = Vec::new();
        for (name, _, n_mat, _, counts) in &entries {
            let layer = name.strip_prefix("blk.").and_then(|r| r.split('.').next());
            let l: usize = layer
                .ok_or_else(|| format!("{name}: no layer's"))?
                .parse()?;
            let walks = visits.iter().filter(|v| v.layer as usize == l).count();
            // The indexer runs on a layer's first visit alone.
            let rows = if name.contains(".indexer.") { 1 } else { walks };
            let as_picked = if *n_mat == 1 {
                f64::from(counts[0]) == (rows * prompt.len()) as f64
            } else {
                let picks = &picks[l];
                counts.len() == picks.len()
                    && counts
                        .iter()
                        .zip(picks)
                        .all(|(c, p)| f64::from(*c) == f64::from(*p))
            };
            if !as_picked {
                wrong.push(name.clone());
            }
        }
        let gate = &names::routed_stacks(last)[0];
        let held = entries.iter().find(|e| e.0 == *gate);
        let off = held.map_or(f64::INFINITY, |(_, _, _, held, _)| {
            held.iter()
                .zip(&sums)
                .map(|(a, b)| (f64::from(*a) - b).abs() / b.max(1e-12))
                .fold(0.0, f64::max)
        });
        let pass = unlike.is_empty() && wrong.is_empty() && off <= SUM_BAND;
        println!(
            "collector_counts_each_visit entries={} of the file's {} unlike={unlike:?} miscounted={wrong:?} \
             last gate's sums off by {off:.2e} (band {SUM_BAND:.0e}) {}",
            named.len(),
            fed.len(),
            verdict(pass)
        );
        Ok(pass)
    }

    /// A model cut back by [`CUT`] positions and fed the same ids again reads the logits it read
    /// before, and a cut past what the ring keeps is refused.
    fn cut_keeps_the_ring(m: &mut GpuModel<Body>, prompt: &[u32]) -> Result<bool, GateError> {
        if !tier::run_clause("cut_keeps_the_ring", Tag::SelfConsistency)? {
            return Ok(true);
        }
        m.reset()?;
        m.step(prompt)?;
        let (want, end) = (m.logits()?, m.pos());
        let at = end - CUT as u32;
        let keeps = m.body(NAME)?.keepable(end, at);
        m.rollback(at)?;
        m.step(&prompt[at as usize..])?;
        let same = bits_equal(&want, &m.logits()?);
        let deep = m.body(NAME)?.keepable(end, 1);
        let refused = m.rollback(1).is_err();
        let pass = keeps == at && same && deep == 0 && refused;
        println!(
            "cut_keeps_the_ring end={end} at={at} keepable={keeps} same_bits={same} to_1={deep} \
             refused={refused} {}",
            verdict(pass)
        );
        m.reset()?;
        Ok(pass)
    }

    pub(super) fn run() -> Result<(), GateError> {
        if Tier::from_env()? != Tier::Fixture {
            return Err(format!("{NAME} runs on the fixture tier: its sets are the cut's").into());
        }
        let [cut, mix] = gguf_paths()?;
        let mut ok = true;
        let mut declared = 0;
        let mut shorts: Vec<(&str, Vec<f32>)> = Vec::new();
        for (i, load) in LOADS.iter().enumerate() {
            let (path, bands) = if load.released_mix {
                (&mix, &MIX)
            } else {
                (&cut, &WIDE)
            };
            let mut m = open(path, load)?;
            for name in load.sets {
                let man = RefManifest::open(&tier::fixture_set("reference", &TF, name)?, &TF)?;
                let s = GlmSet::read(&man)?;
                let tag = format!("load={} set={name}", load.name);
                let r = read(&mut m, &s)?;
                for check in [rows, betas, lists, picks, logits] {
                    if tier::run_clause("reference", Tag::FixtureOracle)? {
                        ok &= check(&tag, &s, &r, bands)?;
                    }
                }
                declared += SET_CLAUSES;
                if *name == SHORT {
                    // The released mix moves the top-two gap past the margins the reference decides by.
                    if !load.released_mix {
                        if tier::run_clause("greedy", Tag::FixtureOracle)? {
                            ok &= greedy(&tag, &mut m, &s, r.last)?;
                        }
                        declared += 1;
                    }
                    ok &= graph_is_eager(&tag, &mut m, s.tokens)?;
                    shorts.push((load.name, r.logits));
                }
                if *name == LONG {
                    ok &= cut_keeps_the_ring(&mut m, s.tokens)?;
                }
                if i + 1 == LOADS.len() && *name == SHORT {
                    ok &= collector_counts_each_visit(&mut m, path, s.tokens)?;
                }
            }
        }
        ok &= legs_agree(&shorts)?;
        tier::expect_fixture_oracle(NAME, declared)?;
        println!("{}", tier::tally_line());
        if !ok {
            return Err(checks_failed());
        }
        println!("PASSED: {NAME}");
        Ok(())
    }
}
