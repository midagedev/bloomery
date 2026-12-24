//! GPU gate for the whole Mistral 5 model on one card (`crates/gpu-mistral5`, [`Body`]) against the reference's taps of the cut
//! fixture (`/models/fixtures/mistral5-cut`, `M-M-M*E`: three GDP mixers, two dense blocks, one DSA attention mixer, one latent
//! MoE block with all 512 experts), frozen as the refset family `taps-mistral5` (set `ref_mistral5_fit_cut`). No live tree is read.
//!
//! The folder opens through the front door (`model_hf::folder::open_untokenized`) and loads whole on the card ([`Body::open`]):
//! the card's activation path is f32 (no MXFP8 activation rounding, the faster one), the residual streams bf16 as the reference's.
//! Each prompt (p8, p64, p300) runs its prompt pass as passes of [`CAP`] rows (p300 crosses two pass boundaries, so the state
//! carries between calls) and four decode steps feeding the reference's ids, in three arms:
//!
//! - `free`: the card's own router picks. Compared as the host forward's gate compares (`crates/model-hf/tests/mistral5_host.rs`):
//!   the streams after every sublayer at the last position, what each sublayer wrote, the final hidden row, the logits (cosine,
//!   max |delta|, top-1 where the reference's gap allows, top-20 overlap), and the router rows whose reference margin is above
//!   the noise: equal pick sets, the weights of equal rows. The pick agreement rate of every row is printed as information.
//! - `forced`: the reference's picks and weights written over the card's after each `E` front (teacher-forced), so the `E`
//!   update is the experts' arithmetic alone.
//! - `graph`: the prompt as the serving path runs it (no probe) and the steps by the captured graph: its logits bit for bit the
//!   free arm's.
//!
//! Then `step_is_pass`: a prompt of at most [`GEMV_COLS`] ids as one pass and as single steps, bit for bit (the same kernels at
//! every row count up to eight); past eight the dense sites run the wide GEMM, whose sums round apart from the gemv's, bounded by
//! the logit band. The whole model's taps with activation quantization off (`ref_mistral5_fit_acts_off`, sublayers 0..6, which
//! the cut reproduces bit for bit) measure how much of the distance is the activation path.
//!
//! Drafts: p64's greedy walk of 32 ids as verifies of 2, 4 and 8 rows ([`Body::verify`], the whole-card pass), each taken back
//! to the rows it earned, against the walk as steps: the ids equal and the step after them bit for bit
//! (`mistral5_taps::drafted_clauses`, the same clauses as the real tier's).
//!
//! Refusals: a [`Body::prompt`] past the context and a [`Body::verify`] at its end are refused by name before any launch, and the
//! model then stands where it did (`refusal_clauses`): the position unmoved and the next step bit for bit the step of a run that
//! never saw the refusal (`Body::poison_if_staged`; a refusal used to poison the position and end every later call until a reset).
//!
//! Three arms, each a load of its own with every clause above, in the same bands but for the six-bit arm's own logit cosine
//! (`SIX_BANDS`). The first holds the delta-product matrices fitted to MXFP8 (`model_hf::arch::mistral5`), against taps whose
//! reference multiplies by the values it rounded itself (`ref_mistral5_fit_*`). `fit_values` holds the two roundings together bit for bit: the digest of
//! every fitted matrix's values, 21 of them. The second, its clauses named `six_…`, is the load a user gets where the card's
//! decode reads six-bit words: every dense matrix of a step and the head fitted to MXFP6, against `ref_mistral5_fit6_*`,
//! whose digests hold them all. The third, `stored_…`, keeps the folder's BF16 words
//! (`model_hf::arch::mistral5::Stored`) against the taps over them (`ref_mistral5_cut` and its variants).
//!
//! FAIL-first: the reference with one defect each (`ref_mistral5_fit_mut_*`, `ref_mistral5_mut_*`: one Householder step, the
//! MXFP4 nibbles swapped, no retention, the shortcut read after the mixer) must turn a clause red, and so must a dropped state
//! carry between calls (the GDP state zeroed between the prompt pass and the first step) and a draft's take-back that leaves the
//! GDP state where the verify left it. One block under a scale one power too high in the reference (`ref_mistral5_fit_mut_scale`,
//! `ref_mistral5_fit6_mut_scale`) must turn `fit_values` red for that matrix alone.
//!
//! The argument `flash` runs another gate in the place of these arms: the Flash's shapes on a cut of its folder against the host
//! forward (`shared/mistral5_flash.rs`; `just gate-gpu-mistral5-flash`).

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_taps.rs"]
mod mistral5_taps;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_fit.rs"]
mod mistral5_fit;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_drafts.rs"]
mod mistral5_drafts;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_mtp.rs"]
mod mistral5_mtp;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/gate_card.rs"]
mod gate_card;

#[cfg(all(feature = "mistral5", feature = "hf"))]
#[path = "shared/mistral5_flash.rs"]
mod mistral5_flash;

#[cfg(all(feature = "mistral5", feature = "hf"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with(gate::NAME, gate::run())
}

#[cfg(not(all(feature = "mistral5", feature = "hf")))]
fn main() {
    eprintln!("gate_mistral5_body needs the mistral5 and hf features");
    std::process::exit(2);
}

#[cfg(all(feature = "mistral5", feature = "hf"))]
mod gate {
    use bloomery_gpu::folder::Folder;
    use bloomery_gpu::{Gpu, GpuError, GpuModel, Window, WindowMut, to_host};
    use bloomery_gpu_gates::{GateError, checks_failed};
    use bloomery_gpu_mistral5::block::Program;
    use bloomery_gpu_mistral5::body::{Body, Probe, Update};
    use bloomery_gpu_mistral5::lin::GEMV_COLS;
    use bloomery_gpu_mistral5::moe::{N_EXPERT, N_USED};
    use model::arch::mistral5::hparams::Hparams;
    use model_hf::arch::mistral5::{Checkpoint, Stored};
    use model_hf::folder::{self, Ask, OpenedHeader};
    use refset::arch::mistral5::{self as taps, Prompt, TapSet};
    use refset::family::Family;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::time::Instant;

    use super::mistral5_fit::unlike_fits;
    use super::mistral5_taps::{
        Checks, bits, cosine, drafted_clauses, max_abs, pick_weights, rel, top20,
    };

    pub const NAME: &str = "gate_mistral5_body";

    /// Positions the state holds: p300 and its four steps.
    pub const CTX: usize = 320;
    /// Rows a pass takes: p300 runs as 128 + 128 + 44.
    pub const CAP: usize = 128;
    const DIM: usize = 3072;
    pub const STREAMS: usize = 3;
    /// The cut's sublayers (`M-M-M*E`).
    const SUBLAYERS: usize = 7;
    /// The cut as [`walk`] takes it.
    const CUT: (usize, usize) = (DIM, SUBLAYERS);
    /// The greedy ids a drafted walk is judged on (the prompt's argmax first).
    const DRAFT_IDS: usize = 32;
    /// The drafts a window carries in the drafted walks: verifies of 2, 4 and 8 rows (the most [`Body::verify`] takes).
    const DRAFT_KS: [usize; 3] = [1, 3, 7];

    /// The bands, the host forward's gate's definitions (`mistral5_host.rs` `Bands`), each 1.5 times the card's measured
    /// maximum over p8, p64 and p300, every pass and every sublayer (the gate prints the maxima by class). They sit inside the
    /// oracle's own variant spread (activation quantization off against on, cut and real: residual `l2` 0.202, update 0.283,
    /// logit max |delta| 0.997, cosine 0.99764) and far below every defect the gate turns red (residual `l2` 0.29..0.81, `E`
    /// update `l2` 0.73..1.18). The criteria `top1_gap`, `top20_min` and `router_margin` are the host gate's, not maxima.
    /// PIN(2026-12-18): measured on the RTX 5090 (sm_120a), the card's f32 activation path against `ref_mistral5_cut` (acts
    /// on): resid 2.719e-2, E update 1.227e-1 (free) and 5.812e-2 (forced), other updates 8.899e-2, hidden 2.324e-2, 1 - cosine
    /// 5.036e-4, logit max |delta| 1.814e-1, route weights 2.174e-2. The card's distance to the taps is the host forward's
    /// (resid 2.70e-2, E update 1.23e-1): the reference's MXFP8 activation rounding, which the card does not do (against the
    /// acts-off taps the same card is at resid 3.6e-3, [`ACTS_OFF_RESID`]).
    struct Bands {
        resid_l2: f64,
        update_moe_l2: f64,
        update_other_l2: f64,
        hidden_l2: f64,
        cosine_min: f64,
        logit_max_abs: f64,
        top1_gap: f64,
        top20_min: usize,
        router_margin: f32,
        weight_max_abs: f64,
        /// The `E` update with the reference's routes forced: the experts' arithmetic alone (f32 against the reference's MXFP8
        /// activations).
        forced_moe_l2: f64,
    }

    /// The prompt as single steps against one pass, past the gemv's columns (the dense sites run the wide GEMM, whose sums
    /// round apart from the gemv's): logit max |delta|.
    /// PIN(2026-12-18): 1.5 times the measured 1.866e-2 (p64, RTX 5090).
    const STEP_VS_PASS: f64 = 0.028;

    /// The residual `l2` of p8's prompt pass against the whole model's acts-off taps (sublayers 0..6, routes forced): the card's
    /// arithmetic with the activation rounding out of the comparison.
    /// PIN(2026-12-18): 1.5 times the measured 3.623e-3 (RTX 5090).
    const ACTS_OFF_RESID: f64 = 0.0055;

    const BANDS: Bands = Bands {
        resid_l2: 0.041,
        update_moe_l2: 0.185,
        update_other_l2: 0.134,
        hidden_l2: 0.035,
        cosine_min: 0.99924,
        logit_max_abs: 0.273,
        top1_gap: 0.36,
        top20_min: 17,
        router_margin: 0.01,
        weight_max_abs: 0.033,
        forced_moe_l2: 0.088,
    };

    /// The six-bit arm's: [`BANDS`], its cosine apart.
    /// PIN(2026-12-24): 1.5 times 1 - cosine 1.723e-3, the largest of the arm's 30 readings (RTX 5090, `ref_mistral5_fit6_cut`,
    /// p300's pass 3 with routes forced; the free walk reads 1.719e-3 there and the other 28 at most 5.1e-4). The band before it
    /// was 7.6e-4, [`BANDS`]' own. The row is the cause: its hidden row lies as near the reference's as under eight-bit words
    /// (`l2` 2.157e-2 and 2.129e-2), and the reference over the eight-bit words against the one over the stored words, no card in
    /// it, already parts by 1.49e-3 on that row and by at most 4.7e-4 on the others. The GDP state dropped before a step is red
    /// at this band (`failfirst_dropped_carry_cosine`).
    const SIX_BANDS: Bands = Bands {
        cosine_min: 0.9974,
        ..BANDS
    };

    /// Every row's routes of a pass, ids and weights, by the `E` sublayer that made them.
    pub type Routes = BTreeMap<usize, (Vec<u32>, Vec<f32>)>;

    /// What one pass left at its last row, and every row's routes.
    #[derive(Default, Clone)]
    pub struct Seen {
        pub resid: Vec<Vec<f32>>,
        pub update: Vec<Vec<f32>>,
        pub routes: Routes,
        /// In the forced arm, the card's own routes, read before the forced ones were written over them.
        pub own: Routes,
        pub hidden: Vec<f32>,
        pub logits: Vec<f32>,
    }

    /// A pass's probe: reads the last row's taps and every row's routes, and in the forced arm writes the reference's routes.
    struct Tap<'a> {
        forced: Option<&'a Routes>,
        /// The model's width and its sublayers.
        dim: usize,
        sublayers: usize,
        /// The pass's first row among the call's rows (a prompt runs as several passes).
        row0: usize,
        /// Whether this pass holds the call's last row.
        last: bool,
        seen: Seen,
    }

    fn read_row(
        gpu: &Gpu,
        buf: &cuda_core::DeviceBuffer<f32>,
        (row, n): (usize, usize),
    ) -> Result<Vec<f32>, GpuError> {
        let w = Window::<f32>::of(buf, row * n * 4, n)?;
        to_host(gpu.stream(), &*w)
    }

    /// The first `m` rows of a pass's routes, added to `out`.
    fn read_routes(
        gpu: &Gpu,
        (ids, weights): (&cuda_core::DeviceBuffer<u32>, &cuda_core::DeviceBuffer<f32>),
        m: usize,
        out: &mut (Vec<u32>, Vec<f32>),
    ) -> Result<(), GpuError> {
        let n = m * N_USED;
        out.0
            .extend(to_host(gpu.stream(), &*Window::<u32>::of(ids, 0, n)?)?);
        out.1
            .extend(to_host(gpu.stream(), &*Window::<f32>::of(weights, 0, n)?)?);
        Ok(())
    }

    impl Probe for Tap<'_> {
        fn routed(
            &mut self,
            gpu: &Gpu,
            prog: &mut Program,
            b: usize,
            sub: usize,
        ) -> Result<(), GpuError> {
            let m = prog.rows();
            let (ids, weights) = prog.routes_mut(b)?;
            if let Some(forced) = self.forced {
                read_routes(
                    gpu,
                    (ids, weights),
                    m,
                    self.seen.own.entry(sub).or_default(),
                )?;
                let (fid, fw) = forced.get(&sub).ok_or_else(|| {
                    GpuError::shape(NAME, format!("no forced routes for sublayer {sub}"))
                })?;
                let span = self.row0 * N_USED..(self.row0 + m) * N_USED;
                let (fid, fw) = (&fid[span.clone()], &fw[span]);
                WindowMut::<u32>::of_mut(ids, 0, m * N_USED)?.copy_from_host(gpu.stream(), fid)?;
                WindowMut::<f32>::of_mut(weights, 0, m * N_USED)?
                    .copy_from_host(gpu.stream(), fw)?;
            }
            read_routes(
                gpu,
                (ids, weights),
                m,
                self.seen.routes.entry(sub).or_default(),
            )?;
            Ok(())
        }

        fn written(
            &mut self,
            gpu: &Gpu,
            prog: &Program,
            sub: usize,
            update: Update,
        ) -> Result<(), GpuError> {
            if !self.last {
                return Ok(());
            }
            let (row, d) = (prog.rows() - 1, self.dim);
            let t = prog.taps();
            if self.seen.resid.len() != sub || self.seen.update.len() != sub {
                return Err(GpuError::shape(
                    NAME,
                    format!("sublayer {sub} written out of order"),
                ));
            }
            self.seen
                .resid
                .push(read_row(gpu, t.streams, (row, STREAMS * d))?);
            self.seen.update.push(match update {
                Update::Mixer => read_row(gpu, t.mixer_out, (row, d))?,
                Update::Dense => read_row(gpu, t.upd, (row, d))?,
                Update::Moe => {
                    let (a, b) = (
                        read_row(gpu, t.upd, (row, d))?,
                        read_row(gpu, t.extra, (row, d))?,
                    );
                    a.iter().zip(&b).map(|(x, y)| x + y).collect()
                }
            });
            if sub + 1 == self.sublayers {
                self.seen.hidden = read_row(gpu, t.readout, (row, d))?;
            }
            Ok(())
        }
    }

    /// How a walk runs.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Arm {
        Free,
        Forced,
        /// The free arm with the GDP state zeroed between the prompt pass and the first step (FAIL-first).
        DropCarry,
    }

    /// The reference's routes of pass `k` at sublayer `tag`, ids and weights.
    fn routes_of(p: &Prompt, k: usize, tag: usize) -> Result<Routes, GateError> {
        let ids = p.ids(&format!("pass{k}.router_ids.{tag}"))?;
        let weights = p.f32s(&format!("pass{k}.router_w.{tag}"))?;
        Ok(Routes::from([(tag, (ids, weights))]))
    }

    /// The prompt pass of `ids` and one step a `fed` id on a model of `dim` and `sublayers`, each eager with a probe, from a reset model; `routes` the forced arm's
    /// per pass. Pass `k`'s [`Seen`].
    pub fn walk(
        model: &mut GpuModel<Body>,
        (dim, sublayers): (usize, usize),
        (ids, fed): (&[u32], &[u32]),
        arm: Arm,
        routes: &[Routes],
    ) -> Result<Vec<Seen>, GateError> {
        model.reset()?;
        let mut out = Vec::new();
        for k in 0..=fed.len().min(4) {
            let call: Vec<u32> = if k == 0 {
                ids.to_vec()
            } else {
                vec![fed[k - 1]]
            };
            if k == 1 && arm == Arm::DropCarry {
                let (gpu, _, body) = model.body_parts(NAME)?;
                body.mixers_mut().reset(gpu)?;
            }
            let forced = (arm == Arm::Forced).then(|| &routes[k]);
            let mut seen = Seen::default();
            model.run_rows(call.len(), NAME, |gpu, w, body, head, pos| {
                let units = call.len().div_ceil(CAP);
                let mut head = Some(head);
                for (i, chunk) in call.chunks(CAP).enumerate() {
                    let last = i + 1 == units;
                    let mut tap = Tap {
                        forced,
                        dim,
                        sublayers,
                        row0: i * CAP,
                        last,
                        seen: std::mem::take(&mut seen),
                    };
                    body.stage_pass(gpu.stream(), chunk, pos + (i * CAP) as u32)?;
                    let h = if last { head.take() } else { None };
                    body.enqueue_pass(gpu, w, (h, chunk.len()), Some(&mut tap))?;
                    seen = tap.seen;
                }
                Ok(true)
            })?;
            seen.logits = model.logits()?;
            out.push(seen);
        }
        Ok(out)
    }

    /// The worst residual and update distances of a pass over `subs` sublayers against tap `k` of `p`; `tag` the `E` sublayer.
    fn layer_dist(
        seen: &Seen,
        p: &Prompt,
        k: usize,
        subs: usize,
        tag: usize,
    ) -> Result<(f64, usize, f64, f64), GateError> {
        let resid = p.f32s(&format!("pass{k}.resid"))?;
        let update = p.f32s(&format!("pass{k}.update"))?;
        let row = STREAMS * DIM;
        let (mut worst, mut at, mut moe, mut other) = (0.0f64, 0usize, 0.0f64, 0.0f64);
        for i in 0..subs {
            let (_, l2) = rel(&seen.resid[i], &resid[i * row..(i + 1) * row]);
            if l2 > worst {
                (worst, at) = (l2, i);
            }
            let (_, u) = rel(&seen.update[i], &update[i * DIM..(i + 1) * DIM]);
            if i == tag {
                moe = moe.max(u);
            } else {
                other = other.max(u);
            }
        }
        Ok((worst, at, moe, other))
    }

    /// Every clause of one arm's walk against the cut's taps.
    fn judge(
        ck: &mut Checks,
        (prompt, arm, b): (&str, Arm, &Bands),
        p: &Prompt,
        seen: &[Seen],
        tag: usize,
    ) -> Result<(), GateError> {
        let mut rows = (0usize, 0usize, 0usize, 0usize);
        for (k, s) in seen.iter().enumerate() {
            let at = format!("{prompt}_{arm:?}_pass{k}");
            let (resid, sub, moe, other) = layer_dist(s, p, k, SUBLAYERS, tag)?;
            ck.band(
                &format!("{at}_resid_l2@{sub}"),
                "resid_l2",
                resid,
                b.resid_l2,
            );
            let (moe_band, moe_class) = if arm == Arm::Forced {
                (b.forced_moe_l2, "forced_moe_l2")
            } else {
                (b.update_moe_l2, "update_moe_l2")
            };
            ck.band(&format!("{at}_update_moe_l2"), moe_class, moe, moe_band);
            ck.band(
                &format!("{at}_update_other_l2"),
                "update_other_l2",
                other,
                b.update_other_l2,
            );
            let hidden = rel(&s.hidden, &p.f32s(&format!("pass{k}.final_hidden"))?).1;
            ck.band(&format!("{at}_hidden_l2"), "hidden_l2", hidden, b.hidden_l2);
            let want = p.f32s(&format!("pass{k}.logits"))?;
            let cos = cosine(&s.logits, &want);
            ck.max("1-cosine", 1.0 - cos);
            ck.line(
                &format!("{at}_logit_cosine"),
                cos >= b.cosine_min,
                &format!("{cos:.6} (at least {})", b.cosine_min),
            );
            let lmax = max_abs(&s.logits, &want);
            ck.band(
                &format!("{at}_logit_max_abs"),
                "logit_max_abs",
                lmax,
                b.logit_max_abs,
            );
            let (mine, theirs) = (top20(&s.logits), p.i32s(&format!("pass{k}.top20_ids"))?);
            let tv = p.f32s(&format!("pass{k}.top20_val"))?;
            let gap = f64::from(tv[0] - tv[1]);
            let top1 = mine[0] == theirs[0];
            ck.line(
                &format!("{at}_top1"),
                top1 || gap <= b.top1_gap,
                &format!(
                    "own {} reference {} (reference gap {gap:.3}; judged above {})",
                    mine[0], theirs[0], b.top1_gap
                ),
            );
            let overlap = mine.iter().filter(|i| theirs.contains(i)).count();
            ck.line(
                &format!("{at}_top20"),
                overlap >= b.top20_min,
                &format!("{overlap} of 20 (at least {})", b.top20_min),
            );
            // The routes: every row of the pass.
            let want_ids = p.ids(&format!("pass{k}.router_ids.{tag}"))?;
            let want_w = p.f32s(&format!("pass{k}.router_w.{tag}"))?;
            let margin = p.f32s(&format!("pass{k}.router_margin.{tag}"))?;
            let n = margin.len();
            let (card_ids, card_w) = &s.routes[&tag];
            if card_ids.len() != n * N_USED {
                ck.line(
                    &format!("{at}_routes"),
                    false,
                    &format!("{} route rows; the pass has {n}", card_ids.len() / N_USED),
                );
                continue;
            }
            let mut wmax = 0.0f64;
            let mut judged_bad = 0usize;
            for (t, &row_margin) in margin.iter().enumerate() {
                let span = t * N_USED..(t + 1) * N_USED;
                let gap = pick_weights(
                    (&card_ids[span.clone()], &card_w[span.clone()]),
                    (&want_ids[span.clone()], &want_w[span]),
                );
                let judged = row_margin > b.router_margin;
                rows.0 += 1;
                rows.1 += usize::from(judged);
                if let Some(gap) = gap {
                    rows.2 += 1;
                    wmax = wmax.max(gap);
                } else if judged {
                    judged_bad += 1;
                }
                rows.3 += usize::from(judged && gap.is_some());
            }
            if arm != Arm::Forced {
                ck.line(
                    &format!("{at}_picks_judged"),
                    judged_bad == 0,
                    &format!(
                        "{judged_bad} rows of margin above {} pick another set",
                        b.router_margin
                    ),
                );
            }
            if arm != Arm::Forced {
                ck.band(
                    &format!("{at}_route_weights"),
                    "weight_max_abs",
                    wmax,
                    b.weight_max_abs,
                );
            }
        }
        if arm == Arm::Forced {
            return Ok(());
        }
        println!(
            "{prompt}_{arm:?}: pick agreement {} of {} rows ({:.1} %), judged rows {} of {} equal (information)",
            rows.2,
            rows.0,
            100.0 * rows.2 as f64 / rows.0.max(1) as f64,
            rows.3,
            rows.1
        );
        Ok(())
    }

    /// Whether `r` is the model's context refusal.
    fn refuses_the_context<T>(r: &Result<T, GpuError>) -> bool {
        matches!(r, Err(GpuError::Shape { detail, .. }) if detail.contains("exceeds the resident cache"))
    }

    /// A call refused before its first pass leaves the state where it was: [`Body::prompt`] of [`CTX`] ids after `ids`, and a
    /// [`Body::verify`] of two rows at the last position, are refused by name (the context), the position stands, and the step
    /// after the refusal is bit for bit the step of a run that never saw it. `next` is the id of the step.
    /// FAIL-first (a mutant, `Body::poison_if_staged` poisoning on every failure, the behaviour before 2026-12-18): the step after
    /// the refusal is refused ("reset after a call that failed part-way") and the clause is red.
    fn refusal_clauses(
        ck: &mut Checks,
        model: &mut GpuModel<Body>,
        (ids, next): (&[u32], u32),
    ) -> Result<(), GateError> {
        let cycle = |n: usize| -> Vec<u32> { (0..n).map(|i| ids[i % ids.len()]).collect() };
        for kind in ["prompt", "verify"] {
            // What the model holds when the call is refused: the prompt's ids, or all but the context's last position.
            let held_ids = cycle(if kind == "prompt" { ids.len() } else { CTX - 1 });
            model.reset()?;
            Body::prompt(model, &held_ids)?;
            model.step(&[next])?;
            let undisturbed = model.logits()?;
            model.reset()?;
            Body::prompt(model, &held_ids)?;
            let at = model.body_parts(NAME)?.2.held();
            let refused = if kind == "prompt" {
                Body::prompt(model, &cycle(CTX)).map(drop)
            } else {
                Body::verify(model, &[next, next]).map(drop)
            };
            ck.line(
                &format!("refusal_{kind}_named"),
                refuses_the_context(&refused),
                &format!("{kind} past the context refused by name: {refused:?}"),
            );
            let now = model.body_parts(NAME)?.2.held();
            ck.line(
                &format!("refusal_{kind}_keeps_position"),
                now == at,
                &format!("the position stood at {at} and stands at {now}"),
            );
            match model.step(&[next]) {
                Ok(_) => {
                    let (same, d) = bits(&model.logits()?, &undisturbed);
                    ck.line(
                        &format!("refusal_{kind}_step_bit_equal"),
                        same,
                        &format!("the step after the refusal bit for bit the undisturbed run's (max |delta| {d:.2e})"),
                    );
                }
                Err(e) => ck.line(
                    &format!("refusal_{kind}_step_bit_equal"),
                    false,
                    &format!("the step after the refusal is refused: {e}"),
                ),
            }
        }
        model.reset()?;
        Ok(())
    }

    /// An arm of the gate: how the cut's folder is opened, and the sets dumped over the same dense words.
    struct Words {
        /// Before every clause's name.
        arm: &'static str,
        open: fn(&Path, Ask) -> Result<OpenedHeader, folder::Error>,
        /// The cut's taps.
        cut: (&'static Family, &'static str),
        /// The whole model's variants and mutants.
        real: &'static Family,
        acts_off: &'static str,
        /// Each mutant set with the measure it must turn red.
        mutants: [(&'static str, &'static str); 4],
        /// Where the map fits its dense matrices, whose digests the cut's set holds: the set with one block of one of them
        /// under a wrong scale.
        fit_scale: Option<&'static str>,
        bands: Bands,
    }

    const FITTED: Words = Words {
        arm: "",
        open: folder::open_untokenized::<Checkpoint>,
        cut: (&taps::TAPS, taps::CUT),
        real: &taps::REAL,
        acts_off: taps::ACTS_OFF,
        mutants: [
            (taps::MUT_GDP_STEPS1, "resid_l2"),
            (taps::MUT_NIBBLE, "update_moe_l2"),
            (taps::MUT_NO_RETENTION, "resid_l2"),
            (taps::MUT_SHORTCUT_POST, "update_moe_l2"),
        ],
        fit_scale: Some(taps::MUT_FIT_SCALE),
        bands: BANDS,
    };

    const SIX: Words = Words {
        arm: "six_",
        open: |dir, _| {
            let ask = bloomery_gpu_gates::model_file::ask(Some(true));
            folder::open_untokenized::<Checkpoint>(dir, ask)
        },
        cut: (&taps::SIX_TAPS, taps::SIX_CUT),
        real: &taps::SIX_REAL,
        acts_off: taps::SIX_ACTS_OFF,
        mutants: [
            (taps::SIX_MUT_GDP_STEPS1, "resid_l2"),
            (taps::SIX_MUT_NIBBLE, "update_moe_l2"),
            (taps::SIX_MUT_NO_RETENTION, "resid_l2"),
            (taps::SIX_MUT_SHORTCUT_POST, "update_moe_l2"),
        ],
        fit_scale: Some(taps::SIX_MUT_FIT_SCALE),
        bands: SIX_BANDS,
    };

    const STORED: Words = Words {
        arm: "stored_",
        open: folder::open_untokenized::<Stored>,
        cut: (&taps::STORED_TAPS, taps::STORED_CUT),
        real: &taps::STORED_REAL,
        acts_off: taps::STORED_ACTS_OFF,
        mutants: [
            (taps::STORED_MUT_GDP_STEPS1, "resid_l2"),
            (taps::STORED_MUT_NIBBLE, "update_moe_l2"),
            (taps::STORED_MUT_NO_RETENTION, "resid_l2"),
            (taps::STORED_MUT_SHORTCUT_POST, "update_moe_l2"),
        ],
        fit_scale: None,
        bands: BANDS,
    };

    /// The fitted matrices' values against the reference's digests, and against the mutant's: one block of block 0's query
    /// matrix under a wrong scale is that matrix's digest and no other's.
    fn fit_clauses(
        ck: &mut Checks,
        opened: &OpenedHeader,
        (family, set, mutant): (&Family, &TapSet, &str),
    ) -> Result<(), GateError> {
        const MUTATED: &str = "layers.0.attention.wq.weight";
        let (unlike, of) = unlike_fits(&opened.source, &set.prompt("p8")?)?;
        ck.line(
            "fit_values",
            unlike.is_empty(),
            &format!("{} of {of} fitted matrices hold the reference's own rounding, the others {unlike:?}", of - unlike.len()),
        );
        let mutant = TapSet::named(family, mutant)?.prompt("p8")?;
        let (unlike, _) = unlike_fits(&opened.source, &mutant)?;
        ck.line(
            "failfirst_fit_scale",
            unlike == [MUTATED],
            &format!("one block of {MUTATED} under a scale one power too high in the reference: red for {unlike:?}"),
        );
        Ok(())
    }

    pub fn run() -> Result<(), GateError> {
        let failed = match std::env::args().nth(1).as_deref() {
            None => run_words(&FITTED)? + run_words(&SIX)? + run_words(&STORED)?,
            Some("flash") => crate::mistral5_flash::run()?,
            Some(other) => {
                return Err(format!("{NAME}: `{other}`: the one argument is `flash`").into());
            }
        };
        if failed > 0 {
            return Err(checks_failed());
        }
        println!("{NAME}: PASS");
        Ok(())
    }

    /// Every clause of the arm `words`; how many failed.
    fn run_words(words: &Words) -> Result<usize, GateError> {
        let t0 = Instant::now();
        let set = TapSet::named(words.cut.0, words.cut.1)?;
        let opened = (words.open)(Path::new(taps::MODEL), Ask::default())?;
        let mut ck = Checks {
            arm: words.arm,
            ..Checks::default()
        };
        if let Some(mutant) = words.fit_scale {
            fit_clauses(&mut ck, &opened, (words.cut.0, &set, mutant))?;
        }
        let hp = Hparams::read(&opened.header).map_err(|e| format!("{NAME}: header: {e}"))?;
        let tag = hp
            .layout
            .blocks()
            .iter()
            .find_map(|b| {
                (b.ffn == model::arch::mistral5::spec::Ffn::Moe)
                    .then_some(b.ffn_at)
                    .flatten()
            })
            .ok_or("the cut has no E block")?;
        let mut model = Body::open(
            Gpu::new()?,
            Folder::new(opened.header, opened.source),
            CTX,
            CAP,
        )?;
        // The drafted walks' row states, before the first capture (the step's delta names the buffer it holds).
        {
            let (gpu, _, body) = model.body_parts(NAME)?;
            body.arm_verify(gpu, DRAFT_KS[DRAFT_KS.len() - 1] + 1)?;
        }
        println!(
            "{NAME}: {}{} loaded in {:.1} s: {} sublayers, resident {} bytes, ctx {CTX}, passes of {CAP} rows",
            words.arm,
            taps::MODEL,
            t0.elapsed().as_secs_f64(),
            hp.layout.sublayers(),
            model.resident_bytes()
        );
        let mut p8_free: Option<Vec<Seen>> = None;
        for &prompt in taps::PROMPTS {
            let p = set.prompt(prompt)?;
            let ids = p.ids("prompt_ids")?;
            let fed = p.ids("gen_ids")?;
            let routes = (0..=4)
                .map(|k| routes_of(&p, k, tag))
                .collect::<Result<Vec<_>, _>>()?;
            let t = Instant::now();
            let free = walk(&mut model, CUT, (&ids, &fed), Arm::Free, &routes)?;
            println!("{prompt}: free walk in {:.2} s", t.elapsed().as_secs_f64());
            judge(&mut ck, (prompt, Arm::Free, &words.bands), &p, &free, tag)?;
            let forced = walk(&mut model, CUT, (&ids, &fed), Arm::Forced, &routes)?;
            judge(
                &mut ck,
                (prompt, Arm::Forced, &words.bands),
                &p,
                &forced,
                tag,
            )?;
            // The serving path: the prompt with no probe, the steps by the captured graph.
            model.reset()?;
            Body::prompt(&mut model, &ids)?;
            let (same, d) = bits(&model.logits()?, &free[0].logits);
            ck.line(
                &format!("{prompt}_graph_pass0"),
                same,
                &format!("logits bit for bit the free arm's (max |delta| {d:.2e})"),
            );
            for k in 1..=4.min(fed.len()) {
                model.step(&[fed[k - 1]])?;
                let (same, d) = bits(&model.logits()?, &free[k].logits);
                ck.line(
                    &format!("{prompt}_graph_step{k}"),
                    same,
                    &format!("logits bit for bit the free arm's (max |delta| {d:.2e})"),
                );
            }
            // The prompt as single steps against the prompt as one pass.
            if ids.len() <= GEMV_COLS || prompt == "p64" {
                model.reset()?;
                model.step(&ids)?;
                let (same, d) = bits(&model.logits()?, &free[0].logits);
                if ids.len() <= GEMV_COLS {
                    ck.line(
                        &format!("{prompt}_step_is_pass"),
                        same,
                        &format!(
                            "{} steps against one pass of {}: bit for bit (max |delta| {d:.2e})",
                            ids.len(),
                            ids.len()
                        ),
                    );
                } else {
                    ck.band(
                        &format!("{prompt}_step_vs_pass_logit_max_abs"),
                        "step_vs_pass",
                        d,
                        STEP_VS_PASS,
                    );
                }
            }
            if prompt == "p8" {
                p8_free = Some(free);
            }
        }
        // Drafts: p64's greedy walk as verifies, against the walk as steps, and the take-back's FAIL-first.
        {
            let ids = set.prompt("p64")?.ids("prompt_ids")?;
            drafted_clauses(
                &mut ck,
                &mut model,
                ("p64", &ids),
                (DRAFT_IDS, &DRAFT_KS),
                NAME,
            )?;
        }
        // A call refused before its first pass leaves the state where it was.
        {
            let p = set.prompt("p64")?;
            let (ids, fed) = (p.ids("prompt_ids")?, p.ids("gen_ids")?);
            refusal_clauses(&mut ck, &mut model, (&ids, fed[0]))?;
        }
        // The activation path: the card against the whole model's taps with activation quantization off, sublayers 0..6.
        let off = TapSet::named(words.real, words.acts_off)?;
        let cut = set.prompt("p8")?;
        let (ids, fed) = (cut.ids("prompt_ids")?, cut.ids("gen_ids")?);
        let off_p8 = off.prompt("p8")?;
        let routes_off = (0..=0)
            .map(|k| routes_of(&off_p8, k, tag))
            .collect::<Result<Vec<_>, _>>()?;
        let forced_off = walk(&mut model, CUT, (&ids, &fed[..0]), Arm::Forced, &routes_off)?;
        let (r_on, _, m_on, _) = layer_dist(
            &p8_free.as_ref().ok_or("p8 ran")?[0],
            &cut,
            0,
            SUBLAYERS,
            tag,
        )?;
        let (r_off, s_off, m_off, o_off) = layer_dist(&forced_off[0], &off_p8, 0, SUBLAYERS, tag)?;
        println!(
            "activation path (information): p8 pass0 against acts on resid_l2 {r_on:.3e} E update {m_on:.3e}; against acts off \
             (forced routes) resid_l2 {r_off:.3e}@{s_off} E update {m_off:.3e} other {o_off:.3e}"
        );
        ck.band(
            "p8_acts_off_resid_l2",
            "acts_off_resid_l2",
            r_off,
            ACTS_OFF_RESID,
        );
        // FAIL-first: each defect turns a clause red.
        for (set_name, clause) in words.mutants {
            let mutant = TapSet::named(words.real, set_name)?.prompt("p8")?;
            let routes_m = vec![routes_of(&mutant, 0, tag)?];
            let seen = walk(&mut model, CUT, (&ids, &fed[..0]), Arm::Forced, &routes_m)?;
            let (resid, sub, moe, _) = layer_dist(&seen[0], &mutant, 0, SUBLAYERS, tag)?;
            let red = match clause {
                "resid_l2" => resid > BANDS.resid_l2,
                _ => moe > BANDS.forced_moe_l2,
            };
            ck.line(
                &format!("failfirst_{set_name}"),
                red,
                &format!("{clause} red against the defect: resid_l2 {resid:.3e}@{sub}, E update {moe:.3e}"),
            );
        }
        let p = set.prompt("p8")?;
        let routes = (0..=4)
            .map(|k| routes_of(&p, k, tag))
            .collect::<Result<Vec<_>, _>>()?;
        let mut rotated = routes[0].clone();
        for (ids, _) in rotated.values_mut() {
            for e in ids {
                *e = (*e + 1) % N_EXPERT as u32;
            }
        }
        let wrong = walk(&mut model, CUT, (&ids, &fed[..0]), Arm::Forced, &[rotated])?;
        let (_, _, moe, _) = layer_dist(&wrong[0], &p, 0, SUBLAYERS, tag)?;
        ck.line(
            "failfirst_forced_routes_rotated",
            moe > BANDS.forced_moe_l2,
            &format!("each forced expert id one up: E update l2 {moe:.3e} red (the overwrite reaches the experts)"),
        );
        let dropped = walk(&mut model, CUT, (&ids, &fed), Arm::DropCarry, &routes)?;
        let (resid, sub, _, _) = layer_dist(&dropped[1], &p, 1, SUBLAYERS, tag)?;
        ck.line(
            "failfirst_dropped_carry",
            resid > BANDS.resid_l2,
            &format!("the GDP state zeroed before step 1: resid_l2 {resid:.3e}@{sub} red"),
        );
        let cos = cosine(&dropped[1].logits, &p.f32s("pass1.logits")?);
        ck.line(
            "failfirst_dropped_carry_cosine",
            cos < words.bands.cosine_min,
            &format!(
                "the same step's logits: cosine {cos:.6} red (at least {})",
                words.bands.cosine_min
            ),
        );
        ck.summary(t0.elapsed().as_secs_f64());
        Ok(ck.failed)
    }
}
