//! The Flash's arm of `gate_mistral5_body`: the whole model at the Flash's shapes (5,632 wide, 32 query heads, 8 index
//! heads, 40 GDP heads, the router's bias in logit space, a GDP decay floor, a next-token block without a shortcut) on the
//! folder `mistral5-flash` under the fixture root (`$BLOOMERY_FIXTURE_ROOT`), against the host forward
//! (`model::arch::mistral5::forward`) run live over the same folder. No live reference tree is read.
//!
//! The folder is the first nine sublayers (`M-M-M*EME`: every block kind), its experts cut to 512 hidden rows and its
//! indexer's cut to 128 keys (p300 and its steps attend past it), written by `tools/ref/mistral5/cut.py` from the real
//! folder; the bands are that cut's. `synth_flash.py` writes a folder of seeded weights at the same names, types and shapes,
//! which loads and runs but reads other distances (`BANDS`).
//!
//! Clauses, p8, p64 and p300 as a prompt pass and four steps each, the steps fed the host's own ids:
//! - `forced`: the host's routes written over the card's at each `E` sublayer: every sublayer's streams and update, the final
//!   row and the logits; and the card's own picks, read before they are overwritten, so each router is judged on streams no
//!   earlier pick has moved: the host's sets on every row whose host margin is above the noise, the weights of equal rows;
//! - `graph`: the serving path's logits bit for bit the free arm's (the card's own routes, no overwrite). How many of the free
//!   arm's rows pick the host's set is printed: one expert swapped inside the noise moves every later row,
//!   so the free arm's streams are not held to the host's;
//! - `draft`: a load with half the experts on the host and the next-token block armed: its greedy windows' ids are the plain
//!   walk's and the step after them bit for bit (the block loads and runs without the shortcut; `gate_mistral5_block` holds its
//!   routed input);
//! - `draft_replay`: on that load the draft's captured pass of 1 to 4 rows against the same rows launch by launch, over the
//!   prompt's last rows and behind a pass of other ids: the id, its probability, the output row and every value row of the
//!   draft's cache bit for bit (mutant: the captured pass of one row fewer, which leaves the last row to the pass before);
//! - `singles`: one-id prompts on that load, each first on the card's own routes, its picks of the `E` blocks held to the
//!   host's on the rows above the noise, in block order up to the first set that differs (mutant: the router launched before
//!   the boundary that writes its row); then with the host's routes forced: what each `E` sublayer wrote and the logits in the
//!   forced arm's bands of the host's, the logits over the head the load stores (it rounds the file's BF16 head to MXFP8, and the
//!   reference takes the same rounding).
//!
//! FAIL-first: a NaN written into a tapped row and into its route weights must read infinitely far; the host forward with one
//! rule left out each (the bias added to the sigmoid instead of the logit, query heads 16 to 31 out of the output projection,
//! index heads 4 to 7 out of the score) must turn a clause red; and so must the placed load against a host with half of every
//! expert stack zero. The floor moves no value of a pass (`exp(-20)` is under f32's precision of any sum it enters):
//! `gate_mistral5_gdp` holds it on the decays themselves.

use std::path::{Path, PathBuf};
use std::time::Instant;

use bloomery_gpu::folder::Folder;
use bloomery_gpu::{Gpu, GpuModel};
use bloomery_gpu_gates::GateError;
use bloomery_gpu_mistral5::body::Body;
use bloomery_gpu_mistral5::body::draft::{Mutant, draft_source};
use bloomery_gpu_mistral5::moe::N_USED;
use model::arch::mistral5::forward::{
    Capture, ForwardError, Model, Options, Out, RouterTap, SourceTensors, Taps, Tensors,
};
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::moe::BiasSpace;
use model::arch::mistral5::names;
use model::arch::mistral5::place::plan_inputs_drafted;
use model::arch::mistral5::spec::{Ffn, Mixer};
use model::part::Part;
use model::placement::{PlanLevers, workstation};
use model_hf::arch::mistral5::Checkpoint;
use model_hf::folder::{self, Ask, OpenedHeader};

use crate::gate::{Arm, CAP, CTX, NAME, Routes, STREAMS, Seen, walk};
use crate::gate_card;
use crate::mistral5_drafts::greedy_steps;
use crate::mistral5_mtp::greedy_mtp;
use crate::mistral5_taps::{Checks, bits, cosine, farther, max_abs, pick_weights, rel, top20};

/// The fixture's directory under the fixture root.
const FIXTURE: &str = "mistral5-flash";
/// The prompts by name and ids.
const PROMPTS: [(&str, usize); 3] = [("p8", 8), ("p64", 64), ("p300", 300)];
/// Steps after a prompt.
const STEPS: usize = 4;
/// The next-token drafts a window takes, and the ids of the drafted walk.
const DRAFT_K: usize = 3;
const DRAFT_IDS: usize = 32;
/// One-id prompts on the placed load, and the experts that load keeps on the card: half of the two `E` blocks' 1,024.
const SINGLES: usize = 8;
const HALF: u64 = 512;

/// The bands, the Nano arm's classes, each 1.5 times the card's measured maximum over p8, p64 and p300 and every pass, the
/// host's routes forced; `router_margin` likewise over the largest host margin of a row that picks another set.
/// PIN(2026-12-24): measured on the RTX 5090 (sm_120a) over the cut of the real folder (`cut.py`): resid 4.399e-3, E update
/// 2.665e-2, other updates 3.059e-2, the attention past the cut 3.819e-2, hidden 6.070e-3, 1 - cosine 2.443e-5, logit max |delta|
/// 3.590e-2, route weights 9.177e-3, margin 1.145e-2. The defects of [`mutants`] move the attention's update by 0.904 and
/// 0.177. The pin before it was the seeded folder's (`synth_flash.py`), which reads up to 1.484e-2, 1.624e-2, 3.262e-2, 9.319e-2,
/// 1.548e-2, 1.173e-4, 6.772e-2, 1.955e-3 and 2.245e-2 in the same order: its streams are red against these bands.
struct Bands {
    resid_l2: f64,
    update_moe_l2: f64,
    update_other_l2: f64,
    /// The attention's update at a position past the indexer's cut: the two sides' scores may order the keys at the cut
    /// apart, and a swapped key is another row of the sum.
    update_past_cut_l2: f64,
    hidden_l2: f64,
    cosine_loss: f64,
    logit_max_abs: f64,
    router_margin: f32,
    weight_max_abs: f64,
}

const BANDS: Bands = Bands {
    resid_l2: 6.6e-3,
    update_moe_l2: 0.04,
    update_other_l2: 0.0459,
    update_past_cut_l2: 0.0573,
    hidden_l2: 9.11e-3,
    cosine_loss: 3.67e-5,
    logit_max_abs: 0.0539,
    router_margin: 0.0172,
    weight_max_abs: 0.0138,
};

/// The host's tensors with one half zeroed: the trailing half of every row (`cols`) or of the rows.
struct Halved<'t, T> {
    inner: &'t T,
    stem: &'static str,
    cols: bool,
}

impl<'s, T: Tensors<'s>> Tensors<'s> for Halved<'_, T> {
    fn part(&self, name: &str) -> Result<Part<'s>, ForwardError> {
        let part = self.inner.part(name)?;
        if !name.ends_with(self.stem) {
            return Ok(part);
        }
        let mut bytes = part.spans().concat();
        let rows = part.info.dims.get(1).copied().unwrap_or(1) as usize;
        let run = if self.cols {
            bytes.len() / rows
        } else {
            bytes.len()
        };
        for r in bytes.chunks_exact_mut(run) {
            r[run / 2..].fill(0);
        }
        Ok(Part::made(part.info, bytes, part.scale))
    }
}

/// The host's tensors with the head rounded as a placed load stores it (the plan's [`HEAD_FORM`]). The rounded values have
/// four significant bits, so BF16 words hold them exactly and the reference multiplies the same head.
struct RoundedHead<'t, T>(&'t T);

/// What the plan says of a placed load's head: the file's BF16 rows as MXFP8.
const HEAD_FORM: &str = "output.weight:bf16:mxfp8_planes";

impl<'s, T: Tensors<'s>> Tensors<'s> for RoundedHead<'_, T> {
    fn part(&self, name: &str) -> Result<Part<'s>, ForwardError> {
        let part = self.0.part(name)?;
        if name != "output.weight" {
            return Ok(part);
        }
        let mut bytes = part.spans().concat();
        for block in bytes.as_chunks_mut::<64>().0 {
            round_mxfp8(block);
        }
        Ok(Part::made(part.info, bytes, part.scale))
    }
}

/// 32 BF16 values rounded to MXFP8, the format's rule written out: one power of two a block, the least that brings the largest
/// value to 448 or under, and each value over it to the nearest e4m3 value, ties to even: steps of an eighth of the value's own
/// power of two, of 2^-9 under 2^-6.
fn round_mxfp8(block: &mut [u8; 64]) {
    let (words, _) = block.as_chunks_mut::<2>();
    let value = |w: &[u8; 2]| f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*w)) << 16));
    let largest = words.iter().map(|w| value(w).abs()).fold(0.0, f64::max);
    if largest == 0.0 {
        return;
    }
    let scale = (largest / 448.0).log2().ceil().exp2();
    for w in words {
        let v = value(w) / scale;
        let step = (v.abs().max(1.0 / 64.0).log2().floor() - 3.0).exp2();
        let rounded = ((v / step).round_ties_even() * step * scale) as f32;
        *w = ((rounded.to_bits() >> 16) as u16).to_le_bytes();
    }
}

fn fixture() -> Result<PathBuf, GateError> {
    let dir = Path::new(&refset::fixture::root()?).join(FIXTURE);
    if !dir.join("params.json").is_file() {
        return Err(format!(
            "{NAME}: no Flash fixture at {}: write it with tools/ref/mistral5/synth_flash.py, or cut the real folder with \
             tools/ref/mistral5/cut.py",
            dir.display()
        )
        .into());
    }
    Ok(dir)
}

fn open(dir: &Path) -> Result<OpenedHeader, GateError> {
    Ok(folder::open_untokenized::<Checkpoint>(dir, Ask::default())?)
}

/// `n` ids of `vocab`, a function of the prompt's length.
fn ids_of(n: usize, vocab: usize) -> Vec<u32> {
    let mut x = 0x5eed_0000 + n as u64;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((x >> 33) % vocab as u64) as u32
        })
        .collect()
}

/// The host's prompt pass and steps, the steps fed `fed` or, without it, the host's own ids; the ids fed.
fn host_walk(
    m: &Model<'_>,
    ids: &[u32],
    fed: Option<&[u32]>,
) -> Result<(Vec<Out>, Vec<u32>), GateError> {
    let capture = Capture {
        taps: true,
        all_positions: false,
    };
    let mut session = m.new_session();
    let mut outs = vec![m.pass(&mut session, ids, capture)?];
    let mut own = Vec::new();
    for k in 0..STEPS {
        let id = match fed {
            Some(f) => f[k],
            None => top20(&outs[k].logits)[0] as u32,
        };
        own.push(id);
        outs.push(m.step(&mut session, id, capture)?);
    }
    Ok((outs, own))
}

/// A host pass's routes as the card's probe takes them.
fn routes(out: &Out) -> Result<Routes, GateError> {
    let taps = out.taps.as_ref().ok_or("a host pass without taps")?;
    Ok(taps
        .router
        .iter()
        .map(|r| {
            let ids = r.rows.iter().flat_map(|p| p.ids.iter().copied()).collect();
            let weights = r
                .rows
                .iter()
                .flat_map(|p| p.weights.iter().copied())
                .collect();
            (r.sublayer, (ids, weights))
        })
        .collect())
}

/// What a forced card pass whose last row is position `at` is from the host's: the worst of each class over the sublayers.
#[derive(Default, Debug)]
struct Dist {
    resid: (f64, usize),
    moe: f64,
    other: f64,
    /// `None` at a position the indexer's list still holds every key of.
    past_cut: Option<f64>,
    hidden: f64,
    cosine_loss: f64,
    logit: f64,
    picks: Picks,
}

/// A pass's rows of picks against the host's.
#[derive(Default, Debug)]
struct Picks {
    rows: usize,
    /// Rows whose host margin is above the noise, and those of them that pick another set.
    judged: usize,
    wrong: usize,
    /// Rows that pick another set, and the largest host margin among them.
    other: usize,
    other_margin: f32,
    /// The largest difference of a pick's weight on the rows of equal sets.
    weight: f64,
}

/// The card's `mine` against the host's rows.
fn picks(taps: &Taps, mine: &Routes) -> Result<Picks, GateError> {
    let mut p = Picks::default();
    for tap in &taps.router {
        let (ids, weights) = mine
            .get(&tap.sublayer)
            .ok_or("a routed sublayer the card did not tap")?;
        if ids.len() != tap.rows.len() * N_USED {
            return Err(format!("{} card picks of {} rows", ids.len(), tap.rows.len()).into());
        }
        let (ids, _) = ids.as_chunks::<N_USED>();
        let rows = ids.iter().zip(weights.as_chunks::<N_USED>().0);
        for ((ids, weights), row) in rows.zip(&tap.rows) {
            let judged = row.margin > BANDS.router_margin;
            p.rows += 1;
            p.judged += usize::from(judged);
            match pick_weights((&ids[..], &weights[..]), (&row.ids, &row.weights)) {
                Some(gap) => p.weight = p.weight.max(gap),
                None => {
                    p.other += 1;
                    p.wrong += usize::from(judged);
                    p.other_margin = p.other_margin.max(row.margin);
                }
            }
        }
    }
    Ok(p)
}

fn dist(hp: &Hparams, card: &Seen, host: &Out, at: usize) -> Result<Dist, GateError> {
    let taps = host.taps.as_ref().ok_or("a host pass without taps")?;
    let mut d = Dist {
        hidden: rel(&card.hidden, &host.final_hidden).1,
        cosine_loss: 1.0 - cosine(&card.logits, &host.logits),
        logit: max_abs(&card.logits, &host.logits),
        picks: picks(taps, &card.own)?,
        ..Dist::default()
    };
    for (i, (c, h)) in card.resid.iter().zip(&taps.resid).enumerate() {
        let l2 = rel(c, h).1;
        if l2 > d.resid.0 {
            d.resid = (l2, i);
        }
    }
    for block in hp.layout.blocks() {
        let mixer = rel(&card.update[block.mixer_at], &taps.update[block.mixer_at]).1;
        match block.mixer {
            Mixer::Dsa if at >= hp.attn.indexer.top_k => {
                d.past_cut = Some(d.past_cut.map_or(mixer, |m| m.max(mixer)));
            }
            _ => d.other = d.other.max(mixer),
        }
        if let Some(at) = block.ffn_at {
            let u = rel(&card.update[at], &taps.update[at]).1;
            match block.ffn {
                Ffn::Moe => d.moe = d.moe.max(u),
                _ => d.other = d.other.max(u),
            }
        }
    }
    Ok(d)
}

/// The clauses of `d`; the rows it judged the picks of.
fn judge(ck: &mut Checks, at: &str, d: &Dist) -> usize {
    let b = &BANDS;
    let sub = d.resid.1;
    ck.band(
        &format!("{at}_resid_l2@{sub}"),
        "resid_l2",
        d.resid.0,
        b.resid_l2,
    );
    if let Some(past_cut) = d.past_cut {
        let class = "update_past_cut_l2";
        ck.band(
            &format!("{at}_{class}"),
            class,
            past_cut,
            b.update_past_cut_l2,
        );
    }
    for (class, v, band) in [
        ("update_moe_l2", d.moe, b.update_moe_l2),
        ("update_other_l2", d.other, b.update_other_l2),
        ("hidden_l2", d.hidden, b.hidden_l2),
        ("1-cosine", d.cosine_loss, b.cosine_loss),
        ("logit_max_abs", d.logit, b.logit_max_abs),
        ("route_weights", d.picks.weight, b.weight_max_abs),
    ] {
        ck.band(&format!("{at}_{class}"), class, v, band);
    }
    ck.max("margin_of_another_set", f64::from(d.picks.other_margin));
    ck.line(
        &format!("{at}_picks_judged"),
        d.picks.wrong == 0,
        &format!(
            "{} of {} rows of margin above {} pick another set; {} of {} rows in all, at margins up to {:.3e}",
            d.picks.wrong,
            d.picks.judged,
            b.router_margin,
            d.picks.other,
            d.picks.rows,
            d.picks.other_margin
        ),
    );
    d.picks.judged
}

/// A NaN in the first row of streams and in one route weight of `seen` must turn their classes red: a maximum that drops a
/// NaN reads such a row as equal.
fn nan_is_far(
    ck: &mut Checks,
    hp: &Hparams,
    seen: &Seen,
    host: &Out,
    at: usize,
) -> Result<(), GateError> {
    let clean = dist(hp, seen, host, at)?;
    let mut bad = seen.clone();
    bad.resid[0][0] = f32::NAN;
    for (_, weights) in bad.own.values_mut() {
        weights.fill(f32::NAN);
    }
    let d = dist(hp, &bad, host, at)?;
    let red = |v: f64, band: f64| !v.is_nan() && v > band;
    ck.line(
        "failfirst_a_nan_row_and_weight",
        red(d.resid.0, BANDS.resid_l2)
            && red(d.picks.weight, BANDS.weight_max_abs)
            && clean.resid.0.is_finite()
            && clean.picks.weight.is_finite(),
        &format!(
            "resid_l2 {:.3e} and route_weights {:.3e} red against a NaN, {:.3e} and {:.3e} without it",
            d.resid.0, d.picks.weight, clean.resid.0, clean.picks.weight
        ),
    );
    Ok(())
}

/// Every clause of the Flash's arm; how many failed.
pub fn run() -> Result<usize, GateError> {
    let t0 = Instant::now();
    let dir = fixture()?;
    let mut ck = Checks {
        arm: "flash_",
        ..Checks::default()
    };
    let host_side = open(&dir)?;
    let hp = Hparams::read(&host_side.header).map_err(|e| format!("{NAME}: header: {e}"))?;
    ck.line(
        "shape",
        hp.attn.n_head == 32
            && hp.attn.indexer.n_head == 8
            && hp.gdp.n_qk_heads == 40
            && hp.gdp.decay_floor.is_some()
            && hp.moe.bias_space == BiasSpace::Logit
            && hp.mtp.is_some_and(|m| !m.shortcut)
            && hp.attn.indexer.top_k < PROMPTS[2].1,
        &format!("{:?} {:?} {:?} {:?}", hp.attn, hp.gdp, hp.moe, hp.mtp),
    );
    let at = (hp.n_embd, hp.layout.sublayers());
    let tensors = SourceTensors::new(&host_side.source)?;
    let host = Model::bind(hp.clone(), &tensors, Options::default())?;
    let card_side = open(&dir)?;
    let mut card = Body::open(
        Gpu::new()?,
        Folder::new(card_side.header, card_side.source),
        CTX,
        CAP,
    )?;
    println!(
        "{NAME}: flash loaded in {:.1} s: {} sublayers, resident {} bytes",
        t0.elapsed().as_secs_f64(),
        at.1,
        card.resident_bytes()
    );
    let mut last = None;
    let mut judged = 0;
    for (prompt, n) in PROMPTS {
        let ids = ids_of(n, hp.n_vocab);
        let (outs, fed) = host_walk(&host, &ids, None)?;
        let forced_routes = outs.iter().map(routes).collect::<Result<Vec<_>, _>>()?;
        let forced = walk(&mut card, at, (&ids, &fed), Arm::Forced, &forced_routes)?;
        for (k, (s, o)) in forced.iter().zip(&outs).enumerate() {
            let d = dist(&hp, s, o, n - 1 + k)?;
            judged += judge(&mut ck, &format!("{prompt}_Forced_pass{k}"), &d);
        }
        if last.is_none() {
            nan_is_far(&mut ck, &hp, &forced[0], &outs[0], n - 1)?;
        }
        let free = walk(&mut card, at, (&ids, &fed), Arm::Free, &forced_routes)?;
        let (mut other, mut rows) = (0, 0);
        for (s, o) in free.iter().zip(&outs) {
            let p = picks(
                o.taps.as_ref().ok_or("a host pass without taps")?,
                &s.routes,
            )?;
            other += p.other;
            rows += p.rows;
        }
        println!(
            "{prompt}_Free: {} of {rows} rows pick the host's set (information)",
            rows - other
        );
        card.reset()?;
        Body::prompt(&mut card, &ids)?;
        for (k, s) in free.iter().enumerate() {
            if k > 0 {
                card.step(&[fed[k - 1]])?;
            }
            let (same, d) = bits(&card.logits()?, &s.logits);
            ck.line(
                &format!("{prompt}_graph_pass{k}"),
                same,
                &format!("logits bit for bit the free arm's (max |delta| {d:.2e})"),
            );
        }
        last = Some((ids, fed));
    }
    ck.line(
        "rows_judged",
        judged > 0,
        &format!(
            "{judged} rows of picks have a margin above {}",
            BANDS.router_margin
        ),
    );
    let (ids, fed) = last.ok_or("no prompt ran")?;
    let mut singles = ids[..SINGLES]
        .iter()
        .map(|&id| One::of(&host, &hp, id))
        .collect::<Result<Vec<_>, _>>()?;
    drop(host);
    mutants(&mut ck, &hp, &tensors, &mut card, (&ids, &fed))?;
    drop(card);
    let rounded = RoundedHead(&tensors);
    let reference = Model::bind(hp.clone(), &rounded, Options::default())?;
    for one in &mut singles {
        one.rounded = single(&reference, one.id)?.logits;
    }
    drop(reference);
    let zeroed = Halved {
        inner: &rounded,
        stem: "ffn_down_exps.weight",
        cols: false,
    };
    let defect = Model::bind(hp.clone(), &zeroed, Options::default())?;
    for one in &mut singles {
        one.defect = moe_updates(&hp, single(&defect, one.id)?)?;
    }
    drop(defect);
    placed(&mut ck, &dir, &ids[..64], &singles)?;
    ck.summary(t0.elapsed().as_secs_f64());
    Ok(ck.failed)
}

/// A one-id prompt and the host's routes for it, which a load is forced to take: its logits then differ from the host's by
/// arithmetic alone.
struct One {
    id: u32,
    /// The host's picks and weights, `[blocks][N_USED]`, as `PlacedTaps::force` takes them.
    routes: (Vec<u32>, Vec<f32>),
    /// The host's router rows, by sublayer: each with its margin, what the card's own picks are held to.
    router: Vec<RouterTap>,
    /// The host's logits over the file's head, and over the head a placed load stores ([`RoundedHead`]).
    logits: Vec<f32>,
    rounded: Vec<f32>,
    /// What the host's `E` sublayers wrote, by sublayer, and what they do with the second half of every expert stack's down
    /// rows zero.
    moe: Vec<(usize, Vec<f32>)>,
    defect: Vec<(usize, Vec<f32>)>,
}

impl One {
    fn of(host: &Model<'_>, hp: &Hparams, id: u32) -> Result<Self, GateError> {
        let out = single(host, id)?;
        let mut by_sublayer = routes(&out)?;
        let blocks = hp.layout.blocks();
        let n = blocks.len() * N_USED;
        let mut forced = (vec![0; n], vec![0.0; n]);
        for (b, block) in blocks.iter().enumerate() {
            let Some((ids, weights)) = block.ffn_at.and_then(|at| by_sublayer.remove(&at)) else {
                continue;
            };
            let at = b * N_USED..(b + 1) * N_USED;
            forced.0[at.clone()].copy_from_slice(&ids);
            forced.1[at].copy_from_slice(&weights);
        }
        if !by_sublayer.is_empty() {
            return Err("a routed sublayer no block of the layout names".into());
        }
        let router = out
            .taps
            .as_ref()
            .ok_or("a host pass without taps")?
            .router
            .clone();
        Ok(Self {
            id,
            routes: forced,
            router,
            logits: out.logits.clone(),
            rounded: Vec::new(),
            moe: moe_updates(hp, out)?,
            defect: Vec::new(),
        })
    }
}

/// What the `E` sublayers of a host pass wrote, by sublayer.
fn moe_updates(hp: &Hparams, out: Out) -> Result<Vec<(usize, Vec<f32>)>, GateError> {
    let mut taps = out.taps.ok_or("a host pass without taps")?;
    let at = hp.layout.blocks().iter().filter(|b| b.ffn == Ffn::Moe);
    Ok(at
        .filter_map(|b| b.ffn_at)
        .map(|at| (at, std::mem::take(&mut taps.update[at])))
        .collect())
}

/// The host's pass of `id` alone.
fn single(host: &Model<'_>, id: u32) -> Result<Out, GateError> {
    let capture = Capture {
        taps: true,
        all_positions: false,
    };
    Ok(host.pass(&mut host.new_session(), &[id], capture)?)
}

/// The card's own picks of `one`'s row, `[blocks][N_USED]`, against the host's, added to `p`: block by block, up to the
/// first whose set differs. Past it the card's streams are not the host's, so its later rows are other rows.
fn own_picks(
    p: &mut Picks,
    hp: &Hparams,
    one: &One,
    (ids, weights): (&[u32], &[f32]),
) -> Result<(), GateError> {
    let (ids, _) = ids.as_chunks::<N_USED>();
    let (weights, _) = weights.as_chunks::<N_USED>();
    for (b, block) in hp.layout.blocks().iter().enumerate() {
        let Some(tap) = one.router.iter().find(|t| Some(t.sublayer) == block.ffn_at) else {
            continue;
        };
        let (Some(row), Some(ids), Some(weights)) = (tap.rows.first(), ids.get(b), weights.get(b))
        else {
            return Err(format!("block {b}: no row of picks").into());
        };
        let judged = row.margin > BANDS.router_margin;
        p.rows += 1;
        p.judged += usize::from(judged);
        let Some(gap) = pick_weights((&ids[..], &weights[..]), (&row.ids, &row.weights)) else {
            p.other += 1;
            p.wrong += usize::from(judged);
            p.other_margin = p.other_margin.max(row.margin);
            break;
        };
        p.weight = p.weight.max(gap);
    }
    Ok(())
}

/// Each of `singles` from a reset on a load with experts on the host. First on the card's own routes, its picks against
/// the host's ([`own_picks`]). Then with the host's routes forced: what its `E` sublayers wrote and its logits, over the
/// head that load stores, in the forced arm's bands of the host's.
fn ones(
    ck: &mut Checks,
    hp: &Hparams,
    model: &mut GpuModel<Body>,
    singles: &[One],
) -> Result<(), GateError> {
    let (dim, sublayers) = (hp.n_embd, hp.layout.sublayers());
    {
        let (gpu, _, body) = model.body_parts(NAME)?;
        body.arm_taps(gpu, (sublayers, STREAMS), false)?;
    }
    model.capture_step()?;
    let mut own = Picks::default();
    for one in singles {
        model.reset()?;
        model.step(&[one.id])?;
        let read = model.body(NAME)?.read_taps(model.gpu().stream())?;
        own_picks(&mut own, hp, one, (&read.ids, &read.weights))?;
    }
    ck.line(
        "placed_own_picks_judged",
        own.judged > 0 && own.wrong == 0,
        &format!(
            "the card's own routes: {} of {} rows of margin above {} pick another set; {} of {} rows in all, at margins up \
             to {:.3e}",
            own.wrong, own.judged, BANDS.router_margin, own.other, own.rows, own.other_margin
        ),
    );
    let class = "placed_own_route_weights";
    ck.band(class, class, own.weight, BANDS.weight_max_abs);
    {
        let (gpu, _, body) = model.body_parts(NAME)?;
        body.arm_taps(gpu, (sublayers, STREAMS), true)?;
    }
    model.capture_step()?;
    let (mut worst, mut worst_moe, mut least) = (0f64, 0f64, f64::INFINITY);
    for one in singles {
        model.reset()?;
        {
            let (gpu, _, body) = model.body_parts(NAME)?;
            let (ids, weights) = &one.routes;
            body.taps_mut()?.force(gpu.stream(), ids, weights)?;
        }
        model.step(&[one.id])?;
        let got = model.logits()?;
        let own = max_abs(&got, &one.rounded);
        let wrote = model.body(NAME)?.read_taps(model.gpu().stream())?.update;
        let moe = |host: &[(usize, Vec<f32>)]| {
            host.iter()
                .map(|(at, row)| rel(&wrote[at * dim..(at + 1) * dim], row).1)
                .fold(0.0, farther)
        };
        let (d, out) = (moe(&one.moe), moe(&one.defect));
        worst = farther(worst, own);
        worst_moe = farther(worst_moe, d);
        least = least.min(out);
        println!(
            "flash_placed_single id {}: logit max |delta| {own:.3e}, over the file's head {:.3e}; E update l2 {d:.3e}, \
             against half the experts out {out:.3e}",
            one.id,
            max_abs(&got, &one.logits)
        );
    }
    let class = "placed_singles_logit_max_abs";
    ck.band(class, class, worst, BANDS.logit_max_abs);
    let class = "placed_singles_update_moe_l2";
    ck.band(class, class, worst_moe, BANDS.update_moe_l2);
    ck.line(
        "failfirst_placed_half_the_experts_out",
        least > BANDS.update_moe_l2,
        &format!("{class} red against the defect on every id: the least {least:.3e}"),
    );
    Ok(())
}

/// The host forward with one rule left out each against the card: a clause of the last prompt must be red.
fn mutants<'s>(
    ck: &mut Checks,
    hp: &Hparams,
    tensors: &impl Tensors<'s>,
    card: &mut GpuModel<Body>,
    (ids, fed): (&[u32], &[u32]),
) -> Result<(), GateError> {
    let at = (hp.n_embd, hp.layout.sublayers());
    let mut scored = hp.clone();
    scored.moe.bias_space = BiasSpace::Score;
    let halved = |stem, cols| Halved {
        inner: tensors,
        stem,
        cols,
    };
    for name in [
        "bias_in_score_space",
        "query_heads_16_to_31_out",
        "index_heads_4_to_7_out",
    ] {
        let m = match name {
            "bias_in_score_space" => Model::bind(scored.clone(), tensors, Options::default())?,
            "query_heads_16_to_31_out" => Model::bind(
                hp.clone(),
                &halved(names::ATTN_OUTPUT, true),
                Options::default(),
            )?,
            _ => Model::bind(
                hp.clone(),
                &halved(names::INDEXER_W, false),
                Options::default(),
            )?,
        };
        let (outs, _) = host_walk(&m, ids, Some(fed))?;
        let forced = outs.iter().map(routes).collect::<Result<Vec<_>, _>>()?;
        let seen = walk(card, at, (ids, fed), Arm::Forced, &forced)?;
        let d = dist(hp, &seen[0], &outs[0], ids.len() - 1)?;
        let (red, clause) = match name {
            "bias_in_score_space" => (d.picks.wrong > 0, "picks_judged"),
            _ => (
                d.past_cut.is_some_and(|v| v > BANDS.update_past_cut_l2),
                "update_past_cut_l2",
            ),
        };
        ck.line(
            &format!("failfirst_{name}"),
            red,
            &format!(
                "{clause} red against the defect: {} of {} judged rows pick another set, the attention's update l2 {:.3e}",
                d.picks.wrong,
                d.picks.judged,
                d.past_cut.unwrap_or(0.0)
            ),
        );
    }
    Ok(())
}

/// What a pass of the draft leaves: its id and the id's probability, its output row and its cache's value rows.
struct DraftPass {
    id: u32,
    p: Option<u32>,
    out: Vec<f32>,
    values: Vec<f32>,
}

/// One draft pass over the rows of positions `at ..`, row `i` reading the id `next[i]`.
fn draft_pass(model: &mut GpuModel<Body>, at: usize, next: &[u32]) -> Result<DraftPass, GateError> {
    let (ids, p) = Body::draft_while(model, at as u32, next, 1, |_| true)?;
    let (gpu, _, body) = model.body_parts(NAME)?;
    let draft = body.draft_mut()?;
    Ok(DraftPass {
        id: ids[0],
        p: p[0].map(f32::to_bits),
        out: draft.read_last(gpu)?.0,
        values: draft.value_rows(gpu, at + next.len())?,
    })
}

/// `draft_replay`: the captured passes of 1 to [`DRAFT_K`] + 1 rows against the launches over the last rows of the prompt
/// `ids`, whose greedy next id is `first`. Between the two a pass of other ids goes over the same rows, so a row the
/// captured pass does not write holds none of the launches' values.
fn draft_replays(
    ck: &mut Checks,
    model: &mut GpuModel<Body>,
    ids: &[u32],
    first: u32,
) -> Result<(), GateError> {
    let captured = model.body_parts(NAME)?.2.draft_mut()?.captured_rows();
    let set = |model: &mut GpuModel<Body>, eager: bool, mutant: Option<Mutant>| {
        model.body_parts(NAME).and_then(|(_, _, b)| {
            let draft = b.draft_mut()?;
            draft.set_eager(eager);
            draft.set_mutant(mutant);
            Ok(())
        })
    };
    for m in 1..=DRAFT_K + 1 {
        let at = ids.len() - m;
        let mut next = ids[at + 1..].to_vec();
        next.push(first);
        let other: Vec<u32> = next.iter().map(|id| id ^ 1).collect();
        let mut arm = |mutant: Option<Mutant>| -> Result<(DraftPass, DraftPass), GateError> {
            set(model, true, None)?;
            let launches = draft_pass(model, at, &next)?;
            draft_pass(model, at, &other)?;
            set(model, false, mutant)?;
            let replay = draft_pass(model, at, &next);
            set(model, false, None)?;
            Ok((launches, replay?))
        };
        let same = |(a, b): &(DraftPass, DraftPass)| {
            let (out, d_out) = bits(&b.out, &a.out);
            let (values, d_values) = bits(&b.values, &a.values);
            let ok = (b.id, b.p) == (a.id, a.p) && out && values;
            (ok, d_out, d_values)
        };
        let (ok, out, values) = same(&arm(None)?);
        ck.line(
            &format!("draft_replay_{m}_bits"),
            ok && captured >= m,
            &format!(
                "a captured pass of {m} rows ({captured} captured) against its launches: output row max |delta| \
                 {out:.2e}, value rows {values:.2e}"
            ),
        );
        if m > 1 {
            let (ok, out, values) = same(&arm(Some(Mutant::ShortReplay))?);
            ck.line(
                &format!("failfirst_draft_replay_{m}_short"),
                !ok,
                &format!(
                    "the captured pass of {} rows in its place: output row max |delta| {out:.2e}, value rows \
                     {values:.2e} red",
                    m - 1
                ),
            );
        }
    }
    Ok(())
}

/// A load with half the experts on the host that drafts with the folder's next-token block: its greedy windows against
/// its plain walk, its captured draft passes against their launches, then its one-id steps against the host's (`singles`).
fn placed(ck: &mut Checks, dir: &Path, ids: &[u32], singles: &[One]) -> Result<(), GateError> {
    let block =
        draft_source(dir, Ask::default())?.ok_or("the Flash fixture holds no next-token block")?;
    let side = open(dir)?;
    let hp = Hparams::read(&side.header).map_err(|e| format!("{NAME}: header: {e}"))?;
    let mut inputs = plan_inputs_drafted(&side.header, CAP, DRAFT_K + 1)?;
    inputs.room = workstation::host_available_read()?;
    let machine = workstation::plan_on(gate_card::room()?, inputs.model.layers);
    let half = PlanLevers {
        card_experts_cap: Some(HALF),
        ..PlanLevers::default()
    };
    let plan = inputs.plan(&machine, CTX as u64, &half)?;
    let forms = plan.model.requantized();
    ck.line(
        "placed_head_form",
        forms
            .iter()
            .map(ToString::to_string)
            .eq([HEAD_FORM.to_owned()]),
        &format!("the plan requantizes {forms:?}"),
    );
    let host = bloomery_levers::at_main(&[])?.host();
    let load = Folder::new(side.header, side.source);
    let mut model = Body::open_placed(load, (&plan, &inputs), 0, host, (CTX, CAP))?;
    {
        let (gpu, w, body) = model.body_parts(NAME)?;
        body.arm_verify(gpu, DRAFT_K + 1)?;
        body.arm_verify_heads(gpu, w, DRAFT_K + 1)?;
    }
    Body::arm_draft(&mut model, (&hp, &block), (CTX, inputs.prompt_reserve))?;
    let mut start = |m: &mut GpuModel<Body>| {
        m.reset()?;
        Body::prompt(m, ids)
    };
    let plain = greedy_steps(&mut model, &mut start, DRAFT_IDS)?;
    let (got, acc) = greedy_mtp(&mut model, &mut start, DRAFT_IDS, (DRAFT_K, None))?;
    let diff = got.ids.iter().zip(&plain.ids).position(|(a, b)| a != b);
    ck.line(
        "draft_greedy",
        diff.is_none() && got.ids.len() == plain.ids.len(),
        &format!(
            "{} windows of {DRAFT_K} drafts, kept {:?} ({acc:?}); first id off at {diff:?}",
            got.windows, got.kept
        ),
    );
    let (same, d) = bits(&got.logits, &plain.logits);
    ck.line(
        "draft_next_step_bits",
        same,
        &format!("the step after the walk bit for bit (max |delta| {d:.2e})"),
    );
    let first = start(&mut model)?;
    draft_replays(ck, &mut model, ids, first)?;
    // The taps stay armed and hold one row, so no pass of more rows comes after them.
    ones(ck, &hp, &mut model, singles)
}
