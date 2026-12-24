//! The `mistral5` host forward (`model::arch::mistral5::forward`) against the oracle's taps: the checkpoint folder opened through the
//! front door (`folder::open_untokenized`) in its own words (`Stored`, what the taps multiply by), every dense tensor widened to f32 and the MXFP4 expert stacks kept as stored, then the
//! prompt pass and four decode steps of each oracle prompt, compared with `tools/ref/mistral5/dump_taps.py`'s taps.
//!
//! Every test here is `#[ignore]`d: it needs a folder and a tap set by path, which the tree never carries.
//!
//! ```text
//! BLOOMERY_M5_FOLDER=/models/fixtures/mistral5-cut BLOOMERY_M5_TAPS=/root/chonk/oracle/taps/cut \
//!   cargo test -p bloomery-model-hf --release --test mistral5_host -- --ignored --nocapture
//! BLOOMERY_M5_FOLDER=/models/NemoChonk-Nano-95B-A7B-Preview BLOOMERY_M5_TAPS=/root/chonk/oracle/taps/real ...
//! ```
//!
//! `BLOOMERY_M5_PROMPTS` (default `p8,p64,p300`) picks the prompts; the first one is also run as steps and must equal its pass bit for bit
//! (up to 512 ids; `BLOOMERY_M5_REPLAY=on|off` overrides). The residual streams' rounding is read from each tap manifest (`path.streams`), so one
//! run follows whichever set the oracle made.
//!

use std::path::{Path, PathBuf};
use std::time::Instant;

use model::arch::mistral5::attn;
use model::arch::mistral5::forward::{Capture, Model, Options, Out, SourceTensors, Taps, Tensors};
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::names;
use model::arch::mistral5::spec::Mixer;
use model::arch::mistral5::wide::Precision;
use model::part::Part;
use model_hf::arch::mistral5::Stored;
use model_hf::folder::{self, Ask};
use safetensors::{Dtype, Safetensors};

/// One tap file and its manifest.
struct Oracle {
    st: Safetensors,
    manifest: serde_json::Value,
}

impl Oracle {
    fn open(dir: &Path, prompt: &str) -> Oracle {
        let st = Safetensors::open(&dir.join(format!("{prompt}.safetensors")))
            .unwrap_or_else(|e| panic!("{}/{prompt}.safetensors: {e}", dir.display()));
        let text = std::fs::read_to_string(dir.join(format!("{prompt}.json")))
            .unwrap_or_else(|e| panic!("{}/{prompt}.json: {e}", dir.display()));
        Oracle {
            st,
            manifest: serde_json::from_str(&text).expect("a manifest is JSON"),
        }
    }

    fn f32s(&self, name: &str) -> Vec<f32> {
        let raw = self
            .st
            .raw(name)
            .unwrap_or_else(|e| panic!("tap {name}: {e}"));
        safetensors::f32_values(name, &raw).unwrap_or_else(|e| panic!("tap {name}: {e}"))
    }

    fn i32s(&self, name: &str) -> Vec<i32> {
        let raw = self
            .st
            .raw(name)
            .unwrap_or_else(|e| panic!("tap {name}: {e}"));
        raw.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()
    }

    fn has(&self, name: &str) -> bool {
        self.st.entry(name).is_some()
    }

    fn usize_of(&self, key: &str) -> usize {
        self.manifest[key]
            .as_u64()
            .unwrap_or_else(|| panic!("manifest has no integer {key}")) as usize
    }

    /// The residual precision the taps were made with.
    fn residual(&self) -> Precision {
        match self.manifest["path"]["streams"].as_str() {
            Some("bfloat16") => Precision::Bf16Served,
            Some("float32") => Precision::F32,
            other => panic!("manifest path.streams is {other:?}: neither bfloat16 nor float32"),
        }
    }

    fn moe_tags(&self) -> Vec<usize> {
        self.manifest["moe_tags"]
            .as_array()
            .expect("manifest moe_tags")
            .iter()
            .map(|v| v.as_u64().expect("a sublayer index") as usize)
            .collect()
    }
}

/// Worst relative differences of two vectors: `max |a - b| / max |b|` and `|a - b|_2 / |b|_2`.
fn rel(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "tap lengths");
    let (mut dmax, mut bmax, mut d2, mut b2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        dmax = dmax.max(d.abs());
        bmax = bmax.max(f64::from(y).abs());
        d2 += d * d;
        b2 += f64::from(y) * f64::from(y);
    }
    (dmax / bmax.max(1e-30), (d2 / b2.max(1e-30)).sqrt())
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += f64::from(x) * f64::from(y);
        aa += f64::from(x) * f64::from(x);
        bb += f64::from(y) * f64::from(y);
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// The ids of the 20 largest logits, largest first, ties to the lower id.
fn top20(logits: &[f32]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| {
        logits[b as usize]
            .total_cmp(&logits[a as usize])
            .then(a.cmp(&b))
    });
    order.truncate(20);
    order
}

/// What one pass measured against its taps.
#[derive(Debug, Default)]
struct PassStats {
    /// Worst `|a - b|_2 / |b|_2` over the sublayers' residuals (and its sublayer), and the same for `max |a - b| / max |b|`.
    resid_l2: (f64, usize),
    resid_max: (f64, usize),
    /// The residuals' `l2` at every sublayer.
    resid_by_sublayer: Vec<f64>,
    /// The same for what each sublayer wrote, over the `E` sublayers and over the others.
    update_moe_l2: (f64, usize),
    update_other_l2: (f64, usize),
    hidden_l2: f64,
    cosine: f64,
    logit_max_abs: f64,
    top1: bool,
    /// Own top-20 ids that are in the oracle's top 20.
    top20_overlap: usize,
    /// Oracle's top-1 less top-2 logit.
    oracle_gap: f64,
    /// Router rows compared, rows whose pick sets equal the oracle's, and the oracle's margin of each row that differs.
    rows: usize,
    /// Rows whose oracle margin is above the band's: the ones a pick is judged on.
    judged_rows: usize,
    equal_rows: usize,
    differing: Vec<f32>,
    /// Worst `|own margin - oracle margin|` over all rows: a sample of the keys' noise (a margin is a difference of two keys).
    margin_noise: f64,
    /// Worst weight difference, by expert, over rows whose picks are equal.
    weight_max_abs: f64,
}

/// Compares the last-position taps of one pass.
fn compare(
    own: &Out,
    taps: &Taps,
    oracle: &Oracle,
    pass: usize,
    tags: &[usize],
    judged_above: f32,
) -> PassStats {
    let mut s = PassStats::default();
    let key = |what: &str| format!("pass{pass}.{what}");
    let resid = oracle.f32s(&key("resid"));
    let update = oracle.f32s(&key("update"));
    let (d, row) = (3072, 3 * 3072);
    for (i, own_resid) in taps.resid.iter().enumerate() {
        let (mx, l2) = rel(own_resid, &resid[i * row..(i + 1) * row]);
        s.resid_by_sublayer.push(l2);
        if l2 > s.resid_l2.0 {
            s.resid_l2 = (l2, i);
        }
        if mx > s.resid_max.0 {
            s.resid_max = (mx, i);
        }
        let (_, ul2) = rel(&taps.update[i], &update[i * d..(i + 1) * d]);
        let worst = if tags.contains(&i) {
            &mut s.update_moe_l2
        } else {
            &mut s.update_other_l2
        };
        if ul2 > worst.0 {
            *worst = (ul2, i);
        }
    }
    s.hidden_l2 = rel(&own.final_hidden, &oracle.f32s(&key("final_hidden"))).1;
    let want = oracle.f32s(&key("logits"));
    s.cosine = cosine(&own.logits, &want);
    s.logit_max_abs = own
        .logits
        .iter()
        .zip(&want)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max);
    let (mine, theirs) = (top20(&own.logits), oracle.i32s(&key("top20_ids")));
    s.top1 = i64::from(mine[0]) == i64::from(theirs[0]);
    s.top20_overlap = mine
        .iter()
        .filter(|&&i| theirs.contains(&(i as i32)))
        .count();
    let tv = oracle.f32s(&key("top20_val"));
    s.oracle_gap = f64::from(tv[0] - tv[1]);

    for (k, &tag) in tags.iter().enumerate() {
        let ids = oracle.i32s(&key(&format!("router_ids.{tag}")));
        let w = oracle.f32s(&key(&format!("router_w.{tag}")));
        let margin = oracle.f32s(&key(&format!("router_margin.{tag}")));
        let mine = &taps.router[k];
        assert_eq!(mine.sublayer, tag, "router taps are in pattern order");
        assert_eq!(mine.rows.len(), margin.len(), "router rows of {tag}");
        for (t, own_row) in mine.rows.iter().enumerate() {
            s.rows += 1;
            s.judged_rows += usize::from(margin[t] > judged_above);
            s.margin_noise = s
                .margin_noise
                .max(f64::from((own_row.margin - margin[t]).abs()));
            let want_ids = &ids[t * 10..(t + 1) * 10];
            let want_w = &w[t * 10..(t + 1) * 10];
            let mut a: Vec<i32> = own_row.ids.iter().map(|&i| i as i32).collect();
            let mut b = want_ids.to_vec();
            a.sort_unstable();
            b.sort_unstable();
            if a == b {
                s.equal_rows += 1;
                for (id, ow) in own_row.ids.iter().zip(&own_row.weights) {
                    let at = want_ids
                        .iter()
                        .position(|&e| e == *id as i32)
                        .expect("equal sets");
                    s.weight_max_abs = s.weight_max_abs.max(f64::from((ow - want_w[at]).abs()));
                }
            } else {
                s.differing.push(margin[t]);
            }
        }
    }
    s
}

/// The bands. A tap set is the reference's own run: bf16 linear outputs, MXFP8 activation quantization, bf16 residual streams; this
/// forward keeps f32 in the matrix products, does not quantize activations, and rounds only where the owners' references round,
/// so the two differ by rounding alone. The oracle measured how far rounding alone moves its own numbers (its variants, each
/// against its main `real` taps, maxima over p8/p64/p300 and passes 0..4, computed from the tap files): fp32 streams give residual
/// `l2` 0.321, update `l2` 0.384, logit max |delta| 1.258, cosine 0.99698, final-hidden `l2` 0.120; activation quantization off
/// 0.202 / 0.283 / 0.997 / 0.99764 / 0.071; bf16 inside the experts 0.202 / 0.306 / 1.405 / 0.99427 / 0.087. Rounding noise grows
/// with depth (a 72-sublayer pass has 28 MoE blocks whose 10th pick flips with the noise), so a folder of at most 8 sublayers (the
/// cut) and a whole one have their own table. Each constant is the largest value this forward measured in that tier (run lines in
/// the round report; `measured` beside each) times 1.5, rounded up, except where a derivation is given; it sits inside the
/// oracle's own variant spread above and far below what a mutant reaches (the oracle's mutants on the same inputs, first 7
/// sublayers of p8: residual `l2` 0.43..0.67 for the GDP step count; `E` update `l2` 0.80..1.00, logit cosine 0.77..0.85 and
/// logit max |delta| above 10 for the nibble order and the shortcut row).
///
/// What the bands cannot see (derived from the constants here, not a defect that was run): `resid_l2` keeps 0.30 - 0.1997 = 0.10 of
/// headroom over the real run, so a defect that moves the worst residual by less than that (a norm `eps`, a slightly wrong
/// retention) passes, where the oracle's mutants above (0.43 and up) do not. `router_margin` leaves 28 of the real run's 10752 rows
/// (0.26 %) to judge the picks on, so a defect that shifts the router keys by less than the margin 0.1 shows in no pick and only in
/// the residual and update bands, once it compounds. Nothing here reaches the indexer or the top-k: every prompt of p8, p64 and p300
/// (8, 64 and 300 tokens, asserted in `tools/ref/mistral5/dump_taps.py`, and 4 decode steps) is shorter than `top_k` 2048 (Nano's
/// `attn::Shape::NANO`), where [`select_top_k`] lists every row, so the indexer's scores never change a logit. That clause is the
/// attention layer's own tests (`arch::mistral5::attn`).
///
/// [`select_top_k`]: model::arch::mistral5::attn::select_top_k
struct Bands {
    /// Worst residual `l2` over the sublayers. measured: cut 2.70e-2, real 1.997e-1.
    resid_l2: f64,
    /// Worst `E` sublayer update `l2` (a flipped 10th pick moves it). measured: cut 1.23e-1, real 2.804e-1.
    update_moe_l2: f64,
    /// Worst non-`E` sublayer update `l2`. measured: cut 1.06e-1, real 2.407e-1.
    update_other_l2: f64,
    /// Final hidden `l2`. measured: cut 2.27e-2, real 7.84e-2.
    hidden_l2: f64,
    /// Logit cosine, at least. measured: cut 0.999478, real 0.998039; the band keeps twice the measured `1 - cos`.
    cosine_min: f64,
    /// Logit max |delta|. measured: cut 0.176, real 1.131.
    logit_max_abs: f64,
    /// The top-1 is judged where the oracle's top-1 less top-2 logit is above this: a flip needs the two logits to move toward
    /// each other, so a gap above twice the measured max |delta| (cut 0.176, real 1.131) cannot flip.
    top1_gap: f64,
    /// Own top-20 ids in the oracle's top 20, at least. measured: cut 19, real 18 (the oracle's variants: 18..20).
    top20_min: usize,
    /// A router row is judged where the oracle's 10th/11th key margin is above this. The largest oracle margin of a row whose
    /// picks flipped is cut 2.8e-3 (4.3e-3 on the fp32-streams taps), real 6.16e-2; the largest `|own margin - oracle margin|`
    /// (the keys' noise as a difference of two keys) is cut 4.7e-3, real 1.0e-1. Cut: 0.01, 2.3 times the largest flip. Real:
    /// 0.1, 1.6 times the largest flip and equal to the noise maximum, so what is judged is the tail (28 rows of 10752 over the five
    /// passes of the three prompts; 19 of 384 on the cut).
    router_margin: f32,
    /// Worst router weight difference by expert over rows with equal picks. measured: cut 2.33e-2, real 1.96e-1.
    weight_max_abs: f64,
}

impl Bands {
    const CUT: Bands = Bands {
        resid_l2: 0.04,
        update_moe_l2: 0.19,
        update_other_l2: 0.16,
        hidden_l2: 0.035,
        cosine_min: 0.9990,
        logit_max_abs: 0.27,
        top1_gap: 0.36,
        top20_min: 17,
        router_margin: 0.01,
        weight_max_abs: 0.035,
    };
    const REAL: Bands = Bands {
        resid_l2: 0.30,
        update_moe_l2: 0.42,
        update_other_l2: 0.37,
        hidden_l2: 0.12,
        cosine_min: 0.9960,
        logit_max_abs: 1.7,
        top1_gap: 2.3,
        top20_min: 16,
        router_margin: 0.1,
        weight_max_abs: 0.3,
    };

    /// PIN(2026-12-18): a whole model on a prompt longer than `dsa.topk` ids. Only the top-1 rule is judged. The bands above come from prompts of at
    /// most 300 ids, where a tap set repeats itself bit for bit; past `dsa.topk` positions the oracle's own top-k kernel returns each
    /// list in another order (and, at a tied k-th score, another subset) on every call, and a rerun of the oracle moves its own
    /// numbers about as far as the host is from it. Measured at 2,500 ids, pass 0, with the gate's statistics (`tap_spread.py`):
    ///
    /// | against the oracle's | resid | E update | other update | hidden | cosine | max abs |
    /// |---|---|---|---|---|---|---|
    /// | its own rerun | 0.330 | 0.419 | 0.417 | 0.248 | 0.99555 | 2.401 |
    /// | activation quantization off | 0.322 | 0.494 | 0.332 | 0.273 | 0.99366 | 3.062 |
    /// | the host | 0.352 | 0.527 | 0.944 | 0.304 | 0.99413 | 2.818 |
    ///
    /// The host is between the two spreads or within 11 % of the larger on every line but the `*` update at sublayer 57 (0.944 against
    /// 0.417 and 0.332; the per-layer test, which gives the host the oracle's own inputs, measures 0.068 for that layer's last row), so no
    /// residual, update, cosine, logit or router band can tell a defect from the oracle's own noise here; the per-layer test
    /// (`host_indexer_against_the_taps`) is the sharp one for the `*` layers, and the E, M and dense sublayers past the cut's seven are
    /// not covered at long positions by anything that gives the host the oracle's inputs. The top-1 is judged where the oracle's gap
    /// is above twice the largest logit spread measured between two oracle realizations (2 x 3.062 = 6.12, rounded up). That spread was
    /// measured at 2,500 ids only. Of the five passes at 5,000 ids none has a gap above it (pass 0: 6.057), so there the tier judges nothing.
    const LONG: Bands = Bands {
        resid_l2: f64::INFINITY,
        update_moe_l2: f64::INFINITY,
        update_other_l2: f64::INFINITY,
        hidden_l2: f64::INFINITY,
        cosine_min: 0.0,
        logit_max_abs: f64::INFINITY,
        top1_gap: 6.2,
        top20_min: 0,
        router_margin: f32::INFINITY,
        weight_max_abs: f64::INFINITY,
    };

    /// The table of a folder of `sublayers` sublayers and a prompt of `ids` ids, `top_k` being `dsa.topk`.
    fn of(sublayers: usize, ids: usize, top_k: usize) -> &'static Bands {
        if sublayers <= 8 {
            &Bands::CUT
        } else if ids > top_k {
            &Bands::LONG
        } else {
            &Bands::REAL
        }
    }
}

/// The band violations of one pass, as text.
fn judge(b: &Bands, prompt: &str, pass: usize, s: &PassStats) -> Vec<String> {
    let mut v = Vec::new();
    let mut check = |bad: bool, what: String| {
        if bad {
            v.push(format!("[{prompt} pass{pass}] {what}"));
        }
    };
    check(
        s.resid_l2.0 > b.resid_l2,
        format!(
            "residual l2 {:.3e} at sublayer {} > {}",
            s.resid_l2.0, s.resid_l2.1, b.resid_l2
        ),
    );
    check(
        s.update_moe_l2.0 > b.update_moe_l2,
        format!(
            "E update l2 {:.3e} at sublayer {} > {}",
            s.update_moe_l2.0, s.update_moe_l2.1, b.update_moe_l2
        ),
    );
    check(
        s.update_other_l2.0 > b.update_other_l2,
        format!(
            "update l2 {:.3e} at sublayer {} > {}",
            s.update_other_l2.0, s.update_other_l2.1, b.update_other_l2
        ),
    );
    check(
        s.hidden_l2 > b.hidden_l2,
        format!("final hidden l2 {:.3e} > {}", s.hidden_l2, b.hidden_l2),
    );
    check(
        s.cosine < b.cosine_min,
        format!("logit cosine {:.6} < {}", s.cosine, b.cosine_min),
    );
    check(
        s.logit_max_abs > b.logit_max_abs,
        format!(
            "logit max |delta| {:.3} > {}",
            s.logit_max_abs, b.logit_max_abs
        ),
    );
    check(
        !s.top1 && s.oracle_gap > b.top1_gap,
        format!(
            "top-1 differs where the oracle's gap is {:.3} > {}",
            s.oracle_gap, b.top1_gap
        ),
    );
    check(
        s.top20_overlap < b.top20_min,
        format!("top-20 overlap {}/20 < {}", s.top20_overlap, b.top20_min),
    );
    let judged = s.differing.iter().filter(|&&m| m > b.router_margin).count();
    check(
        judged > 0,
        format!(
            "{judged} router rows differ where the oracle's margin is above {}",
            b.router_margin
        ),
    );
    check(
        s.weight_max_abs > b.weight_max_abs,
        format!(
            "router weight |delta| {:.2e} > {}",
            s.weight_max_abs, b.weight_max_abs
        ),
    );
    v
}

fn paths() -> (PathBuf, PathBuf, Vec<String>) {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let prompts =
        std::env::var("BLOOMERY_M5_PROMPTS").unwrap_or_else(|_| "p8,p64,p300".to_string());
    (
        PathBuf::from(var("BLOOMERY_M5_FOLDER")),
        PathBuf::from(var("BLOOMERY_M5_TAPS")),
        prompts.split(',').map(str::to_string).collect(),
    )
}

fn print_stats(prompt: &str, pass: usize, s: &PassStats, wall: f64, n: usize) {
    let hard = |th: f32| s.differing.iter().filter(|&&m| m >= th).count();
    let worst_flip = s.differing.iter().copied().fold(0.0f32, f32::max);
    println!(
        "[{prompt} pass{pass}] n={n} wall={wall:.2}s resid_l2={:.3e}@{} resid_max={:.3e}@{} update_l2 moe={:.3e}@{} other={:.3e}@{} \
         hidden_l2={:.3e} cos={:.6} logit_max_abs={:.3} top1={} top20={}/20 oracle_gap={:.3} | router rows={} judged={} equal={} differ={} \
         (oracle margin of a differing row: max {worst_flip:.2e}, >=1e-3: {}, >=3e-3: {}, >=1e-2: {}) margin_noise={:.2e} w_max_abs={:.2e}",
        s.resid_l2.0,
        s.resid_l2.1,
        s.resid_max.0,
        s.resid_max.1,
        s.update_moe_l2.0,
        s.update_moe_l2.1,
        s.update_other_l2.0,
        s.update_other_l2.1,
        s.hidden_l2,
        s.cosine,
        s.logit_max_abs,
        s.top1,
        s.top20_overlap,
        s.oracle_gap,
        s.rows,
        s.judged_rows,
        s.equal_rows,
        s.differing.len(),
        hard(1e-3),
        hard(3e-3),
        hard(1e-2),
        s.margin_noise,
        s.weight_max_abs
    );
    if pass == 0 {
        let per: Vec<String> = s
            .resid_by_sublayer
            .iter()
            .map(|x| format!("{x:.1e}"))
            .collect();
        println!("[{prompt} pass0] resid_l2 by sublayer: {}", per.join(" "));
    }
}

/// Runs every prompt of the oracle against the folder; returns the band violations (empty: green).
fn run_gate() -> Vec<String> {
    let (folder_dir, taps_dir, prompts) = paths();
    let t0 = Instant::now();
    let opened = folder::open_untokenized::<Stored>(&folder_dir, Ask::default())
        .unwrap_or_else(|e| panic!("open {}: {e}", folder_dir.display()));
    let hp = Hparams::read(&opened.header).unwrap_or_else(|e| panic!("header: {e}"));
    let sublayers = hp.layout.sublayers();
    let top_k = hp.attn.indexer.top_k;
    println!(
        "opened {} in {:.1}s: {} blocks, {} sublayers, {} threads",
        folder_dir.display(),
        t0.elapsed().as_secs_f64(),
        hp.n_trunk,
        sublayers,
        threads::pool().threads()
    );
    let first = Oracle::open(&taps_dir, &prompts[0]);
    let options = Options {
        residual: Some(first.residual()),
    };
    let t1 = Instant::now();
    let tensors = SourceTensors::new(&opened.source).expect("plan");
    let model = Model::bind(hp, &tensors, options).unwrap_or_else(|e| panic!("bind: {e}"));
    println!(
        "bound in {:.1}s: {:.1} GB resident, residual {:?}",
        t1.elapsed().as_secs_f64(),
        model.resident_bytes() as f64 / 1e9,
        options.residual
    );

    let mut violations = Vec::new();
    for (pi, prompt) in prompts.iter().enumerate() {
        let oracle = Oracle::open(&taps_dir, prompt);
        assert_eq!(
            Some(oracle.residual()),
            options.residual,
            "{prompt}: the tap sets of one run share a residual precision"
        );
        assert_eq!(
            oracle.usize_of("n_sublayers"),
            sublayers,
            "{prompt}: sublayers"
        );
        let tags = oracle.moe_tags();
        let ids: Vec<u32> = oracle
            .i32s("prompt_ids")
            .iter()
            .map(|&i| i as u32)
            .collect();
        let gen_ids = oracle.i32s("gen_ids");
        let steps = oracle.usize_of("steps");
        let bands = Bands::of(sublayers, ids.len(), top_k);
        let want_all = oracle.has("pass0.resid_all.0");
        let capture = Capture {
            taps: true,
            all_positions: want_all,
        };

        let mut session = model.new_session();
        let t = Instant::now();
        let out = model
            .pass(&mut session, &ids, capture)
            .unwrap_or_else(|e| panic!("{prompt} pass0: {e}"));
        let wall = t.elapsed().as_secs_f64();
        let taps = out.taps.as_ref().expect("taps");
        let stats = compare(&out, taps, &oracle, 0, &tags, bands.router_margin);
        print_stats(prompt, 0, &stats, wall, ids.len());
        println!(
            "[{prompt} pass0] {:.2} tok/s (prompt pass, host f32)",
            ids.len() as f64 / wall
        );
        if want_all {
            // Every position of the p8 pass: each sublayer's streams at each position.
            let all_taps = taps.resid_all.as_ref().expect("all positions");
            let (mut worst, mut at) = (0.0f64, (0, 0));
            for (i, own) in all_taps.iter().enumerate() {
                if own.is_empty() {
                    continue;
                }
                let want = oracle.f32s(&format!("pass0.resid_all.{i}"));
                for p in 0..ids.len() {
                    let r = 3 * 3072;
                    let l2 = rel(&own[p * r..(p + 1) * r], &want[p * r..(p + 1) * r]).1;
                    if l2 > worst {
                        (worst, at) = (l2, (i, p));
                    }
                }
            }
            println!(
                "[{prompt} pass0] resid_all worst l2 {worst:.3e} at sublayer {} position {}",
                at.0, at.1
            );
        }
        violations.extend(judge(bands, prompt, 0, &stats));

        let argmax = oracle.i32s("argmax_ids");
        let mut own_argmax = vec![top20(&out.logits)[0]];
        for k in 1..=steps {
            let t = Instant::now();
            let out = model
                .step(&mut session, gen_ids[k - 1] as u32, capture_last())
                .unwrap_or_else(|e| panic!("{prompt} pass{k}: {e}"));
            let wall = t.elapsed().as_secs_f64();
            let taps = out.taps.as_ref().expect("taps");
            let stats = compare(&out, taps, &oracle, k, &tags, bands.router_margin);
            print_stats(prompt, k, &stats, wall, 1);
            own_argmax.push(top20(&out.logits)[0]);
            violations.extend(judge(bands, prompt, k, &stats));
        }
        println!("[{prompt}] greedy ids own {own_argmax:?} oracle {argmax:?} (fed {gen_ids:?})");

        // The step-by-step replay of the first prompt costs one pass's worth of tokens again: automatic up to 512 ids, `BLOOMERY_M5_REPLAY=on`
        // forces it (a 2,500-id replay of the whole model is about ten minutes), `off` skips it.
        let replay = match std::env::var("BLOOMERY_M5_REPLAY").as_deref() {
            Ok("on") => true,
            Ok("off") => false,
            Ok(other) => panic!("BLOOMERY_M5_REPLAY is {other:?}: on or off"),
            Err(_) => ids.len() <= 512,
        };
        if pi == 0 && !replay {
            println!(
                "[{prompt}] step == pass replay skipped ({} ids; BLOOMERY_M5_REPLAY=on runs it)",
                ids.len()
            );
        }
        if pi == 0 && replay {
            let mut one = model.new_session();
            let mut last = None;
            for (t, &id) in ids.iter().enumerate() {
                let step = model.step(&mut one, id, capture).expect("step");
                if want_all {
                    let all_taps = taps.resid_all.as_ref().expect("all positions");
                    for (i, own) in all_taps.iter().enumerate() {
                        if own.is_empty() {
                            continue;
                        }
                        assert_eq!(
                            &own[t * 3 * 3072..(t + 1) * 3 * 3072],
                            &step.taps.as_ref().expect("taps").resid[i][..],
                            "{prompt}: sublayer {i} position {t} differs between the pass and the steps"
                        );
                    }
                }
                last = Some(step);
            }
            let last = last.expect("a prompt has a token");
            assert_eq!(
                out.logits, last.logits,
                "{prompt}: the pass's logits equal the steps'"
            );
            println!(
                "[{prompt}] step == pass: logits and every sublayer at every position bit-equal"
            );
        }
    }
    violations
}

fn capture_last() -> Capture {
    Capture {
        taps: true,
        all_positions: false,
    }
}

/// Measures a folder against its taps, prints every number, and fails on the bands ([`Bands`]).
#[test]
#[ignore = "needs BLOOMERY_M5_FOLDER and BLOOMERY_M5_TAPS"]
fn host_forward_against_the_taps() {
    let violations = run_gate();
    assert!(
        violations.is_empty(),
        "{} band violations:\n{}",
        violations.len(),
        violations.join("\n")
    );
}

// ------------------------------------------------------------------------------------------------ the DSA indexer past 2,048 rows

/// A tensor of the oracle's `<prompt>.idxbig.safetensors` side file (ws only: indexer inputs, the causal scores of every listed row
/// and the attention of those rows, made by `dump_taps.py dump` for a prompt longer than `dsa.topk`).
fn open_big(dir: &Path, prompt: &str) -> Safetensors {
    let path = dir.join(format!("{prompt}.idxbig.safetensors"));
    Safetensors::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn big_f32(st: &Safetensors, name: &str) -> Vec<f32> {
    let raw = st.raw(name).unwrap_or_else(|e| panic!("tap {name}: {e}"));
    safetensors::f32_values(name, &raw).unwrap_or_else(|e| panic!("tap {name}: {e}"))
}

impl Oracle {
    /// A `[rows, k]` list tensor (`uint16`, or `int32` where a mutant pads with -1) as one row list per row.
    fn lists(&self, name: &str) -> Vec<Vec<u32>> {
        let raw = self
            .st
            .raw(name)
            .unwrap_or_else(|e| panic!("tap {name}: {e}"));
        let k = *raw.shape.last().expect("a list tensor has dims");
        let vals: Vec<u32> = match raw.dtype {
            Dtype::U16 => raw
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u32::from(u16::from_le_bytes(*b)))
                .collect(),
            Dtype::I32 => raw
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| {
                    u32::try_from(i32::from_le_bytes(*b))
                        .unwrap_or_else(|_| panic!("tap {name} holds a padding entry"))
                })
                .collect(),
            other => panic!("tap {name} is {other:?}: uint16 or int32 lists"),
        };
        vals.chunks(k).map(<[u32]>::to_vec).collect()
    }

    /// The sublayers whose `*` layer the tap set carries indexer taps for.
    fn dsa_sublayers(&self) -> Vec<usize> {
        self.manifest["idx"]["dsa_sublayers"]
            .as_array()
            .expect("manifest idx.dsa_sublayers: this tap set has no indexer taps")
            .iter()
            .map(|v| v.as_u64().expect("a sublayer index") as usize)
            .collect()
    }
}

/// A tensor widened to f32 as `Model::bind` widens it (`forward.rs` `dense`): rows decoded by `gguf::quant::dequant_row`, on threads.
fn widen(part: &Part<'_>) -> Vec<f32> {
    let info = &part.info;
    let n = info.dims.iter().product::<u64>() as usize;
    let k = info.dims[0] as usize;
    let (blck, tsz) = (
        info.ty.blck_size().expect("a block size") as usize,
        info.ty.type_size().expect("a type size") as usize,
    );
    assert!(
        k.is_multiple_of(blck),
        "{}: a row is not whole blocks",
        info.name
    );
    let row_bytes = k / blck * tsz;
    let rows = n / k;
    let mut spans = part.spans();
    let bytes: std::borrow::Cow<'_, [u8]> = if spans.len() == 1 {
        std::borrow::Cow::Borrowed(spans.remove(0))
    } else {
        std::borrow::Cow::Owned(spans.concat())
    };
    assert_eq!(bytes.len(), rows * row_bytes, "{}: bytes", info.name);
    let mut out = vec![0.0f32; n];
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = rows.div_ceil(workers);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per * k).enumerate() {
            let bytes = &bytes;
            sc.spawn(move || {
                for (r, dst) in chunk.chunks_exact_mut(k).enumerate() {
                    let row = ci * per + r;
                    gguf::quant::dequant_row(
                        info.ty,
                        &bytes[row * row_bytes..(row + 1) * row_bytes],
                        dst,
                    )
                    .unwrap_or_else(|e| panic!("{}: {e}", info.name));
                }
            });
        }
    });
    out
}

/// One `*` layer's widened tensors.
struct DsaTensors {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    q_norm_bias: Vec<f32>,
    wq_b: Vec<f32>,
    ix_wk: Vec<f32>,
    ix_w: Vec<f32>,
    k_norm: Vec<f32>,
    k_norm_bias: Vec<f32>,
}

impl DsaTensors {
    fn read<'s>(tensors: &impl Tensors<'s>, block: usize) -> DsaTensors {
        let get = |stem: &str| {
            let name = names::block_tensor(block, stem);
            let part = tensors
                .part(&name)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            widen(&part)
        };
        DsaTensors {
            wq: get(names::ATTN_Q),
            wk: get(names::ATTN_K),
            wv: get(names::ATTN_V),
            wo: get(names::ATTN_OUTPUT),
            q_norm: get(names::INDEXER_Q_NORM),
            q_norm_bias: get(names::INDEXER_Q_NORM_B),
            wq_b: get(names::INDEXER_Q_B),
            ix_wk: get(names::INDEXER_K),
            ix_w: get(names::INDEXER_W),
            k_norm: get(names::INDEXER_K_NORM),
            k_norm_bias: get(names::INDEXER_K_NORM_B),
        }
    }

    fn weights(&self) -> attn::Weights<'_> {
        attn::Weights {
            wq: &self.wq,
            wk: &self.wk,
            wv: &self.wv,
            wo: &self.wo,
        }
    }

    fn indexer(&self) -> attn::IndexerWeights<'_> {
        attn::IndexerWeights {
            q_input_norm_weight: &self.q_norm,
            q_input_norm_bias: &self.q_norm_bias,
            wq_b: &self.wq_b,
            wk: &self.ix_wk,
            weights_proj: &self.ix_w,
            k_norm_weight: &self.k_norm,
            k_norm_bias: &self.k_norm_bias,
        }
    }
}

/// What one listed row measured against the oracle's list, scores and attention.
#[derive(Clone, Copy, Debug, Default)]
struct RowStat {
    /// Rows in both lists.
    overlap: usize,
    /// Own picks scoring below the oracle's k-th score under the oracle's scores, and the worst shortfall in units of the row's
    /// score standard deviation.
    below: usize,
    below_worst_sigma: f64,
    /// Rows the oracle scores strictly above its k-th that the own list leaves out, and the worst excess in the same unit.
    missed: usize,
    missed_worst_sigma: f64,
    /// Own list is a valid top-k of the oracle's scores (ties either way) / the oracle's list is one of the own scores.
    valid_on_oracle_scores: bool,
    oracle_list_valid_on_own_scores: bool,
    /// Own scores against the oracle's: `l2 / l2`, and `max |delta|` in units of the row's standard deviation.
    scores_l2: f64,
    scores_max_sigma: f64,
    /// The attention (before `wo`) from the own list / from the oracle's list, against the oracle's, `l2 / l2`.
    attn_own_l2: f64,
    attn_oracle_list_l2: f64,
    /// Rows the oracle holds at its k-th score exactly (ties it breaks in its own order).
    ties: usize,
}

fn l2_rel(a: &[f32], b: &[f32]) -> f64 {
    rel(a, b).1
}

/// Rows in both of two strictly ascending lists.
fn common(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

/// One row of one layer: the own pass (own list, `own`'s caches) and the pass over the oracle's list (`shared`'s K/V cache), measured
/// against the oracle's list, k-th score, scores and attention of the same row.
#[allow(clippy::too_many_arguments)]
fn measure_row(
    full: &attn::Layer<'_>,
    full_cache: &attn::Cache,
    shared: &attn::Layer<'_>,
    shared_cache: &attn::Cache,
    pos: usize,
    x: &[f32],
    top_k: usize,
    oracle_list: &[u32],
    kth: f32,
    oracle_scores: &[f32],
    oracle_attn: &[f32],
) -> (RowStat, Vec<f32>) {
    let own = full
        .row(full_cache, pos, x, None)
        .unwrap_or_else(|e| panic!("row {pos}: {e}"));
    let by_oracle = shared
        .row(shared_cache, pos, x, Some(oracle_list))
        .unwrap_or_else(|e| panic!("row {pos} over the oracle's list: {e}"));
    assert_eq!(own.scores.len(), pos + 1, "own scores of row {pos}");
    assert_eq!(oracle_scores.len(), pos + 1, "oracle scores of row {pos}");
    let n = oracle_scores.len() as f64;
    let mean = oracle_scores.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let sigma = (oracle_scores
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
        .max(1e-30);
    let mut st = RowStat {
        overlap: common(&own.list, oracle_list),
        ..RowStat::default()
    };
    for &j in &own.list {
        let short = f64::from(kth) - f64::from(oracle_scores[j as usize]);
        if short > 0.0 {
            st.below += 1;
            st.below_worst_sigma = st.below_worst_sigma.max(short / sigma);
        }
    }
    let own_set: std::collections::HashSet<u32> = own.list.iter().copied().collect();
    for (j, &s) in oracle_scores.iter().enumerate() {
        if s > kth && !own_set.contains(&(j as u32)) {
            st.missed += 1;
            st.missed_worst_sigma = st
                .missed_worst_sigma
                .max((f64::from(s) - f64::from(kth)) / sigma);
        }
        st.ties += usize::from(s == kth);
    }
    st.valid_on_oracle_scores = attn::is_valid_top_k(oracle_scores, &own.list, top_k);
    st.oracle_list_valid_on_own_scores = attn::is_valid_top_k(&own.scores, oracle_list, top_k);
    st.scores_l2 = l2_rel(&own.scores, oracle_scores);
    st.scores_max_sigma = own
        .scores
        .iter()
        .zip(oracle_scores)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max)
        / sigma;
    st.attn_own_l2 = l2_rel(&own.attention, oracle_attn);
    st.attn_oracle_list_l2 = l2_rel(&by_oracle.attention, oracle_attn);
    (st, own.y)
}

/// Per-layer summary of many rows. The overlap statistics leave out the rows where the oracle holds more than one row at its k-th score
/// (exactly: it fills those places in its own order, so an own list cannot be told from it by overlap); every other statistic keeps them.
#[derive(Debug, Default)]
struct LayerStats {
    rows: usize,
    overlap_rows: usize,
    overlap_sum: f64,
    overlap_min: f64,
    rows_below: usize,
    below_worst_sigma: f64,
    rows_missed: usize,
    missed_worst_sigma: f64,
    invalid_own: usize,
    invalid_oracle: usize,
    scores_l2_sum: f64,
    scores_l2_max: f64,
    scores_max_sigma: f64,
    attn_own_sum: f64,
    attn_own_max: f64,
    attn_oracle_sum: f64,
    attn_oracle_max: f64,
    rows_with_ties: usize,
    y_l2: f64,
}

impl LayerStats {
    fn add(&mut self, st: &RowStat, top_k: usize) {
        let frac = st.overlap as f64 / top_k as f64;
        if st.ties <= 1 {
            if self.overlap_rows == 0 {
                self.overlap_min = 1.0;
            }
            self.overlap_rows += 1;
            self.overlap_sum += frac;
            self.overlap_min = self.overlap_min.min(frac);
        }
        self.rows += 1;
        self.rows_below += usize::from(st.below > 0);
        self.below_worst_sigma = self.below_worst_sigma.max(st.below_worst_sigma);
        self.rows_missed += usize::from(st.missed > 0);
        self.missed_worst_sigma = self.missed_worst_sigma.max(st.missed_worst_sigma);
        self.invalid_own += usize::from(!st.valid_on_oracle_scores);
        self.invalid_oracle += usize::from(!st.oracle_list_valid_on_own_scores);
        self.scores_l2_sum += st.scores_l2;
        self.scores_l2_max = self.scores_l2_max.max(st.scores_l2);
        self.scores_max_sigma = self.scores_max_sigma.max(st.scores_max_sigma);
        self.attn_own_sum += st.attn_own_l2;
        self.attn_own_max = self.attn_own_max.max(st.attn_own_l2);
        self.attn_oracle_sum += st.attn_oracle_list_l2;
        self.attn_oracle_max = self.attn_oracle_max.max(st.attn_oracle_list_l2);
        self.rows_with_ties += usize::from(st.ties > 1);
    }

    fn overlap_mean(&self) -> f64 {
        self.overlap_sum / self.overlap_rows.max(1) as f64
    }

    fn print(&self, prompt: &str, pass: usize, sublayer: usize) {
        let n = self.rows.max(1) as f64;
        println!(
            "[{prompt} pass{pass} layer {sublayer}] rows={} overlap (over {} rows without a k-th tie) mean={:.4} min={:.4} | own picks below the oracle's k-th: rows={} worst={:.2e} sigma \
             | oracle rows above its k-th left out: rows={} worst={:.2e} sigma | valid top-k of the oracle's scores: {}/{} (oracle list on own scores: {}/{}) \
             | scores l2 mean={:.2e} max={:.2e} max|d|={:.2e} sigma | attention own list l2 mean={:.2e} max={:.2e}, oracle list l2 mean={:.2e} max={:.2e} \
             | rows with k-th ties={} | y(last row) l2={:.2e}",
            self.rows,
            self.overlap_rows,
            self.overlap_mean(),
            self.overlap_min,
            self.rows_below,
            self.below_worst_sigma,
            self.rows_missed,
            self.missed_worst_sigma,
            self.rows - self.invalid_own,
            self.rows,
            self.rows - self.invalid_oracle,
            self.rows,
            self.scores_l2_sum / n,
            self.scores_l2_max,
            self.scores_max_sigma,
            self.attn_own_sum / n,
            self.attn_own_max,
            self.attn_oracle_sum / n,
            self.attn_oracle_max,
            self.rows_with_ties,
            self.y_l2
        );
    }
}

/// The indexer gate's bands, one table by prompt length (the number of rows near the k-th score, and with it the overlap lost to rounding
/// noise, grows with the rows a query sees). The oracle is the reference's own run (MXFP8 activation quantization, bf16 linear outputs);
/// this layer keeps f32 and models neither, nor the indexer's own e4m3 quantization of the query and keys. The oracle with activation
/// quantization off still measured scores `l2` up to 2.5e-2 against this layer, 3x what rounding of the activations alone was predicted to
/// leave; the e4m3 quantization is a hypothesis for the rest and is not measured (the round report says what settles it).
///
/// PIN(2026-12-18): every band is the worst value measured over the eight `*` layers of the real `p2500`/`p5000` taps (oracle with acts on,
/// scored by DeepGEMM and, separately, by the fp64 port; the acts-off oracle and the cut's layer measured lower on every line), pass 0 and
/// the four decode steps, times 1.5, rounded outward. Two first drafts of the overlap bands went red and are re-derived here from what
/// they missed: layer 39's rows that have no k-th tie measured worse than the seven other layers (mean 0.9954 at 2,500 ids), and the row
/// minimum is a heavy tail of that layer (three dumps of the oracle, overwritten since, gave 0.9868 and 0.9756 at 2,500 ids and 0.9688
/// at 5,000 ids), so a 1.5 x margin on one run did not cover another. A band is now set on the worst of every realization measured, including the
/// key-scale mutant's run (its lists are the unmutated ones, so its mixer inputs differ from the real run only by list-order noise).
///
/// * overlap deficit `1 - overlap`, over a layer's rows without a k-th tie: mean, worst layer 4.8e-3 at 2,500 ids (layer 39), 7.8e-3 at
///   5,000 (layer 5); worst single row 2.44e-2 / 3.12e-2 (layer 39 both).
/// * shortfall of an own pick below the oracle's k-th score, and of an oracle row above it left out, in score standard deviations of
///   the row: worst 0.212 (5,000 ids; 0.166 at 2,500); 0.32 is 1.5 times the worst of the two.
/// * scores `l2` against the oracle's: mean over a layer's rows 3.89e-2, worst row 1.21e-1; worst `max |d|` 0.356 sigma.
/// * attention (before `wo`) `l2` against the oracle's, from the own list: layer mean 5.53e-2, worst row 1.09e-1 (the oracle's list gives
///   the same numbers to three digits: the attention's error is the MXFP8 noise upstream of `q`, `k`, `v`, not the list).
/// * the last row's sublayer output `l2` against the oracle's `update` tap: worst 7.72e-2.
///
/// What they hold apart (the oracle's mutants, run through this test against their own taps; the round report has the red lines): dropped
/// head weights leave 0.91 overlap and 4 sigma shortfalls, a key scale one exponent high doubles every score (scores `l2` 0.5, where the
/// band is 0.059) and leaves the lists and the attention untouched, which is why scores are part of the gate.
struct IndexBands {
    overlap_mean_min: f64,
    overlap_row_min: f64,
    shortfall_sigma: f64,
    scores_l2_mean: f64,
    scores_l2_row: f64,
    scores_max_sigma: f64,
    attn_l2_mean: f64,
    attn_l2_row: f64,
    y_l2: f64,
}

impl IndexBands {
    /// Prompts up to 3,500 ids (measured at 2,500).
    const SHORT: IndexBands = IndexBands {
        overlap_mean_min: 0.992,
        overlap_row_min: 0.963,
        shortfall_sigma: 0.32,
        scores_l2_mean: 0.059,
        scores_l2_row: 0.19,
        scores_max_sigma: 0.54,
        attn_l2_mean: 0.083,
        attn_l2_row: 0.17,
        y_l2: 0.12,
    };
    /// Longer prompts (measured at 5,000).
    const LONG: IndexBands = IndexBands {
        overlap_mean_min: 0.9883,
        overlap_row_min: 0.953,
        ..IndexBands::SHORT
    };

    fn of(ids: usize) -> &'static IndexBands {
        if ids <= 3500 {
            &IndexBands::SHORT
        } else {
            &IndexBands::LONG
        }
    }

    /// The violations of one layer's rows in one pass; `whole_pass` rows are judged by their mean as well as their worst row.
    fn judge(
        &self,
        prompt: &str,
        pass: usize,
        layer: usize,
        s: &LayerStats,
        whole_pass: bool,
    ) -> Vec<String> {
        let mut v = Vec::new();
        let mut check = |bad: bool, what: String| {
            if bad {
                v.push(format!("[{prompt} pass{pass} layer {layer}] {what}"));
            }
        };
        if s.overlap_rows > 0 {
            check(
                whole_pass && s.overlap_mean() < self.overlap_mean_min,
                format!(
                    "list overlap mean {:.4} < {}",
                    s.overlap_mean(),
                    self.overlap_mean_min
                ),
            );
            check(
                s.overlap_min < self.overlap_row_min,
                format!(
                    "list overlap of a row {:.4} < {}",
                    s.overlap_min, self.overlap_row_min
                ),
            );
        }
        check(
            s.below_worst_sigma > self.shortfall_sigma,
            format!(
                "an own pick falls {:.3} sigma below the oracle's k-th score > {}",
                s.below_worst_sigma, self.shortfall_sigma
            ),
        );
        check(
            s.missed_worst_sigma > self.shortfall_sigma,
            format!(
                "an oracle row {:.3} sigma above its k-th score is left out > {}",
                s.missed_worst_sigma, self.shortfall_sigma
            ),
        );
        let n = s.rows.max(1) as f64;
        check(
            whole_pass && s.scores_l2_sum / n > self.scores_l2_mean,
            format!(
                "scores l2 mean {:.3e} > {}",
                s.scores_l2_sum / n,
                self.scores_l2_mean
            ),
        );
        check(
            s.scores_l2_max > self.scores_l2_row,
            format!(
                "scores l2 of a row {:.3e} > {}",
                s.scores_l2_max, self.scores_l2_row
            ),
        );
        check(
            s.scores_max_sigma > self.scores_max_sigma,
            format!(
                "a score is {:.3} sigma off > {}",
                s.scores_max_sigma, self.scores_max_sigma
            ),
        );
        check(
            whole_pass && s.attn_own_sum / n > self.attn_l2_mean,
            format!(
                "attention l2 mean {:.3e} > {}",
                s.attn_own_sum / n,
                self.attn_l2_mean
            ),
        );
        check(
            s.attn_own_max > self.attn_l2_row,
            format!(
                "attention l2 of a row {:.3e} > {}",
                s.attn_own_max, self.attn_l2_row
            ),
        );
        check(
            s.y_l2 > self.y_l2,
            format!("sublayer output l2 {:.3e} > {}", s.y_l2, self.y_l2),
        );
        v
    }
}

/// The indexer's lists, scores and attention against the oracle's, layer by layer, with the oracle's own mixer inputs fed to the
/// layer: `attn::Layer` is driven directly (the whole-model pass keeps only each row's output), so a difference here is the layer's
/// alone. Reports, per `*` layer and pass: the list overlap, whether the own list is a valid top-k of the oracle's scores (ties either
/// way), which own picks fall below the oracle's k-th score and which rows above it are left out (in units of the row's score
/// standard deviation), the own scores against the oracle's, and the attention from the own list and from the oracle's list against the
/// oracle's.
///
/// ```text
/// BLOOMERY_M5_FOLDER=... BLOOMERY_M5_TAPS=/root/chonk/oracle/taps/real_idx BLOOMERY_M5_PROMPTS=p2500 \
///   cargo test -p bloomery-model-hf --release --test mistral5_host host_indexer -- --ignored --nocapture
/// ```
///
/// `BLOOMERY_M5_BIG` is the dir of the `.idxbig` side files (default: the taps dir); `BLOOMERY_M5_LAYERS` (comma list of sublayers) narrows
/// the layers.
#[test]
#[ignore = "needs BLOOMERY_M5_FOLDER, BLOOMERY_M5_TAPS and the ws-only .idxbig.safetensors side files"]
fn host_indexer_against_the_taps() {
    let var = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
    let folder_dir = PathBuf::from(var("BLOOMERY_M5_FOLDER"));
    let taps_dir = PathBuf::from(var("BLOOMERY_M5_TAPS"));
    let big_dir = std::env::var("BLOOMERY_M5_BIG").map_or_else(|_| taps_dir.clone(), PathBuf::from);
    let prompts: Vec<String> = std::env::var("BLOOMERY_M5_PROMPTS")
        .unwrap_or_else(|_| "p2500".to_string())
        .split(',')
        .map(str::to_string)
        .collect();
    let only: Option<Vec<usize>> = std::env::var("BLOOMERY_M5_LAYERS").ok().map(|v| {
        v.split(',')
            .map(|x| x.parse().expect("a sublayer index"))
            .collect()
    });

    let t0 = Instant::now();
    let opened = folder::open_untokenized::<Stored>(&folder_dir, Ask::default())
        .unwrap_or_else(|e| panic!("open {}: {e}", folder_dir.display()));
    let hp = Hparams::read(&opened.header).unwrap_or_else(|e| panic!("header: {e}"));
    let tensors = SourceTensors::new(&opened.source).expect("plan");
    let shape = attn::Shape {
        hidden: hp.n_embd,
        n_heads: hp.attn.n_head,
        head_dim: hp.attn.head_dim,
        index_heads: hp.attn.indexer.n_head,
        index_head_dim: hp.attn.indexer.dim,
        top_k: hp.attn.indexer.top_k,
        index_norm_eps: hp.attn.indexer.eps,
    };
    let precision = attn::Precision {
        indexer: if hp.attn.indexer.fp8 {
            attn::IndexRounding::Fp8
        } else {
            attn::IndexRounding::Exact
        },
        kv: if hp.attn.fp8_kv_cache {
            attn::KvRounding::Fp8DsMla
        } else {
            attn::KvRounding::Exact
        },
        floors: attn::Fp8Floors::NONE,
    };
    let top_k = shape.top_k;
    let hidden = shape.hidden;
    println!(
        "opened {} in {:.1}s: top_k {top_k}, {} threads",
        folder_dir.display(),
        t0.elapsed().as_secs_f64(),
        std::thread::available_parallelism().map_or(1, |n| n.get())
    );

    let mut violations = Vec::new();
    for prompt in &prompts {
        let oracle = Oracle::open(&taps_dir, prompt);
        let big = open_big(&big_dir, prompt);
        let steps = oracle.usize_of("steps");
        let ids_len = oracle.i32s("prompt_ids").len();
        let n_sub = oracle.usize_of("n_sublayers");
        assert_eq!(n_sub, hp.layout.sublayers(), "{prompt}: sublayers");
        let bands = IndexBands::of(ids_len);
        for si in oracle.dsa_sublayers() {
            if only.as_ref().is_some_and(|o| !o.contains(&si)) {
                continue;
            }
            let t = Instant::now();
            let block = hp
                .layout
                .blocks()
                .iter()
                .position(|b| b.mixer == Mixer::Dsa && b.mixer_at == si)
                .unwrap_or_else(|| panic!("sublayer {si} is not a `*` block of the folder"));
            let w = DsaTensors::read(&tensors, block);
            let full = attn::Layer::full(shape, w.weights(), w.indexer(), precision)
                .unwrap_or_else(|e| panic!("layer {si}: {e}"));
            let shared = attn::Layer::shared(shape, w.weights(), precision)
                .unwrap_or_else(|e| panic!("layer {si}: {e}"));
            let key = |pass: usize, what: &str| format!("pass{pass}.idx.{si}.{what}");
            // The oracle's mixer input of every position of the prompt, then of each decode step.
            let x_in = big_f32(&big, &key(0, "x_in"));
            assert_eq!(x_in.len(), ids_len * hidden, "layer {si}: x_in");
            let (mut c_full, mut c_shared) = (full.new_cache(), shared.new_cache());
            std::thread::scope(|sc| {
                sc.spawn(|| full.append(&mut c_full, &x_in).expect("append"));
                sc.spawn(|| shared.append(&mut c_shared, &x_in).expect("append"));
            });
            println!(
                "[{prompt} layer {si}] widened and cached {ids_len} rows in {:.1}s",
                t.elapsed().as_secs_f64()
            );

            // Pass 0: every row whose list is not simply every earlier row.
            let rows: Vec<usize> = oracle
                .i32s(&key(0, "rows"))
                .iter()
                .map(|&r| r as usize)
                .collect();
            let lists = oracle.lists(&key(0, "list"));
            assert!(
                lists.iter().all(|l| l.len() == top_k),
                "layer {si}: an oracle list does not hold {top_k} rows"
            );
            let kth = oracle.f32s(&key(0, "kth"));
            let scores = big_f32(&big, &key(0, "scores"));
            let attn_o = big_f32(&big, &key(0, "attn"));
            let width = shape.n_heads * shape.head_dim;
            assert_eq!(attn_o.len(), rows.len() * width, "layer {si}: attn");
            // Row `r`'s causal scores sit at `offsets[i]..offsets[i] + r + 1`, rows in the order of `rows`.
            let mut offsets = Vec::with_capacity(rows.len() + 1);
            offsets.push(0usize);
            for &r in &rows {
                offsets.push(offsets.last().copied().unwrap_or(0) + r + 1);
            }
            assert_eq!(
                scores.len(),
                *offsets.last().expect("offsets"),
                "layer {si}: scores"
            );
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers = std::thread::available_parallelism().map_or(1, |n| n.get());
            type Scored = (usize, RowStat, Option<Vec<f32>>);
            let done: Vec<Vec<Scored>> = std::thread::scope(|sc| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        sc.spawn(|| {
                            let mut mine = Vec::new();
                            loop {
                                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= rows.len() {
                                    break;
                                }
                                let r = rows[i];
                                let (st, y) = measure_row(
                                    &full,
                                    &c_full,
                                    &shared,
                                    &c_shared,
                                    r,
                                    &x_in[r * hidden..(r + 1) * hidden],
                                    top_k,
                                    &lists[i],
                                    kth[i * 2],
                                    &scores[offsets[i]..offsets[i + 1]],
                                    &attn_o[i * width..(i + 1) * width],
                                );
                                let keep = (r + 1 == ids_len).then_some(y);
                                mine.push((i, st, keep));
                            }
                            mine
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("a row worker"))
                    .collect()
            });
            let mut stats = LayerStats::default();
            for (_, st, y) in done.iter().flatten() {
                stats.add(st, top_k);
                if let Some(y) = y {
                    let upd = oracle.f32s("pass0.update");
                    stats.y_l2 = l2_rel(y, &upd[si * hidden..(si + 1) * hidden]);
                }
            }
            stats.print(prompt, 0, si);
            violations.extend(bands.judge(prompt, 0, si, &stats, true));

            // The decode steps: the oracle's input row of each, appended to both caches, then the row.
            for k in 1..=steps {
                let x = oracle.f32s(&key(k, "sel_x"));
                full.append(&mut c_full, &x).expect("append");
                shared.append(&mut c_shared, &x).expect("append");
                let pos = c_full.len() - 1;
                assert_eq!(
                    oracle.i32s(&key(k, "sel_pos")),
                    [pos as i32],
                    "step {k} position"
                );
                let list = oracle.lists(&key(k, "list"));
                let (st, y) = measure_row(
                    &full,
                    &c_full,
                    &shared,
                    &c_shared,
                    pos,
                    &x,
                    top_k,
                    &list[0],
                    oracle.f32s(&key(k, "kth"))[0],
                    &oracle.f32s(&key(k, "sel_scores")),
                    &oracle.f32s(&key(k, "sel_attn")),
                );
                let mut s = LayerStats::default();
                s.add(&st, top_k);
                let upd = oracle.f32s(&format!("pass{k}.update"));
                s.y_l2 = l2_rel(&y, &upd[si * hidden..(si + 1) * hidden]);
                s.print(prompt, k, si);
                violations.extend(bands.judge(prompt, k, si, &s, false));
            }
            println!(
                "[{prompt} layer {si}] done in {:.1}s",
                t.elapsed().as_secs_f64()
            );
        }
    }
    assert!(
        violations.is_empty(),
        "{} indexer band violations:\n{}",
        violations.len(),
        violations.join("\n")
    );
}
