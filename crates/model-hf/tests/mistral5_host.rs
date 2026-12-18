//! The `mistral5` host forward (`model::arch::mistral5::forward`) against the oracle's taps: the checkpoint folder opened through the
//! front door (`folder::open_untokenized`), every dense tensor widened to f32 and the MXFP4 expert stacks kept as stored, then the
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
//! `BLOOMERY_M5_PROMPTS` (default `p8,p64,p300`) picks the prompts; the first one is also run as steps and must equal its pass bit for bit. The residual streams' rounding is read from each tap manifest (`path.streams`), so one
//! run follows whichever set the oracle made.
//!

use std::path::{Path, PathBuf};
use std::time::Instant;

use model::arch::mistral5::forward::{Capture, Model, Options, Out, SourceTensors, Taps};
use model::arch::mistral5::hparams::Hparams;
use model::arch::mistral5::wide::Precision;
use model_hf::arch::mistral5::Checkpoint;
use model_hf::folder::{self, Ask};
use safetensors::Safetensors;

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

    /// The table of a folder of `sublayers` sublayers.
    fn of(sublayers: usize) -> &'static Bands {
        if sublayers <= 8 {
            &Bands::CUT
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
    let opened = folder::open_untokenized::<Checkpoint>(&folder_dir, Ask::default())
        .unwrap_or_else(|e| panic!("open {}: {e}", folder_dir.display()));
    let hp = Hparams::read(&opened.header).unwrap_or_else(|e| panic!("header: {e}"));
    let sublayers = hp.layout.sublayers();
    println!(
        "opened {} in {:.1}s: {} blocks, {} sublayers, {} threads",
        folder_dir.display(),
        t0.elapsed().as_secs_f64(),
        hp.n_trunk,
        sublayers,
        threads::pool().threads()
    );
    let bands = Bands::of(sublayers);
    let first = Oracle::open(&taps_dir, &prompts[0]);
    let options = Options {
        residual: first.residual(),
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
            oracle.residual(),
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

        if pi == 0 {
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
