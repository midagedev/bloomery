//! Union host call gate: `moe::HostLayer::experts_union_into` over `k` token
//! columns equals, column for column and bit for bit, `experts_into` of that
//! column and its own list — on every routed layer of the V4.1 file, for
//! k = 1, 2, 3, 6, 8 and 9, under both deferral arms (`ops::set_defer_quant`:
//! the claim inside the dispatch, and the caller-side pre-pass). k = 8 and 9
//! are the width where the claims stop and the sums leave the caller: the
//! widest call that claims, with the most claim states in use, and the
//! narrowest that runs every pass over the pool. The bit
//! contract holds by construction — the same `dot_row` per (row, column), the
//! same per-column quantization, the same list-order sum from zero — so any
//! differing cell is a bug, not rounding.
//!
//! The inputs are seeded, with no reference engine's dump behind them: the contract is union
//! against per-column on the same bytes, so any column and any list is a valid input:
//! `N_TOKENS` columns of `columns::seeded` activations per layer, and per token
//! `n_used` distinct experts with positive weights (`v41_lists`). k = 6, 8 and 9 need columns
//! past the `N_TOKENS`: the i-th past them is token i's row doubled with token i + 1's list
//! reversed and token i's first expert repeated at a negative weight, so the cases also carry
//! lists whose order is neither the router's nor the union's, and an expert a list names
//! twice.
//!
//! PIN(2026-11-18): the real-file ik set retired; ik cannot read bq3km's engram schema; the V4.1 inputs are seeded
//!
//! Every union call is also held to its pool dispatches, by the scratch's
//! count of passes (`UnionScratch::passes`) and by the pool's: five a call
//! past `ops::DEFER_MAX_COLS` columns, two at or under it with the claims,
//! four with the pre-pass, and a cut call its calls' — so a pass split back
//! into dispatches of its own turns the gate red.
//!
//! The wide shape — a prefill ubatch — is held to the same contract at
//! k = 16, 64 and 512 on two routed layers (one Q5_K down, one Q4_K down):
//! synthetic lists over 32, 128 and all of the layer's experts, a hot expert
//! per column so some experts carry many columns (runs of the tile kernel,
//! chunks whose downs are kept in the store), every list length from empty
//! to `LIST`, a repeat at a negative weight, and activation
//! columns that are the seeded tokens rescaled. A routed case at k = 512 draws
//! each column's `n_used` experts uniformly from the layer's: the binomial
//! spread of columns per expert a prefill ubatch has, so one chunk mixes
//! experts of one tile run with experts of two or three, and most chunks'
//! downs carry a combine wider than a claim takes. Every wide call quantizes
//! `x` once, runs every expert's gate and up in one row dispatch, every
//! combine in one pass and every down in one row dispatch, lanes cut by the
//! tile's cost; the k <= 8 cases above claim their quantizations instead.
//!
//! The relu² form — Bolt's ungated experts, an arm of the same union — is held on two
//! synthetic IQ2_XXS layers of different widths (no model file), served through one scratch
//! made for the wider: at k = 1, 8, 9 and 64 under both deferral arms the union call,
//! `experts_into` of every column and a transcription on qdot's own calls (`x` quantized,
//! each up row dotted, `relu(u)²`, the combine quantized, each down row dotted, the
//! list-order sum) are the same bits, in the dispatches the call is owed; and the scratch's
//! expert width is a capacity, so a scratch narrower than the layer, of another embd, or
//! with no room for a combine column is refused by name.
//!
//! The free entry `moe::experts_union_into` (one file, a `MoeBlockPlan`) is
//! held to its own `experts_into` on V2-Lite's block 1 at k = 6, over seeded
//! activation columns with lists overlapping by construction. Then every
//! named refusal: more columns than the scratch was made for, a scratch past
//! `UNION_MAX_COLS` (or of none), an expert id past the layer's, a list count
//! other than `x`'s columns, a list past the scratch's routed width, an `out` of
//! another length and a scratch made for other widths.
//!
//! The group tail — one call over up to `UNION_TAIL_MAX_GROUPS` batches'
//! columns through a scratch sized by a slot budget (`UnionScratch::new_tail`)
//! — is held to the calls one batch at a time (`UNION_MAX_COLS` columns each,
//! views at their offsets into the same columns), column for column and bit
//! for bit, on the same two layers under both deferral arms: eight full
//! batches, and three with the last one 300 columns short. Its lists are a
//! group tail's — each column's experts drawn from a skewed curve over the
//! layer's, cut to the cold half in list order — so most experts carry a few
//! columns spread over several batches and the one call plans its experts
//! unlike any batch call. Both run whole, and so does a routing of every
//! column to one of four experts, each past a batch's columns; a uniform
//! routing of every column over the layer's experts, past the budget, runs
//! cut into batch calls and is counted (`UnionScratch::cut_calls`). The tail
//! scratch's refusals (no batch or too many, a budget under one batch's
//! worst or past its columns') join the refusals below.
//!
//! The r8 lane — a layer whose gate and up come from the r8 sidecar, the
//! row-lane tile over 8-row groups — is held to the file's rows on a
//! synthetic layer (`common/r8layer.rs`: Q3_K gate and up, Q4_K down, its
//! sidecar made by `r8file::convert`, which is `qdot::repack_q3k_r8`): the
//! union call at k = 1, 8, 9, 64 and 512 and `experts_into` of every column
//! equal, bit for bit, `experts_into` of the same layer read from the file
//! (each row's `dot_row`), under both deferral arms, in the calls'
//! dispatches.
//!
//! The Q8_0 down lane — a routed layer whose down is Q8_0, as five of Qwen3.8's are — is held
//! on a synthetic layer (Q4_K gate and up, a Q8_0 down of 480-value rows: three x4 groups and
//! three q8_2 tail blocks) served for ten slots, one expert a column at weight 1.0, so each
//! output column is its slot's down: every cell within the derived band of the f64 dot of the
//! down's dequantized row with the combine (the combine from the same qdot calls the tier
//! makes), and the union call at k = 1, 8 and 10 equal to `experts_into` of every column, bit
//! for bit, under both deferral arms, in its dispatches.
//!
//! The Q6_K down lane — a routed layer whose down is Q6_K, as GLM-5.3's layers 11, 12 and 44
//! are — is held on a synthetic layer (Q4_K gate and up, a Q6_K down of two super-blocks a
//! row): the union call at k = 1, 8 and 10 — the last through qdot's row lanes, the down's
//! included, with one expert in every column (more than one lane run's columns) — equal to
//! `experts_into` of every column, bit for bit, under both deferral arms, in its dispatches.
//!
//! PIN(2026-09-26): the four-expert routing runs whole — the scratch's slabs
//! are indexed by slot, so no expert's column count bounds a call.
//!
//! PIN(2026-09-25): removed — the "union past UNION_MAX" refusal: the scratch
//! keeps down columns per listed slot, so no distinct-expert bound exists and
//! the per-list and column bounds are the only ones a call can reach.
//!
//! `hw_`: needs the V4.1 shards and V2-Lite on the box
//! (`just gate-union`).

#[path = "common/columns.rs"]
mod columns;
#[path = "common/panics.rs"]
mod panics;
#[path = "common/r8layer.rs"]
mod r8layer;

use std::sync::Arc;

use columns::{diff_cells, seeded};
use gguf::{GgmlType, Split, Weights};
use model::arch::deepseek41::host;
use model::arch::deepseek41::hparams::Hparams;
use model::down_tap::DownTap;
use model::moe::{
    HostLayer, HostLayerSpec, HostScratch, Relu2Spec, UNION_MAX_COLS, UNION_TAIL_MAX_GROUPS,
    UnionScratch, union_batch_slots,
};
use model::ops::{self, RowLayout, Tensor2, Tensor2View};
use model::placement::workstation;
use model::r8file::{HostR8, R8Source, Sidecar};
use panics::panic_text;

/// The tokens a V4.1 layer's cases draw from: the width of the 5-token prompt the cases were
/// first made over; the k = 6 column needs two.
const N_TOKENS: usize = 5;
const _: () = assert!(N_TOKENS >= 2);

/// Column counts the gate runs.
const KS: [usize; 6] = [1, 2, 3, 6, 8, 9];

/// The columns the narrow cases' scratch is made for: the widest, one past
/// `ops::DEFER_MAX_COLS`.
const SMALL_COLS: usize = 9;

/// The wide column counts, each with the expert pool its lists draw from
/// (`None`: every expert of the layer).
const WIDE: [(usize, Option<usize>); 3] = [(16, Some(32)), (64, Some(128)), (512, None)];

/// The routed case's columns: one prefill ubatch.
const ROUTED_K: usize = UNION_MAX_COLS;

/// The deferral arms: the claim inside the row dispatch, then the pre-pass.
const ARMS: [(&str, bool); 2] = [("defer", true), ("prepass", false)];

/// The row-lane cases' arms: [`ARMS`] with the lane packs' prefetch off, and
/// the deferred arm again with it on (`ops::set_lane_prefetch`): a prefetch
/// moves no value, so every arm is held to the same columns.
const LANE_ARMS: [(&str, bool, bool); 3] = [
    ("defer", true, false),
    ("prepass", false, false),
    ("defer+ahead", true, true),
];

/// The group tails the gate runs: batches of `UNION_MAX_COLS`, and the
/// columns the last one lacks.
const TAILS: [(usize, usize); 2] = [(UNION_TAIL_MAX_GROUPS, 0), (3, 300)];

/// The routed width every scratch here is made for: the longest list the
/// cases carry, past V4.1's six (the cases past the `N_TOKENS` add one to a
/// routed list).
const LIST: usize = 8;

/// The tail scratch's slot budget here: two batches at their worst.
const TAIL_SLOTS: usize = 2 * union_batch_slots(LIST);

/// One case: `k` columns and their lists.
struct Case {
    x: Tensor2,
    lists: Vec<Vec<(u32, f32)>>,
}

impl Case {
    fn slices(&self) -> Vec<&[(u32, f32)]> {
        self.lists.iter().map(Vec::as_slice).collect()
    }

    /// Distinct experts over every list.
    fn union(&self) -> usize {
        let mut ids: Vec<u32> = self.lists.iter().flatten().map(|&(e, _)| e).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.len()
    }

    fn slots(&self) -> usize {
        self.lists.iter().map(Vec::len).sum()
    }
}

/// The pool dispatches one union call of `k` columns over `slots` listed
/// slots issues under deferral arm `defer`: five past `ops::DEFER_MAX_COLS`
/// columns, two at or under it with the quantizations claimed, four with the
/// pre-pass, none when no slot is listed.
fn call_dispatches(k: usize, slots: usize, defer: bool) -> u64 {
    match (slots, k > ops::DEFER_MAX_COLS, defer) {
        (0, _, _) => 0,
        (_, true, _) => 5,
        (_, false, true) => 2,
        (_, false, false) => 4,
    }
}

/// `call` through `us`, and the pool dispatches it issued by the scratch's
/// count and by the pool's (`None` with one pool thread, which dispatches
/// nothing).
fn dispatched<R>(
    us: &mut UnionScratch,
    call: impl FnOnce(&mut UnionScratch) -> R,
) -> (R, u64, Option<u64>) {
    let (s0, p0) = (us.passes(), threads::pool().stats().dispatches);
    let r = call(us);
    let pool = (threads::pool().threads() > 1).then(|| threads::pool().stats().dispatches - p0);
    (r, us.passes() - s0, pool)
}

/// Whether a call's dispatches, by the scratch's count and the pool's, are
/// `want`.
fn dispatches_ok(scratch: u64, pool: Option<u64>, want: u64) -> bool {
    scratch == want && pool.is_none_or(|p| p == want)
}

/// A call's dispatch counts for its line: the scratch's, the pool's, the
/// contract's.
fn dispatch_note(scratch: u64, pool: Option<u64>, want: u64) -> String {
    let pool = pool.map_or_else(|| "-".to_string(), |p| p.to_string());
    format!("dispatches={scratch} pool={pool} want={want}")
}

/// One V4.1 layer's activations: `N_TOKENS` columns of seeded cells (an activation row's outliers
/// included), keyed by the layer.
fn v41_x(l: usize, embd: usize) -> Vec<f32> {
    seeded(N_TOKENS * embd, 0x7141_0000 + l as u64)
}

/// One V4.1 layer's routing: per token `n_used` distinct experts of `n_expert` and positive
/// weights, keyed by the layer.
fn v41_lists(l: usize, n_expert: usize, n_used: usize) -> Vec<Vec<(u32, f32)>> {
    let mut s = Stream(0x7141_5EED ^ (l as u64 + 1));
    (0..N_TOKENS)
        .map(|_| {
            let mut ids: Vec<u32> = Vec::with_capacity(n_used);
            while ids.len() < n_used {
                let e = u32::try_from(s.next() % n_expert as u64).expect("an expert id");
                if !ids.contains(&e) {
                    ids.push(e);
                }
            }
            ids.into_iter().map(|e| (e, 0.25 + s.unit())).collect()
        })
        .collect()
}

/// The V4.1 cases of one layer: the first k of `N_TOKENS` tokens for k <= 5, and
/// past them the columns of the module doc.
fn v41_cases(x_all: &[f32], lists: &[Vec<(u32, f32)>], embd: usize) -> Vec<Case> {
    let n_tokens = lists.len();
    KS.iter()
        .map(|&k| {
            let mut data = Vec::with_capacity(k * embd);
            let mut ls = Vec::with_capacity(k);
            for j in 0..k {
                if j < n_tokens {
                    data.extend_from_slice(&x_all[j * embd..(j + 1) * embd]);
                    ls.push(lists[j].clone());
                } else {
                    let i = (j - n_tokens) % n_tokens;
                    data.extend(x_all[i * embd..(i + 1) * embd].iter().map(|&v| 2.0 * v));
                    let mut l: Vec<(u32, f32)> =
                        lists[(i + 1) % n_tokens].iter().rev().copied().collect();
                    l.push((lists[i][0].0, -0.5));
                    ls.push(l);
                }
            }
            Case {
                x: Tensor2::from_vec(embd, k, data),
                lists: ls,
            }
        })
        .collect()
}

/// Each column of `case` through the one-column entry, concatenated.
fn per_column(
    layer: &HostLayer,
    src: R8Source<'_>,
    case: &Case,
    scratch: &mut HostScratch,
) -> Vec<f32> {
    let embd = case.x.ne0;
    let mut want = vec![f32::NAN; embd * case.x.ne1];
    for (j, list) in case.lists.iter().enumerate() {
        let xj = Tensor2::from_vec(embd, 1, case.x.col(j).to_vec());
        layer
            .experts_into(src, &xj, list, &mut want[j * embd..(j + 1) * embd], scratch)
            .unwrap_or_else(|e| panic!("experts_into column {j}: {e}"));
    }
    want
}

/// The refusal text of a union call that must fail.
fn refusal(r: Result<(), model::ModelError>, what: &str) -> String {
    match r {
        Ok(()) => panic!("{what}: the union call must be refused"),
        Err(e) => e.to_string(),
    }
}

/// Every named refusal of the union entry, on one V4.1 layer.
fn refusals(layer: &HostLayer, src: R8Source<'_>, embd: usize, ff: usize, us: &mut UnionScratch) {
    let one = [(0u32, 1.0f32)];
    let check = |got: String, want: &str| {
        assert!(
            got.contains(want),
            "refusal must name {want:?}, got {got:?}"
        );
        println!("refusal {want:?}: {got}");
    };

    let k = us.max_cols() + 1;
    let x = Tensor2::zeros(embd, k);
    let lists = vec![&one[..]; k];
    let mut out = vec![0.0f32; embd * k];
    check(
        refusal(
            layer.experts_union_into(src, &x, &lists, &mut out, us),
            "k past the scratch's columns",
        ),
        "at most the columns the scratch was made for",
    );

    for cols in [0, UNION_MAX_COLS + 1] {
        check(
            refusal(
                UnionScratch::new_routed(embd, ff, cols, LIST).map(|_| ()),
                "scratch columns outside 1..=UNION_MAX_COLS",
            ),
            "1..=UNION_MAX_COLS columns",
        );
    }
    for groups in [0, UNION_TAIL_MAX_GROUPS + 1] {
        check(
            refusal(
                UnionScratch::new_tail(embd, ff, groups, union_batch_slots(LIST), LIST).map(|_| ()),
                "tail scratch batches outside 1..=UNION_TAIL_MAX_GROUPS",
            ),
            "1..=UNION_TAIL_MAX_GROUPS batches",
        );
    }
    for slots in [union_batch_slots(LIST) - 1, 2 * union_batch_slots(LIST) + 1] {
        check(
            refusal(
                UnionScratch::new_tail(embd, ff, 2, slots, LIST).map(|_| ()),
                "tail scratch slots outside one batch's worst ..= every column's",
            ),
            "one batch's slots at worst ..= every column's slots",
        );
    }

    let past = [(layer.n_expert() as u32, 1.0f32)];
    let x = Tensor2::zeros(embd, 2);
    let mut out = vec![0.0f32; embd * 2];
    check(
        refusal(
            layer.experts_union_into(src, &x, &[&one[..], &past[..]], &mut out, us),
            "expert id past the layer's",
        ),
        &format!("expert {}", layer.n_expert()),
    );

    let x = Tensor2::zeros(embd, 3);
    let lists = vec![&one[..]; 2];
    let mut out = vec![0.0f32; embd * 3];
    check(
        refusal(
            layer.experts_union_into(src, &x, &lists, &mut out, us),
            "ne1 != k",
        ),
        "one column per list",
    );

    let long: Vec<(u32, f32)> = (0..=LIST as u32).map(|e| (e, 1.0)).collect();
    let x = Tensor2::zeros(embd, 1);
    let mut out = vec![0.0f32; embd];
    check(
        refusal(
            layer.experts_union_into(src, &x, &[&long[..]], &mut out, us),
            "list past the scratch's routed width",
        ),
        "at most the scratch's routed width of experts per column",
    );

    let mut short = vec![0.0f32; embd - 1];
    check(
        refusal(
            layer.experts_union_into(src, &x, &[&one[..]], &mut short, us),
            "short out",
        ),
        "every column's width",
    );

    let mut other = UnionScratch::new_routed(embd, ff / 2, SMALL_COLS, LIST)
        .expect("a scratch of SMALL_COLS columns");
    check(
        refusal(
            layer.experts_union_into(src, &x, &[&one[..]], &mut out, &mut other),
            "scratch of other widths",
        ),
        "scratch must be made for the block's widths",
    );
}

#[test]
#[ignore = "hw: needs the box and the V4.1 shards"]
fn hw_union_matches_per_column_v41() {
    let path = workstation::model_v41();
    let split = Split::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let src = R8Source::rows(&split);
    let hp = Hparams::read(&split).unwrap_or_else(|e| panic!("hyperparameters of {path}: {e}"));
    let (embd, ff, n_used) = (hp.n_embd, hp.experts.ff, hp.experts.n_used);
    let mut host = HostScratch::new(embd, ff, LIST).expect("a scratch of LIST experts");
    let mut us = UnionScratch::new_routed(embd, ff, SMALL_COLS, LIST)
        .expect("a scratch of SMALL_COLS columns");
    // Per k: layers, columns, slots, distinct experts, differing cells.
    let mut tally = [[0usize; 5]; KS.len()];
    let mut failed: Vec<(usize, usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, usize, &str)> = Vec::new();
    let mut first_layer = None;
    for l in 0..hp.n_layer {
        let Some(layer) = host::layer(src, &hp, l).unwrap_or_else(|e| panic!("layer {l}: {e}"))
        else {
            println!("layer={l} no routed experts");
            continue;
        };
        let x_all = v41_x(l, embd);
        let lists = v41_lists(l, layer.n_expert(), n_used);
        for (ki, case) in v41_cases(&x_all, &lists, embd).iter().enumerate() {
            let k = case.x.ne1;
            let want = per_column(&layer, src, case, &mut host);
            let lists = case.slices();
            let mut line = format!(
                "layer={l} k={k} slots={} union={}",
                case.slots(),
                case.union()
            );
            let mut layer_diff = 0;
            let mut counted = true;
            for (arm, on) in ARMS {
                ops::set_defer_quant(Some(on));
                let mut got = vec![f32::NAN; embd * k];
                let (r, ds, dp) = dispatched(&mut us, |us| {
                    layer.experts_union_into(src, &case.x, &lists, &mut got, us)
                });
                ops::set_defer_quant(None);
                r.unwrap_or_else(|e| panic!("layer {l} k {k} {arm}: {e}"));
                let d = diff_cells(&got, &want);
                let cols_equal = (0..k)
                    .filter(|&j| {
                        diff_cells(
                            &got[j * embd..(j + 1) * embd],
                            &want[j * embd..(j + 1) * embd],
                        ) == 0
                    })
                    .count();
                let want_d = call_dispatches(k, case.slots(), on);
                line += &format!(
                    " {arm}: cols_bits_equal={cols_equal}/{k} diff_cells={d} {}",
                    dispatch_note(ds, dp, want_d)
                );
                if d != 0 {
                    failed.push((l, k, arm));
                }
                if !dispatches_ok(ds, dp, want_d) {
                    miscounted.push((l, k, arm));
                    counted = false;
                }
                layer_diff += d;
            }
            let pass = layer_diff == 0 && counted;
            println!("{line} {}", if pass { "PASS" } else { "FAIL" });
            let t = &mut tally[ki];
            t[0] += 1;
            t[1] += k;
            t[2] += case.slots();
            t[3] += case.union();
            t[4] += layer_diff;
        }
        if first_layer.is_none() {
            first_layer = Some(layer);
        }
    }
    for (ki, &k) in KS.iter().enumerate() {
        let [layers, cols, slots, union, diff] = tally[ki];
        println!(
            "union k={k} layers={layers} columns={cols} slots={slots} distinct={union} \
             union/slots={:.3} arms=defer,prepass diff_cells={diff} {}",
            union as f64 / slots.max(1) as f64,
            if diff == 0 { "PASS" } else { "FAIL" }
        );
    }
    let layer = first_layer.expect("the file has a routed layer");
    refusals(&layer, src, embd, ff, &mut us);
    assert!(
        failed.is_empty(),
        "{} (layer, k, arm) cases differ from their one-column calls, the first {:?}",
        failed.len(),
        &failed[..failed.len().min(8)]
    );
    assert!(
        miscounted.is_empty(),
        "{} (layer, k, arm) calls issued other than their dispatches, the first {:?}",
        miscounted.len(),
        &miscounted[..miscounted.len().min(8)]
    );
    println!(
        "PASSED: union — experts_union_into equals experts_into column for column, bit for bit, \
         on every routed layer at k = 1, 2, 3, 6, 8, 9 under both deferral arms, in 2 (claims) \
         and 4 (pre-pass) pool dispatches a call up to k = 8 and 5 at k = 9; every refusal named"
    );
}

/// Deterministic xorshift64* stream for the wide cases.
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / 16_777_216.0
    }
}

/// The wide case of `k` columns over `pool` experts (of `n_expert`) on one
/// layer: column `j` is token `j % n_tokens` of `x_all` scaled by
/// `1 + j/64`; its list opens with one of four hot experts, then walks the
/// rest of the pool, with lengths cycling through 0, 1, 2, 3, 6, 7 and
/// `LIST`, and every 13th list (from column 2) repeats its first
/// expert at a negative weight.
fn wide_case(x_all: &[f32], embd: usize, k: usize, pool: usize, n_expert: usize) -> Case {
    let n_tokens = x_all.len() / embd;
    let mut rng = Stream(0x5eed_0000 ^ ((k as u64) << 16) ^ (pool as u64));
    let mut ids: Vec<u32> = (0..n_expert as u32).collect();
    for i in (1..ids.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        ids.swap(i, j);
    }
    let pool = &ids[..pool];
    let (hot, rest) = pool.split_at(4);
    let mut data = Vec::with_capacity(k * embd);
    let mut lists = Vec::with_capacity(k);
    let mut walk = 0usize;
    for j in 0..k {
        let scale = 1.0 + j as f32 / 64.0;
        let t = j % n_tokens;
        data.extend(x_all[t * embd..(t + 1) * embd].iter().map(|&v| v * scale));
        let len = match j % 10 {
            3 => LIST,
            4 => 0,
            5 => 1,
            6 => 3,
            8 => 7,
            9 => 2,
            _ => 6,
        };
        let mut l: Vec<(u32, f32)> = Vec::with_capacity(LIST);
        if len > 0 {
            l.push((hot[j % hot.len()], 0.05 + 0.25 * rng.unit()));
        }
        while l.len() < len {
            let e = rest[walk % rest.len()];
            walk += 1;
            if l.iter().all(|&(f, _)| f != e) {
                l.push((e, 0.05 + 0.25 * rng.unit()));
            }
        }
        if j % 13 == 2 && !l.is_empty() && l.len() < LIST {
            l.push((l[0].0, -0.5));
        }
        lists.push(l);
    }
    Case {
        x: Tensor2::from_vec(embd, k, data),
        lists,
    }
}

/// The routed case of `k` columns on one layer: column `j` is token
/// `j % n_tokens` of `x_all` scaled by `1 - j/(2k)`, routed to `n_used`
/// distinct experts drawn uniformly from the layer's `n_expert` at weights in
/// [0.05, 0.3).
fn routed_case(x_all: &[f32], embd: usize, k: usize, n_expert: usize, n_used: usize) -> Case {
    let n_tokens = x_all.len() / embd;
    let mut rng = Stream(0x0b17_ba5e_0000 ^ k as u64);
    let mut data = Vec::with_capacity(k * embd);
    let mut lists = Vec::with_capacity(k);
    for j in 0..k {
        let scale = 1.0 - j as f32 / (2 * k) as f32;
        let t = j % n_tokens;
        data.extend(x_all[t * embd..(t + 1) * embd].iter().map(|&v| v * scale));
        let mut l: Vec<(u32, f32)> = Vec::with_capacity(n_used);
        while l.len() < n_used {
            let e = (rng.next() % n_expert as u64) as u32;
            if l.iter().all(|&(f, _)| f != e) {
                l.push((e, 0.05 + 0.25 * rng.unit()));
            }
        }
        lists.push(l);
    }
    Case {
        x: Tensor2::from_vec(embd, k, data),
        lists,
    }
}

/// The columns each distinct expert of `case` carries.
fn cols_by_expert(case: &Case) -> std::collections::HashMap<u32, usize> {
    let mut n = std::collections::HashMap::new();
    for l in &case.lists {
        let mut seen: Vec<u32> = l.iter().map(|&(e, _)| e).collect();
        seen.sort_unstable();
        seen.dedup();
        for e in seen {
            *n.entry(e).or_insert(0usize) += 1;
        }
    }
    n
}

/// Columns per distinct expert of `case`: (fewest, most, experts past one
/// tile run of `qdot::TILE_COLS`).
fn cols_per_expert(case: &Case) -> (usize, usize, usize) {
    let n = cols_by_expert(case);
    let lo = n.values().copied().min().unwrap_or(0);
    let hi = n.values().copied().max().unwrap_or(0);
    let past = n.values().filter(|&&m| m > qdot::TILE_COLS).count();
    (lo, hi, past)
}

/// The columns the most-listed expert of `case` carries.
fn max_cols_per_expert(case: &Case) -> usize {
    cols_by_expert(case).into_values().max().unwrap_or(0)
}

#[test]
#[ignore = "hw: needs the box and the V4.1 shards"]
fn hw_union_wide_matches_per_column_v41() {
    let path = workstation::model_v41();
    let split = Split::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let src = R8Source::rows(&split);
    let hp = Hparams::read(&split).unwrap_or_else(|e| panic!("hyperparameters of {path}: {e}"));
    let (embd, ff, n_used) = (hp.n_embd, hp.experts.ff, hp.experts.n_used);
    let mut host = HostScratch::new(embd, ff, LIST).expect("a scratch of LIST experts");
    let mut us = UnionScratch::new_routed(embd, ff, UNION_MAX_COLS, LIST)
        .expect("a scratch of UNION_MAX_COLS");
    // One routed layer per down type the file carries for its routed experts.
    let mut picked: Vec<(usize, HostLayer)> = Vec::new();
    for l in 0..hp.n_layer {
        let Some(layer) = host::layer(src, &hp, l).unwrap_or_else(|e| panic!("layer {l}: {e}"))
        else {
            continue;
        };
        let ty = layer.stacks()[2].info().ty;
        if picked.iter().all(|(_, p)| p.stacks()[2].info().ty != ty) {
            picked.push((l, layer));
        }
    }
    assert!(
        picked.len() >= 2,
        "the gate wants a Q5_K-down and a Q4_K-down routed layer, the file gives {}",
        picked.len()
    );
    let t0 = std::time::Instant::now();
    let mut failed: Vec<(usize, usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, usize, &str)> = Vec::new();
    let mut every_expert = true;
    let mut routed_spread = true;
    for (l, layer) in &picked {
        let n_expert = layer.n_expert();
        let x_all = v41_x(*l, embd);
        for (k, pool) in WIDE {
            let pool = pool.unwrap_or(n_expert).min(n_expert);
            let case = wide_case(&x_all, embd, k, pool, n_expert);
            let want = per_column(layer, src, &case, &mut host);
            let lists = case.slices();
            let mut line = format!(
                "layer={l} down={:?} k={k} pool={pool} slots={} union={} max_cols_per_expert={}",
                layer.stacks()[2].info().ty,
                case.slots(),
                case.union(),
                max_cols_per_expert(&case)
            );
            if pool == n_expert {
                every_expert &= case.union() == n_expert;
            }
            let mut diff = 0;
            let mut counted = true;
            for (arm, on, ahead) in LANE_ARMS {
                ops::set_defer_quant(Some(on));
                ops::set_lane_prefetch(ahead);
                let mut got = vec![f32::NAN; embd * k];
                let (r, ds, dp) = dispatched(&mut us, |us| {
                    layer.experts_union_into(src, &case.x, &lists, &mut got, us)
                });
                ops::set_defer_quant(None);
                ops::set_lane_prefetch(bloomery_levers::LANE_PREFETCH_DEFAULT);
                r.unwrap_or_else(|e| panic!("layer {l} k {k} {arm}: {e}"));
                let d = diff_cells(&got, &want);
                let want_d = call_dispatches(k, case.slots(), on);
                line += &format!(" {arm}: diff_cells={d} {}", dispatch_note(ds, dp, want_d));
                if d != 0 {
                    failed.push((*l, k, arm));
                }
                if !dispatches_ok(ds, dp, want_d) {
                    miscounted.push((*l, k, arm));
                    counted = false;
                }
                diff += d;
            }
            println!(
                "{line} {}",
                if diff == 0 && counted { "PASS" } else { "FAIL" }
            );
        }
        let case = routed_case(&x_all, embd, ROUTED_K, n_expert, n_used);
        let want = per_column(layer, src, &case, &mut host);
        let lists = case.slices();
        let (lo, hi, past) = cols_per_expert(&case);
        let mut line = format!(
            "layer={l} down={:?} k={ROUTED_K} routed slots={} union={} cols_per_expert={lo}..{hi} \
             past_one_run={past}",
            layer.stacks()[2].info().ty,
            case.slots(),
            case.union(),
        );
        routed_spread &= lo < hi && past > 0 && past < case.union();
        let mut diff = 0;
        let mut counted = true;
        for (arm, on, ahead) in LANE_ARMS {
            ops::set_defer_quant(Some(on));
            ops::set_lane_prefetch(ahead);
            let mut got = vec![f32::NAN; embd * ROUTED_K];
            let (r, ds, dp) = dispatched(&mut us, |us| {
                layer.experts_union_into(src, &case.x, &lists, &mut got, us)
            });
            ops::set_defer_quant(None);
            ops::set_lane_prefetch(bloomery_levers::LANE_PREFETCH_DEFAULT);
            r.unwrap_or_else(|e| panic!("layer {l} routed {arm}: {e}"));
            let d = diff_cells(&got, &want);
            let want_d = call_dispatches(ROUTED_K, case.slots(), on);
            line += &format!(" {arm}: diff_cells={d} {}", dispatch_note(ds, dp, want_d));
            if d != 0 {
                failed.push((*l, ROUTED_K, arm));
            }
            if !dispatches_ok(ds, dp, want_d) {
                miscounted.push((*l, ROUTED_K, arm));
                counted = false;
            }
            diff += d;
        }
        println!(
            "{line} {}",
            if diff == 0 && counted { "PASS" } else { "FAIL" }
        );
    }
    println!("union wide: wall {:.1} s", t0.elapsed().as_secs_f64());
    assert!(
        routed_spread,
        "the routed case must mix experts of one tile run with experts of more"
    );
    assert!(
        every_expert,
        "the k = 512 case must serve every expert of its layer in one call"
    );
    assert!(
        failed.is_empty(),
        "{} (layer, k, arm) wide cases differ from their one-column calls: {failed:?}",
        failed.len()
    );
    assert!(
        miscounted.is_empty(),
        "{} (layer, k, arm) wide calls issued other than five dispatches: {miscounted:?}",
        miscounted.len()
    );
    println!(
        "PASSED: union wide — experts_union_into equals experts_into column for column, bit for \
         bit, at k = 16, 64, 512 (the last over every expert of the layer) and a routed k = 512 \
         on a Q5_K-down and a Q4_K-down layer under both deferral arms and the lane packs' \
         prefetch, five pool dispatches a call"
    );
}

/// A group tail's case of `cols` columns on one layer: column `j` is token
/// `j % n_tokens` of `x_all` scaled by `1 + j/(4k)`; its `n_used` distinct
/// experts are drawn by rank from weights `1/(rank + 1)` over a shuffled order
/// of the layer's `n_expert`, at weights in [0.05, 0.3), and the list keeps
/// those of the cold half's ranks in draw order; every 13th list (from column
/// 2) that kept one and has room repeats its first at a negative weight.
fn tail_case(x_all: &[f32], embd: usize, cols: usize, n_expert: usize, n_used: usize) -> Case {
    let n_tokens = x_all.len() / embd;
    let mut rng = Stream(0x7a11_0000 ^ cols as u64);
    let mut order: Vec<u32> = (0..n_expert as u32).collect();
    for i in (1..order.len()).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let mut cdf = Vec::with_capacity(n_expert);
    let mut acc = 0.0f64;
    for r in 0..n_expert {
        acc += 1.0 / (r as f64 + 1.0);
        cdf.push(acc);
    }
    let cold = n_expert / 2;
    let mut data = Vec::with_capacity(cols * embd);
    let mut lists = Vec::with_capacity(cols);
    for j in 0..cols {
        let scale = 1.0 + j as f32 / (4 * cols) as f32;
        let t = j % n_tokens;
        data.extend(x_all[t * embd..(t + 1) * embd].iter().map(|&v| v * scale));
        let mut ranks: Vec<usize> = Vec::with_capacity(n_used);
        let mut l: Vec<(u32, f32)> = Vec::with_capacity(LIST);
        while ranks.len() < n_used {
            let u = f64::from(rng.unit()) * acc;
            let r = cdf.partition_point(|&c| c <= u).min(n_expert - 1);
            if ranks.contains(&r) {
                continue;
            }
            ranks.push(r);
            let w = 0.05 + 0.25 * rng.unit();
            if r >= cold {
                l.push((order[r], w));
            }
        }
        if j % 13 == 2 && !l.is_empty() && l.len() < LIST {
            l.push((l[0].0, -0.5));
        }
        lists.push(l);
    }
    Case {
        x: Tensor2::from_vec(embd, cols, data),
        lists,
    }
}

/// `case` through the calls one batch at a time: `UNION_MAX_COLS` columns a
/// call, each a view of `case.x` at its offset, through `us`, concatenated.
fn batch_calls(
    layer: &HostLayer,
    src: R8Source<'_>,
    case: &Case,
    us: &mut UnionScratch,
) -> Vec<f32> {
    let (embd, k) = (case.x.ne0, case.x.ne1);
    let lists = case.slices();
    let mut want = vec![f32::NAN; embd * k];
    for c0 in (0..k).step_by(UNION_MAX_COLS) {
        let c1 = (c0 + UNION_MAX_COLS).min(k);
        let x = Tensor2View::new(&case.x.data[c0 * embd..c1 * embd], embd, c1 - c0)
            .unwrap_or_else(|e| panic!("view of columns {c0}..{c1}: {e}"));
        layer
            .experts_union_into(src, x, &lists[c0..c1], &mut want[c0 * embd..c1 * embd], us)
            .unwrap_or_else(|e| panic!("batch call of columns {c0}..{c1}: {e}"));
    }
    want
}

/// Experts of `case` whose columns fall in more than one batch of
/// `UNION_MAX_COLS`.
fn experts_across_batches(case: &Case) -> usize {
    let mut batches: std::collections::HashMap<u32, Vec<usize>> = std::collections::HashMap::new();
    for (j, l) in case.lists.iter().enumerate() {
        for &(e, _) in l {
            let b = batches.entry(e).or_default();
            if !b.contains(&(j / UNION_MAX_COLS)) {
                b.push(j / UNION_MAX_COLS);
            }
        }
    }
    batches.values().filter(|b| b.len() > 1).count()
}

#[test]
#[ignore = "hw: needs the box and the V4.1 shards"]
fn hw_union_tail_matches_batches_v41() {
    let path = workstation::model_v41();
    let split = Split::open(&path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let src = R8Source::rows(&split);
    let hp = Hparams::read(&split).unwrap_or_else(|e| panic!("hyperparameters of {path}: {e}"));
    let (embd, ff, n_used) = (hp.n_embd, hp.experts.ff, hp.experts.n_used);
    let mut us = UnionScratch::new_routed(embd, ff, UNION_MAX_COLS, LIST)
        .expect("a scratch of UNION_MAX_COLS");
    let mut tail = UnionScratch::new_tail(embd, ff, UNION_TAIL_MAX_GROUPS, TAIL_SLOTS, LIST)
        .expect("a tail scratch of UNION_TAIL_MAX_GROUPS batches");
    let mut picked: Vec<(usize, HostLayer)> = Vec::new();
    for l in 0..hp.n_layer {
        let Some(layer) = host::layer(src, &hp, l).unwrap_or_else(|e| panic!("layer {l}: {e}"))
        else {
            continue;
        };
        let ty = layer.stacks()[2].info().ty;
        if picked.iter().all(|(_, p)| p.stacks()[2].info().ty != ty) {
            picked.push((l, layer));
        }
    }
    assert!(
        picked.len() >= 2,
        "the gate wants a Q5_K-down and a Q4_K-down routed layer, the file gives {}",
        picked.len()
    );
    let t0 = std::time::Instant::now();
    let mut failed: Vec<(usize, usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, usize, &str)> = Vec::new();
    let mut spread = true;
    let mut whole_and_cut = true;
    for (l, layer) in &picked {
        let n_expert = layer.n_expert();
        let x_all = v41_x(*l, embd);
        // Each case with whether it runs cut and whether it is a tail's lists.
        let mut cases: Vec<(Case, bool, bool)> = TAILS
            .iter()
            .map(|&(g, short)| {
                let cols = g * UNION_MAX_COLS - short;
                (tail_case(&x_all, embd, cols, n_expert, n_used), false, true)
            })
            .collect();
        let wide = UNION_TAIL_MAX_GROUPS * UNION_MAX_COLS;
        // Past the budget: every slot of every column.
        cases.push((
            routed_case(&x_all, embd, wide, n_expert, n_used),
            true,
            false,
        ));
        // One slot a column, each of four experts listed by about a quarter
        // of the columns: under the budget, each expert past a batch's
        // columns.
        cases.push((routed_case(&x_all, embd, wide, 4, 1), false, false));
        for (case, cut, tail_lists) in &cases {
            let k = case.x.ne1;
            let lists = case.slices();
            let across = experts_across_batches(case);
            let mut line = format!(
                "layer={l} down={:?} k={k} slots={} union={} max_cols_per_expert={} \
                 experts_across_batches={across}",
                layer.stacks()[2].info().ty,
                case.slots(),
                case.union(),
                max_cols_per_expert(case)
            );
            if *tail_lists {
                spread &= across > 0 && case.union() > LIST;
            }
            let mut diff = 0;
            let mut counted = true;
            for (arm, on) in ARMS {
                ops::set_defer_quant(Some(on));
                let want = batch_calls(layer, src, case, &mut us);
                let cuts = tail.cut_calls();
                let mut got = vec![f32::NAN; embd * k];
                let (r, ds, dp) = dispatched(&mut tail, |tail| {
                    layer.experts_union_into(src, &case.x, &lists, &mut got, tail)
                });
                ops::set_defer_quant(None);
                r.unwrap_or_else(|e| panic!("layer {l} tail k {k} {arm}: {e}"));
                let ran_cut = tail.cut_calls() == cuts + 1;
                whole_and_cut &= ran_cut == *cut && tail.cut_calls() <= cuts + 1;
                let want_d = if *cut {
                    (0..k)
                        .step_by(UNION_MAX_COLS)
                        .map(|c0| {
                            let part = &case.lists[c0..(c0 + UNION_MAX_COLS).min(k)];
                            call_dispatches(part.len(), part.iter().map(Vec::len).sum(), on)
                        })
                        .sum()
                } else {
                    call_dispatches(k, case.slots(), on)
                };
                let d = diff_cells(&got, &want);
                line += &format!(
                    " {arm}: {} diff_cells={d} {}",
                    if ran_cut { "cut" } else { "whole" },
                    dispatch_note(ds, dp, want_d)
                );
                if d != 0 {
                    failed.push((*l, k, arm));
                }
                if !dispatches_ok(ds, dp, want_d) {
                    miscounted.push((*l, k, arm));
                    counted = false;
                }
                diff += d;
            }
            println!(
                "{line} {}",
                if diff == 0 && counted { "PASS" } else { "FAIL" }
            );
        }
    }
    println!("union tail: wall {:.1} s", t0.elapsed().as_secs_f64());
    assert!(
        spread,
        "a tail case must spread experts over several batches and plan more than one list's experts"
    );
    assert!(
        whole_and_cut,
        "the tail cases and the four-expert routing must run whole and the routing past the budget \
         cut, once a call"
    );
    assert!(
        failed.is_empty(),
        "{} (layer, k, arm) tail calls differ from their batch calls: {failed:?}",
        failed.len()
    );
    assert!(
        miscounted.is_empty(),
        "{} (layer, k, arm) tail calls issued other than their dispatches: {miscounted:?}",
        miscounted.len()
    );
    println!(
        "PASSED: union tail — one call over {} and {} columns through a tail scratch of {TAIL_SLOTS} \
         slots equals the calls one batch at a time, column for column, bit for bit, on a Q5_K-down \
         and a Q4_K-down layer under both deferral arms, and so does a routing with experts past a \
         batch's columns; a routing past the budget runs cut into batch calls, counted; five pool \
         dispatches a call",
        TAILS[0].0 * UNION_MAX_COLS - TAILS[0].1,
        TAILS[1].0 * UNION_MAX_COLS - TAILS[1].1
    );
}

/// V2-Lite, the file the stage-1 gates open: `$BLOOMERY_MODEL` or the box's
/// default path.
fn v2lite_path() -> String {
    std::env::var("BLOOMERY_MODEL")
        .unwrap_or_else(|_| "/models/small/DeepSeek-V2-Lite-Chat.Q3_K_M.gguf".into())
}

#[test]
#[ignore = "hw: needs the box and the V2-Lite model file"]
fn hw_union_file_matches_per_column_v2lite() {
    let g = gguf::Gguf::open(v2lite_path()).unwrap();
    let derived = model::arch::deepseek2::derived::Derived::new(&g).unwrap();
    let plan = derived.block_plan(1).unwrap().moe().unwrap();
    let embd = plan.gate_views[0].dims[0] as usize;
    let n_expert = plan.gate_views.len() as u32;
    // Six seeded columns, six experts each from a rotating window of eight
    // ids: consecutive columns share most of their experts, in orders that
    // differ; column 2 repeats an expert at a negative weight.
    let pool = [3u32, 17, 60, 5, 9, 40, 22, 1].map(|e| e % n_expert);
    let k = 6;
    let mut data = Vec::with_capacity(k * embd);
    let mut lists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(k);
    for j in 0..k {
        data.extend(seeded(embd, j as u64 + 1));
        let mut l: Vec<(u32, f32)> = (0..6)
            .map(|s| (pool[(j + 5 * s) % pool.len()], 0.125 * (s as f32 + 1.0)))
            .collect();
        if j == 2 {
            l.push((l[0].0, -0.5));
        }
        lists.push(l);
    }
    let x = Tensor2::from_vec(embd, k, data);
    let mut host =
        model::moe::HostScratch::new(embd, plan.meta.ff, LIST).expect("a scratch of LIST experts");
    let mut want = vec![f32::NAN; embd * k];
    for (j, list) in lists.iter().enumerate() {
        let xj = Tensor2::from_vec(embd, 1, x.col(j).to_vec());
        model::moe::experts_into(
            &g,
            plan,
            &xj,
            list,
            &mut want[j * embd..(j + 1) * embd],
            &mut host,
        )
        .unwrap();
    }
    let slices: Vec<&[(u32, f32)]> = lists.iter().map(Vec::as_slice).collect();
    let mut us = UnionScratch::new_routed(embd, plan.meta.ff, SMALL_COLS, LIST)
        .expect("a scratch of SMALL_COLS columns");
    let mut total = 0;
    let mut counted = true;
    for (arm, on) in ARMS {
        ops::set_defer_quant(Some(on));
        let mut got = vec![f32::NAN; embd * k];
        let (r, ds, dp) = dispatched(&mut us, |us| {
            model::moe::experts_union_into(&g, plan, &x, &slices, &mut got, us)
        });
        ops::set_defer_quant(None);
        r.unwrap_or_else(|e| panic!("v2lite union {arm}: {e}"));
        let d = diff_cells(&got, &want);
        let want_d = call_dispatches(k, slices.iter().map(|l| l.len()).sum(), on);
        println!(
            "v2lite block=1 k={k} {arm}: diff_cells={d} {}",
            dispatch_note(ds, dp, want_d)
        );
        counted &= dispatches_ok(ds, dp, want_d);
        total += d;
    }
    assert_eq!(
        total, 0,
        "the one-file union entry must equal experts_into column for column, bit for bit"
    );
    assert!(
        counted,
        "the one-file union entry issues its calls' dispatches"
    );
    println!("PASSED: union v2lite — experts_union_into (one file) equals experts_into per column");
}

/// The r8 lane's synthetic layer: `embd`, `ff` and experts. A gate row is two
/// super-blocks, an expert 32 row-lane groups — past the 18 of a steal block,
/// so blocks cut experts — and the lists draw from all 32 experts.
const R8_LAYER: (usize, usize, usize) = (512, 256, 32);

/// The r8 lane's column counts: one column, the widest call that claims, the
/// narrowest past the claims, and two wide calls whose experts carry many
/// columns (tile runs cut evenly, of every length up to eight).
const R8_KS: [usize; 5] = [1, 8, 9, 64, 512];

#[test]
#[ignore = "hw: the box's CPU (the row-lane tile runs on AVX2); reads no model file"]
fn hw_union_r8_matches_file_rows() {
    let layer = r8layer::Layer::write("union", R8_LAYER.0, R8_LAYER.1, R8_LAYER.2, GgmlType::Q4_K);
    let (embd, ff, n_expert) = (layer.embd, layer.ff, layer.n_expert);
    let split = Split::open(&layer.source).unwrap();
    let side = HostR8::On(Arc::new(
        Sidecar::open(&layer.sidecar, &split, Weights::Mapped { populate: false })
            .unwrap_or_else(|e| panic!("open {}: {e}", layer.sidecar.display())),
    ));
    let src = R8Source::of(&split, &side).unwrap();
    let spec = layer.spec();
    let rows = HostLayer::build(R8Source::rows(&split), &spec).unwrap();
    let r8 = HostLayer::build(src, &spec).unwrap();
    assert_eq!(
        r8.layouts(),
        [RowLayout::R8, RowLayout::R8, RowLayout::Rows],
        "the gate and the up are the sidecar's"
    );
    let x_all: Vec<f32> = (0..4).flat_map(|t| seeded(embd, 0x7e8 + t)).collect();
    let mut host = HostScratch::new(embd, ff, LIST).expect("a scratch of LIST experts");
    let mut us = UnionScratch::new_routed(embd, ff, UNION_MAX_COLS, LIST)
        .expect("a scratch of UNION_MAX_COLS");
    let mut failed: Vec<(usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, &str)> = Vec::new();
    let mut spread = (usize::MAX, 0usize);
    for k in R8_KS {
        let case = wide_case(&x_all, embd, k, n_expert, n_expert);
        let want = per_column(&rows, R8Source::rows(&split), &case, &mut host);
        assert!(
            want.iter().all(|v| v.is_finite()),
            "k {k}: the file's rows give finite values"
        );
        let decode = per_column(&r8, src, &case, &mut host);
        let dd = diff_cells(&decode, &want);
        if dd != 0 {
            failed.push((k, "experts_into"));
        }
        let (lo, hi, past) = cols_per_expert(&case);
        spread = (spread.0.min(lo), spread.1.max(hi));
        let lists = case.slices();
        let mut line = format!(
            "r8 k={k} slots={} union={} cols_per_expert={lo}..{hi} past_one_run={past} \
             experts_into: diff_cells={dd}",
            case.slots(),
            case.union()
        );
        let mut clean = dd == 0;
        for (arm, on) in ARMS {
            ops::set_defer_quant(Some(on));
            let mut got = vec![f32::NAN; embd * k];
            let (r, ds, dp) = dispatched(&mut us, |us| {
                r8.experts_union_into(src, &case.x, &lists, &mut got, us)
            });
            ops::set_defer_quant(None);
            r.unwrap_or_else(|e| panic!("r8 k {k} {arm}: {e}"));
            let d = diff_cells(&got, &want);
            let want_d = call_dispatches(k, case.slots(), on);
            line += &format!(" {arm}: diff_cells={d} {}", dispatch_note(ds, dp, want_d));
            if d != 0 {
                failed.push((k, arm));
                clean = false;
            }
            if !dispatches_ok(ds, dp, want_d) {
                miscounted.push((k, arm));
                clean = false;
            }
        }
        println!("{line} {}", if clean { "PASS" } else { "FAIL" });
    }
    assert!(
        spread.0 <= 1 && spread.1 > 2 * qdot::TILE_COLS,
        "the cases must give experts one column and experts several tile runs, got {spread:?}"
    );
    assert!(
        failed.is_empty(),
        "{} (k, call) r8 cases differ from the file's rows: {failed:?}",
        failed.len()
    );
    assert!(
        miscounted.is_empty(),
        "{} (k, arm) r8 calls issued other than their dispatches: {miscounted:?}",
        miscounted.len()
    );
    println!(
        "PASSED: union r8 — a layer whose gate and up are the sidecar's row-lane copies equals the \
         file's rows column for column, bit for bit, through experts_into and the union call at \
         k = 1, 8, 9, 64, 512 under both deferral arms, in 2 / 4 pool dispatches a call up to \
         k = 8 and 5 past it"
    );
}

/// The Q8_0 down lane's synthetic layer: `embd`, `ff` and experts. A down row of `ff` = 480
/// values is 15 Q8_0 blocks — three x4 groups of its q8_2 column and three tail blocks, the
/// most a column carries.
const Q8_LAYER: (usize, usize, usize) = (512, 480, 4);

/// The Q8_0 lane's ten columns, each listing one expert at weight 1.0: experts 0 to 3 carry 4,
/// 3, 2 and 1 columns.
const Q8_EXPERTS: [u32; 10] = [0, 1, 2, 3, 0, 1, 2, 0, 1, 0];

/// The Q8_0 lane's column counts: one column, the widest call that claims, and all ten slots.
const Q8_KS: [usize; 3] = [1, 8, 10];

const Q8_GATE: &str = "blk.0.ffn_gate_exps.weight";
const Q8_UP: &str = "blk.0.ffn_up_exps.weight";
const Q8_DOWN: &str = "blk.0.ffn_down_exps.weight";

/// f32's unit roundoff.
const U: f64 = 1.0 / 16_777_216.0;

/// A one-file gguf of synthetic stacks, `(name, type, [k, n, n_expert], bytes)` each, written
/// with `gguf::write` into a directory of its own (removed on drop).
struct StackFile {
    dir: std::path::PathBuf,
    source: std::path::PathBuf,
}

impl StackFile {
    fn write(tag: &str, stacks: &[(&str, GgmlType, [usize; 3], &[u8])]) -> StackFile {
        use gguf::write::{Layout, TensorDecl, Writer};
        let dir = std::env::temp_dir().join(format!("{tag}-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("layer.gguf");
        let decls: Vec<TensorDecl> = stacks
            .iter()
            .map(|&(name, ty, dims, b)| TensorDecl {
                name: name.to_string(),
                dims: dims.map(|d| d as u64).to_vec(),
                type_id: ty.as_u32(),
                nbytes: b.len() as u64,
            })
            .collect();
        let layout = Layout::new(&[], decls).unwrap();
        let file = std::io::BufWriter::new(std::fs::File::create(&source).unwrap());
        let mut w = Writer::new(file, layout).unwrap();
        for &(name, _, _, b) in stacks {
            w.tensor(name, b).unwrap();
        }
        w.finish().unwrap();
        StackFile { dir, source }
    }
}

impl Drop for StackFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// One routed layer — Q4_K gate and up, a Q8_0 or Q6_K down — and the stacks' bytes its file holds.
struct Q8Layer {
    file: StackFile,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

impl Q8Layer {
    fn write(embd: usize, ff: usize, n_expert: usize, down_ty: GgmlType) -> Q8Layer {
        let gate = q8_stack(GgmlType::Q4_K, [embd, ff, n_expert], 0x6a7e);
        let up = q8_stack(GgmlType::Q4_K, [embd, ff, n_expert], 0x0b);
        let down = q8_stack(down_ty, [ff, embd, n_expert], 0xd0);
        let file = StackFile::write(
            &format!("q8layer-{down_ty}"),
            &[
                (Q8_GATE, GgmlType::Q4_K, [embd, ff, n_expert], &gate),
                (Q8_UP, GgmlType::Q4_K, [embd, ff, n_expert], &up),
                (Q8_DOWN, down_ty, [ff, embd, n_expert], &down),
            ],
        );
        Q8Layer {
            file,
            gate,
            up,
            down,
        }
    }
}

/// A stack `[k, n, n_expert]` of `ty` (Q4_K, Q6_K, Q8_0, IQ2_XXS or IQ1_S): xorshift bytes, each
/// block's scales set finite — Q4_K's `d` 2^-7 and `dmin` 2^-8, Q6_K's `d` 2^-10 (its sixteen i8
/// scales the xorshift's), Q8_0's `d` of either sign at 2^-7 .. 2^-3, IQ2_XXS's and IQ1_S's `d` 2^-10
/// (every other bit of their blocks is a valid grid index, sign, delta or scale).
fn q8_stack(ty: GgmlType, [k, n, n_expert]: [usize; 3], seed: u64) -> Vec<u8> {
    let (bs, ts) = (
        ty.blck_size().unwrap() as usize,
        ty.type_size().unwrap() as usize,
    );
    let mut state = seed | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut b: Vec<u8> = (0..k / bs * n * n_expert * ts)
        .map(|_| next() as u8)
        .collect();
    for blk in b.chunks_mut(ts) {
        match ty {
            GgmlType::Q4_K => {
                blk[0..2].copy_from_slice(&0x2000u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x1C00u16.to_le_bytes());
            }
            GgmlType::Q6_K => blk[208..210].copy_from_slice(&0x1400u16.to_le_bytes()),
            GgmlType::IQ2_XXS | GgmlType::IQ1_S => {
                blk[0..2].copy_from_slice(&0x1400u16.to_le_bytes());
            }
            GgmlType::Q8_0 => {
                let r = next();
                let (exp, mant, sign) = (
                    (8 + r % 5) as u16,
                    (r >> 8) as u16 & 0x3ff,
                    (r >> 20) as u16 & 1,
                );
                let h = (sign << 15) | (exp << 10) | mant;
                blk[0..2].copy_from_slice(&h.to_le_bytes());
            }
            _ => panic!("no synthetic stack of {ty}"),
        }
    }
    b
}

/// `n·u / (1 − n·u)`: the relative bound of `n` roundings.
fn gamma(n: f64) -> f64 {
    n * U / (1.0 - n * U)
}

/// The Q8_0 down lane. Each column's output is its one slot's down (`0 + 1.0·d`, exact), held
/// to the f64 dot `R` of the down row's dequantized values `w` (exact in f32: an f16 scale
/// times an i8 code) with the combine `h` — `h` from the calls the tier makes, `quantize_col`,
/// `dot_row` of the Q4_K gate and up, `swiglu_clamp` at the layer's limit. The band, derived
/// before the run, per 32-value block `b` of the row, `W_b = Σ|w|` and `M_b = max|h|` over it:
///
/// 1. h's q8_2 quantization. `d_a = bf16(M_b/127)` is within 2^-8 of `M_b/127`; a code is
///    `nearest_int(fl(h·fl(1/d_a)))`, at most `127/(1 − 2^-8) < 127.5` in magnitude, so none
///    saturates, and `|d_a·q − h| ≤ d_a·(1/2 + 268u) ≤ (M_b/254)(1 + 2^-7)`. Summed:
///    `Σ_b W_b·(M_b/254)(1 + 2^-7)`.
/// 2. Float order. A leaf — one block's lane partial times `f16(d_w)·bf16(d_a)` — takes one
///    product rounding, one FMA per term its lane accumulates (`nb/4` groups and `nb%4` tail
///    blocks: 6 here), three hsum levels: `n = 1 + 6 + 3 = 10`, so `γ_10·Σ|leaves|`, with
///    `|w·d_a·q| ≤ |w|·M_b·(128/127)(1 + 2^-7)`.
/// 3. The f64 reference's own sum: `ff·2^-53·Σ|w·h|`.
///
/// Then the union call at k = 1, 8 and 10 against `experts_into` of every column, bit for bit.
#[test]
#[ignore = "hw: the box's CPU (qdot's fused kernels run on AVX2); reads no model file"]
fn hw_union_q8_0_down_matches_dequant() {
    let (embd, ff, n_expert) = Q8_LAYER;
    let layer = Q8Layer::write(embd, ff, n_expert, GgmlType::Q8_0);
    let split = Split::open(&layer.file.source).unwrap();
    let src = R8Source::rows(&split);
    let spec = HostLayerSpec {
        gate: Q8_GATE,
        up: Q8_UP,
        down: Q8_DOWN,
        n_expert,
        embd,
        ff,
        swiglu_limit: 0.0,
    };
    let host_layer =
        HostLayer::build(src, &spec).unwrap_or_else(|e| panic!("a Q8_0 down must build: {e}"));
    let k = Q8_EXPERTS.len();
    let x_all: Vec<f32> = (0..k)
        .flat_map(|j| seeded(embd, 0x0800 + j as u64))
        .collect();
    let case = Case {
        x: Tensor2::from_vec(embd, k, x_all),
        lists: Q8_EXPERTS.iter().map(|&e| vec![(e, 1.0f32)]).collect(),
    };
    let mut host = HostScratch::new(embd, ff, LIST).expect("a scratch of LIST experts");
    let want = per_column(&host_layer, src, &case, &mut host);

    let (row_gu, row_d) = (144 * embd / 256, 34 * ff / 32);
    let nb = ff / 32;
    let n = 1.0 + (nb / 4 + nb % 4) as f64 + 3.0;
    let mut xq = vec![0u8; qdot::col_bytes(GgmlType::Q4_K, embd)];
    let (mut g, mut u, mut h) = (vec![0.0f32; ff], vec![0.0f32; ff], vec![0.0f32; ff]);
    let mut w = vec![0.0f32; ff];
    let (mut outside, mut worst) = (0usize, 0.0f64);
    for (j, &e) in Q8_EXPERTS.iter().enumerate() {
        let e = e as usize;
        qdot::quantize_col(GgmlType::Q4_K, case.x.col(j), &mut xq);
        for r in 0..ff {
            let at = (e * ff + r) * row_gu;
            g[r] = qdot::dot_row(GgmlType::Q4_K, &layer.gate[at..at + row_gu], &xq, embd).unwrap();
            u[r] = qdot::dot_row(GgmlType::Q4_K, &layer.up[at..at + row_gu], &xq, embd).unwrap();
        }
        qdot::swiglu_clamp(&g, &u, spec.swiglu_limit, &mut h);
        let m: Vec<f64> = h
            .chunks(32)
            .map(|b| b.iter().fold(0.0f64, |a, &v| a.max(f64::from(v).abs())))
            .collect();
        for o in 0..embd {
            let at = (e * embd + o) * row_d;
            gguf::dequant_row(GgmlType::Q8_0, &layer.down[at..at + row_d], &mut w).unwrap();
            let r: f64 = w
                .iter()
                .zip(&h)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let (mut quant, mut leaves) = (0.0f64, 0.0f64);
            for (bw, &mb) in w.chunks(32).zip(&m) {
                let wb: f64 = bw.iter().map(|&v| f64::from(v).abs()).sum();
                quant += wb * mb / 254.0 * (1.0 + 2f64.powi(-7));
                leaves += wb * mb * (128.0 / 127.0) * (1.0 + 2f64.powi(-7));
            }
            let wh: f64 = w
                .iter()
                .zip(&h)
                .map(|(&a, &b)| (f64::from(a) * f64::from(b)).abs())
                .sum();
            let band = quant + gamma(n) * leaves + ff as f64 * 2f64.powi(-53) * wh;
            let err = (f64::from(want[j * embd + o]) - r).abs();
            if err.is_nan() || err > band {
                outside += 1;
            }
            worst = worst.max(err / band);
        }
    }
    println!(
        "q8_0 down: {k} slots x {embd} rows against the f64 dequant dot: {outside} cells outside \
         the band, max err/band {worst:.3}"
    );

    let mut us = UnionScratch::new_routed(embd, ff, k, LIST).expect("a scratch of ten columns");
    let mut failed: Vec<(usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, &str)> = Vec::new();
    for kk in Q8_KS {
        let sub = Case {
            x: Tensor2::from_vec(embd, kk, case.x.data[..kk * embd].to_vec()),
            lists: case.lists[..kk].to_vec(),
        };
        let lists = sub.slices();
        let mut line = format!(
            "q8_0 down k={kk} slots={} union={}",
            sub.slots(),
            sub.union()
        );
        for (arm, on) in ARMS {
            ops::set_defer_quant(Some(on));
            let mut got = vec![f32::NAN; embd * kk];
            let (r, ds, dp) = dispatched(&mut us, |us| {
                host_layer.experts_union_into(src, &sub.x, &lists, &mut got, us)
            });
            ops::set_defer_quant(None);
            r.unwrap_or_else(|e| panic!("q8_0 down k {kk} {arm}: {e}"));
            let d = diff_cells(&got, &want[..kk * embd]);
            let want_d = call_dispatches(kk, sub.slots(), on);
            line += &format!(" {arm}: diff_cells={d} {}", dispatch_note(ds, dp, want_d));
            if d != 0 {
                failed.push((kk, arm));
            }
            if !dispatches_ok(ds, dp, want_d) {
                miscounted.push((kk, arm));
            }
        }
        println!("{line}");
    }
    assert_eq!(
        outside, 0,
        "every Q8_0 down cell lies within the derived band of the f64 dequant dot"
    );
    assert!(
        failed.is_empty(),
        "{} (k, arm) Q8_0 union calls differ from experts_into: {failed:?}",
        failed.len()
    );
    assert!(
        miscounted.is_empty(),
        "{} (k, arm) Q8_0 union calls issued other than their dispatches: {miscounted:?}",
        miscounted.len()
    );
    println!(
        "PASSED: union q8_0 down — a Q8_0 down served for {k} slots within the derived band of the \
         f64 dequant dot, and the union call at k = 1, 8, 10 equal to experts_into bit for bit \
         under both deferral arms"
    );
}

/// The Q6_K down lane's synthetic layer: `embd`, `ff` and experts. A down row of `ff` = 512
/// values is two Q6_K super-blocks; its `embd` = 512 rows are 64 row-lane groups.
const Q6_LAYER: (usize, usize, usize) = (512, 512, 4);

/// The Q6_K lane's ten columns' lists: column `j` lists experts `j % 4` at 1.0, `(j + 1) % 4`
/// at 0.5 and 0 at −0.25, so expert 0 carries every column (twice where `j % 4` is 0) — more
/// than one lane run of the down's — and the others five or six.
fn q6_lists() -> Vec<Vec<(u32, f32)>> {
    (0..10u32)
        .map(|j| vec![(j % 4, 1.0f32), ((j + 1) % 4, 0.5), (0, -0.25)])
        .collect()
}

/// The Q6_K down lane: the union call at k = 1, 8 and 10 against `experts_into` of every
/// column, bit for bit, under both deferral arms and the lane packs' prefetch
/// ([`LANE_ARMS`]), in its dispatches.
#[test]
#[ignore = "hw: the box's CPU (qdot's fused kernels run on AVX2); reads no model file"]
fn hw_union_q6_k_down_matches_per_column() {
    let (embd, ff, n_expert) = Q6_LAYER;
    let layer = Q8Layer::write(embd, ff, n_expert, GgmlType::Q6_K);
    let split = Split::open(&layer.file.source).unwrap();
    let src = R8Source::rows(&split);
    let spec = HostLayerSpec {
        gate: Q8_GATE,
        up: Q8_UP,
        down: Q8_DOWN,
        n_expert,
        embd,
        ff,
        swiglu_limit: 0.0,
    };
    let host_layer =
        HostLayer::build(src, &spec).unwrap_or_else(|e| panic!("a Q6_K down must build: {e}"));
    let lists = q6_lists();
    let k = lists.len();
    let x_all: Vec<f32> = (0..k)
        .flat_map(|j| seeded(embd, 0x0600 + j as u64))
        .collect();
    let case = Case {
        x: Tensor2::from_vec(embd, k, x_all),
        lists,
    };
    let mut host = HostScratch::new(embd, ff, LIST).expect("a scratch of LIST experts");
    let want = per_column(&host_layer, src, &case, &mut host);
    assert!(
        want.iter().all(|v| v.is_finite()),
        "every experts_into cell of the Q6_K layer is finite"
    );

    let mut us = UnionScratch::new_routed(embd, ff, k, LIST).expect("a scratch of ten columns");
    let mut failed: Vec<(usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, &str)> = Vec::new();
    for kk in Q8_KS {
        let sub = Case {
            x: Tensor2::from_vec(embd, kk, case.x.data[..kk * embd].to_vec()),
            lists: case.lists[..kk].to_vec(),
        };
        let lists = sub.slices();
        let mut line = format!(
            "q6_K down k={kk} slots={} union={}",
            sub.slots(),
            sub.union()
        );
        for (arm, on, ahead) in LANE_ARMS {
            ops::set_defer_quant(Some(on));
            ops::set_lane_prefetch(ahead);
            let mut got = vec![f32::NAN; embd * kk];
            let (r, ds, dp) = dispatched(&mut us, |us| {
                host_layer.experts_union_into(src, &sub.x, &lists, &mut got, us)
            });
            ops::set_defer_quant(None);
            ops::set_lane_prefetch(bloomery_levers::LANE_PREFETCH_DEFAULT);
            r.unwrap_or_else(|e| panic!("q6_K down k {kk} {arm}: {e}"));
            let d = diff_cells(&got, &want[..kk * embd]);
            let want_d = call_dispatches(kk, sub.slots(), on);
            line += &format!(" {arm}: diff_cells={d} {}", dispatch_note(ds, dp, want_d));
            if d != 0 {
                failed.push((kk, arm));
            }
            if !dispatches_ok(ds, dp, want_d) {
                miscounted.push((kk, arm));
            }
        }
        println!("{line}");
    }
    assert!(
        failed.is_empty(),
        "{} (k, arm) Q6_K union calls differ from experts_into: {failed:?}",
        failed.len()
    );
    assert!(
        miscounted.is_empty(),
        "{} (k, arm) Q6_K union calls issued other than their dispatches: {miscounted:?}",
        miscounted.len()
    );
    assert!(
        qdot::has_lanes(GgmlType::Q6_K),
        "the k = 10 clause: Q6_K has no row lanes on this CPU — its calls above ran by rows"
    );
    println!(
        "PASSED: union q6_K down — the union call at k = 1, 8, 10 (the last through the row \
         lanes, its Q6_K down included) equal to experts_into bit for bit under both deferral arms \
         and the lane packs' prefetch"
    );
}

/// Bolt's routed layers in the one shape that differs from layer to layer: the latent the
/// experts run in, and two layers' own (ff, expert count) — the scratch is made for the wider.
const RELU2_EMBD: usize = 1024;
const RELU2_LAYERS: [(usize, usize); 2] = [(1536, 12), (2560, 16)];

/// Bolt's routed list: nine experts a token, one past [`LIST`].
const RELU2_USED: usize = 9;

/// The relu² cases' column counts: one column, the widest call that claims, the narrowest that
/// does not, and one that runs experts through several tile runs.
const RELU2_KS: [usize; 4] = [1, 8, 9, 64];

/// One relu² routed layer — an up and a down of the types `tys` (an I-quant each), no gate — and
/// the stacks' bytes its file holds.
struct Relu2Layer {
    file: StackFile,
    tys: (GgmlType, GgmlType),
    up: Vec<u8>,
    down: Vec<u8>,
}

impl Relu2Layer {
    fn write(tys: (GgmlType, GgmlType), embd: usize, ff: usize, n_expert: usize) -> Relu2Layer {
        let up = q8_stack(tys.0, [embd, ff, n_expert], 0x2e1);
        let down = q8_stack(tys.1, [ff, embd, n_expert], 0xd2e1);
        let file = StackFile::write(
            &format!("relu2layer-{}-{}-{ff}", tys.0, tys.1),
            &[
                (Q8_UP, tys.0, [embd, ff, n_expert], &up),
                (Q8_DOWN, tys.1, [ff, embd, n_expert], &down),
            ],
        );
        Relu2Layer {
            file,
            tys,
            up,
            down,
        }
    }
}

/// The bytes of one row of `k` values of `ty`.
fn row_bytes(ty: GgmlType, k: usize) -> usize {
    k / ty.blck_size().unwrap() as usize * ty.type_size().unwrap() as usize
}

/// The up output of expert `e` on one column, before the relu² — what `HostScratch::up` holds:
/// `x` quantized, each of the expert's `ff` up rows dotted with it on qdot's own call.
fn relu2_up(layer: &Relu2Layer, x: &[f32], e: usize, ff: usize) -> Vec<f32> {
    let ty = layer.tys.0;
    let embd = x.len();
    let row_up = row_bytes(ty, embd);
    let mut xq = vec![0u8; qdot::col_bytes(ty, embd)];
    qdot::quantize_col(ty, x, &mut xq);
    (0..ff)
        .map(|r| {
            let at = (e * ff + r) * row_up;
            qdot::dot_row(ty, &layer.up[at..at + row_up], &xq, embd).unwrap()
        })
        .collect()
}

/// One column of a relu² layer, transcribed from the contract on qdot's own calls and nothing of
/// the union's or the leg's: `x` quantized once, each listed expert's up row dotted with it,
/// `relu(u)²` of that row's f32, the combine quantized, each down row dotted with it, and the
/// list-order sum `o += w · d` from zero.
fn relu2_column(layer: &Relu2Layer, x: &[f32], list: &[(u32, f32)], ff: usize) -> Vec<f32> {
    let ty = layer.tys.1;
    let embd = x.len();
    let row_down = row_bytes(ty, ff);
    let mut hq = vec![0u8; qdot::col_bytes(ty, ff)];
    let mut out = vec![0.0f32; embd];
    for &(e, w) in list {
        let e = e as usize;
        let h: Vec<f32> = relu2_up(layer, x, e, ff)
            .into_iter()
            .map(|u| {
                let relu = u.max(0.0);
                relu * relu
            })
            .collect();
        qdot::quantize_col(ty, &h, &mut hq);
        for (o, cell) in out.iter_mut().enumerate() {
            let at = (e * embd + o) * row_down;
            let d = qdot::dot_row(ty, &layer.down[at..at + row_down], &hq, ff).unwrap();
            *cell += w * d;
        }
    }
    out
}

/// The tap's contract on a relu² layer, transcribed on qdot's own calls: expert `e`'s rows are the
/// columns that list it (once each, whatever a list's repeats) and its sums the column sums of squares
/// of those columns' `relu(u)²` rows, in f32 in column order, widened to f64 — what a union call handed
/// a [`DownTap`] adds under the down stack's name.
fn relu2_tap(layer: &Relu2Layer, case: &Case, ff: usize, n_expert: usize) -> (Vec<u64>, Vec<f64>) {
    let mut rows = vec![0u64; n_expert];
    let mut sums = vec![0.0f32; n_expert * ff];
    for j in 0..case.lists.len() {
        let mut listed: Vec<u32> = case.lists[j].iter().map(|&(e, _)| e).collect();
        listed.sort_unstable();
        listed.dedup();
        for e in listed {
            let e = e as usize;
            rows[e] += 1;
            for (s, u) in
                sums[e * ff..(e + 1) * ff]
                    .iter_mut()
                    .zip(relu2_up(layer, case.x.col(j), e, ff))
            {
                let relu = u.max(0.0);
                let h = relu * relu;
                *s += h * h;
            }
        }
    }
    (rows, sums.into_iter().map(f64::from).collect())
}

/// The relu² form — Bolt's ungated experts — through the common union: on two layers of
/// different widths and expert counts (IQ2_XXS up and down, the latent 1024 wide), one scratch
/// made for the wider serves both, and at k = 1, 8, 9 and 64 under both deferral arms the union
/// call, `experts_into` of every column and `relu2_column`'s transcription on qdot's own calls
/// are the same bits, in the dispatches the call is owed, and `HostScratch::up` holds each expert's
/// up output of the last column's call in list order. A union call handed a [`DownTap`]
/// (`experts_union_tapped_into`) writes the same bits and taps, per expert, the rows and column
/// sums of squares `relu2_tap` transcribes, exactly. A scratch exact for the narrower
/// layer gives the same bits as the capacity scratch. Then the named refusals of the widths: a
/// scratch narrower than the layer's ff, one of another embd, and one whose capacity holds no
/// column encoding.
#[test]
#[ignore = "hw: the box's CPU (qdot's fused kernels run on AVX2); reads no model file"]
fn hw_union_relu2_matches_transcription() {
    relu2_matches_transcription((GgmlType::IQ2_XXS, GgmlType::IQ2_XXS));
}

/// The same clauses over the I-quant pairs of Amazon Ergo's 1.8 bpw file (up and down are each IQ1_S
/// or IQ2_XXS, the type chosen a stack): IQ1_S both, IQ2_XXS up over an IQ1_S down, IQ1_S up over an
/// IQ2_XXS down. Mutant: `qdot::dot_row` of the down on the up's type (the mixed pairs go red).
#[test]
#[ignore = "hw: the box's CPU (qdot's fused kernels run on AVX2); reads no model file"]
fn hw_union_relu2_iq1s_pairs_match_transcription() {
    for tys in [
        (GgmlType::IQ1_S, GgmlType::IQ1_S),
        (GgmlType::IQ2_XXS, GgmlType::IQ1_S),
        (GgmlType::IQ1_S, GgmlType::IQ2_XXS),
    ] {
        relu2_matches_transcription(tys);
    }
}

/// [`hw_union_relu2_matches_transcription`]'s clauses over a layer of the types `tys`.
fn relu2_matches_transcription(tys: (GgmlType, GgmlType)) {
    let embd = RELU2_EMBD;
    let ff_cap = RELU2_LAYERS.iter().map(|&(ff, _)| ff).max().unwrap();
    let mut us = UnionScratch::new_routed(embd, ff_cap, UNION_MAX_COLS, RELU2_USED)
        .expect("a scratch for the wider layer");
    let mut failed: Vec<(usize, usize, &str)> = Vec::new();
    let mut miscounted: Vec<(usize, usize, &str)> = Vec::new();
    let mut last = None;
    for (ff, n_expert) in RELU2_LAYERS {
        let layer = Relu2Layer::write(tys, embd, ff, n_expert);
        let split = Split::open(&layer.file.source).unwrap();
        let src = R8Source::rows(&split);
        let host_layer = HostLayer::build_relu2(
            src,
            &Relu2Spec {
                up: Q8_UP,
                down: Q8_DOWN,
                n_expert,
                embd,
                ff,
            },
        )
        .unwrap_or_else(|e| panic!("a relu² layer of {tys:?} must build: {e}"));
        assert_eq!(
            host_layer.form(),
            ops::ExpertForm::Relu2,
            "build_relu2 gives the relu² form"
        );
        let x_all: Vec<f32> = (0..4).flat_map(|t| seeded(embd, 0x2e1 + t)).collect();
        let mut host = HostScratch::new(embd, ff, RELU2_USED).expect("a scratch of nine experts");
        let mut exact = UnionScratch::new_routed(embd, ff, UNION_MAX_COLS, RELU2_USED)
            .expect("a scratch exact for the layer");
        for k in RELU2_KS {
            let mut case = wide_case(&x_all, embd, k, n_expert, n_expert);
            // One column carries Bolt's full nine.
            case.lists[0] = (0..RELU2_USED as u32)
                .map(|e| (e, 0.1 + 0.01 * e as f32))
                .collect();
            let want: Vec<f32> = (0..k)
                .flat_map(|j| relu2_column(&layer, case.x.col(j), &case.lists[j], ff))
                .collect();
            assert!(
                want.iter().all(|v| v.is_finite()),
                "ff {ff} k {k}: the transcription gives finite values"
            );
            let (lo, hi, past) = cols_per_expert(&case);
            let column = per_column(&host_layer, src, &case, &mut host);
            let dd = diff_cells(&column, &want);
            if dd != 0 {
                failed.push((ff, k, "experts_into"));
            }
            // The scratch's accessor holds each expert's up output of the last column's call,
            // in list order: the contract the gated forms keep.
            let last_col = k - 1;
            let du: usize = case.lists[last_col]
                .iter()
                .enumerate()
                .map(|(i, &(e, _))| {
                    let up = relu2_up(&layer, case.x.col(last_col), e as usize, ff);
                    diff_cells(host.up(i).col(0), &up)
                })
                .sum();
            if du != 0 {
                failed.push((ff, k, "scratch up"));
            }
            let lists = case.slices();
            let (tap_rows, tap_sums) = relu2_tap(&layer, &case, ff, n_expert);
            let mut line = format!(
                "relu2 ff={ff} k={k} slots={} union={} cols_per_expert={lo}..{hi} \
                 past_one_run={past} experts_into: diff_cells={dd} scratch_up={du}",
                case.slots(),
                case.union()
            );
            for (arm, on) in ARMS {
                ops::set_defer_quant(Some(on));
                let mut got = vec![f32::NAN; embd * k];
                let (r, ds, dp) = dispatched(&mut us, |us| {
                    host_layer.experts_union_into(src, &case.x, &lists, &mut got, us)
                });
                let mut got_exact = vec![f32::NAN; embd * k];
                let r_exact =
                    host_layer.experts_union_into(src, &case.x, &lists, &mut got_exact, &mut exact);
                let tap = DownTap::new();
                let mut got_tap = vec![f32::NAN; embd * k];
                let r_tap = host_layer.experts_union_tapped_into(
                    src,
                    &case.x,
                    &lists,
                    &mut got_tap,
                    &mut us,
                    &tap,
                );
                ops::set_defer_quant(None);
                r.unwrap_or_else(|e| panic!("relu2 ff {ff} k {k} {arm}: {e}"));
                r_exact.unwrap_or_else(|e| panic!("relu2 ff {ff} k {k} {arm} exact: {e}"));
                r_tap.unwrap_or_else(|e| panic!("relu2 ff {ff} k {k} {arm} tapped: {e}"));
                let (d, de) = (diff_cells(&got, &want), diff_cells(&got_exact, &want));
                let dt = diff_cells(&got_tap, &want);
                let tapped = tap.rows_of(Q8_DOWN);
                let tap_ok = tapped.as_ref().is_some_and(|t| {
                    (t.ff, t.n_expert) == (ff, n_expert) && t.rows == tap_rows && t.sums == tap_sums
                });
                if dt != 0 {
                    failed.push((ff, k, "tapped call"));
                }
                if !tap_ok {
                    failed.push((ff, k, "tap"));
                }
                let want_d = call_dispatches(k, case.slots(), on);
                line += &format!(
                    " {arm}: diff_cells={d} exact_scratch={de} tapped_diff_cells={dt} tap_exact={tap_ok} {}",
                    dispatch_note(ds, dp, want_d)
                );
                if d != 0 {
                    failed.push((ff, k, arm));
                }
                if de != 0 {
                    failed.push((ff, k, "exact scratch"));
                }
                if !dispatches_ok(ds, dp, want_d) {
                    miscounted.push((ff, k, arm));
                }
            }
            println!("{line}");
        }
        last = Some((layer, ff));
    }
    assert!(
        failed.is_empty(),
        "{} (ff, k, call) relu² cases differ from the transcription: {failed:?}",
        failed.len()
    );
    assert!(
        miscounted.is_empty(),
        "{} (ff, k, arm) relu² calls issued other than their dispatches: {miscounted:?}",
        miscounted.len()
    );

    // The refusals, on the wider layer (the last built).
    let (layer, ff) = last.expect("two layers ran");
    let split = Split::open(&layer.file.source).unwrap();
    let src = R8Source::rows(&split);
    let host_layer = HostLayer::build_relu2(
        src,
        &Relu2Spec {
            up: Q8_UP,
            down: Q8_DOWN,
            n_expert: RELU2_LAYERS[1].1,
            embd,
            ff,
        },
    )
    .unwrap();
    let one = [(0u32, 1.0f32)];
    let x = Tensor2::zeros(embd, 1);
    let mut out = vec![0.0f32; embd];
    for (what, e, ff_made, want) in [
        (
            "scratch narrower than the layer's ff",
            embd,
            RELU2_LAYERS[0].0,
            "scratch must be made for the block's widths",
        ),
        (
            "scratch whose capacity holds no column encoding",
            embd,
            ff + 1,
            "scratch must be made for the block's widths",
        ),
        (
            "scratch of another embd",
            embd / 2,
            ff,
            "the scratch must be made for the block's width",
        ),
    ] {
        let mut other = UnionScratch::new_routed(e, ff_made, SMALL_COLS, RELU2_USED)
            .unwrap_or_else(|err| panic!("{what}: the scratch itself must build: {err}"));
        let got = refusal(
            host_layer.experts_union_into(src, &x, &[&one[..]], &mut out, &mut other),
            what,
        );
        assert!(
            got.contains(want),
            "{what}: refusal must name {want:?}, got {got:?}"
        );
        println!("relu2 refusal ({what}): {got}");
    }
    // An up row that overflows to an infinity is refused by name by the combine, never turned
    // into zero by the relu: columns of ±3e38 against IQ2_XXS rows overflow the f32 dot. The
    // one-column leg, the claimed union call and the wide union call each refuse it.
    let hot = |k: usize| {
        Tensor2::from_vec(
            embd,
            k,
            (0..k * embd)
                .map(|i| {
                    if (i / 7) % 2 == 0 {
                        3.0e38f32
                    } else {
                        -3.0e38f32
                    }
                })
                .collect(),
        )
    };
    let nine: Vec<(u32, f32)> = (0..RELU2_USED as u32).map(|e| (e, 0.1)).collect();
    let overflow = |what: &str, call: &mut dyn FnMut()| {
        let text = panic_text(call);
        assert!(
            text.as_deref()
                .is_some_and(|t| t.contains("relu2: non-finite activation value")),
            "{what}: an overflowing up row must panic naming the non-finite value, got {text:?}"
        );
        println!("relu2 refusal ({what}): {}", text.unwrap_or_default());
    };
    let mut host = HostScratch::new(embd, ff, RELU2_USED).unwrap();
    overflow("experts_into", &mut || {
        let mut out = vec![0.0f32; embd];
        let _ = host_layer.experts_into(src, &hot(1), &nine, &mut out, &mut host);
    });
    for k in [1, SMALL_COLS] {
        let x = hot(k);
        let lists: Vec<&[(u32, f32)]> = vec![&nine[..]; k];
        let mut us = UnionScratch::new_routed(embd, ff, SMALL_COLS, RELU2_USED).unwrap();
        overflow(&format!("experts_union_into k={k}"), &mut || {
            let mut out = vec![0.0f32; embd * k];
            let _ = host_layer.experts_union_into(src, &x, &lists, &mut out, &mut us);
        });
    }
    println!(
        "PASSED: union relu² — {tys:?} up and down, ungated: the union call at k = 1, 8, 9, 64 on \
         two layers of different widths through one scratch made for the wider equal to \
         experts_into and to the transcription on qdot's calls, bit for bit under both deferral \
         arms and in their dispatches; the widths' refusals by name, and an overflowing up row refused by name"
    );
}

/// A gated layer's non-finite sum is refused by name, never written as the clamp's finite
/// value: a column of 1e38 against Q3_K gate rows of zeros and up rows of 3 (`d` 1, every scale
/// 1, every code 3) gives gate sums of 0 and up sums the f32 dot overflows to an infinity, where
/// the clamp at 7 would write 0. The one-column leg, the union call and the allocating group
/// entry (the caller's combine past one column, the claimant's at one) each refuse it: the
/// combine by name at limit 7, the quantizer at limit 0, where `silu(0) · inf` stays NaN.
#[test]
#[ignore = "hw: the box's CPU (qdot's fused kernels run on AVX2); reads no model file"]
fn hw_union_gated_refuses_a_non_finite_sum() {
    let (embd, ff, n_expert) = (256, 256, 2);
    let rows = ff * n_expert;
    let mut three = [0u8; 110];
    three[..96].fill(0xff); // every high bit set and every 2-bit code 3: the code is 3
    three[96..104].fill(0x11); // every 6-bit scale 33 (low nibbles 1 ...
    three[104..108].fill(0xaa); // ... high bits 2), so a scale of 1
    three[108..110].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1
    let up = three.repeat(rows);
    let zeros = vec![0u8; 110 * rows];
    let file = StackFile::write(
        "gated-overflow",
        &[
            (Q8_GATE, GgmlType::Q3_K, [embd, ff, n_expert], &zeros),
            (Q8_UP, GgmlType::Q3_K, [embd, ff, n_expert], &up),
            (Q8_DOWN, GgmlType::Q3_K, [ff, embd, n_expert], &zeros),
        ],
    );
    let x = |k: usize| Tensor2::from_vec(embd, k, vec![1e38; embd * k]);
    let mut xq = vec![0u8; qdot::col_bytes(GgmlType::Q3_K, embd)];
    qdot::quantize_col(GgmlType::Q3_K, x(1).col(0), &mut xq);
    let sums = [&zeros, &up].map(|w| qdot::dot_row(GgmlType::Q3_K, &w[..110], &xq, embd).unwrap());
    assert_eq!(
        sums,
        [0.0, f32::INFINITY],
        "the host dot's gate and up sums"
    );

    let split = Split::open(&file.source).unwrap();
    let src = R8Source::rows(&split);
    let g = gguf::Gguf::open(&file.source).unwrap();
    let view = |name: &str| model::moe::expert_view(g.find(name).unwrap(), 0, n_expert).unwrap();
    let (gate_w, up_w, down_w) = (view(Q8_GATE), view(Q8_UP), view(Q8_DOWN));
    let one = [(0u32, 1.0f32)];
    for (limit, refusal) in [
        (7.0f32, "swiglu: non-finite gate or up sum"),
        (0.0, "qdot: non-finite activation value"),
    ] {
        let refused = |what: &str, call: &mut dyn FnMut()| {
            let text = panic_text(call);
            assert!(
                text.as_deref().is_some_and(|t| t.contains(refusal)),
                "limit {limit} {what}: the sum must be refused by name, got {text:?}"
            );
            println!(
                "gated refusal (limit {limit}, {what}): {}",
                text.unwrap_or_default()
            );
        };
        let spec = HostLayerSpec {
            gate: Q8_GATE,
            up: Q8_UP,
            down: Q8_DOWN,
            n_expert,
            embd,
            ff,
            swiglu_limit: limit,
        };
        let layer = HostLayer::build(src, &spec).unwrap();
        let mut host = HostScratch::new(embd, ff, 1).unwrap();
        refused("experts_into", &mut || {
            let mut out = vec![0.0f32; embd];
            let _ = layer.experts_into(src, &x(1), &one, &mut out, &mut host);
        });
        for k in [1, SMALL_COLS] {
            let xk = x(k);
            let lists: Vec<&[(u32, f32)]> = vec![&one[..]; k];
            let mut us = UnionScratch::new_routed(embd, ff, SMALL_COLS, 1).unwrap();
            refused(&format!("experts_union_into k={k}"), &mut || {
                let mut out = vec![0.0f32; embd * k];
                let _ = layer.experts_union_into(src, &xk, &lists, &mut out, &mut us);
            });
        }
        for k in [1, 3] {
            let xk = x(k);
            let gu = ops::matmul_q_group(&g, &[&gate_w, &up_w], &[&xk, &xk]).unwrap();
            let input = if limit > 0.0 {
                ops::GroupInput::SwigluClamp(&gu[0], &gu[1], limit)
            } else {
                ops::GroupInput::Swiglu(&gu[0], &gu[1])
            };
            refused(&format!("matmul_q_group_swiglu k={k}"), &mut || {
                let _ = ops::matmul_q_group_swiglu(&g, &[&down_w], &[input]);
            });
        }
    }
    println!(
        "PASSED: union gated overflow — a zero gate sum and an infinite up sum are refused by \
         name through experts_into, the union call at k = 1 and 9 and the allocating group entry \
         at k = 1 and 3: by the combine clamped at 7, by the quantizer plain"
    );
}
