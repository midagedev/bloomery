//! Every published GSQ-RCO file through the rules that make a load's quantized rows: no dense matrix of
//! any of them, whole or joined with its mixer's others, meets a launch whose form the load did not
//! make, at any pass of 1 to 16 rows. The types are the files' own, a block at a time
//! (`gsq_rco_tensors.tsv`).

use std::collections::BTreeMap;

use gguf::GgmlType;
use gguf::card::SiteAct;
use gguf::requant::q8_0_exact;
use model::arch::dspark::head_matrix;
use model::arch::mistral5::place::PLACED_RESERVE;
use model::placement::kernels::narrow::{self, Act, Beside, Forms, OneLaunch};
use model::placement::kernels::{dense, gemm, gemm_reads_blocks32, wide_takes_rows};
use runtime::dspark::HeadMatrix;

const TABLE: &str = include_str!("gsq_rco_tensors.tsv");

/// A matrix: its tensor's name without the block, its block, its type, its values a row, its rows.
struct Matrix<'t> {
    stem: &'t str,
    block: Option<usize>,
    ty: GgmlType,
    k: u64,
    rows: u64,
}

/// The files of the table, each with its matrices in the table's order.
fn files() -> Vec<(&'static str, Vec<Matrix<'static>>)> {
    let mut files: Vec<(&str, Vec<Matrix<'_>>)> = Vec::new();
    for line in TABLE.lines().filter(|l| !l.starts_with('#')) {
        if let Some(file) = line.strip_prefix("> ") {
            files.push((file, Vec::new()));
            continue;
        }
        let [stem, dims, types] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("{line}: not a tensor, its dims and its types");
        };
        let (k, rows) = dims.split_once('x').expect("values a row x rows");
        let (k, rows) = (k.parse().expect("values"), rows.parse().expect("rows"));
        let held = &mut files.last_mut().expect("a file's line first").1;
        for t in types.split(' ') {
            let (ty, blocks) = t.split_once(':').unwrap_or((t, ""));
            let ty = ty_of(ty);
            let mut push = |block| {
                held.push(Matrix {
                    stem,
                    block,
                    ty,
                    k,
                    rows,
                });
            };
            if blocks.is_empty() {
                push(None);
                continue;
            }
            for range in blocks.split(',') {
                let (a, b) = range.split_once('-').unwrap_or((range, range));
                for l in a.parse().expect("a block")..=b.parse().expect("a block") {
                    push(Some(l));
                }
            }
        }
    }
    files
}

fn ty_of(name: &str) -> GgmlType {
    (gguf::QROWS.iter().map(|r| r.ty))
        .chain([GgmlType::F16])
        .find(|t| t.name().is_some_and(|n| n.eq_ignore_ascii_case(name)))
        .unwrap_or_else(|| panic!("{name}: no type of this name"))
}

/// Whether a dense projection of a body reads the matrix: not an expert stack, a table whose rows are
/// gathered, or a convolution's taps.
fn projects(m: &Matrix<'_>) -> bool {
    !["_exps", "token_embd", "markov", "conv1d"]
        .iter()
        .any(|s| m.stem.contains(s))
}

/// The type the load holds the matrix in: its file's, or Q8_0 where the values are a Q8_0 block's and no
/// projection reads the type at the row's width (`placement`'s `widens_to_q8_0`).
fn held(m: &Matrix<'_>) -> GgmlType {
    let read = dense(m.ty).is_some() && m.k.is_multiple_of(256);
    if q8_0_exact(m.ty) && !read {
        return GgmlType::Q8_0;
    }
    m.ty
}

/// The matrices a mixer's one product stacks, in row order: a GDP block's six, an attention block's
/// three and its indexer's two (`gpu_mistral5::body::join_parts`, by the public files' names).
const STACKS: [&[&str]; 3] = [
    &[
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_gate.weight",
        "ssm_beta.weight",
        "ssm_alpha.weight",
    ],
    &["attn_q.weight", "attn_k.weight", "attn_v.weight"],
    &["indexer.attn_k.weight", "indexer.proj.weight"],
];

/// The sites of `file` as its load holds them: every dense matrix whole, and the stacks of its blocks
/// where all their matrices are of one width, a weight a run of neighbours of one type.
fn sites(matrices: &[Matrix<'_>]) -> Vec<Vec<(GgmlType, u64)>> {
    let mut out: Vec<Vec<(GgmlType, u64)>> = Vec::new();
    let mut push = |site: Vec<(GgmlType, u64)>| {
        if !out.contains(&site) {
            out.push(site);
        }
    };
    let mut blocks: BTreeMap<usize, BTreeMap<&str, (GgmlType, u64)>> = BTreeMap::new();
    for m in matrices.iter().filter(|m| projects(m)) {
        push(vec![(held(m), m.k)]);
        if let Some(l) = m.block {
            blocks.entry(l).or_default().insert(m.stem, (held(m), m.k));
        }
    }
    for block in blocks.values() {
        for stack in STACKS {
            let Some(parts) = stack
                .iter()
                .map(|s| block.get(s).copied())
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            if parts.iter().any(|p| p.1 != parts[0].1) {
                continue;
            }
            // A load may hold a BF16 matrix's values in f32 (`bloomery_gpu::weights`).
            for wide in [GgmlType::BF16, GgmlType::F32] {
                let as_loaded = |(ty, k)| (if ty == GgmlType::BF16 { wide } else { ty }, k);
                let mut runs: Vec<_> = parts.iter().copied().map(as_loaded).collect();
                runs.dedup();
                push(runs);
            }
        }
    }
    out
}

/// What a pass of `m` rows over `site` reads of the rows, one entry a launch it may take
/// (`JoinedSites::enqueue_on`).
fn reads(site: &[(GgmlType, u64)], m: usize, beside: Beside) -> Vec<(Act, u64)> {
    let one = narrow::one_launch(site.iter().copied(), m);
    let joined = (one != OneLaunch::Never).then(|| (Act::Columns(m), site[0].1));
    let own = site.iter().filter(|_| one != OneLaunch::Always);
    let own = own.filter_map(|&(ty, k)| Some((narrow::by_name(ty, m, beside)?, k)));
    joined.into_iter().chain(own).collect()
}

/// No launch of 1 to 8 rows over any site of any file reads a form its load did not make, on any kind
/// of device: the sites by their own names (`ByName::for_sites`) and by one launch where one runs them
/// (`JoinedSites`).
///
/// Mutant: `Forms::joined` by the weights' own gemvs alone (the rule before 2026-12-31) is red at
/// NemoChonk IQ2_S, IQ2_XS and IQ2_XXS from 2 rows, the refusal those files met.
#[test]
fn no_file_meets_a_form_its_load_did_not_make() {
    let files = files();
    assert_eq!(files.len(), 51, "the published files");
    let mut missing: Vec<(&str, String)> = Vec::new();
    for (file, matrices) in &files {
        let sites = sites(matrices);
        assert!(!sites.is_empty() || file.contains("ngram") || file.contains("Engram"));
        for beside in [Beside::Never, Beside::OneBank, Beside::TwoBanks] {
            let whole = sites.iter().filter(|s| s.len() == 1).map(|s| s[0]);
            let by_name = Forms::by_name(whole.clone(), narrow::COLS, beside);
            let slices = sites.iter().map(Vec::as_slice);
            let joined = Forms::joined(slices, narrow::COLS, beside);
            for m in 1..=narrow::COLS {
                for (ty, k) in whole.clone() {
                    let act = narrow::by_name(ty, m, beside);
                    if act.is_some_and(|a| !by_name.holds(a, k)) {
                        missing.push((file, format!("{ty} of {k} by name at {m}: {act:?}")));
                    }
                }
                for site in &sites {
                    for (act, k) in reads(site, m, beside) {
                        if !joined.holds(act, k) {
                            missing.push((file, format!("{site:?} at {m}: {act:?}")));
                        }
                    }
                }
            }
        }
    }
    // A file once, with its first.
    missing.dedup_by_key(|m| m.0);
    assert!(missing.is_empty(), "forms no load made: {missing:#?}");
}

/// Past 8 rows (`WideSites`) each weight runs its type's prompt GEMM over the form its dense entry
/// names ([`gguf::card::SiteEntry::reads_wide`], by which the load makes the rows): the two name one
/// form for every matrix of every file, and each has a projection.
///
/// Mutant: Q2_0 out of `reads_wide`'s blocks of 32 is red at the first file that holds it, Glimmer's IQ2_S.
#[test]
fn every_wide_product_reads_the_form_its_site_names() {
    for (file, matrices) in &files() {
        for m in matrices.iter().filter(|m| projects(m)) {
            let (case, ty) = (format!("{file}: {} ({})", m.stem, m.ty), held(m));
            let entry = dense(ty).unwrap_or_else(|| panic!("{case}: no projection"));
            match (entry.reads_wide(), gemm(ty)) {
                (SiteAct::Q8x128, Some(g)) => assert!(!gemm_reads_blocks32(g), "{case}"),
                (SiteAct::Q8x32 | SiteAct::Q8Blocks32, Some(g)) => {
                    assert!(gemm_reads_blocks32(g), "{case}");
                }
                (SiteAct::F32, _) => {}
                (reads, None) => panic!("{case}: {reads:?} rows, and no GEMM"),
            }
        }
    }
}

/// Every run of a Mistral 5 mixer's stacks in one type is a row count its launch past 8 rows takes, so `Joins::join`
/// refuses none of the published files, whose first long prompt it would stop.
///
/// Mutant: tiles of 4,096 rows (`GEMM_ROWS`) are red at the first file.
#[test]
fn every_run_a_mistral5_load_joins_is_whole_tiles() {
    let mut runs = 0;
    for (file, matrices) in files().iter().filter(|(f, _)| f.contains("NemoChonk")) {
        for block in 0..=matrices.iter().filter_map(|m| m.block).max().unwrap_or(0) {
            for stack in STACKS {
                let part = |s: &&str| {
                    let mut of_block = matrices.iter().filter(|m| m.block == Some(block));
                    of_block.find(|m| m.stem == *s)
                };
                let Some(parts) = stack.iter().map(part).collect::<Option<Vec<_>>>() else {
                    continue;
                };
                for run in parts.chunk_by(|a, b| a.ty == b.ty) {
                    let rows = run.iter().map(|m| m.rows).sum::<u64>();
                    let takes = wide_takes_rows(held(run[0]), usize::try_from(rows).expect("rows"));
                    assert!(
                        takes,
                        "{file}: block {block}, {} {rows} rows from {}",
                        run[0].ty, run[0].stem
                    );
                    runs += 1;
                }
            }
        }
    }
    assert!(runs > 100, "{runs} runs");
}

/// The rows of a Mistral 5 load's narrow launches as `gpu_mistral5::lin` makes them, a unit each for the
/// card's stream and the row stream: the forms, and each unit's two stages of 8 columns of the widest
/// weight, a mixer's rows in one type at most. They are the sentence of `mistral5::place`: under 5 MiB
/// of `PLACED_RESERVE`, in every file.
///
/// Mutant: a form a launch at every count of 1 to 16 rows (`narrow::COLS` 16) is past the 5 MiB.
#[test]
fn a_mistral5_loads_narrow_rows_are_under_five_mib_of_its_reserve() {
    let mut seen = 0;
    for (_, matrices) in files().iter().filter(|(f, _)| f.starts_with("NemoChonk")) {
        let (sites, mut widest) = (sites(matrices), 0);
        for block in 0..matrices
            .iter()
            .filter_map(|m| m.block)
            .max()
            .expect("blocks")
            + 1
        {
            let mixer = |m: &&Matrix<'_>| m.block == Some(block) && STACKS[0].contains(&m.stem);
            widest = widest.max(matrices.iter().filter(mixer).map(|m| m.rows).sum::<u64>());
        }
        let forms = Forms::joined(
            sites.iter().map(Vec::as_slice),
            narrow::COLS,
            Beside::TwoBanks,
        );
        let unit = forms.bytes() + 2 * widest * narrow::COLS as u64 * 4;
        assert!(2 * unit < 5 << 20, "{}", 2 * unit);
        assert!(2 * unit < PLACED_RESERVE / 8);
        seen += 1;
    }
    assert_eq!(seen, 5, "the NemoChonk files");
}

/// A Glimmer draft's head reads the target's `output.weight` in place in every published file, so a load makes no Q8_0
/// copy of it, which no plan counts (`dflash2_open`'s `owner_weights`): a head of more than 8 rows reads low-bit blocks at a
/// width of whole 256-value blocks in place, and this draft's blocks are 16 rows. A copy is 1.43 GB [derived: 6,656 x 202,048 values
/// at 34 bytes a 32].
///
/// Mutant: `head_matrix` naming IQ4_XS as the Q5_K it is beside in a target's own head is red at the IQ3_S file.
#[test]
fn a_glimmer_draft_copies_no_published_files_head() {
    let mut seen = 0;
    for (file, matrices) in files()
        .iter()
        .filter(|(f, _)| f.starts_with("Muse-Glimmer"))
    {
        let head = matrices.iter().find(|m| m.stem == "output.weight");
        let head = head.unwrap_or_else(|| panic!("{file}: no head"));
        let read = head_matrix(head.ty);
        assert!(
            matches!(read, Some(HeadMatrix::LowBit)) && head.k.is_multiple_of(256),
            "{file}: {} of {} is copied into Q8_0 rows no plan counts",
            head.ty,
            head.k
        );
        seen += 1;
    }
    assert_eq!(seen, 4, "the Glimmer files");
}
