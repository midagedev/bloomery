use super::fixture::{self, SHORT};
use super::set::{self, LIMIT, LingSet, Recipe, check_inputs, dumped_positions, recipe};
use super::{ARCH, BUILD, FAMILIES};
use crate::RefError;
use crate::arch::{families, named};
use crate::ik::RefManifest;
use std::path::{Path, PathBuf};

const HIDDEN: usize = 2;
const VOCAB: usize = 4;
const EXPERTS: usize = 4;
const PER_TOKEN: usize = 2;
/// The synthetic set's layers: 0 a dense KDA, 1 a routed KDA, 2 a routed CSA.
const LAYERS: usize = 3;
const RATIO: usize = 4;
/// `index_topk` 8 at 4 tokens a pool keeps 2 pools, so a position from 11 on leaves one out.
const TOPK: usize = 8;
const TOKENS: usize = 24;
const SYNTH: Recipe = Recipe {
    tokens: TOKENS,
    index_topk: TOPK,
    greedy: 2,
    limit: LIMIT,
};
/// [`SYNTH`] at a limit of 1.
const SYNTH_C1: Recipe = Recipe {
    limit: 1.0,
    ..SYNTH
};
/// The pools a position's selection keeps: `min(budget, (p + 1) / RATIO)`.
const BUDGET: usize = TOPK / RATIO;

/// A fresh directory for one test; tests of one process run in parallel, so each names its own.
fn temp(what: &str) -> Result<PathBuf, RefError> {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-refset-ling33-{what}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))?;
    Ok(dir)
}

fn remove(dir: &Path) -> Result<(), RefError> {
    std::fs::remove_dir_all(dir).map_err(|e| RefError::missing(dir, e.to_string()))
}

fn put(path: &Path, bytes: &[u8]) -> Result<(), RefError> {
    std::fs::write(path, bytes).map_err(|e| RefError::missing(path, e.to_string()))
}

#[derive(Default)]
struct Rows {
    tensors: Vec<String>,
    ints: Vec<String>,
}

impl Rows {
    fn f32s(
        &mut self,
        dir: &Path,
        name: &str,
        ne: [usize; 2],
        op: &str,
        v: &[f32],
    ) -> Result<(), RefError> {
        assert_eq!(v.len(), ne[0] * ne[1], "{name}");
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        put(&dir.join(format!("{name}.0.f32")), &bytes)?;
        self.tensors.push(format!(
            "tensor\t{name}\t0\tf32\t{}\t{}\t1\t1\t{}\t0.000000\t{op}\t1\t0\t-\t-",
            ne[0],
            ne[1],
            bytes.len()
        ));
        Ok(())
    }

    fn i32s(
        &mut self,
        dir: &Path,
        name: &str,
        ne: [usize; 2],
        op: &str,
        v: &[i32],
    ) -> Result<(), RefError> {
        assert_eq!(v.len(), ne[0] * ne[1], "{name}");
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        put(&dir.join(format!("{name}.0.i32")), &bytes)?;
        self.tensors.push(format!(
            "tensor\t{name}\t0\ti32\t{}\t{}\t1\t1\t{}\t0.000000\t{op}\t1\t0\t-\t-",
            ne[0],
            ne[1],
            bytes.len()
        ));
        let sum: i64 = v.iter().map(|&x| i64::from(x)).sum();
        let absmax = v.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
        self.ints.push(format!(
            "int\t{name}\t0\ttensor\ti32\ti32\tflat\t{}\t{}\t{sum}\t{absmax}\t{name}.0.i32",
            v.len(),
            bytes.len()
        ));
        Ok(())
    }
}

/// The prompt of the synthetic set.
fn tokens() -> Vec<u32> {
    (0..TOKENS as u32).map(|i| (i * 7 + 3) % 4).collect()
}

/// The pool list rows of the positions `at`: the first `min(budget, (p + 1) / ratio)` pools, then -1.
fn pool_rows(at: &[usize]) -> Vec<i32> {
    at.iter()
        .flat_map(|&p| {
            let kept = BUDGET.min((p + 1) / RATIO);
            (0..BUDGET).map(move |i| if i < kept { i as i32 } else { -1 })
        })
        .collect()
}

/// A set of `SYNTH`'s recipe in `dir`, every row the writer names, small.
fn write_set(dir: &Path) -> Result<(), RefError> {
    let tokens = tokens();
    let n = tokens.len();
    let at = dumped_positions(n, TOPK, RATIO);
    let np = at.len();
    let mut rows = Rows::default();
    let positions: Vec<i32> = at.iter().map(|&p| p as i32).collect();
    rows.i32s(dir, "positions", [np, 1], "IN", &positions)?;
    rows.f32s(
        dir,
        "embd",
        [HIDDEN, np],
        "GET_ROWS",
        &vec![0.5; HIDDEN * np],
    )?;
    for l in 0..LAYERS {
        rows.f32s(
            dir,
            &format!("attn_out-{l}"),
            [HIDDEN, np],
            "MUL_MAT",
            &vec![0.25; HIDDEN * np],
        )?;
        rows.f32s(
            dir,
            &format!("l_out-{l}"),
            [HIDDEN, np],
            "ADD",
            &vec![0.75; HIDDEN * np],
        )?;
    }
    for l in [1, 2] {
        let ids: Vec<i32> = (0..np).flat_map(|_| [1, 3]).collect();
        rows.i32s(
            dir,
            &format!("ffn_moe_topk-{l}"),
            [PER_TOKEN, np],
            "ARGSORT",
            &ids,
        )?;
        rows.f32s(
            dir,
            &format!("ffn_moe_weights-{l}"),
            [PER_TOKEN, np],
            "ROUTE",
            &vec![1.25; PER_TOKEN * np],
        )?;
        rows.f32s(
            dir,
            &format!("ffn_moe_margin-{l}"),
            [2, np],
            "SUB",
            &vec![0.5; 2 * np],
        )?;
    }
    rows.i32s(
        dir,
        "indexer_pools-2",
        [BUDGET, np],
        "TOP_K",
        &pool_rows(&at),
    )?;
    let margins: Vec<f32> = at
        .iter()
        .map(|&p| if (p + 1) / RATIO > BUDGET { 0.5 } else { -1.0 })
        .collect();
    rows.f32s(dir, "indexer_margin-2", [np, 1], "SUB", &margins)?;
    rows.f32s(
        dir,
        "result_norm",
        [HIDDEN, 4],
        "RMS_NORM",
        &[1.0; HIDDEN * 4],
    )?;
    rows.f32s(
        dir,
        "result_output",
        [VOCAB, 4],
        "MUL_MAT",
        &[1.0; VOCAB * 4],
    )?;

    let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
    let mut text = format!(
        "# ling33_ref -- synthetic\n# model\t/fixtures/toy-00001-of-00001.safetensors\n# arch\t{ARCH}\n# build\t{BUILD}\n\
         # tokens\t{}\n# tokens_count\t{n}\n# index_topk\t{TOPK}\n# index_ratio\t{RATIO}\n# hidden\t{HIDDEN}\n\
         # vocab\t{VOCAB}\n# layers\t{LAYERS}\n# csa_layers\t2\n# moe_layers\t1,2\n# experts\t{EXPERTS}\n\
         # experts_per_token\t{PER_TOKEN}\n# swiglu_clamp_exp\t0,10,10\n# swiglu_clamp_shexp\t0,10,10\n\
         # topk\ttopk.tsv\t{VOCAB}\n# greedy\tgreedy.tsv\t2\n\
         # kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tcontig\tlogical\tsrc0\tsrc1\n",
        ids.join(",")
    );
    for row in &rows.tensors {
        text.push_str(row);
        text.push('\n');
    }
    text.push_str(
        "# int\tname\toccurrence\tof\ttype\ttwin\tlayout\tcount\tbytes\tsum\tabsmax\tfile\n",
    );
    for row in &rows.ints {
        text.push_str(row);
        text.push('\n');
    }
    text.push_str(&format!("# complete\t{}\t0\n", rows.tensors.len()));
    put(&dir.join("MANIFEST.tsv"), text.as_bytes())?;
    let top = "0\t2\t3\t-0.5\n1\t0\t2\t-1.5\n2\t1\t1\t-2.5\n3\t3\t0\t-3.5\n";
    put(&dir.join("topk.tsv"), top.as_bytes())?;
    put(
        &dir.join("greedy.tsv"),
        b"#step\tid\tmargin\tlogprob\n0\t2\t1\t-0.5\n1\t0\t1\t-0.5\n",
    )
}

/// The set written into a fresh directory, changed by `change`, then held to the synthetic recipe.
fn checked(
    what: &str,
    change: impl FnOnce(&Path) -> Result<(), RefError>,
) -> Result<Result<(), RefError>, RefError> {
    let dir = temp(what)?;
    write_set(&dir)?;
    change(&dir)?;
    let got = RefManifest::read(&dir).and_then(|man| LingSet::read(&man)?.check(SYNTH));
    remove(&dir)?;
    Ok(got)
}

/// `from` in the manifest of `dir` replaced by `to`, once.
fn edit(dir: &Path, from: &str, to: &str) -> Result<(), RefError> {
    let path = dir.join("MANIFEST.tsv");
    let text =
        std::fs::read_to_string(&path).map_err(|e| RefError::missing(&path, e.to_string()))?;
    assert_eq!(text.matches(from).count(), 1, "{from:?} in {text}");
    put(&path, text.replace(from, to).as_bytes())
}

/// The file `name` of `dir` with its 4-byte value `i` set to `bytes`.
fn poke(dir: &Path, name: &str, i: usize, bytes: [u8; 4]) -> Result<(), RefError> {
    let path = dir.join(name);
    let mut all = std::fs::read(&path).map_err(|e| RefError::missing(&path, e.to_string()))?;
    all[4 * i..4 * i + 4].copy_from_slice(&bytes);
    put(&path, &all)
}

/// The `int` line of row `name` restated for its changed file.
fn restate(dir: &Path, name: &str) -> Result<(), RefError> {
    let path = dir.join(format!("{name}.0.i32"));
    let bytes = std::fs::read(&path).map_err(|e| RefError::missing(&path, e.to_string()))?;
    let v: Vec<i64> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i64::from(i32::from_le_bytes(*c)))
        .collect();
    let manifest = dir.join("MANIFEST.tsv");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|e| RefError::missing(&manifest, e.to_string()))?;
    let old = text
        .lines()
        .find(|l| l.starts_with(&format!("int\t{name}\t")))
        .ok_or_else(|| RefError::missing(&manifest, format!("no int row {name}")))?;
    let sum: i64 = v.iter().sum();
    let absmax = v.iter().map(|x| x.unsigned_abs()).max().unwrap_or(0);
    let mut fields: Vec<&str> = old.split('\t').collect();
    let (sum, absmax) = (sum.to_string(), absmax.to_string());
    fields[9] = &sum;
    fields[10] = &absmax;
    edit(dir, old, &fields.join("\t"))
}

fn assert_malformed(got: Result<(), RefError>, part: &str) {
    match got {
        Err(RefError::Malformed { what, .. }) => assert!(what.contains(part), "{what}"),
        other => panic!("want Malformed naming {part:?}, got {other:?}"),
    }
}

fn assert_missing(got: Result<(), RefError>, part: &str) {
    match got {
        Err(RefError::Missing { path, what }) => {
            assert!(
                what.contains(part) || path.display().to_string().contains(part),
                "{path:?}: {what}"
            )
        }
        other => panic!("want Missing naming {part:?}, got {other:?}"),
    }
}

#[test]
fn a_set_of_the_recipe_is_read_whole() -> Result<(), RefError> {
    let dir = temp("whole")?;
    write_set(&dir)?;
    let man = RefManifest::read(&dir)?;
    let set = LingSet::read(&man)?;
    set.check(SYNTH)?;
    let at: Vec<usize> = (0..5).chain(7..24).collect();
    assert_eq!(set.positions, at);
    assert_eq!((set.budget(), set.pool_width()), (2, 2));
    assert_eq!(set.l_out(2)?.len(), HIDDEN * at.len());
    let routes = set.routes(1)?;
    assert_eq!(routes.ids[..2], [1, 3]);
    assert_eq!(routes.margins.len(), 2 * at.len());
    let pools = set.pools(2)?;
    assert_eq!(pools[0], Vec::<u32>::new());
    assert_eq!(pools[4], [0]);
    assert_eq!(pools[at.len() - 1], [0, 1]);
    assert_eq!(set.pool_margin(2)?[0], -1.0);
    assert_eq!(set.greedy()?.ids, [2, 0]);
    assert_eq!(set.topk_table()?[0].id, 2);
    remove(&dir)
}

#[test]
fn a_set_read_by_a_name_is_held_to_that_names_recipe() -> Result<(), RefError> {
    let dir = temp("recipe")?;
    write_set(&dir)?;
    let man = RefManifest::read(&dir)?;
    assert_malformed(check_inputs(&man, SHORT), "the set's recipe is 120 ids");
    assert_malformed(check_inputs(&man, "fx_ref_ling33_nope"), "no recipe");
    remove(&dir)
}

#[test]
fn a_file_that_is_not_there_is_a_named_error() -> Result<(), RefError> {
    for name in [
        "attn_out-2.0.f32",
        "indexer_pools-2.0.i32",
        "topk.tsv",
        "greedy.tsv",
        "MANIFEST.tsv",
    ] {
        let got = checked("missing", |d| {
            std::fs::remove_file(d.join(name))
                .map_err(|e| RefError::missing(d.join(name), e.to_string()))
        })?;
        assert_missing(got, name);
    }
    Ok(())
}

#[test]
fn a_row_that_is_gone_or_beside_the_set_is_refused() -> Result<(), RefError> {
    let np = dumped_positions(TOKENS, TOPK, RATIO).len();
    let line = format!(
        "tensor\tl_out-1\t0\tf32\t{HIDDEN}\t{np}\t1\t1\t{}\t0.000000\tADD\t1\t0\t-\t-\n",
        HIDDEN * np * 4
    );
    let got = checked("gone", |d| edit(d, &line, ""))?;
    assert_missing(got, "no row `l_out-1`");
    let got = checked("beside", |d| {
        edit(
            d,
            &line,
            &format!("{line}{}", line.replace("l_out-1", "l_out-9")),
        )
    })?;
    assert_malformed(got, "rows, the header's layers make");
    Ok(())
}

#[test]
fn a_pick_out_of_its_form_is_refused() -> Result<(), RefError> {
    let np = dumped_positions(TOKENS, TOPK, RATIO).len();
    // The last position, 23, has pools 0 to 5 complete: 6 is none of them.
    let got = checked("pool", |d| {
        poke(d, "indexer_pools-2.0.i32", 2 * np - 1, 6i32.to_le_bytes())?;
        restate(d, "indexer_pools-2")
    })?;
    assert_malformed(got, "not an ascending list of pools");
    let got = checked("expert", |d| {
        poke(d, "ffn_moe_topk-1.0.i32", 0, 3i32.to_le_bytes())?;
        restate(d, "ffn_moe_topk-1")
    })?;
    assert_malformed(got, "not an ascending list of experts");
    // Position 0 leaves no pool out, so a gap there states a selection that did not happen.
    let got = checked("margin", |d| {
        poke(d, "indexer_margin-2.0.f32", 0, 0.5f32.to_le_bytes())
    })?;
    assert_malformed(got, "nothing is left out there");
    let got = checked("weight", |d| {
        poke(d, "ffn_moe_weights-1.0.f32", 0, (-0.5f32).to_le_bytes())
    })?;
    assert_malformed(got, "no routing weight");
    let got = checked("positions", |d| {
        poke(d, "positions.0.i32", 1, 2i32.to_le_bytes())?;
        restate(d, "positions")
    })?;
    assert_malformed(got, "positions");
    Ok(())
}

/// The synthetic set restated at a limit of 1, `cut` its `# swiglu_cut` line's numbers.
fn at_one(dir: &Path, cut: &str) -> Result<(), RefError> {
    edit(
        dir,
        "# swiglu_clamp_exp\t0,10,10\n",
        "# swiglu_clamp_exp\t0,1,1\n",
    )?;
    let line = format!("# swiglu_clamp_shexp\t0,1,1\n# swiglu_cut\t{cut}\n");
    edit(dir, "# swiglu_clamp_shexp\t0,10,10\n", &line)
}

#[test]
fn a_limit_set_states_what_each_limit_cut() -> Result<(), RefError> {
    let dir = temp("limit")?;
    write_set(&dir)?;
    at_one(&dir, "1,3,4,5,6,2,7,8,9,10")?;
    let man = RefManifest::read(&dir)?;
    LingSet::read(&man)?.check(SYNTH_C1)?;
    assert_malformed(
        LingSet::read(&man)?.check(SYNTH),
        "the set's recipe holds 10",
    );
    remove(&dir)?;

    let zero = checked("zero", |d| at_one(d, "1,3,4,5,6,2,7,0,9,10"))?;
    assert_malformed(zero, "the set's recipe holds 10");
    for (what, cut, part) in [
        (
            "cut0",
            "1,3,4,5,6,2,7,0,9,10",
            "cuts no value of one kind on layer 2",
        ),
        (
            "cutl",
            "1,3,4,5,6,1,7,8,9,10",
            "not five numbers for each of the layers",
        ),
        (
            "cuts",
            "1,3,4,5,6",
            "not five numbers for each of the layers",
        ),
    ] {
        let dir = temp(what)?;
        write_set(&dir)?;
        at_one(&dir, cut)?;
        let man = RefManifest::read(&dir)?;
        assert_malformed(LingSet::read(&man)?.check(SYNTH_C1), part);
        remove(&dir)?;
    }
    let dir = temp("nocut")?;
    write_set(&dir)?;
    at_one(&dir, "1,3,4,5,6,2,7,8,9,10")?;
    edit(&dir, "# swiglu_cut\t1,3,4,5,6,2,7,8,9,10\n", "")?;
    let man = RefManifest::read(&dir)?;
    assert_missing(
        LingSet::read(&man)?.check(SYNTH_C1),
        "no `# swiglu_cut` line",
    );
    remove(&dir)
}

#[test]
fn a_set_at_another_limit_than_the_recipes_is_refused() -> Result<(), RefError> {
    // The published set under the limit recipe, and a set with no limit at all under its own.
    let got = checked("plain", |_| Ok(()))?;
    got?;
    let dir = temp("recipe-limit")?;
    write_set(&dir)?;
    let man = RefManifest::read(&dir)?;
    assert_malformed(
        LingSet::read(&man)?.check(SYNTH_C1),
        "the set's recipe holds 1",
    );
    remove(&dir)?;
    let none = checked("none", |d| {
        edit(
            d,
            "# swiglu_clamp_exp\t0,10,10\n",
            "# swiglu_clamp_exp\t0,0,0\n",
        )?;
        edit(
            d,
            "# swiglu_clamp_shexp\t0,10,10\n",
            "# swiglu_clamp_shexp\t0,0,0\n",
        )
    })?;
    assert_malformed(none, "the set's recipe holds 10");
    Ok(())
}

#[test]
fn a_model_loaded_with_another_limit_is_refused() -> Result<(), RefError> {
    let dir = temp("model-limit")?;
    write_set(&dir)?;
    let man = RefManifest::read(&dir)?;
    let set = LingSet::read(&man)?;
    let held = [0.0, 10.0, 10.0];
    set.check_limits(&held, &held)?;
    for (clamp, shared) in [
        ([0.0, 1.0, 10.0], held),
        (held, [0.0, 10.0, 0.0]),
        ([0.0; 3], [0.0; 3]),
    ] {
        assert_malformed(
            set.check_limits(&clamp, &shared),
            "the model was loaded with",
        );
    }
    assert_malformed(
        set.check_limits(&held[..2], &held),
        "the model was loaded with",
    );
    remove(&dir)
}

/// The bytes of `rel` in the tree.
fn repo(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The family's sets have a recipe, and the writer's `RECIPE` states the same one.
#[test]
fn the_recipes_are_the_writers() {
    let script = repo("tools/ref/ling33_ref.py");
    for set in fixture::TF.sets {
        let r = recipe(set).unwrap_or_else(|| panic!("{set}: no recipe"));
        let name = set
            .strip_prefix("fx_ref_ling33_")
            .unwrap_or_else(|| panic!("{set}"));
        let topk = if r.index_topk == 2048 {
            "None".to_string()
        } else {
            r.index_topk.to_string()
        };
        let limit = if r.limit == LIMIT {
            "None".to_string()
        } else {
            r.limit.to_string()
        };
        let line = format!(
            "(\"{name}\", \"{}\", {}, {topk}, {}, {limit})",
            name.split('_').next().unwrap_or(name),
            r.tokens,
            r.greedy
        );
        assert!(
            script.contains(&line),
            "{line} is not a row of the writer's RECIPE"
        );
    }
    assert_eq!(recipe("ref_ling33_long"), recipe(fixture::LONG));
    assert!(script.contains(&format!("LAST_ROWS = {}", set::LAST_ROWS)));
}

#[test]
fn the_writer_pin_is_the_source_in_the_tree() {
    let md5 = crate::md5::hex_of(repo("tools/ref/ling33_ref.py").as_bytes());
    assert_eq!(BUILD, format!("ling33_ref-{}", &md5[..12]));
}

#[test]
fn the_family_is_in_the_table_under_the_architecture() {
    let names: Vec<&str> = families(ARCH).iter().map(|f| f.name).collect();
    assert_eq!(names, ["fx-tf-ling33"]);
    assert_eq!(FAMILIES.len(), 1);
    assert!(std::ptr::eq(
        named("fx-tf-ling33").expect("in the table"),
        &fixture::TF
    ));
}
