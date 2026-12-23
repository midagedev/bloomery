use super::fixture::{self, SHORT};
use super::set::{self, GlmSet, check_inputs, dumped_positions, recipe};
use super::{ARCH, BUILD, FAMILIES};
use crate::RefError;
use crate::arch::{families, named};
use crate::ik::RefManifest;
use std::path::{Path, PathBuf};

const HIDDEN: usize = 2;
const VOCAB: usize = 4;
const EXPERTS: usize = 4;
const PER_TOKEN: usize = 2;
const WINDOW: usize = 128;
const TOPK: usize = 2048;
/// The synthetic set's loop: one layer a region, two walks; slot 0 runs the indexer, slots 1..4 route.
const SLOTS: usize = 4;

/// A fresh directory for one test; tests of one process run in parallel, so each names its own.
fn temp(what: &str) -> Result<PathBuf, RefError> {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-refset-glm54-{what}-{}",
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
    (0..120u32).map(|i| (i * 7 + 3) % 4).collect()
}

/// The list rows of the positions `at`: every visible id of each, then -1, `n` ids a row.
fn lists(at: &[usize], n: usize) -> Vec<i32> {
    at.iter()
        .flat_map(|&p| (0..n).map(move |i| if i <= p { i as i32 } else { -1 }))
        .collect()
}

/// A set of `short`'s recipe in `dir`, every row the writer names, small.
fn write_set(dir: &Path) -> Result<(), RefError> {
    let tokens = tokens();
    let n = tokens.len();
    let at = dumped_positions(n, WINDOW, TOPK);
    let np = at.len();
    let first = 2;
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
    for s in 0..SLOTS {
        rows.f32s(
            dir,
            &format!("l_out-{s}"),
            [HIDDEN, np],
            "ADD",
            &vec![0.25; HIDDEN * np],
        )?;
    }
    for c in 0..2 {
        rows.f32s(
            dir,
            &format!("loop_beta-{c}"),
            [n, 1],
            "SIGMOID",
            &vec![0.5; n],
        )?;
        rows.f32s(
            dir,
            &format!("loop_exit-{c}"),
            [HIDDEN, np],
            "ADD",
            &vec![0.75; HIDDEN * np],
        )?;
    }
    rows.i32s(dir, "indexer_top_k-0", [n, np], "TOP_K", &lists(&at, n))?;
    rows.f32s(dir, "indexer_margin-0", [np, 1], "SUB", &vec![-1.0; np])?;
    for s in 1..SLOTS {
        let ids: Vec<i32> = (0..np).flat_map(|_| [1, 3]).collect();
        rows.i32s(
            dir,
            &format!("ffn_moe_topk-{s}"),
            [PER_TOKEN, np],
            "ARGSORT",
            &ids,
        )?;
        rows.f32s(
            dir,
            &format!("ffn_moe_weights-{s}"),
            [PER_TOKEN, np],
            "ROUTE",
            &vec![1.25; PER_TOKEN * np],
        )?;
    }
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
    let next: Vec<i32> = tokens[1..]
        .iter()
        .map(|&t| t as i32)
        .chain([first])
        .collect();
    rows.i32s(dir, "mtp_next", [n, 1], "IN", &next)?;
    rows.f32s(
        dir,
        "mtp_norm",
        [HIDDEN, np],
        "RMS_NORM",
        &vec![1.0; HIDDEN * np],
    )?;
    rows.f32s(dir, "mtp_output", [VOCAB, 4], "MUL_MAT", &[1.0; VOCAB * 4])?;
    rows.i32s(dir, "mtp_top_k", [n, np], "TOP_K", &lists(&at, n))?;
    rows.f32s(dir, "mtp_margin", [np, 1], "SUB", &vec![-1.0; np])?;

    let ids: Vec<String> = tokens.iter().map(u32::to_string).collect();
    let mut text = format!(
        "# glm54_ref -- synthetic\n# model\t/fixtures/toy-00001-of-00001.safetensors\n# arch\t{ARCH}\n# build\t{BUILD}\n\
         # tokens\t{}\n# tokens_count\t{n}\n# index_topk\t{TOPK}\n# swa_window\t{WINDOW}\n# regions\t1\t1\t1\t2\n\
         # hidden\t{HIDDEN}\n# vocab\t{VOCAB}\n# full_slots\t0\n# moe_slots\t1,2,3\n# experts\t{EXPERTS}\n\
         # experts_per_token\t{PER_TOKEN}\n# topk\ttopk.tsv\t{VOCAB}\n# greedy\tgreedy.tsv\t16\n\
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
    let top = format!("0\t{first}\t3\t-0.5\n1\t0\t2\t-1.5\n2\t1\t1\t-2.5\n3\t3\t0\t-3.5\n");
    put(&dir.join("topk.tsv"), top.as_bytes())?;
    let greedy: String = (0..16)
        .map(|s| format!("{s}\t{}\t1\t-0.5\n", if s == 0 { first } else { 0 }))
        .collect();
    put(
        &dir.join("greedy.tsv"),
        format!("#step\tid\tmargin\tlogprob\n{greedy}").as_bytes(),
    )
}

/// The set written into a fresh directory, changed by `change`, then checked as `set`.
fn checked(
    what: &str,
    set: &str,
    change: impl FnOnce(&Path) -> Result<(), RefError>,
) -> Result<Result<(), RefError>, RefError> {
    let dir = temp(what)?;
    write_set(&dir)?;
    change(&dir)?;
    let got = RefManifest::read(&dir).and_then(|man| check_inputs(&man, set));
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

/// The whole-number file `name` of `dir` with value `i` set to `v`.
fn poke(dir: &Path, name: &str, i: usize, v: i32) -> Result<(), RefError> {
    let path = dir.join(format!("{name}.0.i32"));
    let mut bytes = std::fs::read(&path).map_err(|e| RefError::missing(&path, e.to_string()))?;
    bytes[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    put(&path, &bytes)
}

/// The integer row of `name`'s `int` line restated for its changed file.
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
    check_inputs(&man, SHORT)?;
    let set = GlmSet::read(&man)?;
    assert_eq!(set.positions, [0, 1, 116, 117, 118, 119]);
    assert_eq!(set.regions.slots(), SLOTS);
    assert_eq!(set.l_out(3)?.len(), HIDDEN * 6);
    assert_eq!(set.top_k(0)?[1], [0, 1]);
    assert_eq!(set.moe(1)?.0[..2], [1, 3]);
    assert_eq!(set.greedy()?.ids.len(), 16);
    assert_eq!(set.topk_table()?[0].id, 2);
    assert_eq!(set.mtp_next()?.len(), 120);
    remove(&dir)
}

#[test]
fn a_file_that_is_not_there_is_a_named_error() -> Result<(), RefError> {
    for name in [
        "l_out-3.0.f32",
        "ffn_moe_topk-2.0.i32",
        "topk.tsv",
        "greedy.tsv",
        "MANIFEST.tsv",
    ] {
        let got = checked("missing", SHORT, |d| {
            std::fs::remove_file(d.join(name))
                .map_err(|e| RefError::missing(d.join(name), e.to_string()))
        })?;
        assert_missing(got, name);
    }
    Ok(())
}

#[test]
fn a_file_of_another_size_is_refused() -> Result<(), RefError> {
    let got = checked("size", SHORT, |d| put(&d.join("mtp_norm.0.f32"), &[0; 4]))?;
    assert_malformed(got, "mtp_norm");
    let got = checked("intsize", SHORT, |d| {
        put(&d.join("positions.0.i32"), &[0; 4])
    })?;
    assert_malformed(got, "positions");
    let got = checked("shape", SHORT, |d| {
        edit(
            d,
            "tensor\tresult_norm\t0\tf32\t2\t4",
            "tensor\tresult_norm\t0\tf32\t4\t2",
        )
    })?;
    assert_malformed(got, "result_norm");
    Ok(())
}

#[test]
fn rows_are_the_recipes_and_no_others() -> Result<(), RefError> {
    let got = checked("norow", SHORT, |d| {
        edit(d, "tensor\tloop_exit-1\t", "tensor\tloop_exit-9\t")
    })?;
    assert_missing(got, "loop_exit-1");
    let got = checked("extra", SHORT, |d| {
        edit(
            d,
            "# complete",
            "tensor\tsurplus\t0\tf32\t1\t1\t1\t1\t4\t0\tADD\t1\t0\t-\t-\n# complete",
        )
    })?;
    assert_malformed(got, "rows");
    let got = checked("slot", SHORT, |d| {
        edit(d, "# full_slots\t0\n", "# full_slots\t2\n")
    })?;
    assert_malformed(got, "later walk");
    Ok(())
}

#[test]
fn positions_are_the_headers_recipe() -> Result<(), RefError> {
    let got = checked("positions", SHORT, |d| {
        poke(d, "positions", 0, 5)?;
        restate(d, "positions")
    })?;
    assert_malformed(got, "positions");
    Ok(())
}

#[test]
fn a_list_past_its_position_or_unsorted_is_refused() -> Result<(), RefError> {
    // Row 1 is position 1's: its ids are 0 and 1, then -1.
    for (i, v) in [(121, 7), (120, 1), (122, 3)] {
        let got = checked("list", SHORT, |d| {
            poke(d, "indexer_top_k-0", i, v)?;
            restate(d, "indexer_top_k-0")
        })?;
        assert_malformed(got, "indexer_top_k-0");
    }
    let got = checked("moe", SHORT, |d| {
        poke(d, "ffn_moe_topk-1", 1, EXPERTS as i32)?;
        restate(d, "ffn_moe_topk-1")
    })?;
    assert_malformed(got, "ffn_moe_topk-1");
    Ok(())
}

#[test]
fn the_next_token_ids_are_the_shifted_prompt_then_the_argmax() -> Result<(), RefError> {
    for i in [3, 119] {
        let got = checked("next", SHORT, |d| {
            poke(d, "mtp_next", i, 9)?;
            restate(d, "mtp_next")
        })?;
        assert_malformed(got, "mtp_next");
    }
    Ok(())
}

#[test]
fn a_set_under_another_name_is_refused() -> Result<(), RefError> {
    let got = checked("name", fixture::MID, |_| Ok(()))?;
    assert_malformed(got, "600 ids");
    let got = checked("name", "fx_ref_glm54_tiny", |_| Ok(()))?;
    assert_malformed(got, "no recipe");
    let got = checked("topk", SHORT, |d| {
        edit(d, "# index_topk\t2048", "# index_topk\t64")
    })?;
    assert!(got.is_err(), "index_topk 64 on short");
    Ok(())
}

/// The writer's positions for the three prompt lengths, as `dumped_positions` of `tools/ref/glm54_ref.py` gives them.
#[test]
fn the_dumped_positions_are_the_writers() {
    assert_eq!(dumped_positions(120, 128, 2048), [0, 1, 116, 117, 118, 119]);
    assert_eq!(
        dumped_positions(600, 128, 64),
        [0, 1, 63, 64, 65, 127, 128, 129, 596, 597, 598, 599]
    );
    assert_eq!(
        dumped_positions(2300, 128, 2048),
        [
            0, 1, 127, 128, 129, 2047, 2048, 2049, 2296, 2297, 2298, 2299
        ]
    );
    assert_eq!(dumped_positions(3, 128, 2048), [0, 1, 2]);
}

/// A file of the tree, read whole; the crate's directory is two levels under its root.
fn repo(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The family's sets have a recipe, and the writer's `RECIPE` states the same one.
#[test]
fn the_recipes_are_the_writers() {
    let script = repo("tools/ref/glm54_ref.py");
    for set in fixture::TF.sets {
        let r = recipe(set).unwrap_or_else(|| panic!("{set}: no recipe"));
        let name = set
            .strip_prefix("fx_ref_glm54_")
            .unwrap_or_else(|| panic!("{set}"));
        let topk = if r.index_topk == TOPK {
            "None".to_string()
        } else {
            r.index_topk.to_string()
        };
        let line = format!(
            "(\"{name}\", \"{}\", {}, {topk}, {})",
            name.split("_k").next().unwrap_or(name),
            r.tokens,
            r.greedy
        );
        assert!(
            script.contains(&line),
            "{line} is not a row of the writer's RECIPE"
        );
    }
    assert_eq!(recipe("ref_glm54_long"), recipe(fixture::LONG));
    assert!(script.contains(&format!("LAST_ROWS = {}", set::LAST_ROWS)));
}

#[test]
fn the_writer_pin_is_the_source_in_the_tree() {
    let md5 = crate::md5::hex_of(repo("tools/ref/glm54_ref.py").as_bytes());
    assert_eq!(BUILD, format!("glm54_ref-{}", &md5[..12]));
}

#[test]
fn the_family_is_in_the_table_under_the_architecture() {
    let names: Vec<&str> = families(ARCH).iter().map(|f| f.name).collect();
    assert_eq!(names, ["fx-tf-glm54"]);
    assert_eq!(FAMILIES.len(), 1);
    assert!(std::ptr::eq(
        named("fx-tf-glm54").expect("in the table"),
        &fixture::TF
    ));
}
