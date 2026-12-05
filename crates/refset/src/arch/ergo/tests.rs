use super::{
    A, ARCH, B, BUILD, C, COMMIT, D, E, EMBD, LAYERS, LCPP, MODEL, N_EXPERT, N_USED, SETS, TAPS,
    Tap, UBATCH, is_full, tap_ids, tap_named, tap_row, tap_values, taps_of, ubatch_rows,
};
use crate::RefError;
use crate::arch::node_dump_contract::{self as contract, Row};
use crate::family::Identity;
use crate::ik::{FileElem, Layout, RefManifest, RowKind, dump_file_name};
use std::path::{Path, PathBuf};

/// The family's row: the cut's GGUF twin, mainline's unpatched build, this architecture; the sets it must refuse are the cut folder
/// the GGUF was quantized from and the checkpoint folder's first shard (a llama.cpp tree cannot read either, but the check is the
/// `# model` line's, and a set of them must not open as one of this file's), the same GGUF in another directory, the other fixture
/// GGUF of the architecture family (one name, one directory over), and a later quantization of the cut. The builds it must refuse
/// are the bare commit (no library named), the same commit with another library (the sharpest: one commit, two builds), a patched
/// build of the commit (this family's tree carries no patch), another commit, and the K-EXAONE oracle's own patched build.
const ROW: Row = Row {
    family: &LCPP,
    model: MODEL,
    build: BUILD,
    arch: ARCH,
    other_files: &[
        "/models/fixtures/ergo/model-00001-of-00001.safetensors",
        "/data/moved/models/Ergo-MXFP4/model-00001-of-00065.safetensors",
        "/models/elsewhere/ergo-cut.gguf",
        "/models/fixtures/ergo-gguf/ergo-cut-q4k.gguf",
        "/models/fixtures/exaoneh-gguf/exaoneh-gguf-fixture-00001-of-00001.gguf",
    ],
    other_builds: &[
        "9cc2807ba",
        "9cc2807ba+libllama-000000000000",
        "9cc2807ba+ergo-476afadf9352",
        "7bcbc04fb+libllama-476afadf9352",
        "7bcbc04fb+exaone-moe-c7a1bf15a85f",
    ],
    other_arches: &["exaone-moe", "flint", "ernie55"],
};

#[test]
fn the_family_takes_a_set_of_its_file_build_and_arch() -> Result<(), RefError> {
    contract::takes_a_set_of_its_file_build_and_arch(&ROW)
}

#[test]
fn the_family_refuses_a_set_of_another_file() -> Result<(), RefError> {
    contract::refuses_a_set_of_another_file(&ROW)
}

#[test]
fn the_family_refuses_a_set_of_another_build() -> Result<(), RefError> {
    contract::refuses_a_set_of_another_build(&ROW)
}

#[test]
fn the_family_refuses_a_set_of_another_arch() -> Result<(), RefError> {
    contract::refuses_a_set_of_another_arch(&ROW)
}

#[test]
fn the_family_refuses_a_set_without_its_trailer() -> Result<(), RefError> {
    contract::refuses_a_set_without_its_trailer(&ROW)
}

/// A file of the tree, read whole; the crate's directory is two levels under its root.
fn repo(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The value the profile gives `name`: the text after `name=` or `: "${name:=` on its line, up to the closing brace or the
/// line's end, with the shell's default form `${VAR:-x}` taken at its default.
fn profile_value(profile: &str, name: &str) -> String {
    for line in profile.lines() {
        let line = line.trim();
        for lead in [format!("{name}="), format!(": \"${{{name}:=")] {
            if let Some(rest) = line.strip_prefix(&lead) {
                let rest = rest.trim_end_matches('"').trim_end_matches('}');
                let rest = rest.strip_prefix("${").map_or(rest, |r| {
                    r.split_once(":-")
                        .map_or(r, |(_, d)| d.trim_end_matches('}'))
                });
                return rest.to_string();
            }
        }
    }
    panic!("the profile has no {name}")
}

/// The sets the dump recipe writes, in its order, under the names its script prints. The node dumps the gates read are the cut's
/// GGUF twin's, and the architecture's families are the ones the registry lists, in `refset-check`'s order.
#[test]
fn the_family_holds_the_dump_recipes_sets() {
    assert_eq!(
        SETS,
        [
            "ref_ergo_a",
            "ref_ergo_b",
            "ref_ergo_c",
            "ref_ergo_d",
            "ref_ergo_e"
        ]
    );
    assert_eq!([A, B, C, D, E], SETS);
    assert_eq!(LCPP.sets, SETS);
    assert_eq!(LCPP.identity, Identity::Manifest);
    assert_eq!(LCPP.recipe, "just dump-ref-ergo");
    let names: Vec<&str> = crate::arch::families(ARCH).iter().map(|f| f.name).collect();
    assert_eq!(names, ["lcpp-ergo"]);
    assert_eq!(
        crate::arch::node_dumps(ARCH).map(|f| f.name),
        Some("lcpp-ergo")
    );
}

/// The pins and the profile are one: the commit [`COMMIT`] is the first nine digits of the profile's `LCPP_COMMIT`, the file
/// [`MODEL`] is the path the profile's `GGUF_FIXTURE` forms under the fixture root, and [`BUILD`] is that commit and a library
/// of 12 hex digits. FAIL-first: with the profile's commit moved one digit, the first assert fails.
#[test]
fn the_pins_are_the_profiles() {
    let profile = repo("tools/ref/models/ergo.sh");
    let commit = profile_value(&profile, "LCPP_COMMIT");
    assert_eq!(commit.len(), 40, "LCPP_COMMIT is a whole commit: {commit}");
    assert!(
        commit.chars().all(|c| c.is_ascii_hexdigit()),
        "LCPP_COMMIT is hex: {commit}"
    );
    assert_eq!(COMMIT, &commit[..9], "COMMIT is LCPP_COMMIT's first nine");
    assert_eq!(
        MODEL,
        format!(
            "/models/fixtures/{}",
            profile_value(&profile, "GGUF_FIXTURE")
        ),
        "MODEL is the fixture root and GGUF_FIXTURE"
    );
    let lib = BUILD
        .strip_prefix(COMMIT)
        .and_then(|r| r.strip_prefix("+libllama-"))
        .unwrap_or_else(|| panic!("BUILD {BUILD} is not {COMMIT}+libllama-<12 hex>"));
    assert!(
        lib.len() == 12 && lib.chars().all(|c| c.is_ascii_hexdigit()),
        "BUILD's library is 12 hex digits: {lib}"
    );
    assert_ne!(lib, "000000000000", "BUILD still holds its placeholder");
    assert_eq!(profile_value(&profile, "LCPP"), "/root/lcpp-ergo");
}

/// The recipes the family names are in the justfile, and the dump recipe names the script and the family the recipe field says.
#[test]
fn the_recipes_the_family_names_are_there() {
    let justfile = repo("justfile");
    for recipe in [
        "dump-ref-ergo",
        "build-ergo-lcpp",
        "build-ergo-dumper",
        "cut-ergo-gguf",
    ] {
        assert!(
            justfile.lines().any(|l| l == format!("{recipe}:")),
            "no recipe {recipe}"
        );
    }
    assert_eq!(LCPP.recipe, "just dump-ref-ergo");
    let at = justfile.find("\ndump-ref-ergo:\n").expect("dump-ref-ergo");
    let body: String = justfile[at + 1..]
        .lines()
        .skip(1)
        .take_while(|l| l.starts_with(' '))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        body.contains("bash tools/ref/ergo-dump.sh") && body.contains("BLOOMERY_MODEL=ergo"),
        "the recipe runs the script under the profile: {body}"
    );
}

/// The ids of prompt `name` (`tools/ref/data/ergo/<name>.ids`), one decimal id a line.
fn ids_of(name: &str) -> Vec<u32> {
    repo(&format!("tools/ref/data/ergo/{name}.ids"))
        .lines()
        .map(|l| l.parse().unwrap_or_else(|_| panic!("{name}.ids: '{l}'")))
        .collect()
}

/// The vocabulary size of the checkpoint's tokenizer (`tokenizer.model` holds 262,144 pieces, and so does the GGUF).
const VOCAB: u32 = 262_144;

/// The prompt data the dump reads is what the family and its README say: a text with no final newline (one would be an id), ids
/// inside the vocabulary, and the two lengths the sets are built on: a to d at most 35 ids, so no position of them passes the
/// sliding window of 512 with their 32 greedy tokens, and e past two ubatches of 512 and inside three, so it crosses the window and
/// the ubatch boundary together. The README states each prompt's id count. FAIL-first: with e cut to 1,000 ids (or a text given a
/// final newline) the length (or newline) assert fails.
#[test]
fn the_prompt_data_is_what_the_dump_reads() {
    let readme = repo("tools/ref/data/ergo/README");
    for set in SETS {
        let name = set.strip_prefix("ref_ergo_").expect("a set of the family");
        let ids = ids_of(name);
        let text = repo(&format!("tools/ref/data/ergo/{name}.txt"));
        assert!(!text.is_empty(), "{name}.txt is empty");
        assert!(
            !text.ends_with('\n'),
            "{name}.txt ends in a newline, which the ids would carry as one more id"
        );
        assert!(!ids.is_empty(), "{name}.ids is empty");
        assert!(
            ids.iter().all(|&i| i < VOCAB),
            "{name}.ids holds an id outside the vocabulary of {VOCAB}"
        );
        if name == "e" {
            assert!(
                (1025..=1536).contains(&ids.len()),
                "e is three ubatches of 512: {} ids",
                ids.len()
            );
        } else {
            assert!(
                ids.len() <= 35,
                "{name} is a short prompt: {} ids",
                ids.len()
            );
        }
        let line = readme
            .lines()
            .find(|l| l.starts_with(&format!("    {name} ")))
            .unwrap_or_else(|| panic!("the README has no row for prompt {name}"));
        assert!(
            line.contains(&format!("{} ids", ids.len())),
            "the README's row for {name} states another id count than the file's {}: {line}",
            ids.len()
        );
    }
}

/// The names the dump script's three tap lists hold: `TAPS` (every short prompt), `TAPS_A` (prompt a, beside `TAPS`) and
/// `TAPS_E` (the long prompt's), each `+`-joined.
fn script_taps(script: &str) -> (Vec<String>, Vec<String>, Vec<String>) {
    let list = |var: &str| -> String {
        script
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{var}=")))
            .unwrap_or_else(|| panic!("the script has no {var}"))
            .to_string()
    };
    let split = |s: &str| -> Vec<String> { s.split('+').map(str::to_string).collect() };
    let taps = split(&list("TAPS"));
    let mut a = taps.clone();
    let a_line = list("TAPS_A");
    a.extend(split(
        a_line.strip_prefix("$TAPS+").expect("TAPS_A is TAPS plus"),
    ));
    (taps, a, split(&list("TAPS_E")))
}

/// The script, the family's doc and the set list are one: the script dumps the five prompts of the family in its order with the
/// greedy counts the card states, every tap name it asks for is one the module's doc names (a gate reading a node finds it
/// described), and the router's ids are a tap of every set (the one integer node, which carries the int twin the readers check).
/// FAIL-first: with a tap name misspelled in the script's `TAPS`, the doc assert fails; with `ffn_moe_topk` dropped from `TAPS_E`
/// the integer-node assert fails.
#[test]
fn the_dump_script_asks_for_the_nodes_the_doc_names() {
    let script = repo("tools/ref/ergo-dump.sh");
    let (taps, taps_a, taps_e) = script_taps(&script);
    let doc = include_str!("mod.rs");
    for name in taps.iter().chain(&taps_a).chain(&taps_e) {
        assert!(
            doc.contains(&format!("`{name}`")),
            "the module's doc does not name the tap `{name}` the script asks for"
        );
    }
    for (what, list) in [("TAPS", &taps), ("TAPS_E", &taps_e)] {
        assert!(
            list.iter().any(|n| n == "ffn_moe_topk"),
            "{what} lacks the router's ids"
        );
        let mut sorted = list.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), list.len(), "{what} names a tap twice");
    }
    let prompts = script
        .lines()
        .find_map(|l| l.strip_prefix("CB_PROMPTS=("))
        .expect("CB_PROMPTS")
        .trim_end_matches(')');
    let got: Vec<(String, String, String)> = prompts
        .split(' ')
        .map(|p| {
            let f: Vec<&str> = p.trim_matches('"').split(':').collect();
            assert_eq!(f.len(), 4, "a prompt is name:ids:nodes:greedy: {p}");
            assert_eq!(f[0], f[1], "the ids file of prompt {} is its name", f[0]);
            (f[0].to_string(), f[2].to_string(), f[3].to_string())
        })
        .collect();
    let want: Vec<(String, String, String)> = [
        ("a", "$TAPS_A", "32"),
        ("b", "$TAPS", "32"),
        ("c", "$TAPS", "32"),
        ("d", "$TAPS", "32"),
        ("e", "$TAPS_E", "16"),
    ]
    .iter()
    .map(|&(a, b, c)| (a.to_string(), b.to_string(), c.to_string()))
    .collect();
    assert_eq!(got, want, "the script's prompts, taps and greedy counts");
    let names: Vec<String> = got.iter().map(|g| format!("ref_ergo_{}", g.0)).collect();
    assert_eq!(names, SETS, "the script's prompts are the family's sets");
}

// ---- the tap table ---------------------------------------------------------------------------------------------------------------

/// The names of the table's taps in set `set`, sorted.
fn table_names(set: &str) -> Vec<String> {
    let mut v: Vec<String> = taps_of(set).map(|t| t.name.to_string()).collect();
    v.sort();
    v
}

/// The table and the script are one list: each set's taps are exactly the names the script asks of that prompt (`TAPS` for b, c and
/// d, `TAPS_A` for a, `TAPS_E` for e), so a tap added to either side alone is a red test. FAIL-first: with `Vcur` dropped from the
/// script's `TAPS_A` the set a assert fails; with `l_out` dropped from the table's `sets` for e the set e assert fails.
#[test]
fn the_table_is_the_scripts_tap_lists() {
    let (taps, taps_a, taps_e) = script_taps(&repo("tools/ref/ergo-dump.sh"));
    let sorted = |v: &[String]| {
        let mut v = v.to_vec();
        v.sort();
        v
    };
    assert_eq!(table_names(A), sorted(&taps_a), "set a");
    for set in [B, C, D] {
        assert_eq!(table_names(set), sorted(&taps), "set {set}");
    }
    assert_eq!(table_names(E), sorted(&taps_e), "set e");
    let mut names: Vec<&str> = TAPS.iter().map(|t| t.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), TAPS.len(), "a tap is listed twice");
}

/// The shapes the table states, spelled out against the graph (`src/models/ergo.cpp`, `build_qkv`, `build_moe_ffn`: [derived], held to
/// the dumped sets by `hw_the_dumped_sets_hold_the_tap_table`): a node of the last layer after its attention, and the head's, has one
/// row; the router's and the experts' shapes; the window and NoPE layers' heads.
#[test]
fn the_table_states_the_graphs_shapes() {
    let dims = |name: &str, il: Option<u32>, rows: u64| tap_named(name).expect(name).dims(il, rows);
    assert_eq!(dims("attn_norm", Some(1), 31), [8192, 31, 1, 1]);
    assert_eq!(
        dims("attn_norm", Some(3), 31),
        [8192, 31, 1, 1],
        "before the gather"
    );
    assert_eq!(
        dims("kqv_out", Some(3), 31),
        [8192, 31, 1, 1],
        "before the gather"
    );
    assert_eq!(dims("attn_post_norm", Some(2), 31), [8192, 31, 1, 1]);
    assert_eq!(
        dims("attn_post_norm", Some(3), 31),
        [8192, 1, 1, 1],
        "after the gather"
    );
    assert_eq!(dims("l_out", Some(3), 512), [8192, 1, 1, 1]);
    assert_eq!(dims("l_out", Some(0), 512), [8192, 512, 1, 1]);
    assert_eq!(dims("result_norm", None, 183), [8192, 1, 1, 1]);
    assert_eq!(dims("Qcur_normed", Some(1), 31), [128, 64, 31, 1]);
    assert_eq!(dims("Kcur", Some(3), 31), [128, 8, 31, 1]);
    assert_eq!(dims("ffn_moe_logits", Some(1), 31), [256, 31, 1, 1]);
    assert_eq!(dims("ffn_moe_topk", Some(2), 31), [8, 31, 1, 1]);
    assert_eq!(dims("ffn_moe_weights", Some(2), 31), [1, 8, 31, 1]);
    assert_eq!(dims("ffn_moe_weights_norm", Some(2), 31), [8, 31, 1, 1]);
    assert_eq!(dims("ffn_moe_weights_scaled", Some(3), 31), [1, 8, 1, 1]);
    assert_eq!(dims("ffn_moe_up", Some(1), 31), [512, 8, 31, 1]);
    assert_eq!(dims("ffn_moe_post_exp_norm", Some(1), 31), [8192, 8, 31, 1]);
    assert_eq!(dims("ffn_moe_out", Some(3), 31), [8192, 1, 1, 1]);
    assert_eq!(tap_named("ffn_moe_topk").expect("topk").ty, "i32");
    assert_eq!((EMBD, N_EXPERT, N_USED), (8192, 256, 8));
    // Which layers a tap is on: the window layers only for the normed heads, the routed layers for the router, the head for none.
    let on = |name: &str| -> Vec<u32> {
        let t = tap_named(name).expect(name);
        (0..LAYERS).filter(|&l| t.on_layer(Some(l))).collect()
    };
    assert_eq!(on("Qcur_normed"), [0, 1, 2]);
    assert_eq!(on("Qcur"), [0, 1, 2, 3]);
    assert_eq!(on("ffn_moe_out"), [1, 2, 3]);
    assert_eq!(on("ffn_out"), [0, 1, 2, 3]);
    assert!(is_full(3) && !is_full(2));
    assert!(on("result_norm").is_empty());
    assert!(tap_named("result_norm").expect("head").on_layer(None));
}

/// A prompt is cut into ubatches of 512 positions, and the occurrences of a node follow the ubatches: the three of the long prompt,
/// with the last layer's gathered nodes written once, by the last ubatch alone.
#[test]
fn the_occurrences_follow_the_ubatches() {
    assert_eq!(UBATCH, 512);
    assert_eq!(ubatch_rows(31), [31]);
    assert_eq!(ubatch_rows(512), [512]);
    assert_eq!(ubatch_rows(1207), [512, 512, 183]);
    let t = |name: &str| tap_named(name).expect(name);
    assert_eq!(t("l_out").occurrences(Some(1), 1207), [512, 512, 183]);
    assert_eq!(t("l_out").occurrences(Some(3), 1207), [1]);
    assert_eq!(t("kqv_out").occurrences(Some(3), 1207), [512, 512, 183]);
    assert_eq!(
        t("ffn_moe_topk").occurrences(Some(2), 1207),
        [512, 512, 183]
    );
    assert_eq!(t("ffn_moe_topk").occurrences(Some(3), 1207), [1]);
    assert_eq!(t("result_norm").occurrences(None, 1207), [1]);
    assert_eq!(t("Qcur").occurrences(Some(1), 31), [31, 31]);
    assert_eq!(t("Qcur").occurrences(Some(3), 31), [31, 31]);
    assert_eq!(t("attn_post_norm").occurrences(Some(3), 31), [1]);
}

/// The most elements of a row a synthetic set writes a file for (4 MB): the shapes of the larger rows are proven by the manifest.
const MAX_FILE: u64 = 1 << 20;

/// A synthetic set of the table for prompt set `set`: the manifest every tap of the set would have, a flat f32 file a row, the
/// router's ids with their `int` row and i32 twin. Returns the directory, and the lines of the manifest by row name for the tests
/// that corrupt one.
struct Synth {
    dir: PathBuf,
}

impl Synth {
    /// A fresh directory for one test (tests of a process run in parallel, so each names its own).
    fn new(what: &str, set: &str, tokens: u64) -> Synth {
        Synth::with_files(what, set, tokens, MAX_FILE)
    }

    /// [`Synth::new`], the files written only for rows of at most `max_file` elements (a manifest alone proves the shapes: the long
    /// prompt's files would be a third of a gigabyte, the experts' stacks of the short one 8 MB a row).
    fn with_files(what: &str, set: &str, tokens: u64, max_file: u64) -> Synth {
        let dir = std::env::temp_dir().join(format!(
            "bloomery-refset-ergo-tap-{what}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        let mut lines = vec![
            "# cb_dump — a llama.cpp tree's intermediate tensors, raw f32, little-endian".to_string(),
            format!("# model\t{MODEL}"),
            format!("# build\t{BUILD}"),
            format!("# arch\t{ARCH}"),
            "# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tcontig\tlogical\tsrc0\tsrc1"
                .to_string(),
            "# int\tname\toccurrence\tof\ttype\ttwin\tlayout\tcount\tbytes\tsum\tabsmax\tfile".to_string(),
        ];
        let mut written = 0;
        for tap in taps_of(set) {
            let layers: Vec<Option<u32>> = if tap.on_layer(None) {
                vec![None]
            } else {
                (0..LAYERS)
                    .filter(|&l| tap.on_layer(Some(l)))
                    .map(Some)
                    .collect()
            };
            for il in layers {
                let node = tap.node(il).expect("a node of the layer");
                for (occ, rows) in tap.occurrences(il, tokens).into_iter().enumerate() {
                    let ne = tap.dims(il, rows);
                    let count: u64 = ne.iter().product();
                    let file = dump_file_name(
                        &node,
                        occ as u32,
                        RowKind::Tensor,
                        Layout::Flat,
                        FileElem::F32,
                    );
                    let files = count <= max_file;
                    // A row with no file skips the values: only the router's ids, which are small, are made.
                    let vals: Vec<f32> = if tap.ty == "i32" {
                        (0..count)
                            .map(|i| ((i / N_USED * N_USED + i % N_USED) % N_EXPERT) as f32)
                            .collect()
                    } else if files {
                        (0..count).map(|i| (i % 97) as f32 * 0.5 - 20.0).collect()
                    } else {
                        Vec::new()
                    };
                    if files {
                        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::write(dir.join(&file), &bytes).expect("a row's file");
                    }
                    let sum: f64 = vals.iter().map(|&v| f64::from(v)).sum();
                    lines.push(format!(
                        "tensor\t{node}\t{occ}\t{}\t{}\t{}\t{}\t{}\t{}\t{sum:.6}\tMUL\t1\t0\t\t",
                        tap.ty,
                        ne[0],
                        ne[1],
                        ne[2],
                        ne[3],
                        4 * count
                    ));
                    if tap.ty == "i32" {
                        let ids: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
                        let twin = dump_file_name(
                            &node,
                            occ as u32,
                            RowKind::Tensor,
                            Layout::Flat,
                            FileElem::I32,
                        );
                        let raw: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if files {
                            std::fs::write(dir.join(&twin), &raw).expect("a twin file");
                        }
                        let isum: i64 = ids.iter().map(|&v| i64::from(v)).sum();
                        let absmax = ids.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
                        lines.push(format!(
                            "int\t{node}\t{occ}\ttensor\ti32\ti32\tflat\t{count}\t{}\t{isum}\t{absmax}\t{twin}",
                            4 * count
                        ));
                    }
                    written += 1;
                }
            }
        }
        lines.push(format!("# complete\t{written}\t0"));
        std::fs::write(dir.join("MANIFEST.tsv"), format!("{}\n", lines.join("\n")))
            .expect("the manifest");
        Synth { dir }
    }

    fn manifest(&self) -> Result<RefManifest, RefError> {
        RefManifest::open(&self.dir, &LCPP)
    }

    /// The manifest's text, rewritten by `f` a line.
    fn edit_manifest(&self, f: impl Fn(&str) -> Option<String>) {
        let path = self.dir.join("MANIFEST.tsv");
        let text = std::fs::read_to_string(&path).expect("the manifest");
        let out: Vec<String> = text.lines().filter_map(f).collect();
        std::fs::write(&path, format!("{}\n", out.join("\n"))).expect("the manifest");
    }
}

impl Drop for Synth {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Every tap of a set, at every layer and occurrence the table lists, passes the table's proof and reads back its values: a set of the
/// table's own shape is the one a later round reads. The two lengths are the short prompt (one ubatch, 31 ids) and the long one
/// (three ubatches, 1,207), whose occurrences differ by ubatch and whose last layer holds one row.
#[test]
fn a_set_of_the_tables_shape_reads_back() -> Result<(), RefError> {
    for (what, set, tokens) in [("a", A, 31_u64), ("e", E, 1207)] {
        // The long prompt's files would be a third of a gigabyte: its set is a manifest, and the shapes are what it proves.
        let max_file = if what == "a" { MAX_FILE } else { 0 };
        let s = Synth::with_files(&format!("read-{what}"), set, tokens, max_file);
        let man = s.manifest()?;
        let mut rows = 0;
        for tap in taps_of(set) {
            let layers: Vec<Option<u32>> = if tap.on_layer(None) {
                vec![None]
            } else {
                (0..LAYERS)
                    .filter(|&l| tap.on_layer(Some(l)))
                    .map(Some)
                    .collect()
            };
            for il in layers {
                for (occ, r) in tap.occurrences(il, tokens).into_iter().enumerate() {
                    let row = tap_row(&man, tap, il, occ as u32, r)?;
                    assert_eq!(row.ne, tap.dims(il, r));
                    if row.count() <= max_file {
                        let n = if tap.ty == "i32" {
                            let ids = tap_ids(&man, tap, il, occ as u32, r)?;
                            assert!(ids.iter().all(|&i| (0..256).contains(&i)));
                            ids.len()
                        } else {
                            tap_values(&man, tap, il, occ as u32, r)?.len()
                        };
                        assert_eq!(n as u64, row.count());
                    }
                    rows += 1;
                }
            }
        }
        assert_eq!(
            man.tensors.len(),
            rows,
            "set {what}: a row the table does not list"
        );
    }
    Ok(())
}

/// A node the set does not hold is refused naming the node and the set. FAIL-first: with the row of `ffn_moe_out-2` left in, the
/// refusal is absent and the match fails.
#[test]
fn a_missing_tensor_is_refused_by_name() -> Result<(), RefError> {
    let s = Synth::new("missing", A, 31);
    s.edit_manifest(|l| (!l.starts_with("tensor\tffn_moe_out-2\t")).then(|| l.to_string()));
    let man = s.manifest()?;
    let tap = tap_named("ffn_moe_out").expect("ffn_moe_out");
    match tap_row(&man, tap, Some(2), 0, 31) {
        Err(RefError::Missing { what, .. }) => {
            assert!(what.contains("ffn_moe_out-2"), "{what}");
            assert!(what.contains(&s.dir.display().to_string()), "{what}");
        }
        r => panic!("a set without ffn_moe_out-2: {r:?}"),
    }
    // The rows beside it are still there.
    tap_row(&man, tap, Some(1), 0, 31)?;
    tap_row(&man, tap, Some(3), 0, 31)?;
    // An occurrence the set does not hold is as missing as a node.
    assert!(matches!(
        tap_row(&man, tap, Some(1), 1, 31),
        Err(RefError::Missing { .. })
    ));
    Ok(())
}

/// A row of another shape than the table's is refused naming the row, the shape it has and the one the table wants: a position count
/// off by one, and the last layer's gather (a gathered node written with every position, the mistake of reading it as if the gather
/// were not there). A tap asked for on a layer it is not on is refused by name too. FAIL-first: with `expect` left out of `tap_row`
/// the first three arms pass.
#[test]
fn a_wrong_shape_is_refused_by_name() -> Result<(), RefError> {
    let s = Synth::new("shape", A, 31);
    s.edit_manifest(|l| {
        if l.starts_with("tensor\tattn_norm-1\t0\t") {
            return Some(l.replacen("\t8192\t31\t1\t1\t", "\t8192\t32\t1\t1\t", 1));
        }
        if l.starts_with("tensor\tl_out-3\t0\t") {
            return Some(l.replacen("\t8192\t1\t1\t1\t", "\t8192\t31\t1\t1\t", 1));
        }
        if l.starts_with("tensor\tffn_moe_topk-1\t0\t") {
            return Some(l.replacen("\ti32\t", "\tf32\t", 1));
        }
        Some(l.to_string())
    });
    let man = s.manifest()?;
    let refuse = |name: &str, il: Option<u32>, rows: u64| -> String {
        match tap_row(&man, tap_named(name).expect(name), il, 0, rows) {
            Err(e @ RefError::Malformed { .. }) => e.to_string(),
            r => panic!("{name} at {il:?}: {r:?}"),
        }
    };
    let e = refuse("attn_norm", Some(1), 31);
    assert!(
        e.contains("attn_norm-1/0")
            && e.contains("[8192, 32, 1, 1]")
            && e.contains("[8192, 31, 1, 1]"),
        "{e}"
    );
    let e = refuse("l_out", Some(3), 31);
    assert!(
        e.contains("l_out-3/0") && e.contains("[8192, 31, 1, 1]") && e.contains("[8192, 1, 1, 1]"),
        "{e}"
    );
    let e = refuse("ffn_moe_topk", Some(1), 31);
    assert!(
        e.contains("ffn_moe_topk-1/0") && e.contains("want i32"),
        "{e}"
    );
    // The untouched rows still pass.
    tap_row(
        &man,
        tap_named("attn_norm").expect("attn_norm"),
        Some(2),
        0,
        31,
    )?;
    // A tap on a layer it is not on, and a head tap on a layer, are refused before any row is looked up.
    for (name, il) in [
        ("Qcur_normed", Some(3)),
        ("ffn_moe_out", Some(0)),
        ("l_out", None),
        ("result_norm", Some(1)),
        ("l_out", Some(LAYERS)),
    ] {
        match tap_row(&man, tap_named(name).expect(name), il, 0, 31) {
            Err(RefError::Malformed { .. }) => {}
            r => panic!("{name} at {il:?}: {r:?}"),
        }
    }
    Ok(())
}

/// A corrupted byte is refused naming the file or the row: a byte of an f32 file turned into a non-finite value, a file cut short
/// (the dump that died), and a byte of the router's id twin changed (its recomputed sum no longer the row's). FAIL-first: with the
/// finiteness check dropped from `of_in` the first arm passes the NaN, and with the twin's sum check dropped the last arm passes.
#[test]
fn a_corrupted_byte_is_refused_by_name() -> Result<(), RefError> {
    let s = Synth::new("bytes", A, 31);
    let man = s.manifest()?;
    let t = |name: &str| tap_named(name).expect(name);
    // The exponent byte of the third f32 of attn_norm-1 set to 0xFF: an infinity or a NaN.
    let f = s.dir.join("attn_norm-1.0.f32");
    let mut raw = std::fs::read(&f).expect("the file");
    raw[4 * 2 + 3] = 0x7F;
    raw[4 * 2 + 2] |= 0x80;
    std::fs::write(&f, &raw).expect("write");
    match tap_values(&man, t("attn_norm"), Some(1), 0, 31) {
        Err(e @ RefError::Malformed { .. }) => {
            let e = e.to_string();
            assert!(
                e.contains("non-finite value at index 2") && e.contains("attn_norm-1.0.f32"),
                "{e}"
            );
        }
        r => panic!("a NaN in attn_norm-1: {:?}", r.map(|v| v.len())),
    }
    // A file with its last 5 bytes gone.
    let f = s.dir.join("l_out-2.0.f32");
    let raw = std::fs::read(&f).expect("the file");
    std::fs::write(&f, &raw[..raw.len() - 5]).expect("write");
    match tap_values(&man, t("l_out"), Some(2), 0, 31) {
        Err(e @ RefError::Malformed { .. }) => {
            let e = e.to_string();
            assert!(
                e.contains("l_out-2.0.f32") && e.contains("bytes, manifest says"),
                "{e}"
            );
        }
        r => panic!("a short l_out-2: {:?}", r.map(|v| v.len())),
    }
    // One byte of the router's ids changed: the same length, a valid id, a different sum.
    let f = s.dir.join("ffn_moe_topk-1.0.i32");
    let mut raw = std::fs::read(&f).expect("the file");
    raw[0] ^= 0x01;
    std::fs::write(&f, &raw).expect("write");
    match tap_ids(&man, t("ffn_moe_topk"), Some(1), 0, 31) {
        Err(e @ RefError::Malformed { .. }) => {
            let e = e.to_string();
            assert!(
                e.contains("ffn_moe_topk-1/0") && e.contains("the file sums to"),
                "{e}"
            );
        }
        r => panic!("a changed id in ffn_moe_topk-1: {r:?}"),
    }
    // The rows beside the corrupted ones still read.
    tap_values(&man, t("attn_norm"), Some(2), 0, 31)?;
    tap_ids(&man, t("ffn_moe_topk"), Some(2), 0, 31)?;
    Ok(())
}

/// The dumped sets are the table's: every set of the family in place on the box opens through the family's check, every row of each
/// is a tap of the table at the layer and occurrence the table gives (the shapes proven by [`tap_row`]) and no row is left over but
/// the head's `result_output`, one row of the whole vocabulary. A set that is not in place is named and left out, as the walk of
/// every family's sets does (`just dump-ref-ergo` writes it). Run on the box after the dump:
/// `bash tools/gate.sh --release -p bloomery-refset --lib -- --ignored hw_the_dumped_sets_hold_the_tap_table --nocapture`.
#[test]
#[ignore = "hw: the dumped sets under BLOOMERY_DATA on the box"]
fn hw_the_dumped_sets_hold_the_tap_table() -> Result<(), RefError> {
    let mut in_place = 0;
    for set in SETS {
        let name = set.strip_prefix("ref_ergo_").expect("a set of the family");
        let dir = crate::data_dir().join(set);
        if !dir.join("MANIFEST.tsv").exists() {
            println!(
                "hw_ergo_taps: {set}: absent from {} (just dump-ref-ergo writes it)",
                dir.display()
            );
            continue;
        }
        in_place += 1;
        let tokens = ids_of(name).len() as u64;
        let man = RefManifest::open(&dir, &LCPP)?;
        let mut seen = 0;
        for tap in taps_of(set) {
            let layers: Vec<Option<u32>> = if tap.on_layer(None) {
                vec![None]
            } else {
                (0..LAYERS)
                    .filter(|&l| tap.on_layer(Some(l)))
                    .map(Some)
                    .collect()
            };
            for il in layers {
                for (occ, rows) in tap.occurrences(il, tokens).into_iter().enumerate() {
                    tap_row(&man, tap, il, occ as u32, rows)?;
                    seen += 1;
                }
            }
        }
        let extra = man
            .tensors
            .iter()
            .filter(|r| r.name != "result_output")
            .count();
        println!(
            "hw_ergo_taps: {set}: {tokens} ids, {seen} rows the table lists, {} rows in the set",
            man.tensors.len()
        );
        assert_eq!(
            extra, seen,
            "{set}: rows the table does not list (or lists and the set lacks)"
        );
        let out = man.tensor("result_output", 0)?;
        out.expect("result_output", "f32", [262_144, 1, 1, 1], "in")?;
    }
    println!("hw_ergo_taps: {in_place} of {} sets in place", SETS.len());
    Ok(())
}

/// The names the tests above rely on exist in the table.
#[test]
fn the_table_has_the_plans_taps() {
    let t: &[Tap] = TAPS;
    for name in [
        "Qcur_normed",
        "Kcur_normed",
        "Qcur",
        "Kcur",
        "Vcur",
        "attn_post_norm",
        "ffn_inp",
        "ffn_moe_out",
        "ffn_shexp_out",
        "ffn_out",
        "ffn_post_norm",
        "l_out",
    ] {
        assert!(
            t.iter().any(|x| x.name == name),
            "the plan's tap {name} is not in the table"
        );
    }
    assert!(
        t.iter().all(|x| (4..=7).contains(&x.round)),
        "every tap names its later round"
    );
}

/// An integer tap is not read as values and an f32 tap is not read as ids: either call is refused by the node's name, so a reader
/// cannot take the router's ids through the float path (exact only up to 2^24) or a value row through the id twin.
#[test]
fn a_tap_is_read_by_its_own_type() -> Result<(), RefError> {
    let s = Synth::new("types", A, 31);
    let man = s.manifest()?;
    let topk = tap_named("ffn_moe_topk").expect("topk");
    let norm = tap_named("attn_norm").expect("attn_norm");
    match tap_values(&man, topk, Some(1), 0, 31) {
        Err(e @ RefError::Malformed { .. }) => {
            assert!(e.to_string().contains("read with tap_ids"), "{e}")
        }
        r => panic!("ids as values: {:?}", r.map(|v| v.len())),
    }
    match tap_ids(&man, norm, Some(1), 0, 31) {
        Err(e @ RefError::Malformed { .. }) => {
            assert!(e.to_string().contains("read with tap_values"), "{e}")
        }
        r => panic!("values as ids: {r:?}"),
    }
    Ok(())
}
