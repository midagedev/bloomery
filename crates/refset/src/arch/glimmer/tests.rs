use super::{
    A, ARCH, B, BOS, C, D, HIDDEN, LCPP, LCPP_BUILD, MODEL, PROMPTS, SETS, VOCAB, check_inputs,
    ids_of,
};
use crate::RefError;
use crate::arch::node_dump_contract::{self as contract, Row};
use crate::ik::RefManifest;

/// The family's row: Meta's Q4_K file, the pinned build, this architecture; the sets it must refuse are another quant of the same
/// checkpoint (the same vocabulary and architecture, so only the `# model` line tells it apart), the NVFP4 folder, the same file
/// name in another directory, and builds of another commit or library.
const ROW: Row = Row {
    family: &LCPP,
    model: MODEL,
    build: LCPP_BUILD,
    arch: ARCH,
    other_files: &[
        "/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT8-Q8_0.gguf",
        "/models/Muse-Glimmer-1.5-30B-NVFP4",
        "/models/elsewhere/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
    ],
    other_builds: &[
        "e922afc6e",
        "ba3c05f71+libllama-5532f1522b94",
        "e922afc6e+libllama-d77207daa41e",
    ],
    other_arches: &["muse_glimmer", "muse-spark"],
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

/// The architecture's node dumps are mainline's, ahead of the NVFP4 oracles, which carry the same tap names but are no llama.cpp
/// build.
#[test]
fn the_node_dumps_are_mainlines_and_the_nvfp4_families_follow() {
    assert_eq!(
        crate::arch::node_dumps(ARCH).map(|f| f.name),
        Some("lcpp-glimmer")
    );
    let names: Vec<&str> = super::FAMILIES.iter().map(|f| f.name).collect();
    assert_eq!(
        names,
        ["lcpp-glimmer", "hf-glimmer-nvfp4", "fx-hf-glimmer-nvfp4"]
    );
}

/// The node names of one layer of set a, by layer type, written out here as the graph's `cb()` calls state them (the table in
/// [`super::check_inputs`] is checked against this list, not copied from it).
const SLIDING_NODES: [&str; 16] = [
    "attn_norm",
    "Qcur_normed",
    "Qcur_rope",
    "Kcur_normed",
    "Kcur_rope",
    "attn_out",
    "attn_gate_proj",
    "attn_gate_sig",
    "attn_gated",
    "attn_o_proj",
    "attn_post_norm",
    "ffn_inp",
    "ffn_norm",
    "ffn_out",
    "ffn_post_norm",
    "l_out",
];

/// The ids of `tools/ref/data/glimmer/<file>`, read from the tree: the readers' pins are held to the files by reading them here
/// by name, not by the constants the readers hold.
pub(super) fn data_ids(file: &str) -> Vec<u32> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/ref/data/glimmer")
        .join(file);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .split_whitespace()
        .map(|id| id.parse().unwrap_or_else(|e| panic!("{file}: {id:?}: {e}")))
        .collect()
}

/// The ids' line of a manifest.
pub(super) fn tokens_line(ids: &[u32]) -> String {
    format!(
        "# tokens\t{}",
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    )
}

/// The rows of the manifest the dumper writes for `set`, in the expected form.
fn lines(set: &str) -> Vec<String> {
    let ids = match set {
        A => 16,
        B => 11,
        C => 14,
        D => 2200,
        _ => panic!("{set}"),
    };
    let step = set == D;
    let rows: u64 = if step { 1 } else { ids };
    let mut out = vec![
        "# glimmer-dump".to_string(),
        format!("# model\t{MODEL}"),
        format!("# build\t{LCPP_BUILD}"),
        format!("# arch\t{ARCH}"),
        tokens_line(&data_ids(&format!("{}.ids", &set["ref_glimmer_".len()..]))),
    ];
    if step {
        out.push(format!("# prefill\t{}", ids - 1));
        out.push(format!("# decode_pos\t{}", ids - 1));
    }
    out.push("# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tcontig\tlogical\tsrc0\tsrc1".to_string());
    let mut row = |name: String, ne: [u64; 4], op: &str| {
        out.push(format!(
            "tensor\t{name}\t0\tf32\t{}\t{}\t{}\t{}\t4\t0\t{op}\t1\t0\t-\t-",
            ne[0], ne[1], ne[2], ne[3]
        ));
    };
    if set == A {
        row("embd_norm".into(), [HIDDEN, rows, 1, 1], "RMS_NORM");
    }
    for l in 0..52u64 {
        let full = l % 4 == 3;
        let after = if l == 51 { 1 } else { rows };
        for node in SLIDING_NODES {
            let (ne0, heads, op): (u64, u64, &str) = match node {
                "attn_norm" | "ffn_norm" | "attn_post_norm" | "ffn_post_norm" => (HIDDEN, 1, "MUL"),
                "Qcur_normed" => (128, 32, "MUL"),
                "Qcur_rope" => (128, 32, if full { "MUL" } else { "ROPE" }),
                "Kcur_normed" => (128, 2, "MUL"),
                "Kcur_rope" => (128, 2, if full { "MUL" } else { "ROPE" }),
                "attn_out" => (4096, 1, "RESHAPE"),
                "attn_gate_proj" => (4096, 1, "MUL_MAT"),
                "attn_gate_sig" => (4096, 1, "SIGMOID"),
                "attn_gated" => (4096, 1, "MUL"),
                "attn_o_proj" | "ffn_out" => (HIDDEN, 1, "MUL_MAT"),
                "ffn_inp" | "l_out" => (HIDDEN, 1, "ADD"),
                _ => unreachable!(),
            };
            let listed = set == A || node == "l_out" || (step && node == "attn_out");
            if !listed || (full && (node == "Qcur_normed" || node == "Kcur_normed")) {
                continue;
            }
            let r = if matches!(
                node,
                "attn_norm"
                    | "Qcur_normed"
                    | "Qcur_rope"
                    | "Kcur_normed"
                    | "Kcur_rope"
                    | "attn_out"
            ) {
                rows
            } else {
                after
            };
            let ne = if heads > 1 {
                [ne0, heads, r, 1]
            } else {
                [ne0, r, 1, 1]
            };
            row(format!("{node}-{l}"), ne, op);
        }
    }
    if set == A {
        row("result_norm".into(), [HIDDEN, 1, 1, 1], "MUL");
    }
    row("result_output".into(), [VOCAB, 1, 1, 1], "SCALE");
    out
}

/// `lines` and their trailer as the MANIFEST.tsv of `dir`, made if it is not there.
fn write_at(dir: &std::path::Path, lines: &[String]) -> Result<(), RefError> {
    std::fs::create_dir_all(dir).map_err(|e| RefError::missing(dir, e.to_string()))?;
    let n = lines.iter().filter(|l| l.starts_with("tensor\t")).count();
    let path = dir.join("MANIFEST.tsv");
    std::fs::write(&path, format!("{}\n# complete\t{n}\t0\n", lines.join("\n")))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    Ok(())
}

/// A manifest of `lines` and its trailer, in a directory of its own.
fn manifest(tag: &str, lines: &[String]) -> Result<(std::path::PathBuf, RefManifest), RefError> {
    let dir = std::env::temp_dir().join(format!(
        "bloomery-refset-glimmer-lcpp-{tag}-{}",
        std::process::id()
    ));
    write_at(&dir, lines)?;
    let man = RefManifest::read(&dir)?;
    Ok((dir, man))
}

/// Each prompt's reader holds the file its set is named after: the text the reader includes is the file of the tree of that name
/// (read here by name, not through the reader's constant), of the prompt's length and opening with the BOS.
#[test]
fn each_prompts_pinned_ids_are_its_file_in_the_tree() {
    let mut held = Vec::new();
    for (set, name, text) in PROMPTS {
        let file = data_ids(name);
        assert_eq!(
            ids_of(text),
            file,
            "{set}: the reader holds other ids than {name}"
        );
        assert_eq!(set, format!("ref_glimmer_{}", &name[..1]), "{name}");
        assert_eq!(file[0], BOS, "{name} opens with the BOS");
        held.push(file.len());
    }
    assert_eq!(held, [16, 11, 14, 2200]);
}

/// The family's check reads a set it can name by its content: a set under its name passes, and the same set with one id moved is
/// refused by `Family::check_set` naming the position; a copy under another name is read by its identity only.
#[test]
fn the_family_check_reads_a_set_by_the_name_of_its_directory() -> Result<(), RefError> {
    let root = std::env::temp_dir().join(format!(
        "bloomery-refset-glimmer-lcpp-named-{}",
        std::process::id()
    ));
    let named = root.join(B);
    write_at(&named, &lines(B))?;
    let p = LCPP.check_set(&named)?;
    assert_eq!(p.dumped_from, MODEL);
    let mut ids = data_ids("b.ids");
    ids[5] += 1;
    let mut text = lines(B);
    let at = text
        .iter()
        .position(|l| l.starts_with("# tokens\t"))
        .expect("a tokens line");
    text[at] = tokens_line(&ids);
    write_at(&named, &text)?;
    let err = LCPP.check_set(&named).expect_err("a moved id");
    assert!(
        err.to_string().contains(B) && err.to_string().contains("position 5"),
        "{err}"
    );
    let elsewhere = root.join("elsewhere");
    write_at(&elsewhere, &text)?;
    LCPP.check_set(&elsewhere)?;
    std::fs::remove_dir_all(&root).map_err(|e| RefError::missing(&root, e.to_string()))
}

/// Each of the four prompts' sets passes in its expected form, with 809, 53, 53 and 105 tensor rows.
#[test]
fn every_prompts_set_is_taken_in_its_expected_form() -> Result<(), RefError> {
    for (set, rows) in SETS.iter().zip([809, 53, 53, 105]) {
        let text = lines(set);
        assert_eq!(
            text.iter().filter(|l| l.starts_with("tensor\t")).count(),
            rows,
            "{set}"
        );
        let (dir, man) = manifest("ok", &text)?;
        check_inputs(&man, set)?;
        std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))?;
    }
    Ok(())
}

/// Each of these is a graph or a run the sets must not be of; each is refused naming the set and the row or line.
#[test]
fn a_set_that_is_not_the_prompts_whole_dump_is_refused() -> Result<(), RefError> {
    let tensor = |name: &str, ne: [u64; 4], op: &str| {
        format!(
            "tensor\t{name}\t0\tf32\t{}\t{}\t{}\t{}\t4\t0\t{op}\t1\t0\t-\t-",
            ne[0], ne[1], ne[2], ne[3]
        )
    };
    // the prompt's length and its BOS, one id of the middle another: no set of the prompt the frozen oracles were given
    let moved = {
        let mut ids = data_ids("b.ids");
        ids[5] += 1;
        tokens_line(&ids)
    };
    let cases: [(&str, &str, String, &str); 11] = [
        // a full layer that ropes: Qcur_rope is a ROPE there, where the graph has none
        (
            A,
            "tensor\tQcur_rope-3\t",
            tensor("Qcur_rope-3", [128, 32, 16, 1], "ROPE"),
            "Qcur_rope-3",
        ),
        // a sliding layer that ropes nothing
        (
            A,
            "tensor\tKcur_rope-0\t",
            tensor("Kcur_rope-0", [128, 2, 16, 1], "MUL"),
            "Kcur_rope-0",
        ),
        // the last layer keeps every row after its attention output
        (
            B,
            "tensor\tl_out-51\t",
            tensor("l_out-51", [HIDDEN, 11, 1, 1], "ADD"),
            "l_out-51",
        ),
        (
            A,
            "tensor\tattn_o_proj-51\t",
            tensor("attn_o_proj-51", [HIDDEN, 16, 1, 1], "MUL_MAT"),
            "attn_o_proj-51",
        ),
        // the logits are the last row only
        (
            C,
            "tensor\tresult_output\t",
            tensor("result_output", [VOCAB, 14, 1, 1], "SCALE"),
            "result_output",
        ),
        // a tap dropped
        (
            A,
            "tensor\tattn_post_norm-5\t",
            String::new(),
            "attn_post_norm-5",
        ),
        // the prompt's ids
        (B, "# tokens\t", "# tokens\t200000,1,2".into(), "tokens"),
        (B, "# tokens\t", moved, "position 5"),
        (
            C,
            "# tokens\t",
            tokens_line(&data_ids("c.ids")[..13]),
            "one is the other's prefix",
        ),
        (
            D,
            "# decode_pos\t",
            "# decode_pos\t2198".into(),
            "does not follow",
        ),
        (
            D,
            "# prefill\t",
            "# prefill\t2198".into(),
            "does not follow",
        ),
    ];
    for (set, from, to, expect) in cases {
        let mut text = lines(set);
        let at = text
            .iter()
            .position(|l| l.starts_with(from))
            .unwrap_or_else(|| panic!("no line {from:?}"));
        if to.is_empty() {
            text.remove(at);
        } else {
            text[at] = to;
        }
        let (dir, man) = manifest("bad", &text)?;
        let err = check_inputs(&man, set).expect_err(expect);
        let msg = err.to_string();
        assert!(
            msg.contains(set) && msg.contains(expect),
            "{set} with {from:?} changed: {msg}"
        );
        std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))?;
    }
    let mut text = lines(B);
    text.push(tensor("attn_out-0", [4096, 11, 1, 1], "RESHAPE"));
    let (dir, man) = manifest("extra", &text)?;
    let err = check_inputs(&man, B).expect_err("a tap beyond the set's list");
    assert!(err.to_string().contains("tensor rows"), "{err}");
    let err = check_inputs(&man, "ref_glimmer_z").expect_err("an unknown set");
    assert!(err.to_string().contains("unknown"), "{err}");
    std::fs::remove_dir_all(&dir).map_err(|e| RefError::missing(&dir, e.to_string()))
}

/// The sets in place on the box are each the whole dump their family's reader states: the family's identity (file, build,
/// trailer) and the prompt's or sequence's rows. Run by hand after a dump: `cargo test -p bloomery-refset hw_every_dumped_set --
/// --ignored --nocapture`.
#[test]
#[ignore = "hw: needs the Glimmer reference sets in $BLOOMERY_DATA on the box"]
fn hw_every_dumped_set_is_its_prompts_whole_dump() -> Result<(), RefError> {
    let root = crate::data_dir();
    let mut checked = 0;
    for &set in SETS {
        let man = RefManifest::open(&root.join(set), &LCPP)?;
        check_inputs(&man, set)?;
        checked += 1;
    }
    for family in [&super::nvfp4::HF, &super::nvfp4::FX] {
        for &set in family.sets {
            let man = RefManifest::open(&root.join(set), family)?;
            super::nvfp4::check_inputs(&man, set)?;
            checked += 1;
        }
    }
    println!("hw_glimmer: {checked} sets in place, each its prompt's whole dump");
    assert_eq!(checked, SETS.len() + 2 * super::nvfp4::SETS.len());
    Ok(())
}
