use super::{ARCH, HF_MAP_HARNESS, IK, IK_BUILD, IK_DSA, MODEL, MTP, MTP_BUILD, MTP_SET};
use crate::RefError;
use crate::arch::node_dump_contract::{self as contract, Row};
use std::path::Path;

/// GLM-5.3-Flash's row: the UD-Q4_K_XL file, the pinned ik build, this architecture; the sets it must refuse are another
/// quantization's first shard beside it, the same shard name in another directory, another commit, the pin's `-dirty` tree, and the
/// V4.1 port's architecture, which shares the dumper and the ik build.
const ROW: Row = Row {
    family: &IK,
    model: MODEL,
    build: IK_BUILD,
    arch: ARCH,
    other_files: &[
        "/models/GLM-5.3-Flash-Q4_K_M/GLM-5.3-Flash-Q4_K_M-00001-of-00006.gguf",
        "/models/elsewhere/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf",
    ],
    other_builds: &["49ef19d0", "db517b69-dirty"],
    other_arches: &["deepseek41"],
};

#[test]
fn the_family_takes_a_set_of_its_file_build_and_arch() -> Result<(), RefError> {
    contract::takes_a_set_of_its_file_build_and_arch(&ROW)
}

#[test]
fn the_family_refuses_a_set_of_another_file() -> Result<(), RefError> {
    contract::refuses_a_set_of_another_file(&ROW)
}

/// The refusal names this family.
#[test]
fn the_family_refuses_a_set_of_another_build() -> Result<(), RefError> {
    assert_eq!(IK.name, "ik-glm5next");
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

/// The MTP family is its own row: its set is dumped from the file the node
/// dumps are, by the MTP tree and not the node dumps' build, and adding it
/// leaves the architecture's node-dump family the node dumps'. A set of the
/// file and the MTP build passes; one naming the node dumps' build, whose
/// tree has no MTP graph, is foreign.
#[test]
fn the_mtp_family_takes_its_file_and_the_mtp_build() -> Result<(), RefError> {
    assert!(std::ptr::eq(
        crate::arch::node_dumps(ARCH).unwrap_or(&MTP),
        &IK
    ));
    assert!(std::ptr::eq(
        crate::arch::named("mtp-glm5next").unwrap_or(&IK),
        &MTP
    ));
    assert_eq!(MTP.path(MTP_SET), crate::data_dir().join(MTP_SET));
    let dir = contract::set_dir(&ROW, "mtp")?;
    let write = |build: &str| {
        let lines = [
            "# dump_mtp — ik_llama.cpp MTP (NextN) draft tensors, raw f32, little-endian".to_string(),
            format!("# model\t{MODEL}"),
            format!("# build\t{build}"),
            format!("# arch\t{ARCH}"),
            "# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tblock\trow\taccepted\tgraph"
                .to_string(),
            "# draft\tblock\trow\ttoken".to_string(),
            "# verify\tblock\tpos\tid_last\tcarry\tdrafted\taccepted\ttarget".to_string(),
            "tensor\tmtp_fused-45\t0\tf32\t4096\t1\t1\t1\t16384\t0\tMUL_MAT\t0\t-\t0\tupdate"
                .to_string(),
            "draft\t0\t0\t15".to_string(),
            "verify\t0\t64\t4\t0\t1\t1\t4,15,99".to_string(),
            "# complete\t1\t0".to_string(),
        ];
        let path = dir.join("MANIFEST.tsv");
        std::fs::write(&path, format!("{}\n", lines.join("\n")))
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    };
    write(MTP_BUILD);
    let p = MTP.check_set(&dir)?;
    assert_eq!(
        (p.dumped_from.as_str(), p.build.as_deref()),
        (MODEL, Some(MTP_BUILD))
    );
    write(IK_BUILD);
    match MTP.check_set(&dir) {
        Err(RefError::Foreign {
            field: "build",
            family: "mtp-glm5next",
            got,
            want,
            ..
        }) if got == IK_BUILD && want == MTP_BUILD => {}
        r => panic!("an MTP set of the node dumps' build: {r:?}"),
    }
    contract::remove(&dir)
}

/// The `--dsa` family takes a complete set of the same file, build and
/// architecture, and the architecture's node-dump family stays [`IK`]: the
/// shared readers that open "the" node dumps of glm5next open that one.
#[test]
fn the_dsa_family_takes_a_set_and_the_node_dumps_stay_ik() -> Result<(), RefError> {
    contract::takes_a_set_of_its_file_build_and_arch(&Row {
        family: &IK_DSA,
        ..ROW
    })?;
    assert_eq!(crate::arch::node_dumps(ARCH).map(|f| f.name), Some(IK.name));
    Ok(())
}

/// The map oracle's writer pin is the source in the tree: an edit of the writer without a new set
/// and a new pin is red.
#[test]
fn the_map_writer_pin_is_the_source_in_the_tree() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ref/glm5next-hf-map.py");
    let source = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(
        crate::md5::hex_of(&source),
        HF_MAP_HARNESS,
        "tools/ref/glm5next-hf-map.py changed: write the set again (just dump-ref-glm5next-hf-map) and pin the new md5"
    );
}
