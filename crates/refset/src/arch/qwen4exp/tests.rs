use super::{ARCH, IK, IK_BUILD, MODEL};
use crate::RefError;
use crate::arch::node_dump_contract::{self as contract, Row};
use std::path::Path;

/// Qwen3.8's row: the UD-Q4_K_XL file, the pinned ik build, this architecture; the sets it must refuse are the Qwen3.6 file's (the
/// same dumper, build and ids), the MTP file's beside the split set, the same shard name in another directory, another commit, the
/// pin's `-dirty` tree, and qwen35moe (whose sets share the dumper, the ik build and the batch ids, so only this line and the model
/// tell them apart) and deepseek41.
const ROW: Row = Row {
    family: &IK,
    model: MODEL,
    build: IK_BUILD,
    arch: ARCH,
    other_files: &[
        "/models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf",
        "/data/models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf",
        "/models/elsewhere/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
    ],
    other_builds: &["c10fbbcc", "db517b69-dirty"],
    other_arches: &["qwen35moe", "deepseek41"],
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
    assert_eq!(IK.name, "ik-qwen4exp");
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

/// An MTP set's manifest at `dir` stating `model`, `draft` (no line when
/// `None`) and `build`, one block, and its trailer.
fn write_mtp(dir: &Path, model: &str, draft: Option<&str>, build: &str) {
    let mut lines = vec![
        "# dump_mtp — ik_llama.cpp MTP (NextN) draft tensors, raw f32, little-endian".to_string(),
        format!("# model\t{model}"),
    ];
    lines.extend(draft.map(|d| format!("# draft_model\t{d}")));
    lines.extend([
        format!("# build\t{build}"),
        format!("# arch\t{ARCH}"),
        "# kind\tname\toccurrence\ttype\tne0\tne1\tne2\tne3\tbytes\tsum\top\tblock\trow\taccepted\tgraph"
            .to_string(),
        "# draft\tblock\trow\ttoken".to_string(),
        "# verify\tblock\tpos\tid_last\tcarry\tdrafted\taccepted\ttarget".to_string(),
        "tensor\tmtp_eh_proj-48\t0\tf32\t2560\t4\t1\t1\t40960\t0\tMUL_MAT\t0\t-\t0\tupdate"
            .to_string(),
        "draft\t0\t0\t15".to_string(),
        "verify\t0\t64\t4\t0\t1\t1\t4,15,99".to_string(),
        "# complete\t1\t0".to_string(),
    ]);
    let path = dir.join("MANIFEST.tsv");
    std::fs::write(&path, format!("{}\n", lines.join("\n")))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// The MTP family is its own row beside the node dumps', which stay the
/// architecture's node-dump family. A set of the target, the shared draft
/// and the MTP build passes and states both files; one naming the node
/// dumps' build is foreign.
#[test]
fn the_mtp_family_takes_its_files_and_the_mtp_build() -> Result<(), RefError> {
    use super::mtp::{DRAFT, MTP, MTP_BUILD, MTP_SET};
    assert!(std::ptr::eq(
        crate::arch::node_dumps(ARCH).unwrap_or(&MTP),
        &IK
    ));
    assert!(std::ptr::eq(
        crate::arch::named("mtp-qwen4exp").unwrap_or(&IK),
        &MTP
    ));
    assert_eq!(MTP.path(MTP_SET), crate::data_dir().join(MTP_SET));
    let dir = contract::set_dir(&ROW, "mtp")?;
    write_mtp(&dir, MODEL, Some(DRAFT), MTP_BUILD);
    let p = MTP.check_set(&dir)?;
    assert_eq!(
        (
            p.dumped_from.as_str(),
            p.draft.as_deref(),
            p.build.as_deref()
        ),
        (MODEL, Some(DRAFT), Some(MTP_BUILD))
    );
    write_mtp(&dir, MODEL, Some(DRAFT), IK_BUILD);
    match MTP.check_set(&dir) {
        Err(RefError::Foreign {
            field: "build",
            family: "mtp-qwen4exp",
            got,
            want,
            ..
        }) if got == IK_BUILD && want == MTP_BUILD => {}
        r => panic!("an MTP set of the node dumps' build: {r:?}"),
    }
    contract::remove(&dir)
}

/// The draft file is part of the set's identity: a set that states none, or
/// another draft file (the draft that carries its own matrices), is stale,
/// naming what it states and the file the tree runs.
#[test]
fn the_mtp_family_refuses_a_set_of_another_draft() -> Result<(), RefError> {
    use super::mtp::{DRAFT, MTP, MTP_BUILD};
    let dir = contract::set_dir(&ROW, "mtp-draft")?;
    for draft in [
        None,
        Some("/data/models/Qwen3.8-Flash-Next/mtp-Qwen3.8-Flash-Next-Q8_0.gguf"),
    ] {
        write_mtp(&dir, MODEL, draft, MTP_BUILD);
        match MTP.check_set(&dir) {
            Err(RefError::Stale {
                dumped_from, runs, ..
            }) if runs == DRAFT
                && draft.is_none_or(|d| d == dumped_from)
                && (draft.is_some() || dumped_from.contains("# draft_model")) => {}
            r => panic!("a set of draft {draft:?}: {r:?}"),
        }
    }
    contract::remove(&dir)
}

/// Every real set has its mirror: the set of the fixture family of its kind under the `fx_` name;
/// a name that is no real qwen4exp set has none.
#[test]
fn every_set_has_its_fixture_mirror() {
    use super::fixture::{self, mirror};
    use super::mtp::MTP;
    let real = IK.sets.iter().map(|s| (*s, &fixture::IK));
    for (set, family) in real.chain(MTP.sets.iter().map(|s| (*s, &fixture::MTP))) {
        let (fx, of) = mirror(set).unwrap_or_else(|| panic!("{set}: no mirror"));
        let want = match set.rsplit_once('/') {
            Some((dir, name)) => format!("{dir}/fx_{name}"),
            None => format!("fx_{set}"),
        };
        assert_eq!((fx, of.name), (want.as_str(), family.name), "{set}");
        assert!(
            of.sets.contains(&fx),
            "{set}: {fx} is no set of {}",
            of.name
        );
    }
    assert!(mirror(fixture::BATCH).is_none());
}
