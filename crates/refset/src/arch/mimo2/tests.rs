use super::{ARCH, IK, IK_BUILD, MODEL};
use crate::RefError;
use crate::arch::node_dump_contract::{self as contract, Row};

/// MiMo's row: the MOPD file, the pinned ik build, this architecture; the sets it must refuse are the RL checkpoint's first shard
/// (the same architecture, dumper and tokenizer as MOPD's, so only the `# model` line and the checkpoint tell them apart), the MTP
/// file beside the split set, the same shard name in another directory, the ik build of the other families, the pin's `-dirty`
/// tree, and qwen4exp (whose sets share the dumper) and deepseek41.
const ROW: Row = Row {
    family: &IK,
    model: MODEL,
    build: IK_BUILD,
    arch: ARCH,
    other_files: &[
        "/models/MiMo-V2.6-Flash-RL/MiMo-V2.6-Flash-RL-MXFP4-00001-of-00002.gguf",
        "/data/moved/models/MiMo-V2.6-Flash-MOPD/mtp-MiMo-V2.6-Flash-MOPD-Q8_0.gguf",
        "/models/elsewhere/MiMo-V2.6-Flash-MOPD-MXFP4-00001-of-00002.gguf",
    ],
    other_builds: &["db517b69", "fd0c6abd-dirty"],
    other_arches: &["qwen4exp", "deepseek41"],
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
    assert_eq!(IK.name, "ik-mimo2");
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
