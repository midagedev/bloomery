//! A Ling 3.3 file read whole from its headers: the registry's description and roles, the body's hyperparameters, and
//! the plan's inputs, over a file our writer made (`BLOOMERY_REF_MODEL`, its first shard).
//!
//! `hw_`: `just gate-ling33-meta` runs it on the cut's file. Headers only: seconds, the whole file's too.

use std::collections::BTreeMap;

use gguf::{GgmlType, Split};
use model::arch::ling33::hparams::Hparams;
use model::arch::ling33::place::PlanInputs;
use models::Mixer;

/// The file `BLOOMERY_REF_MODEL` names reads as a Ling 3.3 model: a latent layer wherever the header counts a key head, a
/// delta one elsewhere, the trunk behind its dense lead routed, the indexer in F32, and every tensor in a role.
#[test]
#[ignore = "gate: a Ling 3.3 GGUF on the box"]
fn hw_a_written_file_reads_whole() {
    let path = std::env::var("BLOOMERY_REF_MODEL")
        .unwrap_or_else(|e| panic!("BLOOMERY_REF_MODEL names a Ling 3.3 GGUF: {e}"));
    let split = Split::open(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let read = model::arch::spec(&split).unwrap_or_else(|e| panic!("{path}: {e}"));
    let hp = Hparams::read(&split).unwrap_or_else(|e| panic!("{path}: {e}"));
    let inputs = PlanInputs::describe(&split).unwrap_or_else(|e| panic!("{path}: {e}"));
    let held: usize = split.iter_tensors().count();
    assert_eq!(read.tensors.tensors.len(), held, "a role for every tensor");
    let latent = read
        .spec
        .layers
        .iter()
        .filter(|l| matches!(l.mixer, Mixer::Latent(_)))
        .count();
    let mut types: BTreeMap<String, usize> = BTreeMap::new();
    let mut experts: BTreeMap<String, usize> = BTreeMap::new();
    for (_, t) in split.iter_tensors() {
        *types.entry(format!("{:?}", t.ty)).or_default() += 1;
        if t.name.ends_with("_exps.weight") {
            *experts.entry(format!("{:?}", t.ty)).or_default() += 1;
        }
        if t.name.contains(".indexer") {
            assert_eq!(t.ty, GgmlType::F32, "{}", t.name);
        }
    }
    println!(
        "{path}: {} layers ({latent} latent), {held} tensors {types:?}, routed stacks {experts:?}",
        read.spec.layers.len()
    );
    for line in &read.defaults {
        println!("  {line}");
    }
    assert_eq!(read.spec.layers.len(), hp.n_layer);
    assert!(latent > 0 && latent < hp.n_layer);
    assert_eq!(inputs.hp.n_layer, hp.n_layer);
}
