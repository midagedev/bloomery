use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use gguf::write::Layout;
use hf::modelopt::normalize;
use hf::quant_config::{Format, Placed, Plan};
use model::arch::mistral5::hparams::Hparams;
use model::part::{Source as _, Take};
use safetensors::{Dtype, Folder};

use super::*;
use crate::folder::{self, Keep, Make, Planning};
use crate::part::{Checkpoint as Source, Made};
use crate::test_support::{fixture, json, temp_dir};

/// The released folder's tensor count and bytes: 4 consolidated shards, read off their headers.
const TENSORS: usize = 60_861;
const FOLDER_BYTES: u64 = 63_283_851_710;
/// The vision tower, its patch merger and adapter: 276 tensors.
const VISION_TENSORS: usize = 276;
const VISION_BYTES: u64 = 3_339_231_232;
/// The header's bytes by type with no Q8_0 rewrite, derived from the table by
/// `mistral5-header-bytes.py` (the script holds the rules, no map code): 58 expert stacks at
/// 17 bytes a 32 values, 1,305,477,120 scaled and 1,972,371,456 fitted values at 33 bytes a 32,
/// the BF16 tensors the map keeps as stored, and the F32 vectors. [derived]
const MXFP4_BYTES: u64 = 49_627_004_928;
// PIN(2026-12-22): the delta-product mixers' seven matrices (1,972,371,456 values) are fitted to
// MXFP8, 33 bytes a 32 values for 64: MXFP8 was 1,346,273,280 and BF16 7,538,171,904 with their
// words stored, which `STORED_*` hold for the map that keeps them.
const MXFP8_BYTES: u64 = 3_380_281_344;
const BF16_BYTES: u64 = 3_593_428_992;
/// The scaled, the fitted and the output projection's 805,306,368 values at 25 bytes a 32, for a
/// load whose card reads six-bit words; the BF16 bytes are the ones above less the projection's.
/// [derived]
const SIX_MXFP6_BYTES: u64 = 3_189_964_800;
const SIX_BF16_BYTES: u64 = 1_982_816_256;
const STORED_MXFP8_BYTES: u64 = 1_346_273_280;
const STORED_BF16_BYTES: u64 = 7_538_171_904;
const F32_BYTES: u64 = 10_550_140;

type Entries = Vec<(String, Dtype, Vec<usize>)>;

/// The committed names of the released folder, experts written as a range `0..512`.
fn released() -> Entries {
    names_of("mistral5-names.tsv")
}

/// The names of the folder the fixture `file` lists.
fn names_of(file: &str) -> Entries {
    let tsv = String::from_utf8(fixture(file)).unwrap();
    let mut out = Vec::new();
    for line in tsv.lines() {
        let mut f = line.split('\t');
        let (name, dtype, shape) = (f.next().unwrap(), f.next().unwrap(), f.next().unwrap());
        let dtype = Dtype::of(dtype).unwrap_or_else(|| panic!("{name}: dtype {dtype}"));
        let shape: Vec<usize> = shape.split(',').map(|d| d.parse().unwrap()).collect();
        // `layers.5.experts.0..512.w1.weight`: one tensor an expert.
        match name.find("..") {
            Some(dots) => {
                let head = &name[..dots];
                let start = head.rfind('.').map_or(0, |d| d + 1);
                let tail = &name[dots + 2..];
                let end = tail.find('.').unwrap();
                let lo: usize = head[start..].parse().unwrap();
                let hi: usize = tail[..end].parse().unwrap();
                for id in lo..hi {
                    out.push((
                        format!("{}{id}{}", &head[..start], &tail[end..]),
                        dtype,
                        shape.clone(),
                    ));
                }
            }
            None => out.push((name.to_string(), dtype, shape)),
        }
    }
    out
}

fn bytes_of(dtype: Dtype, shape: &[usize]) -> u64 {
    let size = match dtype {
        Dtype::Bf16 => 2,
        Dtype::F32 => 4,
        Dtype::U8 => 1,
        other => panic!("{other:?}: a dtype the released folder does not hold"),
    };
    shape.iter().map(|&d| d as u64).product::<u64>() * size
}

fn params() -> Json {
    from_params(json("mistral5-params.json")).unwrap()
}

fn checkpoint() -> Checkpoint {
    Checkpoint::parse(&params()).unwrap()
}

fn plan(entries: &Entries) -> Result<Planning<super::Step>, folder::Error> {
    let ck = checkpoint();
    let config = ck.quant_config(Path::new("")).unwrap();
    folder::plan_tensors(&ck, &config, entries, false, Keep::InPlace)
}

/// A refusal of the plan of the released names with `edit` applied, as text.
fn refused(edit: impl FnOnce(&mut Entries)) -> String {
    let mut entries = released();
    edit(&mut entries);
    match plan(&entries) {
        Ok(_) => panic!("the plan was not refused"),
        Err(e) => e.to_string(),
    }
}

/// A refusal of `params.json` with `edit` applied, as text.
fn params_refused(edit: impl FnOnce(&mut Json)) -> String {
    let mut p = json("mistral5-params.json");
    edit(&mut p);
    match from_params(p).and_then(|c| Checkpoint::parse(&c).map(|_| ())) {
        Ok(()) => panic!("the params were not refused"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn the_fixture_is_the_released_folder() {
    let entries = released();
    assert_eq!(entries.len(), TENSORS);
    let total: u64 = entries.iter().map(|(_, d, s)| bytes_of(*d, s)).sum();
    assert_eq!(total, FOLDER_BYTES);
    let vision: Vec<_> = entries
        .iter()
        .filter(|(n, ..)| skip_reason(n).is_some())
        .collect();
    assert_eq!(vision.len(), VISION_TENSORS);
    assert_eq!(
        vision.iter().map(|(_, d, s)| bytes_of(*d, s)).sum::<u64>(),
        VISION_BYTES
    );
}

/// Every one of the 60,861 names is read or skipped with a reason, and each folder byte is
/// accounted once: a source, a companion of a source, or a skipped tensor.
#[test]
fn every_released_name_maps_and_every_byte_is_accounted() {
    let entries = released();
    let bytes: HashMap<&str, u64> = entries
        .iter()
        .map(|(n, d, s)| (n.as_str(), bytes_of(*d, s)))
        .collect();
    let p = plan(&entries).unwrap();
    let mut seen = HashSet::new();
    let mut accounted = 0u64;
    let mut add = |name: &str| {
        assert!(seen.insert(name.to_string()), "{name} is read twice");
        accounted += bytes[name];
    };
    for planned in &p.planned {
        let Make::Tensor(m) = &planned.make else {
            panic!("{}: not a tensor of the folder", planned.decl.name);
        };
        for source in &m.sources {
            add(source);
            for companion in &p.plan.placed[source].companions {
                add(companion);
            }
        }
    }
    for name in p.skipped.keys() {
        add(name);
    }
    assert_eq!(seen.len(), TENSORS);
    assert_eq!(accounted, FOLDER_BYTES);
    assert_eq!(p.skipped.len(), VISION_TENSORS);
    assert!(p.skipped.keys().all(|n| skip_reason(n).is_some()));
}

/// The header's tensors are the params' tensors, and each is declared in the type its role gives:
/// the experts MXFP4 as stored, the scaled weights MXFP8, the rest as the map reads them. A load
/// that keeps the folder in place declares the expert stacks [`GgmlType::MXFP4_ROWS`], the planes
/// as stored, the same bytes a stack of MXFP4's blocks holds.
#[test]
fn the_header_declares_the_params_tensors_in_their_types() {
    let p = plan(&released()).unwrap();
    let ck = checkpoint();
    let names: BTreeSet<&str> = p.planned.iter().map(|t| t.decl.name.as_str()).collect();
    let want = ck.hp.tensors();
    assert_eq!(
        names,
        want.iter()
            .map(|(n, _)| n.as_str())
            .collect::<BTreeSet<_>>()
    );
    for planned in &p.planned {
        let dims = &want
            .iter()
            .find(|(n, _)| *n == planned.decl.name)
            .unwrap()
            .1;
        assert_eq!(&planned.decl.dims, dims, "{}", planned.decl.name);
    }
    let mut by_type: BTreeMap<GgmlType, (usize, u64)> = BTreeMap::new();
    for t in &p.planned {
        let e = by_type
            .entry(GgmlType::from_u32(t.decl.type_id))
            .or_default();
        e.0 += 1;
        e.1 += t.decl.nbytes;
    }
    let got = |ty| by_type.get(&ty).copied().unwrap_or_default().1;
    assert_eq!(got(GgmlType::MXFP4_ROWS), MXFP4_BYTES);
    assert_eq!(got(GgmlType::MXFP4), 0);
    assert_eq!(got(GgmlType::MXFP8), MXFP8_BYTES);
    assert_eq!(got(GgmlType::BF16), BF16_BYTES);
    assert_eq!(got(GgmlType::F32), F32_BYTES);
    assert_eq!(by_type.len(), 4, "{by_type:?}");
    // 60,861 folder tensors, less the 276 skipped, the 29 layers' 29,696 expert scales and the 112
    // `qscale_weight`s that ride beside a weight, and the 29,696 expert matrices that make 58
    // stacks: 1,139 tensors. [derived]
    assert_eq!(p.planned.len(), 60_861 - 276 - 29_696 - 112 - 29_696 + 58);
    assert_eq!(p.planned.len(), 1_139);
    // 28 MoE blocks and the draft's: a w1 and a w2 stack each; 112 FP8-trained weights.
    assert_eq!(by_type[&GgmlType::MXFP4_ROWS].0, 58);
    // The 112 scaled weights, and what the map fits: seven matrices of 32 mixers.
    assert_eq!(by_type[&GgmlType::MXFP8].0, 112 + 7 * 32);
}

/// [`Stored`] keeps the fitted matrices' own words, and changes no other tensor of the header.
#[test]
fn the_stored_map_differs_in_the_fitted_matrices_alone() {
    let entries = released();
    let fitted = plan(&entries).unwrap();
    let ck = Stored::parse(&params()).unwrap();
    let config = ck.quant_config(Path::new("")).unwrap();
    let stored = folder::plan_tensors(&ck, &config, &entries, false, Keep::InPlace).unwrap();
    assert_eq!(stored.planned.len(), fitted.planned.len());
    let (mut bytes, mut moved) = (BTreeMap::<GgmlType, u64>::new(), 0);
    for (s, f) in stored.planned.iter().zip(&fitted.planned) {
        let ty = GgmlType::from_u32(s.decl.type_id);
        *bytes.entry(ty).or_default() += s.decl.nbytes;
        assert_eq!((&s.decl.name, &s.decl.dims), (&f.decl.name, &f.decl.dims));
        if s.decl.type_id != f.decl.type_id {
            assert_eq!(ty, GgmlType::BF16, "{}", s.decl.name);
            assert_eq!(f.decl.type_id, GgmlType::MXFP8.as_u32(), "{}", f.decl.name);
            moved += 1;
        }
    }
    assert_eq!(moved, 7 * 32);
    assert_eq!(bytes[&GgmlType::MXFP8], STORED_MXFP8_BYTES);
    assert_eq!(bytes[&GgmlType::BF16], STORED_BF16_BYTES);
}

/// A load whose card reads six-bit words holds every matrix a decode step reads as MXFP6 — the
/// ones the map else holds as MXFP8, and the output projection — and no other tensor changes.
///
/// FAIL-first: with [`How::Head`] read as a [`How::Matrix`] under [`Words::Six`] the projection
/// stays BF16 and the bytes differ.
#[test]
fn the_six_bit_map_holds_the_matrices_of_a_step_in_mxfp6() {
    let entries = released();
    let eight = plan(&entries).unwrap();
    let ck = checkpoint().for_six();
    let config = ck.quant_config(Path::new("")).unwrap();
    let six = folder::plan_tensors(&ck, &config, &entries, false, Keep::InPlace).unwrap();
    let mut bytes = BTreeMap::<GgmlType, u64>::new();
    let mut moved = BTreeMap::<GgmlType, usize>::new();
    assert_eq!(six.planned.len(), eight.planned.len());
    for (s, e) in six.planned.iter().zip(&eight.planned) {
        let ty = GgmlType::from_u32(s.decl.type_id);
        *bytes.entry(ty).or_default() += s.decl.nbytes;
        assert_eq!((&s.decl.name, &s.decl.dims), (&e.decl.name, &e.decl.dims));
        if s.decl.type_id != e.decl.type_id {
            assert_eq!(ty, GgmlType::MXFP6, "{}", s.decl.name);
            *moved.entry(GgmlType::from_u32(e.decl.type_id)).or_default() += 1;
        }
    }
    assert_eq!(
        moved,
        BTreeMap::from([(GgmlType::MXFP8, 112 + 7 * 32), (GgmlType::BF16, 1)])
    );
    assert_eq!(
        bytes,
        BTreeMap::from([
            (GgmlType::MXFP4_ROWS, MXFP4_BYTES),
            (GgmlType::MXFP6, SIX_MXFP6_BYTES),
            (GgmlType::BF16, SIX_BF16_BYTES),
            (GgmlType::F32, F32_BYTES),
        ])
    );
}

/// An FP8-trained weight fitted to six bits is read whole and cut along its rows to the bytes the
/// fit gives its BF16 values alone, whatever its `qscale_weight` holds.
#[test]
fn a_six_bit_weight_is_fitted_from_its_master_values() {
    let dir = temp_dir("mistral5-six");
    let (rows, k) = (4usize, 512usize);
    let weights: Vec<u8> = (0..rows * k)
        .flat_map(|i| {
            gguf::quant::fp32_to_bf16_bits(((i * 37 % 512) as f32 - 200.0) * 0.003).to_le_bytes()
        })
        .collect();
    let scales = vec![0u8; rows * k / 32 * 4];
    let file = safetensors::write(&[
        ("m.weight", "BF16", &[rows, k][..], &weights[..]),
        ("m.qscale_weight", "F32", &[rows, k / 32][..], &scales[..]),
    ]);
    std::fs::write(dir.join("a.safetensors"), file).unwrap();
    let role = How::Scaled.role(Words::Six);
    let place = |companions: &[&str]| Placed {
        format: Format::Bf16,
        companions: companions.iter().map(|c| c.to_string()).collect(),
    };
    let folder = Folder::open(&dir).unwrap();
    let alone = normalize(|n| folder.raw(n), &[("m.weight", &place(&[]))], role).unwrap();
    assert_eq!(alone.type_id, GgmlType::MXFP6.as_u32());
    let mut plan = Plan::default();
    plan.placed
        .insert("m.weight".to_string(), place(&["m.qscale_weight"]));
    let made = BTreeMap::from([(
        "blk.0.attn_q.weight".to_string(),
        Made {
            sources: vec!["m.weight".to_string()],
            role,
            dims: vec![k as u64, rows as u64],
            step: None,
        },
    )]);
    let src = Source::new(folder, plan, made).unwrap();
    let read = |take: Take| {
        let planned = src.plan(|_, _, _| Ok::<_, String>(take.clone())).unwrap();
        let [p] = planned.as_slice() else {
            panic!("{} parts planned", planned.len())
        };
        let part = src.read(p).unwrap();
        assert_eq!(part.info.ty, GgmlType::MXFP6);
        part.spans().concat()
    };
    assert_eq!(read(Take::Whole), alone.bytes);
    assert_eq!(read(Take::Part(1, 1..3)), alone.bytes[400..3 * 400]);
    std::fs::remove_file(dir.join("a.safetensors")).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

/// The split a `prepare` writes makes the expert stacks MXFP4's blocks, the bytes the card reads;
/// a load that keeps the folder declares them MXFP4_ROWS, the same count of bytes, and the same
/// tensors.
#[test]
fn a_written_split_holds_mxfp4_blocks_and_a_kept_folder_holds_the_planes() {
    let ck = checkpoint();
    let config = ck.quant_config(Path::new("")).unwrap();
    let made = folder::plan_tensors(&ck, &config, &released(), false, Keep::Made).unwrap();
    let mut by_type: BTreeMap<GgmlType, (usize, u64)> = BTreeMap::new();
    for t in &made.planned {
        let e = by_type
            .entry(GgmlType::from_u32(t.decl.type_id))
            .or_default();
        e.0 += 1;
        e.1 += t.decl.nbytes;
    }
    assert_eq!(by_type[&GgmlType::MXFP4], (58, MXFP4_BYTES));
    assert!(!by_type.contains_key(&GgmlType::MXFP4_ROWS));
    // A kept stack reads no tensor scale, so its header holds no `.scale` tensor beside it.
    let kept = plan(&released()).unwrap();
    assert!(
        kept.planned
            .iter()
            .filter(|t| t.decl.name.ends_with("_exps.weight"))
            .all(|t| GgmlType::from_u32(t.decl.type_id) == GgmlType::MXFP4_ROWS)
    );
    assert_eq!(made.planned.len(), kept.planned.len());
}

/// A weight is read as MXFP8 exactly where a `qscale_weight` sits beside it, and an expert
/// stack is 512 sources.
#[test]
fn a_scale_beside_a_weight_makes_it_mxfp8_and_an_expert_stack_is_512_sources() {
    let p = plan(&released()).unwrap();
    let (mut scaled, mut stacks) = (0, 0);
    for planned in &p.planned {
        let Make::Tensor(m) = &planned.make else {
            unreachable!()
        };
        let companions = |s: &String| &p.plan.placed[s].companions;
        let scaled_here = m.role == Use::Mxfp8Scaled;
        assert_eq!(
            scaled_here,
            m.sources
                .iter()
                .all(|s| companions(s).len() == 1 && companions(s)[0].ends_with(".qscale_weight")),
            "{}",
            planned.decl.name
        );
        scaled += usize::from(scaled_here);
        if planned.decl.name.ends_with("_exps.weight") {
            stacks += 1;
            assert_eq!(m.sources.len(), 512);
            assert_eq!(m.role, Use::Matrix(Plain::Q8_0));
            assert!(
                m.sources
                    .iter()
                    .all(|s| companions(s)[0].ends_with(".weight_scale"))
            );
        }
    }
    assert_eq!((scaled, stacks), (112, 58));
}

/// The header the map writes is read back by the model crate's description as the same
/// hyperparameters, and every tensor of the 41 blocks passes its dims.
#[test]
fn the_header_reads_as_the_model_crates_hparams() {
    let p = plan(&released()).unwrap();
    let ck = checkpoint();
    let kvs = super::super::trunk::header(ARCHITECTURE, &ck.keys);
    let decls = p.planned.iter().map(|t| t.decl.clone()).collect();
    let layout = Layout::new(&kvs, decls).unwrap();
    let split = gguf::Split::header_only(PathBuf::from("mistral5.gguf"), &layout).unwrap();
    let read = Hparams::read(&split).unwrap();
    assert_eq!(read, ck.hp);
    assert_eq!(read.release_name(), "mistral-5-nano");
    assert_eq!((read.n_trunk, read.n_nextn, read.n_layer), (40, 1, 41));
    assert_eq!(read.layout.ffn_counts(), [8, 4, 28]);
    assert_eq!(
        (
            read.n_embd,
            read.n_vocab,
            read.moe.n_expert,
            read.moe.shared_ff
        ),
        (3072, 262_144, 512, 4096)
    );
    assert_eq!(
        model::arch::mistral5::hparams::unread_keys(&split),
        Vec::<String>::new()
    );
}

#[path = "../../../../model/tests/common/header_tables.rs"]
mod header_tables;

/// llama.cpp's GGUF of the model (the published IQ3_XXS file's header with its next-token block's,
/// `crates/model/tests/nemochonk_*`) opens as the header the folder gives: the same keys of the
/// model with the same values, so the facts the reader states are `params.json`'s, and the same
/// tensors of the same dims.
#[test]
fn the_published_ggufs_header_is_the_folders() {
    let ck = checkpoint();
    let kvs = super::super::trunk::header(ARCHITECTURE, &ck.keys);
    let decls = plan(&released()).unwrap().planned;
    let decls = decls.iter().map(|t| t.decl.clone()).collect();
    let layout = Layout::new(&kvs, decls).unwrap();
    let folder = gguf::Split::header_only(PathBuf::from("mistral5.gguf"), &layout).unwrap();
    let trunk = (
        include_str!("../../../../model/tests/nemochonk_hdr.kv.json"),
        include_str!("../../../../model/tests/nemochonk_tensors.tsv"),
    );
    let file = gguf::Split::from_headers(vec![
        header_tables::shard_of("hf-trunk", trunk.0, trunk.1),
        header_tables::shard_of(
            "hf-block",
            include_str!("../../../../model/tests/nemochonk_mtp_hdr.kv.json"),
            include_str!("../../../../model/tests/nemochonk_mtp_tensors.tsv"),
        ),
    ])
    .unwrap();
    let keys = |s: &gguf::Split| -> BTreeMap<String, String> {
        s.keys()
            .iter()
            .filter(|(k, _)| k.starts_with("mistral5."))
            .map(|(k, v)| (k.clone(), format!("{v:?}")))
            .collect()
    };
    assert_eq!(keys(&file), keys(&folder));
    let tensors = |s: &gguf::Split| -> BTreeMap<String, Vec<u64>> {
        s.iter_tensors()
            .map(|(_, t)| (t.name.clone(), t.dims.clone()))
            .collect()
    };
    assert_eq!(tensors(&file), tensors(&folder));
    assert_eq!(Hparams::read(&file).unwrap(), ck.hp);
    // Without the block's file, the model without a draft.
    let alone = header_tables::header_of("hf-alone", trunk.0, trunk.1);
    let undrafted = Hparams {
        n_layer: 40,
        n_nextn: 0,
        mtp: None,
        ..ck.hp
    };
    assert_eq!(Hparams::read(&alone).unwrap(), undrafted);
}

#[test]
fn a_name_the_map_does_not_know_is_refused_by_name() {
    let tensor = |name: &str| (name.to_string(), Dtype::Bf16, vec![8usize]);
    let e = refused(|v| v.push(tensor("layers.0.attention.surprise.weight")));
    assert!(e.contains("layers.0.attention.surprise.weight"), "{e}");
    let e = refused(|v| v.push(tensor("surprise.weight")));
    assert!(
        e.contains("surprise.weight") && e.contains("not a mistral5 tensor"),
        "{e}"
    );
    let e = refused(|v| v.push(tensor("layers.72.attention_norm.weight")));
    assert!(
        e.contains("layers.72.attention_norm.weight") && e.contains("past the pattern"),
        "{e}"
    );
    let e = refused(|v| v.push(tensor("mtp_layers.1.attention_norm.weight")));
    assert!(
        e.contains("mtp_layers.1.attention_norm.weight") && e.contains("carry one"),
        "{e}"
    );
}

/// The checkpoint's sublayer-index rule: an `E` index holds no tensor, a block with no
/// feed-forward part holds none of one's, and a dense block's tensors sit under the `-`.
#[test]
fn a_tensor_under_the_wrong_sublayer_is_refused_by_name() {
    let norm = |name: &str| (name.to_string(), Dtype::Bf16, vec![3072usize]);
    // 6 is the `E` of the block `*E` at 5-6.
    let e = refused(|v| v.push(norm("layers.6.ffn_norm.weight")));
    assert!(
        e.contains("layers.6.ffn_norm.weight") && e.contains("E sublayer"),
        "{e}"
    );
    // 4 is the `M` that ends block 2: no feed-forward part.
    let e = refused(|v| v.push(norm("layers.4.ffn_norm.weight")));
    assert!(e.contains("layers.4.ffn_norm.weight"), "{e}");
    // 1 is the dense `-`: it holds no mixer tensor.
    let e = refused(|v| v.push(norm("layers.1.attention_norm.weight")));
    assert!(e.contains("layers.1.attention_norm.weight"), "{e}");
    // 0 is a delta-product mixer: it holds no indexer.
    let e = refused(|v| v.push(norm("layers.0.attention.indexer.wk.weight")));
    assert!(e.contains("layers.0.attention.indexer.wk.weight"), "{e}");
    // 5 is an attention mixer: it holds no `A_log`.
    let e = refused(|v| v.push(norm("layers.5.attention.decay.A_log")));
    assert!(e.contains("layers.5.attention.decay.A_log"), "{e}");
}

#[test]
fn a_tensor_of_another_shape_or_a_missing_one_is_refused_by_name() {
    let e = refused(|v| {
        let t = v
            .iter_mut()
            .find(|t| t.0 == "layers.0.attention.wk.weight")
            .unwrap();
        t.2[0] += 1;
    });
    assert!(
        e.contains("layers.0.attention.wk.weight") && e.contains("shape"),
        "{e}"
    );
    // The header's name stands for the missing folder tensor.
    let e = refused(|v| v.retain(|t| t.0 != "layers.5.gate.weight"));
    assert!(
        e.contains("blk.3.ffn_gate_inp.weight") && e.contains("folder has none"),
        "{e}"
    );
    let e = refused(|v| v.retain(|t| t.0 != "layers.5.experts.7.w2.weight"));
    assert!(e.contains("layers.5.experts"), "{e}");
    let e = refused(|v| v.retain(|t| t.0 != "layers.5.shared_experts.w1.qscale_weight"));
    assert!(e.contains("layers.5.shared_experts.w1.weight"), "{e}");
}

/// A scale beside a BF16 weight that is not one F32 a 32 values of a row is refused by name; and
/// a scaled role reads only a weight that has one.
#[test]
fn a_scale_that_is_not_one_a_block_is_refused_by_name() {
    let e = refused(|v| {
        let t = v
            .iter_mut()
            .find(|t| t.0 == "layers.5.attention.wq.qscale_weight")
            .unwrap();
        t.2[1] += 1;
    });
    assert!(
        e.contains("layers.5.attention.wq.weight") && e.contains("qscale_weight"),
        "{e}"
    );
    let e = refused(|v| {
        let t = v
            .iter_mut()
            .find(|t| t.0 == "layers.5.attention.wq.qscale_weight")
            .unwrap();
        t.1 = Dtype::Bf16;
    });
    assert!(e.contains("layers.5.attention.wq.weight"), "{e}");
}

#[test]
fn params_the_map_does_not_read_are_refused_by_name() {
    let e = params_refused(|p| p["surprise"] = json!(1));
    assert!(e.contains("params.json.surprise"), "{e}");
    let e = params_refused(|p| p["gdp"]["surprise"] = json!(1));
    assert!(e.contains("params.json gdp.surprise"), "{e}");
    let e = params_refused(|p| {
        let pattern = p["hybrid_layer_pattern"]
            .as_str()
            .unwrap()
            .replacen('E', "X", 1);
        p["hybrid_layer_pattern"] = json!(pattern);
    });
    assert!(
        e.contains("hybrid_layer_pattern") && e.contains("sublayer 6 is 'X'"),
        "{e}"
    );
    let e = params_refused(|p| p["n_layers"] = json!(71));
    assert!(e.contains("params.json.n_layers"), "{e}");
    // A value the body does not run.
    let e = params_refused(|p| p["moe"]["renorm_strategy"] = json!("SOFTMAX"));
    assert!(e.contains("renorm_strategy"), "{e}");
    let e = params_refused(|p| p["quantization"]["block_size_in"] = json!(64));
    assert!(e.contains("block_size_in"), "{e}");
    let e = params_refused(|p| p["ffn_type"] = json!("swiglu"));
    assert!(e.contains("ffn_type"), "{e}");
    let e = params_refused(|p| p["tied_embeddings"] = json!(true));
    assert!(e.contains("tied_embeddings"), "{e}");
    // The DSA sharing that is not "full where the pattern has an attention mixer".
    let e = params_refused(|p| {
        let sharing = p["dsa"]["sharing"]
            .as_str()
            .unwrap()
            .replacen("full", "off", 1);
        p["dsa"]["sharing"] = json!(sharing);
    });
    assert!(e.contains("dsa.sharing") && e.contains("sublayer 5"), "{e}");
    let e = params_refused(|p| p["mtp"]["dsa"]["topk"] = json!(1024));
    assert!(e.contains("mtp.dsa"), "{e}");
    let e = params_refused(|p| {
        p["gdp"].as_object_mut().unwrap().remove("num_householder");
    });
    assert!(
        e.contains("gdp.num_householder") && e.contains("missing"),
        "{e}"
    );
    let e = from_params(json!({"dim": 8})).unwrap_err().to_string();
    assert!(e.contains("hybrid_layer_pattern"), "{e}");
}

#[test]
fn the_params_read_as_the_released_values() {
    let ck = checkpoint();
    let hp = &ck.hp;
    assert_eq!(
        (hp.n_embd, hp.n_trunk, hp.n_nextn, hp.n_ctx),
        (3072, 40, 1, 1_048_576)
    );
    assert_eq!(
        (hp.attn.n_head, hp.attn.n_kv, hp.attn.head_dim),
        (16, 1, 256)
    );
    assert_eq!(
        (
            hp.gdp.n_qk_heads,
            hp.gdp.n_v_heads,
            hp.gdp.qk_dim,
            hp.gdp.v_dim,
            hp.gdp.steps
        ),
        (24, 24, 128, 64, 3)
    );
    assert_eq!(
        (
            hp.moe.n_expert,
            hp.moe.top_k,
            hp.moe.ff,
            hp.moe.latent,
            hp.moe.shared_ff
        ),
        (512, 10, 4096, 768, 4096)
    );
    assert_eq!(
        (
            hp.attn.indexer.n_head,
            hp.attn.indexer.dim,
            hp.attn.indexer.top_k
        ),
        (4, 128, 2048)
    );
    assert_eq!((hp.dense_ff, hp.wide.streams), (12_288, 3));
    assert_eq!(ck.architecture(), "mistral5");
    assert!(hp.attn.fp8_kv_cache && !hp.mtp.unwrap().fp8_kv_cache);
}

/// A folder with `params.json` and no `config.json` is the family `mistral5` to the folder
/// entrance, and one with neither is refused by path.
#[test]
fn a_folder_with_params_json_is_the_family() {
    let dir = temp_dir("mistral5-entrance");
    std::fs::write(dir.join("params.json"), fixture("mistral5-params.json")).unwrap();
    assert_eq!(folder::model_type(&dir).unwrap(), "mistral5");
    let config = folder::read_config(&dir).unwrap();
    assert_eq!(
        folder::architecture_as::<Checkpoint>(&config).unwrap(),
        "mistral5"
    );
    let row = crate::arch::MAPS
        .iter()
        .find(|row| row.model_types.contains(&"mistral5"))
        .expect("the map is registered");
    assert_eq!((row.architecture)(&config).unwrap(), "mistral5");
    std::fs::remove_file(dir.join("params.json")).unwrap();
    let e = folder::model_type(&dir).unwrap_err().to_string();
    assert!(e.contains("config.json"), "{e}");
    std::fs::remove_dir(&dir).unwrap();
}

/// A scaled tensor goes through the part source as the loads read it: whole, its bytes the
/// normalizer's; cut along its rows or along 32-value blocks, each part the whole's own bytes at
/// the card type MXFP8; a block cut that is not whole blocks refused by name.
#[test]
fn a_scaled_tensor_is_read_whole_and_cut_through_the_part_source() {
    let dir = temp_dir("mistral5-part");
    let (rows, k) = (4usize, 128usize);
    let weights: Vec<u8> = (0..rows * k)
        .flat_map(|i| gguf::quant::fp32_to_bf16_bits((i as f32 - 200.0) * 0.003).to_le_bytes())
        .collect();
    let scales: Vec<u8> = (0..rows * k / 32)
        .flat_map(|b| 2f32.powi(-8 + (b % 3) as i32).to_le_bytes())
        .collect();
    let file = safetensors::write(&[
        ("m.weight", "BF16", &[rows, k][..], &weights[..]),
        ("m.qscale_weight", "F32", &[rows, k / 32][..], &scales[..]),
    ]);
    std::fs::write(dir.join("a.safetensors"), file).unwrap();
    let placed = Placed {
        format: Format::Bf16,
        companions: vec!["m.qscale_weight".to_string()],
    };
    let folder = Folder::open(&dir).unwrap();
    let want = normalize(
        |n| folder.raw(n),
        &[("m.weight", &placed)],
        Use::Mxfp8Scaled,
    )
    .unwrap();
    let mut plan = Plan::default();
    plan.placed.insert("m.weight".to_string(), placed);
    let made = BTreeMap::from([(
        "blk.0.attn_q.weight".to_string(),
        Made {
            sources: vec!["m.weight".to_string()],
            role: Use::Mxfp8Scaled,
            dims: vec![k as u64, rows as u64],
            step: None,
        },
    )]);
    let src = Source::new(folder, plan, made).unwrap();
    let read = |take: Take| {
        let planned = src.plan(|_, _, _| Ok::<_, String>(take.clone())).unwrap();
        let [p] = planned.as_slice() else {
            panic!("{} parts planned", planned.len())
        };
        let part = src.read(p).unwrap();
        assert_eq!(part.info.ty, GgmlType::MXFP8);
        (part.info.dims.clone(), part.spans().concat())
    };
    let row = 4 * 33;
    let (dims, whole) = read(Take::Whole);
    assert_eq!((dims, &whole), (vec![k as u64, rows as u64], &want.bytes));
    let (dims, rows_1_3) = read(Take::Part(1, 1..3));
    assert_eq!(
        (dims, &rows_1_3[..]),
        (vec![k as u64, 2], &whole[row..3 * row])
    );
    let (dims, blocks_1_3) = read(Take::Part(0, 32..96));
    assert_eq!(dims, vec![64, rows as u64]);
    let want_blocks: Vec<u8> = (0..rows)
        .flat_map(|r| whole[r * row + 33..r * row + 3 * 33].to_vec())
        .collect();
    assert_eq!(blocks_1_3, want_blocks);
    // A cut through a scale block is refused by name when it is planned, before any read.
    let e = match src.plan(|_, _, _| Ok::<_, String>(Take::Part(0, 16..64))) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a cut through a scale block was planned"),
    };
    assert!(
        e.contains("blk.0.attn_q.weight") && e.contains("not whole mxfp8 blocks"),
        "{e}"
    );
    std::fs::remove_file(dir.join("a.safetensors")).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}

/// A text-only cut of the model writes `vision_encoder: null` and, with no next-token block, `mtp: null`: the first is the image
/// path's absence, the second a header that names no next-token block.
#[test]
fn a_cut_with_no_draft_and_no_image_path_parses() {
    let mut p = json("mistral5-params.json");
    p["vision_encoder"] = Json::Null;
    p["mtp"] = Json::Null;
    let cut = Checkpoint::parse(&from_params(p).unwrap()).unwrap();
    assert_eq!(cut.hp.n_nextn, 0);
    assert!(cut.hp.mtp.is_none());
    assert_eq!(cut.hp.n_layer, cut.hp.n_trunk);
    let whole = checkpoint();
    assert_eq!(whole.hp.n_nextn, 1);
    assert_eq!(whole.hp.n_layer, whole.hp.n_trunk + 1);
    // The trunk is the same either way.
    assert_eq!(cut.hp.layout.blocks().len(), whole.hp.layout.blocks().len());
}

/// An `mtp` of another type than an object or null is still refused by name.
#[test]
fn a_draft_that_is_no_object_is_refused() {
    let e = params_refused(|p| p["mtp"] = json!(3));
    assert!(e.contains("mtp") && e.contains("object"), "{e}");
}

/// The Flash folder (`NemoChonk-Flash-422B-A24B-Preview`): its names off its 13 shards' headers, its params as released.
mod flash {
    use super::*;
    use model::arch::mistral5::moe::BiasSpace;

    /// The folder's tensor count and bytes, the index's `total_size`.
    const TENSORS: usize = 77_432;
    const FOLDER_BYTES: u64 = 258_257_436_246;
    /// The header's bytes by type, derived from the table by `mistral5-header-bytes.py`. [derived]
    const MXFP4_BYTES: u64 = 221_610_246_144;
    const MXFP8_BYTES: u64 = 13_314_723_840;
    const BF16_BYTES: u64 = 7_419_191_296;
    const F32_BYTES: u64 = 22_369_452;

    fn params() -> Json {
        from_params(json("mistral5-flash-params.json")).unwrap()
    }

    fn planned(entries: &Entries) -> Result<Planning<super::Step>, folder::Error> {
        // This folder keeps its eight-bit words whatever the card reads.
        let ck = Checkpoint::parse(&params()).unwrap().for_six();
        let config = ck.quant_config(Path::new("")).unwrap();
        folder::plan_tensors(&ck, &config, entries, false, Keep::InPlace)
    }

    #[test]
    fn the_params_read_as_the_released_values() {
        let hp = Checkpoint::parse(&params()).unwrap().hp;
        assert_eq!((hp.n_embd, hp.n_trunk, hp.n_nextn), (5632, 52, 1));
        assert_eq!(hp.layout.ffn_counts(), [12, 4, 36]);
        assert_eq!((hp.attn.n_head, hp.attn.n_kv), (32, 1));
        assert_eq!((hp.attn.indexer.n_head, hp.attn.indexer.dim), (8, 128));
        assert_eq!((hp.gdp.n_qk_heads, hp.gdp.n_v_heads), (40, 40));
        assert_eq!(hp.gdp.decay_floor, Some(-20.0));
        assert_eq!(hp.floor_note(), None, "a floor says nothing");
        assert_eq!((hp.moe.ff, hp.moe.latent), (7168, 1536));
        assert_eq!(hp.moe.bias_space, BiasSpace::Logit);
        assert_eq!(hp.dense_ff, 22_528);
        assert!(!hp.mtp.unwrap().shortcut);
        // The two releases answer under their own names, and a size that is neither under the family's.
        assert_eq!(hp.release_name(), "mistral-5-flash");
        let mut other = checkpoint().hp;
        assert_eq!(other.release_name(), "mistral-5-nano");
        other.n_embd = 128;
        assert_eq!(other.release_name(), "mistral-5");
        // Neither release names the streams' type, and the reference reads that as bf16.
        assert!(!hp.wide.fp32);
        // The Nano's params name the other reading of each.
        let nano = checkpoint().hp;
        assert_eq!(nano.moe.bias_space, BiasSpace::Score);
        assert_eq!(nano.gdp.decay_floor, None);
        assert!(nano.floor_note().is_some_and(|n| n.contains("lower_bound")));
        assert!(nano.mtp.unwrap().shortcut);
    }

    /// Every name maps or is skipped with a reason, no weight has a scale of its own to read, and the header holds the
    /// bytes a type the table gives; the header reads back as the params' hyperparameters. Mutant: `How::Scaled` kept for
    /// a folder with no `quantization` section is refused at the first attention matrix.
    #[test]
    fn every_released_name_maps_and_the_header_reads_back() {
        let entries = names_of("mistral5-flash-names.tsv");
        assert_eq!(entries.len(), TENSORS);
        assert_eq!(
            entries.iter().map(|(_, d, s)| bytes_of(*d, s)).sum::<u64>(),
            FOLDER_BYTES
        );
        let p = planned(&entries).unwrap();
        let mut by_type: BTreeMap<GgmlType, u64> = BTreeMap::new();
        for t in &p.planned {
            *by_type
                .entry(GgmlType::from_u32(t.decl.type_id))
                .or_default() += t.decl.nbytes;
        }
        assert_eq!(
            by_type,
            BTreeMap::from([
                (GgmlType::MXFP4_ROWS, MXFP4_BYTES),
                (GgmlType::MXFP8, MXFP8_BYTES),
                (GgmlType::BF16, BF16_BYTES),
                (GgmlType::F32, F32_BYTES),
            ])
        );
        let ck = Checkpoint::parse(&params()).unwrap();
        let kvs = super::super::super::trunk::header(ARCHITECTURE, &ck.keys);
        let decls = p.planned.iter().map(|t| t.decl.clone()).collect();
        let layout = Layout::new(&kvs, decls).unwrap();
        let split = gguf::Split::header_only(PathBuf::from("flash.gguf"), &layout).unwrap();
        assert_eq!(Hparams::read(&split).unwrap(), ck.hp);
        assert_eq!(
            model::arch::mistral5::hparams::unread_keys(&split),
            Vec::<String>::new()
        );
    }

    /// `residual_in_fp32` is the streams' type where the params name it.
    #[test]
    fn the_params_name_the_streams_type() {
        for (named, fp32) in [(json!(true), true), (json!(false), false)] {
            let mut p = json("mistral5-flash-params.json");
            p["residual_in_fp32"] = named;
            let ck = Checkpoint::parse(&from_params(p).unwrap()).unwrap();
            assert_eq!(ck.hp.wide.fp32, fp32);
        }
        let mut p = json("mistral5-flash-params.json");
        p["residual_in_fp32"] = json!("bf16");
        let e = Checkpoint::parse(&from_params(p).unwrap()).unwrap_err();
        assert!(e.to_string().contains("residual_in_fp32"), "{e}");
    }

    /// A value the engine does not run is refused by name, and so is a draft norm the params deny.
    #[test]
    fn a_value_past_the_two_releases_is_refused_by_name() {
        let refused = |edit: &dyn Fn(&mut Json)| {
            let mut p = json("mistral5-flash-params.json");
            edit(&mut p);
            Checkpoint::parse(&from_params(p).unwrap())
                .unwrap_err()
                .to_string()
        };
        let e = refused(&|p| p["moe"]["router_bias_space"] = json!("softmax"));
        assert!(e.contains("router_bias_space"), "{e}");
        let mut p = json("mistral5-flash-params.json");
        p["gdp"]["decay"]
            .as_object_mut()
            .unwrap()
            .remove("lower_bound");
        let absent = Checkpoint::parse(&from_params(p).unwrap()).unwrap();
        assert_eq!(absent.hp.gdp.decay_floor, None, "absent is null: no floor");
        let e = refused(&|p| p["gdp"]["decay"]["lower_bound"] = json!(0.5));
        assert!(e.contains("lower_bound"), "{e}");
        let e = refused(&|p| p["quantization"] = json!({"qscheme_act": "TENSOR"}));
        assert!(e.contains("qscheme_act"), "{e}");
        let mut entries = names_of("mistral5-flash-names.tsv");
        entries.push((
            "mtp_layers.0.shortcut_moe_pre_norm.weight".to_string(),
            Dtype::Bf16,
            vec![5632],
        ));
        let e = planned(&entries).err().unwrap().to_string();
        assert!(
            e.contains("mtp_layers.0.shortcut_moe_pre_norm.weight"),
            "{e}"
        );
    }
}
