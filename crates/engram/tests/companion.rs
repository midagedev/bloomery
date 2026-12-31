//! A model whose Engram tables are one tensor of a file of their own reads the same rows, from the
//! places that file keeps them, as the same model with a table a site. Small files the test writes;
//! no model of the box.

use std::path::{Path, PathBuf};

use engram::{Engram, RowTable};
use gguf::write::{Layout, TensorDecl, Writer};
use gguf::{GgmlType, Split, Value};

const LAYERS: [u32; 2] = [1, 14];
/// Two n-gram orders of two heads: four buckets a site.
const PRIMES: [[u64; 4]; 2] = [[3, 5, 7, 11], [13, 17, 19, 23]];
/// Rows of 64 IQ4_NL values: two blocks of 18 bytes.
const WIDTH: u64 = 64;
const ROW_BYTES: usize = 36;

fn rows_of(site: usize) -> u64 {
    PRIMES[site].iter().sum()
}

/// Site `site`'s table: row `r` byte `b` differs from every neighbour's.
fn table(site: usize) -> Vec<u8> {
    let byte = |i: usize| (i.wrapping_mul(2_654_435_761) >> 7) as u8 ^ site as u8;
    (0..rows_of(site) as usize * ROW_BYTES).map(byte).collect()
}

fn nl(name: &str, rows: u64, bytes: Vec<u8>) -> (TensorDecl, Vec<u8>) {
    let decl = TensorDecl {
        name: name.to_string(),
        dims: vec![WIDTH, rows],
        type_id: GgmlType::IQ4_NL.as_u32(),
        nbytes: bytes.len() as u64,
    };
    (decl, bytes)
}

fn write(path: &Path, kvs: &[(String, Value)], tensors: &[(TensorDecl, Vec<u8>)]) {
    let layout = Layout::new(kvs, tensors.iter().map(|(t, _)| t.clone()).collect()).unwrap();
    let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    let mut w = Writer::new(file, layout).unwrap();
    for (t, bytes) in tensors {
        w.tensor(&t.name, bytes).unwrap();
    }
    w.finish().unwrap();
}

fn u64s(v: impl IntoIterator<Item = u64>) -> Value {
    Value::Array(v.into_iter().map(Value::U64).collect())
}

/// The model's keys with its Engram facts under the `names` of one publisher, in the order layers,
/// n-gram size, heads, width, multipliers, sizes, offsets, pad and token map.
fn keys(names: [&str; 9], offsets: Vec<u64>) -> Vec<(String, Value)> {
    let values = [
        Value::Array(LAYERS.map(Value::U32).to_vec()),
        Value::U32(3),
        Value::U32(2),
        Value::U32(WIDTH as u32),
        u64s((1..=6u64).map(|i| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(2 * i + 1) | 1)),
        u64s(PRIMES.into_iter().flatten()),
        u64s(offsets),
        Value::U32(2),
        Value::Array((0..40).map(|t| Value::I32(t * 7 % 31)).collect()),
    ];
    let mut out = vec![(
        gguf::GENERAL_ARCHITECTURE.to_string(),
        Value::String("deepseek41".to_string()),
    )];
    out.extend(
        names
            .iter()
            .zip(values)
            .map(|(n, v)| (format!("deepseek41.{n}"), v)),
    );
    out
}

/// Each bucket's first row, counted from its site's row 0.
fn site_offsets(site: usize) -> impl Iterator<Item = u64> {
    PRIMES[site].iter().scan(0, |at, p| {
        let here = *at;
        *at += p;
        Some(here)
    })
}

fn open(first: &Path) -> (Split, Engram) {
    let split = Split::open(first).unwrap();
    let paths: Vec<PathBuf> = (0..split.shard_count())
        .map(|i| split.shard_path(i).unwrap().to_path_buf())
        .collect();
    let engram = Engram::open(paths).unwrap();
    (split, engram)
}

#[test]
fn a_one_table_companion_serves_the_rows_of_the_per_site_tables() {
    let dir = std::env::temp_dir().join(format!("engram-companion-{}", std::process::id()));
    for d in ["sites", "slab"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    let token = |bytes: Vec<u8>| {
        let decl = TensorDecl {
            name: "token_embd.weight".to_string(),
            dims: vec![1],
            type_id: GgmlType::F32.as_u32(),
            nbytes: 4,
        };
        (decl, bytes)
    };

    // The per-site form: every table in the model's own file.
    let sites_keys = keys(
        [
            "engram.layer_ids",
            "engram.max_ngram_size",
            "engram.head_count",
            "engram.key_length",
            "engram.multipliers",
            "engram.primes",
            "engram.offsets",
            "engram.pad_id",
            "engram.token_map",
        ],
        (0..2).flat_map(site_offsets).collect(),
    );
    let mut tensors = vec![token(vec![0; 4])];
    for (site, layer) in LAYERS.into_iter().enumerate() {
        let name = format!("blk.{layer}.engram_embd.weight");
        tensors.push(nl(&name, rows_of(site), table(site)));
    }
    let per_site = dir.join("sites/m.gguf");
    write(&per_site, &sites_keys, &tensors);

    // The published form: the model's file, and beside it the one table, back to back.
    let base = [0, rows_of(0)];
    let slab_keys = keys(
        [
            "ple.layers",
            "ple.ngram_size",
            "ple.heads_per_ngram",
            "embedding_length_per_layer_input",
            "ple.layer_multipliers",
            "ple.head_vocab_sizes",
            "ple.head_offsets",
            "engram.pad_token_id",
            "engram.token_map",
        ],
        (0..2)
            .flat_map(|s| site_offsets(s).map(move |o| base[s] + o))
            .collect(),
    );
    let model = dir.join("slab/m.gguf");
    write(&model, &slab_keys, &[token(vec![0; 4])]);
    let name = [("general.name".to_string(), Value::String("t".to_string()))];
    let one = nl(
        "per_layer_token_embd.weight",
        rows_of(0) + rows_of(1),
        [table(0), table(1)].concat(),
    );
    write(&dir.join("slab/tables.gguf"), &name, &[one]);

    let (a_split, a) = open(&per_site);
    let (b_split, b) = open(&model);
    let path_of = |s: &Split| s.companion().map(|(p, _)| p.to_path_buf());
    assert_eq!((path_of(&a_split), a_split.shard_count()), (None, 1));
    let companion = dir.join("slab/tables.gguf");
    assert_eq!(path_of(&b_split), Some(companion.clone()));

    // The hash asks both for the same rows of the same sites.
    let ctx: Vec<u64> = [5u32, 17, 38]
        .map(|t| b.hash().map_token(t).unwrap())
        .to_vec();
    let slab_file = std::fs::read(&companion).unwrap();
    for site in 0..2 {
        let ids_of = |e: &Engram| {
            let mut ids = vec![0; e.hash().n_cols()];
            e.hash().rows_into(site, &ctx, &mut ids).unwrap();
            ids
        };
        assert_eq!(ids_of(&a), ids_of(&b), "site {site}");
        // Every row is the same bytes, and lies where the file offset the prefetch reads says.
        let (sa, sb) = (&a.sites()[site], &b.sites()[site]);
        assert_eq!((sa.rows(), sb.rows()), (rows_of(site), rows_of(site)));
        assert_eq!(sb.path(), companion);
        for id in 0..rows_of(site) as u32 {
            let want = &table(site)[id as usize * ROW_BYTES..][..ROW_BYTES];
            assert_eq!(sa.row(id).unwrap(), want, "site {site} row {id}");
            assert_eq!(sb.row(id).unwrap(), want, "slab site {site} row {id}");
            let at = sb.file_offset(id) as usize;
            assert_eq!(&slab_file[at..at + ROW_BYTES], want, "offset of {id}");
        }
        let past = rows_of(site) as u32;
        assert!(sb.row(past).is_err(), "site {site} ends at its own rows");
        let ids: Vec<u32> = (0..past).rev().collect();
        let (mut ra, mut rb) = (
            vec![0; ids.len() * ROW_BYTES],
            vec![0; ids.len() * ROW_BYTES],
        );
        RowTable::copy_rows(sa, &ids, &mut ra).unwrap();
        RowTable::copy_rows(sb, &ids, &mut rb).unwrap();
        assert_eq!(ra, rb, "site {site}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
