//! Gates for the engram crate: what the mapping serves, and which rows the
//! hash asks it for. Not how fast — speed belongs to `engram-rate` under a
//! lease. The identity gates read only the rows they name, a few hundred page
//! faults.
//!
//! `hw_` prefix: these need the box and the V4.1 split. They do not need the
//! oracle — the reference here is the file itself, read a second way.

use os::FileExt;
use std::fs::File;
use std::sync::Arc;

use engram::rows::{PageAdvice, SplitTable};
use engram::{Engram, EngramError, RowTable, Site};
use gguf::Split;

/// The split set the gates open: the directory of [`gguf::v41::model`].
fn model_dir() -> String {
    gguf::v41::dir().display().to_string()
}

fn open() -> Engram {
    let dir = model_dir();
    Engram::open_dir(&dir).unwrap_or_else(|e| {
        panic!(
            "no engram table under {dir} ({e}). The V4.1 split lives on the box; \
             set BLOOMERY_V41_DIR if it moved. Do not skip this test."
        )
    })
}

/// The tensor row where site `e`'s row 0 lies, derived here from the header's own facts and not asked of
/// the crate's mapping: a site with a tensor of its own starts at row 0, and sites that share one tensor
/// (the concatenated layout) follow one another from its row 0 in site order, each as many rows as its
/// hash buckets' primes sum to.
fn base_row(engram: &Engram, e: usize) -> u64 {
    let name = engram.sites()[e].name();
    (0..e)
        .filter(|&p| engram.sites()[p].name() == name)
        .map(|p| engram.hash().partition_rows(p).unwrap())
        .sum()
}

/// Ids uniform over a range from a fixed seed (splitmix64), so a gate reads
/// the same rows on every run.
struct Draw(u64);

impl Draw {
    /// The next id in `0..n`.
    fn below(&mut self, n: u64) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n) as u32
    }
}

/// Ids worth reading: the first row, the last row, one row that starts close
/// enough to the end of a page that it straddles into the next, and a seeded
/// spread over the table.
fn sample(site: &Site, n: usize) -> Vec<u32> {
    const PAGE: u64 = 4096;
    let mut ids = vec![0u32, (site.rows() - 1) as u32];

    // Row starts land on a lattice: with stride s the residues mod the page
    // repeat with period 4096/gcd(s, 4096) in the id (256 for Q8_0's 272 B,
    // 2,048 for Q3_K's 110 B). One of them straddles.
    let straddler = (0..4096u32)
        .find(|&r| site.file_offset(r) % PAGE + site.row_bytes() > PAGE)
        .unwrap_or_else(|| {
            panic!(
                "{}: no row in the first 4,096 straddles a page — the row stride {} B \
                 does not lattice the page as this gate assumes",
                site.name(),
                site.row_bytes()
            )
        });
    ids.push(straddler);

    let mut draw = Draw(0xB3E7_A001);
    ids.extend((0..n).map(|_| draw.below(site.rows())));
    ids
}

/// The mapping serves the file's bytes, prefetched or not.
///
/// This is the whole claim of the IO half: a row reached through the mmap is
/// the same bytes a plain `pread` returns **at the offset the GGUF header
/// gives** — `data_base + tensor.offset + id x stride`, recomputed here from the
/// header rather than asked of the crate. Asking the crate would compare the
/// mapping against itself: a stride or base that is wrong on both sides agrees
/// with itself, and a one-byte shift of `Site::file_offset` passes.
///
/// So this catches an offset off by a row or a byte, a stride taken from the
/// wrong type, or a shard opened at the wrong tensor. Advice targets are
/// checked separately from reads, which can fault the pages in themselves.
#[test]
#[ignore = "hw: needs the box and the V4.1 split"]
fn hw_engram_rows_match_pread() {
    let engram = open();
    assert_eq!(
        engram.sites().len(),
        2,
        "V4.1-Flash has engram at blk.1 and blk.14"
    );

    for (e, site) in engram.sites().iter().enumerate() {
        let ids = sample(site, 128);
        let fd = File::open(site.path()).unwrap();
        // The reference offset, derived here: header data base + the tensor's
        // own offset + the site's first row in it ([`base_row`]), and a stride of
        // ne[0]/block blocks of ggml's block size.
        let inv = gguf::inventory_of(site.path()).unwrap();
        let t = inv
            .tensors
            .iter()
            .find(|t| t.name == site.name())
            .expect("the site came from this shard's header");
        let (_, block, block_bytes) =
            gguf::ggml_type_info(t.type_id).expect("an engram table type ggml sizes");
        let stride = t.dims[0] / block * block_bytes;
        let base = inv.data_base + t.offset + base_row(&engram, e) * stride;

        let mut want = vec![0u8; stride as usize];
        let mut borrowed: Vec<&[u8]> = Vec::new();

        // Both arms: the advised read and the plain one must agree with the file.
        for prefetched in [false, true] {
            if prefetched {
                site.prefetch(&ids).unwrap();
            }
            site.rows_into(&ids, &mut borrowed).unwrap();
            assert_eq!(borrowed.len(), ids.len(), "{}: rows served", site.name());

            for (&id, got) in ids.iter().zip(&borrowed) {
                let at = base + u64::from(id) * stride;
                fd.read_exact_at(&mut want, at).unwrap();
                assert_eq!(
                    *got,
                    &want[..],
                    "{} row {id} (prefetched {prefetched}): the mapping disagrees with a \
                     pread at the header's offset {at}",
                    site.name(),
                );
            }
        }
    }
}

/// A copied row is the borrowed row.
///
/// The copied path is what a helper thread hands the step thread, so it is the
/// bytes the engine will actually consume — and it is the one path with an
/// arithmetic of its own: `ids.len() * row_bytes` of destination, sliced per
/// row. An off-by-one stride there, or a straddling row copied short, would be
/// invisible to the borrowing gates above. The sample carries the page
/// straddler for exactly that reason.
///
/// The same table read through its split's own mapping ([`SplitTable`], the
/// read Qwen3.8's PLE table takes from the NVMe tier) copies the same bytes.
/// Prefetch runs before the copy, but the copy can fault pages in itself;
/// this comparison checks the copied bytes, not the advice range.
#[test]
#[ignore = "hw: needs the box and the V4.1 split"]
fn hw_engram_copy_rows_matches_row() {
    let engram = open();
    let split = Arc::new(Split::open(gguf::v41::model()).unwrap());

    for (e, site) in engram.sites().iter().enumerate() {
        let ids = sample(site, 64);
        let stride = site.row_bytes() as usize;
        let mut copied = vec![0u8; ids.len() * stride];
        site.copy_rows(&ids, &mut copied).unwrap();

        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(
                &copied[i * stride..(i + 1) * stride],
                site.row(id).unwrap(),
                "{} row {id}: the copy disagrees with the borrow",
                site.name(),
            );
        }

        // The length contract is the other half: a buffer that is not exactly
        // one row per id is an error, never a short copy.
        assert!(
            site.copy_rows(&ids, &mut copied[..ids.len() * stride - 1])
                .is_err(),
            "{}: a short buffer must be refused",
            site.name()
        );

        // The split's table is the whole tensor: a site's id is that many rows past the site's first.
        let table = SplitTable::open(Arc::clone(&split), site.name()).unwrap();
        assert_eq!(table.row_bytes(), site.row_bytes(), "{}", site.name());
        let first = base_row(&engram, e);
        let in_tensor: Vec<u32> = ids
            .iter()
            .map(|&id| u32::try_from(first + u64::from(id)).expect("a tensor row of the table"))
            .collect();
        table.prefetch(&in_tensor).unwrap();
        let mut via_split = vec![0u8; ids.len() * stride];
        table.copy_rows(&in_tensor, &mut via_split).unwrap();
        assert!(
            via_split == copied,
            "{}: the split's mapping copies other bytes than the site's",
            site.name()
        );
        assert!(
            table
                .copy_rows(&in_tensor, &mut via_split[..ids.len() * stride - 1])
                .is_err(),
            "{}: a short buffer must be refused through the split",
            site.name()
        );
    }
}

/// The row stride tiles the tensor exactly, and the last row ends where the
/// header puts it: on the tensor's last byte for the last site a tensor holds.
///
/// What the identity gate above cannot catch: a wrong stride used by *both*
/// sides agrees with itself. This one re-derives the geometry from the header
/// inside the test and compares it against what the crate reports, so the
/// arithmetic has a second witness. A tensor holds one site (the per-site
/// layout) or every site's run of rows, back to back (the concatenated one);
/// the sites that name one tensor tile it together.
#[test]
#[ignore = "hw: needs the box and the V4.1 split"]
fn hw_engram_row_stride_tiles_the_tensor() {
    let engram = open();
    let sites = engram.sites();

    for (e, site) in sites.iter().enumerate() {
        let inv = gguf::inventory_of(site.path()).unwrap();
        let t = inv
            .tensors
            .iter()
            .find(|t| t.name == site.name())
            .expect("the site came from this shard's header");
        let nbytes = t.nbytes.expect("the table's type is in ggml's size table");

        assert_eq!(t.dims.len(), 2, "{}: engram is a 2-D table", site.name());
        let on_tensor: Vec<usize> = (0..sites.len())
            .filter(|&q| sites[q].name() == site.name())
            .collect();
        let rows_on_tensor: u64 = on_tensor.iter().map(|&q| sites[q].rows()).sum();
        assert_eq!(
            rows_on_tensor,
            t.dims[1],
            "{}: the rows of the {} site(s) it holds are the tensor's row count",
            site.name(),
            on_tensor.len()
        );
        assert_eq!(site.type_id(), t.type_id, "{}: row type", site.name());
        // 256 values a row. The two block types the V4.1 files carry, from
        // ggml-common.h's static_asserts, written here rather than read from
        // the size table the crate reads: Q8_0 = 32 values in 34 B, Q3_K = 256
        // values in 110 B.
        let (block, block_bytes) = match t.type_id {
            8 => (32, 34),
            11 => (256, 110),
            ty => panic!("{}: ggml type {ty} is not a V4.1 table type", site.name()),
        };
        assert_eq!(
            site.row_bytes(),
            t.dims[0] / block * block_bytes,
            "{}: row stride from the type's block",
            site.name()
        );
        assert_eq!(
            rows_on_tensor * site.row_bytes(),
            nbytes,
            "{}: {rows_on_tensor} rows x {} B must tile the tensor's {nbytes} B exactly",
            site.name(),
            site.row_bytes(),
        );

        let last_end = site.file_offset((site.rows() - 1) as u32) + site.row_bytes();
        let site_end =
            inv.data_base + t.offset + (base_row(&engram, e) + site.rows()) * site.row_bytes();
        assert_eq!(
            last_end,
            site_end,
            "{}: the site's last row must end where the header puts it",
            site.name()
        );
        if on_tensor.last() == Some(&e) {
            assert_eq!(
                last_end,
                inv.data_base + t.offset + nbytes,
                "{}: the last site's last row must end on the tensor's last byte",
                site.name()
            );
        }
        assert!(
            last_end <= inv.file_len,
            "{}: the table runs past the {} B shard",
            site.name(),
            inv.file_len
        );
    }
}

/// The port's formula, written out a second time from the same constants.
///
/// The gate below compares this against `Hash::rows_into`, the way
/// `hw_engram_rows_match_pread` compares the mapping against a `pread` at an
/// offset it recomputes: asking the crate for both sides would let a wrong
/// stride, a swapped context slot or an off-by-one agree with itself. Read it
/// beside `llama_set_engram_rows` in the port, which is where it comes from.
fn reference_rows(hash: &engram::Hash, site: usize, window: &[u64], out: &mut [u32]) {
    let mult = hash.multipliers(site).unwrap();
    let prime = hash.primes(site).unwrap();
    let offset = hash.offsets(site).unwrap();
    let heads = hash.n_heads();

    let mut rolling = window[0].wrapping_mul(mult[0]);
    for s in 1..hash.n_gram() {
        rolling ^= window[s].wrapping_mul(mult[s]);
        for h in 0..heads {
            let b = (s - 1) * heads + h;
            out[b] = (rolling % prime[b] + offset[b]) as u32;
        }
    }
}

/// The 24 buckets partition the site's table exactly, every id the hash
/// produces is a row of that table, and the ids are the port's own formula.
///
/// Three facts, one contract. The primes sum to the row count the *header*
/// states — a second witness, not a literal — and the offsets are their
/// exclusive prefix sums, so bucket `b` owns `[offset[b], offset[b] + prime[b])`
/// and the intervals tile the table with no gap and no overlap. Given those
/// two, every `offset[b] + rolling % prime[b]` is in range and in its own
/// bucket; the ids drawn here are the third fact, checked rather than argued,
/// because the arithmetic that produces them is the part that can be wrong.
///
/// The windows cover the two shapes that differ: every slot a token inside
/// the map, and a window fresh from a sequence start, where every older slot
/// is pad — the start the port spends one token in. A third of the ids drawn
/// are past the map's end; the map is the whole vocabulary, so each of those
/// is not a token of the model and must be refused by name, with its id and
/// the map's length, never mapped to a value a window could carry.
#[test]
#[ignore = "hw: needs the box and the V4.1 split"]
fn hw_engram_hash_buckets_partition_the_table() {
    let engram = open();
    let hash = engram.hash();
    assert_eq!(
        hash.sites(),
        engram.sites().len(),
        "one site per engram layer the metadata names"
    );

    let n_cols = hash.n_cols();
    assert_eq!(
        n_cols,
        (hash.n_gram() - 1) * hash.n_heads(),
        "buckets are (n_gram - 1) x heads"
    );

    let vocab = hash.token_map().len() as u32;
    let mut draw = Draw(0xB3D0_1CE5);
    let mut ids = vec![0u32; n_cols];

    for (e, site) in engram.sites().iter().enumerate() {
        let primes = hash.primes(e).unwrap();
        let offsets = hash.offsets(e).unwrap();

        assert_eq!(
            hash.partition_rows(e).unwrap(),
            site.rows(),
            "{}: the buckets must cover the table the header describes exactly",
            site.name()
        );
        let mut at = 0u64;
        for (b, (&p, &o)) in primes.iter().zip(offsets).enumerate() {
            assert_ne!(p, 0, "{}: bucket {b} divides by its prime", site.name());
            assert_eq!(
                o,
                at,
                "{}: bucket {b} must start where bucket {} ended",
                site.name(),
                b.wrapping_sub(1)
            );
            at += p;
        }

        // 10,000 draws: two thirds inside the vocabulary, one third past its
        // end, and every hundredth window starting fresh at a sequence start.
        let mut window = vec![hash.pad_id(); hash.n_gram()];
        let mut want = vec![0u32; n_cols];
        for n in 0..10_000u32 {
            if n % 100 == 0 {
                window.fill(hash.pad_id());
            }
            let token = draw.below(u64::from(vocab) * 3 / 2);
            let mapped = match hash.map_token(token) {
                Ok(mapped) if token < vocab => mapped,
                Err(EngramError::TokenPastMap { token: t, map })
                    if t == token && token >= vocab && map == vocab as usize =>
                {
                    continue;
                }
                other => panic!(
                    "context {n}: token {token} against a map of {vocab} entries gave \
                     {other:?}: an id inside the map maps, an id past its end is refused \
                     by name with its id and the map's length"
                ),
            };
            window.rotate_right(1);
            window[0] = mapped;
            hash.rows_into(e, &window, &mut ids).unwrap();
            reference_rows(hash, e, &window, &mut want);
            assert_eq!(
                ids,
                want,
                "{}: context {n} — the crate's ids differ from the formula \
                 re-derived here from the same constants",
                site.name()
            );

            for (b, &id) in ids.iter().enumerate() {
                let lo = offsets[b];
                let hi = lo + primes[b];
                assert!(
                    u64::from(id) >= lo && u64::from(id) < hi,
                    "{}: context {n} bucket {b} produced row {id}, outside its \
                     interval [{lo}, {hi})",
                    site.name(),
                );
                assert!(
                    u64::from(id) < site.rows(),
                    "{}: context {n} bucket {b} produced row {id}, past the \
                     {} the table holds",
                    site.name(),
                    site.rows(),
                );
            }
        }
    }
}

/// `token_map`'s codomain is the compressed vocabulary: it covers `0..=max`
/// with no hole, and its domain is the tokenizer's whole vocabulary.
///
/// A distinct contract from the partition above, and the one the hash's first
/// line rests on. Both halves have a witness inside the same file, so neither
/// is a literal: the domain is checked against `tokenizer.ggml.tokens`, and the
/// codomain's density is checked against itself — a map with a hole would be a
/// compression that lost a slot. The pad a window takes before the sequence
/// starts must itself be inside the codomain, or a sequence start would
/// address a row no trained embedding sits in.
#[test]
#[ignore = "hw: needs the box and the V4.1 split"]
fn hw_engram_token_map_is_the_compressed_vocabulary() {
    let engram = open();
    let hash = engram.hash();
    let map = hash.token_map();

    // The metadata is in shard 1 and the tables are not (blk.1's is in shard 2),
    // so the carrier is found here rather than asked of a site. Finding it the
    // way the crate does would compare the crate against itself.
    let dir = model_dir();
    let mut shards: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
        .collect();
    shards.sort();
    let inv = shards
        .iter()
        .map(|p| gguf::inventory_of(p).unwrap())
        .find(|inv| inv.value("deepseek41.engram.token_map").is_some())
        .unwrap_or_else(|| panic!("no shard under {dir} carries the engram metadata"));
    let Some(gguf::Value::Array(tokens)) = inv.value("tokenizer.ggml.tokens") else {
        panic!("the shard that carries the engram metadata must also carry the vocabulary");
    };
    assert_eq!(
        map.len(),
        tokens.len(),
        "the map is indexed by token id, so it is as wide as the vocabulary"
    );

    let max = *map.iter().max().expect("the map is not empty");
    let mut hit = vec![false; max as usize + 1];
    for &v in map {
        hit[v as usize] = true;
    }
    let holes = hit.iter().filter(|h| !**h).count();
    assert_eq!(
        holes, 0,
        "the codomain 0..={max} must be dense; {holes} of its values are unused, \
         so the map is not a compression of the vocabulary"
    );
    assert!(
        hash.pad_id() <= u64::from(max),
        "pad {} is outside the codomain 0..={max}, so a sequence start would \
         address a row the model never trained",
        hash.pad_id()
    );
}

// ---------------------------------------------------------------------------
// A routed expert stack as a row table: a synthetic file, no model on the box.

/// The synthetic file's tensors, in file order. A filler first, so the stack's
/// bytes start 64 B into the data section and not on a page; the stack's
/// expert is 250 x 7 F32 values, 7,000 B, so no expert starts or ends on a
/// page either.
const PAD: &str = "pad.weight";
const STACK: &str = "blk.0.ffn_gate_exps.weight";
const TABLE: &str = "tab.weight";
const RANK4: &str = "rank4.weight";
const RANK1: &str = "rank1.weight";
const EXPERTS: u64 = 9;
const EXPERT_BYTES: u64 = 250 * 7 * 4;
const TABLE_ROWS: u64 = 20;
const TABLE_ROW_BYTES: u64 = 250 * 4;

/// Deterministic bytes (xorshift64*), so a shifted or short read differs.
fn random_bytes(seed: u64, n: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8
        })
        .collect()
}

/// A scratch directory under the build's own target directory (a disk, so the
/// page-cache advice has pages to act on), removed on drop.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let d = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("engram-{tag}-{}", std::process::id()));
        if d.exists() {
            std::fs::remove_dir_all(&d).unwrap();
        }
        std::fs::create_dir_all(&d).unwrap();
        Scratch(d)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The synthetic one-shard model in `dir`: returns its path and each tensor's
/// bytes, by name.
fn write_synthetic(dir: &std::path::Path) -> (std::path::PathBuf, Vec<(&'static str, Vec<u8>)>) {
    use gguf::write::{Layout, TensorDecl, Writer};
    let f32_tensor = |name: &'static str, dims: &[u64], seed: u64| {
        let nbytes = dims.iter().product::<u64>() * 4;
        (
            TensorDecl {
                name: name.to_string(),
                dims: dims.to_vec(),
                type_id: 0,
                nbytes,
            },
            random_bytes(seed, nbytes),
        )
    };
    let tensors = [
        f32_tensor(PAD, &[13], 1),
        f32_tensor(STACK, &[250, 7, EXPERTS], 2),
        f32_tensor(TABLE, &[250, TABLE_ROWS], 3),
        f32_tensor(RANK4, &[4, 3, 2, 2], 4),
        f32_tensor(RANK1, &[16], 5),
    ];
    let layout = Layout::new(&[], tensors.iter().map(|(d, _)| d.clone()).collect()).unwrap();
    let path = dir.join("synthetic.gguf");
    let mut w = Writer::new(
        std::io::BufWriter::new(File::create(&path).unwrap()),
        layout,
    )
    .unwrap();
    for (d, bytes) in &tensors {
        w.tensor(&d.name, bytes).unwrap();
    }
    w.finish()
        .unwrap()
        .into_inner()
        .unwrap()
        .sync_all()
        .unwrap();
    let named = tensors
        .into_iter()
        .map(|(d, b)| {
            let name: &'static str = [PAD, STACK, TABLE, RANK4, RANK1]
                .into_iter()
                .find(|n| *n == d.name)
                .unwrap();
            (name, b)
        })
        .collect();
    (path, named)
}

/// Where `name`'s first byte is in the file, from the header: the second
/// witness the row bytes are compared at, as `hw_engram_rows_match_pread` does.
fn header_offset(path: &std::path::Path, name: &str) -> u64 {
    let inv = gguf::inventory_of(path).unwrap();
    let t = inv.tensors.iter().find(|t| t.name == name).unwrap();
    inv.data_base + t.offset
}

/// Open `name` of `split` the way a routed stack is read.
fn open_table(split: &Arc<Split>, name: &str) -> Result<SplitTable, EngramError> {
    SplitTable::open_with(Arc::clone(split), name, PageAdvice::Normal)
}

/// Expert `e` of the stack, through the row table, is the bytes the file holds
/// at the header's offset for it.
///
/// What it holds the crate to: the row stride of a 3-D tensor is the bytes of
/// one `[ne0, ne1]` slab, and the rows are the experts, so a stride taken from
/// the first two dims only (a quarter of the bytes here), or from the wrong
/// type, or an id counted from the wrong end, reads other bytes than a `pread`
/// at `data base + offset + e x slab`.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_expert_stack_rows_are_the_files_bytes() {
    let scratch = Scratch::new("stack");
    let (path, tensors) = write_synthetic(&scratch.0);
    let base = header_offset(&path, STACK);
    assert_ne!(
        base % 4096,
        0,
        "the synthetic stack must start off a page boundary, or it does not exercise the rounding"
    );
    let split = Arc::new(Split::open(&path).unwrap());
    let table = open_table(&split, STACK).expect("a 3-D stack opens as a table of experts");
    assert_eq!(table.row_bytes(), EXPERT_BYTES, "one expert is one row");

    let file = File::open(&path).unwrap();
    let stack = &tensors.iter().find(|(n, _)| *n == STACK).unwrap().1;
    let ids: Vec<u32> = (0..EXPERTS as u32).rev().collect();
    let mut copied = vec![0u8; ids.len() * EXPERT_BYTES as usize];
    table.copy_rows(&ids, &mut copied).unwrap();
    for (i, &e) in ids.iter().enumerate() {
        let mut want = vec![0u8; EXPERT_BYTES as usize];
        file.read_exact_at(&mut want, base + u64::from(e) * EXPERT_BYTES)
            .unwrap();
        let got = &copied[i * EXPERT_BYTES as usize..(i + 1) * EXPERT_BYTES as usize];
        assert_eq!(
            got,
            &want[..],
            "expert {e}: the table disagrees with a pread"
        );
        assert_eq!(
            got,
            &stack[e as usize * EXPERT_BYTES as usize..(e as usize + 1) * EXPERT_BYTES as usize],
            "expert {e}: the table disagrees with the bytes the file was written from"
        );
    }
    assert!(
        matches!(
            table.copy_rows(&[EXPERTS as u32], &mut vec![0u8; EXPERT_BYTES as usize]),
            Err(EngramError::RowOutOfRange { id, rows, .. }) if id == EXPERTS as u32 && rows == EXPERTS
        ),
        "an expert id past the stack is refused by name"
    );
}

/// A 2-D table opens and reads as it did before the stack case.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_two_d_table_rows_are_unchanged() {
    let scratch = Scratch::new("table");
    let (path, tensors) = write_synthetic(&scratch.0);
    let base = header_offset(&path, TABLE);
    let split = Arc::new(Split::open(&path).unwrap());
    let table = open_table(&split, TABLE).expect("a 2-D table opens");
    assert_eq!(table.row_bytes(), TABLE_ROW_BYTES);

    let file = File::open(&path).unwrap();
    let source = &tensors.iter().find(|(n, _)| *n == TABLE).unwrap().1;
    let ids: Vec<u32> = vec![0, 7, TABLE_ROWS as u32 - 1];
    let mut copied = vec![0u8; ids.len() * TABLE_ROW_BYTES as usize];
    table.copy_rows(&ids, &mut copied).unwrap();
    for (i, &r) in ids.iter().enumerate() {
        let mut want = vec![0u8; TABLE_ROW_BYTES as usize];
        file.read_exact_at(&mut want, base + u64::from(r) * TABLE_ROW_BYTES)
            .unwrap();
        let got = &copied[i * TABLE_ROW_BYTES as usize..(i + 1) * TABLE_ROW_BYTES as usize];
        assert_eq!(got, &want[..], "row {r}: the table disagrees with a pread");
        assert_eq!(
            got,
            &source[r as usize * TABLE_ROW_BYTES as usize
                ..(r as usize + 1) * TABLE_ROW_BYTES as usize],
            "row {r}: the table disagrees with the bytes the file was written from"
        );
    }
}

/// The model file at `path` of `kvs` and `tensors`, each tensor F32.
fn write_model(
    path: &std::path::Path,
    kvs: &[(String, gguf::Value)],
    tensors: &[(String, Vec<u64>, Vec<u8>)],
) {
    use gguf::write::{Layout, TensorDecl, Writer};
    let decls = tensors
        .iter()
        .map(|(name, dims, bytes)| TensorDecl {
            name: name.clone(),
            dims: dims.clone(),
            type_id: 0,
            nbytes: bytes.len() as u64,
        })
        .collect();
    let mut w = Writer::new(
        std::io::BufWriter::new(File::create(path).unwrap()),
        Layout::new(kvs, decls).unwrap(),
    )
    .unwrap();
    for (name, _, bytes) in tensors {
        w.tensor(name, bytes).unwrap();
    }
    w.finish()
        .unwrap()
        .into_inner()
        .unwrap()
        .sync_all()
        .unwrap();
}

/// Two sites (blocks 1 and 3), two buckets each of a 2-gram hash, rows of
/// 32 f32: site 0 has 3 + 5 rows, site 1 7 + 11.
const CONCAT_PRIMES: [u64; 4] = [3, 5, 7, 11];
const CONCAT_WIDTH: u64 = 32;

/// The same toy Engram in both layouts under `dir`: bloomery's one table a
/// site with the canonical keys, and llama.cpp's one table of both sites'
/// rows with its `ple.*` keys. The rows are the same bytes.
fn write_both_layouts(dir: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    use gguf::Value;
    let kv = |k: &str, v: Value| (format!("deepseek41.{k}"), v);
    let arr = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
    let arch = (
        gguf::GENERAL_ARCHITECTURE.to_string(),
        Value::String("deepseek41".to_string()),
    );
    let rows = [8u64, 18];
    let row_bytes = CONCAT_WIDTH * 4;
    let site_bytes: Vec<Vec<u8>> = rows
        .iter()
        .enumerate()
        .map(|(e, &r)| random_bytes(40 + e as u64, r * row_bytes))
        .collect();
    let mult = [3u64, 5, 7, 9];
    let token_map = [0u64, 1, 2, 3, 1];
    let per_site = dir.join("per-site.gguf");
    write_model(
        &per_site,
        &[
            arch.clone(),
            kv("engram.layer_ids", arr(&[1, 3])),
            kv("engram.head_count", Value::U32(2)),
            kv("engram.max_ngram_size", Value::U32(2)),
            kv("engram.key_length", Value::U32(CONCAT_WIDTH as u32)),
            kv("engram.pad_id", Value::U32(0)),
            kv("engram.multipliers", arr(&mult)),
            kv("engram.primes", arr(&CONCAT_PRIMES)),
            kv("engram.offsets", arr(&[0, 3, 0, 7])),
            kv("engram.token_map", arr(&token_map)),
        ],
        &[
            (
                "blk.1.engram_embd.weight".to_string(),
                vec![CONCAT_WIDTH, rows[0]],
                site_bytes[0].clone(),
            ),
            (
                "blk.3.engram_embd.weight".to_string(),
                vec![CONCAT_WIDTH, rows[1]],
                site_bytes[1].clone(),
            ),
        ],
    );
    let concat = dir.join("concat.gguf");
    write_model(
        &concat,
        &[
            arch,
            kv("ple.layers", arr(&[1, 3])),
            kv("ple.heads_per_ngram", Value::U32(2)),
            kv("ple.ngram_size", Value::U32(2)),
            kv(
                "embedding_length_per_layer_input",
                Value::U32(CONCAT_WIDTH as u32),
            ),
            kv("engram.pad_token_id", Value::U32(0)),
            kv("ple.layer_multipliers", arr(&mult)),
            kv("ple.head_vocab_sizes", arr(&CONCAT_PRIMES)),
            kv("ple.head_offsets", arr(&[0, 3, 8, 15])),
            kv("engram.token_map", arr(&token_map)),
        ],
        &[(
            "per_layer_token_embd.weight".to_string(),
            vec![CONCAT_WIDTH, rows[0] + rows[1]],
            site_bytes.concat(),
        )],
    );
    (per_site, concat)
}

/// llama.cpp's concatenated table opens as the same sites as bloomery's one
/// table a site: each site's row count, and every row of it the same bytes
/// under the same id — site 1's rows read from its base row in the one
/// table — and the same hash. Mutant: a site that ignores its base row reads
/// site 0's rows for site 1.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_concatenated_sites_are_the_per_site_tables() {
    let scratch = Scratch::new("concat");
    let (per_site, concat) = write_both_layouts(&scratch.0);
    let a = Engram::open([&per_site]).expect("the per-site layout opens");
    let b = Engram::open([&concat]).expect("the concatenated layout opens");
    let (ha, hb) = (a.hash(), b.hash());
    assert_eq!((ha.layer_ids(), ha.n_cols()), (hb.layer_ids(), hb.n_cols()));
    for e in 0..2 {
        let per = |h: &engram::Hash| {
            (
                h.primes(e).unwrap().to_vec(),
                h.offsets(e).unwrap().to_vec(),
                h.multipliers(e).unwrap().to_vec(),
            )
        };
        assert_eq!(per(ha), per(hb), "site {e}: the two key sets are one hash");
    }
    assert_eq!(a.sites().len(), 2);
    for (e, (x, y)) in a.sites().iter().zip(b.sites()).enumerate() {
        assert_eq!(
            (x.rows(), x.row_bytes()),
            (y.rows(), y.row_bytes()),
            "site {e}"
        );
        assert_eq!(y.name(), "per_layer_token_embd.weight");
        for id in 0..x.rows() as u32 {
            assert_eq!(x.row(id).unwrap(), y.row(id).unwrap(), "site {e} row {id}");
        }
        let past = x.rows() as u32;
        assert!(
            matches!(y.row(past), Err(EngramError::RowOutOfRange { .. })),
            "site {e}"
        );
    }
    let base = header_offset(&concat, "per_layer_token_embd.weight");
    assert_eq!(b.sites()[1].file_offset(0), base + 8 * CONCAT_WIDTH * 4);
}

/// A table in bloomery's F8 rows (a private type the split sizes, one byte a
/// value) opens with rows of its width in bytes, each the file's bytes.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_f8_rows_table_reads_rows_of_its_width() {
    use gguf::write::{Layout, TensorDecl, Writer};
    let scratch = Scratch::new("f8");
    let path = scratch.0.join("f8.gguf");
    let source = random_bytes(6, 160 * 9);
    let decl = TensorDecl {
        name: TABLE.to_string(),
        dims: vec![160, 9],
        type_id: gguf::GgmlType::F8E4M3_ROWS.as_u32(),
        nbytes: 160 * 9,
    };
    let mut w = Writer::new(
        File::create(&path).unwrap(),
        Layout::new(&[], vec![decl]).unwrap(),
    )
    .unwrap();
    w.tensor(TABLE, &source).unwrap();
    w.finish().unwrap().sync_all().unwrap();
    let split = Arc::new(Split::open(&path).unwrap());
    let table = open_table(&split, TABLE).expect("an F8 rows table opens");
    assert_eq!(table.row_bytes(), 160);
    let ids = [8u32, 0, 3];
    let mut copied = vec![0u8; ids.len() * 160];
    table.copy_rows(&ids, &mut copied).unwrap();
    for (got, &r) in copied.as_chunks::<160>().0.iter().zip(&ids) {
        assert_eq!(&got[..], &source[r as usize * 160..][..160], "row {r}");
    }
}

/// A tensor that is neither a 2-D table nor a 3-D stack is refused, and the
/// refusal names the tensor and its dims.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_refuses_other_ranks_by_name() {
    let scratch = Scratch::new("rank");
    let (path, _) = write_synthetic(&scratch.0);
    let split = Arc::new(Split::open(&path).unwrap());
    for (name, dims) in [(RANK4, vec![4u64, 3, 2, 2]), (RANK1, vec![16u64])] {
        match open_table(&split, name) {
            Err(EngramError::NotATable {
                name: n, dims: d, ..
            }) => {
                assert_eq!(n, name);
                assert_eq!(d, dims, "{name}: the refusal carries the header's dims");
            }
            Err(other) => panic!("{name}: refused as {other:?}, not by name as NotATable"),
            Ok(_) => panic!("{name}: a tensor of rank {} opened as a table", dims.len()),
        }
    }
}

/// An eviction leaves none of the named experts' pages in the page cache, a
/// prefetch and populate leave all of them, an eviction that names an id past
/// the stack drops nothing, and the file range a row names is where the
/// header puts it.
///
/// The drop is checked by `mincore`, which reports the page cache of a file
/// mapping to the file's owner (the box's gates run as the owner).
/// `posix_fadvise(DONTNEED)` drops only the folios that lie whole inside its
/// range, and a page-cache folio starts at a multiple of its own size, so the
/// check rests on three premises. The page is 4 KiB, and the stack's whole
/// pages are bytes [0, 64 KiB) of the file, so a folio of the file's write of
/// up to 64 KiB lies whole inside them or outside: both are asserted first.
/// The pages a populate reads back are single-page folios, so each run's
/// whole pages drop with it, its edge pages included. The first set goes in
/// reversed, so its run comes only from sorting; the second holds a run of
/// three between two single experts.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_expert_stack_evicts_and_reads_back() {
    let scratch = Scratch::new("evict");
    let (path, _) = write_synthetic(&scratch.0);
    let base = header_offset(&path, STACK);
    let split = Arc::new(Split::open(&path).unwrap());
    let table = open_table(&split, STACK).unwrap();
    let all: Vec<u32> = (0..EXPERTS as u32).rev().collect();
    let ids = [0u32, 3, 4, 5, 8];

    for &id in &all {
        assert_eq!(
            table.file_range(id).unwrap(),
            (base + u64::from(id) * EXPERT_BYTES, EXPERT_BYTES),
            "expert {id}: its range in the file"
        );
    }
    assert!(
        matches!(
            table.file_range(EXPERTS as u32),
            Err(EngramError::RowOutOfRange { .. })
        ),
        "a range past the stack is refused by name"
    );

    let page = table.page_bytes();
    assert_eq!(page, 4096, "the clause rests on 4 KiB pages");
    let whole = |id: u32| {
        let (at, len) = table.file_range(id).unwrap();
        (at / page * page, (at + len).div_ceil(page) * page)
    };
    assert_eq!(
        (whole(0).0, whole(EXPERTS as u32 - 1).1),
        (0, 64 << 10),
        "the clause rests on the stack's whole pages being bytes [0, 64 KiB) of the file"
    );
    let pages = |ids: &[u32]| -> u64 {
        ids.iter()
            .map(|&id| {
                let (first, end) = whole(id);
                (end - first) / page
            })
            .sum()
    };
    let kept = |ids: &[u32]| -> Vec<u32> {
        ids.iter()
            .copied()
            .filter(|&id| table.resident_pages(&[id]).unwrap().resident > 0)
            .collect()
    };

    table.evict_rows(&all).unwrap();
    let cold = table.resident_pages(&all).unwrap();
    assert_eq!(
        cold.total,
        pages(&all),
        "a row spans the whole pages its file range rounds out to"
    );
    assert_eq!(
        cold.resident,
        0,
        "after an eviction of the stack no page of it is in the page cache ({} of {}; experts that kept a page: {:?})",
        cold.resident,
        cold.total,
        kept(&all)
    );
    assert_eq!(table.resident_rows(&all).unwrap(), 0);

    table.prefetch(&ids).unwrap();
    table.populate(&ids).unwrap();
    let warm = table.resident_pages(&ids).unwrap();
    assert_eq!(
        warm.total,
        pages(&ids),
        "the named experts' whole pages are counted"
    );
    assert_eq!(
        warm.resident, warm.total,
        "after a populate every page of the named experts is resident"
    );
    assert_eq!(table.resident_rows(&ids).unwrap(), ids.len() as u64);

    table.evict_rows(&ids).unwrap();
    let again = table.resident_pages(&ids).unwrap();
    assert_eq!(
        again.resident,
        0,
        "the experts just read are dropped again, their runs' edge pages included ({} of {}; experts that kept a page: {:?})",
        again.resident,
        again.total,
        kept(&ids)
    );

    table.prefetch(&[4]).unwrap();
    table.populate(&[4]).unwrap();
    assert_eq!(table.resident_rows(&[4]).unwrap(), 1);
    assert!(
        matches!(
            table.evict_rows(&[4, EXPERTS as u32]),
            Err(EngramError::RowOutOfRange { .. })
        ),
        "an eviction past the stack is refused by name"
    );
    assert_eq!(
        table.resident_rows(&[4]).unwrap(),
        1,
        "a refused eviction drops nothing, not even the expert named ahead of the bad id"
    );

    let neighbour = open_table(&split, TABLE).unwrap();
    let neighbour_ids = [0, TABLE_ROWS as u32 - 1];
    table.populate(&all).unwrap();
    neighbour.populate(&neighbour_ids).unwrap();
    assert_eq!(table.resident_rows(&all).unwrap(), all.len() as u64);
    assert_eq!(neighbour.resident_rows(&neighbour_ids).unwrap(), 2);
    table.evict_shard().unwrap();
    assert_eq!(
        table.resident_pages(&all).unwrap().resident,
        0,
        "the whole-shard eviction drops every expert's pages"
    );
    assert_eq!(
        neighbour.resident_pages(&neighbour_ids).unwrap().resident,
        0,
        "the whole-shard eviction also drops mapped pages beyond the stack"
    );
}

/// A direct handle reads the file's bytes at an aligned offset into an aligned
/// buffer, carries the `O_DIRECT` flag, and a path that is not there is
/// refused by name.
#[cfg_attr(
    target_os = "linux",
    ignore = "hw: the box's disk-backed target directory"
)]
#[cfg_attr(
    not(any(target_os = "linux", windows)),
    ignore = "the platform has no direct-open flag to read back"
)]
#[test]
fn hw_engram_open_direct_reads_the_files_bytes() {
    let scratch = Scratch::new("direct");
    let (path, _) = write_synthetic(&scratch.0);
    let direct = engram::open_direct(&path).expect("a file on a disk opens for direct reads");

    // Linux names a descriptor's open flags in /proc/self/fdinfo; Windows has
    // no read-back, and its unbuffered handle is proved by the aligned read
    // below, which an unaligned one would refuse.
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let fdinfo =
            std::fs::read_to_string(format!("/proc/self/fdinfo/{}", direct.as_raw_fd())).unwrap();
        let flags = fdinfo
            .lines()
            .find_map(|l| l.strip_prefix("flags:"))
            .map(|v| u32::from_str_radix(v.trim(), 8).unwrap())
            .expect("fdinfo names the open flags");
        let direct_flag = os::DIRECT_FLAG.expect("this platform has a direct-open flag");
        assert_ne!(
            flags & direct_flag,
            0,
            "the handle carries the direct flag: flags {flags:o}"
        );
    }

    let align = engram::DIRECT_ALIGN;
    let mut backing = vec![0u8; 2 * align];
    let off = backing.as_ptr().align_offset(align);
    let buf = &mut backing[off..off + align];
    direct.read_exact_at(buf, 0).unwrap();
    let mut want = vec![0u8; align];
    File::open(&path)
        .unwrap()
        .read_exact_at(&mut want, 0)
        .unwrap();
    assert_eq!(
        &buf[..],
        &want[..],
        "an aligned direct read returns the file's first block"
    );

    let missing = scratch.0.join("absent.gguf");
    assert!(
        matches!(engram::open_direct(&missing), Err(EngramError::OpenDirect { path, .. }) if path == missing),
        "a path that is not there is refused by name, carrying the path"
    );
}

/// A [`engram::direct::DirectFile`] opens with the probe read, reads an
/// aligned span's bytes at the skew the span's own start leaves, returns
/// fewer bytes than asked where the file ends inside the span, and refuses
/// an unaligned buffer or offset by name; the buffered handle reads the
/// same bytes through the page cache.
#[test]
#[ignore = "hw: the box's disk-backed target directory"]
fn hw_engram_direct_file_reads_aligned_spans() {
    use engram::direct::{DIRECT_ALIGN, DirectFile, aligned_span};
    let scratch = Scratch::new("direct-file");
    let (path, _) = write_synthetic(&scratch.0);

    let file = DirectFile::open(&path).expect("a disk-backed file opens and probes");
    assert!(file.is_direct());

    // One expert's aligned span, read at the skew into an aligned window —
    // the shape every arena fill uses.
    let (at, len) = (37 * 512 + 17, 4096 + 100);
    let (start, span, _) = aligned_span(at as u64, len as u64);
    let mut backing = vec![0u8; span + DIRECT_ALIGN];
    let off = backing.as_ptr().align_offset(DIRECT_ALIGN);
    let skew = at as usize - start as usize;
    let window = &mut backing[off..off + span];
    let got = file
        .read_span(window, start)
        .expect("an aligned span reads");
    assert_eq!(got, span, "the span is inside the file");
    let mut want = vec![0u8; len];
    File::open(&path)
        .unwrap()
        .read_exact_at(&mut want, at as u64)
        .unwrap();
    assert_eq!(
        &window[skew..skew + len],
        &want[..],
        "the bytes at the span's skew are the file's at the caller's offset"
    );

    // The file ends inside this span: fewer bytes than asked, not an error.
    let end = std::fs::metadata(&path).unwrap().len();
    let (last, span, _) = aligned_span(end - 1, 1);
    let mut tail = vec![0u8; span + DIRECT_ALIGN];
    let off = tail.as_ptr().align_offset(DIRECT_ALIGN);
    let got = file
        .read_span(&mut tail[off..off + span], last)
        .expect("a span the file ends inside reads what is there");
    assert_eq!(
        got,
        (end - last) as usize,
        "the read stops at the file's end, inside the last block"
    );

    // An unaligned buffer or offset is a named refusal, never a silent read.
    let mut mis = vec![0u8; 2 * DIRECT_ALIGN];
    let off = mis.as_ptr().align_offset(DIRECT_ALIGN);
    assert!(
        matches!(
            file.read_span(&mut mis[off + 1..off + 1 + DIRECT_ALIGN], 0),
            Err(EngramError::DirectUnaligned { .. })
        ),
        "an unaligned buffer is refused by name"
    );
    assert!(
        matches!(
            file.read_span(&mut mis[off..off + DIRECT_ALIGN], 1),
            Err(EngramError::DirectUnaligned { .. })
        ),
        "an unaligned offset is refused by name"
    );
    assert!(
        matches!(
            file.read_span(&mut mis[off..off + DIRECT_ALIGN / 2], 0),
            Err(EngramError::DirectUnaligned { .. })
        ),
        "an unaligned length is refused by name"
    );

    // The buffered handle takes any buffer and reads the same bytes.
    let buffered = DirectFile::open_buffered(&path).expect("a plain open");
    assert!(!buffered.is_direct());
    let mut one = [7u8; 1];
    buffered
        .read_span(&mut one, 3)
        .expect("any buffer, buffered");
    let mut want = [0u8; 1];
    File::open(&path)
        .unwrap()
        .read_exact_at(&mut want, 3)
        .unwrap();
    assert_eq!(one, want);
}
