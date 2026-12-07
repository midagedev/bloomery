//! The second review's findings 1 and 2 (2026-12-07, k1fix2): what a listing holds, whatever a file says of
//! itself. The allocation meter of the parent module counts the bytes this thread holds at once.
//!
//! The bound these tests hold the reader to, derived from the code and measured here: the reader holds the
//! manifest's text (1x), then the text of its `entries` beside it (the 2x peak of every refusal), then drops
//! the first and holds the entries as they are parsed. An entry of the least text a valid entry has (190 bytes)
//! becomes an `Entry` and its digest string, so the densest valid manifest holds about 3x its size at its peak,
//! and no input holds more than [`PEAK_FACTOR`] times: 64 MiB for a manifest at its cap.

use super::*;

/// The most a listing of one file holds at its peak, in manifests' sizes.
const PEAK_FACTOR: usize = 4;

/// The size the worst manifests are made to: just under [`MANIFEST_MAX`] (a larger trailer is refused unread).
const WORST: usize = (MANIFEST_MAX as usize) - (4 << 10);

/// Runs `f`: what it returned, the most bytes this thread held at once, and what it still holds at the end.
fn peak_and_live<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    LIVE.with(|live| live.set(0));
    PEAK.with(|peak| peak.set(0));
    ON.with(|on| on.set(true));
    let out = f();
    ON.with(|on| on.set(false));
    (out, PEAK.with(Cell::get), LIVE.with(Cell::get))
}

/// A file whose manifest is `entries` replaced by `entries_text` (the key's value), the rest as a save made it.
fn with_entries(s: &Scratch, name: &str, entries_text: String) -> PathBuf {
    craft(s, name, |text| {
        let at = text.find("\"entries\":").expect("the entries key");
        format!("{}\"entries\":{entries_text}}}", &text[..at])
    })
    .0
}

/// A file of `n` entries that are valid in every way and as small as an entry can be (a prompt entry of no
/// bytes: its frame is all it takes of the file, 8 bytes), in a layout that is right: the densest valid
/// manifest, and the most a reader holds per byte of manifest text.
pub(super) fn dense_valid(s: &Scratch, name: &str, n: usize) -> PathBuf {
    let path = craft(s, name, |text| text).0;
    let bytes = fs::read(&path).unwrap();
    let text = String::from_utf8(bytes[manifest_start(&bytes)..bytes.len() - 20].to_vec()).unwrap();
    let at = text.find("\"entries\":").unwrap();
    let digest = entry_digest(0, 0, &[], &[]);
    let mut m = String::with_capacity(n * 190 + 1024);
    m.push_str(&text[..at]);
    m.push_str("\"entries\":[");
    for k in 0..n {
        if k > 0 {
            m.push(',');
        }
        let off = HEADER_LEN + FRAME_LEN * (k as u64 + 1);
        m.push_str(&format!(
            "{{\"kind\":\"prompt\",\"slot\":null,\"tokens\":0,\"off\":{off},\"len\":0,\"media\":[],\"chunk_crc32\":[],\"digest\":\"{digest}\",\"pinned\":false}}"
        ));
    }
    m.push_str("]}");
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend(std::iter::repeat_n(0u8, n * 8));
    let start = out.len();
    set_manifest(&mut out, start, m.as_bytes());
    fs::write(&path, out).unwrap();
    path
}

/// A bare slot file of `count` image spans in `count` positions (sparse: its bytes are zeros the file system
/// holds no blocks for), the shape of the review's 18 MB files.
fn sparse_bare(path: &Path, count: u64) {
    let mut f = File::create(path).unwrap();
    let mut head = Vec::new();
    head.extend_from_slice(&slotfile::MAGIC);
    head.extend_from_slice(&slotfile::VERSION.to_le_bytes());
    head.extend_from_slice(&8u32.to_le_bytes());
    head.extend_from_slice(&count.to_le_bytes());
    f.write_all(&head).unwrap();
    let ids_end = 24 + 4 * count;
    f.set_len(ids_end + 8 + 48 * count).unwrap();
    f.seek(SeekFrom::Start(ids_end)).unwrap();
    f.write_all(&count.to_le_bytes()).unwrap();
}

/// The worst inputs the review made of a manifest at its cap, each a refusal (or the densest valid file) held
/// to [`PEAK_FACTOR`] times its size: the 306 MB case (`entries` and `media` as lists of `1`) now peaks at 2x.
#[test]
fn the_worst_manifests_allocate_a_bounded_multiple_of_their_size() {
    let s = Scratch::new("worst");
    let cases: [(&str, PathBuf, &str); 4] = [
        (
            "entries: a list of 1s",
            with_entries(&s, "arr1", format!("[{}1]", "1,".repeat(WORST / 2))),
            "entries[0]: expected an object",
        ),
        (
            "entries: a list of {}",
            with_entries(&s, "objs", format!("[{}{{}}]", "{},".repeat(WORST / 3))),
            "entries[0].kind: missing",
        ),
        (
            "media: a list of 1s",
            craft(&s, "media1", |t| {
                t.replacen(
                    "\"media\":[]",
                    &format!("\"media\":[{}1]", "1,".repeat(WORST / 2)),
                    1,
                )
            })
            .0,
            "entries[0].media[0]: expected an object",
        ),
        (
            "a million distinct keys",
            craft(&s, "keys", |text| {
                let mut o = String::from("{");
                let mut i = 0usize;
                while o.len() < WORST {
                    o.push_str(&format!("\"{i}\":0,"));
                    i += 1;
                }
                o.push_str(&text[1..]);
                o
            })
            .0,
            "unknown key",
        ),
    ];
    for (what, path, reason) in cases {
        let mlen = usize::try_from(manifest_len_of(&path)).unwrap();
        assert!(
            mlen > WORST && u64::try_from(mlen).unwrap() <= MANIFEST_MAX,
            "{what}"
        );
        let (r, peak) = peak_bytes(|| CacheFile::list(&path));
        let (_, _, _, d) = corrupt_parts(refused(r));
        assert!(
            matches!(&d, Defect::Manifest(m) if m.contains(reason)),
            "{what}: {d:?}"
        );
        eprintln!(
            "{what}: manifest {mlen} bytes, peak {peak} = {:.2}x",
            peak as f64 / mlen as f64
        );
        assert!(
            peak < PEAK_FACTOR * mlen,
            "{what}: a manifest of {mlen} bytes held {peak} at its peak"
        );
    }
    // The densest valid manifest: every byte of it is entries, 88,000 of them.
    let path = dense_valid(&s, "dense", WORST / 190);
    let mlen = usize::try_from(manifest_len_of(&path)).unwrap();
    let (r, peak, live) = peak_and_live(|| CacheFile::list(&path));
    let listing = r.unwrap();
    eprintln!(
        "{} valid entries: manifest {mlen} bytes, peak {peak} = {:.2}x, held after {live} = {:.2}x",
        listing.entry_count(),
        peak as f64 / mlen as f64,
        live as f64 / mlen as f64
    );
    assert!(listing.entry_count() > 80_000);
    assert!(peak < PEAK_FACTOR * mlen, "{peak} for {mlen}");
}

/// What a listing says it holds ([`held_bytes`]) is not less than what a metered allocator counts it holds, and
/// not far more: the number a page charges is the number it must keep under its budget. Three shapes: the densest
/// entries, a manifest of messages, a bare file's span table.
#[test]
fn what_a_listing_says_it_holds_is_what_it_holds() {
    let s = Scratch::new("held");
    let dense = dense_valid(&s, "dense", 20_000);
    let heavy = craft(&s, "heavy", |text| {
        text.replacen(
            ENTRY_TAIL,
            &format!(
                "\"pinned\":false,\"messages\":{}}}]}}",
                numbers_text(3 << 20)
            ),
            1,
        )
    })
    .0;
    let bare = s.path("bare.bin");
    sparse_bare(&bare, 50_000);
    for (what, path) in [("dense", dense), ("messages", heavy), ("bare", bare)] {
        let (l, _, live) = peak_and_live(|| CacheFile::list(&path).unwrap());
        let says = usize::try_from(held_bytes(&l)).unwrap();
        eprintln!("{what}: held_bytes {says}, the meter {live}");
        assert!(says >= live, "{what}: says {says}, holds {live}");
        assert!(
            says <= live + live / 8 + 4096,
            "{what}: says {says}, holds {live}: the page would be charged for bytes it does not hold"
        );
    }
}

/// Finding 1: a bare slot file's span table is charged to the page (`8 + 48 * count`) and its `count` is held to
/// [`MEDIA_MAX`], the largest context over the smallest image. The review's 24 files of 349,000 spans (18 MB
/// each, 424 MB held) are refused by name at no cost; 24 files at the cap are charged, so a page holds what its
/// budget says and the rest is left to the next page.
#[test]
fn a_bare_files_span_table_is_charged_and_capped() {
    // The cap's derivation: 1 Mi positions, an image of 8 tokens at least.
    assert_eq!(MEDIA_MAX, (1 << 20) / 8);
    assert_eq!(MEDIA_MAX, 131_072);
    let table = |count: u64| 8 + 48 * count;
    let s = Scratch::new("bare-cap");
    let root = s.root();
    for i in 0..24 {
        sparse_bare(&s.path(&format!("big{i:02}.bin")), 349_000);
    }
    let (page, peak) = peak_bytes(|| root.list().unwrap());
    assert_eq!(
        (page.files.len(), page.next.clone(), page.charged),
        (24, None, 0)
    );
    for l in &page.files {
        let (_, _, _, d) = corrupt_parts(l.listing.as_ref().map(drop).unwrap_err_ref());
        assert!(
            matches!(&d, Defect::EntryHeader(m) if m.contains("349000") && m.contains("131072")),
            "{d:?}"
        );
    }
    assert!(peak < 1 << 20, "24 refused files held {peak} bytes");

    // One at the cap lists, and is charged its table; 24 of them are held to the page's budget.
    let s = Scratch::new("bare-at-cap");
    let root = s.root();
    let cap = u64::try_from(MEDIA_MAX).unwrap();
    for i in 0..24 {
        sparse_bare(&s.path(&format!("cap{i:02}.bin")), cap);
    }
    let one = root.list_within(1, u64::MAX, None).unwrap();
    assert_eq!(one.files.len(), 1);
    // A file is charged its span table and the few bytes of the listing around it (40 measured), no more.
    assert!(one.charged >= table(cap), "{}", one.charged);
    assert!(one.charged <= table(cap) + 64, "{}", one.charged);
    let budget = 10 * one.charged;
    let (page, peak) = peak_bytes(|| root.list_within(LIST_FILES_MAX, budget, None).unwrap());
    eprintln!(
        "24 files of {cap} spans, a budget of {budget}: {} listed, charged {}, peak {peak}",
        page.files.len(),
        page.charged
    );
    assert_eq!(
        page.files.len(),
        10,
        "ten files' charges fit ten files' charges"
    );
    assert!(page.charged <= budget);
    assert_eq!((page.truncated, page.unread), (true, 0));
    assert_eq!(page.next.as_deref(), Some("cap09.bin"));
    // The page held what it charged, and one table more in flight (the bytes read, then the spans made of them).
    assert!(
        u64::try_from(peak).unwrap() <= page.charged + 2 * table(cap),
        "{peak} held for {} charged",
        page.charged
    );
    // The pages that follow hold the rest, each file once.
    let mut seen = page
        .files
        .iter()
        .map(|l| l.file_name.clone())
        .collect::<Vec<_>>();
    let mut next = page.next;
    while let Some(after) = next {
        let page = root
            .list_within(LIST_FILES_MAX, budget, Some(&after))
            .unwrap();
        seen.extend(page.files.iter().map(|l| l.file_name.clone()));
        next = page.next;
    }
    let want: Vec<String> = (0..24).map(|i| format!("cap{i:02}.bin")).collect();
    assert_eq!(seen, want);
}

/// A reference into a `Result<_, CacheError>` for the error a refused listing holds.
trait ErrRef {
    fn unwrap_err_ref(self) -> CacheError;
}

impl ErrRef for Result<(), &CacheError> {
    fn unwrap_err_ref(self) -> CacheError {
        match self {
            Ok(()) => panic!("listed"),
            Err(CacheError::Corrupt {
                offset,
                entry,
                chunk,
                defect,
            }) => CacheError::Corrupt {
                offset: *offset,
                entry: *entry,
                chunk: *chunk,
                defect: defect.clone(),
            },
            Err(other) => panic!("not corrupt: {other}"),
        }
    }
}

/// A page of files at the manifest cap holds what its budget admits and one file in flight: a file is admitted
/// on the bytes it reads (its manifest's length) and charged what its listing holds once it is parsed (more:
/// 1.49 of the manifest at the densest), a file that does not fit what is left ends the page before it is
/// read, and the last file admitted can carry the charge past the budget by what it holds beyond what it read,
/// once: a page holds the budget and at most one manifest more, and its peak adds one file in flight. Four
/// files of 88,000 valid entries each (16.6 MB of manifest, 24.6 MB held).
#[test]
fn a_page_of_files_at_the_cap_holds_the_budget_and_one_file_in_flight() {
    let s = Scratch::new("page-peak");
    let root = s.root();
    for i in 0..4 {
        dense_valid(&s, &format!("d{i}"), WORST / 190);
    }
    let mlen = usize::try_from(manifest_len_of(&s.path("d0.bcache"))).unwrap();
    let limit = |page: &FolderListing, peak: usize, budget: u64| {
        assert!(
            page.charged <= budget + u64::try_from(mlen).unwrap(),
            "charged {} for a budget of {budget}",
            page.charged
        );
        assert!(
            peak <= usize::try_from(page.charged).unwrap() + PEAK_FACTOR * mlen,
            "peak {peak}: charged {} and one file's {PEAK_FACTOR}x {mlen}",
            page.charged
        );
    };
    // A budget two files fill and a third does not fit: two listed, two left, the cursor after the second.
    let budget = 56 << 20;
    let (page, peak) = peak_bytes(|| root.list_within(LIST_FILES_MAX, budget, None).unwrap());
    eprintln!(
        "{} files of {mlen} bytes of manifest: charged {}, peak {peak} (budget {budget})",
        page.files.len(),
        page.charged
    );
    assert_eq!(page.files.len(), 2);
    assert_eq!((page.truncated, page.unread), (true, 2));
    assert_eq!(page.next.as_deref(), Some("d1.bcache"));
    assert!(page.charged <= budget);
    limit(&page, peak, budget);
    let rest = root
        .list_within(LIST_FILES_MAX, budget, page.next.as_deref())
        .unwrap();
    let names: Vec<_> = rest.files.iter().map(|l| l.file_name.as_str()).collect();
    assert_eq!(names, ["d2.bcache", "d3.bcache"]);
    assert_eq!((rest.truncated, rest.next), (false, None));
    // A budget with room for the third file's manifest and not for what it holds: the third is admitted, and
    // the charge passes the budget by its excess, which is less than its manifest; the fourth is not admitted.
    let budget = 64 << 20;
    let (page, peak) = peak_bytes(|| root.list_within(LIST_FILES_MAX, budget, None).unwrap());
    eprintln!(
        "{} files: charged {} for a budget of {budget}, peak {peak}",
        page.files.len(),
        page.charged
    );
    assert_eq!(page.files.len(), 3);
    assert!(page.charged > budget, "the overshoot this test is for");
    assert_eq!(page.next.as_deref(), Some("d2.bcache"));
    limit(&page, peak, budget);
}
