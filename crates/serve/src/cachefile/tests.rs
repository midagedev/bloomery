use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::fs::OpenOptions;
use std::sync::atomic::AtomicBool;

use super::*;

// ------------------------------------------------------ allocation meter

/// Counts the bytes the measuring thread holds: the test binary's allocator, which adds a thread-local sum
/// beside every call (nothing is counted until a test turns its own thread on).
struct Metered;

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

fn note(delta: isize) {
    let _ = ON.try_with(|on| {
        if on.get() {
            let _ = LIVE.try_with(|live| {
                let now = live.get().saturating_add_signed(delta);
                live.set(now);
                let _ = PEAK.try_with(|peak| peak.set(peak.get().max(now)));
            });
        }
    });
}

// SAFETY: every call is `System`'s own; the thread-local sums read and write plain integers.
unsafe impl GlobalAlloc for Metered {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, passed on unchanged.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            note(isize::try_from(layout.size()).unwrap_or(isize::MAX));
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout, passed on unchanged.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            note(isize::try_from(layout.size()).unwrap_or(isize::MAX));
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` and `layout` are the pair the caller got from this allocator.
        unsafe { System.dealloc(ptr, layout) };
        note(-isize::try_from(layout.size()).unwrap_or(isize::MAX));
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr` and `layout` are the pair the caller got from this allocator.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            let (new, old) = (
                isize::try_from(new_size).unwrap_or(isize::MAX),
                isize::try_from(layout.size()).unwrap_or(isize::MAX),
            );
            note(new - old);
        }
        p
    }
}

#[global_allocator]
static METER: Metered = Metered;

/// Runs `f` and returns what it returned and the most bytes this thread held at once while it ran, counted
/// from zero at the start (what `f` already held is not in it; what it frees of that only lowers the count).
fn peak_bytes<T>(f: impl FnOnce() -> T) -> (T, usize) {
    LIVE.with(|live| live.set(0));
    PEAK.with(|peak| peak.set(0));
    ON.with(|on| on.set(true));
    let out = f();
    ON.with(|on| on.set(false));
    (out, PEAK.with(Cell::get))
}

/// Runs `f` and returns what it returned and the bytes this thread allocated in it and still holds, with
/// [`peak_bytes`]'s count.
pub(crate) fn allocated<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let (out, _) = peak_bytes(f);
    (out, LIVE.with(Cell::get))
}

type Edit = fn(&mut Value);

// ---------------------------------------------------------------- fixtures

/// A folder of its own under the temp folder, removed when the test ends.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let dir =
            std::env::temp_dir().join(format!("bloomery-cachefile-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("a scratch folder");
        Scratch(dir)
    }

    fn root(&self) -> CacheRoot {
        CacheRoot::new(&self.0).expect("a root")
    }

    fn path(&self, file_name: &str) -> PathBuf {
        self.root().dir().join(file_name)
    }

    /// The names in the folder, sorted.
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(&self.0)
            .expect("the folder")
            .map(|e| {
                e.expect("an entry")
                    .file_name()
                    .into_string()
                    .expect("UTF-8")
            })
            .collect();
        names.sort();
        names
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn plenty(_: &Path) -> Result<u64, os::OsError> {
    Ok(u64::MAX)
}

fn scarce(_: &Path) -> Result<u64, os::OsError> {
    Ok(1 << 20)
}

fn identity() -> Identity {
    Identity {
        family: "qwen38".to_owned(),
        arch: "qwen3next".to_owned(),
        quant: "Q4_K_M".to_owned(),
        n_vocab: 8,
        digest: "sha256:aaaa".to_owned(),
        shards: vec![10, 20],
        ctx: 4096,
        ctx_grows: false,
        encoder: None,
        state_format: "BLMQ38SQ:3".to_owned(),
    }
}

fn build() -> Build {
    Build {
        version: "0.4.6".to_owned(),
        git: "abc123".to_owned(),
    }
}

fn opts() -> SaveOptions {
    let mut o = SaveOptions::new(1 << 20);
    o.created_unix = 1_700_000_000;
    o.free_probe = plenty;
    o
}

/// `n` bytes that differ from place to place and from `seed` to `seed`.
fn body(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| u8::try_from((i * 31 + seed) % 251).expect("below 251"))
        .collect()
}

fn span(at: usize, len: usize, key: u8) -> MediaSpan {
    MediaSpan {
        at,
        len,
        key: ImageKey([key; 32]),
    }
}

/// `n` ids below the vocabulary of 8, and the image spans `media`.
fn held(n: usize, media: Vec<MediaSpan>) -> Held {
    Held {
        ids: (0..n)
            .map(|i| u32::try_from(i % 8).expect("below 8"))
            .collect(),
        media,
    }
}

/// The `BLMSLOT` v2 header of `held` under a vocabulary of 8.
fn header_of(held: &Held) -> Vec<u8> {
    let mut h = Vec::new();
    slotfile::write_header(&mut h, 8, held).expect("a header");
    h
}

fn spec(kind: EntryKind) -> EntrySpec {
    EntrySpec::new(kind)
}

/// The encoder most tests name: a projector, and image spans of 64 to 1024 tokens.
fn encoder() -> Encoder {
    Encoder {
        mmproj_digest: "sha256:mm".to_owned(),
        image_min_tokens: 64,
        image_max_tokens: 1024,
    }
}

/// [`identity`] with the [`encoder`].
fn identity_with_encoder() -> Identity {
    Identity {
        encoder: Some(encoder()),
        ..identity()
    }
}

type Planned = (EntrySpec, Held, Vec<u8>);

/// Saves `entries` (spec, ids, the engine's state) in pieces that cut across the chunk boundaries.
fn save_with(
    root: &CacheRoot,
    name: &str,
    opts: &SaveOptions,
    id: &Identity,
    entries: &[Planned],
) -> Result<Saved, CacheError> {
    let mut w = root.create(name, opts, id.clone(), build())?;
    for (spec, held, state) in entries {
        let mut e = w.begin_entry(spec.clone(), held)?;
        for piece in state.chunks(100_003) {
            e.write_all(piece)
                .map_err(|e| CacheError::from_io("write", Path::new(""), e))?;
        }
        w = e.finish()?;
    }
    w.finish()
}

fn save(root: &CacheRoot, name: &str, entries: &[Planned]) -> Saved {
    save_with(root, name, &opts(), &identity(), entries).expect("a save")
}

/// The one entry most tests need: a slot's, of `state` bytes after its header.
fn one(state: usize) -> Vec<Planned> {
    vec![(
        spec(EntryKind::Slot(0)),
        held(5, Vec::new()),
        body(state, 1),
    )]
}

fn refused<T>(r: Result<T, CacheError>) -> CacheError {
    match r {
        Ok(_) => panic!("accepted"),
        Err(e) => e,
    }
}

fn read_entry(cf: &mut CacheFile, i: usize) -> Result<Vec<u8>, CacheError> {
    let path = cf.path.clone();
    let mut r = cf.entry(i)?;
    let mut out = Vec::new();
    r.read_to_end(&mut out)
        .map_err(|e| CacheError::from_io("read", &path, e))?;
    Ok(out)
}

fn manifest_of(l: &Listing) -> &Manifest {
    match &l.contents {
        Contents::Container(m) => m,
        Contents::Bare(b) => panic!("a bare slot file: {b:?}"),
    }
}

/// Where the manifest starts, read from the trailer of the file's bytes.
fn manifest_start(bytes: &[u8]) -> usize {
    let len = bytes.len();
    let mlen = u64::from_le_bytes(bytes[len - 20..len - 12].try_into().unwrap());
    len - 20 - usize::try_from(mlen).unwrap()
}

/// Rewrites the manifest of the file at `path` with `f` and fixes the trailer.
fn rewrite_manifest(path: &Path, f: impl FnOnce(&mut Value)) {
    let mut bytes = fs::read(path).unwrap();
    let start = manifest_start(&bytes);
    let mut v: Value = serde_json::from_slice(&bytes[start..bytes.len() - 20]).unwrap();
    f(&mut v);
    let json = serde_json::to_vec(&v).unwrap();
    set_manifest(&mut bytes, start, &json);
    fs::write(path, bytes).unwrap();
}

/// [`rewrite_manifest`] with `f`, then each entry's digest made again from the entry's own fields: a manifest
/// that is wrong about the bytes and right about itself.
fn rewrite_manifest_consistent(path: &Path, f: impl FnOnce(&mut Value)) {
    rewrite_manifest(path, |v| {
        f(v);
        for e in v["entries"].as_array_mut().unwrap() {
            let crcs: Vec<u32> = e["chunk_crc32"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| u32::try_from(c.as_u64().unwrap()).unwrap())
                .collect();
            let media: Vec<MediaSpan> = e["media"]
                .as_array()
                .unwrap()
                .iter()
                .map(|m| span_of_key(m["key"].as_str().unwrap()))
                .collect();
            e["digest"] = json!(entry_digest(
                e["tokens"].as_u64().unwrap(),
                e["len"].as_u64().unwrap(),
                &crcs,
                &media
            ));
        }
    });
}

/// A span whose key is the hex `key` (its place does not enter an entry's digest).
fn span_of_key(key: &str) -> MediaSpan {
    MediaSpan {
        at: 0,
        len: 0,
        key: ImageKey(unhex_key(key).expect("64 hex digits")),
    }
}

/// The file's bytes with `json` as the manifest (its crc and a trailer to match).
fn set_manifest(bytes: &mut Vec<u8>, start: usize, json: &[u8]) {
    bytes.truncate(start);
    bytes.extend_from_slice(json);
    bytes.extend_from_slice(&(json.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&crc32fast::hash(json).to_le_bytes());
    bytes.extend_from_slice(&END_MARK);
}

fn flip(path: &Path, at: u64) {
    let mut bytes = fs::read(path).unwrap();
    bytes[usize::try_from(at).unwrap()] ^= 0x40;
    fs::write(path, bytes).unwrap();
}

fn corrupt_parts(e: CacheError) -> (u64, Option<usize>, Option<u64>, Defect) {
    match e {
        CacheError::Corrupt {
            offset,
            entry,
            chunk,
            defect,
        } => (offset, entry, chunk, defect),
        other => panic!("not corrupt: {other}"),
    }
}

// ------------------------------------------------------------------ format

/// Several entries, one with an image span, a name and a parent, one of three chunks, one of exactly one:
/// every entry reads back whole, the listing is the manifest the writer made, and the file's bytes are the
/// layout in the module's doc, the same bytes for the same input.
#[test]
fn round_trip_several_entries() {
    let s = Scratch::new("roundtrip");
    let root = s.root();
    let media = vec![span(1, 2, 7)];
    let held0 = held(6, media.clone());
    let held1 = held(40, Vec::new());
    let held2 = held(3, Vec::new());
    let exactly_one_chunk = usize::try_from(CHUNK).unwrap() - header_of(&held2).len();
    let entries: Vec<Planned> = vec![
        (
            EntrySpec {
                name: Some("work".to_owned()),
                parent: Some(Parent {
                    name: "base".to_owned(),
                    digest: "sha256:base".to_owned(),
                }),
                ..EntrySpec::new(EntryKind::Slot(0))
            },
            held0.clone(),
            body(5000, 1),
        ),
        (
            spec(EntryKind::Prompt),
            held1,
            body(2 * usize::try_from(CHUNK).unwrap() + 12_345, 2),
        ),
        (spec(EntryKind::Slot(3)), held2, body(exactly_one_chunk, 3)),
    ];
    let id = identity_with_encoder();
    let saved = save_with(&root, "work", &opts(), &id, &entries).expect("a save");

    assert_eq!(saved.file_name, "work.bcache");
    let on_disk = fs::read(s.path("work.bcache")).unwrap();
    assert_eq!(saved.bytes, on_disk.len() as u64);
    assert_eq!(s.names(), ["work.bcache"], "no partial is left");
    let m = &saved.manifest;
    assert_eq!(m.entries.len(), 3);
    let chunks: Vec<usize> = m.entries.iter().map(|e| e.chunk_crc32.len()).collect();
    assert_eq!(
        chunks,
        [1, 3, 1],
        "an entry of exactly one chunk has one checksum"
    );
    assert_eq!(
        m.entries[0].len,
        header_of(&held0).len() as u64 + 5000,
        "an entry's bytes are its header and the engine's state"
    );
    assert_eq!(m.entries[0].name.as_deref(), Some("work"));
    assert_eq!(
        m.entries[0].parent,
        Some(Parent {
            name: "base".to_owned(),
            digest: "sha256:base".to_owned()
        })
    );
    assert_eq!(m.entries[0].media, media);
    assert_eq!(m.entries[0].kind, EntryKind::Slot(0));
    assert_eq!(m.entries[1].kind, EntryKind::Prompt);
    assert_eq!(m.entries[1].tokens, 40);
    assert_eq!(m.identity.encoder, Some(encoder()));
    assert_eq!(m.identity.ctx, 4096);
    assert_eq!(m.created_unix, 1_700_000_000);

    // The listing reads the same manifest back.
    let listing = CacheFile::list(&s.path("work.bcache")).unwrap();
    assert_eq!(listing.file_len, saved.bytes);
    assert_eq!(
        listing.contents,
        Contents::Container(saved.manifest.clone())
    );
    assert_eq!(listing.entry_count(), 3);
    assert_eq!(listing.tokens(), [6, 40, 3]);

    // Every entry reads back: its header, then the engine's state; nothing is left over.
    let mut cf = root.open("work.bcache").unwrap();
    for (i, (_, held, state)) in entries.iter().enumerate() {
        let mut want = header_of(held);
        want.extend_from_slice(state);
        assert_eq!(read_entry(&mut cf, i).unwrap(), want, "entry {i}");
        let mut r = cf.entry(i).unwrap();
        assert_eq!(&r.read_held(4096).unwrap(), held, "entry {i}'s header");
        let mut rest = Vec::new();
        r.read_to_end(&mut rest).unwrap();
        assert_eq!(&rest, state);
        assert_eq!(r.remaining(), 0);
        assert_eq!(r.drain().unwrap(), 0);
    }

    // The layout: header, a length word before each entry, the manifest, the trailer.
    assert_eq!(&on_disk[..9], b"BLMCACHE\0");
    assert_eq!(on_disk[9..13], CONTAINER_VERSION.to_le_bytes());
    assert_eq!(on_disk[13..17], 0u32.to_le_bytes());
    let mut at = 17usize;
    for e in &m.entries {
        assert_eq!(on_disk[at..at + 8], e.len.to_le_bytes());
        assert_eq!(e.off, at as u64 + 8);
        at += 8 + usize::try_from(e.len).unwrap();
    }
    assert_eq!(at, manifest_start(&on_disk));
    assert_eq!(&on_disk[on_disk.len() - 8..], b"BLMCEND\0");
    let json = &on_disk[at..on_disk.len() - 20];
    assert_eq!(
        on_disk[on_disk.len() - 12..on_disk.len() - 8],
        crc32fast::hash(json).to_le_bytes()
    );
    // Each chunk's crc is the crc of those bytes of the entry.
    let e1 = &m.entries[1];
    let bytes1 = &on_disk[usize::try_from(e1.off).unwrap()..][..usize::try_from(e1.len).unwrap()];
    for (c, crc) in e1.chunk_crc32.iter().enumerate() {
        let from = c * CHUNK_BYTES;
        assert_eq!(
            *crc,
            crc32fast::hash(&bytes1[from..min(from + CHUNK_BYTES, bytes1.len())])
        );
    }

    // The same input writes the same bytes.
    save_with(&root, "again", &opts(), &id, &entries).unwrap();
    assert_eq!(fs::read(s.path("again.bcache")).unwrap(), on_disk);
}

/// A listing reads the header, the trailer and the manifest and nothing of an entry: a file whose entry bytes are
/// wrecked lists, and the wreck is found where the bytes are read; a file whose header is wrecked is refused by
/// the listing as it is by an open.
#[test]
fn a_listing_reads_the_trailer_and_the_manifest_only() {
    let s = Scratch::new("listonly");
    let root = s.root();
    let saved = save(&root, "w", &one(3 * CHUNK_BYTES));
    let path = s.path("w.bcache");
    let want = Contents::Container(saved.manifest.clone());
    let e = &saved.manifest.entries[0];

    let mut bytes = fs::read(&path).unwrap();
    let (off, len) = (
        usize::try_from(e.off).unwrap(),
        usize::try_from(e.len).unwrap(),
    );
    bytes[off..off + len].fill(0);
    fs::write(&path, &bytes).unwrap();
    assert_eq!(
        CacheFile::list(&path).unwrap().contents,
        want,
        "the entry bytes are not read"
    );
    let mut cf = CacheFile::open(&path).unwrap();
    let (offset, entry, chunk, defect) = corrupt_parts(read_entry(&mut cf, 0).unwrap_err());
    assert_eq!((offset, entry, chunk), (e.off, Some(0), Some(0)));
    assert!(matches!(defect, Defect::ChunkCrc { .. }), "{defect:?}");

    // 2026-12-07 (k1fix2, finding 9): a listing reads the header too (17 bytes, one more read of the file), so a
    // file that lists is a file that opens. Before it did not, and about one mutation in eight of a fuzz run
    // listed and then failed to open.
    bytes[..17].fill(0xEE);
    fs::write(&path, &bytes).unwrap();
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        let (offset, _, _, defect) = corrupt_parts(e);
        assert_eq!((offset, defect), (0, Defect::Magic));
    }
}

/// A file cut anywhere is corrupt at an offset named by what is missing, never read as another file.
#[test]
fn a_truncated_file_is_corrupt_with_its_offset() {
    let s = Scratch::new("truncated");
    let root = s.root();
    save(&root, "w", &one(5000));
    let path = s.path("w.bcache");
    let whole = fs::read(&path).unwrap();
    let start = manifest_start(&whole);
    // A cut container is told by its first bytes: its trailer's end mark is what is missing, at the place the
    // trailer would start.
    let end = whole.len() as u64;
    let cases = [
        (whole.len() - 1, end - 1 - 20),
        (start, start as u64 - 20),
        (100, 100 - 20),
        (20, 0),
        (10, 0),
    ];
    for (keep, offset) in cases {
        fs::write(&path, &whole[..keep]).unwrap();
        for e in [
            refused(CacheFile::open(&path)),
            refused(CacheFile::list(&path)),
        ] {
            let parts = corrupt_parts(e);
            assert_eq!(
                parts,
                (offset, None, None, Defect::TrailerMark),
                "cut to {keep}"
            );
        }
    }
    // A file with no first bytes of either kind is too short or no cache file.
    for (bytes, parts) in [
        (Vec::new(), (0, Defect::TooShort)),
        (vec![9u8; 10], (10, Defect::TooShort)),
        (vec![9u8; 100], (0, Defect::Magic)),
    ] {
        fs::write(&path, &bytes).unwrap();
        let (o, entry, chunk, d) = corrupt_parts(refused(CacheFile::open(&path)));
        assert_eq!(
            ((o, d), entry, chunk),
            (parts, None, None),
            "{} bytes",
            bytes.len()
        );
    }

    // A trailer that names a manifest the file has no room for.
    let mut long = whole.clone();
    let at = long.len() - 20;
    long[at..at + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
    fs::write(&path, &long).unwrap();
    let (o, _, _, d) = corrupt_parts(refused(CacheFile::open(&path)));
    assert_eq!(o, at as u64);
    assert!(
        matches!(d, Defect::ManifestLength { len, .. } if len == 1 << 40),
        "{d:?}"
    );

    // A trailer that names a manifest the file has room for but no reader allocates: refused unread.
    {
        let mut f = File::create(&path).unwrap();
        f.set_len(100 << 20).unwrap();
        f.seek(SeekFrom::End(-20)).unwrap();
        let mut trailer = Vec::new();
        trailer.extend_from_slice(&(90u64 << 20).to_le_bytes());
        trailer.extend_from_slice(&0u32.to_le_bytes());
        trailer.extend_from_slice(&END_MARK);
        f.write_all(&trailer).unwrap();
        let (o, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        assert_eq!(o, (100 << 20) - 20);
        assert_eq!(
            d,
            Defect::ManifestLength {
                len: 90 << 20,
                room: MANIFEST_MAX
            }
        );
    }

    // A file cut after it was opened: the chunk the bytes are missing from is named.
    fs::write(&path, &whole).unwrap();
    let mut cf = CacheFile::open(&path).unwrap();
    let e = cf.listing().clone();
    let e = &manifest_of(&e).entries[0];
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(e.off + 10)
        .unwrap();
    let (o, entry, chunk, d) = corrupt_parts(read_entry(&mut cf, 0).unwrap_err());
    assert_eq!(
        (o, entry, chunk, d),
        (e.off, Some(0), Some(0), Defect::Truncated)
    );
}

/// One flipped byte is found by the chunk it is in: before any of that chunk's bytes is returned, with the
/// chunk's index and offset; the chunks before it were returned whole, and a read after the error fails again.
#[test]
fn a_flipped_byte_names_its_chunk() {
    let s = Scratch::new("flip");
    let root = s.root();
    let saved = save(&root, "w", &one(2 * CHUNK_BYTES + 1000));
    let path = s.path("w.bcache");
    let e = saved.manifest.entries[0].clone();
    assert_eq!(e.chunk_crc32.len(), 3);
    let pristine = fs::read(&path).unwrap();

    for chunk in 0..3u64 {
        fs::write(&path, &pristine).unwrap();
        flip(&path, e.off + chunk * CHUNK + 7);
        let mut cf = CacheFile::open(&path).unwrap();
        let mut r = cf.entry(0).unwrap();
        let mut got = Vec::new();
        let err = r.read_to_end(&mut got).unwrap_err();
        assert_eq!(
            got.len() as u64,
            chunk * CHUNK,
            "the chunks before the flip arrive whole"
        );
        let (offset, entry, c, defect) = corrupt_parts(CacheError::from_io("read", &path, err));
        assert_eq!(
            (offset, entry, c),
            (e.off + chunk * CHUNK, Some(0), Some(chunk))
        );
        assert!(
            matches!(defect, Defect::ChunkCrc { stored, computed } if stored != computed),
            "{defect:?}"
        );
        let again = r.read(&mut [0u8; 16]).expect_err("a bad chunk stays bad");
        assert_eq!(
            CacheError::from_io("read", &path, again).code(),
            "cache_corrupt"
        );
        assert_eq!(
            &got[..],
            &pristine[usize::try_from(e.off).unwrap()..][..got.len()]
        );
    }

    // The engine that takes less than the whole entry leaves its last chunks unchecked; `drain` checks them.
    fs::write(&path, &pristine).unwrap();
    flip(&path, e.off + 2 * CHUNK + 500);
    let mut cf = CacheFile::open(&path).unwrap();
    let mut r = cf.entry(0).unwrap();
    r.read_exact(&mut [0u8; 100]).unwrap();
    let (_, _, c, _) = corrupt_parts(r.drain().unwrap_err());
    assert_eq!(c, Some(2));

    // The manifest, the trailer's checksum and (at its entry) an entry's length word each fail by name.
    fs::write(&path, &pristine).unwrap();
    let start = manifest_start(&pristine) as u64;
    flip(&path, start + 3);
    let (o, _, _, d) = corrupt_parts(refused(CacheFile::open(&path)));
    assert_eq!(o, start);
    assert!(matches!(d, Defect::ManifestCrc { .. }), "{d:?}");
    fs::write(&path, &pristine).unwrap();
    flip(&path, pristine.len() as u64 - 12);
    let (_, _, _, d) = corrupt_parts(refused(CacheFile::open(&path)));
    assert!(matches!(d, Defect::ManifestCrc { .. }), "{d:?}");
    // 2026-12-07 (k1fix2, finding 9): the length word is checked where the entry's bytes are about to be read
    // (`CacheFile::entry`), not at `open`, so that `list` ok implies `open` ok without a read for each entry of a
    // listing. The file lists and opens; the entry it belongs to is refused, by name and place.
    fs::write(&path, &pristine).unwrap();
    flip(&path, e.off - 8);
    assert!(CacheFile::list(&path).is_ok());
    let mut cf = CacheFile::open(&path).unwrap();
    let (o, entry, chunk, d) = corrupt_parts(refused(cf.entry(0)));
    assert_eq!((o, entry, chunk), (e.off - 8, Some(0), None));
    assert!(matches!(d, Defect::Frame(_)), "{d:?}");
}

/// A container of another version is refused by name, from the manifest (a listing) or the header (an
/// open); a manifest key this version does not know is corruption, never skipped.
#[test]
fn a_version_mismatch_and_an_unknown_key_are_refused() {
    let s = Scratch::new("version");
    let root = s.root();
    save(&root, "w", &one(100));
    let path = s.path("w.bcache");
    let pristine = fs::read(&path).unwrap();
    let start = manifest_start(&pristine) as u64;

    // A newer writer: a newer version and a key this one does not know.
    rewrite_manifest(&path, |v| {
        v["version"] = json!(CONTAINER_VERSION + 1);
        v["from_the_future"] = json!(true);
    });
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        assert!(
            matches!(
                e,
                CacheError::Version { file, supported }
                    if file == CONTAINER_VERSION + 1 && supported == CONTAINER_VERSION
            ),
            "{e}"
        );
        assert_eq!(e.code(), "cache_version");
    }

    // An unknown key under this version: in the manifest, its model, its entry.
    let unknown: [(&str, Edit); 5] = [
        ("from_the_future", |v| v["from_the_future"] = json!(1)),
        ("model.zzz", |v| v["model"]["zzz"] = json!(1)),
        ("entries[0].zzz", |v| v["entries"][0]["zzz"] = json!(1)),
        ("build.zzz", |v| v["build"]["zzz"] = json!(1)),
        ("server.zzz", |v| v["server"]["zzz"] = json!(1)),
    ];
    for (what, edit) in unknown {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, edit);
        let (o, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        assert_eq!(o, start);
        let Defect::Manifest(m) = d else {
            panic!("{d:?}")
        };
        assert!(m.contains(what) && m.contains("unknown key"), "{what}: {m}");
    }

    // A manifest that lacks a key, names a kind that is none, or is not JSON.
    let invalid: [(&str, Edit); 5] = [
        ("state_format: missing", |v| {
            v.as_object_mut().unwrap().remove("state_format");
        }),
        ("entries[0].kind", |v| {
            v["entries"][0]["kind"] = json!("weird")
        }),
        ("entries[0].tokens", |v| {
            v["entries"][0]["tokens"] = json!("many")
        }),
        ("entries[0].media", |v| {
            v["entries"][0]["media"] = json!([{"at": 0, "len": 1, "key": "zz"}]);
        }),
        ("model.n_vocab", |v| v["model"]["n_vocab"] = json!(-1)),
    ];
    for (what, edit) in invalid {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, edit);
        let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        let Defect::Manifest(m) = d else {
            panic!("{d:?}")
        };
        assert!(m.contains(what), "{what}: {m}");
    }
    fs::write(&path, &pristine).unwrap();
    let mut bytes = pristine.clone();
    set_manifest(&mut bytes, start as usize, b"not json");
    fs::write(&path, &bytes).unwrap();
    let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    assert!(matches!(d, Defect::Manifest(_)), "{d:?}");

    // The header says another version, or has flags: a listing reads the header (k1fix2, 2026-12-07: it did
    // not, and a file could list and not open), so the listing and the open refuse alike.
    fs::write(&path, &pristine).unwrap();
    let mut bytes = pristine.clone();
    bytes[9..13].copy_from_slice(&(CONTAINER_VERSION + 1).to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        assert!(matches!(
            e,
            CacheError::Version { file, supported }
                if file == CONTAINER_VERSION + 1 && supported == CONTAINER_VERSION
        ));
    }
    let mut bytes = pristine;
    bytes[13..17].copy_from_slice(&1u32.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        let (o, _, _, d) = corrupt_parts(e);
        assert_eq!((o, d), (13, Defect::Flags(1)));
    }
}

/// Entries that do not follow the header and one another, or end short of the manifest, are corrupt at the
/// entry that breaks the layout.
#[test]
fn a_manifest_that_misplaces_an_entry_is_corrupt() {
    let s = Scratch::new("layout");
    let root = s.root();
    save(&root, "w", &[one(100).remove(0), one(200).remove(0)]);
    let path = s.path("w.bcache");
    let pristine = fs::read(&path).unwrap();
    let cases: [(&str, usize, Edit); 4] = [
        ("starts at", 0, |v| {
            let off = v["entries"][0]["off"].as_u64().unwrap();
            v["entries"][0]["off"] = json!(off + 1);
        }),
        ("starts at", 1, |v| {
            let off = v["entries"][1]["off"].as_u64().unwrap();
            v["entries"][1]["off"] = json!(off - 1);
        }),
        ("checksums", 1, |v| {
            v["entries"][1]["chunk_crc32"] = json!([]);
        }),
        ("pass the manifest", 1, |v| {
            let len = v["entries"][1]["len"].as_u64().unwrap();
            v["entries"][1]["len"] = json!(len + 1_000_000);
        }),
    ];
    for (what, entry, edit) in cases {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, edit);
        let (_, e, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        let Defect::Frame(m) = d else { panic!("{d:?}") };
        assert_eq!(e, Some(entry), "{what}: {m}");
        assert!(m.contains(what), "{what}: {m}");
    }
    // The last entry ends before the manifest does.
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| {
        let len = v["entries"][1]["len"].as_u64().unwrap();
        v["entries"][1]["len"] = json!(len - 1);
    });
    let (_, e, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    assert_eq!(e, None);
    assert!(
        matches!(&d, Defect::Frame(m) if m.contains("between the last entry and the manifest")),
        "{d:?}"
    );
}

// ---------------------------------------------------------------- identity

/// A file whose model differs in one field of the identity is refused for that field alone, with both
/// values; several fields are named in one error; what is no identity does not refuse.
#[test]
fn each_identity_field_alone_is_named() {
    let m = Manifest {
        created_unix: 1,
        build: build(),
        identity: identity(),
        entries: Vec::new(),
        forks: Vec::new(),
    };
    m.check_identity(&identity()).expect("the same model");
    type Change = fn(&mut Identity);
    let cases: [(&str, Change, &str, &str); 7] = [
        (
            "family",
            |i| i.family = "glm53".to_owned(),
            "qwen38",
            "glm53",
        ),
        ("arch", |i| i.arch = "glm5".to_owned(), "qwen3next", "glm5"),
        ("quant", |i| i.quant = "Q8_0".to_owned(), "Q4_K_M", "Q8_0"),
        ("n_vocab", |i| i.n_vocab = 9, "8", "9"),
        (
            "state_format",
            |i| i.state_format = "BLMQ38SQ:4".to_owned(),
            "BLMQ38SQ:3",
            "BLMQ38SQ:4",
        ),
        (
            "digest",
            |i| i.digest = "sha256:bbbb".to_owned(),
            "sha256:aaaa",
            "sha256:bbbb",
        ),
        // The context is an identity, compared for equality: a smaller server context and a larger one alike.
        ("ctx", |i| i.ctx = 2048, "4096", "2048"),
    ];
    for (field, change, file, server) in cases {
        let mut srv = identity();
        change(&mut srv);
        let e = refused(m.check_identity(&srv));
        assert_eq!(e.code(), "cache_identity_mismatch");
        let CacheError::IdentityMismatch { differs } = e else {
            unreachable!()
        };
        assert_eq!(
            differs,
            [Diff {
                field,
                file: file.to_owned(),
                server: server.to_owned()
            }],
            "{field} alone"
        );
    }
    // Two fields: both, in the order of the list.
    let mut srv = identity();
    srv.digest = "sha256:bbbb".to_owned();
    srv.family = "glm53".to_owned();
    let CacheError::IdentityMismatch { differs } = refused(m.check_identity(&srv)) else {
        unreachable!()
    };
    assert_eq!(
        differs.iter().map(|d| d.field).collect::<Vec<_>>(),
        ["family", "digest"]
    );
    let shown = CacheError::IdentityMismatch { differs }.to_string();
    assert!(
        shown.contains("family (file \"qwen38\", server \"glm53\")"),
        "{shown}"
    );
    // The shard sizes are the digest's; they and the encoder of a file with no image are no identity.
    let mut srv = identity();
    srv.shards = vec![1];
    srv.encoder = Some(encoder());
    m.check_identity(&srv).expect("not identity fields");
}

/// A server whose seat says its engine opens a state saved at a smaller context ([`Identity::ctx_grows`])
/// takes a file of its own context and of a smaller one, and refuses a file of a larger one, naming both
/// values; a server with no such rule takes its own context alone, and the rule moves no other field.
/// Mutants: the rule ignored (a smaller file refused), the comparison reversed (a larger file taken), the
/// rule taking every context, the flag read off the file's identity instead of the server's.
#[test]
fn a_seat_that_grows_its_context_takes_a_smaller_file_and_refuses_a_larger() {
    let file_at = |ctx: u64| Manifest {
        created_unix: 1,
        build: build(),
        identity: Identity { ctx, ..identity() },
        entries: Vec::new(),
        forks: Vec::new(),
    };
    let server_at = |ctx: u64, grows: bool| Identity {
        ctx,
        ctx_grows: grows,
        ..identity()
    };
    let ctx_diff = |file: &str, server: &str| {
        vec![Diff {
            field: "ctx",
            file: file.to_owned(),
            server: server.to_owned(),
        }]
    };
    for (file, server) in [(4096, 4096), (4096, 8192), (1, 1 << 20)] {
        assert_eq!(
            differs_of(&file_at(file), &server_at(server, true)),
            Vec::new(),
            "a file of {file} into a growing server of {server}"
        );
    }
    assert_eq!(
        differs_of(&file_at(8192), &server_at(4096, true)),
        ctx_diff("8192", "4096"),
        "a larger file is refused even by a growing server"
    );
    assert_eq!(
        differs_of(&file_at(4096), &server_at(8192, false)),
        ctx_diff("4096", "8192"),
        "a server with no rule takes its own context alone"
    );
    // The rule moves no other field: a growing server still names the digest, beside a larger ctx.
    let mut srv = server_at(2048, true);
    srv.digest = "sha256:bbbb".to_owned();
    assert_eq!(
        differs_of(&file_at(4096), &srv)
            .iter()
            .map(|d| d.field)
            .collect::<Vec<_>>(),
        ["digest", "ctx"]
    );
    // It is the server's identity that says it: a file's own flag is no part of the comparison.
    let mut grown_file = file_at(8192);
    grown_file.identity.ctx_grows = true;
    assert_eq!(
        differs_of(&grown_file, &server_at(4096, false)),
        ctx_diff("8192", "4096")
    );
}

fn manifest_with(media: bool, encoder: Option<Encoder>) -> Manifest {
    Manifest {
        created_unix: 1,
        build: build(),
        identity: Identity {
            encoder,
            ..identity()
        },
        entries: vec![Entry {
            kind: EntryKind::Prompt,
            tokens: 4,
            off: 25,
            len: 10,
            media: if media {
                vec![span(0, 2, 1)]
            } else {
                Vec::new()
            },
            name: None,
            parent: None,
            pinned: false,
            messages: None,
            chunk_crc32: vec![0],
            digest: "sha256:e".to_owned(),
        }],
        forks: Vec::new(),
    }
}

fn differs_of(m: &Manifest, server: &Identity) -> Vec<Diff> {
    match m.check_identity(server) {
        Ok(()) => Vec::new(),
        Err(CacheError::IdentityMismatch { differs }) => differs,
        Err(e) => panic!("{e}"),
    }
}

fn server_with(e: Option<Encoder>) -> Identity {
    Identity {
        encoder: e,
        ..identity()
    }
}

/// A file with an image names its encoder, and the server's must be the same in the projector's digest and in
/// both token limits, each named alone; a file with no image needs none.
#[test]
fn the_encoder_is_required_when_an_entry_holds_an_image() {
    let with_image = manifest_with(true, Some(encoder()));
    assert!(with_image.has_media());
    assert!(differs_of(&with_image, &server_with(Some(encoder()))).is_empty());

    type Change = fn(&mut Encoder);
    let changes: [(&str, Change, &str, &str); 3] = [
        (
            "mmproj",
            |e| e.mmproj_digest = "sha256:other".to_owned(),
            "sha256:mm",
            "sha256:other",
        ),
        ("image_min_tokens", |e| e.image_min_tokens = 32, "64", "32"),
        (
            "image_max_tokens",
            |e| e.image_max_tokens = 2048,
            "1024",
            "2048",
        ),
    ];
    for (field, change, file, server) in changes {
        let mut other = encoder();
        change(&mut other);
        assert_eq!(
            differs_of(&with_image, &server_with(Some(other))),
            [Diff {
                field,
                file: file.to_owned(),
                server: server.to_owned()
            }],
            "{field} alone"
        );
    }
    // All three at once, in the order projector, minimum, maximum.
    let all = Encoder {
        mmproj_digest: "x".to_owned(),
        image_min_tokens: 1,
        image_max_tokens: 2,
    };
    let fields: Vec<_> = differs_of(&with_image, &server_with(Some(all)))
        .iter()
        .map(|d| d.field)
        .collect();
    assert_eq!(fields, ["mmproj", "image_min_tokens", "image_max_tokens"]);
    // A server with no encoder (no projector loaded) cannot take the file's images.
    let d = differs_of(&with_image, &server_with(None));
    assert_eq!(d.len(), 1);
    assert_eq!((d[0].field, d[0].server.as_str()), ("encoder", NONE));
    assert!(d[0].file.contains("sha256:mm") && d[0].file.contains("64..1024"));

    // A file that holds an image and names no encoder loads nowhere, even on a server with none.
    let unnamed = manifest_with(true, None);
    for server in [server_with(None), server_with(Some(encoder()))] {
        let d = differs_of(&unnamed, &server);
        assert_eq!(d.len(), 1, "{d:?}");
        assert_eq!(d[0].field, "encoder");
        assert!(d[0].file.starts_with(NONE), "{d:?}");
    }

    // No image: the encoder is not compared, whichever side has one.
    for file in [Some(encoder()), None] {
        let text = manifest_with(false, file);
        assert!(!text.has_media());
        for server in [
            server_with(None),
            server_with(Some(encoder())),
            server_with(Some(Encoder {
                image_max_tokens: 1,
                ..encoder()
            })),
        ] {
            assert!(differs_of(&text, &server).is_empty());
        }
    }

    // The encoder is written and read as given.
    let s = Scratch::new("encoder");
    let id = identity_with_encoder();
    let planned: Vec<Planned> = vec![(
        spec(EntryKind::Prompt),
        held(6, vec![span(1, 2, 7)]),
        body(50, 4),
    )];
    save_with(&s.root(), "i", &opts(), &id, &planned).unwrap();
    let listing = CacheFile::list(&s.path("i.bcache")).unwrap();
    assert_eq!(manifest_of(&listing).identity.encoder, Some(encoder()));
    assert!(listing.check_identity(&id).is_ok());
    let mut other = id;
    other.encoder = Some(Encoder {
        image_min_tokens: 65,
        ..encoder()
    });
    let CacheError::IdentityMismatch { differs } = refused(listing.check_identity(&other)) else {
        unreachable!()
    };
    assert_eq!(differs.len(), 1);
    assert_eq!(differs[0].field, "image_min_tokens");
}

/// An entry that holds an image and a file that names no encoder is refused where it is written, before the
/// entry's first byte, and where it is read, whatever the server has.
#[test]
fn an_image_entry_without_an_encoder_is_refused_at_write_and_at_read() {
    let s = Scratch::new("noencoder");
    let root = s.root();
    let image = held(6, vec![span(1, 2, 7)]);

    // At write: the identity names no encoder, the entry holds an image.
    let w = root.create("bad", &opts(), identity(), build()).unwrap();
    let e = refused(w.begin_entry(spec(EntryKind::Prompt), &image));
    assert_eq!(e.code(), "cache_identity_mismatch");
    let CacheError::IdentityMismatch { differs } = e else {
        unreachable!()
    };
    assert_eq!(differs.len(), 1);
    assert_eq!(differs[0].field, "encoder");
    assert!(
        s.names().is_empty(),
        "no file and no partial is left: {:?}",
        s.names()
    );
    // The same identity writes an entry with no image, and the same entry under an identity with one.
    save(
        &root,
        "text",
        &[(spec(EntryKind::Prompt), held(6, Vec::new()), body(9, 1))],
    );
    save_with(
        &root,
        "image",
        &opts(),
        &identity_with_encoder(),
        &[(spec(EntryKind::Prompt), image, body(9, 2))],
    )
    .unwrap();

    // At read: a file whose manifest lost the block of an image entry is refused by the identity check, on
    // a server that has an encoder and on one that has none.
    let path = s.path("image.bcache");
    rewrite_manifest(&path, |v| {
        v["model"].as_object_mut().unwrap().remove("encoder");
    });
    let listing = CacheFile::list(&path).unwrap();
    assert_eq!(manifest_of(&listing).identity.encoder, None);
    for server in [identity_with_encoder(), identity()] {
        let CacheError::IdentityMismatch { differs } = refused(listing.check_identity(&server))
        else {
            unreachable!()
        };
        assert_eq!(differs.len(), 1, "{differs:?}");
        assert_eq!(differs[0].field, "encoder");
    }
    // The text file never needed one.
    let text = CacheFile::list(&s.path("text.bcache")).unwrap();
    assert!(text.check_identity(&identity_with_encoder()).is_ok());
}

/// The slot context is an identity compared for equality: a server with a smaller context and one with a
/// larger context both refuse the file, naming `ctx` with both values.
#[test]
fn a_file_of_another_context_is_refused_naming_ctx() {
    let s = Scratch::new("ctxeq");
    save(&s.root(), "w", &one(30));
    let listing = CacheFile::list(&s.path("w.bcache")).unwrap();
    assert_eq!(manifest_of(&listing).identity.ctx, 4096);
    listing
        .check_identity(&identity())
        .expect("the same context");
    for other in [2048u64, 4095, 4097, 8192] {
        let mut server = identity();
        server.ctx = other;
        let e = refused(listing.check_identity(&server));
        assert_eq!(e.code(), "cache_identity_mismatch");
        let CacheError::IdentityMismatch { differs } = e else {
            unreachable!()
        };
        assert_eq!(
            differs,
            [Diff {
                field: "ctx",
                file: "4096".to_owned(),
                server: other.to_string()
            }],
            "server context {other}"
        );
    }
    // The context sits in the manifest's `server` block, and with the model's digest it is named in order.
    let mut server = identity();
    (server.ctx, server.digest) = (2048, "sha256:bbbb".to_owned());
    let CacheError::IdentityMismatch { differs } = refused(listing.check_identity(&server)) else {
        unreachable!()
    };
    assert_eq!(
        differs.iter().map(|d| d.field).collect::<Vec<_>>(),
        ["digest", "ctx"]
    );
    let bytes = fs::read(s.path("w.bcache")).unwrap();
    let json: Value =
        serde_json::from_slice(&bytes[manifest_start(&bytes)..bytes.len() - 20]).unwrap();
    assert_eq!(json["server"], json!({ "ctx": 4096 }));
}

/// `name`, `parent {name, digest}`, `pinned` and `messages` are written as given and read back as given,
/// the messages number for number and key for key; an entry that has none of them says only `pinned`.
#[test]
fn pinned_parent_and_messages_round_trip() {
    let s = Scratch::new("fields");
    let root = s.root();
    // 2026-12-07 (k1fix2, finding 9): `messages` is an array, so the text the round trip is held to is an array
    // (before, it was one object): the same keys, numbers and escapes inside its one element.
    let text = r#"[{"messages":[{"role":"user","content":"안녕 \"é\"\n"},{"role":"assistant","content":[{"type":"text","text":"x"}]}],"z":1,"a":1.50,"big":12345678901234567890123,"tiny":1e-7,"none":null}]"#;
    let messages = Messages::from_json(text).unwrap();
    let tree: Value = serde_json::from_str(text).unwrap();
    assert_eq!(serde_json::to_string(&tree).unwrap(), text);
    assert_eq!(
        Messages::from_value(&tree).unwrap(),
        messages,
        "a tree and its text are the same messages"
    );
    assert_eq!(messages.to_value().unwrap(), tree);
    // An array of one null is messages; `null` itself is not (finding 9, tested in its own test).
    let null = Messages::from_json("[null]").unwrap();
    let empty = Messages::from_json("[]").unwrap();
    let parent = Parent {
        name: "base".to_owned(),
        digest: "sha256:parentstate".to_owned(),
    };
    let entries: Vec<Planned> = vec![
        (
            EntrySpec {
                name: Some("base+ex".to_owned()),
                parent: Some(parent.clone()),
                pinned: true,
                messages: Some(messages.clone()),
                ..EntrySpec::new(EntryKind::Prompt)
            },
            held(5, Vec::new()),
            body(40, 1),
        ),
        (
            EntrySpec {
                messages: Some(null.clone()),
                ..EntrySpec::new(EntryKind::Prompt)
            },
            held(5, Vec::new()),
            body(40, 2),
        ),
        (
            EntrySpec {
                messages: Some(empty.clone()),
                ..EntrySpec::new(EntryKind::Slot(1))
            },
            held(5, Vec::new()),
            body(40, 3),
        ),
        (spec(EntryKind::Slot(2)), held(5, Vec::new()), body(40, 4)),
    ];
    let saved = save_with(&root, "f", &opts(), &identity(), &entries).unwrap();
    let listing = CacheFile::list(&s.path("f.bcache")).unwrap();
    assert_eq!(manifest_of(&listing), &saved.manifest);
    let m = manifest_of(&listing);
    let e = &m.entries;
    assert_eq!(e[0].name.as_deref(), Some("base+ex"));
    assert_eq!(e[0].parent.as_ref(), Some(&parent));
    assert!(e[0].pinned);
    assert_eq!(e[0].messages.as_ref(), Some(&messages));
    assert_eq!(
        e[0].messages.as_ref().unwrap().as_str(),
        text,
        "the messages come back as the bytes they went in as"
    );
    assert_eq!((e[1].pinned, e[1].messages.as_ref()), (false, Some(&null)));
    assert_eq!(e[2].messages, Some(empty));
    assert_eq!(
        (e[3].name.as_deref(), e[3].parent.as_ref(), e[3].pinned),
        (None, None, false)
    );
    assert_eq!(e[3].messages, None, "no messages is not messages of null");
    // On disk: the messages as written, and an entry with none of the fields names `pinned` only.
    let bytes = fs::read(s.path("f.bcache")).unwrap();
    let json: Value =
        serde_json::from_slice(&bytes[manifest_start(&bytes)..bytes.len() - 20]).unwrap();
    assert_eq!(
        json["entries"][0]["parent"],
        json!({"name": "base", "digest": "sha256:parentstate"})
    );
    let bare = json["entries"][3].as_object().unwrap();
    assert_eq!(bare["pinned"], json!(false));
    for key in ["name", "parent", "messages", "label"] {
        assert!(!bare.contains_key(key), "{key}");
    }
    assert!(
        String::from_utf8_lossy(&bytes).contains(text),
        "the messages sit in the manifest as they were given"
    );
    // The entries still read back whole.
    let mut cf = root.open("f.bcache").unwrap();
    for (i, (_, held, state)) in entries.iter().enumerate() {
        let mut want = header_of(held);
        want.extend_from_slice(state);
        assert_eq!(read_entry(&mut cf, i).unwrap(), want, "entry {i}");
    }
}

/// A fork record (`label`, `appended`, `render`) comes back as it went in, and an entry no fork made lists none;
/// its keys are read strictly (an unknown key, a number for a string, a missing `appended`); and a file of
/// container version 1, which had no such record, is refused by name from a listing and an open rather than
/// read as entries no fork made. Mutants: the record not written; not read back; `CONTAINER_VERSION` left at 1.
#[test]
fn a_fork_record_round_trips_and_a_version_one_file_is_refused() {
    let s = Scratch::new("forkrecord");
    let root = s.root();
    let record = ForkRecord {
        label: Some("router base, one image".to_owned()),
        appended: 81,
        render: Some(r#"{"chat_template_kwargs":{"enable_thinking":false},"tools":[]}"#.to_owned()),
    };
    let bare = ForkRecord {
        label: None,
        appended: 0,
        render: None,
    };
    let named = |name: &str, fork: Option<ForkRecord>| EntrySpec {
        name: Some(name.to_owned()),
        pinned: true,
        fork,
        ..spec(EntryKind::Prompt)
    };
    let entries: Vec<Planned> = vec![
        (
            named("a", Some(record.clone())),
            held(5, Vec::new()),
            body(40, 1),
        ),
        (
            named("b", Some(bare.clone())),
            held(5, Vec::new()),
            body(40, 2),
        ),
        (named("c", None), held(5, Vec::new()), body(40, 3)),
    ];
    let saved = save_with(&root, "f", &opts(), &identity(), &entries).unwrap();
    let path = s.path("f.bcache");
    let listing = CacheFile::list(&path).unwrap();
    assert_eq!(manifest_of(&listing), &saved.manifest);
    let m = manifest_of(&listing);
    assert_eq!(m.fork_of(0), Some(&record));
    assert_eq!(
        m.fork_of(1),
        Some(&bare),
        "a fork with nothing to say is still a fork's"
    );
    assert_eq!(m.fork_of(2), None, "an entry no fork made lists none");
    let opened = CacheFile::open(&path).unwrap();
    assert_eq!(manifest_of(opened.listing()), &saved.manifest);
    // On disk: the record is an object of its three keys, and an entry with none names no `fork`.
    let bytes = fs::read(&path).unwrap();
    let json: Value =
        serde_json::from_slice(&bytes[manifest_start(&bytes)..bytes.len() - 20]).unwrap();
    assert_eq!(
        json["entries"][0]["fork"],
        json!({"label": "router base, one image", "appended": 81,
               "render": r#"{"chat_template_kwargs":{"enable_thinking":false},"tools":[]}"#})
    );
    assert!(json["entries"][2].get("fork").is_none());

    // Read strictly.
    let strict: [(&str, Edit); 4] = [
        ("entries[0].fork.zzz", |v| {
            v["entries"][0]["fork"]["zzz"] = json!(1);
        }),
        ("entries[0].fork.appended", |v| {
            v["entries"][0]["fork"]["appended"] = json!("81");
        }),
        ("entries[0].fork.appended", |v| {
            v["entries"][0]["fork"]
                .as_object_mut()
                .unwrap()
                .remove("appended");
        }),
        ("entries[0].fork.render", |v| {
            v["entries"][0]["fork"]["render"] = json!({"tools": []});
        }),
    ];
    for (what, edit) in strict {
        fs::write(&path, &bytes).unwrap();
        rewrite_manifest(&path, edit);
        let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        let Defect::Manifest(m) = d else {
            panic!("{what}: {d:?}")
        };
        assert!(m.contains(what), "{what}: {m}");
    }

    // A version-1 file had no fork record: refused by name, never read as entries no fork made.
    fs::write(&path, &bytes).unwrap();
    rewrite_manifest(&path, |v| v["version"] = json!(1));
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        assert!(
            matches!(&e, CacheError::Version { file: 1, supported } if *supported == CONTAINER_VERSION),
            "{e}"
        );
        assert_eq!(e.code(), "cache_version");
    }
}

/// An entry's digest is made by the writer from the entry's own length, ids and chunk checksums: the same
/// bytes have the same digest wherever they are written, a flipped byte changes it, a longer or shorter entry
/// changes it, and it is read back as written.
#[test]
fn an_entrys_digest_follows_its_bytes_and_survives_a_round_trip() {
    let s = Scratch::new("entrydigest");
    let root = s.root();
    let media = vec![span(1, 2, 7)];
    let plain = |state: Vec<u8>| (spec(EntryKind::Prompt), held(6, media.clone()), state);
    let flipped = {
        let mut b = body(2 * CHUNK_BYTES + 77, 1);
        b[CHUNK_BYTES + 5] ^= 0x40;
        b
    };
    let entries: Vec<Planned> = vec![
        plain(body(2 * CHUNK_BYTES + 77, 1)),
        // The same bytes under another name, another kind and at another offset.
        (
            EntrySpec {
                name: Some("other".to_owned()),
                pinned: true,
                ..EntrySpec::new(EntryKind::Slot(2))
            },
            held(6, media.clone()),
            body(2 * CHUNK_BYTES + 77, 1),
        ),
        plain(flipped),
        plain(body(2 * CHUNK_BYTES + 78, 1)),
    ];
    let saved = save_with(&root, "d", &opts(), &identity_with_encoder(), &entries).unwrap();
    let digests: Vec<&str> = saved
        .manifest
        .entries
        .iter()
        .map(|e| e.digest.as_str())
        .collect();
    assert_eq!(digests[0], digests[1], "the same bytes, the same digest");
    assert_ne!(digests[0], digests[2], "one flipped byte");
    assert_ne!(digests[0], digests[3], "one byte more");
    assert!(
        digests[0].starts_with("sha256:") && digests[0].len() == "sha256:".len() + 64,
        "{}",
        digests[0]
    );
    // The same bytes in another file have the same digest.
    let again = save_with(
        &root,
        "d2",
        &opts(),
        &identity_with_encoder(),
        &entries[..1],
    )
    .unwrap();
    assert_eq!(again.manifest.entries[0].digest, digests[0]);
    // The recipe of the doc, made again from the manifest's own words: the entry's positions, its bytes, its
    // chunk checksums and its image keys.
    let e = &saved.manifest.entries[0];
    let mut sha = Sha256::new();
    sha.update(b"bloomery cache entry v1\0");
    sha.update(e.tokens.to_le_bytes());
    sha.update(e.len.to_le_bytes());
    sha.update(3u64.to_le_bytes());
    for crc in &e.chunk_crc32 {
        sha.update(crc.to_le_bytes());
    }
    sha.update(1u64.to_le_bytes());
    sha.update([7u8; 32]);
    assert_eq!(e.digest, format!("sha256:{}", hex(&sha.finalize())));
    // A parent is recognised by it: the listing, the file's JSON and a child's `parent.digest` agree.
    let listing = CacheFile::list(&s.path("d.bcache")).unwrap();
    assert_eq!(manifest_of(&listing), &saved.manifest);
    let bytes = fs::read(s.path("d.bcache")).unwrap();
    let json: Value =
        serde_json::from_slice(&bytes[manifest_start(&bytes)..bytes.len() - 20]).unwrap();
    assert_eq!(json["entries"][0]["digest"], json!(digests[0]));
}

/// The new objects of the manifest are read as strictly as the old: a missing field, a field of another type
/// and an unknown key are each `cache_corrupt` naming the key.
#[test]
fn the_parent_the_encoder_and_pinned_are_read_strictly() {
    let s = Scratch::new("strict");
    let path = s.path("w.bcache");
    save_with(
        &s.root(),
        "w",
        &opts(),
        &identity_with_encoder(),
        &[(
            EntrySpec {
                parent: Some(Parent {
                    name: "base".to_owned(),
                    digest: "sha256:p".to_owned(),
                }),
                ..EntrySpec::new(EntryKind::Prompt)
            },
            held(5, vec![span(0, 2, 1)]),
            body(20, 1),
        )],
    )
    .unwrap();
    let pristine = fs::read(&path).unwrap();
    let cases: [(&str, Edit); 11] = [
        ("entries[0].parent.zzz", |v| {
            v["entries"][0]["parent"]["zzz"] = json!(1)
        }),
        ("entries[0].parent.digest: missing", |v| {
            v["entries"][0]["parent"]
                .as_object_mut()
                .unwrap()
                .remove("digest");
        }),
        ("entries[0].parent.name: expected a string", |v| {
            v["entries"][0]["parent"]["name"] = json!(3)
        }),
        ("entries[0].parent: expected an object", |v| {
            v["entries"][0]["parent"] = json!("base")
        }),
        ("entries[0].digest: missing", |v| {
            v["entries"][0].as_object_mut().unwrap().remove("digest");
        }),
        ("entries[0].pinned: missing", |v| {
            v["entries"][0].as_object_mut().unwrap().remove("pinned");
        }),
        ("entries[0].pinned: expected true or false", |v| {
            v["entries"][0]["pinned"] = json!(1)
        }),
        ("model.encoder.zzz", |v| {
            v["model"]["encoder"]["zzz"] = json!(1)
        }),
        ("model.encoder.image_max_tokens: missing", |v| {
            v["model"]["encoder"]
                .as_object_mut()
                .unwrap()
                .remove("image_max_tokens");
        }),
        ("model.encoder.mmproj_digest: expected a string", |v| {
            v["model"]["encoder"]["mmproj_digest"] = json!(null)
        }),
        ("server.ctx: missing", |v| {
            v["server"].as_object_mut().unwrap().remove("ctx");
        }),
    ];
    for (what, edit) in cases {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, edit);
        let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        let Defect::Manifest(m) = d else {
            panic!("{what}: {d:?}")
        };
        assert!(m.contains(what), "{what}: {m}");
    }
}

/// An entry that holds more positions than the slot is `cache_over_ctx`, from the entry and from the header
/// read; a header that is not the manifest's is corrupt.
#[test]
fn an_entry_past_the_context_and_a_header_that_disagrees() {
    let s = Scratch::new("ctx");
    let root = s.root();
    let saved = save(
        &root,
        "w",
        &[(spec(EntryKind::Slot(0)), held(40, Vec::new()), body(30, 1))],
    );
    let e = &saved.manifest.entries[0];
    assert!(e.check_ctx(40).is_ok());
    assert!(matches!(
        e.check_ctx(39),
        Err(CacheError::OverCtx {
            tokens: 40,
            slot_ctx: 39
        })
    ));
    let mut cf = root.open("w.bcache").unwrap();
    let err = refused(cf.entry(0).unwrap().read_held(39));
    assert_eq!(err.code(), "cache_over_ctx");
    // The manifest says five positions; the entry's own header says forty. The digest is made again from the
    // edited fields, so this is a manifest that is consistent with itself and wrong about the entry (a manifest
    // whose digest did not follow its fields is refused earlier, by name: `a_forged_digest_...`).
    rewrite_manifest_consistent(&s.path("w.bcache"), |v| {
        v["entries"][0]["tokens"] = json!(5)
    });
    let mut cf = root.open("w.bcache").unwrap();
    let (_, entry, _, d) = corrupt_parts(refused(cf.entry(0).unwrap().read_held(4096)));
    assert_eq!(entry, Some(0));
    assert!(
        matches!(&d, Defect::EntryHeader(m) if m.contains("40 ids")),
        "{d:?}"
    );
    // An entry that is no entry of the file.
    assert!(matches!(cf.entry(1), Err(CacheError::NotFound { .. })));
}

// ------------------------------------------------------------------- names

/// A name that is not one plain path component is refused before anything is made; so are the names of
/// links and of what is no file.
#[test]
fn a_bad_name_is_refused_and_nothing_is_made() {
    let s = Scratch::new("names");
    let root = s.root();
    let long = "x".repeat(250);
    let no_file_name = [
        "../x",
        "/etc/x",
        "a/b",
        "a\\b",
        "CON",
        "con",
        "NUL.x",
        "Lpt1",
        "COM\u{B2}",
        "",
        ".",
        "..",
        "a..b",
        "trail.",
        " lead",
        "a:b",
    ];
    // These two are file names, though not names to save under: one ends in the suffix, one is too long for it.
    for bad in no_file_name.into_iter().chain(["x.bcache", long.as_str()]) {
        let e = refused(root.create(bad, &opts(), identity(), build()));
        assert!(
            matches!(&e, CacheError::InvalidName { name, .. } if name == bad),
            "{bad:?}: {e}"
        );
        assert_eq!(e.code(), "cache_invalid_name");
    }
    for bad in no_file_name {
        assert_eq!(
            refused(root.open(bad)).code(),
            "cache_invalid_name",
            "{bad:?}"
        );
        assert_eq!(
            refused(root.remove(bad)).code(),
            "cache_invalid_name",
            "{bad:?}"
        );
    }
    assert_eq!(s.names(), Vec::<String>::new());
    // The longest name that fits with its suffix does.
    let fits = "y".repeat(248);
    drop(
        root.create(&fits, &opts(), identity(), build())
            .expect("255 bytes with the suffix"),
    );
    assert_eq!(file_name_of("w").unwrap(), "w.bcache");
    assert_eq!(
        s.names(),
        Vec::<String>::new(),
        "a writer dropped unfinished leaves nothing"
    );
}

#[cfg(unix)]
#[test]
fn a_symbolic_link_is_refused_by_name() {
    use std::os::unix::fs::symlink;
    let s = Scratch::new("links");
    let outside = Scratch::new("links-outside");
    let secret = outside.0.join("secret.bcache");
    fs::write(&secret, b"outside").unwrap();
    let root = s.root();
    symlink(&secret, s.path("link.bcache")).unwrap();
    symlink(&outside.0, s.path("dirlink")).unwrap();
    fs::create_dir(s.path("folder.bcache")).unwrap();

    for e in [
        refused(root.open("link.bcache")),
        refused(root.remove("link.bcache")),
        refused(root.create("link", &opts(), identity(), build())),
        refused(root.open("folder.bcache")),
    ] {
        assert!(matches!(e, CacheError::PathEscape { .. }), "{e}");
        assert_eq!(e.code(), "cache_path_escape");
    }
    let mut over = opts();
    over.overwrite = true;
    let e = refused(root.create("link", &over, identity(), build()));
    assert!(
        matches!(
            e,
            CacheError::PathEscape {
                why: Escape::Symlink,
                ..
            }
        ),
        "{e}"
    );
    assert!(matches!(
        refused(root.open("folder.bcache")),
        CacheError::PathEscape {
            why: Escape::NotRegular,
            ..
        }
    ));
    // The path-taking calls refuse the link themselves: the check is on the open handle, not on a look at the
    // path before it (`a_name_swapped_for_a_link_...` is the race).
    for e in [
        refused(CacheFile::open(&s.path("link.bcache"))),
        refused(CacheFile::list(&s.path("link.bcache"))),
    ] {
        assert!(
            matches!(
                e,
                CacheError::PathEscape {
                    why: Escape::Symlink,
                    ..
                }
            ),
            "{e}"
        );
    }
    assert_eq!(
        fs::read(&secret).unwrap(),
        b"outside",
        "nothing was written through the link"
    );
    assert!(
        fs::symlink_metadata(s.path("link.bcache"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    // The listing names the link's error and skips the other link and the folder.
    let listed = root.list().unwrap().files;
    assert_eq!(
        listed
            .iter()
            .map(|l| l.file_name.as_str())
            .collect::<Vec<_>>(),
        ["link.bcache"]
    );
    assert!(matches!(
        &listed[0].listing,
        Err(CacheError::PathEscape { .. })
    ));
    // A root that is itself a link is resolved once.
    let via = outside.0.join("via");
    symlink(&s.0, &via).unwrap();
    assert_eq!(
        CacheRoot::new(&via).unwrap().dir(),
        fs::canonicalize(&s.0).unwrap()
    );
    // A root that is no folder.
    assert_eq!(refused(CacheRoot::new(&secret)).code(), "cache_io");
}

// ------------------------------------------------------------------- write

/// A write that does not finish leaves nothing: no final file, no partial; a finished one leaves its file.
#[test]
fn a_write_that_fails_leaves_no_file_and_no_partial() {
    let s = Scratch::new("failed");
    let root = s.root();
    // Dropped inside an entry, with more than a chunk already on the drive.
    let w = root.create("a", &opts(), identity(), build()).unwrap();
    let mut e = w
        .begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new()))
        .unwrap();
    e.write_all(&body(CHUNK_BYTES + 5, 1)).unwrap();
    assert_eq!(
        s.names().len(),
        1,
        "the partial exists while the write runs"
    );
    drop(e);
    assert_eq!(s.names(), Vec::<String>::new());
    // Dropped between entries.
    let w = root.create("a", &opts(), identity(), build()).unwrap();
    let e = w
        .begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new()))
        .unwrap();
    let w = e.finish().unwrap();
    drop(w);
    assert_eq!(s.names(), Vec::<String>::new());
    // The engine's failure is the caller's: it returns, the writer drops.
    let r = (|| -> Result<Saved, CacheError> {
        let w = root.create("a", &opts(), identity(), build())?;
        let _e = w.begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new()))?;
        Err(CacheError::Io {
            op: "engine",
            path: PathBuf::new(),
            source: io::Error::other("the engine stopped"),
        })
    })();
    assert!(r.is_err());
    assert_eq!(s.names(), Vec::<String>::new());
    // A header the slot file's layout refuses (a span past the ids) fails the entry and the file. The file
    // names an encoder, which an entry with an image needs before its layout is looked at.
    let w = root
        .create("a", &opts(), identity_with_encoder(), build())
        .unwrap();
    let e = refused(w.begin_entry(spec(EntryKind::Prompt), &held(3, vec![span(2, 5, 1)])));
    assert_eq!(e.code(), "cache_io");
    assert_eq!(s.names(), Vec::<String>::new());
}

/// The record a failed write leaves (a unit test of `Sink::fail`, which the real write path calls: that path is
/// `a_full_drive_is_disk_full_through_the_real_write_path`): a full drive is named, and every write after the
/// failure fails the same way, so a caller that ignored the first error never finishes a file with a hole in it.
#[test]
fn a_failed_write_is_named_and_replayed() {
    let s = Scratch::new("full");
    let mut w = s.root().create("a", &opts(), identity(), build()).unwrap();
    let e = w.sink.fail(io::Error::from(ErrorKind::StorageFull));
    match CacheError::from_io("write", Path::new(""), e) {
        CacheError::DiskFull { dir, needed, free } => {
            assert_eq!(dir, s.root().dir());
            assert_eq!(needed, opts().needed_bytes());
            assert_eq!(free, u64::MAX, "what the probe says now");
        }
        other => panic!("{other}"),
    }
    let later = refused(w.begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new())));
    assert_eq!(later.code(), "cache_io");
    assert!(
        later.to_string().contains("an earlier write failed"),
        "{later}"
    );
    assert_eq!(s.names(), Vec::<String>::new());
    // A write error other than a full drive is the I/O error, with the call and the file.
    let mut w = s.root().create("a", &opts(), identity(), build()).unwrap();
    let e = w.sink.fail(io::Error::from(ErrorKind::PermissionDenied));
    let e = CacheError::from_io("write", Path::new(""), e);
    assert!(
        matches!(&e, CacheError::Io { op: "write", source, .. } if source.kind() == ErrorKind::PermissionDenied),
        "{e}"
    );
}

/// A second save of a name is `cache_exists` at once, and a name taken while the first write ran is
/// `cache_exists` at the rename: the other file stays as it was, the partial is removed. `overwrite` replaces.
#[test]
fn a_second_save_of_a_name_exists() {
    let s = Scratch::new("exists");
    let root = s.root();
    save(&root, "w", &one(100));
    let first = fs::read(s.path("w.bcache")).unwrap();
    let e = refused(root.create("w", &opts(), identity(), build()));
    assert!(
        matches!(&e, CacheError::Exists { file_name } if file_name == "w.bcache"),
        "{e}"
    );
    assert_eq!(e.code(), "cache_exists");
    assert_eq!(fs::read(s.path("w.bcache")).unwrap(), first);
    assert_eq!(s.names(), ["w.bcache"]);

    // The name appears after the writer was made: only the rename can tell.
    let w = root.create("race", &opts(), identity(), build()).unwrap();
    let e = w
        .begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new()))
        .unwrap();
    let w = e.finish().unwrap();
    fs::write(s.path("race.bcache"), b"someone else's").unwrap();
    let e = refused(w.finish());
    assert!(
        matches!(&e, CacheError::Exists { file_name } if file_name == "race.bcache"),
        "{e}"
    );
    assert_eq!(fs::read(s.path("race.bcache")).unwrap(), b"someone else's");
    assert_eq!(
        s.names(),
        ["race.bcache", "w.bcache"],
        "the partial is gone"
    );

    // `overwrite` replaces the file whole.
    let mut over = opts();
    over.overwrite = true;
    let planned = one(300);
    let saved = save_with(&root, "w", &over, &identity(), &planned).unwrap();
    assert_ne!(fs::read(s.path("w.bcache")).unwrap(), first);
    assert_eq!(
        CacheFile::list(&s.path("w.bcache")).unwrap().contents,
        Contents::Container(saved.manifest)
    );
    assert_eq!(s.names(), ["race.bcache", "w.bcache"]);
}

static SAW_AN_EMPTY_FOLDER: AtomicBool = AtomicBool::new(false);

fn probe_that_looks_at_the_folder(dir: &Path) -> Result<u64, os::OsError> {
    SAW_AN_EMPTY_FOLDER.store(
        fs::read_dir(dir).unwrap().next().is_none(),
        Ordering::SeqCst,
    );
    Ok(1)
}

fn probe_that_fails(_: &Path) -> Result<u64, os::OsError> {
    Err(os::OsError::Io(io::Error::from(
        ErrorKind::PermissionDenied,
    )))
}

/// A drive with less than the estimate and its slack free is refused before the first byte: nothing is
/// created, not even the partial.
#[test]
fn low_free_space_is_refused_before_the_first_byte() {
    let s = Scratch::new("space");
    let root = s.root();
    let mut o = opts();
    o.estimate_bytes = 3 << 30;
    o.free_probe = scarce;
    let e = refused(root.create("w", &o, identity(), build()));
    match &e {
        CacheError::DiskFull { dir, needed, free } => {
            assert_eq!(
                (dir.as_path(), *needed, *free),
                (root.dir(), (3 << 30) + (1 << 30), 1 << 20)
            );
        }
        other => panic!("{other}"),
    }
    assert_eq!(e.code(), "cache_disk_full");
    assert_eq!(s.names(), Vec::<String>::new());
    // The probe is asked before the partial exists.
    o.free_probe = probe_that_looks_at_the_folder;
    o.estimate_bytes = 0;
    let _ = root.create("w", &o, identity(), build());
    assert!(
        SAW_AN_EMPTY_FOLDER.load(Ordering::SeqCst),
        "the folder was not empty when the room was asked"
    );
    // The slack is the larger of 1 GiB and a twentieth.
    let needs = |estimate: u64| SaveOptions::new(estimate).needed_bytes();
    assert_eq!(needs(0), 1 << 30);
    assert_eq!(needs(10 << 30), (10 << 30) + (1 << 30));
    assert_eq!(needs(100 << 30), (100 << 30) + (5 << 30));
    assert_eq!(needs(u64::MAX), u64::MAX);
    // The system's own answer, for an estimate no drive holds.
    let mut real = SaveOptions::new(u64::MAX / 4);
    real.created_unix = 0;
    let e = refused(root.create("w", &real, identity(), build()));
    assert!(
        matches!(e, CacheError::DiskFull { free, .. } if free > 0),
        "{e}"
    );
    // A probe that fails is an I/O error naming the call, not a refusal for room.
    o.free_probe = probe_that_fails;
    let e = refused(root.create("w", &o, identity(), build()));
    assert!(
        matches!(
            &e,
            CacheError::Io {
                op: "free bytes",
                ..
            }
        ),
        "{e}"
    );
    assert_eq!(s.names(), Vec::<String>::new());
}

/// The file is its owner's alone, the partial from the first byte.
#[cfg(unix)]
#[test]
fn the_file_and_its_partial_are_mode_0600() {
    use std::os::unix::fs::PermissionsExt;
    let s = Scratch::new("mode");
    let root = s.root();
    let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
    let w = root.create("w", &opts(), identity(), build()).unwrap();
    let partial = s.names().remove(0);
    assert!(
        partial.starts_with(&format!(".bloomery-cache-{}-", std::process::id()))
            && partial.ends_with("..partial"),
        "{partial}"
    );
    assert_eq!(mode(&s.path(&partial)), 0o600);
    let e = w
        .begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new()))
        .unwrap();
    e.finish().unwrap().finish().unwrap();
    assert_eq!(mode(&s.path("w.bcache")), 0o600);
    // An overwrite is as private as the first save.
    let mut over = opts();
    over.overwrite = true;
    save_with(&root, "w", &over, &identity(), &one(10)).unwrap();
    assert_eq!(mode(&s.path("w.bcache")), 0o600);
}

thread_local! {
    static FLUSHED: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

fn record_flush(_: &File, at: u64, len: u64) -> Result<(), os::OsError> {
    FLUSHED.with(|f| f.borrow_mut().push((at, len)));
    Ok(())
}

fn refuse_flush(_: &File, _: u64, _: u64) -> Result<(), os::OsError> {
    Err(os::OsError::Io(io::Error::from(
        ErrorKind::PermissionDenied,
    )))
}

/// A window is written out every `sync_window` bytes: what the save asks the system to flush is what the test
/// reads, window by window (the offset and the length each call got), not a count the writer keeps itself; the
/// windows meet end to end from the file's first byte, and a flush the system refuses fails the save.
#[test]
fn the_page_cache_is_flushed_a_window_at_a_time() {
    let s = Scratch::new("windows");
    let root = s.root();
    let planned = one(3 * CHUNK_BYTES + 1000);
    let mut o = opts();
    o.sync_window = CHUNK;
    o.flush_window = record_flush;
    FLUSHED.with(|f| f.borrow_mut().clear());
    let saved = save_with(&root, "w", &o, &identity(), &planned).unwrap();
    let before_data = HEADER_LEN + FRAME_LEN;
    assert_eq!(
        FLUSHED.with(|f| f.borrow().clone()),
        [
            (0, before_data + CHUNK),
            (before_data + CHUNK, CHUNK),
            (before_data + 2 * CHUNK, CHUNK),
        ],
        "a window for each full chunk, end to end from the first byte; the short last chunk waits for the sync"
    );
    assert_eq!(saved.synced_windows, 3);
    FLUSHED.with(|f| f.borrow_mut().clear());
    o.sync_window = SYNC_WINDOW;
    save_with(&root, "d", &o, &identity(), &planned).unwrap();
    assert!(
        FLUSHED.with(|f| f.borrow().is_empty()),
        "the default window is 64 MiB: nothing was flushed"
    );
    let mut cf = root.open("w.bcache").unwrap();
    let mut want = header_of(&planned[0].1);
    want.extend_from_slice(&planned[0].2);
    assert_eq!(read_entry(&mut cf, 0).unwrap(), want);
    assert_eq!(
        fs::read(s.path("w.bcache")).unwrap(),
        fs::read(s.path("d.bcache")).unwrap()
    );
    // A flush the system refuses is the save's failure, by name, and leaves nothing.
    let mut bad = opts();
    bad.sync_window = CHUNK;
    bad.flush_window = refuse_flush;
    let e = refused(save_with(&root, "x", &bad, &identity(), &planned));
    assert_eq!(e.code(), "cache_io");
    assert_eq!(s.names(), ["d.bcache", "w.bcache"]);
}

/// An entry reads the same whatever the pieces the reader takes it in.
#[test]
fn an_entry_reads_in_any_pieces() {
    let s = Scratch::new("pieces");
    let root = s.root();
    let planned = one(CHUNK_BYTES + 3000);
    save(&root, "w", &planned);
    let mut want = header_of(&planned[0].1);
    want.extend_from_slice(&planned[0].2);
    let mut cf = root.open("w.bcache").unwrap();
    let mut r = cf.entry(0).unwrap();
    let mut got = Vec::new();
    let mut piece = [0u8; 777];
    let mut last = r.remaining();
    assert_eq!(last, want.len() as u64);
    loop {
        let n = r.read(&mut piece).unwrap();
        if n == 0 {
            break;
        }
        got.extend_from_slice(&piece[..n]);
        assert_eq!(r.remaining(), last - n as u64);
        last = r.remaining();
    }
    assert_eq!(got, want);
}

// -------------------------------------------------------- bare slot files

/// An old slot file: the header and a few bytes of state.
fn bare_slot(held: &Held, version: u32, state: &[u8]) -> Vec<u8> {
    let mut b = header_of(held);
    if version == slotfile::V1 {
        b.truncate(24 + 4 * held.ids.len());
        b[8..12].copy_from_slice(&slotfile::V1.to_le_bytes());
    }
    b.extend_from_slice(state);
    b
}

/// A file `/slots` saved is listed as one entry (its positions, its image spans, its vocabulary), is found by
/// the folder's list among the cache files, loads like an entry, and is compared by its vocabulary alone.
#[test]
fn an_old_bare_slot_file_is_listed_as_one_entry() {
    let s = Scratch::new("bare");
    let root = s.root();
    let h = held(6, vec![span(1, 2, 7)]);
    let file = bare_slot(&h, slotfile::VERSION, b"the engine's state");
    fs::write(s.path("slot0.bin"), &file).unwrap();
    let plain = held(3, Vec::new());
    fs::write(
        s.path("v1.bin"),
        bare_slot(&plain, slotfile::V1, b"v1 state"),
    )
    .unwrap();
    fs::write(s.path("notes.txt"), b"not a cache").unwrap();
    fs::create_dir(s.path("folder")).unwrap();
    fs::write(s.path(".bloomery-slot-1-1..partial"), file.clone()).unwrap();
    save(&root, "w", &one(10));

    let listed = root.list().unwrap().files;
    let names: Vec<&str> = listed.iter().map(|l| l.file_name.as_str()).collect();
    assert_eq!(
        names,
        ["slot0.bin", "v1.bin", "w.bcache"],
        "the notes, the folder and the partial are no cache files"
    );
    let bare = |l: &Listed| match &l.listing.as_ref().unwrap().contents {
        Contents::Bare(b) => b.clone(),
        Contents::Container(_) => panic!("a container"),
    };
    assert_eq!(
        bare(&listed[0]),
        Bare {
            slot_version: 2,
            n_vocab: 8,
            tokens: 6,
            media: h.media.clone()
        }
    );
    assert_eq!(
        bare(&listed[1]),
        Bare {
            slot_version: 1,
            n_vocab: 8,
            tokens: 3,
            media: Vec::new()
        }
    );
    let l0 = listed[0].listing.as_ref().unwrap();
    assert_eq!(
        (l0.entry_count(), l0.tokens(), l0.file_len),
        (1, vec![6], file.len() as u64)
    );
    assert!(listed[0].modified_unix.is_some());

    // It loads: the header through the entry reader, then the engine's part to the end of the file.
    let mut cf = root.open("slot0.bin").unwrap();
    assert_eq!(cf.listing().entry_count(), 1);
    let mut r = cf.entry(0).unwrap();
    assert_eq!(r.read_held(4096).unwrap(), h);
    let mut rest = Vec::new();
    r.read_to_end(&mut rest).unwrap();
    assert_eq!(rest, b"the engine's state");
    assert!(matches!(cf.entry(1), Err(CacheError::NotFound { .. })));
    let mut cf = root.open("v1.bin").unwrap();
    assert_eq!(cf.entry(0).unwrap().read_held(4096).unwrap(), plain);
    // Its identity is its vocabulary, and, when it holds an image, an encoder it cannot name: the container
    // cannot verify what encoded those rows, so it refuses the file by `encoder` (the `/slots restore` route,
    // which does not go through the container, is unchanged). It lists with no encoder and unverified.
    let image = listed[0].listing.as_ref().unwrap();
    let plain_file = listed[1].listing.as_ref().unwrap();
    assert!(!image.verified() && !plain_file.verified());
    assert_eq!((image.encoder(), plain_file.encoder()), (None, None));
    plain_file.check_identity(&identity()).unwrap();
    let encoder_diff = |n: usize| Diff {
        field: "encoder",
        file: format!(
            "{NONE}: a bare slot file names no encoder, though it holds {n} image span(s)"
        ),
        server: NONE.to_owned(),
    };
    let CacheError::IdentityMismatch { differs } = refused(image.check_identity(&identity()))
    else {
        unreachable!()
    };
    assert_eq!(differs, [encoder_diff(1)], "an image in a bare file");
    // A server that has an encoder does not make the file's unknown one known.
    let CacheError::IdentityMismatch { differs } =
        refused(image.check_identity(&identity_with_encoder()))
    else {
        unreachable!()
    };
    assert_eq!(differs.len(), 1);
    assert_eq!(
        (differs[0].field, differs[0].server.as_str()),
        ("encoder", "sha256:mm (64..1024 tokens)")
    );
    let mut srv = identity();
    srv.n_vocab = 9;
    let CacheError::IdentityMismatch { differs } = refused(plain_file.check_identity(&srv)) else {
        unreachable!()
    };
    assert_eq!(
        differs,
        [Diff {
            field: "n_vocab",
            file: "8".to_owned(),
            server: "9".to_owned()
        }]
    );
    // Both at once: the vocabulary first, then the encoder.
    let CacheError::IdentityMismatch { differs } = refused(image.check_identity(&srv)) else {
        unreachable!()
    };
    assert_eq!(
        differs.iter().map(|d| d.field).collect::<Vec<_>>(),
        ["n_vocab", "encoder"]
    );
    // A listed old file can be deleted; a file that is neither kind cannot.
    root.remove("slot0.bin").unwrap();
    assert!(matches!(
        refused(root.remove("notes.txt")),
        CacheError::InvalidName { .. }
    ));
    assert!(matches!(
        refused(root.remove("slot0.bin")),
        CacheError::NotFound { .. }
    ));
    root.remove("w.bcache").unwrap();
    assert!(s.path("notes.txt").exists() && !s.path("w.bcache").exists());
}

/// A slot file that is cut or of another version is listed with its error.
#[test]
fn a_broken_bare_slot_file_is_listed_with_its_error() {
    let s = Scratch::new("barebroken");
    let h = held(6, Vec::new());
    let file = bare_slot(&h, slotfile::VERSION, b"state");
    fs::write(s.path("cut.bin"), &file[..28]).unwrap();
    fs::write(s.path("nospans.bin"), &file[..24 + 4 * 6 + 4]).unwrap();
    let mut v3 = file.clone();
    v3[8..12].copy_from_slice(&3u32.to_le_bytes());
    fs::write(s.path("v3.bin"), v3).unwrap();
    let mut many = file;
    let at = 24 + 4 * 6;
    many[at..at + 8].copy_from_slice(&99u64.to_le_bytes());
    fs::write(s.path("many.bin"), many).unwrap();
    let listed = s.root().list().unwrap().files;
    let by = |n: &str| {
        listed
            .iter()
            .find(|l| l.file_name == n)
            .unwrap()
            .listing
            .as_ref()
            .unwrap_err()
    };
    assert!(matches!(
        by("cut.bin"),
        CacheError::Corrupt {
            defect: Defect::Truncated,
            ..
        }
    ));
    assert!(matches!(
        by("nospans.bin"),
        CacheError::Corrupt {
            defect: Defect::Truncated,
            ..
        }
    ));
    assert!(matches!(
        by("v3.bin"),
        CacheError::Version {
            file: 3,
            supported: 2
        }
    ));
    assert!(matches!(
        by("many.bin"),
        CacheError::Corrupt {
            defect: Defect::Truncated,
            ..
        }
    ));
}

// ------------------------------------------------------------------- sweep

/// A partial whose process is gone is removed; a live process's partial and every other file stay.
#[test]
fn sweep_removes_a_dead_partial_and_nothing_else() {
    let s = Scratch::new("sweep");
    let me = std::process::id();
    // No process has this id: past every platform's range of ids.
    let dead = "2000000000";
    let dead_cache = format!(".bloomery-cache-{dead}-0..partial");
    let dead_slot = format!(".bloomery-slot-{dead}-7..partial");
    let live = format!(".bloomery-cache-{me}-9..partial");
    // A name of the right shape whose process cannot be asked after: kept.
    let unknown = ".bloomery-cache-0-1..partial".to_owned();
    let others = [
        "w.bcache".to_owned(),
        "slot0.bin".to_owned(),
        format!(".bloomery-cache-{dead}-0..partial.keep"),
        format!("bloomery-cache-{dead}-0..partial"),
        format!(".bloomery-cache-{dead}..partial"),
        ".bloomery-cache-x-1..partial".to_owned(),
        format!(".bloomery-cache-{dead}-x..partial"),
        format!(".bloomery-cache-{dead}-1-2..partial"),
        format!(".bloomery-Cache-{dead}-1..partial"),
    ];
    for name in [&dead_cache, &dead_slot, &live, &unknown]
        .into_iter()
        .chain(&others)
    {
        fs::write(s.path(name), b"x").unwrap();
    }
    // A folder that looks like a partial is no file.
    fs::create_dir(s.path(&format!(".bloomery-cache-{dead}-5..partial"))).unwrap();
    let swept = s.root().sweep_partials().unwrap();
    let mut kept: Vec<String> = others.to_vec();
    kept.push(live.clone());
    kept.push(unknown.clone());
    kept.push(format!(".bloomery-cache-{dead}-5..partial"));
    kept.sort();
    if cfg!(unix) {
        let mut gone = vec![dead_cache, dead_slot];
        gone.sort();
        assert_eq!(swept.removed, gone);
        assert_eq!(swept.kept, [unknown, live]);
        assert_eq!(s.names(), kept);
    } else {
        // Windows has no call here that says a process is gone: nothing is removed.
        assert!(swept.removed.is_empty());
    }
    assert!(swept.to_string().contains("removed"), "{swept}");
    // A second sweep finds nothing more.
    assert!(sweep_partials(&s.0).unwrap().removed.is_empty());
}

/// A pid this process may not signal is a live process: its partial stays. Pid 1 is there on every machine this
/// runs on and is not ours unless the test runs as root; the answer `kill` gives for a process we may not
/// signal is classified on its own, so the arm is held whoever runs the test.
#[cfg(unix)]
#[test]
fn a_partial_of_a_process_we_may_not_signal_is_kept() {
    assert_eq!(exists_after_kill_error(Some(libc::EPERM)), Some(true));
    assert_eq!(exists_after_kill_error(Some(libc::ESRCH)), Some(false));
    assert_eq!(exists_after_kill_error(Some(libc::EINVAL)), None);
    assert_eq!(exists_after_kill_error(None), None);
    assert_eq!(pid_alive(1), Some(true), "init exists, signalled or not");
    let s = Scratch::new("sweep-eperm");
    let init = ".bloomery-cache-1-0..partial";
    fs::write(s.path(init), b"x").unwrap();
    let swept = s.root().sweep_partials().unwrap();
    assert_eq!(swept.kept, [init]);
    assert!(swept.removed.is_empty(), "{swept}");
    assert!(s.path(init).exists());
}

#[test]
fn a_partials_name_holds_its_process() {
    assert_eq!(partial_pid(".bloomery-cache-42-0..partial"), Some(42));
    assert_eq!(partial_pid(".bloomery-slot-7-12..partial"), Some(7));
    for bad in [
        "w.bcache",
        ".bloomery-cache-42-0",
        "cache-42-0..partial",
        ".bloomery-cache-42..partial",
        ".bloomery-cache-42-0-1..partial",
        ".bloomery--42-0..partial",
        ".bloomery-cache-4x-0..partial",
        ".bloomery-cache-42-x..partial",
        ".bloomery-cache--1-0..partial",
    ] {
        assert_eq!(partial_pid(bad), None, "{bad}");
    }
    let name = partial_name();
    assert_eq!(partial_pid(&name), Some(std::process::id()), "{name}");
    assert_ne!(name, partial_name());
}

// ------------------------------------------------------------------ digest

fn shard(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, bytes).unwrap();
    p
}

/// The digest holds the first shard's head and sixteen samples, every later shard's head and four
/// samples, and the shard count and sizes: a byte outside them is not in it (the file is hundreds of GB),
/// a copy of the files in another place is the same.
#[test]
fn the_model_digest_samples_the_files_and_holds_their_sizes() {
    let s = Scratch::new("digest");
    let big = body(20 << 20, 5);
    let a = shard(&s.0, "a.gguf", &big);
    let b = shard(&s.0, "b.gguf", &body(5000, 6));
    let base = model_digest(&[&a, &b]).unwrap();
    assert_eq!(base.shard_bytes, [20 << 20, 5000]);
    assert!(
        base.digest.starts_with("sha256:") && base.digest.len() == 7 + 64,
        "{}",
        base.digest
    );
    assert_eq!(
        model_digest(&[&a, &b]).unwrap(),
        base,
        "the same files, the same digest"
    );

    // A copy somewhere else, written later.
    let other = Scratch::new("digest-copy");
    let (a2, b2) = (
        shard(&other.0, "x.gguf", &big),
        shard(&other.0, "y.gguf", &body(5000, 6)),
    );
    assert_eq!(
        model_digest(&[&a2, &b2]).unwrap(),
        base,
        "paths and times are no part of it"
    );

    let changed = |at: usize| {
        let mut v = big.clone();
        v[at] ^= 1;
        let p = shard(&other.0, "z.gguf", &v);
        model_digest(&[&p, &b]).unwrap()
    };
    assert_ne!(changed(10), base, "the head");
    assert_ne!(
        changed((20 << 20) - 1),
        base,
        "the last sample ends at the file's end"
    );
    let span = (20usize << 20) - usize::try_from(DIGEST_SAMPLE_BYTES).unwrap();
    assert_ne!(changed(span / 15 * 7 + 100), base, "a sample");
    // 4.5 MiB lies between samples 3 and 4 of a file this size: not read.
    assert_eq!(
        changed(4_718_592),
        base,
        "a byte between the samples is not in the digest"
    );
    // The second shard's size is in it, and so are its bytes (PIN(2026-12-08): this line held that the
    // second shard's bytes were not, which let a state made with other weights load under this identity;
    // every shard is sampled now, [`a_later_shard_that_differs_at_the_same_sizes_is_another_model`]).
    let b_longer = shard(&other.0, "b2.gguf", &body(5001, 6));
    assert_ne!(model_digest(&[&a, &b_longer]).unwrap().digest, base.digest);
    let b_other = shard(&other.0, "b3.gguf", &body(5000, 7));
    assert_ne!(model_digest(&[&a, &b_other]).unwrap().digest, base.digest);
    assert_ne!(
        model_digest(&[&a]).unwrap().digest,
        base.digest,
        "the shard count"
    );
    // A small file is read whole.
    let tiny = shard(&s.0, "t.gguf", b"tiny");
    assert_eq!(model_digest(&[&tiny]).unwrap().shard_bytes, [4]);
    // No shard, and a shard that is not there.
    assert_eq!(model_digest::<PathBuf>(&[]).unwrap_err().code(), "cache_io");
    assert_eq!(
        model_digest(&[s.0.join("missing.gguf")])
            .unwrap_err()
            .code(),
        "cache_io"
    );
}

/// Two shard sets of the same sizes and the same first shard that differ in a later shard are two models:
/// a state made with the other weights must not load. The difference is at the later shard's head, at a
/// sample in its middle and at its last byte, each by itself. Mutant: the digest reads the first shard
/// only, the old rule (red there, 2026-12-08: every one of them is the same digest).
#[test]
fn a_later_shard_that_differs_at_the_same_sizes_is_another_model() {
    let s = Scratch::new("digest-later");
    let first = shard(&s.0, "a.gguf", &body(3 << 20, 1));
    let later = body(1 << 20, 2);
    let second = shard(&s.0, "b.gguf", &later);
    let third = shard(&s.0, "c.gguf", &body(70_000, 3));
    let base = model_digest(&[&first, &second, &third]).unwrap();
    let span = later.len() - usize::try_from(DIGEST_SAMPLE_BYTES).unwrap();
    // The head, the middle sample (the third of four, at two thirds of the span), the last byte.
    for (what, at) in [
        ("the head", 10),
        ("a sample in the middle", span / 3 * 2 + 100),
        ("the last byte", later.len() - 1),
    ] {
        let mut v = later.clone();
        v[at] ^= 1;
        let p = shard(&s.0, "b2.gguf", &v);
        assert_ne!(
            model_digest(&[&first, &p, &third]).unwrap().digest,
            base.digest,
            "{what} of the second shard"
        );
    }
    // The same for the last shard of three.
    let mut v = body(70_000, 3);
    v[69_999] ^= 1;
    let p = shard(&s.0, "c2.gguf", &v);
    assert_ne!(
        model_digest(&[&first, &second, &p]).unwrap().digest,
        base.digest,
        "the third shard"
    );
    // The order of the shards is part of the identity.
    assert_ne!(
        model_digest(&[&first, &third, &second]).unwrap().digest,
        base.digest
    );
    // A byte between the later shard's samples is not read: the digest is a sample, not a hash.
    let mut v = later;
    v[200_000] ^= 1;
    let p = shard(&s.0, "b3.gguf", &v);
    assert_eq!(
        model_digest(&[&first, &p, &third]).unwrap().digest,
        base.digest,
        "a byte between the samples"
    );
}

/// What the digest reads is bounded by the shard count: the first shard's 1 MiB and sixteen 64 KiB samples
/// (2 MiB) and, of each later shard, its 64 KiB head and four 64 KiB samples (320 KiB), whatever the
/// sizes. Mutant: the first shard's share read of every shard (`bytes_read` 64 × 2 MiB).
#[test]
fn the_model_digest_reads_a_bounded_share_of_every_shard() {
    let s = Scratch::new("digest-bytes");
    let first = shard(&s.0, "a.gguf", &body(3 << 20, 1));
    let later: Vec<PathBuf> = (1..64)
        .map(|i| shard(&s.0, &format!("s{i}.gguf"), &body(200_000 + i, i)))
        .collect();
    let mut all = vec![first.clone()];
    all.extend(later.iter().cloned());
    for (n, bytes) in [
        (1usize, 2 << 20),
        (8, (2 << 20) + 7 * 5 * (64 << 10)),
        (64, (2 << 20) + 63 * 5 * (64 << 10)),
    ] {
        let d = model_digest(&all[..n]).unwrap();
        assert_eq!(d.shard_bytes.len(), n);
        assert_eq!(d.bytes_read, bytes as u64, "{n} shards");
    }
    // A shard shorter than a sample is read whole by its head and by each of its four samples.
    let tiny = shard(&s.0, "t.gguf", &body(1000, 9));
    assert_eq!(
        model_digest(&[&first, &tiny]).unwrap().bytes_read,
        (2 << 20) + 5 * 1000
    );
}

// ------------------------------------------------------------------ errors

#[test]
fn every_error_has_its_code_and_travels_through_io() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<CacheError>();
    let all = [
        (
            CacheError::InvalidName {
                name: "n".into(),
                reason: "r",
            },
            "cache_invalid_name",
        ),
        (
            CacheError::PathEscape {
                path: PathBuf::from("p"),
                why: Escape::Symlink,
            },
            "cache_path_escape",
        ),
        (CacheError::NotFound { what: "w".into() }, "cache_not_found"),
        (
            CacheError::Exists {
                file_name: "f".into(),
            },
            "cache_exists",
        ),
        (
            CacheError::Version {
                file: 2,
                supported: 1,
            },
            "cache_version",
        ),
        (
            CacheError::Corrupt {
                offset: 9,
                entry: Some(1),
                chunk: Some(2),
                defect: Defect::Truncated,
            },
            "cache_corrupt",
        ),
        (
            CacheError::DiskFull {
                dir: PathBuf::from("d"),
                needed: 2,
                free: 1,
            },
            "cache_disk_full",
        ),
        (
            CacheError::IdentityMismatch {
                differs: Vec::new(),
            },
            "cache_identity_mismatch",
        ),
        (
            CacheError::OverCtx {
                tokens: 2,
                slot_ctx: 1,
            },
            "cache_over_ctx",
        ),
        (
            CacheError::Io {
                op: "o",
                path: PathBuf::from("p"),
                source: io::Error::other("e"),
            },
            "cache_io",
        ),
        (
            CacheError::EntryNameInvalid {
                name: "n".into(),
                reason: "r".into(),
            },
            "cache_name_invalid",
        ),
        (
            CacheError::EntryNameDuplicate { name: "n".into() },
            "cache_name_duplicate",
        ),
        (
            CacheError::MessagesTooLarge {
                entry: 2,
                bytes: 9,
                max: 8,
            },
            "cache_messages_too_large",
        ),
        (
            CacheError::MessagesInvalid { why: "w".into() },
            "cache_messages_invalid",
        ),
        (
            CacheError::ManifestTooLarge {
                bytes: 9,
                max: 8,
                largest: Some(Largest {
                    entry: 1,
                    field: "messages",
                    bytes: 7,
                }),
            },
            "cache_manifest_too_large",
        ),
        (
            CacheError::ManifestTooMany {
                field: "media",
                entry: Some(1),
                count: 9,
                max: 8,
            },
            "cache_manifest_too_large",
        ),
    ];
    for (e, code) in all {
        assert_eq!(e.code(), code);
        let shown = e.to_string();
        let back = CacheError::from_io("read", Path::new("x"), e.into_io());
        assert_eq!(
            (back.code(), back.to_string()),
            (code, shown),
            "{code} survives an io::Error"
        );
    }
    let shown = CacheError::Corrupt {
        offset: 9,
        entry: Some(1),
        chunk: Some(2),
        defect: Defect::Truncated,
    }
    .to_string();
    assert!(
        shown.contains("byte 9") && shown.contains("entry 1, chunk 2"),
        "{shown}"
    );
    // Any other io::Error is the call's.
    let e = CacheError::from_io("read", Path::new("x"), io::Error::from(ErrorKind::NotFound));
    assert!(
        matches!(&e, CacheError::Io { op: "read", source, .. } if source.kind() == ErrorKind::NotFound),
        "{e}"
    );
}

// ============================================================ the container's review: untrusted files

/// A file saved as `name` with one small entry, its manifest text then rewritten by `f` (the trailer follows).
fn craft(s: &Scratch, name: &str, f: impl FnOnce(String) -> String) -> (PathBuf, Saved) {
    let saved = save(&s.root(), name, &one(100));
    let path = s.path(&format!("{name}.bcache"));
    let mut bytes = fs::read(&path).unwrap();
    let start = manifest_start(&bytes);
    let text = String::from_utf8(bytes[start..bytes.len() - 20].to_vec()).unwrap();
    set_manifest(&mut bytes, start, f(text).as_bytes());
    fs::write(&path, bytes).unwrap();
    (path, saved)
}

/// Where an entry of `craft` ends its manifest text: after `pinned`, the last key an entry with no name, parent
/// or messages has.
const ENTRY_TAIL: &str = "\"pinned\":false}]}";

/// JSON text of `n` bytes that is an array of one string (`messages` are an array).
fn string_text(n: usize) -> String {
    format!("[\"{}\"]", "x".repeat(n - 4))
}

/// JSON text of about `n` bytes that is a list of numbers (each costs a value in a tree).
fn numbers_text(n: usize) -> String {
    format!("[{}0]", "0,".repeat(n / 2 - 1))
}

fn text_messages(n: usize) -> Messages {
    Messages::from_json(&string_text(n)).unwrap()
}

fn with_messages(m: Messages) -> EntrySpec {
    EntrySpec {
        messages: Some(m),
        ..spec(EntryKind::Prompt)
    }
}

/// The manifest's length as the file's trailer says it.
fn manifest_len_of(path: &Path) -> u64 {
    let bytes = fs::read(path).unwrap();
    u64::from_le_bytes(
        bytes[bytes.len() - 20..bytes.len() - 12]
            .try_into()
            .unwrap(),
    )
}

// ----------------------------------------------------------- F1: memory on read

/// A file made on purpose to fill the reader's memory: valid in every way but its size, its manifest 66 MB of a
/// list of numbers (as a tree of values that took 2.98 GB and 1.7 s of a listing). The trailer's length alone
/// refuses it, by name, before one byte of the manifest is read: the allocation is the proof.
#[test]
fn a_manifest_past_the_cap_is_refused_unread() {
    let s = Scratch::new("bigmanifest");
    let (path, _) = craft(&s, "big", |text| {
        text.replacen(
            ENTRY_TAIL,
            &format!(
                "\"pinned\":false,\"messages\":{}}}]}}",
                numbers_text(66_000_000)
            ),
            1,
        )
    });
    assert!(manifest_len_of(&path) > 66_000_000);
    let (r, peak) = peak_bytes(|| CacheFile::list(&path));
    let (offset, entry, chunk, d) = corrupt_parts(refused(r));
    assert_eq!((entry, chunk), (None, None));
    assert!(offset > 0);
    assert!(
        matches!(d, Defect::ManifestLength { len, room } if len > 66_000_000 && room == MANIFEST_MAX),
        "{d:?}"
    );
    assert!(
        peak < 1 << 20,
        "{peak} bytes were allocated for a manifest refused by its length"
    );
    // The folder's list says the same of it, and only of it.
    let listed = s.root().list().unwrap();
    assert!(!listed.truncated);
    assert!(matches!(
        listed.files[0].listing,
        Err(CacheError::Corrupt {
            defect: Defect::ManifestLength { .. },
            ..
        })
    ));
}

/// A manifest of 15 MiB that fits the cap is read as text: four entries whose `messages` are lists of millions
/// of numbers are held at what their text costs, not a value for each number. Counted from before the read to its
/// peak, the whole listing holds under twice the manifest (the bound the spec asks for is four times).
#[test]
fn a_manifest_near_the_cap_is_held_as_text_not_as_a_tree() {
    let s = Scratch::new("nearcap");
    let n = MESSAGES_MAX - 100_000;
    let planned: Vec<Planned> = (0..4)
        .map(|i| {
            (
                with_messages(Messages::from_json(&numbers_text(n)).unwrap()),
                held(5, Vec::new()),
                body(10, i),
            )
        })
        .collect();
    let saved = save_with(&s.root(), "near", &opts(), &identity(), &planned).unwrap();
    let path = s.path("near.bcache");
    let mlen = usize::try_from(manifest_len_of(&path)).unwrap();
    assert!(
        (15 << 20) < mlen && mlen <= usize::try_from(MANIFEST_MAX).unwrap(),
        "{mlen}"
    );
    let (listing, peak) = peak_bytes(|| CacheFile::list(&path).unwrap());
    eprintln!(
        "a manifest of {mlen} bytes: peak {peak} bytes while listing ({:.2}x)",
        peak as f64 / mlen as f64
    );
    assert_eq!(manifest_of(&listing), &saved.manifest);
    assert!(
        peak < 4 * mlen,
        "listing a {mlen} byte manifest held {peak} bytes at its peak"
    );
    assert!(peak < 2 * mlen + (1 << 20), "{peak} for {mlen}");
    // What a tree would cost, for the record: the messages as a tree are many times the text.
    let tree = peak_bytes(|| {
        saved.manifest.entries[0]
            .messages
            .as_ref()
            .unwrap()
            .to_value()
            .unwrap()
    })
    .1;
    assert!(
        tree > 8 * n,
        "a tree of the same messages is {tree} bytes for {n} of text"
    );
}

/// Lists of numbers are read into numbers, each refused past what the file could hold: a manifest padded with
/// checksums is cut at the file's room for chunks, and one with more shards than a model has is cut at the cap.
/// Neither is held as a value per number.
#[test]
fn a_list_longer_than_the_file_could_hold_is_refused_as_it_is_read() {
    let s = Scratch::new("longlists");
    let first = save(&s.root(), "probe", &one(100)).manifest.entries[0].chunk_crc32[0];
    let zeros = "0,".repeat(4_000_000);
    let (path, _) = craft(&s, "crcs", |text| {
        text.replacen(
            &format!("\"chunk_crc32\":[{first}]"),
            &format!("\"chunk_crc32\":[{zeros}0]"),
            1,
        )
    });
    let mlen = usize::try_from(manifest_len_of(&path)).unwrap();
    let (r, peak) = peak_bytes(|| CacheFile::list(&path));
    let (_, _, _, d) = corrupt_parts(refused(r));
    let Defect::Manifest(m) = d else {
        panic!("{d:?}")
    };
    assert!(
        m.contains("entries[0].chunk_crc32") && m.contains("more than 1 elements"),
        "{m}"
    );
    assert!(peak < 4 * mlen, "{peak} bytes for a manifest of {mlen}");

    let (path, _) = craft(&s, "shards", |text| {
        text.replacen(
            "\"shards\":[10,20]",
            &format!("\"shards\":[{}0]", "0,".repeat(SHARDS_MAX)),
            1,
        )
    });
    let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    let Defect::Manifest(m) = d else {
        panic!("{d:?}")
    };
    assert!(
        m.contains("model.shards") && m.contains("more than 4096"),
        "{m}"
    );
}

/// `messages` nests to a bounded depth: the writer's text, a file's, and the manifest as a whole. A manifest
/// nested a million levels deep is an error, not a stack overflow.
#[test]
fn messages_and_the_manifest_nest_to_a_bounded_depth() {
    let nested = |d: usize| format!("{}{}", "[".repeat(d), "]".repeat(d));
    assert!(Messages::from_json(&nested(MESSAGES_DEPTH_MAX)).is_ok());
    let e = refused(Messages::from_json(&nested(MESSAGES_DEPTH_MAX + 1)));
    assert_eq!(e.code(), "cache_messages_invalid");
    assert!(
        refused(Messages::from_json("[1,"))
            .to_string()
            .contains("EOF")
            || refused(Messages::from_json("{")).code() == "cache_messages_invalid"
    );
    // Brackets in a string are no nesting.
    assert!(Messages::from_json(&format!("[\"{}\"]", "[".repeat(1000))).is_ok());

    let s = Scratch::new("depth");
    let inside = |d: usize| {
        move |text: String| {
            text.replacen(
                ENTRY_TAIL,
                &format!("\"pinned\":false,\"messages\":{}}}]}}", nested(d)),
                1,
            )
        }
    };
    let (path, _) = craft(&s, "ok", inside(MESSAGES_DEPTH_MAX));
    let listing = CacheFile::list(&path).unwrap();
    assert_eq!(
        manifest_of(&listing).entries[0]
            .messages
            .as_ref()
            .unwrap()
            .as_str(),
        nested(MESSAGES_DEPTH_MAX)
    );
    for (i, d) in [MESSAGES_DEPTH_MAX + 1, 100_000, 8_000_000]
        .into_iter()
        .enumerate()
    {
        let (path, _) = craft(&s, &format!("deep{i}"), inside(d));
        let (_, _, _, defect) = corrupt_parts(refused(CacheFile::list(&path)));
        assert!(
            matches!(&defect, Defect::Manifest(m) if m.contains("nested deeper")),
            "{d}: {defect:?}"
        );
    }
    // The review's own probe: the manifest is nothing but brackets.
    let (path, _) = craft(&s, "brackets", |_| nested(1_000_000));
    let (_, _, _, defect) = corrupt_parts(refused(CacheFile::list(&path)));
    assert!(matches!(defect, Defect::Manifest(_)), "{defect:?}");
}

/// An entry's `messages` past the cap is refused by the reader even when the whole manifest is under its cap.
#[test]
fn a_file_whose_messages_pass_their_cap_is_corrupt() {
    let s = Scratch::new("bigmessages");
    let at = |n: usize| {
        move |text: String| {
            text.replacen(
                ENTRY_TAIL,
                &format!("\"pinned\":false,\"messages\":{}}}]}}", string_text(n)),
                1,
            )
        }
    };
    let (path, _) = craft(&s, "fits", at(MESSAGES_MAX));
    assert!(CacheFile::list(&path).is_ok());
    let (path, _) = craft(&s, "over", at(MESSAGES_MAX + 1));
    let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    assert!(
        matches!(&d, Defect::Manifest(m) if m.contains("entries[0].messages") && m.contains("at most")),
        "{d:?}"
    );
}

/// One page of a listing of a folder is bounded in files and in bytes held, and says what it left: a count and
/// a cursor, never a silent stop.
#[test]
fn one_list_call_is_bounded_and_says_what_it_left() {
    let s = Scratch::new("listcaps");
    let root = s.root();
    for name in ["a", "b", "c", "d", "e"] {
        save(&root, name, &one(10));
    }
    let all = root.list().unwrap();
    assert_eq!((all.files.len(), all.truncated, all.unread), (5, false, 0));

    // At most three files looked at.
    let some = root.list_within(3, u64::MAX, None).unwrap();
    assert_eq!(
        (some.files.len(), some.truncated, some.unread),
        (3, true, 2)
    );
    // At most so many bytes held: a file is charged what it read or what its listing holds, whichever is the
    // larger (2026-12-07, k1fix2, findings 1 and 3: before, the length its trailer claimed). The five files are
    // alike, so one costs a fifth of the page; two fit in two files' bytes and one more, and the other three
    // are counted, with the cursor that leads to them.
    let one_manifest = manifest_len_of(&s.path("a.bcache"));
    assert!(
        all.files
            .iter()
            .all(|l| manifest_len_of(&s.path(&l.file_name)) == one_manifest),
        "the five files are alike"
    );
    assert_eq!(all.charged % 5, 0);
    let cost = all.charged / 5;
    assert!(
        cost >= one_manifest,
        "a file is charged at least the bytes it read"
    );
    let some = root.list_within(10, 2 * cost + 1, None).unwrap();
    assert_eq!(
        (some.files.len(), some.truncated, some.unread),
        (2, true, 3)
    );
    assert_eq!(some.next.as_deref(), Some("b.bcache"));
    let exact = root.list_within(10, 5 * cost, None).unwrap();
    assert_eq!((exact.files.len(), exact.truncated), (5, false));
    assert_eq!(exact.next, None);

    // The real bound: past LIST_FILES_MAX files, the rest are counted (empty files, which list as errors).
    let big = Scratch::new("listmax");
    for i in 0..(LIST_FILES_MAX + 3) {
        fs::write(big.path(&format!("f{i}.bcache")), b"").unwrap();
    }
    let listed = big.root().list().unwrap();
    assert_eq!(listed.files.len(), LIST_FILES_MAX);
    assert_eq!((listed.truncated, listed.unread), (true, 3));
    assert_eq!(LIST_BYTES_MAX, 256 << 20);
    assert_eq!(MANIFEST_MAX, 16 << 20);
}

// ------------------------------------------------- F2: the writer and the reader share the caps

/// A save that returns `Ok` is a file a listing reads, at every size around the two caps; a save past a cap is
/// refused by name with nothing left on the drive. `messages` of exactly the cap are taken, one byte more is
/// `cache_messages_too_large`; a manifest of exactly the cap is taken, one byte more is `cache_manifest_too_large`.
#[test]
fn what_the_writer_accepts_the_reader_accepts() {
    let s = Scratch::new("caps");
    let root = s.root();
    for n in [
        MESSAGES_MAX - 1,
        MESSAGES_MAX,
        MESSAGES_MAX + 1,
        MESSAGES_MAX + 2,
    ] {
        let r = save_with(
            &root,
            "m",
            &opts(),
            &identity(),
            &[(
                with_messages(text_messages(n.min(MESSAGES_MAX + 2))),
                held(5, Vec::new()),
                body(10, 1),
            )],
        );
        if n <= MESSAGES_MAX {
            let saved = r.unwrap_or_else(|e| panic!("{n}: {e}"));
            let listing =
                CacheFile::list(&s.path("m.bcache")).unwrap_or_else(|e| panic!("{n}: {e}"));
            assert_eq!(manifest_of(&listing), &saved.manifest, "{n}");
            fs::remove_file(s.path("m.bcache")).unwrap();
        } else {
            let e = refused(r);
            assert_eq!(e.code(), "cache_messages_too_large", "{n}");
            assert!(
                matches!(e, CacheError::MessagesTooLarge { entry: 0, bytes, max } if bytes == n as u64 && max == MESSAGES_MAX as u64),
                "{n}"
            );
            assert_eq!(s.names(), Vec::<String>::new(), "{n}: nothing is left");
        }
    }

    // The whole manifest: three entries of the largest messages and a fourth sized so that the manifest is
    // `MANIFEST_MAX + delta` bytes. The fixed part is measured by a save with an empty fourth (`[""]`, 4 bytes).
    let plan = |last: usize| -> Vec<Planned> {
        (0..4)
            .map(|i| {
                let n = if i < 3 { MESSAGES_MAX } else { last };
                (
                    with_messages(text_messages(n)),
                    held(5, Vec::new()),
                    body(10, i),
                )
            })
            .collect()
    };
    save_with(&root, "base", &opts(), &identity(), &plan(4)).unwrap();
    let fixed = manifest_len_of(&s.path("base.bcache")) - 4;
    fs::remove_file(s.path("base.bcache")).unwrap();
    for delta in [-2i64, -1, 0, 1, 2] {
        let last = usize::try_from(i64::try_from(MANIFEST_MAX - fixed).unwrap() + delta).unwrap();
        assert!(last > 4 && last <= MESSAGES_MAX, "{last}");
        let r = save_with(&root, "t", &opts(), &identity(), &plan(last));
        if delta <= 0 {
            let saved = r.unwrap_or_else(|e| panic!("{delta}: {e}"));
            let path = s.path("t.bcache");
            assert_eq!(
                i64::try_from(manifest_len_of(&path)).unwrap(),
                i64::try_from(MANIFEST_MAX).unwrap() + delta
            );
            let listing = CacheFile::list(&path).unwrap_or_else(|e| panic!("{delta}: {e}"));
            assert_eq!(manifest_of(&listing), &saved.manifest, "{delta}");
            fs::remove_file(path).unwrap();
        } else {
            let e = refused(r);
            assert_eq!(e.code(), "cache_manifest_too_large", "{delta}");
            let shown = e.to_string();
            assert!(
                shown.contains("entry 0's `messages` is the largest")
                    && shown.contains("belongs in `media`"),
                "{shown}"
            );
            assert!(
                matches!(e, CacheError::ManifestTooLarge { bytes, max, .. } if bytes == MANIFEST_MAX + u64::try_from(delta).unwrap() && max == MANIFEST_MAX)
            );
            assert_eq!(
                s.names(),
                Vec::<String>::new(),
                "{delta}: no partial, no file"
            );
        }
    }
}

/// Messages past the manifest cap are refused as soon as the entry that tips it begins, before the bytes of that
/// entry's state are written (the writer's partial is the proof: nothing of the state is there, and it is gone).
#[test]
fn the_entry_that_tips_the_manifest_is_refused_before_its_state() {
    let s = Scratch::new("tip");
    let root = s.root();
    let mut w = root.create("tip", &opts(), identity(), build()).unwrap();
    for i in 0..4 {
        let e = w
            .begin_entry(
                with_messages(text_messages(MESSAGES_MAX)),
                &held(5, Vec::new()),
            )
            .unwrap();
        w = e.finish().unwrap_or_else(|e| panic!("{i}: {e}"));
    }
    // 4 x 4 MiB = the cap exactly, with the rest of the manifest on top: the fifth cannot fit either.
    let e = refused(w.begin_entry(
        with_messages(text_messages(MESSAGES_MAX)),
        &held(5, Vec::new()),
    ));
    assert_eq!(e.code(), "cache_manifest_too_large");
    let CacheError::ManifestTooLarge { bytes, largest, .. } = e else {
        unreachable!()
    };
    assert_eq!(bytes, 5 * MESSAGES_MAX as u64);
    assert_eq!(largest.map(|l| l.bytes), Some(MESSAGES_MAX as u64));
    assert_eq!(s.names(), Vec::<String>::new());
}

// -------------------------------------------------------- F3: a name swapped under the reader

/// The review's race: a name swapped, over and over, between a regular cache file and a link to a file outside
/// the folder, while the server opens it. Whatever the interleaving, no open reads the outside file: the
/// handle is checked, not the path before the open. (Reverted to a look at the path and a plain open, the same
/// loop reads the outside file hundreds of times.)
#[cfg(unix)]
#[test]
fn a_name_swapped_for_a_link_while_opening_reads_nothing_outside_the_folder() {
    use std::os::unix::fs::symlink;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;
    let s = Scratch::new("race");
    let outside = Scratch::new("race-outside");
    let mut o = opts();
    o.created_unix = 222;
    save_with(&outside.root(), "secret", &o, &identity(), &one(10)).unwrap();
    let secret = outside.path("secret.bcache");
    let root = s.root();
    save(&root, "x", &one(10));
    let link = s.path("x.bcache");
    let real = fs::read(&link).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let flipper = {
        let (stop, link, secret) = (stop.clone(), link.clone(), secret);
        std::thread::spawn(move || {
            let tmp = link.with_extension("swap");
            while !stop.load(Ordering::Relaxed) {
                let _ = fs::remove_file(&tmp);
                symlink(&secret, &tmp).unwrap();
                fs::rename(&tmp, &link).unwrap(); // the name is a link
                fs::write(&tmp, &real).unwrap();
                fs::rename(&tmp, &link).unwrap(); // the name is a file again
            }
        })
    };
    let (mut outside_hits, mut refused_as_link, mut inside, mut opens) = (0u32, 0u32, 0u32, 0u32);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while std::time::Instant::now() < deadline {
        opens += 1;
        match root.open("x.bcache") {
            Ok(cf) => match &cf.listing().contents {
                Contents::Container(m) if m.created_unix == 222 => outside_hits += 1,
                _ => inside += 1,
            },
            Err(CacheError::PathEscape { .. }) => refused_as_link += 1,
            Err(_) => {}
        }
        // The listing and the path-taking calls take the same care.
        if let Ok(l) = CacheFile::list(&link)
            && matches!(&l.contents, Contents::Container(m) if m.created_unix == 222)
        {
            outside_hits += 1;
        }
    }
    stop.store(true, Ordering::Relaxed);
    flipper.join().unwrap();
    assert_eq!(
        outside_hits, 0,
        "{outside_hits} of {opens} opens read the file outside the folder"
    );
    assert!(
        refused_as_link > 0 && inside > 0,
        "the swap was not seen: {refused_as_link} refused, {inside} read, of {opens}"
    );
}

/// A pipe in the place of a cache file holds nothing up: the open returns at once and refuses it by name (a
/// plain open of a pipe waits for a writer for ever, and the server with it).
#[cfg(unix)]
#[test]
fn a_pipe_in_the_place_of_a_file_does_not_hang_the_server() {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    let s = Scratch::new("fifo");
    let fifo = s.path("p.bcache");
    let c = CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // SAFETY: `c` is a NUL-terminated path that lives across the call.
    assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
    let root = s.root();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send((
            root.open("p.bcache").map(drop),
            CacheFile::list(&fifo).map(drop),
            CacheFile::open(&fifo).map(drop),
            root.remove("p.bcache"),
        ));
    });
    let (open, list, direct, remove) = rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("the opens returned: none waited for a writer");
    for r in [open, list, direct] {
        assert!(
            matches!(
                r,
                Err(CacheError::PathEscape {
                    why: Escape::NotRegular,
                    ..
                })
            ),
            "{r:?}"
        );
    }
    assert!(remove.is_err(), "a pipe is no cache file to remove");
}

// ----------------------------------------------------------------- F4, F5

/// An image in a bare slot file lists with no encoder and unverified, and a container lists with its encoder
/// and verified (the bare file's refusal is `an_old_bare_slot_file_is_listed_as_one_entry`).
#[test]
fn a_listing_says_whether_it_is_verified_and_what_encoder_it_names() {
    let s = Scratch::new("verified");
    save_with(
        &s.root(),
        "c",
        &opts(),
        &identity_with_encoder(),
        &[(
            spec(EntryKind::Prompt),
            held(6, vec![span(1, 2, 7)]),
            body(9, 1),
        )],
    )
    .unwrap();
    let l = CacheFile::list(&s.path("c.bcache")).unwrap();
    assert!(l.verified());
    assert_eq!(l.encoder(), Some(&encoder()));
    fs::write(
        s.path("b.bin"),
        bare_slot(&held(6, vec![span(1, 2, 7)]), slotfile::VERSION, b"x"),
    )
    .unwrap();
    let l = CacheFile::list(&s.path("b.bin")).unwrap();
    assert!(!l.verified());
    assert_eq!(l.encoder(), None);
}

fn failing_dir_sync(_: &Path) -> Result<(), os::OsError> {
    Err(os::OsError::Io(io::Error::from(
        ErrorKind::PermissionDenied,
    )))
}

/// The rename is the commit. A folder sync that fails after it leaves a final, whole file: the save is `Ok` and
/// says `dir_synced: false` (an `Err` would have a retry meet `cache_exists` for a file that is complete).
#[test]
fn a_folder_sync_that_fails_after_the_rename_is_a_whole_save_that_says_so() {
    let s = Scratch::new("dirsync");
    let root = s.root();
    let mut o = opts();
    o.dir_sync = failing_dir_sync;
    let saved = save_with(&root, "w", &o, &identity(), &one(100))
        .expect("the file is final and whole: the save is Ok");
    assert!(!saved.dir_synced);
    assert_eq!(
        s.names(),
        ["w.bcache"],
        "the file is there and no partial is"
    );
    let mut cf = root.open("w.bcache").unwrap();
    assert_eq!(manifest_of(cf.listing()), &saved.manifest);
    assert_eq!(
        read_entry(&mut cf, 0).unwrap().len() as u64,
        saved.manifest.entries[0].len
    );
    assert_eq!(
        refused(save_with(&root, "w", &o, &identity(), &one(100))).code(),
        "cache_exists",
        "which is why a retry of a whole save must not be asked for"
    );
    assert!(
        save(&root, "v", &one(10)).dir_synced,
        "the system's own sync says so"
    );
}

// -------------------------------------------------------------- F6: names and digests

fn bad_entry_names() -> Vec<String> {
    [
        "",
        ".",
        "..",
        ".hidden",
        "a/b",
        "a\\b",
        "x\ny",
        "tab\tx",
        "esc\u{1b}[31m",
        "\u{7f}",
        "nul\0x",
        "../../etc/passwd\u{1b}[31m",
        // The cache name rule's own clauses (2026-12-07, k1fix2, finding 6: one rule, one owner):
        "a:b",
        "a*b",
        " lead",
        "trail ",
        "trail.",
        "a..b",
        "NUL",
        "con.txt",
        "p7",
        "s12",
        "x\u{202e}y",
        "x\u{2066}y",
        "x\u{200b}y",
        "x\u{ad}y",
        "\u{fffd}",
    ]
    .into_iter()
    .map(str::to_owned)
    .chain(["n".repeat(ENTRY_NAME_MAX + 1)])
    .collect()
}

/// Whether `text` holds no control character and no format or separator character of the kinds that reorder or
/// hide what is shown (bidi controls, zero-width, line and paragraph separators, soft hyphen, tags).
fn unseen_free(text: &str) -> bool {
    !text.chars().any(|c| {
        c.is_control()
            || matches!(u32::from(c),
                0xAD | 0x200B..=0x200F | 0x2028..=0x202E | 0x2060..=0x206F | 0xFEFF | 0xE0001 | 0xE0020..=0xE007F)
    })
}

fn named(name: &str) -> EntrySpec {
    EntrySpec {
        name: Some(name.to_owned()),
        ..spec(EntryKind::Prompt)
    }
}

/// An entry's name follows the cache name rule (`slotfile::valid_cache_name`: 1 to 128 bytes, a plain file name,
/// no format character, not spelled as an id) and is once in the file: refused before the entry's first byte,
/// with a name no terminal sees raw.
#[test]
fn an_entry_name_is_checked_at_write() {
    let s = Scratch::new("entrynames");
    let root = s.root();
    for bad in bad_entry_names() {
        let w = root.create("n", &opts(), identity(), build()).unwrap();
        let e = refused(w.begin_entry(named(&bad), &held(5, Vec::new())));
        assert_eq!(e.code(), "cache_name_invalid", "{bad:?}");
        assert!(
            unseen_free(&e.to_string()),
            "{bad:?} reached the message raw: {e}"
        );
        assert_eq!(s.names(), Vec::<String>::new(), "{bad:?}");
    }
    // Names that are fine: 128 bytes, a space, Hangul, a dot inside, a plus. (`a:b` was fine under the
    // container's own rule and is refused under the cache name rule, which is the server's.)
    for good in [
        "n".repeat(ENTRY_NAME_MAX),
        "a b".into(),
        "안녕 하세요".into(),
        "x.y".into(),
        "p".into(),
        "base+ex".into(),
    ] {
        let saved = save_with(
            &root,
            "ok",
            &opts(),
            &identity(),
            &[(named(&good), held(5, Vec::new()), body(9, 1))],
        )
        .unwrap_or_else(|e| panic!("{good:?}: {e}"));
        assert_eq!(
            saved.manifest.entries[0].name.as_deref(),
            Some(good.as_str())
        );
        fs::remove_file(s.path("ok.bcache")).unwrap();
    }
    // A name is once in a file; another file may have it.
    let w = root.create("dup", &opts(), identity(), build()).unwrap();
    let w = w
        .begin_entry(named("same"), &held(5, Vec::new()))
        .unwrap()
        .finish()
        .unwrap();
    let w = w
        .begin_entry(spec(EntryKind::Prompt), &held(5, Vec::new()))
        .unwrap()
        .finish()
        .unwrap();
    let e = refused(w.begin_entry(named("same"), &held(5, Vec::new())));
    assert_eq!(e.code(), "cache_name_duplicate");
    assert!(
        matches!(&e, CacheError::EntryNameDuplicate { name } if name == "same"),
        "{e}"
    );
    assert_eq!(s.names(), Vec::<String>::new());
}

/// A file whose manifest holds a name no writer would make is `cache_corrupt`, naming the entry; so is one that
/// holds a name twice. The text of the error holds no control character.
#[test]
fn an_entry_name_is_checked_at_read() {
    let s = Scratch::new("entrynames-read");
    let root = s.root();
    save(
        &root,
        "w",
        &[
            (named("a"), held(5, Vec::new()), body(10, 1)),
            (named("b"), held(5, Vec::new()), body(10, 2)),
        ],
    );
    let path = s.path("w.bcache");
    let pristine = fs::read(&path).unwrap();
    for bad in bad_entry_names() {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, |v| v["entries"][1]["name"] = json!(bad));
        let e = refused(CacheFile::list(&path));
        let shown = e.to_string();
        let (offset, entry, _, d) = corrupt_parts(e);
        assert_eq!(entry, Some(1), "{bad:?}");
        assert!(offset > 0);
        assert!(
            matches!(&d, Defect::EntryName { name, .. } if name.chars().count() <= SHOWN_MAX),
            "{bad:?}: {d:?}"
        );
        assert!(
            unseen_free(&shown),
            "{bad:?} reached the message raw: {shown}"
        );
    }
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| v["entries"][1]["name"] = json!("a"));
    let (_, entry, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    assert_eq!(entry, Some(1));
    assert!(
        matches!(&d, Defect::EntryName { name, reason } if name == "a" && reason.contains("another entry")),
        "{d:?}"
    );
    // An unknown key with a control character in it is shown escaped as well.
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| v["\u{1b}[31mred"] = json!(1));
    let shown = refused(CacheFile::list(&path)).to_string();
    assert!(
        shown.contains("unknown key") && !shown.chars().any(char::is_control),
        "{shown}"
    );
    // So is a path.
    let shown = CacheError::PathEscape {
        path: PathBuf::from("dir/\u{1b}[2Jx.bcache"),
        why: Escape::Symlink,
    }
    .to_string();
    assert!(!shown.chars().any(char::is_control), "{shown}");
}

/// Names that differ in letter case only are one name in a file, at write and at read: the writer refuses
/// the second (`cache_name_duplicate`) and a manifest that holds both is `cache_corrupt` naming the entry
/// and the case. One owner folds a name (`slotfile::cache_name_key`) for the file and for the cache. Mutants:
/// `begin_entry` or `check_entries` comparing names exactly.
#[test]
fn names_that_differ_in_case_only_are_one_name_in_a_file() {
    let s = Scratch::new("entrynames-case");
    let root = s.root();
    let w = root.create("twins", &opts(), identity(), build()).unwrap();
    let w = w
        .begin_entry(named("Base"), &held(5, Vec::new()))
        .unwrap()
        .finish()
        .unwrap();
    let e = refused(w.begin_entry(named("base"), &held(5, Vec::new())));
    assert_eq!(e.code(), "cache_name_duplicate");
    assert!(
        matches!(&e, CacheError::EntryNameDuplicate { name } if name == "base"),
        "{e}"
    );
    save(
        &root,
        "w",
        &[
            (named("a"), held(5, Vec::new()), body(10, 1)),
            (named("b"), held(5, Vec::new()), body(10, 2)),
        ],
    );
    let path = s.path("w.bcache");
    rewrite_manifest(&path, |v| v["entries"][1]["name"] = json!("A"));
    let (_, entry, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    assert_eq!(entry, Some(1));
    assert!(
        matches!(&d, Defect::EntryName { name, reason } if name == "A" && reason.contains("letter case")),
        "{d:?}"
    );
}

/// A parent link that comes back to its own entry is `cache_parent_cycle` at read, before any entry's state
/// is read: an entry its own parent, two entries each the other's, and a loop through the parent's name in
/// another case. A chain that ends, and a parent the file does not hold, are not cycles. Mutant:
/// `check_parents` out of `check_entries`.
#[test]
fn a_parent_link_that_comes_back_to_its_entry_is_a_cycle_at_read() {
    let s = Scratch::new("parent-cycle");
    let root = s.root();
    save(
        &root,
        "w",
        &[
            (named("a"), held(5, Vec::new()), body(10, 1)),
            (named("b"), held(6, Vec::new()), body(10, 2)),
        ],
    );
    let path = s.path("w.bcache");
    let pristine = fs::read(&path).unwrap();
    let link = |v: &mut Value, child: usize, parent: usize, name: &str| {
        let digest = v["entries"][parent]["digest"].clone();
        v["entries"][child]["parent"] = json!({"name": name, "digest": digest});
    };
    let cycle = |e: CacheError, name: &str| {
        assert_eq!(e.code(), "cache_parent_cycle");
        assert!(
            matches!(&e, CacheError::ParentCycle { name: n } if n == name),
            "{e}"
        );
    };
    rewrite_manifest(&path, |v| link(v, 0, 0, "a"));
    cycle(refused(CacheFile::list(&path)), "a");
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| {
        link(v, 0, 1, "b");
        link(v, 1, 0, "a");
    });
    cycle(refused(CacheFile::list(&path)), "a");
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| {
        link(v, 0, 1, "B");
        link(v, 1, 0, "A");
    });
    cycle(refused(CacheFile::list(&path)), "a");
    // A chain that ends, and a parent the file does not hold.
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| link(v, 1, 0, "a"));
    CacheFile::list(&path).expect("a chain is not a cycle");
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| {
        v["entries"][1]["parent"] = json!({"name": "gone", "digest": "sha256:other"})
    });
    CacheFile::list(&path).expect("a parent the file does not hold is no link here");
}

/// The parent links of a file are followed a number of times in proportion to its entries, and the entry a loop's
/// refusal names is the first of the file on any loop, as one walk an entry finds it: over a chain the length of
/// which such walks would square, over loops that walks from other entries reach first, and over random links.
/// Mutants: a walk that goes on through what an earlier one passed, and a refusal that names the entry its walk
/// met the loop at.
#[test]
fn the_parent_links_are_followed_in_proportion_to_the_entries() {
    let followed = |f: &dyn Fn()| {
        let before = LINKS.with(Cell::get);
        f();
        LINKS.with(Cell::get) - before
    };
    // Each entry's parent is the one before it, the last entry first in the file: 12,000 walks of up to 12,000.
    let n = 12_000;
    let mut m = manifest_with(false, None);
    let entry = m.entries.remove(0);
    m.entries = (0..n)
        .map(|i| Entry {
            name: Some(format!("e{i}")),
            digest: format!("sha256:{i}"),
            parent: (i + 1 < n).then(|| Parent {
                name: format!("E{}", i + 1),
                digest: format!("sha256:{}", i + 1),
            }),
            ..entry.clone()
        })
        .collect();
    let links = followed(&|| check_parents(&m).expect("a chain ends"));
    assert!(links <= 2 * n, "{links} links followed for {n} entries");
    // The whole chain a loop.
    m.entries[n - 1].parent = Some(Parent {
        name: "e0".to_owned(),
        digest: "sha256:0".to_owned(),
    });
    let links = followed(&|| {
        let e = check_parents(&m).expect_err("a loop");
        assert!(
            matches!(&e, CacheError::ParentCycle { name } if name == "e0"),
            "{e}"
        );
    });
    assert!(links <= 2 * n, "{links} links followed for {n} entries");

    // One walk an entry, each as many steps as there are entries.
    let each = |parents: &[Option<usize>]| {
        (0..parents.len()).find(|&start| {
            let mut at = start;
            (0..parents.len()).any(|_| match parents[at] {
                Some(next) => {
                    at = next;
                    next == start
                }
                None => false,
            })
        })
    };
    // The first walk meets the loop of 3 and 4, and the file's first entry on a loop is 1.
    let two = [Some(3), Some(2), Some(1), Some(4), Some(3)];
    assert_eq!(first_on_a_loop(&two), Some(1));
    assert_eq!(first_on_a_loop(&[Some(2), None, Some(3), Some(2)]), Some(2));
    assert_eq!(first_on_a_loop(&[]), None);
    let mut x = 0x9E37_79B9_7F4A_7C15_u64;
    let mut below = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        usize::try_from(x % u64::try_from(n).expect("a count")).expect("below n")
    };
    let mut loops = 0;
    for _ in 0..2000 {
        let n = 1 + below(9);
        let parents: Vec<Option<usize>> = (0..n)
            .map(|_| {
                let to = below(n + 2);
                (to < n).then_some(to)
            })
            .collect();
        let found = first_on_a_loop(&parents);
        assert_eq!(found, each(&parents), "{parents:?}");
        loops += usize::from(found.is_some());
    }
    assert!((200..1900).contains(&loops), "{loops} of 2000 hold a loop");
}

/// The digest an entry carries is the one its fields make, made again by the reader: a forged or stale one is
/// `cache_corrupt` naming the entry. (An identity as strong as the chunk crc32s, not a proof against a forger:
/// a file made to have the matching digest passes, as `rewrite_manifest_consistent` shows.)
#[test]
fn a_forged_digest_is_corrupt_naming_the_entry() {
    let s = Scratch::new("digest-forged");
    let root = s.root();
    save(&root, "w", &[one(100).remove(0), one(200).remove(0)]);
    let path = s.path("w.bcache");
    let pristine = fs::read(&path).unwrap();
    let cases: [(&str, usize, Edit); 3] = [
        ("forged text", 1, |v| {
            v["entries"][1]["digest"] = json!("sha256:forged")
        }),
        ("a field moved under it", 1, |v| {
            v["entries"][1]["tokens"] = json!(4)
        }),
        ("a chunk checksum moved under it", 0, |v| {
            let crc = v["entries"][0]["chunk_crc32"][0].as_u64().unwrap();
            v["entries"][0]["chunk_crc32"][0] = json!(crc ^ 1);
        }),
    ];
    for (what, index, edit) in cases {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, edit);
        let (_, entry, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
        assert_eq!(entry, Some(index), "{what}");
        assert!(
            matches!(&d, Defect::EntryDigest { stored, computed } if stored != computed),
            "{what}: {d:?}"
        );
    }
    // A stored digest of a megabyte is shown cut.
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| {
        v["entries"][0]["digest"] = json!("d".repeat(1 << 20))
    });
    let e = refused(CacheFile::list(&path));
    assert!(
        e.to_string().len() < 500,
        "{} bytes of error",
        e.to_string().len()
    );
    // A manifest that is consistent with itself is read as it says (it is no proof of anything else).
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest_consistent(&path, |v| v["entries"][1]["tokens"] = json!(4));
    assert_eq!(CacheFile::list(&path).unwrap().tokens(), [5, 4]);
}

// ----------------------------------------------------------------- F7: verify_all

/// `verify_all` checks every chunk and hands no byte over: it names the first bad chunk, it leaves the reader
/// where it was (the entry still reads whole after it, and a reader half-way through is still half-way), and a
/// bare slot file, which has no checksums, answers `Unchecked` instead of passing as checked.
#[test]
fn verify_all_checks_every_chunk_and_hands_nothing_over() {
    let s = Scratch::new("verifyall");
    let root = s.root();
    let planned = one(2 * CHUNK_BYTES + 1000);
    let saved = save(&root, "w", &planned);
    let e = saved.manifest.entries[0].clone();
    let path = s.path("w.bcache");
    let mut want = header_of(&planned[0].1);
    want.extend_from_slice(&planned[0].2);

    let mut cf = root.open("w.bcache").unwrap();
    let mut r = cf.entry(0).unwrap();
    assert_eq!(r.verify_all().unwrap(), Verified::Chunks(3));
    assert_eq!(r.remaining(), e.len, "nothing was handed over");
    let mut got = vec![0u8; 100];
    r.read_exact(&mut got).unwrap();
    assert_eq!(r.verify_all().unwrap(), Verified::Chunks(3));
    assert_eq!(r.remaining(), e.len - 100, "the reader did not move");
    let mut rest = Vec::new();
    r.read_to_end(&mut rest).unwrap();
    got.extend_from_slice(&rest);
    assert_eq!(got, want, "the entry reads whole around a verify");

    // The first bad chunk is named, whichever it is; nothing before it is handed over by the pass.
    let pristine = fs::read(&path).unwrap();
    for chunk in 0..3u64 {
        fs::write(&path, &pristine).unwrap();
        flip(&path, e.off + chunk * CHUNK + 7);
        let mut cf = root.open("w.bcache").unwrap();
        let mut r = cf.entry(0).unwrap();
        let (offset, entry, c, d) = corrupt_parts(r.verify_all().unwrap_err());
        assert_eq!(
            (offset, entry, c),
            (e.off + chunk * CHUNK, Some(0), Some(chunk))
        );
        assert!(matches!(d, Defect::ChunkCrc { .. }), "{d:?}");
        assert_eq!(
            r.remaining(),
            e.len,
            "chunk {chunk}: nothing was handed over"
        );
    }
    // A file cut after it was opened.
    fs::write(&path, &pristine).unwrap();
    let mut cf = root.open("w.bcache").unwrap();
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(e.off + CHUNK + 5)
        .unwrap();
    let (_, entry, c, d) = corrupt_parts(cf.entry(0).unwrap().verify_all().unwrap_err());
    assert_eq!((entry, c, d), (Some(0), Some(1), Defect::Truncated));
    // A bare file: nothing to check against, and it says so.
    fs::write(
        s.path("b.bin"),
        bare_slot(&held(6, Vec::new()), slotfile::VERSION, b"state"),
    )
    .unwrap();
    let mut cf = root.open("b.bin").unwrap();
    assert_eq!(
        cf.entry(0).unwrap().verify_all().unwrap(),
        Verified::Unchecked
    );
}

// ----------------------------------------------------------------------- F8

/// A reader of the first 100 bytes of `file` as entry 3 of a container with `crcs` (`None`: a bare file).
fn reader_of<'f>(file: &'f mut File, crcs: Option<&'f [u32]>) -> EntryReader<'f> {
    EntryReader {
        file,
        path: Path::new("f.bin"),
        index: 3,
        start: 0,
        len: 100,
        tokens: 0,
        media: &[],
        n_vocab: 8,
        crcs,
        loaded: 0,
        chunk: 0,
        buf: Vec::new(),
        at: 0,
        delivered: 0,
    }
}

/// A container's chunk with no stored crc32 is an error, never a skip. (No manifest that passed `check_layout` has
/// fewer checksums than chunks: the reader holds the line itself, built here by hand.) A bare entry has none by
/// nature and reads.
#[test]
fn a_chunk_with_no_stored_checksum_is_an_error_not_a_skip() {
    let s = Scratch::new("nocrc");
    let path = s.path("f.bin");
    fs::write(&path, body(100, 1)).unwrap();
    let mut file = File::open(&path).unwrap();
    let mut r = reader_of(&mut file, Some(&[]));
    let e = r.read(&mut [0u8; 10]).unwrap_err();
    let (_, entry, chunk, d) = corrupt_parts(CacheError::from_io("read", &path, e));
    assert_eq!((entry, chunk), (Some(3), Some(0)));
    assert!(
        matches!(&d, Defect::Frame(m) if m.contains("no stored checksum")),
        "{d:?}"
    );
    assert_eq!(r.verify_all().unwrap_err().code(), "cache_corrupt");
    let mut file = File::open(&path).unwrap();
    let mut r = reader_of(&mut file, None);
    let mut got = Vec::new();
    r.read_to_end(&mut got).unwrap();
    assert_eq!(got, body(100, 1), "a bare file's entry is read as it is");
}

/// A container of a newer version that ends in another trailer is `cache_version`, from a listing and from an
/// open, never "cut short"; a file of this version cut short still is.
#[test]
fn a_newer_container_with_another_trailer_is_a_version_not_cut_short() {
    let s = Scratch::new("newer");
    let path = s.path("n.bcache");
    let mut head = Vec::new();
    head.extend_from_slice(&MAGIC);
    head.extend_from_slice(&(CONTAINER_VERSION + 1).to_le_bytes());
    head.extend_from_slice(&0u32.to_le_bytes());
    head.extend_from_slice(&[0xAB; 100]);
    fs::write(&path, &head).unwrap();
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        assert!(
            matches!(
                e,
                CacheError::Version { file, supported }
                    if file == CONTAINER_VERSION + 1 && supported == CONTAINER_VERSION
            ),
            "{e}"
        );
        assert_eq!(e.code(), "cache_version");
    }
    head[9..13].copy_from_slice(&CONTAINER_VERSION.to_le_bytes());
    fs::write(&path, &head).unwrap();
    let (_, _, _, d) = corrupt_parts(refused(CacheFile::list(&path)));
    assert_eq!(
        d,
        Defect::TrailerMark,
        "this version, no trailer: cut short"
    );
}

/// A rename the filesystem answers with the error of a flag it does not have (`EINVAL`, `ENOSYS`, `ENOTSUP`) is
/// a named error that says so; a name taken is `cache_exists`; any other failure is the call's.
#[cfg(unix)]
#[test]
fn a_filesystem_without_a_no_replace_rename_says_so() {
    let target = Path::new("/folder/w.bcache");
    for code in [libc::EINVAL, libc::ENOSYS, libc::ENOTSUP, libc::EOPNOTSUPP] {
        let e = rename_failure(io::Error::from_raw_os_error(code), "w.bcache", target);
        assert!(
            matches!(&e, CacheError::Io { op, .. } if op.contains("no rename that refuses an existing name")),
            "{code}: {e}"
        );
        assert_eq!(e.code(), "cache_io");
    }
    let e = rename_failure(
        io::Error::from_raw_os_error(libc::EXDEV),
        "w.bcache",
        target,
    );
    assert!(matches!(&e, CacheError::Io { op: "rename", .. }), "{e}");
    let e = rename_failure(
        io::Error::from(ErrorKind::AlreadyExists),
        "w.bcache",
        target,
    );
    assert!(
        matches!(&e, CacheError::Exists { file_name } if file_name == "w.bcache"),
        "{e}"
    );
}

/// A real full drive through the real write path (`/dev/full` answers every write with ENOSPC, on Linux): the
/// first write of a file and the write of a chunk each say `cache_disk_full`, later writes fail with the same
/// answer, and nothing is left in the folder.
#[cfg(target_os = "linux")]
#[test]
fn a_full_drive_is_disk_full_through_the_real_write_path() {
    let s = Scratch::new("devfull");
    let root = s.root();
    let full = || OpenOptions::new().write(true).open("/dev/full").unwrap();
    // The entry's length word is the first write `begin_entry` makes.
    let mut w = root.create("a", &opts(), identity(), build()).unwrap();
    w.sink.file = full();
    let e = refused(w.begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new())));
    assert_eq!(e.code(), "cache_disk_full", "{e}");
    assert_eq!(s.names(), Vec::<String>::new());
    // A chunk's write, with the entry begun on the real partial.
    let w = root.create("a", &opts(), identity(), build()).unwrap();
    let mut e = w
        .begin_entry(spec(EntryKind::Prompt), &held(3, Vec::new()))
        .unwrap();
    e.w.sink.file = full();
    let err = e.write_all(&body(CHUNK_BYTES + 5, 1)).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::StorageFull);
    match CacheError::from_io("write", Path::new(""), err) {
        CacheError::DiskFull { dir, needed, .. } => {
            assert_eq!((dir.as_path(), needed), (root.dir(), opts().needed_bytes()));
        }
        other => panic!("{other}"),
    }
    let later = e.write_all(b"more").unwrap_err();
    assert!(
        later.to_string().contains("an earlier write failed"),
        "{later}"
    );
    assert_eq!(refused(e.finish()).code(), "cache_io");
    assert_eq!(s.names(), Vec::<String>::new(), "no file, no partial");
}

// -------------------------------------------------------------- the review's mutants

/// M1: an entry whose own header holds an image the manifest does not list. The manifest here is consistent with
/// itself (the digest follows its fields, no encoder is named because no image is listed), so the identity check
/// passes and only the comparison of the entry's header with the manifest's image spans can refuse it (the ids
/// alone agree: six and six).
#[test]
fn an_entry_header_that_holds_an_image_the_manifest_does_not_list_is_corrupt() {
    let s = Scratch::new("m1");
    let root = s.root();
    let path = s.path("i.bcache");
    save_with(
        &root,
        "i",
        &opts(),
        &identity_with_encoder(),
        &[(
            spec(EntryKind::Prompt),
            held(6, vec![span(1, 2, 7)]),
            body(50, 4),
        )],
    )
    .unwrap();
    rewrite_manifest_consistent(&path, |v| {
        v["entries"][0]["media"] = json!([]);
        v["model"].as_object_mut().unwrap().remove("encoder");
    });
    let listing = CacheFile::list(&path).unwrap();
    assert!(!manifest_of(&listing).has_media());
    listing
        .check_identity(&identity())
        .expect("the manifest lists no image, so it needs no encoder");
    let mut cf = root.open("i.bcache").unwrap();
    let (_, entry, _, d) = corrupt_parts(refused(cf.entry(0).unwrap().read_held(4096)));
    assert_eq!(entry, Some(0));
    assert!(
        matches!(&d, Defect::EntryHeader(m) if m.contains("1 image spans") && m.contains("lists 6 and 0")),
        "{d:?}"
    );
}

mod bounds;
mod fix2;
mod fuzz;
mod paging;

/// A config word makes another model's digest of the same files, in the form of any digest: another word or
/// other files give another one, and the same pair the same. Mutant: the word alone hashed, which gives two
/// models that share a word one digest.
#[test]
fn a_config_word_makes_the_digest_another_models() {
    let files = identity();
    let said = files.clone().with_config("residual_in_fp32");
    assert_ne!(said.digest, files.digest);
    assert!(
        said.digest.starts_with("sha256:") && said.digest.len() == 71,
        "{}",
        said.digest
    );
    assert_eq!(said, files.clone().with_config("residual_in_fp32"));
    assert_ne!(said.digest, files.clone().with_config("other").digest);
    let mut twin = files;
    twin.digest = format!("sha256:{}", "1".repeat(64));
    assert_ne!(said.digest, twin.with_config("residual_in_fp32").digest);
}
