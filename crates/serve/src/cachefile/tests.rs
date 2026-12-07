use std::fs::OpenOptions;
use std::sync::atomic::AtomicBool;

use super::*;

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

/// A listing reads the trailer and the manifest and nothing else: a file whose header and entry bytes are
/// wrecked lists, and the wreck is found where the bytes are read.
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

    bytes[..17].fill(0xEE);
    fs::write(&path, &bytes).unwrap();
    assert_eq!(
        CacheFile::list(&path).unwrap().contents,
        want,
        "the header is not read"
    );
    let (offset, _, _, defect) = corrupt_parts(refused(CacheFile::open(&path)));
    assert_eq!((offset, defect), (0, Defect::Magic));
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
                room: READ_MAX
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

    // The manifest, the trailer's checksum and an entry's length word each fail by name.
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
    fs::write(&path, &pristine).unwrap();
    flip(&path, e.off - 8);
    let (o, entry, _, d) = corrupt_parts(refused(CacheFile::open(&path)));
    assert_eq!((o, entry), (e.off - 8, Some(0)));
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
        v["version"] = json!(2);
        v["from_the_future"] = json!(true);
    });
    for e in [
        refused(CacheFile::list(&path)),
        refused(CacheFile::open(&path)),
    ] {
        assert!(
            matches!(
                e,
                CacheError::Version {
                    file: 2,
                    supported: 1
                }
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

    // The header says another version, or has flags: a listing never reads them, an open does.
    fs::write(&path, &pristine).unwrap();
    let mut bytes = pristine.clone();
    bytes[9..13].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    assert!(CacheFile::list(&path).is_ok());
    assert!(matches!(
        refused(CacheFile::open(&path)),
        CacheError::Version {
            file: 2,
            supported: 1
        }
    ));
    let mut bytes = pristine;
    bytes[13..17].copy_from_slice(&1u32.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    let (o, _, _, d) = corrupt_parts(refused(CacheFile::open(&path)));
    assert_eq!((o, d), (13, Defect::Flags(1)));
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
    let text = r#"{"messages":[{"role":"user","content":"안녕 \"é\"\n"},{"role":"assistant","content":[{"type":"text","text":"x"}]}],"z":1,"a":1.50,"big":12345678901234567890123,"tiny":1e-7,"none":null}"#;
    let messages: Value = serde_json::from_str(text).unwrap();
    assert_eq!(serde_json::to_string(&messages).unwrap(), text);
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
                messages: Some(Value::Null),
                ..EntrySpec::new(EntryKind::Prompt)
            },
            held(5, Vec::new()),
            body(40, 2),
        ),
        (
            EntrySpec {
                messages: Some(json!([])),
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
        serde_json::to_string(e[0].messages.as_ref().unwrap()).unwrap(),
        text,
        "the messages come back as the bytes they went in as"
    );
    assert_eq!(
        (e[1].pinned, e[1].messages.as_ref()),
        (false, Some(&Value::Null))
    );
    assert_eq!(e[2].messages, Some(json!([])));
    assert_eq!(
        (e[3].name.as_deref(), e[3].parent.as_ref(), e[3].pinned),
        (None, None, false)
    );
    assert_eq!(e[3].messages, None, "no messages is not null messages");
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
    // The manifest says five positions; the entry's own header says forty.
    rewrite_manifest(&s.path("w.bcache"), |v| {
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
    let listed = root.list().unwrap();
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

/// A write that met a full drive says so by name, and every write after it fails the same way: a caller
/// that ignored the first error never finishes a file with a hole in it.
#[test]
fn a_full_drive_is_disk_full_and_stays_failed() {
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

/// A window written out every `sync_window` bytes: counted, and the file is whole.
#[test]
fn the_page_cache_is_flushed_a_window_at_a_time() {
    let s = Scratch::new("windows");
    let root = s.root();
    let planned = one(3 * CHUNK_BYTES + 1000);
    let mut o = opts();
    o.sync_window = CHUNK;
    let saved = save_with(&root, "w", &o, &identity(), &planned).unwrap();
    assert_eq!(
        saved.synced_windows, 3,
        "a window for each full chunk; the short last chunk waits for the sync"
    );
    assert_eq!(
        save(&root, "d", &planned).synced_windows,
        0,
        "the default window is 64 MiB"
    );
    let mut cf = root.open("w.bcache").unwrap();
    let mut want = header_of(&planned[0].1);
    want.extend_from_slice(&planned[0].2);
    assert_eq!(read_entry(&mut cf, 0).unwrap(), want);
    assert_eq!(
        fs::read(s.path("w.bcache")).unwrap(),
        fs::read(s.path("d.bcache")).unwrap()
    );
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

    let listed = root.list().unwrap();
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
    // Its identity is its vocabulary.
    let listing = &listed[0].listing.as_ref().unwrap();
    listing.check_identity(&identity()).unwrap();
    let mut srv = identity();
    srv.n_vocab = 9;
    let CacheError::IdentityMismatch { differs } = refused(listing.check_identity(&srv)) else {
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
    let listed = s.root().list().unwrap();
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

/// The digest holds the first shard's head and sixteen samples, and the shard count and sizes: a byte
/// outside them is not in it (the file is hundreds of GB), a copy of the files in another place is the same.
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
    // The second shard's size is in it, its bytes are not.
    let b_longer = shard(&other.0, "b2.gguf", &body(5001, 6));
    assert_ne!(model_digest(&[&a, &b_longer]).unwrap().digest, base.digest);
    let b_other = shard(&other.0, "b3.gguf", &body(5000, 7));
    assert_eq!(model_digest(&[&a, &b_other]).unwrap().digest, base.digest);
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
