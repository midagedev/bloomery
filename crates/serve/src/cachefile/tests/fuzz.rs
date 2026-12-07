//! A fuzz of the reader over mutated valid files (2026-12-07, k1fix2): a fixed seed, so a failure names the
//! mutation that made it and the same run makes it again. The mutations are the kinds a damaged disk or a
//! hostile writer makes: a flipped bit or byte in each region of a file (header, entry frames, entry bytes,
//! manifest text, trailer), a cut at any length, a length field one off (or far off), a manifest text edited
//! with its crc32 made again (so the parser, not the checksum, is what reads the damage), and a manifest
//! number moved by one with every entry digest made again (so the layout checks are what read it).
//!
//! What each mutated file must do: not panic, not hang (each runs on its own thread under a time bound),
//! and `list` ok implies `open` ok (a file that lists is a file that opens: the listing and the open read the
//! header, the trailer and the manifest alike); here the two also agree on a refusal, word for word.

use std::sync::mpsc;
use std::time::Duration;

use super::*;

/// The seed of the run: the mutation `i` of a base file is made from `SEED` and `i` alone.
const SEED: u64 = 0x5EED_CAC4_E046_0001;
/// The mutations made of each base file.
const PER_BASE: usize = 1500;
/// The longest one mutated file may take to list, open and read its entries.
const BOUND: Duration = Duration::from_secs(30);

/// xorshift64*: a few lines, no dependency, the same numbers everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A number below `n` (`n` > 0).
    fn below(&mut self, n: usize) -> usize {
        usize::try_from(self.next() % u64::try_from(n).unwrap()).unwrap()
    }
}

/// One file to mutate: its bytes and the places in them a mutation aims at.
struct Base {
    name: &'static str,
    bytes: Vec<u8>,
    /// Where the manifest starts (a container), else the length of the file.
    manifest: usize,
    /// The byte offset of each length word this file has (the trailer's, an entry frame's, a bare file's counts).
    words: Vec<(usize, usize)>,
    /// The regions of the file, by name.
    regions: Vec<(&'static str, usize, usize)>,
}

fn container(s: &Scratch, name: &'static str, id: &Identity, entries: &[Planned]) -> Base {
    save_with(&s.root(), name, &opts(), id, entries).expect("a save");
    let path = s.path(&format!("{name}{SUFFIX}"));
    let bytes = fs::read(&path).unwrap();
    let start = manifest_start(&bytes);
    let listing = CacheFile::list(&path).unwrap();
    let mut words = vec![
        (bytes.len() - 20, 8),
        (bytes.len() - 12, 4),
        (9, 4),
        (13, 4),
    ];
    let mut regions = vec![("header", 0, 17usize)];
    for e in &manifest_of(&listing).entries {
        let off = usize::try_from(e.off).unwrap();
        let len = usize::try_from(e.len).unwrap();
        words.push((off - 8, 8));
        regions.push(("frame", off - 8, off));
        regions.push(("entry", off, off + len));
    }
    regions.push(("manifest", start, bytes.len() - 20));
    regions.push(("trailer", bytes.len() - 20, bytes.len()));
    Base {
        name,
        bytes,
        manifest: start,
        words,
        regions,
    }
}

fn bases(s: &Scratch) -> Vec<Base> {
    let parent = Parent {
        name: "a".to_owned(),
        digest: "sha256:parentstate".to_owned(),
    };
    let rich = vec![
        (
            EntrySpec {
                name: Some("a".to_owned()),
                pinned: true,
                messages: Some(
                    Messages::from_json(r#"[{"role":"user","content":"hi \"there\""},null,1.5e3]"#)
                        .unwrap(),
                ),
                ..spec(EntryKind::Slot(0))
            },
            held(9, vec![span(1, 3, 0x11)]),
            body(3000, 1),
        ),
        (
            EntrySpec {
                name: Some("b".to_owned()),
                parent: Some(parent),
                ..spec(EntryKind::Prompt)
            },
            held(5, Vec::new()),
            body(100, 2),
        ),
        (spec(EntryKind::Slot(1)), held(0, Vec::new()), body(0, 3)),
    ];
    let bare_bytes = bare_slot(
        &held(6, vec![span(1, 2, 7)]),
        slotfile::VERSION,
        &body(500, 4),
    );
    vec![
        container(s, "rich", &identity_with_encoder(), &rich),
        container(s, "plain", &identity(), &one(200)),
        Base {
            name: "bare",
            manifest: bare_bytes.len(),
            words: vec![(8, 4), (12, 4), (16, 8)],
            regions: vec![
                ("header", 0, 24 + 4 * 6 + 8 + 48),
                ("state", 24 + 4 * 6 + 8 + 48, bare_bytes.len()),
            ],
            bytes: bare_bytes,
        },
    ]
}

/// The numeric leaves of a JSON tree, by path, for a mutation to move by one.
fn leaves(v: &Value, path: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
    match v {
        Value::Number(_) => out.push(path.clone()),
        Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                path.push(i.to_string());
                leaves(x, path, out);
                path.pop();
            }
        }
        Value::Object(m) => {
            for (k, x) in m {
                if k == "messages" {
                    continue;
                }
                path.push(k.clone());
                leaves(x, path, out);
                path.pop();
            }
        }
        _ => {}
    }
}

/// The digest of every entry made again from its own fields (see `rewrite_manifest_consistent`), on a tree.
fn redigest(v: &mut Value) {
    let Some(entries) = v["entries"].as_array_mut() else {
        return;
    };
    for e in entries {
        let (Some(tokens), Some(len), Some(crcs), Some(media)) = (
            e["tokens"].as_u64(),
            e["len"].as_u64(),
            e["chunk_crc32"].as_array().and_then(|a| {
                a.iter()
                    .map(|c| c.as_u64().and_then(|c| u32::try_from(c).ok()))
                    .collect::<Option<Vec<u32>>>()
            }),
            e["media"].as_array().and_then(|a| {
                a.iter()
                    .map(|m| {
                        m["key"].as_str().and_then(unhex_key).map(|k| MediaSpan {
                            at: 0,
                            len: 0,
                            key: ImageKey(k),
                        })
                    })
                    .collect::<Option<Vec<MediaSpan>>>()
            }),
        ) else {
            continue;
        };
        e["digest"] = json!(entry_digest(tokens, len, &crcs, &media));
    }
}

/// The mutation `i` of `base`: what it did, and the bytes.
fn mutate(base: &Base, i: usize) -> (String, Vec<u8>) {
    let mut rng = Rng(SEED ^ (u64::try_from(i).unwrap() + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for _ in 0..4 {
        rng.next();
    }
    let mut bytes = base.bytes.clone();
    let at_in = |rng: &mut Rng, (_, a, b): (&str, usize, usize)| {
        a + rng.below((b - a).max(1)).min(b - a - 1)
    };
    match rng.below(10) {
        // A bit flipped in a region.
        0 | 1 => {
            let r = base.regions[rng.below(base.regions.len())];
            if r.2 > r.1 {
                let at = at_in(&mut rng, r);
                let bit = rng.below(8);
                bytes[at] ^= 1 << bit;
                (format!("flip bit {bit} at {at} ({})", r.0), bytes)
            } else {
                (format!("nothing in {}", r.0), bytes)
            }
        }
        // A byte set in a region.
        2 => {
            let r = base.regions[rng.below(base.regions.len())];
            if r.2 > r.1 {
                let at = at_in(&mut rng, r);
                let v = [0u8, 0xFF, 0x7F, 0x80, b'"', b'{', b'}', b'[', b',', b'-'][rng.below(10)];
                bytes[at] = v;
                (format!("set {v:#x} at {at} ({})", r.0), bytes)
            } else {
                (format!("nothing in {}", r.0), bytes)
            }
        }
        // A cut: anywhere, or at a place a layout has.
        3 => {
            let len = match rng.below(3) {
                0 => rng.below(bytes.len()),
                1 => bytes.len() - 1 - rng.below(64.min(bytes.len())),
                _ => {
                    let r = base.regions[rng.below(base.regions.len())];
                    if rng.below(2) == 0 { r.1 } else { r.2 }.min(bytes.len() - 1)
                }
            };
            bytes.truncate(len);
            (format!("cut to {len}"), bytes)
        }
        // A length word one off, or far off.
        4 | 5 => {
            let (at, width) = base.words[rng.below(base.words.len())];
            let delta: i64 = [1, -1, 2, 65_536, -65_536, i64::MAX][rng.below(6)];
            let word = if width == 8 {
                u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()).wrapping_add_signed(delta)
            } else {
                u64::from(
                    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
                        .wrapping_add_signed(i32::try_from(delta).unwrap_or(i32::MAX)),
                )
            };
            if width == 8 {
                bytes[at..at + 8].copy_from_slice(&word.to_le_bytes());
            } else {
                bytes[at..at + 4]
                    .copy_from_slice(&u32::try_from(word & 0xFFFF_FFFF).unwrap().to_le_bytes());
            }
            (format!("word at {at} (width {width}) {delta:+}"), bytes)
        }
        // The manifest's text edited, its crc32 made again.
        6 | 7 if base.manifest < bytes.len() => {
            let mut text = bytes[base.manifest..bytes.len() - 20].to_vec();
            let (kind, what) = match rng.below(4) {
                0 => {
                    let at = rng.below(text.len());
                    text[at] ^= 1 << rng.below(8);
                    (0, format!("flip in the manifest text at {at}"))
                }
                1 => {
                    let at = rng.below(text.len());
                    let b = b"09\",:[]{}-e."[rng.below(12)];
                    text[at] = b;
                    (
                        1,
                        format!("set {:?} in the manifest text at {at}", char::from(b)),
                    )
                }
                2 => {
                    let at = rng.below(text.len());
                    text.remove(at);
                    (2, format!("delete the manifest byte at {at}"))
                }
                _ => {
                    let at = rng.below(text.len());
                    let b = b"01[{\","[rng.below(6)];
                    text.insert(at, b);
                    (
                        3,
                        format!("insert {:?} in the manifest text at {at}", char::from(b)),
                    )
                }
            };
            let _ = kind;
            let start = base.manifest;
            set_manifest(&mut bytes, start, &text);
            (what, bytes)
        }
        // A manifest number moved, every digest made again.
        _ if base.manifest < bytes.len() => {
            let start = base.manifest;
            let Ok(mut v) = serde_json::from_slice::<Value>(&bytes[start..bytes.len() - 20]) else {
                return ("manifest is no json".to_owned(), bytes);
            };
            let mut all = Vec::new();
            leaves(&v, &mut Vec::new(), &mut all);
            let path = all[rng.below(all.len())].clone();
            let mut node = &mut v;
            for k in &path {
                node = match node {
                    Value::Array(a) => &mut a[k.parse::<usize>().unwrap()],
                    Value::Object(m) => m.get_mut(k).unwrap(),
                    _ => unreachable!(),
                };
            }
            let old = node.as_u64().unwrap_or(0);
            let new = match rng.below(5) {
                0 => old.wrapping_add(1),
                1 => old.wrapping_sub(1),
                2 => 0,
                3 => u64::from(u32::MAX),
                _ => old.wrapping_mul(2),
            };
            *node = json!(new);
            if rng.below(4) != 0 {
                redigest(&mut v);
            }
            let text = serde_json::to_vec(&v).unwrap();
            set_manifest(&mut bytes, start, &text);
            (format!("number {} {old} -> {new}", path.join(".")), bytes)
        }
        _ => ("untouched".to_owned(), bytes),
    }
}

/// What a file does when it is listed, opened, and its entries read and verified: the outcome of each, as text,
/// so that two reads of one file can be compared. No panic, by construction of the caller's thread.
fn exercise(
    path: &Path,
    dir: &CacheRoot,
    file_name: &str,
) -> (Result<(), String>, Result<(), String>) {
    let listed = CacheFile::list(path).map(|l| l.entry_count());
    let opened = CacheFile::open(path);
    let via_root = dir.open(file_name).map(|_| ());
    let list_view = listed
        .as_ref()
        .map(|_| ())
        .map_err(|e| format!("{}: {e}", e.code()));
    if let Ok(mut cf) = opened {
        // The listing a file gives is what it opens to.
        let n = cf.listing().entry_count();
        assert_eq!(
            Ok(n),
            listed.as_ref().map(|n| *n).map_err(|_| ()),
            "{file_name}: list and open count alike"
        );
        assert!(
            via_root.is_ok(),
            "{file_name}: a file that opens by path opens by name"
        );
        for i in 0..n {
            // Each of these may be refused; none may panic.
            let _ = cf
                .entry(i)
                .and_then(|mut r| r.read_held(1 << 20).map(|_| ()));
            let _ = cf.entry(i).and_then(|mut r| r.verify_all().map(|_| ()));
            let _ = cf.entry(i).map(|mut r| {
                let mut sink = Vec::new();
                let _ = r.read_to_end(&mut sink);
            });
        }
        (list_view, Ok(()))
    } else {
        let e = CacheFile::open(path)
            .map(|_| ())
            .map_err(|e| format!("{}: {e}", e.code()));
        (list_view, e)
    }
}

/// The run: `PER_BASE` mutations of each of three files (a container with an encoder, entries, a name, a
/// parent, messages and an image span; a plain container; an old bare slot file).
#[test]
fn mutated_files_do_not_panic_do_not_hang_and_what_lists_opens() {
    let s = Scratch::new("fuzz");
    let root = s.root();
    let (mut total, mut listed_ok, mut refused_n) = (0usize, 0usize, 0usize);
    for base in bases(&s) {
        // Each outcome that is not a success, by the code, so the run shows what it exercised.
        let mut codes: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for i in 0..PER_BASE {
            let (what, bytes) = mutate(&base, i);
            let file_name = format!("m{i}{SUFFIX}");
            let path = s.path(&file_name);
            fs::write(&path, &bytes).unwrap();
            let (tx, rx) = mpsc::channel();
            let (p, r, f) = (path.clone(), root.clone(), file_name.clone());
            let worker = std::thread::spawn(move || {
                let out = std::panic::catch_unwind(|| exercise(&p, &r, &f));
                let _ = tx.send(out.map_err(|e| {
                    e.downcast_ref::<String>()
                        .cloned()
                        .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                        .unwrap_or_else(|| "a panic".to_owned())
                }));
            });
            let outcome = rx.recv_timeout(BOUND).unwrap_or_else(|_| {
                panic!("{} mutation {i} ({what}) hung for {BOUND:?}", base.name)
            });
            worker.join().unwrap();
            let (listed, opened) = outcome.unwrap_or_else(|why| {
                panic!("{} mutation {i} ({what}) panicked: {why}", base.name)
            });
            total += 1;
            match (&listed, &opened) {
                (Ok(()), Ok(())) => listed_ok += 1,
                (Err(a), Err(b)) => {
                    refused_n += 1;
                    assert_eq!(
                        a, b,
                        "{} mutation {i} ({what}): list and open refuse alike",
                        base.name
                    );
                    *codes
                        .entry(a.split(':').next().unwrap().to_owned())
                        .or_default() += 1;
                }
                (Ok(()), Err(b)) => panic!(
                    "{} mutation {i} ({what}): listed, and open refused: {b}",
                    base.name
                ),
                (Err(a), Ok(())) => panic!(
                    "{} mutation {i} ({what}): open took what list refused: {a}",
                    base.name
                ),
            }
            fs::remove_file(&path).unwrap();
        }
        eprintln!(
            "{}: {PER_BASE} mutations; refused by code {codes:?}",
            base.name
        );
    }
    eprintln!(
        "{total} mutations: {listed_ok} still list and open, {refused_n} refused alike by list and open"
    );
    assert_eq!(total, 3 * PER_BASE);
    // The run reaches both outcomes (a fuzz that only ever refuses at the magic tests nothing).
    assert!(
        listed_ok > 100 && refused_n > 1000,
        "{listed_ok} ok, {refused_n} refused"
    );
}
