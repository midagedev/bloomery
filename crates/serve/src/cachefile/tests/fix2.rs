//! The second review's findings 4 and 6 to 9 (2026-12-07, k1fix2), each a test that is red with its fix
//! reverted (the log of the reverts is the round's report).

use super::*;

/// A file as `craft` makes it, of the entries and identity given: its manifest text then rewritten by `f`.
fn craft_with(
    s: &Scratch,
    name: &str,
    id: &Identity,
    entries: &[Planned],
    f: impl FnOnce(String) -> String,
) -> PathBuf {
    save_with(&s.root(), name, &opts(), id, entries).expect("a save");
    let path = s.path(&format!("{name}{SUFFIX}"));
    let mut bytes = fs::read(&path).unwrap();
    let start = manifest_start(&bytes);
    let text = String::from_utf8(bytes[start..bytes.len() - 20].to_vec()).unwrap();
    let new = f(text.clone());
    assert_ne!(new, text, "the edit changed nothing");
    set_manifest(&mut bytes, start, new.as_bytes());
    fs::write(&path, bytes).unwrap();
    path
}

/// `list` and `open` of `path` both refuse it, with the same code and the same defect, and the defect is a
/// manifest's, saying `why`. (`open` through the root is the path the server takes.)
fn refused_alike(s: &Scratch, path: &Path, why: &str) {
    let name = path.file_name().unwrap().to_str().unwrap();
    let from_list = refused(CacheFile::list(path));
    let from_open = refused(CacheFile::open(path));
    let from_root = refused(s.root().open(name));
    for e in [&from_list, &from_open, &from_root] {
        assert_eq!(e.code(), "cache_corrupt", "{name}: {e}");
        assert!(
            matches!(e, CacheError::Corrupt { defect: Defect::Manifest(m), .. } if m.contains(why)),
            "{name}: {e}"
        );
    }
    assert_eq!(from_list.to_string(), from_open.to_string(), "{name}");
}

// ----------------------------------------------------------------------- F9

/// A key that comes twice in one object is `cache_corrupt`, at every level of the manifest, from `list` and
/// from `open` alike: the manifest is one JSON text with one meaning, and a file that says a field twice says
/// two things. (Before, the first or the last was taken, by the level.)
#[test]
fn a_key_twice_is_corrupt_at_every_level_and_list_and_open_agree() {
    let s = Scratch::new("twice");
    let plain_id = identity();
    let version = format!("\"version\":{CONTAINER_VERSION},");
    let twice = format!("{version}{version}");
    let cases = [
        ("the manifest", version.as_str(), twice.as_str()),
        (
            "build",
            "\"git\":\"abc123\"",
            "\"git\":\"abc123\",\"git\":\"abc123\"",
        ),
        (
            "model",
            "\"arch\":\"qwen3next\",",
            "\"arch\":\"qwen3next\",\"arch\":\"qwen3next\",",
        ),
        ("server", "\"ctx\":4096", "\"ctx\":4096,\"ctx\":4096"),
        (
            "an entry",
            "\"pinned\":false}",
            "\"pinned\":false,\"pinned\":false}",
        ),
    ];
    for (level, from, to) in cases {
        let path = craft_with(&s, "dup", &plain_id, &one(100), |t| t.replacen(from, to, 1));
        refused_alike(&s, &path, "the key comes twice");
        eprintln!("{level}: refused");
        fs::remove_file(&path).unwrap();
    }
    // The levels that need an image in the file: an encoder, a span and a parent.
    let with_media = identity_with_encoder();
    let planned = |parent: Option<Parent>| -> Vec<Planned> {
        vec![(
            EntrySpec {
                parent,
                ..spec(EntryKind::Prompt)
            },
            held(5, vec![span(0, 1, 0xab)]),
            body(40, 1),
        )]
    };
    let parent = Parent {
        name: "base".to_owned(),
        digest: "sha256:parentstate".to_owned(),
    };
    let cases = [
        (
            "the encoder",
            "\"image_min_tokens\":64,",
            "\"image_min_tokens\":64,\"image_min_tokens\":64,",
        ),
        ("a span", "\"len\":1,", "\"len\":1,\"len\":1,"),
        (
            "a parent",
            "\"digest\":\"sha256:parentstate\"",
            "\"digest\":\"sha256:parentstate\",\"digest\":\"sha256:parentstate\"",
        ),
    ];
    for (level, from, to) in cases {
        let path = craft_with(
            &s,
            "dup2",
            &with_media,
            &planned(Some(parent.clone())),
            |t| t.replacen(from, to, 1),
        );
        refused_alike(&s, &path, "the key comes twice");
        eprintln!("{level}: refused");
        fs::remove_file(&path).unwrap();
    }
}

/// `messages` are a JSON array or absent: `null`, a number, a string, an object and a boolean are no messages,
/// at write (`Messages::from_json`) and at read (a manifest that has one is corrupt, from `list` and from
/// `open` alike). An empty array and an array of anything are messages.
#[test]
fn messages_are_an_array_or_absent_at_write_and_at_read() {
    for bad in [
        "null",
        "5",
        "-1.5e3",
        "\"x\"",
        "{}",
        "{\"a\":[]}",
        "true",
        "false",
        " null ",
    ] {
        let e = refused(Messages::from_json(bad));
        assert_eq!(e.code(), "cache_messages_invalid", "{bad}");
        assert!(e.to_string().contains("array"), "{bad}: {e}");
    }
    assert_eq!(
        refused(Messages::from_value(&Value::Null)).code(),
        "cache_messages_invalid"
    );
    for good in [
        "[]",
        " [ ] ",
        "[1]",
        "[null]",
        "[{\"role\":\"user\"}]",
        "[[[]]]",
    ] {
        // The text is kept as given, less the white space around it (a raw value holds none).
        assert_eq!(Messages::from_json(good).expect(good).as_str(), good.trim());
    }
    let s = Scratch::new("messages-array");
    for bad in ["null", "5", "\"x\"", "{}", "true"] {
        let path = craft_with(&s, "m", &identity(), &one(100), |t| {
            t.replacen(
                ENTRY_TAIL,
                &format!("\"pinned\":false,\"messages\":{bad}}}]}}"),
                1,
            )
        });
        let e = refused(CacheFile::list(&path));
        assert!(
            matches!(&e, CacheError::Corrupt { defect: Defect::Manifest(m), .. }
                if m.contains("entries[0].messages") && m.contains("array")),
            "{bad}: {e}"
        );
        refused_alike(&s, &path, "entries[0].messages");
        fs::remove_file(&path).unwrap();
    }
    for good in ["[]", "[1,\"a\",{\"b\":null}]"] {
        let path = craft_with(&s, "ok", &identity(), &one(100), |t| {
            t.replacen(
                ENTRY_TAIL,
                &format!("\"pinned\":false,\"messages\":{good}}}]}}"),
                1,
            )
        });
        let listing = CacheFile::list(&path).expect(good);
        assert_eq!(
            manifest_of(&listing).entries[0]
                .messages
                .as_ref()
                .map(Messages::as_str),
            Some(good)
        );
        fs::remove_file(&path).unwrap();
    }
}

// ----------------------------------------------------------------------- F6

/// One name rule, one owner: an entry's name is accepted by the writer exactly when
/// `slotfile::valid_cache_name` accepts it, and by the reader exactly when the same does; the container holds
/// no rule of its own. The names are the container's old bad list, the rule's own clauses, and what the rule
/// does not look at (look-alikes, normal forms, case, the separators U+2028 and U+2029, other spaces).
#[test]
fn an_entry_name_is_the_cache_name_rule_at_write_and_at_read() {
    let mut names: Vec<String> = bad_entry_names();
    names.extend(
        [
            "a b",
            "base+ex",
            "안녕",
            "x.y",
            "p",
            "ps",
            "p7",
            "s12",
            "p0x",
            "a:b",
            "a*b",
            " lead",
            "trail ",
            ".dot",
            "con",
            "CON.txt",
            "Lpt1",
            "COM\u{b2}",
            "a\u{2028}b",
            "a\u{2029}b",
            "a\u{a0}b",
            "a\u{3000}b",
            "\u{430}dmin",
            "caf\u{e9}",
            "cafe\u{301}",
            "Abc",
            "abc",
            "a\u{34f}b",
            "a\u{fe0f}b",
            "a\u{85}b",
            "a\u{fffd}b",
            "a\u{202e}b",
            "a\u{200b}b",
        ]
        .map(str::to_owned),
    );
    names.push("n".repeat(ENTRY_NAME_MAX));
    names.push("n".repeat(ENTRY_NAME_MAX + 1));
    let s = Scratch::new("name-rule");
    let root = s.root();
    save_with(
        &root,
        "base",
        &opts(),
        &identity(),
        &[one(100).remove(0), one(200).remove(0)],
    )
    .unwrap();
    let path = s.path("base.bcache");
    let pristine = fs::read(&path).unwrap();
    let (mut accepted, mut refused_n) = (0, 0);
    for name in &names {
        let rule = slotfile::valid_cache_name(name).is_ok();
        let w = root.create("w", &opts(), identity(), build()).unwrap();
        let at_write = w.begin_entry(named(name), &held(5, Vec::new())).is_ok();
        assert_eq!(at_write, rule, "write {name:?}");
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, |v| v["entries"][1]["name"] = json!(name));
        let at_read = CacheFile::list(&path).is_ok();
        assert_eq!(at_read, rule, "read {name:?}");
        if rule {
            accepted += 1;
        } else {
            refused_n += 1;
        }
    }
    eprintln!(
        "{} names: {accepted} accepted, {refused_n} refused",
        names.len()
    );
    assert!(accepted > 10 && refused_n > 20);
    // The rule's own words reach the caller: the reason is `valid_cache_name`'s.
    let e = refused(
        root.create("w", &opts(), identity(), build())
            .unwrap()
            .begin_entry(named("a:b"), &held(5, Vec::new())),
    );
    assert!(
        matches!(&e, CacheError::EntryNameInvalid { reason, .. }
            if *reason == slotfile::valid_cache_name("a:b").unwrap_err().to_string()),
        "{e}"
    );
}

// ----------------------------------------------------------------------- F7

/// A string a file holds is cut to [`SHOWN_MAX`] characters where the error is made, so an error never holds
/// (and a log never shows) a file's megabyte of text, and what bidi, format and separator characters it keeps
/// are shown escaped. The string is a megabyte with each kind in it.
#[test]
fn a_string_from_the_file_is_cut_and_escaped_where_the_error_is_made() {
    let s = Scratch::new("shown");
    let root = s.root();
    // The kinds of character that move or hide what a terminal shows, at the start where the cut keeps them.
    let nasty = format!(
        "\u{202e}\u{2066}\u{200b}\u{2028}\u{2029}\u{ad}\u{feff}\u{e0041}\u{1b}[31m{}",
        "x".repeat(1 << 20)
    );
    save_with(
        &root,
        "base",
        &opts(),
        &identity(),
        &[one(100).remove(0), one(200).remove(0)],
    )
    .unwrap();
    let path = s.path("base.bcache");
    let pristine = fs::read(&path).unwrap();
    type Place = (&'static str, fn(&mut Value, &str));
    let places: [Place; 6] = [
        ("an entry's name", |v, n| v["entries"][1]["name"] = json!(n)),
        ("an entry's digest", |v, n| {
            v["entries"][1]["digest"] = json!(n)
        }),
        ("an entry's kind", |v, n| v["entries"][1]["kind"] = json!(n)),
        ("an unknown key of the manifest", |v, n| v[n] = json!(1)),
        ("an unknown key of an entry", |v, n| {
            v["entries"][1][n] = json!(1)
        }),
        ("an unknown key of the model", |v, n| {
            v["model"][n] = json!(1)
        }),
    ];
    for (place, edit) in places {
        fs::write(&path, &pristine).unwrap();
        rewrite_manifest(&path, |v| edit(v, &nasty));
        for e in [
            refused(CacheFile::list(&path)),
            refused(CacheFile::open(&path)),
        ] {
            let shown = e.to_string();
            let held = format!("{e:?}");
            assert!(
                held.len() < 1500,
                "{place}: the error holds {} bytes",
                held.len()
            );
            assert!(shown.len() < 1500, "{place}: {} bytes shown", shown.len());
            assert!(
                unseen_free(&shown),
                "{place}: reached the message raw: {shown:?}"
            );
        }
    }
    // A manifest that is no object, or whose value is a megabyte of the wrong kind: the parser's type errors
    // quote what they found, so the error says its own sentence (2026-12-07: a manifest that was one string made
    // a 1 MiB error).
    let big = "x".repeat(1 << 20);
    for (what, text) in [
        ("a string", format!("\"{big}\"")),
        ("an array of a string", format!("[\"{big}\"]")),
        ("a number", "9".repeat(1 << 20)),
        (
            "a string where the entries go",
            format!("{{\"entries\":\"{big}\"}}"),
        ),
        (
            "a string where a number goes",
            format!("{{\"version\":\"{big}\"}}"),
        ),
        ("an unterminated string", format!("{{\"{big}")),
    ] {
        let (path, _) = craft(&s, "long", |_| text.clone());
        for e in [
            refused(CacheFile::list(&path)),
            refused(CacheFile::open(&path)),
        ] {
            assert_eq!(e.code(), "cache_corrupt", "{what}");
            assert!(
                format!("{e:?}").len() < 1500 && e.to_string().len() < 1500,
                "{what}: the error holds {} bytes",
                format!("{e:?}").len()
            );
        }
        fs::remove_file(&path).unwrap();
    }
    // A file's string in the difference of a model: held cut, shown whole as far as it goes.
    fs::write(&path, &pristine).unwrap();
    rewrite_manifest(&path, |v| v["model"]["family"] = json!(nasty));
    let listing = CacheFile::list(&path).unwrap();
    let diffs = differs_of(manifest_of(&listing), &identity());
    assert_eq!(diffs.len(), 1);
    assert!(
        diffs[0].file.chars().count() <= SHOWN_MAX,
        "{}",
        diffs[0].file.chars().count()
    );
    let shown = CacheError::IdentityMismatch { differs: diffs }.to_string();
    assert!(shown.len() < 1500, "{} bytes", shown.len());
    // The writer's own: an entry name from the caller.
    let w = root.create("w", &opts(), identity(), build()).unwrap();
    let e = refused(w.begin_entry(named(&nasty), &held(5, Vec::new())));
    assert!(
        format!("{e:?}").len() < 1500,
        "the error holds {} bytes",
        format!("{e:?}").len()
    );
    assert!(unseen_free(&e.to_string()), "{e}");
    // The cut is of characters (a name of Hangul is cut on a boundary), and a short string is shown whole.
    assert_eq!(cut(&"가".repeat(500)).chars().count(), SHOWN_MAX);
    assert_eq!(cut("short"), "short");
    // What `plain` writes for each kind: an escape that has no character that moves or hides anything.
    for c in [
        '\u{202e}',
        '\u{2066}',
        '\u{200b}',
        '\u{2028}',
        '\u{2029}',
        '\u{ad}',
        '\u{feff}',
        '\u{e0041}',
        '\u{1b}',
        '\u{7f}',
        '\u{85}',
    ] {
        let shown = plain(&format!("a{c}b"));
        assert!(
            unseen_free(&shown)
                && shown.starts_with('a')
                && shown.ends_with('b')
                && shown.len() > 3,
            "{c:?}: {shown:?}"
        );
    }
    assert_eq!(
        plain("안녕 \u{e9}"),
        "안녕 \u{e9}",
        "what is shown is not escaped"
    );
}

// ----------------------------------------------------------------------- F8

/// The writer refuses more shards than a reader takes ([`SHARDS_MAX`]) at `begin_entry`, naming `shards`, and
/// the file with exactly [`SHARDS_MAX`] saves and lists. A save with no entry at all refuses at `finish`.
#[test]
fn the_writer_refuses_more_shards_than_a_reader_takes() {
    let s = Scratch::new("shards-cap");
    let root = s.root();
    let mut id = identity();
    id.shards = vec![7; SHARDS_MAX + 1];
    let w = root.create("n", &opts(), id.clone(), build()).unwrap();
    let e = refused(w.begin_entry(spec(EntryKind::Slot(0)), &held(5, Vec::new())));
    assert!(
        matches!(&e, CacheError::ManifestTooMany { field: "shards", entry: None, count, max }
            if (*count, *max) == (4097, 4096)),
        "{e}"
    );
    assert_eq!(e.code(), "cache_manifest_too_large");
    assert_eq!(e.to_string(), "shards lists 4097; at most 4096 fit");
    assert_eq!(
        s.names(),
        Vec::<String>::new(),
        "refused before the file has a byte"
    );
    // No entry at all: the manifest is made at `finish`, and it refuses there.
    let w = root.create("n", &opts(), id.clone(), build()).unwrap();
    let e = refused(w.finish());
    assert!(
        matches!(
            &e,
            CacheError::ManifestTooMany {
                field: "shards",
                ..
            }
        ),
        "{e}"
    );
    assert_eq!(s.names(), Vec::<String>::new());
    // At the cap it is a file every reader takes.
    id.shards = vec![7; SHARDS_MAX];
    save_with(&root, "n", &opts(), &id, &one(10)).unwrap();
    let listing = CacheFile::list(&s.path("n.bcache")).unwrap();
    assert_eq!(manifest_of(&listing).identity.shards.len(), SHARDS_MAX);
    // And a file that lists more than the cap is refused as the list is read, naming the field.
    let path = craft_with(&s, "over", &identity(), &one(10), |t| {
        t.replacen(
            "\"shards\":[10,20]",
            &format!("\"shards\":[{}1]", "1,".repeat(SHARDS_MAX)),
            1,
        )
    });
    let e = refused(CacheFile::list(&path));
    assert!(
        matches!(&e, CacheError::Corrupt { defect: Defect::Manifest(m), .. }
            if m.contains("model.shards") && m.contains(&SHARDS_MAX.to_string())),
        "{e}"
    );
}

/// The writer refuses more image spans than a reader takes ([`MEDIA_MAX`]) at `begin_entry`, before any state
/// byte, naming `media` and the entry (and not `messages`), and a manifest that the spans of the entries so
/// far already fill is refused at the entry that tips it. [`MEDIA_SPAN_TEXT_MIN`] is the shortest text one span
/// has in a manifest as the writer writes it.
#[test]
fn the_writer_refuses_more_spans_than_a_reader_takes() {
    // The floor's constant is the real shortest span text.
    let s = Scratch::new("media-cap");
    let root = s.root();
    let id = identity_with_encoder();
    save_with(
        &root,
        "one",
        &opts(),
        &id,
        &[(
            spec(EntryKind::Prompt),
            held(5, vec![span(0, 1, 0xab)]),
            body(40, 1),
        )],
    )
    .unwrap();
    let bytes = fs::read(s.path("one.bcache")).unwrap();
    let v: Value =
        serde_json::from_slice(&bytes[manifest_start(&bytes)..bytes.len() - 20]).unwrap();
    assert_eq!(
        u64::try_from(
            serde_json::to_string(&v["entries"][0]["media"][0])
                .unwrap()
                .len()
        )
        .unwrap(),
        MEDIA_SPAN_TEXT_MIN
    );
    // One span over the cap, as the first entry and as the third.
    let spans = |n: usize| vec![span(0, 1, 0); n];
    let w = root.create("n", &opts(), id.clone(), build()).unwrap();
    let e = refused(w.begin_entry(spec(EntryKind::Prompt), &held(5, spans(MEDIA_MAX + 1))));
    assert!(
        matches!(&e, CacheError::ManifestTooMany { field: "media", entry: Some(0), count, max }
            if (*count, *max) == (131_073, 131_072)),
        "{e}"
    );
    assert_eq!(e.code(), "cache_manifest_too_large");
    assert!(!e.to_string().contains("messages"), "{e}");
    let mut w = root.create("n", &opts(), id.clone(), build()).unwrap();
    for i in 0..2usize {
        let mut entry = w
            .begin_entry(spec(EntryKind::Slot(i as u64)), &held(5, Vec::new()))
            .unwrap();
        entry.write_all(&body(30, i)).unwrap();
        w = entry.finish().unwrap();
    }
    let e = refused(w.begin_entry(spec(EntryKind::Slot(2)), &held(5, spans(MEDIA_MAX + 1))));
    assert!(
        matches!(
            &e,
            CacheError::ManifestTooMany {
                field: "media",
                entry: Some(2),
                ..
            }
        ),
        "{e}"
    );
    assert_eq!(
        s.names(),
        vec!["one.bcache".to_owned()],
        "a refused writer leaves nothing"
    );

    // The floor counts the spans of the entries so far: two entries of 100,000 spans are 17.8 MB of text
    // together and each alone 8.9 MB. The second is refused at its `begin_entry`, naming `media` and the larger.
    let big = |at: usize| -> Held {
        let mut h = held(8 * 100_000, Vec::new());
        h.media = (0..100_000)
            .map(|i| span(8 * i, 8, u8::try_from(at).unwrap()))
            .collect();
        h
    };
    let mut wide = id;
    wide.ctx = 1 << 20;
    let mut w = root.create("two", &opts(), wide.clone(), build()).unwrap();
    let mut entry = w.begin_entry(spec(EntryKind::Slot(0)), &big(1)).unwrap();
    entry.write_all(&body(30, 1)).unwrap();
    w = entry.finish().unwrap();
    let e = refused(w.begin_entry(spec(EntryKind::Slot(1)), &big(2)));
    assert!(
        matches!(&e, CacheError::ManifestTooLarge { largest: Some(l), .. }
            if l.field == "media" && l.entry <= 1 && l.bytes == 100_000 * MEDIA_SPAN_TEXT_MIN),
        "{e}"
    );
    assert!(
        e.to_string().contains("`media`") || e.to_string().contains("media"),
        "{e}"
    );
    assert_eq!(s.names(), vec!["one.bcache".to_owned()]);

    // Exactly the cap saves, lists, and its entry reads (its header holds all 131,072 spans).
    let mut h = held(8 * MEDIA_MAX, Vec::new());
    h.media = (0..MEDIA_MAX).map(|i| span(8 * i, 8, 3)).collect();
    save_with(
        &root,
        "cap",
        &opts(),
        &wide,
        &[(spec(EntryKind::Prompt), h, body(30, 1))],
    )
    .unwrap();
    let path = s.path("cap.bcache");
    let (listing, peak) = peak_bytes(|| CacheFile::list(&path).unwrap());
    let mlen = usize::try_from(manifest_len_of(&path)).unwrap();
    eprintln!(
        "{MEDIA_MAX} spans: manifest {mlen} bytes, peak {peak} = {:.2}x",
        peak as f64 / mlen as f64
    );
    assert_eq!(manifest_of(&listing).entries[0].media.len(), MEDIA_MAX);
    let mut cf = root.open("cap.bcache").unwrap();
    let got = cf.entry(0).unwrap().read_held(1 << 20).unwrap();
    assert_eq!(got.media.len(), MEDIA_MAX);
    // One span more in the manifest of such a file is refused as it is read, by name.
    let path = craft_with(
        &s,
        "pastcap",
        &wide,
        &[(spec(EntryKind::Prompt), held(5, spans(1)), body(30, 1))],
        |t| {
            let one = format!("{{\"at\":0,\"len\":1,\"key\":\"{}\"}}", "0".repeat(64));
            t.replacen(&one, &vec![one.as_str(); MEDIA_MAX + 1].join(","), 1)
        },
    );
    let e = refused(CacheFile::list(&path));
    assert!(
        matches!(&e, CacheError::Corrupt { defect: Defect::Manifest(m), .. }
            if m.contains("entries[0].media") && m.contains("131072")),
        "{e}"
    );
}

// ----------------------------------------------------------------------- F4

/// `verify_all` is a pass over the bytes as they were, and says no more. A file rewritten in place after the
/// pass fails the restore at the first chunk it finds changed, with the chunks before it already handed over;
/// a file replaced by a rename leaves an open handle reading the file it opened, whole.
#[test]
fn verify_all_is_a_pass_and_not_a_promise_about_what_comes_after() {
    let s = Scratch::new("verify-after");
    let root = s.root();
    // An entry of three chunks (the 4 MiB chunk of the container; header bytes and state together).
    let entries = [(
        spec(EntryKind::Slot(0)),
        held(5, Vec::new()),
        body(2 * CHUNK_BYTES + 100, 1),
    )];
    save_with(&root, "w", &opts(), &identity(), &entries).unwrap();
    let path = s.path("w.bcache");
    let pristine = fs::read(&path).unwrap();
    let mut cf = root.open("w.bcache").unwrap();
    let e0 = manifest_of(cf.listing()).entries[0].clone();
    assert_eq!(chunks_of(e0.len), 3);
    let want = {
        let mut want = header_of(&entries[0].1);
        want.extend_from_slice(&entries[0].2);
        want
    };

    // (a) The pass itself: it reads the bytes once and hands none over.
    assert_eq!(
        cf.entry(0).unwrap().verify_all().unwrap(),
        Verified::Chunks(3)
    );

    // (b) A byte of the third chunk changes in place after the pass, the handle still open: the restore reads
    // two chunks (handed over, as a restore into an engine would take them) and fails at the third.
    let mut cf = root.open("w.bcache").unwrap();
    let mut r = cf.entry(0).unwrap();
    assert_eq!(r.verify_all().unwrap(), Verified::Chunks(3));
    flip(&path, e0.off + 2 * CHUNK + 10);
    let mut got = Vec::new();
    let err = r.read_to_end(&mut got).unwrap_err();
    let (_, entry, chunk, d) = corrupt_parts(CacheError::from_io("read", &path, err));
    assert_eq!((entry, chunk), (Some(0), Some(2)));
    assert!(matches!(d, Defect::ChunkCrc { .. }), "{d:?}");
    assert_eq!(
        got.len(),
        usize::try_from(2 * CHUNK).unwrap(),
        "two whole chunks were handed over before the failure: the pass did not prevent it"
    );
    assert_eq!(got[..], want[..got.len()]);

    // (c) The file replaced by a rename (what this module's writer does) leaves the open handle on the old file.
    #[cfg(unix)]
    {
        fs::write(&path, &pristine).unwrap();
        let mut cf = root.open("w.bcache").unwrap();
        let mut r = cf.entry(0).unwrap();
        assert_eq!(r.verify_all().unwrap(), Verified::Chunks(3));
        let other = [(
            spec(EntryKind::Slot(0)),
            held(5, Vec::new()),
            body(2 * CHUNK_BYTES + 100, 2),
        )];
        save_with(&root, "x", &opts(), &identity(), &other).unwrap();
        fs::rename(s.path("x.bcache"), &path).unwrap();
        let mut got = Vec::new();
        r.read_to_end(&mut got).unwrap();
        assert_eq!(got, want, "the handle reads the file it opened, whole");
        // A new open reads the new file.
        let mut cf = root.open("w.bcache").unwrap();
        assert_ne!(read_entry(&mut cf, 0).unwrap(), want);
    }
}
