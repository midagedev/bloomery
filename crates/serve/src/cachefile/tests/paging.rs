//! The second review's finding 3 (2026-12-07, k1fix2): a listing of a folder is paged, in a stable order, and
//! charges what it read.

use super::*;

/// `n` copies of one saved file under the names `{prefix}{i:05}.bcache`, made by copying (a save of each would
/// fsync 4,097 times): the folder of the review's paging case.
fn copies(s: &Scratch, prefix: &str, n: usize) -> Vec<String> {
    save(&s.root(), "seed", &one(10));
    let seed = s.path("seed.bcache");
    let names: Vec<String> = (0..n).map(|i| format!("{prefix}{i:05}{SUFFIX}")).collect();
    for name in &names {
        fs::copy(&seed, s.path(name)).unwrap();
    }
    fs::remove_file(&seed).unwrap();
    names
}

/// 4,097 files: the first page holds [`LIST_FILES_MAX`] (4,096) of them, the next page the 4,097th, and the
/// pages together hold each file once, in the order of the names. (Before, the 4,097th was not listed and
/// nothing said which, and a folder's order was the file system's.)
#[test]
fn a_folder_of_4097_files_is_paged_to_the_end_with_none_skipped_or_repeated() {
    let s = Scratch::new("paged-4097");
    let root = s.root();
    let want = copies(&s, "c", LIST_FILES_MAX + 1);
    assert_eq!(want.len(), 4097);
    let first = root.list().unwrap();
    assert_eq!(first.files.len(), LIST_FILES_MAX);
    assert_eq!(
        (first.truncated, first.unread),
        (true, 1),
        "one file is left and the page says so"
    );
    assert_eq!(
        first.next.as_deref(),
        Some(want[LIST_FILES_MAX - 1].as_str())
    );
    let second = root.list_after(first.next.as_deref()).unwrap();
    assert_eq!(second.files.len(), 1);
    assert_eq!(
        (second.truncated, second.unread, second.next.clone()),
        (false, 0, None)
    );
    let seen: Vec<String> = first
        .files
        .iter()
        .chain(&second.files)
        .map(|l| l.file_name.clone())
        .collect();
    assert_eq!(seen, want, "every file once, in the order of the names");
    assert!(
        first
            .files
            .iter()
            .chain(&second.files)
            .all(|l| l.listing.is_ok())
    );

    // The same folder in pages of 1,000 and of 7: the same files, the same order, whatever the page.
    for page in [1000, 7] {
        let mut seen = Vec::new();
        let mut next: Option<String> = None;
        let mut pages = 0usize;
        loop {
            let p = root.list_within(page, u64::MAX, next.as_deref()).unwrap();
            assert!(p.files.len() <= page);
            seen.extend(p.files.iter().map(|l| l.file_name.clone()));
            pages += 1;
            assert_eq!(p.truncated, p.next.is_some());
            next = p.next;
            if next.is_none() {
                break;
            }
            assert!(pages <= want.len(), "a page that makes no progress");
        }
        assert_eq!(seen, want, "pages of {page}");
        assert_eq!(pages, want.len().div_ceil(page));
    }
}

/// 200 files that are 37 bytes long and claim manifests of 16 MiB cost the page nothing they do not read: the
/// honest files after them are listed on the same page, and each liar is listed with its error. (Before, a
/// page was charged the length each trailer claimed, 200 x 16 MiB = 3.1 GiB against a budget of 256 MiB, and
/// every honest file after the first 16 liars was left for a page that would do the same.)
#[test]
fn files_that_claim_big_manifests_do_not_starve_the_honest() {
    let s = Scratch::new("liars");
    let root = s.root();
    let mut liar = Vec::new();
    liar.extend_from_slice(&MAGIC);
    liar.extend_from_slice(&CONTAINER_VERSION.to_le_bytes());
    liar.extend_from_slice(&0u32.to_le_bytes());
    liar.extend_from_slice(&MANIFEST_MAX.to_le_bytes());
    liar.extend_from_slice(&0u32.to_le_bytes());
    liar.extend_from_slice(&END_MARK);
    assert_eq!(liar.len(), 37);
    for i in 0..200 {
        fs::write(s.path(&format!("a{i:03}{SUFFIX}")), &liar).unwrap();
    }
    for name in ["z0", "z1", "z2"] {
        save(&root, name, &one(10));
    }
    let page = root.list().unwrap();
    assert_eq!(page.files.len(), 203);
    assert_eq!((page.truncated, page.unread, page.next), (false, 0, None));
    let (honest, liars): (Vec<_>, Vec<_>) = page.files.iter().partition(|l| l.listing.is_ok());
    assert_eq!((honest.len(), liars.len()), (3, 200));
    assert!(honest.iter().all(|l| l.file_name.starts_with('z')));
    assert!(
        page.charged < 64 << 10,
        "200 liars and 3 files charged {} bytes",
        page.charged
    );
    for l in liars {
        let e = l.listing.as_ref().map(drop).unwrap_err();
        assert!(
            matches!(e, CacheError::Corrupt { .. }),
            "{}: {e}",
            l.file_name
        );
    }
}

/// 4,200 `.txt` files beside 3 cache files list 3: a file that is no cache file (by its name, or by its first
/// bytes if it is no `.bcache`) counts for nothing, not against the cap and not in `unread`. The `.txt` files
/// sort before, between and after the cache files, so that a page that stops has them on both sides of its stop.
#[test]
fn files_that_are_no_cache_files_are_not_counted() {
    let s = Scratch::new("txt");
    let root = s.root();
    for i in 0..1400 {
        for prefix in ["b-note", "n-note", "zz-note"] {
            fs::write(s.path(&format!("{prefix}{i:04}.txt")), b"not a cache file").unwrap();
        }
    }
    for name in ["a", "m", "z"] {
        save(&root, name, &one(10));
    }
    let page = root.list().unwrap();
    let names: Vec<_> = page.files.iter().map(|l| l.file_name.as_str()).collect();
    assert_eq!(names, ["a.bcache", "m.bcache", "z.bcache"]);
    assert_eq!((page.truncated, page.unread, page.next), (false, 0, None));
    // A page of two stops at the third cache file and counts only it: the 4,200 files that are no cache files
    // are neither in the cap nor in what is left, whichever side of the stop they are on.
    let two = root.list_within(2, u64::MAX, None).unwrap();
    assert_eq!(two.files.len(), 2);
    assert_eq!((two.truncated, two.unread), (true, 1));
    // The cursor is the last name the page went through: the `.txt` files before the stop were looked at (8
    // bytes of each, for the slot magic) and passed, so the next page does not do it again.
    assert_eq!(two.next.as_deref(), Some("n-note1399.txt"));
    let rest = root.list_within(2, u64::MAX, two.next.as_deref()).unwrap();
    let names: Vec<_> = rest.files.iter().map(|l| l.file_name.as_str()).collect();
    assert_eq!(names, ["z.bcache"]);
    assert_eq!((rest.truncated, rest.unread, rest.next), (false, 0, None));
}

/// A folder of more names than a page collects ([`LIST_NAMES_MAX`] + 16 of them, all `.txt`, then 2 cache
/// files): the first page lists nothing and says where to go on, and the pages that follow reach both cache
/// files once. The names the page holds are the smallest (the folder's own order is no part of it).
#[test]
fn a_folder_with_more_names_than_a_page_collects_is_walked_to_its_end() {
    let s = Scratch::new("names-cap");
    let root = s.root();
    for i in 0..LIST_NAMES_MAX + 16 {
        fs::write(s.path(&format!("n{i:06}.txt")), b"").unwrap();
    }
    for name in ["zz-a", "zz-b"] {
        save(&root, name, &one(10));
    }
    let mut seen = Vec::new();
    let mut next: Option<String> = None;
    let mut pages = 0;
    loop {
        let p = root.list_after(next.as_deref()).unwrap();
        pages += 1;
        seen.extend(p.files.iter().map(|l| l.file_name.clone()));
        if pages == 1 {
            assert!(
                p.files.is_empty(),
                "the first page holds only names that are no cache files"
            );
            assert!(p.truncated);
            assert_eq!(
                p.next.as_deref(),
                Some(format!("n{:06}.txt", LIST_NAMES_MAX - 1).as_str()),
                "its cursor is the last name it went through"
            );
        }
        next = p.next;
        if next.is_none() {
            break;
        }
        assert!(pages < 10);
    }
    assert_eq!(seen, ["zz-a.bcache", "zz-b.bcache"]);
    assert_eq!(pages, 2);
}

/// What a page collects of the names is bounded in count and in bytes, and is the smallest names: the same
/// whatever order the folder yields them in.
#[test]
fn the_names_a_page_collects_are_the_smallest_within_both_caps() {
    let s = Scratch::new("names-small");
    let root = s.root();
    // Created out of order, so that the folder's order is not the sort.
    for i in [7, 3, 11, 0, 9, 5, 1, 10, 2, 8, 4, 6] {
        fs::write(s.path(&format!("f{i:02}.bcache")), b"").unwrap();
    }
    let (names, more) = root.page_names(None, 5, usize::MAX).unwrap();
    assert_eq!(
        names,
        [
            "f00.bcache",
            "f01.bcache",
            "f02.bcache",
            "f03.bcache",
            "f04.bcache"
        ]
    );
    assert!(more);
    // 10 bytes a name: a cap of 35 bytes holds three.
    let (names, more) = root.page_names(None, 100, 35).unwrap();
    assert_eq!(names, ["f00.bcache", "f01.bcache", "f02.bcache"]);
    assert!(more);
    let (names, more) = root
        .page_names(Some("f09.bcache"), 100, usize::MAX)
        .unwrap();
    assert_eq!(names, ["f10.bcache", "f11.bcache"]);
    assert!(!more);
    // The names in a folder are at most 255 bytes on the file systems this runs on, so the names cap is the
    // one that binds before the bytes cap does (Windows' names are up to 765 bytes).
    const { assert!(LIST_NAMES_MAX * 255 < LIST_NAME_BYTES_MAX) };
}

/// A page's budget is what it read: an honest page of the files this crate writes holds all of them, and a
/// page whose budget is one file's reads one file and leaves the cursor of the rest.
#[test]
fn a_page_that_runs_out_of_budget_says_where_it_stopped() {
    let s = Scratch::new("budget-cursor");
    let root = s.root();
    for name in ["a", "b", "c", "d"] {
        save(&root, name, &one(10));
    }
    // A budget of one byte: the first read of a page is always let through, so the page makes progress.
    let mut seen = Vec::new();
    let mut next: Option<String> = None;
    for _ in 0..4 {
        let p = root.list_within(10, 1, next.as_deref()).unwrap();
        assert_eq!(p.files.len(), 1, "one file a page");
        seen.push(p.files[0].file_name.clone());
        next = p.next;
    }
    assert_eq!(seen, ["a.bcache", "b.bcache", "c.bcache", "d.bcache"]);
    assert_eq!(next, None);
}
