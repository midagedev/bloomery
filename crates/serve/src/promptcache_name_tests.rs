//! Two names that differ only in letter case are one name in the prompt cache: the cache's file names
//! are one file on macOS and Windows.

use super::tests::{ids, named, state};
use super::{Naming, PromptCache, Refused};

/// `Base` and `base` are one name: the second is refused as taken, by the first's id, whichever of the
/// two came first and whatever the case of the letters between, a non-ASCII pair (`É` and `é`) included;
/// with `overwrite` it replaces the first; a different name is no clash. The lookup by name stays exact
/// (a clear by `BASE` finds nothing where the cache holds `Base`). Mutants: the compare on the names as
/// they are (`==`); the compare `eq_ignore_ascii_case` (the `É` pair passes).
#[test]
fn names_that_differ_only_in_case_are_one_name() {
    for (first, second) in [
        ("Base", "base"),
        ("base", "BASE"),
        ("MyCache", "mycache"),
        ("\u{C9}t\u{E9}", "\u{E9}t\u{E9}"),
        ("\u{E9}t\u{E9}", "\u{C9}t\u{E9}"),
        ("stra\u{DF}e", "STRA\u{DF}E"),
    ] {
        let mut c = PromptCache::new(1 << 20);
        let a = c
            .insert_named(ids(5, 1), state(5, 20, None), named(first), 0.0, true)
            .expect("fits")
            .id
            .expect("an id");
        let refused = c
            .insert_named(ids(5, 2), state(5, 20, None), named(second), 0.0, true)
            .expect_err("the name is taken");
        assert_eq!(refused, Refused::Exists { id: a }, "{first} / {second}");
        assert_eq!(refused.code(), "cache_exists");
        assert_eq!(c.len(), 1, "a refused name changed nothing");
        assert_eq!(c.id_of_name(second), None, "the lookup by name is exact");
        c.insert_named(ids(5, 3), state(5, 20, None), named("other"), 0.0, true)
            .expect("another name is no clash");
        let over = Naming {
            overwrite: true,
            ..named(second)
        };
        let placed = c
            .insert_named(ids(5, 4), state(5, 20, None), over, 0.0, true)
            .expect("overwrite replaces the other case");
        assert_eq!(c.id_of_name(second), placed.id, "{first} / {second}");
        assert_eq!(c.id_of_name(first), None, "the replaced name is gone");
        assert_eq!(c.len(), 2);
    }
}
