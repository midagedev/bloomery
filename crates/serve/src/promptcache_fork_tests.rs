//! What a fork keeps beside a named cache ([`super::NamedMeta`]) and the pick of a pinned state among
//! states that keep the same of a request.

use std::sync::Arc;

use super::tests::{ids, named, state};
use super::{NamedMeta, PromptCache};
use crate::media::Held;

fn meta(label: &str, bytes: usize) -> NamedMeta {
    NamedMeta {
        held: Held::default(),
        messages: Some(Arc::from(vec![
            serde_json::json!({"role": "user", "content": label}),
        ])),
        messages_bytes: bytes,
        label: Some(label.to_owned()),
        appended: 3,
        render: None,
    }
}

/// Of states that keep the same of a request, a named one is the pick, though an unnamed one is more
/// recent, and the pick is the same for every request that follows: taking it keeps it, so the
/// next request finds it again. Mutants: the pinned clause out of `best`; `take` consuming a named
/// state.
#[test]
fn a_pinned_state_is_the_pick_among_equals_and_the_pick_is_stable() {
    let mut c = PromptCache::new(1 << 20);
    let prefix = ids(40, 1);
    let tail = |seed: u32| -> Held {
        let mut h = prefix.clone();
        h.ids.extend(ids(20, seed).ids);
        h
    };
    c.insert_named(tail(100), state(60, 100, None), named("base"), 0.0, true)
        .expect("fits");
    // An unnamed state of the same prefix, made later: the most recent.
    c.insert(tail(200), state(60, 100, None), 0.0, true);
    assert_eq!(c.len(), 2);
    let mut req = prefix.clone();
    req.ids.extend(ids(5, 300).ids);
    for round in 0..4 {
        let pick = c.best(&req, 0).expect("a pick");
        assert_eq!(pick.kept, 40, "round {round}");
        let taken = c.take(pick);
        assert_eq!(
            taken.pinned.as_ref().map(|(_, n)| n.as_str()),
            Some("base"),
            "round {round}: the named state is the pick, whatever is more recent"
        );
        assert_eq!(c.len(), 2, "round {round}: taking a named state keeps it");
    }
    // A longer unnamed state still wins by what it keeps: the pin is a tie-break, not a priority.
    let mut long = prefix.clone();
    long.ids.extend(ids(20, 100).ids);
    c.insert(long.clone(), state(60, 100, None), 0.0, true);
    let mut req = long;
    req.ids.extend([9, 9]);
    let pick = c.best(&req, 0).expect("a pick");
    assert_eq!(pick.kept, 60);
}

/// `annotate` puts a fork's meta on the entry (and the listing carries it), refuses an id that is
/// not there, and counts as a change; the byte totals the bounds read leave out the entry a fork
/// replaces; a name is found by its lower-case form.
#[test]
fn a_fork_annotates_its_entry_and_the_totals_leave_out_the_replaced() {
    let mut c = PromptCache::new(1 << 20);
    let a = c
        .insert_named(ids(5, 1), state(5, 20, None), named("Base"), 0.0, true)
        .expect("fits")
        .id
        .expect("id");
    let b = c
        .insert_named(ids(6, 2), state(6, 24, None), named("other"), 0.0, true)
        .expect("fits")
        .id
        .expect("id");
    let changes = c.changes();
    assert!(c.annotate(a, meta("one", 100)));
    assert!(c.annotate(b, meta("two", 50)));
    assert!(!c.annotate(999, meta("none", 1)), "an id that is not there");
    assert!(c.changes() > changes, "a view published before is stale");
    let listed = c.list();
    let m = listed
        .iter()
        .find(|e| e.id == a)
        .and_then(|e| e.meta.clone())
        .expect("the listing carries the meta");
    assert_eq!(
        (m.label.as_deref(), m.appended, m.messages_bytes),
        (Some("one"), 3, 100)
    );
    assert_eq!(c.messages_bytes(None), 150);
    assert_eq!(
        c.messages_bytes(Some("base")),
        50,
        "the entry a fork replaces is left out"
    );
    assert_eq!(c.messages_bytes(Some("OTHER")), 100);
    assert_eq!(c.id_named("BASE"), Some(a), "the lookup folds the case");
    assert_eq!(c.id_named("nope"), None);
    assert_eq!(c.pinned_tokens(a), Some(5));
    assert_eq!(c.pinned_tokens(999), None);
    assert_eq!(c.bytes_named("base"), 20);
}
