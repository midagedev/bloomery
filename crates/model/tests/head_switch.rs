//! The switch between the two lists of an MTP draft's head (`head_list`'s [`LEAD`] and [`SHIPPED`], by
//! [`runtime::reach`]) over held-out text: which list scores each language, how soon a text that changes its language
//! changes its list, and how many ids the scored list and its tail lack against the shipped list alone. The sets are
//! `crates/models/tests/head_coverage.rs`'s, read by no build of either list.

use std::collections::HashSet;
use std::path::PathBuf;

use model::arch::qwen35moe::head_list::{LEAD, SHIPPED};
use runtime::reach::{Reach, Rows};

const HOLDOUT_DIR: &str = "../../crates/models/tests/data/head-holdout";

/// The sets the leading list scores, and the ones the shipped list does.
const LED: [&str; 7] = [
    "en-prose",
    "en-math",
    "code-rust",
    "code-python",
    "code-c",
    "ko-wiki",
    "ko-chat",
];
const LEFT: [&str; 4] = ["zh-wiki", "zh-chat", "ja-wiki", "ja-chat"];

/// Qwen3.8's vocabulary.
const VOCAB: usize = 248_320;

/// The ids of a context, and the first of its reply.
const CONTEXT: usize = 1_024;
const REPLY: usize = 512;

fn ids_of(text: &str) -> Vec<u32> {
    let lines = text.lines().filter(|l| !l.starts_with('#'));
    lines.map(|l| l.parse().expect("an id a line")).collect()
}

fn held_out(set: &str) -> Vec<u32> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(HOLDOUT_DIR);
    let path = dir.join(format!("{set}.ids"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    ids_of(&text)
}

/// The two lists as a load opens them.
fn opened() -> Reach {
    let (lead, shipped) = (ids_of(LEAD.text), ids_of(SHIPPED.text));
    Reach::nested(VOCAB, &[&lead, &shipped]).expect("the shipped list holds the leading one")
}

/// English, code and Korean replies are scored by the leading list, Chinese and Japanese ones by the shipped one. The
/// stays on the wrong list and the returns to it cost under one id in a hundred against the shipped list alone, and the
/// tail halves, near enough, what English and code lack of it.
#[test]
fn each_language_is_scored_by_its_list() {
    let kept = [LEAD, SHIPPED].map(|l| ids_of(l.text).into_iter().collect::<HashSet<u32>>());
    let shipped = &kept[1];
    // Whether the list the head scores next has `id`, among the ids it keeps or in its tail.
    let scored = |r: &Reach, id: u32| {
        let Rows::List(i) = r.pick() else {
            panic!("a head of two lists scored whole");
        };
        let rows = r.lists().nth(i).expect("the list picked");
        kept[i].contains(&id) || rows[kept[i].len()..].contains(&id)
    };
    for set in LED.iter().chain(&LEFT) {
        let (mut n, mut led, mut lacks, mut alone) = (0u32, 0u32, 0u32, 0u32);
        for context in held_out(set).as_chunks::<CONTEXT>().0.iter().step_by(2) {
            let mut r = opened();
            r.took(&context[..REPLY]);
            for &id in &context[REPLY..] {
                n += 1;
                led += u32::from(r.pick() == Rows::List(0));
                lacks += u32::from(!scored(&r, id));
                alone += u32::from(!shipped.contains(&id));
                r.took(&[id]);
            }
        }
        let share = |x: u32| f64::from(x) / f64::from(n);
        let (led, lacks, alone) = (share(led), share(lacks), share(alone));
        println!("{set:<12} led {led:.3}  lacks {lacks:.4}, the shipped list alone {alone:.4}");
        if LED.contains(set) {
            assert!(led > 0.95, "{set}: {led:.3} of it on the leading list");
        } else {
            assert!(led < 0.15, "{set}: {led:.3} of it on the leading list");
        }
        assert!(lacks < alone + 0.01, "{set}: {lacks:.4} against {alone:.4}");
        if set.starts_with("en-") || set.starts_with("code-") {
            assert!(
                lacks < 0.75 * alone,
                "{set}: the tail leaves {lacks:.4} of {alone:.4}"
            );
        }
    }
}

/// A conversation that changes its language changes its list, out and back: nine times in ten within 64 ids of the
/// change, the window the rule reads, and a reset starts on the leading one. (A Chinese article that opens with a table
/// of Latin names is no change of language yet.)
#[test]
fn a_text_that_changes_language_changes_list() {
    /// The ids of `text` the context takes until the head scores `list`.
    fn until(r: &mut Reach, text: &[u32], list: usize) -> Option<usize> {
        let at = text.iter().position(|&id| {
            r.took(&[id]);
            r.pick() == Rows::List(list)
        });
        at.map(|i| i + 1)
    }
    let led = LED.map(held_out);
    for left in LEFT {
        let b = held_out(left);
        let (mut n, mut out, mut back) = (0, Vec::new(), Vec::new());
        for a in &led {
            for at in (0..a.len().min(b.len()) - 256).step_by(4_096) {
                n += 1;
                let mut r = opened();
                r.took(&a[at..at + 64]);
                assert_eq!(r.pick(), Rows::List(0), "64 ids of {at}");
                let Some(ids) = until(&mut r, &b[at..at + 64], 1) else {
                    continue;
                };
                out.push(ids);
                r.took(&b[at + ids..at + 64]);
                back.extend(until(&mut r, &a[at + 64..at + 160], 0));
                r.took(&b[at + 64..at + 128]);
                r.restart();
                assert_eq!(r.pick(), Rows::List(0), "a reset");
            }
        }
        out.sort_unstable();
        back.sort_unstable();
        let mid = |v: &[usize]| v.get(v.len() / 2).copied();
        println!(
            "{left:<8} of {n}: out {} (half within {:?} ids), back {} (half within {:?})",
            out.len(),
            mid(&out),
            back.len(),
            mid(&back)
        );
        assert!(10 * out.len() >= 9 * n, "{left}: {} of {n} left", out.len());
        assert!(
            10 * back.len() >= 9 * out.len(),
            "{left}: {} of {} came back",
            back.len(),
            out.len()
        );
    }
}
