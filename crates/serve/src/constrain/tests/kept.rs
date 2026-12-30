//! The programs of the last requests' tools ([`Kept`]), and what a program is
//! said to hold.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::{KEPT_BYTES, Kept, program::compiled};
use super::widened::{WATCHED, tools_of};
use super::*;
use crate::cachefile::tests::allocated;

fn ask<'a>(tok: &'a Arc<dyn Tokenizer>, vocab: &'a Arc<Vocab>, format: ToolFormat) -> Ask<'a> {
    Ask {
        tok: &**tok,
        vocab,
        format,
        think: ThinkTags::THINK,
    }
}

/// `n` tools of `args` arguments each, a member of any kind beside them.
fn many(n: usize, args: usize) -> Value {
    (0..n)
        .map(|t| {
            let properties: Map<String, Value> = (0..args)
                .map(|a| {
                    let schema = match a % 4 {
                        0 => json!({"type": "integer"}),
                        1 => json!({"type": "string", "enum": ["fast", "slow"]}),
                        2 => json!({"type": "array", "items": {"type": "string"}}),
                        _ => json!({"type": "string"}),
                    };
                    (format!("argument_{t}_{a}"), schema)
                })
                .collect();
            json!({"type": "function", "function": {"name": format!("tool_{t}"),
                "parameters": {"type": "object", "properties": properties}}})
        })
        .collect()
}

/// The programs a request of `tools` compiles through `kept`.
fn compiles(kept: &Kept, ask: &Ask<'_>, tools: &Value, choice: impl Into<Value>) -> usize {
    let choice: Value = choice.into();
    let body = json!({"tools": tools, "tool_choice": choice});
    let before = compiled();
    let asked = kept.request(body.as_object().expect("a body"), ask);
    assert!(asked.expect("served").constraint.is_some(), "a program");
    compiled() - before
}

/// The tools an earlier request brought are compiled once: a turn with their very
/// bytes takes that program, and one that writes them otherwise, or forces a call,
/// its own. Past the bytes it may keep, the set used longest ago goes, and one
/// that takes more by itself is not kept.
/// Mutants: a request that keeps nothing; a key of the tools' length alone.
#[test]
fn tools_sent_again_are_compiled_once() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let ask = ask(&tok, &vocab, ToolFormat::Hermes);
    let one = tools_of(&json!({"type": "object", "properties":
        {"a": {"type": "integer"}, "b": {"type": "string"}}}));
    let other = tools_of(&json!({"type": "object", "properties":
        {"b": {"type": "string"}, "a": {"type": "integer"}}}));
    assert_eq!(
        one, other,
        "the same tools, their properties in another order"
    );

    let kept = Kept::new(KEPT_BYTES);
    assert!(compiles(&kept, &ask, &one, "auto") > 0);
    assert_eq!(compiles(&kept, &ask, &one, "auto"), 0);
    assert!(compiles(&kept, &ask, &other, "auto") > 0);
    assert_eq!(compiles(&kept, &ask, &one, "auto"), 0);
    let forced = json!({"type": "function", "function": {"name": "f"}});
    assert!(compiles(&kept, &ask, &one, forced.clone()) > 0);
    assert!(compiles(&kept, &ask, &one, forced) > 0);

    let sets: [Value; 3] = [2, 3, 4].map(|args| many(4, args));
    let bytes = |tools: &Value| {
        let kept = Kept::new(KEPT_BYTES);
        compiles(&kept, &ask, tools, "auto");
        kept.bytes()
    };
    let kept = Kept::new(bytes(&sets[1]) + bytes(&sets[2]));
    for set in &sets[..2] {
        assert!(compiles(&kept, &ask, set, "auto") > 0);
    }
    assert_eq!(compiles(&kept, &ask, &sets[0], "auto"), 0, "both are kept");
    assert!(compiles(&kept, &ask, &sets[2], "auto") > 0);
    assert_eq!(compiles(&kept, &ask, &sets[0], "auto"), 0, "used last");
    assert!(
        compiles(&kept, &ask, &sets[1], "auto") > 0,
        "used longest ago"
    );
    let whole = kept.bytes();
    assert!(compiles(&kept, &ask, &many(40, 4), "auto") > 0);
    assert_eq!(
        kept.bytes(),
        whole,
        "a set past the whole bound is not kept"
    );
}

/// A program is charged about what it allocates, in every format: a bound on the
/// one is a bound on the other.
/// Mutant: a program's shared texts charged at each place that writes them, or the
/// members of an object not followed.
#[test]
fn a_program_is_charged_the_bytes_it_holds() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let body = json!({"tools": many(20, 12), "tool_choice": "auto"});
    let body = body.as_object().expect("a body");
    for format in WATCHED {
        let ask = ask(&tok, &vocab, format);
        let make = || {
            super::super::request(body, &ask)
                .expect("served")
                .constraint
        };
        // The strings' automata are read for the first of them.
        drop(make());
        let (c, held) = allocated(make);
        let charged = c.expect("held").bytes();
        assert!(
            charged <= held && held - charged < held / 8,
            "{format:?}: {charged} bytes charged, {held} held"
        );
    }
}

/// A vocabulary that counts the bytes it is asked to encode.
struct Counting(Arc<dyn Tokenizer>, AtomicUsize);

impl Tokenizer for Counting {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.1.fetch_add(text.len(), Ordering::Relaxed);
        self.0.encode(text)
    }
    fn guard<'a>(&self, text: &'a str, mark: &str) -> Cow<'a, str> {
        self.0.guard(text, mark)
    }
    fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
        self.0.encode_marked(text, mark)
    }
    fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids)
    }
    fn piece_bytes(&self, id: u32) -> Cow<'_, [u8]> {
        self.0.piece_bytes(id)
    }
    fn decoder(&self) -> Box<dyn crate::engine::Decoder> {
        self.0.decoder()
    }
    fn bos(&self) -> Option<u32> {
        self.0.bos()
    }
    fn eos(&self) -> u32 {
        self.0.eos()
    }
    fn add_bos(&self) -> bool {
        self.0.add_bos()
    }
    fn n_vocab(&self) -> usize {
        self.0.n_vocab()
    }
    fn is_special(&self, id: u32) -> bool {
        self.0.is_special(id)
    }
}

/// Tools whose text is more than a program may tokenise are refused before any of
/// it is tokenised.
/// Mutant: no count before the compile, which tokenises 16 MiB and throws it away.
#[test]
fn tools_past_the_text_bound_are_refused_before_it_is_tokenised() {
    let name = "n".repeat(1 << 20);
    let properties: Map<String, Value> = (0..17)
        .map(|i| (format!("{name}{i}"), json!({"type": "integer"})))
        .collect();
    let tools = tools_of(&json!({"type": "object", "properties": properties}));
    let body = json!({"tools": tools, "tool_choice": "auto"});
    let counting = Arc::new(Counting(bytes_tok(), AtomicUsize::new(0)));
    let tok: Arc<dyn Tokenizer> = Arc::clone(&counting) as Arc<dyn Tokenizer>;
    let vocab = Arc::new(Vocab::read(&*tok));
    let asked = super::super::request(body.as_object().expect("a body"), &ask(&tok, &vocab, GLM))
        .expect("served");
    assert!(
        asked.constraint.is_none(),
        "the arguments' names are the text"
    );
    let why = asked.unheld.expect("no call is held");
    assert!(why.contains("fixed text is too long"), "{why}");
    let encoded = counting.1.load(Ordering::Relaxed);
    assert!(encoded < 1 << 16, "{encoded} bytes tokenised");
}
