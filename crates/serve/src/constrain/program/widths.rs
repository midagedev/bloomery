//! How wide a walk gets: the places and the open strings [`held`] counts
//! against the heads a walk reaches, the ids that end a string or a number, read
//! for all of them at once, against each id's own walk, and how much of its
//! program a wide walk reads for one token.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde_json::{Value, json};

use super::super::tests::{PieceTok, Pieces, STOP_PIECE, request, spelled_tools};
use super::super::{Ask, Fit, schema};
use super::tests::Rng;
use super::*;
use crate::dsml::{Spelling, ToolFormat};
use crate::glmxml::KvSpelling;
use crate::mock::MockTokenizer;
use crate::qwenxml::Framing;
use crate::reasoning::ThinkTags;

/// An object of `props`, the first `required` of them required.
fn object(props: &[(&str, Value)], required: usize) -> Value {
    let names: Vec<&str> = props[..required].iter().map(|p| p.0).collect();
    let props: serde_json::Map<String, Value> = props
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    json!({"type": "object", "properties": props, "required": names})
}

/// `schema`'s parts in JSON.
fn parts_of(schema: &Value) -> Vec<Part> {
    schema::value(schema, Style::Json, "schema", Fit::Exact).expect("a schema of the subset")
}

/// `schema` compiled in JSON over `tok`.
fn constraint(schema: &Value, tok: &dyn Tokenizer, vocab: &Arc<Vocab>) -> Constraint {
    let prog = compile(&parts_of(schema), &Env::new(tok, vocab)).expect("a program");
    Constraint::new(prog, Vec::new(), Vec::new(), Arc::clone(vocab))
}

/// Walks `c` over rows drawn from `rng` to its end or for `steps` tokens;
/// `look` reads the walk before each pick, its end ids read.
fn drive(c: &Constraint, rng: &mut Rng, steps: usize, mut look: impl FnMut(&Walk)) {
    let mut walk = Walk::new(c, false);
    for _ in 0..steps {
        if walk.spent() {
            return;
        }
        walk.prime();
        look(&walk);
        let row: Vec<f32> = (0..walk.vocab.n_vocab())
            .map(|_| rng.below(1000) as f32)
            .collect();
        walk.choose(&row).expect("the walk goes on");
    }
}

/// Whether `h` stands inside a free string or a number.
fn is_open(h: &Head) -> bool {
    h.forced.is_empty() && matches!(h.ctx, Ctx::Free { .. } | Ctx::Num { .. })
}

/// The places and the open strings [`Widths`] counts for a schema are the most
/// a walk of its program reaches. Mutants: a fork that adds its options'
/// widths whether or not they begin alike counts the tagged union's strings
/// together, and one that never adds them misses the options that do. One that
/// takes a text for a place counts an enum beside a number by its options, and
/// one that takes an option for a place misses those that fork at their start.
#[test]
fn a_programs_width_is_the_most_places_its_walk_reaches() {
    let (int, text) = (json!({"type": "integer"}), json!({"type": "string"}));
    let x = json!({"const": "x"});
    let cases = [
        // Each optional property in turn and the close stand side by side.
        (
            object(
                &[
                    ("r", x.clone()),
                    ("a", int.clone()),
                    ("b", int.clone()),
                    ("c", int.clone()),
                ],
                1,
            ),
            (4, 1),
        ),
        (
            object(
                &[("a", int.clone()), ("b", int.clone()), ("c", int.clone())],
                0,
            ),
            (4, 1),
        ),
        (
            object(&[("a", int.clone()), ("b", text.clone())], 2),
            (1, 1),
        ),
        // Strings that begin alike are open together.
        (
            json!({"anyOf": [text, {"type": "string", "maxLength": 2},
                             {"type": "string", "maxLength": 5}]}),
            (3, 3),
        ),
        (
            json!({"anyOf": [
                object(&[("s", text.clone()), ("a", x.clone())], 2),
                object(&[("s", text.clone()), ("b", x.clone())], 2),
                object(&[("s", text.clone()), ("c", x)], 2)]}),
            (3, 3),
        ),
        // Those a constant or a choice tells apart are not.
        (
            json!({"anyOf": [
                object(&[("k", json!({"const": "a"})), ("s", text.clone())], 2),
                object(&[("k", json!({"const": "b"})), ("s", text.clone())], 2),
                object(&[("k", json!({"enum": ["c", "d"]})), ("s", text.clone())], 2)]}),
            (3, 1),
        ),
        (
            json!({"anyOf": [{"anyOf": [text, {"type": "null"}]}, int]}),
            (3, 1),
        ),
        // A fork inside a fork stands at all of its own options.
        (
            json!({"anyOf": [{"anyOf": [{"anyOf": [int, {"type": "null"}]},
                {"type": "null"}]}, {"type": "null"}]}),
            (4, 1),
        ),
        // An enum is one place, whatever it lists.
        (
            object(
                &[(
                    "k",
                    json!({"anyOf": [int, {"enum": (100..120).collect::<Vec<_>>()}]}),
                )],
                1,
            ),
            (2, 1),
        ),
        // The text before a fork is folded into each of its options: a tag
        // beside a choice is a place an option, before the tags part.
        (
            json!({"anyOf": (0..3)
                .map(|i| object(
                    &[
                        ("k", json!({"const": format!("t{i}")})),
                        ("v", json!({"anyOf": [{"const": "a"}, {"const": "b"}, {"const": "c"}]})),
                    ],
                    2,
                ))
                .collect::<Vec<_>>()}),
            (9, 0),
        ),
        // Beside optional properties it is two, the first one's and its own.
        (
            json!({"anyOf": (0..3)
                .map(|i| object(
                    &[
                        ("k", json!({"const": format!("t{i}")})),
                        ("a", int.clone()),
                        ("b", int.clone()),
                        ("c", int.clone()),
                        ("d", int.clone()),
                    ],
                    1,
                ))
                .collect::<Vec<_>>()}),
            (6, 1),
        ),
        // The empty array and the first item; the close and the next item.
        (json!({"type": "array", "items": text}), (2, 1)),
        (
            json!({"type": "array", "items": {"anyOf": [
                {"const": 1}, {"const": 2}, {"const": 3}]}}),
            (4, 0),
        ),
    ];
    let tok = MockTokenizer;
    let vocab = Arc::new(Vocab::read(&tok));
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for (schema, want) in cases {
        let Width { places, open, .. } = Widths::default().of(&parts_of(&schema));
        assert_eq!((places, open), want, "{schema}");
        let c = constraint(&schema, &tok, &vocab);
        let mut most = (0, 0);
        for _ in 0..20 {
            drive(&c, &mut rng, 60, |walk| {
                most.0 = most.0.max(walk.heads.len());
                most.1 = most.1.max(walk.heads.iter().filter(|h| is_open(h)).count());
            });
        }
        assert_eq!(most, want, "a walk of {schema}");
    }
}

/// Any JSON value counts as the places it may start at and the most a walk of it
/// reaches, and what holds one counts no fewer than its walk reaches. Mutants:
/// [`Width::RULE`]'s starts, or its places, one fewer.
#[test]
fn any_value_is_as_wide_as_its_walk() {
    let tok = MockTokenizer;
    let vocab = Arc::new(Vocab::read(&tok));
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let style = Style::Json;
    let text = |t: &str| Part::Text(t.to_owned());
    let after = After::Opening;
    let rule = vec![text("["), Part::Rule { after, style }, text("]")];
    let mut walked = |parts: &[Part]| {
        let env = Env::new(&tok, &vocab);
        let prog = compile(parts, &env).expect("a program");
        let rules = env.rules().expect("its rules");
        let c = Constraint::new(prog, rules, Vec::new(), Arc::clone(&vocab));
        let mut start = 0;
        let mut most = (0, 0);
        for _ in 0..200 {
            let mut at = 0;
            drive(&c, &mut rng, 60, |walk| {
                at += 1;
                if at == 2 {
                    start = start.max(walk.heads.len());
                }
                most.0 = most.0.max(walk.heads.len());
                most.1 = most.1.max(walk.heads.iter().filter(|h| is_open(h)).count());
            });
        }
        (start, most)
    };
    let (start, most) = walked(&rule);
    assert_eq!(start, Width::RULE.start, "past the bracket");
    assert_eq!(most, (Width::RULE.places, Width::RULE.open));
    for parts in [
        rule,
        vec![any_value(style)],
        vec![any_object(style)],
        vec![any_array(style)],
    ] {
        let Width { places, open, .. } = Widths::default().of(&parts);
        let (_, most) = walked(&parts);
        assert!(
            most.0 <= places && most.1 <= open,
            "{most:?} past {places} and {open}: {parts:?}"
        );
    }
}

/// `schema`'s parts in JSON as a watched call holds it.
fn watched_parts(schema: &Value) -> Vec<Part> {
    let noted = schema::Widened::default();
    schema::value(schema, Style::Json, "schema", Fit::Widened(&noted)).expect("a watched schema")
}

/// The same of a watched call's program: no walk stands in more places than are
/// counted, or in more open strings; an object is as wide as its members and its
/// end, not as the orders they come in or the objects beside it. Mutants: a
/// member counted beside all that may follow it is past what is pinned here, and
/// the object's end not counted is under what its walk reaches.
#[test]
fn a_watched_programs_width_holds_its_walk() {
    let (int, text) = (json!({"type": "integer"}), json!({"type": "string"}));
    let closed = |props: &[(&str, Value)], required| {
        let mut o = object(props, required);
        o["additionalProperties"] = json!(false);
        o
    };
    let four = [
        ("a", int.clone()),
        ("b", text.clone()),
        ("c", int.clone()),
        ("d", json!({"enum": ["x", "xy", "z"]})),
    ];
    let inner = closed(&four, 1);
    // What is counted, and what the walks below reach: whitespace may stand
    // before a member, so the object's end is a place beside its members' only
    // where one token ends a value and the next begins there.
    let cases = [
        (closed(&four, 1), (5, 1), (4, 1)),
        (object(&four, 1), (7, 1), (5, 1)),
        (
            closed(&[("in", inner.clone()), ("also", inner.clone())], 0),
            (5, 1),
            (4, 1),
        ),
        (json!({"type": "array", "items": inner}), (5, 1), (4, 1)),
        (json!({"type": "array"}), (8, 1), (1, 1)),
        (json!({}), (7, 1), (7, 1)),
        (
            json!({"anyOf": [closed(&four, 1), closed(&four, 1)]}),
            (10, 2),
            (8, 2),
        ),
        (
            json!({"anyOf": [text, {"type": "string", "maxLength": 5}, int]}),
            (3, 2),
            (3, 2),
        ),
    ];
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let toks: [Arc<dyn Tokenizer>; 2] = [
        Arc::new(MockTokenizer),
        Arc::new(Pieces(Arc::new(PieceTok(&[
            "{\"", "\": ", "\", \"", ", \"", "\"}", STOP_PIECE,
        ])))),
    ];
    for tok in toks {
        let vocab = Arc::new(Vocab::read(&*tok));
        for (schema, want, reached) in &cases {
            let parts = watched_parts(schema);
            assert_eq!(width(&parts, true), *want, "{schema}");
            let env = Env::watched(&*tok, &vocab);
            let prog = compile(&parts, &env).expect("a program");
            let rules = env.rules().expect("its rules");
            let mut c = Constraint::new(prog, rules, Vec::new(), Arc::clone(&vocab));
            c.by_text = true;
            let mut most = (0, 0);
            for _ in 0..40 {
                drive(&c, &mut rng, 60, |walk| {
                    most.0 = most.0.max(walk.heads.len());
                    most.1 = most.1.max(walk.heads.iter().filter(|h| is_open(h)).count());
                });
            }
            assert_eq!(most, *reached, "a walk of {schema}");
            assert!(most.0 <= want.0 && most.1 <= want.1, "{schema}");
        }
    }
}

/// The reference of [`Walk::takers`]: the ids that end the string or number `h`
/// stands in, by one [`Walk::eat`] an id. `None` where `h` stands elsewhere.
fn ended(walk: &Walk, h: &Head) -> Option<Vec<u32>> {
    if !is_open(h) {
        return None;
    }
    let raw = match &h.ctx {
        Ctx::Free {
            prog, step, state, ..
        } => match &free_of(prog, *step).body {
            Body::Raw { tags, .. } => Some(tags.tokens(*state, &walk.vocab).1),
            Body::Json(_) => None,
        },
        _ => None,
    };
    let ids: Vec<(u32, usize)> = match raw {
        Some(ids) => ids.to_vec(),
        None => (0..=u8::MAX)
            .flat_map(|b| walk.vocab.starting_with(b))
            .filter(|&id| !walk.stops().contains(id))
            .map(|&id| (id, 0))
            .collect(),
    };
    let after = h.after();
    let mut found: Vec<u32> = ids
        .into_iter()
        .filter(|&(id, at)| {
            let mut out = Heads::default();
            walk.eat(after.clone(), &walk.vocab.bytes(id)[at..], id, &mut out);
            !out.is_empty()
        })
        .map(|(id, _)| id)
        .collect();
    found.sort_unstable();
    Some(found)
}

/// The ids each open head of `walk` ends with are the reference's, the places
/// after them read once for all; how many of them end in more than one byte.
fn same_ends(walk: &Walk) -> usize {
    let mut long = 0;
    let mut past = Past::default();
    for h in &walk.heads {
        let Some(want) = ended(walk, h) else {
            continue;
        };
        let got = match &h.ctx {
            Ctx::Free {
                prog, step, state, ..
            } => match &free_of(prog, *step).body {
                Body::Raw { tags, .. } => walk.raw_ends(h, tags, *state, &mut past),
                Body::Json(_) => walk.ends_of(h, &mut past),
            },
            _ => walk.ends_of(h, &mut past),
        };
        assert_eq!(got[..], want[..], "the ids that end {:?}", h.ctx);
        long += want
            .iter()
            .filter(|&&id| walk.vocab.piece(id).len() > 1)
            .count();
    }
    long
}

/// A random vocabulary of pieces over what JSON writes between its strings, so
/// a token ends a string and goes on through a comma, a key or a close.
fn json_pieces(rng: &mut Rng) -> Arc<dyn Tokenizer> {
    const LETTERS: [&str; 12] = [
        "\"", "\"", ", ", ",", " ", ": ", "a", "b", "}", "]", "1", "é",
    ];
    let mut pieces: Vec<String> = (0..80 + rng.below(80))
        .map(|_| {
            let n = 1 + rng.below(6);
            rng.text(&LETTERS, n)
        })
        .collect();
    pieces.extend(["\", \"", "\"}", "\"]", "\"]]", ", \"", STOP_PIECE].map(str::to_owned));
    let pieces: Vec<&'static str> = pieces
        .into_iter()
        .map(|p| &*Box::leak(p.into_boxed_str()))
        .collect();
    Arc::new(Pieces(Arc::new(PieceTok(Box::leak(
        pieces.into_boxed_slice(),
    )))))
}

/// The ids that end a string or a number, read by one walk of the places after
/// it, are those each id's own walk takes: in JSON over random vocabularies
/// whose tokens run through several forced texts, and in a raw value over the
/// vocabulary its tags are spelled in. Mutants: a walk that keeps the ids a
/// forced text spends whole, that forgets the byte an id goes on from, or that
/// leaves its ids unsorted differs from the reference.
#[test]
fn the_ids_that_end_a_string_are_those_each_ones_own_walk_takes() {
    let (int, text) = (json!({"type": "integer"}), json!({"type": "string"}));
    let schemas = [
        object(&[("a", text.clone()), ("b", text.clone())], 2),
        object(
            &[
                ("a", text.clone()),
                ("b", int.clone()),
                ("ab", text.clone()),
                ("ba", json!({"type": "null"})),
            ],
            1,
        ),
        object(
            &[("a", int.clone()), ("b", text.clone()), ("1", int.clone())],
            0,
        ),
        json!({"type": "array", "items": {"anyOf": [text, int, {"type": "array", "items": text}]}}),
        json!({"type": "array", "items": object(&[("a", int), ("b", text)], 1)}),
    ];
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let mut long = 0;
    for _ in 0..6 {
        let tok = json_pieces(&mut rng);
        let vocab = Arc::new(Vocab::read(&*tok));
        for schema in &schemas {
            let c = constraint(schema, &*tok, &vocab);
            for _ in 0..4 {
                drive(&c, &mut rng, 40, |walk| long += same_ends(walk));
            }
        }
    }
    assert!(long > 500, "tokens that end a string and go on: {long}");
    let tok = spelled_tools().0;
    let vocab = Arc::new(Vocab::read(&*tok));
    let body = json!({"tool_choice": "required", "tools": [{"type": "function", "function":
        {"name": "f", "parameters": object(
            &[("a", json!({"type": "string"})), ("b", json!({"type": "string"})),
              ("c", json!({"type": "integer"}))], 1)}}]});
    for format in [
        ToolFormat::QwenXml(Framing::Lines),
        ToolFormat::KvMarkup(KvSpelling::Glm),
    ] {
        let ask = Ask {
            tok: &*tok,
            vocab: &vocab,
            format,
            think: ThinkTags::THINK,
        };
        let c = request(body.as_object().expect("a body"), &ask)
            .expect("served")
            .expect("a forced call");
        let mut open = 0;
        for _ in 0..4 {
            drive(&c, &mut rng, 120, |walk| {
                same_ends(walk);
                open += walk.heads.iter().filter(|h| is_open(h)).count();
            });
        }
        assert!(open > 0, "{format:?}: a walk inside a raw value");
    }
}

/// Strings that are open together read the vocabulary once: a string takes no
/// id one before it in the same state, with as much room, does not, so the
/// heads allow the same ids, the same one first. Mutants: a string never
/// covered reads the vocabulary each, and one covered whatever its room loses
/// the ids the longer string alone takes.
#[test]
fn strings_open_together_read_the_vocabulary_once() {
    let limited = |n: usize| json!({"type": "string", "maxLength": n});
    let alike = json!({"anyOf": vec![json!({"type": "string"}); 40]});
    // The longer string stands after the shorter.
    let growing = json!({"anyOf": [limited(2), limited(4), limited(4), limited(9)]});
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    for (schema, most) in [(alike, 1), (growing, 3)] {
        let mut seen = 0;
        for _ in 0..4 {
            let tok = json_pieces(&mut rng);
            let vocab = Arc::new(Vocab::read(&*tok));
            let c = constraint(&schema, &*tok, &vocab);
            drive(&c, &mut rng, 30, |walk| {
                let n = vocab.n_vocab();
                let each: Vec<u32> = walk.heads.iter().flat_map(|h| walk.allowed(h, n)).collect();
                let once: Vec<u32> = walk.choices(n).collect();
                assert_eq!(once.first(), each.first(), "{schema}");
                assert_eq!(
                    once.iter().collect::<BTreeSet<_>>(),
                    each.iter().collect::<BTreeSet<_>>(),
                    "{schema}"
                );
                let reads = (0..walk.heads.len())
                    .filter(|&i| json_at(&walk.heads[i]).is_some() && !walk.covered(i))
                    .count();
                assert!(reads <= most, "{reads} reads of the vocabulary: {schema}");
                seen = seen.max(reads);
            });
        }
        assert_eq!(seen, most, "{schema}");
    }
}

/// Where `h`'s forced ids stand in the text of the step before its place, by
/// their own pieces: the reference of [`Walk::forced_text`].
fn spelt_from(walk: &Walk, h: &Head) -> Option<usize> {
    let frame = h.frames.last()?;
    let Step::Forced(f) = &frame.prog.steps[frame.at.checked_sub(1)?] else {
        return None;
    };
    let mut at = f.text.len();
    for &id in h.forced.ids().iter().rev() {
        let piece = walk.vocab.piece(id).as_bytes();
        at = at.checked_sub(piece.len())?;
        if !f.text.as_bytes()[at..].starts_with(piece) {
            return None;
        }
    }
    f.text.is_char_boundary(at).then_some(at)
}

/// A head knows where its forced ids stand in their text without reading them,
/// from any of them on: over random vocabularies, some of whose ids are half a
/// character. Mutant: ids taken with no count of their bytes.
#[test]
fn a_head_knows_where_its_forced_ids_stand() {
    let (int, text) = (json!({"type": "integer"}), json!({"type": "string"}));
    let schema = object(
        &[
            ("éa", int.clone()),
            ("a", text.clone()),
            ("bé", text),
            ("ab", int),
        ],
        1,
    );
    let mut rng = Rng(0x8EBC_6AF0_9C88_C6E3);
    let (mut some, mut none) = (0, 0);
    // The bytes alone, then pieces.
    let mut toks: Vec<Arc<dyn Tokenizer>> = vec![Arc::new(Pieces(Arc::new(PieceTok(&[]))))];
    toks.extend((0..6).map(|_| json_pieces(&mut rng)));
    for tok in toks {
        let vocab = Arc::new(Vocab::read(&*tok));
        let c = constraint(&schema, &*tok, &vocab);
        for _ in 0..6 {
            drive(&c, &mut rng, 60, |walk| {
                for h in walk.heads.iter().filter(|h| !h.forced.is_empty()) {
                    let want = spelt_from(walk, h);
                    let got = walk.forced_text(h).map(|(_, at)| at);
                    assert_eq!(got, want, "{:?}", h.forced);
                    some += usize::from(want.is_some());
                    none += usize::from(want.is_none());
                }
            });
        }
    }
    assert!(
        some > 100 && none > 0,
        "{some} that stand, {none} that do not"
    );
}

/// The walk of `c` at its program's start, a watched call's past its opener,
/// and the heads it compared to get there.
fn started(c: &Constraint) -> (Walk, usize) {
    let mut walk = Walk::new(c, false);
    if let Some(o) = &c.waiting_for_call {
        walk.open(o);
    }
    COMPARED.with(|n| n.set(0));
    walk.settle();
    (walk, COMPARED.with(Cell::get))
}

/// A wide walk's heads are told apart by where they stand, not each against all
/// the others, and one that stands where another does is dropped however many
/// there are. Mutants: every head compared with every other, and none past the
/// first few.
#[test]
fn heads_are_compared_where_they_stand_alone() {
    let tok = MockTokenizer;
    let vocab = Arc::new(Vocab::read(&tok));
    let consts: Vec<Value> = (0..1000)
        .map(|i| json!({"const": format!("v{i:03}")}))
        .collect();
    let c = constraint(&json!({"anyOf": consts}), &tok, &vocab);
    let (mut walk, compared) = started(&c);
    assert_eq!(walk.heads.len(), 1000);
    assert!(compared <= 1000, "{compared} at the start");
    COMPARED.with(|n| n.set(0));
    walk.choose(&[])
        .expect("the quote every option begins with");
    assert_eq!(walk.heads.len(), 1000);
    let compared = COMPARED.with(Cell::get);
    assert!(compared <= 1000, "{compared} at a token");
    let mut twice = Heads::default();
    for h in walk.heads.iter().chain(&walk.heads) {
        twice.push(h.clone());
    }
    assert_eq!(twice.heads.len(), 1000);
    assert!(twice.heads.iter().zip(&walk.heads).all(|(a, b)| a.same(b)));
}

/// The strings that are open together read the places after them once, not once
/// each. Mutants: what follows a text, or the bytes it begins with, read again
/// for each string.
#[test]
fn strings_open_together_read_the_places_after_them_once() {
    let strings: Vec<Value> = (1..=64)
        .map(|n| json!({"type": "string", "maxLength": n}))
        .collect();
    let names: Vec<String> = (0..256).map(|i| format!("p{i}")).collect();
    let mut props = vec![("s", json!({"anyOf": strings}))];
    props.extend(
        names
            .iter()
            .map(|n| (n.as_str(), json!({"type": "integer"}))),
    );
    let tok = Pieces(Arc::new(PieceTok(&["\",", "\", \"", "\"}", STOP_PIECE])));
    let vocab = Arc::new(Vocab::read(&tok));
    let c = constraint(&object(&props, 1), &tok, &vocab);
    let (mut walk, _) = started(&c);
    while !walk.heads.iter().all(is_open) {
        let mut row = vec![0.0f32; vocab.n_vocab()];
        let id = walk.heads[0].fixed().expect("the text before the strings");
        row[id as usize] = 1.0;
        walk.choose(&row).expect("the walk goes on");
        walk.settle();
    }
    assert_eq!(walk.heads.len(), 64);
    ENTERED.with(|n| n.set(0));
    walk.prime();
    let entered = ENTERED.with(Cell::get);
    // Each string's own close, and twice the 256 forks and their options.
    assert!(entered <= 64 * 8 + 256 * 8, "{entered} places entered");
    let ends = |h: &Head| match &h.ctx {
        Ctx::Free { ends: Some(e), .. } => e.len(),
        _ => 0,
    };
    // The quote, `",`, `", "` and `"}`.
    assert!(walk.heads.iter().all(|h| ends(h) == 4));
}

/// A plain list of 120 tools of ten optional parameters each keeps its watch in
/// every format that watches for a call, those that write a group of calls among
/// them, over a vocabulary whose longest piece is as long as a served one's. The
/// walk stands at one place a tool where their names part and compares none
/// twice. Mutant: a member counted beside all that follow it is past the places.
#[test]
fn a_plain_list_of_tools_keeps_its_watch() {
    let pieces: Vec<&'static str> = vec![&*Box::leak(" ".repeat(128).into_boxed_str()), STOP_PIECE];
    let tok = Pieces(Arc::new(PieceTok(Box::leak(pieces.into_boxed_slice()))));
    let vocab = Arc::new(Vocab::read(&tok));
    assert_eq!(vocab.longest_piece(), 128);
    let names: Vec<String> = (0..10).map(|i| format!("some_param_{i}")).collect();
    let props: Vec<(&str, Value)> = names
        .iter()
        .map(|n| (n.as_str(), json!({"type": "string"})))
        .collect();
    let tools: Vec<Value> = (0..120)
        .map(|i| {
            json!({"type": "function", "function": {
                "name": format!("mcp__server__do_thing_{i:03}"),
                "parameters": object(&props, 0)}})
        })
        .collect();
    let body = json!({"tool_choice": "auto", "tools": tools});
    for format in [
        ToolFormat::Hermes,
        ToolFormat::Mistral,
        ToolFormat::QwenXml(Framing::Lines),
        ToolFormat::KvMarkup(KvSpelling::Glm),
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::ErnieXml,
        ToolFormat::KvMarkup(KvSpelling::Hy4),
    ] {
        let ask = Ask {
            tok: &tok,
            vocab: &vocab,
            format,
            think: ThinkTags::THINK,
        };
        let c = request(body.as_object().expect("a body"), &ask)
            .expect("served")
            .unwrap_or_else(|| panic!("{format:?}: the list lost its watch"));
        let (mut walk, _) = started(&c);
        while walk.heads.len() == 1 {
            let mut row = vec![0.0f32; vocab.n_vocab()];
            let id = walk.heads[0].fixed().expect("the text before the names");
            row[id as usize] = 1.0;
            walk.choose(&row).expect("the walk goes on");
            COMPARED.with(|n| n.set(0));
            walk.settle();
        }
        assert_eq!(walk.heads.len(), 120, "{format:?}");
        let compared = COMPARED.with(Cell::get);
        assert!(compared <= 120, "{format:?}: {compared} compared");
    }
}
