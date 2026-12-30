//! A pick from a row's best ids against the pick from the whole row: the ids a
//! place takes one at a time ([`Walk::admits`]) against the ones it lists
//! ([`Walk::allowed`]), and the walks both picks make, over random programs,
//! vocabularies and rows, for a greedy request and each sampler chain.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::{Value, json};

use super::super::tests::widened::WATCHED;
use super::super::tests::{PieceTok, Pieces, STOP_PIECE, request};
use super::super::{Ask, Fit, schema};
use super::tests::Rng;
use super::*;
use crate::dsml::{Spelling, ToolFormat};
use crate::engine::{HELD_BEST, SamplingParams};
use crate::glmxml::KvSpelling;
use crate::qwenxml::{CALL_CLOSE, CALL_OPEN, Framing};
use crate::reasoning::ThinkTags;

/// A random vocabulary of pieces over what JSON and the call formats write, so a
/// token runs through several forced texts, joins a string's start or ends one,
/// with the calls' special tokens.
fn pieces(rng: &mut Rng) -> Arc<dyn Tokenizer> {
    const LETTERS: [&str; 16] = [
        "\"", "\"", ", ", ",", " ", ": ", "a", "b", "}", "]", "1", "é", "=", ">", "\n", "</",
    ];
    let mut all: Vec<String> = [CALL_OPEN, CALL_CLOSE, "\", \"", "\"}", "\"]", STOP_PIECE]
        .map(str::to_owned)
        .to_vec();
    all.extend(["=a", "</parameter>", "<parameter", "ab", "true", ".5"].map(str::to_owned));
    all.extend((0..60 + rng.below(80)).map(|_| {
        let n = 1 + rng.below(5);
        rng.text(&LETTERS, n)
    }));
    let all: Vec<&'static str> = all
        .into_iter()
        .map(|p| &*Box::leak(p.into_boxed_str()))
        .collect();
    Arc::new(Pieces(Arc::new(PieceTok(Box::leak(
        all.into_boxed_slice(),
    )))))
}

/// The programs a request may ask for, over `tok`: schemas in JSON, and in each
/// call format a forced call and a watched one, whose walk stands past its opener.
fn walks(tok: &Arc<dyn Tokenizer>) -> Vec<(String, Walk)> {
    let vocab = Arc::new(Vocab::read(&**tok));
    let (int, text) = (json!({"type": "integer"}), json!({"type": "string"}));
    let object = |required: usize| {
        let props = json!({
            "a": text, "ab": {"type": "string", "maxLength": 3}, "b": int,
            "c": {"enum": ["a", "ab", "b"]}, "d": {"type": "boolean"},
            "e": {"type": "array", "items": {"type": "number"}}});
        let names: Vec<&String> = props.as_object().expect("an object").keys().collect();
        let required = names[..required].to_vec();
        json!({"type": "object", "properties": props, "required": required,
            "additionalProperties": false})
    };
    let schemas = [
        object(2),
        object(6),
        json!({"type": "array", "items": {"anyOf": [text, int, {"type": "null"}]}}),
        json!({"anyOf": [{"type": "string", "maxLength": 2}, text, object(0)]}),
    ];
    let mut walks = Vec::new();
    for schema in &schemas {
        let parts = schema::value(schema, Style::Json, "schema", Fit::Exact).expect("the subset");
        let prog = compile(&parts, &Env::new(&**tok, &vocab)).expect("a program");
        let c = Constraint::new(prog, Vec::new(), Vec::new(), Arc::clone(&vocab));
        walks.push((schema.to_string(), Walk::new(&c, false)));
    }
    for format in [
        ToolFormat::Hermes,
        ToolFormat::QwenXml(Framing::Lines),
        ToolFormat::KvMarkup(KvSpelling::Glm),
        ToolFormat::Dsml(Spelling::Joined),
    ] {
        for choice in ["required", "auto"] {
            // The second takes arguments of any other name too.
            let tools: Vec<Value> = [("a", 3, false), ("ab", 1, true)]
                .map(|(name, required, others)| {
                    let mut parameters = object(required);
                    parameters["additionalProperties"] = json!(others);
                    json!({"type": "function", "function":
                        {"name": name, "parameters": parameters}})
                })
                .to_vec();
            let body = json!({"tool_choice": choice, "tools": tools});
            let ask = Ask {
                tok: &**tok,
                vocab: &vocab,
                format,
                think: ThinkTags::THINK,
            };
            let c = request(body.as_object().expect("a body"), &ask)
                .expect("served")
                .expect("a held call");
            let mut walk = Walk::new(&c, false);
            if choice == "auto" {
                let opener = match format {
                    ToolFormat::KvMarkup(_) | ToolFormat::Hermes | ToolFormat::QwenXml(_) => {
                        CALL_OPEN
                    }
                    _ => "<｜DSML｜tool_calls>",
                };
                for id in tok.encode(opener) {
                    let text = tok.decode(&[id]);
                    walk.saw(id, &text).expect("the opener is taken");
                }
            }
            walks.push((format!("{format:?} {choice}"), walk));
        }
    }
    walks
}

/// The formats whose calls a vocabulary cut out of them is read in: each that has
/// tags of special tokens, and JSON's.
fn formats() -> Vec<ToolFormat> {
    let mut all = WATCHED.to_vec();
    all.push(ToolFormat::MuseSpark);
    all
}

/// The walks to pick with: [`walks`] over random pieces, and those inside calls of
/// `formats` over tokens that cut the calls' texts and characters
/// ([`spelt::inside`]).
fn starts(rng: &mut Rng, formats: &[ToolFormat]) -> Vec<(Arc<dyn Tokenizer>, String, Walk)> {
    let tok = pieces(rng);
    let mut all: Vec<_> = walks(&tok)
        .into_iter()
        .map(|(what, walk)| (Arc::clone(&tok), what, walk))
        .collect();
    for format in formats {
        let (tok, walks) = spelt::inside(rng, *format);
        let what = |walk: &Walk| match walk.by_text {
            true => format!("{format:?} auto, cut"),
            false => format!("{format:?} required, cut"),
        };
        all.extend((walks.into_iter()).map(|walk| (Arc::clone(&tok), what(&walk), walk)));
    }
    all
}

/// A row over `vocab` in one of several shapes: flat or peaked, with many equal
/// logits, zeros of both signs, or one id far above the rest; the ids that end a
/// text raised in half of them, so walks get past their strings.
pub(super) fn a_row(rng: &mut Rng, vocab: &Vocab) -> Vec<f32> {
    let n = vocab.n_vocab();
    let shape = rng.below(6);
    let ends = rng.below(2) == 0;
    let mut row: Vec<f32> = (0..n)
        .map(|_| match shape {
            0 => rng.below(1000) as f32 * 0.002,
            1 => rng.below(1000) as f32 * 0.02,
            2 => rng.below(1000) as f32 * 0.2 - 100.0,
            3 => rng.below(5) as f32,
            4 => [0.0, -0.0, -1.0][rng.below(3)],
            _ => rng.below(1000) as f32 * 0.01,
        })
        .collect();
    if ends {
        for (id, l) in (0..).zip(&mut row) {
            if vocab.piece(id).starts_with(['"', '<', '}', ',']) {
                *l += 3.0;
            }
        }
    }
    if shape == 5 {
        row[rng.below(n)] = 25.0;
    }
    row
}

/// Where a head stands, for the count of the places the walks reached.
fn place(walk: &Walk, h: &Head) -> &'static str {
    if h.forced.first().is_some() {
        return if walk.by_text {
            "a text in any spelling"
        } else {
            "a text or its join"
        };
    }
    match &h.ctx {
        Ctx::Done => "the stop",
        Ctx::Space { .. } => "whitespace",
        Ctx::Word { .. } => "a word",
        Ctx::Trie { .. } => "a choice",
        Ctx::Free { prog, step, .. } => match &free_of(prog, *step).body {
            _ if free_of(prog, *step).names.is_some() => "a name of the model's own",
            Body::Json(_) => "a string",
            Body::Raw { .. } if free_of(prog, *step).max.is_some() => "a counted raw value",
            Body::Raw { .. } => "a raw value",
        },
        Ctx::Num { .. } => "a number",
        Ctx::Text { .. } => "a text cut by the model",
        Ctx::Idle => "between steps",
    }
}

/// Wherever a walk picks, an id is admitted when it is asked alone exactly when it
/// is among the ids the place lists: over random programs and vocabularies, every
/// id at every place.
/// Mutants, each in [`Walk::admits`]: a string that has no room asked for its
/// tokens still; the ends of a string that is no name of its object's admitted; a
/// raw value's characters not counted; a number's end admitted after a sign; an id
/// that spells part of a special token's text admitted as text; a text's ids asked
/// for by their decode and not by their bytes.
#[test]
fn an_id_is_admitted_where_it_is_listed() {
    let mut rng = Rng(0x9E6D_1B2C_44F1_0A37);
    let mut reached: BTreeMap<&str, usize> = BTreeMap::new();
    for _ in 0..4 {
        for (tok, what, start) in starts(&mut rng, &formats()) {
            let vocab = Vocab::read(&*tok);
            for _ in 0..3 {
                let mut walk = start.clone();
                for _ in 0..70 {
                    if walk.in_free_text() {
                        break;
                    }
                    walk.prime();
                    for h in &walk.heads {
                        let listed: BTreeSet<u32> = walk.allowed(h, vocab.n_vocab()).collect();
                        let admits = walk.admits(h);
                        let asked: BTreeSet<u32> = (0..vocab.n_vocab() as u32)
                            .filter(|&id| admits(id))
                            .collect();
                        assert_eq!(asked, listed, "{what}: at {:?} {:?}", h.forced.ids(), h.ctx);
                        *reached.entry(place(&walk, h)).or_default() += 1;
                    }
                    let spent = walk.spent();
                    walk.choose(&a_row(&mut rng, &vocab)).expect("a pick");
                    if spent {
                        break;
                    }
                }
            }
        }
    }
    for at in [
        "a text in any spelling",
        "a text cut by the model",
        "a text or its join",
        "the stop",
        "whitespace",
        "a word",
        "a choice",
        "a string",
        "a name of the model's own",
        "a counted raw value",
        "a raw value",
        "a number",
    ] {
        assert!(
            reached.get(at).is_some_and(|&n| n >= 10),
            "{at}: {reached:?}"
        );
    }
}

/// The sampler chains a request may ask for: whether the best of a row can decide
/// a pick of one is the sampler's to say.
fn chains() -> Vec<(&'static str, Option<SamplingParams>)> {
    let p = SamplingParams {
        seed: 11,
        ..SamplingParams::default()
    };
    let with = |change: &dyn Fn(&mut SamplingParams)| {
        let mut p = p.clone();
        change(&mut p);
        Some(p)
    };
    vec![
        ("greedy", None),
        ("default", Some(p.clone())),
        ("cool", with(&|p| p.temperature = 0.3)),
        ("top_k 1", with(&|p| p.top_k = 1)),
        (
            "top_k 5",
            with(&|p| (p.top_k, p.top_p, p.min_p) = (5, 1.0, 0.0)),
        ),
        (
            "top_k 60",
            with(&|p| (p.top_k, p.top_p, p.min_p) = (60, 1.0, 0.0)),
        ),
        (
            "top_p",
            with(&|p| (p.top_k, p.top_p, p.min_p) = (0, 0.6, 0.0)),
        ),
        (
            "min_p",
            with(&|p| (p.top_k, p.top_p, p.min_p) = (0, 1.0, 0.2)),
        ),
        (
            "no cut",
            with(&|p| (p.top_k, p.top_p, p.min_p) = (0, 1.0, 0.0)),
        ),
        (
            "penalized",
            with(&|p| {
                (p.repeat_penalty, p.presence_penalty, p.repeat_last_n) = (1.2, 0.4, 12);
            }),
        ),
        ("raising", with(&|p| p.presence_penalty = -0.5)),
        (
            "penalized at 0",
            with(&|p| (p.temperature, p.frequency_penalty) = (0.0, 0.7)),
        ),
        ("typical", with(&|p| p.extras.typical_p = 0.7)),
        ("sigma", with(&|p| p.extras.top_n_sigma = 1.0)),
        ("xtc", with(&|p| p.extras.xtc_probability = 0.5)),
        ("dynatemp", with(&|p| p.extras.dynatemp_range = 0.4)),
        (
            "mirostat",
            with(&|p| p.extras.mirostat = sampler::Mirostat::V2),
        ),
    ]
}

/// The pick of `row` where every head of `walk` fixes the next id alike, and whether it is
/// not that id: read from the bytes of every id of the vocabulary, none of which writes a
/// part of a special token.
fn own_pick(walk: &Walk, row: &[f32]) -> (u32, bool) {
    let own = walk.fixed_id().expect("a fixed id");
    let writes = |id: u32| {
        walk.heads.iter().any(|h| {
            let text = walk.forced_text(h);
            let text = text.map(|(f, at)| &f.text.as_bytes()[at..f.plain(at)]);
            walk.vocab.is_text(id) && text.is_some_and(|t| t.starts_with(walk.vocab.bytes(id)))
        })
    };
    let mut pick = own;
    if walk.model_spells {
        for id in (0..row.len() as u32).filter(|&id| id == own || writes(id)) {
            let (l, most) = (row[id as usize], row[pick as usize]);
            if l > most || l == most && id < pick {
                pick = id;
            }
        }
    }
    (pick, pick != own)
}

/// How the picks of one chain were made.
#[derive(Default, Debug)]
struct Made {
    /// From the row's argmax, no logit read.
    unread: usize,
    /// From the row's best.
    listed: usize,
    /// From the whole row: the best left it open.
    whole: usize,
}

/// A walk that asks for a row's argmax, then for its best, and for the whole row
/// only where they leave the pick open takes the ids of a walk that reads every
/// row whole, for every chain: the ids, the draws after them (one more or less
/// parts the rest of the walk) and the counts of the picks, the overruled ones
/// among them. The plain chains read few rows whole; those that need the whole
/// row's statistics read each. Where the program fixes the text the id is its own, or
/// where the model spells it the likeliest that writes it, no draw of any chain.
/// Mutants: [`Walk::spelled`] or [`Walk::choose_listed`] with the program's own id where
/// another writes its text; a draw of the request's sampler there; [`Walk::fixed_next`]
/// blind to the other ids; [`Draw::pick_listed`] answering the best allowed id where the
/// list does not decide; `Sampler::sample_allowed` counting the forbidden ids among its
/// `top_k`; [`Walk::choose_top`] taking an argmax the program does not allow, or
/// for an id it fixes otherwise; [`Walk::choose_listed`] counting no overruled
/// pick, or each one.
#[test]
fn the_best_of_a_row_picks_what_the_whole_row_does() {
    let factory = sampling::sampler_factory();
    for (chain, params) in chains() {
        let mut rng = Rng(0x51A5_70C3_2EE9_64BD);
        let mut made = Made::default();
        let (mut overruled, mut spelled) = (0, 0);
        for _ in 0..3 {
            let all = formats();
            let some = [(); 3].map(|()| all[rng.below(all.len())]);
            for (tok, what, mut start) in starts(&mut rng, &some) {
                if rng.below(2) == 0 {
                    start.let_model_spell();
                }
                let vocab = Vocab::read(&*tok);
                let n = vocab.n_vocab();
                let sampler = || params.as_ref().map(|p| factory(p).expect("a chain"));
                let (mut a, mut b) = (sampler(), sampler());
                let (mut whole, mut short) = (start.clone(), start);
                let mut masked = Vec::new();
                let mut history: Vec<u32> = (0..12).map(|_| rng.below(n) as u32).collect();
                for step in 0..90 {
                    if whole.in_free_text() {
                        break;
                    }
                    let row = a_row(&mut rng, &vocab);
                    let spent = whole.spent();
                    let fixed = whole.fixes();
                    let own = fixed.then(|| own_pick(&whole, &row));
                    let recent = &history[history.len().saturating_sub(12)..];
                    let mut draw = match a.as_mut() {
                        Some(sampler) => Draw::Sampled {
                            sampler,
                            history: recent,
                            masked: &mut masked,
                        },
                        None => Draw::Greedy,
                    };
                    let want = whole.choose_by(&row, &row, &mut draw).expect("a pick");
                    // A device lists 64; fewer make the end of the list matter.
                    let k = [HELD_BEST, 24, 6][rng.below(3)];
                    let mut best = Vec::new();
                    sampler::best_of(&row, k, &mut best);
                    let best: Vec<(u32, f32)> = best.iter().map(|c| (c.id, c.logit)).collect();
                    let greedily = b.is_none() || fixed;
                    let top = greedily.then(|| short.choose_top(best[0].0)).flatten();
                    let mut draw = match b.as_mut() {
                        Some(sampler) => Draw::Sampled {
                            sampler,
                            history: recent,
                            masked: &mut masked,
                        },
                        None => Draw::Greedy,
                    };
                    let (got, by) = if let Some(id) = top {
                        (id, &mut made.unread)
                    } else if let Some(id) = short.choose_listed(&best, n, &mut draw) {
                        (id, &mut made.listed)
                    } else {
                        (short.choose_by(&row, &row, &mut draw), &mut made.whole)
                    };
                    if !fixed {
                        *by += 1;
                    }
                    let at = format!("{chain}: {what}: step {step}, the best {k}");
                    assert_eq!(got.expect("a pick"), want, "{at}");
                    if let Some((id, others)) = own {
                        assert_eq!(want, id, "{at}");
                        spelled += usize::from(others);
                    }
                    assert_eq!(short.picks, whole.picks, "{at}");
                    history.push(want);
                    if spent {
                        break;
                    }
                }
                overruled += whole.picks.overruled;
            }
        }
        println!("{chain}: {made:?}, {overruled} overruled, {spelled} spelled otherwise");
        let picks = made.unread + made.listed + made.whole;
        assert!(picks > 300 && overruled > 30, "{chain}: {made:?}");
        assert!(spelled > 20, "{chain}: {spelled}");
        match chain {
            "greedy" => assert!(made.unread > 0 && made.listed > 0 && made.whole > 0),
            // The chains the best of a row never decides: no `top_k`, a penalty that
            // raises, or a sampler that reads the whole row's statistics.
            "top_p" | "min_p" | "no cut" | "raising" | "typical" | "sigma" | "xtc" | "dynatemp"
            | "mirostat" => {
                assert_eq!(made.listed, 0, "{chain}: {made:?}");
            }
            _ => assert!(made.listed > 100 && made.whole > 0, "{chain}: {made:?}"),
        }
    }
}
