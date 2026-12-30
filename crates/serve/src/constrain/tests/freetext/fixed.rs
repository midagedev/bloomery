//! The text a watched call's program fixes: the id is the model's where it writes the
//! text and the program's own where it does not, with no draw, no bias and no row read;
//! and where a token chooses between two arguments the text is not fixed, and the
//! request draws.

use std::collections::BTreeMap;

use super::*;

/// A vocabulary that holds the start of an argument's markup as one token and parts of
/// it as others, so a model that cuts it stands before a `=` two arguments share.
fn tok() -> Arc<dyn Tokenizer> {
    Arc::new(Pieces(Arc::new(PieceTok(&[
        CALL_OPEN,
        CALL_CLOSE,
        "</",
        "function",
        "un",
        "<parameter=",
        "parameter",
        "=com",
        "=d",
        "command",
        "description",
    ]))))
}

/// One tool of two texts, `required` those a call must write.
fn held(tok: &Arc<dyn Tokenizer>, required: &[&str]) -> Constraint {
    let text = json!({"type": "string"});
    let tools = json!([{"type": "function", "function": {"name": "sh", "parameters": {
        "type": "object", "properties": {"command": text, "description": text},
        "required": required, "additionalProperties": false}}}]);
    build(tok, QWEN, &json!({"tools": tools, "tool_choice": "auto"})).expect("served")
}

/// The one id of `text`.
fn one(tok: &Arc<dyn Tokenizer>, text: &str) -> u32 {
    let [id] = ids(tok, text)[..] else {
        panic!("{text:?} is one id");
    };
    id
}

/// How often each id is drawn from the row after `wrote`, which favours `row`, by
/// requests of 40 seeds with `bias`.
fn drawn(
    tok: &Arc<dyn Tokenizer>,
    held: &Constraint,
    wrote: &[u32],
    row: &[(u32, f32)],
    bias: &[(u32, f32)],
) -> BTreeMap<u32, usize> {
    let mut peaks: Peaks = (0..wrote.len())
        .map(|k| (wrote[..k].to_vec(), vec![(wrote[k], 40.0)]))
        .collect();
    peaks.push((wrote.to_vec(), row.to_vec()));
    let mut drawn = BTreeMap::new();
    for seed in 0..40 {
        let mut p = params(Some(held.clone()), ThinkEntry::Closed);
        (p.sampling.temperature, p.sampling.seed) = (1.0, seed);
        p.n_predict = i64::try_from(wrote.len() + 1).expect("a short answer");
        p.logit_bias = bias.to_vec();
        let made = scripted_in(tok, &p, 0, peaks.clone(), true, 4096)
            .out
            .tokens;
        assert_eq!(made[..wrote.len()], *wrote);
        *drawn.entry(made[wrote.len()]).or_default() += 1;
    }
    drawn
}

/// Where a token goes on into one argument's name and not another's the text is not
/// fixed, though the program's own next id is the same for both: a sampled request
/// draws among the tokens the names allow, and a `logit_bias` moves the draw.
/// Mutant: `Walk::parts` always false takes `=com`, the likeliest, every time, biased
/// or not.
#[test]
fn a_token_that_chooses_an_argument_is_the_requests_draw() {
    let tok = tok();
    let held = held(&tok, &[]);
    let mut wrote = ids(&tok, &format!("{CALL_OPEN}\n<function=sh>\n<"));
    wrote.push(one(&tok, "parameter"));
    let [com, d, eq] = ["=com", "=d", "="].map(|text| one(&tok, text));
    let row = [(com, 10.0), (d, 9.9), (eq, 9.8)];
    let free = drawn(&tok, &held, &wrote, &row, &[]);
    assert!(
        free.len() == 3 && free.values().all(|&n| n > 4),
        "{com}, {d} and {eq} alike: {free:?}"
    );
    let biased = drawn(&tok, &held, &wrote, &row, &[(com, -100.0)]);
    assert!(
        biased.len() == 2 && !biased.contains_key(&com),
        "never {com}: {biased:?}"
    );
}

/// A model that wants other text than the program fixes, here the end of a call that
/// lacks an argument, is written the program's own ids, not whichever tokens of the
/// text its rows rank first: no row of them is read by a step, and none is read whole
/// by a pass.
/// Mutants: `Walk::fixed_by` another id that writes the text than the program's own;
/// `Gen::logits_out` a row for a watched call's fixed id.
#[test]
fn a_text_the_model_does_not_want_is_the_programs_own_ids_unread() {
    let tok = tok();
    let held = held(&tok, &["command", "description"]);
    let start = format!("{CALL_OPEN}\n<function=sh>\n<parameter=command>\nls\n</parameter>\n");
    let mut wrote = ids(&tok, &start);
    let from = wrote.len();
    wrote.extend(ids(&tok, &format!("</function>\n{CALL_CLOSE}")));
    let own = ids(&tok, "<parameter=description>\n");
    let model = Model {
        tok: Arc::clone(&tok),
        noise: 0,
        free: vec![wrote],
        close: Vec::new(),
        call: Vec::new(),
        deep: Vec::new(),
    };
    let rows = tok.encode(PROMPT).len() + from;
    let rows = rows..rows + own.len();
    for (draw, mut p) in draws(ThinkEntry::Closed) {
        p.constraint = Some(held.clone());
        p.n_predict = i64::try_from(from + own.len()).expect("a short answer");
        for can in ENGINES {
            let made = make(&model, can, true, &p);
            let what = format!("{draw} {can:?}: {:?}", made.did);
            assert_eq!(made.out.tokens[from..], own, "{what}");
            let mut read = made.did.iter().filter_map(|did| match did {
                Did::Read { at, best } if rows.contains(at) => Some(best),
                _ => None,
            });
            let passes = can.draft > 0 && (can.sampled || draw == "greedy");
            assert!(read.all(|best| passes && best.is_some()), "{what}");
        }
    }
}

/// A model that cuts one of the program's ids, `<f` of `<function`, stands in fixed text
/// all the same: of the tokens that write the rest, `u` and `un`, the model's likeliest is
/// taken by every request and no `logit_bias` moves it, and where the model wants neither
/// the longest is.
/// Mutant: `Ids::left` none for a rest that no one id writes.
#[test]
fn a_text_cut_inside_an_id_is_fixed_still() {
    let tok = tok();
    let held = held(&tok, &[]);
    let wrote = ids(&tok, &format!("{CALL_OPEN}\n<f"));
    let [u, un, z] = ["u", "un", "z"].map(|text| one(&tok, text));
    let either = [(u, 10.0), (un, 10.0)];
    for bias in [&[][..], &[(u, -100.0)]] {
        let made = drawn(&tok, &held, &wrote, &either, bias);
        assert_eq!(made, BTreeMap::from([(u, 40)]), "{bias:?}");
    }
    let made = drawn(&tok, &held, &wrote, &[(z, 30.0)], &[]);
    assert_eq!(made, BTreeMap::from([(un, 40)]));
}
