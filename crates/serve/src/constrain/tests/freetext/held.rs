//! A held call whose arguments come out of the schema's order, over the paths an engine has for a request:
//! the set of names an object has written goes on with the walk into a draft pass and out of it, into a run
//! fed ahead, and back from a round that ran nothing (`worker::full_tests` runs [`engine`] out of memory).

use super::*;
use crate::genloop::sampler_of;

/// One tool whose arguments are `path` and what may come before or after it. `limit` and `lines` are as long
/// as each other and part after two letters.
fn find_tools() -> Value {
    let (text, int) = (json!({"type": "string"}), json!({"type": "integer"}));
    json!([{"type": "function", "function": {"name": "find", "parameters": {
        "type": "object",
        "properties": {"path": text, "limit": int, "lines": int, "offset": int,
            "span": {"type": "object", "properties": {"limit": int, "lines": int},
                "additionalProperties": false}},
        "required": ["path"], "additionalProperties": false}}}])
}

/// The call a model has in mind, which names `limit` twice at its root and twice in the object below it, and
/// the call it is held to: the second time only `lines` is left of the names that begin as it does. Both come
/// late, so that what ran out of room before them is seen in them.
fn wished_and_held(format: ToolFormat) -> [String; 2] {
    ["limit", "lines"].map(|second| {
        let span = format!("{{\"limit\": 1, \"{second}\": 2}}");
        let args = [
            ("offset", "3", false),
            ("path", "a b", true),
            ("limit", "5", false),
            (second, "7", false),
            ("span", span.as_str(), false),
        ];
        written_call(format, "find", &args)
    })
}

/// The text before a call.
pub(super) const LEAD: &str = "so ";

/// A model that writes [`LEAD`], the call it has in mind and `after`, and that text as the watch holds it.
fn caller(tok: &Arc<dyn Tokenizer>, format: ToolFormat, after: &str) -> (Model, String) {
    let [wished, held] = wished_and_held(format);
    let rest = wished.strip_prefix(CALL_OPEN).expect("the call's opener");
    let mut free = vec![ids(tok, &format!("{LEAD}{CALL_OPEN}"))];
    if !after.is_empty() {
        free.push(with_eos(tok, ids(tok, after)));
    }
    let model = Model {
        tok: Arc::clone(tok),
        noise: 0,
        free,
        close: ids(tok, CALL_CLOSE),
        call: ids(tok, rest),
        deep: Vec::new(),
    };
    (model, format!("{LEAD}{held}{after}"))
}

/// A greedy request and one that samples, each watched for a call of [`find_tools`].
fn asks(tok: &Arc<dyn Tokenizer>, format: ToolFormat) -> [(&'static str, GenParams); 2] {
    let body = json!({"tools": find_tools(), "tool_choice": "auto"});
    let held = build(tok, format, &body).expect("served");
    draws(ThinkEntry::Closed).map(|(draw, mut p)| {
        p.constraint = Some(held.clone());
        (draw, p)
    })
}

/// An engine of `slots` slots that drafts as `drafts` says and whose model gives each of [`requests`]
/// the same [`answer`].
pub(crate) fn engine(drafts: Drafts, slots: usize) -> Box<dyn Engine> {
    let can = match drafts {
        Drafts::None => STEPS,
        Drafts::Greedy => GREEDY_MISSES,
        Drafts::Sampled => MISSES,
    };
    Box::new(Fast {
        model: model(),
        can,
        cur: 0,
        launched: None,
        proposals: vec![0; slots],
        slots: Arc::new(Mutex::new(vec![OnSlot::default(); slots])),
    })
}

/// The model of an [`engine`], which ends its reply behind the call.
pub(super) fn model() -> Model {
    caller(&bytes_tok(), QWEN, "").0
}

/// What an [`engine`] drafts for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drafts {
    None,
    /// Requests that take argmaxes alone: a held call is stepped.
    Greedy,
    /// Every request: a held call is drafted, and a proposal in three misses.
    Sampled,
}

/// The requests to an [`engine`], a greedy one and one that samples.
pub(crate) fn requests() -> [GenParams; 2] {
    asks(&bytes_tok(), QWEN).map(|(_, p)| p)
}

/// The sampler of one of [`requests`].
pub(crate) fn sampler(p: &GenParams) -> Option<Sampler> {
    sampler_of(&factory(), p).expect("the sampler takes it")
}

/// The `i`-th prompt of an [`engine`], as long as the others and with no beginning of theirs.
pub(crate) fn prompt(i: u8) -> Vec<u32> {
    bytes_tok().encode(&format!("{}i", char::from(b'h' + i)))
}

/// The ids an [`engine`]'s model is held to, the end of generation left out.
pub(crate) fn answer() -> Vec<u32> {
    let tok = bytes_tok();
    let (_, text) = caller(&tok, QWEN, "");
    ids(&tok, &text)
}

/// The indices of an [`answer`] that its call holds: from the id after the opener to the close's last.
pub(crate) fn call_ids() -> std::ops::Range<usize> {
    LEAD.len() + CALL_OPEN.len()..answer().len()
}

/// A watched call says how often its program let in another id than the likeliest at a name: here a model that
/// has a name in mind the schema does not have, where two are left that part at their third letter. Steps, draft
/// passes and runs fed ahead count alike. A string's ids are not counted, and a forced call has no count.
///
/// Mutants: a string's ids counted (a JSON string takes no line feed); only the ids of greedy requests counted.
#[test]
fn a_watched_call_counts_the_names_its_program_overruled() {
    let tok = bytes_tok();
    let (text, int) = (json!({"type": "string"}), json!({"type": "integer"}));
    let tools = json!([{"type": "function", "function": {"name": "find", "parameters": {
        "type": "object", "properties": {"path": text, "limit": int, "lines": int},
        "required": ["path"], "additionalProperties": false}}}]);
    for format in [QWEN, ToolFormat::Hermes] {
        let args = [("path", "a b", true), ("count", "5", false)];
        let wished = written_call(format, "find", &args).replace("a b", "a\nb");
        let rest = wished.strip_prefix(CALL_OPEN).expect("the call's opener");
        let model = Model {
            tok: Arc::clone(&tok),
            noise: 0,
            free: vec![ids(&tok, CALL_OPEN)],
            close: ids(&tok, CALL_CLOSE),
            call: ids(&tok, rest),
            deep: Vec::new(),
        };
        for (choice, want) in [("auto", Some(1)), ("required", None)] {
            let body = json!({"tools": tools, "tool_choice": choice});
            let held = build(&tok, format, &body).expect("served");
            for (draw, mut p) in draws(ThinkEntry::Closed) {
                p.constraint = Some(held.clone());
                let mut wrote: Option<String> = None;
                // A forced call's jump arm opens with its prompt, which [`made`] does not take.
                let arms = if choice == "auto" {
                    &[false, true][..]
                } else {
                    &[false]
                };
                for &jump in arms {
                    for can in ENGINES {
                        let what = format!("{format:?} {choice} {draw} jump={jump} {can:?}");
                        let out = make(&model, can, jump, &p).out;
                        let read = &out.timings.to_json()["constrained"]["overruled"];
                        assert_eq!(read.as_u64(), want, "{what}: {}", out.content);
                        let wrote = wrote.get_or_insert_with(|| out.content.clone());
                        assert_eq!(out.content, *wrote, "{what}");
                    }
                }
            }
        }
    }
}

/// Where a pass ended in the answer of `made`: the index of the last id each kept.
fn pass_ends(made: &Made, prompt: usize) -> Vec<usize> {
    let kept = |d: &Did| match *d {
        Did::Kept { to, .. } => Some(to - prompt),
        _ => None,
    };
    made.did.iter().filter_map(kept).collect()
}

/// A held call goes through drafted passes as through steps, its arguments out of the schema's order and a
/// name begun a second time: whichever of a pass's ids are not the draft's, the pass that ends inside a name
/// among them, the next one goes on with the names the object has written, so each stands once with its own
/// value and the call is the one the schema leaves of what the model has in mind. So does a run the program
/// feeds ahead.
///
/// Mutants: `Written::has` answering false; `Walk::ahead` copying a walk without its objects' names (the jump
/// arm); `Gen::take_back` with the walk as it was lent (a sampled draft): each writes `limit` twice.
#[test]
fn a_held_call_goes_on_with_its_written_names_across_passes() {
    let tok = bytes_tok();
    let prompt = tok.encode(PROMPT).len();
    for format in [QWEN, ToolFormat::Hermes] {
        let (model, wrote) = caller(&tok, format, " that is it.");
        // Each name's bytes but its last: a pass whose last id is one of them ends inside the name.
        let inside: Vec<usize> = ["limit", "lines", "offset", "path", "span"]
            .iter()
            .flat_map(|name| wrote.match_indices(name))
            .flat_map(|(at, name)| at..at + name.len() - 1)
            .collect();
        for (draw, p) in asks(&tok, format) {
            for jump in [false, true] {
                let mut cut = std::collections::BTreeSet::new();
                for can in ENGINES {
                    for miss in 0..=if can.draft > 0 { 7 } else { 0 } {
                        let can = Can { miss, ..can };
                        let what = format!("{format:?} {draw} jump={jump} {can:?}");
                        let made = make(&model, can, jump, &p);
                        assert_eq!(made.out.content, wrote, "{what}");
                        assert_eq!(made.out.stop, StopKind::Eos, "{what}");
                        let ends = pass_ends(&made, prompt);
                        cut.extend(ends.into_iter().filter(|i| inside.contains(i)));
                    }
                }
                // On the jump arm a name is a pass's only until one name is left that begins so.
                let least = if jump { 4 } else { inside.len() };
                assert!(
                    cut.len() >= least,
                    "{format:?} {draw} jump={jump}: passes ended at {cut:?} of {inside:?}"
                );
            }
        }
    }
}

/// A held call reads its rows as far as its picks need them. A greedy request reads
/// none whose argmax the program allows, in a pass or at a step that can read its row
/// late. A drafted pass reads any other row's best once, and whole only one whose
/// best leaves the pick open: here a number's whose digits lie past it, at each row of
/// a pass in turn, the pass going on past it. The ids are those of a request that
/// reads every row whole, whose probabilities it asks for.
///
/// Mutants: `Pick::reads_whole` answering false (the pass is refused by name);
/// `Pick::held_best` answering the list's best id where it is open; `Pick::take_argmax`
/// left to free text alone (a greedy pass reads every row); `Gen::pass_best` `None`
/// inside a call (every row whole).
#[test]
fn a_held_call_reads_a_row_whole_only_where_its_best_leaves_the_pick_open() {
    let tok = bytes_tok();
    let prompt = tok.encode(PROMPT).len();
    for format in [QWEN, ToolFormat::Hermes] {
        let (mut model, wrote) = caller(&tok, format, " that is it.");
        model.deep = (wrote.bytes().enumerate())
            .filter(|(_, b)| b.is_ascii_digit())
            .map(|(at, _)| at)
            .collect();
        assert_eq!(model.deep.len(), 5, "{wrote}");
        for (draw, p) in asks(&tok, format) {
            let mut whole = p.clone();
            whole.logprobs = Some(Probs::new(2, tok.n_vocab()));
            // The places in their passes of the rows read whole, and how many passes went on.
            let mut places = std::collections::BTreeSet::new();
            let mut between = 0;
            for jump in [false, true] {
                let want = make(&model, STEPS, jump, &whole).out;
                assert_eq!(want.content, wrote, "{format:?} {draw} jump={jump}");
                for can in ENGINES {
                    for miss in 0..=if can.draft > 0 { 7 } else { 0 } {
                        let can = Can { miss, ..can };
                        let what = format!("{format:?} {draw} jump={jump} {can:?}");
                        let made = make(&model, can, jump, &p);
                        assert_eq!(made.out.tokens, want.tokens, "{what}");
                        let argmax = |at: usize| {
                            let fed = [&tok.encode(PROMPT), &want.tokens[..at]].concat();
                            sampling::argmax(&model.row(&fed))
                        };
                        // The rows a pass read the best of, and those of them it read whole.
                        let (mut rows, mut whole, mut passing) = (Vec::new(), Vec::new(), false);
                        for d in &made.did {
                            let (at, best) = match *d {
                                Did::Read { at, best } => (at - prompt, best),
                                Did::Kept { from, to } => {
                                    for at in whole.drain(..) {
                                        places.insert(at + prompt - from);
                                        between += usize::from(at + prompt < to);
                                    }
                                    rows.clear();
                                    passing = false;
                                    continue;
                                }
                                d => {
                                    passing = matches!(d, Did::Pass(_));
                                    continue;
                                }
                            };
                            // The step that feeds a run reads its row with it.
                            if draw == "greedy" && (passing || (can.late && !jump)) {
                                assert_ne!(argmax(at), want.tokens[at], "{what}: row {at}");
                            }
                            if passing && best.is_some() {
                                assert!(!rows.contains(&at), "{what}: row {at} twice");
                                rows.push(at);
                            } else if passing {
                                assert_eq!(rows.last(), Some(&at), "{what}: its best first");
                                assert!(model.deep.contains(&at), "{what}: row {at} whole");
                                whole.push(at);
                            }
                        }
                        if can.sampled {
                            let whole = |at: &usize| {
                                let at = at + prompt;
                                made.did.contains(&Did::Read { at, best: None })
                            };
                            assert!(model.deep.iter().all(whole), "{what}: {:?}", made.did);
                        }
                    }
                }
            }
            assert_eq!(places.len(), 4, "{format:?} {draw}: each row of a pass");
            assert!(between > 20, "{format:?} {draw}: {between} passes went on");
        }
    }
}
