//! A short held call: an engine that drafts it is asked for what it is asked for with
//! nothing held, however the model spells the call, and the ids are the ones the walk
//! picks from whole rows one at a time.

use super::*;

/// Two tools, the first with a text and two numbers.
fn tools() -> Value {
    let (text, int) = (json!({"type": "string"}), json!({"type": "integer"}));
    json!([
        {"type": "function", "function": {"name": "Read", "parameters": {
            "type": "object",
            "properties": {"file_path": text, "offset": int, "limit": int},
            "required": ["file_path"], "additionalProperties": false}}},
        {"type": "function", "function": {"name": "Write", "parameters": {
            "type": "object", "properties": {"file_path": text, "content": text},
            "required": ["file_path", "content"], "additionalProperties": false}}}])
}

/// The pieces of a vocabulary that writes `format`'s calls as the models' own do: a tag
/// one id where the model has it so, its words and its punctuation each one.
fn pieces(format: ToolFormat) -> &'static [&'static str] {
    match format {
        ToolFormat::Dsml(_) => &[
            DSML,
            " calls",
            " invoke",
            " parameter",
            " name",
            " string",
            "=\"",
            "\">",
            "\">\n",
            ">\n",
            "</",
            "true",
            "false",
            "Read",
            "file",
            "_path",
            "offset",
            "limit",
        ],
        _ => &[
            "<tool_call>",
            "</tool_call>",
            "function",
            "parameter",
            "=file",
            "_path",
            "Read",
            "offset",
            "limit",
            "</",
            "\"name\"",
            "\"arguments\"",
            ": ",
            ", ",
            "{\"",
            "}}",
        ],
    }
}

/// The calls an engine ran, its reads left out, and of its reads the rows' best and the
/// whole rows.
fn counted(did: &[Did]) -> (Vec<Did>, usize, usize) {
    let read = |d: &&Did| matches!(d, Did::Read { .. });
    let best = |d: &&Did| matches!(d, Did::Read { best: Some(_), .. });
    let reads = did.iter().filter(read).count();
    let listed = did.iter().filter(best).count();
    let ran = did.iter().filter(|d| !read(d)).copied().collect();
    (ran, listed, reads - listed)
}

/// A call of about sixty ids with three arguments, held and with nothing held, on an
/// engine whose draft misses nothing: the same ids by the same passes, no run of the
/// markup fed and no pass cut at the opener, at a name or at a tag, whether the model
/// writes the markup in the ids its vocabulary's encoder gives or a byte at a time. A
/// greedy request reads as little, no row; a sampled one reads no row more, and none
/// where the program fixes the text. An engine that steps its calls is fed the runs.
/// Mutants: `Gen::plan_span` feeds a run of a call its model spells; `Gen::lend_out`
/// ends a pass with the opener on every engine; `Pick::take_argmax` left to greedy
/// requests; `Walk::choose_top` refuses another spelling of the program's text;
/// `Gen::new` lets no model spell.
#[test]
fn a_short_held_call_takes_the_engine_calls_of_an_unheld_one() {
    let dsml = ToolFormat::Dsml(Spelling::Spaced);
    let args = [
        ("file_path", "/srv/app/main.py", true),
        ("offset", "200", false),
        ("limit", "100", false),
    ];
    for format in [QWEN, ToolFormat::Hermes, dsml] {
        let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(pieces(format)))));
        let text = format!("so {}", written_call(format, "Read", &args));
        let held = build(
            &tok,
            format,
            &json!({"tools": tools(), "tool_choice": "auto"}),
        )
        .expect("served");
        let own = ids(&tok, &text);
        // Every special token as it is, every other a byte at a time.
        let bytes = |&id: &u32| match tok.is_special(id) {
            true => vec![id],
            false => (tok.piece_bytes(id).iter())
                .map(|&b| BYTES + u32::from(b))
                .collect(),
        };
        let cut: Vec<u32> = own.iter().flat_map(bytes).collect();
        assert!(own.len() + 20 < cut.len(), "{format:?}");
        for wrote in [&own, &cut] {
            let model = Model {
                tok: Arc::clone(&tok),
                noise: 0,
                free: vec![wrote.clone()],
                close: Vec::new(),
                call: Vec::new(),
                deep: Vec::new(),
            };
            for (draw, p) in draws(ThinkEntry::Closed) {
                let mut watched = p.clone();
                watched.constraint = Some(held.clone());
                for jump in [false, true] {
                    for draft in [1, 3, 7] {
                        let can = Can { draft, ..DRAFTS };
                        let what = format!(
                            "{format:?} {draw} jump={jump} draft={draft}, {} ids",
                            wrote.len()
                        );
                        let plain = make(&model, can, jump, &p);
                        let made = make(&model, can, jump, &watched);
                        assert_eq!(plain.out.tokens[..wrote.len()], wrote[..], "{what}");
                        assert_eq!(made.out.tokens, plain.out.tokens, "{what}");
                        let (ran, listed, whole) = counted(&made.did);
                        let (want, most, rows) = counted(&plain.did);
                        assert_eq!(ran, want, "{what}");
                        let passes = ran.iter().filter(|d| matches!(d, Did::Pass(_))).count();
                        assert_eq!(passes, wrote.len().div_ceil(draft + 1), "{what}");
                        assert_eq!(whole, rows, "{what}: rows read whole");
                        // A greedy request reads no row, held or not.
                        let fixed = if draw == "sampled" { 10 } else { 0 };
                        assert!(listed + fixed <= most, "{what}: {listed} of {most}");
                    }
                    if wrote == &own {
                        let made = make(&model, STEPS, jump, &watched);
                        let fed = made.did.iter().any(|d| matches!(d, Did::Fed(_)));
                        assert_eq!(fed, jump, "{format:?} {draw}: {:?}", made.did);
                        assert_eq!(made.out.tokens[..own.len()], own[..], "{format:?} {draw}");
                    }
                }
            }
        }
    }
}

/// A `logit_bias` steers no text the program fixes: with a word of the markup lowered below
/// the ids of its letters the call is written in the ids it is written in with no bias,
/// where the model spells it and where it does not.
/// Mutant: `Pick::held_pick` steers the pick of any id another could stand for.
#[test]
fn a_bias_moves_no_id_of_the_programs_text() {
    let tok: Arc<dyn Tokenizer> = Arc::new(Pieces(Arc::new(PieceTok(pieces(QWEN)))));
    let args = [("file_path", "/srv", true), ("limit", "100", false)];
    let wrote = ids(&tok, &written_call(QWEN, "Read", &args));
    let [word] = ids(&tok, "function")[..] else {
        panic!("one id");
    };
    assert_eq!(wrote.iter().filter(|&&id| id == word).count(), 2);
    let model = Model {
        tok: Arc::clone(&tok),
        noise: 0,
        free: vec![wrote.clone()],
        close: Vec::new(),
        call: Vec::new(),
        deep: Vec::new(),
    };
    let body = json!({"tools": tools(), "tool_choice": "auto"});
    for (draw, mut p) in draws(ThinkEntry::Closed) {
        p.constraint = Some(build(&tok, QWEN, &body).expect("served"));
        p.logit_bias = vec![(word, -100.0)];
        for can in ENGINES {
            let made = make(&model, can, true, &p).out;
            assert_eq!(made.tokens[..wrote.len()], wrote[..], "{draw} {can:?}");
        }
    }
}

/// The answers of `p`, a watched request, on engines whose drafts hit, miss and end
/// where the answer's budget does, against the walk's picks from whole rows one at a time,
/// and the ids at which these are not the program's own spelling. `model`'s call is
/// `wrote`, its opener among it.
pub(crate) fn drafted_as_stepped(
    tok: &Arc<dyn Tokenizer>,
    wrote: Vec<u32>,
    held: &Constraint,
    limit: usize,
    what: &str,
) -> usize {
    let model = Model {
        tok: Arc::clone(tok),
        noise: 0,
        free: vec![wrote],
        close: Vec::new(),
        call: Vec::new(),
        deep: Vec::new(),
    };
    let mut parted = 0;
    for (draw, mut p) in draws(ThinkEntry::Closed) {
        p.constraint = Some(held.clone());
        p.n_predict = i64::try_from(limit).expect("a short limit");
        let want = stepped(&model, DRAFTS, &p);
        let own = stepped(&model, STEPS, &p);
        parted += usize::from(want != own);
        for miss in [0, 1, 2, 5] {
            for (late, tail) in [(false, false), (true, true)] {
                let can = Can {
                    miss,
                    late,
                    tail,
                    ..DRAFTS
                };
                let made = make(&model, can, true, &p);
                assert_eq!(made.out.tokens, want, "{what} {draw} limit={limit} {can:?}");
                let fed = made.did.iter().any(|d| matches!(d, Did::Fed(_)));
                assert!(!fed, "{what} {draw} {can:?}: {:?}", made.did);
            }
        }
    }
    parted
}
