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

/// The rows `did` ran one at a time, a step launched ahead one of them.
fn stepped_rows(did: &[Did]) -> usize {
    (did.iter())
        .filter(|d| matches!(d, Did::Step | Did::Launched))
        .count()
}

/// A call of about sixty ids with three arguments, held and with nothing held: the same
/// ids by the same engine calls on every engine that drafts neither request or both
/// alike, whether the model writes the markup in the ids its vocabulary's encoder gives
/// or a byte at a time. A draft that misses nothing has no pass cut at the opener, at a
/// name or at a tag; an engine that steps takes one step an id; no run of the markup is
/// fed on either. A greedy request reads as little, no row where the engine reads one late; a
/// sampled one reads no row more, and none in a pass where the program fixes the text. Two
/// engines part from that: one that launches a step ahead runs as many rows, but
/// launches none inside the call, and one that drafts greedy requests alone steps the
/// call it holds.
/// Mutants: `Gen::new` arms a watch's jump, and `Gen::plan_span` feeds its runs;
/// `Gen::lend_out` ends a pass with the opener on every engine; `Pick::take_argmax` left to
/// greedy requests; `Walk::fixed_by` answers the program's own id where the model spells
/// another.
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
                let greedy = draw == "greedy";
                for jump in [false, true] {
                    let both = |can: Can| {
                        let what =
                            format!("{format:?} {draw} jump={jump} {can:?}, {} ids", wrote.len());
                        let plain = make(&model, can, jump, &p);
                        let made = make(&model, can, jump, &watched);
                        assert_eq!(plain.out.tokens[..wrote.len()], wrote[..], "{what}");
                        assert_eq!(made.out.tokens, plain.out.tokens, "{what}");
                        let fed = |d: &Did| matches!(d, Did::Fed(_));
                        assert!(!made.did.iter().any(fed), "{what}: {:?}", made.did);
                        let j = made.out.timings.jump.expect("a held request's counts");
                        assert_eq!((j.arm, j.spans, j.tail), (false, 0, 0), "{what}");
                        (plain.did, made.did, what)
                    };
                    for draft in [1, 3, 7] {
                        let (plain, made, what) = both(Can { draft, ..DRAFTS });
                        let (ran, listed, whole) = counted(&made);
                        let (want, most, rows) = counted(&plain);
                        assert_eq!(ran, want, "{what}");
                        let passes = ran.iter().filter(|d| matches!(d, Did::Pass(_))).count();
                        assert_eq!(passes, wrote.len().div_ceil(draft + 1), "{what}");
                        assert_eq!(whole, rows, "{what}: rows read whole");
                        // A greedy request reads no row, held or not.
                        let fixed = if greedy { 0 } else { 10 };
                        assert!(listed + fixed <= most, "{what}: {listed} of {most}");
                    }
                    for can in [STEPS, LATE, AHEAD, GREEDY_DRAFTS] {
                        let (plain, made, what) = both(can);
                        let (ran, listed, whole) = counted(&made);
                        let (want, _, rows) = counted(&plain);
                        assert_eq!(listed, 0, "{what}: a step's row is read whole or not");
                        if can.draft > 0 && greedy {
                            // The free text and the opener's passes, then the call's steps.
                            assert!(stepped_rows(&made) > wrote.len() / 2, "{what}: {ran:?}");
                            continue;
                        }
                        if can.ahead && greedy {
                            assert_eq!(stepped_rows(&made), stepped_rows(&plain), "{what}");
                        } else {
                            assert_eq!(ran, want, "{what}");
                            // The prompt's last id and each of the call's.
                            assert_eq!(stepped_rows(&ran), wrote.len() + 1, "{what}");
                        }
                        // An engine that reads no row late reads a greedy pick's with its step.
                        if can.late || !greedy {
                            assert!(whole <= rows, "{what}: {whole} rows of {rows} read");
                        }
                    }
                }
            }
        }
    }
}

/// A `logit_bias` steers no text the program fixes: with a word of the markup lowered below
/// the ids of its letters the call is written in the ids it is written in with no bias,
/// on every engine.
/// Mutant: `Pick::held_unmasked` leaves a fixed id to the biased row's pick.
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

/// The answers of a watched request, drawn greedily and sampled, on every engine and on
/// drafts that miss often and end where the answer's budget does, against the walk's
/// picks from whole rows one at a time, no run of the call fed; and of how many of the
/// two an id is not the program's own. `model`'s call is `wrote`, its opener among it.
pub(crate) fn made_as_stepped(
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
    let drafts = [0, 1, 2, 5].into_iter().flat_map(|miss| {
        [(false, false), (true, true)].map(|(late, tail)| Can {
            miss,
            late,
            tail,
            ..DRAFTS
        })
    });
    let engines: Vec<Can> = drafts
        .chain([STEPS, LATE, AHEAD, GREEDY_DRAFTS, GREEDY_MISSES])
        .collect();
    let mut parted = 0;
    for (draw, mut p) in draws(ThinkEntry::Closed) {
        p.constraint = Some(held.clone());
        p.n_predict = i64::try_from(limit).expect("a short limit");
        let (want, other) = stepped(&model, &p);
        parted += usize::from(other);
        for &can in &engines {
            let made = make(&model, can, true, &p);
            assert_eq!(made.out.tokens, want, "{what} {draw} limit={limit} {can:?}");
            let fed = made.did.iter().any(|d| matches!(d, Did::Fed(_)));
            assert!(!fed, "{what} {draw} {can:?}: {:?}", made.did);
        }
    }
    parted
}
