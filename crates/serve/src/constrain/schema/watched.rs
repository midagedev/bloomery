//! What a watched set of tools costs to compile, and what one too large for its
//! schemas falls back on.

use serde_json::json;

use super::super::program::{Env, compile_in, compiled, width};
use super::super::tests::widened::{WATCHED, agent_tools};
use super::super::tests::{PieceTok, Pieces, STOP_PIECE};
use super::super::vocab::Vocab;
use super::*;

/// `n` tools of `args` parameters each of `schema`.
fn many(n: usize, args: usize, schema: &Value) -> Value {
    let props: Map<String, Value> = (0..args)
        .map(|k| (format!("param_{k}"), schema.clone()))
        .collect();
    (0..n)
        .map(|i| {
            json!({"type": "function", "function": {"name": format!("do_thing_{i:04}"),
                "parameters": {"type": "object", "properties": props}}})
        })
        .collect()
}

/// What a set falls back on is never past a bound its schemas were within: the
/// program of its names is no wider than the one of its schemas, but for the
/// seven values an argument of one constant becomes, and within what a walk
/// follows however many tools and arguments there are. Mutants: a tool's
/// arguments kept past the most a walk chooses among, and that most one more.
#[test]
fn the_names_alone_are_within_a_walks_bounds() {
    for (what, tools) in [
        ("an agent's", agent_tools()),
        ("mixed enums", many(1, 500, &json!({"enum": [1, 2, "x"]}))),
        ("one constant", many(1, 1, &json!({"const": 1}))),
        (
            "the most integers",
            many(1, MEMBERS_MAX, &json!({"type": "integer"})),
        ),
        ("the most values", many(1, MEMBERS_MAX, &json!({}))),
        ("one more", many(1, MEMBERS_MAX + 1, &json!({}))),
        ("the most tools", many(BRANCHES_MAX, 9, &json!({}))),
    ] {
        for format in WATCHED {
            let widened = Widened::default();
            let own = funs(&tools, Fit::Widened(&widened)).expect("the tools");
            let wide = |funs: &[Fun<'_>]| {
                let call = format
                    .call_parts(funs, CallMode::Watched)
                    .unwrap_or_else(|e| panic!("{e}"));
                width(&call.parts, true)
            };
            let was = wide(&own);
            let now = wide(&own.into_iter().map(Fun::loosened).collect::<Vec<_>>());
            assert!(
                now.0 <= was.0.max(10) && now.1 <= was.1,
                "{format:?}, {what}: {was:?} is {now:?} without its schemas"
            );
            assert!(now.0 <= PLACES_MAX, "{format:?}, {what}: {now:?}");
        }
    }
}

/// Each text a watched set writes is tokenised once, so a parameter 120 tools
/// share costs what one tool's does, and a group's next call is the program of
/// the first. Mutants: a text tokenised wherever it stands, and a run compiled
/// wherever it does.
#[test]
fn a_watched_sets_texts_and_calls_are_compiled_once() {
    let tok = Pieces(Arc::new(PieceTok(&["\": ", STOP_PIECE])));
    let vocab = Arc::new(Vocab::read(&tok));
    for format in WATCHED {
        // The bytes tokenised and the lists compiled for `n` tools of `args`.
        let cost = |n: usize, args: usize| {
            let tools = many(n, args, &json!({"type": "integer"}));
            let widened = Widened::default();
            let funs = funs(&tools, Fit::Widened(&widened)).expect("the tools");
            let call = format
                .call_parts(&funs, CallMode::Watched)
                .unwrap_or_else(|e| panic!("{e}"));
            let env = Env::watched(&tok, &vocab);
            let was = compiled();
            compile_in(&call.parts, &env, true).unwrap_or_else(|e| panic!("{e}"));
            (env.tokenised(), compiled() - was)
        };
        // Nine parameters more, for one tool and for 120 that share them.
        let more = |n: usize| cost(n, 10).0 - cost(n, 1).0;
        assert_eq!(more(120), more(1), "{format:?}: the bytes tokenised");
        // A list a parameter, and four at most of a tool's own and of a call's.
        let (_, lists) = cost(120, 10);
        assert!(lists <= 121 * 14, "{format:?}: {lists} lists compiled");
    }
}
