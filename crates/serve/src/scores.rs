//! Choice scores: the probability of each option at an enum decision, on the chat routes and in
//! `/v1/systemone` from one owner.
//!
//! A reply that follows a JSON schema is a program of forced text and picks, and the pick at an
//! enum is made from the engine's row at one token, the first that tells the options apart
//! ([`Watch`] records it). `"scores": true` on `POST /v1/chat/completions` and on `POST /v1/messages`
//! returns what that row says, one entry per enum decision in the reply's order, in the choice's
//! `scores` (the Messages route: the message's own, and a streamed one's `message_delta`):
//!
//! ```json
//! {"field": "/label", "kind": "enum", "basis": "engine_row", "exact": true, "picked": "A",
//!  "mass": 0.9831, "options": [{"label": "A", "logit": 3.1, "p": 0.8808},
//!                              {"label": "B", "logit": 1.0, "p": 0.1192}]}
//! ```
//!
//! What the numbers are, in plain words. They are quantities of one token, the first token of
//! each option after the run of tokens every option begins with (the reply forces that run, and
//! the row is the one after it):
//!
//! - `logit` is the engine's own value for that token.
//! - `p` is the softmax of those logits over the options alone ([`decision::answer::probabilities`],
//!   the formula `/v1/systemone` writes its `probabilities` with).
//! - `mass` is the options' share of the softmax over the whole vocabulary at that row: how much
//!   of the model's wish lay on the options' first tokens and how much on anything else. It is one
//!   log-sum-exp over the row ([`crate::constrain::Decision::lse`]), taken at the decision and
//!   nowhere else.
//! - `exact` says whether the first token is the whole option. It is `true` when, after the shared
//!   lead, every option is one token: then `p` is the probability of the label and `mass` the share
//!   of the whole row the labels hold. It is `false` when any option has later tokens: then `p`
//!   ranks first tokens, and a different word that starts with the same token counts toward an
//!   option (a model that wants `technology` puts its weight on the `tech` that starts `technical`),
//!   so `mass` over-states what the labels hold. For a calibrated abstain use single-token labels
//!   (letters, digits) and map them to names in the client.
//! - `picked` is the option the reply took, the walk's pick: it follows the request's sampler, so
//!   it need not be the largest `p`.
//! - `field` is the JSON pointer (RFC 6901) of the property the options are the value of, inside
//!   the reply's JSON or the forced tool's arguments (`/label`, `/ticket/kind`), where the
//!   program's text names it; `null` for the choice of a forced call's tool.
//! - `kind` is `enum` for the options of a property and `tool` for the choice among a forced
//!   call's tools, which is the first entry of such a reply.
//!
//! `basis` says what the numbers are: `engine_row`, the row the engine returned at the decision,
//! read before `logit_bias`, the output-language filter and every penalty changed the copy the pick
//! is drawn from, and before the sampling temperature scaled it, so the scores of a request are the
//! same at any `temperature`, `seed` or `top_p`; only `picked` follows them. The grammar's mask
//! is the options themselves: `p` and `mass` count the children of the decision's node and no other
//! token.
//!
//! Exact only where one pick tells the options apart: a choice whose options begin with the same
//! token and part after it is a chain of picks, and a product over a chain is not a distribution.
//! That request is refused by name (`scores_not_one_pick`), naming two options, before it runs.
//! So is a schema that holds an array, an `anyOf`, a nullable value or an optional property beside
//! an enum or around it, which the reply decides among branches or item by item: the refusal names
//! the construct found and comes before the engine runs. A schema with no choice, or no schema, is
//! `scores_need_schema`. A route that cannot return scores answers `scores_unsupported_route`.
//!
//! The request keeps the schema jump: the row is read where the jump arm already reads it, so the
//! request makes the engine calls the same request without `scores` makes, and a request without
//! `scores` pays nothing. A reply that ends before it makes a decision (`max_tokens` spent in the
//! text that comes first) carries `scores: []`: nothing was decided. A decision made and the reply
//! cut after it keeps its entry.

use serde_json::{Map, Number, Value, json};

use super::{ApiError, engine_error, invalid, json_type};
use crate::constrain::{Constraint, Decision as Picked, PickError, Watch};
use crate::genloop::{GenParams, Jump, Outcome};
use crate::http::Request;

/// What the numbers of an entry are, the entry's `basis`.
pub(crate) const BASIS: &str = "engine_row";

/// The routes that generate and return no `scores`: they refuse the field by name rather than
/// answer without what the request asked for. The routes that return it are the chat route and
/// the Anthropic messages route; a route that only counts or tokenizes reads no `scores`.
const UNSUPPORTED: [&str; 5] = [
    "/completion",
    "/completions",
    "/v1/completions",
    "/v1/responses",
    "/responses",
];

/// A pick that does not make a distribution of the options.
#[derive(Debug, PartialEq)]
pub(crate) enum ScoreError {
    /// A child of the pick that leads to no option, to more than one, or a count of children
    /// that is not the options'.
    Shape { kids: usize, options: usize },
    /// A logit, or the row's log-sum-exp, that is not a finite number: the model could not
    /// evaluate the decision.
    NonFinite { what: String },
    /// The decision carries no log-sum-exp, which a watch with a mass records.
    NoMass,
}

impl std::fmt::Display for ScoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScoreError::Shape { kids, options } => write!(
                f,
                "the pick has {kids} children for {options} options, and not each leads to one \
                 option"
            ),
            ScoreError::NonFinite { what } => write!(f, "{what} is not finite"),
            ScoreError::NoMass => f.write_str("the decision carries no row mass"),
        }
    }
}

/// One choice's decision as scores: the logit of each option, by option, and the option the walk
/// picked.
#[derive(Debug, PartialEq)]
pub(crate) struct ChoiceScores<'a> {
    pub pick: &'a Picked,
    pub logits: Vec<f32>,
    pub picked: usize,
}

impl<'a> ChoiceScores<'a> {
    /// `pick`'s children as the logits of `options` options, each child leading to one option
    /// of its own.
    pub(crate) fn of(pick: &'a Picked, options: usize) -> Result<Self, ScoreError> {
        let mut logits = vec![None; options];
        let mut picked = None;
        for kid in &pick.kids {
            if let Some(k) = kid.option.filter(|&k| k < options) {
                logits[k] = Some(kid.logit);
                if kid.id == pick.picked {
                    picked = Some(k);
                }
            }
        }
        match (logits.iter().copied().collect::<Option<Vec<f32>>>(), picked) {
            (Some(logits), Some(picked)) if pick.kids.len() == options => Ok(ChoiceScores {
                pick,
                logits,
                picked,
            }),
            _ => Err(ScoreError::Shape {
                kids: pick.kids.len(),
                options,
            }),
        }
    }

    /// The softmax of the logits over the options alone.
    pub(crate) fn probabilities(&self) -> Vec<f32> {
        decision::answer::probabilities(&self.logits)
    }

    /// The options' share of the whole row's softmax: `Σ exp(logit - lse)`.
    fn mass(&self) -> Result<f32, ScoreError> {
        let lse = self.pick.lse.ok_or(ScoreError::NoMass)?;
        if !lse.is_finite() {
            return Err(ScoreError::NonFinite {
                what: "the row's log-sum-exp".to_owned(),
            });
        }
        let share: f64 = self
            .logits
            .iter()
            .map(|&l| (f64::from(l) - f64::from(lse)).exp())
            .sum();
        // The row's own sum can fall a rounding short of the options' part of it.
        Ok(share.min(1.0) as f32)
    }

    /// The entry of the reply's `scores`.
    fn entry(&self) -> Result<Value, ScoreError> {
        let label = |k: usize| self.pick.label(k);
        if let Some(k) = self.logits.iter().position(|l| !l.is_finite()) {
            return Err(ScoreError::NonFinite {
                what: format!("the logit of {:?}", label(k)),
            });
        }
        let mass = self.mass()?;
        let p = self.probabilities();
        let options: Vec<Value> = self
            .logits
            .iter()
            .zip(&p)
            .enumerate()
            .map(|(k, (&logit, &p))| json!({"label": label(k), "logit": number(logit), "p": number(p)}))
            .collect();
        Ok(json!({
            "field": self.pick.field.as_deref(),
            "kind": if self.pick.tool { "tool" } else { "enum" },
            "basis": BASIS,
            "exact": self.pick.exact,
            "options": options,
            "picked": label(self.picked),
            "mass": number(mass),
        }))
    }
}

/// `x` as the JSON number of its shortest decimal (`0.8807971`, not the `f64` that holds the
/// same `f32`'s digits).
fn number(x: f32) -> Value {
    let shortest = format!("{x}")
        .parse::<f64>()
        .expect("a finite f32 prints a decimal an f64 reads");
    Number::from_f64(shortest).map_or(Value::Null, Value::Number)
}

/// A refusal named `kind`, about the request's `scores`.
fn refusal(kind: &'static str, message: String) -> ApiError {
    ApiError {
        retry_after: false,
        param: Some("scores".to_owned()),
        code: 400,
        kind,
        message,
    }
}

/// Whether the request asks for `scores`: a boolean, absent or `null` for no.
fn requested(b: &Map<String, Value>) -> Result<bool, ApiError> {
    match b.get("scores") {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(other) => Err(invalid(format!(
            "scores must be a boolean, not {}",
            json_type(other)
        ))
        .at("scores")),
    }
}

/// Prepares the request body `b`'s generations `ps` (one a choice) for their scores when it asks
/// for them: each gets a watch of its own that records the row's mass beside the options' logits.
/// Refused before anything runs: `scores` that is not a boolean (a 400), one without a program that
/// starts at once or a program with no choice of two options (`scores_need_schema`), a choice no
/// one pick tells apart (`scores_not_one_pick`, naming two options). A request without `scores`
/// is left as it is.
pub(super) fn attach(b: &Map<String, Value>, ps: &mut [GenParams]) -> Result<(), ApiError> {
    if !requested(b)? {
        return Ok(());
    }
    let Some(c) = ps
        .first()
        .and_then(|p| p.constraint.as_ref())
        .filter(|c| !c.waits_for_call())
    else {
        return Err(refusal(
            "scores_need_schema",
            "scores reads the options of an enum in a JSON schema: send a response_format of type \
             json_schema, or a tool_choice that forces a call"
                .to_owned(),
        ));
    };
    match c.checked_picks() {
        Err(PickError::Chain(why)) => {
            return Err(refusal(
                "scores_not_one_pick",
                format!(
                    "scores needs options told apart by one token: {why}; use short distinct \
                     labels (A, B, C) as the options"
                ),
            ));
        }
        Err(PickError::Branches(found)) => {
            return Err(refusal(
                "scores_not_one_pick",
                format!(
                    "scores reads one decision from one row for each enum, and the schema holds \
                     {found}: the reply decides among branches or item by item there, which no \
                     one row scores; keep the enums in required properties of plain objects and \
                     leave arrays, anyOf, nullable values and optional properties out of a \
                     request that asks for scores"
                ),
            ));
        }
        Ok(0) => {
            return Err(refusal(
                "scores_need_schema",
                "scores reads the options of an enum, and this schema holds none of two options \
                 or more (a boolean counts as two)"
                    .to_owned(),
            ));
        }
        Ok(_) => {}
    }
    for p in ps {
        let watch = Watch::with_mass();
        p.constraint = p.constraint.take().map(|c| c.watched(&watch));
    }
    Ok(())
}

/// How many decisions the walk made: the count the constrained request keeps in its timings, on the
/// jump arm and on the step arm alike (a request that reads every row, `logprobs`, takes the
/// step arm and makes the same decisions), else the picks the watch recorded.
fn decisions_made(jump: Option<&Jump>, recorded: usize) -> usize {
    jump.map_or(recorded, |j| j.decisions)
}

/// Writes the finished generation `o` of `p`'s `scores` into `target`, the choice's object (the
/// Messages route's message), when `p` asked for them: one entry per decision, in the reply's
/// order. A request that did not ask leaves `target` as it is.
///
/// A decision the walk made among several programs at once (an `anyOf`'s branches, a nullable
/// value) was recorded by none, so a reply that made one is refused by name, never given with
/// fewer entries than it decided. [`attach`] refuses the schemas that can make one before the
/// engine runs; this count stands behind it for a program that check does not see.
pub(super) fn add(p: &GenParams, o: &Outcome, target: &mut Value) -> Result<(), ApiError> {
    let Some(watch) = p
        .constraint
        .as_ref()
        .and_then(Constraint::watch)
        .filter(|w| w.has_mass())
    else {
        return Ok(());
    };
    let picks = watch.take();
    let made = decisions_made(o.timings.jump.as_ref(), picks.len());
    if made != picks.len() {
        return Err(refusal(
            "scores_not_one_pick",
            format!(
                "the reply made {made} decisions and {} of them were picks among the branches of \
                 an anyOf or an optional value, which no one row scores: put the enum where no \
                 branch is open",
                made.saturating_sub(picks.len())
            ),
        ));
    }
    let mut entries = Vec::with_capacity(picks.len());
    for (at, pick) in picks.iter().enumerate() {
        let entry = ChoiceScores::of(pick, pick.labels.len())
            .and_then(|s| s.entry())
            .map_err(|e| engine_error(&format!("scores of decision {at}: {e}")))?;
        entries.push(entry);
    }
    target["scores"] = Value::Array(entries);
    Ok(())
}

/// The refusal of a `scores: true` request to a route that returns none ([`UNSUPPORTED`]), a 400
/// `scores_unsupported_route` naming the route; every other request passes. A body that does not
/// spell `"scores"` is not parsed here.
pub(super) fn route_refusal(route: &str, req: &Request) -> Result<(), ApiError> {
    if !UNSUPPORTED.contains(&route)
        || !std::str::from_utf8(&req.body).is_ok_and(|text| text.contains("\"scores\""))
    {
        return Ok(());
    }
    // A body that is no JSON object is the route's own error to name.
    let Ok(Value::Object(b)) = serde_json::from_slice::<Value>(&req.body) else {
        return Ok(());
    };
    if !requested(&b)? {
        return Ok(());
    }
    Err(refusal(
        "scores_unsupported_route",
        format!(
            "POST {route} does not return scores: send the request to POST /v1/chat/completions \
             or POST /v1/messages with a response_format of type json_schema, or a tool_choice \
             that forces a call"
        ),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{Value, json};

    use super::super::systemone::tests::{Rows, Rule, byte, first};
    use super::super::testserve::{mock_config, roundtrip, spawn_with};
    use crate::api::ServerConfig;
    use crate::engine::{Engine, EngineError, Tokenizer};
    use crate::mock::MockTokenizer;
    use crate::script::{ScriptFilter, ScriptSet};

    /// The vocabulary of the byte-level mock: its six specials and a token a byte.
    pub(super) fn n_vocab() -> usize {
        MockTokenizer.n_vocab()
    }

    /// An engine that counts the calls the server makes of it.
    pub(super) struct Counting {
        pub(super) rows: Rows,
        pub(super) nexts: Arc<AtomicUsize>,
        pub(super) prefills: Arc<AtomicUsize>,
    }

    impl Engine for Counting {
        fn tokenizer(&self) -> Arc<dyn Tokenizer> {
            self.rows.tokenizer()
        }

        fn prefill(&mut self, ids: &[u32]) -> Result<(), EngineError> {
            self.prefills.fetch_add(1, Ordering::SeqCst);
            self.rows.prefill(ids)
        }

        fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
            self.nexts.fetch_add(1, Ordering::SeqCst);
            self.rows.next(last, out)
        }

        fn reset(&mut self) -> Result<(), EngineError> {
            self.rows.reset()
        }

        fn ctx_max(&self) -> usize {
            self.rows.ctx_max()
        }

        fn describe(&self) -> String {
            "counting rows".to_owned()
        }
    }

    /// The enum of the tests: three options that begin with three different bytes.
    pub(super) const LABELS: [&str; 3] = ["billing", "technical", "other"];

    /// A schema of one string enum property `key` over `options`.
    pub(super) fn schema_of(key: &str, options: &[&str]) -> Value {
        json!({"type": "object", "properties": {key: {"type": "string", "enum": options}},
               "required": [key]})
    }

    /// The chat body for `schema`, with `extra`'s fields beside the request's own.
    pub(super) fn chat(schema: &Value, extra: Value) -> Value {
        let mut body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "schema": schema}},
        });
        if let (Some(b), Some(e)) = (body.as_object_mut(), extra.as_object()) {
            b.extend(e.clone());
        }
        body
    }

    /// The row after `"label": "`: the three options' tokens at `logits` and the token of `zzz`,
    /// which the schema does not allow, at 2.0.
    pub(super) fn label_rows(logits: [f32; 3]) -> Vec<Rule> {
        vec![(
            "\"label\": \"".into(),
            vec![
                (first(LABELS[0]), logits[0]),
                (first(LABELS[1]), logits[1]),
                (first(LABELS[2]), logits[2]),
                (first("zzz"), 2.0),
            ],
        )]
    }

    pub(super) fn server(
        engine: Box<dyn Engine>,
        filter: Option<ScriptFilter>,
    ) -> std::net::SocketAddr {
        let (addr, _state, _end) = spawn_with(engine, mock_config(), filter);
        addr
    }

    /// One POST to a fresh server over [`Rows`] of `rules`: the status and the JSON body.
    pub(super) fn post(rules: &[Rule], path: &str, body: &Value) -> (u16, Value) {
        post_on(mock_config(), rules, path, body)
    }

    /// [`post`] on a server of `config`.
    pub(super) fn post_on(
        config: ServerConfig,
        rules: &[Rule],
        path: &str,
        body: &Value,
    ) -> (u16, Value) {
        let (addr, _state, _end) = spawn_with(Box::new(Rows::new(rules)), config, None);
        let (status, text) = roundtrip(addr, "POST", path, &[], &body.to_string());
        let v = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
        (status, v)
    }

    /// The configuration that serves Qwen3.8's template, whose tool-call markup the server parses.
    pub(super) fn qwen_config() -> ServerConfig {
        ServerConfig {
            chat_template: include_str!("../tests/fixtures/qwen38-chat-template.jinja").to_owned(),
            ..mock_config()
        }
    }

    pub(super) fn softmax(l: &[f64]) -> Vec<f64> {
        let max = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = l.iter().map(|x| (x - max).exp()).sum();
        l.iter().map(|x| (x - max).exp() / sum).collect()
    }

    /// The options' share of a row that holds `options` and `outside` raised and every other id
    /// at -8, of `n_vocab` ids: by hand, in f64.
    pub(super) fn share(options: &[f64], outside: &[f64], n_vocab: usize) -> f64 {
        let raised: Vec<f64> = options.iter().chain(outside).copied().collect();
        let rest = (n_vocab - raised.len()) as f64 * (-8.0f64).exp();
        let z: f64 = raised.iter().map(|x| x.exp()).sum::<f64>() + rest;
        options.iter().map(|x| x.exp()).sum::<f64>() / z
    }

    pub(super) fn close(got: &Value, want: f64, what: &str) {
        let got = got.as_f64().unwrap_or_else(|| panic!("{what}: {got}"));
        assert!((got - want).abs() < 1e-6, "{what}: {got} against {want}");
    }

    /// The options of an entry: labels, logits and `p`.
    pub(super) fn options(entry: &Value) -> Vec<(String, f64, f64)> {
        entry["options"]
            .as_array()
            .unwrap_or_else(|| panic!("{entry}"))
            .iter()
            .map(|o| {
                (
                    o["label"].as_str().unwrap().to_owned(),
                    o["logit"].as_f64().unwrap(),
                    o["p"].as_f64().unwrap(),
                )
            })
            .collect()
    }

    /// `p` is the softmax of the options' logits and sums to 1, `mass` the options' share of
    /// the row that holds a fourth token the schema does not allow, both by hand; the entry
    /// names its field, its basis and the option the reply took.
    #[test]
    fn p_is_the_options_softmax_and_mass_their_share_of_the_whole_row() {
        let logits = [3.0f32, 1.0, 0.0];
        let (status, got) = post(
            &label_rows(logits),
            "/v1/chat/completions",
            &chat(&schema_of("label", &LABELS), json!({"scores": true})),
        );
        assert_eq!(status, 200, "{got}");
        let choice = &got["choices"][0];
        assert_eq!(
            choice["message"]["content"], "{\"label\": \"billing\"}",
            "{got}"
        );
        let scores = choice["scores"]
            .as_array()
            .unwrap_or_else(|| panic!("{got}"));
        assert_eq!(scores.len(), 1, "{got}");
        let e = &scores[0];
        assert_eq!(e["field"], "/label");
        assert_eq!(e["kind"], "enum");
        assert_eq!(
            e["exact"], false,
            "billing, technical and other are several tokens each"
        );
        assert_eq!(e["basis"], "engine_row");
        assert_eq!(e["picked"], "billing");
        let want_p = softmax(&logits.map(f64::from));
        let opts = options(e);
        assert_eq!(opts.len(), 3);
        let mut total = 0.0;
        for (k, (label, logit, p)) in opts.iter().enumerate() {
            assert_eq!(label, LABELS[k], "the options in the schema's order");
            assert_eq!(
                *logit,
                f64::from(logits[k]),
                "{label}: the engine's own logit"
            );
            assert!(
                (p - want_p[k]).abs() < 1e-6,
                "{label}: {p} against {}",
                want_p[k]
            );
            total += p;
        }
        assert!((total - 1.0).abs() < 1e-6, "p sums to {total}");
        let want = share(&logits.map(f64::from), &[2.0], n_vocab());
        close(&e["mass"], want, "mass");
        assert!(want < 0.9, "the row holds mass outside the options: {want}");
    }

    /// The request that asks for scores makes the engine calls the jump arm makes: one prompt
    /// call (its prefill and the step of its last id), and no decode step after it for a
    /// one-decision schema, where a request that reads every row (`logprobs`) steps the whole
    /// answer.
    #[test]
    fn a_request_with_scores_keeps_the_jump_arm() {
        let run = |extra: Value| {
            let (nexts, prefills) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let engine = Counting {
                rows: Rows::new(&label_rows([3.0, 1.0, 0.0])),
                nexts: Arc::clone(&nexts),
                prefills: Arc::clone(&prefills),
            };
            let addr = server(Box::new(engine), None);
            let body = chat(&schema_of("label", &LABELS), extra);
            let (status, text) =
                roundtrip(addr, "POST", "/v1/chat/completions", &[], &body.to_string());
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(status, 200, "{v}");
            (
                v,
                nexts.load(Ordering::SeqCst),
                prefills.load(Ordering::SeqCst),
            )
        };
        let (v, nexts, prefills) = run(json!({"scores": true}));
        let c = &v["timings"]["constrained"];
        assert_eq!(c["arm"], "jump", "{v}");
        assert_eq!(
            (c["next_calls"].as_u64(), c["next_after_calls"].as_u64()),
            (Some(0), Some(0)),
            "{v}"
        );
        assert_eq!(c["decisions"], 1, "{v}");
        assert_eq!(
            (nexts, prefills),
            (1, 1),
            "one prompt call, no decode step: {v}"
        );
        // The instrument: the step arm of the same answer is many engine steps.
        let (control, nexts, _) = run(json!({"logprobs": true}));
        assert_eq!(
            control["timings"]["constrained"]["arm"], "step",
            "{control}"
        );
        assert!(nexts > 10, "the step arm steps the answer's ids: {nexts}");
    }

    /// `scores` without a schema is refused by name, whatever else it is without: no
    /// `response_format`, `json_object` (no enum), a schema whose enums hold one option, and a
    /// `tool_choice: auto` that waits for the model's call; a value that is not a boolean is a
    /// 400 naming the field; `false` asks for nothing.
    #[test]
    fn scores_need_a_schema_with_a_choice() {
        let scored = |mut body: Value| {
            body["scores"] = json!(true);
            post_on(
                qwen_config(),
                &label_rows([3.0, 1.0, 0.0]),
                "/v1/chat/completions",
                &body,
            )
        };
        let plain = json!({"messages": [{"role": "user", "content": "hi"}]});
        let object = json!({"messages": [{"role": "user", "content": "hi"}],
                            "response_format": {"type": "json_object"}});
        let lone = chat(&schema_of("label", &["billing"]), json!({}));
        let auto = json!({"messages": [{"role": "user", "content": "hi"}],
                          "tools": [{"type": "function", "function": {"name": "f",
                              "parameters": schema_of("label", &LABELS)}}]});
        for (name, body) in [
            ("none", plain.clone()),
            ("json_object", object),
            ("one option", lone),
            ("auto", auto),
        ] {
            let (status, v) = scored(body);
            assert_eq!(status, 400, "{name}: {v}");
            assert_eq!(v["error"]["type"], "scores_need_schema", "{name}: {v}");
            assert_eq!(v["error"]["param"], "scores", "{name}: {v}");
        }
        let mut bad = plain.clone();
        bad["scores"] = json!("yes");
        let (status, v) = post(&[], "/v1/chat/completions", &bad);
        assert_eq!(status, 400, "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert!(
            v["error"]["message"].as_str().unwrap().contains("scores"),
            "{v}"
        );
        for off in [json!(false), Value::Null] {
            let mut body = plain.clone();
            body["scores"] = off;
            let (status, v) = post(&[], "/v1/chat/completions", &body);
            assert_eq!(status, 200, "{v}");
            assert!(v["choices"][0].get("scores").is_none(), "{v}");
        }
    }

    /// Options that begin with the same token and part after it are a chain of picks, refused
    /// by name before the model runs, the message naming two of them and the way out; options
    /// that share a leading run and part at the next token are one pick, scored over the row
    /// after the run.
    #[test]
    fn options_told_apart_by_more_than_one_pick_are_refused_naming_two() {
        let (nexts, prefills) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let engine = Counting {
            rows: Rows::new(&[]),
            nexts: Arc::clone(&nexts),
            prefills: Arc::clone(&prefills),
        };
        let addr = server(Box::new(engine), None);
        let body = chat(
            &schema_of("dept", &["d", "ab", "ac"]),
            json!({"scores": true}),
        );
        let (status, text) =
            roundtrip(addr, "POST", "/v1/chat/completions", &[], &body.to_string());
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(status, 400, "{v}");
        assert_eq!(v["error"]["type"], "scores_not_one_pick", "{v}");
        assert_eq!(v["error"]["param"], "scores", "{v}");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(
            m.contains("\"ab\" and \"ac\"") && m.contains("\"dept\""),
            "{m}"
        );
        assert!(m.contains("short distinct labels"), "{m}");
        assert_eq!(
            (
                nexts.load(Ordering::SeqCst),
                prefills.load(Ordering::SeqCst)
            ),
            (0, 0),
            "refused before the model ran"
        );
        // The same options without scores are served: only the scores need one pick.
        let body = chat(&schema_of("dept", &["d", "ab", "ac"]), json!({}));
        let (status, v) = post(&[], "/v1/chat/completions", &body);
        assert_eq!(status, 200, "{v}");

        let rows: Vec<Rule> = vec![(
            "\"dept\": \"refund_".into(),
            vec![(first("full"), 2.0), (first("part"), 0.0)],
        )];
        let body = chat(
            &schema_of("dept", &["refund_part", "refund_full"]),
            json!({"scores": true}),
        );
        let (status, v) = post(&rows, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "{v}");
        let e = &v["choices"][0]["scores"][0];
        assert_eq!(e["picked"], "refund_full", "{v}");
        let want = softmax(&[0.0, 2.0]);
        let opts = options(e);
        assert_eq!(opts[0].0, "refund_part");
        assert!(
            (opts[0].2 - want[0]).abs() < 1e-6 && (opts[1].2 - want[1]).abs() < 1e-6,
            "{e}"
        );
    }

    /// A schema of an enum, an integer enum and a boolean: three entries in the reply's order,
    /// each with its own field, labels and row.
    #[test]
    fn each_enum_decision_is_an_entry_in_the_replys_order() {
        let schema = json!({"type": "object", "properties": {
            "department": {"type": "string", "enum": LABELS},
            "urgency": {"type": "integer", "enum": [0, 1, 2]},
            "outage": {"type": "boolean"},
        }, "required": ["department", "urgency", "outage"]});
        let rows: Vec<Rule> = vec![
            (
                "\"department\": \"".into(),
                vec![
                    (first("billing"), 0.0),
                    (first("technical"), 2.0),
                    (first("other"), 1.0),
                ],
            ),
            (
                "\"urgency\": ".into(),
                vec![(first("0"), 0.0), (first("1"), 1.0), (first("2"), 0.5)],
            ),
            (
                "\"outage\": ".into(),
                vec![(first("true"), 1.0), (first("false"), -1.0)],
            ),
        ];
        let (status, got) = post(
            &rows,
            "/v1/chat/completions",
            &chat(&schema, json!({"scores": true})),
        );
        assert_eq!(status, 200, "{got}");
        let said: Value =
            serde_json::from_str(got["choices"][0]["message"]["content"].as_str().unwrap())
                .unwrap();
        assert_eq!(
            said,
            json!({"department": "technical", "urgency": 1, "outage": true})
        );
        let scores = got["choices"][0]["scores"].as_array().unwrap();
        assert_eq!(scores.len(), 3, "{got}");
        let fields: Vec<&str> = scores
            .iter()
            .map(|e| e["field"].as_str().unwrap())
            .collect();
        assert_eq!(fields, ["/department", "/urgency", "/outage"]);
        let picked: Vec<&str> = scores
            .iter()
            .map(|e| e["picked"].as_str().unwrap())
            .collect();
        assert_eq!(picked, ["technical", "1", "true"]);
        for (e, want) in
            scores
                .iter()
                .zip([vec![0.0f64, 2.0, 1.0], vec![0.0, 1.0, 0.5], vec![1.0, -1.0]])
        {
            let p = softmax(&want);
            for (k, (_, logit, got_p)) in options(e).iter().enumerate() {
                assert_eq!(*logit, want[k]);
                assert!((got_p - p[k]).abs() < 1e-6, "{e}");
            }
        }
        let labels: Vec<String> = options(&scores[2]).into_iter().map(|o| o.0).collect();
        assert_eq!(labels, ["true", "false"]);
        let bare = share(&[0.0, 2.0, 1.0], &[], n_vocab());
        close(&scores[0]["mass"], bare, "mass of the first decision");
    }

    /// The `data:` objects of a chat stream, in order, `[DONE]` left out.
    pub(super) fn chunks(text: &str) -> Vec<Value> {
        text.split("\n\n")
            .filter_map(|f| f.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("{e}: {d}")))
            .collect()
    }

    /// A stream carries the scores once, on the choice's finishing chunk (`finish_reason` set),
    /// and no earlier chunk and no usage chunk carries them.
    #[test]
    fn a_stream_carries_the_scores_once_on_the_finishing_chunk() {
        let addr = server(Box::new(Rows::new(&label_rows([3.0, 1.0, 0.0]))), None);
        let body = chat(
            &schema_of("label", &LABELS),
            json!({"scores": true, "stream": true, "stream_options": {"include_usage": true}}),
        );
        let (status, text) =
            roundtrip(addr, "POST", "/v1/chat/completions", &[], &body.to_string());
        assert_eq!(status, 200, "{text}");
        let all = chunks(&text);
        let carrying: Vec<usize> = all
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c["choices"]
                    .get(0)
                    .is_some_and(|ch| ch.get("scores").is_some())
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(carrying.len(), 1, "{text}");
        let finishing = &all[carrying[0]]["choices"][0];
        assert_eq!(finishing["finish_reason"], "stop", "{text}");
        assert_eq!(finishing["scores"][0]["picked"], "billing", "{text}");
        let after = &all[carrying[0] + 1..];
        assert!(
            after
                .iter()
                .all(|c| c.get("scores").is_none() && c["choices"].as_array().unwrap().is_empty()),
            "{text}"
        );
        assert!(
            after.last().is_some_and(|c| c.get("usage").is_some()),
            "{text}"
        );
        // The same scores as the request that is not streamed.
        let (_, whole) = post(
            &label_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(&schema_of("label", &LABELS), json!({"scores": true})),
        );
        assert_eq!(finishing["scores"], whole["choices"][0]["scores"]);
    }

    /// `n` choices are scored one by one: each choice's `scores` holds its own decisions, none
    /// of another's and none lost to another's walk starting.
    #[test]
    fn each_of_n_choices_is_scored_by_its_own_decisions() {
        let (status, got) = post(
            &label_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(
                &schema_of("label", &LABELS),
                json!({"scores": true, "n": 2}),
            ),
        );
        assert_eq!(status, 200, "{got}");
        let choices = got["choices"].as_array().unwrap();
        assert_eq!(choices.len(), 2, "{got}");
        for c in choices {
            assert_eq!(c["scores"].as_array().map(Vec::len), Some(1), "{got}");
            assert_eq!(c["scores"][0]["picked"], "billing", "{got}");
        }
        assert_eq!(choices[0]["scores"], choices[1]["scores"]);
    }

    /// The scores are the engine's row: a `logit_bias` that moves the pick, a `temperature` with
    /// its seed and `top_p`, and the output-language filter that blocks an option change what
    /// the reply took and nothing the scores say.
    #[test]
    fn the_scores_are_the_engine_row_before_bias_filter_and_temperature() {
        let rows = label_rows([1.0, 3.0, 0.0]);
        let base = |extra: Value| {
            let mut e = json!({"scores": true});
            e.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let (status, v) = post(
                &rows,
                "/v1/chat/completions",
                &chat(&schema_of("label", &LABELS), e),
            );
            assert_eq!(status, 200, "{v}");
            v["choices"][0]["scores"][0].clone()
        };
        let plain = base(json!({}));
        assert_eq!(plain["picked"], "technical");
        let biased = base(json!({"logit_bias": {byte(b'o').to_string(): 100}}));
        assert_eq!(
            biased["picked"], "other",
            "the bias steers the pick: {biased}"
        );
        let hot = base(json!({"temperature": 0.3, "seed": 5, "top_p": 0.9}));
        for (name, e) in [("logit_bias", &biased), ("temperature", &hot)] {
            assert_eq!(e["options"], plain["options"], "{name}");
            assert_eq!(e["mass"], plain["mass"], "{name}");
        }
        // The filter: a Han option under `ko` is never the pick, its score is the model's own.
        let rows = vec![(
            "\"label\": \"".to_owned(),
            vec![(first("问题"), 2.0), (first("billing"), 0.0)],
        )];
        let body = chat(
            &schema_of("label", &["问题", "billing"]),
            json!({"scores": true}),
        );
        let ask = |filter: Option<ScriptFilter>| {
            let addr = server(Box::new(Rows::new(&rows)), filter);
            let (status, text) =
                roundtrip(addr, "POST", "/v1/chat/completions", &[], &body.to_string());
            assert_eq!(status, 200, "{text}");
            let v: Value = serde_json::from_str(&text).unwrap();
            v["choices"][0]["scores"][0].clone()
        };
        let off = ask(None);
        assert_eq!(off["picked"], "问题", "{off}");
        let on = ask(Some(ScriptFilter::new(ScriptSet::KOREAN)));
        assert_eq!(on["picked"], "billing", "the filter steers the pick: {on}");
        assert_eq!(on["options"], off["options"]);
        assert_eq!(on["mass"], off["mass"]);
    }

    /// A request without `scores` is the response a server without this field wrote: the whole
    /// answer and the stream, recorded on main before the field existed, with the id, the
    /// timestamp and the timings (which differ run to run) left out, key by key in order.
    #[test]
    fn a_request_without_scores_is_the_recorded_response() {
        let rows = label_rows([3.0, 1.0, 0.0]);
        let body = chat(&schema_of("label", &LABELS), json!({"seed": 1}));
        let scrub = |mut v: Value| {
            for k in ["id", "created", "timings"] {
                v.as_object_mut().unwrap().shift_remove(k);
            }
            v.to_string()
        };
        let (status, whole) = post(&rows, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "{whole}");
        assert_eq!(
            scrub(whole),
            concat!(
                r#"{"choices":[{"finish_reason":"stop","index":0,"message":{"role":"assistant","#,
                r#""content":"{\"label\": \"billing\"}"}}],"model":"mock","object":"chat.completion","#,
                r#""usage":{"completion_tokens":21,"prompt_tokens":21,"total_tokens":42,"#,
                r#""prompt_tokens_details":{"cached_tokens":0}}}"#,
            )
        );
        let mut streamed = body;
        streamed["stream"] = json!(true);
        let addr = server(Box::new(Rows::new(&rows)), None);
        let (status, text) = roundtrip(
            addr,
            "POST",
            "/v1/chat/completions",
            &[],
            &streamed.to_string(),
        );
        assert_eq!(status, 200, "{text}");
        let got: Vec<String> = chunks(&text).into_iter().map(scrub).collect();
        let chunk = |delta: &str| {
            format!(
                r#"{{"choices":[{{"finish_reason":null,"index":0,"delta":{delta}}}],"model":"mock","object":"chat.completion.chunk"}}"#
            )
        };
        let mut want = vec![chunk(r#"{"role":"assistant","content":null}"#)];
        want.extend(
            "{\"label\": \"billing\"}"
                .chars()
                .map(|c| chunk(&json!({"content": c.to_string()}).to_string())),
        );
        want.push(
            r#"{"choices":[{"finish_reason":"stop","index":0,"delta":{}}],"model":"mock","object":"chat.completion.chunk"}"#
                .to_owned(),
        );
        assert_eq!(got, want);
    }

    /// A choice made among the branches of an `anyOf` (a nullable enum) is made while two programs
    /// are alive: no one row scores it, and the reply that made it is refused by name, never
    /// given with an entry fewer than it decided.
    #[test]
    fn a_decision_among_open_branches_is_refused_by_name() {
        let schema = json!({"type": "object", "properties": {"label": {"anyOf": [
            {"type": "string", "enum": LABELS}, {"type": "null"}]}}, "required": ["label"]});
        let (status, got) = post(
            &label_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(&schema, json!({"scores": true})),
        );
        assert_eq!(status, 400, "{got}");
        assert_eq!(got["error"]["type"], "scores_not_one_pick", "{got}");
        assert!(
            got["error"]["message"].as_str().unwrap().contains("anyOf"),
            "{got}"
        );
        let (status, got) = post(
            &label_rows([3.0, 1.0, 0.0]),
            "/v1/chat/completions",
            &chat(&schema, json!({})),
        );
        assert_eq!(status, 200, "{got}");
    }

    /// The Messages route: a forced tool call whose input schema holds the enum is scored, at the
    /// message's top level, and a stream carries the same scores once, on `message_delta`. The
    /// field is read off Qwen's `<parameter=label>` markup.
    #[test]
    fn the_messages_route_carries_scores_at_the_top_level() {
        let rows: Vec<Rule> = vec![(
            "<parameter=label>\n".into(),
            vec![
                (first("billing"), 3.0),
                (first("technical"), 1.0),
                (first("other"), 0.0),
            ],
        )];
        let config = qwen_config();
        let body = json!({
            "model": "m", "max_tokens": 200, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "classify", "description": "Classify",
                       "input_schema": schema_of("label", &LABELS)}],
            "tool_choice": {"type": "tool", "name": "classify"},
            "scores": true,
        });
        let (addr, _state, _end) = spawn_with(Box::new(Rows::new(&rows)), config, None);
        let (status, text) = roundtrip(addr, "POST", "/v1/messages", &[], &body.to_string());
        assert_eq!(status, 200, "{text}");
        let whole: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            whole["content"][0]["input"],
            json!({"label": "billing"}),
            "{whole}"
        );
        let e = &whole["scores"][0];
        assert_eq!(
            (&e["field"], &e["picked"], &e["basis"]),
            (&json!("/label"), &json!("billing"), &json!("engine_row")),
            "{whole}"
        );
        let want_p = softmax(&[3.0, 1.0, 0.0]);
        for (k, (_, _, p)) in options(e).iter().enumerate() {
            assert!((p - want_p[k]).abs() < 1e-6, "{e}");
        }
        close(&e["mass"], share(&[3.0, 1.0, 0.0], &[], n_vocab()), "mass");

        let mut streamed = body.clone();
        streamed["stream"] = json!(true);
        let (status, text) = roundtrip(addr, "POST", "/v1/messages", &[], &streamed.to_string());
        assert_eq!(status, 200, "{text}");
        let frames: Vec<Value> = text
            .split("\n\n")
            .filter_map(|f| f.split_once("data: ").map(|(_, d)| d))
            .map(|d| serde_json::from_str(d).unwrap_or_else(|e| panic!("{e}: {d}")))
            .collect();
        let with: Vec<&Value> = frames
            .iter()
            .filter(|f| f.get("scores").is_some())
            .collect();
        assert_eq!(with.len(), 1, "{text}");
        assert_eq!(with[0]["type"], "message_delta", "{text}");
        assert_eq!(with[0]["scores"], whole["scores"], "{text}");
        // Without the field the message is as before: no `scores` key.
        let mut plain = body;
        plain.as_object_mut().unwrap().remove("scores");
        let (status, text) = roundtrip(addr, "POST", "/v1/messages", &[], &plain.to_string());
        assert_eq!(status, 200, "{text}");
        assert!(
            serde_json::from_str::<Value>(&text)
                .unwrap()
                .get("scores")
                .is_none()
        );
        // And the forced tool is a schema constraint, a plain message is not.
        let none = json!({"model": "m", "max_tokens": 20, "scores": true,
                          "messages": [{"role": "user", "content": "hi"}]});
        let (status, text) = roundtrip(addr, "POST", "/v1/messages", &[], &none.to_string());
        assert_eq!(status, 400, "{text}");
        let refused: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(refused["error"]["type"], "scores_need_schema", "{text}");
    }
}

#[cfg(test)]
#[path = "scores/follow_ups.rs"]
mod follow_ups;
