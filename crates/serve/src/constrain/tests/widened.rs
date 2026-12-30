//! A `tool_choice: auto` request whose tools reach outside the subset the
//! compiler serves: the watched program widens the node and holds the rest.

use super::*;
use crate::qwenxml::{RawText, StringReads};

/// Every format whose call a watch holds.
pub(in crate::constrain) const WATCHED: [ToolFormat; 14] = [
    ToolFormat::Hermes,
    QWEN,
    QWEN_CODER,
    QWEN_COMPACT,
    GLM,
    LINES,
    SOLAR,
    HY4,
    HY41,
    ToolFormat::Dsml(Spelling::Joined),
    ToolFormat::Dsml(Spelling::Spaced),
    ToolFormat::Mistral,
    ToolFormat::ErnieXml,
    ToolFormat::ErgoCall,
];

/// The tools a coding agent sends beside its connected servers' own: thirty,
/// with the keywords such sets use (`pattern`, `format`, `minimum`, `oneOf`,
/// `$ref`, arrays and objects that say nothing of what they hold).
pub(crate) fn agent_tools() -> Value {
    serde_json::from_str(include_str!("../../../tests/fixtures/agent-tools.json"))
        .expect("the fixture is JSON")
}

/// What `tools` under `tool_choice` ask for.
pub(in crate::constrain) fn asked(
    (tok, vocab): (&Arc<dyn Tokenizer>, &Arc<Vocab>),
    format: ToolFormat,
    tools: &Value,
    tool_choice: &str,
) -> Result<super::super::Asked, Refusal> {
    super::super::request(
        json!({"tools": tools, "tool_choice": tool_choice})
            .as_object()
            .expect("a body"),
        &Ask {
            tok: &**tok,
            vocab,
            format,
            think: ThinkTags::THINK,
        },
    )
}

/// `v` as the compiler writes JSON: one space after a comma and a colon.
pub(super) fn spaced(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(spaced).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => {
            let members: Vec<String> = o
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::from(k.as_str()), spaced(v)))
                .collect();
            format!("{{{}}}", members.join(", "))
        }
        scalar => scalar.to_string(),
    }
}

/// The calls of `f` in `format`'s markup that may write `args`: every string
/// among them as raw text, every value as JSON, and that with its `<` escaped,
/// each text once.
fn spellings(format: ToolFormat, args: &Map<String, Value>) -> Vec<String> {
    /// A value's text and whether it is raw.
    type Way = fn(&Value) -> (String, bool);
    let mut order: Vec<&String> = args.keys().collect();
    if format == ToolFormat::ErnieXml {
        order.sort();
    }
    let raw = |v: &Value| match v {
        Value::String(s) => (s.clone(), true),
        v => (spaced(v), false),
    };
    let json = |v: &Value| (spaced(v), false);
    let escaped = |v: &Value| (spaced(v).replace('<', "\\u003c"), false);
    let ways: [Way; 3] = [raw, json, escaped];
    let mut texts = ways
        .map(|way| {
            let texts: Vec<(&str, (String, bool))> =
                order.iter().map(|k| (k.as_str(), way(&args[*k]))).collect();
            let members: Vec<(&str, &str, bool)> = texts
                .iter()
                .map(|(k, (v, text))| (*k, v.as_str(), *text))
                .collect();
            let text = written_call(format, "f", &members);
            match format {
                // The template's own empty line for a call of no parameters.
                ToolFormat::Dsml(_) if members.is_empty() => text.replace("\">\n</", "\">\n\n</"),
                _ => text,
            }
        })
        .to_vec();
    texts.dedup();
    texts
}

/// The arguments the request's own parser reads from the one call in `text`.
pub(super) fn read_back(format: ToolFormat, tools: &Value, text: &str) -> Result<Value, String> {
    let mut p = parser(format, tools);
    p.try_push(text, &[])
        .and_then(|_| p.try_finish())
        .map_err(|e| e.to_string())?;
    match p.message().calls.as_slice() {
        [call] if call.name == "f" => {
            serde_json::from_str(&call.arguments).map_err(|e| e.to_string())
        }
        other => Err(format!("{other:?}")),
    }
}

/// The tools of a request that may call `f` with `parameters`, or another tool
/// whose name `f` begins.
pub(in crate::constrain) fn tools_of(parameters: &Value) -> Value {
    json!([
        {"type": "function", "function": {"name": "find", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}},
        {"type": "function", "function": {"name": "f", "parameters": parameters}},
    ])
}

/// Holds `args`, arguments valid under `parameters`, to what a request that
/// watches says of them: of the calls that write them and that the format's
/// parser reads back as them, the program admits one, and whatever call it
/// admits the parser reads. The answer is whether the parser reads any.
fn admits(
    (tok, vocab): (&Arc<dyn Tokenizer>, &Arc<Vocab>),
    format: ToolFormat,
    parameters: &Value,
    args: &Value,
) -> Result<bool, String> {
    let tools = tools_of(parameters);
    let c = asked((tok, vocab), format, &tools, "auto")
        .map_err(|e| format!("{format:?} {parameters}: {e}"))?
        .constraint
        .ok_or_else(|| format!("{format:?} {parameters}: not watched"))?;
    let mut read = 0;
    let mut admitted = 0;
    let mut wrote = Vec::new();
    for text in spellings(format, args.as_object().expect("arguments")) {
        let reads = read_back(format, &tools, &text).is_ok_and(|v| v == *args);
        let mut p = params(Some(c.clone()), ThinkEntry::Closed);
        p.n_predict = 4000;
        let want = ids(tok, &format!("hi {text}"));
        let o = run_read(tok, &p, &want).0;
        let taken = o.content == format!("hi {text}");
        if taken {
            read_back(format, &tools, &text)
                .map_err(|e| format!("{format:?} {parameters}: admitted {text}: {e}"))?;
        }
        read += usize::from(reads);
        admitted += usize::from(reads && taken);
        wrote.push(format!("reads {reads}, wrote {}", o.content));
    }
    if read > 0 && admitted == 0 {
        return Err(format!(
            "{format:?} {parameters}: {args} cannot be written: {wrote:#?}"
        ));
    }
    Ok(read > 0)
}

/// A property's schemas outside the subset, each with values valid under it.
fn schemas() -> Vec<(Value, Vec<Value>)> {
    let every = || {
        vec![
            json!("a word"),
            json!("5"),
            json!(5),
            json!(-2.5),
            json!(true),
            json!(null),
            json!([1, "a", {"k": [null, true]}]),
            json!({"k": {"l": [1, 2]}, "m": "n"}),
            json!([]),
            json!({}),
        ]
    };
    vec![
        // Keywords that narrow a type.
        (
            json!({"type": "string", "pattern": "^a", "format": "uri", "minLength": 2}),
            vec![json!("abc"), json!("a: \"b\", {c}")],
        ),
        (
            json!({"type": "string", "maxLength": 5, "pattern": "."}),
            vec![json!("abcde")],
        ),
        (
            json!({"type": "integer", "minimum": 0, "exclusiveMaximum": 10, "multipleOf": 1}),
            vec![json!(7)],
        ),
        (
            json!({"type": "number", "minimum": 0.5, "maximum": 3}),
            vec![json!(2.5), json!(1e-2)],
        ),
        (
            json!({"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3,
                "uniqueItems": true}),
            vec![json!(["a", "b"])],
        ),
        (
            json!({"type": "array", "items": {"type": "integer"}, "contains": {"const": 1}}),
            vec![json!([1, 2])],
        ),
        (
            json!({"type": "object", "properties": {"a": {"type": "integer"}},
                "minProperties": 1, "propertyNames": {"pattern": "^a"}}),
            vec![json!({"a": 1})],
        ),
        // Arrays that do not say what every item is.
        (
            json!({"type": "array"}),
            vec![json!([1, "a", {"k": [null]}]), json!([])],
        ),
        (
            json!({"type": "array", "prefixItems": [{"type": "string"}],
                "items": {"type": "integer"}}),
            vec![json!(["a", 1, 2])],
        ),
        (
            json!({"type": "array", "items": true}),
            vec![json!([{"a": 1}, 2])],
        ),
        (
            json!({"type": "array", "items": {}}),
            vec![json!([{"a": 1}, "b"])],
        ),
        // Objects that take members they do not name.
        (
            json!({"type": "object"}),
            vec![json!({"a": 1, "b": {"c": ["d"]}}), json!({})],
        ),
        (
            json!({"type": "object", "properties": {}}),
            vec![json!({"a": 1})],
        ),
        (
            json!({"type": "object", "additionalProperties": true}),
            vec![json!({"a": 1}), json!({})],
        ),
        (
            json!({"type": "object", "properties": {"a": {"type": "integer"}},
                "additionalProperties": true}),
            vec![json!({"a": 1, "zz": "q"}), json!({"zz": "q"}), json!({})],
        ),
        (
            json!({"type": "object", "properties": {"a": {"type": "integer"},
                "b": {"type": "string"}}, "required": ["b"], "additionalProperties": {}}),
            vec![json!({"b": "x", "a": 1, "zz": [1], "y": null})],
        ),
        (
            json!({"type": "object", "additionalProperties": {"type": "string"}}),
            vec![json!({"K": "v", "L": "w"}), json!({})],
        ),
        (
            json!({"type": "object", "additionalProperties": {"type": "object",
                "additionalProperties": {"type": "array", "items": {"type": "integer"}}}}),
            vec![json!({"a": {"b": [1], "c": []}, "d": {}})],
        ),
        (
            json!({"type": "object", "properties": {}, "required": ["x"],
                "additionalProperties": {"type": "integer"}}),
            vec![json!({"x": 1})],
        ),
        (
            json!({"type": "object", "patternProperties": {"^x-": {"type": "integer"}},
                "additionalProperties": false}),
            vec![json!({"x-a": 1})],
        ),
        (
            json!({"type": "object", "properties": {"a": {"type": "integer"}},
                "anyOf": [{"required": ["a"]}, {"properties": {"b": {"type": "string"}},
                    "required": ["b"]}]}),
            vec![json!({"a": 1}), json!({"b": "x"})],
        ),
        (
            json!({"type": "object", "properties": {"a": {"type": "integer"}},
                "unevaluatedProperties": {"type": "string"}}),
            vec![json!({"a": 1, "b": "x"})],
        ),
        // One of several.
        (
            json!({"oneOf": [{"type": "string"}, {"type": "integer"}]}),
            vec![json!("a"), json!(5)],
        ),
        (
            json!({"oneOf": [
                {"type": "object", "properties": {"kind": {"const": "a"}, "n": {"type": "integer"}},
                    "required": ["kind", "n"]},
                {"type": "object", "properties": {"kind": {"const": "b"}, "s": {"type": "string"}},
                    "required": ["kind"]}]}),
            vec![
                json!({"kind": "a", "n": 1}),
                json!({"kind": "b", "s": "x"}),
                json!({"kind": "b"}),
            ],
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"},
                {"type": "object", "properties": {"a": {"type": "integer"}}}]}),
            vec![json!("a b"), json!(3), json!(null), json!({"a": 1})],
        ),
        (
            json!({"anyOf": [{"type": "integer", "minimum": 1}, {"oneOf": [{"type": "boolean"},
                {"type": "array"}]}]}),
            vec![json!(3), json!(false), json!([null])],
        ),
        (
            json!({"type": ["string", "null"], "minLength": 1}),
            vec![json!("a"), json!(null)],
        ),
        (
            json!({"type": ["integer", "number", "null"]}),
            vec![json!(3), json!(0.5), json!(null)],
        ),
        (
            json!({"type": ["boolean", "null"]}),
            vec![json!(true), json!(null)],
        ),
        (
            json!({"type": ["string", "integer", "array"], "items": {"type": "integer"}}),
            vec![json!("a"), json!(4), json!([4])],
        ),
        (
            json!({"type": ["object", "array"], "properties": {"a": {"type": "integer"}},
                "items": {"type": "string"}}),
            vec![json!({"a": 1}), json!(["x"])],
        ),
        (
            json!({"type": "string", "nullable": true}),
            vec![json!("a"), json!(null)],
        ),
        (
            json!({"type": "integer", "nullable": true}),
            vec![json!(1), json!(null)],
        ),
        // Values listed.
        (
            json!({"enum": [1, "a", null, 2.5, true]}),
            vec![json!(1), json!("a"), json!(null), json!(2.5), json!(true)],
        ),
        (
            json!({"type": ["string", "null"], "enum": ["a", "b", null]}),
            vec![json!("b"), json!(null)],
        ),
        (
            json!({"type": "string", "enum": ["a", "b"], "minLength": 1}),
            vec![json!("b")],
        ),
        (
            json!({"type": "string", "enum": ["read", "readwrite", "re", "read"]}),
            vec![json!("read"), json!("readwrite"), json!("re")],
        ),
        (
            json!({"enum": [1, 10, 100]}),
            vec![json!(1), json!(10), json!(100)],
        ),
        (json!({"enum": ["", "a"]}), vec![json!(""), json!("a")]),
        (
            json!({"enum": ["<a>", "b"]}),
            vec![json!("<a>"), json!("b")],
        ),
        (
            json!({"enum": [{"a": 1}, [2]]}),
            vec![json!({"a": 1}), json!([2])],
        ),
        (json!({"type": "number", "enum": [1, 2]}), vec![json!(2)]),
        (json!({"const": null}), vec![json!(null)]),
        (json!({"const": 2.5}), vec![json!(2.5)]),
        (json!({"const": {"a": [1]}}), vec![json!({"a": [1]})]),
        (
            json!({"type": "string", "enum": ["a", "b"], "nullable": true}),
            vec![json!("a"), json!(null)],
        ),
        // Nothing the compiler reads.
        (json!({}), every()),
        (json!(true), every()),
        (json!({"description": "Any value."}), every()),
        (
            json!({"allOf": [{"minLength": 1}, {"pattern": "."}]}),
            every(),
        ),
        (json!({"not": {"const": 7}}), every()),
        (
            json!({"if": {"type": "string"}, "then": {"minLength": 1}, "else": true}),
            every(),
        ),
        (
            json!({"properties": {"a": {"type": "integer"}}}),
            vec![json!({"a": 1}), json!(3)],
        ),
        (
            json!({"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}}]}),
            vec![json!({"a": 1})],
        ),
        (
            json!({"type": "object", "allOf": [{"properties": {"a": {"type": "integer"}}}]}),
            vec![json!({"a": 1})],
        ),
    ]
}

/// A tool's parameters outside the subset at their root, each with arguments
/// valid under it.
fn roots() -> Vec<(Value, Vec<Value>)> {
    let text = json!({"type": "string"});
    let defs = json!({
        "Text": {"type": "string"},
        "Node": {"type": "object", "properties": {"v": {"type": "integer"},
            "kids": {"type": "array", "items": {"$ref": "#/$defs/Node"}}}, "required": ["v"]},
        "P": {"type": "object", "properties": {"a": {"type": "string"}}},
    });
    vec![
        (
            json!({"type": "object"}),
            vec![json!({"q": "x", "n": 3}), json!({})],
        ),
        (
            json!({"type": "object", "properties": {"a": text}, "required": ["a"],
                "additionalProperties": true}),
            vec![
                json!({"a": "x"}),
                json!({"a": "x", "more": {"k": [1]}, "word": "b c"}),
            ],
        ),
        (
            json!({"type": "object", "properties": {"a": text},
                "additionalProperties": {"type": "integer"}}),
            vec![json!({"a": "x", "n": 4}), json!({"n": 4}), json!({})],
        ),
        (
            json!({"type": "object", "properties": {"a": text},
                "additionalProperties": {"type": ["string", "integer"], "minLength": 1}}),
            vec![json!({"n": "4", "t": "true"}), json!({"n": 4})],
        ),
        (
            json!({"type": "object", "properties": {}, "required": ["x"],
                "additionalProperties": true}),
            vec![json!({"x": 1})],
        ),
        (
            json!({"properties": {"a": text}, "minProperties": 1}),
            vec![json!({"a": "x"})],
        ),
        (
            json!({"type": ["object", "null"], "properties": {"a": text}}),
            vec![json!({"a": "x"}), json!({})],
        ),
        (
            json!({"type": "object", "properties": {"a": text, "b": text},
                "anyOf": [{"required": ["a"]}, {"required": ["b"]}]}),
            vec![json!({"b": "x"}), json!({"a": "x", "b": "y"})],
        ),
        (
            json!({"$ref": "#/$defs/P", "$defs": defs}),
            vec![json!({"a": "x"})],
        ),
        (
            json!({"type": "object", "$defs": defs, "properties": {
                "text": {"$ref": "#/$defs/Text", "minLength": 1},
                "tree": {"$ref": "#/$defs/Node"},
                "either": {"oneOf": [{"$ref": "#/$defs/Text"}, {"$ref": "#/$defs/P"}]},
                "map": {"type": "object", "additionalProperties": {"$ref": "#/$defs/P"}}}}),
            vec![
                json!({"text": "x y"}),
                json!({"tree": {"v": 1, "kids": [{"v": 2, "kids": []}]}}),
                json!({"either": "t"}),
                json!({"either": {"a": "x"}}),
                json!({"map": {"one": {"a": "x"}, "two": {}}}),
            ],
        ),
        (
            json!({"type": "object", "properties": {"a\\b": text, "c d": text}}),
            vec![json!({"a\\b": "x"}), json!({"c d": "x"})],
        ),
        (
            json!({"type": "object", "properties": {"a\"b": text, "c": text}}),
            vec![json!({"a\"b": "x"}), json!({"c": "x"})],
        ),
    ]
}

/// Whether `format`'s parser reads `args` from no spelling of a call. Where the
/// markup writes an argument raw, one whose schema admits a string is text
/// whatever else it admits ([`StringReads`]), an argument the tool does not name
/// by its `additionalProperties`; Qwen's reads a `type: boolean`
/// as one of the two alone and an argument the tool does not name as an error
/// where its schema says it takes none. A name that spells the end of the tag
/// it stands in is no name.
fn unread(format: ToolFormat, parameters: &Value, args: &Value) -> bool {
    let qwen = matches!(format, ToolFormat::QwenXml(_));
    let raw = qwen || matches!(format, ToolFormat::KvMarkup(_) | ToolFormat::ErnieXml);
    let quoted = qwen || matches!(format, ToolFormat::Dsml(_) | ToolFormat::ErnieXml);
    args.as_object().expect("arguments").iter().any(|(k, v)| {
        if quoted && k.contains('"') || raw && k.contains(['<', '>']) {
            return true;
        }
        let named = parameters["properties"].get(k);
        let other = super::super::other_arguments(parameters);
        let Some(schema) = named.or(other) else {
            return qwen;
        };
        let text = StringReads::new()
            .text(schema, parameters)
            .expect("a schema within the reads' bounds");
        raw && match text {
            Some(RawText::Always) => !v.is_string(),
            Some(RawText::OrNull) => !v.is_string() && !v.is_null(),
            None => qwen && named.is_some() && schema["type"] == "boolean" && !v.is_boolean(),
        }
    })
}

/// A value valid under a schema outside the subset is one a watched call may
/// write, in every format, and the format's parser reads the same value back.
/// The other tools and the markup stay held.
#[test]
fn a_value_valid_under_a_widened_schema_can_be_written() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let mut cases: Vec<(Value, Vec<Value>)> = schemas()
        .into_iter()
        .map(|(schema, values)| {
            let parameters = json!({"type": "object", "properties": {"v": schema},
                "required": ["v"]});
            let args = values.into_iter().map(|v| json!({"v": v})).collect();
            (parameters, args)
        })
        .collect();
    cases.extend(roots());
    let faults_of = |format: ToolFormat| -> Vec<String> {
        let held = |parameters: &Value, args: &Value| {
            let read = admits((&tok, &vocab), format, parameters, args)?;
            if read == unread(format, parameters, args) {
                return Err(format!(
                    "{format:?} {parameters}: {args}: its parser reads it: {read}"
                ));
            }
            Ok(())
        };
        cases
            .iter()
            .flat_map(|(parameters, all)| all.iter().map(move |args| held(parameters, args)))
            .filter_map(Result::err)
            .collect()
    };
    let faults: Vec<String> = std::thread::scope(|s| {
        let runs = WATCHED.map(|format| s.spawn(move || faults_of(format)));
        runs.into_iter()
            .flat_map(|run| run.join().expect("a format's cases"))
            .collect()
    });
    let n = faults.len();
    assert!(faults.is_empty(), "{n} faults:\n{}", faults.join("\n"));
}

/// An engine that opens a call and then writes whatever it is let to: each row
/// after `lead` favours ids at random, the bytes a call's markup and its JSON
/// are made of above the others, now and then `tail`, what follows a call's last
/// value, from its first id to its last, and the end above all.
struct Dice {
    tok: Arc<dyn Tokenizer>,
    lead: Vec<u32>,
    tail: Vec<u32>,
    /// The next id of `tail`; its length between two of them.
    at: usize,
    k: usize,
    state: u64,
}

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state % n
    }
}

impl Engine for Dice {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tok)
    }
    fn prefill(&mut self, _ids: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }
    fn next(&mut self, _last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        let n = self.tok.n_vocab();
        let mut row: Vec<f32> = (0..n).map(|_| self.below(1000) as f32).collect();
        for b in b"\"\"\"\"<>/{}[]:,\\0-e" {
            row[BYTES as usize + usize::from(*b)] += self.below(1500) as f32;
        }
        if self.at == self.tail.len() && self.below(24) == 0 {
            self.at = 0;
        }
        if let Some(&id) = self.tail.get(self.at) {
            row[id as usize] = 7500.0;
            self.at += 1;
        }
        row[self.tok.eos() as usize] = 8000.0;
        if let Some(&id) = self.lead.get(self.k) {
            row[id as usize] = 9000.0;
        }
        self.k += 1;
        let best = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b]));
        if let Some(out) = out {
            out.copy_from_slice(&row);
        }
        Ok(u32::try_from(best.expect("a vocabulary")).expect("an id"))
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.k = 0;
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        4096
    }
    fn describe(&self) -> String {
        "dice".to_owned()
    }
}

/// Whether a tool's parameters let a call write an argument they do not name.
fn takes_others(tool: &Value) -> bool {
    super::super::other_arguments(&tool["function"]["parameters"]).is_some()
}

/// Opens a call in `format` under `c`, `tools`' program, `seeds` times and lets
/// a [`Dice`] write up to `n_predict` tokens: the format's parser reads what it
/// wrote, a call of one of the tools or one the limit cut. How many calls were
/// written whole.
fn roll(
    tok: &Arc<dyn Tokenizer>,
    format: ToolFormat,
    tools: &Value,
    c: &Constraint,
    (seeds, n_predict): (u64, i64),
) -> usize {
    let opener = format
        .call_parts(&[], super::super::CallMode::Watched)
        .expect("a format with a call")
        .opener
        .expect("an opener");
    let names: Vec<&Value> = tools
        .as_array()
        .expect("tools")
        .iter()
        .map(|t| &t["function"]["name"])
        .collect();
    let call = written_call(format, "f", &[("v", "@", false)]);
    let (_, tail) = call.split_once('@').expect("a call's value");
    let tail = ids(tok, tail);
    let mut whole = 0;
    for seed in 1..=seeds {
        let mut p = params(Some(c.clone()), ThinkEntry::Closed);
        p.n_predict = n_predict;
        let mut slot = Slot::new(Box::new(Dice {
            tok: Arc::clone(tok),
            lead: ids(tok, &format!("hi {opener}")),
            at: tail.len(),
            tail: tail.clone(),
            k: 0,
            state: 0x9e37_79b9_7f4a_7c15 ^ (seed << 40),
        }))
        .schema_jump(false);
        let o = generate(
            &mut slot,
            &sampling::reference_factory(),
            &tok.encode("hi"),
            &p,
            &mut |_| Ok(()),
            &mut |_| {},
            &mut Timings::default(),
        )
        .expect("a generation");
        let cut = o.stop == StopKind::Limit;
        let mut m = parser(format, tools);
        m.try_push(&o.content, &o.specials)
            .and_then(|_| m.try_finish_at(cut))
            .unwrap_or_else(|e| panic!("{format:?} {seed}: {e}: {}", o.content));
        for call in &m.message().calls {
            assert!(
                names.iter().any(|name| **name == call.name.as_str()),
                "{format:?} {seed}: {call:?}"
            );
        }
        whole += usize::from(!cut && !m.message().calls.is_empty());
    }
    whole
}

/// Whatever a model writes once it opens a call of an agent's tools, the
/// format's parser reads, the tools that take arguments they do not name among
/// them: GLM's, Qwen's and ERNIE's scans refuse an argument a call writes twice.
/// Mutant: an undeclared name's repeat let through ([`Names::read`]).
///
/// [`Names::read`]: super::super::set::Names::read
#[test]
fn no_call_of_an_agents_tools_can_break_the_markup() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let run = |format: ToolFormat| {
        let tools = agent_tools();
        assert!(tools.as_array().expect("tools").iter().any(takes_others));
        let asked = asked((&tok, &vocab), format, &tools, "auto").expect("served");
        let unheld = asked.unheld.expect("a wider schema is named");
        assert!(
            unheld.starts_with("its tool calls are held to a wider schema than its tools'"),
            "{format:?}: {unheld}"
        );
        let c = asked.constraint.expect("the tools are held");
        let whole = roll(&tok, format, &tools, &c, (12, 900));
        assert!(whole > 0, "{format:?}: no call was written whole");
    };
    std::thread::scope(|s| {
        for format in WATCHED {
            s.spawn(move || run(format));
        }
    });
}

/// The same for one argument under each schema outside the subset: a value its
/// format reads as JSON is written as JSON, though nothing is left of what its
/// schema says of it. Mutant: GLM's typed argument written as any text.
#[test]
fn no_widened_value_can_break_the_markup() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let node = json!({"type": "object", "properties": {"kid": {"$ref": "#/$defs/Node"}}});
    let mut all: Vec<Value> = schemas().into_iter().map(|(schema, _)| schema).collect();
    all.push(json!({"type": "object", "$ref": "#/$defs/Node",
        "properties": {"v": {"type": "integer"}}}));
    let run = |format: ToolFormat| {
        for schema in &all {
            let tools = tools_of(&json!({"type": "object", "$defs": {"Node": node},
                "properties": {"v": schema}, "required": ["v"]}));
            let asked = asked((&tok, &vocab), format, &tools, "auto").expect("served");
            let c = asked.constraint.expect("the call is held");
            roll(&tok, format, &tools, &c, (3, 160));
        }
    };
    std::thread::scope(|s| {
        for format in WATCHED {
            s.spawn(move || run(format));
        }
    });
}

/// Where the schemas are more than one program may be — the bytes a request may
/// compile, the strings a walk may hold open — a call is held to the tools' names
/// and the markup, and where the names are too, to nothing; the note says which.
#[test]
fn a_set_past_one_programs_bounds_is_held_to_its_names() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    let long = "x".repeat(program::COMPILE_BYTES + 1);
    let strings: Vec<Value> = (0..=super::super::limits::OPEN_MAX)
        .map(|n| {
            json!({"type": "object", "properties": {"a": {"type": "string", "maxLength": n}},
            "required": ["a"]})
        })
        .collect();
    for (schema, why) in [
        (json!({"const": long}), "bytes"),
        (
            json!({"anyOf": strings}),
            "free strings and numbers of the schema can be open at once",
        ),
    ] {
        let tools = tools_of(&json!({"type": "object", "properties": {"v": schema},
            "required": ["v"]}));
        for format in [
            ToolFormat::Hermes,
            QWEN,
            GLM,
            HY4,
            ToolFormat::Dsml(Spelling::Joined),
            ToolFormat::Mistral,
            ToolFormat::ErnieXml,
        ] {
            let asked = asked((&tok, &vocab), format, &tools, "auto").expect("served");
            let unheld = asked.unheld.expect("a request held to less is named");
            assert!(
                unheld.starts_with(
                    "its tool calls are held to its tools' names and not to their schemas: tools"
                ) && unheld.contains(why),
                "{format:?}: {unheld}"
            );
            let c = asked.constraint.expect("the names are held");
            for (name, takes) in [("f", true), ("find", true), ("fetch", false)] {
                let args: &[(&str, &str, bool)] = match name {
                    "find" => &[("q", "a", true)],
                    _ => &[("v", "[1, 2]", false)],
                };
                let text = format!("hi {}", written_call(format, name, args));
                let p = params(Some(c.clone()), ThinkEntry::Closed);
                let o = run_read(&tok, &p, &ids(&tok, &text)).0;
                assert_eq!(o.content == text, takes, "{format:?} {name}: {}", o.content);
            }
        }
    }
    let tools = json!([{"type": "function", "function": {"name": long}}]);
    let asked = asked((&tok, &vocab), GLM, &tools, "auto").expect("served");
    assert!(asked.constraint.is_none());
    let unheld = asked.unheld.expect("a request held to nothing is named");
    assert!(
        unheld.starts_with("its tool calls are not held to its tools' names or schemas: tools"),
        "{unheld}"
    );
}

/// Qwen's scan reads a boolean in Python's spelling too, so a watched call may
/// write either; one with a `const` writes that. Mutant: the exact reading's two
/// words alone, and a model's `True` is held to another word.
#[test]
fn a_watched_qwen_boolean_is_written_in_either_spelling() {
    let tok = bytes_tok();
    let vocab = Arc::new(Vocab::read(&*tok));
    for (schema, words) in [
        (
            json!({"type": "boolean"}),
            &["true", "false", "True", "False"][..],
        ),
        (json!({"type": "boolean", "const": true}), &["true"]),
        (
            json!({"type": "boolean", "not": {"const": false}}),
            &["true", "false", "True", "False"],
        ),
    ] {
        let tools = tools_of(&json!({"type": "object", "properties": {"v": schema},
            "required": ["v"]}));
        for format in [QWEN, QWEN_CODER, QWEN_COMPACT] {
            let asked = asked((&tok, &vocab), format, &tools, "auto").expect("served");
            let c = asked.constraint.expect("the call is held");
            for word in ["true", "false", "True", "False", "null", "TRUE"] {
                let text = format!("hi {}", written_call(format, "f", &[("v", word, false)]));
                let p = params(Some(c.clone()), ThinkEntry::Closed);
                let o = run_read(&tok, &p, &ids(&tok, &text)).0;
                assert_eq!(
                    o.content == text,
                    words.contains(&word),
                    "{format:?} {schema} {word}: {}",
                    o.content
                );
            }
        }
    }
}
