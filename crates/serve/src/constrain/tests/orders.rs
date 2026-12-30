//! A watched call against the same call unwatched: a model that writes a call
//! its tool's schema admits is held to nothing, whatever order it names the
//! properties in, so the client reads the same arguments either way.

use super::widened::{WATCHED, agent_tools, asked, spaced};
use super::*;

/// What a call's JSON and its markup write between two values, as the merged
/// pieces a real vocabulary holds: a token that ends a value goes on through
/// the comma, the close or the next tag.
const JOINED: [&str; 44] = [
    "\",", "\", ", "\", \"", "\":", "\": ", "\": \"", "\"}", "\"}}", "\"},", "\"]", "\"],", "}}",
    "}}}", "},", "}, ", "}, \"", "}}\n", "],", "], \"", "]}", "{\"", " {\"", "[\"", "[{\"", ", ",
    ", \"", "{}", "{}}", "[]", "[],", ">\n", "></", "><", ">\n<", "\n</", ">\n</", "</", "\">",
    "\">\n", "limit", "off", "set", "file", "_path",
];

/// The vocabularies a call is spelt over: a byte a token, and the merged pieces.
fn vocabularies() -> [Arc<dyn Tokenizer>; 2] {
    [bytes_tok(), Arc::new(Pieces(Arc::new(PieceTok(&JOINED))))]
}

/// A model of one tool's schema that writes values the schema admits.
struct Model<'a> {
    state: u64,
    root: &'a Value,
}

impl Model<'_> {
    fn below(&mut self, n: usize) -> usize {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        (self.state >> 8) as usize % n
    }

    fn one<'v, T>(&mut self, of: &'v [T]) -> &'v T {
        &of[self.below(of.len())]
    }

    /// Any value, `depth` containers at most.
    fn any(&mut self, depth: usize) -> Value {
        match self.below(if depth == 0 { 5 } else { 7 }) {
            0 => json!("any text"),
            1 => json!(-4),
            2 => json!(2.5),
            3 => json!(true),
            4 => json!(null),
            5 => (0..self.below(3)).map(|_| self.any(depth - 1)).collect(),
            _ => {
                let mut names = vec!["k", "limit", "a b"];
                let mut o = Map::new();
                for _ in 0..self.below(3) {
                    let name = names.remove(self.below(names.len()));
                    o.insert(name.to_owned(), self.any(depth - 1));
                }
                Value::Object(o)
            }
        }
    }

    /// A value `schema` admits.
    fn value(&mut self, schema: &Value, depth: usize) -> Value {
        if let Some(at) = schema["$ref"].as_str() {
            let node = self
                .root
                .pointer(at.trim_start_matches('#'))
                .expect("a target");
            return self.value(&node.clone(), depth);
        }
        if let Some(v) = schema.get("const") {
            return v.clone();
        }
        if let Some(all) = schema["enum"].as_array() {
            return self.one(all).clone();
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(all) = schema[key].as_array() {
                let branch = self.one(all).clone();
                return self.value(&branch, depth);
            }
        }
        if let Some(types) = schema["type"].as_array() {
            let mut one = schema.clone();
            one["type"] = self.one(types).clone();
            return self.value(&one, depth);
        }
        match schema["type"].as_str() {
            Some("string") => {
                let texts = [
                    "src/main.rs",
                    "a, b: {c} [d]",
                    "1000",
                    "two\nlines",
                    "*.rs",
                    "",
                ];
                let max = schema["maxLength"].as_u64().unwrap_or(u64::MAX);
                json!(match *self.one(&texts) {
                    text if text.len() as u64 <= max => text,
                    _ => "",
                })
            }
            Some("integer") => json!(self.below(3000) + 1),
            Some("number") => json!([0.5, 20.0, 3.25][self.below(3)]),
            Some("boolean") => json!(self.below(2) == 0),
            Some("null") => Value::Null,
            Some("array") => match schema.get("items") {
                Some(item) => (0..1 + self.below(2))
                    .map(|_| self.value(item, depth))
                    .collect(),
                None => json!([self.any(1)]),
            },
            Some("object") if depth > 0 => Value::Object(self.object(schema, depth - 1)),
            Some("object") => json!({}),
            _ => self.any(1),
        }
    }

    /// An object `schema` admits: the properties it requires, some of the
    /// others and, where it takes one, an undeclared one, in any order.
    fn object(&mut self, schema: &Value, depth: usize) -> Map<String, Value> {
        let none = Map::new();
        let declared = schema["properties"].as_object().unwrap_or(&none);
        let required = schema["required"].as_array().cloned().unwrap_or_default();
        let mut members: Vec<(String, Value)> = Vec::new();
        for (k, v) in declared {
            if required.contains(&json!(k)) || self.below(2) == 0 {
                members.push((k.clone(), self.value(v, depth)));
            }
        }
        let others = schema.get("additionalProperties").unwrap_or(&Value::Null);
        if *others != false && self.below(3) == 0 {
            let v = match others {
                Value::Object(_) => self.value(others, depth),
                _ => self.any(1),
            };
            members.push(("undeclared".to_owned(), v));
        }
        for i in (1..members.len()).rev() {
            let j = self.below(i + 1);
            members.swap(i, j);
        }
        members.into_iter().collect()
    }
}

/// The call of `name` with `args`, in their order, as `format`'s template
/// writes it: text raw where the markup takes it raw.
fn call_of(format: ToolFormat, name: &str, args: &Map<String, Value>) -> String {
    let members: Vec<(&str, String, bool)> = args
        .iter()
        .map(|(k, v)| match v {
            Value::String(s) => (k.as_str(), s.clone(), true),
            v => (k.as_str(), spaced(v), false),
        })
        .collect();
    let members: Vec<(&str, &str, bool)> = members
        .iter()
        .map(|(k, v, text)| (*k, v.as_str(), *text))
        .collect();
    let text = written_call(format, name, &members);
    match format {
        // The template's own empty line for a call of no parameters.
        ToolFormat::Dsml(_) if members.is_empty() => text.replace("\">\n</", "\">\n\n</"),
        _ => text,
    }
}

/// A model with one reply in mind: each row favours the first token of what is
/// left of it after the tokens it is given, however those are cut, over a floor
/// where every other token is as likely as the next. Once a reply has left it,
/// it ends.
struct Speaker {
    tok: Arc<dyn Tokenizer>,
    want: String,
    /// What it was given so far, `None` before the prompt's last token.
    said: Option<Vec<u8>>,
}

impl Speaker {
    fn bytes(&self, id: u32) -> Vec<u8> {
        match id {
            BYTES..PIECES => vec![u8::try_from(id - BYTES).expect("a byte")],
            _ => self.tok.piece_bytes(id).into_owned(),
        }
    }
}

impl Engine for Speaker {
    fn tokenizer(&self) -> Arc<dyn Tokenizer> {
        Arc::clone(&self.tok)
    }
    fn prefill(&mut self, _ids: &[u32]) -> Result<(), EngineError> {
        Ok(())
    }
    fn next(&mut self, last: u32, out: Option<&mut [f32]>) -> Result<u32, EngineError> {
        let mut said = self.said.take();
        if let Some(said) = &mut said {
            said.extend(self.bytes(last));
        }
        let said = self.said.insert(said.unwrap_or_default());
        let left = self.want.as_bytes().strip_prefix(said.as_slice());
        let next = left.and_then(|left| match std::str::from_utf8(left) {
            Ok(left) => self.tok.encode(left).first().copied(),
            // Inside a character: its next byte.
            Err(_) => (0..self.tok.n_vocab() as u32).find(|&id| self.bytes(id) == left[..1]),
        });
        let id = next.unwrap_or_else(|| self.tok.eos());
        if let Some(out) = out {
            out.fill(0.0);
            out[id as usize] = 10.0;
        }
        Ok(id)
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.said = None;
        Ok(())
    }
    fn ctx_max(&self) -> usize {
        8192
    }
    fn describe(&self) -> String {
        "speaker".to_owned()
    }
}

/// What the request's parser reads of a reply that writes `text`, under
/// `constraint`: the one call's name and arguments, or its error.
pub(super) fn read_under(
    tok: &Arc<dyn Tokenizer>,
    format: ToolFormat,
    tools: &Value,
    constraint: Option<Constraint>,
    text: &str,
) -> (String, Result<(String, Value), String>) {
    let mut p = params(constraint, ThinkEntry::Closed);
    p.n_predict = 2000;
    let mut slot = Slot::new(Box::new(Speaker {
        tok: Arc::clone(tok),
        want: text.to_owned(),
        said: None,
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
    );
    let o = match o {
        Ok(o) => o,
        Err(e) => return (String::new(), Err(format!("{e:?}"))),
    };
    let mut m = parser(format, tools);
    let read = m
        .try_push(&o.content, &o.specials)
        .and_then(|_| m.try_finish())
        .map_err(|e| e.to_string())
        .and_then(|_| match m.message().calls.as_slice() {
            [call] => serde_json::from_str(&call.arguments)
                .map(|args| (call.name.clone(), args))
                .map_err(|e| e.to_string()),
            calls => Err(format!("{} calls", calls.len())),
        });
    (o.content, read)
}

/// Two tools whose arguments a user may name in an order that is not the
/// schema's, one of them with an object below it.
fn lookup_tools() -> Value {
    let text = json!({"type": "string"});
    let int = json!({"type": "integer"});
    json!([
        {"type": "function", "function": {"name": "Read", "parameters": {"type": "object",
            "properties": {"file_path": text, "offset": int, "limit": int, "pages": text},
            "required": ["file_path"]}}},
        {"type": "function", "function": {"name": "Grep", "parameters": {"type": "object",
            "properties": {"pattern": text, "path": text, "glob": text,
                "output_mode": {"type": "string", "enum": ["content", "count"]},
                "head_limit": int, "type": text},
            "required": ["pattern"], "additionalProperties": false}}},
        {"type": "function", "function": {"name": "Book", "parameters": {"type": "object",
            "properties": {
                "guest": {"type": "object", "properties": {"name": text, "age": int, "note": text},
                    "required": ["name", "age"], "additionalProperties": false},
                "stops": {"type": "array", "items": {"type": "object",
                    "properties": {"city": text, "nights": int}, "required": ["nights"]}}},
            "required": ["guest"], "additionalProperties": false}}},
    ])
}

/// A model that writes a call its tool admits writes the same call watched,
/// whatever order it names the properties in, at the call's root and in the
/// objects below it, over tokens of one byte and tokens that run from a value
/// into what follows it: the arguments the client reads are those of the
/// unwatched reply. Mutant: the properties taken in the schema's order alone.
#[test]
fn a_valid_call_reads_the_same_watched_in_any_property_order() {
    let fault = |tok: &Arc<dyn Tokenizer>, format: ToolFormat, tools: &Value, seeds: u64| {
        let vocab = Arc::new(Vocab::read(&**tok));
        let c = asked((tok, &vocab), format, tools, "auto")
            .expect("served")
            .constraint
            .expect("the tools are held");
        for tool in tools.as_array().expect("tools") {
            let (name, schema) = (&tool["function"]["name"], &tool["function"]["parameters"]);
            for seed in 1..=seeds {
                let mut model = Model {
                    state: 0x9e37_79b9_7f4a_7c15 ^ (seed << 32),
                    root: schema,
                };
                let args = model.object(schema, 3);
                let call = call_of(format, name.as_str().expect("a name"), &args);
                let text = format!("hi {call}");
                let (wrote, free) = read_under(tok, format, tools, None, &text);
                assert_eq!(
                    wrote, text,
                    "{format:?}: the unwatched reply is the model's"
                );
                assert!(free.is_ok(), "{format:?}: {free:?}: {text}");
                let (held, read) = read_under(tok, format, tools, Some(c.clone()), &text);
                if read != free {
                    return Some(format!(
                        "{format:?}: watched {read:?}\nunwatched {free:?}\nthe model's {text}\nwatched     {held}"
                    ));
                }
            }
        }
        None
    };
    let toks = vocabularies();
    let faults: Vec<String> = std::thread::scope(|s| {
        let runs: Vec<_> = WATCHED
            .into_iter()
            .map(|format| {
                let toks = &toks;
                s.spawn(move || {
                    let mut faults = Vec::new();
                    for tok in toks {
                        faults.extend(fault(tok, format, &lookup_tools(), 12));
                        faults.extend(fault(tok, format, &agent_tools(), 2));
                    }
                    faults
                })
            })
            .collect();
        runs.into_iter()
            .flat_map(|run| run.join().expect("a format's calls"))
            .collect()
    });
    let n = faults.len();
    assert!(faults.is_empty(), "{n} faults:\n{}", faults.join("\n"));
}
