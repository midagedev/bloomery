//! Client text in a chat prompt stays text.
//!
//! The chat path renders the whole prompt through the model's template and tokenizes the string with
//! the vocabulary's special tokens parsed ([`Tokenizer::encode`]), because the template writes its own
//! turn markers, think tags and BOS as text. The text a client sends goes through the same string, so
//! a special token's spelling in a message, a tool result, a tool call or a tool description would
//! become the token: a turn boundary, a think close, a DSML tag the client wrote.
//!
//! A [`Guard`] closes that before the render and after it. Before: each client string has a short
//! mark spliced in beside every special-token spelling it carries, and beside the beginning or the
//! end of one that a template could finish with what it writes next to the string
//! ([`Tokenizer::guard`]); the spelling itself is left whole, so a template that trims, splits,
//! compares or prints a string, or asks whether it starts or ends with a spelling, still works on
//! it. After: [`Guard::finish`] cuts the marks out of the rendered string and the tokenizer reads
//! the marked string ([`Tokenizer::encode_marked`]), which matches no special token that holds a
//! mark. The tokens the template wrote are in no client string, so they match as they always did,
//! and the text between them is one text to the BPE.
//!
//! What this does not find is a spelling the template builds from its own pieces around a client
//! string, none of which is a spelling's beginning or end: a template that writes
//! `'<' ~ key ~ '>'` makes `<|im_end|>` of the key `|im_end|`. The string would have to be marked
//! whole, and a template reads whole strings (a lookup, a comparison) in ways a mark would change.
//!
//! What is a client string, and what is the model's own: every string of a message, a tool and a
//! `chat_template_kwargs` value is the client's, except an assistant message's `content` and
//! reasoning. Those are the model's past output, which the client sends back as it came: the special
//! ids it printed decode to their spellings, and the spellings tokenize back to those ids, so the
//! prompt holds what the model saw. An id the model's program does not read ([`Tokenizer::unread`]) is
//! none of them: a generation ends on it and its text is never sent, so its spelling there is text the
//! model wrote in ordinary tokens, and it is marked inside the spelling, where the mark keeps no token
//! beside it from matching. A tag of the template's call markup ([`ToolFormat::tags`]) is marked the
//! same way: a call the model made comes back in the message's `tool_calls`, which the template writes
//! in tags of its own, so a tag in its content or reasoning is text about the markup. An assistant
//! message's tool calls are not the model's own either: their names and arguments are text the model
//! copied from a tool result or a page.
//!
//! [`ToolFormat::tags`]: crate::dsml::ToolFormat::tags
//!
//! The mark is a few ASCII symbols the request and the template do not hold, so no string of the
//! render can be mistaken for it, and it passes through the filters a template applies to strings
//! (`tojson`, `lower`, `trim`, `string`) unchanged. A template that cuts a marked string apart (a
//! slice through a mark) or that reads it another way renders other text than the marked render
//! does without its marks, which [`Guard::finish`] finds and refuses by name: a prompt that does
//! not carry the text the client sent is never built.

use std::borrow::Cow;
use std::cell::{Cell, OnceCell};

use jinja::ChatTemplate;
use serde_json::{Map, Value};

use crate::constrain::REREAD_MAX;
use crate::engine::Tokenizer;

/// The symbols a mark is made of: ASCII, so `tojson` and `repr` write them as they are, caseless, and
/// none a special token's spelling is made of.
pub(crate) const SYMBOLS: &[u8] = b"~^@#$%*+=;?!";

/// Why a chat prompt could not be guarded.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub(crate) enum GuardError {
    /// The template cut a marked string apart, or read it another way than it reads the text
    /// without the mark: the text it renders is not the text the client sent.
    #[error(
        "the chat template cut a text that carries a special-token spelling apart (the text it \
         renders is not the text the client sent, and the guard's mark {mark:?} does not survive \
         it), so it cannot keep that text as text; send the text without the spelling"
    )]
    Severed { mark: String },
}

/// Symbol pairs held by the request's strings.
struct Pairs {
    seen: Vec<bool>,
}

impl Pairs {
    fn new() -> Pairs {
        Pairs {
            seen: vec![false; 256 * 256],
        }
    }

    fn add(&mut self, text: &str) {
        for w in text.as_bytes().windows(2) {
            self.seen[usize::from(w[0]) << 8 | usize::from(w[1])] = true;
        }
    }

    fn holds(&self, a: u8, b: u8) -> bool {
        self.seen[usize::from(a) << 8 | usize::from(b)]
    }

    /// The first two pairs of [`SYMBOLS`] none of the strings holds, in the order of the symbols.
    fn free(&self) -> Option<[[u8; 2]; 2]> {
        let mut free = SYMBOLS
            .iter()
            .flat_map(|&a| SYMBOLS.iter().map(move |&b| [a, b]))
            .filter(|&[a, b]| !self.holds(a, b));
        Some([free.next()?, free.next()?])
    }
}

/// Every string and key of `v` to `add`.
fn add_value(v: &Value, add: &mut dyn FnMut(&str)) {
    add_within(v, 0, add);
}

/// [`add_value`] of a value `level` levels inside a string that holds JSON, 0 outside of one. A
/// string [`REREAD_MAX`] levels in is a string whatever it holds.
fn add_within(v: &Value, level: usize, add: &mut dyn FnMut(&str)) {
    let below = if level == 0 { 0 } else { level + 1 };
    match v {
        // Templates can decode JSON strings, so their decoded strings count as well.
        Value::String(s) => {
            add(s);
            if level < REREAD_MAX
                && matches!(
                    s.trim_start_matches([' ', '\t', '\n', '\r'])
                        .as_bytes()
                        .first(),
                    Some(b'{' | b'[' | b'"')
                )
                && let Ok(parsed) = serde_json::from_str::<Value>(s)
            {
                add_within(&parsed, level + 1, add);
            }
        }
        Value::Array(a) => a.iter().for_each(|x| add_within(x, below, add)),
        Value::Object(o) => {
            for (k, x) in o {
                add(k);
                add_within(x, below, add);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// The least frequent extension of `prefix` across the same strings used for the pair search.
fn extension(prefix: &[u8], scan: &impl Fn(&mut dyn FnMut(&str))) -> (u8, usize) {
    let mut next = [0; SYMBOLS.len()];
    scan(&mut |text| {
        for w in text.as_bytes().windows(prefix.len() + 1) {
            if w.starts_with(prefix)
                && let Some(i) = SYMBOLS.iter().position(|&b| b == w[prefix.len()])
            {
                next[i] += 1;
            }
        }
    });
    let i = (0..SYMBOLS.len())
        .min_by_key(|&i| (next[i], i))
        .expect("the marker alphabet is non-empty");
    (SYMBOLS[i], next[i])
}

/// Two absent pieces, preferring pairs. Following the least frequent extension makes the
/// fallback's length logarithmic in the number of input bytes, even beside long symbol runs.
fn choose_mark(body: &Map<String, Value>, strings: &[&str]) -> String {
    let scan = |add: &mut dyn FnMut(&str)| {
        for s in strings {
            add(s);
        }
        for (k, v) in body {
            add(k);
            add_value(v, add);
        }
    };
    let mut seen = Pairs::new();
    scan(&mut |text| seen.add(text));
    if let Some(pairs) = seen.free() {
        return pairs.into_iter().flatten().map(char::from).collect();
    }
    drop(seen);
    let mut prefix = vec![SYMBOLS[0]];
    loop {
        let (next, count) = extension(&prefix, &scan);
        prefix.push(next);
        if count == 0 {
            let piece: String = prefix.into_iter().map(char::from).collect();
            // Distinct endings keep the mark from sliding across a neighbouring symbol run.
            return format!(
                "{piece}{}{piece}{}",
                char::from(SYMBOLS[0]),
                char::from(SYMBOLS[1])
            );
        }
    }
}

/// What a chat render needs to keep client text text: the mark and the vocabulary that guards by it.
pub(crate) struct Guard<'a> {
    tok: &'a dyn Tokenizer,
    mark: OnceCell<String>,
    body: &'a Map<String, Value>,
    strings: Vec<&'a str>,
    /// A string that carries one of these is left as it came ([`Guard::except`]).
    except: Vec<String>,
    /// The spellings that are text in the model's own strings too: the ids the model's program does
    /// not read ([`Tokenizer::unread`]), and the call markup's tags ([`Guard::keeping`]).
    kept: Vec<String>,
    /// How many strings came back with a mark in them.
    marked: Cell<usize>,
}

impl<'a> Guard<'a> {
    /// A guard whose mark no string of `body` (the request), `strings` (the template's source and
    /// the server's own texts) holds. The mark is chosen only when client text needs guarding;
    /// two absent symbol pairs are preferred, with a longer absent piece when the pairs run out.
    pub(crate) fn new(
        tok: &'a dyn Tokenizer,
        body: &'a Map<String, Value>,
        strings: &[&'a str],
    ) -> Guard<'a> {
        Guard {
            tok,
            mark: OnceCell::new(),
            body,
            strings: strings.to_vec(),
            except: Vec::new(),
            kept: tok
                .unread()
                .iter()
                .map(|&id| tok.decode(&[id]))
                .filter(|s| !s.is_empty())
                .collect(),
            marked: Cell::new(0),
        }
    }

    /// The same guard leaving alone every string that carries one of `markers`: a model's image
    /// and video placeholders, which the media part refuses in client text by name, whatever the
    /// vocabulary does with it. The request is refused there, so no text of it reaches an
    /// engine.
    #[must_use]
    pub(crate) fn except(mut self, markers: &[&str]) -> Guard<'a> {
        self.except = markers
            .iter()
            .filter(|m| !m.is_empty())
            .map(|m| (*m).to_owned())
            .collect();
        self
    }

    /// The same guard keeping `tags`, the template's call markup
    /// ([`crate::dsml::ToolFormat::tags`]), text in the model's own strings: those the vocabulary holds
    /// as one special token. Any other is ordinary tokens wherever it stands.
    #[must_use]
    pub(crate) fn keeping(mut self, tags: &[&str]) -> Guard<'a> {
        let tok = self.tok;
        let special = |tag: &&&str| matches!(tok.encode(tag)[..], [id] if tok.is_special(id));
        self.kept
            .extend(tags.iter().filter(special).map(|tag| (*tag).to_owned()));
        self
    }

    /// `text` with the mark in each special-token spelling.
    pub(crate) fn text<'t>(&self, text: &'t str) -> Cow<'t, str> {
        if self.except.iter().any(|m| text.contains(m.as_str())) {
            return Cow::Borrowed(text);
        }
        let mark = match self.mark.get() {
            Some(mark) => mark,
            None => {
                if matches!(self.tok.guard(text, "~"), Cow::Borrowed(_)) {
                    return Cow::Borrowed(text);
                }
                self.mark
                    .get_or_init(|| choose_mark(self.body, &self.strings))
            }
        };
        let guarded = self.tok.guard(text, mark);
        if matches!(guarded, Cow::Owned(_)) {
            self.marked.set(self.marked.get() + 1);
        }
        guarded
    }

    /// [`Guard::text`] of a client's text, and [`Guard::own`] of the model's own when `client` is not.
    pub(crate) fn text_if<'t>(&self, client: bool, text: &'t str) -> Cow<'t, str> {
        if client {
            self.text(text)
        } else {
            self.own(text).map_or(Cow::Borrowed(text), Cow::Owned)
        }
    }

    /// The model's own `text` with the mark after the first character of each spelling that is text
    /// there too (`kept`), `None` when it carries none. Every other spelling is the token the model
    /// wrote, one right beside such a spelling included: the mark is not beside it.
    fn own(&self, text: &str) -> Option<String> {
        if !self.kept.iter().any(|s| text.contains(s.as_str())) {
            return None;
        }
        let mark = self
            .mark
            .get_or_init(|| choose_mark(self.body, &self.strings));
        let mut out = text.to_owned();
        for s in &self.kept {
            let first = s.chars().next().map_or(0, char::len_utf8);
            let (head, rest) = s.split_at(first);
            out = out.replace(s.as_str(), &format!("{head}{mark}{rest}"));
        }
        self.marked.set(self.marked.get() + 1);
        Some(out)
    }

    /// [`Guard::own`] of every string of `v`, in place.
    fn own_value(&self, v: &mut Value) {
        match v {
            Value::String(s) => {
                if let Some(g) = self.own(s) {
                    *s = g;
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|x| self.own_value(x)),
            Value::Object(o) => o.values_mut().for_each(|x| self.own_value(x)),
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }

    /// `text` guarded, when it carries a spelling.
    fn changed(&self, text: &str) -> Option<String> {
        match self.text(text) {
            Cow::Owned(g) => Some(g),
            Cow::Borrowed(_) => None,
        }
    }

    /// Every string of `v`, and every key of an object in it, guarded in place.
    pub(crate) fn value(&self, v: &mut Value) {
        match v {
            Value::String(s) => {
                if let Some(g) = self.changed(s) {
                    *s = g;
                }
            }
            Value::Array(a) => a.iter_mut().for_each(|x| self.value(x)),
            Value::Object(o) => {
                if o.keys().any(|k| self.changed(k).is_some()) {
                    for (k, mut x) in std::mem::take(o) {
                        self.value(&mut x);
                        o.insert(self.changed(&k).unwrap_or(k), x);
                    }
                } else {
                    o.values_mut().for_each(|x| self.value(x));
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) => {}
        }
    }

    /// A tool call's `arguments` string: the JSON it holds guarded value by value, so a spelling
    /// written with JSON escapes is found as the text it reads back to, and written again only when
    /// a value changed, so the text of every other call is the client's own. A string that is no
    /// JSON is guarded as text.
    fn arguments(&self, text: &mut String) {
        let Ok(mut parsed) = serde_json::from_str::<Value>(text) else {
            if let Some(g) = self.changed(text) {
                *text = g;
            }
            return;
        };
        let before = self.marked.get();
        self.value(&mut parsed);
        if self.marked.get() != before {
            *text = parsed.to_string();
        }
    }

    fn tool_calls(&self, calls: &mut Value) {
        let Value::Array(calls) = calls else {
            return self.value(calls);
        };
        for call in calls {
            let Value::Object(call) = call else {
                self.value(call);
                continue;
            };
            for (k, x) in call.iter_mut() {
                if k == "function"
                    && let Value::Object(function) = &mut *x
                {
                    for (fk, fx) in function.iter_mut() {
                        match fx {
                            Value::String(s) if fk == "arguments" => self.arguments(s),
                            fx => self.value(fx),
                        }
                    }
                } else {
                    self.value(x);
                }
            }
        }
    }

    /// The strings of message `m`, role `role`, other than its `content` (the caller's: an array of
    /// parts is flattened first), guarded in place; an assistant message's reasoning is the model's
    /// own ([`Guard::own`]).
    pub(crate) fn message(&self, role: &str, m: &mut Map<String, Value>) {
        for (k, v) in m.iter_mut() {
            match k.as_str() {
                "content" => {}
                "reasoning_content" | "reasoning" if role == "assistant" => self.own_value(v),
                "tool_calls" => self.tool_calls(v),
                _ => self.value(v),
            }
        }
    }

    /// Whether any string came back with a mark in it.
    pub(crate) fn any(&self) -> bool {
        self.marked.get() > 0
    }

    /// The rendered prompt `marked` as the text the client sent and the marked string to tokenize,
    /// `None` when no string was marked. A template that cut a marked text apart, or that read it
    /// another way than it reads the text without the mark, is [`GuardError::Severed`].
    pub(crate) fn finish(
        &self,
        marked: String,
        template: &ChatTemplate,
        vars: &Map<String, Value>,
    ) -> Result<(String, Option<Guarded>), GuardError> {
        if !self.any() {
            return Ok((marked, None));
        }
        let mark = self.mark.get().expect("a marked string has a guard mark");
        let text = marked.replace(mark, "");
        // What the template renders of the client's text without the mark: a template that cuts
        // a marked text apart, or that reads it another way, renders other text than the marked
        // render does without its marks.
        let mut original = vars.clone();
        let mut pending: Vec<&mut Value> = original.values_mut().collect();
        while let Some(value) = pending.pop() {
            match value {
                Value::String(s) => *s = s.replace(mark, ""),
                Value::Array(a) => pending.extend(a.iter_mut()),
                Value::Object(o) => {
                    *o = std::mem::take(o)
                        .into_iter()
                        .map(|(k, v)| (k.replace(mark, ""), v))
                        .collect();
                    pending.extend(o.values_mut());
                }
                Value::Null | Value::Bool(_) | Value::Number(_) => {}
            }
        }
        let expected = template
            .render(&original)
            .map_err(|_| GuardError::Severed { mark: mark.clone() })?;
        if text != expected {
            return Err(GuardError::Severed { mark: mark.clone() });
        }
        Ok((
            text,
            Some(Guarded {
                text: marked,
                mark: mark.clone(),
            }),
        ))
    }
}

/// A rendered prompt that carries marks, as [`Tokenizer::encode_marked`] reads it.
pub(crate) struct Guarded {
    text: String,
    mark: String,
}

impl Guarded {
    /// Appends text the server writes after the template's render (a generation prompt): it holds
    /// no mark and tokenizes as the template's own text does.
    pub(crate) fn push_template_text(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// The ids of the prompt: the text the client sent, with no special token across a mark.
    pub(crate) fn encode(&self, tok: &dyn Tokenizer) -> Vec<u32> {
        tok.encode_marked(&self.text, &self.mark)
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use serde_json::{Map, Value, json};

    use super::{Guard, REREAD_MAX, add_value};
    use crate::dsml::{Spelling, ToolFormat};
    use crate::engine::{Decoder, Tokenizer};
    use crate::glmxml::KvSpelling;
    use crate::mock::MockTokenizer;
    use crate::qwenxml::Framing;

    /// A byte an id, and each of these tags one special token, its id 256 and
    /// its place here.
    struct Tags(Vec<&'static str>);

    impl Tags {
        /// The ids of `text`, no tag read that holds a place in `cuts` or the
        /// byte beside one.
        fn ids(&self, text: &str, cuts: &[usize]) -> Vec<u32> {
            let bytes = text.as_bytes();
            let mut ids = Vec::new();
            let mut at = 0;
            while let Some(&byte) = bytes.get(at) {
                let tag = self.0.iter().position(|tag| {
                    bytes[at..].starts_with(tag.as_bytes())
                        && !cuts.iter().any(|&cut| at <= cut && cut <= at + tag.len())
                });
                match tag {
                    Some(i) => {
                        ids.push(256 + u32::try_from(i).expect("a few tags"));
                        at += self.0[i].len();
                    }
                    None => {
                        ids.push(u32::from(byte));
                        at += 1;
                    }
                }
            }
            ids
        }
    }

    impl Tokenizer for Tags {
        fn encode(&self, text: &str) -> Vec<u32> {
            self.ids(text, &[])
        }
        fn guard<'a>(&self, text: &'a str, _mark: &str) -> Cow<'a, str> {
            Cow::Borrowed(text)
        }
        fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
            let mut clean = String::new();
            let mut cuts = Vec::new();
            for (i, piece) in text.split(mark).enumerate() {
                if i > 0 {
                    cuts.push(clean.len());
                }
                clean.push_str(piece);
            }
            self.ids(&clean, &cuts)
        }
        fn decode(&self, ids: &[u32]) -> String {
            let mut bytes = Vec::new();
            for &id in ids {
                match u8::try_from(id) {
                    Ok(byte) => bytes.push(byte),
                    Err(_) => bytes.extend(self.0[id as usize - 256].bytes()),
                }
            }
            String::from_utf8(bytes).expect("whole characters")
        }
        fn decoder(&self) -> Box<dyn Decoder> {
            MockTokenizer.decoder()
        }
        fn bos(&self) -> Option<u32> {
            None
        }
        fn eos(&self) -> u32 {
            0
        }
        fn add_bos(&self) -> bool {
            false
        }
        fn n_vocab(&self) -> usize {
            256 + self.0.len()
        }
        fn is_special(&self, id: u32) -> bool {
            id >= 256
        }
    }

    /// Every format whose markup a scan reads.
    const FORMATS: [ToolFormat; 15] = [
        ToolFormat::Dsml(Spelling::Joined),
        ToolFormat::Dsml(Spelling::Spaced),
        ToolFormat::KvMarkup(KvSpelling::Glm),
        ToolFormat::KvMarkup(KvSpelling::GlmLines),
        ToolFormat::KvMarkup(KvSpelling::Solar),
        ToolFormat::KvMarkup(KvSpelling::Hy4),
        ToolFormat::KvMarkup(KvSpelling::Hy41),
        ToolFormat::Hermes,
        ToolFormat::QwenXml(Framing::Lines),
        ToolFormat::QwenXml(Framing::Compact),
        ToolFormat::MuseSpark,
        ToolFormat::Mistral,
        ToolFormat::Inkling,
        ToolFormat::ErnieXml,
        ToolFormat::ErgoCall,
    ];

    /// In an assistant message's content and reasoning each tag of the call
    /// markup is ordinary tokens, in every format; the think tags beside it
    /// are their tokens, and the message's `tool_calls` are as they came.
    /// Mutants: `Guard::keeping` that adds nothing; `own` that marks before the
    /// spelling loses the first think tag's token.
    #[test]
    fn a_call_tag_in_an_assistant_message_is_ordinary_tokens() {
        const THINK: &str = "<think>";
        let body = Map::new();
        for format in FORMATS {
            let tags = format.tags();
            assert!(!tags.is_empty(), "{format:?}");
            let mut all = tags.clone();
            all.push(THINK);
            let tok = Tags(all);
            let [think] = tok.encode(THINK)[..] else {
                panic!("{THINK} is one token");
            };
            let ids = |guard: &Guard<'_>, text: &str| {
                let mark = guard.mark.get().map_or("~~~~", String::as_str);
                tok.encode_marked(text, mark)
            };
            for tag in &tags {
                let text = format!("the tag {THINK}{tag}{THINK} opens");
                let guard = Guard::new(&tok, &body, &[]).keeping(&tags);
                let content = guard.text_if(false, &text);
                let calls = json!([{"type": "function", "function":
                    {"name": "f", "arguments": "{\"a\": \"b\"}"}}]);
                let mut message = Map::new();
                message.insert("reasoning_content".to_owned(), Value::from(text.as_str()));
                message.insert("tool_calls".to_owned(), calls.clone());
                guard.message("assistant", &mut message);
                assert_eq!(message["tool_calls"], calls, "{format:?} {tag}");
                let reasoning = message["reasoning_content"].as_str().expect("a string");
                for marked in [&*content, reasoning] {
                    let ids = ids(&guard, marked);
                    let special: Vec<u32> = ids.iter().copied().filter(|&id| id >= 256).collect();
                    assert_eq!(special, [think, think], "{format:?} {tag}: {marked}");
                    assert_eq!(tok.decode(&ids), text, "{format:?} {tag}");
                }
            }
        }
        // A tag the vocabulary spells in ordinary tokens needs no mark.
        let tok = Tags(vec![THINK]);
        let guard = Guard::new(&tok, &body, &[]).keeping(&ToolFormat::Hermes.tags());
        assert!(matches!(
            guard.text_if(false, "a <tool_call> b"),
            Cow::Borrowed(_)
        ));
        assert!(!guard.any());
    }

    #[test]
    fn add_value_recurses_into_embedded_json_containers_and_strings() {
        let v = json!({
            "plain": "hello world",
            "num_str": "12345",
            "obj_str": " \n{\"tool\":\"calc\"}",
            "arr_str": "[\"<|im_end|>\"]",
            "quoted": "\"nested\""
        });
        let mut seen = Vec::new();
        add_value(&v, &mut |s| seen.push(s.to_owned()));
        assert!(seen.iter().any(|s| s == "tool"));
        assert!(seen.iter().any(|s| s == "calc"));
        assert!(seen.iter().any(|s| s == "<|im_end|>"));
        assert!(seen.iter().any(|s| s == "nested"));
        assert!(seen.iter().any(|s| s == "hello world"));
    }

    /// The JSON a string holds is read [`REREAD_MAX`] levels in, whatever makes the levels, and a
    /// string further in is a string: what it spells is added, what it holds is not. A body's own
    /// arrays are none of those levels. Mutant: a walk that counts no level reads on.
    #[test]
    fn a_string_past_the_reread_levels_stays_a_string() {
        let strings = |v: &Value| {
            let mut seen = Vec::new();
            add_value(v, &mut |s| seen.push(s.to_owned()));
            seen
        };
        // A string that holds `arrays` arrays around a string that holds JSON.
        let inside = |arrays: usize| {
            let last = Value::from(r#"["deep"]"#);
            let held = (0..arrays).fold(last, |v, _| Value::from(vec![v]));
            Value::from(held.to_string())
        };
        // The arrays after the first level, the JSON itself.
        for (arrays, read) in [
            (1, true),
            (REREAD_MAX - 2, true),
            (REREAD_MAX - 1, false),
            (100, false),
        ] {
            let seen = strings(&inside(arrays));
            assert!(seen.iter().any(|s| s == r#"["deep"]"#), "{arrays}");
            assert_eq!(seen.iter().any(|s| s == "deep"), read, "{arrays}");
        }
        // The levels of a string in a string add up.
        let twice = |arrays: usize| {
            let held = (0..arrays).fold(inside(arrays), |v, _| Value::from(vec![v]));
            Value::from(held.to_string())
        };
        assert!(strings(&twice(20)).iter().any(|s| s == "deep"));
        assert!(!strings(&twice(40)).iter().any(|s| s == "deep"));
        let body = (0..100).fold(inside(1), |v, _| Value::from(vec![v]));
        assert!(strings(&body).iter().any(|s| s == "deep"));
    }
}
