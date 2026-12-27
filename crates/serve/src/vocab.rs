//! What a model file gives the server beside its engine, for every seat on
//! every backend: [`Vocab`], the file's own vocabulary as the server's
//! [`Tokenizer`], and [`ChatSurface`], its chat template and name
//! (`--chat-template-file`'s text, [`TemplateFile`], in place of the header's
//! template). Host code only: a CUDA seat and the Metal server read the file
//! through the same owner.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::engine::{Decoder, Tokenizer};

/// The file's vocabulary as the server reads it.
pub struct Vocab {
    tok: Arc<tokenizer::Tokenizer>,
    bos: Option<u32>,
    eos: u32,
    user_start: Vec<u32>,
    unread: Vec<u32>,
}

/// The markers a chat template opens a user turn with, by family: ChatML's message start (every
/// message's, the user's among them), Inkling's user message and GLM's. A prompt call's marks are where
/// one begins, so a request that shares a conversation's messages up to one starts from there.
pub const MESSAGE_STARTS: [&str; 3] = ["<|im_start|>", "<|message_user|>", "<|user|>"];

/// The openings of a user's message a template spells as text between two special tokens, by family: Ling's
/// role span. Such a text never joins its neighbours', so its ids are the same in every prompt.
pub const USER_OPENINGS: [&str; 1] = ["<role>HUMAN</role>"];

/// The openings of a template that writes one suffix of its own into every special token, `{}` in the suffix's
/// place: Hy4's `'<｜hy_start{}｜>'.format(HYTK)`, whose files differ in the suffix.
pub const SUFFIXED_OPENINGS: [&str; 1] = ["<｜hy_start{}｜>user<｜hy_middle{}｜>"];

impl Vocab {
    /// Wraps a loaded vocabulary; refused when it names no EOS. A BOS it does not name stays
    /// none (the tokenizer itself refuses a vocabulary that adds a BOS without one).
    pub fn new(tok: tokenizer::Tokenizer) -> Result<Vocab, String> {
        let sp = tok.specials();
        let bos = sp.bos;
        let eos = sp
            .eos
            .ok_or_else(|| "the vocabulary names no EOS token".to_owned())?;
        Ok(Vocab {
            tok: Arc::new(tok),
            bos,
            eos,
            user_start: Vec::new(),
            unread: Vec::new(),
        })
    }

    /// The same vocabulary with `ids` as the ones the model's program does not read
    /// ([`Tokenizer::unread`]): a generation ends on each, beside the file's own stops.
    #[must_use]
    pub fn with_unread(mut self, ids: Vec<u32>) -> Vocab {
        self.unread = ids;
        self
    }

    /// The same vocabulary with `marker`, one of its special tokens, as the
    /// token that opens a user message ([`Tokenizer::user_start`]); refused
    /// when no special token has that text.
    pub fn with_user_start(mut self, marker: &str) -> Result<Vocab, String> {
        let id = self
            .tok
            .special_tokens()
            .iter()
            .copied()
            .find(|&id| self.tok.text(id) == Some(marker))
            .ok_or_else(|| format!("the vocabulary has no special token {marker:?}"))?;
        self.user_start = vec![id];
        Ok(self)
    }

    /// Registers the marker a chat template opens a user turn with, the first of
    /// [`MESSAGE_STARTS`] the template carries and the vocabulary holds as a special token, else
    /// the first of [`USER_OPENINGS`] and [`SUFFIXED_OPENINGS`] it carries whose two ends the vocabulary holds as special
    /// tokens; none when no marker is both.
    pub fn with_chat_template(self, template: &str) -> Result<Vocab, String> {
        let special = |marker: &str| {
            self.tok
                .special_tokens()
                .iter()
                .any(|&id| self.tok.text(id) == Some(marker))
        };
        match MESSAGE_STARTS
            .into_iter()
            .find(|&m| template.contains(m) && special(m))
        {
            Some(marker) => self.with_user_start(marker),
            None => Ok(self.with_opening(template)),
        }
    }

    /// [`Vocab::with_chat_template`]'s second list.
    fn with_opening(mut self, template: &str) -> Vocab {
        let special = |id: &u32| self.tok.special_tokens().contains(id);
        let ids = USER_OPENINGS
            .into_iter()
            .filter(|m| template.contains(m))
            .map(str::to_owned)
            .chain(
                SUFFIXED_OPENINGS
                    .iter()
                    .filter_map(|m| self.suffixed(m, template)),
            )
            .map(|m| self.tok.encode(&m, false, true))
            .find(|ids| {
                ids.len() > 1 && ids.first().is_some_and(special) && ids.last().is_some_and(special)
            });
        self.user_start = ids.unwrap_or_default();
        self
    }

    /// `form`, of [`SUFFIXED_OPENINGS`], with the suffix that a special token of the vocabulary holds in its
    /// first mark's place and `template` spells by itself; none where the template does not carry that mark.
    fn suffixed(&self, form: &str, template: &str) -> Option<String> {
        let (head, rest) = form.split_once("{}")?;
        let tail = rest.split_inclusive("｜>").next()?;
        if !template.contains(&format!("{head}{{}}{tail}")) {
            return None;
        }
        let suffix = self.tok.special_tokens().iter().find_map(|&id| {
            let suffix = self.tok.text(id)?.strip_prefix(head)?.strip_suffix(tail)?;
            (!suffix.is_empty() && template.contains(suffix)).then_some(suffix)
        })?;
        Some(form.replace("{}", suffix))
    }

    /// The vocabulary itself.
    pub fn tokenizer(&self) -> &tokenizer::Tokenizer {
        &self.tok
    }
}

impl Tokenizer for Vocab {
    fn encode(&self, text: &str) -> Vec<u32> {
        // The rendered prompt carries the BOS string and the role markers as text.
        self.tok.encode(text, false, true)
    }

    fn guard<'a>(&self, text: &'a str, mark: &str) -> std::borrow::Cow<'a, str> {
        self.tok.guard(text, mark)
    }

    fn encode_marked(&self, text: &str, mark: &str) -> Vec<u32> {
        self.tok.encode_marked(text, mark, false, true)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }

    fn piece_bytes(&self, id: u32) -> std::borrow::Cow<'_, [u8]> {
        std::borrow::Cow::Borrowed(self.tok.piece(id, true))
    }

    fn decoder(&self) -> Box<dyn Decoder> {
        Box::new(VocabDecoder {
            tok: Arc::clone(&self.tok),
            pending: Vec::new(),
            cleaner: self.tok.space_cleaner(),
        })
    }

    fn bos(&self) -> Option<u32> {
        self.bos
    }

    fn eos(&self) -> u32 {
        self.eos
    }

    fn stops(&self) -> Vec<u32> {
        // The tokenizer owns the complete end-of-generation set, including explicit HF stops; an id the
        // program does not read ends a generation too, for the next step would feed it.
        [self.tok.eog(), &self.unread[..]].concat()
    }

    fn unread(&self) -> Vec<u32> {
        self.unread.clone()
    }

    fn memo_stats(&self) -> Option<tokenizer::MemoStats> {
        Some(self.tok.fragment_memo_stats())
    }

    fn memo_clear(&self) -> usize {
        self.tok.clear_fragment_memo()
    }

    fn memo_limit(&self, bytes: usize) {
        self.tok.set_fragment_memo_budget(bytes);
    }

    fn add_bos(&self) -> bool {
        self.tok.add_bos()
    }

    fn add_eos(&self) -> bool {
        self.tok.add_eos()
    }

    fn n_vocab(&self) -> usize {
        self.tok.n_vocab()
    }

    fn user_start(&self) -> Vec<u32> {
        self.user_start.clone()
    }

    fn is_special(&self, id: u32) -> bool {
        use tokenizer::attr::{CONTROL, USER_DEFINED};
        self.tok
            .attr(id)
            .is_some_and(|a| a & (CONTROL | USER_DEFINED) != 0)
    }
}

/// `tokenizer::Decoder`'s rule over an owned vocabulary handle: pieces with
/// special tokens rendered, an incomplete UTF-8 tail held, an invalid
/// sequence replaced by U+FFFD, and spaces cleaned where the vocabulary cleans them
/// (`tokenizer::Tokenizer::space_cleaner`). `tokenizer::Decoder` borrows its vocabulary,
/// and the server's decoder must outlive the call that made it.
struct VocabDecoder {
    tok: Arc<tokenizer::Tokenizer>,
    pending: Vec<u8>,
    cleaner: Option<tokenizer::SpaceCleaner>,
}

impl VocabDecoder {
    /// `rest` through the space cleaner, then what the cleaner still held.
    fn settle(&mut self, mut rest: String) -> String {
        if let Some(cleaner) = &mut self.cleaner {
            rest = cleaner.push(&rest);
            rest.push_str(&cleaner.finish());
        }
        rest
    }
}

impl Decoder for VocabDecoder {
    fn push(&mut self, id: u32) -> Option<String> {
        self.pending.extend_from_slice(self.tok.piece(id, true));
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    // The first `valid` bytes were just checked.
                    out.push_str(std::str::from_utf8(&self.pending[..valid]).unwrap_or_default());
                    match e.error_len() {
                        None => {
                            self.pending.drain(..valid);
                            break;
                        }
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..valid + bad);
                        }
                    }
                }
            }
        }
        if let Some(cleaner) = &mut self.cleaner {
            let cleaned = cleaner.push(&out);
            out = cleaned;
        }
        (!out.is_empty()).then_some(out)
    }

    fn flush(&mut self) -> String {
        let rest = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        self.settle(rest)
    }

    fn end(&mut self) -> String {
        self.pending.clear();
        self.settle(String::new())
    }
}

/// `--chat-template-file PATH`: the chat template read from a file in place of
/// the model file's own ([`ChatSurface::read`]). The seats that take the flag take
/// it through this type, so its spelling and its reading have one owner.
#[derive(Debug, Default)]
pub struct TemplateFile(Option<PathBuf>);

impl TemplateFile {
    /// The flag's spelling.
    pub const FLAG: &'static str = "--chat-template-file";

    /// Takes the file the flag named.
    pub fn set(&mut self, value: &str) {
        self.0 = Some(PathBuf::from(value));
    }

    /// Checks the explicit template and keeps its startup snapshot for the selected seat.
    pub fn check(&self) -> Result<(), String> {
        if let Some(path) = self.path() {
            Self::read(path)?;
        }
        Ok(())
    }

    /// Startup checks and the selected seat share one snapshot, including read failures.
    fn read(file: &Path) -> Result<String, String> {
        crate::flag::file_snapshot(file)
            .map_err(|e| format!("--chat-template-file {}: {e}", file.display()))
    }

    /// The file, when the flag was given.
    #[must_use]
    pub fn path(&self) -> Option<&Path> {
        self.0.as_deref()
    }
}

/// The chat surface a seat's file gives the server: the Jinja template and
/// the model's name.
pub struct ChatSurface {
    /// `--chat-template-file`'s text where the seat takes the flag, else the
    /// file's `tokenizer.chat_template`.
    pub template: String,
    /// The file's `general.name`, else the seat's default alias.
    pub name: String,
}

impl ChatSurface {
    /// The surface of the file at `path` from its header's `tokenizer.chat_template`
    /// and `general.name` (`template` and `name`): `template_file`'s text
    /// replaces the header's template, and a file with neither is refused by
    /// name; `name` falls to `default_alias` when the file states none.
    pub fn read(
        path: &Path,
        template: Option<&gguf::Value>,
        name: Option<&gguf::Value>,
        template_file: Option<&Path>,
        default_alias: &str,
    ) -> Result<ChatSurface, String> {
        let template = match template_file {
            Some(file) => TemplateFile::read(file)?,
            None => template
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("{}: no tokenizer.chat_template", path.display()))?
                .to_owned(),
        };
        let name = name
            .and_then(|v| v.as_str())
            .unwrap_or(default_alias)
            .to_owned();
        Ok(ChatSurface { template, name })
    }
}

#[cfg(test)]
mod tests {
    use super::{USER_OPENINGS, Vocab};
    use crate::engine::Tokenizer;

    #[test]
    fn a_template_file_is_one_startup_snapshot() {
        let dir =
            std::env::temp_dir().join(format!("bloomery-template-snapshot-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("template");
        std::fs::write(&path, "first").unwrap();
        let mut file = super::TemplateFile::default();
        file.set(path.to_str().unwrap());
        file.check().unwrap();
        std::fs::write(&path, "changed").unwrap();
        let chat = super::ChatSurface::read(
            std::path::Path::new("model.gguf"),
            None,
            None,
            file.path(),
            "test",
        )
        .unwrap();
        assert_eq!(chat.template, "first");
        let absent = dir.join("missing");
        file.set(absent.to_str().unwrap());
        let first = file.check().expect_err("the template is absent");
        std::fs::write(&absent, "now present").unwrap();
        assert_eq!(file.check().expect_err("the first read is kept"), first);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// ChatML's message start, Inkling's user message and GLM's register where the template carries
    /// the marker and the vocabulary holds it as a special token, and nowhere else. Mutants: a
    /// list of ChatML's marker alone (Inkling's prompt calls get no mark), and one without
    /// `<|user|>` (GLM's get none).
    #[test]
    fn chat_templates_register_only_a_special_message_start() {
        use gguf::Value;

        const GLM54: &str = include_str!("../../jinja/tests/fixtures/glm54-chat-template.jinja");
        for (text, kind, template, expected) in [
            ("<|im_start|>", 3, "<|im_start|>user", vec![2]),
            ("<|im_start|>", 3, "{{ messages }}", vec![]),
            ("<|im_start|>", 1, "<|im_start|>user", vec![]),
            ("other", 3, "<|im_start|>user", vec![]),
            (
                "<|message_user|>",
                3,
                "<|message_user|><|content_text|>",
                vec![2],
            ),
            (
                "<|message_user|>",
                1,
                "<|message_user|><|content_text|>",
                vec![],
            ),
            ("<|message_user|>", 3, "<|im_start|>user", vec![]),
            ("<|user|>", 3, GLM54, vec![2]),
            ("<|user|>", 1, GLM54, vec![]),
        ] {
            let tok = tokenizer::Tokenizer::from_keys(&[
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Value::Array(
                        ["<s>", "</s>", text]
                            .into_iter()
                            .map(|s| Value::String(s.into()))
                            .collect(),
                    ),
                ),
                (
                    "tokenizer.ggml.token_type".into(),
                    Value::Array([3, 3, kind].into_iter().map(Value::I32).collect()),
                ),
                ("tokenizer.ggml.merges".into(), Value::Array(vec![])),
                ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
            ])
            .unwrap();
            let vocab = Vocab::new(tok)
                .unwrap()
                .with_chat_template(template)
                .unwrap();
            assert_eq!(vocab.user_start(), expected, "{text} {kind} {template}");
        }
    }

    /// A user's opening of several tokens registers as its ids where both its ends are special tokens
    /// and the template carries it, and nowhere else.
    #[test]
    fn a_role_span_registers_as_the_ids_between_its_special_ends() {
        use gguf::Value;

        let span = "'<role>HUMAN</role>' + content";
        for (kind, template, expected) in [
            (3, span, vec![2, 4, 3]),
            (1, span, vec![]),
            (3, "'<role>' + message.role + '</role>'", vec![]),
        ] {
            let names = [
                "<s>", "</s>", "<role>", "</role>", "HUMAN", "H", "U", "M", "A", "N", "HU", "HUM",
                "HUMA",
            ];
            let kinds = [3, 3, kind, 3].into_iter().chain(std::iter::repeat_n(1, 9));
            let text =
                |v: &[&str]| Value::Array(v.iter().map(|s| Value::String((*s).into())).collect());
            let tok = tokenizer::Tokenizer::from_keys(&[
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
                ("tokenizer.ggml.tokens".into(), text(&names)),
                (
                    "tokenizer.ggml.token_type".into(),
                    Value::Array(kinds.map(Value::I32).collect()),
                ),
                (
                    "tokenizer.ggml.merges".into(),
                    text(&["H U", "HU M", "HUM A", "HUMA N"]),
                ),
                ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
            ])
            .unwrap();
            let vocab = Vocab::new(tok)
                .unwrap()
                .with_chat_template(template)
                .unwrap();
            assert_eq!(vocab.user_start(), expected, "{kind} {template}");
        }
    }

    /// An opening whose template formats its suffix into every token registers with the suffix the vocabulary
    /// holds, and not under a template that names another or formats none. Mutant: an empty
    /// [`super::SUFFIXED_OPENINGS`] (no prompt call of Hy4 gets a mark).
    #[test]
    fn a_suffixed_opening_registers_with_the_suffix_the_vocabulary_holds() {
        use gguf::Value;

        for (template, expected) in [
            (
                "{%- set HYTK = ':ab' %}{{ '<｜hy_start{}｜>'.format(HYTK) }}",
                vec![2, 4, 3],
            ),
            (
                "{%- set HYTK = ':cd' %}{{ '<｜hy_start{}｜>'.format(HYTK) }}",
                vec![],
            ),
            ("{%- set HYTK = ':ab' %}{{ '<start>' }}", vec![]),
        ] {
            let names = [
                "<s>",
                "</s>",
                "<｜hy_start:ab｜>",
                "<｜hy_middle:ab｜>",
                "user",
                "u",
                "s",
                "e",
                "r",
                "us",
                "use",
            ];
            let kinds = [3; 4].into_iter().chain(std::iter::repeat_n(1, 7));
            let text =
                |v: &[&str]| Value::Array(v.iter().map(|s| Value::String((*s).into())).collect());
            let tok = tokenizer::Tokenizer::from_keys(&[
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
                ("tokenizer.ggml.tokens".into(), text(&names)),
                (
                    "tokenizer.ggml.token_type".into(),
                    Value::Array(kinds.map(Value::I32).collect()),
                ),
                (
                    "tokenizer.ggml.merges".into(),
                    text(&["u s", "us e", "use r"]),
                ),
                ("tokenizer.ggml.bos_token_id".into(), Value::U32(0)),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
            ])
            .unwrap();
            let vocab = Vocab::new(tok)
                .unwrap()
                .with_chat_template(template)
                .unwrap();
            assert_eq!(vocab.user_start(), expected, "{template}");
        }
    }

    /// Ling's opening in the publisher's own renders: its ids stand in the pinned ids of every prompt exactly
    /// where the text opens a user's message, so [`crate::message_starts`] finds each.
    #[test]
    fn lings_opening_is_the_same_ids_in_every_render() {
        const OPENING: [u32; 4] = [157_151, 39, 116_171, 157_152];
        let pins = include_str!("../../tokenizer/tests/ling33-chat-ids.tsv");
        let mut spans = 0;
        for row in pins.lines().filter(|l| !l.starts_with('#')) {
            let mut cells = row.split('\t');
            let hex = cells.next().expect("the text");
            let text: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
                .collect();
            let text = String::from_utf8(text).expect("UTF-8");
            let ids: Vec<u32> = cells
                .next()
                .expect("the ids")
                .split([' ', ','])
                .map(|id| id.parse().expect("an id"))
                .collect();
            let opened = text.matches(USER_OPENINGS[0]).count();
            assert_eq!(
                ids.windows(4).filter(|w| **w == OPENING).count(),
                opened,
                "{text}"
            );
            spans += opened;
        }
        assert!(spans > 0, "no render opens a user's message");
    }

    /// A vocabulary that names no BOS is wrapped where it adds none, with no BOS id of the
    /// server's own making; one that adds a BOS and names none does not get past the tokenizer,
    /// by name.
    #[test]
    fn a_vocabulary_names_no_bos_only_where_it_adds_none() {
        use gguf::Value;

        let keys = |add_bos: bool| {
            vec![
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Value::Array(
                        ["a", "</s>", "<|im_start|>"]
                            .into_iter()
                            .map(|s| Value::String(s.into()))
                            .collect(),
                    ),
                ),
                (
                    "tokenizer.ggml.token_type".into(),
                    Value::Array([1, 3, 3].into_iter().map(Value::I32).collect()),
                ),
                ("tokenizer.ggml.merges".into(), Value::Array(vec![])),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
                ("tokenizer.ggml.add_bos_token".into(), Value::Bool(add_bos)),
            ]
        };
        let tok = tokenizer::Tokenizer::from_keys(&keys(false)).unwrap();
        let vocab = Vocab::new(tok).unwrap();
        assert_eq!(vocab.bos(), None);
        assert_eq!(vocab.bos_to_prepend(), Ok(None));
    }
}
