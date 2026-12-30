//! The segment program and the walk over it.
//!
//! A program is text first ([`Part`]): forced text, a choice among option
//! texts, a free string, a JSON number, a fork among part lists, a JSON array
//! or object of repeated items, a run of parts held once and repeated, and a
//! rule of the program's grammar.
//! [`compile`] turns it into ids ([`Program`]) with the serve [`Tokenizer`],
//! each forced text and each option canonically on its own (a string's opening
//! quote belongs to the text before it, its closing quote to the text after).
//! A [`Walk`] then answers, at each token, which ids the program allows and
//! picks among them: the largest logit, or the request's sampler over the row
//! with every other id masked out ([`Draw`]).
//!
//! - `Forced(ids)`: one allowed id at a time.
//! - A choice is a trie of its options' ids. The options must be prefix-free
//!   as token sequences: an option that is a prefix of another (or a repeat of
//!   one) is a named error when the program is built, never a pick the walk
//!   has to guess at. Only a choice that is the last part of its list carries
//!   a continuation per option (a tool call's arguments differ by the tool);
//!   every other choice returns to the parts after it.
//! - A free JSON string takes any token its body's automaton ([`JsonStr`])
//!   takes at its state (JSON's escapes, across tokens; inside markup none of
//!   the format's tags) while it fits the length limit, and, outside an
//!   escape, ends on a token whose text is a non-empty prefix of the forced
//!   text that can follow it: a token `",` ends a string and takes the `,`
//!   after it. The rest of that text is tokenised canonically from
//!   where the end token stopped. A number takes the tokens of a JSON number's
//!   characters while they still spell the front of one, and ends the same
//!   way once they spell a whole one.
//! - A raw value takes any text that spells none of its format's tags, and
//!   ends on the token that completes its close ([`RawTags`]); the rest of
//!   that token's text goes into the text after the close as an end token's
//!   does. The value's step holds its close, so the forced text after it
//!   starts past the close. The tag before a raw value is forced without its
//!   last token, and the value's first token writes that token's text and
//!   may run on into the value, as the model's own tokenization joins a tag
//!   and the text after it (`">/`, `"><`); a special last token is forced.
//! - A fork ([`Part::Any`], [`Part::List`]) takes the text on each side of it
//!   into each of its options, so every option is tokenised whole. The walk
//!   then follows every option whose ids the tokens taken so far match (its
//!   heads), and a fork's options that begin alike share their ids until they
//!   part. Where they part, a head also takes any other token that spells a
//!   prefix of its forced text, and goes on with the canonical ids of the
//!   rest ([`Walk::split_rest`]): a model may spell an option apart from the
//!   text before it (`=` `shell`), which no one tokenization of the joined
//!   text (`=s` `hell`) holds. An array or object repeats its item after `, `
//!   until it takes its closing text.
//! - Once the program is spent the only allowed ids are the vocabulary's
//!   stops. A stop id inside the program would end the generation with the
//!   program unspent, so [`compile`] refuses any text that tokenises to one
//!   and the walk refuses to take one before the program is spent.
//!
//! A greedy pick is the largest logit among the allowed ids, ties to the lowest
//! id ([`sampling::greedy_in`]): the engine's argmax rule over the allowed set.
//! The walk reads no row at an id every head fixes alike: a forced id, or the
//! only child of a choice's node ([`Walk::fixed_next`]). In a watched call whose text
//! the model spells ([`Walk::let_model_spell`]) that holds where one id alone can
//! write it, and elsewhere the pick is the greedy one among those that can.
//!
//! Elsewhere a pick asks the program about the row's best ids alone where they
//! decide it, one id at a time ([`Walk::admits`]), and reads the vocabulary only
//! where they do not. The ids are the whole row's in every case:
//!
//! - The row's argmax, where the program allows it, is the largest logit among
//!   the allowed ids: no other id has a larger one, and an equal one has a
//!   higher id ([`Walk::choose_top`]). No logit is read for it.
//! - Of a list of the row's best, sorted by logit and then id and complete to its
//!   length, the first allowed id is the greedy pick: every id before it is
//!   forbidden, and every id the list does not hold ranks after its last entry.
//!   A sampled pick is the sampler's draw from the masked row where the allowed
//!   ids of the list decide that (the sampler crate's `Sampler::sample_allowed`
//!   holds the proof), else the caller hands the whole row
//!   ([`Walk::choose_listed`]).
//!
//! A watched program ([`Opener`], a `tool_choice: auto` request) stands in
//! free text before and between its runs: every id allowed, the pick plain
//! greedy or the request's sampler over the whole row, and the ids taken,
//! by a pick or by the engine's pass, watched for the chat format's call
//! opener ([`Walk::saw`]) — the one special token the vocabulary holds for
//! it, or its characters in the text of ordinary ones, across pieces, the
//! text after it in the same piece the program's first. Where the model
//! writes it, the call's program runs to the call's close and the walk returns
//! to free text.
//!
//! That program ([`Env::watched`]) is the model's own call held, not one
//! written for it, so the walk goes by text and not by one tokenization of it:
//! any token is allowed whose text the program takes from where the walk
//! stands, whatever texts, values and forks it runs through
//! ([`Walk::run_ons`]). An object's members are a [`Set`]: the walk carries
//! which are written ([`Written`]), so any order of them costs one place a
//! member and one program each, where a program an order would cost `n!`.

mod size;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use super::Refusal;
use super::jsonstr::{Join, JsonStr};
use super::limits::{BRANCHES_MAX, OPEN_MAX, PLACES_MAX};
use super::raw::{Ends, RawTags, Run};
use super::schema::json_inner;
use super::set::{Blank, Names, Set, Written};
use super::vocab::Vocab;
use crate::api::relock;
use crate::dsml;
use crate::engine::{Sampler, Tokenizer};
use crate::sampling;

/// How a free string is quoted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Style {
    /// A JSON string no scan cuts at a tag: a reply no tool-call scan reads,
    /// or a call whose scan finds the arguments' end by the JSON itself
    /// (Mistral's, Inkling 2's). Its quotes are the surrounding text's, and
    /// its body is any JSON string body: no raw `"` or control character, and
    /// each `\` the start of an escape ([`JsonStr`]).
    Json,
    /// A JSON string inside a chat format's markup, or in a reply the
    /// request's tool-call scan reads: the body also spells none of the tags
    /// that scan reads there (the close and the never tags alike), which
    /// would end the markup's value, or open a call, inside the string. A
    /// `<` that begins none of them is text.
    JsonInMarkup(Ends),
    /// Raw text that its format's scan reads up to its close: the body takes
    /// any text that spells none of the format's tags ([`Ends`]).
    Raw(Ends),
}

impl Style {
    /// Whether a string is written as JSON, quoted and escaped.
    pub(crate) fn is_json(self) -> bool {
        matches!(self, Style::Json | Style::JsonInMarkup(_))
    }

    /// The style of a JSON string inside an object or array written in this
    /// style: a raw value is markup's, so the strings in one it holds keep
    /// clear of the tags the raw value does.
    pub(crate) fn nested(self) -> Style {
        match self {
            Style::Json => Style::Json,
            Style::JsonInMarkup(tags) | Style::Raw(tags) => Style::JsonInMarkup(tags),
        }
    }
}

/// A program as text.
#[derive(Clone, Debug)]
pub(crate) enum Part {
    /// Forced text.
    Text(String),
    /// A choice among option texts, each with the parts that follow it.
    Pick(Vec<Alt>),
    /// A free string of at most `max` characters; the forced text after it
    /// ends it.
    Free { max: Option<usize>, style: Style },
    /// A JSON number, an integer alone when `integer`; the forced text after
    /// it ends it.
    Num { integer: bool },
    /// One of several part lists, each followed by the parts after this one.
    Any(Vec<Vec<Part>>),
    /// A JSON array: no item or `item` again and again apart by `, `.
    List { item: Vec<Part> },
    /// Any JSON value and the text before it, its strings in `style`: a rule of
    /// the program's grammar, which the values inside it go back to
    /// ([`any_value`]).
    Rule { after: After, style: Style },
    /// After an item of a grammar's array or object, or before the first where
    /// there may be none: `close`, or `more` (the next item) and back to this
    /// part.
    Rep { close: Vec<Part>, more: Vec<Part> },
    /// A run of parts the program holds once and stands wherever it is
    /// repeated: the object rule's alternatives repeat a property's parts,
    /// and a schema's build costs its size, not its alternatives' product.
    Run(std::sync::Arc<[Part]>),
    /// An object's members, in any order, each at most once ([`Set`]). A watched
    /// program's alone, as the two after it are.
    Set(Arc<Set>),
    /// The name of a member its object does not declare: a string `names` holds
    /// apart from the names it may not be.
    Name { style: Style, names: Arc<Names> },
    /// JSON's whitespace, any the model writes ([`Blank`]).
    Space,
}

/// What a [`Part::Rule`] writes its value after: the text between the two is
/// tokenised with the value's first characters (a space joins the quote, brace
/// or word after it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum After {
    /// A member's name, whose closing quote the text begins with.
    Name,
    /// An array's item.
    Item,
    /// An array's opening, no text between.
    Opening,
}

impl After {
    /// In the order a style's rules are held in ([`Env::rule`]).
    const ALL: [After; 3] = [After::Name, After::Item, After::Opening];

    fn text(self) -> &'static str {
        match self {
            After::Name => "\": ",
            After::Item => ", ",
            After::Opening => "",
        }
    }
}

/// One option of a [`Part::Pick`].
#[derive(Clone, Debug)]
pub(crate) struct Alt {
    pub text: String,
    /// What follows this option instead of what follows the choice; empty to
    /// continue with the parts after the choice. A non-empty continuation is
    /// the last of its list's parts.
    pub then: Vec<Part>,
}

/// A program as ids.
#[derive(Debug)]
pub(crate) struct Program {
    steps: Box<[Step]>,
}

#[derive(Debug)]
enum Step {
    Forced(Arc<Forced>),
    Pick(Box<Trie>),
    /// A choice in a watched program, read by its text ([`Words`]).
    Word(Words),
    Free(FreeStep),
    Num(Digits),
    /// The members of an object, in any order.
    Set(SetStep),
    /// Whitespace, as much as the model writes.
    Space,
    /// The walk goes on in each program, then after this step. `array` is
    /// set where the fork is a JSON array's (no item or one more), not an
    /// anyOf's or an optional property's.
    Fork {
        progs: Vec<Arc<Program>>,
        array: bool,
    },
    /// After an item: `close` and on past this step, or `more` (the next
    /// item) and back to this step.
    Rep {
        close: Arc<Program>,
        more: Arc<Program>,
    },
    /// The program, then the step after this one.
    Sub(Arc<Program>),
    /// The grammar's rule at this index, then the step after this one.
    Rule(usize),
}

/// A [`Set`] as programs. The walk stands at the step while it writes the
/// members, the frame saying which it has written ([`Frame::written`]).
#[derive(Debug)]
struct SetStep {
    /// Each declared member, and whether it is required.
    members: Vec<(Arc<Program>, bool)>,
    other: Option<Arc<Program>>,
    sep: Option<Arc<Program>>,
    none: Option<Arc<Program>>,
}

/// The ids of a forced text or of the end of one, and where in it they stand.
#[derive(Clone, Debug, Default)]
struct Ids {
    ids: Arc<[u32]>,
    /// How many of the last of them spell the text's end, a piece each: all of
    /// them, but where one does not write the text's own bytes, or, outside a
    /// watched program, is half a character.
    spelt: usize,
    /// The byte of the text those begin at.
    at: usize,
}

impl Ids {
    /// `ids`, which `text` ends with; `cut` says whether one may be half a
    /// character.
    fn of(ids: Vec<u32>, text: &str, vocab: &Vocab, cut: bool) -> Ids {
        let text = text.as_bytes();
        let (mut spelt, mut at) = (0, text.len());
        for &id in ids.iter().rev() {
            let bytes = vocab.bytes(id);
            if !text[..at].ends_with(bytes) || (!cut && vocab.piece(id).as_bytes() != bytes) {
                break;
            }
            spelt += 1;
            at -= bytes.len();
        }
        Ids {
            ids: ids.into(),
            spelt,
            at,
        }
    }

    /// The ids that write `text`, these ids' own, from its byte `at` on: those of
    /// them that begin there, or, inside one of them, the id that writes the rest
    /// of it and those after it. `None` where no id writes that rest alone.
    fn left(&self, text: &str, at: usize, vocab: &Vocab) -> Option<Left> {
        let mut read = 0;
        for taken in self.ids.len() - self.spelt..=self.ids.len() {
            let next = self.at + read;
            if next == at {
                return Some(Left {
                    of: self.clone(),
                    taken,
                    read,
                    on: None,
                });
            }
            if next > at {
                let writes = vocab.writing(&text.as_bytes()[at..next]);
                let rest = writes.iter().copied().find(|&id| vocab.is_text(id))?;
                let ids: Arc<[u32]> = [&[rest], &self.ids[taken..]].concat().into();
                let spelt = ids.len();
                return Some(Left::new(&Ids { ids, spelt, at }));
            }
            read += (self.ids.get(taken)).map_or(0, |&id| vocab.bytes(id).len());
        }
        None
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.ids.len()
    }
}

/// A special token of a forced text: ordinary tokens cannot write its bytes.
#[derive(Clone, Copy, Debug)]
struct Tag {
    id: u32,
    /// The bytes of the text it writes.
    at: usize,
    end: usize,
}

#[derive(Clone, Debug)]
struct Forced {
    ids: Ids,
    text: String,
    /// The special tokens among its ids, in order.
    tags: Box<[Tag]>,
    /// For each token-reachable character boundary inside the text, by byte
    /// offset ascending, the ids after it. No end token reaches beyond the
    /// longest vocabulary piece. A fork's option also holds the boundaries
    /// within the longest piece of where it parts from the other options
    /// ([`parted`]). Empty for a text no end token reaches, and in a watched
    /// program, whose walk stands at any byte of a text ([`Walk::stand`]).
    rests: Vec<(usize, Ids)>,
}

impl Forced {
    /// The first special token that ends past byte `at`.
    fn tag(&self, at: usize) -> Option<Tag> {
        let past = self.tags.partition_point(|t| t.end <= at);
        self.tags.get(past).copied()
    }

    /// The byte up to which ordinary tokens write the text from byte `at` on:
    /// where the next special token stands, or its end.
    fn plain(&self, at: usize) -> usize {
        self.tag(at).map_or(self.text.len(), |t| t.at)
    }

    /// Whether `len` bytes of `id` from the text's start on would write part of
    /// a special token without being that token.
    fn bars(&self, len: usize, id: u32) -> bool {
        self.tag(0)
            .is_some_and(|t| t.at < len && (t.at != 0 || id != t.id))
    }

    fn rest(&self, at: usize) -> Option<&Ids> {
        let p = self.rests.binary_search_by_key(&at, |r| r.0).ok()?;
        Some(&self.rests[p].1)
    }
}

/// A watched call's choice: the texts of its options, ascending, each once. The
/// model may spell one with any tokens, go on past its end in the same token,
/// and choose one that another begins with.
#[derive(Debug)]
struct Words(Box<[Box<str>]>);

impl Words {
    /// The first option not below `said`.
    fn first(&self, said: &[u8]) -> usize {
        self.0.partition_point(|w| w.as_bytes() < said)
    }

    /// The options that begin with `said`.
    fn from(&self, said: &[u8]) -> &[Box<str>] {
        let on = &self.0[self.first(said)..];
        &on[..on.partition_point(|w| w.as_bytes().starts_with(said))]
    }

    /// Whether `said` is an option.
    fn whole(&self, said: &[u8]) -> bool {
        let at = self.0.get(self.first(said));
        at.is_some_and(|w| w.as_bytes() == said)
    }
}

#[derive(Debug)]
struct Trie {
    nodes: Vec<Node>,
    /// The continuation of each option, by option.
    subs: Vec<Option<Arc<Program>>>,
    /// Each option's text as a reader of the reply sees it, by option
    /// ([`read_label`]).
    labels: Arc<[String]>,
    /// The JSON pointer of the value the options are ([`pointers`]); `None`
    /// where no key leads to the choice.
    field: Option<Arc<str>>,
    /// Whether the options are a forced call's tools, each with its own
    /// continuation, and not the values of one property.
    tool: bool,
}

impl Trie {
    /// Whether one pick tells every option apart: the options share a leading
    /// run of ids, possibly none, and each child of the node where they part
    /// leads to one option alone. If not, two options that begin alike past
    /// that node, by option index.
    fn told_apart(&self) -> Result<(), (usize, usize)> {
        let mut at = 0;
        while let [(_, only)] = self.nodes[at].kids.as_slice() {
            at = *only;
        }
        for &(_, child) in &self.nodes[at].kids {
            let mut found = Vec::with_capacity(2);
            let mut open = vec![child];
            while let Some(n) = open.pop() {
                found.extend(self.nodes[n].leaf);
                if found.len() > 1 {
                    found.sort_unstable();
                    return Err((found[0], found[1]));
                }
                open.extend(self.nodes[n].kids.iter().map(|&(_, c)| c));
            }
        }
        Ok(())
    }

    /// The id and node of the only child of `node`, when it has one.
    fn only_kid(&self, node: usize) -> Option<(u32, usize)> {
        match self.nodes[node].kids.as_slice() {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// The option every path from `node` completes, when it is one alone.
    fn sole_option(&self, node: usize) -> Option<usize> {
        let (mut found, mut open) = (None, vec![node]);
        while let Some(n) = open.pop() {
            if let Some(k) = self.nodes[n].leaf
                && found.replace(k).is_some()
            {
                return None;
            }
            open.extend(self.nodes[n].kids.iter().map(|&(_, child)| child));
        }
        found
    }
}

#[derive(Debug, Default)]
struct Node {
    /// Child nodes by the id that reaches them, ascending.
    kids: Vec<(u32, usize)>,
    /// The option this node completes.
    leaf: Option<usize>,
}

#[derive(Debug)]
struct FreeStep {
    body: Body,
    max: Option<usize>,
    /// What the string may not be, where it is an undeclared member's name.
    names: Option<Arc<Names>>,
}

/// What a free string's body may hold.
#[derive(Debug)]
enum Body {
    /// A JSON string's: its body's automaton.
    Json(Arc<JsonStr>),
    /// A raw value's: the automaton of its format's tags, and the text of the
    /// tag before it that the value's first token writes (`None` where the
    /// tag is forced whole).
    Raw {
        tags: Arc<RawTags>,
        lead: Option<Box<str>>,
    },
}

impl FreeStep {
    /// The characters a string of `chars` has left, `usize::MAX` with no
    /// limit.
    fn room(&self, chars: usize) -> usize {
        self.max.map_or(usize::MAX, |m| m.saturating_sub(chars))
    }

    /// The bytes of a string that held `said` once it takes `text`, kept where it
    /// is a name.
    fn said(&self, said: &[u8], text: &[u8]) -> Vec<u8> {
        match self.names {
            Some(_) => [said, text].concat(),
            None => Vec::new(),
        }
    }
}

/// The values of any kind a watched call may write one inside another.
const VALUES_MAX: usize = 64;

/// The arrays and objects a watched call may stand inside, its arguments' own
/// among them, for a value of any kind to hold others: the scans read a call's
/// JSON to 127 levels and refuse a deeper one, and an empty array or object there
/// and the object around the arguments are one each. A schema declares no more
/// (`CALL_DEPTH` in the schema's reading).
const SETS_MAX: usize = 125;

/// The bytes of text one request's program may tokenise. An `anyOf` repeats
/// the text on each side of it in every option, and the text after a string
/// or a number is tokenised again from each boundary an end token can reach,
/// so this, not the request's size, bounds the compile's work and its ids.
pub(super) const COMPILE_BYTES: usize = 1 << 24;

/// The programs of the [`Part::Run`]s compiled so far, by the run and whether an
/// end token reaches its first step. Each keeps its run, whose address is its
/// name.
type Runs = HashMap<(*const Part, bool), (Arc<[Part]>, Arc<Program>)>;

/// What [`compile`] tokenises with, the bytes it has left to tokenise, the
/// runs it has compiled and the rules its programs name.
pub(crate) struct Env<'a> {
    pub tok: &'a dyn Tokenizer,
    pub vocab: &'a Vocab,
    bytes_left: Cell<usize>,
    runs: RefCell<Runs>,
    /// The styles of the rules named so far, a rule of each [`After`] a style.
    styles: RefCell<Vec<Style>>,
    /// Whether the programs are a watched call's ([`Env::watched`]).
    by_text: bool,
    /// A watched call's texts, each tokenised and held once however many
    /// members, tools or `$ref`s write it.
    texts: RefCell<HashMap<String, Arc<Forced>>>,
    /// What stands between two members and where there is none, each held once
    /// ([`Env::between`]).
    between: RefCell<HashMap<&'static str, Arc<Program>>>,
}

impl<'a> Env<'a> {
    pub(crate) fn new(tok: &'a dyn Tokenizer, vocab: &'a Vocab) -> Self {
        Self {
            tok,
            vocab,
            bytes_left: Cell::new(COMPILE_BYTES),
            runs: RefCell::default(),
            styles: RefCell::default(),
            by_text: false,
            texts: RefCell::default(),
            between: RefCell::default(),
        }
    }

    /// What a watched call's program is compiled with. Its walk takes any token
    /// whose text the program takes there, whichever texts and forks the token
    /// runs through ([`Walk::run_ons`]), so each text stands apart from the
    /// forks beside it, is held once, and can be entered inside.
    pub(crate) fn watched(tok: &'a dyn Tokenizer, vocab: &'a Vocab) -> Self {
        Self {
            by_text: true,
            ..Self::new(tok, vocab)
        }
    }

    /// The index of the rule for any JSON value `after` what stands before it,
    /// its strings in `style`, among those [`Env::rules`] gives.
    fn rule(&self, after: After, style: Style) -> usize {
        let mut styles = self.styles.borrow_mut();
        let at = styles.iter().position(|s| *s == style).unwrap_or_else(|| {
            styles.push(style);
            styles.len() - 1
        });
        if self.by_text {
            return 2 * at;
        }
        at * After::ALL.len() + after as usize
    }

    /// The rules the programs compiled so far name, for
    /// [`Constraint::new`]. A rule names those of its own style alone, so
    /// compiling them adds none. A watched program's are two a style, a value and
    /// one that holds no other ([`Walk::enter`]).
    pub(super) fn rules(&self) -> Result<Vec<Arc<Program>>, Refusal> {
        let styles = self.styles.borrow().clone();
        if self.by_text {
            return styles
                .into_iter()
                .flat_map(|style| [any_spaced(style), flat_value(style)])
                .map(|value| compile_in(&[value], self, true).map(Arc::new))
                .collect();
        }
        styles
            .into_iter()
            .flat_map(|style| After::ALL.map(|after| (after, style)))
            .map(|(after, style)| {
                let parts = [Part::Text(after.text().to_owned()), any_value(style)];
                compile_in(&parts, self, true).map(Arc::new)
            })
            .collect()
    }

    /// The bytes of text tokenised so far.
    pub(super) fn tokenised(&self) -> usize {
        COMPILE_BYTES - self.bytes_left.get()
    }

    /// The program of `run`, compiled where it first stands and shared by every
    /// place it is repeated in.
    fn run(&self, run: &Arc<[Part]>, reached: bool) -> Result<Arc<Program>, Refusal> {
        let key = (run.as_ptr(), reached);
        let held = self.runs.borrow().get(&key).map(|(_, p)| Arc::clone(p));
        if let Some(prog) = held {
            return Ok(prog);
        }
        // A run may hold others: nothing is borrowed while it compiles.
        let prog = Arc::new(compile_in(run, self, reached)?);
        self.runs
            .borrow_mut()
            .insert(key, (Arc::clone(run), Arc::clone(&prog)));
        Ok(prog)
    }

    /// The program of `text` and, with `space`, the whitespace after it, one for
    /// every object that writes it; `None` for no text.
    fn between(&self, text: &'static str, space: bool) -> Result<Option<Arc<Program>>, Refusal> {
        if text.is_empty() {
            return Ok(None);
        }
        let held = self.between.borrow().get(text).map(Arc::clone);
        if held.is_some() {
            return Ok(held);
        }
        let mut parts = vec![Part::Text(text.to_owned())];
        parts.extend(space.then_some(Part::Space));
        let prog = Arc::new(compile_in(&parts, self, true)?);
        self.between.borrow_mut().insert(text, Arc::clone(&prog));
        Ok(Some(prog))
    }

    /// The ids of `text`, its bytes charged to the compile's budget.
    fn encode(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        let Some(left) = self.bytes_left.get().checked_sub(text.len()) else {
            return Err(too_long());
        };
        self.bytes_left.set(left);
        Ok(self.tok.encode(text))
    }
}

/// The refusal of a program whose text passes [`COMPILE_BYTES`].
fn too_long() -> Refusal {
    outside(format!(
        "the schema's fixed text is too long: its program tokenises more than {COMPILE_BYTES} \
         bytes (an anyOf repeats the text on each side of it in every option)"
    ))
}

fn refuse(message: String) -> Refusal {
    Refusal::invalid(message)
}

/// The refusal of a schema that is valid but that this vocabulary or the
/// compile's budget cannot write ([`Refusal::outside_subset`]).
fn outside(message: String) -> Refusal {
    Refusal::outside_subset(message)
}

/// Refuses `ids`, the tokens of `text`, when one is a stop id: the generation
/// would end there with the program unspent.
fn no_stop(ids: &[u32], text: &str, env: &Env<'_>) -> Result<(), Refusal> {
    match ids.iter().find(|id| env.vocab.stops().contains(id)) {
        Some(id) => Err(outside(format!(
            "the text {text:?} tokenises to the stop id {id}: a stop id cannot occur before the \
             program is spent"
        ))),
        None => Ok(()),
    }
}

/// Joins neighbouring forced texts, so each is tokenised whole.
fn merged(parts: &[Part]) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    for part in parts {
        match (part, out.last_mut()) {
            (Part::Text(t), Some(Part::Text(last))) => last.push_str(t),
            (Part::Text(t), _) if t.is_empty() => {}
            _ => out.push(part.clone()),
        }
    }
    out
}

/// How many places of a program a walk may stand in at once ([`Walk`]'s
/// heads), with nothing after its parts but the text a list goes on with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Width {
    /// Where the walk starts.
    start: usize,
    /// Where it starts when a text comes before the parts: the compiler folds
    /// that text into each option of a fork, an empty one included.
    joined: usize,
    /// At most.
    places: usize,
    /// At most inside a free string or a number.
    open: usize,
}

impl Width {
    /// One place, past the parts or in a choice the program fixes.
    const FIXED: Width = Width {
        start: 1,
        joined: 1,
        places: 1,
        open: 0,
    };
    /// One place, in a free string or a number.
    const FREE: Width = Width {
        open: 1,
        ..Width::FIXED
    };
    /// Any JSON value ([`Part::Rule`]): the starts of [`any_value`], one of them
    /// a number's, and inside an array the close beside them.
    const RULE: Width = Width {
        start: 9,
        places: 10,
        ..Width::FREE
    };
    /// The same in a watched call: the starts of [`any_spaced`], which no place
    /// inside one stands beside.
    const VALUE: Width = Width {
        start: 7,
        places: 7,
        ..Width::FREE
    };
}

/// The bytes of an option's first text two options are told apart by: two that
/// agree in all of them count as beginning alike.
const LEAD_MAX: usize = 512;

/// The first texts one fork is read by. Past them a nested fork is read by the
/// text before it, which counts more options as beginning alike, never fewer.
const LEADS_MAX: usize = 1 << 14;

/// The widths of a program's parts, each list's read once: a [`Part::Run`]
/// stands in many.
#[derive(Default)]
struct Widths {
    /// By the part a list, or the end of one, begins with.
    read: HashMap<*const Part, Width>,
    /// Whether the parts are a watched call's ([`Env::watched`]): a text is one
    /// place of its own before every fork that does not take it in
    /// ([`takes_before`]).
    by_text: bool,
}

impl Widths {
    /// The width of `parts`, one after another, read from the last. The parts
    /// after a fork are walked from one place: a JSON value and a tag's value
    /// say in their own text where they end, so the options that match one text
    /// end together. Only a fork's empty option goes on into them beside the
    /// others, so a run of such forks (an object's optional properties) is one
    /// fork, which [`Widths::fork`] reads whole.
    fn of(&mut self, parts: &[Part]) -> Width {
        if let Some(width) = self.read.get(&parts.as_ptr())
            && !parts.is_empty()
        {
            return *width;
        }
        let mut next = Width::FIXED;
        // The width past the text after the part at hand, where there is one,
        // and past the run of forks with an empty option after it.
        let mut past_text: Option<Width> = None;
        let mut past_run = Width::FIXED;
        for (i, part) in parts.iter().enumerate().rev() {
            match part {
                Part::Text(t) if t.is_empty() => {}
                Part::Text(_) => {
                    past_text = past_text.or(Some(next));
                    next.start = next.joined;
                    past_run = next;
                }
                Part::Any(alts) => {
                    // Where an empty option leads: the text after the fork, or
                    // the starts of what follows.
                    let gap = past_text.map_or(next.start, |_| 1);
                    let (mut start, mut joined) = (0, 0);
                    for alt in alts {
                        let (s, j) = if writes_nothing(alt) {
                            (gap, 1)
                        } else {
                            let alt = self.of(alt);
                            (alt.start, alt.joined)
                        };
                        start += s;
                        joined += j;
                    }
                    if !takes_before(part, self.by_text) {
                        joined = 1;
                    }
                    let runs = passes(part);
                    let after = if runs {
                        past_run
                    } else {
                        past_text.unwrap_or(next)
                    };
                    let (places, open) = if runs && passes_last(&parts[..i]) {
                        // Read with the first fork of its run.
                        (start.max(next.places), next.open)
                    } else {
                        let (places, open) = self.fork(&parts[i..], after, gap - 1);
                        (places.max(after.places), open.max(after.open))
                    };
                    next = Width {
                        start,
                        joined,
                        places,
                        open,
                    };
                    past_text = None;
                    if !runs {
                        past_run = next;
                    }
                }
                other => {
                    let here = self.one(other);
                    // The place that leaves the part stands at its next starts
                    // beside the part's others.
                    next = Width {
                        places: next.places.max(here.places + next.start - 1),
                        open: next.open.max(here.open),
                        ..here
                    };
                    past_text = None;
                    past_run = next;
                }
            }
            self.read.insert(parts[i..].as_ptr(), next);
        }
        next
    }

    /// The width of `parts`, the end of a list [`Widths::of`] has read.
    fn known(&self, parts: &[Part]) -> Width {
        if parts.is_empty() {
            return Width::FIXED;
        }
        self.read[&parts.as_ptr()]
    }

    /// The width of one part that is neither a text nor a fork of part lists.
    fn one(&mut self, part: &Part) -> Width {
        match part {
            Part::Free { .. } | Part::Num { .. } | Part::Name { .. } => Width::FREE,
            Part::Space => Width::FIXED,
            Part::Rule { .. } if self.by_text => Width::VALUE,
            Part::Rule { .. } => Width::RULE,
            // The members end their names apart, and a name that is a declared
            // one's is no undeclared one's, so past its name each stands alone.
            // The object's end stands beside their starts.
            Part::Set(set) => {
                let mut all = Width {
                    start: 1,
                    joined: 1,
                    places: 1,
                    open: usize::from(set.other.is_some()),
                };
                for parts in set.members.iter().map(|m| &m.parts).chain(&set.other) {
                    let member = self.of(parts);
                    all.start += member.start;
                    all.places = all.places.max(member.places);
                    all.open = all.open.max(member.open);
                }
                all.places = all.places.max(all.start);
                all
            }
            Part::Pick(alts) => alts.iter().fold(Width::FIXED, |w, alt| {
                let then = self.of(&alt.then);
                Width {
                    places: w.places.max(then.places),
                    open: w.open.max(then.open),
                    ..w
                }
            }),
            Part::List { item } => {
                let item = self.of(item);
                // The empty array and the first item begin alike, and the
                // close stands beside each next item.
                Width {
                    start: 2,
                    joined: 2,
                    places: item.places + 1,
                    open: item.open,
                }
            }
            Part::Rep { close, more } => {
                let (close, more) = (self.of(close), self.of(more));
                let start = close.start + more.start;
                Width {
                    start,
                    joined: 1,
                    places: more.places + close.places.max(start - 1),
                    open: close.open + more.open,
                }
            }
            Part::Run(run) => Width {
                joined: 1,
                ..self.of(run)
            },
            Part::Text(_) | Part::Any(_) => unreachable!("Widths::of reads {part:?} itself"),
        }
    }

    /// The places and the open strings of the fork, or the run of forks with an
    /// empty option, `parts` begins with. The walk stands at the start of every
    /// option, and goes on in those whose first texts begin alike, each as wide
    /// as it is. `rest` is the width of what follows them, which stands beside
    /// a run's options, and `late` how many places more than one an option that
    /// ends leads to.
    fn fork(&mut self, parts: &[Part], rest: Width, late: usize) -> (usize, usize) {
        let mut options: Vec<Branch> = Vec::new();
        let mut leads = Leads::default();
        // The place past `parts`, where nothing in them stands beside the run.
        let mut past = 1;
        for (i, part) in parts.iter().enumerate() {
            if writes_nothing(std::slice::from_ref(part)) {
                continue;
            }
            let runs = passes(part);
            match part {
                Part::Any(alts) if runs || options.is_empty() => {
                    for alt in alts.iter().filter(|a| !writes_nothing(a)) {
                        let Width { places, open, .. } = self.of(alt);
                        options.push(Branch {
                            places,
                            open,
                            late: true,
                        });
                        self.firsts(alt, String::new(), false, options.len() - 1, &mut leads);
                    }
                    if runs {
                        continue;
                    }
                }
                _ => {
                    options.push(Branch {
                        places: rest.places,
                        open: rest.open,
                        late: false,
                    });
                    let option = options.len() - 1;
                    if matches!(part, Part::Text(_)) {
                        self.left_out(&parts[i..], String::new(), option, &mut leads);
                    } else {
                        self.firsts(&parts[i..], String::new(), false, option, &mut leads);
                    }
                }
            }
            past = 0;
            break;
        }
        let (places, open) = leads.most(&options, late);
        (places + past, open)
    }

    /// The first texts `parts` write after `lead`, into `leads` as option
    /// `option`'s; how many places write them. `folded` says whether `lead` ends
    /// in a text of the same list, which a fork takes into its options.
    fn firsts(
        &self,
        parts: &[Part],
        mut lead: String,
        mut folded: bool,
        option: usize,
        leads: &mut Leads,
    ) -> usize {
        let mut starts = 0;
        for (i, part) in parts.iter().enumerate() {
            let lists: Vec<&[Part]> = match part {
                Part::Text(t) if t.is_empty() => continue,
                Part::Text(t) => {
                    if !extend(&mut lead, t) {
                        let joined = self.known(&parts[i + 1..]).joined;
                        return starts + leads.place([lead], joined, option);
                    }
                    folded = true;
                    continue;
                }
                Part::Any(_) if leads.full() => {
                    let Width { start, joined, .. } = self.known(&parts[i..]);
                    let here = if folded { joined } else { start };
                    return starts + leads.place([lead], here, option);
                }
                Part::Any(alts) if !takes_before(part, self.by_text) && !passes(part) => {
                    alts.iter().map(|a| &a[..]).collect()
                }
                Part::Any(alts) => {
                    for alt in alts.iter().filter(|a| !writes_nothing(a)) {
                        starts += self.firsts(alt, lead.clone(), folded, option, leads);
                    }
                    if !passes(part) {
                        return starts;
                    }
                    // The empty option writes the texts on each side of the
                    // fork, where there are any.
                    let after = &parts[i + 1..];
                    let text = after
                        .iter()
                        .find(|p| !writes_nothing(std::slice::from_ref(p)));
                    if folded || matches!(text, Some(Part::Text(_))) {
                        return starts + self.left_out(after, lead, option, leads);
                    }
                    continue;
                }
                Part::Run(run) => vec![&run[..]],
                Part::Rep { close, more } => vec![&close[..], &more[..]],
                Part::List { .. } => {
                    extend(&mut lead, "[");
                    return starts + leads.place([lead], 2, option);
                }
                Part::Pick(alts) if !leads.full() => {
                    let texts = alts.iter().map(|a| extended(&lead, &a.text));
                    return starts + leads.place(texts, 1, option);
                }
                Part::Num { .. } if !leads.full() => {
                    let texts = NUMBER_STARTS.iter().map(|t| extended(&lead, t));
                    return starts + leads.place(texts, 1, option);
                }
                Part::Pick(_)
                | Part::Num { .. }
                | Part::Free { .. }
                | Part::Name { .. }
                | Part::Rule { .. }
                | Part::Set(_)
                | Part::Space => break,
            };
            // The text before them is one place of its own.
            let mut n = 0;
            for list in lists {
                n += self.firsts(list, lead.clone(), false, option, leads);
            }
            if folded {
                leads.parts_into(lead, n, option);
                return starts + 1;
            }
            return starts + n;
        }
        starts + leads.place([lead], 1, option)
    }

    /// [`Widths::firsts`] where an empty option writes `lead` and the texts
    /// `parts` begin with as one text, and stands past it at the starts of the
    /// parts after them.
    fn left_out(
        &self,
        parts: &[Part],
        mut lead: String,
        option: usize,
        leads: &mut Leads,
    ) -> usize {
        for (i, part) in parts.iter().enumerate() {
            let Part::Text(t) = part else {
                let n = self.firsts(&parts[i..], lead.clone(), false, option, leads);
                leads.parts_into(lead, n, option);
                return 1;
            };
            if !extend(&mut lead, t) {
                break;
            }
        }
        leads.place([lead], 1, option)
    }
}

/// An option of the fork [`Widths::fork`] reads.
struct Branch {
    places: usize,
    open: usize,
    /// Whether it ends before the parts after the fork, not among them.
    late: bool,
}

/// A text the places of a fork's option begin with.
struct Lead {
    text: String,
    option: usize,
    /// The place that writes it, a choice's or a number's one for all its
    /// texts. `None` where one place writes the text and several go on past it.
    place: Option<usize>,
    /// How many places stand here until the text is written: for a `place` of
    /// `None`, one less all that go on past it.
    starts: i64,
}

/// The texts the options of one fork begin with.
#[derive(Default)]
struct Leads {
    leads: Vec<Lead>,
    places: usize,
}

impl Leads {
    fn full(&self) -> bool {
        self.leads.len() >= LEADS_MAX
    }

    /// Adds a place of `option` that writes any of `texts`, and counts as
    /// `starts`, which it returns.
    fn place(
        &mut self,
        texts: impl IntoIterator<Item = String>,
        starts: usize,
        option: usize,
    ) -> usize {
        let place = Some(self.places);
        self.places += 1;
        self.leads.extend(texts.into_iter().map(|text| Lead {
            text,
            option,
            place,
            starts: signed(starts),
        }));
        starts
    }

    /// Says that one place writes `text` and `n` go on past it, each added with
    /// a text that begins so.
    fn parts_into(&mut self, text: String, n: usize, option: usize) {
        if n != 1 {
            self.leads.push(Lead {
                text,
                option,
                place: None,
                starts: 1 - signed(n),
            });
        }
    }

    /// The most places and open strings of `options` a text leaves the walk in:
    /// every place whose text goes on past it, and the whole width of every
    /// option one of whose texts it begins with. In order, the texts that begin
    /// with a text follow it at once, so the texts the one at hand begins with
    /// are a stack.
    fn most(mut self, options: &[Branch], late: usize) -> (usize, usize) {
        /// A text the one at hand begins with.
        struct Open<'t> {
            text: &'t str,
            /// The leads that are this text.
            leads: std::ops::Range<usize>,
            /// The places that write it, and those that write one it begins.
            own: i64,
            past: i64,
            /// The options it leaves the walk in: their places, their open
            /// strings.
            places: usize,
            open: usize,
        }
        self.leads.sort_unstable_by(|a, b| a.text.cmp(&b.text));
        let leads = &self.leads;
        // Each place's last text so far, and how many of the texts on the stack
        // are each option's.
        let mut last: Vec<Option<usize>> = vec![None; self.places];
        let mut held = vec![0usize; options.len()];
        let (mut places, mut open, mut ending) = (0usize, 0usize, 0usize);
        let (mut most_places, mut most_open) = (0i64, 0usize);
        let mut stack = vec![Open {
            text: "",
            leads: 0..0,
            own: 0,
            past: 0,
            places: 0,
            open: 0,
        }];
        let mut k = 0;
        loop {
            let text = leads.get(k).map(|l| l.text.as_str());
            while let Some(done) =
                stack.pop_if(|o| !text.is_some_and(|text| text.starts_with(o.text)))
            {
                most_places = most_places.max(signed(done.places) + done.past);
                most_open = most_open.max(done.open);
                for lead in leads[done.leads].iter().filter(|l| l.place.is_some()) {
                    held[lead.option] -= 1;
                    if held[lead.option] == 0 {
                        let option = &options[lead.option];
                        places -= option.places;
                        open -= option.open;
                        ending -= usize::from(option.late);
                    }
                }
                if let Some(before) = stack.last_mut() {
                    before.past += done.own + done.past;
                }
            }
            let Some(text) = text else {
                break;
            };
            let first = k;
            let mut own = 0;
            while let Some(lead) = leads.get(k).filter(|l| l.text == text) {
                own += lead.starts;
                if let Some(place) = lead.place {
                    // A place counts once in a text two of its own begin with:
                    // the last on the stack at or before the other.
                    if let Some(other) = last[place].replace(k) {
                        if other >= first {
                            own -= lead.starts;
                        } else {
                            let both = stack.partition_point(|o| o.leads.start <= other) - 1;
                            stack[both].past -= lead.starts;
                        }
                    }
                    if held[lead.option] == 0 {
                        let option = &options[lead.option];
                        places += option.places;
                        open += option.open;
                        ending += usize::from(option.late);
                    }
                    held[lead.option] += 1;
                }
                k += 1;
            }
            stack.push(Open {
                text,
                leads: first..k,
                own,
                past: 0,
                places: places + if ending > 0 { late } else { 0 },
                open,
            });
        }
        let most_places = usize::try_from(most_places).expect("the walk stands somewhere");
        (most_places, most_open)
    }
}

/// `n` places as a term of a sum that takes some away.
fn signed(n: usize) -> i64 {
    i64::try_from(n).expect("a request's schemas are fewer")
}

/// Whether `part` is a fork with an empty option: an optional property's, or
/// that of an object that requires none.
fn passes(part: &Part) -> bool {
    matches!(part, Part::Any(alts) if alts.iter().any(|a| writes_nothing(a)))
}

/// Whether the last of `parts` that writes anything is a fork with an empty
/// option.
fn passes_last(parts: &[Part]) -> bool {
    parts
        .iter()
        .rev()
        .find(|p| !writes_nothing(std::slice::from_ref(p)))
        .is_some_and(passes)
}

/// Whether `parts` write no text: the option that leaves an optional property
/// out.
fn writes_nothing(parts: &[Part]) -> bool {
    parts
        .iter()
        .all(|p| matches!(p, Part::Text(t) if t.is_empty()))
}

/// The characters a JSON number begins with.
const NUMBER_STARTS: [&str; 11] = ["-", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];

/// Adds what fits of `text` to `lead`, [`LEAD_MAX`] bytes at most; whether all
/// of it did.
fn extend(lead: &mut String, text: &str) -> bool {
    let mut end = text.len().min(LEAD_MAX - lead.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    lead.push_str(&text[..end]);
    end == text.len()
}

/// `lead` and what fits of `text` after it ([`extend`]).
fn extended(lead: &str, text: &str) -> String {
    let mut lead = lead.to_owned();
    extend(&mut lead, text);
    lead
}

/// The places, and the free strings and numbers, a walk of `parts`' program can
/// have open at once; `by_text` as [`Env::watched`] compiles them.
pub(super) fn width(parts: &[Part], by_text: bool) -> (usize, usize) {
    let mut widths = Widths {
        by_text,
        ..Widths::default()
    };
    let Width { places, open, .. } = widths.of(parts);
    (places, open)
}

/// Refuses `parts` when a walk of their program could stand in more places at
/// once than a token is allowed to cost ([`PLACES_MAX`], [`OPEN_MAX`]), or a
/// watched one's text is more than a compile may tokenise ([`COMPILE_BYTES`]),
/// before the program is built.
pub(super) fn held(parts: &[Part], env: &Env<'_>) -> Result<(), Refusal> {
    if env.by_text && size::tokenised(parts, COMPILE_BYTES) > COMPILE_BYTES {
        return Err(too_long());
    }
    let (places, open) = width(parts, env.by_text);
    if open > OPEN_MAX {
        return Err(outside(format!(
            "up to {open} free strings and numbers of the schema can be open at once, more than \
             the {OPEN_MAX} this server follows: that many schemas of an anyOf begin alike"
        )));
    }
    if places > PLACES_MAX {
        return Err(outside(format!(
            "up to {places} options of the schema can be open at once, more than the {PLACES_MAX} \
             this server follows (an anyOf's schemas and an object's optional properties, \
             {BRANCHES_MAX} of either at most, count together where one holds the other)"
        )));
    }
    Ok(())
}

/// `parts` as a program of ids.
pub(crate) fn compile(parts: &[Part], env: &Env<'_>) -> Result<Program, Refusal> {
    compile_in(parts, env, false)
}

/// `parts` as a program; `reached` says whether an end token can reach its
/// first step (an option of a fork, what follows a string or a number, or a
/// watched call's program, which the text after its opener enters).
pub(super) fn compile_in(parts: &[Part], env: &Env<'_>, reached: bool) -> Result<Program, Refusal> {
    #[cfg(test)]
    COMPILED.with(|n| n.set(n.get() + 1));
    // Each choice's pointer, by the choice's place among the choices (merging
    // texts moves no choice).
    let mut pointers = pointers(parts).into_iter();
    let parts = merged(parts);
    let mut steps = Vec::new();
    let mut reach = reached || env.by_text;
    let mut pre = String::new();
    // The bytes of the next text a raw value's step holds as its close.
    let mut cut = 0;
    // The end of the tag before a raw value that the value writes.
    let mut lead = None;
    let mut i = 0;
    while i < parts.len() {
        let part = &parts[i];
        i += 1;
        match part {
            Part::Text(t)
                if parts
                    .get(i)
                    .is_some_and(|next| takes_before(next, env.by_text)) =>
            {
                pre = t[std::mem::take(&mut cut)..].to_owned();
            }
            Part::Text(t) => {
                let mut t = &t[std::mem::take(&mut cut)..];
                if raw_next(&parts, i) && !env.by_text {
                    let (head, l) = heal(t, env)?;
                    t = head;
                    lead = l;
                }
                if !t.is_empty() {
                    steps.push(Step::Forced(text_step(t, reach, env)?));
                    reach = env.by_text;
                }
            }
            Part::Pick(alts) if env.by_text && alts.iter().all(|a| a.then.is_empty()) => {
                steps.push(match alts.as_slice() {
                    [only] if !only.text.is_empty() => {
                        Step::Forced(text_step(&only.text, true, env)?)
                    }
                    _ => Step::Word(words(alts, env)?),
                });
                reach = true;
            }
            Part::Pick(alts) => {
                if alts.iter().any(|a| !a.then.is_empty()) && i != parts.len() {
                    return Err(refuse(
                        "internal: a choice with continuations is not last in its list".to_owned(),
                    ));
                }
                // The options are a JSON string's body where the program writes
                // a quote on each side of the choice.
                let quoted = matches!(
                    i.checked_sub(2).map(|before| &parts[before]),
                    Some(Part::Text(before)) if before.ends_with('"')
                ) && matches!(parts.get(i), Some(Part::Text(after)) if after.starts_with('"'));
                let mut t = trie(alts, env, quoted)?;
                // A forced call's tool is no property's value.
                t.field = pointers.next().flatten().filter(|_| !t.tool).map(Arc::from);
                steps.push(Step::Pick(Box::new(t)));
                reach = env.by_text;
            }
            Part::Free { max, style } => {
                let (step, close) = free_step(*max, *style, parts.get(i), lead.take(), env)?;
                steps.push(Step::Free(step));
                cut = close;
                reach = true;
            }
            Part::Name { style, names } => {
                let (mut step, close) = free_step(None, *style, parts.get(i), lead.take(), env)?;
                step.names = Some(Arc::clone(names));
                steps.push(Step::Free(step));
                cut = close;
                reach = true;
            }
            Part::Num { integer } => {
                steps.push(Step::Num(match (integer, env.by_text) {
                    (false, _) => Digits::Any,
                    (true, false) => Digits::Plain,
                    (true, true) => Digits::Whole,
                }));
                reach = true;
            }
            Part::Space => steps.push(Step::Space),
            Part::Set(set) => steps.push(Step::Set(set_step(set, env)?)),
            Part::Rule { after, style } => {
                steps.push(Step::Rule(env.rule(*after, *style)));
                reach = true;
            }
            Part::Rep { close, more } => {
                steps.push(Step::Rep {
                    close: Arc::new(compile_in(close, env, true)?),
                    more: Arc::new(compile_in(more, env, true)?),
                });
                reach = true;
            }
            Part::Run(run) => {
                steps.push(Step::Sub(env.run(run, reach)?));
                reach = true;
            }
            Part::Any(_) | Part::List { .. } => {
                let mut post = match parts.get(i) {
                    Some(Part::Text(t)) if takes_after(part, env.by_text) => {
                        i += 1;
                        t.as_str()
                    }
                    _ => "",
                };
                if raw_next(&parts, i) && !env.by_text {
                    let (head, l) = heal(post, env)?;
                    post = head;
                    lead = l;
                }
                steps.push(fork(part, &std::mem::take(&mut pre), post, env)?);
                reach = true;
            }
        }
    }
    Ok(Program {
        steps: steps.into(),
    })
}

/// Whether the part at `i` is a raw value.
fn raw_next(parts: &[Part], i: usize) -> bool {
    parts.get(i).is_some_and(is_raw)
}

fn is_raw(part: &Part) -> bool {
    matches!(
        part,
        Part::Free {
            style: Style::Raw(_),
            ..
        } | Part::Name {
            style: Style::Raw(_),
            ..
        }
    )
}

/// Whether the text before `part` goes into each of its options: a fork's does,
/// but in a watched program, whose walk goes on past a text's end by itself.
fn takes_before(part: &Part, by_text: bool) -> bool {
    match part {
        Part::Any(_) => !by_text,
        Part::List { .. } => true,
        _ => false,
    }
}

/// Whether the text after `part`, a fork, goes into each of its options: in a
/// watched program one's with a raw value last, whose step holds its close.
fn takes_after(part: &Part, by_text: bool) -> bool {
    match part {
        Part::Any(alts) => !by_text || alts.iter().any(|a| a.last().is_some_and(is_raw)),
        _ => true,
    }
}

/// `set`'s members as programs, each compiled once wherever it stands among the
/// others, and the texts between them.
fn set_step(set: &Set, env: &Env<'_>) -> Result<SetStep, Refusal> {
    let program = |parts: &[Part]| compile_in(parts, env, true);
    let members = set
        .members
        .iter()
        .map(|m| Ok((Arc::new(program(&m.parts)?), m.required)));
    let other = set.other.as_deref().map(program);
    Ok(SetStep {
        members: members.collect::<Result<_, Refusal>>()?,
        other: other.transpose()?.map(Arc::new),
        sep: env.between(set.sep, true)?,
        none: env.between(set.none, false)?,
    })
}

/// `text`, the tag before a raw value, split where the value's first token
/// takes over: the text forced, and the text of its last token, which the
/// value writes (`None` when that token is special, which no other token
/// spells, or a split character).
fn heal<'t>(text: &'t str, env: &Env<'_>) -> Result<(&'t str, Option<String>), Refusal> {
    let ids = env.encode(text)?;
    let Some(&last) = ids.last() else {
        return Ok((text, None));
    };
    let piece = env.vocab.piece(last);
    if env.tok.is_special(last)
        || piece.is_empty()
        || piece.contains(char::REPLACEMENT_CHARACTER)
        || !text.ends_with(piece)
    {
        return Ok((text, None));
    }
    Ok((&text[..text.len() - piece.len()], Some(piece.to_owned())))
}

/// [`forced`] as a step holds it: a watched program's texts once each
/// ([`Env::watched`]).
fn text_step(text: &str, reached: bool, env: &Env<'_>) -> Result<Arc<Forced>, Refusal> {
    if !env.by_text {
        return forced(text, reached, env).map(Arc::new);
    }
    if let Some(held) = env.texts.borrow().get(text) {
        return Ok(Arc::clone(held));
    }
    let f = Arc::new(forced(text, false, env)?);
    env.texts
        .borrow_mut()
        .insert(text.to_owned(), Arc::clone(&f));
    Ok(f)
}

/// The special tokens among `ids`, a text's.
fn tags(ids: &[u32], env: &Env<'_>) -> Box<[Tag]> {
    let mut end = 0;
    let all = ids.iter().map(|&id| {
        let at = end;
        end += env.vocab.bytes(id).len();
        Tag { id, at, end }
    });
    all.filter(|t| env.tok.is_special(t.id)).collect()
}

/// A forced text's step; `reached` adds the rest after each character
/// boundary an end token can reach inside it, bounded by the longest piece.
fn forced(text: &str, reached: bool, env: &Env<'_>) -> Result<Forced, Refusal> {
    let ids = env.encode(text)?;
    no_stop(&ids, text, env)?;
    let tags = tags(&ids, env);
    let mut rests = Vec::new();
    if reached {
        let max_bytes = env.vocab.longest_piece();
        for (at, _) in text
            .char_indices()
            .skip(1)
            .take_while(|&(at, _)| at <= max_bytes)
        {
            let rest = env.encode(&text[at..])?;
            no_stop(&rest, text, env)?;
            rests.push((at, Ids::of(rest, text, env.vocab, false)));
        }
    }
    Ok(Forced {
        ids: Ids::of(ids, text, env.vocab, env.by_text),
        text: text.to_owned(),
        tags,
        rests,
    })
}

/// Adds to `f` the rest after each character boundary within the longest
/// piece of a point in `points` that it does not hold yet.
fn rests_near(f: &mut Forced, points: &[usize], env: &Env<'_>) -> Result<(), Refusal> {
    let reach = env.vocab.longest_piece();
    let mut added = Vec::new();
    for (at, _) in f.text.char_indices().skip(1) {
        if f.rest(at).is_none() && points.iter().any(|&p| at + reach > p && at <= p + reach) {
            let rest = env.encode(&f.text[at..])?;
            no_stop(&rest, &f.text, env)?;
            added.push((at, Ids::of(rest, &f.text, env.vocab, false)));
        }
    }
    f.rests.extend(added);
    f.rests.sort_unstable_by_key(|r| r.0);
    Ok(())
}

/// `progs`, a fork's options, with each first text's rests near where it
/// parts from the other options' first texts ([`parting_points`]). The walk
/// follows the options together up to there, and at a decision a head takes
/// any token that spells a prefix of its text and goes on with the rest after
/// it ([`Walk::split_rest`]). A watched program's need none.
fn parted(mut progs: Vec<Program>, env: &Env<'_>) -> Result<Vec<Arc<Program>>, Refusal> {
    if !env.by_text {
        let firsts: Vec<Option<&str>> = progs.iter().map(first_text).collect();
        let points = parting_points(&firsts);
        for (p, points) in progs.iter_mut().zip(&points) {
            if let Some(Step::Forced(f)) = p.steps.first_mut()
                && !points.is_empty()
            {
                rests_near(Arc::make_mut(f), points, env)?;
            }
        }
    }
    Ok(progs.into_iter().map(Arc::new).collect())
}

/// For each text, the byte offsets where it parts from another text of
/// `texts`: the lengths of its common prefixes with the texts that differ
/// from it, distinct. A text equal to another never parts from it.
fn parting_points(texts: &[Option<&str>]) -> Vec<Vec<usize>> {
    let mut order: Vec<(usize, &str)> = texts
        .iter()
        .enumerate()
        .filter_map(|(i, t)| Some((i, (*t)?)))
        .collect();
    order.sort_unstable_by_key(|&(_, t)| t);
    // The common prefix of two texts in sorted order is the least of the
    // common prefixes of the neighbours between them.
    let next: Vec<usize> = order
        .windows(2)
        .map(|w| common_prefix(w[0].1, w[1].1))
        .collect();
    let mut points = vec![Vec::new(); texts.len()];
    for (k, &(i, text)) in order.iter().enumerate() {
        let mut found = Vec::new();
        let walk = |run: &mut usize, cp: usize, other: &str, found: &mut Vec<usize>| {
            *run = (*run).min(cp);
            if other != text && !found.contains(run) {
                found.push(*run);
            }
        };
        let mut run = usize::MAX;
        for j in k + 1..order.len() {
            walk(&mut run, next[j - 1], order[j].1, &mut found);
        }
        let mut run = usize::MAX;
        for j in (0..k).rev() {
            walk(&mut run, next[j], order[j].1, &mut found);
        }
        points[i] = found;
    }
    points
}

/// A program of one forced text that an end token can reach.
fn text_program(text: &str, env: &Env<'_>) -> Result<Arc<Program>, Refusal> {
    Ok(Arc::new(Program {
        steps: Box::new([Step::Forced(text_step(text, true, env)?)]),
    }))
}

/// A fork's step, with `pre` and `post`, the texts on each side of it, inside
/// each option. A list's item is compiled once: its leading and trailing texts
/// go into the texts around it (`[` and the lead, the trail and `, ` and the
/// lead, the trail and `]`), so each of those is tokenised whole.
fn fork(part: &Part, pre: &str, post: &str, env: &Env<'_>) -> Result<Step, Refusal> {
    match part {
        Part::Any(alts) => {
            let progs = alts
                .iter()
                .map(|a| {
                    let mut parts = vec![Part::Text(pre.to_owned())];
                    parts.extend(a.iter().cloned());
                    parts.push(Part::Text(post.to_owned()));
                    compile_in(&parts, env, true)
                })
                .collect::<Result<Vec<_>, Refusal>>()?;
            Ok(Step::Fork {
                progs: parted(progs, env)?,
                array: false,
            })
        }
        Part::List { item } => {
            let mut body = merged(item);
            let lead = match body.first() {
                Some(Part::Text(t)) => {
                    let t = t.clone();
                    body.remove(0);
                    t
                }
                _ => String::new(),
            };
            let trail = match body.last() {
                Some(Part::Text(t)) => {
                    let t = t.clone();
                    body.pop();
                    t
                }
                _ => String::new(),
            };
            let body = if body.is_empty() {
                None
            } else {
                Some(Arc::new(compile_in(&body, env, true)?))
            };
            let item_after = |text: String| -> Result<Vec<Step>, Refusal> {
                let mut steps = vec![Step::Forced(text_step(&text, true, env)?)];
                steps.extend(body.clone().map(Step::Sub));
                Ok(steps)
            };
            let rep = Step::Rep {
                close: text_program(&format!("{trail}]{post}"), env)?,
                more: Arc::new(Program {
                    steps: item_after(format!("{trail}, {lead}"))?.into(),
                }),
            };
            let mut first = item_after(format!("{pre}[{lead}"))?;
            first.push(rep);
            let empty = Program {
                steps: Box::new([Step::Forced(text_step(
                    &format!("{pre}[]{post}"),
                    true,
                    env,
                )?)]),
            };
            Ok(Step::Fork {
                progs: parted(
                    vec![
                        empty,
                        Program {
                            steps: first.into(),
                        },
                    ],
                    env,
                )?,
                array: true,
            })
        }
        _ => Err(refuse("internal: a fork of no options".to_owned())),
    }
}

/// The text a program forces first, when it starts with forced text.
fn first_text(p: &Program) -> Option<&str> {
    match p.steps.first() {
        Some(Step::Forced(f)) => Some(&f.text),
        _ => None,
    }
}

/// The byte length of the longest run of whole characters `a` and `b` both
/// start with.
fn common_prefix(a: &str, b: &str) -> usize {
    a.char_indices()
        .zip(b.chars())
        .find(|&((_, x), y)| x != y)
        .map_or_else(|| a.len().min(b.len()), |((at, _), _)| at)
}

/// `alts`, each the whole of its option, as a watched program's choice.
fn words(alts: &[Alt], env: &Env<'_>) -> Result<Words, Refusal> {
    if alts.is_empty() {
        return Err(refuse("a choice with no option".to_owned()));
    }
    let mut all = Vec::with_capacity(alts.len());
    for alt in alts {
        no_stop(&env.encode(&alt.text)?, &alt.text, env)?;
        all.push(Box::from(alt.text.as_str()));
    }
    all.sort_unstable();
    all.dedup();
    Ok(Words(all.into()))
}

/// `alts` as a choice's trie; `quoted` says the program writes the options
/// between a JSON string's quotes.
fn trie(alts: &[Alt], env: &Env<'_>, quoted: bool) -> Result<Trie, Refusal> {
    if alts.is_empty() {
        return Err(refuse("a choice with no option".to_owned()));
    }
    let mut nodes = vec![Node::default()];
    let mut subs = Vec::with_capacity(alts.len());
    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(alts.len());
    for (k, alt) in alts.iter().enumerate() {
        let ids = env.encode(&alt.text)?;
        if ids.is_empty() {
            return Err(outside(format!(
                "the option {:?} tokenises to no token",
                alt.text
            )));
        }
        no_stop(&ids, &alt.text, env)?;
        let clash = |other: usize| {
            outside(format!(
                "the options {:?} and {:?} tokenise so that one is a prefix of the other \
                 (ids {:?} and {:?}): the choice between them would be ambiguous",
                alts[other].text, alt.text, seqs[other], ids
            ))
        };
        let mut at = 0;
        for &id in &ids {
            if let Some(other) = nodes[at].leaf {
                return Err(clash(other));
            }
            at = match nodes[at].kids.binary_search_by_key(&id, |&(i, _)| i) {
                Ok(p) => nodes[at].kids[p].1,
                Err(p) => {
                    nodes.push(Node::default());
                    let child = nodes.len() - 1;
                    nodes[at].kids.insert(p, (id, child));
                    child
                }
            };
        }
        if let Some(other) = nodes[at].leaf {
            return Err(clash(other));
        }
        if !nodes[at].kids.is_empty() {
            // An earlier option runs on past this one.
            let other = seqs.iter().position(|s| s.starts_with(&ids)).unwrap_or(0);
            return Err(clash(other));
        }
        nodes[at].leaf = Some(k);
        seqs.push(ids);
        subs.push(if alt.then.is_empty() {
            None
        } else {
            Some(Arc::new(compile(&alt.then, env)?))
        });
    }
    Ok(Trie {
        nodes,
        subs,
        labels: alts.iter().map(|a| read_label(&a.text, quoted)).collect(),
        field: None,
        tool: alts.iter().any(|a| !a.then.is_empty()),
    })
}

/// An option's text as a reader of the reply sees it: the JSON string the
/// escaped body spells where the program writes it between a string's quotes
/// (`quoted`), else the body itself — a number, `true`, or a raw value's text,
/// which no escape touched (`C:\temp` is those characters).
fn read_label(body: &str, quoted: bool) -> String {
    if !quoted {
        return body.to_owned();
    }
    serde_json::from_str::<String>(&format!("\"{body}\"")).unwrap_or_else(|_| body.to_owned())
}

/// The JSON pointer (RFC 6901) of each choice of `parts`, in order: the keys
/// down from the root of the value the list writes, read off the texts the
/// schema spells an object in — `{`, a member's `"key": ` and `}` — and the tag
/// of a chat format's parameter before its value. `None` where no key leads to
/// the choice (a forced call's tool, an array's item). A choice inside an
/// anyOf, an optional property or an array is compiled from a list of its own,
/// so its pointer starts there.
fn pointers(parts: &[Part]) -> Vec<Option<String>> {
    // The parameter a chat format's markup opened, outside any object, and
    // the key of the member each open object stands at.
    let mut root: Option<String> = None;
    let mut keys: Vec<Option<String>> = Vec::new();
    let mut out = Vec::new();
    for part in parts {
        match part {
            Part::Text(t) if t == "{" => keys.push(None),
            Part::Text(t) if t == "}" => {
                keys.pop();
            }
            Part::Text(t) => match keys.last_mut() {
                Some(at) => {
                    if let Some(key) = member_key(t) {
                        *at = Some(key);
                    }
                }
                None => {
                    if let Some(key) = markup_key(t) {
                        root = Some(key);
                    }
                }
            },
            Part::Pick(_) => out.push(pointer(root.as_deref(), &keys)),
            _ => {}
        }
    }
    out
}

/// `root` and `keys` as a JSON pointer, `None` where an open object stands at
/// no member or no key leads anywhere.
fn pointer(root: Option<&str>, keys: &[Option<String>]) -> Option<String> {
    let keys = keys.iter().map(|k| k.as_deref());
    let mut out = String::new();
    for key in root.map(Some).into_iter().chain(keys) {
        out.push('/');
        out.push_str(&key?.replace('~', "~0").replace('/', "~1"));
    }
    (!out.is_empty()).then_some(out)
}

/// The key of the member a text writes: `"key": `, after `, ` where it is not
/// the object's first.
fn member_key(text: &str) -> Option<String> {
    let t = text.strip_prefix(", ").unwrap_or(text);
    let inner = t.strip_prefix('"')?.strip_suffix("\": ")?;
    serde_json::from_str::<String>(&format!("\"{inner}\""))
        .ok()
        .filter(|key| !key.is_empty())
}

/// The parameter a chat format's tag names where a text ends in one: Qwen's
/// `<parameter=KEY>`, GLM's `<arg_key>KEY</arg_key><arg_value>`, and the
/// `name="KEY"` of a DSML or ATEM parameter. `None` for any other text.
fn markup_key(text: &str) -> Option<String> {
    let t = text.trim_end_matches([' ', '\n']);
    let key = if let Some(head) = t.strip_suffix("<arg_value>") {
        head.strip_suffix("</arg_key>")?.rsplit_once("<arg_key>")?.1
    } else {
        let head = t.strip_suffix('>')?;
        match head.rsplit_once("<parameter=") {
            Some((_, key)) if !key.contains(['<', '>']) => key,
            _ => head.rsplit_once(" name=\"")?.1.split_once('"')?.0,
        }
    };
    (!key.is_empty()).then(|| key.to_owned())
}

/// A free string's step, and the bytes of the text after it the step holds.
/// `next` is the part after it: a JSON string's text after it, when it is in
/// the same list, opens with its closing quote; a raw value's begins with its
/// close, which the value's step holds. `lead` is the end of the tag before a
/// raw value that the value's first token writes.
fn free_step(
    max: Option<usize>,
    style: Style,
    next: Option<&Part>,
    lead: Option<String>,
    env: &Env<'_>,
) -> Result<(FreeStep, usize), Refusal> {
    let tail = match next {
        Some(Part::Text(t)) => Some(t.as_str()),
        _ => None,
    };
    let body = match style {
        Style::Json | Style::JsonInMarkup(_) => {
            if tail.is_some_and(|t| !t.starts_with('"')) {
                return Err(refuse(
                    "internal: a JSON string's closing text does not begin with a quote".to_owned(),
                ));
            }
            env.vocab.json_str(match style {
                Style::JsonInMarkup(tags) => Some(tags),
                _ => None,
            })?
        }
        Style::Raw(ends) => {
            if !tail.is_some_and(|t| t.starts_with(ends.close)) {
                return Err(refuse(format!(
                    "internal: a raw value is not followed by its close {:?}",
                    ends.close
                )));
            }
            let tags = env.vocab.raw_tags(ends, env.tok)?;
            if let Some(m) = max
                && tags.need(0) > m
            {
                return Err(outside(format!(
                    "a raw value of at most {m} characters cannot end at {:?} with this \
                     vocabulary",
                    ends.close
                )));
            }
            let held = tags.held();
            let body = Body::Raw {
                tags,
                lead: lead.map(String::into_boxed_str),
            };
            return Ok((
                FreeStep {
                    body,
                    max,
                    names: None,
                },
                held,
            ));
        }
    };
    if let Some(tail) = tail
        && !env.vocab.prefixes_of(tail)
    {
        return Err(outside(format!(
            "no token of the vocabulary is a prefix of {tail:?}, so a free string before it \
             could never end"
        )));
    }
    Ok((
        FreeStep {
            body: Body::Json(body),
            max,
            names: None,
        },
        0,
    ))
}

/// Any JSON value, its strings in `style`: compact, with one space after `:` and
/// `,`, as a schema's text is. The values an object or an array of it holds are
/// the program's rules ([`Part::Rule`]).
pub(crate) fn any_value(style: Style) -> Part {
    let text = |t: &str| Part::Text(t.to_owned());
    Part::Any(vec![
        vec![text("\""), Part::Free { max: None, style }, text("\"")],
        vec![Part::Num { integer: false }],
        vec![any_object(style)],
        vec![any_array(style)],
        vec![text("true")],
        vec![text("false")],
        vec![text("null")],
    ])
}

/// Any JSON object, the empty one too ([`any_value`]).
pub(super) fn any_object(style: Style) -> Part {
    Part::Any(vec![
        vec![Part::Text("{}".to_owned())],
        members("{\"", &any_member(style)),
    ])
}

/// Any JSON array, the empty one too ([`any_value`]).
pub(super) fn any_array(style: Style) -> Part {
    let text = |t: &str| Part::Text(t.to_owned());
    let item = |after| Part::Rule { after, style };
    Part::Any(vec![
        vec![text("[]")],
        vec![
            text("["),
            item(After::Opening),
            Part::Rep {
                close: vec![text("]")],
                more: vec![item(After::Item)],
            },
        ],
    ])
}

/// Any JSON value a watched call writes, its strings in `style`: as
/// [`any_value`], with the whitespace the model writes.
fn any_spaced(style: Style) -> Part {
    let text = |t: &str| Part::Text(t.to_owned());
    Part::Any(vec![
        vec![text("\""), Part::Free { max: None, style }, text("\"")],
        vec![Part::Num { integer: false }],
        spaced_object(style),
        spaced_array(style),
        vec![text("true")],
        vec![text("false")],
        vec![text("null")],
    ])
}

/// [`any_spaced`] with no value in its arrays and objects.
fn flat_value(style: Style) -> Part {
    let text = |t: &str| Part::Text(t.to_owned());
    Part::Any(vec![
        vec![text("\""), Part::Free { max: None, style }, text("\"")],
        vec![Part::Num { integer: false }],
        vec![text("{"), Part::Space, text("}")],
        vec![text("["), Part::Space, text("]")],
        vec![text("true")],
        vec![text("false")],
        vec![text("null")],
    ])
}

/// A value of [`any_spaced`] by its rule, which a program holds once.
pub(crate) fn spaced_value(style: Style) -> Part {
    Part::Rule {
        after: After::Opening,
        style,
    }
}

/// Any JSON object a watched call writes ([`any_spaced`]).
pub(super) fn spaced_object(style: Style) -> Vec<Part> {
    let member = vec![
        Part::Text("\"".to_owned()),
        Part::Free { max: None, style },
        Part::Text("\":".to_owned()),
        Part::Space,
        spaced_value(style),
    ];
    spaced(["{", "}"], member)
}

/// Any JSON array a watched call writes ([`any_spaced`]).
pub(super) fn spaced_array(style: Style) -> Vec<Part> {
    spaced(["[", "]"], vec![spaced_value(style)])
}

/// `open`, any number of `item`s apart by commas, and `close`, with the
/// whitespace the model writes around each: a [`Set`] of undeclared members
/// alone, which holds the item once.
pub(super) fn spaced([open, close]: [&str; 2], mut item: Vec<Part>) -> Vec<Part> {
    let text = |t: &str| Part::Text(t.to_owned());
    item.push(Part::Space);
    let items = Set {
        members: Vec::new(),
        other: Some(item),
        sep: ",",
        none: "",
    };
    vec![
        text(open),
        Part::Space,
        Part::Set(Arc::new(items)),
        text(close),
    ]
}

/// A member of any name and any value, from the name's first character
/// ([`members`]).
pub(super) fn any_member(style: Style) -> [Part; 2] {
    let after = After::Name;
    [Part::Free { max: None, style }, Part::Rule { after, style }]
}

/// One `member` or more, each written from its name's first character, and the
/// close of the object they end: `open` is the text up to the first one's name.
pub(super) fn members(open: &str, member: &[Part]) -> Vec<Part> {
    let after = |open: &str| {
        let mut parts = vec![Part::Text(open.to_owned())];
        parts.extend(member.iter().cloned());
        parts
    };
    let mut parts = after(open);
    parts.push(Part::Rep {
        close: vec![Part::Text("}".to_owned())],
        more: after(", \""),
    });
    parts
}

/// Any JSON object of at least one member, its strings in `style`. An empty
/// reply object answers no request, and a model that would open a
/// pretty-printed one (`{` and a newline) is left `{}` or `{"` to pick from, so
/// the empty one is the nested values' alone.
pub(crate) fn json_object(style: Style, env: &Env<'_>) -> Result<Program, Refusal> {
    compile(&members("{\"", &any_member(style)), env)
}

/// One child of a choice's node at a decision: its id, the logit the engine's own
/// row holds for it (before any bias or script filter changed the row the pick
/// was drawn from), and the option it leads to alone (`None` when more than one
/// option lies below it).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Kid {
    pub id: u32,
    pub logit: f32,
    pub option: Option<usize>,
}

/// A pick among the children of a choice's node (more than one), as the engine's
/// own row held them.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Decision {
    /// In ascending id order.
    pub kids: Vec<Kid>,
    /// The child taken.
    pub picked: u32,
    /// The text of each option of the choice as a reader of the reply sees it,
    /// by option ([`Kid::option`]; [`read_label`]).
    pub labels: Arc<[String]>,
    /// The JSON pointer of the value the options are, where the program's text
    /// names it ([`pointers`]); `None` for a forced call's tool.
    pub field: Option<Arc<str>>,
    /// The log-sum-exp of the engine's whole row at the decision
    /// ([`log_sum_exp`]), `Some` only where the watch asked for it
    /// ([`Watch::with_mass`]).
    pub lse: Option<f32>,
    /// Whether every option is one token after the leading run the options
    /// share: then a child's logit is its option's and the row's mass at the
    /// children is the labels' own. With a longer option the children are first
    /// tokens only.
    pub exact: bool,
    /// Whether the options are a forced call's tools and not the values of one
    /// property.
    pub tool: bool,
}

impl Decision {
    /// Option `option`'s text as a person reads it ([`read_label`]). Empty for
    /// an index past the options.
    pub(crate) fn label(&self, option: usize) -> String {
        self.labels.get(option).cloned().unwrap_or_default()
    }
}

/// The decisions of the walk that follows a constraint, in order, for the
/// route that reads them once the generation is done. A walk starts the record
/// afresh.
#[derive(Clone, Debug, Default)]
pub(crate) struct Watch {
    record: Arc<Mutex<Vec<Decision>>>,
    /// Whether each decision carries the whole row's log-sum-exp: one pass
    /// over the vocabulary at each decision, which a watch that reads only
    /// the options' own logits does not pay.
    mass: bool,
}

impl Watch {
    /// A watch whose decisions carry [`Decision::lse`].
    pub(crate) fn with_mass() -> Watch {
        Watch {
            record: Arc::default(),
            mass: true,
        }
    }

    /// Whether its decisions carry [`Decision::lse`].
    pub(crate) fn has_mass(&self) -> bool {
        self.mass
    }

    /// The decisions so far, taken out.
    pub(crate) fn take(&self) -> Vec<Decision> {
        std::mem::take(&mut *relock(&self.record))
    }
}

/// The sum of `exp(x - max)` over `row`, in `f64`: the one pass over a row's
/// vocabulary that its log-sum-exp costs, the owner of both readers of it
/// ([`log_sum_exp`] and the logprobs collector, which has `max` from the loop
/// that checks the row). `max` is the row's largest finite value.
pub(crate) fn exp_sum(row: &[f32], max: f32) -> f64 {
    // `(-55.0f32).exp() ≈ 1.3e-24`; even across 1M tokens its sum is `< 1.3e-18`,
    // well below half an ULP (`1.11e-16`) of `sum >= 1.0`. `NaN <= -55.0` is
    // false so non-finite entries still propagate.
    let mut sum = 0.0f64;
    for &l in row {
        let d = l - max;
        if d <= -55.0 {
            continue;
        }
        sum += f64::from(d.exp());
    }
    sum
}

/// The natural log of the sum of `exp` over `row`: `max + ln Σ exp(x - max)`.
/// NaN when the row holds a NaN, or no finite value, never a number made up
/// of the rest. A decision's `mass` pays this one pass over the whole
/// vocabulary ([`exp_sum`]).
pub(crate) fn log_sum_exp(row: &[f32]) -> f32 {
    let mut max = f32::NEG_INFINITY;
    let mut nan = false;
    for &x in row {
        nan |= x.is_nan();
        max = if x > max { x } else { max };
    }
    if nan || !max.is_finite() {
        return f32::NAN;
    }
    max + (exp_sum(row, max).ln() as f32)
}

/// Whether `row` holds a value over `most`. A block is read whole, so the compiler
/// has its compares side by side, and the first that holds one ends the read.
fn any_over(row: &[f32], most: f32) -> bool {
    let mut blocks = row.chunks(1024);
    blocks.any(|block| block.iter().fold(false, |over, &l| over | (l > most)))
}

/// The text that opens a call in a chat format's markup, and the program a
/// walk follows from it: what a `tool_choice: auto` request's free text is
/// watched for. `special` is the one id that writes `text` when the
/// vocabulary holds it as a special token: the opener is then markup only
/// where that id wrote it, as the format's own scan reads it, and ordinary
/// ids spelling the same characters stay free text. Without one, the opener
/// is watched for on the text of the ids taken, ending a piece of them.
/// `written` is for an opener that holds one special token among ordinary
/// ones (DSML's): that token's id, and the opener as [`dsml::written`] spells
/// it, which only that id's own text completes.
pub(crate) struct Opener {
    pub text: &'static str,
    pub special: Option<u32>,
    pub written: Option<(u32, &'static str)>,
    pub prog: Arc<Program>,
}

/// A request's constraint, built once and shared by the walks that follow it.
#[derive(Clone)]
pub(crate) struct Constraint {
    prog: Arc<Program>,
    /// The programs a [`Step::Rule`] names, by index.
    rules: Arc<[Arc<Program>]>,
    /// The ids that close an open think span, forced first when the prompt
    /// leaves one open and the program does not follow the reasoning.
    close: Arc<[u32]>,
    /// The program starts where the model closes an open think span itself
    /// (a forced tool call, a watched one), not at once with the span
    /// force-closed (a JSON document).
    follows_reasoning: bool,
    /// The call opener whose writing starts the program where the model
    /// chooses to open one (`tool_choice: auto`): `None` on a program that
    /// starts at once.
    waiting_for_call: Option<Arc<Opener>>,
    /// Whether the program was compiled as a watched call's ([`Env::watched`]).
    by_text: bool,
    vocab: Arc<Vocab>,
    /// Where its walks write their decisions, `None` for a request that reads
    /// none.
    watch: Option<Watch>,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("steps", &self.prog.steps.len())
            .finish_non_exhaustive()
    }
}

impl Constraint {
    pub(crate) fn new(
        prog: Program,
        rules: Vec<Arc<Program>>,
        close: Vec<u32>,
        vocab: Arc<Vocab>,
    ) -> Constraint {
        Constraint {
            prog: Arc::new(prog),
            rules: rules.into(),
            close: close.into(),
            follows_reasoning: false,
            waiting_for_call: None,
            by_text: false,
            vocab,
            watch: None,
        }
    }

    /// A constraint that waits for the model to open a call itself
    /// (`tool_choice: auto`): free text until the format's opener, the
    /// program `opener` holds from there to the call's close, free text
    /// again past it, each further opener starting the program again. The
    /// model's own close of an open think span comes first, as a forced
    /// call's does.
    pub(crate) fn waiting_for(
        opener: Opener,
        rules: Vec<Arc<Program>>,
        close: Vec<u32>,
        vocab: Arc<Vocab>,
    ) -> Constraint {
        Constraint {
            prog: Arc::clone(&opener.prog),
            rules: rules.into(),
            close: close.into(),
            follows_reasoning: true,
            waiting_for_call: Some(Arc::new(opener)),
            by_text: true,
            vocab,
            watch: None,
        }
    }

    /// This constraint starting after the model's own close of an open think
    /// span ([`Constraint::follows_reasoning`]).
    pub(crate) fn following_reasoning(mut self) -> Constraint {
        self.follows_reasoning = true;
        self
    }

    /// Whether a prompt that left the think span open lets the model reason
    /// to its own close before the program starts: a forced tool call and a
    /// watched one do, a JSON document closes the span first
    /// ([`Walk::new`]).
    pub(crate) fn follows_reasoning(&self) -> bool {
        self.follows_reasoning
    }

    /// Whether the model's own call opener starts this constraint's program
    /// (a `tool_choice: auto` request).
    pub(crate) fn waits_for_call(&self) -> bool {
        self.waiting_for_call.is_some()
    }

    /// Whether the walk's decisions are read as evidence, each from its row's own
    /// logits ([`Decision`]): its picks read whole rows.
    pub(crate) fn reads_rows(&self) -> bool {
        self.watch.is_some()
    }

    /// Whether the reply is this program's alone from the think span's own
    /// close, so a call opener inside the span is reasoning
    /// ([`crate::dsml::ChatParser::following_reasoning`]): a forced call
    /// holds the span open until then; a watched one leaves the parser's own
    /// end rule in place, which a call opener may end (Qwen3-Coder's).
    pub(crate) fn forced(&self) -> bool {
        self.follows_reasoning && self.waiting_for_call.is_none()
    }

    /// This constraint with its walks writing their decisions to `watch`.
    pub(crate) fn watched(mut self, watch: &Watch) -> Constraint {
        self.watch = Some(watch.clone());
        self
    }

    /// The watch its walks write their decisions to, if any.
    pub(crate) fn watch(&self) -> Option<&Watch> {
        self.watch.as_ref()
    }

    /// How many choices of two or more options the program holds, each told
    /// apart by one pick: the options share a leading run of ids, and the id
    /// after it differs between every pair, so the row at that id is the
    /// choice's distribution. The `Err` is a program no one row scores: it
    /// names two options a pick cannot tell apart (and the property they are
    /// the value of), or the construct that decides among branches or item by
    /// item (an array, an anyOf, a nullable value, an optional property), so a
    /// caller refuses a request that reads the rows as one before it runs
    /// rather than read a chain's product as a distribution or score some of
    /// the decisions. A program with no choice is `Ok(0)`, whatever else it
    /// holds.
    pub(crate) fn checked_picks(&self) -> Result<usize, PickError> {
        let mut seen = std::collections::HashSet::new();
        let mut tally = Tally::default();
        self.check_picks(&self.prog, &mut seen, &mut tally, None)
            .map_err(PickError::Chain)?;
        match (tally.picks, tally.branch) {
            (picks, None) => Ok(picks),
            (0, Some(_)) => Ok(0),
            (_, Some(construct)) => Err(PickError::Branches(match tally.inside {
                Some(inside) => format!("an enum inside {inside}"),
                None => format!("{construct} beside the enum"),
            })),
        }
    }

    /// `prog`'s choices into `tally`; `within` is the construct of the
    /// branches or items `prog` stands in, if any.
    fn check_picks(
        &self,
        prog: &Arc<Program>,
        seen: &mut std::collections::HashSet<*const Program>,
        tally: &mut Tally,
        within: Option<&'static str>,
    ) -> Result<(), String> {
        if !seen.insert(Arc::as_ptr(prog)) {
            return Ok(());
        }
        for step in &prog.steps {
            match step {
                Step::Pick(t) => {
                    if t.subs.len() > 1 {
                        tally.picks += 1;
                        if let Some(construct) = within {
                            tally.inside.get_or_insert(construct);
                        }
                        t.told_apart().map_err(|(a, b)| {
                            let of = t
                                .field
                                .as_deref()
                                .and_then(|pointer| pointer.rsplit('/').next())
                                .map_or_else(String::new, |key| {
                                    format!(" of {:?}", key.replace("~1", "/").replace("~0", "~"))
                                });
                            format!(
                                "the options {:?} and {:?}{of} start with the same token and \
                                 part after it, so no one pick tells them apart",
                                t.labels[a], t.labels[b]
                            )
                        })?;
                    }
                    for sub in t.subs.iter().flatten() {
                        self.check_picks(sub, seen, tally, within)?;
                    }
                }
                Step::Fork { progs, array } => {
                    let construct = if *array { ARRAY } else { BRANCHES };
                    tally.branch.get_or_insert(construct);
                    for o in progs {
                        self.check_picks(o, seen, tally, within.or(Some(construct)))?;
                    }
                }
                Step::Rep { close, more } => {
                    self.check_picks(close, seen, tally, within)?;
                    self.check_picks(more, seen, tally, within)?;
                }
                Step::Sub(p) => self.check_picks(p, seen, tally, within)?,
                Step::Set(set) => {
                    tally.branch.get_or_insert(BRANCHES);
                    let progs = set.members.iter().map(|(p, _)| p).chain(&set.other);
                    for p in progs {
                        self.check_picks(p, seen, tally, within.or(Some(BRANCHES)))?;
                    }
                }
                Step::Rule(r) => {
                    tally.branch.get_or_insert(FREE_FORM);
                    self.check_picks(&self.rules[*r], seen, tally, within.or(Some(FREE_FORM)))?;
                }
                Step::Forced(_) | Step::Word(_) | Step::Free(_) | Step::Num(_) | Step::Space => {}
            }
        }
        Ok(())
    }
}

/// An array, the construct [`PickError::Branches`] names where items are
/// decided one by one.
const ARRAY: &str = "an array";
/// An anyOf, a nullable value or an optional property: a decision among
/// branches.
const BRANCHES: &str = "an anyOf, a nullable value or an optional property";
/// A JSON value of any content (`json_object`, an object with no properties).
const FREE_FORM: &str = "a free-form JSON value";

/// What [`Constraint::checked_picks`] counted: the choices, the first
/// construct that decides among branches, and the first one a choice stands
/// inside.
#[derive(Default)]
struct Tally {
    picks: usize,
    branch: Option<&'static str>,
    inside: Option<&'static str>,
}

/// Why no one row scores a program's choices.
#[derive(Debug, PartialEq)]
pub(crate) enum PickError {
    /// Two options begin with the same token and part after it: the sentence
    /// that names them.
    Chain(String),
    /// A choice is made among branches or item by item: what the program holds
    /// that makes it (`an array beside the enum`, `an enum inside an array`).
    Branches(String),
}

/// A walk that cannot take a step.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum StepError {
    #[error("constrained output: no token is allowed after {taken} generated: {why}")]
    NoAllowed { taken: usize, why: String },
}

/// How a walk picks among the ids its program allows at a decision.
pub(crate) enum Draw<'a> {
    /// The largest logit, ties to the lowest id.
    Greedy,
    /// The request's sampler, drawing from a copy of the row (`masked`, kept
    /// for its capacity) that holds minus infinity at every id the program
    /// does not allow, with the request's `history` for its penalties.
    Sampled {
        sampler: &'a mut Sampler,
        history: &'a [u32],
        masked: &'a mut Vec<f32>,
    },
}

impl Draw<'_> {
    /// The id picked of `ids`, and the most `row` holds at one of them.
    fn pick(&mut self, row: &[f32], ids: impl Iterator<Item = u32>) -> Option<(u32, f32)> {
        match self {
            Draw::Greedy => sampling::greedy_in(row, ids).map(|id| (id, row[id as usize])),
            Draw::Sampled {
                sampler,
                history,
                masked,
            } => {
                #[cfg(test)]
                MASKS.with(|n| n.set(n.get() + 1));
                masked.clear();
                masked.resize(row.len(), f32::NEG_INFINITY);
                let mut first = None;
                let mut any_finite = false;
                let mut most = f32::NEG_INFINITY;
                for id in ids {
                    if let Some(&l) = row.get(id as usize) {
                        if first.is_none() {
                            first = Some(id);
                        }
                        masked[id as usize] = l;
                        most = if l > most { l } else { most };
                        if l.is_finite() {
                            any_finite = true;
                        }
                    }
                }
                let id = if any_finite {
                    Some(sampler.sample(masked, history))
                } else {
                    first
                };
                id.map(|id| (id, most))
            }
        }
    }

    /// [`Draw::pick`] of a whole row of `n` from its list alone: `allowed` holds the
    /// list's ids the program allows, best first with the row's logits, and `last` is
    /// the list's last entry. `None` where they do not decide it.
    fn pick_listed(
        &mut self,
        allowed: &[(u32, f32)],
        last: (u32, f32),
        n: usize,
    ) -> Option<(u32, f32)> {
        // No finite logit: the whole row's pick goes by the ids' order, not by logit.
        let &(first, most) = allowed.first().filter(|(_, l)| l.is_finite())?;
        match self {
            Draw::Greedy => Some((first, most)),
            Draw::Sampled {
                sampler, history, ..
            } => {
                let id = sampler.sample_allowed(allowed, last, n, history)?;
                Some((id, most))
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Frame {
    prog: Arc<Program>,
    at: usize,
    /// The members written of the [`Step::Set`] at `at`, `None` for none.
    written: Option<Arc<Written>>,
}

impl Frame {
    fn of(prog: &Arc<Program>) -> Frame {
        Frame {
            prog: Arc::clone(prog),
            at: 0,
            written: None,
        }
    }
}

/// The numbers a [`Step::Num`] takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Digits {
    /// Any JSON number.
    Any,
    /// An integer written as its digits.
    Plain,
    /// An integer however JSON writes it: `5`, `5.0` and `1e3` are integers, and
    /// one masked past its digits would be another number.
    Whole,
}

/// Where a JSON number stands, by the characters it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumAt {
    Start,
    Minus,
    /// A leading `0`, which no digit follows.
    Zero,
    Int,
    Dot,
    Frac,
    E,
    ESign,
    Exp,
    /// Past the second digit of an integer's exponent: a reader's number holds
    /// no integer this large, and one a few digits further no number at all.
    Far,
}

impl NumAt {
    fn next(self, c: u8, digits: Digits) -> Option<NumAt> {
        use NumAt::{Dot, E, ESign, Exp, Far, Frac, Int, Minus, Start, Zero};
        Some(match (self, c) {
            (Start, b'-') => Minus,
            (Start | Minus, b'0') => Zero,
            (Start | Minus, b'1'..=b'9') | (Int, b'0'..=b'9') => Int,
            (Zero | Int, b'.') if digits != Digits::Plain => Dot,
            // One zero: more say nothing, and a model held from what it would
            // write next could write them for ever.
            (Dot, b'1'..=b'9') | (Frac, b'0'..=b'9') if digits == Digits::Whole => return None,
            (Dot | Frac, b'0'..=b'9') => Frac,
            (Zero | Int | Frac, b'e' | b'E') if digits != Digits::Plain => E,
            (E, b'-') if digits == Digits::Whole => return None,
            (E, b'+' | b'-') => ESign,
            (Exp, b'0'..=b'9') if digits == Digits::Whole => Far,
            (E | ESign | Exp, b'0'..=b'9') => Exp,
            _ => return None,
        })
    }

    /// Where the number stands after a token's text, `None` when the text
    /// is empty or leaves no number.
    fn after(self, text: &[u8], digits: Digits) -> Option<NumAt> {
        if text.is_empty() {
            return None;
        }
        text.iter().try_fold(self, |at, &c| at.next(c, digits))
    }

    /// Where a number stands after what of it `text` begins with, and the bytes
    /// of that.
    fn run(self, text: &[u8], digits: Digits) -> (NumAt, usize) {
        let mut at = self;
        for (k, &c) in text.iter().enumerate() {
            match at.next(c, digits) {
                Some(next) => at = next,
                None => return (at, k),
            }
        }
        (at, text.len())
    }

    /// Whether the characters so far are a whole number.
    fn whole(self) -> bool {
        matches!(
            self,
            NumAt::Zero | NumAt::Int | NumAt::Frac | NumAt::Exp | NumAt::Far
        )
    }
}

#[derive(Clone, Debug)]
enum Ctx {
    /// Between steps.
    Idle,
    Trie {
        prog: Arc<Program>,
        step: usize,
        node: usize,
    },
    Free {
        prog: Arc<Program>,
        step: usize,
        /// Its characters so far; a raw value's without the tail its
        /// automaton holds as the start of a tag.
        chars: usize,
        /// The ids that end it, ascending, read once it is picked from; a raw
        /// value's for the automaton's state they were read at.
        ends: Option<Arc<[u32]>>,
        /// A raw value's automaton state ([`RawTags::run`]), or a JSON
        /// string body's ([`JsonStr::run`]): where its escape and the tags
        /// it keeps clear of stand.
        state: usize,
        /// The bytes of a raw value's lead written so far.
        led: usize,
        /// Its bytes so far where it is a name ([`Part::Name`]), else empty.
        said: Vec<u8>,
    },
    /// In a watched program's text ([`Step::Forced`]), the step before its last
    /// frame's place, at a byte from which the program has no ids to write the rest
    /// with ([`Ids::left`]): a token of the model's own cut it there.
    Text {
        at: usize,
        /// The ids that write more of it or go on past it, ascending, once read.
        ends: Option<Arc<[u32]>>,
    },
    /// In a choice of a watched program ([`Step::Word`]), past the first `said`
    /// bytes of its option `of`.
    Word {
        prog: Arc<Program>,
        step: usize,
        of: usize,
        said: usize,
        /// The ids that write more of an option or go on past one, ascending,
        /// once read.
        ends: Option<Arc<[u32]>>,
    },
    /// In whitespace ([`Step::Space`]).
    Space {
        at: Blank,
        /// The ids it goes on with or that go on past it, ascending, once read.
        ends: Option<Arc<[u32]>>,
    },
    Num {
        prog: Arc<Program>,
        step: usize,
        at: NumAt,
        /// The ids that end it, ascending, read once it is whole.
        ends: Option<Arc<[u32]>>,
    },
    /// The program is spent.
    Done,
}

/// The forced ids a head has still to take: a place in ids the heads that take
/// them share, so a head is copied and goes on without reading them.
#[derive(Clone, Debug, Default)]
struct Left {
    of: Ids,
    /// How many of them are taken.
    taken: usize,
    /// The bytes those taken spell of the text's end ([`Ids::spelt`]).
    read: usize,
    /// The ids that write all that is left of the text and go on past it,
    /// ascending ([`Walk::run_ons`]), once read.
    on: Option<Arc<[u32]>>,
}

impl Left {
    /// All of `ids`.
    fn new(ids: &Ids) -> Left {
        Left {
            of: ids.clone(),
            ..Left::default()
        }
    }

    /// `ids`, of no step's text.
    fn plain(ids: &[u32]) -> Left {
        Left {
            of: Ids {
                ids: ids.into(),
                ..Ids::default()
            },
            ..Left::default()
        }
    }

    fn ids(&self) -> &[u32] {
        &self.of.ids[self.taken..]
    }

    fn len(&self) -> usize {
        self.of.ids.len() - self.taken
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The next of them.
    fn first(&self) -> Option<u32> {
        self.of.ids.get(self.taken).copied()
    }

    /// Takes the next of them.
    fn take(&mut self, vocab: &Vocab) {
        if let Some(id) = self.first() {
            if self.len() <= self.of.spelt {
                self.read += vocab.bytes(id).len();
            }
            self.taken += 1;
            self.on = None;
        }
    }

    /// The ids that run on past what is left, where they are read and any does.
    fn ons(&self) -> &[u32] {
        self.on.as_deref().unwrap_or_default()
    }

    /// The byte of the text they start at, `None` where they do not spell its
    /// end.
    fn at(&self) -> Option<usize> {
        (self.len() <= self.of.spelt).then_some(self.of.at + self.read)
    }

    fn same(&self, o: &Left) -> bool {
        self.len() == o.len() && (Arc::ptr_eq(&self.of.ids, &o.of.ids) || self.ids() == o.ids())
    }
}

/// One position in the program the ids taken so far lead to.
#[derive(Clone, Debug)]
struct Head {
    frames: Vec<Frame>,
    ctx: Ctx,
    forced: Left,
}

/// Where a head goes on past its string or number: the frames it has steps left
/// in, each with the members its object has written.
type Spot = Vec<(*const Program, usize, Option<Arc<Written>>)>;

impl Head {
    fn settled(&self) -> bool {
        !self.forced.is_empty() || !matches!(self.ctx, Ctx::Idle)
    }

    /// Whether the head stands in a value the model writes as it likes, a string or a
    /// number: not in the name of an argument its tool does not declare.
    fn in_value(&self) -> bool {
        self.forced.is_empty()
            && match &self.ctx {
                Ctx::Free { prog, step, .. } => free_of(prog, *step).names.is_none(),
                Ctx::Num { .. } => true,
                _ => false,
            }
    }

    /// The id this head alone allows and needs no row for.
    fn fixed(&self) -> Option<u32> {
        if let Some(id) = self.forced.first() {
            return Some(id);
        }
        match &self.ctx {
            Ctx::Trie { prog, step, node } => match &prog.steps[*step] {
                Step::Pick(t) => t.only_kid(*node).map(|(id, _)| id),
                _ => None,
            },
            _ => None,
        }
    }

    fn done(&self) -> bool {
        self.forced.is_empty() && matches!(self.ctx, Ctx::Done)
    }

    /// The head past its string or number, nothing forced.
    fn after(&self) -> Head {
        Head {
            frames: self.frames.clone(),
            ctx: Ctx::Idle,
            forced: Left::default(),
        }
    }

    fn spot(&self) -> Spot {
        self.frames
            .iter()
            .filter(|f| f.at < f.prog.steps.len())
            .map(|f| (Arc::as_ptr(&f.prog), f.at, f.written.clone()))
            .collect()
    }

    /// The members written of the object an undeclared one's name is read in:
    /// the name's own program is the last frame, its object's the one below.
    fn naming(&mut self) -> Option<&mut Option<Arc<Written>>> {
        let below = self.frames.len().checked_sub(2)?;
        Some(&mut self.frames[below].written)
    }

    /// Writes `name`, an undeclared member's, down among those its object holds.
    fn named(&mut self, name: Box<str>) {
        if let Some(written) = self.naming() {
            let was = written.take().unwrap_or_default();
            *written = Some(was.named(name));
        }
    }

    /// The head's place inside its step, beside its frames: the context's
    /// program and step are always the last frame's, one step back.
    fn mark(&self) -> (u8, usize, usize, usize) {
        match &self.ctx {
            Ctx::Idle => (0, 0, 0, 0),
            Ctx::Done => (1, 0, 0, 0),
            Ctx::Trie { node, .. } => (2, *node, 0, 0),
            Ctx::Free {
                chars, state, led, ..
            } => (3, *chars, *state, *led),
            Ctx::Num { at, .. } => (4, *at as usize, 0, 0),
            Ctx::Space { at, .. } => (5, at.chars, usize::from(at.line), 0),
            Ctx::Word { of, said, .. } => (6, *of, *said, 0),
            Ctx::Text { at, .. } => (7, *at, 0, 0),
        }
    }

    /// What two heads in the same place agree in, and few others do.
    fn place(&self) -> Place {
        let mut top = self.frames.iter().rev();
        let mut frame = || top.next().map(|f| (Arc::as_ptr(&f.prog), f.at));
        Place {
            mark: self.mark(),
            depth: self.frames.len(),
            top: [frame(), frame()],
            forced: (self.forced.len(), self.forced.first()),
        }
    }

    fn same(&self, o: &Head) -> bool {
        #[cfg(test)]
        COMPARED.with(|n| n.set(n.get() + 1));
        self.mark() == o.mark()
            && self.frames.len() == o.frames.len()
            && self.frames.iter().zip(&o.frames).all(|(a, b)| {
                a.at == b.at && Arc::ptr_eq(&a.prog, &b.prog) && a.written == b.written
            })
            && self.forced.same(&o.forced)
    }
}

impl Ctx {
    /// At the start of the free string at `step` of `prog`.
    fn free(prog: &Arc<Program>, step: usize) -> Ctx {
        Ctx::Free {
            prog: Arc::clone(prog),
            step,
            chars: 0,
            ends: None,
            state: 0,
            led: 0,
            said: Vec::new(),
        }
    }
}

/// The step at `at` of `prog`, where it is a raw value.
fn raw_step(prog: &Program, at: usize) -> Option<&FreeStep> {
    match &prog.steps[at] {
        Step::Free(f) if matches!(f.body, Body::Raw { .. }) => Some(f),
        _ => None,
    }
}

/// What a step takes of a text that runs into it ([`Walk::takes`]).
struct Took {
    /// The context inside the step, where the text ends there.
    ctx: Option<Ctx>,
    /// The bytes of the text it takes.
    used: usize,
    /// The undeclared member's name the text ends.
    name: Option<Box<str>>,
}

/// The byte the JSON string whose body `text` begins ends at: its first quote no
/// `\` escapes, or all of `text`.
fn string_end(text: &[u8]) -> usize {
    let mut escaped = false;
    for (at, &b) in text.iter().enumerate() {
        match b {
            _ if escaped => escaped = false,
            b'\\' => escaped = true,
            b'"' => return at,
            _ => {}
        }
    }
    text.len()
}

/// `text` without its last `n` characters, each a whole one.
fn all_but(text: &[u8], n: usize) -> &[u8] {
    let begins = |&at: &usize| text[at] & 0xC0 != 0x80;
    let from = (0..text.len()).rev().filter(begins).nth(n.wrapping_sub(1));
    from.map_or(text, |at| &text[..at])
}

/// The characters of `text`, half a character one.
fn count(text: &[u8]) -> usize {
    String::from_utf8_lossy(text).chars().count()
}

/// The free string's step at `step` of `prog`, where a free string's context
/// stands.
fn free_of(prog: &Program, step: usize) -> &FreeStep {
    match &prog.steps[step] {
        Step::Free(f) => f,
        other => unreachable!("a free string's context stands on {other:?}"),
    }
}

/// The JSON string body of a free step [`Walk::joining`] found.
fn json_body(f: &FreeStep) -> &JsonStr {
    match &f.body {
        Body::Json(body) => body,
        Body::Raw { .. } => unreachable!("a join opens a JSON string"),
    }
}

/// The free JSON string `h` stands in: its body, the state it is in and the
/// characters it has left. `None` for a head that stands anywhere else.
fn json_at(h: &Head) -> Option<(&JsonStr, usize, usize)> {
    let Ctx::Free {
        prog,
        step,
        chars,
        state,
        ..
    } = &h.ctx
    else {
        return None;
    };
    let f = free_of(prog, *step);
    match &f.body {
        Body::Json(body) if h.forced.is_empty() => Some((&**body, *state, f.room(*chars))),
        _ => None,
    }
}

/// The part of a head's place it is found by ([`Heads`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Place {
    mark: (u8, usize, usize, usize),
    depth: usize,
    /// The last two frames.
    top: [Option<(*const Program, usize)>; 2],
    /// How many ids it has to take, and the next.
    forced: (usize, Option<u32>),
}

/// The heads a token leads to, in order, one a place.
#[derive(Default)]
struct Heads {
    heads: Vec<Head>,
    /// The heads by [`Head::place`], once there are [`Heads::FEW`].
    by_place: HashMap<Place, Vec<usize>>,
}

impl Heads {
    /// Up to this many heads, each new one is compared with all of them.
    const FEW: usize = 8;

    /// Adds `h` unless a head in the same place is there.
    fn push(&mut self, h: Head) {
        if self.heads.len() < Heads::FEW {
            if !self.heads.iter().any(|o| o.same(&h)) {
                self.heads.push(h);
            }
            return;
        }
        if self.by_place.is_empty() {
            for (i, o) in self.heads.iter().enumerate() {
                self.by_place.entry(o.place()).or_default().push(i);
            }
        }
        let there = self.by_place.entry(h.place()).or_default();
        if !there.iter().any(|&i| self.heads[i].same(&h)) {
            there.push(self.heads.len());
            self.heads.push(h);
        }
    }

    fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }
}

#[cfg(test)]
thread_local! {
    static COMPARED: Cell<usize> = const { Cell::new(0) };
    static ENTERED: Cell<usize> = const { Cell::new(0) };
}

/// Where a text goes on, and the ids that reach it, each with the byte of its own text it goes on from.
type EndsAt = (Spot, Vec<(u32, usize)>);

/// What one [`Walk::prime`] has read past the strings and numbers it ends, by
/// where they go on: those that are open together end in a text of their own
/// each, and then go on in the same places.
#[derive(Default)]
struct Past {
    /// [`Walk::firsts`].
    firsts: HashMap<Spot, [bool; 256]>,
    /// [`Walk::takers`], by the ids too.
    takers: HashMap<EndsAt, Arc<[u32]>>,
}

/// How many ids a walk picked from a row, by kind (the ids the program fixes
/// and the stop pick are in neither).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Picks {
    /// Among the children of a choice's node, which has more than one, or
    /// among several heads' ids.
    pub decisions: usize,
    /// Inside a free string or a number, its end token included.
    pub free: usize,
    /// Those of a watched call's names, listed values and markup at which the row's
    /// likeliest id was one the program does not allow: the call the client reads parts
    /// there from the one the model had in mind. A value the model writes as it likes is
    /// not in it, nor a place where the program fixes the text, however it is spelled.
    pub overruled: usize,
}

#[cfg(test)]
thread_local! {
    static COMPILED: Cell<usize> = const { Cell::new(0) };
}

/// The lists of parts [`compile_in`] was given on this thread.
#[cfg(test)]
pub(super) fn compiled() -> usize {
    COMPILED.with(Cell::get)
}

#[cfg(test)]
thread_local! {
    static AHEADS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The copies [`Walk::ahead`] has made on this thread.
#[cfg(test)]
pub(crate) fn aheads() -> usize {
    AHEADS.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    static MASKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The masked copies of a row [`Draw::Sampled`] has built on this thread.
#[cfg(test)]
pub(crate) fn masks() -> usize {
    MASKS.with(std::cell::Cell::get)
}

/// One request's position in its program.
#[derive(Clone)]
pub(crate) struct Walk {
    /// Every place the ids taken so far lead to: one, but where a fork's
    /// options have begun alike. Empty while the walk waits in free text for
    /// its call opener.
    heads: Vec<Head>,
    rules: Arc<[Arc<Program>]>,
    vocab: Arc<Vocab>,
    /// Whether the program is a watched call's ([`Env::watched`]).
    by_text: bool,
    /// Whether the model spells the text the program fixes ([`Walk::let_model_spell`]).
    model_spells: bool,
    taken: usize,
    picks: Picks,
    watch: Option<Watch>,
    /// The call opener this walk watches for in free text (`tool_choice:
    /// auto`): `None` on a walk whose program starts without one.
    waiting: Option<Arc<Opener>>,
    /// The tail of the free text, as far as an opener could still complete
    /// in it: at most the opener's length.
    tail: Vec<u8>,
}

impl std::fmt::Debug for Walk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Walk")
            .field("heads", &self.heads.len())
            .field("taken", &self.taken)
            .finish_non_exhaustive()
    }
}

impl Walk {
    /// A walk at the start of `c`'s program; `close_think` forces the think
    /// span's close first (a prompt that left the span open). A walk that
    /// waits for a call starts in free text instead: its constraint follows
    /// the reasoning, so no span is ever force-closed before it.
    pub(crate) fn new(c: &Constraint, close_think: bool) -> Walk {
        if let Some(w) = &c.watch {
            relock(&w.record).clear();
        }
        let waiting = c.waiting_for_call.clone();
        assert!(
            waiting.is_none() || !close_think,
            "a watched call waits for the model's own think close, not a forced one"
        );
        Walk {
            heads: match &waiting {
                Some(_) => Vec::new(),
                None => vec![Head {
                    frames: vec![Frame::of(&c.prog)],
                    ctx: Ctx::Idle,
                    forced: if close_think {
                        Left::plain(&c.close)
                    } else {
                        Left::default()
                    },
                }],
            },
            rules: Arc::clone(&c.rules),
            vocab: Arc::clone(&c.vocab),
            by_text: c.by_text,
            model_spells: false,
            taken: 0,
            picks: Picks::default(),
            watch: c.watch.clone(),
            waiting,
            tail: Vec::new(),
        }
    }

    /// Whether the walk stands in free text watched for its call opener
    /// (`tool_choice: auto`, before the first call and between calls): every
    /// id allowed, none forced.
    pub(crate) fn waiting(&self) -> bool {
        self.waiting.is_some() && self.heads.is_empty()
    }

    /// From here the model spells the text a watched call's program fixes: where more ids
    /// than the program's own write it, the pick is the likeliest of them, by the greedy
    /// rule for every request, so a sampled one draws no more often than where the program's
    /// own id is taken. For a request whose passes read every row: its draft writes the
    /// markup as the model would, and an id swapped for another of the same text would end
    /// the pass there. Any other program keeps its own ids.
    pub(crate) fn let_model_spell(&mut self) {
        self.model_spells = self.by_text;
    }

    /// Whether the model spells the program's text ([`Walk::let_model_spell`]): no run of
    /// it is fed.
    pub(crate) fn model_spells(&self) -> bool {
        self.model_spells
    }

    /// Whether the program is a watched call's: its picks count
    /// [`Picks::overruled`].
    pub(crate) fn by_text(&self) -> bool {
        self.by_text
    }

    /// The ids picked from a row so far, by kind.
    pub(crate) fn picks(&self) -> Picks {
        self.picks
    }

    /// A copy to run ahead on; this walk stays where it stands.
    pub(crate) fn ahead(&self) -> Walk {
        #[cfg(test)]
        AHEADS.with(|n| n.set(n.get() + 1));
        self.clone()
    }

    fn stops(&self) -> &[u32] {
        self.vocab.stops()
    }

    /// Moves every head to its next decision or forced id.
    /// A whole number the program ends with may also end the answer: a
    /// spent head joins it, so the stop is allowed beside its next digit.
    /// A watched walk whose call closed returns to free text.
    fn settle(&mut self) {
        if !self.heads.iter().all(Head::settled) {
            let mut out = Heads::default();
            for h in std::mem::take(&mut self.heads) {
                self.settle_into(h, &mut out);
            }
            self.heads = out.heads;
        }
        if self.by_text {
            for i in 0..self.heads.len() {
                if let Some(k) = self.declared(&self.heads[i])
                    && !self.heads.iter().any(|o| o.same(&k))
                {
                    self.heads.push(k);
                }
            }
            let mut past = Past::default();
            for i in 0..self.heads.len() {
                let h = &self.heads[i];
                if !h.forced.is_empty() && h.forced.on.is_none() {
                    let on = self.run_ons(h, &mut past);
                    self.heads[i].forced.on = Some(on);
                }
            }
        }
        if !self.heads.iter().any(Head::done)
            && self.heads.iter().any(|h| {
                h.forced.is_empty()
                    && matches!(&h.ctx, Ctx::Num { at, .. } if at.whole())
                    && h.frames.iter().all(|f| f.at >= f.prog.steps.len())
            })
        {
            self.heads.push(Head {
                frames: Vec::new(),
                ctx: Ctx::Done,
                forced: Left::default(),
            });
        }
        if self.waiting.is_some() && !self.heads.is_empty() && self.heads.iter().all(Head::done) {
            // The call closed: free text again, watched for the next opener.
            self.heads.clear();
            self.tail.clear();
        }
    }

    /// The heads the step at `h`'s place leads into when it holds no ids of
    /// its own: a sub-program or a rule, each option of a fork, an array's
    /// close (past the step) and its next item (back to the step after it).
    /// An object's step leads to each member it may write next ([`Walk::members`]).
    /// `None` for any other step.
    fn enter(&self, h: &Head) -> Option<Vec<Head>> {
        #[cfg(test)]
        ENTERED.with(|n| n.set(n.get() + 1));
        let frame = h.frames.last()?;
        let into = |prog: &Arc<Program>, back: bool| {
            let mut k = h.clone();
            if let Some(f) = k.frames.last_mut()
                && !back
            {
                f.at += 1;
            }
            k.frames.push(Frame::of(prog));
            k
        };
        Some(match frame.prog.steps.get(frame.at)? {
            Step::Sub(p) => vec![into(p, false)],
            Step::Rule(r) => {
                let rule = &self.rules[*r];
                let inside = |f: &&Frame| Arc::ptr_eq(&f.prog, rule);
                // An array or an object holds its step until its close.
                let open = |f: &&Frame| matches!(f.prog.steps.get(f.at), Some(Step::Set(_)));
                let deep = self.by_text
                    && (h.frames.iter().filter(inside).count() >= VALUES_MAX
                        || h.frames.iter().filter(open).count() >= SETS_MAX);
                vec![into(&self.rules[*r + usize::from(deep)], false)]
            }
            Step::Set(set) => Self::members(h, set),
            Step::Fork { progs, .. } => progs.iter().map(|a| into(a, false)).collect(),
            Step::Rep { close, more } => vec![into(close, false), into(more, true)],
            Step::Forced(_)
            | Step::Pick(_)
            | Step::Word(_)
            | Step::Free(_)
            | Step::Num(_)
            | Step::Space => return None,
        })
    }

    /// The heads the object `set` at `h`'s place leads into: every member it has
    /// not written, an undeclared one, and past the step once each required one
    /// is there; after a member, the text that comes before the next, which
    /// commits the call to one, stands for all of them.
    fn members(h: &Head, set: &SetStep) -> Vec<Head> {
        let written = h.frames.last().and_then(|f| f.written.as_deref());
        let left = |i: usize| !written.is_some_and(|w| w.has(i));
        let into = |prog: &Arc<Program>, now: Arc<Written>| {
            let mut k = h.clone();
            if let Some(f) = k.frames.last_mut() {
                f.written = Some(now);
            }
            k.frames.push(Frame::of(prog));
            k
        };
        let mut out = Vec::new();
        match (&set.sep, written) {
            (Some(sep), Some(w)) if !w.due() => {
                if set.other.is_some() || (0..set.members.len()).any(left) {
                    out.push(into(sep, w.separated()));
                }
            }
            _ => {
                for (i, (member, _)) in set.members.iter().enumerate() {
                    if left(i) {
                        out.push(into(member, Written::with(written, i)));
                    }
                }
                if let Some(other) = &set.other {
                    out.push(into(other, Arc::new(Written::begun(written))));
                }
            }
        }
        let missing = (set.members.iter().enumerate()).any(|(i, m)| m.1 && left(i));
        if !missing && !written.is_some_and(Written::due) {
            let mut k = h.clone();
            if let Some(f) = k.frames.last_mut() {
                f.at += 1;
                f.written = None;
            }
            if let (None, Some(none)) = (written, &set.none) {
                k.frames.push(Frame::of(none));
            }
            out.push(k);
        }
        out
    }

    /// The ways the step at `at` of `prog`, a string, a number, a choice or
    /// whitespace, takes the start of `text`, `id`'s: its context where the text
    /// ends inside it, or the bytes it takes before what follows it. `written` is
    /// the members of the object an undeclared member's name stands in. None
    /// where the text is not the step's, and for any other step.
    fn takes(
        &self,
        prog: &Arc<Program>,
        at: usize,
        written: Option<&Written>,
        text: &[u8],
        id: u32,
    ) -> Vec<Took> {
        let inside = |ctx| Took {
            ctx: Some(ctx),
            used: text.len(),
            name: None,
        };
        let past = |used, name| Took {
            ctx: None,
            used,
            name,
        };
        match &prog.steps[at] {
            Step::Space => {
                let (blank, used) = Blank::default().run(text);
                vec![if used == text.len() {
                    inside(Ctx::Space {
                        at: blank,
                        ends: None,
                    })
                } else {
                    past(used, None)
                }]
            }
            Step::Num(digits) => {
                let (to, used) = NumAt::Start.run(text, *digits);
                if used == text.len() {
                    return vec![inside(Ctx::Num {
                        prog: Arc::clone(prog),
                        step: at,
                        at: to,
                        ends: None,
                    })];
                }
                to.whole().then(|| past(used, None)).into_iter().collect()
            }
            Step::Word(words) if self.spells(id) => self.words(prog, at, words, b"", text),
            Step::Free(f) => {
                let Body::Json(body) = &f.body else {
                    return Vec::new();
                };
                let end = string_end(text);
                let string = &text[..end];
                let Some(state) = body.run(0, string).filter(|_| self.spells(id)) else {
                    return Vec::new();
                };
                let chars = count(string);
                if !body.room_for(state, chars, f.room(0)) {
                    return Vec::new();
                }
                if end == text.len() {
                    return vec![inside(Ctx::Free {
                        prog: Arc::clone(prog),
                        step: at,
                        chars,
                        ends: None,
                        state,
                        led: 0,
                        said: f.said(b"", string),
                    })];
                }
                let name = f.names.as_ref().map(|names| names.read(string, written));
                if name == Some(None) || !body.closes(state) {
                    return Vec::new();
                }
                vec![past(end, name.flatten())]
            }
            _ => Vec::new(),
        }
    }

    /// Whether `id` writes its text in a string or a choice: a special token does
    /// not. The text after a call's opener has no id of its own.
    fn spells(&self, id: u32) -> bool {
        id == u32::MAX || self.vocab.is_text(id)
    }

    /// The ways the choice `words`, at `at` of `prog`, takes the start of `text`
    /// after `said` ([`Walk::takes`]).
    fn words(
        &self,
        prog: &Arc<Program>,
        at: usize,
        words: &Words,
        said: &[u8],
        text: &[u8],
    ) -> Vec<Took> {
        let mut out = Vec::new();
        let all = [said, text].concat();
        if !words.from(&all).is_empty() {
            out.push(Took {
                ctx: Some(Ctx::Word {
                    prog: Arc::clone(prog),
                    step: at,
                    of: words.first(&all),
                    said: all.len(),
                    ends: None,
                }),
                used: text.len(),
                name: None,
            });
        }
        for used in 0..text.len() {
            let begun = &all[..said.len() + used];
            if words.whole(begun) {
                out.push(Took {
                    ctx: None,
                    used,
                    name: None,
                });
            }
            if words.from(begun).is_empty() {
                break;
            }
        }
        out
    }

    /// The ids that write more of the option `h` stands in or go on past one it
    /// has written, ascending.
    fn word_ends(&self, h: &Head, past: &mut Past) -> Arc<[u32]> {
        let Ctx::Word {
            prog,
            step,
            of,
            said,
            ..
        } = &h.ctx
        else {
            return Arc::from([]);
        };
        let Step::Word(words) = &prog.steps[*step] else {
            return Arc::from([]);
        };
        let said = &words.0[*of].as_bytes()[..*said];
        let after = h.after();
        let mut marks = [false; 256];
        if words.whole(said) {
            marks = self.firsts(after.clone(), past);
        }
        for word in words.from(said) {
            if let Some(&b) = word.as_bytes().get(said.len()) {
                marks[usize::from(b)] = true;
            }
        }
        let mut found = Vec::new();
        let mut on = Vec::new();
        for b in (0..=u8::MAX).filter(|&b| marks[usize::from(b)]) {
            for &id in self.vocab.starting_with(b) {
                if !self.vocab.is_text(id) {
                    if words.whole(said) {
                        on.push((id, 0));
                    }
                    continue;
                }
                for took in self.words(prog, *step, words, said, self.vocab.bytes(id)) {
                    match took.ctx {
                        Some(_) => found.push(id),
                        None => on.push((id, took.used)),
                    }
                }
            }
        }
        on.retain(|(id, _)| !self.stops().contains(id));
        found.extend(self.takers(after, &on, past).iter().copied());
        found.sort_unstable();
        found.dedup();
        found.into()
    }

    fn settle_into(&self, h: Head, out: &mut Heads) {
        let mut open = Vec::new();
        let mut next = Some(h);
        'heads: while let Some(mut h) = next.take().or_else(|| open.pop()) {
            loop {
                if h.settled() {
                    out.push(h);
                    continue 'heads;
                }
                let Some(frame) = h.frames.last() else {
                    h.ctx = Ctx::Done;
                    out.push(h);
                    continue 'heads;
                };
                if frame.at >= frame.prog.steps.len() {
                    h.frames.pop();
                    continue;
                }
                if let Some(into) = self.enter(&h) {
                    open.extend(into.into_iter().rev());
                    continue 'heads;
                }
                let Some(frame) = h.frames.last_mut() else {
                    continue 'heads;
                };
                let step = frame.at;
                frame.at += 1;
                let prog = Arc::clone(&frame.prog);
                h.ctx = match &prog.steps[step] {
                    Step::Forced(f) => {
                        h.forced = Left::new(&f.ids);
                        Ctx::Idle
                    }
                    Step::Space => Ctx::Space {
                        at: Blank::default(),
                        ends: None,
                    },
                    Step::Pick(_) => Ctx::Trie {
                        prog,
                        step,
                        node: 0,
                    },
                    Step::Word(_) => Ctx::Word {
                        prog,
                        step,
                        of: 0,
                        said: 0,
                        ends: None,
                    },
                    Step::Free(_) => Ctx::free(&prog, step),
                    _ => Ctx::Num {
                        prog,
                        step,
                        at: NumAt::Start,
                        ends: None,
                    },
                };
            }
        }
    }

    /// The heads `h` (past a string or a number, nothing forced) leads to once
    /// it takes `text`, into `out`: through forced texts, forks and rules,
    /// ending inside a forced text with the rest of it forced. The ending
    /// `id` may reach a special token only when it is that token itself. The
    /// heads still to go on are kept on the heap ([`Walk::settle_into`]).
    fn eat(&self, h: Head, text: &[u8], id: u32, out: &mut Heads) {
        let mut open = Vec::new();
        let mut next = Some((h, text));
        'heads: while let Some((mut h, mut text)) = next.take().or_else(|| open.pop()) {
            loop {
                if text.is_empty() {
                    out.push(h);
                    continue 'heads;
                }
                let Some(frame) = h.frames.last() else {
                    continue 'heads;
                };
                if frame.at >= frame.prog.steps.len() {
                    h.frames.pop();
                    continue;
                }
                if let Some(into) = self.enter(&h) {
                    open.extend(into.into_iter().rev().map(|k| (k, text)));
                    continue 'heads;
                }
                let written = h.naming().and_then(|w| w.clone());
                let Some(frame) = h.frames.last_mut() else {
                    continue 'heads;
                };
                let prog = Arc::clone(&frame.prog);
                let Step::Forced(f) = &prog.steps[frame.at] else {
                    if !self.by_text {
                        continue 'heads;
                    }
                    let at = frame.at;
                    frame.at += 1;
                    if let Some(f) = raw_step(&prog, at) {
                        if self.spells(id) {
                            h.ctx = Ctx::free(&prog, at);
                            self.raw_into(h, f, text, id, out);
                        }
                        continue 'heads;
                    }
                    let ways = self.takes(&prog, at, written.as_deref(), text, id);
                    for took in ways {
                        let mut k = h.clone();
                        if let Some(name) = took.name {
                            k.named(name);
                        }
                        if let Some(ctx) = took.ctx {
                            k.ctx = ctx;
                            out.push(k);
                        } else {
                            open.push((k, &text[took.used..]));
                        }
                    }
                    continue 'heads;
                };
                if f.bars(text.len(), id) {
                    continue 'heads;
                }
                frame.at += 1;
                if let Some(rest) = text.strip_prefix(f.text.as_bytes()) {
                    text = rest;
                } else {
                    if f.text.as_bytes().starts_with(text) && self.stand(&mut h, f, text.len()) {
                        out.push(h);
                    }
                    continue 'heads;
                }
            }
        }
    }

    /// Moves `h`, past the step of `f`, back to byte `at` of its text: on the ids
    /// the program writes the rest with, or, in a watched program where it has none
    /// ([`Ids::left`]), on any that write it. `false` where another program holds
    /// none for that byte.
    fn stand(&self, h: &mut Head, f: &Forced, at: usize) -> bool {
        h.ctx = Ctx::Idle;
        h.forced = if at == f.text.len() {
            Left::default()
        } else if !self.by_text {
            match f.rest(at) {
                Some(rest) => Left::new(rest),
                None => return false,
            }
        } else if let Some(left) = f.ids.left(&f.text, at, &self.vocab) {
            left
        } else {
            h.ctx = Ctx::Text { at, ends: None };
            Left::default()
        };
        true
    }

    /// Where the name `h` is in, no member's own text, spells one its object
    /// declares another way ([`Names::respelt`]): `h` at the end of that name in the
    /// member's text, which goes on from there. A name as the member's own text
    /// spells it is a head of that member's already.
    fn declared(&self, h: &Head) -> Option<Head> {
        let Ctx::Free {
            prog,
            step,
            state,
            said,
            ..
        } = &h.ctx
        else {
            return None;
        };
        let f = free_of(prog, *step);
        let name = f.names.as_ref()?.respelt(said)?;
        let object = h.frames.len().checked_sub(2)?;
        let frame = &h.frames[object];
        let (Body::Json(body), Step::Set(set)) = (&f.body, frame.prog.steps.get(frame.at)?) else {
            return None;
        };
        let text = format!("\"{}\"", json_inner(&name));
        let i = (set.members.iter())
            .position(|(m, _)| first_text(m).is_some_and(|t| t.starts_with(&text)))?;
        let written = frame.written.as_deref();
        let end = text.len() - 1;
        if !body.closes(*state)
            || written.is_some_and(|w| w.has(i))
            || *said == text.as_bytes()[1..end]
        {
            return None;
        }
        let member = &set.members[i].0;
        let mut k = h.after();
        k.frames.truncate(object + 1);
        k.frames[object].written = Some(Written::with(written, i));
        k.frames.push(Frame {
            at: 1,
            ..Frame::of(member)
        });
        let Step::Forced(f) = &member.steps[0] else {
            return None;
        };
        self.stand(&mut k, f, end).then_some(k)
    }

    /// Those of `ids`, each with the byte of its text the place after `h` goes
    /// on from, whose text [`Walk::eat`] takes there, ascending: one walk of
    /// the places for all of them, where `eat` takes one an id. After a forced
    /// text only the ids that go on with a byte some next text begins with are
    /// kept, so a run of forks reads few of them, and what the places after it
    /// take of those is read once (`past`).
    fn takers(&self, h: Head, ids: &[(u32, usize)], past: &mut Past) -> Arc<[u32]> {
        let left = |&(id, at): &(u32, usize)| &self.vocab.bytes(id)[at..];
        let (on, spent): (Vec<_>, Vec<_>) = ids.iter().copied().partition(|p| !left(p).is_empty());
        let mut found: Vec<u32> = spent.into_iter().map(|(id, _)| id).collect();
        let mut open = if on.is_empty() { Vec::new() } else { vec![h] };
        'heads: while let Some(mut h) = open.pop() {
            loop {
                let Some(frame) = h.frames.last() else {
                    continue 'heads;
                };
                if frame.at >= frame.prog.steps.len() {
                    h.frames.pop();
                    continue;
                }
                if let Some(into) = self.enter(&h) {
                    open.extend(into);
                    continue 'heads;
                }
                let written = h.naming().and_then(|w| w.clone());
                let Some(frame) = h.frames.last_mut() else {
                    continue 'heads;
                };
                let prog = Arc::clone(&frame.prog);
                let at = frame.at;
                frame.at += 1;
                let mut more = Vec::new();
                match &prog.steps[at] {
                    Step::Forced(f) => {
                        for p in &on {
                            let (text, id) = (left(p), p.0);
                            if f.bars(text.len(), id) {
                                continue;
                            }
                            match text.strip_prefix(f.text.as_bytes()) {
                                Some(b"") => found.push(id),
                                Some(_) => more.push((id, p.1 + f.text.len())),
                                None if f.text.as_bytes().starts_with(text)
                                    && (self.by_text || f.rest(text.len()).is_some()) =>
                                {
                                    found.push(id);
                                }
                                None => {}
                            }
                        }
                    }
                    _ if raw_step(&prog, at).is_some() => {
                        let Some(f) = raw_step(&prog, at).filter(|_| self.by_text) else {
                            continue 'heads;
                        };
                        h.ctx = Ctx::free(&prog, at);
                        for p in on.iter().filter(|p| self.spells(p.0)) {
                            let mut into = Heads::default();
                            self.raw_into(h.clone(), f, left(p), p.0, &mut into);
                            if !into.is_empty() {
                                found.push(p.0);
                            }
                        }
                    }
                    _ if self.by_text => {
                        for p in &on {
                            let text = left(p);
                            for took in self.takes(&prog, at, written.as_deref(), text, p.0) {
                                let to = (p.0, p.1 + took.used);
                                match took.name {
                                    _ if took.ctx.is_some() => found.push(p.0),
                                    // The text may go on to a name after this one.
                                    Some(name) if text[took.used..].contains(&b',') => {
                                        let mut k = h.clone();
                                        k.named(name);
                                        found.extend(self.takers(k, &[to], past).iter());
                                    }
                                    _ => more.push(to),
                                }
                            }
                        }
                    }
                    _ => continue 'heads,
                }
                if !more.is_empty() {
                    let marks = self.firsts(h.clone(), past);
                    more.retain(|p| marks[usize::from(left(p)[0])]);
                }
                if !more.is_empty() {
                    let key = (h.spot(), more);
                    let read = match past.takers.get(&key) {
                        Some(read) => Arc::clone(read),
                        None => {
                            let read = self.takers(h, &key.1, past);
                            past.takers.insert(key, Arc::clone(&read));
                            read
                        }
                    };
                    found.extend(read.iter().copied());
                }
                continue 'heads;
            }
        }
        found.sort_unstable();
        found.dedup();
        found.into()
    }

    /// The first byte of each forced text `h` (past a string or a number) can go
    /// on with, read once a place (`past`).
    fn firsts(&self, h: Head, past: &mut Past) -> [bool; 256] {
        let spot = h.spot();
        if let Some(marks) = past.firsts.get(&spot) {
            return *marks;
        }
        let mut marks = [false; 256];
        let mut open = vec![h];
        'heads: while let Some(mut h) = open.pop() {
            loop {
                let Some(frame) = h.frames.last() else {
                    continue 'heads;
                };
                if frame.at >= frame.prog.steps.len() {
                    h.frames.pop();
                    continue;
                }
                if let Some(into) = self.enter(&h) {
                    open.extend(into);
                    continue 'heads;
                }
                match &frame.prog.steps[frame.at] {
                    Step::Forced(f) => {
                        if let Some(&b) = f.text.as_bytes().first() {
                            marks[usize::from(b)] = true;
                        }
                    }
                    Step::Space => {
                        for b in 0..=u8::MAX {
                            marks[usize::from(b)] |= Blank::is(b);
                        }
                        if let Some(frame) = h.frames.last_mut() {
                            frame.at += 1;
                        }
                        continue;
                    }
                    Step::Num(_) if self.by_text => {
                        for text in NUMBER_STARTS {
                            marks[usize::from(text.as_bytes()[0])] = true;
                        }
                    }
                    Step::Word(words) => {
                        for word in &words.0 {
                            if let Some(&b) = word.as_bytes().first() {
                                marks[usize::from(b)] = true;
                            }
                        }
                        if words.whole(b"") {
                            if let Some(frame) = h.frames.last_mut() {
                                frame.at += 1;
                            }
                            continue;
                        }
                    }
                    Step::Free(_) if self.by_text => marks = [true; 256],
                    _ => {}
                }
                continue 'heads;
            }
        }
        past.firsts.insert(spot, marks);
        marks
    }

    /// The ids that end a string or a number whose head is `h`, ascending:
    /// those whose text the text that can follow takes.
    fn ends_of(&self, h: &Head, past: &mut Past) -> Arc<[u32]> {
        if self.by_text {
            return self.past_blanks(h, None, past);
        }
        let after = h.after();
        let marks = self.firsts(after.clone(), past);
        let ids: Vec<(u32, usize)> = (0..=u8::MAX)
            .filter(|&b| marks[usize::from(b)])
            .flat_map(|b| self.vocab.starting_with(b))
            .filter(|&id| !self.stops().contains(id))
            .map(|&id| (id, 0))
            .collect();
        self.takers(after, &ids, past)
    }

    /// [`Walk::ends_of`] in a watched program, where whitespace may follow, or,
    /// with `at`, a head standing in whitespace goes on with more of it. Half a
    /// vocabulary begins with a space, so of those only the ones that JSON or a
    /// tag goes on after are read ([`Vocab::spaced`]).
    fn past_blanks(&self, h: &Head, at: Option<Blank>, past: &mut Past) -> Arc<[u32]> {
        let after = h.after();
        let marks = self.firsts(after.clone(), past);
        let mut found = Vec::new();
        let mut on: Vec<(u32, usize)> = Vec::new();
        if let Some(at) = at {
            for &id in self.vocab.spaced() {
                let piece = self.vocab.bytes(id);
                let (_, used) = at.run(piece);
                match piece.get(used) {
                    None => found.push(id),
                    Some(&b) if used > 0 && marks[usize::from(b)] => on.push((id, used)),
                    Some(_) => {}
                }
            }
        }
        for b in (0..=u8::MAX).filter(|&b| marks[usize::from(b)]) {
            let ids = if Blank::is(b) {
                // Read above, or once for all four.
                if at.is_some() {
                    continue;
                }
                self.vocab.spaced()
            } else {
                self.vocab.starting_with(b)
            };
            let begins = |id: &&u32| self.vocab.bytes(**id)[0] == b;
            let ids = ids.iter().filter(begins);
            on.extend(
                ids.filter(|id| !self.stops().contains(id))
                    .map(|&id| (id, 0)),
            );
        }
        let read = self.takers(after, &on, past);
        if found.is_empty() {
            return read;
        }
        found.extend(read.iter().copied());
        found.sort_unstable();
        found.dedup();
        found.into()
    }

    /// The ids that write all that is left of `h`'s forced text and go on into
    /// what follows it, ascending: `{"` where the text ends at the `{` and a
    /// member's name follows. A model that writes one is taken at its word; held
    /// to the text's own ids it would write `{` alone, after which it expects no
    /// name. None past a special token's text, and in a program that is not a
    /// watched call's.
    fn run_ons(&self, h: &Head, past: &mut Past) -> Arc<[u32]> {
        let none = || Arc::from([]);
        let Some((f, at)) = self.forced_text(h).filter(|&(f, at)| f.tag(at).is_none()) else {
            return none();
        };
        let left = &f.text.as_bytes()[at..];
        let Some(&first) = left.first() else {
            return none();
        };
        if left.len() >= self.vocab.longest_piece() {
            return none();
        }
        let ids: Vec<(u32, usize)> = self
            .vocab
            .starting_with(first)
            .iter()
            .filter(|&&id| {
                let piece = self.vocab.bytes(id);
                piece.len() > left.len() && piece.starts_with(left) && self.vocab.is_text(id)
            })
            .map(|&id| (id, left.len()))
            .collect();
        if ids.is_empty() {
            return none();
        }
        self.takers(h.after(), &ids, past)
    }

    /// Reads the end ids of each string, and of each whole number, that a
    /// pick may end.
    fn prime(&mut self) {
        let mut past = Past::default();
        for i in 0..self.heads.len() {
            let h = &self.heads[i];
            let wants = h.forced.is_empty()
                && match &h.ctx {
                    Ctx::Free { ends, .. } => ends.is_none(),
                    Ctx::Num { ends, at, .. } => ends.is_none() && at.whole(),
                    Ctx::Space { ends, .. } | Ctx::Word { ends, .. } | Ctx::Text { ends, .. } => {
                        ends.is_none()
                    }
                    _ => false,
                };
            if !wants {
                continue;
            }
            let read = match &h.ctx {
                Ctx::Free {
                    prog, step, state, ..
                } => match &free_of(prog, *step).body {
                    Body::Raw { tags, .. } => self.raw_ends(h, tags, *state, &mut past),
                    Body::Json(_) => self.ends_of(h, &mut past),
                },
                Ctx::Space { at, .. } => self.past_blanks(h, Some(*at), &mut past),
                Ctx::Word { .. } => self.word_ends(h, &mut past),
                Ctx::Text { .. } => self.text_ends(h, &mut past),
                _ => self.ends_of(h, &mut past),
            };
            if let Ctx::Free { ends, .. }
            | Ctx::Num { ends, .. }
            | Ctx::Word { ends, .. }
            | Ctx::Text { ends, .. }
            | Ctx::Space { ends, .. } = &mut self.heads[i].ctx
            {
                *ends = Some(read);
            }
        }
    }

    /// The ids that complete a raw value's close at `state` and whose text
    /// after the close the text after the value takes, ascending.
    fn raw_ends(&self, h: &Head, tags: &RawTags, state: usize, past: &mut Past) -> Arc<[u32]> {
        self.takers(h.after(), &tags.tokens(state, &self.vocab).1, past)
    }

    /// The heads `h`, inside the raw value of `f`, leads to once it takes
    /// `text`, the text of `id` past the lead, into `out`: the value goes on,
    /// or it ends where `text` completes its close and the rest of `text` is
    /// the text after it's. Its characters must fit the value's limit.
    fn raw_into(&self, mut h: Head, f: &FreeStep, text: &[u8], id: u32, out: &mut Heads) {
        let Ctx::Free {
            prog,
            step,
            chars,
            ends,
            state,
            said,
            ..
        } = std::mem::replace(&mut h.ctx, Ctx::Idle)
        else {
            return;
        };
        let Body::Raw { tags, lead } = &f.body else {
            return;
        };
        let said = f.said(&said, text);
        let held = chars + tags.pending(state);
        let fits = |n: usize| f.max.is_none_or(|m| n <= m);
        match tags.run(state, text) {
            Run::Value(next) => {
                let pending = tags.pending(next);
                let chars = held + count(text) - pending;
                // A name holds no `<`, so one that starts the close goes on to
                // the end of it: what is before it has to be a name.
                let name = all_but(&said, pending);
                let begun = pending == 0 || self.names(&h, f, name);
                let named = f.names.is_none() || (begun && !name.contains(&b'<'));
                if named && fits(chars.saturating_add(tags.need(next))) {
                    h.ctx = Ctx::Free {
                        prog,
                        step,
                        chars,
                        ends: ends.filter(|_| next == state),
                        state: next,
                        led: lead.as_deref().map_or(0, str::len),
                        said,
                    };
                    out.push(h);
                }
            }
            Run::Close(at) => {
                let value = held + count(&text[..at]) - tags.close().chars().count();
                let mut after = h.after();
                if let Some(names) = &f.names {
                    // What `text` holds past the close is no part of it.
                    let name = &said[..said.len() - (text.len() - at) - tags.close().len()];
                    let written = after.naming().and_then(|w| w.clone());
                    let Some(name) = names.read(name, written.as_deref()) else {
                        return;
                    };
                    after.named(name);
                }
                if fits(value) {
                    self.eat(after, &text[at..], id, out);
                }
            }
            Run::Refused => {}
        }
    }

    /// The ids a raw value whose lead `rest` is still to be written allows:
    /// a piece of the lead, or a token that writes the rest of it and goes
    /// on into the value.
    fn leading(&self, h: &Head, f: &FreeStep, rest: &str) -> Vec<u32> {
        self.vocab
            .starting_with(rest.as_bytes()[0])
            .iter()
            .copied()
            .filter(|&id| {
                let piece = self.vocab.piece(id);
                if !self.vocab.is_text(id) {
                    return false;
                }
                if piece.starts_with(rest) {
                    let mut out = Heads::default();
                    let text = &self.vocab.bytes(id)[rest.len()..];
                    self.raw_into(h.clone(), f, text, id, &mut out);
                    return !out.is_empty();
                }
                rest.starts_with(piece)
            })
            .collect()
    }

    /// Whether a head before head `i` stands in a free JSON string that takes
    /// every id head `i`'s string goes on with: the same body in the same state,
    /// with as much room. The options of a fork that begin alike stand in such
    /// strings together, and one read of the vocabulary serves them all.
    fn covered(&self, i: usize) -> bool {
        let Some((body, state, room)) = json_at(&self.heads[i]) else {
            return false;
        };
        self.heads[..i]
            .iter()
            .filter_map(json_at)
            .any(|(b, s, r)| std::ptr::eq(b, body) && s == state && r >= room)
    }

    /// The ids the heads allow, of a row of `n`, in the heads' order; those of a
    /// [`Walk::covered`] string come once, from the head that covers it.
    fn choices(&self, n: usize) -> impl Iterator<Item = u32> {
        self.heads.iter().enumerate().flat_map(move |(i, h)| {
            let n = if self.covered(i) { 0 } else { n };
            self.allowed(h, n)
        })
    }

    /// The ids `h` allows, of a row of `n`; with `n` 0 a free string gives only
    /// the ids that end it.
    fn allowed<'a>(&'a self, h: &'a Head, n: usize) -> Box<dyn Iterator<Item = u32> + 'a> {
        if let Some(id) = h.forced.first() {
            if self.by_text {
                let ons = h.forced.ons().iter().copied();
                return Box::new(std::iter::once(id).chain(ons).chain(self.splits(h)));
            }
            let joins: Vec<u32> = self
                .joining(h)
                .map(|(f, _, joins)| {
                    let room = f.room(0);
                    joins
                        .iter()
                        .filter(|j| json_body(f).join_fits(j, room))
                        .map(|j| j.0)
                        .collect()
                })
                .unwrap_or_default();
            return Box::new(std::iter::once(id).chain(joins).chain(self.splits(h)));
        }
        let ends = |e: &'a Option<Arc<[u32]>>| e.iter().flat_map(|e| e.iter().copied());
        match &h.ctx {
            Ctx::Done => Box::new(self.stops().iter().copied()),
            Ctx::Space { ends: e, .. } | Ctx::Word { ends: e, .. } | Ctx::Text { ends: e, .. } => {
                Box::new(ends(e))
            }
            Ctx::Trie { prog, step, node } => match &prog.steps[*step] {
                Step::Pick(t) => Box::new(t.nodes[*node].kids.iter().map(|&(id, _)| id)),
                _ => Box::new(std::iter::empty()),
            },
            Ctx::Free {
                prog,
                step,
                chars,
                ends: e,
                state,
                led,
                said,
            } => {
                let f = free_of(prog, *step);
                let room = f.room(*chars);
                match &f.body {
                    Body::Json(body) => {
                        let state = *state;
                        let read = body.tokens(state, &self.vocab);
                        let n = if room > 0 {
                            n.min(self.vocab.n_vocab())
                        } else {
                            0
                        };
                        let value = (0..n)
                            .filter_map(|i| u32::try_from(i).ok())
                            .filter(move |&id| body.fits(&read, state, id, room, &self.vocab));
                        let closes = body.closes(state) && self.names(h, f, said);
                        Box::new(value.chain(ends(e).filter(move |_| closes)))
                    }
                    Body::Raw { tags, lead } => {
                        if let Some(rest) = lead.as_deref().map(|l| &l[*led..])
                            && !rest.is_empty()
                        {
                            return Box::new(self.leading(h, f, rest).into_iter());
                        }
                        let ok = tags.tokens(*state, &self.vocab).0;
                        let pending = tags.pending(*state);
                        let named = self.names(h, f, all_but(said, pending));
                        let exit = tags.exit(*state).map(|x| x.0).filter(|_| named);
                        // Under a limit, each token is held to it: its
                        // characters depend on the tag it leaves pending.
                        let fits = move |id: u32| {
                            f.max.is_none() || {
                                let mut out = Heads::default();
                                self.raw_into(h.clone(), f, self.vocab.bytes(id), id, &mut out);
                                !out.is_empty()
                            }
                        };
                        if f.names.is_some() {
                            // In a name every token with a `<`, and every one after the start
                            // of the close, is run, and the others are text.
                            let takes = move |id: u32| {
                                let mut out = Heads::default();
                                self.raw_into(h.clone(), f, self.vocab.bytes(id), id, &mut out);
                                !out.is_empty()
                            };
                            let next = tags.close().as_bytes().get(pending);
                            let value: Box<dyn Iterator<Item = u32>> = match next {
                                Some(&b) if pending > 0 => {
                                    let on = self.vocab.starting_with(b).iter().copied();
                                    Box::new(on.filter(move |&id| ok.has(id) && takes(id)))
                                }
                                _ => Box::new(
                                    (0..n.min(self.vocab.n_vocab()))
                                        .filter_map(|i| u32::try_from(i).ok())
                                        .filter(move |&id| ok.has(id))
                                        .filter(move |&id| !self.vocab.angled(id) || takes(id)),
                                ),
                            };
                            let ends = ends(e).filter(move |&id| takes(id));
                            return Box::new(value.chain(ends).chain(exit));
                        }
                        let value = (0..n.min(self.vocab.n_vocab()))
                            .filter_map(|i| u32::try_from(i).ok())
                            .filter(move |&id| ok.has(id));
                        Box::new(value.chain(ends(e)).filter(move |&id| fits(id)).chain(exit))
                    }
                }
            }
            Ctx::Num {
                prog,
                step,
                at,
                ends: e,
            } => {
                let Step::Num(digits) = prog.steps[*step] else {
                    return Box::new(std::iter::empty());
                };
                let at = *at;
                let more = self
                    .vocab
                    .numeric()
                    .iter()
                    .copied()
                    .filter(move |&id| at.after(self.vocab.bytes(id), digits).is_some());
                Box::new(more.chain(ends(e).filter(move |_| at.whole())))
            }
            Ctx::Idle => Box::new(std::iter::empty()),
        }
    }

    /// Whether `h` allows an id, asked one id at a time: the ids [`Walk::allowed`]
    /// lists, each answered from the id's own text. What the place alone settles (its
    /// automaton's state, the name it may end) is read once, for every id asked.
    fn admits<'a>(&'a self, h: &'a Head) -> Box<dyn Fn(u32) -> bool + 'a> {
        if let Some(next) = h.forced.first() {
            if self.by_text {
                let ons = h.forced.ons();
                let text = self.forced_text(h);
                return Box::new(move |id| {
                    id == next
                        || ons.binary_search(&id).is_ok()
                        || text.is_some_and(|(f, at)| self.writes(f, at, id))
                });
            }
            let joining = self.joining(h);
            return Box::new(move |id| {
                let joins = || {
                    let (f, _, joins) = joining.as_ref()?;
                    let k = joins.binary_search_by_key(&id, |j| j.0).ok()?;
                    Some(json_body(f).join_fits(&joins[k], f.room(0)))
                };
                id == next || joins() == Some(true) || self.split_rest(h, id).is_some()
            });
        }
        let ends = |e: &'a Option<Arc<[u32]>>| {
            let e = e.as_deref().unwrap_or_default();
            move |id: u32| e.binary_search(&id).is_ok()
        };
        // Whether a raw value goes on or ends with the id, its characters counted and its
        // name read.
        let runs = move |f: &FreeStep, id: u32, text: &[u8]| {
            let mut out = Heads::default();
            self.raw_into(h.clone(), f, text, id, &mut out);
            !out.is_empty()
        };
        match &h.ctx {
            Ctx::Done => Box::new(move |id| self.stops().contains(&id)),
            Ctx::Space { ends: e, .. } | Ctx::Word { ends: e, .. } | Ctx::Text { ends: e, .. } => {
                Box::new(ends(e))
            }
            Ctx::Trie { prog, step, node } => match &prog.steps[*step] {
                Step::Pick(t) => {
                    let kids = &t.nodes[*node].kids;
                    Box::new(move |id| kids.binary_search_by_key(&id, |&(kid, _)| kid).is_ok())
                }
                _ => Box::new(|_| false),
            },
            Ctx::Free {
                prog,
                step,
                chars,
                ends: e,
                state,
                led,
                said,
            } => {
                let f = free_of(prog, *step);
                let ends = ends(e);
                match &f.body {
                    Body::Json(body) => {
                        let (state, room) = (*state, f.room(*chars));
                        let read = body.tokens(state, &self.vocab);
                        let closes = body.closes(state) && self.names(h, f, said);
                        Box::new(move |id| {
                            (room > 0 && body.fits(&read, state, id, room, &self.vocab))
                                || (closes && ends(id))
                        })
                    }
                    Body::Raw { tags, lead } => {
                        if let Some(rest) = lead.as_deref().map(|l| &l[*led..])
                            && !rest.is_empty()
                        {
                            return Box::new(move |id| {
                                let piece = self.vocab.piece(id);
                                self.vocab.is_text(id)
                                    && if piece.starts_with(rest) {
                                        runs(f, id, &self.vocab.bytes(id)[rest.len()..])
                                    } else {
                                        rest.starts_with(piece)
                                    }
                            });
                        }
                        let ok = tags.tokens(*state, &self.vocab).0;
                        let pending = tags.pending(*state);
                        let named = self.names(h, f, all_but(said, pending));
                        let exit = tags.exit(*state).map(|x| x.0).filter(|_| named);
                        let counted = f.max.is_some() || f.names.is_some();
                        Box::new(move |id| {
                            exit == Some(id)
                                || ((ok.has(id) || ends(id))
                                    && (!counted || runs(f, id, self.vocab.bytes(id))))
                        })
                    }
                }
            }
            Ctx::Num {
                prog,
                step,
                at,
                ends: e,
            } => {
                let Step::Num(digits) = prog.steps[*step] else {
                    return Box::new(|_| false);
                };
                let (at, ends) = (*at, ends(e));
                Box::new(move |id| {
                    (self.vocab.numeric().binary_search(&id).is_ok()
                        && at.after(self.vocab.bytes(id), digits).is_some())
                        || (at.whole() && ends(id))
                })
            }
            Ctx::Idle => Box::new(|_| false),
        }
    }

    /// Whether the string of `f` `h` stands in may be `text`: where it is a name,
    /// one an undeclared member may have.
    fn names(&self, h: &Head, f: &FreeStep, text: &[u8]) -> bool {
        let Some(names) = &f.names else {
            return true;
        };
        let below = h.frames.len().checked_sub(2).map(|k| &h.frames[k]);
        let written = below.and_then(|f| f.written.as_deref());
        names.read(text, written).is_some()
    }

    /// The heads `h` leads to once it takes `id`, into `out`.
    fn take_into(&self, mut h: Head, id: u32, out: &mut Heads) {
        if let Some(f) = h.forced.first() {
            if f == id {
                h.forced.take(&self.vocab);
                out.push(h);
                return;
            }
            if self.by_text {
                self.text_into(h, id, out);
                return;
            }
            // A token that writes the forced id and goes on into the string.
            let joined = self.joining(&h).and_then(|(free, at, joins)| {
                let k = joins.binary_search_by_key(&id, |j| j.0).ok()?;
                let j = joins[k];
                json_body(free)
                    .join_fits(&j, free.room(0))
                    .then_some((at, j.1, j.2))
            });
            if let Some((at, state, chars)) = joined
                && let Some(frame) = h.frames.last_mut()
            {
                frame.at += 1;
                let prog = Arc::clone(&frame.prog);
                h.forced = Left::default();
                h.ctx = Ctx::Free {
                    prog,
                    step: at,
                    chars,
                    ends: None,
                    state,
                    led: 0,
                    said: Vec::new(),
                };
                out.push(h);
                return;
            }
            // A token that spells another prefix of the forced text.
            if let Some(rest) = self.split_rest(&h, id) {
                h.forced = rest;
                out.push(h);
            }
            return;
        }
        let ends =
            |e: &Option<Arc<[u32]>>| e.as_ref().is_some_and(|e| e.binary_search(&id).is_ok());
        match std::mem::replace(&mut h.ctx, Ctx::Idle) {
            Ctx::Done => {
                if self.stops().contains(&id) {
                    h.ctx = Ctx::Done;
                    out.push(h);
                }
            }
            Ctx::Trie { prog, step, node } => {
                let Step::Pick(t) = &prog.steps[step] else {
                    return;
                };
                let kids = &t.nodes[node].kids;
                let Ok(p) = kids.binary_search_by_key(&id, |&(k, _)| k) else {
                    return;
                };
                let child = kids[p].1;
                match t.nodes[child].leaf {
                    Some(alt) => {
                        if let Some(sub) = &t.subs[alt] {
                            h.frames.push(Frame::of(sub));
                        }
                    }
                    None => {
                        h.ctx = Ctx::Trie {
                            prog: Arc::clone(&prog),
                            step,
                            node: child,
                        };
                    }
                }
                out.push(h);
            }
            Ctx::Word {
                prog,
                step,
                of,
                said,
                ends: e,
            } => {
                let Step::Word(words) = &prog.steps[step] else {
                    return;
                };
                if !ends(&e) {
                    return;
                }
                let piece = self.vocab.bytes(id);
                let said = &words.0[of].as_bytes()[..said];
                if !self.vocab.is_text(id) {
                    self.eat(h, piece, id, out);
                    return;
                }
                for took in self.words(&prog, step, words, said, piece) {
                    let mut k = h.clone();
                    if let Some(ctx) = took.ctx {
                        k.ctx = ctx;
                        out.push(k);
                    } else {
                        self.eat(k, &piece[took.used..], id, out);
                    }
                }
            }
            Ctx::Text { at, ends: e } => {
                if ends(&e) {
                    h.ctx = Ctx::Text { at, ends: e };
                    self.text_into(h, id, out);
                }
            }
            Ctx::Space { at, ends: e } => {
                if !ends(&e) {
                    return;
                }
                let piece = self.vocab.bytes(id);
                let (at, used) = at.run(piece);
                if used == piece.len() {
                    h.ctx = Ctx::Space { at, ends: None };
                    out.push(h);
                } else {
                    self.eat(h, &piece[used..], id, out);
                }
            }
            Ctx::Free {
                prog,
                step,
                chars,
                ends: e,
                state,
                led,
                said,
            } => {
                let f = free_of(&prog, step);
                match &f.body {
                    Body::Json(body) => {
                        if body.closes(state) && ends(&e) {
                            if let Some(names) = &f.names {
                                let written = h.naming().and_then(|w| w.clone());
                                let Some(name) = names.read(&said, written.as_deref()) else {
                                    return;
                                };
                                h.named(name);
                            }
                            self.eat(h, self.vocab.bytes(id), id, out);
                        } else if let Some(to) = body.take(state, id, f.room(chars), &self.vocab) {
                            h.ctx = Ctx::Free {
                                prog: Arc::clone(&prog),
                                step,
                                chars: chars + body.len_of(id),
                                ends: e,
                                state: to,
                                led,
                                said: f.said(&said, self.vocab.bytes(id)),
                            };
                            out.push(h);
                        }
                    }
                    Body::Raw { tags, lead } => {
                        if let Some((exit, rest)) = tags.exit(state)
                            && *exit == id
                            && lead.as_deref().is_none_or(|l| led == l.len())
                        {
                            let mut k = h.after();
                            if let Some(names) = &f.names {
                                let name = all_but(&said, tags.pending(state));
                                let written = k.naming().and_then(|w| w.clone());
                                let Some(name) = names.read(name, written.as_deref()) else {
                                    return;
                                };
                                k.named(name);
                            }
                            k.forced = Left::plain(rest);
                            out.push(k);
                            return;
                        }
                        if !self.vocab.is_text(id) {
                            return;
                        }
                        let piece = self.vocab.piece(id);
                        let rest = lead.as_deref().map_or("", |l| &l[led..]);
                        let text = if piece.starts_with(rest) {
                            &self.vocab.bytes(id)[rest.len()..]
                        } else {
                            if rest.starts_with(piece) {
                                h.ctx = Ctx::Free {
                                    prog: Arc::clone(&prog),
                                    step,
                                    chars,
                                    ends: e,
                                    state,
                                    led: led + piece.len(),
                                    said,
                                };
                                out.push(h);
                            }
                            return;
                        };
                        h.ctx = Ctx::Free {
                            prog: Arc::clone(&prog),
                            step,
                            chars,
                            ends: e,
                            state,
                            led,
                            said,
                        };
                        self.raw_into(h, f, text, id, out);
                    }
                }
            }
            Ctx::Num {
                prog,
                step,
                at,
                ends: e,
            } => {
                let Step::Num(digits) = prog.steps[step] else {
                    return;
                };
                let piece = self.vocab.bytes(id);
                if at.whole() && ends(&e) {
                    self.eat(h, piece, id, out);
                } else if let Some(at) = at.after(piece, digits) {
                    h.ctx = Ctx::Num {
                        prog,
                        step,
                        at,
                        ends: e,
                    };
                    out.push(h);
                }
            }
            Ctx::Idle => {}
        }
    }

    /// Whether the next id is the program's alone to give: one every head
    /// fixes alike, a forced id or the only child of a choice's node, and where
    /// the model spells the text ([`Walk::let_model_spell`]) one no other id could stand for.
    /// [`Walk::choose`] reads no row for it.
    pub(crate) fn fixed_next(&mut self) -> bool {
        self.fixes()
            && !(self.model_spells && self.heads.iter().any(|h| !self.splits(h).is_empty()))
    }

    /// Whether every head fixes the next id alike, however the model may spell its
    /// text: the pick there is no draw, and neither a bias nor a filter steers it.
    pub(crate) fn fixes(&mut self) -> bool {
        self.settle();
        self.fixed_id().is_some()
    }

    fn fixed_id(&self) -> Option<u32> {
        let (first, rest) = self.heads.split_first()?;
        let id = first.fixed()?;
        if self.by_text {
            if self.heads.iter().any(|h| !h.forced.ons().is_empty()) {
                return None;
            }
        } else if self.heads.iter().any(|h| self.joining(h).is_some()) {
            return None;
        }
        rest.iter().all(|h| h.fixed() == Some(id)).then_some(id)
    }

    /// Where `h`'s last forced id ends the text before a JSON string: the
    /// string's step, its index, and the tokens that write that id and go on
    /// into the string ([`JsonStr::joins`]), when there are any. The pick
    /// there is the model's between the id and those tokens.
    fn joining<'h>(&self, h: &'h Head) -> Option<(&'h FreeStep, usize, Arc<[Join]>)> {
        let &[last] = h.forced.ids() else {
            return None;
        };
        let frame = h.frames.last()?;
        if !matches!(
            frame.at.checked_sub(1).map(|b| &frame.prog.steps[b]),
            Some(Step::Forced(_))
        ) {
            return None;
        }
        let Step::Free(f) = frame.prog.steps.get(frame.at)? else {
            return None;
        };
        let Body::Json(body) = &f.body else {
            return None;
        };
        let joins = body.joins(last, &self.vocab);
        (!joins.is_empty()).then_some((f, frame.at, joins))
    }

    /// The forced text `h`'s forced ids spell the end of, and the byte where
    /// they start in it: the step before its frame's place. `None` for ids no
    /// step's text ends with (a think span's forced close).
    fn forced_text<'h>(&self, h: &'h Head) -> Option<(&'h Forced, usize)> {
        let frame = h.frames.last()?;
        let Step::Forced(f) = &frame.prog.steps[frame.at.checked_sub(1)?] else {
            return None;
        };
        if self.by_text {
            return Some(match h.ctx {
                Ctx::Text { at, .. } => (f, at),
                // Its first ids stand at its start, whatever they spell.
                _ if h.forced.taken == 0 => (f, h.forced.at().unwrap_or(0)),
                _ => (f, h.forced.at()?),
            });
        }
        let at = h.forced.at()?;
        f.text.is_char_boundary(at).then_some((f, at))
    }

    /// Whether `id`, no special token, writes more of `f`'s text from byte `at`
    /// on, in a watched program: up to the next special token of it, or the end.
    fn writes(&self, f: &Forced, at: usize, id: u32) -> bool {
        let left = f.text.as_bytes().get(at..f.plain(at)).unwrap_or_default();
        self.vocab.is_text(id) && left.starts_with(self.vocab.bytes(id))
    }

    /// The ids that write more of the text `h` stands in ([`Ctx::Text`]) or go on
    /// past its end, ascending.
    fn text_ends(&self, h: &Head, past: &mut Past) -> Arc<[u32]> {
        let Some((f, at)) = self.forced_text(h) else {
            return Arc::from([]);
        };
        let tag = f.tag(at).filter(|t| t.at == at).map(|t| t.id);
        let mut found = self.spellings(f, at, None);
        found.extend(tag);
        found.extend(self.run_ons(h, past).iter());
        found.sort_unstable();
        found.into()
    }

    /// The heads `h`, in a watched program's text, leads to once it takes `id`,
    /// into `out`: further into the text, or past it into what follows.
    fn text_into(&self, mut h: Head, id: u32, out: &mut Heads) {
        let Some(frame) = h.frames.last() else {
            return;
        };
        let prog = Arc::clone(&frame.prog);
        let (Some((_, at)), Some(Step::Forced(f))) = (
            self.forced_text(&h),
            frame.at.checked_sub(1).map(|step| &prog.steps[step]),
        ) else {
            return;
        };
        let bytes = self.vocab.bytes(id);
        let tag = f.tag(at).is_some_and(|t| t.at == at && t.id == id);
        if tag || self.writes(f, at, id) {
            if self.stand(&mut h, f, at + bytes.len()) {
                out.push(h);
            }
        } else if matches!(h.ctx, Ctx::Text { .. }) || h.forced.ons().binary_search(&id).is_ok() {
            self.eat(h.after(), &bytes[f.text.len() - at..], id, out);
        }
    }

    /// The ids `h` goes on with once it takes `id`, a token other than its
    /// next forced id whose text spells a prefix of its forced text from
    /// where it stands: the canonical ids of the rest of that text, none
    /// where `id` ends it. The model's own spelling of a text need not be
    /// the canonical one of the text joined to what comes before it
    /// (Cascade-3 writes `<function=` `shell` as `=` `shell`, where the
    /// tokenizer joins `=s` `hell`), and a pick from one spelling alone moves
    /// a choice's mass to the options that spelling still reaches. `None`
    /// for a token that is no such prefix, writes part of a special token's
    /// text, or ends where the step holds no rest ([`Forced::rest`]).
    fn split_rest(&self, h: &Head, id: u32) -> Option<Left> {
        let (f, at) = self.forced_text(h)?;
        self.split_at(f, at, h.forced.first(), id)
    }

    /// [`Walk::split_rest`] for a head whose forced ids spell `f`'s text
    /// from byte `at` on, `next` the first of them.
    fn split_at(&self, f: &Forced, at: usize, next: Option<u32>, id: u32) -> Option<Left> {
        if next == Some(id) || !self.vocab.is_text(id) {
            return None;
        }
        let piece = self.vocab.bytes(id);
        let end = at + piece.len();
        if !f.text.as_bytes()[at..].starts_with(piece) || f.tag(0).is_some_and(|t| end > t.at) {
            return None;
        }
        if end == f.text.len() {
            return Some(Left::default());
        }
        f.rest(end).map(Left::new)
    }

    /// Every id `h` takes as another spelling of its forced text
    /// ([`Walk::split_rest`]), ascending.
    fn splits(&self, h: &Head) -> Vec<u32> {
        self.forced_text(h)
            .map_or_else(Vec::new, |(f, at)| self.spellings(f, at, h.forced.first()))
    }

    /// The ids [`Walk::split_at`] takes for a head standing at byte `at` of
    /// `f`'s text, `next` its next forced id, ascending. A piece is no longer
    /// than the vocabulary's longest and the step holds a rest only at the
    /// boundaries an end token reaches, so the ends to try are the step's
    /// rests within that reach of `at` and the text's end, and each end's
    /// text is one lookup of the ids that spell it. In a watched program they are
    /// every byte up to the next special token ([`Walk::writes`]).
    fn spellings(&self, f: &Forced, at: usize, next: Option<u32>) -> Vec<u32> {
        let reach = self.vocab.longest_piece();
        let text = f.text.as_bytes();
        if self.by_text {
            let mut ids: Vec<u32> = (at + 1..=f.plain(at).min(at + reach))
                .flat_map(|end| self.vocab.writing(&text[at..end]))
                .copied()
                .filter(|&id| next != Some(id) && self.vocab.is_text(id))
                .collect();
            ids.sort_unstable();
            return ids;
        }
        let rests = &f.rests[f.rests.partition_point(|&(end, _)| end <= at)..];
        let ends = rests
            .iter()
            .map(|&(end, _)| end)
            .take_while(|&end| end - at <= reach);
        let last = (at < f.text.len() && f.text.len() - at <= reach).then_some(f.text.len());
        let mut ids: Vec<u32> = ends
            .chain(last)
            .flat_map(|end| self.vocab.writing(&text[at..end]))
            .copied()
            .filter(|&id| self.split_at(f, at, next, id).is_some())
            .collect();
        ids.sort_unstable();
        ids
    }

    /// The forced id before a JSON string where the next pick is between it
    /// and the tokens that join it and the string's start ([`Walk::joining`]).
    #[cfg(test)]
    pub(crate) fn opener(&mut self) -> Option<u32> {
        self.settle();
        self.heads
            .iter()
            .find(|h| self.joining(h).is_some())
            .and_then(|h| h.forced.first())
    }

    /// Whether the program is spent: nothing is left but the stop.
    pub(crate) fn spent(&mut self) -> bool {
        self.settle();
        !self.heads.is_empty() && self.heads.iter().all(Head::done)
    }

    /// The run of ids the program fixes from here: forced ids and the only
    /// children of a choice's nodes, up to the next decision, the next free
    /// string or the program's end, and at most `max` of them. The walk stands
    /// past them, as [`Walk::choose`] would leave it after each; a run is
    /// what `choose` gives for as long as [`Walk::fixed_next`] holds, so it
    /// reads no row.
    pub(crate) fn forced_run(&mut self, max: usize) -> Result<Vec<u32>, StepError> {
        let mut run = Vec::new();
        while run.len() < max && self.fixed_next() {
            run.push(self.choose(&[])?);
        }
        Ok(run)
    }

    /// The next id: the fixed one, or the largest logit of `row` among the
    /// ids the program allows here; the walk then stands past it. A stop id
    /// before the program is spent is an error.
    pub(crate) fn choose(&mut self, row: &[f32]) -> Result<u32, StepError> {
        self.choose_by(row, row, &mut Draw::Greedy)
    }

    /// The next id: the fixed one, as the model spells it where it does
    /// ([`Walk::let_model_spell`]), or `draw`'s pick from `row` among the ids
    /// the program allows here; the walk then stands past it. `evidence` is the
    /// engine's own row, the one a decision's logits are read from ([`Kid`]): `row` is
    /// a copy a bias or the script filter changed to steer the pick, and the
    /// evidence of a choice is what the model scored, not what steered it. A stop id
    /// before the program is spent, or a drawn id the program does not allow,
    /// is an error, and so is a pick of a waiting walk: its free text is the
    /// request's own draw, which the walk only watches ([`Walk::saw`]).
    pub(crate) fn choose_by(
        &mut self,
        row: &[f32],
        evidence: &[f32],
        draw: &mut Draw<'_>,
    ) -> Result<u32, StepError> {
        if self.waiting() {
            return Err(self.stuck("a waiting walk picks nothing: free text is the request's own"));
        }
        self.settle();
        let id = match self.fixed_id() {
            Some(id) => self.spelled(id, row),
            None => {
                self.prime();
                self.pick(row, evidence, draw)?
            }
        };
        self.take(id)
    }

    /// The id that writes the text the program fixes here, `id` its own: where the model
    /// spells it, the largest logit of `row` among the ids that write it, and `id` where
    /// none has one.
    fn spelled(&self, id: u32, row: &[f32]) -> u32 {
        if !self.model_spells {
            return id;
        }
        sampling::greedy_in(row, self.choices(row.len()))
            .filter(|&spelled| row[spelled as usize].is_finite())
            .unwrap_or(id)
    }

    /// Whether a pick here may leave its row unread or read its best alone
    /// ([`Walk::choose_top`], [`Walk::choose_listed`]): not in free text, whose pick is the
    /// request's own, nor where a decision's logits are the answer's evidence.
    pub(crate) fn picks_unread(&mut self) -> bool {
        self.watch.is_none() && !self.in_free_text()
    }

    /// Whether the next id needs no logit read once the engine names its row's `argmax`: the
    /// id is fixed and no other could write its text, or it is `argmax` itself.
    pub(crate) fn settled_by(&mut self, argmax: u32) -> bool {
        self.picks_unread() && (self.fixed_next() || self.allows(argmax))
    }

    /// Whether the program allows `id` here, a pick's place ([`Walk::settle`]).
    fn allows(&mut self, id: u32) -> bool {
        self.prime();
        self.admitted(id)
    }

    /// Whether a head allows `id`, where every head's end ids are read ([`Walk::prime`]).
    fn admitted(&self, id: u32) -> bool {
        self.heads.iter().any(|h| self.admits(h)(id))
    }

    /// [`Walk::choose`] where the pick is `argmax`, the engine's own of the row it is made
    /// from: the id the program fixes, another that writes its text where the model spells it
    /// ([`Walk::let_model_spell`]), or one it allows. `None`, the walk where it was, where
    /// the pick is another id: one the program fixes, or one that needs logits.
    pub(crate) fn choose_top(&mut self, argmax: u32) -> Option<Result<u32, StepError>> {
        if !self.picks_unread() {
            return None;
        }
        match self.fixed_id() {
            Some(id) if id == argmax || self.model_spells && self.allows(argmax) => {}
            Some(_) => return None,
            None if self.allows(argmax) => self.count_pick(),
            None => return None,
        }
        Some(self.take(argmax))
    }

    /// [`Walk::choose_by`] of a whole row of `n` logits, asked of `best` alone: the row's
    /// best `(id, logit)` pairs, sorted by logit and then id and complete to their length.
    /// `None`, the walk and the sampler where they were, where they do not decide the pick:
    /// the caller then asks [`Walk::choose_by`] for the whole row.
    pub(crate) fn choose_listed(
        &mut self,
        best: &[(u32, f32)],
        n: usize,
        draw: &mut Draw<'_>,
    ) -> Option<Result<u32, StepError>> {
        if !self.picks_unread() {
            return None;
        }
        if self.fixed_next() {
            return self.fixed_id().map(|id| self.take(id));
        }
        if self.fixed_id().is_some() {
            // The first of the list that writes the text is the row's likeliest that does.
            let writes = |&&(id, l): &&(u32, f32)| l.is_finite() && self.admitted(id);
            let &(id, _) = best.iter().find(writes)?;
            return Some(self.take(id));
        }
        self.prime();
        let (&top, &last) = (best.first()?, best.last()?);
        let heads: Vec<_> = self.heads.iter().map(|h| self.admits(h)).collect();
        let allowed = |&(id, _): &(u32, f32)| heads.iter().any(|admits| admits(id));
        let allowed: Vec<(u32, f32)> = match draw {
            // The first is the pick.
            Draw::Greedy => best.iter().copied().find(allowed).into_iter().collect(),
            Draw::Sampled { .. } => best.iter().copied().filter(allowed).collect(),
        };
        drop(heads);
        let (id, most) = draw.pick_listed(&allowed, last, n)?;
        // The list opens with the row's largest logit, and its first allowed id has the
        // largest among the allowed: what a read of the row compares.
        self.picks.overruled += usize::from(self.chooses() && top.1 > most);
        self.count_pick();
        Some(self.take(id))
    }

    /// `id`, fixed or just picked, taken: the walk stands past it.
    fn take(&mut self, id: u32) -> Result<u32, StepError> {
        if self.stops().contains(&id) && !self.heads.iter().any(Head::done) {
            return Err(self.stuck("a stop id occurs before the program is spent"));
        }
        let mut out = Heads::default();
        for h in std::mem::take(&mut self.heads) {
            self.take_into(h, id, &mut out);
        }
        if out.is_empty() {
            return Err(self.stuck(&format!(
                "the drawn id {id} is not one the program allows here"
            )));
        }
        self.heads = out.heads;
        self.taken += 1;
        Ok(id)
    }

    /// The walk's refusal to go on, for `why`.
    pub(crate) fn stuck(&self, why: &str) -> StepError {
        StepError::NoAllowed {
            taken: self.taken,
            why: why.to_owned(),
        }
    }

    /// Whether the walk stands in free text once its heads have moved on:
    /// [`Walk::waiting`], a call whose last id was taken counted as closed.
    pub(crate) fn in_free_text(&mut self) -> bool {
        self.settle();
        self.waiting()
    }

    /// The id just taken and the text the generation loop's decoder released
    /// for it, fed before the next pick, whether the walk picked the id or a
    /// pass kept it: a waiting walk counts it and watches it for its opener.
    /// Where the vocabulary holds the opener as one special token, that id
    /// opens the program. Otherwise the opener is read on the stream's text,
    /// across pieces, as the chat format's own scan reads it (one id's own
    /// decode can be half a character), and the text after it in the same
    /// piece is the program's first ([`Walk::read`]).
    pub(crate) fn saw(&mut self, id: u32, text: &str) -> Result<(), StepError> {
        if !self.waiting() {
            return Ok(());
        }
        self.taken += 1;
        let o = Arc::clone(
            self.waiting
                .as_ref()
                .expect("a waiting walk watches an opener"),
        );
        match o.special {
            Some(special) => {
                if special == id {
                    self.open(&o);
                }
                Ok(())
            }
            None => {
                let at = o
                    .written
                    .filter(|&(mark, _)| mark == id)
                    .and_then(|_| text.strip_suffix(dsml::DSML))
                    .map(|before| (before.len(), dsml::DSML.len()));
                self.read(text, at.as_slice(), &o)
            }
        }
    }

    /// `text`, just taken in free text, its special tokens' texts at
    /// `specials`, read for the text opener `o`: where
    /// the free text holds it, the program opens and takes the text after it
    /// in the same piece, which the program must start with — any other is
    /// the named error, never text the call's program did not pick. The tail
    /// keeps only what a later piece could still finish an opener with.
    fn read(
        &mut self,
        text: &str,
        specials: &[(usize, usize)],
        o: &Opener,
    ) -> Result<(), StepError> {
        let opener = match o.written {
            Some((_, opener)) => {
                self.tail
                    .extend_from_slice(dsml::written(text, specials).as_bytes());
                opener
            }
            None => {
                self.tail.extend_from_slice(text.as_bytes());
                o.text
            }
        };
        let Some(at) = self
            .tail
            .windows(opener.len())
            .position(|w| w == opener.as_bytes())
        else {
            let drop = self.tail.len().saturating_sub(opener.len() - 1);
            self.tail.drain(..drop);
            return Ok(());
        };
        let rest = String::from_utf8(self.tail.split_off(at + opener.len()))
            .expect("the bytes after an opener's whole characters are whole characters");
        self.open(o);
        if rest.is_empty() {
            return Ok(());
        }
        let mut out = Heads::default();
        for h in std::mem::take(&mut self.heads) {
            self.eat(h, rest.as_bytes(), u32::MAX, &mut out);
        }
        if out.is_empty() {
            return Err(self.stuck(&format!(
                "the text {rest:?} after the call opener is not the call program's"
            )));
        }
        self.heads = out.heads;
        Ok(())
    }

    /// The call's program, started at its opener's end.
    fn open(&mut self, o: &Opener) {
        self.heads = vec![Head {
            frames: vec![Frame::of(&o.prog)],
            ctx: Ctx::Idle,
            forced: Left::default(),
        }];
        self.tail.clear();
    }

    /// The content a held walk's think tracker released in the piece that
    /// ended its wait — the text past the span's end, the first content of a
    /// reply whose span the model did not open, or the call opener that ends
    /// the span where the parser's own rule says so (Qwen3-Coder's) — with the
    /// special tokens' texts in it, as byte offsets and lengths: a waiting
    /// walk reads it for its opener and starts the program at one it
    /// completes. Where the vocabulary holds the opener as one special token,
    /// only that token ending the content is an opener — text spelling it is
    /// content — and a piece that ran past the opener opens nothing, the
    /// bytes after it already written. A text opener is read as
    /// [`Walk::saw`] reads one, the text after it the program's. Any other
    /// walk reads none of it.
    pub(crate) fn fed(&mut self, text: &str, specials: &[(usize, usize)]) -> Result<(), StepError> {
        let Some(o) = self.waiting.clone().filter(|_| self.heads.is_empty()) else {
            return Ok(());
        };
        if o.special.is_none() {
            return self.read(text, specials, &o);
        }
        if specials.last().is_some_and(|&(at, len)| {
            at + len == text.len() && len == o.text.len() && text.get(at..) == Some(o.text)
        }) {
            self.open(&o);
        }
        Ok(())
    }

    /// `draw`'s pick among the ids the heads allow, counted by kind; a lone
    /// choice's decision goes to the watch, its logits read from `evidence`.
    fn pick(
        &mut self,
        row: &[f32],
        evidence: &[f32],
        draw: &mut Draw<'_>,
    ) -> Result<u32, StepError> {
        let n = row.len();
        let picked = match self.heads.as_slice() {
            [h] => draw.pick(row, self.allowed(h, n)),
            _ => draw.pick(row, self.choices(n)),
        };
        let (id, most) = picked.ok_or_else(|| self.stuck(self.none_held()))?;
        // One read of the row, at a watched call's choices alone: a string's ids are
        // most of a long call's.
        self.picks.overruled += usize::from(self.chooses() && any_over(row, most));
        if let (Some(w), [h]) = (&self.watch, self.heads.as_slice())
            && h.forced.is_empty()
            && let Ctx::Trie { prog, step, node } = &h.ctx
            && let Step::Pick(t) = &prog.steps[*step]
        {
            let kids = &t.nodes[*node].kids;
            relock(&w.record).push(Decision {
                kids: kids
                    .iter()
                    .map(|&(kid, below)| Kid {
                        id: kid,
                        logit: evidence.get(kid as usize).copied().unwrap_or(f32::NAN),
                        option: t.sole_option(below),
                    })
                    .collect(),
                picked: id,
                labels: Arc::clone(&t.labels),
                field: t.field.clone(),
                lse: w.mass.then(|| log_sum_exp(evidence)),
                exact: kids.iter().all(|&(_, below)| t.nodes[below].leaf.is_some()),
                tool: t.tool,
            });
        }
        self.count_pick();
        Ok(id)
    }

    /// Whether a pick here is one of a watched call's names, listed values and markup, which
    /// [`Picks::overruled`] counts, and not a value the model writes as it likes.
    fn chooses(&self) -> bool {
        self.by_text && !self.heads.iter().all(Head::in_value)
    }

    /// One pick from a row counted by its kind ([`Picks`]); the stop's is of neither.
    fn count_pick(&mut self) {
        let kind = match self.heads.as_slice() {
            // The forced id before a string, a token that joins it and the
            // string's start ([`Walk::joining`]), or another spelling of the
            // forced text ([`Walk::split_rest`]).
            [h] if !h.forced.is_empty() || matches!(h.ctx, Ctx::Text { .. }) => {
                &mut self.picks.free
            }
            [h] if matches!(h.ctx, Ctx::Done) => return,
            heads => {
                let value = |h: &Head| matches!(h.ctx, Ctx::Free { .. } | Ctx::Num { .. });
                if heads.iter().any(value) {
                    &mut self.picks.free
                } else {
                    &mut self.picks.decisions
                }
            }
        };
        *kind += 1;
    }

    /// Why a row holds no id for a pick here.
    fn none_held(&self) -> &'static str {
        let [h] = self.heads.as_slice() else {
            return "the row holds none of the ids the program allows";
        };
        if !h.forced.is_empty() {
            return "the row holds none of a string's openers";
        }
        match &h.ctx {
            Ctx::Done => "the row holds none of the stop ids",
            Ctx::Trie { .. } | Ctx::Word { .. } => "the row holds none of the option ids",
            Ctx::Free {
                prog, step, chars, ..
            } => {
                if free_of(prog, *step).room(*chars) == 0 {
                    "a free string reached its length limit and no end token is allowed"
                } else {
                    "the row holds no token a free string may take"
                }
            }
            Ctx::Space { .. } => "the row holds no token whitespace may go on with",
            Ctx::Text { .. } => "the row holds no token the program's text may go on with",
            Ctx::Num { .. } => "the row holds no token a number may take",
            Ctx::Idle => "the walk stands between steps",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Fit;
    use super::super::tests::{PieceTok, Pieces, STOP_PIECE, spelled_tools};
    use super::*;
    use crate::mock::{MockTokenizer, SPECIALS};
    use crate::qwenxml::CALL_OPEN;
    use serde_json::json;

    #[test]
    fn suffix_storage_is_bounded_by_the_longest_token() {
        let tok = MockTokenizer;
        let vocab = Vocab::read(&tok);
        let env = Env::new(&tok, &vocab);
        let max_bytes = SPECIALS.iter().map(|s| s.len()).max().unwrap();
        for letter in ["a", "é"] {
            let key = letter.repeat(4096);
            let schema = json!({"type": "object", "properties": {
                "first": {"type": "string"},
                (key.clone()): {"type": "null"}
            }, "required": ["first", key]});
            let parts =
                super::super::schema::value(&schema, Style::Json, "schema", Fit::Exact).unwrap();
            let prog = compile(&parts, &env).unwrap();
            let Step::Forced(tail) = prog.steps.last().unwrap() else {
                panic!("the property after the free string is forced");
            };
            assert!(tail.text.len() > 4096);
            assert!(
                tail.rests.iter().all(|(at, _)| *at <= max_bytes),
                "an end token cannot reach beyond its vocabulary's longest piece"
            );
            assert_eq!(
                tail.rest(max_bytes).is_some(),
                tail.text.is_char_boundary(max_bytes),
                "the exact limit is retained only at a character boundary"
            );
            assert!(tail.rests.len() <= max_bytes);
            assert!(
                tail.rests.iter().map(|(_, ids)| ids.len()).sum::<usize>()
                    <= max_bytes * tail.ids.len(),
                "suffix ids must grow linearly with literal length"
            );
        }
    }

    /// Each option parts from the others at its common prefix with each
    /// text that differs from it; an equal text and a step that is no text
    /// part from nothing.
    #[test]
    fn options_part_where_their_texts_stop_agreeing() {
        let mut points =
            parting_points(&[Some("xyz2"), Some("ab"), None, Some("xyz1"), Some("xyz2")]);
        for p in &mut points {
            p.sort_unstable();
        }
        assert_eq!(
            points,
            [vec![0, 3], vec![0], vec![], vec![0, 3], vec![0, 3]]
        );
        assert_eq!(
            parting_points(&[Some("same"), Some("same")]),
            [Vec::<usize>::new(), Vec::new()]
        );
    }

    /// A fork's options under a long shared text hold rests only near where
    /// they part, so their storage grows with the text after that point,
    /// not with the shared text.
    #[test]
    fn a_forks_rests_stay_near_where_its_options_part() {
        let tok = MockTokenizer;
        let vocab = Vocab::read(&tok);
        let env = Env::new(&tok, &vocab);
        let reach = vocab.longest_piece();
        let key = "k".repeat(4096);
        let alts: Vec<Vec<Part>> = ["null", "true", "false"]
            .iter()
            .map(|v| vec![Part::Text((*v).to_owned())])
            .collect();
        let Step::Fork { progs, .. } = fork(&Part::Any(alts), &format!("{{\"{key}\": "), "}", &env)
            .expect("rests near the parting point fit the budget")
        else {
            panic!("a choice compiles to a fork");
        };
        let parts = key.len() + 5;
        for p in &progs {
            let Some(Step::Forced(f)) = p.steps.first() else {
                panic!("each option starts with forced text");
            };
            assert!(
                f.rests
                    .iter()
                    .all(|&(at, _)| at <= reach || (at + reach > parts && at <= parts + reach)),
                "rests only at the start and near the parting point"
            );
            assert!(f.rest(parts).is_some(), "a rest where the options part");
        }
    }

    /// A walk over `tok`'s vocabulary, and that vocabulary.
    fn walk_over(tok: &Arc<dyn Tokenizer>) -> (Walk, Arc<Vocab>) {
        let vocab = Arc::new(Vocab::read(&**tok));
        let prog = compile(&[Part::Text("x".to_owned())], &Env::new(&**tok, &vocab))
            .expect("one forced text compiles");
        let c = Constraint::new(prog, Vec::new(), Vec::new(), Arc::clone(&vocab));
        (Walk::new(&c, false), vocab)
    }

    /// The reference [`Walk::spellings`] replaced: every id that starts with
    /// the byte at `at`, kept if [`Walk::split_at`] takes it.
    fn scanned(walk: &Walk, f: &Forced, at: usize, next: Option<u32>) -> Vec<u32> {
        let Some(&b) = f.text.as_bytes().get(at) else {
            return Vec::new();
        };
        walk.vocab
            .starting_with(b)
            .iter()
            .copied()
            .filter(|&id| walk.split_at(f, at, next, id).is_some())
            .collect()
    }

    /// What the comparison reached, so a fuzz that stops reaching a case fails.
    #[derive(Default)]
    struct Reached {
        cases: usize,
        found: usize,
        /// Cases whose ids end at two or more different places.
        apart: usize,
        /// Cases with an id as long as the vocabulary's longest piece.
        longest: usize,
        /// Cases with an id that ends the text.
        whole: usize,
    }

    /// `walk.spellings` against the scan at every character boundary of `f`'s
    /// text, for no next id and for an id that spells the character there.
    fn same_as_scan(walk: &Walk, f: &Forced, got: &mut Reached) {
        let reach = walk.vocab.longest_piece();
        for (at, c) in f.text.char_indices() {
            let char_id = walk
                .vocab
                .writing(&f.text.as_bytes()[at..at + c.len_utf8()])
                .first();
            for next in [None, char_id.copied()] {
                let ids = walk.spellings(f, at, next);
                assert_eq!(
                    ids,
                    scanned(walk, f, at, next),
                    "the lookup takes the ids the scan takes: text {:?} at {at} next {next:?}",
                    f.text
                );
                let lens: Vec<usize> = ids.iter().map(|&id| walk.vocab.piece(id).len()).collect();
                got.cases += 1;
                got.found += usize::from(!ids.is_empty());
                got.apart += usize::from(lens.iter().any(|&l| l != lens[0]));
                got.longest += usize::from(lens.contains(&reach));
                got.whole += usize::from(lens.iter().any(|&l| at + l == f.text.len()));
            }
        }
    }

    /// A deterministic stream of numbers (xorshift64), so a failing case replays.
    pub(super) struct Rng(pub(super) u64);

    impl Rng {
        pub(super) fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % u64::try_from(n).expect("a count")).expect("below n")
        }

        pub(super) fn text(&mut self, from: &[&str], pieces: usize) -> String {
            (0..pieces).map(|_| from[self.below(from.len())]).collect()
        }
    }

    /// The characters of the fuzz's pieces: ASCII that a joined spelling
    /// splits at many places, a two-byte character (whose byte ids decode to
    /// the replacement character), and a newline.
    const LETTERS: [&str; 9] = ["a", "b", "=", "s", "h", " ", "é", ">", "\n"];

    /// A random vocabulary of pieces over [`LETTERS`], with repeats, one tag
    /// that is special and one stop, and two pieces longer than the mock's
    /// special tokens, so the longest piece is a text a forced text can hold.
    fn fuzz_pieces(rng: &mut Rng) -> &'static [&'static str] {
        let mut pieces: Vec<String> = (0..60 + rng.below(60))
            .map(|_| {
                let n = 1 + rng.below(6);
                rng.text(&LETTERS, n)
            })
            .collect();
        pieces.extend((0..2).map(|_| {
            let n = 32 + rng.below(8);
            rng.text(&LETTERS[..5], n)
        }));
        pieces.extend([CALL_OPEN.to_owned(), STOP_PIECE.to_owned()]);
        let pieces: Vec<&'static str> = pieces
            .into_iter()
            .map(|p| &*Box::leak(p.into_boxed_str()))
            .collect();
        Box::leak(pieces.into_boxed_slice())
    }

    /// The ids a forced text's lookup takes are the ids its scan takes: on the
    /// constrain tests' vocabularies, and on random vocabularies with random
    /// names in forks, where each option holds rests near its parting points,
    /// and in plain forced texts, with rests near random points. Mutant: a
    /// lookup that leaves out one rest of the step, stops one byte short of the
    /// reach, leaves out the text's end or leaves its ids unsorted, differs from
    /// the scan.
    #[test]
    fn a_forced_texts_spellings_are_the_ids_the_scan_takes() {
        let mut got = Reached::default();
        let mut vocabs: Vec<Arc<dyn Tokenizer>> = vec![
            Arc::new(MockTokenizer),
            spelled_tools().0,
            Arc::new(Pieces(Arc::new(PieceTok(&[STOP_PIECE])))),
        ];
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        vocabs.extend((0..8).map(|_| {
            let pieces = fuzz_pieces(&mut rng);
            Arc::new(Pieces(Arc::new(PieceTok(pieces)))) as Arc<dyn Tokenizer>
        }));
        for tok in &vocabs {
            let (walk, vocab) = walk_over(tok);
            let env = Env::new(&**tok, &vocab);
            let reach = vocab.longest_piece();
            // What the vocabulary spells as text: the texts below hold its pieces.
            let pool: Vec<&str> = (0..vocab.n_vocab())
                .map(|i| u32::try_from(i).expect("an id"))
                .filter(|&id| vocab.is_text(id))
                .map(|id| vocab.piece(id))
                .filter(|p| !p.contains(char::REPLACEMENT_CHARACTER))
                .collect();
            // A fork of tools' names (`<function=` and a name apart, as
            // Cascade-3's vocabulary joins them), and forks of random names.
            let mut names: Vec<Vec<String>> = vec![vec!["shell".to_owned(), "read".to_owned()]];
            names.extend((0..12).map(|_| {
                (0..2 + rng.below(5))
                    .map(|_| {
                        let n = 1 + rng.below(3);
                        rng.text(&pool, n)
                    })
                    .collect()
            }));
            for options in names {
                let alts: Vec<Vec<Part>> = options
                    .iter()
                    .map(|n| vec![Part::Text(n.clone())])
                    .collect();
                let Ok(Step::Fork { progs, .. }) = fork(&Part::Any(alts), "<function=", ">", &env)
                else {
                    continue;
                };
                for p in &progs {
                    if let Some(Step::Forced(f)) = p.steps.first() {
                        same_as_scan(&walk, f, &mut got);
                    }
                }
            }
            // Forced texts, a special tag among their pieces, with rests near
            // random points, and texts that hold a longest piece after a
            // prefix, with rests near where it starts.
            let longest: Vec<&str> = pool
                .iter()
                .copied()
                .filter(|p| p.len() == reach)
                .take(2)
                .collect();
            let mut spoken = pool.clone();
            spoken.push(CALL_OPEN);
            let mut texts: Vec<(String, Vec<usize>)> = (0..20)
                .map(|_| {
                    let n = 1 + rng.below(8);
                    let text = rng.text(&spoken, n);
                    let points = (0..rng.below(3))
                        .map(|_| rng.below(text.len() + reach))
                        .collect();
                    (text, points)
                })
                .collect();
            for piece in longest {
                let n = rng.below(4);
                let prefix = rng.text(&pool, n);
                let n = rng.below(4);
                let suffix = rng.text(&pool, n);
                texts.push((format!("{prefix}{piece}{suffix}"), vec![prefix.len()]));
            }
            for (text, points) in texts {
                if let Ok(mut f) = forced(&text, true, &env)
                    && rests_near(&mut f, &points, &env).is_ok()
                {
                    same_as_scan(&walk, &f, &mut got);
                }
            }
        }
        assert!(
            got.found > 5000 && got.apart > 500 && got.longest > 10 && got.whole > 500,
            "the cases reach the lookup's branches: {} cases, {} with an id, {} with ids ending apart, \
             {} with a longest-piece id, {} ending the text",
            got.cases,
            got.found,
            got.apart,
            got.longest,
            got.whole
        );
    }

    /// An id's bytes find the id in the index, in ascending order beside the ids
    /// that write the same, each half of a character by its own byte though all of
    /// them decode to the replacement character; bytes no id writes, or none, find
    /// nothing.
    #[test]
    fn the_vocabulary_finds_ids_by_their_bytes() {
        let tok = MockTokenizer;
        let vocab = Vocab::read(&tok);
        let mut spelled = 0;
        for id in (0..vocab.n_vocab()).map(|i| u32::try_from(i).expect("an id")) {
            let bytes = vocab.bytes(id);
            let ids = vocab.writing(bytes);
            assert_eq!(
                ids.is_empty(),
                bytes.is_empty(),
                "an id that writes any byte is found by them: id {id} {bytes:?}"
            );
            assert!(
                ids.windows(2).all(|w| w[0] < w[1]) && ids.iter().all(|&i| vocab.bytes(i) == bytes),
                "the ids of some bytes ascend and write them: {bytes:?} {ids:?}"
            );
            spelled += usize::from(ids.first() == Some(&id));
        }
        for b in 0x80..=u8::MAX {
            let ids = vocab.writing(&[b]);
            assert_eq!(ids.len(), 1, "half a character is found by its own byte");
            assert_eq!(vocab.piece(ids[0]), "\u{FFFD}");
        }
        assert!(vocab.writing(b"zz").is_empty(), "no id writes `zz`");
        assert!(
            spelled > 0,
            "the loop reached an id that is first of its text"
        );
    }

    /// A watched choice's decision reads its logits from the evidence row while the pick
    /// follows the steered one: a row a script filter changed (-inf at the first option's
    /// first id) moves the pick to the other option and leaves both scores the model's own.
    #[test]
    fn a_decision_reads_the_evidence_row_and_the_pick_follows_the_steered_one() {
        let tok = MockTokenizer;
        let vocab = Arc::new(Vocab::read(&tok));
        let parts = super::super::schema::value(
            &json!({"enum": ["ab", "cd"]}),
            Style::Json,
            "schema",
            Fit::Exact,
        )
        .unwrap();
        let prog = compile(&parts, &Env::new(&tok, &vocab)).unwrap();
        let watch = Watch::default();
        let c = Constraint::new(prog, Vec::new(), Vec::new(), Arc::clone(&vocab)).watched(&watch);
        let mut walk = Walk::new(&c, false);
        let id = |b: u8| u32::try_from(SPECIALS.len()).unwrap() + u32::from(b);
        walk.choose(&[]).expect("the opening quote is forced");

        let mut evidence = vec![-8.0f32; SPECIALS.len() + 256];
        evidence[id(b'a') as usize] = 2.0;
        evidence[id(b'c') as usize] = 0.5;
        let mut steered = evidence.clone();
        steered[id(b'a') as usize] = f32::NEG_INFINITY;
        let picked = walk
            .choose_by(&steered, &evidence, &mut Draw::Greedy)
            .unwrap();
        assert_eq!(picked, id(b'c'), "the pick follows the steered row");

        let seen = watch.take();
        assert_eq!(seen.len(), 1, "one decision");
        assert_eq!(seen[0].picked, id(b'c'));
        let logits: Vec<(u32, f32)> = seen[0].kids.iter().map(|k| (k.id, k.logit)).collect();
        assert_eq!(
            logits,
            [(id(b'a'), 2.0), (id(b'c'), 0.5)],
            "the scores are the evidence row's"
        );
    }

    /// A choice's decision carries the options' texts and the property they are the value of
    /// (the key before them in the program's text), and its row's log-sum-exp when the watch
    /// asks for it: `a` and `c` at 2.0 and 0.5 among 262 ids, the rest at -8.
    #[test]
    fn a_decision_names_its_options_and_carries_the_rows_mass() {
        let tok = MockTokenizer;
        let vocab = Arc::new(Vocab::read(&tok));
        let schema = json!({"type": "object", "properties": {
            "label": {"type": "string", "enum": ["ab", "cd"]},
        }, "required": ["label"]});
        let parts =
            super::super::schema::value(&schema, Style::Json, "schema", Fit::Exact).unwrap();
        let prog = compile(&parts, &Env::new(&tok, &vocab)).unwrap();
        let id = |b: u8| u32::try_from(SPECIALS.len()).unwrap() + u32::from(b);
        let mut evidence = vec![-8.0f32; SPECIALS.len() + 256];
        evidence[id(b'a') as usize] = 2.0;
        evidence[id(b'c') as usize] = 0.5;
        for (watch, mass) in [(Watch::default(), false), (Watch::with_mass(), true)] {
            let c = Constraint::new(
                compile(&parts, &Env::new(&tok, &vocab)).unwrap(),
                Vec::new(),
                Vec::new(),
                Arc::clone(&vocab),
            )
            .watched(&watch);
            let mut walk = Walk::new(&c, false);
            while walk.fixed_next() {
                walk.choose(&[]).unwrap();
            }
            walk.choose_by(&evidence, &evidence, &mut Draw::Greedy)
                .unwrap();
            let seen = watch.take();
            assert_eq!(seen.len(), 1);
            assert_eq!(&*seen[0].labels, ["ab", "cd"]);
            assert_eq!(seen[0].field.as_deref(), Some("/label"));
            assert!(
                !seen[0].exact && !seen[0].tool,
                "ab and cd are two tokens each, and no tool"
            );
            assert_eq!(seen[0].lse.is_some(), mass);
            if let Some(lse) = seen[0].lse {
                let z: f64 = evidence.iter().map(|&x| f64::from(x).exp()).sum();
                assert!(
                    (f64::from(lse) - z.ln()).abs() < 1e-6,
                    "{lse} vs {}",
                    z.ln()
                );
            }
        }
        drop(prog);
    }

    /// The program's check of one-pick choices: options that share a leading run and part where
    /// each child leads to one option are told apart (`refund_part`, `refund_full`), and options
    /// that begin with the same id and part after it are not, the two named.
    #[test]
    fn a_choice_is_told_apart_by_one_pick_or_two_options_are_named() {
        let tok = MockTokenizer;
        let vocab = Arc::new(Vocab::read(&tok));
        let checked = |options: &[&str], key: &str| {
            let schema = json!({"type": "object", "properties": {
                key: {"type": "string", "enum": options},
            }, "required": [key]});
            let parts =
                super::super::schema::value(&schema, Style::Json, "schema", Fit::Exact).unwrap();
            let prog = compile(&parts, &Env::new(&tok, &vocab)).unwrap();
            Constraint::new(prog, Vec::new(), Vec::new(), Arc::clone(&vocab)).checked_picks()
        };
        assert_eq!(checked(&["billing", "technical", "other"], "q"), Ok(1));
        // An option is named as a person reads it: its JSON escapes undone.
        let Err(PickError::Chain(why)) = checked(&["a\"x", "a\"y", "b"], "q") else {
            panic!("a\"x and a\"y begin alike and part after the first token");
        };
        assert!(why.contains(r#""a\"x" and "a\"y""#), "{why}");
        assert_eq!(checked(&["refund_part", "refund_full"], "q"), Ok(1));
        assert_eq!(checked(&["only"], "q"), Ok(0), "one option is no decision");
        let Err(PickError::Chain(why)) = checked(&["d", "ab", "ac"], "dept") else {
            panic!("ab and ac start alike");
        };
        assert!(
            why.contains("\"ab\" and \"ac\"") && why.contains("\"dept\""),
            "{why}"
        );
    }

    /// The key a text names, in each spelling the program writes: a JSON member (`"key": `, led
    /// by `, ` where it is not the first), Qwen's parameter, GLM's argument key, a DSML and an
    /// ATEM parameter; not text that names none.
    #[test]
    fn a_key_is_read_off_the_text_that_names_it() {
        for (text, want) in [
            ("\"label\": ", Some("label")),
            (", \"urgency\": ", Some("urgency")),
            ("\"na\\\"me\": ", Some("na\"me")),
            ("\"\": ", None),
            ("{", None),
            ("\"", None),
            ("\", \"arguments\": ", None),
        ] {
            assert_eq!(member_key(text).as_deref(), want, "{text:?}");
        }
        for (text, want) in [
            (
                "<tool_call>\n<function=f>\n<parameter=unit>\n",
                Some("unit"),
            ),
            (
                "<tool_call>f<arg_key>unit</arg_key><arg_value>",
                Some("unit"),
            ),
            (
                "<｜DSML｜parameter name=\"unit\" string=\"true\">",
                Some("unit"),
            ),
            ("<atem:parameter name=\"unit\">", Some("unit")),
            ("[", None),
            ("[\"", None),
            ("{\"\": \"", None),
            ("\", \"arguments\": ", None),
            ("", None),
        ] {
            assert_eq!(markup_key(text).as_deref(), want, "{text:?}");
        }
    }

    /// `log_sum_exp` is the f64 reference's on a row of every kind of value (a quarter million
    /// terms, minus infinity among them), NaN where the row holds a NaN, no finite value or no
    /// value, and `ln n` for `n` equal zeros.
    #[test]
    fn the_row_mass_arithmetic_is_the_references() {
        let row: Vec<f32> = (0..250_001u32)
            .map(|i| match i % 7 {
                0 => -8.0,
                1 => (i % 1000) as f32 * 0.01 - 5.0,
                2 => f32::NEG_INFINITY,
                3 => 12.5,
                _ => -((i % 311) as f32) * 0.3,
            })
            .collect();
        let want = row.iter().map(|&x| f64::from(x).exp()).sum::<f64>().ln();
        let got = f64::from(log_sum_exp(&row));
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        let mut nan = row;
        nan[4242] = f32::NAN;
        assert!(log_sum_exp(&nan).is_nan());
        assert!(log_sum_exp(&[f32::NEG_INFINITY; 4]).is_nan());
        assert!(log_sum_exp(&[]).is_nan());
        assert!((log_sum_exp(&[0.0; 5]) - 5f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn taking_a_forced_token_preserves_the_heads_buffers() {
        let tok = MockTokenizer;
        let vocab = Arc::new(Vocab::read(&tok));
        let prog = compile(&[Part::Text("a".repeat(16384))], &Env::new(&tok, &vocab)).unwrap();
        let c = Constraint::new(prog, Vec::new(), Vec::new(), vocab);
        let mut walk = Walk::new(&c, false);
        walk.settle();
        let forced = Arc::clone(&walk.heads[0].forced.of.ids);
        let frames = walk.heads[0].frames.as_ptr();
        walk.choose(&[]).unwrap();
        assert_eq!(walk.heads[0].forced.len(), 16383);
        assert!(
            Arc::ptr_eq(&walk.heads[0].forced.of.ids, &forced),
            "share the remaining ids"
        );
        assert_eq!(walk.heads[0].frames.as_ptr(), frames, "move the frames");
    }

    #[test]
    fn exp_sum_matches_unskipped_and_propagates_nan() {
        // Place skipped terms before the max and include a `-35.0` offset
        // term (exp(-35) ≈ 6.3e-16 > f64 half-ULP) so moving the threshold up
        // to -30 would change the sum.
        let mut row = vec![-80.0f32; 5000];
        row.push(-25.0); // l - max = -35.0
        row.push(10.0); // max
        row.push(9.5);
        row.push(-44.9);
        row.push(-45.0);
        row.push(f32::NEG_INFINITY);
        let max = 10.0f32;
        let exact: f64 = row.iter().map(|&l| f64::from((l - max).exp())).sum();
        let got = exp_sum(&row, max);
        assert!(
            (got - exact).abs() <= 1e-15,
            "got {got:e} vs exact {exact:e}"
        );
        // Verify the -35.0 term is NOT skipped (would drop ~6.3e-16).
        let base_only: f64 = f64::from(0.0f32.exp()) + f64::from((-0.5f32).exp());
        assert!(
            got > base_only,
            "term at l - max = -35.0 must contribute to exp_sum"
        );
        let mut with_nan = row;
        with_nan[1234] = f32::NAN;
        assert!(
            exp_sum(&with_nan, max).is_nan(),
            "exp_sum must propagate NaN"
        );
    }
}

#[cfg(test)]
mod follow_ups;
#[cfg(test)]
mod listed;
#[cfg(test)]
mod spelt;
#[cfg(test)]
mod widths;
