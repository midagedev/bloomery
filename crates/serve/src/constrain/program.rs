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
//! id ([`sampling::argmax_in`]): the engine's argmax rule over the allowed set.
//! The walk reads no row at an id every head fixes alike: a forced id, or the
//! only child of a choice's node ([`Walk::fixed_next`]).
//!
//! A watched program ([`Opener`], a `tool_choice: auto` request) stands in
//! free text before and between its runs: every id allowed, the pick plain
//! greedy or the request's sampler over the whole row, and the ids taken,
//! by a pick or by the engine's pass, watched for the chat format's call
//! opener ([`Walk::saw`]) — the one special token the vocabulary holds for
//! it, or its characters in the text of ordinary ones, across pieces, the
//! text after it in the same piece the program's first. Where the model
//! writes it, the program a forced call compiles runs to the call's close
//! and the walk returns to free text.

use std::cell::Cell;
use std::sync::{Arc, Mutex};

use super::Refusal;
use super::jsonstr::{Join, JsonStr};
use super::raw::{Ends, RawTags, Run};
use super::vocab::Vocab;
use crate::api::relock;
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
    /// The rule of the program's grammar at this index ([`json_object`]).
    Rule(usize),
    /// After an item of a grammar's array or object: `close`, or `more` (the
    /// next item) and back to this part.
    Rep { close: Vec<Part>, more: Vec<Part> },
    /// A run of parts the program holds once and stands wherever it is
    /// repeated: the object rule's alternatives repeat a property's parts,
    /// and a schema's build costs its size, not its alternatives' product.
    Run(std::sync::Arc<[Part]>),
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
    steps: Vec<Step>,
}

#[derive(Debug)]
enum Step {
    Forced(Forced),
    Pick(Trie),
    Free(FreeStep),
    Num {
        integer: bool,
    },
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

#[derive(Debug)]
struct Forced {
    ids: Vec<u32>,
    text: String,
    /// The first special token's byte offset and id: an end piece cannot
    /// consume its text as ordinary tokens.
    first_special: Option<(usize, u32)>,
    /// For each token-reachable character boundary inside the text, by byte
    /// offset ascending, the ids after it. No end token reaches beyond the
    /// longest vocabulary piece. A fork's option also holds the boundaries
    /// within the longest piece of where it parts from the other options
    /// ([`parted`]). Empty for a text no end token reaches.
    rests: Vec<(usize, Vec<u32>)>,
}

impl Forced {
    fn rest(&self, at: usize) -> Option<&[u32]> {
        let p = self.rests.binary_search_by_key(&at, |r| r.0).ok()?;
        Some(&self.rests[p].1)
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
}

/// The bytes of text one request's program may tokenise. An `anyOf` repeats
/// the text on each side of it in every option, and the text after a string
/// or a number is tokenised again from each boundary an end token can reach,
/// so this, not the request's size, bounds the compile's work and its ids.
const COMPILE_BYTES: usize = 1 << 24;

/// What [`compile`] tokenises with, and the bytes it has left to tokenise.
pub(crate) struct Env<'a> {
    pub tok: &'a dyn Tokenizer,
    pub vocab: &'a Vocab,
    bytes_left: Cell<usize>,
}

impl<'a> Env<'a> {
    pub(crate) fn new(tok: &'a dyn Tokenizer, vocab: &'a Vocab) -> Self {
        Self {
            tok,
            vocab,
            bytes_left: Cell::new(COMPILE_BYTES),
        }
    }

    /// The ids of `text`, its bytes charged to the compile's budget.
    fn encode(&self, text: &str) -> Result<Vec<u32>, Refusal> {
        let Some(left) = self.bytes_left.get().checked_sub(text.len()) else {
            return Err(outside(format!(
                "the schema's fixed text is too long: its program tokenises more than \
                 {COMPILE_BYTES} bytes (an anyOf repeats the text on each side of it in every \
                 option)"
            )));
        };
        self.bytes_left.set(left);
        Ok(self.tok.encode(text))
    }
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

/// `parts` as a program of ids.
pub(crate) fn compile(parts: &[Part], env: &Env<'_>) -> Result<Program, Refusal> {
    compile_in(parts, env, false)
}

/// `parts` as a program; `reached` says whether an end token can reach its
/// first step (an option of a fork, what follows a string or a number, or a
/// watched call's program, which the text after its opener enters).
pub(super) fn compile_in(parts: &[Part], env: &Env<'_>, reached: bool) -> Result<Program, Refusal> {
    // Each choice's pointer, by the choice's place among the choices (merging
    // texts moves no choice).
    let mut pointers = pointers(parts).into_iter();
    let parts = merged(parts);
    let mut steps = Vec::new();
    let mut reach = reached;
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
            Part::Text(t) if matches!(parts.get(i), Some(Part::Any(_) | Part::List { .. })) => {
                pre = t[std::mem::take(&mut cut)..].to_owned();
            }
            Part::Text(t) => {
                let mut t = &t[std::mem::take(&mut cut)..];
                if raw_next(&parts, i) {
                    let (head, l) = heal(t, env)?;
                    t = head;
                    lead = l;
                }
                if !t.is_empty() {
                    steps.push(Step::Forced(forced(t, reach, env)?));
                    reach = false;
                }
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
                steps.push(Step::Pick(t));
                reach = false;
            }
            Part::Free { max, style } => {
                let (step, close) = free_step(*max, *style, parts.get(i), lead.take(), env)?;
                steps.push(Step::Free(step));
                cut = close;
                reach = true;
            }
            Part::Num { integer } => {
                steps.push(Step::Num { integer: *integer });
                reach = true;
            }
            Part::Rule(r) => {
                steps.push(Step::Rule(*r));
                reach = true;
            }
            Part::Rep { close, more } => {
                steps.push(Step::Rep {
                    close: Arc::new(compile_in(close, env, true)?),
                    more: Arc::new(compile_in(more, env, true)?),
                });
                reach = true;
            }
            Part::Run(parts) => {
                steps.push(Step::Sub(Arc::new(compile_in(parts, env, reach)?)));
                reach = true;
            }
            Part::Any(_) | Part::List { .. } => {
                let mut post = match parts.get(i) {
                    Some(Part::Text(t)) => {
                        i += 1;
                        t.as_str()
                    }
                    _ => "",
                };
                if raw_next(&parts, i) {
                    let (head, l) = heal(post, env)?;
                    post = head;
                    lead = l;
                }
                steps.push(fork(part, &std::mem::take(&mut pre), post, env)?);
                reach = true;
            }
        }
    }
    Ok(Program { steps })
}

/// Whether the part at `i` is a raw value.
fn raw_next(parts: &[Part], i: usize) -> bool {
    matches!(
        parts.get(i),
        Some(Part::Free {
            style: Style::Raw(_),
            ..
        })
    )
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

/// A forced text's step; `reached` adds the rest after each character
/// boundary an end token can reach inside it, bounded by the longest piece.
fn forced(text: &str, reached: bool, env: &Env<'_>) -> Result<Forced, Refusal> {
    let ids = env.encode(text)?;
    no_stop(&ids, text, env)?;
    let first_special = ids
        .iter()
        .position(|&id| env.tok.is_special(id))
        .map(|i| (env.tok.decode(&ids[..i]).len(), ids[i]));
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
            rests.push((at, rest));
        }
    }
    Ok(Forced {
        ids,
        text: text.to_owned(),
        first_special,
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
            added.push((at, rest));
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
/// it ([`Walk::split_rest`]).
fn parted(mut progs: Vec<Program>, env: &Env<'_>) -> Result<Vec<Arc<Program>>, Refusal> {
    let firsts: Vec<Option<&str>> = progs.iter().map(first_text).collect();
    let points = parting_points(&firsts);
    for (p, points) in progs.iter_mut().zip(&points) {
        if let Some(Step::Forced(f)) = p.steps.first_mut()
            && !points.is_empty()
        {
            rests_near(f, points, env)?;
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
        steps: vec![Step::Forced(forced(text, true, env)?)],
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
                let mut steps = vec![Step::Forced(forced(&text, true, env)?)];
                steps.extend(body.clone().map(Step::Sub));
                Ok(steps)
            };
            let rep = Step::Rep {
                close: text_program(&format!("{trail}]{post}"), env)?,
                more: Arc::new(Program {
                    steps: item_after(format!("{trail}, {lead}"))?,
                }),
            };
            let mut first = item_after(format!("{pre}[{lead}"))?;
            first.push(rep);
            let empty = Program {
                steps: vec![Step::Forced(forced(&format!("{pre}[]{post}"), true, env)?)],
            };
            Ok(Step::Fork {
                progs: parted(vec![empty, Program { steps: first }], env)?,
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
            return Ok((FreeStep { body, max }, held));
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
        },
        0,
    ))
}

/// Any JSON object of at least one member, its strings in `style`: the
/// program and the rules it reaches. An empty reply object answers no request,
/// and a model that would open a pretty-printed one (`{` and a newline) is
/// left `{}` or `{"` to pick from, so the empty one is the nested values'
/// alone. Its text is compact with one space after `:` and `,`, as a
/// schema's is. The rules are any JSON value after `": `, after `, ` and after
/// nothing, so the text before a value is tokenised with the value's first
/// characters (a space joins the quote, brace or word after it).
pub(crate) fn json_object(
    style: Style,
    env: &Env<'_>,
) -> Result<(Program, Vec<Arc<Program>>), Refusal> {
    const PRES: [&str; 3] = ["\": ", ", ", ""];
    let (colon, comma, bare) = (0, 1, 2);
    let text = |t: &str| Part::Text(t.to_owned());
    let free = Part::Free { max: None, style };
    let member = |open: &str| vec![text(open), free.clone(), Part::Rule(colon)];
    let mut first = member("{\"");
    first.push(Part::Rep {
        close: vec![text("}")],
        more: member(", \""),
    });
    let object = Part::Any(vec![vec![text("{}")], first.clone()]);
    let array = Part::Any(vec![
        vec![text("[]")],
        vec![
            text("["),
            Part::Rule(bare),
            Part::Rep {
                close: vec![text("]")],
                more: vec![Part::Rule(comma)],
            },
        ],
    ]);
    let rules = PRES
        .iter()
        .map(|pre| {
            let value = Part::Any(vec![
                vec![text(&format!("{pre}\"")), free.clone(), text("\"")],
                vec![text(pre), Part::Num { integer: false }],
                vec![text(pre), object.clone()],
                vec![text(pre), array.clone()],
                vec![text(&format!("{pre}true"))],
                vec![text(&format!("{pre}false"))],
                vec![text(&format!("{pre}null"))],
            ]);
            compile_in(&[value], env, true).map(Arc::new)
        })
        .collect::<Result<_, Refusal>>()?;
    Ok((compile(&first, env)?, rules))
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

/// The text that opens a call in a chat format's markup, and the program a
/// walk follows from it: what a `tool_choice: auto` request's free text is
/// watched for. `special` is the one id that writes `text` when the
/// vocabulary holds it as a special token: the opener is then markup only
/// where that id wrote it, as the format's own scan reads it, and ordinary
/// ids spelling the same characters stay free text. Without one, the opener
/// is watched for on the text of the ids taken, ending a piece of them.
pub(crate) struct Opener {
    pub text: &'static str,
    pub special: Option<u32>,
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
    pub(crate) fn waiting_for(opener: Opener, close: Vec<u32>, vocab: Arc<Vocab>) -> Constraint {
        Constraint {
            prog: Arc::clone(&opener.prog),
            rules: Vec::new().into(),
            close: close.into(),
            follows_reasoning: true,
            waiting_for_call: Some(Arc::new(opener)),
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
                Step::Rule(r) => {
                    tally.branch.get_or_insert(FREE_FORM);
                    self.check_picks(&self.rules[*r], seen, tally, within.or(Some(FREE_FORM)))?;
                }
                Step::Forced(_) | Step::Free(_) | Step::Num { .. } => {}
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
    fn pick(&mut self, row: &[f32], ids: impl Iterator<Item = u32>) -> Option<u32> {
        match self {
            Draw::Greedy => sampling::argmax_in(row, ids),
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
                for id in ids {
                    if let Some(&l) = row.get(id as usize) {
                        if first.is_none() {
                            first = Some(id);
                        }
                        masked[id as usize] = l;
                        if l.is_finite() {
                            any_finite = true;
                        }
                    }
                }
                if any_finite {
                    Some(sampler.sample(masked, history))
                } else {
                    first
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Frame {
    prog: Arc<Program>,
    at: usize,
}

impl Frame {
    fn of(prog: &Arc<Program>) -> Frame {
        Frame {
            prog: Arc::clone(prog),
            at: 0,
        }
    }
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
}

impl NumAt {
    fn next(self, c: u8, integer: bool) -> Option<NumAt> {
        use NumAt::{Dot, E, ESign, Exp, Frac, Int, Minus, Start, Zero};
        Some(match (self, c) {
            (Start, b'-') => Minus,
            (Start | Minus, b'0') => Zero,
            (Start | Minus, b'1'..=b'9') | (Int, b'0'..=b'9') => Int,
            (Zero | Int, b'.') if !integer => Dot,
            (Dot | Frac, b'0'..=b'9') => Frac,
            (Zero | Int | Frac, b'e' | b'E') if !integer => E,
            (E, b'+' | b'-') => ESign,
            (E | ESign | Exp, b'0'..=b'9') => Exp,
            _ => return None,
        })
    }

    /// Where the number stands after a token's text, `None` when the text
    /// is empty or leaves no number.
    fn after(self, text: &str, integer: bool) -> Option<NumAt> {
        if text.is_empty() {
            return None;
        }
        text.bytes().try_fold(self, |at, c| at.next(c, integer))
    }

    /// Whether the characters so far are a whole number.
    fn whole(self) -> bool {
        matches!(self, NumAt::Zero | NumAt::Int | NumAt::Frac | NumAt::Exp)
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

/// One position in the program the ids taken so far lead to.
#[derive(Clone, Debug)]
struct Head {
    frames: Vec<Frame>,
    ctx: Ctx,
    /// Forced ids not yet taken, the next one last.
    forced: Vec<u32>,
}

impl Head {
    fn settled(&self) -> bool {
        !self.forced.is_empty() || !matches!(self.ctx, Ctx::Idle)
    }

    /// The id this head alone allows and needs no row for.
    fn fixed(&self) -> Option<u32> {
        if let Some(&id) = self.forced.last() {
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
            forced: Vec::new(),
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
        }
    }

    fn same(&self, o: &Head) -> bool {
        self.mark() == o.mark()
            && self.forced == o.forced
            && self.frames.len() == o.frames.len()
            && self
                .frames
                .iter()
                .zip(&o.frames)
                .all(|(a, b)| a.at == b.at && Arc::ptr_eq(&a.prog, &b.prog))
    }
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

/// Adds `h` unless a head in the same place is there.
fn push_new(out: &mut Vec<Head>, h: Head) {
    if !out.iter().any(|o| o.same(&h)) {
        out.push(h);
    }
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
                        c.close.iter().rev().copied().collect()
                    } else {
                        Vec::new()
                    },
                }],
            },
            rules: Arc::clone(&c.rules),
            vocab: Arc::clone(&c.vocab),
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
            let mut out = Vec::with_capacity(self.heads.len());
            for h in std::mem::take(&mut self.heads) {
                self.settle_into(h, &mut out);
            }
            self.heads = out;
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
                forced: Vec::new(),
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
    /// `None` for any other step.
    fn enter(&self, h: &Head) -> Option<Vec<Head>> {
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
            Step::Rule(r) => vec![into(&self.rules[*r], false)],
            Step::Fork { progs, .. } => progs.iter().map(|a| into(a, false)).collect(),
            Step::Rep { close, more } => vec![into(close, false), into(more, true)],
            Step::Forced(_) | Step::Pick(_) | Step::Free(_) | Step::Num { .. } => return None,
        })
    }

    fn settle_into(&self, mut h: Head, out: &mut Vec<Head>) {
        loop {
            if h.settled() {
                push_new(out, h);
                return;
            }
            let Some(frame) = h.frames.last() else {
                h.ctx = Ctx::Done;
                push_new(out, h);
                return;
            };
            if frame.at >= frame.prog.steps.len() {
                h.frames.pop();
                continue;
            }
            if let Some(next) = self.enter(&h) {
                for k in next {
                    self.settle_into(k, out);
                }
                return;
            }
            let Some(frame) = h.frames.last_mut() else {
                return;
            };
            let step = frame.at;
            frame.at += 1;
            let prog = Arc::clone(&frame.prog);
            h.ctx = match &prog.steps[step] {
                Step::Forced(f) => {
                    h.forced = f.ids.iter().rev().copied().collect();
                    Ctx::Idle
                }
                Step::Pick(_) => Ctx::Trie {
                    prog,
                    step,
                    node: 0,
                },
                Step::Free(_) => Ctx::Free {
                    prog,
                    step,
                    chars: 0,
                    ends: None,
                    state: 0,
                    led: 0,
                },
                _ => Ctx::Num {
                    prog,
                    step,
                    at: NumAt::Start,
                    ends: None,
                },
            };
        }
    }

    /// The heads `h` (past a string or a number, nothing forced) leads to once
    /// it takes `text`, into `out`: through forced texts, forks and rules,
    /// ending inside a forced text with the rest of it forced. The ending
    /// `id` may reach a special token only when it is that token itself.
    fn eat(&self, mut h: Head, mut text: &str, id: u32, out: &mut Vec<Head>) {
        loop {
            if text.is_empty() {
                push_new(out, h);
                return;
            }
            let Some(frame) = h.frames.last() else {
                return;
            };
            if frame.at >= frame.prog.steps.len() {
                h.frames.pop();
                continue;
            }
            if let Some(next) = self.enter(&h) {
                for k in next {
                    self.eat(k, text, id, out);
                }
                return;
            }
            let Some(frame) = h.frames.last_mut() else {
                return;
            };
            let prog = Arc::clone(&frame.prog);
            let Step::Forced(f) = &prog.steps[frame.at] else {
                return;
            };
            if f.first_special
                .is_some_and(|(at, tag)| at < text.len() && (at != 0 || id != tag))
            {
                return;
            }
            frame.at += 1;
            if let Some(rest) = text.strip_prefix(f.text.as_str()) {
                text = rest;
            } else {
                if f.text.starts_with(text)
                    && let Some(rest) = f.rest(text.len())
                {
                    h.forced = rest.iter().rev().copied().collect();
                    push_new(out, h);
                }
                return;
            }
        }
    }

    /// Marks the first byte of each forced text `h` (past a string or a
    /// number) can go on with.
    fn firsts(&self, mut h: Head, marks: &mut [bool; 256]) {
        loop {
            let Some(frame) = h.frames.last() else {
                return;
            };
            if frame.at >= frame.prog.steps.len() {
                h.frames.pop();
                continue;
            }
            if let Some(next) = self.enter(&h) {
                for k in next {
                    self.firsts(k, marks);
                }
                return;
            }
            if let Step::Forced(f) = &frame.prog.steps[frame.at]
                && let Some(&b) = f.text.as_bytes().first()
            {
                marks[usize::from(b)] = true;
            }
            return;
        }
    }

    /// The ids that end a string or a number whose head is `h`, ascending:
    /// those whose text the text that can follow takes.
    fn ends_of(&self, h: &Head) -> Arc<[u32]> {
        let after = h.after();
        let mut marks = [false; 256];
        self.firsts(after.clone(), &mut marks);
        let mut ids = Vec::new();
        let mut out = Vec::new();
        for b in (0..=u8::MAX).filter(|&b| marks[usize::from(b)]) {
            for &id in self.vocab.starting_with(b) {
                if self.stops().contains(&id) {
                    continue;
                }
                out.clear();
                self.eat(after.clone(), self.vocab.piece(id), id, &mut out);
                if !out.is_empty() {
                    ids.push(id);
                }
            }
        }
        ids.sort_unstable();
        ids.into()
    }

    /// Reads the end ids of each string, and of each whole number, that a
    /// pick may end.
    fn prime(&mut self) {
        for i in 0..self.heads.len() {
            let h = &self.heads[i];
            let wants = h.forced.is_empty()
                && match &h.ctx {
                    Ctx::Free { ends, .. } => ends.is_none(),
                    Ctx::Num { ends, at, .. } => ends.is_none() && at.whole(),
                    _ => false,
                };
            if !wants {
                continue;
            }
            let read = match &h.ctx {
                Ctx::Free {
                    prog, step, state, ..
                } => match &free_of(prog, *step).body {
                    Body::Raw { tags, .. } => self.raw_ends(h, tags, *state),
                    Body::Json(_) => self.ends_of(h),
                },
                _ => self.ends_of(h),
            };
            if let Ctx::Free { ends, .. } | Ctx::Num { ends, .. } = &mut self.heads[i].ctx {
                *ends = Some(read);
            }
        }
    }

    /// The ids that complete a raw value's close at `state` and whose text
    /// after the close the text after the value takes, ascending.
    fn raw_ends(&self, h: &Head, tags: &RawTags, state: usize) -> Arc<[u32]> {
        let after = h.after();
        let mut out = Vec::new();
        let mut ids: Vec<u32> = tags
            .tokens(state, &self.vocab)
            .1
            .iter()
            .filter(|&&(id, at)| {
                out.clear();
                self.eat(after.clone(), &self.vocab.piece(id)[at..], id, &mut out);
                !out.is_empty()
            })
            .map(|&(id, _)| id)
            .collect();
        ids.sort_unstable();
        ids.into()
    }

    /// The heads `h`, inside the raw value of `f`, leads to once it takes
    /// `text`, the text of `id` past the lead, into `out`: the value goes on,
    /// or it ends where `text` completes its close and the rest of `text` is
    /// the text after it's. Its characters must fit the value's limit.
    fn raw_into(&self, mut h: Head, f: &FreeStep, text: &str, id: u32, out: &mut Vec<Head>) {
        let Ctx::Free {
            prog,
            step,
            chars,
            ends,
            state,
            ..
        } = std::mem::replace(&mut h.ctx, Ctx::Idle)
        else {
            return;
        };
        let Body::Raw { tags, lead } = &f.body else {
            return;
        };
        let held = chars + tags.pending(state);
        let fits = |n: usize| f.max.is_none_or(|m| n <= m);
        match tags.run(state, text) {
            Run::Value(next) => {
                let chars = held + text.chars().count() - tags.pending(next);
                if fits(chars.saturating_add(tags.need(next))) {
                    h.ctx = Ctx::Free {
                        prog,
                        step,
                        chars,
                        ends: ends.filter(|_| next == state),
                        state: next,
                        led: lead.as_deref().map_or(0, str::len),
                    };
                    push_new(out, h);
                }
            }
            Run::Close(at) => {
                let value = held + text[..at].chars().count() - tags.close().chars().count();
                if fits(value) {
                    self.eat(h.after(), &text[at..], id, out);
                }
            }
            Run::Refused => {}
        }
    }

    /// The ids a raw value whose lead `rest` is still to be written allows:
    /// a piece of the lead, or a token that writes the rest of it and goes
    /// on into the value.
    fn leading(&self, h: &Head, f: &FreeStep, rest: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.vocab
            .starting_with(rest.as_bytes()[0])
            .iter()
            .copied()
            .filter(|&id| {
                let piece = self.vocab.piece(id);
                if !self.vocab.is_text(id) {
                    return false;
                }
                match piece.strip_prefix(rest) {
                    Some(text) => {
                        out.clear();
                        self.raw_into(h.clone(), f, text, id, &mut out);
                        !out.is_empty()
                    }
                    None => rest.starts_with(piece),
                }
            })
            .collect()
    }

    /// The ids `h` allows, of a row of `n`.
    fn allowed<'a>(&'a self, h: &'a Head, n: usize) -> Box<dyn Iterator<Item = u32> + 'a> {
        if let Some(&id) = h.forced.last() {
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
                        let closes = body.closes(state);
                        Box::new(value.chain(ends(e).filter(move |_| closes)))
                    }
                    Body::Raw { tags, lead } => {
                        if let Some(rest) = lead.as_deref().map(|l| &l[*led..])
                            && !rest.is_empty()
                        {
                            return Box::new(self.leading(h, f, rest).into_iter());
                        }
                        let ok = tags.tokens(*state, &self.vocab).0;
                        let exit = tags.exit(*state).map(|x| x.0);
                        // Under a limit, each token is held to it: its
                        // characters depend on the tag it leaves pending.
                        let fits = move |id: u32| {
                            f.max.is_none() || {
                                let mut out = Vec::new();
                                self.raw_into(h.clone(), f, self.vocab.piece(id), id, &mut out);
                                !out.is_empty()
                            }
                        };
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
                let Step::Num { integer } = prog.steps[*step] else {
                    return Box::new(std::iter::empty());
                };
                let at = *at;
                let more = self
                    .vocab
                    .numeric()
                    .iter()
                    .copied()
                    .filter(move |&id| at.after(self.vocab.piece(id), integer).is_some());
                Box::new(more.chain(ends(e).filter(move |_| at.whole())))
            }
            Ctx::Idle => Box::new(std::iter::empty()),
        }
    }

    /// The heads `h` leads to once it takes `id`, into `out`.
    fn take_into(&self, mut h: Head, id: u32, out: &mut Vec<Head>) {
        if let Some(&f) = h.forced.last() {
            if f == id {
                h.forced.pop();
                push_new(out, h);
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
                h.forced.clear();
                h.ctx = Ctx::Free {
                    prog,
                    step: at,
                    chars,
                    ends: None,
                    state,
                    led: 0,
                };
                push_new(out, h);
                return;
            }
            // A token that spells another prefix of the forced text.
            let rest: Option<Vec<u32>> = self
                .split_rest(&h, id)
                .map(|rest| rest.iter().rev().copied().collect());
            if let Some(rest) = rest {
                h.forced = rest;
                push_new(out, h);
            }
            return;
        }
        let ends =
            |e: &Option<Arc<[u32]>>| e.as_ref().is_some_and(|e| e.binary_search(&id).is_ok());
        match std::mem::replace(&mut h.ctx, Ctx::Idle) {
            Ctx::Done => {
                if self.stops().contains(&id) {
                    h.ctx = Ctx::Done;
                    push_new(out, h);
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
                push_new(out, h);
            }
            Ctx::Free {
                prog,
                step,
                chars,
                ends: e,
                state,
                led,
            } => {
                let f = free_of(&prog, step);
                match &f.body {
                    Body::Json(body) => {
                        if body.closes(state) && ends(&e) {
                            self.eat(h, self.vocab.piece(id), id, out);
                        } else if let Some(to) = body.take(state, id, f.room(chars), &self.vocab) {
                            h.ctx = Ctx::Free {
                                prog: Arc::clone(&prog),
                                step,
                                chars: chars + body.len_of(id),
                                ends: e,
                                state: to,
                                led,
                            };
                            push_new(out, h);
                        }
                    }
                    Body::Raw { tags, lead } => {
                        if let Some((exit, rest)) = tags.exit(state)
                            && *exit == id
                            && lead.as_deref().is_none_or(|l| led == l.len())
                        {
                            let mut k = h.after();
                            k.forced = rest.iter().rev().copied().collect();
                            push_new(out, k);
                            return;
                        }
                        if !self.vocab.is_text(id) {
                            return;
                        }
                        let piece = self.vocab.piece(id);
                        let rest = lead.as_deref().map_or("", |l| &l[led..]);
                        let text = if rest.is_empty() {
                            piece
                        } else if let Some(text) = piece.strip_prefix(rest) {
                            text
                        } else {
                            if rest.starts_with(piece) {
                                h.ctx = Ctx::Free {
                                    prog: Arc::clone(&prog),
                                    step,
                                    chars,
                                    ends: e,
                                    state,
                                    led: led + piece.len(),
                                };
                                push_new(out, h);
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
                let Step::Num { integer } = prog.steps[step] else {
                    return;
                };
                let piece = self.vocab.piece(id);
                if at.whole() && ends(&e) {
                    self.eat(h, piece, id, out);
                } else if let Some(at) = at.after(piece, integer) {
                    h.ctx = Ctx::Num {
                        prog,
                        step,
                        at,
                        ends: e,
                    };
                    push_new(out, h);
                }
            }
            Ctx::Idle => {}
        }
    }

    /// Whether the next id is the program's alone to give: one every head
    /// fixes alike, a forced id or the only child of a choice's node.
    /// [`Walk::choose`] reads no row for it.
    pub(crate) fn fixed_next(&mut self) -> bool {
        self.settle();
        self.fixed_id().is_some()
    }

    fn fixed_id(&self) -> Option<u32> {
        let (first, rest) = self.heads.split_first()?;
        let id = first.fixed()?;
        if self.heads.iter().any(|h| self.joining(h).is_some()) {
            return None;
        }
        rest.iter().all(|h| h.fixed() == Some(id)).then_some(id)
    }

    /// Where `h`'s last forced id ends the text before a JSON string: the
    /// string's step, its index, and the tokens that write that id and go on
    /// into the string ([`JsonStr::joins`]), when there are any. The pick
    /// there is the model's between the id and those tokens.
    fn joining<'h>(&self, h: &'h Head) -> Option<(&'h FreeStep, usize, Arc<[Join]>)> {
        let [last] = h.forced[..] else {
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
        let text = f.text.as_bytes();
        let mut at = text.len();
        // The ids are held next one last: the first is the text's end.
        for &id in &h.forced {
            let piece = self.vocab.piece(id).as_bytes();
            at = at.checked_sub(piece.len())?;
            if !text[at..].starts_with(piece) {
                return None;
            }
        }
        f.text.is_char_boundary(at).then_some((f, at))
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
    fn split_rest<'h>(&self, h: &'h Head, id: u32) -> Option<&'h [u32]> {
        let (f, at) = self.forced_text(h)?;
        self.split_at(f, at, h.forced.last().copied(), id)
    }

    /// [`Walk::split_rest`] for a head whose forced ids spell `f`'s text
    /// from byte `at` on, `next` the first of them.
    fn split_at<'f>(
        &self,
        f: &'f Forced,
        at: usize,
        next: Option<u32>,
        id: u32,
    ) -> Option<&'f [u32]> {
        if next == Some(id) || !self.vocab.is_text(id) {
            return None;
        }
        let piece = self.vocab.piece(id);
        let end = at + piece.len();
        if piece.contains(char::REPLACEMENT_CHARACTER)
            || !f.text.as_bytes()[at..].starts_with(piece.as_bytes())
            || f.first_special.is_some_and(|(special, _)| end > special)
        {
            return None;
        }
        if end == f.text.len() {
            return Some(&[]);
        }
        f.rest(end)
    }

    /// Every id `h` takes as another spelling of its forced text
    /// ([`Walk::split_rest`]), ascending.
    fn splits(&self, h: &Head) -> Vec<u32> {
        self.forced_text(h).map_or_else(Vec::new, |(f, at)| {
            self.spellings(f, at, h.forced.last().copied())
        })
    }

    /// The ids [`Walk::split_at`] takes for a head standing at byte `at` of
    /// `f`'s text, `next` its next forced id, ascending. A piece is no longer
    /// than the vocabulary's longest and the step holds a rest only at the
    /// boundaries an end token reaches, so the ends to try are the step's
    /// rests within that reach of `at` and the text's end, and each end's
    /// text is one lookup of the ids that spell it.
    fn spellings(&self, f: &Forced, at: usize, next: Option<u32>) -> Vec<u32> {
        let reach = self.vocab.longest_piece();
        let rests = &f.rests[f.rests.partition_point(|&(end, _)| end <= at)..];
        let ends = rests
            .iter()
            .map(|&(end, _)| end)
            .take_while(|&end| end - at <= reach);
        let last = (at < f.text.len() && f.text.len() - at <= reach).then_some(f.text.len());
        let mut ids: Vec<u32> = ends
            .chain(last)
            .flat_map(|end| self.vocab.with_text(&f.text[at..end]))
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
            .and_then(|h| h.forced.last().copied())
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

    /// The next id: the fixed one, or `draw`'s pick from `row` among the ids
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
            Some(id) => id,
            None => {
                self.prime();
                self.pick(row, evidence, draw)?
            }
        };
        if self.stops().contains(&id) && !self.heads.iter().any(Head::done) {
            return Err(self.stuck("a stop id occurs before the program is spent"));
        }
        let mut out = Vec::with_capacity(self.heads.len());
        for h in std::mem::take(&mut self.heads) {
            self.take_into(h, id, &mut out);
        }
        if out.is_empty() {
            return Err(self.stuck(&format!(
                "the drawn id {id} is not one the program allows here"
            )));
        }
        self.heads = out;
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
            None => self.read(text, &o),
        }
    }

    /// `text`, just taken in free text, read for the text opener `o`: where
    /// the free text holds it, the program opens and takes the text after it
    /// in the same piece, which the program must start with — any other is
    /// the named error, never text the call's program did not pick. The tail
    /// keeps only what a later piece could still finish an opener with.
    fn read(&mut self, text: &str, o: &Opener) -> Result<(), StepError> {
        self.tail.extend_from_slice(text.as_bytes());
        let Some(at) = self
            .tail
            .windows(o.text.len())
            .position(|w| w == o.text.as_bytes())
        else {
            let drop = self.tail.len().saturating_sub(o.text.len() - 1);
            self.tail.drain(..drop);
            return Ok(());
        };
        let rest = String::from_utf8(self.tail.split_off(at + o.text.len()))
            .expect("the bytes after an opener's whole characters are whole characters");
        self.open(o);
        if rest.is_empty() {
            return Ok(());
        }
        let mut out = Vec::new();
        for h in std::mem::take(&mut self.heads) {
            self.eat(h, &rest, u32::MAX, &mut out);
        }
        if out.is_empty() {
            return Err(self.stuck(&format!(
                "the text {rest:?} after the call opener is not the call program's"
            )));
        }
        self.heads = out;
        Ok(())
    }

    /// The call's program, started at its opener's end.
    fn open(&mut self, o: &Opener) {
        self.heads = vec![Head {
            frames: vec![Frame::of(&o.prog)],
            ctx: Ctx::Idle,
            forced: Vec::new(),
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
            return self.read(text, &o);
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
        let [h] = self.heads.as_slice() else {
            let id = draw.pick(row, self.heads.iter().flat_map(|h| self.allowed(h, n)));
            let id =
                id.ok_or_else(|| self.stuck("the row holds none of the ids the program allows"))?;
            if self
                .heads
                .iter()
                .any(|h| matches!(h.ctx, Ctx::Free { .. } | Ctx::Num { .. }))
            {
                self.picks.free += 1;
            } else {
                self.picks.decisions += 1;
            }
            return Ok(id);
        };
        let picked = draw.pick(row, self.allowed(h, n));
        if !h.forced.is_empty() {
            // The forced id before a string, a token that joins it and the
            // string's start ([`Walk::joining`]), or another spelling of the
            // forced text ([`Walk::split_rest`]).
            let id =
                picked.ok_or_else(|| self.stuck("the row holds none of a string's openers"))?;
            self.picks.free += 1;
            return Ok(id);
        }
        match &h.ctx {
            Ctx::Done => picked.ok_or_else(|| self.stuck("the row holds none of the stop ids")),
            Ctx::Trie { prog, step, node } => {
                let Step::Pick(t) = &prog.steps[*step] else {
                    return Err(self.stuck("a choice context stands on another step"));
                };
                let id =
                    picked.ok_or_else(|| self.stuck("the row holds none of the option ids"))?;
                let kids = &t.nodes[*node].kids;
                if let Some(w) = &self.watch {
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
                self.picks.decisions += 1;
                Ok(id)
            }
            Ctx::Free {
                prog, step, chars, ..
            } => {
                let room = free_of(prog, *step).room(*chars);
                let id = picked.ok_or_else(|| {
                    self.stuck(if room == 0 {
                        "a free string reached its length limit and no end token is allowed"
                    } else {
                        "the row holds no token a free string may take"
                    })
                })?;
                self.picks.free += 1;
                Ok(id)
            }
            Ctx::Num { .. } => {
                let id =
                    picked.ok_or_else(|| self.stuck("the row holds no token a number may take"))?;
                self.picks.free += 1;
                Ok(id)
            }
            Ctx::Idle => Err(self.stuck("the walk stands between steps")),
        }
    }
}

#[cfg(test)]
mod tests {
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
            let parts = super::super::schema::value(&schema, Style::Json, "schema").unwrap();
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
            let char_id = walk.vocab.with_text(&f.text[at..at + c.len_utf8()]).first();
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
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % u64::try_from(n).expect("a count")).expect("below n")
        }

        fn text(&mut self, from: &[&str], pieces: usize) -> String {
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

    /// An id's text finds the id in the index, in ascending order beside the
    /// ids that spell it alike (the byte ids of half a character all decode to
    /// the replacement character), and a text no id spells, or none, finds
    /// nothing.
    #[test]
    fn the_vocabulary_finds_ids_by_their_text() {
        let tok = MockTokenizer;
        let vocab = Vocab::read(&tok);
        let mut spelled = 0;
        for id in (0..vocab.n_vocab()).map(|i| u32::try_from(i).expect("an id")) {
            let piece = vocab.piece(id);
            let ids = vocab.with_text(piece);
            assert_eq!(
                ids.is_empty(),
                piece.is_empty(),
                "an id with a text is found by it: id {id} {piece:?}"
            );
            assert!(
                ids.windows(2).all(|w| w[0] < w[1]) && ids.iter().all(|&i| vocab.piece(i) == piece),
                "the ids of a text ascend and spell it: {piece:?} {ids:?}"
            );
            spelled += usize::from(ids.first() == Some(&id));
        }
        let half_characters = vocab.with_text(&char::REPLACEMENT_CHARACTER.to_string());
        assert_eq!(
            half_characters.len(),
            128,
            "the 128 byte ids from 0x80 on all decode to the replacement character"
        );
        assert!(vocab.with_text("zz").is_empty(), "no id spells `zz`");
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
        let parts =
            super::super::schema::value(&json!({"enum": ["ab", "cd"]}), Style::Json, "schema")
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
        let parts = super::super::schema::value(&schema, Style::Json, "schema").unwrap();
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
            let parts = super::super::schema::value(&schema, Style::Json, "schema").unwrap();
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
        let forced = walk.heads[0].forced.as_ptr();
        let frames = walk.heads[0].frames.as_ptr();
        walk.choose(&[]).unwrap();
        assert_eq!(walk.heads[0].forced.len(), 16383);
        assert_eq!(
            walk.heads[0].forced.as_ptr(),
            forced,
            "move the remaining ids"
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
