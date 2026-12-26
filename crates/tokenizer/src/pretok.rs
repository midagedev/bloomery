//! The pre-tokenizers of the vocabularies this crate runs, as the reference
//! runs them: [`Pre::DeepseekV3`] (`deepseek-v3`, `hunyuan-dense`,
//! `joyai-llm`), [`Pre::HyV4`] (`hy_v4`), [`Pre::DeepseekLlm`] (`deepseek-llm`), [`Pre::Qwen2`] (`qwen2`, `solar-open`),
//! [`Pre::Glm4`] (`glm4`), [`Pre::Qwen35`] (`qwen35`), [`Pre::Qwen4`] (`qwen4`),
//! [`Pre::Llama3`] (`llama-bpe`, `lfm2`),
//! [`Pre::Tekken`] (`tekken`, `pixtral`), [`Pre::TekkenNum3`] (`tekken-num3`),
//! [`Pre::MiniMaxM2`] (`minimax-m2`), [`Pre::Gpt4o`] (`gpt-4o`), [`Pre::Inkling2`] (`inkling2`), [`Pre::Gemma4`] (`gemma4`),
//! [`Pre::Raon`] (`raon`), [`Pre::KimiK2`] (`kimi-k2`), [`Pre::Flint`] (`flint`),
//! [`Pre::ExaoneMoe`] (`exaone-moe`), [`Pre::Ernie5`] (`ernie5`) and [`Pre::BailingMoe2`] (`bailingmoe2`).
//!
//! ## deepseek-v3
//!
//! The reference applies three regexes in turn (`llm_tokenizer_bpe`):
//!
//! 1. `\p{N}{1,3}`
//! 2. `[一-龥぀-ゟ゠-ヿ]+`
//! 3. `[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+|
//!    ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! None has a hand-written splitter there, so all three go through its
//! `std::regex` fallback (`unicode_regex_split`). Each regex re-splits every
//! piece the previous one left, on that piece alone: a lookahead at a piece's
//! end sees the end of input, and the unmatched runs between matches stay
//! pieces of their own. Regexes 1 and 3 name Unicode categories, so they run
//! on the collapsed text (one byte per codepoint, see [`crate::unicode::collapse`])
//! with each `\p{X}` rewritten as "its collapsed byte, plus the ASCII members
//! the reference lists for X" (`k_ucat_map`). Those lists are Unicode's
//! general categories below 0x80: P is `!-#%-*,-/:-;?-@[-]_{}` and S is
//! `` $+<=>^`|~ ``, `~` included (Sm). Regex 2 names no category and runs on the
//! codepoints themselves.
//!
//! The matchers below are those three regexes under ECMAScript semantics
//! (leftmost start, alternatives in order, greedy quantifiers that back off),
//! written out by hand; none of them can match the empty string.
//!
//! ## deepseek-llm
//!
//! The reference applies six regexes in turn (its DEEPSEEK_LLM type):
//!
//! 1. `[\r\n]`
//! 2. `\s?[A-Za-zµÀ-ÖØ-öø-ƺ…]+`, the class a list of 87 ranges ([`LLM_LETTERS`])
//! 3. `\s?[!-/:-~！-／：-～‘-‟　-。]+`
//! 4. `\s+$`
//! 5. `[一-龥ࠀ-一가-퟿]+`
//! 6. `\p{N}+`
//!
//! None has a hand-written splitter there, so all six go through its `std::regex` fallback, which
//! re-splits every piece the previous regex left, as deepseek-v3's three do ([`resplit`]). The
//! fallback has two forms. Only regex 6 names a Unicode category, and only it runs on the
//! collapsed text (one byte per codepoint, [`crate::unicode::collapse`]) with `\p{N}` rewritten
//! as "its collapsed byte, plus `0-9`". Regexes 1 to 5 run as a `std::wregex` over the
//! codepoints themselves, ranges and all, after the reference has written every non-ASCII
//! whitespace codepoint as 0x0B: `\s` is ASCII whitespace there, so a codepoint of the reference's
//! whitespace set is `\s` and no member of any class, whatever range holds it. That is `　`
//! (U+3000), which opens the last range of regex 3, and the whitespace codepoints inside the
//! one range regex 5 spells from U+0800. [`match_llm_run`] is that reading of a class.
//!
//! Three consequences of the cascade, each a case of the unit tests: regex 3's class holds
//! `:-~`, the ASCII letters too, so a piece regex 2 took whole is cut again at its non-ASCII
//! letters (`Ωmega` is `Ω`, `mega`); a run of numbers is never cut in words (no `\p{N}{1,3}`);
//! and `\r` and `\n` are pieces of one codepoint each, `\r\n` two. `\s+$` ends a piece's own
//! trailing whitespace only, the end of a piece being the end of input for it
//! ([`split_trailing_space`]). The reference sets `clean_spaces` false for this name; this
//! crate cleans no spaces ([`crate::vocab`]'s `CLEAN_SPACES` does not hold it). No folder's
//! `tokenizer.json` spells this pipeline, so the name has no reading that runs as a Hugging Face
//! one does ([`Pre::hf_reading`]).
//!
//! ## qwen2
//!
//! One regex, `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|
//! \p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`, which the reference does not
//! run as a regex: `unicode_regex_split_custom_qwen2` is a hand-written
//! splitter that reads the codepoints' flags from its Unicode tables. It
//! differs from a regex engine in one place that matters: a position no
//! alternative matches becomes a one-codepoint piece, so every position is
//! consumed. [`split_custom`] is that function line for line. The flags it
//! reads — letter, number, whitespace — are exactly what the collapsed byte
//! keeps: below 0x80 the reference's tables agree with the ASCII classes
//! used here, and above it a letter collapses to its own byte, a number to
//! its own, whitespace to 0x0B. The contraction test lowercases the next
//! codepoint with the reference's `unicode_tolower`; the only codepoints that
//! table maps onto `s t m d r v e l` are their ASCII capitals, so ASCII
//! lowercasing is the same test.
//!
//! A Hugging Face `tokenizer.json` runs the same regex with Oniguruma, as it does qwen35's:
//! `(?i:...)` folds case by Unicode (`'s` also matches `'ſ`) and the classes are Unicode 14.0's
//! ([`Pre::Qwen2Hf`]). The regex has no `\p{M}`, so a mark is a plain codepoint of the symbol
//! class there, as it is in the reference's splitter, and every position matches an alternative:
//! the one-codepoint piece the splitter makes of a position none matches never arises.
//!
//! ## glm4
//!
//! The reference maps `glm4` to its CHATGLM4 type, whose one regex is qwen2's
//! with `\p{N}{1,3}` in place of `\p{N}`; that regex goes to
//! `unicode_regex_split_custom_llama3`, the qwen2 splitter with a different
//! digit branch and nothing else. There a run of numbers is cut into words of
//! three from its start, the last one shorter. [`split_custom`] takes that
//! difference as its one parameter, the longest run of numbers one word holds:
//! 1 for qwen2, 3 for glm4. The reference cuts the whole run in one visit and
//! the function here one word per visit; a visit that starts on a number takes
//! the number branch (the contraction needs `'` and the letter branch refuses a
//! number), so the words are the same.
//!
//! The `tokenizer.json` of the models whose GGUF says `glm4` (GLM-5.4's) carries this regex, and
//! `model.ignore_merges` true, which the reference's type does not set: it is Llama 3's pipeline
//! to the letter, so the Hugging Face reading of `glm4` is [`Pre::Llama3Hf`].
//!
//! ## qwen35
//!
//! One regex, qwen2's with `\p{M}` joined to the letter classes — the letter
//! run is `[\p{L}\p{M}]+` and the "other" run's class drops marks — and the
//! reference runs it as a regex, not a hand-written splitter: its
//! `unicode_regex_split_custom` does not know it, so it goes to the
//! `std::regex` fallback on the collapsed text like the deepseek-v3 regexes,
//! with the same piece-local semantics (a lookahead at a piece's end sees the
//! end of input, and the unmatched runs between matches stay pieces of their
//! own). A mark therefore reaches the pre-tokenizer as its own collapsed byte,
//! and the letter run's optional prefix `[^\r\n\p{L}\p{N}]?` — which the
//! regex leaves as qwen2's — takes one as readily as a space or an apostrophe.
//! [`match_qwen`] is that regex under ECMAScript semantics, written out by
//! hand, and [`split_qwen35`] its one pass over the fragment.
//!
//! A Hugging Face `tokenizer.json` runs the same regex with Oniguruma, where
//! `(?i:...)` folds case by Unicode: `'s` also matches `'ſ` (U+017F, whose
//! case fold is `s`), and no other codepoint folds to a contraction's letter.
//! Its classes are Unicode 14.0's, so a letter, mark or number Unicode 15.0 or
//! 15.1 added is of no class there ([`crate::unicode::collapse_hf`]).
//! [`Pre::Qwen35Hf`] is that reading, for a vocabulary that declares itself
//! a Hugging Face one.
//!
//! ## llama3
//!
//! The reference maps `llama-bpe` and `lfm2` to its LLAMA3 type. That type's one regex is
//! the one [`Pre::Glm4`] runs — qwen2's with `\p{N}{1,3}` in place of `\p{N}` —
//! and it goes to the same hand-written splitter (`unicode_regex_split_custom_llama3`),
//! so [`split`] uses [`split_custom`] with a run of three numbers, the `glm4`
//! arm. The reference also sets `ignore_merges` for this type and not for
//! `glm4`: a pre-tokenizer word whose byte-encoded text is itself a vocabulary
//! token is that token, and merges do not run on it. [`Pre::ignore_merges`]
//! carries the flag for any pre, so the two types do not share a variant.
//!
//! A Hugging Face `tokenizer.json` of this type (Llama 3's and its descendants': a `Split` on this
//! regex, `Isolated`, then `ByteLevel` without a regex of its own, and `model.ignore_merges` true)
//! runs it with Oniguruma, as qwen2's: Unicode case folds in `(?i:...)` and Unicode 14.0's
//! classes. [`Pre::Llama3Hf`] is that reading, qwen2's with the run of numbers cut in threes, for
//! a vocabulary that declares itself a Hugging Face one.
//!
//! ## minimax-m2
//!
//! The reference maps `minimax-m2` to its MINIMAX_M2 type, which shares GPT4O's
//! one expression:
//!
//! `[^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))*((?=[\p{L}])([^A-Z]))+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|
//! [^\r\n\p{L}\p{N}]?((?=[\p{L}])([^a-z]))+((?=[\p{L}])([^A-Z]))*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|
//! \p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! `unicode_regex_split_custom` knows no such expression, so it goes to the
//! `std::regex` fallback on the collapsed text like qwen35's, with the same
//! piece-local semantics; `\p{L}` and `\p{N}` inside a class become their
//! collapsed bytes and the ASCII members the reference lists, while `[^a-z]` and
//! `[^A-Z]` stay as written. A non-ASCII letter is one collapsed byte
//! ([`LETTER`]) that is in neither `a-z` nor `A-Z`, so `((?=[\p{L}])([^a-z]))`
//! takes it as a capital and `((?=[\p{L}])([^A-Z]))` as a lowercase letter:
//! every letter outside ASCII is both. The first alternative is a prefix, then
//! capitals and non-ASCII letters (greedy) and one or more lowercase and
//! non-ASCII letters; the star gives back from its end until a lowercase
//! letter can start, so a run of capitals ending in a non-ASCII letter leaves
//! that letter to the plus. The second alternative runs only when the first did
//! not: capitals alone. A contraction follows either, and a mark is not a letter
//! here ([`match_cased_words`]). Past the words the alternatives are qwen2's, but
//! the symbol run's tail is `[\r\n/]*`, a slash as well as the newlines. The
//! reference sets `clean_spaces` false for this name; this crate cleans no spaces.
//!
//! ## tekken
//!
//! The reference maps `tekken` and `pixtral` to its TEKKEN type, whose one regex is
//!
//! `[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+|
//! [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*|
//! \p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`
//!
//! and sets `ignore_merges`. It is [`Pre::MiniMaxM2`]'s regex without the contractions, one number
//! a word instead of three, and `\p{M}` beside `\p{L}` in the lookaheads, so it runs through the
//! same matcher ([`match_cased_words`] with [`CasedShape::TEKKEN`]) on the collapsed text with the
//! same piece-local semantics. A mark is a letter of either case there ([`TekkenReference`]): it
//! joins the word beside it, and a lone one is a word. A tree older than the one that gives
//! `pixtral` this type (ik is one) reads the name as LLAMA3, which cuts digits in threes and keeps
//! `HelloWorld` whole; ik's TEKKEN looks ahead at `\p{L}` alone, so a mark is no word there.
//!
//! A Hugging Face `tokenizer.json` spells the classes by category
//! (`[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+` and the capitals-only twin) and
//! runs them with Oniguruma over Unicode 14.0's classes: [`Pre::TekkenHf`] reads them as
//! [`Pre::MiniMaxM2Hf`] does (a non-ASCII capital is no lowercase letter there), with no
//! contraction.
//!
//! `tekken-num3` is the same regex with the number run cut in words of three from its end
//! (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`, raon's rule), so [`Pre::TekkenNum3`] runs the same
//! matcher with that one [`DigitRule`]. Mistral 5's `tekken.json` (tokenizer version `v15`) spells
//! that regex by category too, and tiktoken runs it, so [`Pre::TekkenNum3Hf`] is its twin: the same
//! matcher over [`collapse_cased`]'s bytes, as [`Pre::TekkenHf`] is `tekken`'s, but with the classes
//! of tiktoken's regex engine, Unicode 16.0.0's, where Oniguruma has 14.0's
//! ([`collapse_cased_tiktoken`]).
//!
//! ## raon
//!
//! One regex, which the reference runs as the hand-written
//! `unicode_regex_split_custom_raon` (and which its `std::regex` form would split alike but for
//! the one-codepoint piece a position no alternative matches becomes): a run of Han, hiragana and
//! katakana (`U+4E00..U+9FA5`, `U+3040..U+30FF`) behind an optional space; a run of letters that
//! are none of those, each with its marks, whose words a single space may join; digits cut into
//! words of three from the run's end, the first one the shorter; a run of punctuation behind an
//! optional space with the newlines and slashes after it; a run of whitespace ending in a
//! newline; a whitespace run but its last space when a word follows. The reference applies NFC
//! before this ([`Pre::nfc`]). [`split_raon`] is that function line for line.
//!
//! ## kimi-k2
//!
//! One regex in Kimi's `tokenization_kimi.py`, which the reference runs as the hand-written
//! `unicode_regex_split_custom_kimi_k2` (its `\p{Han}+` row only triggers the function), in the
//! order of its branches: a run of Han, the nine literal ranges of `unicode_cpt_is_han`
//! ([`is_han`]); a run of letters that are not Han behind one optional character that is no letter,
//! number, `\r` or `\n` (a space, a tab, a mark, a symbol), with the contraction
//! `'s|'t|'m|'d|'re|'ve|'ll` of either case after it; a run of numbers cut in words of three from
//! its start; a run of punctuation behind an optional space with the newlines after it; a
//! whitespace run ending in a newline; a whitespace run but its last space when a word follows.
//!
//! It is the llama3 splitter's shape with four differences. A Han run is a word of its own and
//! never joins a letter run, and a space before it is a word apart. Every letter of a run is one
//! class: `HelloWorld` is a word, where the regex's capital and lowercase classes would cut it.
//! A mark is no letter, so it ends a run, and the optional character before a run may be a mark.
//! The contraction hangs on the letter run: after no letter, `'s` is the optional character and a
//! letter, so it is a word of two.
//! No NFC step runs, the UTF-8 reader is the strict one ([`Pre::strict_utf8`]), and no word is
//! taken whole ([`Pre::ignore_merges`]). No folder's `tokenizer.json` spells the pipeline (Kimi's
//! tokenizer is a tiktoken one), so the name has no Hugging Face reading.
//!
//! ## flint
//!
//! Three ordered passes: `\p{N}{1,3}`, `[一-龥぀-ゟ゠-ヿ]+`, then case/mark
//! words with optional contractions, punctuation/symbol runs and whitespace.
//! The first two passes share [`split_ordered`] with deepseek-v3; they isolate
//! numbers and CJK before the final pass can attach a prefix or contraction.
//! In mainline a37cc46104eb50900d5ab4a9ba02a0abdac039db, `unicode_regex_split`
//! maps every letter subcategory (`Lu`, `Ll`, `Lt`, `Lm`, `Lo`) to `L`, even
//! for ASCII. The two word alternatives therefore reduce to
//! `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` plus an optional ASCII contraction.
//! [`match_flint`] implements that effective program, not GPT4O's case split.
//! Official Hugging Face uses true subcategories and Unicode contraction folding:
//! the pretokenizer boundaries of `HelloWorld` and `x'ſy` differ. Matching final
//! IDs with the pinned vocabulary does not establish identical split programs.
//! No normalization or prefix space is added.
//!
//! ## gemma4
//!
//! One regex, `[^\n]+|[\n]+`, which the reference runs as the hand-written
//! `unicode_regex_split_custom_newlines`: the fragment is cut into runs of
//! U+000A and runs of everything else. `\r` is not a newline here. The words
//! are not GPT-2 byte-level: the reference writes each space as U+2581 before
//! the split and merges raw UTF-8 characters ([`Spelling::Metaspace`]).
//!
//! ## exaone-moe
//!
//! One regex, which the reference runs through its `std::regex` fallback on the collapsed
//! text (no splitter of `unicode_regex_split_custom` knows it) with the same piece-local
//! semantics as qwen35's: a contraction of either case; a word of letters with their marks
//! whose words a single space may join — `hello world foo` is one word, and a double space,
//! a tab or any other codepoint between words ends the run — behind one optional character
//! that is no `\r`, `\n`, letter or number (a space, a tab, a mark, a symbol); one number a
//! word; a punctuation/symbol run behind an optional space with at most one `\r`, `\n` or
//! `/` after it; and the whitespace alternatives qwen2 ends with, but `\s*[\r\n]` for
//! `\s*[\r\n]+` — the same match, the greedy `\s*` backing off to the run's last newline
//! either way. Han and Hangul are letters of the word run here, with no CJK alternative
//! before it: `中文 abc` is one word. [`match_exaone`] is that regex under ECMAScript
//! semantics, written out by hand.
//!
//! The reference normalizes no text on this path — the header's
//! `tokenizer.ggml.normalizer.nfc` is read at load and applied by the UGM tokenizer alone —
//! while the model's `tokenizer.json` normalizes NFC. The engine follows the model
//! ([`Pre::nfc`]), so the ids of a case whose text is not already NFC are the Hugging Face
//! tokenizer's, which the gate pins beside the reference's (`tests/exaone-nfc-ids.tsv`).
//!
//! ## bailingmoe2
//!
//! One regex, `'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|
//! \s+(?!\S)|\s+`, which the reference runs without its possessive marks through its `std::regex`
//! fallback. It splits every text as qwen2's does, so it runs as qwen2's splitter: the contractions
//! are the same seven; a possessive `?+` or `++` differs from the greedy one only where it would back
//! off, and the class before it shares no codepoint with the one after it; and `\s*[\r\n]` ends, as
//! `\s*[\r\n]+` does, at the last `\r` or `\n` of the whitespace run. The family's `tokenizer.json`
//! normalizes NFC, which the header's normalizer key says ([`crate::vocab`]).
//!
//! ## ernie5
//!
//! The reference's ERNIE5 type is deepseek-v3's three regexes with the number rule
//! `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` in place of `\p{N}{1,3}`: the run of numbers in words of
//! three from its end, the first one the shorter ([`DigitRule::ThreesFromEnd`]), through the same
//! passes as deepseek-v3's ([`split_ordered`]). ERNIE's own `tokenizer.json` spells the numbers in
//! five steps instead: Hugging Face's `Digits` cuts runs of numbers (`Nd`, `Nl`, `No`), then
//! regexes over `\p{Nd}` cut each run of decimal digits in words of three from its end (a piece of
//! at most 510 digits first, then a leading one or two digits, then threes: right-aligned over
//! the whole run), and a number that is no decimal digit stays a piece of its own. The two
//! agree on every text whose numbers are decimal digits; on a run that mixes them with other
//! numbers (`5²3`) the reference makes one word of three, the tokenizer three pieces.
//! [`Pre::Ernie5Hf`] is the tokenizer's reading ([`split_ernie5_hf`]), with `Digits`' and
//! `\p{Nd}`'s codepoints read off Hugging Face's own tables ([`ERNIE_NUMERIC`], [`ERNIE_DECIMAL`])
//! and Unicode 14.0's classes in the word regex as the other Hugging Face readings have them.

use crate::spelling::Spelling;
use crate::unicode::{after_unicode_14_class, collapse, collapse_hf, letter_case};

const NUMBER: u8 = 0xD1;
const LETTER: u8 = 0xD2;
const PUNCT: u8 = 0xD3;
const MARK: u8 = 0xD4;
const SYMBOL: u8 = 0xD5;
/// A letter of Unicode 14.0's `Lu` or `Lt`, and one of its `Ll`, where a regex tells them apart
/// ([`collapse_cased`]); `Lm` and `Lo` stay [`LETTER`], a member of both.
const UPPER_LETTER: u8 = 0xD6;
const LOWER_LETTER: u8 = 0xD7;

fn is_space(c: u8) -> bool {
    // std::regex `\s` on a `char` in the C locale; non-ASCII whitespace has
    // already collapsed to 0x0B.
    c == b' ' || (0x09..=0x0D).contains(&c)
}

fn is_newline(c: u8) -> bool {
    c == b'\r' || c == b'\n'
}

fn is_number(c: u8) -> bool {
    c == NUMBER || c.is_ascii_digit()
}

fn is_letter(c: u8) -> bool {
    c == LETTER || c.is_ascii_alphabetic()
}

fn is_punct(c: u8) -> bool {
    // `!-#%-*,-/:-;?-@[-]_{}`
    c == PUNCT
        || matches!(c, 0x21..=0x23 | 0x25..=0x2A | 0x2C..=0x2F | 0x3A..=0x3B | 0x3F..=0x40)
        || matches!(c, 0x5B..=0x5D | 0x5F | 0x7B | 0x7D)
}

fn is_symbol(c: u8) -> bool {
    // `$+<=>^`|~`
    c == SYMBOL || matches!(c, 0x24 | 0x2B | 0x3C..=0x3E | 0x5E | 0x60 | 0x7C | 0x7E)
}

fn is_letter_or_mark(c: u8) -> bool {
    c == MARK || is_letter(c)
}

fn is_punct_or_symbol(c: u8) -> bool {
    is_punct(c) || is_symbol(c)
}

fn is_cjk(cpt: u32) -> bool {
    matches!(cpt, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

/// Length of the run of `pred` in `c[i..hi]`.
fn run(c: &[u8], i: usize, hi: usize, pred: impl Fn(u8) -> bool) -> usize {
    c[i..hi].iter().take_while(|&&x| pred(x)).count()
}

/// `\p{N}{1,max}` at `i`: one to `max` numbers, 0 for none.
fn match_number(c: &[u8], i: usize, hi: usize, max: usize) -> usize {
    run(c, i, hi, is_number).min(max)
}

/// How a regex's number alternative cuts a run of numbers.
#[derive(Clone, Copy)]
enum DigitRule {
    /// No number alternative: an earlier pass took the numbers.
    None,
    /// `\p{N}{1,n}`: at most `n` numbers, from the run's start.
    Front(usize),
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`: the run in words of three from
    /// its end, the first one the shorter. The `\p{N}{1,2}` beside it in the
    /// regex never runs: at the start of a run of `n` numbers some prefix of
    /// one to three always leaves a multiple of three.
    ThreesFromEnd,
}

impl DigitRule {
    /// The alternative's match at `i`: its length, 0 for none.
    fn at(self, c: &[u8], i: usize, hi: usize) -> usize {
        match self {
            DigitRule::None => 0,
            DigitRule::Front(n) => match_number(c, i, hi, n),
            DigitRule::ThreesFromEnd => {
                let n = run(c, i, hi, is_number);
                match n % 3 {
                    0 if n == 0 => 0,
                    0 => 3,
                    first => first,
                }
            }
        }
    }
}

/// `[^\s\p{L}\p{N}]`: the "other" run's class of qwen2 and glm4.
fn is_other(c: u8) -> bool {
    !is_space(c) && !is_letter(c) && !is_number(c)
}

/// `[^\s\p{L}\p{M}\p{N}]`: the qwen35 "other" run's class, which unlike
/// [`is_other`] drops the marks.
fn is_other_qwen35(c: u8) -> bool {
    is_other(c) && c != MARK
}

/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])` at `i`: its
/// length, 0 for none. Each letter is a literal two-member class, so only its
/// ASCII cases match; `fold(k)` is the lowercase ASCII letter the codepoint at
/// `k` matches (under Hugging Face's Unicode folding, `ſ` as `s`).
fn contraction(c: &[u8], i: usize, hi: usize, fold: impl Fn(usize) -> u8) -> usize {
    if i + 1 < hi && c[i] == b'\'' {
        let one = |x: u8| fold(i + 1) == x;
        if one(b's') || one(b't') || one(b'm') || one(b'd') {
            return 2;
        }
        let two = |a: u8, b: u8| i + 2 < hi && fold(i + 1) == a && fold(i + 2) == b;
        if two(b'r', b'e') || two(b'v', b'e') || two(b'l', b'l') {
            return 3;
        }
    }
    0
}

/// `\s*[\r\n]+|\s+(?!\S)|\s+` at `i`, the last three alternatives of every
/// regex here: through the last newline of the whitespace run, else the whole
/// run at the piece's end, else all but its last, else its one codepoint.
fn match_space(c: &[u8], i: usize, hi: usize) -> usize {
    let w = run(c, i, hi, is_space);
    if let Some(last) = c[i..i + w].iter().rposition(|&x| is_newline(x)) {
        return last + 1;
    }
    if w > 0 && i + w == hi {
        return w;
    }
    if w > 1 { w - 1 } else { w }
}

/// `P?W+` at `i`, the word alternative of qwen35 (`W` letters and marks), qwen2's regex (`W`
/// letters) and deepseek-v3's regex 3: the prefix first (a greedy `?` backs off only when the run
/// after it fails), then the run alone. `prefix(x)` is whether `x` is a codepoint of `P`, and
/// `word(x)` whether it is one of `W`.
fn match_prefixed_word(
    c: &[u8],
    i: usize,
    hi: usize,
    prefix: impl Fn(u8) -> bool,
    word: impl Fn(u8) -> bool + Copy,
) -> usize {
    if prefix(c[i]) && i + 1 < hi {
        let n = run(c, i + 1, hi, word);
        if n > 0 {
            return 1 + n;
        }
    }
    run(c, i, hi, word)
}

/// The alternatives every regex here ends with, at `i`: the number rule `digits`,
/// ` ?[other]+[tail]*` and `\s*[\r\n]+|\s+(?!\S)|\s+`. A space is none of `other`, so backing
/// the optional space off never helps.
fn match_tail(
    c: &[u8],
    i: usize,
    hi: usize,
    digits: DigitRule,
    other: impl Fn(u8) -> bool,
    tail: impl Fn(u8) -> bool,
) -> usize {
    let n = digits.at(c, i, hi);
    if n > 0 {
        return n;
    }
    let start = if c[i] == b' ' { i + 1 } else { i };
    if start < hi {
        let n = run(c, start, hi, other);
        if n > 0 {
            let end = start + n;
            return end + run(c, end, hi, tail) - i;
        }
    }
    match_space(c, i, hi)
}

/// The `qwen35` regex at `i` (`word` letters or marks, `other` [`is_other_qwen35`]) or the
/// `qwen2` regex (`word` letters alone, `other` [`is_other`], the marks among its codepoints):
/// the first of the alternatives that matches, under ECMAScript semantics (alternatives in order,
/// greedy quantifiers that back off). None of them can match the empty string, and a mark is a
/// plain codepoint of its own class here: the regex runs on the collapsed bytes. `fold(k)` is the
/// lowercase ASCII letter the codepoint at `k` matches in a contraction; `digits` is the longest
/// run of numbers one word holds (`\p{N}` is 1, `\p{N}{1,3}` is 3).
fn match_qwen(
    c: &[u8],
    i: usize,
    hi: usize,
    fold: impl Fn(usize) -> u8,
    word: impl Fn(u8) -> bool + Copy,
    other: impl Fn(u8) -> bool,
    digits: usize,
) -> usize {
    // `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`
    let n = contraction(c, i, hi, fold);
    if n > 0 {
        return n;
    }

    // `[^\r\n\p{L}\p{N}]?W+`, `W` the word class: the prefix class takes a mark, a space or an
    // apostrophe as readily under either regex.
    let n = match_prefixed_word(
        c,
        i,
        hi,
        |x| !is_newline(x) && !is_letter(x) && !is_number(x),
        word,
    );
    if n > 0 {
        return n;
    }

    // `\p{N}` or `\p{N}{1,3}` (up to `digits` numbers), ` ?[^\s<word>\p{N}]+[\r\n]*` and
    // `\s*[\r\n]+|\s+(?!\S)|\s+`
    match_tail(c, i, hi, DigitRule::Front(digits), other, is_newline)
}

/// Regex 3 at `i`: the first of its six alternatives that matches.
fn match_word(c: &[u8], i: usize, hi: usize) -> usize {
    // `[<ascii punctuation>][A-Za-z]+` — the class is written out literally
    // and holds every ASCII punctuation byte, `~` included.
    if c[i].is_ascii_punctuation() && i + 1 < hi {
        let n = run(c, i + 1, hi, |x| x.is_ascii_alphabetic());
        if n > 0 {
            return 1 + n;
        }
    }

    // `[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+`
    let n = match_prefixed_word(
        c,
        i,
        hi,
        |x| !is_newline(x) && !is_letter(x) && !is_punct_or_symbol(x),
        is_letter_or_mark,
    );
    if n > 0 {
        return n;
    }

    // ` ?[\p{P}\p{S}]+[\r\n]*` and `\s*[\r\n]+|\s+(?!\S)|\s+`
    match_tail(c, i, hi, DigitRule::None, is_punct_or_symbol, is_newline)
}

/// [`collapse_hf`], with a letter of Unicode 14.0 told by its category: `Lu` and `Lt` collapse to
/// [`UPPER_LETTER`], `Ll` to [`LOWER_LETTER`], `Lm` and `Lo` stay [`LETTER`].
fn collapse_cased(cpt: u32) -> u8 {
    match collapse_hf(cpt) {
        LETTER => match letter_case(cpt) {
            1 => UPPER_LETTER,
            2 => LOWER_LETTER,
            _ => LETTER,
        },
        c => c,
    }
}

/// [`collapse_cased`] for a regex run by tiktoken, whose classes are Unicode 16.0.0's
/// (`regex-syntax`): a codepoint that Unicode 14.0.0 leaves unassigned, and 16.0.0 makes a letter,
/// a mark or a number, takes its 16.0.0 class ([`after_unicode_14_class`]). Measured against
/// tiktoken 0.14.0 over every codepoint below U+32400 and in U+E0000..U+E0200: 9,485 codepoints
/// (9,338 letters and marks, 27 capitals, 120 numbers) cut differently without it, none with it
/// (`hw_tekken_num3_hf_boundaries_dump`).
fn collapse_cased_tiktoken(cpt: u32) -> u8 {
    match collapse_cased(cpt) {
        // The byte of a codepoint that is assigned to no class: unassigned in 14.0.0, or a control,
        // format, private-use or surrogate one, which no 16.0.0 letter, mark or number is.
        0xD0 => match after_unicode_14_class(cpt) {
            Some(1) => NUMBER,
            Some(2) => UPPER_LETTER,
            Some(3) => LOWER_LETTER,
            Some(4) => LETTER,
            Some(_) => MARK,
            None => 0xD0,
        },
        c => c,
    }
}

/// `\p{L}` over [`collapse_cased`]'s bytes.
fn is_letter_cased(c: u8) -> bool {
    matches!(c, LETTER | UPPER_LETTER | LOWER_LETTER) || c.is_ascii_alphabetic()
}

/// What a reading of the `minimax-m2` or `tekken` regex tells apart in a letter. Their word
/// alternatives are `P? U* L+ C?` and `P? U+ L* C?` for the classes below, `C` a contraction
/// (`tekken` has none, [`CasedShape`]) and `P` the prefix `[^\r\n\p{L}\p{N}]` (a mark is one).
trait CasedLetters {
    /// Whether the reading folds `ſ` (U+017F) to `s` in a contraction, as Hugging Face's
    /// Unicode folding does.
    const HF: bool;

    /// `\p{L}`.
    fn letter(c: u8) -> bool;
    /// `U`, which the word alternatives open with.
    fn upper(c: u8) -> bool;
    /// `L`, which they continue with.
    fn lower(c: u8) -> bool;
}

/// The regex as the reference spells it, `((?=[\p{L}])([^a-z]))` for `U` and
/// `((?=[\p{L}])([^A-Z]))` for `L`, over [`collapse`]'s bytes. A non-ASCII letter is one byte,
/// [`LETTER`], that is in neither `a-z` nor `A-Z`, so it is `U` and `L` at once; a mark is no
/// letter here.
struct M2Reference;

impl CasedLetters for M2Reference {
    const HF: bool = false;

    fn letter(c: u8) -> bool {
        is_letter(c)
    }

    fn upper(c: u8) -> bool {
        c.is_ascii_uppercase() || c == LETTER
    }

    fn lower(c: u8) -> bool {
        c.is_ascii_lowercase() || c == LETTER
    }
}

/// The `tekken` regex as the reference spells it, `((?=[\p{L}\p{M}])([^a-z]))` for `U` and
/// `((?=[\p{L}\p{M}])([^A-Z]))` for `L`, over [`collapse`]'s bytes: a non-ASCII letter and a mark
/// are each one byte that is in neither `a-z` nor `A-Z`, so each is `U` and `L` at once. A mark is
/// no `\p{L}`, so it is a prefix too ([`M2Reference`] differs in the mark alone).
struct TekkenReference;

impl CasedLetters for TekkenReference {
    const HF: bool = false;

    fn letter(c: u8) -> bool {
        is_letter(c)
    }

    fn upper(c: u8) -> bool {
        c.is_ascii_uppercase() || matches!(c, LETTER | MARK)
    }

    fn lower(c: u8) -> bool {
        c.is_ascii_lowercase() || matches!(c, LETTER | MARK)
    }
}

/// The regex as a `tokenizer.json` spells it (MiniMax's, Tekken's), over [`collapse_cased`]'s
/// bytes: `U` is `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` and `L` is `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`, a mark
/// in both.
struct CasedHf;

impl CasedLetters for CasedHf {
    const HF: bool = true;

    fn letter(c: u8) -> bool {
        is_letter_cased(c)
    }

    fn upper(c: u8) -> bool {
        matches!(c, LETTER | UPPER_LETTER | MARK) || c.is_ascii_uppercase()
    }

    fn lower(c: u8) -> bool {
        matches!(c, LETTER | LOWER_LETTER | MARK) || c.is_ascii_lowercase()
    }
}

/// What the case-split regexes differ in beside their letters.
#[derive(Clone, Copy)]
struct CasedShape {
    /// Whether a word may end in a contraction (`minimax-m2` does).
    contraction: bool,
    /// How the run of numbers one word opens is cut ([`DigitRule`]).
    digits: DigitRule,
}

impl CasedShape {
    const MINIMAX_M2: Self = Self {
        contraction: true,
        digits: DigitRule::Front(3),
    };
    const TEKKEN: Self = Self {
        contraction: false,
        digits: DigitRule::Front(1),
    };
    const TEKKEN_NUM3: Self = Self {
        contraction: false,
        digits: DigitRule::ThreesFromEnd,
    };
}

/// The `minimax-m2` regex, or with `shape` the `tekken` one, at `i`, as the reading `K` spells it:
/// the first of its seven alternatives that matches, under ECMAScript semantics (alternatives in
/// order, greedy quantifiers that back off, the optional prefix taken first). None of them can
/// match the empty string, and a mark is a plain codepoint of its own class: the regex runs on the
/// collapsed bytes. `fold(k)` is the lowercase ASCII letter the codepoint at `k` matches in a
/// contraction.
///
/// A mark can be both a prefix and a word codepoint, so the prefix is tried taken and not taken.
/// `U*` gives back until `L+` can start: at the lowercase letter that ended the run, else at the
/// run's last codepoint that is an `L` too (a capital is not). The second word alternative runs
/// only when the first did not: capitals alone. Past the words the alternatives are qwen2's, but
/// the symbol run's tail is `[\r\n/]*`, a slash as well as the newlines.
fn match_cased_words<K: CasedLetters>(
    c: &[u8],
    i: usize,
    hi: usize,
    shape: CasedShape,
    fold: impl Fn(usize) -> u8,
) -> usize {
    let x = c[i];
    let starts: &[usize] = if !is_newline(x) && !K::letter(x) && !is_number(x) && i + 1 < hi {
        &[i + 1, i]
    } else {
        &[i]
    };
    let contract = |end: usize| {
        let tail = if shape.contraction {
            contraction(c, end, hi, &fold)
        } else {
            0
        };
        end + tail - i
    };
    // `P? U* L+ C?`
    for &s in starts {
        let ups = run(c, s, hi, K::upper);
        let from = if s + ups < hi && K::lower(c[s + ups]) {
            Some(s + ups)
        } else {
            c[s..s + ups]
                .iter()
                .rposition(|&b| K::lower(b))
                .map(|p| s + p)
        };
        if let Some(from) = from {
            return contract(from + run(c, from, hi, K::lower));
        }
    }
    // `P? U+ L* C?`
    for &s in starts {
        let ups = run(c, s, hi, K::upper);
        if ups > 0 {
            return contract(s + ups + run(c, s + ups, hi, K::lower));
        }
    }

    // The number rule (`\p{N}` for `tekken`, `\p{N}{1,3}` for `minimax-m2`, the threes from the
    // end for `tekken-num3`), ` ?[^\s\p{L}\p{N}]+[\r\n/]*` and `\s*[\r\n]+|\s+(?!\S)|\s+`
    match_tail(
        c,
        i,
        hi,
        shape.digits,
        |b| !is_space(b) && !K::letter(b) && !is_number(b),
        |b| is_newline(b) || b == b'/',
    )
}

/// Flint's final regex on collapsed text: both case classes are `L|M` in
/// the reference, so their ordered greedy alternatives consume the same run.
fn match_flint(c: &[u8], i: usize, hi: usize) -> usize {
    let x = c[i];
    let prefix = !is_newline(x) && !is_letter(x) && !is_number(x);
    let start = i + usize::from(prefix);
    let n = run(c, start, hi, is_letter_or_mark);
    let end = if n > 0 {
        start + n
    } else {
        // A mark may be both prefix and word; the optional prefix backs off.
        i + run(c, i, hi, is_letter_or_mark)
    };
    if end > i {
        return end + contraction(c, end, hi, |k| c[k].to_ascii_lowercase()) - i;
    }
    let start = i + usize::from(x == b' ');
    let n = run(c, start, hi, is_punct_or_symbol);
    if n > 0 {
        let end = start + n;
        return end + run(c, end, hi, is_newline) - i;
    }
    match_space(c, i, hi)
}

/// `(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+` at `p`: a run of letters with their marks whose words a
/// single space may join — the `+` repeats the group over letters beside letters too, so
/// `hello world foo` is one word and any other codepoint between words ends the run. Its
/// length, 0 for none (a mark or a space is no start).
fn exaone_word(c: &[u8], p: usize, hi: usize) -> usize {
    if p >= hi || !is_letter(c[p]) {
        return 0;
    }
    let mut q = p + 1;
    loop {
        while q < hi && c[q] == MARK {
            q += 1;
        }
        if q < hi && is_letter(c[q]) {
            q += 1;
        } else if q + 1 < hi && c[q] == b' ' && is_letter(c[q + 1]) {
            q += 2;
        } else {
            return q - p;
        }
    }
}

/// The `exaone-moe` regex at `i`, the first of its alternatives that matches, under ECMAScript
/// semantics: a contraction of either case; the letter word of [`exaone_word`] behind one
/// optional character that is no `\r`, `\n`, letter or number (tried taken, then not); one
/// number; a symbol run behind an optional space with at most one `\r`, `\n` or `/` after it;
/// and the whitespace alternatives of [`match_space`], which `\s*[\r\n]` reads the same as
/// qwen2's `\s*[\r\n]+` (the greedy `\s*` backs off to the run's last newline either way).
fn match_exaone(c: &[u8], i: usize, hi: usize) -> usize {
    // `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`
    let n = contraction(c, i, hi, |k| c[k].to_ascii_lowercase());
    if n > 0 {
        return n;
    }

    // `[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+`
    let x = c[i];
    if !is_newline(x) && !is_letter(x) && !is_number(x) && i + 1 < hi {
        let n = exaone_word(c, i + 1, hi);
        if n > 0 {
            return 1 + n;
        }
    }
    let n = exaone_word(c, i, hi);
    if n > 0 {
        return n;
    }

    // `\p{N}`
    let n = match_number(c, i, hi, 1);
    if n > 0 {
        return n;
    }

    // ` ?[^\s\p{L}\p{N}]+[\r\n/]?`: one codepoint of the tail, not a run.
    let start = i + usize::from(x == b' ');
    if start < hi {
        let n = run(c, start, hi, is_other);
        if n > 0 {
            let end = start + n;
            let tail = usize::from(end < hi && (is_newline(c[end]) || c[end] == b'/'));
            return end + tail - i;
        }
    }

    // `\s*[\r\n]|\s+(?!\S)|\s+`
    match_space(c, i, hi)
}

/// Regex 2 of `deepseek-llm`, `\s?[A-Za-zµÀ-ÖØ-öø-ƺ…]+`: the class as the sorted, disjoint ranges
/// `(first, last)` its characters spell, a single character `(x, x)`.
const LLM_LETTERS: [(u32, u32); 87] = [
    (0x0041, 0x005A),
    (0x0061, 0x007A),
    (0x00B5, 0x00B5),
    (0x00C0, 0x00D6),
    (0x00D8, 0x00F6),
    (0x00F8, 0x01BA),
    (0x01BC, 0x01BF),
    (0x01C4, 0x0293),
    (0x0295, 0x02AF),
    (0x0370, 0x0373),
    (0x0376, 0x0376),
    (0x0377, 0x0377),
    (0x037B, 0x037D),
    (0x037F, 0x037F),
    (0x0386, 0x0386),
    (0x0388, 0x038A),
    (0x038C, 0x038C),
    (0x038E, 0x03A1),
    (0x03A3, 0x03F5),
    (0x03F7, 0x0481),
    (0x048A, 0x052F),
    (0x0531, 0x0556),
    (0x10A0, 0x10C5),
    (0x13A0, 0x13F5),
    (0x13F8, 0x13FD),
    (0x1C90, 0x1CBA),
    (0x1CBD, 0x1CBF),
    (0x1D00, 0x1D2B),
    (0x1D6B, 0x1D77),
    (0x1D79, 0x1D9A),
    (0x1E00, 0x1F15),
    (0x1F18, 0x1F1D),
    (0x1F20, 0x1F45),
    (0x1F48, 0x1F4D),
    (0x1F50, 0x1F57),
    (0x1F59, 0x1F59),
    (0x1F5B, 0x1F5B),
    (0x1F5D, 0x1F5D),
    (0x1F5F, 0x1F7D),
    (0x1F80, 0x1FB4),
    (0x1FB6, 0x1FBC),
    (0x1FBE, 0x1FBE),
    (0x1FC2, 0x1FC4),
    (0x1FC6, 0x1FCC),
    (0x1FD0, 0x1FD3),
    (0x1FD6, 0x1FDB),
    (0x1FE0, 0x1FEC),
    (0x1FF2, 0x1FF4),
    (0x1FF6, 0x1FFC),
    (0x2102, 0x2102),
    (0x2107, 0x2107),
    (0x210A, 0x2113),
    (0x2115, 0x2115),
    (0x2119, 0x211D),
    (0x2124, 0x2124),
    (0x2126, 0x2126),
    (0x2128, 0x2128),
    (0x212A, 0x212D),
    (0x212F, 0x2134),
    (0x2139, 0x2139),
    (0x213C, 0x213F),
    (0x2145, 0x2149),
    (0x214E, 0x214E),
    (0x2183, 0x2183),
    (0x2184, 0x2184),
    (0x2C00, 0x2C7B),
    (0x2C7E, 0x2CE4),
    (0x2CEB, 0x2CEE),
    (0x2CF2, 0x2CF2),
    (0x2CF3, 0x2CF3),
    (0xA640, 0xA66D),
    (0xA680, 0xA69B),
    (0xA722, 0xA76F),
    (0xA771, 0xA787),
    (0xA78B, 0xA78E),
    (0xAB70, 0xABBF),
    (0xFB00, 0xFB06),
    (0xFB13, 0xFB17),
    (0xFF21, 0xFF3A),
    (0xFF41, 0xFF5A),
    (0x10400, 0x1044F),
    (0x104B0, 0x104D3),
    (0x104D8, 0x104FB),
    (0x10C80, 0x10CB2),
    (0x10CC0, 0x10CF2),
    (0x118A0, 0x118DF),
    (0x1E900, 0x1E943),
];

/// Whether `cpt` is in the class of `deepseek-llm`'s regex 2 ([`LLM_LETTERS`]).
fn is_llm_letter(cpt: u32) -> bool {
    let i = LLM_LETTERS.partition_point(|&(_, last)| last < cpt);
    LLM_LETTERS.get(i).is_some_and(|&(first, _)| first <= cpt)
}

/// Whether `cpt` is in the class of `deepseek-llm`'s regex 3, `[!-/:-~！-／：-～‘-‟　-。]`: ASCII
/// punctuation, symbols and letters (the digits sit between its first two ranges), their fullwidth
/// forms, the quotation marks U+2018..=U+201F and U+3000..=U+3002.
fn is_llm_symbol(cpt: u32) -> bool {
    matches!(cpt, 0x21..=0x2F | 0x3A..=0x7E)
        || matches!(cpt, 0xFF01..=0xFF0F | 0xFF1A..=0xFF5E)
        || matches!(cpt, 0x2018..=0x201F | 0x3000..=0x3002)
}

/// Whether `cpt` is in the class of `deepseek-llm`'s regex 5, `[一-龥ࠀ-一가-퟿]`: its first two
/// ranges (U+4E00..=U+9FA5 and U+0800..=U+4E00) are one run, and the third is U+AC00..=U+D7FF.
fn is_llm_wide(cpt: u32) -> bool {
    matches!(cpt, 0x0800..=0x9FA5 | 0xAC00..=0xD7FF)
}

/// `[class]+` at `i`, under the reference's `std::wregex` reading (the module docs): the codepoints of
/// `class` that are not whitespace, `c` the collapsed bytes of `cpts`, whose 0x0B and ASCII
/// whitespace are the reference's `\s`. Its length, 0 for none.
fn match_llm_run(cpts: &[u32], c: &[u8], i: usize, hi: usize, class: fn(u32) -> bool) -> usize {
    (i..hi)
        .take_while(|&k| !is_space(c[k]) && class(cpts[k]))
        .count()
}

/// `\s?[class]+` at `i`: a whitespace codepoint first, and only when a run of `class` follows it
/// (a greedy `?` backs off when the run fails, and a whitespace codepoint is no member of `class`).
fn match_llm_spaced_run(
    cpts: &[u32],
    c: &[u8],
    i: usize,
    hi: usize,
    class: fn(u32) -> bool,
) -> usize {
    if is_space(c[i]) {
        let n = match_llm_run(cpts, c, i + 1, hi, class);
        if n > 0 {
            return 1 + n;
        }
    }
    match_llm_run(cpts, c, i, hi, class)
}

/// `\s+$` over each piece of `pieces` (lengths, in codepoints): the piece's trailing run of
/// whitespace is a piece of its own and the text before it another, and a piece with no
/// trailing whitespace stays as it is. `$` is the end of the piece, and the leftmost start that
/// reaches it is the run's first codepoint.
fn split_trailing_space(pieces: &[usize], out: &mut Vec<usize>, c: &[u8]) {
    out.clear();
    let mut lo = 0;
    for &len in pieces {
        let hi = lo + len;
        let tail = c[lo..hi].iter().rev().take_while(|&&x| is_space(x)).count();
        if tail == 0 || tail == len {
            out.push(len);
        } else {
            out.extend([len - tail, tail]);
        }
        lo = hi;
    }
}

/// The six regexes of `deepseek-llm` in turn over one text fragment, each re-splitting the
/// pieces of the one before it; the words' lengths come back in `s.a`.
fn split_deepseek_llm<'s>(cpts: &[u32], s: &'s mut Scratch) -> &'s [usize] {
    let c = &s.collapsed;

    s.a.clear();
    if !cpts.is_empty() {
        s.a.push(cpts.len());
    }
    // `[\r\n]`
    resplit(&s.a, &mut s.b, |i, _| usize::from(is_newline(c[i])));
    // `\s?[A-Za-zµÀ-ÖØ-öø-ƺ…]+`
    resplit(&s.b, &mut s.a, |i, hi| {
        match_llm_spaced_run(cpts, c, i, hi, is_llm_letter)
    });
    // `\s?[!-/:-~！-／：-～‘-‟　-。]+`
    resplit(&s.a, &mut s.b, |i, hi| {
        match_llm_spaced_run(cpts, c, i, hi, is_llm_symbol)
    });
    // `\s+$`
    split_trailing_space(&s.b, &mut s.a, c);
    // `[一-龥ࠀ-一가-퟿]+`
    resplit(&s.a, &mut s.b, |i, hi| {
        match_llm_run(cpts, c, i, hi, is_llm_wide)
    });
    // `\p{N}+`, over the collapsed bytes
    resplit(&s.b, &mut s.a, |i, hi| match_number(c, i, hi, usize::MAX));
    &s.a
}

/// Re-split every piece of `pieces` (lengths, in codepoints) with a matcher
/// `m(i, hi)` that returns the match length at `i` inside `[.., hi)`, 0 for
/// none. Unmatched runs become pieces of their own.
fn resplit(pieces: &[usize], out: &mut Vec<usize>, mut m: impl FnMut(usize, usize) -> usize) {
    out.clear();
    let mut lo = 0;
    for &len in pieces {
        let hi = lo + len;
        let mut gap = lo;
        let mut i = lo;
        while i < hi {
            let n = m(i, hi);
            if n == 0 {
                i += 1;
                continue;
            }
            if i > gap {
                out.push(i - gap);
            }
            out.push(n);
            i += n;
            gap = i;
        }
        if gap < hi {
            out.push(hi - gap);
        }
        lo = hi;
    }
}

/// Reusable buffers for [`split`].
#[derive(Default)]
pub(crate) struct Scratch {
    collapsed: Vec<u8>,
    a: Vec<usize>,
    b: Vec<usize>,
}

/// A vocabulary's pre-tokenizer, from `tokenizer.ggml.pre`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pre {
    /// `deepseek-v3`, `hunyuan-dense`, `joyai-llm`: three regexes in turn.
    DeepseekV3,
    /// `hy_v4`: [`Pre::DeepseekV3`]'s three regexes under the strict UTF-8 reader ([`Pre::strict_utf8`]) of the tree
    /// that reads the name (llama.cpp mainline, which carries the check; the oracle's ids of an overlong form are
    /// two replacement characters, where the older readers' are a NUL). Hy4's folder spells `deepseek-v3`'s
    /// `tokenizer.json` pipeline part for part (`hf::vocab::PRE`), so its Hugging Face reading is that one.
    HyV4,
    /// `deepseek-v3` and `hy_v4` as a Hugging Face `tokenizer.json` runs them: classes are Unicode 14.0's, and
    /// BPE skips a byte its vocabulary lacks. Never named in a header; a vocabulary with
    /// `tokenizer.bloomery.eog_token_ids` gets it.
    DeepseekV3Hf,
    /// `deepseek-llm`: six regexes in turn, five of them over the codepoints themselves.
    DeepseekLlm,
    /// `qwen2`, `solar-open`: the reference's hand-written splitter, one number
    /// a word. Solar's `tokenizer.json` carries qwen2's regex verbatim.
    Qwen2,
    /// `glm4`: the reference's llama3 splitter, qwen2's with up to three
    /// numbers a word.
    Glm4,
    /// `qwen35`: qwen2's regex with `\p{M}` joined to the letter classes,
    /// run as a regex, not a hand-written splitter.
    Qwen35,
    /// `qwen35` as a Hugging Face `tokenizer.json` runs it: contractions fold
    /// case by Unicode, classes are Unicode 14.0's, and BPE skips a byte its
    /// vocabulary lacks. Never named
    /// in a header; a vocabulary with `tokenizer.bloomery.eog_token_ids` gets it.
    Qwen35Hf,
    /// `qwen4`: `qwen35`'s regex under the strict UTF-8 reader ([`Pre::strict_utf8`]), and a word
    /// that is itself a token is taken whole ([`Pre::ignore_merges`]).
    Qwen4,
    /// `qwen4` as a Hugging Face `tokenizer.json` runs it: `qwen35`'s HF reading with
    /// [`Pre::ignore_merges`]. Never named in a header; a vocabulary with
    /// `tokenizer.bloomery.eog_token_ids` gets it.
    Qwen4Hf,
    /// `qwen2` as a Hugging Face `tokenizer.json` runs it: contractions fold case by Unicode,
    /// classes are Unicode 14.0's, and BPE skips a byte its vocabulary lacks. Never named in a
    /// header; a vocabulary with `tokenizer.bloomery.eog_token_ids` gets it.
    Qwen2Hf,
    /// `llama-bpe`, `lfm2`: the llama3 regex [`Pre::Glm4`] runs, and a word that is
    /// itself a token is taken whole ([`Pre::ignore_merges`]).
    Llama3,
    /// `lfm2`, `llama-bpe` and `glm4` as a Hugging Face `tokenizer.json` runs them: contractions fold case by Unicode,
    /// classes are Unicode 14.0's, and BPE skips a byte its vocabulary lacks; a word that is itself
    /// a token is still taken whole. Never named in a header; a vocabulary with
    /// `tokenizer.bloomery.eog_token_ids` gets it.
    Llama3Hf,
    /// `tekken`, `pixtral`: the reference's TEKKEN regex, run as a regex over the collapsed text,
    /// and a word that is itself a token is taken whole ([`Pre::ignore_merges`]).
    Tekken,
    /// `tekken-num3`: [`Pre::Tekken`]'s regex with the number run cut in words of three from its
    /// end, and a word that is itself a token is taken whole ([`Pre::ignore_merges`]).
    TekkenNum3,
    /// `tekken` as a Hugging Face `tokenizer.json` spells and runs it: the letter categories apart,
    /// `\p{M}` in the word classes, Unicode 14.0's classes, and BPE skips a byte its vocabulary
    /// lacks; a word that is itself a token is still taken whole. Never named in a header; a
    /// vocabulary with `tokenizer.bloomery.eog_token_ids` gets it.
    TekkenHf,
    /// `tekken-num3` as a `tekken.json` spells and runs it (Mistral 5's): [`Pre::TekkenHf`]'s
    /// category-spelled letters with the number run cut in words of three from its end, over
    /// Unicode 16.0.0's classes, as tiktoken has them. Never named in a header; a vocabulary with
    /// `tokenizer.bloomery.eog_token_ids` gets it.
    TekkenNum3Hf,
    /// `minimax-m2`: GPT4O's one regex, run as a regex over the collapsed text.
    MiniMaxM2,
    /// `gpt-4o`: [`Pre::MiniMaxM2`]'s regex under the name of a tree whose UTF-8 reader is the
    /// strict one ([`Pre::strict_utf8`]).
    Gpt4o,
    /// `inkling2` (and `gpt-4o` in an Inkling 2 file, [`Pre::of_name`]): GPT4O's regex as the
    /// tree that reads the Inkling 2 files runs it, with `\p{M}` beside `\p{L}` in the lookaheads,
    /// so a mark is a letter of either case ([`TekkenReference`]) and joins the word beside it;
    /// the contractions and the numbers in threes are [`Pre::MiniMaxM2`]'s.
    Inkling2,
    /// `minimax-m2` as a Hugging Face `tokenizer.json` spells and runs it: the letter
    /// categories apart, `\p{M}` in the word classes, and Unicode 14.0's classes. Never named
    /// in a header; a vocabulary with `tokenizer.bloomery.eog_token_ids` gets it.
    MiniMaxM2Hf,
    /// `gemma4`: runs of newlines and runs of the rest, over metaspace text.
    Gemma4,
    /// `raon`: the reference's hand-written splitter with the CJK run, the letter run joined by
    /// single spaces and the digits in threes from the end; the text is NFC-normalized first.
    Raon,
    /// `kimi-k2`: the reference's hand-written splitter with the Han run, the letter run with its
    /// contraction, digits in threes from the start, the punctuation run and the whitespace rules.
    KimiK2,
    /// `flint`: numbers, CJK, then the reference's collapsed case/mark regex.
    Flint,
    /// `exaone-moe`: the reference's one regex over the collapsed text — a letter word joined by
    /// single spaces, one number a word, a symbol run with one trailing `\r`, `\n` or `/` — run
    /// as a regex, not a hand-written splitter, and the model's NFC normalizer applied first
    /// ([`Pre::nfc`], the `raon` precedent).
    ExaoneMoe,
    /// `ernie5`: deepseek-v3's three regexes with the number run cut in words of three from its end
    /// (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`, [`Pre::TekkenNum3`]'s rule), as the reference writes it.
    Ernie5,
    /// `ernie5` as ERNIE's `tokenizer.json` spells and runs it: `Digits` cuts runs of numbers, the
    /// regexes over `\p{Nd}` cut a run of decimal digits in words of three from its end, and a
    /// number that is no decimal digit is a piece of its own ([`split_ernie5_hf`]); Unicode 14.0's
    /// classes in the word regex. Never named in a header; a vocabulary with
    /// `tokenizer.bloomery.eog_token_ids` gets it.
    Ernie5Hf,
    /// `bailingmoe2`: qwen2's splits under the strict UTF-8 reader ([`Pre::strict_utf8`]) of the tree
    /// that reads the name; its Hugging Face reading is [`Pre::Qwen2Hf`].
    BailingMoe2,
}

impl Pre {
    /// The names this crate runs, as `tokenizer.ggml.pre` spells them.
    pub(crate) const NAMES: [(&'static str, Pre); 26] = [
        ("deepseek-v3", Pre::DeepseekV3),
        ("hunyuan-dense", Pre::DeepseekV3),
        ("joyai-llm", Pre::DeepseekV3),
        ("hy_v4", Pre::HyV4),
        ("deepseek-llm", Pre::DeepseekLlm),
        ("qwen2", Pre::Qwen2),
        ("solar-open", Pre::Qwen2),
        ("glm4", Pre::Glm4),
        ("qwen35", Pre::Qwen35),
        ("qwen4", Pre::Qwen4),
        ("tekken", Pre::Tekken),
        ("tekken-num3", Pre::TekkenNum3),
        ("pixtral", Pre::Tekken),
        ("llama-bpe", Pre::Llama3),
        ("lfm2", Pre::Llama3),
        ("minimax-m2", Pre::MiniMaxM2),
        ("gpt-4o", Pre::Gpt4o),
        // llama.cpp reads `llama4` as `gpt-4o`, the same expression and flags.
        ("llama4", Pre::Gpt4o),
        ("inkling2", Pre::Inkling2),
        ("gemma4", Pre::Gemma4),
        ("raon", Pre::Raon),
        ("kimi-k2", Pre::KimiK2),
        ("flint", Pre::Flint),
        ("exaone-moe", Pre::ExaoneMoe),
        ("ernie5", Pre::Ernie5),
        ("bailingmoe2", Pre::BailingMoe2),
    ];

    /// The reading of this pre-tokenizer that runs as a Hugging Face `tokenizer.json` does, its
    /// own case; `None` for a name no folder's `tokenizer.json` spells.
    pub(crate) fn hf_reading(self) -> Option<Pre> {
        match self {
            Pre::DeepseekV3 | Pre::HyV4 => Some(Pre::DeepseekV3Hf),
            Pre::Qwen2 | Pre::BailingMoe2 => Some(Pre::Qwen2Hf),
            Pre::Qwen35 => Some(Pre::Qwen35Hf),
            Pre::Qwen4 => Some(Pre::Qwen4Hf),
            // GLM-5.4's `tokenizer.json` is Llama 3's pipeline, `ignore_merges` with it, though the
            // reference's `glm4` type runs merges on every word.
            Pre::Llama3 | Pre::Glm4 => Some(Pre::Llama3Hf),
            Pre::Tekken => Some(Pre::TekkenHf),
            Pre::TekkenNum3 => Some(Pre::TekkenNum3Hf),
            Pre::MiniMaxM2 | Pre::Gpt4o => Some(Pre::MiniMaxM2Hf),
            Pre::ExaoneMoe => Some(Pre::ExaoneMoe),
            Pre::Ernie5 => Some(Pre::Ernie5Hf),
            _ => None,
        }
    }

    /// The names in [`Pre::NAMES`] that have an HF reading, comma-separated.
    pub(crate) fn hf_names() -> String {
        let names: Vec<&str> = Self::NAMES
            .iter()
            .filter(|(_, pre)| pre.hf_reading().is_some())
            .map(|&(name, _)| name)
            .collect();
        names.join(", ")
    }

    /// Whether a word that is itself a vocabulary token is taken whole,
    /// before merges. Any pre can carry it; `llama-bpe`, `lfm2`, `tekken` and `tekken-num3` do,
    /// the first three in either reading.
    pub(crate) fn ignore_merges(self) -> bool {
        matches!(
            self,
            Pre::Llama3
                | Pre::Llama3Hf
                | Pre::Tekken
                | Pre::TekkenHf
                | Pre::TekkenNum3
                | Pre::TekkenNum3Hf
                | Pre::Qwen4
                | Pre::Qwen4Hf
        )
    }

    /// Whether the reference NFC-normalizes the text before this pre-tokenizer whatever the
    /// header's normalizer says: the Hugging Face tokenizer of `raon` applies it, and so does
    /// `exaone-moe`'s (the reference itself normalizes nothing on that path).
    pub(crate) fn nfc(self) -> bool {
        matches!(self, Pre::Raon | Pre::ExaoneMoe)
    }

    /// Whether the reference decodes UTF-8 strictly, independently of NFC.
    /// An overlong form is not a codepoint there; older readers accept it. The trees that read
    /// `gpt-4o`, `raon`, `flint`, `tekken` (every tree that maps `pixtral` to it has the check)
    /// `tekken-num3`, `kimi-k2` (read by the same mainline tree), `exaone-moe`, `hy_v4` and `bailingmoe2`
    /// (the tree that reads Ling 3.3 carries the check) reject it; the trees the other names' sets are read by (ik, the
    /// Solar-Open2 patch, mainline before the check) accept it.
    pub(crate) fn strict_utf8(self) -> bool {
        matches!(
            self,
            Pre::Raon
                | Pre::Flint
                | Pre::Gpt4o
                | Pre::Inkling2
                | Pre::Tekken
                | Pre::TekkenNum3
                | Pre::KimiK2
                | Pre::ExaoneMoe
                | Pre::HyV4
                | Pre::Ernie5
                | Pre::Qwen4
                | Pre::BailingMoe2
        )
    }

    /// How this pre-tokenizer's words are spelled in the vocabulary.
    pub(crate) fn spelling(self) -> Spelling {
        match self {
            Pre::Gemma4 => Spelling::Metaspace,
            Pre::DeepseekV3
            | Pre::DeepseekV3Hf
            | Pre::HyV4
            | Pre::DeepseekLlm
            | Pre::Qwen2
            | Pre::Glm4
            | Pre::Qwen35
            | Pre::Qwen35Hf
            | Pre::Qwen4
            | Pre::Qwen4Hf
            | Pre::Qwen2Hf
            | Pre::MiniMaxM2Hf
            | Pre::Llama3
            | Pre::Llama3Hf
            | Pre::Tekken
            | Pre::TekkenHf
            | Pre::TekkenNum3
            | Pre::TekkenNum3Hf
            | Pre::MiniMaxM2
            | Pre::Gpt4o
            | Pre::Inkling2
            | Pre::Raon
            | Pre::KimiK2
            | Pre::Flint
            | Pre::ExaoneMoe
            | Pre::Ernie5
            | Pre::Ernie5Hf
            | Pre::BailingMoe2 => Spelling::ByteLevel,
        }
    }
}

/// Split one text fragment, given as codepoints, into pre-tokenizer words
/// under `pre`; returns each word's length in codepoints, in order.
pub(crate) fn split<'s>(pre: Pre, cpts: &[u32], s: &'s mut Scratch) -> &'s [usize] {
    s.collapsed.clear();
    let class: fn(u32) -> u8 = match pre {
        Pre::Qwen35Hf
        | Pre::Qwen4Hf
        | Pre::Qwen2Hf
        | Pre::Llama3Hf
        | Pre::DeepseekV3Hf
        | Pre::Ernie5Hf => collapse_hf,
        Pre::MiniMaxM2Hf | Pre::TekkenHf => collapse_cased,
        Pre::TekkenNum3Hf => collapse_cased_tiktoken,
        _ => collapse,
    };
    s.collapsed.extend(cpts.iter().map(|&cp| class(cp)));
    match pre {
        Pre::DeepseekV3 | Pre::DeepseekV3Hf | Pre::HyV4 => {
            split_ordered(cpts, s, DigitRule::Front(3), match_word)
        }
        Pre::Ernie5 => split_ordered(cpts, s, DigitRule::ThreesFromEnd, match_word),
        Pre::Ernie5Hf => split_ernie5_hf(cpts, s),
        Pre::Flint => split_ordered(cpts, s, DigitRule::Front(3), match_flint),
        Pre::DeepseekLlm => split_deepseek_llm(cpts, s),
        Pre::Qwen2 | Pre::BailingMoe2 => {
            split_custom(cpts, &s.collapsed, 1, &mut s.b);
            &s.b
        }
        Pre::Glm4 | Pre::Llama3 => {
            split_custom(cpts, &s.collapsed, 3, &mut s.b);
            &s.b
        }
        Pre::Qwen35 | Pre::Qwen4 => split_qwen35(cpts, s, false),
        Pre::Qwen35Hf | Pre::Qwen4Hf => split_qwen35(cpts, s, true),
        Pre::Qwen2Hf => split_qwen2_hf(cpts, s, 1),
        Pre::Llama3Hf => split_qwen2_hf(cpts, s, 3),
        Pre::MiniMaxM2 | Pre::Gpt4o => split_cased::<M2Reference>(cpts, s, CasedShape::MINIMAX_M2),
        Pre::MiniMaxM2Hf => split_cased::<CasedHf>(cpts, s, CasedShape::MINIMAX_M2),
        Pre::Inkling2 => split_cased::<TekkenReference>(cpts, s, CasedShape::MINIMAX_M2),
        Pre::Tekken => split_cased::<TekkenReference>(cpts, s, CasedShape::TEKKEN),
        Pre::TekkenHf => split_cased::<CasedHf>(cpts, s, CasedShape::TEKKEN),
        Pre::TekkenNum3 => split_cased::<TekkenReference>(cpts, s, CasedShape::TEKKEN_NUM3),
        Pre::TekkenNum3Hf => split_cased::<CasedHf>(cpts, s, CasedShape::TEKKEN_NUM3),
        Pre::Gemma4 => {
            split_newlines(cpts, &mut s.b);
            &s.b
        }
        Pre::Raon => {
            split_raon(cpts, &s.collapsed, &mut s.b);
            &s.b
        }
        Pre::KimiK2 => {
            split_kimi_k2(cpts, &s.collapsed, &mut s.b);
            &s.b
        }
        Pre::ExaoneMoe => {
            split_one_piece(cpts.len(), s, match_exaone);
            &s.b
        }
    }
}

/// `unicode_regex_split_custom_raon` over one fragment: `cpts` its codepoints, `c` their
/// collapsed bytes; the words' lengths go to `out`. Each branch is the reference's, in its order.
fn split_raon(cpts: &[u32], c: &[u8], out: &mut Vec<usize>) {
    out.clear();
    let end = cpts.len();
    let cjk = |p: usize| p < end && is_cjk(cpts[p]);
    // The reference's flags read as empty past the fragment.
    let flag_letter = |p: usize| p < end && is_letter(c[p]);
    let letter = |p: usize| flag_letter(p) && !cjk(p);
    let mark = |p: usize| p < end && c[p] == MARK;
    let number = |p: usize| p < end && is_number(c[p]);
    let space = |p: usize| p < end && is_space(c[p]);
    let punct = |p: usize| p < end && !space(p) && !flag_letter(p) && !number(p);
    let mut pos = 0;
    while pos < end {
        let start = pos;
        let mut p = pos + usize::from(cpts[pos] == u32::from(b' '));
        if cjk(p) {
            // ` ?[CJK]+`
            while cjk(p) {
                p += 1;
            }
            pos = p;
        } else if letter(p) {
            // ` ?(letter mark*)+( (letter mark*)+)*`
            loop {
                p += 1;
                while mark(p) {
                    p += 1;
                }
                if letter(p) {
                    continue;
                }
                if p < end && cpts[p] == u32::from(b' ') && letter(p + 1) {
                    p += 1;
                    continue;
                }
                break;
            }
            pos = p;
        } else if number(pos) {
            // `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`.
            pos += DigitRule::ThreesFromEnd.at(c, pos, end);
        } else if punct(p) {
            // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
            while punct(p) {
                p += 1;
            }
            while p < end && (is_newline(c[p]) || cpts[p] == u32::from(b'/')) {
                p += 1;
            }
            pos = p;
        } else {
            // `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`
            p = pos;
            let mut last_newline = pos;
            while space(p) {
                if is_newline(c[p]) {
                    last_newline = p + 1;
                }
                p += 1;
            }
            pos = if last_newline > pos {
                last_newline
            } else if p > pos {
                if p < end && p - pos > 1 { p - 1 } else { p }
            } else {
                pos + 1
            };
        }
        out.push(pos - start);
    }
}

/// `unicode_cpt_is_han`: the reference's nine literal ranges, not the `\p{Han}` property. It counts
/// all of `U+F900..U+FAFF`, unassigned codepoints too, and has nothing from `U+30000` up. Its
/// extensions C to F are the one range `U+2A700..U+2EBEF` here.
fn is_han(cpt: u32) -> bool {
    matches!(
        cpt,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2EBEF
            | 0x2F800..=0x2FA1F
    )
}

/// `unicode_regex_split_custom_kimi_k2` over one fragment: `cpts` its codepoints, `c` their
/// collapsed bytes; the words' lengths go to `out`. Each branch is the reference's, in its order.
fn split_kimi_k2(cpts: &[u32], c: &[u8], out: &mut Vec<usize>) {
    out.clear();
    let end = cpts.len();
    // The reference's flags read as empty past the fragment.
    let han = |p: usize| p < end && is_han(cpts[p]);
    let flag_letter = |p: usize| p < end && is_letter(c[p]);
    let letter = |p: usize| flag_letter(p) && !han(p);
    let number = |p: usize| p < end && is_number(c[p]);
    let space = |p: usize| p < end && is_space(c[p]);
    let punct = |p: usize| p < end && !space(p) && !flag_letter(p) && !number(p);
    let mut pos = 0;
    while pos < end {
        let start = pos;
        let lead = usize::from(cpts[pos] == u32::from(b' '));
        if han(pos) {
            // `[\p{Han}]+`
            while han(pos) {
                pos += 1;
            }
        } else if letter(pos)
            || (!flag_letter(pos) && !number(pos) && !is_newline(c[pos]) && letter(pos + 1))
        {
            // `[^\r\n\p{L}\p{N}]?` (a mark is none of `\p{L}`), the letters that are not Han, and
            // the contraction: the run of letters is the same class whatever their case.
            pos += usize::from(!letter(pos));
            while letter(pos) {
                pos += 1;
            }
            // The reference's `unicode_tolower` maps no codepoint above U+007F to a letter of the
            // contractions, so the ASCII lowercase of the collapsed byte is its comparison.
            pos += contraction(c, pos, end, |k| c[k].to_ascii_lowercase());
        } else if number(pos) {
            // `\p{N}{1,3}`
            pos += DigitRule::Front(3).at(c, pos, end);
        } else if punct(pos + lead) {
            // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
            pos += lead;
            while punct(pos) {
                pos += 1;
            }
            while pos < end && is_newline(c[pos]) {
                pos += 1;
            }
        } else {
            // `\s*[\r\n]+`, `\s+(?!\S)`, `\s+`; no alternative: one codepoint.
            pos += match_space(c, pos, end).max(1);
        }
        out.push(pos - start);
    }
}

/// `unicode_regex_split_custom_newlines` over one fragment: alternating runs
/// of U+000A and of every other codepoint.
fn split_newlines(cpts: &[u32], out: &mut Vec<usize>) {
    out.clear();
    let mut pos = 0;
    while pos < cpts.len() {
        let newline = cpts[pos] == u32::from(b'\n');
        let n = cpts[pos..]
            .iter()
            .take_while(|&&c| (c == u32::from(b'\n')) == newline)
            .count();
        out.push(n);
        pos += n;
    }
}

/// One regex `m` over the collapsed bytes, the whole fragment of `len`
/// codepoints one piece, as the reference's fallback runs it: the words'
/// lengths go to `s.b`.
fn split_one_piece(len: usize, s: &mut Scratch, mut m: impl FnMut(&[u8], usize, usize) -> usize) {
    s.a.clear();
    if len > 0 {
        s.a.push(len);
    }
    let c = &s.collapsed;
    resplit(&s.a, &mut s.b, |i, hi| m(c, i, hi));
}

/// The lowercase ASCII letter a contraction compares the codepoint at `k` with: its ASCII
/// lowercase, and under Hugging Face's Unicode folding (`hf`) `ſ` as `s`.
fn fold_at(cpts: &[u32], c: &[u8], k: usize, hf: bool) -> u8 {
    if hf && cpts[k] == 0x17F {
        b's'
    } else {
        c[k].to_ascii_lowercase()
    }
}

/// [`split`] for [`Pre::Qwen35`], and with `hf` for [`Pre::Qwen35Hf`]: its one
/// regex over the collapsed bytes.
fn split_qwen35<'s>(cpts: &[u32], s: &'s mut Scratch, hf: bool) -> &'s [usize] {
    split_one_piece(cpts.len(), s, |c, i, hi| {
        match_qwen(
            c,
            i,
            hi,
            |k| fold_at(cpts, c, k, hf),
            is_letter_or_mark,
            is_other_qwen35,
            1,
        )
    });
    &s.b
}

/// [`split`] for [`Pre::Qwen2Hf`] (`digits` 1) and [`Pre::Llama3Hf`] (`digits` 3): the `qwen2`
/// regex, or its llama3 form, over the collapsed bytes, contractions folded as Hugging Face's.
fn split_qwen2_hf<'s>(cpts: &[u32], s: &'s mut Scratch, digits: usize) -> &'s [usize] {
    split_one_piece(cpts.len(), s, |c, i, hi| {
        match_qwen(
            c,
            i,
            hi,
            |k| fold_at(cpts, c, k, true),
            is_letter,
            is_other,
            digits,
        )
    });
    &s.b
}

/// [`split`] for [`Pre::MiniMaxM2`] (`shape` [`CasedShape::MINIMAX_M2`]) and [`Pre::Tekken`]
/// (`shape` [`CasedShape::TEKKEN`]), and with the reading `K` for [`Pre::MiniMaxM2Hf`] and
/// [`Pre::TekkenHf`]: their one regex over the collapsed bytes.
fn split_cased<'s, K: CasedLetters>(
    cpts: &[u32],
    s: &'s mut Scratch,
    shape: CasedShape,
) -> &'s [usize] {
    split_one_piece(cpts.len(), s, |c, i, hi| {
        match_cased_words::<K>(c, i, hi, shape, |k| fold_at(cpts, c, k, K::HF))
    });
    &s.b
}

/// Numbers (`digits`), then CJK, then the vocabulary's final word regex, each pass
/// re-splitting only the pieces the previous pass left.
fn split_ordered<'s>(
    cpts: &[u32],
    s: &'s mut Scratch,
    digits: DigitRule,
    word: impl Fn(&[u8], usize, usize) -> usize,
) -> &'s [usize] {
    let c = &s.collapsed;

    s.a.clear();
    if !cpts.is_empty() {
        s.a.push(cpts.len());
    }
    resplit(&s.a, &mut s.b, |i, hi| digits.at(c, i, hi));
    resplit(&s.b, &mut s.a, |i, hi| {
        cpts[i..hi].iter().take_while(|&&cp| is_cjk(cp)).count()
    });
    resplit(&s.a, &mut s.b, |i, hi| word(c, i, hi));
    &s.b
}
/// The codepoints Hugging Face's `Digits` pre-tokenizer cuts out as a number (Rust's
/// `char::is_numeric`: `Nd`, `Nl` and `No`), as `(first, last)` runs in order.
static ERNIE_NUMERIC: [(u32, u32); 146] = [
    (0x0030, 0x0039),
    (0x00B2, 0x00B3),
    (0x00B9, 0x00B9),
    (0x00BC, 0x00BE),
    (0x0660, 0x0669),
    (0x06F0, 0x06F9),
    (0x07C0, 0x07C9),
    (0x0966, 0x096F),
    (0x09E6, 0x09EF),
    (0x09F4, 0x09F9),
    (0x0A66, 0x0A6F),
    (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F),
    (0x0B72, 0x0B77),
    (0x0BE6, 0x0BF2),
    (0x0C66, 0x0C6F),
    (0x0C78, 0x0C7E),
    (0x0CE6, 0x0CEF),
    (0x0D58, 0x0D5E),
    (0x0D66, 0x0D78),
    (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59),
    (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F33),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x137C),
    (0x16EE, 0x16F0),
    (0x17E0, 0x17E9),
    (0x17F0, 0x17F9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19DA),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2150, 0x2182),
    (0x2185, 0x2189),
    (0x2460, 0x249B),
    (0x24EA, 0x24FF),
    (0x2776, 0x2793),
    (0x2CFD, 0x2CFD),
    (0x3007, 0x3007),
    (0x3021, 0x3029),
    (0x3038, 0x303A),
    (0x3192, 0x3195),
    (0x3220, 0x3229),
    (0x3248, 0x324F),
    (0x3251, 0x325F),
    (0x3280, 0x3289),
    (0x32B1, 0x32BF),
    (0xA620, 0xA629),
    (0xA6E6, 0xA6EF),
    (0xA830, 0xA835),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xFF10, 0xFF19),
    (0x10107, 0x10133),
    (0x10140, 0x10178),
    (0x1018A, 0x1018B),
    (0x102E1, 0x102FB),
    (0x10320, 0x10323),
    (0x10341, 0x10341),
    (0x1034A, 0x1034A),
    (0x103D1, 0x103D5),
    (0x104A0, 0x104A9),
    (0x10858, 0x1085F),
    (0x10879, 0x1087F),
    (0x108A7, 0x108AF),
    (0x108FB, 0x108FF),
    (0x10916, 0x1091B),
    (0x109BC, 0x109BD),
    (0x109C0, 0x109CF),
    (0x109D2, 0x109FF),
    (0x10A40, 0x10A48),
    (0x10A7D, 0x10A7E),
    (0x10A9D, 0x10A9F),
    (0x10AEB, 0x10AEF),
    (0x10B58, 0x10B5F),
    (0x10B78, 0x10B7F),
    (0x10BA9, 0x10BAF),
    (0x10CFA, 0x10CFF),
    (0x10D30, 0x10D39),
    (0x10D40, 0x10D49),
    (0x10E60, 0x10E7E),
    (0x10F1D, 0x10F26),
    (0x10F51, 0x10F54),
    (0x10FC5, 0x10FCB),
    (0x11052, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x111E1, 0x111F4),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x116D0, 0x116E3),
    (0x11730, 0x1173B),
    (0x118E0, 0x118F2),
    (0x11950, 0x11959),
    (0x11BF0, 0x11BF9),
    (0x11C50, 0x11C6C),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11DE0, 0x11DE9),
    (0x11F50, 0x11F59),
    (0x11FC0, 0x11FD4),
    (0x12400, 0x1246E),
    (0x16130, 0x16139),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x16B5B, 0x16B61),
    (0x16D70, 0x16D79),
    (0x16E80, 0x16E96),
    (0x16FF4, 0x16FF6),
    (0x1CCF0, 0x1CCF9),
    (0x1D2C0, 0x1D2D3),
    (0x1D2E0, 0x1D2F3),
    (0x1D360, 0x1D378),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E5F1, 0x1E5FA),
    (0x1E8C7, 0x1E8CF),
    (0x1E950, 0x1E959),
    (0x1EC71, 0x1ECAB),
    (0x1ECAD, 0x1ECAF),
    (0x1ECB1, 0x1ECB4),
    (0x1ED01, 0x1ED2D),
    (0x1ED2F, 0x1ED3D),
    (0x1F100, 0x1F10C),
    (0x1FBF0, 0x1FBF9),
];

/// The codepoints `\p{Nd}` matches in a Hugging Face regex, as `(first, last)` runs in order.
static ERNIE_DECIMAL: [(u32, u32); 71] = [
    (0x0030, 0x0039),
    (0x0660, 0x0669),
    (0x06F0, 0x06F9),
    (0x07C0, 0x07C9),
    (0x0966, 0x096F),
    (0x09E6, 0x09EF),
    (0x0A66, 0x0A6F),
    (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F),
    (0x0BE6, 0x0BEF),
    (0x0C66, 0x0C6F),
    (0x0CE6, 0x0CEF),
    (0x0D66, 0x0D6F),
    (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59),
    (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F29),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x17E0, 0x17E9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19D9),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0xA620, 0xA629),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xFF10, 0xFF19),
    (0x104A0, 0x104A9),
    (0x10D30, 0x10D39),
    (0x10D40, 0x10D49),
    (0x11066, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x116D0, 0x116E3),
    (0x11730, 0x11739),
    (0x118E0, 0x118E9),
    (0x11950, 0x11959),
    (0x11BF0, 0x11BF9),
    (0x11C50, 0x11C59),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11F50, 0x11F59),
    (0x16130, 0x16139),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x16D70, 0x16D79),
    (0x1CCF0, 0x1CCF9),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E5F1, 0x1E5FA),
    (0x1E950, 0x1E959),
    (0x1FBF0, 0x1FBF9),
];

/// Whether `cpt` is in the sorted `(first, last)` runs.
fn in_runs(runs: &[(u32, u32)], cpt: u32) -> bool {
    let i = runs.partition_point(|&(_, last)| last < cpt);
    runs.get(i).is_some_and(|&(first, _)| first <= cpt)
}

/// `ernie5` as ERNIE's `tokenizer.json` runs it, five passes each re-splitting the pieces the
/// last left: `Digits` cuts runs of numbers (`Nd`, `Nl`, `No`) from the rest; the three regexes
/// over `\p{Nd}` that follow cut each run of decimal digits in words of three from its end, the
/// first one the shorter, and leave a number that is no decimal digit (`²`, `½`, `Ⅷ`) a piece of
/// its own; then deepseek-v3's CJK run and word regex.
fn split_ernie5_hf<'s>(cpts: &[u32], s: &'s mut Scratch) -> &'s [usize] {
    let c = &s.collapsed;

    s.a.clear();
    if !cpts.is_empty() {
        s.a.push(cpts.len());
    }
    resplit(&s.a, &mut s.b, |i, hi| {
        cpts[i..hi]
            .iter()
            .take_while(|&&cp| in_runs(&ERNIE_NUMERIC, cp))
            .count()
    });
    resplit(&s.b, &mut s.a, |i, hi| {
        let n = cpts[i..hi]
            .iter()
            .take_while(|&&cp| in_runs(&ERNIE_DECIMAL, cp))
            .count();
        match n % 3 {
            0 if n == 0 => 0,
            0 => 3,
            first => first,
        }
    });
    resplit(&s.a, &mut s.b, |i, hi| {
        cpts[i..hi].iter().take_while(|&&cp| is_cjk(cp)).count()
    });
    resplit(&s.b, &mut s.a, |i, hi| match_word(c, i, hi));
    &s.a
}

/// `unicode_regex_split_custom_qwen2` (`digits` 1) or `_llama3` (`digits` 3)
/// over one fragment: `cpts` its codepoints, `c` their collapsed bytes; the
/// words' lengths go to `out`. Each branch is the reference's, in its order,
/// and names the alternative it stands for.
fn split_custom(cpts: &[u32], c: &[u8], digits: usize, out: &mut Vec<usize>) {
    out.clear();
    let end = cpts.len();
    let letter = |p: usize| p < end && is_letter(c[p]);
    let number = |p: usize| p < end && is_number(c[p]);
    let space = |p: usize| p < end && is_space(c[p]);
    // `[^\s\p{L}\p{N}]` with the reference's "has a flag": true inside the
    // fragment, false past its end.
    let other = |p: usize| p < end && is_other(c[p]);
    let lower = |p: usize| {
        cpts.get(p).map(|&x| {
            if (0x41..=0x5A).contains(&x) {
                x + 0x20
            } else {
                x
            }
        })
    };
    let (mut pos, mut prev) = (0usize, 0usize);
    let mut word = |to: usize, prev: &mut usize| {
        if to > *prev {
            out.push(to - *prev);
        }
        *prev = to;
    };
    while pos < end {
        let cpt = cpts[pos];
        // `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
        if cpt == u32::from(b'\'') && pos + 1 < end {
            let next = lower(pos + 1);
            if b"stmd".iter().any(|&x| next == Some(u32::from(x))) {
                pos += 2;
                word(pos, &mut prev);
                continue;
            }
            if pos + 2 < end {
                let pair = (next, lower(pos + 2));
                let is = |a: u8, b: u8| pair == (Some(u32::from(a)), Some(u32::from(b)));
                if is(b'r', b'e') || is(b'v', b'e') || is(b'l', b'l') {
                    pos += 3;
                    word(pos, &mut prev);
                    continue;
                }
            }
        }
        // `[^\r\n\p{L}\p{N}]?\p{L}+`
        if !is_newline(c[pos]) && !number(pos) && (letter(pos) || letter(pos + 1)) {
            pos += 1;
            while letter(pos) {
                pos += 1;
            }
            word(pos, &mut prev);
            continue;
        }
        // `\p{N}` (qwen2) or `\p{N}{1,3}` (glm4): up to `digits` numbers.
        if number(pos) {
            let start = pos;
            while pos - start < digits && number(pos) {
                pos += 1;
            }
            word(pos, &mut prev);
            continue;
        }
        // `<space>?[^\s\p{L}\p{N}]+[\r\n]*`: a space counts only when what
        // follows it is such a codepoint or the fragment's end.
        let lead = cpt == u32::from(b' ');
        let at = if lead { pos + 1 } else { pos };
        if at >= end || other(at) {
            pos = at;
            while other(pos) {
                pos += 1;
            }
            while pos < end && is_newline(c[pos]) {
                pos += 1;
            }
            word(pos, &mut prev);
            continue;
        }
        let mut n = 0;
        let mut last_newline = None;
        while space(pos + n) {
            if is_newline(c[pos + n]) {
                last_newline = Some(pos + n + 1);
            }
            n += 1;
        }
        // `\s*[\r\n]+`
        if let Some(to) = last_newline {
            pos = to;
            word(pos, &mut prev);
            continue;
        }
        // `\s+(?!\S)`: all but the last of a run that does not end the fragment.
        if n > 1 && pos + n < end {
            pos += n - 1;
            word(pos, &mut prev);
            continue;
        }
        // `\s+`
        if n > 0 {
            pos += n;
            word(pos, &mut prev);
            continue;
        }
        // No alternative: one codepoint.
        pos += 1;
        word(pos, &mut prev);
    }
}

#[cfg(test)]
mod tests {
    use super::{LLM_LETTERS, Pre, Scratch, is_llm_letter, is_llm_symbol, is_llm_wide, split};

    /// Every name the table runs is one the crate says it runs and the
    /// refusal of another lists.
    #[test]
    fn names_have_one_table() {
        let refusal = crate::Error::UnsupportedPre("o200k_harmony".to_string()).to_string();
        for (name, _) in Pre::NAMES {
            assert!(crate::runs_pre_tokenizer(name), "{name}");
            assert!(refusal.contains(name), "{name} not in: {refusal}");
        }
        assert!(!crate::runs_pre_tokenizer("o200k_harmony"));
    }

    /// `solar-open` runs the qwen2 splitter: Solar-Open2's `tokenizer.json`
    /// pre-tokenizer is qwen2's regex, character for character.
    #[test]
    fn solar_open_is_qwen2() {
        assert_eq!(crate::named(&Pre::NAMES, "solar-open"), Some(Pre::Qwen2));
    }

    /// `hy_v4` is a row of its own (the UTF-8 reader of its tree is the strict one) that runs the
    /// deepseek-v3 splitter: the reference maps the name to the same three regexes. FAIL-first: a row
    /// that runs another splitter fails the words, one on the lenient reader fails `strict_utf8`.
    #[test]
    fn hy_v4_is_deepseek_v3_with_the_strict_reader() {
        assert_eq!(crate::named(&Pre::NAMES, "hy_v4"), Some(Pre::HyV4));
        assert!(crate::runs_pre_tokenizer("hy_v4"));
        assert!(Pre::HyV4.strict_utf8());
        assert!(!Pre::DeepseekV3.strict_utf8());
        // PIN(2026-12-24): was `None` while no folder map wrote the name. The folder's three regexes
        // and its ByteLevel are the `deepseek-v3` row's, held equal by `hf::vocab`'s one macro.
        assert_eq!(Pre::HyV4.hf_reading(), Pre::DeepseekV3.hf_reading());
        assert_eq!(Pre::HyV4.hf_reading(), Some(Pre::DeepseekV3Hf));
        for text in [
            "Hello, world! It's 12345 x1234y",
            "한국어 문장 中文123 日本語カタカナ ｶﾀｶﾅ",
            "  lead\n\n  trail \t x",
            "fn main() { a->b; }",
        ] {
            assert_eq!(
                words(Pre::HyV4, text),
                words(Pre::DeepseekV3, text),
                "{text:?}"
            );
        }
        assert_eq!(words(Pre::HyV4, "12345"), ["123", "45"]);
    }

    /// `lfm2` runs the llama3 splitter: mainline maps `tokenizer.ggml.pre = lfm2` to its
    /// Llama-3 expression with `ignore_merges`, which `Pre::Llama3` is. LFM3's header spells it
    /// so. FAIL-first: a row that names another splitter, or none, fails it.
    #[test]
    fn lfm2_is_llama3() {
        assert_eq!(crate::named(&Pre::NAMES, "lfm2"), Some(Pre::Llama3));
        assert!(crate::runs_pre_tokenizer("lfm2"));
    }

    /// `llama-bpe` is `lfm2`'s splitter under its own name: llama.cpp maps both names to its
    /// llama3 type, with `ignore_merges`. Llama 3's header spells it so. FAIL-first: a row that
    /// names another splitter, or none, fails it.
    #[test]
    fn llama_bpe_is_llama3() {
        assert_eq!(crate::named(&Pre::NAMES, "llama-bpe"), Some(Pre::Llama3));
        assert!(crate::runs_pre_tokenizer("llama-bpe"));
    }

    /// `gpt-4o` is a row of its own (the UTF-8 reader of its tree is the strict one) that runs the
    /// minimax-m2 splitter: the reference maps both names to GPT4O's one expression, so Muse
    /// Spark's `gpt-4o` header splits as `minimax-m2`'s does. `minimax_m2_cases` runs its whole
    /// table under both rows. FAIL-first: a `gpt-4o` row that runs another splitter fails that
    /// table.
    #[test]
    fn gpt_4o_is_minimax_m2() {
        assert_eq!(crate::named(&Pre::NAMES, "gpt-4o"), Some(Pre::Gpt4o));
    }

    /// `inkling2` is a row of its own: the reference maps it to the GPT4O expression of the tree
    /// that reads the Inkling 2 files, which has `\p{M}` in its lookaheads (`gpt-4o` of an older
    /// tree has not). FAIL-first: with the row on `Pre::Gpt4o` the mark rows of
    /// `inkling2_marks_are_letters` fail, and so does the Mini's id gate.
    #[test]
    fn inkling2_is_its_own_row() {
        assert_eq!(crate::named(&Pre::NAMES, "inkling2"), Some(Pre::Inkling2));
        assert!(crate::runs_pre_tokenizer("inkling2"));
        assert_eq!(Pre::Inkling2.hf_reading(), None);
        assert!(Pre::Inkling2.strict_utf8());
    }

    /// The Inkling 2 splitter is `minimax-m2`'s with a mark a letter of either case, as the tree's
    /// `[\p{L}\p{M}]` lookaheads make it: a mark joins the letters beside it, a lone mark is a
    /// word, and everything else splits as `minimax-m2` does. Derived by hand from the regex.
    /// FAIL-first: with `Pre::Inkling2` on `M2Reference` the mark rows fail.
    #[test]
    fn inkling2_marks_are_letters() {
        let cases: &[(&str, &[&str])] = &[
            ("e\u{301}x", &["e\u{301}x"]),
            ("\u{301}.", &["\u{301}", "."]),
            ("a \u{301}b", &["a", " \u{301}b"]),
            ("नमस्ते दुनिया", &["नमस्ते", " दुनिया"]),
            ("HelloWorld", &["Hello", "World"]),
            ("1234567", &["123", "456", "7"]),
            ("it's", &["it's"]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::Inkling2, text), want, "{text:?}");
        }
    }

    fn words(pre: Pre, text: &str) -> Vec<String> {
        let cpts: Vec<u32> = text.chars().map(u32::from).collect();
        let mut s = Scratch::default();
        let mut at = 0;
        split(pre, &cpts, &mut s)
            .iter()
            .map(|&n| {
                let w: String = text.chars().skip(at).take(n).collect();
                at += n;
                w
            })
            .collect()
    }

    /// Hand-derived pieces of the ordered program, including piece-local
    /// whitespace/contractions and the reference's loss of case distinctions.
    #[test]
    fn flint_ordered_splits() {
        let cases: &[(&str, &[&str])] = &[
            ("1234567", &["123", "456", "7"]),
            ("abc1234def", &["abc", "123", "4", "def"]),
            ("x²³ ١٢٣٤", &["x", "²³", " ", "١٢٣", "٤"]),
            (" 12345 ", &[" ", "123", "45", " "]),
            ("a中b", &["a", "中", "b"]),
            (" 日本語テストabc", &[" ", "日本語テスト", "abc"]),
            ("a \t中b", &["a", " \t", "中", "b"]),
            ("中'RE", &["中", "'RE"]),
            ("中\u{301}A", &["中", "\u{301}A"]),
            // These are the literal CJK ranges, not every Han character.
            ("\u{4e00}A\u{9fa5}B", &["\u{4e00}", "A", "\u{9fa5}", "B"]),
            ("\u{9fa6}A", &["\u{9fa6}A"]),
            ("\u{3040}A\u{30ff}B", &["\u{3040}", "A", "\u{30ff}", "B"]),
            ("HelloWorld", &["HelloWorld"]),
            ("iPhone ÜBERüber", &["iPhone", " ÜBERüber"]),
            ("A\u{301}B", &["A\u{301}B"]),
            (".\u{301}a", &[".\u{301}a"]),
            ("\u{301}.", &["\u{301}", "."]),
            ("it'sa WE'RE", &["it's", "a", " WE'RE"]),
            ("can't've", &["can't", "'ve"]),
            ("x'ſy", &["x", "'ſy"]),
            ("rock'n'roll", &["rock", "'n", "'roll"]),
            ("x/\n/y", &["x", "/\n", "/y"]),
            ("x = y;", &["x", " =", " y", ";"]),
            ("a  b", &["a", " ", " b"]),
            ("a \r\n b", &["a", " \r\n", " b"]),
            ("a\u{a0}\u{a0}b", &["a", "\u{a0}", "\u{a0}b"]),
            ("end \t", &["end", " \t"]),
            (" \n\t", &[" \n", "\t"]),
            // Unmatched runs are retained, not treated as punctuation.
            ("\0\0.", &["\0\0", "."]),
            ("", &[]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::Flint, text), want, "{text:?}");
        }
    }

    /// `deepseek-llm` is a row of its own: the reference maps the name to its DEEPSEEK_LLM type,
    /// whose six regexes `deepseek_llm_cases` runs. No folder's `tokenizer.json` spells that
    /// pipeline, so it has no Hugging Face reading and the explicit stop list refuses it by
    /// name. FAIL-first: a row that names another splitter, or a reading that is invented, fails.
    #[test]
    fn deepseek_llm_is_a_row_with_no_hf_reading() {
        assert_eq!(
            crate::named(&Pre::NAMES, "deepseek-llm"),
            Some(Pre::DeepseekLlm)
        );
        assert!(crate::runs_pre_tokenizer("deepseek-llm"));
        assert_eq!(Pre::DeepseekLlm.hf_reading(), None);
        assert!(!Pre::hf_names().contains("deepseek-llm"));
        assert!(!Pre::DeepseekLlm.ignore_merges() && !Pre::DeepseekLlm.nfc());
        assert!(!Pre::DeepseekLlm.strict_utf8());
    }

    /// The six regexes of `deepseek-llm` in turn, each case's pieces derived by hand from the
    /// regexes (the reference's `std::wregex` for the first five, over codepoints whose
    /// non-ASCII whitespace is `\s`; the collapsed text for `\p{N}+`). Each case names what it
    /// holds: a letter run takes one leading whitespace, regex 3's class holds the ASCII letters
    /// and so cuts a piece at its non-ASCII letters, `\r` and `\n` are pieces of their own, a
    /// piece's trailing whitespace is a piece, a CJK run takes no leading space, a run of numbers
    /// is not cut in words, and a whitespace codepoint is no member of a class that spans it.
    #[test]
    fn deepseek_llm_cases() {
        let cases: &[(&str, &[&str])] = &[
            // Regex 2: `\s?` and a run of letters.
            ("Hello world", &["Hello", " world"]),
            ("a  b", &["a", " ", " b"]),
            ("\tfoo", &["\tfoo"]),
            ("a\u{a0}b", &["a", "\u{a0}b"]),
            ("don't", &["don", "'", "t"]),
            ("x = y;", &["x", " =", " y", ";"]),
            // Regex 3 cuts a piece at its non-ASCII letters: `:-~` holds the ASCII letters.
            ("Ωmega", &["Ω", "mega"]),
            ("x éa", &["x", " é", "a"]),
            // Regex 1: a newline or a carriage return is a piece of one codepoint.
            ("a\r\nb", &["a", "\r", "\n", "b"]),
            ("\n\nHello", &["\n", "\n", "Hello"]),
            ("  \n x", &["  ", "\n", " x"]),
            // Regex 4: a piece's trailing whitespace is a piece.
            ("foo  ", &["foo", "  "]),
            ("你好  ", &["你好", "  "]),
            ("你好\u{3000}", &["你好", "\u{3000}"]),
            ("你好  吗", &["你好", "  ", "吗"]),
            // Only a piece's end: a codepoint no other regex takes keeps its inner whitespace.
            ("😀 😀", &["😀 😀"]),
            ("😀 😀 ", &["😀 😀", " "]),
            ("😀  x", &["😀", " ", " x"]),
            ("¿ \t", &["¿", " \t"]),
            // Regex 5: a CJK run, with no leading space of its own.
            ("a中文b", &["a", "中文", "b"]),
            (" 你", &[" ", "你"]),
            ("Hello, 世界!", &["Hello", ",", " ", "世界", "!"]),
            ("你好！ 再见。", &["你好", "！", " ", "再见", "。"]),
            // U+3000 and the U+2000 spaces are inside regex 5's range and regex 3's, and are
            // whitespace in the reference's wregex text: no member of either class.
            ("你\u{3000}好", &["你", "\u{3000}", "好"]),
            ("你\u{2003}好", &["你", "\u{2003}", "好"]),
            ("，\u{3000}、", &["，", "\u{3000}", "、"]),
            // Regex 6: a run of numbers, in any script, is one piece whatever its length.
            ("1234567", &["1234567"]),
            ("abc123def", &["abc", "123", "def"]),
            ("x²³ ١٢٣٤4", &["x", "²³", " ", "١٢٣٤4"]),
            ("", &[]),
        ];
        for &(text, want) in cases {
            let got = words(Pre::DeepseekLlm, text);
            assert_eq!(got, want, "{text:?}");
            assert_eq!(got.concat(), text, "the pieces tile {text:?}");
        }
    }

    /// The codepoints a class spec spells, as the reference's `std::wregex` reads a bracket
    /// expression of single characters and `x-y` ranges.
    fn class_members(spec: &str) -> Vec<bool> {
        let chars: Vec<char> = spec.chars().collect();
        let mut member = vec![false; 0x11_0000];
        let mut i = 0;
        while i < chars.len() {
            let (first, last, used) = match chars.get(i + 1) {
                Some('-') if i + 2 < chars.len() => (chars[i], chars[i + 2], 3),
                _ => (chars[i], chars[i], 1),
            };
            assert!(first <= last, "range {first:?}-{last:?} of {spec:?}");
            member[first as usize..=last as usize].fill(true);
            i += used;
        }
        member
    }

    /// The three classes of `deepseek-llm` equal the bracket expressions the reference spells,
    /// on every codepoint: regex 2's 87-range list (as ik's source writes it), regex 3's and
    /// regex 5's. The characters whose NFC form is another codepoint (U+1F7D, U+1FBE, U+1FD3,
    /// U+1FDB, U+2126, U+212A), U+3000 and the ends U+0800 and U+D7FF are written as escapes, so
    /// no editor can change what is compared. FAIL-first: a range off by one codepoint, or one
    /// dropped, fails.
    #[test]
    fn deepseek_llm_classes_are_the_references() {
        const LETTERS: &str = "A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-\u{1F7D}ᾀ-ᾴᾶ-ᾼ\u{1FBE}ῂ-ῄῆ-ῌῐ-\u{1FD3}ῖ-\u{1FDB}ῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤ\u{2126}ℨ\u{212A}-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃";
        const SYMBOLS: &str = "!-/:-~！-／：-～‘-‟\u{3000}-。";
        const WIDE: &str = "一-龥\u{800}-一가-\u{D7FF}";
        for (name, spec, class) in [
            ("regex 2", LETTERS, is_llm_letter as fn(u32) -> bool),
            ("regex 3", SYMBOLS, is_llm_symbol),
            ("regex 5", WIDE, is_llm_wide),
        ] {
            let member = class_members(spec);
            for (cpt, &want) in member.iter().enumerate() {
                assert_eq!(class(cpt as u32), want, "{name}: U+{cpt:04X}");
            }
        }
        // The table is what `partition_point` needs: ascending and disjoint.
        for pair in LLM_LETTERS.windows(2) {
            assert!(pair[0].0 <= pair[0].1 && pair[0].1 < pair[1].0, "{pair:?}");
        }
    }

    /// The qwen2 splitter's alternatives, one case each, as its reference
    /// function splits them: contractions case-blind, one digit per word, a
    /// leading space or symbol taken by a word, a space kept before
    /// punctuation, whitespace runs backing off before a word.
    #[test]
    fn qwen2_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("it's", &["it", "'s"]),
            ("IT'S", &["IT", "'S"]),
            ("we'RE", &["we", "'RE"]),
            ("1234", &["1", "2", "3", "4"]),
            (" 12", &[" ", "1", "2"]),
            ("a  b", &["a", " ", " b"]),
            ("hello\n\nworld", &["hello", "\n\n", "world"]),
            ("x = y;", &["x", " =", " y", ";"]),
            ("end ", &["end", " "]),
            ("(foo)", &["(foo", ")"]),
            ("Ünïcödé тест", &["Ünïcödé", " тест"]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::Qwen2, text), want, "{text:?}");
        }
    }

    /// The raon splitter's alternatives, one case each, as its reference function splits them: a
    /// space may join two letter runs but not a letter run and a number, a mark stays with its
    /// letter, Han and kana split from the Latin and Hangul letters that touch them, digits are cut
    /// in threes from the run's end, a slash or newline after punctuation joins it, and a whitespace
    /// run gives its last space to the word after it.
    ///
    /// FAIL-first: with the digits cut from the run's start ("1234567" as 123|456|7) or the
    /// letter run not joining across one space ("hello world" as two words) the rows below fail.
    #[test]
    fn raon_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("hello world", &["hello world"]),
            ("hello  world", &["hello", " ", " world"]),
            ("it's", &["it", "'", "s"]),
            ("a\u{301}b c", &["a\u{301}b c"]),
            ("12", &["12"]),
            ("123", &["123"]),
            ("1234", &["1", "234"]),
            ("1234567", &["1", "234", "567"]),
            (" 12", &[" ", "12"]),
            ("abc1234def", &["abc", "1", "234", "def"]),
            ("한국어 텍스트", &["한국어 텍스트"]),
            ("日本語テスト", &["日本語テスト"]),
            (" 日本 語", &[" 日本", " 語"]),
            ("Hello,世界!", &["Hello", ",", "世界", "!"]),
            ("x = y;", &["x", " =", " y", ";"]),
            ("a/\nb", &["a", "/\n", "b"]),
            ("a  b", &["a", " ", " b"]),
            ("hello\n\nworld", &["hello", "\n\n", "world"]),
            ("end ", &["end", " "]),
            ("  ", &["  "]),
            ("(foo)", &["(", "foo", ")"]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::Raon, text), want, "{text:?}");
        }
    }

    /// The kimi-k2 splitter's branches, one case each, as the reference's function splits them
    /// (derived from its code, not from our output): a Han run is a word of its own and a space
    /// before it a word apart, kana and Hangul are letters, the optional character before a run is
    /// any non-letter but a newline (a space, a tab, a mark, a symbol), a mark ends a run, case is no
    /// boundary, a contraction of either case ends a run and a short one does not, digits are cut in
    /// threes from the run's start, a punctuation run keeps its newlines but not its slashes, and a
    /// whitespace run gives its last space to the word after it.
    ///
    /// FAIL-first: with the digits cut from the run's end (raon's rule) "1234567" reads 1|234|567,
    /// and with the contraction list dropped "it's" reads it|'s; the rows below fail both.
    #[test]
    fn kimi_k2_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("hello world", &["hello", " world"]),
            ("Hello,世界!", &["Hello", ",", "世界", "!"]),
            (" 中文", &[" ", "中文"]),
            ("日本語のテキスト", &["日本語", "のテキスト"]),
            ("漢字와 한글混用", &["漢字", "와", " 한글", "混用"]),
            ("HelloWorld iPhone", &["HelloWorld", " iPhone"]),
            (
                "it's WE'RE I'm you'LL he'd can't've",
                &[
                    "it's", " WE'RE", " I'm", " you'LL", " he'd", " can't", "'ve",
                ],
            ),
            (
                "x're x'r x'l x' '",
                &["x're", " x", "'r", " x", "'l", " x", "'", " '"],
            ),
            (
                "rock'n'roll it\u{2019}s",
                &["rock", "'n", "'roll", " it", "\u{2019}s"],
            ),
            (
                "\u{4dbf}\u{4dc0} \u{9fff}\u{a000}",
                &["\u{4dbf}", "\u{4dc0}", " ", "\u{9fff}", "\u{a000}"],
            ),
            (
                "\u{2a6df}\u{2a6e0}\u{30000}x \u{2a6e0} \u{30000}",
                &[
                    "\u{2a6df}",
                    "\u{2a6e0}\u{30000}x",
                    " \u{2a6e0}",
                    " \u{30000}",
                ],
            ),
            (
                "e\u{301}a \u{301}\u{301}",
                &["e", "\u{301}a", " \u{301}\u{301}"],
            ),
            ("中\u{301}文", &["中", "\u{301}", "文"]),
            ("12", &["12"]),
            ("1234567", &["123", "456", "7"]),
            (
                "x1y22 $12 \u{663}\u{664}\u{665}\u{666}",
                &[
                    "x",
                    "1",
                    "y",
                    "22",
                    " $",
                    "12",
                    " ",
                    "\u{663}\u{664}\u{665}",
                    "\u{666}",
                ],
            ),
            ("x = y;", &["x", " =", " y", ";"]),
            (
                "//c a/\nb ?/\r\n",
                &["//", "c", " a", "/\n", "b", " ?/\r\n"],
            ),
            ("a\u{1c}b \u{1c}\u{1d}", &["a", "\u{1c}b", " \u{1c}\u{1d}"]),
            ("hello\n\nworld", &["hello", "\n\n", "world"]),
            ("a  b", &["a", " ", " b"]),
            ("a \n b", &["a", " \n", " b"]),
            ("\t\tHello", &["\t", "\tHello"]),
            (
                "a\u{a0}b\u{85}\u{85}c",
                &["a", "\u{a0}b", "\u{85}", "\u{85}c"],
            ),
            ("end ", &["end", " "]),
            ("  ", &["  "]),
            (" ", &[" "]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::KimiK2, text), want, "{text:?}");
        }
    }

    /// `kimi-k2` is a row of its own: the reference's splitter, its tree's strict UTF-8 reader, no
    /// NFC, no whole-token words, and no Hugging Face reading (Kimi publishes no `tokenizer.json`
    /// that spells it), so the explicit stop list refuses it by name.
    #[test]
    fn kimi_k2_is_a_row_with_no_hf_reading() {
        assert_eq!(crate::named(&Pre::NAMES, "kimi-k2"), Some(Pre::KimiK2));
        assert!(crate::runs_pre_tokenizer("kimi-k2"));
        assert_eq!(Pre::KimiK2.hf_reading(), None);
        assert!(!Pre::hf_names().contains("kimi-k2"));
        assert!(!Pre::KimiK2.ignore_merges() && !Pre::KimiK2.nfc());
        assert!(Pre::KimiK2.strict_utf8());
    }

    /// The glm4 splitter is qwen2's but for its number branch: a run of
    /// numbers is cut into words of three from its start, and every other
    /// alternative splits as qwen2's does.
    #[test]
    fn glm4_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("7", &["7"]),
            ("12", &["12"]),
            ("123", &["123"]),
            ("1234", &["123", "4"]),
            ("1234567", &["123", "456", "7"]),
            (" 12345", &[" ", "123", "45"]),
            ("abc1234def", &["abc", "123", "4", "def"]),
            ("x²³ ١٢٣٤", &["x", "²³", " ", "١٢٣", "٤"]),
            ("it's", &["it", "'s"]),
            ("a  b", &["a", " ", " b"]),
            ("x = y;", &["x", " =", " y", ";"]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::Glm4, text), want, "{text:?}");
            // `lfm2` is the same regex and the same splitter. What the
            // two names do not share is `ignore_merges`, which runs after
            // this split.
            assert_eq!(words(Pre::Llama3, text), want, "llama3 {text:?}");
        }
    }

    /// The qwen35 splitter's alternatives beside qwen2's, one case each: a
    /// combining mark after a letter joins its word, a script whose vowels
    /// and virama are marks stays one word, a mark after punctuation joins
    /// the word the punctuation opens, and a lone mark before punctuation is
    /// a word of its own — the pieces below are the regex's, derived by hand
    /// (`[\p{L}\p{M}]+` takes every mark beside a letter, and a mark serves
    /// as the letter run's optional prefix as any non-letter does). Every
    /// case is checked against qwen2 on the same string too, whose splitter
    /// treats a mark as neither letter nor number — a "other" run member and
    /// a possible letter-run prefix — and cuts there.
    ///
    /// FAIL-first: with `\p{M}` left out of the two classes the regex adds
    /// it to — the letter run's and the "other" run's — every row below
    /// fails: a mark no longer joins the letter word ("e\u{301}" splits into
    /// "e" and the mark) and a mark after punctuation no longer opens a
    /// letter word (".\u{301}a" splits at the "a").
    #[test]
    fn qwen35_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              qwen35                    qwen2
            ("e\u{301}", &["e\u{301}"], &["e", "\u{301}"]),
            (
                "\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}",
                &["\u{928}\u{92e}\u{938}\u{94d}\u{924}\u{947}"],
                &["\u{928}\u{92e}\u{938}", "\u{94d}\u{924}", "\u{947}"],
            ),
            (
                "\u{e17}\u{e35}\u{e48}",
                &["\u{e17}\u{e35}\u{e48}"],
                &["\u{e17}", "\u{e35}\u{e48}"],
            ),
            (".\u{301}a", &[".\u{301}a"], &[".\u{301}", "a"]),
            ("\u{301}.", &["\u{301}", "."], &["\u{301}."]),
            ("it's", &["it", "'s"], &["it", "'s"]),
            ("1234", &["1", "2", "3", "4"], &["1", "2", "3", "4"]),
            ("a  b", &["a", " ", " b"], &["a", " ", " b"]),
            ("x = y;", &["x", " =", " y", ";"], &["x", " =", " y", ";"]),
        ];
        for &(text, want35, want2) in cases {
            assert_eq!(words(Pre::Qwen35, text), want35, "qwen35 {text:?}");
            assert_eq!(words(Pre::Qwen2, text), want2, "qwen2 {text:?}");
        }
    }

    /// Hugging Face's qwen35 folds a contraction's case by Unicode: `ſ`
    /// (U+017F) is `s` there, so `'ſ` is a word of its own where qwen35 keeps
    /// it in the letter run; the Kelvin sign folds to `k`, no contraction's
    /// letter, and splits as qwen35's does. A Kaktovik numeral and a Kawi
    /// letter (Unicode 15.0) are of no class there, so the numeral joins the
    /// space before it and the letter leaves the word.
    ///
    /// FAIL-first: with the ASCII fold for both, the first three rows fail;
    /// with the reference's classes for both, the last two.
    #[test]
    fn qwen35_hf_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              hf                        qwen35
            ("x'\u{17f}y", &["x", "'\u{17f}", "y"], &["x", "'\u{17f}y"]),
            (
                "'\u{17f}\u{17f}",
                &["'\u{17f}", "\u{17f}"],
                &["'\u{17f}\u{17f}"],
            ),
            (
                "we'\u{17f}e",
                &["we", "'\u{17f}", "e"],
                &["we", "'\u{17f}e"],
            ),
            ("'\u{17f}", &["'\u{17f}"], &["'\u{17f}"]),
            ("'\u{212a}x", &["'\u{212a}x"], &["'\u{212a}x"]),
            ("IT'S", &["IT", "'S"], &["IT", "'S"]),
            (" \u{1d2c0}", &[" \u{1d2c0}"], &[" ", "\u{1d2c0}"]),
            ("x\u{11f04}", &["x", "\u{11f04}"], &["x\u{11f04}"]),
        ];
        for &(text, hf, legacy) in cases {
            assert_eq!(words(Pre::Qwen35Hf, text), hf, "hf {text:?}");
            assert_eq!(words(Pre::Qwen35, text), legacy, "qwen35 {text:?}");
        }
    }

    /// Hugging Face's qwen2 folds a contraction's case by Unicode as its qwen35 does (`ſ` is `s`,
    /// the Kelvin sign no contraction's letter) and tells the same codepoints of Unicode 15.0 from
    /// the letters and numbers the reference's tables class; a mark is no letter in either reading,
    /// so it opens a word as the prefix.
    ///
    /// FAIL-first: with the ASCII fold for both, the first three rows fail; with the reference's
    /// classes for both, the last two; with marks in the letter run, the mark rows.
    #[test]
    fn qwen2_hf_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              hf                        qwen2
            ("x'\u{17f}y", &["x", "'\u{17f}", "y"], &["x", "'\u{17f}y"]),
            (
                "'\u{17f}\u{17f}",
                &["'\u{17f}", "\u{17f}"],
                &["'\u{17f}\u{17f}"],
            ),
            (
                "we'\u{17f}e",
                &["we", "'\u{17f}", "e"],
                &["we", "'\u{17f}e"],
            ),
            ("'\u{212a}x", &["'\u{212a}x"], &["'\u{212a}x"]),
            ("IT'S", &["IT", "'S"], &["IT", "'S"]),
            ("x\u{301}y", &["x", "\u{301}y"], &["x", "\u{301}y"]),
            (
                "x\u{301}\u{301}",
                &["x", "\u{301}\u{301}"],
                &["x", "\u{301}\u{301}"],
            ),
            (" \u{1d2c0}", &[" \u{1d2c0}"], &[" ", "\u{1d2c0}"]),
            ("x\u{11f04}", &["x", "\u{11f04}"], &["x\u{11f04}"]),
        ];
        for &(text, hf, legacy) in cases {
            assert_eq!(words(Pre::Qwen2Hf, text), hf, "hf {text:?}");
            assert_eq!(words(Pre::Qwen2, text), legacy, "qwen2 {text:?}");
        }
    }

    /// Hugging Face's llama3 regex is qwen2's with up to three numbers a word: it folds a
    /// contraction's case and classes the codepoints as its qwen2 reading does, and cuts a run of
    /// numbers into words of three from its start.
    ///
    /// FAIL-first: with the ASCII fold for both, the first row fails; with the reference's classes
    /// for both, the next two; with one number a word, the last two.
    #[test]
    fn llama3_hf_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              hf                        llama3
            ("x'\u{17f}y", &["x", "'\u{17f}", "y"], &["x", "'\u{17f}y"]),
            (" \u{1d2c0}", &[" \u{1d2c0}"], &[" ", "\u{1d2c0}"]),
            ("x\u{11f04}", &["x", "\u{11f04}"], &["x\u{11f04}"]),
            ("1234567", &["123", "456", "7"], &["123", "456", "7"]),
            (" 12345", &[" ", "123", "45"], &[" ", "123", "45"]),
        ];
        for &(text, hf, legacy) in cases {
            assert_eq!(words(Pre::Llama3Hf, text), hf, "hf {text:?}");
            assert_eq!(words(Pre::Llama3, text), legacy, "llama3 {text:?}");
        }
        assert!(Pre::Llama3Hf.ignore_merges());
        assert_eq!(Pre::Llama3.hf_reading(), Some(Pre::Llama3Hf));
        // `glm4`'s folder is the same pipeline; its header-named reading runs merges on every word.
        assert_eq!(Pre::Glm4.hf_reading(), Some(Pre::Llama3Hf));
        assert!(!Pre::Glm4.ignore_merges());
    }

    /// Every text of the pinned corpus `crates/hf/tests/fixtures/<fixture>.json.gz` is cut by
    /// `pre` into pieces of the byte lengths Hugging Face's `tokenizers` gives, the first 20
    /// texts that differ named.
    fn hf_pieces(pre: Pre, fixture: &str) {
        let path = format!(
            "{}/../hf/tests/fixtures/{fixture}.json.gz",
            env!("CARGO_MANIFEST_DIR")
        );
        let corpus: serde_json::Value = serde_json::from_reader(flate2::read::GzDecoder::new(
            std::fs::File::open(&path).unwrap_or_else(|e| panic!("{path}: {e}")),
        ))
        .unwrap();
        let cases = corpus["cases"].as_array().unwrap();
        assert!(cases.len() >= 11_000, "{} cases in {path}", cases.len());
        let mut s = Scratch::default();
        let mut failures = Vec::new();
        for case in cases {
            let text = case["text"].as_str().unwrap();
            let want: Vec<u64> = serde_json::from_value(case["pieces"].clone()).unwrap();
            let cpts: Vec<u32> = text.chars().map(u32::from).collect();
            let mut at = 0;
            let ours: Vec<u64> = split(pre, &cpts, &mut s)
                .iter()
                .map(|&n| {
                    let bytes: usize = cpts[at..at + n]
                        .iter()
                        .map(|&c| char::from_u32(c).unwrap().len_utf8())
                        .sum();
                    at += n;
                    bytes as u64
                })
                .collect();
            if ours != want {
                failures.push(format!("{text:?}: ours {ours:?}, HF {want:?}"));
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} texts:\n{}",
            failures.len(),
            cases.len(),
            failures
                .iter()
                .take(20)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }

    /// Qwen3's regex split as Hugging Face's `tokenizers` runs it: every text of the pinned corpus
    /// (`hf_pieces_qwen2.py`: contractions in every case, letters and marks and numbers against
    /// each other, spaces, symbols, code, every Unicode version's codepoints) is cut into pieces of
    /// the byte lengths its pre-tokenizer gives.
    ///
    /// FAIL-first: with the reference's splitter in its place, the texts of codepoints Unicode 15.0
    /// added and the `ſ` contractions fail; with marks in the letter run, the mark texts.
    #[test]
    fn qwen2_hf_pieces_are_hugging_faces() {
        hf_pieces(Pre::Qwen2Hf, "qwen2-hf-pieces");
    }

    /// DeepSeek-V3's three regexes as Hugging Face's `tokenizers` runs them over DeepSeek-V4.1's
    /// `tokenizer.json`: every text of the pinned corpus (`hf_pieces_deepseek.py`, the qwen2
    /// corpus's texts) is cut into pieces of the byte lengths its pre-tokenizer gives.
    ///
    /// FAIL-first: with the reference's classes in its place, the texts of codepoints Unicode 15.0
    /// added fail.
    #[test]
    fn deepseek_v3_hf_pieces_are_hugging_faces() {
        hf_pieces(Pre::DeepseekV3Hf, "deepseek-v3-hf-pieces");
    }

    /// MiniMax's regex split as Hugging Face's `tokenizers` runs it: every text of the pinned corpus
    /// (`hf_pieces_minimax.py`: contractions in every case, letters of every category against
    /// each other, marks, digits, spaces, symbols, every Unicode version's codepoints) is cut into
    /// pieces of the byte lengths its pre-tokenizer gives. Token ids show a split only where a merge
    /// crosses it; the pieces show it everywhere.
    ///
    /// FAIL-first: with the reference's `minimax-m2` regex, which has no `\p{M}` in its words
    /// and tells only ASCII letters' case apart, the Devanagari and case-change texts fail; with
    /// the letters not told by category, the case-change texts; with no `ſ` fold, the contraction
    /// texts; with the prefix never left out or the capitals never given back, the mark texts.
    #[test]
    fn minimax_m2_hf_pieces_are_hugging_faces() {
        hf_pieces(Pre::MiniMaxM2Hf, "minimax-hf-pieces");
    }

    /// The `minimax-m2` regex's alternatives, one case each, derived from the
    /// reference's rule (the expression run on the collapsed bytes, where a
    /// non-ASCII letter is both a capital and a lowercase letter): a word is
    /// capitals then lowercase letters, a contraction ends it whatever follows,
    /// digits come in threes, a mark opens a word or joins a symbol run, and a
    /// symbol run takes the newlines and slashes after it.
    ///
    /// FAIL-first: with the digit run cut at four, `1234567` and
    /// `abc1234def` fail; with the tail `[\r\n]*` for `[\r\n/]*`, `x/\n/y`
    /// fails; with a lowercase letter required after the capitals (no give-back
    /// to a non-ASCII letter) `中文ABC` and `한AB` fail.
    #[test]
    fn minimax_m2_cases() {
        let cases: &[(&str, &[&str])] = &[
            // Capitals then lowercase letters make one word; a run of capitals alone is the second alternative.
            ("HelloWorld", &["Hello", "World"]),
            ("ABCdef", &["ABCdef"]),
            ("HELLOWorld", &["HELLOWorld"]),
            ("iPhone", &["i", "Phone"]),
            ("NULL ptr", &["NULL", " ptr"]),
            // A contraction ends the word it follows, in either case, and does not need a word break after it.
            ("it's", &["it's"]),
            ("I'm", &["I'm"]),
            ("IT'S WE'RE", &["IT'S", " WE'RE"]),
            ("we'RE", &["we'RE"]),
            ("can't've", &["can't", "'ve"]),
            ("it'sa", &["it's", "a"]),
            // No contraction: the apostrophe is the next word's prefix.
            ("rock'n'roll", &["rock", "'n", "'roll"]),
            ("'S", &["'S"]),
            // Digits in threes, and a space or letter beside them is no part of the run.
            ("1234567", &["123", "456", "7"]),
            ("abc1234def", &["abc", "123", "4", "def"]),
            (" 12345", &[" ", "123", "45"]),
            ("x²³ ١٢٣٤", &["x", "²³", " ", "١٢٣", "٤"]),
            // The symbol run's tail takes newlines and slashes, in any order.
            ("a/b\n", &["a", "/b", "\n"]),
            ("x/\n/y", &["x", "/\n/", "y"]),
            (".//\n\n", &[".//\n\n"]),
            ("x = y;", &["x", " =", " y", ";"]),
            // Whitespace: through the last newline, else all but the last before a word.
            ("hello\n\nworld", &["hello", "\n\n", "world"]),
            ("a  b", &["a", " ", " b"]),
            ("end ", &["end", " "]),
            ("a \r\n b", &["a", " \r\n", " b"]),
            // A letter outside ASCII is a capital and a lowercase letter at once: the capitals give back to it.
            ("API를", &["API를"]),
            ("中文ABC", &["中文", "ABC"]),
            ("한AB", &["한", "AB"]),
            ("你好 世界", &["你好", " 世界"]),
            ("한국어 텍스트", &["한국어", " 텍스트"]),
            ("Ünïcödé тест", &["Ünïcödé", " тест"]),
            // A mark is no letter: it opens the word after it or joins a symbol run.
            ("e\u{301}x", &["e", "\u{301}x"]),
            ("\u{301}.", &["\u{301}."]),
        ];
        for pre in [Pre::MiniMaxM2, Pre::Gpt4o] {
            for &(text, want) in cases {
                assert_eq!(words(pre, text), want, "{pre:?} {text:?}");
            }
        }
    }

    /// `tekken` and `pixtral` are one row, the reference's TEKKEN type (a tree that reads `pixtral`
    /// as LLAMA3 predates the mapping), which takes a word that is itself a token whole, and it has
    /// a Hugging Face twin that does too.
    ///
    /// A tree that maps `pixtral` to it has the strict UTF-8 reader, so the reference reading
    /// is strict; the Hugging Face twin reads valid text alone, as the other twins do.
    ///
    /// FAIL-first: `pixtral` on `Pre::Llama3`, a missing `tekken` row, `Pre::ignore_merges`
    /// without the two Tekken readings, `Pre::hf_reading` without `Pre::Tekken`, or
    /// `Pre::strict_utf8` without it fails it.
    #[test]
    fn tekken_names() {
        for name in ["tekken", "pixtral"] {
            assert_eq!(crate::named(&Pre::NAMES, name), Some(Pre::Tekken), "{name}");
            assert!(crate::runs_pre_tokenizer(name), "{name}");
        }
        assert_eq!(Pre::Tekken.hf_reading(), Some(Pre::TekkenHf));
        assert!(Pre::Tekken.ignore_merges());
        assert!(Pre::TekkenHf.ignore_merges());
        assert!(Pre::Tekken.strict_utf8());
        assert!(!Pre::TekkenHf.strict_utf8());
    }

    /// The `tekken` regex's alternatives, one case each, derived by hand from the expression run on
    /// the collapsed bytes (a non-ASCII letter is `U` and `L` at once), beside the llama3 split a
    /// tree that predates the `pixtral` mapping gives: one number a word, a word cut where a
    /// lowercase letter meets a capital, no contraction, a symbol run that takes the slashes after
    /// a newline.
    ///
    /// FAIL-first: with `CasedShape::TEKKEN.digits` 3 the digit rows fail; with its `contraction`
    /// true the `it'sa` row; with the symbol run's tail `[\r\n]*` for `[\r\n/]*` the `a/\n/b` row
    /// (and `x/\n/y` of `minimax_m2_cases`); with llama3's split in its place the `HelloWorld`,
    /// `iPhone` and mixed-script rows.
    #[test]
    fn tekken_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              tekken                    llama3
            // `\p{N}`: a number is a word; llama3's `\p{N}{1,3}` takes three from the start.
            ("2026", &["2", "0", "2", "6"], &["202", "6"]),
            // The space before a number opens no word: the words need a letter, ` ?[^\s\p{L}\p{N}]+`
            // a symbol, `\s+(?!\S)` fails at the number, so `\s+` takes the space alone.
            (" 12", &[" ", "1", "2"], &[" ", "12"]),
            // `HelloWorld`: at 0 `U*` takes `H`, `L+` takes `ello` and stops at the capital `W`;
            // the second word is `World`. llama3's `\p{L}+` takes all ten.
            ("HelloWorld", &["Hello", "World"], &["HelloWorld"]),
            // `iPhone`: `U*` is empty at `i`, `L+` takes `i` alone; `P` then `hone` is a word.
            ("iPhone", &["i", "Phone"], &["iPhone"]),
            // No contraction alternative: `'sa` is a prefix and a lowercase run, where llama3 cuts
            // `'s` first.
            ("it'sa", &["it", "'sa"], &["it", "'s", "a"]),
            // At the first `/` no word fits (the next codepoint is `\n`), so the symbol run takes
            // it and `[\r\n/]*` takes `\n/` after it; the last `/` would open `/b` for llama3,
            // whose tail is `[\r\n]*`.
            ("a/\n/b", &["a", "/\n/", "b"], &["a", "/\n", "/b"]),
            // The slash is `b`'s prefix, and `\n` is a run of its own: both agree.
            ("a/b\n", &["a", "/b", "\n"], &["a", "/b", "\n"]),
            // A non-ASCII letter is `U` and `L` at once: `U*` takes `\u{dc}`, `L+` the rest.
            ("Ünïcode", &["Ünïcode"], &["Ünïcode"]),
            // Han, digits, a space and Cyrillic: `H` then `L+` over `ello` and the two Han letters;
            // each digit a word; the space is the prefix of a word whose `U*` takes all three
            // Cyrillic letters and gives the last one back to `L+`.
            (
                "Hello世界2026 Мир",
                &["Hello世界", "2", "0", "2", "6", " Мир"],
                &["Hello世界", "202", "6", " Мир"],
            ),
        ];
        for &(text, tekken, llama3) in cases {
            assert_eq!(words(Pre::Tekken, text), tekken, "tekken {text:?}");
            assert_eq!(words(Pre::Llama3, text), llama3, "llama3 {text:?}");
        }
    }

    /// A mark is a letter of either case in `tekken`'s lookaheads (`[\p{L}\p{M}]`), where
    /// `minimax-m2`'s read `\p{L}` alone: it stays in the word beside it, and a lone one is a word
    /// of its own; both Tekken readings agree on it.
    ///
    /// FAIL-first: with `TekkenReference` as `M2Reference` (no mark in `U` and `L`) every row
    /// fails the `tekken` assertion; with `CasedHf` without the mark in `U` and `L`, the `tekken hf`
    /// one.
    #[test]
    fn tekken_marks_are_word_letters() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              tekken                    minimax-m2
            // `L+` takes `e`, the mark and `x`; minimax-m2's `L+` stops at the mark, a prefix there.
            ("e\u{301}x", &["e\u{301}x"], &["e", "\u{301}x"]),
            // The mark alone is `L+` (the prefix taken first, nothing after it); the dot a symbol run.
            ("\u{301}.", &["\u{301}", "."], &["\u{301}."]),
            // The dot is a prefix, the mark a capital that gives way to `a` as `L+`.
            (".\u{301}a", &[".\u{301}a"], &[".\u{301}", "a"]),
        ];
        for &(text, tekken, minimax) in cases {
            assert_eq!(words(Pre::Tekken, text), tekken, "tekken {text:?}");
            assert_eq!(words(Pre::TekkenHf, text), tekken, "tekken hf {text:?}");
            assert_eq!(words(Pre::MiniMaxM2, text), minimax, "minimax-m2 {text:?}");
        }
    }

    /// Hugging Face's `tekken` regex tells the letters by category and its classes are Unicode
    /// 14.0's: a capital outside ASCII is no lowercase letter there, where the reference's one
    /// byte for every such letter is both, and a codepoint Unicode 15.0 added is of no class (a
    /// Kaktovik numeral and a Kawi letter are neither number nor letter).
    ///
    /// FAIL-first: with `collapse` in place of `collapse_cased` for the Hugging Face reading every
    /// row fails; with `collapse_hf`, which tells no letter's case, the first.
    #[test]
    fn tekken_hf_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                              hf                        tekken
            // `\u{dc}` is `Lu`: `U*` takes it, `L+` takes `ber` and stops at the second capital,
            // which starts the next word.
            ("ÜberÜber", &["Über", "Über"], &["ÜberÜber"]),
            // The numeral is of no class: the space and it are one symbol run; as a number it is
            // a word of its own and the space is another.
            (" \u{1d2c0}", &[" \u{1d2c0}"], &[" ", "\u{1d2c0}"]),
            // The Kawi letter is of no class: `x` is the word and the letter a symbol run.
            ("x\u{11f04}", &["x", "\u{11f04}"], &["x\u{11f04}"]),
        ];
        for &(text, hf, reference) in cases {
            assert_eq!(words(Pre::TekkenHf, text), hf, "tekken hf {text:?}");
            assert_eq!(words(Pre::Tekken, text), reference, "tekken {text:?}");
        }
    }

    /// `tekken-num3` is a row of its own that runs the `tekken` splitter with the number branch the
    /// name spells, and takes a word that is itself a token whole with the strict UTF-8 reader of
    /// the tree that reads it (the one tree that does: it is younger than the check).
    ///
    /// FAIL-first: a missing row, `Pre::ignore_merges` without it, or `Pre::strict_utf8` without
    /// it fails it.
    ///
    /// PIN(2026-12-18): the name has a `tekken.json` twin now, [`Pre::TekkenNum3Hf`] (Mistral 5's
    /// file spells `tekken-num3`'s regex by category), where this test held `None` while no file
    /// did. The twin takes a word that is itself a token whole, and reads valid text alone as the
    /// other twins do. FAIL-first for the twin: `hf_reading` without the row, or `ignore_merges`
    /// without the twin, fails it.
    #[test]
    fn tekken_num3_names() {
        assert_eq!(
            crate::named(&Pre::NAMES, "tekken-num3"),
            Some(Pre::TekkenNum3)
        );
        assert!(crate::runs_pre_tokenizer("tekken-num3"));
        assert!(Pre::TekkenNum3.ignore_merges());
        assert!(Pre::TekkenNum3.strict_utf8());
        assert_eq!(Pre::TekkenNum3.hf_reading(), Some(Pre::TekkenNum3Hf));
        assert!(Pre::TekkenNum3Hf.ignore_merges());
        assert!(!Pre::TekkenNum3Hf.strict_utf8());
        assert_eq!(Pre::TekkenNum3Hf.hf_reading(), None);
    }

    /// `tekken.json`'s regex spells the letters by category, so a non-ASCII capital is no
    /// lowercase letter and a word cuts where a lowercase letter meets a capital whatever the
    /// script. The reference reading (`[^a-z]` and `[^A-Z]` lookaheads) takes every non-ASCII
    /// letter as both cases, and cuts `aÉ` nowhere and `ÀB` between its letters. Measured (the
    /// two spellings of the pattern run as Python regexes over 100 000 random strings of one to
    /// five characters, each a letter, a mark or a decimal digit below U+30000): 1209 strings are
    /// cut differently.
    ///
    /// FAIL-first (2026-12-18, Spark): with `TekkenReference` in place of `CasedHf` for
    /// [`Pre::TekkenNum3Hf`] the test fails; with the digit rule `Front(3)` in place of
    /// `ThreesFromEnd` it fails at the `x12345` row, the only one with digits.
    #[test]
    fn tekken_num3_hf_cases() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            //                       tekken.json (category)         reference spelling
            ("aÉ", &["a", "É"], &["aÉ"]),
            ("ЖивоТ", &["Живо", "Т"], &["ЖивоТ"]),
            ("αβΓΔ", &["αβ", "ΓΔ"], &["αβΓΔ"]),
            ("ÀB", &["ÀB"], &["À", "B"]),
            ("x12345", &["x", "12", "345"], &["x", "12", "345"]),
        ];
        for &(text, hf, reference) in cases {
            assert_eq!(words(Pre::TekkenNum3Hf, text), hf, "num3 hf {text:?}");
            assert_eq!(words(Pre::TekkenNum3, text), reference, "num3 {text:?}");
        }
    }

    /// Code points Unicode 14.0.0 leaves unassigned and 15.0 to 16.0 assign are letters, marks and
    /// numbers to tiktoken's regex, which is the engine of a `tekken.json` pattern, and not to
    /// Oniguruma's: a capital, a small letter, a letter with no case, a mark and a number of each of
    /// those versions, each in the context that tells its class (`"A"+cp` one piece for a capital,
    /// `"a"+cp` for a lower-case letter, a mark or a letter with no case, `cp+"1"` for a number). The
    /// `Pre::TekkenNum3` reading, which has the reference's Unicode 15.1 table, is not asked.
    ///
    /// FAIL-first (2026-12-18, Spark): with [`collapse_cased`] in place of
    /// [`collapse_cased_tiktoken`] for [`Pre::TekkenNum3Hf`] this test fails and the 14.0 rows of
    /// `tekken_num3_hf_cases` stay green.
    #[test]
    fn tekken_num3_hf_follows_unicode_16_where_tiktoken_does() {
        for (text, pieces) in [
            // 16.0 `Lu` CYRILLIC CAPITAL LETTER TJE after a capital.
            ("A\u{1C89}", &["A\u{1C89}"][..]),
            // 16.0 `Ll` CYRILLIC SMALL LETTER TJE after a small letter.
            ("a\u{1C8A}", &["a\u{1C8A}"]),
            // 16.0 `Lo` TODHRI LETTER A.
            ("a\u{105C0}", &["a\u{105C0}"]),
            // 16.0 `Mn` ARABIC PEPET, and 15.0 `Mc` KANNADA SIGN COMBINING ANUSVARA ABOVE RIGHT.
            ("a\u{0897}\u{0CF3}", &["a\u{0897}\u{0CF3}"]),
            // 15.0 `Lo` KAWI LETTER A, and 15.1 `Lo` CJK EXTENSION I.
            ("a\u{11F04}\u{2EBF0}", &["a\u{11F04}\u{2EBF0}"]),
            // 16.0 `Nd` GARAY DIGIT ZERO: a digit, so a number run of three cut from its end.
            ("\u{10D40}1\u{10D41}2", &["\u{10D40}", "1\u{10D41}2"]),
            // The edges of a run: the code point before and after stay what they were.
            ("\u{0896}\u{0898}", &["\u{0896}\u{0898}"]),
        ] {
            assert_eq!(words(Pre::TekkenNum3Hf, text), pieces, "{text:?}");
        }
    }

    /// The pieces of [`Pre::TekkenNum3Hf`] around every code point, as the Hugging Face pattern of
    /// `tekken.json` (run by tiktoken) cuts them: a line `hex p1 p2 p3 p4 p5` per code point
    /// (surrogates skipped; planes 0 to 2 up to U+32400, and U+E0000..U+E0200), each `p` one when
    /// the probe is a single piece: `"a"+cp`, `cp+"A"`, `"A"+cp`, `cp+"1"`, `"!"+cp`. Between them
    /// they tell a lower-case letter, an upper-case one, a mark, a number and a symbol apart.
    /// `crates/tokenizer/tools/mistral5-unicode-probe.py` writes the same lines from tiktoken; the two
    /// files are compared. Written to `$BLOOMERY_UNICODE_DUMP`.
    #[test]
    #[ignore = "probe: writes $BLOOMERY_UNICODE_DUMP, compared with tiktoken's by tools/mistral5-unicode-probe.py"]
    fn hw_tekken_num3_hf_boundaries_dump() {
        use std::fmt::Write as _;
        let path = std::env::var("BLOOMERY_UNICODE_DUMP").expect("BLOOMERY_UNICODE_DUMP");
        let one = |text: &str| u8::from(words(Pre::TekkenNum3Hf, text).len() == 1);
        let mut out = String::new();
        for cp in (0..0x3_2400u32).chain(0xE_0000..0xE_0200) {
            let Some(c) = char::from_u32(cp) else {
                continue;
            };
            writeln!(
                out,
                "{cp:x} {} {} {} {} {}",
                one(&format!("a{c}")),
                one(&format!("{c}A")),
                one(&format!("A{c}")),
                one(&format!("{c}1")),
                one(&format!("!{c}"))
            )
            .expect("a String takes writes");
        }
        std::fs::write(&path, out).unwrap_or_else(|e| panic!("{path}: {e}"));
    }

    /// The `tekken-num3` regex is `tekken`'s with the number alternative
    /// `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}` (llama.cpp's `llama-vocab.cpp`, the
    /// `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` case): a run of numbers is cut in words of three from
    /// its end, the first one the shorter — `1|234|567` where `tekken` cuts every number and
    /// glm4's `\p{N}{1,3}` cuts `123|456|7` from the start. Every other alternative splits as
    /// `tekken`'s does (the words, the symbol runs, the whitespace).
    ///
    /// FAIL-first: with `CasedShape::TEKKEN`'s digit rule (one number a word) every digit row
    /// fails; with glm4's (three from the start) the runs of 4, 5, 7 and 10 fail.
    #[test]
    fn tekken_num3_cases() {
        /// One case: the text, and its words under num3, tekken and glm4.
        type Case = (
            &'static str,
            &'static [&'static str],
            &'static [&'static str],
            &'static [&'static str],
        );
        let cases: &[Case] = &[
            //                              tekken-num3               tekken                    glm4
            ("7", &["7"], &["7"], &["7"]),
            ("12", &["12"], &["1", "2"], &["12"]),
            ("123", &["123"], &["1", "2", "3"], &["123"]),
            ("1234", &["1", "234"], &["1", "2", "3", "4"], &["123", "4"]),
            (
                "12345",
                &["12", "345"],
                &["1", "2", "3", "4", "5"],
                &["123", "45"],
            ),
            (
                "123456",
                &["123", "456"],
                &["1", "2", "3", "4", "5", "6"],
                &["123", "456"],
            ),
            (
                "1234567",
                &["1", "234", "567"],
                &["1", "2", "3", "4", "5", "6", "7"],
                &["123", "456", "7"],
            ),
            // The number words are the same as raon's rule: `1|234|567`.
            (
                "call 5551234567 now",
                &["call", " ", "5", "551", "234", "567", " now"],
                &[
                    "call", " ", "5", "5", "5", "1", "2", "3", "4", "5", "6", "7", " now",
                ],
                &["call", " ", "555", "123", "456", "7", " now"],
            ),
            // Mixed text: the words, the symbol runs and the whitespace cut as `tekken`'s do.
            (
                "abc1234def",
                &["abc", "1", "234", "def"],
                &["abc", "1", "2", "3", "4", "def"],
                &["abc", "123", "4", "def"],
            ),
            (
                " 12345",
                &[" ", "12", "345"],
                &[" ", "1", "2", "3", "4", "5"],
                &[" ", "123", "45"],
            ),
            (
                "Hello世界2026 Мир",
                &["Hello世界", "2", "026", " Мир"],
                &["Hello世界", "2", "0", "2", "6", " Мир"],
                &["Hello世界", "202", "6", " Мир"],
            ),
            // Unicode numbers: `²` and `³` are `No`, `١` to `٤` `Nd`, all one run of numbers; the
            // run of two is one word under num3 and glm4, two under tekken.
            (
                "x²³ ١٢٣٤",
                &["x", "²³", " ", "١", "٢٣٤"],
                &["x", "²", "³", " ", "١", "٢", "٣", "٤"],
                &["x", "²³", " ", "١٢٣", "٤"],
            ),
            ("it'sa", &["it", "'sa"], &["it", "'sa"], &["it", "'s", "a"]),
        ];
        for &(text, num3, tekken, glm4) in cases {
            assert_eq!(words(Pre::TekkenNum3, text), num3, "num3 {text:?}");
            assert_eq!(words(Pre::Tekken, text), tekken, "tekken {text:?}");
            assert_eq!(words(Pre::Glm4, text), glm4, "glm4 {text:?}");
        }
    }

    /// The gemma4 split cuts only between U+000A and the rest: spaces, tabs,
    /// `\r` and punctuation stay inside their run.
    #[test]
    fn gemma4_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("a b, c", &["a b, c"]),
            ("\n\n\n", &["\n\n\n"]),
            ("a\n\nb\r\n", &["a", "\n\n", "b\r", "\n"]),
            ("\n\tx \n", &["\n", "\tx ", "\n"]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::Gemma4, text), want, "{text:?}");
        }
    }

    /// `exaone-moe` is a row of its own: the reference's regex over the collapsed text, the
    /// model's NFC normalizer applied first (the reference itself normalizes nothing on that
    /// path), the strict UTF-8 reader of the mainline tree that reads the name, no whole-token
    /// words, and its own Hugging Face reading (the model's `tokenizer.json` runs this
    /// pre-tokenizer under its NFC normalizer) — a case whose text is not NFC holds the Hugging
    /// Face tokenizer's ids, which the gate pins in `exaone-nfc-ids.tsv`, not a second reading.
    #[test]
    fn exaone_moe_is_a_row_with_the_models_nfc() {
        assert_eq!(
            crate::named(&Pre::NAMES, "exaone-moe"),
            Some(Pre::ExaoneMoe)
        );
        assert!(crate::runs_pre_tokenizer("exaone-moe"));
        assert!(Pre::ExaoneMoe.nfc());
        assert!(Pre::ExaoneMoe.strict_utf8());
        assert!(!Pre::ExaoneMoe.ignore_merges());
        assert_eq!(Pre::ExaoneMoe.hf_reading(), Some(Pre::ExaoneMoe));
    }

    /// The `exaone-moe` splitter's alternatives, one case each, as its regex splits them over
    /// the collapsed text: a letter word joined by single spaces is one word, and a double
    /// space, a tab or a mark after the space breaks it; Han and Hangul are letters of the word
    /// run, with no CJK alternative; a mark joins its letter and may open a word; a
    /// contraction is of either case and what is no contraction opens the next word, which a
    /// symbol may open too; a number is a word; a symbol run keeps at most one `\r`, `\n` or
    /// `/`; the whitespace rules are qwen2's.
    ///
    /// FAIL-first: with the words not joined across one space ("hello world" as two), or joined
    /// across a double space or a tab, the word rows fail; with the digits cut in threes the
    /// digit rows fail (the id pins cannot see that rule — the `exaone-moe` vocabulary holds no
    /// token of two numbers); with the symbol run's tail a run of its class or none, the symbol
    /// rows fail.
    #[test]
    fn exaone_moe_cases() {
        let cases: &[(&str, &[&str])] = &[
            ("hello world foo", &["hello world foo"]),
            ("hello  world", &["hello", " ", " world"]),
            ("a  b", &["a", " ", " b"]),
            ("a\t\tb", &["a", "\t", "\tb"]),
            ("한국어 텍스트", &["한국어 텍스트"]),
            ("中文 abc", &["中文 abc"]),
            ("Hello,世界! world", &["Hello", ",世界", "!", " world"]),
            ("e\u{301} x y", &["e\u{301} x y"]),
            ("a\u{301}b c", &["a\u{301}b c"]),
            ("\u{301}a", &["\u{301}a"]),
            ("a \u{301}b", &["a", " \u{301}", "b"]),
            (
                "IT'S WE'RE I'M YOU'LL HE'D",
                &[
                    "IT", "'S", " WE", "'RE", " I", "'M", " YOU", "'LL", " HE", "'D",
                ],
            ),
            ("rock'n'roll", &["rock", "'n", "'roll"]),
            ("'x y", &["'x y"]),
            ("12345", &["1", "2", "3", "4", "5"]),
            (" 12345", &[" ", "1", "2", "3", "4", "5"]),
            ("abc1234def", &["abc", "1", "2", "3", "4", "def"]),
            ("x//\n", &["x", "//\n"]),
            ("a.\n\n", &["a", ".\n", "\n"]),
            ("x/\n/y", &["x", "/\n", "/y"]),
            ("x = y;", &["x", " =", " y", ";"]),
            ("a\n\nb", &["a", "\n\n", "b"]),
            ("a \r\n b", &["a", " \r\n", " b"]),
            ("end ", &["end", " "]),
            ("\t\tHello", &["\t", "\tHello"]),
        ];
        for &(text, want) in cases {
            assert_eq!(words(Pre::ExaoneMoe, text), want, "{text:?}");
        }
    }

    /// The `bailingmoe2` splits, each alternative of its regex as written: possessive before a letter
    /// run and in the symbol run, one line end after the whitespace, one number a word. FAIL-first: run
    /// as glm4's (numbers in threes) the digit rows fail; as qwen35's (marks in the letter class) the
    /// mark rows do.
    #[test]
    fn bailingmoe2_cases() {
        assert_eq!(
            crate::named(&Pre::NAMES, "bailingmoe2"),
            Some(Pre::BailingMoe2)
        );
        assert!(crate::runs_pre_tokenizer("bailingmoe2"));
        assert_eq!(Pre::BailingMoe2.hf_reading(), Some(Pre::Qwen2Hf));
        assert!(Pre::BailingMoe2.strict_utf8() && !Pre::BailingMoe2.ignore_merges());
        let cases: &[(&str, &[&str])] = &[
            ("hello world", &["hello", " world"]),
            ("IT'S we'Re I'm", &["IT", "'S", " we", "'Re", " I", "'m"]),
            ("'x 'll", &["'x", " '", "ll"]),
            ("12345", &["1", "2", "3", "4", "5"]),
            (" 12", &[" ", "1", "2"]),
            ("x = y;\n\n", &["x", " =", " y", ";\n\n"]),
            ("\t\tif", &["\t", "\tif"]),
            ("a \r\n\n  b", &["a", " \r\n\n", " ", " b"]),
            ("中文，한국어 텍스트", &["中文", "，한국어", " 텍스트"]),
            ("e\u{301}a", &["e", "\u{301}a"]),
            ("--\u{301}\n", &["--\u{301}\n"]),
            ("end  ", &["end", "  "]),
        ];
        for &(text, want) in cases {
            for pre in [Pre::BailingMoe2, Pre::Qwen2Hf] {
                assert_eq!(words(pre, text), want, "{pre:?} {text:?}");
            }
        }
    }

    /// `ernie5` is a row of its own on the strict reader, with a Hugging Face reading, and cuts a
    /// run of numbers in words of three from its end, the first one the shorter. FAIL-first: a row
    /// that cuts from the start (`DigitRule::Front(3)`) fails the words.
    #[test]
    fn ernie5_cuts_numbers_from_their_end() {
        assert_eq!(crate::named(&Pre::NAMES, "ernie5"), Some(Pre::Ernie5));
        assert!(crate::runs_pre_tokenizer("ernie5"));
        assert!(Pre::Ernie5.strict_utf8() && !Pre::Ernie5.nfc() && !Pre::Ernie5.ignore_merges());
        assert_eq!(Pre::Ernie5.hf_reading(), Some(Pre::Ernie5Hf));
        assert_eq!(Pre::Ernie5Hf.hf_reading(), None);
        for pre in [Pre::Ernie5, Pre::Ernie5Hf] {
            let cases: &[(&str, &[&str])] = &[
                ("1", &["1"]),
                ("12", &["12"]),
                ("123", &["123"]),
                ("1234", &["1", "234"]),
                ("12345", &["12", "345"]),
                ("1234567", &["1", "234", "567"]),
                ("abc1234def", &["abc", "1", "234", "def"]),
                (" 12345 ", &[" ", "12", "345", " "]),
                ("1,234,567", &["1", ",", "234", ",", "567"]),
                ("中文123한글", &["中文", "123", "한글"]),
                ("Hello, world!", &["Hello", ",", " world", "!"]),
                ("x//\n", &["x", "//\n"]),
            ];
            for &(text, want) in cases {
                assert_eq!(words(pre, text), want, "{pre:?} {text:?}");
            }
        }
    }

    /// The Hugging Face reading of `ernie5` makes the pieces of ERNIE's `tokenizer.json`: on every
    /// case of the frozen set (`tests/ernie55-pieces.tsv`, the `tokenizers` package's own pieces),
    /// and the reference's reading makes the same pieces but for the four texts whose number run
    /// mixes decimal digits with other numbers: there it keeps one run of up to three numbers a
    /// word, where the tokenizer cuts the decimal digits apart from the rest. FAIL-first: with a
    /// number that is no decimal digit read as one (`ERNIE_DECIMAL` as `ERNIE_NUMERIC`), the
    /// reading makes one word of `5²3`.
    #[test]
    fn ernie5_hf_makes_hugging_faces_pieces() {
        let unhex = |hex: &str| -> String {
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            String::from_utf8(bytes).unwrap()
        };
        let (mut rows, mut differ) = (0, vec![]);
        let mut complete = None;
        for line in include_str!("../tests/ernie55-pieces.tsv").lines() {
            if let Some(n) = line.strip_prefix("# complete\t") {
                complete = Some(n.parse::<usize>().unwrap());
                continue;
            }
            if line.starts_with('#') {
                continue;
            }
            let (text, pieces) = line.split_once('\t').unwrap();
            let text = unhex(text);
            let want: Vec<String> = pieces.split(' ').map(unhex).collect();
            assert_eq!(words(Pre::Ernie5Hf, &text), want, "{text:?}");
            if words(Pre::Ernie5, &text) != want {
                differ.push(text);
            }
            rows += 1;
        }
        assert_eq!(complete, Some(rows), "the pins' trailer names every row");
        assert_eq!(differ, ["5²3", "10³ and 2⁸", "1½2", "12½345"]);
    }

    #[test]
    fn qwen4_uses_qwen35_splits_with_ignore_merges_and_strict_utf8() {
        assert_eq!(crate::named(&Pre::NAMES, "qwen4"), Some(Pre::Qwen4));
        assert!(crate::runs_pre_tokenizer("qwen4"));
        assert!(Pre::Qwen4.ignore_merges());
        assert!(Pre::Qwen4.strict_utf8());
        assert!(!Pre::Qwen4.nfc());
        assert_eq!(Pre::Qwen4.hf_reading(), Some(Pre::Qwen4Hf));
        assert_eq!(Pre::Qwen4Hf.hf_reading(), None);
        assert!(Pre::Qwen4Hf.ignore_merges());
        assert!(!Pre::Qwen4Hf.strict_utf8());
        assert!(Pre::hf_names().contains("qwen4"));
        for text in ["e\u{0301}", "Hello's 1234", "中文123한글"] {
            assert_eq!(
                words(Pre::Qwen4, text),
                words(Pre::Qwen35, text),
                "{text:?}"
            );
            assert_eq!(
                words(Pre::Qwen4Hf, text),
                words(Pre::Qwen35Hf, text),
                "hf {text:?}"
            );
        }
    }
}
