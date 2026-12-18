//! `bloomery-tokbench` — encode throughput of one GGUF vocabulary on one corpus, for the rows of a
//! tokenizer comparison and for the depth curve of a chat prompt's encode.
//!
//!     bloomery-tokbench -m <gguf> -f <docs> [--rows N] [--reps R] [--threads T]
//!                       [--depths 4096,65536,245000] [--ids-out FILE] [--no-parse-special]
//!                       [--memo-mb N] [--fuzz N [--seed S]]
//!
//! `<docs>` holds documents separated by a NUL byte (`tools/tokbench-corpus.py` writes one). Every
//! output line is `key=value` words, one measurement a line, so a runner greps it:
//!
//! - `load_ms`: the vocabulary's load from the header.
//! - `first_call_us`: the first `encode` of the process, on the first document.
//! - `pass=cold`: the first pass over the rows (the tables, the allocator and the caches as the
//!   process left them after the load); `pass=warm`: each later one. `--threads T` splits the rows
//!   round-robin over T threads that share the tokenizer, and the wall is the pass's.
//! - `depth`: each of `--depths`, the rows joined by two newlines up to that many tokens, encoded
//!   as one text, the way a chat prompt is: the bytes, the tokens, and the encode's milliseconds.
//! - `--ids-out`: the ids of every row, one `u32` count and then the ids, little-endian, for a
//!   check against another tokenizer.
//!
//! - `--memo-mb N`: the tokenizer's fragment memo budget in MiB. The rows above are taken with it off
//!   (the default here, so a repeated pass is an encode and not a lookup); `depth` lines then add
//!   `edit_ms`, the encode of the same text with one letter changed in the middle.
//! - `--fuzz N`: a differential check of the memo, N strings of the corpus's text, each encoded by a
//!   tokenizer with the memo on (`--memo-mb`, 64 when unset) and by one with it off, over `--threads`
//!   threads that share the memo; the ids must be equal. Thread 0 also clears the memo and turns it
//!   off and on again while the others encode. Exits 1 on the first difference and writes the string
//!   beside the ids to the temp directory.
//!
//! `--no-parse-special` encodes with special tokens in the text as plain text; the default is the
//! server's call, `encode(text, false, true)`.

use std::io::Write;
use std::process::ExitCode;
use std::time::Instant;

use tokenizer::Tokenizer;

struct Args {
    model: String,
    docs: String,
    rows: Option<usize>,
    reps: usize,
    threads: usize,
    depths: Vec<usize>,
    ids_out: Option<String>,
    parse_special: bool,
    memo_mb: Option<usize>,
    fuzz: usize,
    seed: u64,
}

fn parse() -> Result<Args, String> {
    let mut a = Args {
        model: String::new(),
        docs: String::new(),
        rows: None,
        reps: 3,
        threads: 1,
        depths: Vec::new(),
        ids_out: None,
        parse_special: true,
        memo_mb: None,
        fuzz: 0,
        seed: 1,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || {
            it.next()
                .ok_or_else(|| format!("{arg} requires an argument"))
        };
        let number = |s: String| {
            s.parse::<usize>()
                .map_err(|e| format!("{arg}: {s:?} is not a count: {e}"))
        };
        match arg.as_str() {
            "-m" | "--model" => a.model = value()?,
            "-f" | "--file" => a.docs = value()?,
            "--rows" => a.rows = Some(number(value()?)?),
            "--reps" => a.reps = number(value()?)?,
            "--threads" => a.threads = number(value()?)?,
            "--depths" => {
                a.depths = value()?
                    .split(',')
                    .map(|s| number(s.to_owned()))
                    .collect::<Result<_, _>>()?;
            }
            "--ids-out" => a.ids_out = Some(value()?),
            "--no-parse-special" => a.parse_special = false,
            "--memo-mb" => {
                let mb = number(value()?)?;
                if mb > usize::MAX >> 20 {
                    return Err(format!("--memo-mb {mb}: more bytes than an address"));
                }
                a.memo_mb = Some(mb);
            }
            "--fuzz" => a.fuzz = number(value()?)?,
            "--seed" => a.seed = number(value()?)? as u64,
            _ => return Err(format!("unknown option '{arg}'")),
        }
    }
    if a.model.is_empty() || a.docs.is_empty() {
        return Err("must specify --model and --file".into());
    }
    if a.threads == 0 || a.reps == 0 {
        return Err("--threads and --reps are at least 1".into());
    }
    Ok(a)
}

/// The documents of a NUL-separated file, the first `rows` of them, the empty ones dropped.
fn documents(bytes: &[u8], rows: Option<usize>) -> Vec<&[u8]> {
    bytes
        .split(|&b| b == 0)
        .filter(|d| !d.is_empty())
        .take(rows.unwrap_or(usize::MAX))
        .collect()
}

/// One pass: every document's ids counted, split round-robin over `threads` that share `tok`.
fn pass(tok: &Tokenizer, docs: &[&[u8]], threads: usize, parse_special: bool) -> (usize, f64) {
    let t = Instant::now();
    let tokens = if threads == 1 {
        docs.iter()
            .map(|d| tok.encode(d, false, parse_special).len())
            .sum()
    } else {
        std::thread::scope(|s| {
            let workers: Vec<_> = (0..threads)
                .map(|k| {
                    s.spawn(move || {
                        docs.iter()
                            .skip(k)
                            .step_by(threads)
                            .map(|d| tok.encode(d, false, parse_special).len())
                            .sum::<usize>()
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|w| w.join().expect("an encode worker panicked"))
                .sum()
        })
    };
    (tokens, t.elapsed().as_secs_f64() * 1e3)
}

fn rates(tokens: usize, bytes: usize, ms: f64) -> String {
    format!(
        "ms={ms:.2} tokens={tokens} mtok_s={:.3} mb_s={:.3}",
        tokens as f64 / ms / 1e3,
        bytes as f64 / ms / 1e3
    )
}

/// The rows joined by two newlines until the text holds `target` tokens (by each row's own count,
/// so the joined text's count is close and is reported as it is), as one text.
fn joined(tok: &Tokenizer, docs: &[&[u8]], target: usize, parse_special: bool) -> Option<Vec<u8>> {
    let mut text = Vec::new();
    let mut tokens = 0;
    for d in docs {
        if !text.is_empty() {
            text.extend_from_slice(b"\n\n");
        }
        text.extend_from_slice(d);
        tokens += tok.encode(d, false, parse_special).len();
        if tokens >= target {
            return Some(text);
        }
    }
    None
}

/// `text` with the first lowercase ASCII letter past its middle upper-cased: one fragment of a chat
/// changes, and the rest of the text is the same.
fn edited(text: &[u8]) -> Option<Vec<u8>> {
    let at = text.len() / 2
        + text[text.len() / 2..]
            .iter()
            .position(u8::is_ascii_lowercase)?;
    let mut edit = text.to_vec();
    edit[at] = edit[at].to_ascii_uppercase();
    Some(edit)
}

fn run(a: &Args) -> Result<(), String> {
    let bytes = std::fs::read(&a.docs).map_err(|e| format!("{}: {e}", a.docs))?;
    let docs = documents(&bytes, a.rows);
    if docs.is_empty() {
        return Err(format!("{} holds no document", a.docs));
    }
    let total: usize = docs.iter().map(|d| d.len()).sum();

    let t = Instant::now();
    let tok = Tokenizer::from_gguf(&a.model).map_err(|e| format!("{}: {e}", a.model))?;
    let tok = if a.fuzz > 0 {
        tok
    } else {
        tok.with_fragment_memo(a.memo_mb.unwrap_or(0) << 20)
    };
    println!("load_ms={:.1}", t.elapsed().as_secs_f64() * 1e3);
    println!("corpus docs={} bytes={total}", docs.len());
    if a.fuzz > 0 {
        return fuzz(a, tok, &docs);
    }

    let t = Instant::now();
    let first = tok.encode(docs[0], false, a.parse_special).len();
    println!(
        "first_call_us={:.0} doc_bytes={} tokens={first}",
        t.elapsed().as_secs_f64() * 1e6,
        docs[0].len()
    );

    for rep in 0..=a.reps {
        let (tokens, ms) = pass(&tok, &docs, a.threads, a.parse_special);
        let name = if rep == 0 { "cold" } else { "warm" };
        println!(
            "pass={name} threads={} {}",
            a.threads,
            rates(tokens, total, ms)
        );
    }

    for &target in &a.depths {
        let Some(text) = joined(&tok, &docs, target, a.parse_special) else {
            println!("depth={target} unreachable: the corpus holds fewer tokens");
            continue;
        };
        let mut ms = Vec::new();
        let mut tokens = 0;
        for _ in 0..=a.reps {
            let t = Instant::now();
            tokens = tok.encode(&text, false, a.parse_special).len();
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let first = ms[0];
        let warm = ms[1..].iter().copied().fold(f64::INFINITY, f64::min);
        let edit = edited(&text).map(|edit| {
            (0..=a.reps)
                .map(|_| {
                    let t = Instant::now();
                    tok.encode(&edit, false, a.parse_special);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::INFINITY, f64::min)
        });
        println!(
            "depth={target} bytes={} tokens={tokens} cold_ms={first:.2} warm_min_ms={warm:.2} warm_mb_s={:.3} edit_min_ms={}",
            text.len(),
            text.len() as f64 / warm / 1e3,
            edit.map_or("n/a".to_owned(), |e| format!("{e:.2}"))
        );
    }

    if let Some(memo) = a.memo_mb.filter(|&m| m > 0) {
        let s = tok.fragment_memo_stats();
        println!("memo_mb={memo} {s:?}");
    }

    if let Some(path) = &a.ids_out {
        let mut out = std::io::BufWriter::new(
            std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?,
        );
        for d in &docs {
            let ids = tok.encode(d, false, a.parse_special);
            let count = u32::try_from(ids.len()).map_err(|e| format!("{path}: {e}"))?;
            out.write_all(&count.to_le_bytes())
                .and_then(|()| {
                    ids.iter()
                        .try_for_each(|id| out.write_all(&id.to_le_bytes()))
                })
                .map_err(|e| format!("{path}: {e}"))?;
        }
        out.flush().map_err(|e| format!("{path}: {e}"))?;
    }
    Ok(())
}

/// xorshift64*: the strings of a seed are the same on every run.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// A random character from the ranges a chat holds: ASCII, Latin, Hangul, kana, CJK, emoji,
/// combining marks, joiners, spaces.
fn random_char(rng: &mut Rng) -> char {
    let (lo, hi): (u32, u32) = match rng.below(12) {
        0..=3 => (0x20, 0x7E),
        4 => (0xA0, 0x24F),
        5 => (0xAC00, 0xD7A3),
        6 => (0x3041, 0x30FF),
        7 => (0x4E00, 0x9FFF),
        8 => (0x1F300, 0x1F64F),
        9 => (0x300, 0x36F),
        10 => (0x2000, 0x206F),
        _ => (0x09, 0x0D),
    };
    char::from_u32(lo + rng.below((hi - lo + 1) as usize) as u32).unwrap_or(' ')
}

/// The string of `text` from byte `start` on for about `len` bytes, cut on character boundaries.
fn slice(text: &str, rng: &mut Rng, len: usize) -> String {
    let mut start = rng.below(text.len().saturating_sub(len).max(1));
    while !text.is_char_boundary(start) {
        start += 1;
    }
    let mut end = (start + len).min(text.len());
    while !text.is_char_boundary(end) {
        end += 1;
    }
    text[start..end].to_owned()
}

/// What one fuzz thread keeps: its source text, the spellings of the vocabulary's `<...>` tokens,
/// and a pool of fragments that comes back again and again so that the memo is hit.
struct Source<'a> {
    docs: Vec<&'a str>,
    specials: Vec<&'a str>,
}

impl Source<'_> {
    fn pool(&self, rng: &mut Rng, n: usize) -> Vec<String> {
        (0..n)
            .map(|_| {
                let doc = self.docs[rng.below(self.docs.len())];
                let len = 100 + rng.below(1900);
                slice(doc, rng, len)
            })
            .collect()
    }

    /// One string: one to six pool fragments, each left as it is or changed (a character replaced,
    /// the tail cut, characters appended, a special spelling put inside, a malformed byte put
    /// inside), glued by a special spelling, a newline or nothing.
    fn string(&self, rng: &mut Rng, pool: &[String]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for _ in 0..1 + rng.below(6) {
            let mut f = pool[rng.below(pool.len())].clone();
            match rng.below(9) {
                0 if !f.is_empty() => {
                    let at = rng.below(f.len());
                    let at = (0..=at).rev().find(|&i| f.is_char_boundary(i)).unwrap_or(0);
                    if at < f.len() {
                        let end = (at + 1..=f.len())
                            .find(|&i| f.is_char_boundary(i))
                            .unwrap_or(f.len());
                        f.replace_range(at..end, &random_char(rng).to_string());
                    }
                }
                1 if !f.is_empty() => {
                    let at = rng.below(f.len());
                    let at = (0..=at).rev().find(|&i| f.is_char_boundary(i)).unwrap_or(0);
                    f.truncate(at);
                }
                2 => (0..1 + rng.below(30)).for_each(|_| f.push(random_char(rng))),
                3 if !self.specials.is_empty() => {
                    let at = (0..=rng.below(f.len().max(1)))
                        .rev()
                        .find(|&i| f.is_char_boundary(i))
                        .unwrap_or(0);
                    f.insert_str(at, self.specials[rng.below(self.specials.len())]);
                }
                _ => {}
            }
            let mut bytes = f.into_bytes();
            if rng.below(40) == 0 {
                // A malformed byte: a continuation byte or a lead below 0xF4 (the BPE decoder
                // refuses a four-byte sequence above U+10FFFF by panicking, in both encoders).
                let at = rng.below(bytes.len() + 1);
                bytes.insert(at, 0x80 + rng.below(0x74) as u8);
            }
            out.extend_from_slice(&bytes);
            match rng.below(8) {
                0..=2 if !self.specials.is_empty() => {
                    out.extend_from_slice(self.specials[rng.below(self.specials.len())].as_bytes());
                }
                3 => out.push(b'\n'),
                _ => {}
            }
        }
        out
    }
}

fn fuzz(a: &Args, tok: Tokenizer, docs: &[&[u8]]) -> Result<(), String> {
    let budget = a.memo_mb.unwrap_or(64) << 20;
    let off = tok.clone().with_fragment_memo(0);
    let on = tok.with_fragment_memo(budget);
    let texts: Vec<&str> = docs
        .iter()
        .filter_map(|d| std::str::from_utf8(d).ok())
        .collect();
    if texts.is_empty() {
        return Err("the corpus holds no valid UTF-8 document".into());
    }
    let all: Vec<&str> = (0..on.n_vocab() as u32)
        .filter_map(|id| on.text(id))
        .filter(|t| {
            t.len() > 2
                && !t.contains(' ')
                && ((t.starts_with('<') && t.ends_with('>'))
                    || (t.starts_with('[') && t.ends_with(']')))
        })
        .collect();
    // At most 400, spread over the vocabulary: the turn markers sit among thousands of `<unusedN>`.
    let stride = all.len().div_ceil(400).max(1);
    let specials: Vec<&str> = all.iter().copied().step_by(stride).collect();
    let source = Source {
        docs: texts,
        specials,
    };
    let per = a.fuzz.div_ceil(a.threads);
    let bytes = std::sync::atomic::AtomicUsize::new(0);
    let bad = std::sync::atomic::AtomicUsize::new(0);
    let t = Instant::now();
    std::thread::scope(|s| {
        for k in 0..a.threads {
            let (on, off, source, bytes, bad) = (&on, &off, &source, &bytes, &bad);
            let seed = a.seed.wrapping_mul(1000).wrapping_add(k as u64);
            s.spawn(move || {
                let mut rng = Rng::new(seed);
                let mut pool = source.pool(&mut rng, 48);
                for i in 0..per {
                    if i % 4000 == 3999 {
                        pool = source.pool(&mut rng, 48);
                    }
                    // Thread 0 also clears the memo, and turns it off and on again, while the others
                    // encode: a clear or a budget change never changes an id.
                    if k == 0 {
                        match i % 5000 {
                            700 | 2100 | 4200 => {
                                on.clear_fragment_memo();
                            }
                            2500 => on.set_fragment_memo_budget(0),
                            3500 => on.set_fragment_memo_budget(budget),
                            _ => {}
                        }
                    }
                    let text = source.string(&mut rng, &pool);
                    let add = rng.below(2) == 0;
                    let parse = rng.below(4) != 0;
                    bytes.fetch_add(text.len(), std::sync::atomic::Ordering::Relaxed);
                    let (got, want) = (on.encode(&text, add, parse), off.encode(&text, add, parse));
                    if got != want {
                        let n = bad.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let at = got.iter().zip(&want).position(|(g, w)| g != w).unwrap_or(got.len().min(want.len()));
                        let path = std::env::temp_dir().join(format!("tokbench-fuzz-fail-{seed}-{i}.bin"));
                        let _ = std::fs::write(&path, &text);
                        eprintln!(
                            "FUZZ MISMATCH thread {k} seed {seed} string {i} add {add} parse {parse}: {} ids vs {} ids, first difference at id {at}; text in {}",
                            got.len(),
                            want.len(),
                            path.display()
                        );
                        if n > 5 {
                            return;
                        }
                    }
                }
            });
        }
    });
    let wall = t.elapsed().as_secs_f64();
    let bad = bad.into_inner();
    println!(
        "fuzz strings={} threads={} seed={} memo_mb={} bytes={} wall_s={wall:.1} mismatches={bad} {:?}",
        per * a.threads,
        a.threads,
        a.seed,
        budget >> 20,
        bytes.into_inner(),
        on.fragment_memo_stats()
    );
    if bad > 0 {
        return Err(format!(
            "{bad} strings encoded to different ids with the memo on"
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("bloomery-tokbench: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bloomery-tokbench: {e}");
            ExitCode::FAILURE
        }
    }
}
