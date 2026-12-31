//! The teacher-forced logits walk of the quality tool (`tools/quality.sh`, scored by `tools/logits-kld.py --boot`):
//! every document's ids are fed from a reset, and each position's argmax, log-sum-exp, next id's logit and top-k
//! logits are written in the text form `generate_metal --logits-dump` writes, so one scorer reads both. The decode walk
//! is one step a token (the captured graph where the load has one); a body's own prompt walk hands its rows to
//! [`Dump::row`] too.

use bloomery_gpu::GpuModel;
use bloomery_gpu::model::ChainBody;
use bloomery_gpu_gates::GateError;
use std::fmt::Write as _;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// One document of the token set.
pub struct Doc {
    pub domain: String,
    pub name: String,
    pub ids: Vec<u32>,
    /// The position ranges the scorer reads (`a-b,c-d`, half open), empty for every position.
    pub scored: String,
}

impl Doc {
    /// The prompt a warm walk runs: the ids up to and with the first scored position, at least one id short of the
    /// document.
    pub fn prompt_len(&self) -> Result<usize, GateError> {
        self.scored
            .split(['-', ','])
            .next()
            .and_then(|a| a.parse::<usize>().ok())
            .map(|a| a + 1)
            .filter(|&n| n < self.ids.len())
            .ok_or_else(|| {
                format!(
                    "document {}: a warm walk needs a scored range that starts inside the ids, got {:?} of {}",
                    self.name,
                    self.scored,
                    self.ids.len()
                )
                .into()
            })
    }
}

/// `<domain>\t<name>\t<id,id,...>[\t<a-b,c-d>]`, one document a line; `#` lines and empty lines skipped.
pub fn read_docs(path: &Path) -> Result<Vec<Doc>, GateError> {
    let at = |e: String| -> GateError { format!("--score-docs {}: {e}", path.display()).into() };
    let text = std::fs::read_to_string(path).map_err(|e| at(e.to_string()))?;
    let mut docs = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut f = line.split('\t');
        let (Some(domain), Some(name), Some(ids), scored, None) =
            (f.next(), f.next(), f.next(), f.next(), f.next())
        else {
            return Err(at(format!(
                "line {}: not <domain>\\t<name>\\t<ids>[\\t<ranges>]",
                n + 1
            )));
        };
        let ids = ids
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<u32>, _>>()
            .map_err(|e| at(format!("line {}: {e}", n + 1)))?;
        if ids.len() < 2 {
            return Err(at(format!(
                "line {}: a document of {} ids",
                n + 1,
                ids.len()
            )));
        }
        docs.push(Doc {
            domain: domain.to_owned(),
            name: name.to_owned(),
            ids,
            scored: scored.unwrap_or_default().to_owned(),
        });
    }
    if docs.is_empty() {
        return Err(at("no document".into()));
    }
    Ok(docs)
}

/// The dump of a walk: the file, and beside it `<file>.labels` (`<sequence>\t<domain>`). A run over a file that holds
/// whole sequences of this header continues after them.
pub struct Dump {
    file: BufWriter<std::fs::File>,
    path: PathBuf,
    top: usize,
    /// Sequences the file already held.
    pub done: usize,
    order: Vec<u32>,
    line: String,
}

/// The rows a sequence line of `file` promises and the byte its text ends at, over the whole sequences the file holds.
fn whole_sequences(text: &str) -> (usize, usize) {
    let (mut done, mut end, mut at) = (0, 0, 0);
    let mut want: Option<usize> = None;
    for line in text.split_inclusive('\n') {
        at += line.len();
        if !line.ends_with('\n') {
            break;
        }
        if line.starts_with("# ") {
            if done == 0 {
                end = at;
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("seq ") {
            want = rest
                .split_whitespace()
                .find_map(|w| w.strip_prefix("n="))
                .and_then(|w| w.parse().ok());
        } else if line.starts_with("pos ") {
            // Whole when the row of the last id is in: a warm walk's sequence starts past 0.
            let at_pos: Option<usize> = line.split_whitespace().nth(2).and_then(|w| w.parse().ok());
            if want.is_some() && at_pos.map(|p| p + 1) == want {
                done += 1;
                end = at;
                want = None;
            }
        }
    }
    (done, end)
}

/// The sequence index and ids of a `seq <k> n=<count> given=<count> ids=<id,...>` line.
fn seq_ids(line: &str) -> Option<(usize, Vec<u32>)> {
    let mut words = line.strip_prefix("seq ")?.split_whitespace();
    let k = words.next()?.parse().ok()?;
    let ids = words.find_map(|w| w.strip_prefix("ids="))?;
    let ids = ids.split(',').map(str::parse).collect::<Result<_, _>>();
    Some((k, ids.ok()?))
}

impl Dump {
    pub fn open(path: &Path, header: &str, top: usize, docs: &[Doc]) -> Result<Dump, GateError> {
        let at = |e: std::io::Error| -> GateError {
            format!("--score-out {}: {e}", path.display()).into()
        };
        let first = format!(
            "# logits-dump 1 {header} top={top} sequences={}\n",
            docs.len()
        );
        let (done, keep) = match std::fs::read_to_string(path) {
            Ok(text) => {
                if !text.starts_with(&first) {
                    return Err(format!(
                        "--score-out {}: the file there was written by another run (its header differs); remove it",
                        path.display()
                    )
                    .into());
                }
                let (done, end) = whole_sequences(&text);
                for line in text[..end].lines() {
                    let Some((k, ids)) = seq_ids(line) else {
                        continue;
                    };
                    if docs.get(k).is_none_or(|d| d.ids != ids) {
                        return Err(format!(
                            "--score-out {}: sequence {k} there holds other ids than the token set; remove the file",
                            path.display()
                        )
                        .into());
                    }
                }
                (done, end as u64)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (0, 0),
            Err(e) => return Err(at(e)),
        };
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(path)
            .map_err(at)?;
        file.set_len(keep).map_err(at)?;
        let mut file = BufWriter::with_capacity(1 << 20, file);
        std::io::Seek::seek(&mut file, std::io::SeekFrom::Start(keep)).map_err(at)?;
        if keep == 0 {
            file.write_all(first.as_bytes()).map_err(at)?;
        }
        let labels: String = docs
            .iter()
            .enumerate()
            .map(|(k, d)| {
                let tail = if d.scored.is_empty() {
                    String::new()
                } else {
                    format!("\t{}", d.scored)
                };
                format!("{k}\t{}{tail}\n", d.domain)
            })
            .collect();
        std::fs::write(format!("{}.labels", path.display()), labels).map_err(at)?;
        Ok(Dump {
            file,
            path: path.to_owned(),
            top,
            done,
            order: Vec::new(),
            line: String::new(),
        })
    }

    pub fn seq(&mut self, k: usize, ids: &[u32]) -> Result<(), GateError> {
        let list: Vec<String> = ids.iter().map(u32::to_string).collect();
        let n = ids.len();
        writeln!(self.file, "seq {k} n={n} given={n} ids={}", list.join(","))
            .map_err(|e| format!("--score-out {}: {e}", self.path.display()).into())
    }

    /// Position `pos` of sequence `k`: the logits after `ids[..=pos]`, and `next` = `ids[pos + 1]` where there is one.
    pub fn row(
        &mut self,
        k: usize,
        pos: usize,
        logits: &[f32],
        next: Option<u32>,
    ) -> Result<(), GateError> {
        let n = logits.len();
        if n < self.top {
            return Err(format!("a row of {n} logits, --score-top is {}", self.top).into());
        }
        let mut max = f32::NEG_INFINITY;
        let mut best = 0usize;
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() {
                return Err(format!("sequence {k} position {pos}: logit {i} is {l}").into());
            }
            if l > max {
                (max, best) = (l, i);
            }
        }
        let m = f64::from(max);
        let lse = m + logits
            .iter()
            .map(|&l| (f64::from(l) - m).exp())
            .sum::<f64>()
            .ln();
        let by = |&a: &u32, &b: &u32| {
            logits[b as usize]
                .total_cmp(&logits[a as usize])
                .then(a.cmp(&b))
        };
        self.order.clear();
        self.order.extend(0..n as u32);
        self.order.select_nth_unstable_by(self.top - 1, by);
        self.order[..self.top].sort_unstable_by(by);
        self.line.clear();
        let _ = write!(self.line, "pos {k} {pos} id={best} lse={lse}");
        if let Some(t) = next {
            let l = logits
                .get(t as usize)
                .ok_or_else(|| format!("sequence {k}: id {t} is past {n} logits"))?;
            let _ = write!(self.line, " nx={l}");
        }
        self.line.push_str(" top=");
        for (j, &i) in self.order[..self.top].iter().enumerate() {
            if j > 0 {
                self.line.push(' ');
            }
            let _ = write!(self.line, "{i}:{}", logits[i as usize]);
        }
        self.line.push('\n');
        self.file
            .write_all(self.line.as_bytes())
            .map_err(|e| format!("--score-out {}: {e}", self.path.display()).into())
    }

    /// The sequence is whole: its rows on disk, so that a stopped run keeps it.
    pub fn close_seq(&mut self) -> Result<(), GateError> {
        self.file
            .flush()
            .map_err(|e| format!("--score-out {}: {e}", self.path.display()).into())
    }
}

/// Progress of one walk, a line a document.
pub struct Progress {
    start: Instant,
    total: usize,
    done: usize,
}

impl Progress {
    #[must_use]
    pub fn new(docs: &[Doc], from: usize) -> Progress {
        Progress {
            start: Instant::now(),
            total: docs.iter().skip(from).map(|d| d.ids.len()).sum(),
            done: 0,
        }
    }

    pub fn doc(&mut self, what: &str, k: usize, docs: &[Doc]) {
        self.done += docs[k].ids.len();
        let s = self.start.elapsed().as_secs_f64();
        eprintln!(
            "score {what}: doc {}/{} {} {} ids={} total={}/{} elapsed_s={s:.1} eta_s={:.0}",
            k + 1,
            docs.len(),
            docs[k].domain,
            docs[k].name,
            docs[k].ids.len(),
            self.done,
            self.total,
            s / self.done as f64 * (self.total - self.done) as f64
        );
    }
}

/// The decode walk: every document from a reset, one `step` a token, each position's logits read back.
pub fn walk_decode<B: ChainBody>(
    m: &mut GpuModel<B>,
    docs: &[Doc],
    dump: &mut Dump,
) -> Result<(), GateError> {
    let mut row = vec![0f32; m.n_vocab()?];
    let mut progress = Progress::new(docs, dump.done);
    let (mut step, mut write) = (Duration::ZERO, Duration::ZERO);
    for (k, d) in docs.iter().enumerate().skip(dump.done) {
        m.reset()?;
        dump.seq(k, &d.ids)?;
        for pos in 0..d.ids.len() {
            let t = Instant::now();
            m.step(&d.ids[pos..=pos])?;
            m.logits_into(&mut row)?;
            let stepped = t.elapsed();
            dump.row(k, pos, &row, d.ids.get(pos + 1).copied())?;
            step += stepped;
            write += t.elapsed() - stepped;
        }
        dump.close_seq()?;
        progress.doc("decode", k, docs);
    }
    eprintln!(
        "score decode: step_s={:.1} dump_s={:.1}",
        step.as_secs_f64(),
        write.as_secs_f64()
    );
    Ok(())
}

/// The warm walk: every document from a reset, the ids before its first scored position (and that one) run by
/// `prompt`, then one `step` a token. The rows are the last prompt row and every step's: what a change of the prompt
/// pass reaches through the cache and the state it leaves.
pub fn walk_warm<B: ChainBody>(
    m: &mut GpuModel<B>,
    docs: &[Doc],
    dump: &mut Dump,
    mut prompt: impl FnMut(&mut GpuModel<B>, &[u32]) -> Result<u32, GateError>,
) -> Result<(), GateError> {
    let mut row = vec![0f32; m.n_vocab()?];
    let mut progress = Progress::new(docs, dump.done);
    let (mut fed, mut step, mut write) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    for (k, d) in docs.iter().enumerate().skip(dump.done) {
        let n = d.prompt_len()?;
        m.reset()?;
        dump.seq(k, &d.ids)?;
        let t = Instant::now();
        let id = prompt(m, &d.ids[..n])?;
        m.logits_into(&mut row)?;
        fed += t.elapsed();
        // The row read back is the prompt's last one: its argmax is the pass's own.
        let best = row
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |(b, max), (i, &l)| {
                if l > max { (i, l) } else { (b, max) }
            })
            .0;
        if best as u32 != id {
            return Err(format!(
                "document {}: the prompt's argmax is {id}, the row read back after it has {best}",
                d.name
            )
            .into());
        }
        dump.row(k, n - 1, &row, d.ids.get(n).copied())?;
        for pos in n..d.ids.len() {
            let t = Instant::now();
            m.step(&d.ids[pos..=pos])?;
            m.logits_into(&mut row)?;
            let stepped = t.elapsed();
            dump.row(k, pos, &row, d.ids.get(pos + 1).copied())?;
            step += stepped;
            write += t.elapsed() - stepped;
        }
        dump.close_seq()?;
        progress.doc("warm", k, docs);
    }
    eprintln!(
        "score warm: prompt_s={:.1} step_s={:.1} dump_s={:.1}",
        fed.as_secs_f64(),
        step.as_secs_f64(),
        write.as_secs_f64()
    );
    Ok(())
}
