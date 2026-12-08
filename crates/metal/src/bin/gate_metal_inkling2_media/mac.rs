//! The clauses of `gate_metal_inkling2_media`, over one session of an Inkling 2 Mini text file
//! (`--model`, the MLX folder) and the oracle's one image request: the ids of
//! `ref_inkling2_vis_chatids_i1` (the picture `vis-640x400`, 160 pad ids at 14..174, then a
//! sentence asking for its description) and the frozen tower rows of `ref_inkling2_vis_taps`
//! (`vis-640x400/embd`, 160 x 2,304, the projector's output). The other engine's answer is mlx-lm's
//! own `inkling2` on the same folder fed the same rows (`tools/mlx-ink2-media.py`, the pins in
//! `pins/`): the image request's picks, and the calibration request's (the same ids with the pads
//! taken out, no rows).
//!
//! - `request` (host): the sets give the request the pins were taken on (the prompt's ids and the
//!   rows by their sha256, the span), and the pins tell the picture from its absence: the image
//!   request's answer names a circle, a square and BLOOMERY, the calibration's names no circle and
//!   no BLOOMERY.
//! - `text`: with no image, a session that takes images gives the logits of the text path bit for
//!   bit: the calibration prompt and three steps, before `enable_media` and after it.
//! - `calibrate`: the calibration request, each pin pick fed back (teacher-forced), picks the pin's
//!   ids by the margin rule: a pick that parts from the pin's where the pin's top-two margin is
//!   [`MARGIN_FLOOR`] or more is red, one under it a near-tie. It says the instrument holds on text.
//! - `first-ids`: the image request with the frozen rows over its span, by the same rule against
//!   the image pin, and its picks read as text name the picture.
//! - `steps`: a step puts an image's rows in as a pass does: the image prompt stepped id by id
//!   (`PrefillMode::Steps`) walks the image pin by the same rule. Its first logits' distance from
//!   the pass's is printed beside that of the same ids fed as text (a prompt of the same length):
//!   the step and the pass are other kernels, so the distance is a fact, not the rule.
//! - `inside`: a cut never lands inside an image: with a point inside the span, the call's pick and
//!   first logits are the call's with no point, bit for bit; a keep asked there is granted at the
//!   image's start and a cut there is refused by name; an image call whose span the call cuts is
//!   refused by name and leaves the session where it stood.
//! - `save`: a sequence that holds an image is not saved (`StateFault::Format`, by name, the session
//!   unmoved); cut back to the image's start, the same session saves.
//! - `reset`: an image call then a reset gives the fresh text logits bit for bit; an image call cut
//!   back to the image's start, then the request's tail, gives the logits of the same ids fed with
//!   no image bit for bit.
//!
//! The pins are frozen: one mlx-lm run each, recorded in `pins/PROVENANCE` (mlx-lm's version and
//! commit, the folder's files, the rows' and ids' sha256, the command, the date); the gate never
//! runs mlx. Before the session opens, the folder `--model` names is held to that record (every
//! file's size, the small files' sha256), so a run on another folder is named, not judged.
//!
//! The clauses run in this order on the one session (its open is most of the wall).
//! Flags: `--model PATH`, `--list`. The sets are read under `BLOOMERY_DATA`.
//!
//! Each clause's verdict is a pure function over what the clause saw ([`first_ids_verdict`],
//! [`steps_verdict`], [`inside_verdict`], [`save_verdict`], [`reset_verdict`] over [`first_moved`]),
//! and the tests below show each red on the input a broken session would give it, with no device.
//! That the clause feeds the verdict what the session did is the device run's: a mutant of the
//! session is not run on any Mac (one panicked a Mac's kernel on 2026-12-08).

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use bloomery_device::conformance::{Clause, Report, Verdict};
use bloomery_metal::arch::inkling2::Session;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::session::media::{ImageCall, ImageRows, RowKey};
use model_hf::ModelFile;
use refset::arch::inkling2::vis::{CHATIDS, TAPS};
use refset::clefvis::{ClefvisSet, EMBD};
use runtime::prompt::PrefillMode;
use runtime::seqbytes::{SeqBytes, StateFault};
use runtime::{Out, Target, Want};
use sha2::{Digest, Sha256};
use tokenizer::Tokenizer;
use vision::arch::inkling2v::media::{END_MESSAGE_ID, IMAGE_PAD_ID};

const NAME: &str = "gate_metal_inkling2_media";

const CLAUSES: [&str; 8] = [
    "request",
    "text",
    "calibrate",
    "first-ids",
    "steps",
    "inside",
    "save",
    "reset",
];

/// The session's cache rows: room for the request and its 200 picks, and a checkpoint ledger of
/// five slots (`seqstate::Price::budget`), so one call's points (the image's start, a point inside
/// it, its block's end, the call's end) all stand.
const CTX: usize = 16384;

/// The steps after a prompt whose logits the text clauses compare.
const STEPS: usize = 3;

/// The classification floor of a pick (`gpu-gates` `prompts::MARGIN_FLOOR`, the inkling2 e2e
/// gate's `k_greedy`): a pin pick whose top-two margin is under it is a near-tie another engine's
/// numerics may flip.
///
/// PIN(2026-12-08): the shared floor (`gpu-gates` `prompts.rs`, PIN(2026-09-21), derived there from
/// a reference's own margin distribution and two backends' disagreements). Derivation for this
/// pin: a pick parts from the pin's only where the two engines' logits move the top two apart by
/// more than its margin, so a move of at most `d` a logit flips no pick clear by `2d`. The pin
/// keeps picks and margins, not rows, so the cross-engine `d` is not measured; the largest move
/// this gate measures between two of this engine's own paths on the image prompt (a step against
/// a pass, the `steps` clause) was 0.1556 on 2026-12-08, and `2 x 0.1556 = 0.311` is under the
/// floor. The pins' margins (`pins/`): the image pin's least is 0.093, 10 of its 200 under the
/// floor; the calibration's least is 0.000, 33 of 200 under it. On 2026-12-08 the session's 400
/// teacher-forced picks met both pins at every step (no near-tie parted). It is a classification
/// floor, not a band: raising it hides faults.
const MARGIN_FLOOR: f32 = 0.5;

/// The rows' width: the text model's hidden size, the projector's output.
const WIDTH: usize = 2304;

/// The picture of the request, its node in the taps set.
const PICTURE: &str = "vis-640x400";

/// The words the picture's description names (a red circle, a blue square, the text
/// "BLOOMERY 2026"), each read in the image request's answer; the calibration's names none of
/// [`ABSENT`].
const WORDS: [&str; 3] = ["circle", "square", "BLOOMERY"];
const ABSENT: [&str; 2] = ["circle", "BLOOMERY"];

/// The pins: mlx-lm's picks on the same folder (`tools/mlx-ink2-media.py`).
const PIN_IMAGE: &str = include_str!("pins/inkling2-media.txt");
const PIN_TEXT: &str = include_str!("pins/inkling2-media-text.txt");

/// The pins' provenance: the run's record, and the model folder's files (`file <sha256> <bytes>
/// <name>`) the folder `--model` names must hold ([`check_folder`]).
const PROVENANCE: &str = include_str!("pins/PROVENANCE");

/// The size up to which [`check_folder`] hashes a file of the folder; a larger one (a shard) is
/// held to its size alone, so the check reads about 26 MB, not the shards' 17 GB.
const HASHED_UP_TO: u64 = 64 << 20;

/// The marker an answer's text follows, past its thinking.
const CONTENT_TEXT: &str = "<|content_text|>";

pub fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse(&args) {
        Ok(a) => a,
        Err(e) => {
            println!("{NAME}: {e}");
            return ExitCode::from(64);
        }
    };
    if args.list {
        for c in CLAUSES {
            println!("{c}");
        }
        return ExitCode::SUCCESS;
    }
    let mut report = Report::new();
    match open(&args) {
        Err(e) => report.clause("open", Err(e)),
        Ok(mut run) => {
            for name in CLAUSES {
                report.clause(name, clause(name, &mut run));
            }
        }
    }
    report.finish(NAME)
}

// ------------------------------------------------------------------- flags

struct Args {
    model: Option<PathBuf>,
    list: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        model: None,
        list: false,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--model" | "-m" => {
                let v = it.next().ok_or("--model takes a value")?;
                a.model = Some(PathBuf::from(v));
            }
            "--list" => a.list = true,
            other => {
                return Err(format!(
                    "unknown flag {other}; usage: {NAME} --model INKLING2-MINI | --list"
                ));
            }
        }
    }
    if !a.list && a.model.is_none() {
        return Err(format!(
            "--model names the Inkling 2 Mini folder; usage: {NAME} --model INKLING2-MINI | --list"
        ));
    }
    Ok(a)
}

// ------------------------------------------------------------------- the request and its pins

/// The oracle's request: its ids (the pads repeated over the span), the span, the tower's grid
/// and its rows, row-major.
struct Request {
    ids: Vec<u32>,
    at: usize,
    len: usize,
    grid: (usize, usize),
    rows: Vec<f32>,
}

impl Request {
    /// The calibration request: the same ids with the span's pads taken out.
    fn text_ids(&self) -> Vec<u32> {
        let mut ids = self.ids[..self.at].to_vec();
        ids.extend_from_slice(&self.ids[self.at + self.len..]);
        ids
    }

    /// The ids past the span: the `<|end_message|>` that closes the image's block, then the
    /// question.
    fn tail(&self) -> &[u32] {
        &self.ids[self.at + self.len..]
    }
}

/// The request from the sets under `BLOOMERY_DATA`.
fn request() -> Result<Request, String> {
    let chat = ClefvisSet::open(&CHATIDS.path(CHATIDS.sets[0]), &CHATIDS)
        .map_err(|e| format!("{}: {e}", CHATIDS.sets[0]))?;
    let ids = chat.ids().map_err(|e| e.to_string())?;
    let [span] = &chat.spans[..] else {
        return Err(format!(
            "{}: {} spans, the gate's request holds one",
            CHATIDS.sets[0],
            chat.spans.len()
        ));
    };
    let taps = ClefvisSet::open(&TAPS.path(TAPS.sets[0]), &TAPS)
        .map_err(|e| format!("{}: {e}", TAPS.sets[0]))?;
    let (_, rows) = taps
        .tap(PICTURE, EMBD)
        .map_err(|e| format!("{}: {PICTURE}/{EMBD}: {e}", TAPS.sets[0]))?;
    let req = Request {
        ids,
        at: span.at,
        len: span.len,
        grid: (span.nx, span.ny),
        rows,
    };
    shape(&req)?;
    Ok(req)
}

/// The request's own shape: its span's ids are the pad, the id after it ends the image's block,
/// the grid holds the span, the rows fill it.
fn shape(req: &Request) -> Result<(), String> {
    let span = req.at..req.at + req.len;
    if span.end >= req.ids.len() {
        return Err(format!(
            "the span {}..{} runs past the request's {} ids",
            span.start,
            span.end,
            req.ids.len()
        ));
    }
    if let Some(i) = span.clone().find(|&i| req.ids[i] != IMAGE_PAD_ID) {
        return Err(format!(
            "id {i} inside the span is {}, not the pad {IMAGE_PAD_ID}",
            req.ids[i]
        ));
    }
    if req.ids[..span.start]
        .iter()
        .chain(req.tail())
        .any(|&id| id == IMAGE_PAD_ID)
    {
        return Err("a pad id outside the span".to_owned());
    }
    if req.ids[span.end] != END_MESSAGE_ID {
        return Err(format!(
            "the id after the span is {}, not <|end_message|> {END_MESSAGE_ID}",
            req.ids[span.end]
        ));
    }
    if req.grid.0 * req.grid.1 != req.len || req.rows.len() != req.len * WIDTH {
        return Err(format!(
            "a {}x{} grid and {} values for a span of {} rows of {WIDTH}",
            req.grid.0,
            req.grid.1,
            req.rows.len(),
            req.len
        ));
    }
    Ok(())
}

/// A pin: mlx-lm's picks on a prompt, each with its row's top-two margin.
#[derive(Debug)]
struct Pin {
    family: String,
    prompt: usize,
    span: Option<(usize, usize)>,
    rows_sha256: Option<String>,
    ids_sha256: String,
    ids: Vec<u32>,
    margins: Vec<f32>,
}

/// A pin file, every line named and counted.
fn parse_pin(text: &str) -> Result<Pin, String> {
    let mut lines = std::collections::HashMap::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let (k, v) = line
            .split_once(' ')
            .ok_or_else(|| format!("a pin line with no value: {line:?}"))?;
        if lines.insert(k, v).is_some() {
            return Err(format!("the pin names `{k}` twice"));
        }
    }
    let get = |k: &str| {
        lines
            .get(k)
            .copied()
            .ok_or_else(|| format!("the pin has no `{k}`"))
    };
    if get("version")? != "1" {
        return Err(format!("pin version {}, want 1", get("version")?));
    }
    let num = |k: &str| -> Result<usize, String> {
        get(k)?.parse().map_err(|e| format!("pin `{k}`: {e}"))
    };
    let span = match lines.get("span") {
        None => None,
        Some(v) => match v
            .split(' ')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()
        {
            Ok(p) if p.len() == 2 => Some((p[0], p[1])),
            _ => return Err(format!("pin `span {v}`: want two counts")),
        },
    };
    let ids = get("ids")?
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<u32>, _>>()
        .map_err(|e| format!("pin `ids`: {e}"))?;
    let margins = get("margins")?
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<f32>, _>>()
        .map_err(|e| format!("pin `margins`: {e}"))?;
    let steps = num("steps")?;
    if ids.len() != steps || margins.len() != steps {
        return Err(format!(
            "the pin names {steps} steps with {} ids and {} margins",
            ids.len(),
            margins.len()
        ));
    }
    Ok(Pin {
        family: get("family")?.to_owned(),
        prompt: num("prompt")?,
        span,
        rows_sha256: lines.get("rows_sha256").map(|s| (*s).to_owned()),
        ids_sha256: get("ids_sha256")?.to_owned(),
        ids,
        margins,
    })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn ids_sha256(ids: &[u32]) -> String {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    hex(&h.finalize())
}

/// The sha256 of the rows' f32 little-endian bytes: the pin's `rows_sha256`, and the rows' key in
/// the session.
fn rows_digest(rows: &[f32]) -> [u8; 32] {
    let mut h = Sha256::new();
    for v in rows {
        h.update(v.to_le_bytes());
    }
    h.finalize().into()
}

fn rows_sha256(rows: &[f32]) -> String {
    hex(&rows_digest(rows))
}

/// Whether `pin` was taken on the prompt `ids` with `rows` over `span` (`None`: no image).
fn pin_matches(
    pin: &Pin,
    ids: &[u32],
    span: Option<(usize, usize)>,
    rows: Option<&[f32]>,
) -> Result<(), String> {
    let at = |what: &str| format!("pin {}: {what}", pin.family);
    if pin.prompt != ids.len() {
        return Err(at(&format!(
            "a prompt of {} ids, the request's has {}",
            pin.prompt,
            ids.len()
        )));
    }
    if pin.ids_sha256 != ids_sha256(ids) {
        return Err(at("another prompt's ids (ids_sha256)"));
    }
    if pin.span != span {
        return Err(at(&format!("span {:?}, the request's {span:?}", pin.span)));
    }
    if pin.rows_sha256.as_deref() != rows.map(rows_sha256).as_deref() {
        return Err(at("other rows over the span (rows_sha256)"));
    }
    Ok(())
}

/// One file of the folder the pins were taken on: its sha256, its size and its name.
#[derive(Debug, PartialEq)]
struct FolderFile {
    sha256: String,
    bytes: u64,
    name: String,
}

/// The `file` lines of a provenance; any other line is the record. A `file` line of another
/// shape is named, and a provenance with none is refused.
fn folder_files(provenance: &str) -> Result<Vec<FolderFile>, String> {
    let mut out = Vec::new();
    for line in provenance.lines() {
        let Some(rest) = line.strip_prefix("file ") else {
            continue;
        };
        let f: Vec<&str> = rest.split(' ').collect();
        let [sha256, bytes, name] = f[..] else {
            return Err(format!(
                "a provenance `file` line of {} fields: {line:?}",
                f.len()
            ));
        };
        let bytes = bytes
            .parse()
            .map_err(|e| format!("a provenance `file` line's size: {e}: {line:?}"))?;
        if sha256.len() != 64 || name.contains('/') {
            return Err(format!("a provenance `file` line: {line:?}"));
        }
        out.push(FolderFile {
            sha256: sha256.to_owned(),
            bytes,
            name: name.to_owned(),
        });
    }
    if out.is_empty() {
        return Err("the provenance names no file of the pins' model folder".to_owned());
    }
    Ok(out)
}

/// The folder `dir` holds every file of `provenance` at its size, and each one up to
/// [`HASHED_UP_TO`] with its sha256: the pins were taken on this folder. Each miss is named;
/// the answer is the count of files checked and of those hashed.
fn check_folder(provenance: &str, dir: &std::path::Path) -> Result<(usize, usize), String> {
    let files = folder_files(provenance)?;
    let mut hashed = 0;
    for f in &files {
        let path = dir.join(&f.name);
        let at = |what: String| {
            format!(
                "{}: {what}: the pins were taken on another folder (pins/PROVENANCE)",
                path.display()
            )
        };
        let bytes = std::fs::metadata(&path)
            .map_err(|e| at(e.to_string()))?
            .len();
        if bytes != f.bytes {
            return Err(at(format!("{bytes} bytes, the provenance's {}", f.bytes)));
        }
        if bytes <= HASHED_UP_TO {
            let data = std::fs::read(&path).map_err(|e| at(e.to_string()))?;
            let sha = hex(&Sha256::digest(&data));
            if sha != f.sha256 {
                return Err(at(format!("sha256 {sha}, the provenance's {}", f.sha256)));
            }
            hashed += 1;
        }
    }
    Ok((files.len(), hashed))
}

/// How a run's picks meet a pin's: each part is the step, the run's pick, the pin's and its margin.
#[derive(Debug, PartialEq)]
struct Judged {
    near: Vec<(usize, u32, u32, f32)>,
}

/// The margin rule: a pick that parts from the pin's where the pin's margin is [`MARGIN_FLOOR`] or
/// more is red, the first such named; one under it is a near-tie, listed.
fn judge(picks: &[u32], pin: &Pin) -> Result<Judged, String> {
    if picks.len() != pin.ids.len() {
        return Err(format!(
            "{} picks against the pin's {}",
            picks.len(),
            pin.ids.len()
        ));
    }
    let mut near = Vec::new();
    for (i, (&got, (&want, &m))) in picks
        .iter()
        .zip(pin.ids.iter().zip(&pin.margins))
        .enumerate()
    {
        if got == want {
            continue;
        }
        if m >= MARGIN_FLOOR {
            return Err(format!(
                "step {i}: {got}, the pin {want} at margin {m:.3} ≥ the floor {MARGIN_FLOOR}"
            ));
        }
        near.push((i, got, want, m));
    }
    Ok(Judged { near })
}

/// The words of `want` the answer does not name.
fn missing<'a>(answer: &str, want: &[&'a str]) -> Vec<&'a str> {
    want.iter()
        .copied()
        .filter(|w| !answer.contains(w))
        .collect()
}

/// The words of `banned` the answer names.
fn named<'a>(answer: &str, banned: &[&'a str]) -> Vec<&'a str> {
    banned
        .iter()
        .copied()
        .filter(|w| answer.contains(w))
        .collect()
}

// ------------------------------------------------------------------- the run

struct Run {
    session: Session,
    tok: Tokenizer,
    req: Request,
    text_ids: Vec<u32>,
    image_pin: Pin,
    text_pin: Pin,
    rows: Arc<ImageRows>,
    /// The calibration prompt's logits and steps before `enable_media`.
    plain: Vec<Vec<f32>>,
}

/// The sets, the pins, the text file and its session (the plain text run taken before it takes
/// images), and the frozen rows uploaded.
fn open(args: &Args) -> Result<Run, String> {
    let Some(model) = &args.model else {
        return Err("--model is required".to_owned());
    };
    let req = request()?;
    let text_ids = req.text_ids();
    let image_pin = parse_pin(PIN_IMAGE)?;
    let text_pin = parse_pin(PIN_TEXT)?;
    let folder = if model.is_dir() {
        model.as_path()
    } else {
        model.parent().unwrap_or(model)
    };
    let (held, hashed) = check_folder(PROVENANCE, folder)?;
    println!(
        "folder: {} holds the pins' {held} files ({hashed} hashed, the rest by size)",
        folder.display()
    );
    let file = ModelFile::open(model).map_err(|e| format!("{}: {e}", model.display()))?;
    let tok = file.tokenizer().map_err(|e| e.to_string())?;
    let instance = Session::instance_of(&file, CTX).map_err(|e| e.to_string())?;
    let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut session =
        Session::open(&device, device.library(), &file, CTX).map_err(|e| e.to_string())?;
    drop(file);
    println!(
        "model: {} opened in {:.1} s, ctx {CTX}, checkpoints every {} ({} slots)",
        model.display(),
        t0.elapsed().as_secs_f64(),
        session.checkpoint_every(),
        session.checkpoint_capacity()
    );
    let plain = text_run(&mut session, &text_ids, &[])?;
    session.reset().map_err(|e| e.to_string())?;
    session
        .enable_media(IMAGE_PAD_ID, Some(END_MESSAGE_ID))
        .map_err(|e| e.to_string())?;
    let key = RowKey(rows_digest(&req.rows));
    let rows = Arc::new(ImageRows::upload(&device, key, req.grid, WIDTH, &req.rows)?);
    println!(
        "request: {} ids, {PICTURE} at {}..{} ({}x{} rows of {WIDTH}), calibration {} ids",
        req.ids.len(),
        req.at,
        req.at + req.len,
        req.grid.0,
        req.grid.1,
        text_ids.len()
    );
    Ok(Run {
        session,
        tok,
        req,
        text_ids,
        image_pin,
        text_pin,
        rows,
        plain,
    })
}

fn clause(name: &str, run: &mut Run) -> Clause {
    match name {
        "request" => request_clause(run),
        "text" => text(run),
        "calibrate" => calibrate(run),
        "first-ids" => first_ids(run),
        "steps" => steps(run),
        "inside" => inside(run),
        "save" => save(run),
        "reset" => reset(run),
        other => Err(format!("no clause named {other}")),
    }
}

// ------------------------------------------------------------------- helpers

/// A prompt of `ids` with a point at each of `marks`, then `STEPS` greedy steps: each logits
/// row, the prompt's first.
fn text_run(s: &mut Session, ids: &[u32], marks: &[u32]) -> Result<Vec<Vec<f32>>, String> {
    let (mut id, row) = match s
        .prompt_marked(ids, marks, Want::Logits)
        .map_err(|e| e.to_string())?
    {
        Out::Logits { argmax, row } => (argmax, row.to_vec()),
        Out::Argmax(_) => return Err("a logits prompt answered with no row".to_owned()),
    };
    let mut rows = vec![row];
    for _ in 0..STEPS {
        let (next, row) = match Target::step(s, id, Want::Logits).map_err(|e| e.to_string())? {
            Out::Logits { argmax, row } => (argmax, row.to_vec()),
            Out::Argmax(_) => return Err("a logits step answered with no row".to_owned()),
        };
        rows.push(row);
        id = next;
    }
    Ok(rows)
}

/// The image call of the request, a point at each of `marks`: the pick after its last id.
fn image_call(run: &mut Run, marks: &[u32]) -> Result<u32, String> {
    let call = [ImageCall {
        at: run.req.at,
        rows: Arc::clone(&run.rows),
    }];
    run.session
        .prompt_media(&run.req.ids, marks, &call)
        .map_err(|e| e.to_string())
}

/// The pin's ids fed back after the prompt's pick (`prompt` makes the call and answers its pick):
/// the run's pick at each of the pin's steps. The session is reset after.
fn walk(
    run: &mut Run,
    pin_ids: &[u32],
    prompt: impl FnOnce(&mut Run) -> Result<u32, String>,
) -> Result<Vec<u32>, String> {
    run.session.reset().map_err(|e| e.to_string())?;
    let mut picks = vec![prompt(run)?];
    for &id in &pin_ids[..pin_ids.len().saturating_sub(1)] {
        let out = Target::step(&mut run.session, id, Want::Argmax).map_err(|e| e.to_string())?;
        picks.push(out.argmax());
    }
    run.session.reset().map_err(|e| e.to_string())?;
    Ok(picks)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The first row of `got` that is not `want`'s bit for bit, with its distance: `None` when every
/// row is (the verdict of the clauses that hold two runs bit-identical).
fn first_moved(got: &[Vec<f32>], want: &[Vec<f32>]) -> Option<(usize, f32)> {
    if got.len() != want.len() {
        return Some((got.len().min(want.len()), f32::INFINITY));
    }
    got.iter()
        .zip(want)
        .position(|(g, w)| !same_bits(g, w))
        .map(|i| (i, max_diff(&got[i], &want[i])))
}

/// The largest absolute difference, infinite where the lengths differ or a value is not finite.
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            let d = (x - y).abs();
            if d.is_finite() { d } else { f32::INFINITY }
        })
        .fold(0.0, f32::max)
}

fn near_text(j: &Judged) -> String {
    if j.near.is_empty() {
        return "every pick the pin's".to_owned();
    }
    let parts: Vec<String> = j
        .near
        .iter()
        .map(|(i, got, want, m)| format!("step {i} {got} for {want} at {m:.3}"))
        .collect();
    format!("near-ties {}", parts.join(", "))
}

/// The first `n` characters of `text` on one line.
fn head(text: &str, n: usize) -> String {
    text.chars()
        .take(n)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

// ------------------------------------------------------------------- request

fn request_clause(run: &mut Run) -> Clause {
    let req = &run.req;
    pin_matches(
        &run.image_pin,
        &req.ids,
        Some((req.at, req.len)),
        Some(&req.rows),
    )?;
    pin_matches(&run.text_pin, &run.text_ids, None, None)?;
    let image = run.tok.decode(&run.image_pin.ids);
    let text = run.tok.decode(&run.text_pin.ids);
    let lost = missing(&image, &WORDS);
    if !lost.is_empty() {
        return Err(format!(
            "the image pin's answer names no {lost:?}: {:?}",
            head(&image, 200)
        ));
    }
    let seen = named(&text, &ABSENT);
    if !seen.is_empty() {
        return Err(format!(
            "the calibration pin's answer, with no picture, names {seen:?}: the request does not \
             tell the picture from its absence"
        ));
    }
    Ok(Verdict::Noted(format!(
        "the sets give both pins' prompts and rows; the image answer names {WORDS:?} ({:?}), the \
         calibration's none of {ABSENT:?}",
        head(said(&image), 160)
    )))
}

// ------------------------------------------------------------------- text

fn text(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let s = &mut run.session;
    s.reset().map_err(|e| e.to_string())?;
    let media = text_run(s, &ids, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    if let Some((i, d)) = first_moved(&media, &run.plain) {
        return Err(format!(
            "row {i} (0 the prompt's, then the steps'): the session that takes images moved \
             the text logits by {d:.3e}"
        ));
    }
    Ok(Verdict::Noted(format!(
        "{} ids and {STEPS} steps: the logits bit for bit before enable_media and after it",
        ids.len()
    )))
}

// ------------------------------------------------------------------- the pins

fn calibrate(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let pin_ids = run.text_pin.ids.clone();
    let picks = walk(run, &pin_ids, |run| {
        Target::prompt(&mut run.session, &ids, Want::Argmax)
            .map(|o| o.argmax())
            .map_err(|e| e.to_string())
    })?;
    let j = judge(&picks, &run.text_pin)?;
    Ok(Verdict::Noted(format!(
        "{} picks on the {}-id text request: {}",
        picks.len(),
        ids.len(),
        near_text(&j)
    )))
}

/// The verdict of `first-ids`, pure: the image request's picks held to the image pin by the margin
/// rule, and the picks read as text naming the picture's words. Picks that are the text path's (the
/// rows never reached the session) part from the pin at a margin of 20, and picks that follow the
/// pin yet name no picture are refused by their words.
fn first_ids_verdict(picks: &[u32], pin: &Pin, answer: &str) -> Result<Judged, String> {
    let j = judge(picks, pin)?;
    let lost = missing(answer, &WORDS);
    if !lost.is_empty() {
        return Err(format!(
            "the picks name no {lost:?}: {:?}",
            head(answer, 200)
        ));
    }
    Ok(j)
}

fn first_ids(run: &mut Run) -> Clause {
    let pin_ids = run.image_pin.ids.clone();
    let picks = walk(run, &pin_ids, |run| image_call(run, &[]))?;
    let answer = run.tok.decode(&picks);
    let j = first_ids_verdict(&picks, &run.image_pin, &answer)?;
    Ok(Verdict::Noted(format!(
        "{} picks on the {}-id image request, {} rows at {}: {}; read: {:?}",
        picks.len(),
        run.req.ids.len(),
        run.req.len,
        run.req.at,
        near_text(&j),
        head(said(&answer), 160)
    )))
}

/// The answer's text: what follows its last `<|content_text|>`, past the thinking; the whole
/// answer when it holds none.
fn said(answer: &str) -> &str {
    answer
        .rsplit_once(CONTENT_TEXT)
        .map_or(answer, |(_, text)| text)
}

// ------------------------------------------------------------------- steps

/// The request's first logits in `mode`: `image` the image call, else its ids fed as text (the pad
/// ids embedded as tokens, a prompt of the image call's length and positions).
fn first_row(run: &mut Run, mode: PrefillMode, image: bool) -> Result<Vec<f32>, String> {
    run.session.reset().map_err(|e| e.to_string())?;
    run.session.set_prefill(mode).map_err(|e| e.to_string())?;
    let fed = if image {
        image_call(run, &[]).and_then(|_| {
            run.session
                .logits_row()
                .map(<[f32]>::to_vec)
                .map_err(|e| e.to_string())
        })
    } else {
        let ids = run.req.ids.clone();
        match Target::prompt(&mut run.session, &ids, Want::Logits) {
            Ok(Out::Logits { row, .. }) => Ok(row.to_vec()),
            Ok(Out::Argmax(_)) => Err("a logits prompt answered with no row".to_owned()),
            Err(e) => Err(e.to_string()),
        }
    };
    run.session.reset().map_err(|e| e.to_string())?;
    run.session
        .set_prefill(PrefillMode::Batch)
        .map_err(|e| e.to_string())?;
    fed
}

fn steps(run: &mut Run) -> Clause {
    let image = max_diff(
        &first_row(run, PrefillMode::Steps, true)?,
        &first_row(run, PrefillMode::Batch, true)?,
    );
    let pads = max_diff(
        &first_row(run, PrefillMode::Steps, false)?,
        &first_row(run, PrefillMode::Batch, false)?,
    );
    let pin_ids = run.image_pin.ids.clone();
    run.session
        .set_prefill(PrefillMode::Steps)
        .map_err(|e| e.to_string())?;
    let walked = walk(run, &pin_ids, |run| image_call(run, &[]));
    run.session
        .set_prefill(PrefillMode::Batch)
        .map_err(|e| e.to_string())?;
    let picks = walked?;
    steps_verdict(&picks, &run.image_pin, image, pads).map(Verdict::Noted)
}

/// The verdict of `steps`, pure: the image prompt stepped id by id walks the image pin by the
/// margin rule (a step that embedded the pad ids where the rows go gives the text path's picks,
/// which the rule refuses); the first logits' distances from the pass's (`image`, and the same ids
/// fed as text, `pads`) are printed, a fact and not the rule.
fn steps_verdict(picks: &[u32], pin: &Pin, image: f32, pads: f32) -> Result<String, String> {
    let j = judge(picks, pin)?;
    Ok(format!(
        "the image prompt stepped id by id, {} picks: {}; its first logits {image:.3e} from the \
         pass's (the same ids fed as text, pads embedded: {pads:.3e})",
        picks.len(),
        near_text(&j)
    ))
}

// ------------------------------------------------------------------- inside

/// What `inside` saw of the session, each fact the verdict reads ([`inside_verdict`]): the pick and
/// first logits of the image call with a point inside the span against those of the call with no
/// point, the checkpoint points and the keep granted at the inner position, the cut there and the
/// session after it, the image call whose span the call cuts and the session after that.
#[derive(Debug, Clone)]
struct InsideSeen {
    plain_pick: u32,
    marked_pick: u32,
    /// The largest distance of the marked call's first logits from the plain call's.
    moved: f32,
    points: Vec<u32>,
    kept_at: u32,
    pos: u32,
    cut: Result<(), String>,
    pos_after_cut: u32,
    held_after_cut: usize,
    call_cut: Result<(), String>,
    pos_after_call: u32,
    held_after_call: usize,
}

/// The verdict of `inside`, pure, over the image at positions `at..end` and the point `inner` inside
/// it: a point inside the span leaves the call's output what it was with none (the same pick, the
/// logits bit for bit: the point is a copy the pass leaves, the call uncut); the keep asked there
/// is granted at the image's start; a cut there is refused by name and moves nothing; an image
/// call whose span the call cuts is refused by name and leaves the session where it stood.
fn inside_verdict(seen: &InsideSeen, at: u32, end: u32, inner: u32) -> Result<String, String> {
    if seen.marked_pick != seen.plain_pick || seen.moved != 0.0 {
        return Err(format!(
            "an image call with a point at {inner} inside the span moved its output: the pick {} \
             for {} with none, the first logits by {:.3e}",
            seen.marked_pick, seen.plain_pick, seen.moved
        ));
    }
    if !seen.points.contains(&inner) {
        return Err(format!(
            "no checkpoint at {inner} inside the span after the image call (points {:?})",
            seen.points
        ));
    }
    if seen.kept_at != at {
        return Err(format!(
            "a keep asked at {inner}, inside the image at {at}..{end}, was granted at {}",
            seen.kept_at
        ));
    }
    let want = format!("inside the image at positions {at}..{end}");
    match &seen.cut {
        Ok(()) => return Err(format!("a cut to {inner} inside the image was taken")),
        Err(e) if e.contains(&want) => {}
        Err(e) => return Err(format!("a cut to {inner} refused otherwise: {e}")),
    }
    if seen.pos_after_cut != seen.pos || seen.held_after_cut != 1 {
        return Err(format!(
            "the refused cut moved the session from {} to {} or dropped the image",
            seen.pos, seen.pos_after_cut
        ));
    }
    match &seen.call_cut {
        Ok(()) => return Err("an image call whose span the call cuts was taken".to_owned()),
        Err(e) if e.contains("whole inside the call") => {}
        Err(e) => {
            return Err(format!(
                "an image call cut inside its span refused otherwise: {e}"
            ));
        }
    }
    if seen.pos_after_call != 0 || seen.held_after_call != 0 {
        return Err("the refused image call left the session holding something".to_owned());
    }
    Ok(format!(
        "with a checkpoint at {inner}: the call's pick and first logits are the unmarked call's bit \
         for bit; a keep asked there granted at {at}, a cut there refused ({want}); a call cutting \
         the span refused, the session unmoved"
    ))
}

fn inside(run: &mut Run) -> Clause {
    let (at, end) = (run.req.at as u32, (run.req.at + run.req.len) as u32);
    let inner = at + run.req.len as u32 / 2;
    // The call with no point is what the marked one is held to.
    run.session.reset().map_err(|e| e.to_string())?;
    let plain_pick = image_call(run, &[])?;
    let plain = run
        .session
        .logits_row()
        .map(<[f32]>::to_vec)
        .map_err(|e| e.to_string())?;
    run.session.reset().map_err(|e| e.to_string())?;
    let marked_pick = image_call(run, &[inner])?;
    let marked = run
        .session
        .logits_row()
        .map(<[f32]>::to_vec)
        .map_err(|e| e.to_string())?;
    let s = &mut run.session;
    let points = s.checkpoint_positions();
    let kept_at = s.kept(inner).at;
    let pos = s.pos();
    let cut = s.cut(inner).map_err(|e| e.to_string());
    let (pos_after_cut, held_after_cut) = (s.pos(), s.media().map_or(0, |m| m.held().len()));
    s.reset().map_err(|e| e.to_string())?;
    let call = [ImageCall {
        at: run.req.at,
        rows: Arc::clone(&run.rows),
    }];
    let cut_ids = &run.req.ids[..run.req.at + 10];
    let call_cut = s
        .prompt_media(cut_ids, &[], &call)
        .map(|_| ())
        .map_err(|e| e.to_string());
    let (pos_after_call, held_after_call) = (s.pos(), s.media().map_or(0, |m| m.held().len()));
    let seen = InsideSeen {
        plain_pick,
        marked_pick,
        moved: max_diff(&marked, &plain),
        points,
        kept_at,
        pos,
        cut,
        pos_after_cut,
        held_after_cut,
        call_cut,
        pos_after_call,
        held_after_call,
    };
    inside_verdict(&seen, at, end, inner).map(Verdict::Noted)
}

// ------------------------------------------------------------------- save

/// How a save of the sequence ended.
#[derive(Debug, Clone, PartialEq)]
enum Saved {
    Bytes(u64),
    /// Refused as a format fault, with its message.
    Format(String),
    Other(String),
}

/// What `save` saw: the first save of the sequence that holds the image, the session after it,
/// the cut back to the image's start and the save after that.
#[derive(Debug, Clone)]
struct SaveSeen {
    first: Saved,
    pos: u32,
    pos_after: u32,
    held_after: usize,
    cut: Result<(), String>,
    held_after_cut: usize,
    second: Saved,
}

/// The verdict of `save`, pure, over an image starting at `at`: a sequence that holds an image is
/// not saved (a format fault naming the held image, the session unmoved); cut back to the image's
/// start, the same session saves.
fn save_verdict(seen: &SaveSeen, at: u32) -> Result<String, String> {
    let refused = match &seen.first {
        Saved::Bytes(n) => {
            return Err(format!(
                "a sequence that holds an image was saved ({n} bytes)"
            ));
        }
        Saved::Format(m) if m.contains("holds 1 image(s)") => m,
        Saved::Format(m) | Saved::Other(m) => {
            return Err(format!("the save refused otherwise: {m}"));
        }
    };
    if seen.pos_after != seen.pos || seen.held_after != 1 {
        return Err("the refused save moved the session or dropped the image".to_owned());
    }
    if let Err(e) = &seen.cut {
        return Err(format!("the cut back to the image's start {at}: {e}"));
    }
    if seen.held_after_cut != 0 {
        return Err(format!("the cut to {at} left the image held"));
    }
    let n = match &seen.second {
        Saved::Bytes(n) => n,
        Saved::Format(e) | Saved::Other(e) => {
            return Err(format!("cut back to {at}, the save still refused: {e}"));
        }
    };
    Ok(format!(
        "holding the image at {}: refused ({refused:?}); cut back to {at}: saved, {n} bytes",
        seen.pos
    ))
}

fn saved(s: &mut Session, bytes: &mut Vec<u8>) -> Saved {
    bytes.clear();
    match SeqBytes::save(s, bytes) {
        Ok(n) => Saved::Bytes(n),
        Err(StateFault::Format(m)) => Saved::Format(m),
        Err(e) => Saved::Other(e.to_string()),
    }
}

fn save(run: &mut Run) -> Clause {
    let at = run.req.at as u32;
    run.session.reset().map_err(|e| e.to_string())?;
    image_call(run, &[])?;
    let s = &mut run.session;
    let pos = s.pos();
    let mut bytes = Vec::new();
    let first = saved(s, &mut bytes);
    let (pos_after, held_after) = (s.pos(), s.media().map_or(0, |m| m.held().len()));
    let cut = s.cut(at).map_err(|e| e.to_string());
    let held_after_cut = s.media().map_or(0, |m| m.held().len());
    let second = saved(s, &mut bytes);
    s.reset().map_err(|e| e.to_string())?;
    let seen = SaveSeen {
        first,
        pos,
        pos_after,
        held_after,
        cut,
        held_after_cut,
        second,
    };
    save_verdict(&seen, at).map(Verdict::Noted)
}

// ------------------------------------------------------------------- reset

/// The verdict of `reset`, pure: `fresh` and `cut` are the first row each of the two runs moved
/// from its reference ([`first_moved`]; `None` when it is bit for bit). After an image call and a
/// reset the text logits are the fresh session's; after an image call cut back to the image's
/// start (`at`), the request's tail's logits are those of the same ids fed with no image.
fn reset_verdict(
    fresh: Option<(usize, f32)>,
    cut: Option<(usize, f32)>,
    at: u32,
    tail_ids: usize,
) -> Result<String, String> {
    if let Some((i, d)) = fresh {
        return Err(format!(
            "after an image call and a reset, text row {i} moved by {d:.3e}"
        ));
    }
    if let Some((i, d)) = cut {
        return Err(format!(
            "text fed at {at} after the image was cut off: row {i} moved by {d:.3e} from the \
             same ids fed with no image"
        ));
    }
    Ok(format!(
        "after a reset: the fresh text logits ({STEPS} steps) bit for bit; after a cut to {at}: \
         the tail's {tail_ids} ids and {STEPS} steps bit for bit of the same ids fed with no image"
    ))
}

fn reset(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let tail = run.req.tail().to_vec();
    let at = run.req.at as u32;
    run.session.reset().map_err(|e| e.to_string())?;
    image_call(run, &[])?;
    let s = &mut run.session;
    s.reset().map_err(|e| e.to_string())?;
    let fresh = text_run(s, &ids, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    image_call(run, &[])?;
    let s = &mut run.session;
    s.cut(at).map_err(|e| e.to_string())?;
    let cut = text_run(s, &tail, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    let want = text_run(s, &ids, &[at])?;
    s.reset().map_err(|e| e.to_string())?;
    reset_verdict(
        first_moved(&fresh, &run.plain),
        first_moved(&cut, &want),
        at,
        tail.len(),
    )
    .map(Verdict::Noted)
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn req() -> Request {
        let mut ids = vec![1, 2];
        ids.extend([IMAGE_PAD_ID; 4]);
        ids.extend([END_MESSAGE_ID, 7]);
        Request {
            ids,
            at: 2,
            len: 4,
            grid: (2, 2),
            rows: vec![0.5; 4 * WIDTH],
        }
    }

    fn pin(ids: &[u32], margins: &[f32]) -> Pin {
        Pin {
            family: "t".to_owned(),
            prompt: 0,
            span: None,
            rows_sha256: None,
            ids_sha256: String::new(),
            ids: ids.to_vec(),
            margins: margins.to_vec(),
        }
    }

    #[test]
    fn the_request_holds_its_span_and_its_close() {
        let r = req();
        assert_eq!(shape(&r), Ok(()));
        assert_eq!(r.text_ids(), vec![1, 2, END_MESSAGE_ID, 7]);
        assert_eq!(r.tail(), &[END_MESSAGE_ID, 7]);
        let mut short = req();
        short.ids[3] = 9;
        assert!(shape(&short).unwrap_err().contains("not the pad"));
        let mut open = req();
        open.ids[6] = 8;
        assert!(shape(&open).unwrap_err().contains("<|end_message|>"));
        let mut rows = req();
        rows.rows.pop();
        assert!(shape(&rows).is_err());
    }

    #[test]
    fn the_rule_reds_a_part_at_the_floor_and_lists_a_near_tie() {
        let p = pin(&[5, 6, 7], &[2.0, 0.3, MARGIN_FLOOR]);
        assert_eq!(judge(&[5, 6, 7], &p), Ok(Judged { near: vec![] }));
        assert_eq!(
            judge(&[5, 9, 7], &p),
            Ok(Judged {
                near: vec![(1, 9, 6, 0.3)]
            })
        );
        assert!(judge(&[5, 6, 8], &p).unwrap_err().starts_with("step 2"));
        assert!(judge(&[5, 6], &p).is_err());
    }

    /// The gate's FAIL-first, on the host: had the rows not reached the session, its picks would be
    /// the text path's, the calibration pin's, and the image clause reds them.
    #[test]
    fn the_text_paths_picks_are_red_against_the_image_pin() {
        let image = parse_pin(PIN_IMAGE).unwrap();
        let text = parse_pin(PIN_TEXT).unwrap();
        let e = judge(&text.ids, &image).unwrap_err();
        assert!(e.starts_with("step "), "{e}");
        assert_eq!(judge(&image.ids, &image), Ok(Judged { near: vec![] }));
    }

    /// The words of a description that names the picture, for a verdict that reads its answer.
    const PICTURE_WORDS: &str = "a red circle, a blue square and the text BLOOMERY 2026";

    /// `first-ids` and `steps` red the text path's picks against the image pin (the rows never
    /// reached the session: `put_rows` a no-op for a pass, `start_row` the pad's embedding for a
    /// step), and a walk that keeps the pin's picks yet names no picture. Mutant: the margin rule
    /// or the words dropped from the verdict. The session's wiring to these verdicts is the
    /// device's (a mutant on the session is banned on every Mac).
    #[test]
    fn first_ids_and_steps_red_the_text_paths_picks() {
        let image = parse_pin(PIN_IMAGE).unwrap();
        let text = parse_pin(PIN_TEXT).unwrap();
        let ok = first_ids_verdict(&image.ids, &image, PICTURE_WORDS).expect("the pin's own picks");
        assert_eq!(ok, Judged { near: vec![] });
        let e = first_ids_verdict(&text.ids, &image, PICTURE_WORDS).unwrap_err();
        assert!(e.starts_with("step "), "{e}");
        let e = first_ids_verdict(&image.ids, &image, "a red circle, a blue square").unwrap_err();
        assert!(e.contains("BLOOMERY"), "{e}");
        let e = first_ids_verdict(&image.ids[1..], &image, PICTURE_WORDS).unwrap_err();
        assert!(e.contains("199 picks against the pin's 200"), "{e}");
        let note = steps_verdict(&image.ids, &image, 0.1556, 0.0057).expect("the pin's own picks");
        assert!(
            note.contains("stepped id by id, 200 picks: every pick the pin's"),
            "{note}"
        );
        let e = steps_verdict(&text.ids, &image, 0.0, 0.0).unwrap_err();
        assert!(e.starts_with("step "), "{e}");
    }

    /// A fact flipped: its name, the edit, and the line of the verdict it must reach.
    type Flip<S> = (&'static str, fn(&mut S), &'static str);

    /// The `inside` fixture that passes: a point at 94 inside an image at 14..174, the keep
    /// granted at the image's start, the cut there refused by name, the call that cuts the span
    /// refused by name, the session unmoved after each, and the marked call's output the unmarked
    /// call's.
    fn inside_seen() -> (InsideSeen, u32, u32, u32) {
        let (at, end, inner) = (14, 174, 94);
        let seen = InsideSeen {
            plain_pick: 7,
            marked_pick: 7,
            moved: 0.0,
            points: vec![inner, 192],
            kept_at: at,
            pos: 192,
            cut: Err(format!(
                "a cut to {inner} lands inside the image at positions {at}..{end}"
            )),
            pos_after_cut: 192,
            held_after_cut: 1,
            call_cut: Err("an image call's span must lie whole inside the call".to_owned()),
            pos_after_call: 0,
            held_after_call: 0,
        };
        (seen, at, end, inner)
    }

    /// Each fact of `inside` flipped is red by its own line, and the fixture is green. The
    /// session mutants this holds on the host: a keep that is not moved to the image's start
    /// (`session.rs` `kept` over `checkpoints.kept`), a cut inside an image taken, a refused cut
    /// or call that moves the session or leaves the image held, a point inside the span that
    /// changes the call's output. Mutant: any one check dropped from `inside_verdict`.
    #[test]
    fn inside_reds_each_fact_flipped() {
        let (seen, at, end, inner) = inside_seen();
        let note = inside_verdict(&seen, at, end, inner).expect("the fixture is green");
        assert!(note.contains("bit for bit"), "{note}");
        let flips: [Flip<InsideSeen>; 12] = [
            ("pick", |s| s.marked_pick = 8, "moved its output"),
            ("logits", |s| s.moved = 1e-7, "moved its output"),
            ("point", |s| s.points.retain(|p| *p != 94), "no checkpoint"),
            ("keep", |s| s.kept_at = 94, "was granted at"),
            ("cut taken", |s| s.cut = Ok(()), "was taken"),
            (
                "cut otherwise",
                |s| s.cut = Err("no".to_owned()),
                "refused otherwise",
            ),
            ("cut moved", |s| s.pos_after_cut = 100, "moved the session"),
            ("cut dropped", |s| s.held_after_cut = 0, "dropped the image"),
            ("call taken", |s| s.call_cut = Ok(()), "was taken"),
            (
                "call otherwise",
                |s| s.call_cut = Err("no".to_owned()),
                "refused otherwise",
            ),
            (
                "call moved",
                |s| s.pos_after_call = 5,
                "left the session holding",
            ),
            (
                "call held",
                |s| s.held_after_call = 1,
                "left the session holding",
            ),
        ];
        for (name, flip, line) in flips {
            let (mut seen, at, end, inner) = inside_seen();
            flip(&mut seen);
            let e = inside_verdict(&seen, at, end, inner).expect_err(name);
            assert!(e.contains(line), "{name}: {e}");
        }
    }

    /// `save`'s fixture that passes: the first save refused by name, the session unmoved, the
    /// cut taken, no image held, the second save written.
    fn save_seen() -> SaveSeen {
        SaveSeen {
            first: Saved::Format("a sequence that holds 1 image(s) has no byte form".to_owned()),
            pos: 192,
            pos_after: 192,
            held_after: 1,
            cut: Ok(()),
            held_after_cut: 0,
            second: Saved::Bytes(123_456),
        }
    }

    /// Each fact of `save` flipped is red by its own line. The session mutants this holds on the
    /// host: the guard of `state.rs` removed (the first save writes bytes), a refusal that is not
    /// the image's, a refused save that moves the session or drops the image, a cut that leaves
    /// the image held, a save that still refuses after the cut. Mutant: any one check dropped.
    #[test]
    fn save_reds_each_fact_flipped() {
        let note = save_verdict(&save_seen(), 14).expect("the fixture is green");
        assert!(
            note.contains("cut back to 14: saved, 123456 bytes"),
            "{note}"
        );
        let flips: [Flip<SaveSeen>; 8] = [
            (
                "saved",
                |s| s.first = Saved::Bytes(10),
                "was saved (10 bytes)",
            ),
            (
                "format",
                |s| s.first = Saved::Format("a different fault".to_owned()),
                "refused otherwise",
            ),
            (
                "other",
                |s| s.first = Saved::Other("io".to_owned()),
                "refused otherwise",
            ),
            ("moved", |s| s.pos_after = 0, "moved the session"),
            ("dropped", |s| s.held_after = 0, "moved the session"),
            (
                "cut",
                |s| s.cut = Err("no".to_owned()),
                "the cut back to the image's start 14",
            ),
            ("held", |s| s.held_after_cut = 1, "left the image held"),
            (
                "second",
                |s| s.second = Saved::Format("still".to_owned()),
                "the save still refused",
            ),
        ];
        for (name, flip, line) in flips {
            let mut seen = save_seen();
            flip(&mut seen);
            let e = save_verdict(&seen, 14).expect_err(name);
            assert!(e.contains(line), "{name}: {e}");
        }
    }

    /// `reset` and `text` hold two runs bit for bit: one value one ulp off in the third row is
    /// found, by its row and its distance, and the verdict names the run it came from; the same
    /// rows and a length that differs are told apart. Mutant: `same_bits` as a float comparison
    /// (an ulp is `==`-equal only when the bits are), the cut's run left out of the verdict.
    #[test]
    fn reset_reds_a_row_that_is_not_bit_for_bit() {
        let rows = vec![vec![1.0_f32, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        assert_eq!(first_moved(&rows, &rows), None);
        let mut off = rows.clone();
        off[2][1] = f32::from_bits(6.0_f32.to_bits() + 1);
        let (i, d) = first_moved(&off, &rows).expect("an ulp is found");
        assert_eq!(i, 2);
        assert!(d > 0.0 && d < 1e-6, "{d}");
        let (i, d) = first_moved(&rows[..2], &rows).expect("a length");
        assert_eq!((i, d), (2, f32::INFINITY));
        let nan = vec![vec![f32::NAN]];
        assert!(first_moved(&nan, &nan).is_none(), "equal bits are equal");
        let ok = reset_verdict(None, None, 14, 2).expect("bit for bit");
        assert!(ok.contains("the tail's 2 ids"), "{ok}");
        let e = reset_verdict(Some((2, 1e-6)), None, 14, 2).unwrap_err();
        assert!(
            e.contains("after an image call and a reset, text row 2"),
            "{e}"
        );
        let e = reset_verdict(None, Some((0, 0.1)), 14, 2).unwrap_err();
        assert!(
            e.contains("text fed at 14 after the image was cut off: row 0"),
            "{e}"
        );
    }

    /// The provenance names the run's folder: four shards held by size, the six small files by
    /// sha256; a folder with one byte changed, one size off or one file gone is named, so a run
    /// on another folder never reads as the engine's fault. Mutant: the sha256 not compared.
    #[test]
    fn the_folder_is_held_to_the_pins_provenance() {
        let files = folder_files(PROVENANCE).expect("the pins' provenance");
        assert_eq!(files.len(), 10);
        let shards = files.iter().filter(|f| f.bytes > HASHED_UP_TO).count();
        assert_eq!(shards, 4, "the four safetensors shards, held by size");
        let dir = std::env::temp_dir().join(format!("{NAME}-folder-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let small = b"{\"model_type\": \"inkling2\"}";
        std::fs::write(dir.join("config.json"), small).unwrap();
        std::fs::write(dir.join("big.bin"), vec![0u8; 5]).unwrap();
        let line = |name: &str, data: &[u8]| {
            format!(
                "file {} {} {name}\n",
                hex(&Sha256::digest(data)),
                data.len()
            )
        };
        let prov = format!(
            "# record\n{}{}",
            line("config.json", small),
            line("big.bin", &[0; 5])
        );
        assert_eq!(check_folder(&prov, &dir), Ok((2, 2)));
        let mut flipped = small.to_vec();
        flipped[3] ^= 1;
        std::fs::write(dir.join("config.json"), &flipped).unwrap();
        let e = check_folder(&prov, &dir).unwrap_err();
        assert!(e.contains("config.json: sha256"), "{e}");
        std::fs::write(dir.join("config.json"), small).unwrap();
        std::fs::write(dir.join("big.bin"), vec![0u8; 6]).unwrap();
        let e = check_folder(&prov, &dir).unwrap_err();
        assert!(e.contains("6 bytes, the provenance's 5"), "{e}");
        std::fs::remove_file(dir.join("big.bin")).unwrap();
        assert!(check_folder(&prov, &dir).unwrap_err().contains("big.bin"));
        assert!(folder_files("# no file lines\n").is_err());
        assert!(folder_files("file abc 1 x\n").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_pins_parse_and_name_their_request() {
        let image = parse_pin(PIN_IMAGE).unwrap();
        let text = parse_pin(PIN_TEXT).unwrap();
        assert_eq!((image.prompt, image.span), (192, Some((14, 160))));
        assert!(image.rows_sha256.is_some());
        assert_eq!((text.prompt, text.span, text.rows_sha256), (32, None, None));
        assert_eq!(image.ids.len(), 200);
        let mut bad = PIN_IMAGE.replace("steps 200", "steps 199");
        assert!(parse_pin(&bad).is_err());
        bad = PIN_IMAGE.replace("version 1", "version 2");
        assert!(parse_pin(&bad).is_err());
    }

    #[test]
    fn a_pin_of_another_request_is_named() {
        let r = req();
        let mut p = pin(&[1], &[1.0]);
        p.prompt = r.ids.len();
        p.ids_sha256 = ids_sha256(&r.ids);
        p.span = Some((2, 4));
        p.rows_sha256 = Some(rows_sha256(&r.rows));
        assert_eq!(pin_matches(&p, &r.ids, Some((2, 4)), Some(&r.rows)), Ok(()));
        let mut moved = r.rows.clone();
        moved[0] = 0.25;
        assert!(
            pin_matches(&p, &r.ids, Some((2, 4)), Some(&moved))
                .unwrap_err()
                .contains("rows_sha256")
        );
        assert!(pin_matches(&p, &r.ids, Some((3, 4)), Some(&r.rows)).is_err());
        assert!(pin_matches(&p, &r.ids, None, None).is_err());
    }

    #[test]
    fn the_words_are_read_whole() {
        assert_eq!(
            missing("a red circle beside a square: BLOOMERY", &WORDS),
            Vec::<&str>::new()
        );
        assert_eq!(missing("a penguin", &WORDS), WORDS.to_vec());
        assert_eq!(named("a red circle", &ABSENT), vec!["circle"]);
        assert_eq!(said("think<|content_text|>said"), "said");
        assert_eq!(said("no marker"), "no marker");
    }
}
