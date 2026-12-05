//! The clauses of `gate_metal_qwen4_media`, over one session of a Qwen4 text file (`--model`)
//! and its projector (`--mmproj`), the two 640x400 text images of `tools/ref/clefvis/images`
//! (A `text-bloomery`, B `text-qxvrzt`: one plan, so one span length, two images):
//!
//! - `text`: with no image, a session that takes images gives the logits of the text path
//!   bit for bit: a text prompt and three steps, before `enable_media` and after it.
//! - `tower`: the tower's rows by image: A and B encoded once each, A again kept, B's rows not
//!   A's (an identity that saw only the plan would hand B A's rows).
//! - `windows`: an image's logits do not depend on where the 64-row pass edges fall in its
//!   span: the image call again with a point inside the span at two offsets, each moving the
//!   pass edges and leaving every run a pass (a run of at most 8 rows is stepped, a path of other
//!   numerics, which a point must not create). The rule is calibrated on the text path first:
//!   points placed the same way in a text prompt move no bit, so the image's logits must move
//!   none (or, where the text moves, at most `BAND_K` times as far).
//! - `inside`: a cut never lands inside an image: with a checkpoint inside the span, a keep
//!   asked there is granted at the image's start and a cut there is refused by name; an image
//!   call whose span the call cuts is refused by name and leaves the session where it stood.
//! - `ple`: the PLE table rows the image call hashed, window by window, are those one call
//!   of the media hash (`Hash::ple_rows_media`) gives the whole prompt.
//! - `reset`: an image call then a reset gives a fresh session's rotation table and text
//!   logits bit for bit; an image call cut back to the image's start gives the plain rotation
//!   rows from there, and text fed there the logits of the same ids fed with no image.
//! - `refused`: a call the session refuses leaves the sequence as it was: ids past the cache, a
//!   mark past the call's end, from an empty session and from one that holds image A. Each leaves
//!   the position, the held images and the rotation table (bit for bit) as they stood before it,
//!   a cut to the position changes none of them, and the text fed next gives the logits of a
//!   session that never saw the call (the text run's, and a continuation of image A's).
//! - `reuse-same`: through the server's engine and its prefix rule (`common_prefix`,
//!   `keep_whole_spans`), a second request with the same image and another question keeps the
//!   prompt through the image's block, feeds no image, and gives a cacheless run's logits bit for
//!   bit (the answer's first token and three steps).
//! - `reuse-other`: the same ids with image B in A's place keep only the positions before
//!   the image, feed B from its start, and give a cacheless run's logits by the `windows` rule.
//!
//! The clauses run in this order on the one session (its open is most of the wall).
//! Flags: `--model PATH`, `--mmproj PATH`, `--list`.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use bloomery_device::conformance::{Clause, Report, Verdict};
use bloomery_metal::arch::qwen4exp::Session;
use bloomery_metal::device::MetalDevice;
use bloomery_metal::session::media::{ImageCall, ImageRows, Tower, TowerMedia};
use bloomery_metal::vision::seat::{self, TextSide};
use model_hf::ModelFile;
use runtime::{Out, Target, Want};
use serve::media::{Held, ImageKey, MediaFeed, MediaSpan, common_prefix, keep_whole_spans};
use serve::vocab::Vocab;
use serve::{Engine, EngineProps, TargetEngine};
use sha2::{Digest, Sha256};
use vision::arch::qwen3vl::media::{IMAGE_TOKEN_ID, VISION_END_ID};
use vision::media::MediaModel;
use vision::{Prepared, Rgb8};

const NAME: &str = "gate_metal_qwen4_media";

const CLAUSES: [&str; 9] = [
    "text",
    "tower",
    "windows",
    "inside",
    "ple",
    "reset",
    "refused",
    "reuse-same",
    "reuse-other",
];

/// The session's cache rows: room for the prompts, and a checkpoint ledger of five slots (one a
/// multiple of the spacing and two more, `seqstate::Price::budget`), so one call's points (an
/// image's start, a point inside it, its block's end, the call's end) all stand.
const CTX: usize = 16384;

/// The steps after a prompt whose logits the text clauses compare.
const STEPS: usize = 3;

/// How many points the `windows` clause tries in a span: two offsets, each moving a pass edge.
const SHIFTS: usize = 2;

/// Where the text path's own logits move with the pass edges, an image's may move this many
/// times as far.
const BAND_K: f32 = 4.0;

/// The rows of a pass at most: `qwen4exp::check::PASS_ROWS`, the split a prompt call cuts.
const PASS_ROWS_MAX: usize = bloomery_metal::arch::qwen4exp::check::PASS_ROWS;

/// A run of at most this many rows is stepped, not passed: the prompt call's rule.
const STEP_ROWS: usize = bloomery_metal::kernels::PASS_ROWS;

/// The images: one plan (640x400 stretched to 640x384, 20x12 merged tokens), two contents.
const IMAGE_A: &str = "text-bloomery-640x400";
const IMAGE_B: &str = "text-qxvrzt-640x400";

/// The text prompt: long enough for three passes of 64 rows.
const TEXT: &str = "Iron smelting begins with the bloomery, a furnace that reduces ore into a spongy \
    mass of iron and slag called a bloom. Smiths reheated and hammered the bloom to squeeze out the \
    slag and consolidate the metal. Over centuries the furnaces grew taller, the bellows stronger, \
    and the blast furnace replaced the bloomery in most of Europe. Describe, in three short \
    paragraphs, how a village smith would plan a week of smelting.";

/// The two questions about one image.
const Q1: &str = "Read the text in this image.";
const Q2: &str = "What colour is the circle?";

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
    mmproj: Option<PathBuf>,
    list: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        model: None,
        mmproj: None,
        list: false,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut value = |what: &str| {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{what} takes a value"))
        };
        match flag.as_str() {
            "--model" | "-m" => a.model = Some(PathBuf::from(value("--model")?)),
            "--mmproj" => a.mmproj = Some(PathBuf::from(value("--mmproj")?)),
            "--list" => a.list = true,
            other => {
                return Err(format!(
                    "unknown flag {other}; usage: {NAME} --model QWEN4.gguf --mmproj MMPROJ.gguf \
                     | --list"
                ));
            }
        }
    }
    if !a.list && (a.model.is_none() || a.mmproj.is_none()) {
        return Err(format!(
            "--model and --mmproj name the Qwen4 text file and its projector; usage: {NAME} \
             --model QWEN4.gguf --mmproj MMPROJ.gguf | --list"
        ));
    }
    Ok(a)
}

// ------------------------------------------------------------------- the run

/// One image: its file's key (the server's identity), its prepare, its rows from the tower.
struct Image {
    key: ImageKey,
    prepared: Arc<Prepared>,
    rows: Option<Arc<ImageRows>>,
}

/// A request's prompt with its image: the ids and where the span sits.
#[derive(Clone)]
struct Turn {
    ids: Vec<u32>,
    at: usize,
    len: usize,
}

impl Turn {
    /// The end of the image's block: past the span and the `<|vision_end|>` after it.
    fn block_end(&self) -> usize {
        let close = usize::from(self.ids.get(self.at + self.len) == Some(&VISION_END_ID));
        self.at + self.len + close
    }
}

/// How an image's logits may differ from another partition's or a cacheless run's: bit for bit
/// where the text path's do not move, else within `band`.
#[derive(Clone, Copy)]
struct Rule {
    exact: bool,
    band: f32,
}

/// What the session is held as: on its own for the session clauses, then inside the server's
/// engine for the reuse clauses.
enum Holder {
    Session {
        session: Box<Session>,
        tower: Box<Tower>,
    },
    Engine(Box<TargetEngine<Session>>),
    Gone,
}

struct Run {
    held: Holder,
    media: Arc<vision::arch::qwen3vl::Media>,
    vocab: Arc<Vocab>,
    head_rows: usize,
    text_ids: Vec<u32>,
    a1: Turn,
    a2: Turn,
    image_a: Image,
    image_b: Image,
    /// The text prompt's logits and steps before `enable_media`.
    plain: Vec<Vec<f32>>,
    /// The rotation table right after `enable_media`, before any image.
    base_rope: Vec<f32>,
    rule: Option<Rule>,
    /// The last point the `windows` clause put inside the span.
    inner: Option<u32>,
}

fn image_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ref/clefvis/images")
}

/// The text file, its session (the plain text run taken before it takes images), the seat,
/// the two images prepared and the prompts rendered by the file's chat template.
fn open(args: &Args) -> Result<Run, String> {
    let (Some(model), Some(mmproj)) = (&args.model, &args.mmproj) else {
        return Err("--model and --mmproj are required".to_owned());
    };
    let file = ModelFile::open(model).map_err(|e| format!("{}: {e}", model.display()))?;
    let template = file
        .header()
        .value("tokenizer.chat_template")
        .and_then(|v| v.as_str())
        .ok_or("the text file carries no tokenizer.chat_template")?
        .to_owned();
    let tok = file.tokenizer().map_err(|e| e.to_string())?;
    let vocab = Arc::new(
        Vocab::new(file.tokenizer().map_err(|e| e.to_string())?)?.with_chat_template(&template)?,
    );
    let instance = Session::instance_of(&file, CTX).map_err(|e| e.to_string())?;
    let device = MetalDevice::open(instance).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let mut session =
        Session::open(&device, device.library(), model, CTX, None).map_err(|e| e.to_string())?;
    drop(file);
    println!(
        "model: {} opened in {:.1} s, ctx {CTX}, checkpoints every {} ({} slots)",
        model.display(),
        t0.elapsed().as_secs_f64(),
        session.checkpoint_every(),
        session.checkpoint_capacity()
    );
    let text_ids = tok.encode(&seat::one_turn(&template, TEXT, 0)?, true, true);
    let plain = text_run(&mut session, &text_ids, &[])?;
    session.reset().map_err(|e| e.to_string())?;
    session
        .enable_media(IMAGE_TOKEN_ID, Some(VISION_END_ID))
        .map_err(|e| e.to_string())?;
    let base_rope = session.rope_rows().map_err(|e| e.to_string())?;
    let c = session.checked();
    let text_side = TextSide {
        n_embd: c.hidden,
        sections: c.rope_sections,
        ple_image: Some(c.ple_image),
    };
    let head_rows = session.vocab_cut();
    let token = |id: u32| Some(String::from_utf8_lossy(tok.piece(id, true)).into_owned());
    let seat = seat::open(device, mmproj, seat::default_limits(), &text_side, &token)?;
    println!("projector: {}", mmproj.display());
    let image_a = image(seat.media.as_ref(), IMAGE_A)?;
    let image_b = image(seat.media.as_ref(), IMAGE_B)?;
    if image_a.prepared.span_len != image_b.prepared.span_len {
        return Err(format!(
            "{IMAGE_A} spans {} tokens and {IMAGE_B} {}: the gate's two images share a plan",
            image_a.prepared.span_len, image_b.prepared.span_len
        ));
    }
    let turn = |q: &str| -> Result<Turn, String> {
        let rendered = seat::one_turn(&template, q, 1)?;
        let (ids, starts) = seat::expand(
            &tok.encode(&rendered, true, true),
            &[image_a.prepared.span_len],
        )?;
        Ok(Turn {
            ids,
            at: starts[0],
            len: image_a.prepared.span_len,
        })
    };
    let (a1, a2) = (turn(Q1)?, turn(Q2)?);
    println!(
        "prompts: text {} ids; image turns {} and {} ids, the span at {}..{} (block end {}); \
         images {IMAGE_A} and {IMAGE_B}, {} tokens each",
        text_ids.len(),
        a1.ids.len(),
        a2.ids.len(),
        a1.at,
        a1.at + a1.len,
        a1.block_end(),
        a1.len
    );
    Ok(Run {
        held: Holder::Session {
            session: Box::new(session),
            tower: Box::new(seat.tower),
        },
        media: seat.media,
        vocab,
        head_rows,
        text_ids,
        a1,
        a2,
        image_a,
        image_b,
        plain,
        base_rope,
        rule: None,
        inner: None,
    })
}

/// The set's image `name`, keyed by its file bytes and prepared by the seat's model.
fn image(media: &dyn MediaModel, name: &str) -> Result<Image, String> {
    let path = image_dir().join(format!("{name}.png"));
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let key = ImageKey(Sha256::digest(&bytes).into());
    let rgb = Rgb8::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let prepared = media
        .prepare(&rgb)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Image {
        key,
        prepared: Arc::new(prepared),
        rows: None,
    })
}

fn clause(name: &str, run: &mut Run) -> Clause {
    match name {
        "text" => text(run),
        "tower" => tower(run),
        "windows" => windows(run),
        "inside" => inside(run),
        "ple" => ple(run),
        "reset" => reset(run),
        "refused" => refused(run),
        "reuse-same" => reuse_same(run),
        "reuse-other" => reuse_other(run),
        other => Err(format!("no clause named {other}")),
    }
}

// ------------------------------------------------------------------- helpers

fn session(run: &mut Run) -> Result<&mut Session, String> {
    match &mut run.held {
        Holder::Session { session, .. } => Ok(&mut **session),
        _ => Err("the session is inside the engine now".to_owned()),
    }
}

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

/// An image call of `turn` carrying `rows` at its span, a point at each of `marks`: the logits
/// row after its last id.
fn image_run(
    s: &mut Session,
    turn: &Turn,
    rows: &Arc<ImageRows>,
    marks: &[u32],
) -> Result<Vec<f32>, String> {
    let call = [ImageCall {
        at: turn.at,
        rows: Arc::clone(rows),
    }];
    s.prompt_media(&turn.ids, marks, &call)
        .map_err(|e| e.to_string())?;
    Ok(s.logits_row().map_err(|e| e.to_string())?.to_vec())
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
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

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold(
            (0, f32::NEG_INFINITY),
            |b, (i, &v)| if v > b.1 { (i, v) } else { b },
        )
        .0
}

/// Whether `got` meets `want` by `rule`; the difference.
fn by_rule(rule: Rule, got: &[f32], want: &[f32]) -> (bool, f32) {
    let d = max_diff(got, want);
    if rule.exact {
        (same_bits(got, want), d)
    } else {
        (d <= rule.band, d)
    }
}

fn rule_text(rule: Rule) -> String {
    if rule.exact {
        "bit for bit".to_owned()
    } else {
        format!("within {:.3e}", rule.band)
    }
}

fn rows_of(image: &Image) -> Result<Arc<ImageRows>, String> {
    image
        .rows
        .clone()
        .ok_or_else(|| "the image's rows are taken by the tower clause".to_owned())
}

// ------------------------------------------------------------------- text

fn text(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let s = session(run)?;
    let media = text_run(s, &ids, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    for (i, (got, want)) in media.iter().zip(&run.plain).enumerate() {
        if !same_bits(got, want) {
            return Err(format!(
                "row {i} (0 the prompt's, then the steps'): the session that takes images moved \
                 the text logits by {:.3e}",
                max_diff(got, want)
            ));
        }
    }
    Ok(Verdict::Noted(format!(
        "{} text ids: the prompt's logits and {STEPS} steps' bit for bit before and after \
         enable_media",
        ids.len()
    )))
}

// ------------------------------------------------------------------- tower

fn tower(run: &mut Run) -> Clause {
    let Holder::Session { tower, .. } = &mut run.held else {
        return Err("the tower is inside the engine now".to_owned());
    };
    let before = tower.counts();
    let mut rows = |im: &Image| -> Result<Arc<ImageRows>, String> {
        let patches = im.prepared.grid().map_err(|e| e.to_string())?;
        tower.rows(patches).map_err(|e| e.to_string())
    };
    let a = rows(&run.image_a)?;
    let b = rows(&run.image_b)?;
    let a2 = rows(&run.image_a)?;
    let after = tower.counts();
    let encodes = after.encodes - before.encodes;
    let kept = after.kept_hits - before.kept_hits;
    if (encodes, kept) != (2, 1) {
        return Err(format!(
            "A, B, then A again ran {encodes} encodes and {kept} kept hits; want 2 and 1"
        ));
    }
    let (va, vb, va2) = (
        a.read().map_err(|e| e.to_string())?,
        b.read().map_err(|e| e.to_string())?,
        a2.read().map_err(|e| e.to_string())?,
    );
    if !same_bits(&va, &va2) {
        return Err("A's kept rows are not its encoded rows".to_owned());
    }
    if same_bits(&va, &vb) || a.key() == b.key() {
        return Err(format!(
            "B's rows are A's (keys {} and {}): the identity took the plan for the image",
            a.key().short(),
            b.key().short()
        ));
    }
    let (nx, ny) = a.grid();
    run.image_a.rows = Some(a);
    run.image_b.rows = Some(b);
    Ok(Verdict::Noted(format!(
        "{nx}x{ny} rows of {} values; A and B encoded once each in {:.1} ms, A again kept; B's \
         rows differ from A's",
        va.len() / (nx * ny),
        after.encode_ms - before.encode_ms
    )))
}

// ------------------------------------------------------------------- windows

fn windows(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let turn = run.a1.clone();
    let rows = rows_of(&run.image_a)?;
    let s = session(run)?;
    let every = s.checkpoint_every();
    let at = turn.at as u32;
    let end = (turn.at + turn.len) as u32;
    let own = [at, turn.block_end() as u32];
    // The text path's own answer to a pass edge moved: points in its first two passes.
    let text_points = shifts(ids.len() as u32, every, &[], 9..ids.len() as u32 - 9)?;
    let base = text_run(s, &ids, &[])?.swap_remove(0);
    s.reset().map_err(|e| e.to_string())?;
    let mut d_text = Vec::new();
    for &p in &text_points {
        let got = text_run(s, &ids, &[p])?.swap_remove(0);
        s.reset().map_err(|e| e.to_string())?;
        d_text.push((same_bits(&got, &base), max_diff(&got, &base)));
    }
    let exact = d_text.iter().all(|(same, _)| *same);
    let band = BAND_K * d_text.iter().map(|(_, d)| *d).fold(0.0, f32::max);
    let rule = Rule { exact, band };
    // The image's: points inside its span.
    let image_points = shifts(turn.ids.len() as u32, every, &own, at + 1..end)?;
    let image = image_run(s, &turn, &rows, &[])?;
    let mut said = Vec::new();
    for (i, &p) in image_points.iter().enumerate() {
        s.reset().map_err(|e| e.to_string())?;
        let got = image_run(s, &turn, &rows, &[p])?;
        let (ok, d) = by_rule(rule, &got, &image);
        said.push(format!(
            "text point at {}: moved {:.3e}; image point at span+{}: moved {d:.3e}",
            text_points[i],
            d_text[i].1,
            p - at
        ));
        if !ok {
            return Err(format!(
                "{}; the image's logits must stay {}",
                said.join("; "),
                rule_text(rule)
            ));
        }
    }
    // The session stays as the last call left it: a checkpoint inside the span for `inside`.
    run.rule = Some(rule);
    run.inner = image_points.last().copied();
    Ok(Verdict::Noted(format!(
        "{}; the image's logits {}",
        said.join("; "),
        rule_text(rule)
    )))
}

/// The runs a prompt call of `n` ids from 0 cuts into, its checkpoint marks at spacing `every`
/// and its points at `marks` (ascending): the passes of up to [`PASS_ROWS_MAX`] rows between two
/// checkpoint marks (`runtime::prompt::call_batches`, the split the Metal prompt call makes),
/// each cut again at the points inside it.
fn runs(n: u32, every: u32, marks: &[u32]) -> Vec<Range<u32>> {
    let mut out = Vec::new();
    let mut from = 0;
    for p in runtime::seqstate::marks(0, n, every) {
        for b in runtime::prompt::call_batches(from, p, &[p], PASS_ROWS_MAX) {
            let mut a = b.start;
            for &m in marks.iter().filter(|&&m| b.start < m && m < b.end) {
                out.push(a..m);
                a = m;
            }
            out.push(a..b.end);
        }
        from = p;
    }
    out
}

/// `SHIFTS` points in `inside` for a call of `n` ids beside its own `marks`, each one that moves
/// a pass edge (no run of the call without it ends there) and leaves every run longer than the
/// step path's [`STEP_ROWS`]: the first in the range and the farthest from it.
fn shifts(n: u32, every: u32, marks: &[u32], inside: Range<u32>) -> Result<Vec<u32>, String> {
    let plain = runs(n, every, marks);
    let ok = |p: u32| {
        if plain.iter().any(|r| r.end == p) {
            return false;
        }
        let mut with: Vec<u32> = marks.to_vec();
        with.push(p);
        with.sort_unstable();
        runs(n, every, &with)
            .iter()
            .all(|r| (r.end - r.start) as usize > STEP_ROWS)
    };
    let found: Vec<u32> = inside.clone().filter(|&p| ok(p)).collect();
    match (found.first(), found.last()) {
        (Some(&a), Some(&b)) if a != b => Ok(vec![a, b]),
        _ => Err(format!(
            "no {SHIFTS} points in {}..{} move a pass edge and leave every run a pass",
            inside.start, inside.end
        )),
    }
}

// ------------------------------------------------------------------- inside

fn inside(run: &mut Run) -> Clause {
    let turn = run.a1.clone();
    let rows = rows_of(&run.image_a)?;
    let inner = run
        .inner
        .ok_or("the windows clause left no point inside the span")?;
    let s = session(run)?;
    let (at, end) = (turn.at as u32, (turn.at + turn.len) as u32);
    let points = s.checkpoint_positions();
    if !points.contains(&inner) {
        return Err(format!(
            "no checkpoint at {inner} inside the span after the windows clause's call (points \
             {points:?})"
        ));
    }
    let k = s.kept(inner);
    if k.at != at {
        return Err(format!(
            "a keep asked at {inner}, inside the image at {at}..{end}, was granted at {}",
            k.at
        ));
    }
    let pos = s.pos();
    let want = format!("inside the image at positions {at}..{end}");
    match s.cut(inner) {
        Ok(()) => return Err(format!("a cut to {inner} inside the image was taken")),
        Err(e) if e.to_string().contains(&want) => {}
        Err(e) => return Err(format!("a cut to {inner} refused otherwise: {e}")),
    }
    if s.pos() != pos {
        return Err(format!(
            "the refused cut moved the session from {pos} to {}",
            s.pos()
        ));
    }
    s.reset().map_err(|e| e.to_string())?;
    let call = [ImageCall { at: turn.at, rows }];
    let cut = &turn.ids[..turn.at + 10];
    match s.prompt_media(cut, &[], &call) {
        Ok(_) => return Err("an image call whose span the call cuts was taken".to_owned()),
        Err(e) if e.to_string().contains("whole inside the call") => {}
        Err(e) => {
            return Err(format!(
                "an image call cut inside its span refused otherwise: {e}"
            ));
        }
    }
    if s.pos() != 0 || s.media().is_some_and(|m| !m.held().is_empty()) {
        return Err("the refused image call left the session holding something".to_owned());
    }
    Ok(Verdict::Noted(format!(
        "with a checkpoint at {inner}: a keep asked there granted at {at}, a cut there refused \
         ({want}); a call cutting the span refused, the session unmoved"
    )))
}

// ------------------------------------------------------------------- ple

fn ple(run: &mut Run) -> Clause {
    let turn = run.a1.clone();
    let rows = rows_of(&run.image_a)?;
    let s = session(run)?;
    s.reset().map_err(|e| e.to_string())?;
    s.trace_ple(true);
    let fed = image_run(s, &turn, &rows, &[]);
    let trace = s.take_ple_trace();
    s.trace_ple(false);
    fed?;
    let span: Range<usize> = turn.at..turn.at + turn.len;
    let want = s
        .ple_reference(&turn.ids, std::slice::from_ref(&span))
        .map_err(|e| e.to_string())?;
    if trace.len() != want.len() {
        return Err(format!(
            "the call hashed {} table rows; the prompt's media hash gives {}",
            trace.len(),
            want.len()
        ));
    }
    let per = want.len() / turn.ids.len();
    if let Some(i) = trace.iter().zip(&want).position(|(a, b)| a != b) {
        return Err(format!(
            "table row {i} (position {}, {} the image's span {}..{}): {} where the media hash \
             gives {}",
            i / per,
            if span.contains(&(i / per)) {
                "inside"
            } else {
                "outside"
            },
            span.start,
            span.end,
            trace[i],
            want[i]
        ));
    }
    // The text hash refuses the image token: the span's rows are the media hash's only.
    if s.ple_reference(&turn.ids, &[]).is_ok() {
        return Err("the text hash took the image token outside a span".to_owned());
    }
    Ok(Verdict::Noted(format!(
        "{} positions x {per} table rows, the span's {} among them, equal to one call of the \
         media hash; the text hash refuses the image token",
        turn.ids.len(),
        turn.len
    )))
}

// ------------------------------------------------------------------- reset

fn reset(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let turn = run.a1.clone();
    let rows = rows_of(&run.image_a)?;
    let rule = run.rule.ok_or("the windows clause set no rule")?;
    let base_rope = run.base_rope.clone();
    let plain = run.plain.clone();
    let s = session(run)?;
    // The ple clause left image A held: its rotation rows are the image's from its start.
    if same_bits(&s.rope_rows().map_err(|e| e.to_string())?, &base_rope) {
        return Err("the image call left the rotation table plain".to_owned());
    }
    s.reset().map_err(|e| e.to_string())?;
    if !same_bits(&s.rope_rows().map_err(|e| e.to_string())?, &base_rope) {
        return Err("after a reset the rotation table is not the plain one".to_owned());
    }
    let fresh = text_run(s, &ids, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    for (i, (got, want)) in fresh.iter().zip(&plain).enumerate() {
        if !same_bits(got, want) {
            return Err(format!(
                "after an image call and a reset, text row {i} moved by {:.3e}",
                max_diff(got, want)
            ));
        }
    }
    // A cut back to the image's start: the plain rows from there, and text fed there reads them.
    let at = turn.at;
    let tail: Vec<u32> = turn.ids[turn.at + turn.len..].to_vec();
    image_run(s, &turn, &rows, &[])?;
    s.cut(at as u32).map_err(|e| e.to_string())?;
    if !same_bits(&s.rope_rows().map_err(|e| e.to_string())?, &base_rope) {
        return Err(format!(
            "after a cut to the image's start {at} the rotation table is not the plain one"
        ));
    }
    let cut = text_run(s, &tail, &[])?.swap_remove(0);
    s.reset().map_err(|e| e.to_string())?;
    let mut whole: Vec<u32> = turn.ids[..at].to_vec();
    whole.extend_from_slice(&tail);
    let want = text_run(s, &whole, &[at as u32])?.swap_remove(0);
    s.reset().map_err(|e| e.to_string())?;
    let (ok, d) = by_rule(rule, &cut, &want);
    if !ok {
        return Err(format!(
            "text fed at {at} after the image was cut off moved by {d:.3e} from the same ids fed \
             with no image; want {}",
            rule_text(rule)
        ));
    }
    Ok(Verdict::Noted(format!(
        "after a reset: the plain rotation table and the fresh text logits ({STEPS} steps) bit \
         for bit; after a cut to {at}: the plain table, and the text after it {} ({d:.3e}) of \
         the same ids fed with no image",
        rule_text(rule)
    )))
}

// ------------------------------------------------------------------- refused

/// A call the session refuses: its ids, its marks, and the words its refusal carries.
struct Refusal {
    name: &'static str,
    ids: Vec<u32>,
    marks: Vec<u32>,
    want: &'static str,
}

/// What the sequence stands as: the position, the images' spans and the rotation table read back.
struct Standing {
    pos: u32,
    images: Vec<(u32, u32)>,
    rope: Vec<f32>,
}

impl Standing {
    fn of(s: &Session) -> Result<Standing, String> {
        Ok(Standing {
            pos: s.pos(),
            images: s
                .media()
                .map(|m| m.held().iter().map(|h| (h.at, h.len)).collect())
                .unwrap_or_default(),
            rope: s.rope_rows().map_err(|e| e.to_string())?,
        })
    }

    /// What differs from `then`: the position, the held images, the rotation table by a bit.
    fn moved_from(&self, then: &Standing) -> Option<String> {
        if self.pos != then.pos {
            Some(format!(
                "the position moved from {} to {}",
                then.pos, self.pos
            ))
        } else if self.images != then.images {
            Some(format!(
                "the held images went from {:?} to {:?}",
                then.images, self.images
            ))
        } else if !same_bits(&self.rope, &then.rope) {
            Some(format!(
                "the rotation table moved by {:.3e}",
                max_diff(&self.rope, &then.rope)
            ))
        } else {
            None
        }
    }
}

/// Each of `refusals` as an image call of `turn` carrying `rows`: refused by the words it
/// carries, the session standing as `then` afterwards. `from` says where the session was.
fn refuse_all(
    s: &mut Session,
    turn: &Turn,
    rows: &Arc<ImageRows>,
    refusals: &[Refusal],
    then: &Standing,
    from: &str,
) -> Result<(), String> {
    for r in refusals {
        let call = [ImageCall {
            at: turn.at,
            rows: Arc::clone(rows),
        }];
        match s.prompt_media(&r.ids, &r.marks, &call) {
            Ok(_) => return Err(format!("from {from}, {} was taken", r.name)),
            Err(e) if e.to_string().contains(r.want) => {}
            Err(e) => {
                return Err(format!(
                    "from {from}, {} was refused otherwise: {e}",
                    r.name
                ));
            }
        }
        if let Some(d) = Standing::of(s)?.moved_from(then) {
            return Err(format!("from {from}, after {} was refused, {d}", r.name));
        }
    }
    Ok(())
}

fn refused(run: &mut Run) -> Clause {
    let ids = run.text_ids.clone();
    let turn = run.a1.clone();
    let rows = rows_of(&run.image_a)?;
    let plain = run.plain.clone();
    let s = session(run)?;
    // Ids past the cache: the turn's, padded with a text id to one past the rows. A mark past the
    // call's end: one position after it, from where the session stands.
    let mut over = turn.ids.clone();
    over.resize(CTX + 1, turn.ids[0]);
    let refusals = |pos: u32| {
        [
            Refusal {
                name: "ids past the cache",
                ids: over.clone(),
                marks: Vec::new(),
                want: "the cache holds",
            },
            Refusal {
                name: "a mark past the call's end",
                ids: turn.ids.clone(),
                marks: vec![pos + turn.ids.len() as u32 + 1],
                want: "marks go ascending",
            },
        ]
    };
    // From an empty session: the text run after the refusals is the plain one's.
    s.reset().map_err(|e| e.to_string())?;
    let empty = Standing::of(s)?;
    refuse_all(s, &turn, &rows, &refusals(0), &empty, "an empty session")?;
    let text = text_run(s, &ids, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    for (i, (got, want)) in text.iter().zip(&plain).enumerate() {
        if !same_bits(got, want) {
            return Err(format!(
                "after refused calls from an empty session, text row {i} moved by {:.3e}",
                max_diff(got, want)
            ));
        }
    }
    // From a session holding image A: a text continuation of it, fed once with no refused call
    // and once after them.
    let cont = &ids[..64];
    image_run(s, &turn, &rows, &[])?;
    let with_a = Standing::of(s)?;
    if with_a.images.len() != 1 {
        return Err(format!(
            "the image call left {} images held, want 1",
            with_a.images.len()
        ));
    }
    let want = text_run(s, cont, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    image_run(s, &turn, &rows, &[])?;
    if let Some(d) = Standing::of(s)?.moved_from(&with_a) {
        return Err(format!("the image call again, from a reset: {d}"));
    }
    let pos = s.pos();
    refuse_all(
        s,
        &turn,
        &rows,
        &refusals(pos),
        &with_a,
        "a session holding image A",
    )?;
    s.cut(pos).map_err(|e| e.to_string())?;
    if let Some(d) = Standing::of(s)?.moved_from(&with_a) {
        return Err(format!("a cut to the position {pos}: {d}"));
    }
    let got = text_run(s, cont, &[])?;
    s.reset().map_err(|e| e.to_string())?;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if !same_bits(g, w) {
            return Err(format!(
                "after refused calls from a session holding image A, text row {i} fed after it \
                 moved by {:.3e} from a session that never saw them",
                max_diff(g, w)
            ));
        }
    }
    Ok(Verdict::Noted(format!(
        "{} refused calls, each from an empty session and from one holding image A (position \
         {pos}): position, held images and rotation table bit for bit as before, a cut to the \
         position moved none; the text run ({} ids) and a {}-id continuation of A bit for bit \
         those of a session that never saw them",
        refusals(pos).len(),
        ids.len(),
        cont.len()
    )))
}

// ------------------------------------------------------------------- reuse

/// What one request did: the positions it shared with what the slot held, the positions it
/// kept, the images it fed, and the logits of the answer's first token and `STEPS` steps.
struct Asked {
    common: usize,
    kept: usize,
    feeds: usize,
    rows: Vec<Vec<f32>>,
}

/// The engine the session and its tower serve in, as the Mac server builds it.
fn engine(run: &mut Run) -> Result<&mut TargetEngine<Session>, String> {
    if let Holder::Session { .. } = run.held {
        let Holder::Session { session, tower } = std::mem::replace(&mut run.held, Holder::Gone)
        else {
            unreachable!("matched above")
        };
        let media: serve::media::SharedMediaModel = run.media.clone();
        let e = TargetEngine::new(
            *session,
            run.head_rows,
            run.vocab.clone(),
            "metal qwen4exp session".to_owned(),
            EngineProps::default(),
        )?
        .with_media(Box::new(TowerMedia::new(*tower, media)));
        run.held = Holder::Engine(Box::new(e));
    }
    match &mut run.held {
        Holder::Engine(e) => Ok(e),
        _ => Err("the engine is gone".to_owned()),
    }
}

/// One request the way the server's generation loop takes it: the positions it shares with
/// what the slot holds (`common_prefix`), at most all but its last, kept whole around image
/// spans (`keep_whole_spans` over the engine's keepable points), the rest fed with the images
/// from the kept position on (call-relative), the last id stepped for the first answer, then
/// `STEPS` greedy steps. `held` becomes what the slot holds after it.
fn request(
    e: &mut TargetEngine<Session>,
    held: &mut Held,
    req: &Held,
    feeds: &[MediaFeed],
) -> Result<Asked, String> {
    let last = req.len() - 1;
    let common = common_prefix(held, req);
    let kept = keep_whole_spans(req, common.min(last), |n| e.keepable(n));
    if kept == 0 {
        e.reset().map_err(|x| x.0)?;
    } else {
        e.cut(kept).map_err(|x| x.0)?;
    }
    let rel: Vec<MediaFeed> = feeds
        .iter()
        .filter(|f| f.at >= kept)
        .map(|f| MediaFeed {
            at: f.at - kept,
            ..f.clone()
        })
        .collect();
    e.prefill_marked(&req.ids[kept..last], &rel, &[])
        .map_err(|x| x.0)?;
    let n = e.tokenizer().n_vocab();
    let mut rows = Vec::with_capacity(STEPS + 1);
    let mut row = vec![0f32; n];
    let mut id = e.next(req.ids[last], Some(&mut row)).map_err(|x| x.0)?;
    rows.push(row);
    *held = req.clone();
    for _ in 0..STEPS {
        let mut row = vec![0f32; n];
        held.push(id);
        id = e.next(id, Some(&mut row)).map_err(|x| x.0)?;
        rows.push(row);
    }
    Ok(Asked {
        common,
        kept,
        feeds: rel.len(),
        rows,
    })
}

fn req_of(turn: &Turn, image: &Image) -> (Held, Vec<MediaFeed>) {
    let held = Held {
        ids: turn.ids.clone(),
        media: vec![MediaSpan {
            at: turn.at,
            len: turn.len,
            key: image.key,
        }],
    };
    let feeds = vec![MediaFeed {
        at: turn.at,
        key: image.key,
        prepared: Arc::clone(&image.prepared),
    }];
    (held, feeds)
}

fn reuse_same(run: &mut Run) -> Clause {
    let (r1, f1) = req_of(&run.a1, &run.image_a);
    let (r2, f2) = req_of(&run.a2, &run.image_a);
    let block_end = run.a2.block_end();
    let e = engine(run)?;
    let mut held = Held::default();
    let first = request(e, &mut held, &r1, &f1)?;
    if first.kept != 0 || first.feeds != 1 {
        return Err(format!(
            "the first request kept {} and fed {} images; want 0 and 1",
            first.kept, first.feeds
        ));
    }
    let second = request(e, &mut held, &r2, &f2)?;
    if second.kept != block_end || second.kept != second.common || second.feeds != 0 {
        return Err(format!(
            "the second request shared {}, kept {} (the image's block ends at {block_end}) and \
             fed {} images; want the block kept whole and no image fed",
            second.common, second.kept, second.feeds
        ));
    }
    let mut fresh = Held::default();
    e.reset().map_err(|x| x.0)?;
    let cold = request(e, &mut fresh, &r2, &f2)?;
    for (i, (got, want)) in second.rows.iter().zip(&cold.rows).enumerate() {
        if !same_bits(got, want) {
            return Err(format!(
                "the kept run's answer row {i} moved by {:.3e} from a cacheless run's",
                max_diff(got, want)
            ));
        }
    }
    Ok(Verdict::Noted(format!(
        "the second request kept {} positions (= the shared prefix, the image's block whole), \
         fed no image, and its answer's {} logits rows equal a cacheless run's bit for bit \
         (first token {})",
        second.kept,
        STEPS + 1,
        argmax(&second.rows[0])
    )))
}

fn reuse_other(run: &mut Run) -> Clause {
    let rule = run.rule.ok_or("the windows clause set no rule")?;
    let (r2, f2) = req_of(&run.a2, &run.image_a);
    let (r3, f3) = req_of(&run.a2, &run.image_b);
    let at = run.a2.at;
    let e = engine(run)?;
    // The slot holds A's second request, fed from a reset; then B comes in A's place.
    let mut held = Held::default();
    e.reset().map_err(|x| x.0)?;
    let a = request(e, &mut held, &r2, &f2)?;
    let other = request(e, &mut held, &r3, &f3)?;
    if other.common != at || other.kept != at || other.feeds != 1 {
        return Err(format!(
            "image B in A's place shared {}, kept {} and fed {} images; want the {at} positions \
             before the image kept and B fed from its start",
            other.common, other.kept, other.feeds
        ));
    }
    let mut fresh = Held::default();
    e.reset().map_err(|x| x.0)?;
    let cold = request(e, &mut fresh, &r3, &f3)?;
    let (ok, d) = by_rule(rule, &other.rows[0], &cold.rows[0]);
    if !ok {
        return Err(format!(
            "B fed from its start after A's prefix moved the answer's logits by {d:.3e} from a \
             cacheless run's; want {}",
            rule_text(rule)
        ));
    }
    if same_bits(&a.rows[0], &other.rows[0]) {
        return Err("B's answer logits are A's: the image did not reach the call".to_owned());
    }
    Ok(Verdict::Noted(format!(
        "image B in A's place kept the {at} positions before it and fed B; its answer's logits \
         {} ({d:.3e}) of a cacheless run's, and not A's",
        rule_text(rule)
    )))
}
