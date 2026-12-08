//! The Metal Inkling 2 tower's gate body (macOS only): the encoder chain of
//! `bloomery_metal::vision::inkling2v` on this machine's device, on Inkling 2 Mini's own
//! projector (`--mmproj PATH`, held to the sha256 the reference sets were dumped with), against
//! llama.cpp mainline's mtmd graph (`ref_inkling2_vis_taps` and its CPU twin under
//! `$BLOOMERY_DATA`: the 27 nodes `patch_embd`, `embeddings`, `pre_ln`, `layer_out-0` to
//! `layer_out-22` and `projected` of five images). The clauses:
//!
//! - `verdict-self` (host only, no device): the verdict ([`verdict::node`]) on the CPU twin's rows
//!   put in merge order passes every node of the full-tap image; the same rows with one fact
//!   flipped — the merge mapping skipped, the class row moved to the last row, the grid's sides
//!   swapped — fail at a node, each by its line. The clause that judges the device's rows is the
//!   one shown to fail here.
//! - `load`: the file's hyperparameters, the bytes of weights and activations against the
//!   module's figures (pinned, derived in the module's tests), the launch count and the
//!   narrowing loss of the load.
//! - `refusals`: a patch tensor of another length, a grid of half merge groups and an image past
//!   the token limit are refused by name and encode nothing; a patch value past the half range
//!   raises the fault word, the encode fails by name, and after `Encoder::reset` the image's rows
//!   are the ones before the fault.
//! - `structure`: two plain encodes bit-identical, the launch count, one command buffer when no
//!   tap is taken, and an encode not depending on the larger image encoded before it.
//! - `frozen-taps`: every image of the set, its plan against the set's line, each node within its
//!   pin ([`verdict`]), the twin's distance printed beside it; the tapped encode's rows
//!   bit-identical to a plain encode's.
//! - `folder-host` (host only, no device): the Inkling 2 MLX folder `--folder` names reads to the
//!   file's hyperparameters, its `model.vision_tower.*` tensors check against the file's table,
//!   and every weight it loads is the file's, bit for bit, as the load reads both
//!   (`vision::inkling2v::same_weights`: the patch kernel's relayout, the bf16 vectors widened);
//!   skipped when no folder is named.
//! - `folder`: the tower opened from that folder (`Encoder::open_folder`) uploads the file's
//!   bytes, and encodes two images of the set to the rows of the file's tower, bit for bit;
//!   skipped when no folder is named.
//!
//! Flags: `--mmproj PATH` (required), `--folder DIR`, `--only CLAUSE`, `--list`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bloomery_device::Device;
use bloomery_device::conformance::{Clause, Report, Verdict};
use bloomery_metal::device::MetalDevice;
use bloomery_metal::instance::HOST;
use bloomery_metal::vision::TapSink;
use bloomery_metal::vision::inkling2v::{
    Encoder, default_limits, same_weights, scratch_bytes_of, weight_bytes_of,
};
use gguf::Gguf;
use refset::arch::inkling2::vis::{MMPROJ_SHA256, TAPS};
use refset::clefvis::{ClefvisSet, inkling_tap_names};
use vision::Patches;
use vision::Rgb8;
use vision::arch::inkling2v::{Hparams, preprocess};

#[path = "verdict.rs"]
mod verdict;

const NAME: &str = "gate_metal_inkling2v_tower";

const CLAUSES: [&str; 7] = [
    "verdict-self",
    "folder-host",
    "load",
    "refusals",
    "structure",
    "frozen-taps",
    "folder",
];

/// The clauses that run with no device, ahead of it.
const HOST_CLAUSES: usize = 2;

const TAPS_SET: &str = "ref_inkling2_vis_taps";
const TAPS_CPU_SET: &str = "ref_inkling2_vis_taps.cpu";

/// The set's image whose every node the self-check reads: a multiple of 40, no padding; 641
/// rows with the class row.
const FULL: &str = "vis-640x400";

/// The set's image with the most tokens, encoded before a smaller one to show the reused buffers
/// carry nothing over.
const LARGEST: &str = "free-1280x720";

/// The weights of the Mini's projector on the device: derived in the module's tests
/// (`vision::inkling2v::load`'s `the_weight_figure`): 316,866,560 binary16 words and 1,404,928
/// f32 values.
const WEIGHT_BYTES: u64 = 639_352_832;

/// The activations at the Metal default of 1,024 tokens: derived in the module's tests
/// (`vision::inkling2v::scratch`'s `the_scratch_figure`).
const SCRATCH_BYTES: u64 = 214_997_248;

/// Launches of an image: the position rows, the patch GEMM and the front norm, thirteen per
/// block of 23, the projector's three.
const LAUNCHES: usize = 305;

struct Args {
    mmproj: Option<PathBuf>,
    folder: Option<PathBuf>,
    only: Option<String>,
    list: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        mmproj: None,
        folder: None,
        only: None,
        list: false,
    };
    let mut i = 0;
    while i < args.len() {
        let value = |name: &str| {
            args.get(i + 1)
                .ok_or_else(|| format!("{name} takes a value"))
        };
        match args[i].as_str() {
            "--mmproj" => {
                a.mmproj = Some(PathBuf::from(value("--mmproj")?));
                i += 1;
            }
            "--folder" => {
                a.folder = Some(PathBuf::from(value("--folder")?));
                i += 1;
            }
            "--only" => {
                a.only = Some(value("--only")?.clone());
                i += 1;
            }
            "--list" => a.list = true,
            other => return Err(format!("{other} is not a flag of this gate")),
        }
        i += 1;
    }
    Ok(a)
}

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
    if let Some(only) = &args.only
        && !CLAUSES.contains(&only.as_str())
    {
        println!("{NAME}: no clause named {only}");
        return ExitCode::from(64);
    }
    let wants = |name: &str| args.only.as_deref().is_none_or(|o| o == name);
    let mut report = Report::new();
    let sets = Sets::open();
    if wants("verdict-self") {
        report.clause(
            "verdict-self",
            sets.as_ref().map_err(Clone::clone).and_then(verdict_self),
        );
    }
    if wants("folder-host") {
        report.clause("folder-host", folder_host(&args));
    }
    if CLAUSES[HOST_CLAUSES..].iter().any(|c| wants(c)) {
        match open(&args) {
            Err(e) => report.clause("open", Err(e)),
            Ok(mut run) => {
                for name in &CLAUSES[HOST_CLAUSES..] {
                    if wants(name) {
                        report.clause(name, clause(name, &mut run, sets.as_ref(), &args));
                    }
                }
            }
        }
    }
    report.finish(NAME)
}

/// The reference set and its CPU twin.
struct Sets {
    set: ClefvisSet,
    twin: ClefvisSet,
}

impl Sets {
    fn open() -> Result<Sets, String> {
        let (dir, twin_dir) = (TAPS.path(TAPS_SET), TAPS.path(TAPS_CPU_SET));
        for d in [&dir, &twin_dir] {
            if !d.is_dir() {
                return Err(format!(
                    "the set is not in place: reads {} and its CPU twin {} under $BLOOMERY_DATA (else /root/bloomery-data); copy the box's /root/bloomery-data/{TAPS_SET} and /root/bloomery-data/{TAPS_CPU_SET} there",
                    dir.display(),
                    twin_dir.display()
                ));
            }
        }
        let set = ClefvisSet::open(&dir, &TAPS).map_err(|e| e.to_string())?;
        let twin = ClefvisSet::open(&twin_dir, &TAPS).map_err(|e| e.to_string())?;
        Ok(Sets { set, twin })
    }
}

/// What the device clauses run on. The tower drops before the file.
struct Opened {
    device: MetalDevice,
    enc: Encoder,
    _file: Gguf,
    sha256: String,
    load_secs: f64,
}

/// The projector `--mmproj` names, held to the pinned sha256; then the device and the tower.
fn open(args: &Args) -> Result<Opened, String> {
    let path = args.mmproj.as_ref().ok_or_else(|| {
        "--mmproj PATH names the Mini's projector (mmproj-BF16.gguf); the gate reads no default path"
            .to_string()
    })?;
    let sha256 = gguf::digest::sha256_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if sha256 != MMPROJ_SHA256 {
        return Err(format!(
            "{}: sha256 {sha256}; the sets were dumped with the projector of sha256 {MMPROJ_SHA256}",
            path.display()
        ));
    }
    let device = MetalDevice::open(&HOST).map_err(|e| e.to_string())?;
    if let Ok(info) = device.info() {
        println!("device: {}", info.name);
    }
    println!(
        "projector: {} (sha256 {sha256}, the sets' pin)",
        path.display()
    );
    let file = Gguf::open(path).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let enc = Encoder::open(&device, &file, default_limits()).map_err(|e| e.to_string())?;
    Ok(Opened {
        device,
        enc,
        _file: file,
        sha256,
        load_secs: t.elapsed().as_secs_f64(),
    })
}

fn clause(name: &str, run: &mut Opened, sets: Result<&Sets, &String>, args: &Args) -> Clause {
    let hp = run.enc.hparams().clone();
    match name {
        "folder" => folder(&mut run.enc, &run.device, &hp, args.folder.as_deref()),
        "load" => load(&run.enc, &run.sha256, run.load_secs),
        "refusals" => refusals(&mut run.enc, &run.device, &hp),
        "structure" => structure(&mut run.enc, &run.device, &hp),
        "frozen-taps" => frozen(&mut run.enc, &run.device, &hp, sets.map_err(Clone::clone)?),
        other => Err(format!("no clause named {other}")),
    }
}

/// The folder's weights against the file's on the host: no device.
fn folder_host(args: &Args) -> Clause {
    let Some(dir) = args.folder.as_deref() else {
        return Ok(Verdict::Skip("no folder named (--folder DIR)".into()));
    };
    let path = args
        .mmproj
        .as_ref()
        .ok_or("--mmproj PATH names the file the folder is held to")?;
    let file = Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let t = Instant::now();
    let (tensors, values) = same_weights(&file, dir).map_err(|e| e.to_string())?;
    Ok(Verdict::Noted(format!(
        "{}: {tensors} tensors, {values} values, each the file's bit for bit as the load reads them ({:.1} s)",
        dir.display(),
        t.elapsed().as_secs_f64()
    )))
}

/// The tower of the folder against the file's on the device: the same bytes up, the same rows
/// out for two images of the set.
fn folder(enc: &mut Encoder, device: &MetalDevice, hp: &Hparams, dir: Option<&Path>) -> Clause {
    let Some(dir) = dir else {
        return Ok(Verdict::Skip("no folder named (--folder DIR)".into()));
    };
    let t = Instant::now();
    let mut from_folder =
        Encoder::open_folder(device, dir, default_limits()).map_err(|e| e.to_string())?;
    let secs = t.elapsed().as_secs_f64();
    if from_folder.weight_bytes() != enc.weight_bytes() {
        return Err(format!(
            "the folder's tower uploaded {} B of weights, the file's {} B",
            from_folder.weight_bytes(),
            enc.weight_bytes()
        ));
    }
    let mut lines = Vec::new();
    for name in [FULL, LARGEST] {
        let patches = load_image(hp, name)?;
        let want = enc
            .encode(device, &patches)
            .map_err(|e| format!("{name}: {e}"))?
            .rows()
            .to_vec();
        let got = from_folder
            .encode(device, &patches)
            .map_err(|e| format!("{name}: the folder's tower: {e}"))?
            .rows()
            .to_vec();
        if got.len() != want.len() {
            return Err(format!(
                "{name}: {} values from the folder's tower, {} from the file's",
                got.len(),
                want.len()
            ));
        }
        if let Some(i) = got
            .iter()
            .zip(&want)
            .position(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err(format!(
                "{name}: value {i} of the rows is {} from the folder's tower and {} from the file's",
                got[i], want[i]
            ));
        }
        lines.push(format!("{name} {} values", got.len()));
    }
    Ok(Verdict::Noted(format!(
        "{}: loaded in {secs:.2} s, {} B of weights as the file's; rows bit-identical to the file's tower ({})",
        dir.display(),
        from_folder.weight_bytes(),
        lines.join(", ")
    )))
}

/// An image of the set, read from the tree's PNG and cut as the seat cuts it.
fn load_image(hp: &Hparams, name: &str) -> Result<Patches, String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ref/clefvis/images");
    let bytes =
        std::fs::read(dir.join(format!("{name}.png"))).map_err(|e| format!("{name}: {e}"))?;
    let image = Rgb8::from_png(&bytes).map_err(|e| format!("{name}: {e}"))?;
    let rule = hp
        .size_rule(default_limits())
        .map_err(|e| format!("{name}: {e}"))?;
    preprocess(&image, &rule, &hp.stats).map_err(|e| format!("{name}: {e}"))
}

/// One flipped fact of the self-check: its name, and the twin's raster rows (rows of a width, a
/// lead of class rows) as a tower with that fact wrong would hand them over.
type Flip<'a> = (&'a str, &'a dyn Fn(&[f32], usize, usize) -> Vec<f32>);

/// The verdict on the CPU twin's rows of the full-tap image, put in merge order: every node
/// passes; the same rows with one fact flipped fail.
fn verdict_self(sets: &Sets) -> Clause {
    let info = sets.set.image(FULL).map_err(|e| e.to_string())?;
    let grid = (2 * info.ny, 2 * info.nx);
    let mut nodes = 0;
    // Each flipped fact, and the first failing line it gave.
    let flips: [Flip<'_>; 3] = [
        ("the merge mapping skipped", &|raster, _, _| raster.to_vec()),
        (
            "the class row moved to the last row",
            &|raster, width, lead| {
                let mut m = verdict::to_merge(raster, width, grid, lead).expect("the twin's shape");
                if lead == 1 {
                    m.rotate_left(width);
                }
                m
            },
        ),
        ("the grid's sides swapped", &|raster, width, lead| {
            verdict::to_merge(raster, width, (grid.1, grid.0), lead).expect("the twin's shape")
        }),
    ];
    let mut caught = [None::<String>, None, None];
    for n in inkling_tap_names() {
        let (_, refv) = sets.set.tap(FULL, &n).map_err(|e| e.to_string())?;
        let (_, twin) = sets.twin.tap(FULL, &n).map_err(|e| e.to_string())?;
        let width = if n == "projected" {
            refv.len() / info.n_tokens
        } else {
            refv.len() / (verdict::lead_rows(&n) + grid.0 * grid.1)
        };
        let lead = verdict::lead_rows(&n);
        let ours = if n == "projected" {
            twin.clone()
        } else {
            verdict::to_merge(&twin, width, grid, lead)?
        };
        let line = verdict::node(FULL, &n, &ours, &refv, width, grid);
        println!("twin {}", line.text);
        if !line.pass {
            return Err(format!(
                "the CPU twin in merge order fails {n}: the verdict is not the one the device's rows are judged by"
            ));
        }
        nodes += 1;
        if n == "projected" {
            continue;
        }
        for (slot, (what, flip)) in caught.iter_mut().zip(&flips) {
            if slot.is_none() {
                let line = verdict::node(FULL, &n, &flip(&twin, width, lead), &refv, width, grid);
                if !line.pass {
                    println!("flip {what}: {}", line.text);
                    *slot = Some(n.clone());
                }
            }
        }
    }
    for ((what, _), slot) in flips.iter().zip(&caught) {
        if slot.is_none() {
            return Err(format!(
                "{what}: no node failed — the verdict would pass a tower with that fact wrong"
            ));
        }
    }
    Ok(Verdict::Noted(format!(
        "the twin passes {nodes} nodes; each flipped fact fails ({})",
        flips
            .iter()
            .zip(&caught)
            .map(|((what, _), at)| format!("{what} at {}", at.as_deref().unwrap_or("-")))
            .collect::<Vec<_>>()
            .join("; ")
    )))
}

fn load(enc: &Encoder, sha256: &str, secs: f64) -> Clause {
    let hp = enc.hparams();
    println!(
        "load: {} blocks, dim {}, {} heads, ff {}, patch {}, merge {}, out {}, eps {:e}; sha256 {sha256}; {secs:.2} s",
        hp.n_layer, hp.dim, hp.n_head, hp.ff, hp.patch, hp.merge, hp.out_dim, hp.eps
    );
    let loss = enc.loss();
    println!(
        "load: weights {} B (figure {}), activations {} B at {} tokens (figure {}), {} launches an image; narrowed {} values, {} inexact, loss ratio {:.3e}",
        enc.weight_bytes(),
        weight_bytes_of(hp),
        enc.scratch_bytes(),
        enc.limits().max(),
        scratch_bytes_of(hp, enc.limits().max()),
        Encoder::launches(hp.n_layer),
        loss.values,
        loss.inexact,
        loss.ratio()
    );
    let checks = [
        ("weights", enc.weight_bytes(), WEIGHT_BYTES),
        ("activations", enc.scratch_bytes(), SCRATCH_BYTES),
        (
            "launches",
            Encoder::launches(hp.n_layer) as u64,
            LAUNCHES as u64,
        ),
    ];
    for (what, got, want) in checks {
        if got != want {
            return Err(format!("{what}: {got}, the pin is {want}"));
        }
    }
    Ok(Verdict::Pass)
}

fn refusals(enc: &mut Encoder, device: &MetalDevice, hp: &Hparams) -> Clause {
    let k = 3 * hp.patch * hp.patch;
    let make = |h: usize, w: usize, len: usize| Patches {
        plan: vision::GridPlan {
            n_llm_h: h / 2,
            n_llm_w: w / 2,
            best_h: h * hp.patch,
            best_w: w * hp.patch,
        },
        n_vit_h: h,
        n_vit_w: w,
        patch_len: len,
        bf16: vec![0x3f80; h * w * len],
    };
    let cases = [
        (
            "a patch of another length",
            make(4, 4, k + 1),
            "the tower takes 1200",
        ),
        ("a grid of half merge groups", make(3, 4, k), "merge groups"),
        (
            "an image past the token limit",
            make(66, 64, k),
            "does not fit the tower's buffers",
        ),
    ];
    for (what, patches, needle) in cases {
        match enc.encode(device, &patches) {
            Ok(_) => return Err(format!("{what}: encoded")),
            Err(e) => {
                let e = e.to_string();
                if !e.contains(needle) {
                    return Err(format!("{what}: refused as `{e}`, not by `{needle}`"));
                }
                println!("refusals: {what}: {e}");
            }
        }
    }
    // A patch value past the half range (a bf16 infinity): the patch GEMM's staging raises the
    // fault word, the encode fails by name, and after `reset` the tower encodes the image whole
    // again, its rows those of an encode before the fault.
    let good = load_image(hp, FULL)?;
    let before = enc
        .encode(device, &good)
        .map_err(|e| e.to_string())?
        .rows()
        .to_vec();
    let mut bad = good.clone();
    bad.bf16[5] = 0x7f80;
    match enc.encode(device, &bad) {
        Ok(_) => return Err("an infinite patch value encoded without a fault".into()),
        Err(e) => {
            let e = e.to_string();
            if !e.contains("poisoned until reset") {
                return Err(format!(
                    "an infinite patch value: refused as `{e}`, not by the fault"
                ));
            }
            println!("refusals: an infinite patch value: {e}");
        }
    }
    enc.reset(device).map_err(|e| e.to_string())?;
    let after = enc
        .encode(device, &good)
        .map_err(|e| e.to_string())?
        .rows()
        .to_vec();
    if after != before {
        return Err("after the fault and reset the image's rows differ from before it".into());
    }
    Ok(Verdict::Noted(
        "three shapes refused by name; an infinite patch value faults, and after reset the rows are the ones before it".into(),
    ))
}

fn structure(enc: &mut Encoder, device: &MetalDevice, hp: &Hparams) -> Clause {
    let small = load_image(hp, FULL)?;
    let large = load_image(hp, LARGEST)?;
    let (rows, dispatches, buffers, secs) = {
        let e = enc.encode(device, &small).map_err(|e| e.to_string())?;
        (
            e.rows().to_vec(),
            e.dispatches(),
            e.buffers(),
            e.gpu_seconds().map_err(|e| e.to_string())?,
        )
    };
    if dispatches != LAUNCHES || buffers != 1 {
        return Err(format!(
            "{dispatches} dispatches in {buffers} buffers; an untapped encode is {LAUNCHES} in one"
        ));
    }
    let again = enc
        .encode(device, &small)
        .map_err(|e| e.to_string())?
        .rows()
        .to_vec();
    if again != rows {
        return Err("two plain encodes of one image differ".into());
    }
    enc.encode(device, &large).map_err(|e| e.to_string())?;
    let after = enc
        .encode(device, &small)
        .map_err(|e| e.to_string())?
        .rows()
        .to_vec();
    if after != rows {
        return Err(format!(
            "an encode of {FULL} after {LARGEST} differs from the one before it"
        ));
    }
    Ok(Verdict::Noted(format!(
        "{dispatches} dispatches in one buffer, bit-identical twice and after {LARGEST}; {FULL} GPU {}",
        secs.map_or_else(|| "-".to_string(), |s| format!("{:.1} ms", s * 1e3))
    )))
}

/// Collects the named tensors of one encode as f32.
struct Sink {
    want: Vec<String>,
    got: std::collections::HashMap<String, Vec<f32>>,
}

impl TapSink for Sink {
    fn wants(&self, name: &str) -> bool {
        self.want.iter().any(|w| w == name)
    }
    fn take_f32(&mut self, name: &str, _cols: usize, values: Vec<f32>) {
        self.got.insert(name.to_string(), values);
    }
}

fn frozen(enc: &mut Encoder, device: &MetalDevice, hp: &Hparams, sets: &Sets) -> Clause {
    let names = inkling_tap_names();
    println!(
        "frozen set {} ({} images, device {}), twin device {}; the projector pinned {MMPROJ_SHA256}",
        sets.set.man.dir.display(),
        sets.set.images.len(),
        sets.set.card,
        sets.twin.card
    );
    let (mut ok, mut lines) = (true, 0);
    // The node closest to its pin: (dist / pin, image, node).
    let mut worst = (0.0f64, String::new(), String::new());
    for info in &sets.set.images {
        let name = info.name.as_str();
        let patches = load_image(hp, name)?;
        let plan = (
            patches.plan.best_w,
            patches.plan.best_h,
            patches.plan.n_llm_w,
            patches.plan.n_llm_h,
        );
        if plan != (info.best_w, info.best_h, info.nx, info.ny) {
            println!(
                "plan {name}: ours {plan:?}, the set's {:?}  FAIL",
                (info.best_w, info.best_h, info.nx, info.ny)
            );
            ok = false;
            continue;
        }
        let grid = (patches.n_vit_h, patches.n_vit_w);
        let mut sink = Sink {
            want: names.clone(),
            got: std::collections::HashMap::new(),
        };
        let tapped = enc
            .encode_tapped(device, &patches, &mut sink)
            .map_err(|e| format!("{name}: {e}"))?
            .rows()
            .to_vec();
        let plain = enc
            .encode(device, &patches)
            .map_err(|e| format!("{name}: {e}"))?
            .rows()
            .to_vec();
        if plain != tapped {
            println!(
                "structure {name}: the tapped encode's rows differ from a plain encode's  FAIL"
            );
            ok = false;
        }
        for n in &names {
            let (_, refv) = sets.set.tap(name, n).map_err(|e| e.to_string())?;
            let (_, twin) = sets.twin.tap(name, n).map_err(|e| e.to_string())?;
            let ours = sink
                .got
                .get(n)
                .ok_or_else(|| format!("{name}: tap {n} was not taken"))?;
            let width = if n == "projected" { hp.out_dim } else { hp.dim };
            let line = verdict::node(name, n, ours, &refv, width, grid);
            println!("{}  twin {:.2e}", line.text, verdict::rms_rel(&twin, &refv));
            ok &= line.pass;
            lines += 1;
            let at = line.dist / verdict::band(n);
            if at > worst.0 {
                worst = (at, name.to_string(), n.clone());
            }
        }
    }
    if ok {
        verdict::nodes_judged(sets.set.images.len(), names.len(), lines)?;
        Ok(Verdict::Noted(format!(
            "{lines} nodes of {} images within their pins; the closest {} of {} at {:.0} % of its pin",
            sets.set.images.len(),
            worst.2,
            worst.1,
            100.0 * worst.0
        )))
    } else {
        Err("a node or a plan off the reference (the FAIL lines above)".into())
    }
}
