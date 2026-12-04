//! The Metal Qwen3-VL tower's gate body (macOS only): the encoder chain of
//! `bloomery_metal::vision` on this machine's device, on the synthetic projector of the fixture
//! tier (`fixture_mmproj`, the sha256 its families pin; written to a temporary directory when
//! `--mmproj` names none), image by image. The clauses:
//!
//! - `load`: the file's hyperparameters, the bytes of weights and activations against the
//!   module's figures (pinned, derived in the module's tests), the launch count and the
//!   narrowing loss of the load.
//! - `refusals`: a patch tensor of another length, a grid of half merge groups and an image past
//!   the token limit are refused by name and encode nothing; a patch value that is not finite
//!   or past the half range raises the fault word, the encode fails by name, and the tower is
//!   whole again after `Encoder::reset`.
//! - `rules`: block 0 and the merger of the full-tap image, op by op against host rules on our
//!   own tapped inputs (`rules.rs`).
//! - `structure`: two plain encodes and a tapped one bit-identical, the launch count, one
//!   command buffer when no tap is taken, an encode not depending on the larger image encoded
//!   before it, and the position rows of a grid the table's size being the table itself.
//! - `range`: a real projector (named with `--real PATH`) on one image: every binary16 operand
//!   of every block and of the merger (`BLOCK_OPERANDS`, `MERGER_OPERANDS`: the norms' outputs,
//!   the q/k/v projection and the roped q and k, the attention's output, the activations, the
//!   final norm's output) under 6e4 and not NaN, no fault; the patch input's cast is the
//!   `refusals` clause's fault; skipped when no projector is named.
//! - `frozen-taps`: the fixture tier's frozen tap set against this tower, tap by tap
//!   (`frozen.rs`); a set that is not in place fails the arm by name.
//!
//! Flags: `--mmproj PATH`, `--real PATH`, `--all-images`, `--only CLAUSE`, `--list`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use bloomery_device::Device;
use bloomery_device::conformance::{Clause, Report, Verdict};
use bloomery_metal::device::MetalDevice;
use bloomery_metal::instance::HOST;
use bloomery_metal::vision::{Encoder, TowerError, scratch_bytes_of, weight_bytes_of};
use gguf::Gguf;
use refset::arch::qwen35moe::vis::fx;
use vision::Patches;
use vision::Rgb8;
use vision::arch::qwen3vl::tables::{MERGE, POS_SIDE};
use vision::arch::qwen3vl::{Hparams, TokenLimits, preprocess};

mod frozen;
mod rules;
mod taps;

#[path = "../shared/vit_attn_oracle.rs"]
#[allow(
    dead_code,
    reason = "the rules read the exact attention, its bound and its rows; the gate's own draws are the kernel gate's"
)]
mod attn_oracle;
#[path = "../shared/vit_oracle.rs"]
#[allow(
    dead_code,
    reason = "the rules read the pointwise oracles; the kernel gate's draws are its own"
)]
mod oracle;

use taps::{Collect, Maxima, peak};

const NAME: &str = "gate_metal_qwen3vl_tower";

const CLAUSES: [&str; 6] = [
    "load",
    "refusals",
    "rules",
    "structure",
    "range",
    "frozen-taps",
];

/// The set's image whose block 0 and merger the rules run on: the smallest square grid.
const FULL: &str = "free-448x448";

/// A larger image of the set, encoded before the small one again.
const LARGER: &str = "free-1024x768";

/// The image the real projector runs on.
const REAL_IMAGE: &str = "free-640x480";

/// PIN(2026-12-05): the weights of the synthetic projector on the device, the first load's
/// figure; derived in `metal`'s `vision::load` tests (`the_weight_figure`): 446,496,768
/// binary16 words and 3,061,760 f32 values.
const WEIGHT_BYTES: u64 = 905_240_576;

/// PIN(2026-12-05): the activations at the default 4096-token limit, the first load's figure:
/// 16,384 patches of (1,536 + 72 + 1,152 + 4,352) f32 and (1,152 + 3,456 + 1,152 + 4,352)
/// binary16, and 4,096 tokens of (4,608 f32 + 4,608 binary16 + 2,048 f32).
const SCRATCH_BYTES: u64 = 944_242_688;

/// PIN(2026-12-05): the values the load narrows: the 446,496,768 binary16 words of the device
/// less the 2,985,984 the ffn padding adds (27 blocks × 2 × 48 × 1,152).
const NARROWED_VALUES: u64 = 443_510_784;

/// The magnitude a binary16 operand of a block may not reach: past it the half range (65504)
/// is one activation's growth away.
const RANGE_LIMIT: f32 = 6e4;

/// The taps of a block the range clause reads, each `blk<b>.<name>`: the binary16 operands of its
/// GEMMs and attention as the device holds them — the first norm's output (the q/k/v GEMM's
/// operand), the roped q and k and the attention's output (the attention's operand and the
/// output GEMM's), the second norm's output (the up GEMM's), the activation (the down GEMM's) —
/// and, as f32 rows before their half conversion, the q/k/v projection (whose v columns the
/// conversion rounds, beside the roped q and k it bounds) and the up projection (the GELU's
/// input).
const BLOCK_OPERANDS: [&str; 8] = ["norm1", "qkv", "qrot", "krot", "sdpa", "norm2", "up", "act"];

/// The merger's taps: the final norm's output (its first GEMM's operand), the first GEMM's f32
/// output (the GELU's input) and the activation (the second GEMM's operand).
const MERGER_OPERANDS: [&str; 3] = ["vit", "merger.pre", "merger.h"];

struct Args {
    mmproj: Option<PathBuf>,
    real: Option<PathBuf>,
    all_images: bool,
    only: Option<String>,
    list: bool,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        mmproj: None,
        real: None,
        all_images: false,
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
            "--real" => {
                a.real = Some(PathBuf::from(value("--real")?));
                i += 1;
            }
            "--all-images" => a.all_images = true,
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
    let mut report = Report::new();
    match open(&args) {
        Err(e) => report.clause("open", Err(e)),
        Ok(mut run) => {
            for name in CLAUSES {
                if args.only.as_deref().is_none_or(|o| o == name) {
                    report.clause(name, clause(name, &mut run, &args));
                }
            }
        }
    }
    report.finish(NAME)
}

/// What the clauses run on. The fields drop in this order: the tower and the file before the
/// temporary directory the file may be in.
struct Opened {
    device: MetalDevice,
    enc: Encoder,
    file: Gguf,
    sha256: String,
    load_secs: f64,
    /// The directory the gate wrote the synthetic projector to, removed when the gate ends (held
    /// for its drop, never read).
    _temp: Option<TempDir>,
}

/// A directory to remove with the value.
struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The projector: the file `--mmproj` names (held to the pinned sha256), else the synthetic one
/// written to a temporary directory; then the device and the tower.
fn open(args: &Args) -> Result<Opened, String> {
    let (path, sha256, temp) = match &args.mmproj {
        Some(path) => {
            let sha256 =
                gguf::digest::sha256_file(path).map_err(|e| format!("{}: {e}", path.display()))?;
            (path.clone(), sha256, None)
        }
        None => {
            let dir = TempDir(
                std::env::temp_dir().join(format!("bloomery-{NAME}-{}", std::process::id())),
            );
            let path = dir.0.join("mmproj-fixture-bf16.gguf");
            let seed = vision::arch::qwen3vl::fixture::DEFAULT_SEED;
            let written = vision::arch::qwen3vl::fixture::write(&path, seed, &mut |_, _| {})
                .map_err(|e| e.to_string())?;
            (path, written.sha256, Some(dir))
        }
    };
    if sha256 != fx::MMPROJ_BF16_SHA256 {
        return Err(format!(
            "{}: sha256 {sha256}; the fixture tier's sets were dumped with the projector of sha256 {} (name it with --mmproj, or name none and the gate writes the synthetic one)",
            path.display(),
            fx::MMPROJ_BF16_SHA256
        ));
    }
    let written = temp.is_some();
    let device = MetalDevice::open(&HOST).map_err(|e| e.to_string())?;
    if let Ok(info) = device.info() {
        println!("device: {}", info.name);
    }
    println!(
        "projector: {} (sha256 {sha256}, the fixture tier's pin{})",
        path.display(),
        if written {
            "; the synthetic one, written to a temporary directory for this run"
        } else {
            ""
        }
    );
    let file = Gguf::open(&path).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let enc = Encoder::open(&device, &file, TokenLimits::DEFAULT).map_err(|e| e.to_string())?;
    Ok(Opened {
        device,
        enc,
        file,
        sha256,
        load_secs: t.elapsed().as_secs_f64(),
        _temp: temp,
    })
}

fn clause(name: &str, run: &mut Opened, args: &Args) -> Clause {
    let hp = run.enc.hparams().clone();
    match name {
        "load" => load(&run.enc, &run.sha256, run.load_secs),
        "refusals" => refusals(&mut run.enc, &run.device, &hp),
        "rules" => {
            let (_, patches) = load_image(&hp, FULL)?;
            let rules = rules::run(
                &mut run.enc,
                &run.device,
                &run.file,
                &hp,
                &patches,
                grid(&patches),
            )?;
            Ok(Verdict::Noted(format!(
                "{rules} rules of block 0 and the merger within their bound, bit for bit where the rule is exact"
            )))
        }
        "structure" => structure(&mut run.enc, &run.device, &hp, &run.file),
        "range" => range(&run.device, args.real.as_deref()),
        "frozen-taps" => {
            let taps = frozen::run(
                &mut run.enc,
                &run.device,
                &hp,
                args.all_images,
                &|hp, name| load_image(hp, name).map(|(_, p)| p),
            )?;
            Ok(Verdict::Noted(format!(
                "{taps} taps of the frozen set within K_TAP x their controls"
            )))
        }
        other => Err(format!("no clause named {other}")),
    }
}

// ------------------------------------------------------------------- files

fn image_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/ref/clefvis/images")
}

/// The set's image `name` and its patches through the seat's own preprocessing at the default
/// token limits.
fn load_image(hp: &Hparams, name: &str) -> Result<(Rgb8, Patches), String> {
    let path = image_dir().join(format!("{name}.png"));
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let image = Rgb8::from_png(&bytes).map_err(|e| e.to_string())?;
    let rule = hp
        .size_rule(TokenLimits::DEFAULT)
        .map_err(|e| e.to_string())?;
    let patches = preprocess(&image, &rule).map_err(|e| e.to_string())?;
    Ok((image, patches))
}

fn grid(patches: &Patches) -> (usize, usize) {
    (patches.n_vit_h, patches.n_vit_w)
}

fn verdict(pass: bool) -> &'static str {
    if pass { "PASS" } else { "FAIL" }
}

/// The f32 rows as their bits, for a bit-identical comparison.
fn bits(rows: &[f32]) -> Vec<u32> {
    rows.iter().map(|x| x.to_bits()).collect()
}

// ------------------------------------------------------------------- load

fn load(enc: &Encoder, sha256: &str, secs: f64) -> Clause {
    let hp = enc.hparams();
    let loss = enc.loss();
    println!(
        "load: {} blocks, dim {}, heads {}, ff {}, out {}, patch {}, merge {}, eps {}; sha256 {sha256}; load_secs={secs:.3}",
        hp.n_layer, hp.dim, hp.n_head, hp.ff, hp.out_dim, hp.patch, hp.merge, hp.eps
    );
    println!(
        "narrowing: {} values, {} not exact ({} flushed to zero, {} in the subnormal range); rms loss {:.3e}, with the subnormals flushed {:.3e} (budget {:.3e})",
        loss.values,
        loss.inexact,
        loss.flushed,
        loss.subnormal,
        loss.ratio(),
        loss.ratio_if_flushed(),
        vision::narrow::BUDGET
    );
    let facts = (
        hp.n_layer, hp.dim, hp.n_head, hp.ff, hp.patch, hp.merge, hp.out_dim,
    ) == (27, 1152, 16, 4304, 16, 2, 2048)
        && hp.eps == 1e-6;
    println!(
        "hparams: the fixture tier's file (27 blocks, 1152 wide, 16 heads, ff 4304, out 2048): {}",
        verdict(facts)
    );
    let bytes = enc.weight_bytes() == weight_bytes_of(hp)
        && enc.weight_bytes() == WEIGHT_BYTES
        && enc.scratch_bytes() == scratch_bytes_of(hp, TokenLimits::DEFAULT.max())
        && enc.scratch_bytes() == SCRATCH_BYTES;
    println!(
        "bytes: weights {} (want {WEIGHT_BYTES}; the module's figure {}), activations {} (want {SCRATCH_BYTES}; the module's figure {}): {}",
        enc.weight_bytes(),
        weight_bytes_of(hp),
        enc.scratch_bytes(),
        scratch_bytes_of(hp, TokenLimits::DEFAULT.max()),
        verdict(bytes)
    );
    let launches = Encoder::launches(hp.n_layer);
    let launches_ok = launches == 360;
    println!(
        "launches: {launches} an image at {} blocks (want 360): {}",
        hp.n_layer,
        verdict(launches_ok)
    );
    let narrowed_ok = loss.values == NARROWED_VALUES;
    println!(
        "narrowed values: {} (want {NARROWED_VALUES}): {}",
        loss.values,
        verdict(narrowed_ok)
    );
    let budget_ok = narrowing_within_budget(&loss);
    println!("narrowing loss within the budget: {}", verdict(budget_ok));
    if facts && bytes && launches_ok && narrowed_ok && budget_ok {
        Ok(Verdict::Noted(format!(
            "{} B of weights, {} B of activations, {launches} launches, {} values narrowed",
            enc.weight_bytes(),
            enc.scratch_bytes(),
            loss.values
        )))
    } else {
        Err("the load's figures differ (the lines above)".to_string())
    }
}

/// The load clause's budget line: the figure the load holds each matrix to,
/// [`vision::narrow::Loss::ratio`] (the loss as narrowed, PIN 2026-12-05 in `vision::narrow`). The
/// whole file's ratio is at most its worst matrix's, so a file the load accepts passes; the
/// subnormals-flushed figure is printed beside it and not held to the budget.
fn narrowing_within_budget(loss: &vision::narrow::Loss) -> bool {
    loss.ratio().is_finite() && loss.ratio() <= vision::narrow::BUDGET
}

// ------------------------------------------------------------------- refusals

/// A refused encode: its text shows the needle, and it returned no rows.
fn refused(
    what: &str,
    result: Result<bloomery_metal::vision::Encoded<'_>, TowerError>,
    needle: &str,
) -> bool {
    match result {
        Err(e) => {
            let text = e.to_string();
            let hit = text.contains(needle);
            println!("refusal {what}: {text}  {}", verdict(hit));
            hit
        }
        Ok(_) => {
            println!("refusal {what}: NOT REFUSED  FAIL");
            false
        }
    }
}

fn refusals(enc: &mut Encoder, device: &MetalDevice, hp: &Hparams) -> Clause {
    let (_, patches) = load_image(hp, FULL)?;
    let clean = bits(
        enc.encode(device, &patches)
            .map_err(|e| e.to_string())?
            .rows(),
    );
    let mut ok = true;
    // A patch tensor of another length, or too short.
    let mut other = patches.clone();
    other.patch_len = patches.patch_len / 2;
    ok &= refused(
        "patch length",
        enc.encode(device, &other),
        "the tower takes 1536 per patch",
    );
    let mut short = patches.clone();
    short.bf16.truncate(10);
    ok &= refused(
        "short patches",
        enc.encode(device, &short),
        "the tower takes 1536 per patch",
    );
    // A grid of half merge groups.
    let half = Patches {
        plan: patches.plan,
        n_vit_h: 3,
        n_vit_w: 4,
        patch_len: patches.patch_len,
        bf16: vec![0; 12 * patches.patch_len],
    };
    ok &= refused(
        "half merge groups",
        enc.encode(device, &half),
        "is not whole 2x2 merge groups",
    );
    // An image past the token limit: 16,524 patches is 4,131 tokens, a whole merge grid.
    let (too_h, too_w) = (162usize, 102usize);
    let too_big = Patches {
        plan: patches.plan,
        n_vit_h: too_h,
        n_vit_w: too_w,
        patch_len: patches.patch_len,
        bf16: vec![0; too_h * too_w * patches.patch_len],
    };
    ok &= refused(
        "past the token limit",
        enc.encode(device, &too_big),
        "does not fit the tower's buffers, sized for 4096 tokens",
    );
    // A forced step of another length, and one that is not finite.
    let short_vit = vec![0f32; 7];
    ok &= refused(
        "forced step, another length",
        enc.forced_tail(device, grid(&patches), &short_vit),
        "7 values for 784 rows of 1152",
    );
    let mut nan = vec![0f32; 784 * 1152];
    nan[3] = f32::NAN;
    ok &= refused(
        "forced step, not finite",
        enc.forced_tail(device, grid(&patches), &nan),
        "value 3 is NaN",
    );
    // A finite value the half rounds to an infinity (65520 and past).
    let mut big = vec![0f32; 784 * 1152];
    big[5] = 7e4;
    ok &= refused(
        "forced step, past the half range",
        enc.forced_tail(device, grid(&patches), &big),
        "value 5 is 7e4",
    );
    // Every refusal encoded nothing: the rows are the clean encode's.
    let after = bits(
        enc.encode(device, &patches)
            .map_err(|e| e.to_string())?
            .rows(),
    );
    let untouched = after == clean;
    println!(
        "the refusals encoded nothing (the next encode is the clean one): {}",
        verdict(untouched)
    );
    ok &= untouched;
    // A patch value that is not finite, and one past the half range: the checked cast raises
    // the fault word, the encode fails by name, the tower stays poisoned until reset, and the
    // rows after a reset are the clean encode's.
    let one = |value: u16| Patches {
        plan: patches.plan,
        n_vit_h: patches.n_vit_h,
        n_vit_w: patches.n_vit_w,
        patch_len: patches.patch_len,
        bf16: {
            let mut bf16 = patches.bf16.clone();
            bf16[5] = value;
            bf16
        },
    };
    // 1e10 in bf16: 0x5015.
    for (what, value) in [
        ("a patch value that is not finite", 0x7fc0u16),
        ("a patch value past the half range", 0x5015),
    ] {
        let text = match enc.encode(device, &one(value)) {
            Err(TowerError::Fault(fault)) => {
                let text = fault.to_string();
                println!("fault {what}: raised {text}");
                text
            }
            Err(e) => {
                println!("fault {what}: refused without a fault: {e}  FAIL");
                ok = false;
                continue;
            }
            Ok(_) => {
                println!("fault {what}: NOT RAISED  FAIL");
                ok = false;
                continue;
            }
        };
        let raised = text.contains(&format!("{}", bloomery_metal::vision::LAYER_TOWER));
        println!(
            "fault {what}: raised in the tower's layer {}: {}",
            bloomery_metal::vision::LAYER_TOWER,
            verdict(raised)
        );
        ok &= raised;
        // Poisoned: the next encode of the clean image fails on the sticky word.
        match enc.encode(device, &patches) {
            Err(TowerError::Fault(_)) => println!(
                "poisoned until reset: the clean image's encode fails on the raised word  PASS"
            ),
            Err(e) => {
                println!("poisoned until reset: refused otherwise: {e}  FAIL");
                ok = false;
            }
            Ok(_) => {
                println!("poisoned until reset: the clean image encoded  FAIL");
                ok = false;
            }
        }
        enc.reset(device).map_err(|e| e.to_string())?;
        let whole = bits(
            enc.encode(device, &patches)
                .map_err(|e| e.to_string())?
                .rows(),
        );
        let same = whole == clean;
        println!(
            "after reset the clean image gives its clean rows: {}",
            verdict(same)
        );
        ok &= same;
    }
    if ok {
        Ok(Verdict::Noted(
            "8 refusals by name, 2 faults raised in the tower's layer, whole after reset"
                .to_string(),
        ))
    } else {
        Err(
            "a refusal, a fault or the reset is not as the clause says (the lines above)"
                .to_string(),
        )
    }
}

// ------------------------------------------------------------------- structure

fn structure(enc: &mut Encoder, device: &MetalDevice, hp: &Hparams, file: &Gguf) -> Clause {
    let (image, patches) = load_image(hp, FULL)?;
    let (n_h, n_w) = grid(&patches);
    let plan = (n_h, n_w, image.width, image.height) == (28, 28, 448, 448);
    println!(
        "image {FULL}: {}x{}, {}x{} patches, {} tokens (want 448x448, 28x28, 196): {}",
        image.width,
        image.height,
        n_h,
        n_w,
        n_h * n_w / 4,
        verdict(plan)
    );
    let want = Encoder::launches(hp.n_layer);
    // A tapped encode runs in more than one buffer; its rows are the plain encode's.
    let mut sink = Collect::new(["vit"].into_iter().map(str::to_string).collect(), true);
    let tapped = enc
        .encode_tapped(device, &patches, &mut sink)
        .map_err(|e| e.to_string())?;
    let (tapped_rows, tapped_buffers) = (bits(tapped.rows()), tapped.buffers());
    drop(tapped);
    let first = enc.encode(device, &patches).map_err(|e| e.to_string())?;
    let (rows_a, dispatches, buffers, gpu) = (
        bits(first.rows()),
        first.dispatches(),
        first.buffers(),
        first.gpu_seconds().map_err(|e| e.to_string())?,
    );
    drop(first);
    let second = bits(
        enc.encode(device, &patches)
            .map_err(|e| e.to_string())?
            .rows(),
    );
    let twice = rows_a == second && rows_a == tapped_rows;
    let launches = dispatches == want;
    let one_buffer = buffers == 1 && gpu.is_some() && tapped_buffers > 1;
    println!(
        "image {FULL}: eager twice bit-identical and equal to the tapped run: {}; launches {dispatches} (want {want}): {}; one command buffer with the GPU interval read, {tapped_buffers} with a tap taken: {}",
        verdict(twice),
        verdict(launches),
        verdict(one_buffer)
    );
    // An encode does not depend on the larger image encoded before it in the reused buffers.
    let (_, large) = load_image(hp, LARGER)?;
    let big = enc.encode(device, &large).map_err(|e| e.to_string())?;
    let (big_tokens, big_len, big_finite) = (
        big.tokens(),
        big.rows().len(),
        big.rows().iter().all(|v| v.is_finite()),
    );
    drop(big);
    let again = bits(
        enc.encode(device, &patches)
            .map_err(|e| e.to_string())?
            .rows(),
    );
    let reuse = again == rows_a && big_tokens == 768 && big_len == 768 * hp.out_dim && big_finite;
    println!(
        "reuse {FULL} after {LARGER} (768 tokens, {} rows of {}): bit-identical to its first encode: {}",
        big_tokens,
        hp.out_dim,
        verdict(reuse)
    );
    // The position rows of a grid the table's size are the table itself, in merge order.
    let square = Rgb8::filled(POS_SIDE * 16, POS_SIDE * 16, [90, 120, 200]);
    let rule = hp
        .size_rule(TokenLimits::DEFAULT)
        .map_err(|e| e.to_string())?;
    let table_patches = preprocess(&square, &rule).map_err(|e| e.to_string())?;
    let mut sink = Collect::new(["pos"].into_iter().map(str::to_string).collect(), true);
    enc.encode_tapped(device, &table_patches, &mut sink)
        .map_err(|e| e.to_string())?;
    let pos = sink.widened("pos")?;
    let table = rules::f32s(file, &vision::arch::qwen3vl::names::position_embd())?;
    let mut want_pos = Vec::with_capacity(POS_SIDE * POS_SIDE * hp.dim);
    for (y, x) in vision::arch::qwen3vl::tables::merge_order(POS_SIDE, POS_SIDE, MERGE) {
        want_pos.extend_from_slice(&table[(y * POS_SIDE + x) * hp.dim..][..hp.dim]);
    }
    let identity = grid(&table_patches) == (POS_SIDE, POS_SIDE) && bits(&pos) == bits(&want_pos);
    println!(
        "positions of a {POS_SIDE}x{POS_SIDE} grid: the table's rows in merge order, bit for bit ({} values): {}",
        want_pos.len(),
        verdict(identity)
    );
    if plan && twice && launches && one_buffer && reuse && identity {
        Ok(Verdict::Noted(format!(
            "{dispatches} launches, one buffer untapped, {tapped_buffers} with a tap"
        )))
    } else {
        Err("a structure line failed (the lines above)".to_string())
    }
}

// ------------------------------------------------------------------- range

fn range(device: &MetalDevice, real: Option<&Path>) -> Clause {
    let Some(real) = real else {
        return Ok(Verdict::Skip(
            "no real projector named (--real PATH)".to_string(),
        ));
    };
    let sha256 = gguf::digest::sha256_file(real).map_err(|e| format!("{}: {e}", real.display()))?;
    let file = Gguf::open(real).map_err(|e| e.to_string())?;
    let t = Instant::now();
    let mut enc = Encoder::open(device, &file, TokenLimits::DEFAULT).map_err(|e| e.to_string())?;
    let hp = enc.hparams().clone();
    let loss = enc.loss();
    println!(
        "real projector: {} (sha256 {sha256}); {} blocks, out {}, weights {} B; narrowed {} values, {} not exact ({} flushed, {} subnormal), rms loss {:.3e} (with the subnormals flushed {:.3e}, budget {:.3e}); load_secs={:.3}",
        real.display(),
        hp.n_layer,
        hp.out_dim,
        enc.weight_bytes(),
        loss.values,
        loss.inexact,
        loss.flushed,
        loss.subnormal,
        loss.ratio(),
        loss.ratio_if_flushed(),
        vision::narrow::BUDGET,
        t.elapsed().as_secs_f64()
    );
    let (image, patches) = load_image(&hp, REAL_IMAGE)?;
    let (n_h, n_w) = grid(&patches);
    println!(
        "image {REAL_IMAGE}: {}x{}, {}x{} patches, {} tokens",
        image.width,
        image.height,
        n_h,
        n_w,
        n_h * n_w / 4
    );
    // Every binary16 operand of the chain, taken as the device holds it (BLOCK_OPERANDS and
    // MERGER_OPERANDS): a NaN anywhere refuses the clause, as an infinity or a magnitude at the
    // limit does, and so does a tap the chain did not take.
    let mut want = HashSet::new();
    for b in 0..hp.n_layer {
        for op in BLOCK_OPERANDS {
            want.insert(format!("blk{b}.{op}"));
        }
    }
    want.extend(MERGER_OPERANDS.map(str::to_string));
    let mut maxima = Maxima::new(want);
    let out = enc
        .encode_tapped(device, &patches, &mut maxima)
        .map_err(|e| e.to_string())?;
    let (rows_finite, sum) = out.rows().iter().fold((true, 0f64), |(ok, s), &v| {
        (ok && v.is_finite(), s + f64::from(v.abs()))
    });
    drop(out);
    let m = |name: &str| maxima.max.get(name).copied().unwrap_or(f32::NAN);
    let mut ok = rows_finite;
    let mut worst = 0f32;
    let mut worst_block = 0;
    for b in 0..hp.n_layer {
        let parts: Vec<f32> = BLOCK_OPERANDS
            .iter()
            .map(|op| m(&format!("blk{b}.{op}")))
            .collect();
        let block = parts.iter().copied().fold(0.0f32, peak);
        if !worst.is_nan() && (block.is_nan() || block > worst) {
            worst = block;
            worst_block = b;
        }
        ok &= parts.iter().all(|v| v.is_finite());
        let shown: Vec<String> = BLOCK_OPERANDS
            .iter()
            .zip(&parts)
            .map(|(op, v)| format!("{op} {v:.4e}"))
            .collect();
        println!(
            "range blk{b:<2} {}  block max {block:.4e}  {}",
            shown.join("  "),
            verdict(block < RANGE_LIMIT)
        );
    }
    let merger: Vec<f32> = MERGER_OPERANDS.iter().map(|op| m(op)).collect();
    let merger_max = merger.iter().copied().fold(0.0f32, peak);
    ok &= merger.iter().all(|v| v.is_finite());
    let shown: Vec<String> = MERGER_OPERANDS
        .iter()
        .zip(&merger)
        .map(|(op, v)| format!("{op} {v:.4e}"))
        .collect();
    println!(
        "range merger   {}  {}",
        shown.join("  "),
        verdict(merger_max < RANGE_LIMIT)
    );
    let under = worst < RANGE_LIMIT && merger_max < RANGE_LIMIT;
    println!(
        "range: the largest binary16 operand {worst:.4e} (block {worst_block}), the merger's {merger_max:.4e}, under {RANGE_LIMIT}: {}; rows finite: {}; sum_abs_rows {sum:.6}",
        verdict(under),
        verdict(rows_finite)
    );
    ok &= under;
    if ok {
        Ok(Verdict::Noted(format!(
            "every binary16 operand under {RANGE_LIMIT}, the largest {worst:.4e} in block {worst_block}"
        )))
    } else {
        Err("a binary16 operand reached the range limit, or the rows are not finite (the lines above)".to_string())
    }
}

#[cfg(test)]
mod tests {
    use vision::narrow::{bf16_matrix, within_budget};

    use super::narrowing_within_budget;

    /// The bf16 bits of `2^-e`, exact in bf16.
    fn tiny(e: i32) -> u16 {
        u16::try_from(2f32.powi(-e).to_bits() >> 16).expect("the top half of an f32")
    }

    /// The clause reads what the load enforces: a matrix of exact binary16 subnormals is accepted
    /// by the load (this backend keeps subnormals; the loss as narrowed is 0) and so by the
    /// clause, though a device that flushed them would lose all of it; one of values the
    /// narrowing flushes is refused by the load and by the clause.
    #[test]
    fn the_load_clause_reads_the_figure_the_load_enforces() {
        let (_, kept) = bf16_matrix("kept", &[tiny(20); 1000]).unwrap();
        within_budget("kept", &kept).unwrap();
        assert!(narrowing_within_budget(&kept), "the load accepts it");
        let (_, lost) = bf16_matrix("lost", &[tiny(26); 1000]).unwrap();
        assert!(within_budget("lost", &lost).is_err());
        assert!(!narrowing_within_budget(&lost), "the load refuses it");
    }
}
