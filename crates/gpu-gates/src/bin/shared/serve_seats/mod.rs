//! One server binary's seats: each module is one model the server serves —
//! the flags it takes, the records it prints, its cache and slot rules —
//! behind [`bloomery_gpu_gates::bind::Seat`], with a `run(&args)` a binary
//! calls once. The per-model binaries (`bloomery-serve-ds41`,
//! `bloomery-serve-qwen38`) include their one seat directly; the one-binary
//! server (`bloomery-serve --model WORD`, the words of [`SEATS`]) includes this registry and is one call into
//! the seat the model names.
//!
//! A seat's module is its contract's owner: read it for the flags, the
//! records, the keep rule and the prompt cache. [`glm`] is the GLM-5.3-Flash
//! seat, opened as `generate_glm5next` opens the model; [`qwen3`] the
//! single-card Qwen seat (qwen3moe, qwen35moe), opened as
//! `generate_qwen3moe` opens them; [`mimo2`] the MiMo-V2.6-Flash seat, whose
//! every routed expert sits on the host, opened as `gate_mimo2_e2e` opens it;
//! [`solar2`] the Solar-Open2 seat, one sequence on one card with the routed
//! experts the card does not hold on the host, opened as `gate_solar2_e2e`
//! opens it; [`minimaxm3`] the MiniMax-M3 seat, `--parallel N` sequences on
//! one card served in turn, with the routed experts the card does not hold on
//! the host; [`mistrallarge4`] the Mistral Large 4 seat, `--parallel N` sequences on
//! one card served in turn (an expert tier card beside it on two cards), with the
//! routed experts the card does not hold on the host and an optional Pixtral image
//! input; [`musespark`] the Muse Spark seat, one sequence on one card with the
//! routed experts the card does not hold on the host, whose chat surface is
//! the recipient protocol; [`nemotron`] the Nemotron 3 Nano seat, one
//! sequence on one card, opened as `gate_nemotron_e2e` opens it; [`ergo`] the
//! Amazon Ergo seat, one sequence on one card with the routed experts the card
//! does not hold on the host tier, its prompt the body's batched pass; [`glimmer`] the Muse
//! Glimmer 1.5 seat, one sequence on one card (a GGUF file or the NVFP4 checkpoint folder).
//! [`hybrid`] holds the open, load record and calls of the one-chain seat
//! ([`solar2`], [`flint`], [`kimi_k3`], [`hy4`], [`ernie55`]). [`host_seat`] is the host seat: the file's own host forward with
//! no card (deepseek2 today), served through `serve::TargetEngine`.
//! `drafted` is the
//! seats' shared MTP draft driver and `served` the owner of the DSpark draft
//! the V4.1 and qwen3 seats serve, each one file a seat's per-model binary
//! includes beside the seat. The seats' shared `--ctx` rules are one owner:
//! the context an unset or set `--ctx` serves is `generate::choose_ctx` over
//! `placement::ctx_ask::choose` (the fit), and a set value's bound and the
//! slot count it buys (one slot at the whole context while `--parallel` names
//! none) are `placement::ctx`.
//!
//! The seats' one owner of the engine thread's pin is `pin.rs`: a seat that
//! implements [`Seat`] opens on the `engine` thread `SeatEngine::spawn`
//! starts, the thread its step and pass call the pool from, and pins it first
//! under `BLOOMERY_PIN_MAIN`. Each seat that pins includes that file by path
//! (`#[path = "pin.rs"] mod pin;`) and calls `pin::engine` with the lever's
//! ask: the per-model seat binaries (`bloomery-serve-ds41`,
//! `bloomery-serve-qwen38`) include their seat at the binary's root, where
//! `super` is no sibling of the seats. The test at the end of this file holds
//! every seat to the call.

#[cfg(feature = "deepseek41")]
mod drafted;
// The seats' one owner of the draft a seat serves besides the MTP one: the
// DSpark draft, its slot rule and the draft word (`served::ServedDraft`).
#[cfg(feature = "deepseek41")]
pub mod ds41;
#[cfg(all(feature = "deepseek41", feature = "flint"))]
pub mod flint;
#[cfg(feature = "glm5next")]
pub mod glm;
#[cfg(feature = "deepseek41")]
mod served;
// The recall draft's constructor, which the seats of an eight-row body name
// (`recalled`): a seat of a smaller body does not compile it.
#[cfg(feature = "deepseek41")]
mod recalled;
// The qwen38 seat runs no V4.1 code, but the server surface it sits on —
// `bind` and the `serve` and `sampler` crates — is scoped to `deepseek41`,
// as its per-model binary's doc says.
#[cfg(feature = "deepseek41")]
pub mod qwen38;
// The expert stream's rule the qwen38, minimaxm3, musespark and mistrallarge4 seats run;
// `bloomery-serve-qwen38` declares it beside its seat the same way.
#[cfg(feature = "deepseek41")]
#[path = "../xstream_rule.rs"]
pub mod xstream_rule;

/// The elastic expert tenant's record lines, printed by the Qwen3.8 seat's settle.
#[cfg(feature = "deepseek41")]
#[path = "../elastic.rs"]
pub mod elastic;
// The seats' one owner of a checkpoint folder's open (`minimaxm3_folder`, `qwen38_folder`,
// `qwen3_folder`, `nemotron`).
#[cfg(feature = "deepseek41")]
pub mod folder;
// A Qwen3.8 checkpoint folder, which the qwen38 seat opens; [`header`] reads any folder.
#[cfg(feature = "deepseek41")]
pub mod qwen38_folder;
// A dense Qwen3.5-family checkpoint folder, which the qwen3 seat loads whole on the card.
#[cfg(feature = "deepseek41")]
pub mod qwen3_folder;
// The qwen3 seat sits behind the same server-surface feature.
#[cfg(feature = "deepseek41")]
pub mod qwen3;
// The mimo2 seat sits behind `deepseek41` too: the server surface it binds
// through is scoped to it, and it runs no V4.1 code.
#[cfg(all(feature = "deepseek41", feature = "mimo2"))]
pub mod mimo2;
// The solar2 seat sits behind `deepseek41` for the same reason: the server
// surface it binds through is scoped to it, and it runs no V4.1 code.
#[cfg(all(feature = "deepseek41", feature = "solar2"))]
pub mod solar2;
// The minimaxm3 seat sits behind `deepseek41` for the same reason: the server
// surface it binds through is scoped to it, and it runs no V4.1 code.
#[cfg(all(feature = "deepseek41", feature = "minimaxm3"))]
pub mod minimaxm3;
// A MiniMax-M3 model at a path (a GGUF split or a checkpoint folder), which the minimaxm3 seat and its
// gates open.
#[cfg(all(feature = "deepseek41", feature = "minimaxm3"))]
pub mod minimaxm3_folder;
// The musespark seat sits behind `deepseek41` for the same reason: the server
// surface it binds through is scoped to it, and it runs no V4.1 code. The body
// it serves is in the gpu crate, so it needs no feature of its own.
#[cfg(feature = "deepseek41")]
pub mod musespark;
// The mistrallarge4 seat sits behind `deepseek41` for the same reason: the server surface it binds
// through is scoped to it, and it runs no V4.1 code. Its body is in `bloomery-gpu-mistrallarge4`.
#[cfg(all(feature = "deepseek41", feature = "mistrallarge4"))]
pub mod mistrallarge4;
// The seat of a body that runs one chain on one card, fed in prompt batches
// (`solar2`): its open, its load record, its calls and its think tags.
#[cfg(all(
    feature = "deepseek41",
    any(
        feature = "solar2",
        feature = "flint",
        feature = "kimik3",
        feature = "hy4",
        feature = "ernie55",
        feature = "glmloop",
        feature = "ling33",
        feature = "mistral5"
    )
))]
pub mod hybrid;
// The hybrid seat's in-file MTP draft: one sequence's window behind the object the seat holds.
#[cfg(all(
    feature = "deepseek41",
    any(
        feature = "solar2",
        feature = "flint",
        feature = "kimik3",
        feature = "hy4",
        feature = "ernie55",
        feature = "glmloop",
        feature = "ling33",
        feature = "mistral5"
    )
))]
pub mod hybrid_draft;
// The Kimi K3 seat, on the hybrid seat's owner: one sequence, its prompt stepped one id at a time.
#[cfg(all(feature = "deepseek41", feature = "kimik3"))]
pub mod kimi_k3;
// The GLM-5.4 seat, on the hybrid seat's owner: one sequence, its prompt in units of rows, its prefix
// kept by the rings' reach and at each prompt call's checkpoints.
#[cfg(all(feature = "deepseek41", feature = "glmloop"))]
pub mod glmloop;
// The Ling 3.3 Flash seat, on the hybrid seat's owner: one sequence, its prompt in units of rows, its
// prefix kept at each prompt call's checkpoints.
#[cfg(all(feature = "deepseek41", feature = "ling33"))]
pub mod ling33;
// The DSpark draft of a hybrid seat: the common card draft behind the object the seat holds.
#[cfg(all(feature = "deepseek41", feature = "ling33"))]
pub mod spark_draft;
// The hybrid seats' hooks over a body on the common prompt walk and tier rooms, and over one cut at its
// checkpoints alone.
#[cfg(all(
    feature = "deepseek41",
    any(feature = "glmloop", feature = "hy4", feature = "ling33")
))]
#[cfg_attr(
    not(any(feature = "glmloop", feature = "ling33")),
    allow(dead_code, reason = "Hy4-flash takes the prompt cache's hooks alone")
)]
pub mod prompted;
// The Hy4-flash seat, on the hybrid seat's owner: resident sequences, the prompt in passes of rows where the
// plan holds the pass, its prefix kept at checkpoints.
#[cfg(all(feature = "deepseek41", feature = "hy4"))]
pub mod hy4;
// The ERNIE 5.5 Flash seat, on the hybrid seat's owner: one sequence of a checkpoint folder, its
// prompt the pass's units where the card holds every expert, else stepped.
#[cfg(all(feature = "deepseek41", feature = "ernie55"))]
pub mod ernie55;
// The Mistral 5 seat, on the hybrid seat's owner: one sequence of a checkpoint folder, its prompt
// the pass's units, its prefix kept at each prompt call's checkpoints.
#[cfg(all(feature = "deepseek41", feature = "mistral5"))]
pub mod mistral5;
// The nemotron seat sits behind `deepseek41` for the same reason: the server
// surface it binds through is scoped to it, and it runs no V4.1 code. The
// body it serves is in the gpu crate, so it needs no feature of its own.
#[cfg(feature = "deepseek41")]
pub mod nemotron;
// The inkling2 seat sits behind `deepseek41` for the nemotron seat's reason; its body is in the
// gpu crate and its prompt and keep rules in the app crate.
#[cfg(feature = "deepseek41")]
pub mod inkling2;
// The raon1 seat sits behind `deepseek41` for the nemotron seat's reason; its body is
// in the gpu crate.
#[cfg(feature = "deepseek41")]
pub mod raon1;
// The ergo seat sits behind `deepseek41` for the nemotron seat's reason, and behind `ergo` for
// its body (crates/gpu-ergo): one sequence on one card, its prompt the body's batched pass.
#[cfg(all(feature = "deepseek41", feature = "ergo"))]
pub mod ergo;
// The glimmer seat sits behind `deepseek41` for the same reason, and behind `glimmer` for its body
// (crates/gpu-glimmer): one sequence on one card, a GGUF file or the NVFP4 checkpoint folder, its
// prompt the body's batched pass.
#[cfg(all(feature = "deepseek41", feature = "glimmer"))]
pub mod glimmer;
// The seat side of a plane state (`minimaxm3`, `musespark`): the prompt-cache methods of a seat whose
// body keeps rows of positions alone.
#[cfg(feature = "deepseek41")]
pub mod planes;
// The seats' one owner of a round run as passes (`step_rows_one_pass`).
#[cfg(feature = "deepseek41")]
pub mod rounds;
// The tiered seats' one run (`solar2`, `mimo2`, `minimaxm3`, `musespark`): the flags, the placement, the
// context, the plan and the engine thread behind one owner, each seat giving its family's facts.
#[cfg(feature = "deepseek41")]
pub mod tiered;
// The host seat: the file's own host forward on the CPU, no card in the plan.
// The module is `host_seat`, not `host`: `host` is an identifier the check's
// module-name match reads in many files, so a module of that name is reached
// from every root and `tools/check-records.py` asks for a record group of it.
#[cfg(feature = "deepseek41")]
pub mod host_seat;

// The decide seat: a decision model's backbone on the card, its head on the host.
#[cfg(feature = "clef")]
pub mod decide;

// ---- the generative seats' table ----
//
// `bloomery-serve` reads this table and nothing else about which models it serves: its words, usage lines,
// the seat a file takes, and each seat's `run` and `check`. A model's seat is one `seat!` row beside its
// `pub mod`; the one-binary server's own code names no model.

use bloomery_gpu_gates::{GateError, side_seat};
use gguf::Split;
use model::arch::{Arch, DEEPSEEK4};
use serve::ServeError;

/// A generative seat's `run`: loads the model and serves until the listener or the engine fails.
pub type Run = fn(&[String], &side_seat::Flags) -> Result<ServeError, GateError>;

/// A generative seat's `check` before the fetch: the arguments, whether the levers are read, and whether the
/// model comes from a `--hf` repo. `Ok` carries the two facts of the parse a test of the seats reads
/// ([`Asked`]).
pub type Check = fn(&[String], bool, bool) -> Result<Asked, GateError>;

/// What a seat's checked flags ask of its server: the cache time to live (`--cache-ttl`) its slots would
/// start with ([`bloomery_gpu_gates::bind::HoldsCache::cache_ttl`]) and whether it keeps its cache across a
/// restart (`--no-keep-cache` turns it off, [`bloomery_gpu_gates::bind::HoldsCache::cache_keep`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asked {
    pub ttl: Option<std::time::Duration>,
    pub keep: bool,
}

/// How a seat picks its files.
pub enum Serves {
    /// The file's `general.architecture` is one of these strings: an architecture no `model::arch::Arch`
    /// stands for, or one that the registry has no reader for (the host seat's).
    Names(&'static [&'static str]),
    /// The file's `general.architecture` names one of these variants through [`Arch::from_name`] (the
    /// registry's row of the family).
    Arch(&'static [Arch]),
    /// The seat reads the file's description and takes the file the program it runs serves: the answer waits
    /// for the first shard, and this seat is the one that takes a decision row's backbone file as a
    /// generative model.
    File(fn(&Split) -> bool),
}

impl Serves {
    /// Whether a file of the `general.architecture` `arch` is served; `None` when the answer needs the
    /// first shard `file` and none is given.
    pub fn of(&self, arch: &str, file: Option<&Split>) -> Option<bool> {
        Some(match self {
            Serves::Names(names) => names.contains(&arch),
            Serves::Arch(arches) => matches!(Arch::from_name(arch), Ok(a) if arches.contains(&a)),
            Serves::File(serves) => serves(file?),
        })
    }
}

/// One generative seat: the `--model` word, which files it serves, the lines `--help` prints for it, and
/// its two entry points.
pub struct Seat {
    pub word: &'static str,
    pub serves: Serves,
    /// One line a model the seat serves: the word, what it serves and a working example start.
    pub models: &'static [&'static str],
    pub run: Run,
    pub check: Check,
}

/// A seat's row, the module `$m` supplying `run` and `check`; `source` names a seat whose `check` also
/// asks whether the model comes from a `--hf` repo.
macro_rules! seat {
    ($m:ident, $word:literal, $serves:expr, $models:expr) => {
        Seat {
            word: $word,
            serves: $serves,
            models: &$models,
            run: $m::run,
            check: |args, read, _| {
                $m::check(args, read).map(|c| Asked {
                    ttl: c.cache_ttl(),
                    keep: c.cache_keep(),
                })
            },
        }
    };
    ($m:ident, source, $word:literal, $serves:expr, $models:expr) => {
        Seat {
            word: $word,
            serves: $serves,
            models: &$models,
            run: $m::run,
            check: |args, read, from_repo| {
                $m::check(args, read, from_repo).map(|c| Asked {
                    ttl: c.cache_ttl(),
                    keep: c.cache_keep(),
                })
            },
        }
    };
}

/// Every generative seat. The order is the one a file's seat is looked up in and the refusals list the words
/// in; the host seat is last, since a card seat is preferred for a file both serve.
pub const SEATS: &[Seat] = &[
    seat!(
        ds41,
        source,
        "ds41",
        Serves::Names(&["deepseek41", DEEPSEEK4]),
        [
            "  ds41    DeepSeek-V4.1-Flash          --hf midagedev/DeepSeek-V4.1-Flash-1017-GGUF:bq3km"
        ]
    ),
    seat!(
        qwen38,
        source,
        "qwen38",
        Serves::Names(&["qwen4exp"]),
        ["  qwen38  Qwen3.8-Flash-Next           --hf unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q4_K_XL"]
    ),
    seat!(
        glm,
        source,
        "glm",
        Serves::Arch(&[Arch::Glm5next]),
        ["  glm     GLM-5.3-Flash                --hf unsloth/GLM-5.3-Flash-GGUF:UD-Q4_K_XL"]
    ),
    seat!(
        qwen3,
        source,
        "qwen3",
        Serves::File(|file| bloomery_gpu_gates::qwen_seat::Family::of(file).is_ok()),
        [
            "  qwen3   Qwen3-30B-A3B and Qwen3.6    --hf unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M"
        ]
    ),
    seat!(
        mimo2,
        "mimo2",
        Serves::Names(&["mimo2"]),
        ["  mimo2   MiMo-V2.6-Flash              --hf ggml-org/MiMo-V2.6-Flash-MOPD-GGUF:MXFP4"]
    ),
    seat!(
        solar2,
        "solar2",
        Serves::Arch(&[Arch::SolarOpen2]),
        ["  solar2  Solar-Open2-250B             -m <path>"]
    ),
    seat!(
        minimaxm3,
        "minimaxm3",
        Serves::Arch(&[Arch::MiniMaxM3]),
        ["  minimaxm3 MiniMax-M3-UD-IQ4_XS        -m <path>"]
    ),
    seat!(
        nemotron,
        "nemotron",
        Serves::Arch(&[Arch::NemotronH, Arch::NemotronHMoe]),
        [
            "  nemotron Nemotron 3 Nano             --hf nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF:Q4_K_M",
            "  nemotron Nemotron 3.5 Bolt            -m <path>"
        ]
    ),
    seat!(
        raon1,
        "raon1",
        Serves::Arch(&[Arch::Raon1]),
        ["  raon1   Raon-1-mini                  -m <path>"]
    ),
    seat!(
        inkling2,
        "inkling2",
        Serves::Arch(&[Arch::Inkling2]),
        ["  inkling2 Inkling 2 Mini              -m <path>"]
    ),
    seat!(
        musespark,
        "musespark",
        Serves::Arch(&[Arch::MuseSpark]),
        ["  musespark Muse Spark Open 816B       -m <path>"]
    ),
    seat!(
        flint,
        "flint",
        Serves::Arch(&[Arch::Flint, Arch::ExaoneMoe]),
        ["  flint   Flint                       -m <path>"]
    ),
    seat!(
        kimi_k3,
        "kimik3",
        Serves::Arch(&[Arch::KimiK3]),
        ["  kimik3  Kimi K3 and K3.1             -m <path>"]
    ),
    seat!(
        hy4,
        "hy4",
        Serves::Arch(&[Arch::Hy4]),
        ["  hy4     Hy4-flash                    -m <path>"]
    ),
    seat!(
        ernie55,
        "ernie55",
        Serves::Arch(&[Arch::Ernie55]),
        ["  ernie55 ERNIE 5.5 Flash Preview      -m <folder>"]
    ),
    seat!(
        mistrallarge4,
        "mistrallarge4",
        Serves::Arch(&[Arch::MistralLarge4]),
        ["  mistrallarge4 Mistral Large 4 1T-A52B -m <path>"]
    ),
    // The row with its module: a build without the `mistral5` feature serves no mistral5 seat.
    #[cfg(feature = "mistral5")]
    seat!(
        mistral5,
        "mistral5",
        Serves::Arch(&[Arch::Mistral5]),
        ["  mistral5 Mistral 5 Nano, Flash        -m <folder>"]
    ),
    // The row with its module: a build without the `ergo` feature serves no ergo seat.
    #[cfg(feature = "ergo")]
    seat!(
        ergo,
        "ergo",
        Serves::Arch(&[Arch::Ergo]),
        ["  ergo    Amazon Ergo                  -m <path>"]
    ),
    // The row with its module: a build without the `glmloop` feature serves no glmloop seat.
    #[cfg(feature = "glmloop")]
    seat!(
        glmloop,
        "glmloop",
        Serves::Arch(&[Arch::GlmLoop]),
        ["  glmloop GLM-5.4                      -m <path>"]
    ),
    // The row with its module: a build without the `ling33` feature serves no ling33 seat.
    #[cfg(feature = "ling33")]
    seat!(
        ling33,
        "ling33",
        Serves::Arch(&[Arch::Ling33]),
        ["  ling33  Ling 3.3 Flash               -m <path>"]
    ),
    // The row with its module: a build without the `glimmer` feature serves no glimmer seat.
    #[cfg(feature = "glimmer")]
    seat!(
        glimmer,
        "glimmer",
        Serves::Arch(&[Arch::MuseGlimmer]),
        ["  glimmer Muse Glimmer 1.5             -m <path | folder>"]
    ),
    seat!(
        host_seat,
        "host",
        Serves::Names(&["deepseek2"]),
        [
            "  host    a file on the CPU alone      -m <path>   (no card; -ngl 0 and -dev none ask for it)"
        ]
    ),
];

#[cfg(test)]
mod tests {
    /// The modules that implement [`super::Seat`] and pin no engine thread, each with the fact
    /// that keeps it out. A seat whose steps run on a thread that is no engine thread of its
    /// own (`host_seat`, the server's `serve-engine`; `decide`, its `decide-backbone` worker)
    /// implements no [`super::Seat`] and is not read here.
    const UNPINNED: [(&str, &str); 1] = [(
        "raon1.rs",
        "a whole-card body: its plan keeps nothing on the host tier and no step or pass of the \
         seat calls a pool job (the load's own reads do)",
    )];

    /// Every module of this folder that implements [`super::Seat`] opens on the `engine` thread
    /// `SeatEngine::spawn` starts, the thread its step and pass call the pool from: it pins that
    /// thread through the seats' one owner with the lever's ask as the argument, prints the ask and the
    /// outcome on its `load` record, and calls the pool's own `pin_caller` nowhere, which is the
    /// owner's alone, one call for each `impl Seat` of the file: a seat left out of the pin is
    /// this test's red, not a seat's omission. A seat that is to
    /// pin nothing is a row of [`UNPINNED`] with its why, and a row whose seat pins, or is no
    /// seat, is red too. Mutants: a seat's `pin::engine` call dropped (one of qwen3.rs's two too), or given `true` for the
    /// lever's ask; `pin_caller` called in a seat; a pin word left off a seat's load record.
    #[test]
    fn every_seat_pins_its_engine_thread_through_the_one_owner() {
        let seats =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/shared/serve_seats");
        let asks = ["pin::engine(a.pin_main)", "pin::engine(levers.pin_main())"];
        // The pool's pin call, spelled in two pieces so this file's own text does not hold it.
        let call = ["pin_call", "er("].concat();
        // The load record's two words as a seat writes them: a `Record`'s key, or a word of a
        // line the seat formats itself.
        let words = [
            [r#""pin_main""#, "pin_main={}"],
            [r#""pinned""#, "pinned={}"],
        ];
        let mut bad: Vec<String> = Vec::new();
        let mut pinned = 0;
        let mut seen = UNPINNED.map(|(name, _)| (name, false));
        for entry in std::fs::read_dir(&seats).expect("the seats' folder") {
            let path = entry.expect("a seat file").path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .expect("a seat's name");
            let text = std::fs::read_to_string(&path).expect("a seat's source");
            if text.contains(&call) != (name == "pin.rs") {
                bad.push(format!(
                    "{name}: the pool's pin call is pin.rs's alone (a seat calls pin::engine)"
                ));
            }
            let impls = text
                .lines()
                .filter(|l| l.trim_start().starts_with("impl") && l.contains(" Seat for "))
                .count();
            let seat = impls > 0;
            // One call a Seat impl: a file of two seats (qwen3.rs) with one call dropped is red.
            let called = asks.iter().map(|a| text.matches(a).count()).sum::<usize>();
            let calls = called > 0 && called >= impls;
            if let Some((_, found)) = seen.iter_mut().find(|(n, _)| *n == name) {
                if !seat || calls {
                    bad.push(format!(
                        "{name}: the UNPINNED row no longer holds (implements Seat {seat}, calls \
                         pin::engine {calls}): a row is for a Seat that pins nothing; drop it, or \
                         name the file that replaced the seat"
                    ));
                }
                *found = true;
                continue;
            }
            if !seat {
                continue;
            }
            if !calls {
                bad.push(format!(
                    "{name}: a seat opens on an engine thread and pins it nowhere: call pin::engine \
                     with the lever's ask at the top of its open (serve_seats/pin.rs), or name it in \
                     UNPINNED with why"
                ));
            }
            if !words
                .iter()
                .all(|spellings| spellings.iter().any(|w| text.contains(w)))
            {
                bad.push(format!(
                    "{name}: the seat's load record prints BLOOMERY_PIN_MAIN's ask and whether the \
                     pin took (pin_main, pinned)"
                ));
            }
            pinned += 1;
        }
        for (name, found) in seen {
            if !found {
                bad.push(format!(
                    "UNPINNED names {name}, which is not a file of the seats' folder"
                ));
            }
        }
        if pinned < 11 {
            bad.push(format!(
                "the seats were not found: {pinned} Seat modules read under {}",
                seats.display()
            ));
        }
        assert!(
            bad.is_empty(),
            "a seat that opens on an engine thread pins it through serve_seats/pin.rs:\n{}",
            bad.join("\n")
        );
    }

    /// A seat's usage text, as `--help` returns it.
    fn usage(check: super::Check) -> String {
        match check(&["--help".to_owned()], false, false) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("--help ended a start"),
        }
    }

    /// Every seat's flag path takes each of the five cache flags (`serve::flag::CACHE`): none
    /// answers "unknown argument"; each is honoured or refused by name with the support-table
    /// message; the usage names exactly the flags the seat honours; and a seat that lists
    /// `--output-lang` lists `--output-lang-gloss`. The expectations: `--cache-ram` is honoured by
    /// the seats whose `prompt_cache` cell in `docs/support.tsv` is attached (the table's column,
    /// read through `cache_owns`: a seat that gains or loses a prompt cache changes its cell with
    /// its parser and its usage line, and `tools/support.py check` holds the cell to the code);
    /// `--checkpoint-budget` where the support row attaches
    /// checkpoints; `--kv-floor` never reaches a seat's parser (the launcher takes it), so the
    /// parser's answer is the refusal that names the lever (a K/V floor row) or the owner it
    /// lacks; `--kv-giveback reset` is taken where the support row attaches the give-back and
    /// refused by the owner it lacks elsewhere; `--cache-ttl` is taken on every
    /// seat and reaches the seat's slots as given: `--cache-ttl 60` is the 60 s of
    /// [`serve::SlotConfig::cache_ttl`] (the seat's `check` hands back what its `Listen` is given,
    /// [`bloomery_gpu_gates::bind::HoldsCache::cache_ttl`]), 0 and none are never, the later flag
    /// wins. The budget is the default's figure, `4G` (`seqstate::HOST_BUDGET`): the start fixes it for
    /// the process, and the seat tests of this binary read the default. Mutants: a seat's own loop
    /// without the cache arm (an "unknown argument"), a seat's `--cache-ram` taken by one that
    /// keeps no cache or left by one that does, a usage line left out or left in, a seat whose
    /// `--cache-ttl` is parsed and not handed on (a `check` that reads none, an `Args` that holds
    /// no policy), the TTL's old refusal; a `prompt_cache` cell written missing for a seat that
    /// takes the flag (its usage line lists a flag the seat now refuses), or attached for a seat
    /// whose parser does not take it.
    #[test]
    fn every_seat_takes_or_refuses_each_cache_flag_by_name() {
        use serve::cachepolicy::Has;
        use std::time::Duration;
        let mut bad: Vec<String> = Vec::new();
        let mut ram_seats: Vec<&str> = Vec::new();
        for seat in super::SEATS {
            let word = seat.word;
            let run = |args: &[&str]| {
                let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
                (seat.check)(&args, false, false).map_err(|e| e.to_string())
            };
            if let Err(e) = run(&[]) {
                bad.push(format!("{word}: no flag at all is refused: {e}"));
                continue;
            }
            let help = usage(seat.check);
            let owns = bloomery_gpu_gates::bind::cache_owns(word, false);
            // The table's `prompt_cache` cell for this seat, as the policy reads it when the
            // seat's parser takes the flag.
            let cell = bloomery_gpu_gates::bind::cache_owns(word, true).prompt_cache;
            // A flag the seat refuses: by its name, never as an unknown argument, and the refusal
            // holds `must`, the words that say why.
            let refusal = |flag: &str, value: &str, must: &str| -> Option<String> {
                match run(&[flag, value]) {
                    Ok(_) => Some(format!("{word}: {flag} {value} is taken, want a refusal")),
                    Err(e) if e.contains("unknown argument") => Some(format!(
                        "{word}: {flag} {value} is an unknown argument: {e}"
                    )),
                    Err(e) if !e.starts_with(&format!("{flag}:")) || !e.contains(must) => Some(
                        format!("{word}: {flag} {value}: want {must:?} after the name: {e}"),
                    ),
                    Err(_) => None,
                }
            };
            // --cache-ram: honoured where the seat keeps a prompt cache.
            let ram = run(&["--cache-ram", "64"]);
            if (cell == Has::Yes) != ram.is_ok() {
                bad.push(format!(
                    "{word}: docs/support.tsv says prompt_cache is {cell:?} and the seat's \
                     --cache-ram answers {ram:?}: the cell and the seat's parser disagree"
                ));
            }
            if ram.is_ok() {
                ram_seats.push(word);
            } else {
                bad.extend(refusal(
                    "--cache-ram",
                    "64",
                    &format!("the {word} seat runs no prompt_cache"),
                ));
            }
            // The default-valued flags are no refusal on any seat.
            for (flag, value) in [("--cache-ttl", "0"), ("--kv-giveback", "off")] {
                if let Err(e) = run(&[flag, value]) {
                    bad.push(format!("{word}: {flag} {value} is the default: {e}"));
                }
            }
            // --cache-ttl: taken on every seat, and the seat's slots start with what it says.
            let ttl = |args: &[&str]| {
                let args: Vec<String> = args.iter().map(|a| (*a).to_owned()).collect();
                (seat.check)(&args, false, false).map_err(|e| e.to_string())
            };
            for (args, want) in [
                (&["--cache-ttl", "60"][..], Some(Duration::from_secs(60))),
                (&["--cache-ttl", "5"][..], Some(Duration::from_secs(5))),
                (&["--cache-ttl", "0"][..], None),
                (&[][..], None),
                (
                    &["--cache-ttl", "60", "--cache-ttl", "7"][..],
                    Some(Duration::from_secs(7)),
                ),
            ] {
                match ttl(args).map(|asked| asked.ttl) {
                    Ok(got) if got == want => {}
                    other => bad.push(format!(
                        "{word}: {args:?} reaches the seat's slots as {other:?}, want {want:?}"
                    )),
                }
            }
            // --no-keep-cache: a flag with no value that turns the restart keep off, listed exactly when
            // the usage lists the folder the keep needs; held against the folder by name (never an
            // unknown argument, never a silent no-op), and given to the seat's server as `keep`.
            let folder = help.contains("--slot-save-path");
            if help.contains(serve::flag::NO_KEEP_CACHE) != folder {
                bad.push(format!(
                    "{word}: the usage lists --no-keep-cache exactly when it lists --slot-save-path \
                     ({folder}):\n{help}"
                ));
            }
            // A seat with no folder refuses it as the argument it does not know (the flag's name in the
            // refusal); a seat with the folder holds it against the folder, in the common words.
            match run(&[serve::flag::NO_KEEP_CACHE]) {
                Ok(_) => bad.push(format!(
                    "{word}: --no-keep-cache with no --slot-save-path is taken, want a refusal"
                )),
                Err(e) if folder && !e.starts_with(&serve::flag::no_keep_without_folder()) => {
                    bad.push(format!(
                        "{word}: --no-keep-cache with no --slot-save-path: want the folder's refusal, got {e}"
                    ));
                }
                Err(e) if !e.contains(serve::flag::NO_KEEP_CACHE) => bad.push(format!(
                    "{word}: --no-keep-cache with no --slot-save-path: the refusal does not name the flag: {e}"
                )),
                Err(_) => {}
            }
            if folder {
                let with = |extra: &[&str]| {
                    let mut args = vec!["--slot-save-path", "/slots"];
                    args.extend_from_slice(extra);
                    run(&args).map(|asked| asked.keep)
                };
                if with(&[]) != Ok(true) {
                    bad.push(format!(
                        "{word}: --slot-save-path alone keeps: {:?}",
                        with(&[])
                    ));
                }
                if with(&[serve::flag::NO_KEEP_CACHE]) != Ok(false) {
                    bad.push(format!(
                        "{word}: --slot-save-path with --no-keep-cache keeps nothing: {:?}",
                        with(&[serve::flag::NO_KEEP_CACHE])
                    ));
                }
                // The flag is valueless: the argument after it is the next flag, not its value.
                if with(&[serve::flag::NO_KEEP_CACHE, "--cache-ttl", "5"]) != Ok(false) {
                    bad.push(format!(
                        "{word}: --no-keep-cache then --cache-ttl 5: {:?}",
                        with(&[serve::flag::NO_KEEP_CACHE, "--cache-ttl", "5"])
                    ));
                }
            }
            // --kv-giveback reset: honoured where the support row attaches the give-back.
            let giveback = run(&["--kv-giveback", "reset"]);
            if owns.kv_giveback == Has::Yes {
                if let Err(e) = &giveback {
                    bad.push(format!(
                        "{word}: --kv-giveback reset: the row attaches: {e}"
                    ));
                }
            } else {
                bad.extend(refusal(
                    "--kv-giveback",
                    "reset",
                    &format!("the {word} seat runs no giveback"),
                ));
            }
            // --kv-floor: the launcher's; past it the parser names why.
            if owns.ctx_floor == Has::Yes {
                bad.extend(refusal("--kv-floor", "4096", "BLOOMERY_KV_FLOOR"));
            } else {
                bad.extend(refusal(
                    "--kv-floor",
                    "4096",
                    &format!("the {word} seat runs no ctx_floor"),
                ));
            }
            // --checkpoint-budget: honoured where the support row attaches checkpoints.
            let ckpt = run(&["--checkpoint-budget", "4G"]);
            if owns.checkpoint == Has::Yes {
                if let Err(e) = &ckpt {
                    bad.push(format!(
                        "{word}: --checkpoint-budget 4G: the row attaches: {e}"
                    ));
                }
            } else {
                bad.extend(refusal(
                    "--checkpoint-budget",
                    "4G",
                    &format!("the {word} seat runs no checkpoint"),
                ));
            }
            // The usage names what the seat honours, and only that.
            for (flag, honoured) in [
                ("--cache-ram", ram.is_ok()),
                ("--cache-ttl", true),
                ("--kv-floor", owns.ctx_floor == Has::Yes),
                ("--kv-giveback", giveback.is_ok()),
                ("--checkpoint-budget", ckpt.is_ok()),
            ] {
                if help.contains(flag) != honoured {
                    bad.push(format!(
                        "{word}: the usage lists {flag} exactly when the seat honours it ({honoured}):\n{help}"
                    ));
                }
            }
            if help.contains("--output-lang ") && !help.contains("--output-lang-gloss") {
                bad.push(format!(
                    "{word}: the usage lists --output-lang and not --output-lang-gloss:\n{help}"
                ));
            }
        }
        let mut want: Vec<&str> = super::SEATS
            .iter()
            .map(|s| s.word)
            .filter(|w| bloomery_gpu_gates::bind::cache_owns(w, true).prompt_cache == Has::Yes)
            .collect();
        want.sort_unstable();
        ram_seats.sort_unstable();
        if ram_seats != want {
            bad.push(format!(
                "the seats that take --cache-ram: {ram_seats:?}, want {want:?}"
            ));
        }
        assert!(
            super::SEATS.len() >= 11,
            "the seats were not walked: {}",
            super::SEATS.len()
        );
        assert!(
            bad.is_empty(),
            "the cache flags on the seats:\n{}",
            bad.join("\n")
        );
    }

    /// A seat that binds its own server (`Listen { .. }`: ds41, glm, qwen38, qwen3 and the host seat;
    /// every other seat binds through `SeatFlags::bind`, which gives it from the same policy) gives
    /// the cache time to live from the flags it was checked with (`a.cache_ttl()`), as the walk above
    /// read it, and never a literal; and gives `cache_keep` the same way (`a.cache_keep()`: `--no-keep-cache`).
    /// Mutants: a seat's `cache_ttl` set to `None` or its `cache_keep` to `true`, the line dropped
    /// (the field is required, so a drop is the compiler's).
    #[test]
    fn a_seat_that_binds_its_own_server_gives_the_ttl_its_flags_took() {
        let seats =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/shared/serve_seats");
        let mut own = Vec::new();
        let mut bad: Vec<String> = Vec::new();
        for entry in std::fs::read_dir(&seats).expect("the seats' folder") {
            let path = entry.expect("a seat file").path();
            if path.extension().is_none_or(|e| e != "rs") {
                continue;
            }
            let name = path.file_name().and_then(|n| n.to_str()).expect("a name");
            let text = std::fs::read_to_string(&path).expect("a seat's source");
            if !text.lines().any(|l| l.trim_start().starts_with("Listen {")) {
                continue;
            }
            own.push(name.to_owned());
            let given = text.lines().filter(|l| l.trim() == "cache_ttl,").count();
            let took = text.matches("let cache_ttl = a.cache_ttl();").count();
            let listens = text
                .lines()
                .filter(|l| l.trim_start().starts_with("Listen {"))
                .count();
            let keeps = text.lines().filter(|l| l.trim() == "cache_keep,").count();
            let took_keep = text.matches("let cache_keep = a.cache_keep();").count();
            if keeps != listens || took_keep != listens {
                bad.push(format!(
                    "{name}: {listens} Listen, {keeps} given as `cache_keep,` and {took_keep} read \
                     by `let cache_keep = a.cache_keep();`: each Listen gives whether its flags \
                     keep the cache"
                ));
            }
            if text.contains("cache_keep: true") || text.contains("cache_keep: false") {
                bad.push(format!("{name}: a literal `cache_keep`"));
            }
            if given != listens || took != listens {
                bad.push(format!(
                    "{name}: {listens} Listen, {given} given as `cache_ttl,` and {took} read by \
                     `let cache_ttl = a.cache_ttl();`: each Listen gives what its flags took"
                ));
            }
            if text.contains("cache_ttl: None") {
                bad.push(format!("{name}: a literal `cache_ttl: None`"));
            }
        }
        own.sort_unstable();
        assert_eq!(
            own,
            ["ds41.rs", "glm.rs", "host_seat.rs", "qwen3.rs", "qwen38.rs"],
            "the seats that bind their own server: a new one is held to the same rule"
        );
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// A cache file's context is an identity field compared for equality, but for one seat: the DeepSeek V4.1 engine
    /// opens a state saved at a smaller context (`body::snap::same_owner`), so its seat declares it
    /// (`Identity::with_ctx_growth`) and a server restarted with a larger `--ctx-size` keeps its cache. No other seat
    /// says it: a seat whose engine holds no such check would take a state its slots cannot place. Mutants: the call
    /// dropped from ds41 (a restart at a larger context starts empty), the call added to another seat.
    #[test]
    fn only_the_ds41_seat_says_its_context_may_grow() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = vec![root.join("bind.rs")];
        for dir in [
            root.join("bin"),
            root.join("bin/shared"),
            root.join("bin/shared/serve_seats"),
        ] {
            for entry in std::fs::read_dir(&dir).expect("a source folder") {
                let path = entry.expect("an entry").path();
                if path.extension().is_some_and(|e| e == "rs") {
                    files.push(path);
                }
            }
        }
        // Written in two pieces so this file does not say it itself.
        let needle = [".with_ctx", "_growth()"].concat();
        let mut says: Vec<String> = files
            .iter()
            .filter(|p| {
                std::fs::read_to_string(p)
                    .expect("a source")
                    .lines()
                    .any(|l| l.contains(&needle))
            })
            .map(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .expect("a name")
                    .to_owned()
            })
            .collect();
        says.sort_unstable();
        assert_eq!(
            says,
            ["ds41.rs"],
            "the files that declare a growing context"
        );
    }

    /// The seats with a flag loop of their own and the decide seat, which no `SEATS` row carries
    /// a decision model through, hold the cache flags the same way: the decide seat refuses each
    /// by name (it answers one decision a request and keeps none of them), and the Qwen3 seat
    /// waits with `--checkpoint-budget` for the file's family: the `qwen3moe` family runs no
    /// checkpoint. Mutants: the decide seat's cache arm dropped (an "unknown argument"), the
    /// family check dropped.
    #[test]
    fn the_decide_seat_refuses_the_cache_flags_and_qwen3_holds_the_family() {
        for flag in serve::flag::CACHE {
            let args = [flag.to_owned(), "1".to_owned()];
            let e = super::decide::check(&args, false)
                .map(drop)
                .expect_err(flag)
                .to_string();
            assert!(e.starts_with(&format!("{flag}:")), "{e}");
            assert!(e.contains("the decide seat"), "{e}");
            assert!(!e.contains("unknown argument"), "{e}");
        }
        let policy = |flag, value| {
            let mut p = serve::cachepolicy::CachePolicy::default();
            p.add(flag, value).expect("a value of its grammar");
            p
        };
        let budget = policy("--checkpoint-budget", "1G");
        bloomery_gpu_gates::bind::hold_family("qwen3", "qwen35moe", &budget)
            .expect("qwen35moe attaches checkpoints");
        let e = bloomery_gpu_gates::bind::hold_family("qwen3", "qwen3moe", &budget)
            .expect_err("qwen3moe runs no checkpoint")
            .to_string();
        assert!(
            e.contains("qwen3moe")
                && e.starts_with("--checkpoint-budget:")
                && e.contains("(docs/support.tsv: checkpoint na)"),
            "{e}"
        );
        bloomery_gpu_gates::bind::hold_family("qwen3", "qwen3moe", &policy("--cache-ram", "64"))
            .expect("no budget flag, nothing to hold");
    }

    /// Every `--model` word the server takes, whatever features this build has: the words the rows of
    /// [`super::SEATS`] declare, read from this file's text (a row gated off the build is in the table
    /// and not in the compiled [`super::SEATS`]), and the decide seat's, a module of its own with no row.
    fn declared_seat_words() -> Vec<&'static str> {
        let text = include_str!("mod.rs");
        let (_, table) = text
            .split_once("pub const SEATS: &[Seat] = &[")
            .expect("the seat table");
        let (table, _) = table.split_once("\n];").expect("its end");
        // Each row is `seat!(<module>, [source,] "<word>", ..)`: its first string is its word.
        table
            .split("seat!(")
            .skip(1)
            .map(|row| row.split('"').nth(1).expect("a row's word"))
            .chain([serve::decide::WORD])
            .collect()
    }

    /// The support table's `--model` words and the seat table's are one set: a card row the table
    /// starts with `--model W` is a seat of [`super::SEATS`] or the decide seat (`decide`, a module with no row
    /// of `SEATS`), and every seat starts a row, so a page
    /// built from the table never sends a reader to a word the server does not take, and a seat
    /// never serves a model the table does not name. A row's word need only be declared: a seat behind
    /// a feature (`mistral5`, `ergo`, `glmloop`, `ling33`, `glimmer`) has no row in the compiled table of a build
    /// without it, and the table's row waits for it. `tools/support.py check` holds the same two sets
    /// on the source text (`seat_reds`). Mutants: a row's start word changed, a seat's word changed.
    #[test]
    fn every_seat_word_starts_its_support_rows() {
        use model::placement::support::{Backend, ROWS};
        let words: Vec<&str> = super::SEATS.iter().map(|s| s.word).collect();
        let declared = declared_seat_words();
        let mut bad: Vec<String> = Vec::new();
        for word in &words {
            if !declared.contains(word) {
                bad.push(format!(
                    "the seat {word} is not among the words read from the table's text ({declared:?})"
                ));
            }
        }
        for r in ROWS.iter().filter(|r| r.backend != Backend::Metal) {
            if let Some(word) = r.start.strip_prefix("--model ")
                && !declared.contains(&word)
            {
                bad.push(format!(
                    "{} {}: `{}` starts a seat the server does not have ({declared:?})",
                    r.family(),
                    r.backend.word(),
                    r.start
                ));
            }
        }
        for word in &declared {
            let start = format!("--model {word}");
            if !ROWS
                .iter()
                .any(|r| r.backend != Backend::Metal && r.start == start)
            {
                bad.push(format!(
                    "the seat {word} starts no row of the support table"
                ));
            }
        }
        assert!(
            words.len() >= 11,
            "the seats were not walked: {}",
            words.len()
        );
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
