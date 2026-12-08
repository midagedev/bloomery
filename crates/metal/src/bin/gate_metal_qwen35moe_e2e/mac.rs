//! The e2e gate's clauses (macOS only).
//!
//! The session (`bloomery_metal::arch::qwen3moe::session`) opens the row's
//! model, and every clause starts from its reset. The gate runs over a row
//! (`--row`, `row.rs`): the qwen35moe MLX split by default (`<family>-mlxsplit`
//! under the fixture root), the qwen3moe split, the qwen38d split (a dense FFN
//! in every layer), or the lfm3 checkpoint folder (`lfm3-mlx` under the fixture
//! root: a short conv beside the attention layers, a sandwich residual, a
//! dense FFN, a tied head; no `prepare` map reads it, so the folder is the
//! model). A clause reads the file's numbers from the session's geometry and
//! layers; a row names the clauses whose contract its file's architecture
//! lacks (a delta layer's recurrent state, a router's picks), and the gate
//! prints each as that clause's SKIP line with its reason. The kernel mutants
//! (`--mutant`, `--mutants-all`) run on the rows that name a table of them: the
//! default row's, the dense row's and LFM3's.
//!
//! The clauses that compared this session to ik's GGUF sets are gone, and so
//! is the `--nodes` walk of those sets.
//! PIN(2026-10-28): removed, user decision, Metal verifies MLX only; the GGUF path runs unverified
//!
//! - `d_count`: host-fed, then in chain steps, every step of a depth within
//!   one segment of keys encodes the groups and dispatches
//!   `count::token_count` gives (one barrier between groups), which a row that
//!   derives its count on paper holds to that number first, and waits once;
//!   the device's allocated size is the same before and after those steps
//!   (the step allocates nothing on the device), and the host's allocation
//!   calls, read as a difference around the step (each run's first step,
//!   which may warm the driver's paths, aside), are none in every steady
//!   step. The chain's last call, at the cache's last row, commits nothing
//!   ahead. It prints the step's wall per token in both modes.
//! - `e_token_id`: an id past the vocabulary raises the token-id site at
//!   layer 0 and poisons the session; the next step is refused by name; the
//!   reset clears it and a step runs again. The same in chain steps, where
//!   the token ahead embeds the faulted token's pick: the fault is the
//!   faulted token's, its position does not move, and after the reset chain
//!   steps run clean past the dropped token's position.
//! - `b_chain`, `c_resume`: the run-ahead clauses (`chain.rs`).
//! - `p_profile`: the profile step (`Session::step_profile`) against the
//!   step it instruments, within `SEGMENT_KEYS` keys and past it: the picks
//!   and last logits equal bit for bit over the same ids, one sample a
//!   group covering every group the count counts, and the groups' weight
//!   bytes equal to the file's own tensors walked under the plan's names.
//! - `m_mlx`: the row's MLX model (a split `<family>-mlxsplit` under the
//!   fixture root, every typed site MLX_A4, its routers MLX_A8, or the folder)
//!   opens through the session — the reader admitting its sites through
//!   Metal's site lists — and `generate` over `Plain` emits the session's own
//!   host-fed picks (`mlx.rs`).
//! - `m_logits`: the row's logit rows at each of the committed dump's ids,
//!   teacher-forced one id a step, against the dump of the row's folder, each
//!   held to the row's band and, where the pin names its argmax, the
//!   session's pick equal to it; the verdict names each step's distance and
//!   the worst (`mlx.rs`).
//! - `m_logits_deep`: the same over the row's deep pin, a long id walk fed one id
//!   a step with the dump's rows kept at the steps it names, each held to the
//!   row's deep band; a row with no deep pin prints SKIP (`mlx.rs`).
//! - `m_mlx_folder`: the row's MLX checkpoint folder (`<family>-mlx` under the
//!   fixture root), opened as it is with no `prepare`, tells what the split made
//!   of it (`<family>-mlxsplit`) tells: the plan's lines, the first host-fed
//!   ids and the first step's logits row, bit for bit.
//!
//! - `q_short`, `q_state`, `q_chunk`, `q_free`, `q_fault`, `q_layers`,
//!   `q_mark`, `q_mark_cut`, `q_marked`: the batched prompt pass (`pass.rs`): a prompt of at
//!   most a step's window is the step path; one pass against the stepped ids
//!   leaves layer 0's state and ring within a derived band; the pass size moves
//!   no bit; the greedy tokens teacher-forced through both; an id past the vocabulary in a pass raises the
//!   token-id site and poisons; a pass is one command buffer a layer and leaves
//!   the profiled pass's bits; a pass's copies at rows inside it move none of its
//!   bits and are its state there, and a prompt cut back to a mark inside its
//!   pass continues the same every time, within the teacher-forced band; a
//!   prompt call with a mark inside it is a pass that leaves the unmarked
//!   call's bits, on a file with a recurrent store or without one.
//! - `q_tensor`: `q_free` with the pass's GEMMs forced onto the tensor-op
//!   kernels, on any device that builds them (`pass.rs`).
//!
//! - `r_resident`: the session's kernel buffers are held in one residency set
//!   (`resident.rs`): the set holds every byte the open and the first pass
//!   allocated, and a submit after an idle gap renews its request once.
//!
//! - `v_forced`, `v_count`, `v_segments`, `v_lookup`, `v_mtp`, `v_mtp_serve`, `v_mtp_point`, `v_lookup_serve`, `v_restore_serve`, `v_restore_to_plain`, `v_restore_from_plain`, `v_cut`, `v_refused`: the verify
//!   pass of two rows (`Session::verify_rows`) and the commit that keeps the first rows
//!   of it (`verify.rs`): each row is the bits of the plain step at its position, a
//!   verify is one command buffer and one wait with the groups, dispatches and barriers
//!   the count model gives, a commit moves the position and launches nothing, a lookup
//!   draft behind the width chooser, in both modes, picks the plain run's ids, the MTP
//!   draft (`--mtp SIDECAR`, the qwen38d row) behind the same chooser picks them too with
//!   its proposals held to the layer's own draft step (`mtp.rs`), the server's engine over that
//!   draft (`serve::TargetEngine::drafted`, `v_mtp_serve`) serves the plain run's ids as a fresh
//!   request, from a cut to a checkpoint (the draft rejoins it with the checkpoint's hidden row,
//!   `v_mtp_point` holds that row to the plain steps' and keeps proposing) and after a reset, and over the lookup (`v_lookup_serve`, no sidecar) it
//!   serves them with the same proposals from a cut and after a reset, a cut
//!   after a commit keeps its contract, and what a verify refuses is refused by name. A file the pass does not serve prints each but `v_refused`
//!   as SKIP with the pass's own reason.
//!
//! - `v_slots_turns` (`serve.rs`): two slots that take the session in turns (`serve::SwapEngine`, the
//!   engine of `bloomery-serve-metal --parallel 2`) serve two requests at once over HTTP: both 200,
//!   each with the ids of its alone run, a slot seen parked, `/slots` listing 2, `/props` and
//!   `/metrics` stating the two slots, the switches and the park budget. The `inkling2` and `qwen38`
//!   rows run their own clause lists, which do not hold it yet: `--parallel N` on those seats has no
//!   e2e clause.
//!
//! - `k_cache`: the server over the session keeps a prompt cache (`cache.rs`, the one clause the
//!   `inkling2` row runs too): the sequence of a request is parked, restored for a request that
//!   shares it, written to a cache file and a slot file and read back, and every picked id and
//!   every cache count is the server's own answer, equal to the plain session's, from the three
//!   lanes a gated delta state can stand in and past the checkpoint spacing.
//!
//! - `k_cache_lookup`, `k_cache_mtp`: `k_cache` over a server that drafts, `--cache-ram` beside
//!   `--draft lookup` (any row the verify pass serves) and beside `--draft mtp` (the `--mtp` rows):
//!   the same picks and cache counts, a save, a restore and a save write the same bytes with the
//!   draft's side in them (a drafting server's target rows are the verify pass's, so they are not
//!   held to the plain session's bytes), and a request that restores a sequence is drafted
//!   (`timings.draft_n` above 0, the cold run's counts).
//!
//! - `gated` (a full run of a row `instance::GATED` names, no `--only`, no mutant): not a clause of
//!   the list above but the end of the run. The clauses that skipped or failed are the ones the
//!   row's entry says (`Gated::agrees_with`), so a server's start line, which names what the row
//!   does not check, is the run's own: a clause that does not pass and the start does not name, or
//!   one the start names that passes now, is red. The MTP clauses are left out of both sides where
//!   no `--mtp SIDECAR` was named.
//!
//! `--dump-layers DIR` is a tool: the first host-fed step's residual after
//! each op, read back through the traced step's probe (`layers.rs`).
//! `--ops` is a tool: each op's wall in the traced step,
//! the host-fed and chain step medians beside it (`wall.rs`). `--list` prints the clause names; `--only CLAUSE` runs one;
//! `--mutant NAME` runs the clause that must catch a kernel defect against
//! kernels compiled with it (`mutants.rs`); `--mutants-all` runs each in a
//! child gate and is red when one stays green. A kept mutant, one no staying
//! clause is expected to catch, runs over every clause: `--mutants-all` prints
//! what turned red and `m_logits`' distance, and is red when one turns a clause
//! red (the kept list is stale).
//!
//! Exit 1 when a clause failed, 78 when this machine cannot run the backend,
//! 64 on a bad argument, 0 otherwise.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use bloomery_device::DeviceError;
use bloomery_device::conformance::{Clause, Report, Verdict, why};
use bloomery_device::fault::{Fault, FaultSite};
use bloomery_metal::arch::qwen3moe::count::{LiveKeys, Ticket, token_count};
use bloomery_metal::arch::qwen3moe::session::{Session, SessionError, StepMode};
use bloomery_metal::device::MetalDevice;
use bloomery_metal::instance::Instance;
use bloomery_metal::library::{Library, sources_for};

#[path = "cache.rs"]
mod cache;
#[path = "chain.rs"]
mod chain;
#[path = "flip.rs"]
mod flip;
#[path = "ink2.rs"]
mod ink2;
#[path = "keep.rs"]
mod keep;
#[path = "layers.rs"]
mod layers;
#[path = "mlx.rs"]
mod mlx;
#[path = "../shared/mlx_split.rs"]
mod mlx_split;
#[path = "mtp.rs"]
mod mtp;
#[path = "mutants.rs"]
mod mutants;
#[path = "pass.rs"]
mod pass;
#[path = "profile.rs"]
mod profile;
#[path = "qwen4.rs"]
mod qwen4;
#[path = "resident.rs"]
mod resident;
#[path = "row.rs"]
mod row;
#[path = "serve.rs"]
mod serve;
#[path = "sets.rs"]
mod sets;
#[path = "verify.rs"]
mod verify;
#[path = "wall.rs"]
mod wall;

const GATE: &str = "gate_metal_qwen35moe_e2e";

/// The cache rows a session of this gate holds: one segment of keys, the
/// depths `d_count` pins.
const CTX: usize = bloomery_metal::kernels::SEGMENT_KEYS;

/// The token `d_count`, `e_token_id` and `p_profile` start from: the row's
/// seed, an id the family's model runs from. None reads a reference set.
fn seed() -> u32 {
    row::current().seed
}

/// The chain steps `e_token_id` runs after its reset: past the position of
/// the token ahead the faulted step dropped.
const CHAIN_AFTER_RESET: usize = 3;

/// `--name VALUE`'s value.
pub fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let at = args.iter().position(|a| a == name)?;
    args.get(at + 1).map(String::as_str)
}

/// A session error as a clause's reason.
pub fn says(e: SessionError) -> String {
    e.to_string()
}

/// The weight width a row's MLX folder (the source of its split, where it has one) names in its
/// `config.json`: `quantization.bits`, or `quantization_config`'s where the folder keeps it there. It
/// is the axis the key holds no field for and `instance::GATED`'s `bits` says. `None` where the folder
/// names none.
fn stored_bits(family: &str) -> Option<u8> {
    let folder = mlx_split::folder(family).ok()?;
    let text = std::fs::read_to_string(folder.join("config.json")).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let bits = |key: &str| json.get(key)?.get("bits")?.as_u64();
    u8::try_from(bits("quantization").or_else(|| bits("quantization_config"))?).ok()
}

/// The row's model, the file the session opens: the first shard of its MLX
/// split, or its checkpoint folder where `prepare` made no split of the family.
fn model_path() -> Result<PathBuf, String> {
    let spec = row::current();
    match spec.model {
        row::Model::Split => mlx_split::path(spec.arch),
        row::Model::Folder | row::Model::Family => mlx_split::folder(spec.arch),
        row::Model::File => mlx_split::path(spec.arch),
    }
}

/// Allocation calls the process has made, for `d_count`'s host half: read as
/// a difference around a step, it is the step's own count, whatever the
/// process allocates for its output and errors outside it.
static HOST_ALLOC_CALLS: AtomicU64 = AtomicU64::new(0);

fn counted() {
    HOST_ALLOC_CALLS.fetch_add(1, Relaxed);
}

/// The process's allocator, which counts every allocating call and forwards
/// it to `System` unchanged.
struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        counted();
        // SAFETY: the caller meets `alloc`'s contract for `l`, and `System`
        // receives `l` unchanged.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        counted();
        // SAFETY: the caller meets `alloc_zeroed`'s contract for `l`, and
        // `System` receives `l` unchanged.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        counted();
        // SAFETY: `p` came from this allocator with layout `l` — so from
        // `System`, as every allocating method forwards there — and the
        // caller meets `realloc`'s contract for `new_size`; `System` receives
        // all three unchanged.
        unsafe { System.realloc(p, l, new_size) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from this allocator with layout `l`, so from
        // `System`, as every allocating method forwards there.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// One `d_count` run in `mode` from its reset to the cache's last row: every
/// call's count and its one wait, and no host allocation in a steady call.
/// The walls of the calls, in order.
fn d_run(s: &mut Session, mode: StepMode) -> Result<Vec<Duration>, String> {
    s.reset().map_err(says)?;
    let want = token_count(s.token_layers(), LiveKeys::Within64, Ticket::Folded);
    let (groups, dispatches) = (want.groups as usize, want.dispatches as usize);
    let mut walls: Vec<Duration> = Vec::with_capacity(s.ctx());
    let mut id = seed();
    for call in 0..s.ctx() {
        let pos = s.pos();
        let waits = s.stats().waits;
        let t = Instant::now();
        let calls0 = HOST_ALLOC_CALLS.load(Relaxed);
        let stepped = s.step(id, mode).map_err(says)?;
        let calls = HOST_ALLOC_CALLS.load(Relaxed) - calls0;
        walls.push(t.elapsed());
        let waits = s.stats().waits - waits;
        let c = stepped.count;
        if c.groups != groups || c.dispatches != dispatches || c.barriers + 1 != c.groups {
            return Err(format!(
                "{mode:?} position {pos}: {} groups, {} dispatches, {} barriers encoded; the \
                 count is {groups} groups, {dispatches} dispatches, {} barriers",
                c.groups,
                c.dispatches,
                c.barriers,
                groups - 1
            ));
        }
        if waits != 1 {
            return Err(format!(
                "{mode:?} position {pos}: the step waited {waits} times; a step waits once"
            ));
        }
        // The first step may warm the driver's paths; a later one is steady
        // and must allocate nothing on the host.
        if call > 0 && calls != 0 {
            return Err(format!(
                "{mode:?} position {pos}: {calls} host allocation calls in the step; a steady \
                 step allocates none"
            ));
        }
        id = stepped.id;
    }
    Ok(walls)
}

/// The median and the 90th percentile of `walls`, in ms.
fn spread(mut walls: Vec<Duration>) -> (f64, f64) {
    walls.sort_unstable();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let at = |q: usize| ms(walls[(walls.len() - 1) * q / 100]);
    (at(50), at(90))
}

/// `d`: the token's count at every depth of one segment and one wait a step,
/// host-fed and in chain steps, and no allocation on either side of a steady
/// step.
fn d_count(s: &mut Session, device: &MetalDevice) -> Clause {
    let want = token_count(s.token_layers(), LiveKeys::Within64, Ticket::Folded);
    // The row's own count, derived on paper from the layer list: the count
    // model and the encoder agree below only while both are right.
    if let Some(paper) = row::current().count
        && (want.groups, want.dispatches) != (paper.groups, paper.dispatches)
    {
        return Err(format!(
            "the count model gives {} groups and {} dispatches for the file's layers; the row \
             derives {} and {} on paper",
            want.groups, want.dispatches, paper.groups, paper.dispatches
        ));
    }
    let before = device.allocated_bytes().map_err(why)?;
    let host = d_run(s, StepMode::HostFed)?;
    let stats0 = s.stats();
    let chain = d_run(s, StepMode::Chain)?;
    let stats = chain::moved(s, stats0);
    let after = device.allocated_bytes().map_err(why)?;
    if after != before {
        return Err(format!(
            "the device's allocated bytes moved from {before} to {after} across {} steps: a \
             step allocated",
            2 * s.ctx()
        ));
    }
    let ctx = s.ctx() as u64;
    if stats.last_row != 1 || stats.ahead != ctx - 1 || stats.kept != ctx - 1 {
        return Err(format!(
            "{ctx} chain calls: {} tokens ahead, {} kept, {} at the last row; {} ahead, {} kept \
             and 1 at the last row are expected",
            stats.ahead,
            stats.kept,
            stats.last_row,
            ctx - 1,
            ctx - 1
        ));
    }
    // Steady: the first call, which commits two tokens, and the chain's last,
    // which commits none ahead, aside.
    let (host_mid, host_p90) = spread(host[1..].to_vec());
    let (chain_mid, chain_p90) = spread(chain[1..chain.len() - 1].to_vec());
    println!(
        "d_count: step wall per token, host-fed, {} steady steps: median {host_mid:.3} ms, p90 \
         {host_p90:.3} ms (development-loop number)",
        host.len() - 1
    );
    println!(
        "d_count: step wall per token, chain, {} steady calls: median {chain_mid:.3} ms, p90 \
         {chain_p90:.3} ms (development-loop number)",
        chain.len() - 2
    );
    Ok(Verdict::Noted(format!(
        "{ctx} steps at positions 0..{ctx}, host-fed and in chain steps: {} groups, {} \
         dispatches, {} barriers and one wait each; device allocation unmoved; no host \
         allocation call in a steady step; call {ctx} took the last-row rule",
        want.groups,
        want.dispatches,
        want.groups - 1
    )))
}

/// The fault an id past the vocabulary raises in `mode`, held to the
/// token-id site at layer 0, and the refusal by poison of the step after it.
fn e_fault(s: &mut Session, mode: StepMode) -> Result<Fault, String> {
    s.reset().map_err(says)?;
    let bad = u32::try_from(s.vocab()).map_err(|_| "the vocabulary does not fit u32")?;
    let fault = match s.step(bad, mode) {
        Err(SessionError::Fault(f)) => f,
        Err(e) => {
            return Err(format!(
                "{mode:?} id {bad}: another error than a fault: {e}"
            ));
        }
        Ok(st) => {
            return Err(format!(
                "{mode:?} id {bad} (the vocabulary's size) stepped clean, picking {}",
                st.id
            ));
        }
    };
    let token_bit = 1u32 << (FaultSite::TokenId as u32);
    if fault.layer != 0 || fault.sites & token_bit == 0 {
        return Err(format!(
            "{mode:?} id {bad} raised {fault}; the token-id site at layer 0 is not among them"
        ));
    }
    if s.pos() != 0 {
        return Err(format!(
            "{mode:?}: the faulted step moved the position to {}",
            s.pos()
        ));
    }
    match s.step(seed(), mode) {
        Err(SessionError::Poisoned(f)) if f == fault => Ok(fault),
        Err(e) => Err(format!(
            "{mode:?}: the step after the fault: {e}; a refusal by poison is expected"
        )),
        Ok(_) => Err(format!(
            "{mode:?}: the step after the fault ran on a poisoned session"
        )),
    }
}

/// `e`: an id past the vocabulary raises the token-id site at layer 0, the
/// session refuses the next step by name, and the reset clears it; host-fed,
/// then in chain steps, where the fault is the same and the reset clears
/// what the dropped token ahead raised.
fn e_token_id(s: &mut Session) -> Clause {
    let fault = e_fault(s, StepMode::HostFed)?;
    s.reset().map_err(says)?;
    let st = s
        .step(seed(), StepMode::HostFed)
        .map_err(|e| format!("the step after the reset: {}", says(e)))?;
    if st.id as usize >= s.vocab() {
        return Err(format!("the step after the reset picked {}", st.id));
    }
    let dropped = s.stats().discarded;
    let chained = e_fault(s, StepMode::Chain)?;
    if chained != fault {
        return Err(format!(
            "in chain steps the id raised {chained}; host-fed it raised {fault}"
        ));
    }
    if s.stats().discarded != dropped + 1 {
        return Err("the faulted chain step did not drop its token ahead".to_string());
    }
    s.reset().map_err(says)?;
    let mut id = seed();
    for _ in 0..CHAIN_AFTER_RESET {
        id = s
            .step(id, StepMode::Chain)
            .map_err(|e| format!("a chain step after the reset: {}", says(e)))?
            .id;
        if id as usize >= s.vocab() {
            return Err(format!("a chain step after the reset picked {id}"));
        }
    }
    Ok(Verdict::Noted(format!(
        "id {} raised {fault}, host-fed and in chain steps; the next step refused by poison; \
         after each reset steps ran clean, {CHAIN_AFTER_RESET} of them in chain steps",
        s.vocab()
    )))
}

/// The library the session's kernels come from: the device's, or the
/// source of the file's instance with a mutant's edits in. A tensor-op
/// mutant leaves it the device's: its edits are in the program `q_tensor`
/// forces.
fn library_of(
    device: &MetalDevice,
    instance: &'static Instance,
    mutant: Option<(&mutants::Mutant, mutants::Program)>,
) -> Result<Option<Library>, String> {
    match mutant {
        Some((m, mutants::Program::Main)) => {
            let text = mutants::source_at(instance, m, mutants::Program::Main)?;
            Library::from_source_text(device, &text)
                .map(Some)
                .map_err(why)
        }
        _ => Ok(None),
    }
}

/// The tensor-op program `q_tensor` forces: the shipped one of the file's
/// instance, or a tensor-op mutant's.
fn tensor_text_of(
    instance: &'static Instance,
    mutant: Option<(&mutants::Mutant, mutants::Program)>,
) -> Result<String, String> {
    match mutant {
        Some((m, mutants::Program::Tensor)) => {
            mutants::source_at(instance, m, mutants::Program::Tensor)
        }
        _ => sources_for(instance).map(|(_, tensor)| tensor).map_err(why),
    }
}

pub fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(name) = [
        "--only",
        "--mutant",
        "--row",
        "--dump-layers",
        "--mtp",
        "--model",
    ]
    .into_iter()
    .find(|name| args.last().is_some_and(|last| last == name))
    {
        println!("{GATE}: {name} takes a value");
        return ExitCode::from(64);
    }
    const NAMES: [&str; 37] = [
        "d_count",
        "e_token_id",
        "b_chain",
        "c_resume",
        "p_profile",
        "m_mlx",
        "m_mlx_folder",
        "m_logits",
        "m_logits_deep",
        "q_short",
        "q_state",
        "q_chunk",
        "q_free",
        "q_tensor",
        "q_fault",
        "q_layers",
        "q_mark",
        "q_mark_cut",
        "q_marked",
        "r_resident",
        "v_forced",
        "v_count",
        "v_segments",
        "v_lookup",
        "v_mtp",
        "v_mtp_serve",
        "v_mtp_point",
        "v_lookup_serve",
        "v_cut",
        "v_refused",
        "v_restore_serve",
        "v_restore_to_plain",
        "v_restore_from_plain",
        "v_slots_turns",
        "k_cache",
        "k_cache_lookup",
        "k_cache_mtp",
    ];
    if args.iter().any(|a| a == "--list") {
        for name in NAMES {
            println!("{name}");
        }
        return ExitCode::SUCCESS;
    }
    let row = match flag(&args, "--row") {
        None => &row::QWEN35MOE,
        Some(name) => match row::find(name) {
            Some(r) => r,
            None => {
                let rows: Vec<&str> = row::ROWS.iter().map(|r| r.name).collect();
                println!("{GATE}: no row named {name}; the rows are {rows:?}");
                return ExitCode::from(64);
            }
        },
    };
    row::select(row);
    let wants_mutants = args.iter().any(|a| a == "--mutants-all" || a == "--mutant");
    if wants_mutants && row.mutants == row::Mutants::None {
        let rows: Vec<&str> = row::ROWS
            .iter()
            .filter(|r| r.mutants != row::Mutants::None)
            .map(|r| r.name)
            .collect();
        println!(
            "{GATE}: the kernel mutants edit the program of the rows {rows:?}, not row {}'s",
            row.name
        );
        return ExitCode::from(64);
    }
    if args.iter().any(|a| a == "--mutants-all") {
        return mutants_all(row);
    }
    let mutant = match flag(&args, "--mutant") {
        Some(name) => match mutants::find(row.mutants, name) {
            Some(m) => Some(m),
            None => {
                println!("{GATE}: row {} has no mutant named {name}", row.name);
                return ExitCode::from(64);
            }
        },
        None => None,
    };
    // A kept mutant has no clause that must catch it: every clause runs, or the one `--only` names.
    let only = match mutant {
        Some((m, _)) if !mutants::kept(row.mutants, m.name) => Some(m.clause),
        _ => flag(&args, "--only"),
    };
    // The family's own session and clauses: no clause above runs on it.
    if row.model == row::Model::Family {
        return ink2::run(&args, mutant, only);
    }
    if row.model == row::Model::File {
        return qwen4::run(&args, only);
    }
    if let Some(name) = only
        && !NAMES.contains(&name)
    {
        println!("{GATE}: no clause named {name}");
        return ExitCode::from(64);
    }
    let path = match model_path() {
        Ok(p) => p,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    if args.iter().any(|a| a == "--nodes" || a == "--set") {
        println!(
            "{GATE}: --nodes compared the session to ik's GGUF sets and was removed: Metal verifies MLX only; the GGUF path runs unverified"
        );
        return ExitCode::from(64);
    }
    let ctx = CTX;
    // The library is the instance the file's shape selects.
    let instance = match Session::instance_of(&path, ctx) {
        Ok(instance) => instance,
        Err(e) => {
            println!("clause open: FAIL ({})", says(e));
            return ExitCode::FAILURE;
        }
    };
    // A row `instance::GATED` names holds that shape and that weight width and no other: the server's
    // start says this row checked a file of the shape in `bits`, so the file the row opens must be of both.
    if let Some(held) = bloomery_metal::instance::gated(row.name) {
        if held.key != instance.key {
            println!(
                "clause open: FAIL (row {} holds the gated shape [{}]; the file it opened has [{}])",
                row.name, held.key, instance.key
            );
            return ExitCode::FAILURE;
        }
        let stored = stored_bits(row.arch);
        if stored != Some(held.bits) {
            println!(
                "clause open: FAIL (row {} holds {}-bit weights; the folder's config.json names {:?})",
                row.name, held.bits, stored
            );
            return ExitCode::FAILURE;
        }
    }
    let device = match MetalDevice::open(instance) {
        Ok(device) => device,
        Err(e @ DeviceError::Unsupported { .. }) => {
            println!("clause open: REFUSED ({e})");
            return ExitCode::from(78);
        }
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    let mutated = match library_of(&device, instance, mutant) {
        Ok(lib) => lib,
        Err(e) => {
            println!("{GATE}: the mutant does not build: {e}");
            return ExitCode::from(64);
        }
    };
    let library = mutated.as_ref().unwrap_or_else(|| device.library());
    let tensor_text = match tensor_text_of(instance, mutant) {
        Ok(text) => text,
        Err(e) => {
            println!("{GATE}: the mutant does not build: {e}");
            return ExitCode::from(64);
        }
    };
    if let Some((m, _)) = mutant {
        println!("mutant: {} ({})", m.name, m.why);
    }
    let t = Instant::now();
    let mut session = match Session::open(&device, library, &path, ctx) {
        Ok(s) => s,
        Err(e) => {
            println!("clause open: FAIL ({e})");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "session: {} ({} layers, ctx {ctx}) open in {:.1} s; row {}, instance {}; token {:?}",
        path.display(),
        session.layer_count(),
        t.elapsed().as_secs_f64(),
        row.name,
        instance.name,
        session.token_layers()
    );
    let recurrent_layers = keep::recurrent_layers(&session);
    if (recurrent_layers > 0) != row.recurrent {
        println!(
            "clause open: FAIL (row {} says recurrent = {}; the file has {recurrent_layers} \
             layers with a recurrent store, a delta state or a conv ring)",
            row.name, row.recurrent
        );
        return ExitCode::FAILURE;
    }
    if let Some(dir) = flag(&args, "--dump-layers") {
        if mutant.is_some() {
            println!("{GATE}: --dump-layers reads the unmutated session");
            return ExitCode::from(64);
        }
        return layers::run(&mut session, std::path::Path::new(dir));
    }
    if args.iter().any(|a| a == "--ops") {
        return wall::run(&mut session);
    }
    let sidecar = flag(&args, "--mtp").map(PathBuf::from);
    let mut report = Report::new();
    // Every clause of the run that does not pass, and whether it failed: a full run of a gated row holds
    // `instance::GATED`'s entry to it (the clause `gated`, below).
    let mut not_passing: Vec<(&str, bool)> = Vec::new();
    for name in NAMES {
        if only.is_some_and(|o| o != name) {
            continue;
        }
        // The crash breadcrumb names the clause in flight: the file's last
        // line after a kernel panic is the clause that was running.
        bloomery_metal::stream::breadcrumb_clause(name);
        let result = match row.skip_of(name) {
            Some(why) => Ok(Verdict::Skip(format!("row {}: {why}", row.name))),
            None => match name {
                "d_count" => d_count(&mut session, &device),
                "e_token_id" => e_token_id(&mut session),
                "b_chain" => chain::b_chain(&mut session),
                "c_resume" => chain::c_resume(&mut session),
                "p_profile" => profile::p_profile(&device, library, &path),
                "m_mlx" => mlx::m_mlx(&device, library),
                "m_mlx_folder" => mlx::m_mlx_folder(&device, library),
                "m_logits" => mlx::m_logits(&device, library),
                "m_logits_deep" => mlx::m_logits_deep(&device, library),
                "q_short" => pass::q_short(&device, library, &path),
                "q_state" => pass::q_state(&device, library, &path),
                "q_chunk" => pass::q_chunk(&device, library, &path),
                "q_free" => pass::q_free(&device, library, &path),
                "q_tensor" => pass::q_tensor(&device, library, &tensor_text, &path),
                "q_fault" => pass::q_fault(&device, library, &path),
                "q_layers" => pass::q_layers(&device, library, &path),
                "q_mark" => pass::q_mark(&device, library, &path),
                "q_mark_cut" => pass::q_mark_cut(&device, library, &path),
                "q_marked" => pass::q_marked(&device, library, &path),
                "r_resident" => resident::r_resident(&device, library, &path),
                "v_forced" => verify::v_forced(&mut session),
                "v_count" => verify::v_count(&mut session),
                "v_segments" => verify::v_segments(&device, library, &path),
                "v_lookup" => verify::v_lookup(&device, library, &path),
                "v_mtp" => mtp::v_mtp(&device, library, &path, sidecar.as_deref()),
                "v_mtp_serve" => serve::v_mtp_serve(&device, library, &path, sidecar.as_deref()),
                "v_mtp_point" => serve::v_mtp_point(&device, library, &path, sidecar.as_deref()),
                "v_lookup_serve" => serve::v_lookup_serve(&device, library, &path),
                "v_cut" => verify::v_cut(&device, library, &path),
                "v_refused" => verify::v_refused(&mut session),
                "v_restore_serve" => {
                    serve::v_restore_serve(&device, library, &path, sidecar.as_deref())
                }
                "v_restore_to_plain" => {
                    serve::v_restore_to_plain(&device, library, &path, sidecar.as_deref())
                }
                "v_restore_from_plain" => {
                    serve::v_restore_from_plain(&device, library, &path, sidecar.as_deref())
                }
                "v_slots_turns" => serve::v_slots_turns(&device, library, &path),
                "k_cache" => cache::k_cache_row(&device, library, &path),
                "k_cache_lookup" => cache::k_cache_lookup(&device, library, &path),
                "k_cache_mtp" => cache::k_cache_mtp(&device, library, &path, sidecar.as_deref()),
                other => Err(format!("no clause named {other}")),
            },
        };
        match &result {
            Ok(Verdict::Skip(_)) => not_passing.push((name, false)),
            Err(_) => not_passing.push((name, true)),
            Ok(_) => {}
        }
        report.clause(name, result);
    }
    // The start line says what this row does not check, by clause name: the entry and the run must agree
    // on those names, so a clause that skips or fails and no start says, or a clause a start says that
    // passes now (a restore the row gets back), is this clause's red.
    if mutant.is_none()
        && only.is_none()
        && let Some(held) = bloomery_metal::instance::gated(row.name)
    {
        report.clause(
            "gated",
            held.agrees_with(&not_passing, sidecar.is_some(), row.recurrent)
                .map(Verdict::Noted),
        );
    }
    let scope = match (mutant, only) {
        (Some((m, _)), _) => format!(" (mutant {})", m.name),
        (None, Some(name)) => format!(" (only {name})"),
        (None, None) => String::new(),
    };
    report.finish(&format!("{GATE}{scope}"))
}

/// What a child gate run printed of its clauses.
struct Observed {
    /// Each clause's name and verdict word (`PASS`, `FAIL`, `SKIP`), in order.
    verdicts: Vec<(String, String)>,
    /// The `open` line's text: the session did not open.
    open: Option<String>,
    /// What `m_logits` said, its verdict word and note.
    logits: Option<String>,
}

impl Observed {
    /// The clause lines of a child's stdout.
    fn of(text: &str) -> Self {
        let mut seen = Observed {
            verdicts: Vec::new(),
            open: None,
            logits: None,
        };
        for line in text.lines() {
            let Some((name, said)) = line
                .strip_prefix("clause ")
                .and_then(|rest| rest.split_once(": "))
            else {
                continue;
            };
            if name == "open" {
                seen.open = Some(said.to_string());
                continue;
            }
            if name == "m_logits" {
                seen.logits = Some(said.to_string());
            }
            let word = said.split(' ').next().unwrap_or(said);
            seen.verdicts.push((name.to_string(), word.to_string()));
        }
        seen
    }

    /// The clauses that failed.
    fn red(&self) -> Vec<&str> {
        self.verdicts
            .iter()
            .filter(|(_, word)| word == "FAIL")
            .map(|(name, _)| name.as_str())
            .collect()
    }

    /// `; m_logits <its line>`, or nothing when the child did not run it.
    fn logits_note(&self) -> String {
        match &self.logits {
            Some(said) => format!("; m_logits {said}"),
            None => String::new(),
        }
    }
}

/// `--mutant NAME` in a child run of this gate over `row`.
fn run_child(
    exe: &std::path::Path,
    row: &row::Row,
    name: &str,
) -> Result<std::process::Output, String> {
    Command::new(exe)
        .args(["--row", row.name, "--mutant", name])
        .output()
        .map_err(|e| format!("mutant {name}: the child gate did not start: {e}"))
}

/// Every mutant of `row`'s tables, each in a child run of this gate
/// (`--row`, `--mutant NAME`): its clause must be red and the child's exit
/// code not 0.
/// Each kept mutant runs over every clause and the line says what turned red
/// and `m_logits`' distance; a kept mutant that turns a clause red makes the
/// run fail, since the list is then stale, and so does one whose child
/// observed nothing.
fn mutants_all(row: &row::Row) -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            println!("{GATE} --mutants-all: FAIL (the gate's own path: {e})");
            return ExitCode::FAILURE;
        }
    };
    let mut green = Vec::new();
    let mut count = 0usize;
    for (mutant, _) in mutants::all(row.mutants) {
        count += 1;
        let out = match run_child(&exe, row, mutant.name) {
            Ok(out) => out,
            Err(e) => {
                println!("{e}");
                return ExitCode::FAILURE;
            }
        };
        let text = String::from_utf8_lossy(&out.stdout);
        let red =
            !out.status.success() && text.contains(&format!("clause {}: FAIL", mutant.clause));
        println!(
            "mutant {}: {} on {}{}",
            mutant.name,
            if red { "red" } else { "NOT RED" },
            mutant.clause,
            Observed::of(&text).logits_note()
        );
        if !red {
            green.push(mutant.name);
        }
    }
    let mut stale = Vec::new();
    let mut unseen = Vec::new();
    for mutant in mutants::kept_of(row.mutants) {
        let out = match run_child(&exe, row, mutant.name) {
            Ok(out) => out,
            Err(e) => {
                println!("{e}");
                return ExitCode::FAILURE;
            }
        };
        let seen = Observed::of(&String::from_utf8_lossy(&out.stdout));
        let red = seen.red();
        if seen.open.is_some()
            || seen.verdicts.is_empty()
            || (red.is_empty() && !out.status.success())
        {
            let found = match &seen.open {
                Some(said) => format!("the open line {said:?}"),
                None => "no clause line".to_string(),
            };
            println!(
                "mutant {}: no observation, the child gate ended with {} and {found}",
                mutant.name, out.status
            );
            unseen.push(mutant.name);
        } else if red.is_empty() {
            println!(
                "mutant {}: kept, red on none of {} clauses{}",
                mutant.name,
                seen.verdicts.len(),
                seen.logits_note()
            );
        } else {
            println!(
                "mutant {}: now red on {} (nearest clause {}), the KEPT list is stale{}",
                mutant.name,
                red.join(", "),
                mutant.clause,
                seen.logits_note()
            );
            stale.push(mutant.name);
        }
    }
    if green.is_empty() && stale.is_empty() && unseen.is_empty() {
        println!(
            "{GATE} --mutants-all: PASS (row {}, {count} mutants, each red on its clause; {} \
             kept, no clause turns red on any)",
            row.name,
            mutants::kept_of(row.mutants).len()
        );
        return ExitCode::SUCCESS;
    }
    let mut why = Vec::new();
    if !green.is_empty() {
        why.push(format!("not red: {}", green.join(", ")));
    }
    if !stale.is_empty() {
        why.push(format!(
            "the KEPT list is stale, now red: {}",
            stale.join(", ")
        ));
    }
    if !unseen.is_empty() {
        why.push(format!("no observation: {}", unseen.join(", ")));
    }
    println!("{GATE} --mutants-all: FAIL ({})", why.join("; "));
    ExitCode::FAILURE
}
