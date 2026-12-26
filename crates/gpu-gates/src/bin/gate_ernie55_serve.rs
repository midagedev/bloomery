//! `gate_ernie55_serve` — the ERNIE 5.5 Flash seat of `bloomery-serve` against the model it serves,
//! on the ernie5_5 folder of the profile (`BLOOMERY_REF_MODEL`; the fixture cut under the fixture
//! tier): the seat starts, opens the checkpoint folder once and loads it on the placed body,
//! answers one chat request and keeps the prefix a request shares with the slot by the body's own
//! rule.
//!
//!     gate_ernie55_serve --dir <dir>
//!
//! The seat serves its resident sequences in turns on one card (`--parallel N`). Every
//! server is `bloomery-serve --model ernie55 -m <folder> …` beside this binary,
//! `BLOOMERY_REF_MODEL` removed from its environment. Logs per server in `<dir>/<name>/`
//! (`server.err`, the answer).
//!
//! The clauses are the shared ones (`shared/serve_gate.rs`): the seat serves two slots, loads
//! the folder at the context it was asked for (the `load` record names arch `ernie5_5`, one slot,
//! the folder's layers and that context), answers a chat turn, and runs the prefix clause
//! `live_slot_keeps_the_prefix` at its own cut's fact: the body takes a checkpoint of the
//! window rings and the compressor state at each prompt call's start and end
//! (`app::arch::ernie55`'s `Batch::cut`), so a request that extends the last prompt keeps all of
//! it and answers as the same request on an empty slot does ([`serve_gate::Cut::Checkpoint`]; the
//! first reply is long enough to wrap both rings, so a restore that leaves one out answers
//! differently). The reasoning split and the turn end read what the model writes, which the fixture cut does not
//! write; they are the real folder's (`Tag::FileBound`), with the think span and the turn end as
//! the model's vocabulary spells them.
//!
//! - `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`: the shared slot clauses
//!   (`serve_gate::second_slot_is_served`): a switch carries the window rings and the compressor
//!   state with the latent caches. FAIL-first: a swap that leaves the window layers' caches where
//!   they stand is red.
//! - `load_and_listen`, `chat_answers_a_turn`,
//!   `chat_splits_the_reasoning_at_the_models_tags`, `chat_ends_at_the_turn_end`,
//!   `live_slot_keeps_the_prefix`: the shared clauses, see `shared/serve_gate.rs`. FAIL-first: a
//!   seat that opens the folder as another family's (`.mutants/e55seat-wrong-family.patch`) is
//!   refused before its load and `load_and_listen` is red.
//! - `route_levers_are_served`: a server under `BLOOMERY_ROUTE_RESIDENT_BONUS` and
//!   `BLOOMERY_ROUTE_CENSUS` listens, answers, and writes the census of the first request's picks
//!   once a second one starts, at least the prompt's rows in every layer that routes: the seat's
//!   dials reach the router, and the files' levers with them. The cut's experts are all on the
//!   card, where a bonus moves no pick (`gate_ernie55_e2e`'s `route_bonus_is_resident` holds what it
//!   moves). FAIL-first: a family that leaves `Batch::set_route_dials` at its default is refused
//!   after its load and never listens; one that takes the dials without the files writes no census.

#[cfg(all(feature = "deepseek41", feature = "ernie55"))]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_ernie55_serve", gate::run())
}

#[cfg(all(feature = "deepseek41", feature = "ernie55"))]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(all(feature = "deepseek41", feature = "ernie55"))]
mod gate {
    use std::path::Path;
    use std::time::Duration;

    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::serve_client::{
        PREFIX_TEXT, SeatGate, Served, check, completion, tokenized,
    };
    use bloomery_gpu_gates::tier::{self, Tag};
    use bloomery_gpu_gates::{GateError, model_file, record, ref_model_path};
    use bloomery_levers::{ROUTE_CENSUS, ROUTE_RESIDENT_BONUS};
    use model::arch::ernie55::place::PlanInputs;
    use runtime::routedial::CensusTable;

    use crate::serve_gate;

    /// The slot's positions the server is asked for.
    const CTX: u64 = 4096;

    /// The token that closes the model's turn, as its vocabulary spells it.
    const TURN_END: &str = "<|ernie:im_end|>";

    /// The polls, a second apart, a server has to listen in.
    const LISTEN_POLLS: usize = 300;

    /// `route_levers_are_served` (the module's doc).
    fn route_levers(c: &serve_gate::Clauses, dir: &Path, file: &Path) -> Result<bool, GateError> {
        const CLAUSE: &str = "route_levers_are_served";
        let mut ok = true;
        if !tier::run_clause(CLAUSE, Tag::SelfConsistency)? {
            return Ok(ok);
        }
        let d = dir.join("route");
        std::fs::create_dir_all(&d)?;
        let census = d.join("census.txt");
        let (mut cmd, mut all) = SeatGate {
            model: c.model,
            kinds: c.kinds,
        }
        .command(file)?;
        cmd.env(ROUTE_RESIDENT_BONUS, "0.1")
            .env(ROUTE_CENSUS, &census);
        all.extend(["--port", "0", "--ctx", &c.ctx.to_string()].map(str::to_owned));
        let all: Vec<&str> = all.iter().map(String::as_str).collect();
        let mut s = Served::spawn_cmd(cmd, &all, &d)?;
        let err_log = d.join("server.err");
        let addr = match s.address(&err_log, LISTEN_POLLS, Duration::from_secs(1)) {
            Ok(addr) => addr,
            Err(e) => {
                println!("{CLAUSE}: the server never listened: {e}");
                check(&mut ok, CLAUSE, false);
                return Ok(ok);
            }
        };
        let url = |p: &str| format!("http://{addr}{p}");
        let ids = tokenized(&url, PREFIX_TEXT)?;
        completion(&url, &ids, 4, false)?;
        // A prompt call writes the census of the calls before it.
        completion(&url, &ids, 1, false)?;
        println!("{CLAUSE}: server stopped: {}", s.stop()?);
        let text = std::fs::read_to_string(&census)
            .map_err(|e| format!("{CLAUSE}: the census {}: {e}", census.display()))?;
        let table = CensusTable::parse(&text).map_err(|e| format!("{CLAUSE}: {e}"))?;
        let picks: Vec<u64> = (0..table.n_layer)
            .map(|l| (0..table.n_expert).map(|e| table.cell(l, e).0).sum())
            .collect();
        let least = u64::try_from(ids.len() * table.n_used)?;
        let mut routed = picks.iter().filter(|&&n| n > 0).peekable();
        let counted = routed.peek().is_some() && routed.all(|&n| n >= least);
        println!(
            "{CLAUSE}: picks a layer {picks:?} of a prompt of {} ids at {} a row (want at least \
             {least} in each layer that routes)",
            ids.len(),
            table.n_used
        );
        check(&mut ok, CLAUSE, counted);
        Ok(ok)
    }

    pub fn run() -> Result<(), GateError> {
        let file = ref_model_path()?;
        let layers = model_file::with_header(&file, |split| {
            PlanInputs::describe(split).map(|inputs| inputs.model.layers)
        })??;
        let c = serve_gate::Clauses {
            gate: "gate_ernie55_serve",
            model: "ernie55",
            kinds: record::BLOOMERY_SERVE_HYBRID,
            load: &record::LOAD_HYBRID,
            listening: &record::LISTENING_HYBRID,
            arch: gguf::arch::ernie55::ARCH,
            layers: u64::try_from(layers)?,
            // The think span's open and close, as the vocabulary spells them.
            think: Some(["<ernie:think>", "</ernie:think>"]),
            turn_end: Some(TURN_END),
            ctx: CTX,
            // A cut keeps the newest checkpoint at or below the shared prefix: the body takes one
            // at each prompt call's start and end (`app::arch::ernie55`'s `Batch::cut`).
            cut: serve_gate::Cut::Checkpoint,
        };
        let dir = serve_gate::dir_of(&c)?;
        std::fs::create_dir_all(&dir)?;
        let mut ok = serve_gate::second_slot_is_served(
            &serve_gate::SecondSlot::of(&c, &file, Pass::Turns),
            &dir,
        )?;
        ok &= serve_gate::served_with(&c, &dir, serve_gate::Ask::THINK_SPAN)?;
        ok &= route_levers(&c, &dir, &file)?;
        serve_gate::finish(&c, ok)
    }
}
