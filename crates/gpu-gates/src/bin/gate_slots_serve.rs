//! `gate_slots_serve` — the slot clauses of the `bloomery-serve` seats that have no serve gate of
//! their own, on the file of the profile (`BLOOMERY_REF_MODEL`; the fixture under the fixture
//! tier).
//!
//!     gate_slots_serve --model <raon1|glimmer|flint> --dir <dir>
//!
//! The shared clauses (`shared/serve_gate.rs`'s `second_slot_is_served`) at two slots of [`CTX`]
//! positions: `plan_names_the_slots`, `slots_together_as_alone`, `two_slots_load`. Two sequences
//! switched in turns answer as each does alone, so a switch carries every store a step reads:
//! Raon 1's delta stores, latent caches and lane word (`raon1::body`'s `swap_seq`), Glimmer's and
//! Flint's K/V. FAIL-first: a `swap_seq` that leaves the recurrent stores (or the K/V planes) where
//! they stand is red.
//!
//! Glimmer's recipe names the exact rows (`BLOOMERY_SLOT_ROWS=exact`), whose ids are the ones alone; `slots_together_own`
//! then holds the rows a server runs with the lever unset. FAIL-first: a pass that reads another slot's K/V is red on it.
//! `saved_state_returns` and `saves_leave_the_request_path` then hold its prompt cache on a server of one slot: a conversation
//! another one interrupted returns from its saved state with the ids of the live one, and the states were copied beside the
//! requests that followed them. FAIL-first: the seat's `snapshots_async` false is red on the second; a sequence that goes on
//! before the front of its copy landed is `gate_glimmer_body`'s `slots_saved_on_a_lane`.
//!
//! A seat that gets a serve gate of its own runs the clauses there and leaves this table.

#[cfg(feature = "deepseek41")]
fn main() -> std::process::ExitCode {
    bloomery_gpu_gates::exit_with("gate_slots_serve", gate::run())
}

#[cfg(feature = "deepseek41")]
#[allow(
    dead_code,
    reason = "the shared clauses serve several gates; each takes the helpers it reads"
)]
#[path = "shared/serve_gate.rs"]
mod serve_gate;

#[cfg(feature = "deepseek41")]
mod gate {
    use std::path::PathBuf;

    use bloomery_gpu_gates::bind::Pass;
    use bloomery_gpu_gates::record::{self, Kind};
    use bloomery_gpu_gates::{GateError, checks_failed, ref_model_path};

    use crate::serve_gate;

    const USAGE: &str = "usage: gate_slots_serve --model <raon1|glimmer|flint> --dir <dir>";

    /// The context of one slot: past every prompt and answer the clauses send.
    const CTX: u64 = 4096;

    /// A seat's server records: every kind it prints, its load and its listening record.
    type Records = (&'static [&'static Kind], &'static Kind, &'static Kind);

    /// The seats of the table, each with its server's records.
    fn records(model: &str) -> Option<(&'static str, Records)> {
        let hybrid: Records = (
            record::BLOOMERY_SERVE_HYBRID,
            &record::LOAD_HYBRID,
            &record::LISTENING_HYBRID,
        );
        match model {
            "raon1" => Some((
                "raon1",
                (
                    record::BLOOMERY_SERVE_RAON1,
                    &record::LOAD_RAON1,
                    &record::LISTENING_RAON1,
                ),
            )),
            "glimmer" => Some(("glimmer", hybrid)),
            "flint" => Some(("flint", hybrid)),
            _ => None,
        }
    }

    /// The `--model W --dir D` of the run.
    fn args() -> Result<(String, PathBuf), GateError> {
        let (mut model, mut dir) = (None, None);
        let mut it = std::env::args().skip(1);
        while let Some(flag) = it.next() {
            let v = it
                .next()
                .ok_or_else(|| format!("{flag} needs a value: {USAGE}"))?;
            match flag.as_str() {
                "--model" => model = Some(v),
                "--dir" => dir = Some(PathBuf::from(v)),
                other => return Err(format!("unknown argument {other:?}: {USAGE}").into()),
            }
        }
        Ok((model.ok_or(USAGE)?, dir.ok_or(USAGE)?))
    }

    pub fn run() -> Result<(), GateError> {
        let (word, dir) = args()?;
        let (model, (kinds, load, listening)) =
            records(&word).ok_or_else(|| format!("--model {word:?}: {USAGE}"))?;
        std::fs::create_dir_all(&dir)?;
        let file = ref_model_path()?;
        let seat = serve_gate::SecondSlot {
            gate: "gate_slots_serve",
            model,
            kinds,
            load,
            listening,
            file: &file,
            ctx: CTX,
            // Glimmer runs its busy slots' rows as one pass; the other two step them in turn.
            pass: if model == "glimmer" {
                Pass::One
            } else {
                Pass::Turns
            },
        };
        let mut ok = serve_gate::second_slot_is_served(&seat, &dir)?;
        if model == "glimmer" {
            // The recipe names the exact rows for the clauses above; the rows a server runs unset are held here.
            ok &= serve_gate::slots_together_keep_their_own(
                &seat.slots(),
                &dir,
                bloomery_levers::SLOT_ROWS,
                "slot_rows=fast",
            )?;
            ok &= serve_gate::one_slot_saves_beside_its_requests(&seat, &dir)?;
        }
        if !ok {
            return Err(checks_failed());
        }
        println!(
            "PASSED: gate_slots_serve the {model} seat plans and loads two slots, and two requests \
             in flight at once answer the ids each answers alone and one slot answers in turn{}",
            if model == "glimmer" {
                "; on the rows of an unset server each keeps to its own answer; a conversation another one \
                 interrupted returns from a state copied beside the requests"
            } else {
                ""
            }
        );
        Ok(())
    }
}
