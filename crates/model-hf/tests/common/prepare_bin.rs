//! The `prepare` binary as a test spawns it.
//!
//! `prepare` reads its levers with `bloomery_levers::at_main` and refuses a lever it does not act on
//! (`BLOOMERY_CARD_BUDGET="…" is refused: this binary (prepare) does not act on it`): a set lever is
//! never silently ignored. The fixture tier exports the family's card budget into every command
//! (`tools/box.sh`), so a test that spawned `prepare` with its own environment would meet that
//! refusal for a reason the test is not about. A spawned `prepare` therefore starts with no
//! inherited `BLOOMERY_*` variable, and the test sets the lever it is about on the returned command.

use std::process::Command;

/// `bin` (the test's `env!("CARGO_BIN_EXE_prepare")`) with every inherited `BLOOMERY_*` variable removed.
pub fn command(bin: &str) -> Command {
    let mut run = Command::new(bin);
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("BLOOMERY_") {
            run.env_remove(name);
        }
    }
    run
}
