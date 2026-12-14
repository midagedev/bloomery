//! r8conv — the r8 sidecar of a V4.1 file from a source checkout; the commands are `model::r8cli`'s, which a
//! release archive runs as `bloomery-quantize r8`. Exit status 1 with the error on any failure.
//!
//!     r8conv convert <first shard> [<out>] [--tensors <name>,<name>...]
//!     r8conv verify <first shard> [<sidecar>]
//!     r8conv path <first shard>

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match model::r8cli::run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("r8conv: error: {e}");
            ExitCode::FAILURE
        }
    }
}
