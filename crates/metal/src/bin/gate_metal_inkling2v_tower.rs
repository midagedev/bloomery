//! The Metal Inkling 2 tower's gate: the encoder chain of `bloomery_metal::vision::inkling2v`
//! (Inkling 2 Mini's `inkling2v` projector on Metal) on this machine's device — its load figures,
//! its refusals, its structure, and llama.cpp mainline's frozen tap set node by node, with the
//! verdict shown to fail on the reference's own rows with one fact flipped — in the clauses of
//! `gate_metal_inkling2v_tower/mac.rs`. The body is macOS only; on another operating system the
//! gate refuses by name and exits 78, the code `tools/mac-gate.sh` uses for "no Metal here".

#[cfg(target_os = "macos")]
#[path = "gate_metal_inkling2v_tower/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_metal_inkling2v_tower: refused: the Metal gate runs on macOS only");
    std::process::ExitCode::from(78)
}
