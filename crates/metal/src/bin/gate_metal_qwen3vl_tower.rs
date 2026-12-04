//! The Metal Qwen3-VL tower's gate: the encoder chain of `bloomery_metal::vision` (the
//! `qwen3vl_merger` projector of Clef-Flash, Qwen3.6-35B-A3B and Qwen3.8-Flash-Next on Metal)
//! on this machine's device — its load figures, its refusals and faults, block 0 and the merger
//! against host rules, its structure, a real projector's range, and the fixture tier's frozen
//! tap set tap by tap — in the clauses of `gate_metal_qwen3vl_tower/mac.rs`. The body is macOS
//! only; on another operating system the gate refuses by name and exits 78, the code
//! `tools/mac-gate.sh` uses for "no Metal here".

#[cfg(target_os = "macos")]
#[path = "gate_metal_qwen3vl_tower/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_metal_qwen3vl_tower: refused: the Metal gate runs on macOS only");
    std::process::ExitCode::from(78)
}
