//! The Inkling 2 media hook's gate on this Mac: an Inkling 2 Mini text file (the MLX folder a user
//! opens) taking the frozen tower rows of the oracle's picture in the oracle's request, opened
//! once, held to another engine's answer to the same request (mlx-lm's own `inkling2` on the same
//! folder, `tools/mlx-ink2-media.py`) and to the engine invariants an image call must keep — no
//! image leaves the text path bit for bit, a step and a pass put an image's rows in alike, a cut
//! never lands inside an image, a sequence that holds one is not saved, a reset or a cut back to an
//! image's start leaves no trace of it — in the clauses of `gate_metal_inkling2_media/mac.rs`.
//! The body is macOS only; on another operating system the gate refuses by name and exits 78, the
//! code `tools/mac-gate.sh` uses for "no Metal here".

#[cfg(target_os = "macos")]
#[path = "gate_metal_inkling2_media/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_metal_inkling2_media: refused: the Metal gate runs on macOS only");
    std::process::ExitCode::from(78)
}
