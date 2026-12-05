//! The Qwen4 media hook's gate on this Mac: a Qwen4 (`qwen4exp`) text file and its
//! `qwen3vl_merger` projector, opened once, held to the engine invariants an image call must
//! keep — no image leaves the text path bit for bit, the 64-row pass edges do not move an
//! image's logits, a reset or a cut writes the rotation rows back, the PLE rows of an image call
//! are the media hash's, a cut never lands inside an image — and the server's prefix reuse over
//! it (the same image kept whole and bit-identical to a cacheless run, another image at the same
//! place resumed at its start), in the clauses of `gate_metal_qwen4_media/mac.rs`. The body is
//! macOS only; on another operating system the gate refuses by name and exits 78, the code
//! `tools/mac-gate.sh` uses for "no Metal here".

#[cfg(target_os = "macos")]
#[path = "gate_metal_qwen4_media/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_metal_qwen4_media: refused: the Metal gate runs on macOS only");
    std::process::ExitCode::from(78)
}
