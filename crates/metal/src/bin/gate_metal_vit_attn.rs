//! The vision attention gate: `kernels/vit_attn.metal`'s non-causal flash,
//! run on this machine's Metal device against the exact attention of its f16
//! inputs, in the clauses and mutants of `gate_metal_vit_attn/mac.rs`. The body
//! is macOS only; on another operating system the gate refuses by name and exits
//! 78, the code `tools/mac-gate.sh` uses for "no Metal here".

#[cfg(target_os = "macos")]
#[path = "gate_metal_vit_attn/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_metal_vit_attn: refused: the Metal gate runs on macOS only");
    std::process::ExitCode::from(78)
}
