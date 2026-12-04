//! The vision tower's GEMM and pointwise gate: `kernels/gemm.metal`'s dense-f16
//! entries and `kernels/vit.metal`'s LayerNorm, GELU, rope-and-convert and
//! position rows, run on this machine's Metal device against exact arithmetic or
//! the host's rule, in the clauses and mutants of `gate_metal_vit_kernels/mac.rs`.
//! The body is macOS only; on another operating system the gate refuses by name
//! and exits 78, the code `tools/mac-gate.sh` uses for "no Metal here".

#[cfg(target_os = "macos")]
#[path = "gate_metal_vit_kernels/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("gate_metal_vit_kernels: refused: the Metal gate runs on macOS only");
    std::process::ExitCode::from(78)
}
