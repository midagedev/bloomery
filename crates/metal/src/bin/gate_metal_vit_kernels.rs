//! The vision tower's GEMM and pointwise gate: `kernels/gemm.metal`'s dense-f16
//! entries and `kernels/vit.metal`'s LayerNorm, GELU, rope-and-convert and
//! position rows, run on this machine's Metal device against exact arithmetic or
//! the host's rule, in the clauses and mutants of `gate_metal_vit_kernels/mac.rs`.
//! These are the Qwen4 tower's four passes. The Inkling 2 tower's five entries of the same
//! file (`vit_layer_norm_f32`, `vit_gelu_erf_f16`, `vit_scaled_residual`,
//! `vit_rope_convert_h64`, `vit_positions_half`) have no clause here: the only gate that runs
//! them is `gate_metal_inkling2v_tower`, whose bands (3.0e-3 to 5.0e-2 of the rows' rms) are wider
//! than a small change of one pass moves a node: a GELU of the tanh form for the erf form moves an
//! activation by at most 4.7e-4 [derived: the 2026-12-09 review's numpy calculation, not run on
//! a device], so that regression passes the tower gate.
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
