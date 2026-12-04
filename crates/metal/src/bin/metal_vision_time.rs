//! The vision tower's encoder time (`crates/metal/src/vision`): one image through the whole
//! chain on this machine's Metal device, the GPU's own interval of the chain's command buffer
//! over runs, the median, the minimum and maximum and the spread. The body is macOS only; on
//! another operating system the probe refuses by name and exits 78.

#[cfg(target_os = "macos")]
#[path = "metal_vision_time/mac.rs"]
mod mac;

#[cfg(target_os = "macos")]
fn main() -> std::process::ExitCode {
    mac::main()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("metal_vision_time: refused: the Metal probe runs on macOS only");
    std::process::ExitCode::from(78)
}
