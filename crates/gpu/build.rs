fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_OXIDE_TARGET");
    println!("cargo:rustc-check-cfg=cfg(bloomery_nvfp4_mma)");
    println!("cargo:rustc-check-cfg=cfg(bloomery_e4m3_cvt)");
    // The replay census (`gemm/f32tile.rs`, `census_call`): a build with `BLOOMERY_MMA_CENSUS=1` prints one line a MMA launch
    // and one a block the exact owner replays. No other build carries the code.
    println!("cargo:rustc-check-cfg=cfg(bloomery_mma_census)");
    println!("cargo:rerun-if-env-changed=BLOOMERY_MMA_CENSUS");
    if std::env::var("BLOOMERY_MMA_CENSUS").is_ok_and(|v| v == "1") {
        println!("cargo:rustc-cfg=bloomery_mma_census");
    }
    let target = std::env::var("CUDA_OXIDE_TARGET").unwrap_or_default();
    // The crate's `BUILD_TARGET`: absent when the build was given no target.
    if !target.is_empty() {
        println!("cargo:rustc-env=GPU_BUILD_TARGET={target}");
    }
    if matches!(
        target.as_str(),
        "sm_120a" | "sm_120f" | "sm_121a" | "sm_121f"
    ) {
        println!("cargo:rustc-cfg=bloomery_nvfp4_mma");
    }
    // The E4M3 pair convert to f16 (`cvt.rn.f16x2.e4m3x2`) exists from sm_89 on.
    let sm: String = target
        .strip_prefix("sm_")
        .unwrap_or_default()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    // `griddepcontrol` (`cores::next_may_start`, `cores::wait_for_last`) exists from sm_90 on.
    println!("cargo:rustc-check-cfg=cfg(bloomery_grid_wait)");
    if sm.parse::<u32>().is_ok_and(|n| n >= 90) {
        println!("cargo:rustc-cfg=bloomery_grid_wait");
    }
    if sm.parse::<u32>().is_ok_and(|n| n >= 89) {
        println!("cargo:rustc-cfg=bloomery_e4m3_cvt");
    }
}
