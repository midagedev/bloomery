//! The model processes another round may have open on this Mac. A timing taken
//! while one runs is spoiled, so the development probes print this line at the
//! start and the end of a run: `busy=[]` is a clean window.

use std::process::Command;

/// The processes that mark another round's model on this Mac.
const MODEL_PROCESSES: [&str; 5] = [
    "generate_metal",
    "probe_q4exp",
    "probe_ink2",
    "bloomery-serve-metal",
    "metal_matvec_time",
];

/// The names of the model processes alive now, space separated, empty when none
/// is. `mlx_lm` is matched by command line (`mlx_l[m]` keeps the match from
/// finding its own `pgrep`).
pub fn busy() -> String {
    let mut found: Vec<&str> = MODEL_PROCESSES
        .iter()
        .copied()
        .filter(|name| {
            Command::new("pgrep")
                .args(["-x", name])
                .output()
                .is_ok_and(|o| o.status.success())
        })
        .collect();
    if Command::new("pgrep")
        .args(["-f", "mlx_l[m]"])
        .output()
        .is_ok_and(|o| o.status.success())
    {
        found.push("mlx_lm");
    }
    found.join(" ")
}
