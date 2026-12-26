//! Which router a Ling 3.3 file is served by. The router is compiled for its expert count, so the server's
//! seat (`serve_seats/ling33.rs`) and the command-line tools (`shared/tool_ling33.rs`) pick the body by the
//! file's; each includes this file by `#[path]`.

use bloomery_gpu::routed_block::RouterEntry as _;
use bloomery_gpu_gates::{GateError, ref_model_path};
use bloomery_gpu_ling33::Cut;
use gguf::Split;
use model::arch::Arch;
use model::arch::ling33::hparams::Hparams;

/// Whether the model file a run opens (`ref_model_path`) routes as the gates' cut does, 8 of 64 experts.
/// Any other file, one that is not of this family and a start with no file among them, takes the released
/// router, whose run names what it refuses: the missing path, the other architecture, the expert count.
pub fn routes_as_the_cut() -> Result<bool, GateError> {
    let Ok(path) = ref_model_path() else {
        return Ok(false);
    };
    if path.is_dir() {
        return Ok(false);
    }
    let split = Split::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let first = split
        .shard(0)
        .ok_or_else(|| format!("{} opened with no shard", path.display()))?;
    if !matches!(Arch::detect(first), Ok(Arch::Ling33)) {
        return Ok(false);
    }
    Ok(Hparams::read(&split)?.experts.n_expert == Cut::N_EXPERT)
}
