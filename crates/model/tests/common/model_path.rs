//! The model file every gate opens. One owner — the gates must all open the
//! same file the oracle came from.

/// `$BLOOMERY_MODEL`, or the box's default path: the `deepseek2` profile's file
/// (`tools/ref/models/deepseek2.sh`), the one the oracle sets' manifests name.
pub fn model_path() -> String {
    // PIN(2026-12-18): `/models/small` -> `/data/models/small`, the path the sets' manifests
    // name; keep equal to `MODEL` in `tools/ref/models/deepseek2.sh`.
    std::env::var("BLOOMERY_MODEL")
        .unwrap_or_else(|_| "/data/models/small/DeepSeek-V2-Lite-Chat.Q3_K_M.gguf".into())
}
