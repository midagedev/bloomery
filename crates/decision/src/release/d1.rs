//! The d1-2B SystemOne row. The host implementation is in [`crate::d1`].

use crate::request::Rules;

/// The decision row's name.
pub const NAME: &str = "d1";
/// The routes a SystemOne request is posted to.
pub const ROUTES: &[&str] = crate::request::ROUTES;
/// The architecture of the file that holds d1's own language-model head.
pub const BACKBONES: &[&str] = &["lfm3"];
/// The value of `lfm3.decision.type` for d1-2B.
pub const DECISION_TYPE: &str = "lfm3-d1";
/// The published d1-2B Q4_K_M GGUF.
pub const QUANT_REPO: &str = "LiquidAI/d1-2B-GGUF:Q4_K_M";

/// Request ordering and question validation at llama.cpp b12774. A null state is allowed by
/// [`crate::d1::Request::from_json`].
pub const RULES: Rules = Rules {
    choice_sorted: false,
    noul_true_first: true,
    noul_defaults: false,
    strict: true,
};
