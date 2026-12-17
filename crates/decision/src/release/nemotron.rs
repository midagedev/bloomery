//! What a server needs of NVIDIA's Nemotron 3.5 Decision to seat it. Its head is the file's own
//! language-model head, read at one trained readout token; the host implementation is in
//! [`crate::nemotron`].

/// The row's name.
pub const NAME: &str = "nemotron-decision";
/// The routes a SystemOne request is posted to.
pub const ROUTES: &[&str] = crate::request::ROUTES;
/// The architecture of the file that holds the model: Ministral 3's, run without a causal mask.
pub const BACKBONES: &[&str] = &["mistral3"];
/// The value of `mistral3.decision.type`.
pub const DECISION_TYPE: &str = "nvidia-nemotron-decision";
/// The `--hf` that seats the row, as a refusal names it.
pub const QUANT_REPO: &str = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4";
/// The most questions a request holds (the release's `max_questions`).
pub const MAX_QUESTIONS: usize = 512;
