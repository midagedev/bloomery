//! Muse Glimmer 1.5's composition over the common owners: the head-128 GQA binding (32 query
//! heads over 2 key heads, a 2,048-key window ring roped in NORM or rotate-half pairs on three
//! layers in four, a NoPE plane of every position on the fourth, a per-head q/k norm and a
//! projection-written output gate), the sandwich joins (`GatedJoin::of_sandwich`), the dense
//! SwiGLU block by name and the softcapped head, whole on one card over the common placement
//! plan. The step walks a token through the by-name gemvs ([`body`]'s chain, [`step`]); a prompt
//! walks units of up to [`PASS_ROWS`] rows over the same launches ([`pass`]). Device-linked
//! consumers build this crate with `cargo oxide`.

pub mod body;
pub mod pass;
pub mod prefill;
mod step;

pub use body::{
    GlimmerBody, GlimmerModel, StepInput, Tap, TapKind, attention_narrow_held,
    attention_take_arm_sites, set_attention_narrow, set_taps, take_taps,
};
pub use pass::{PASS_ROWS, attach as attach_pass, pass_bytes, unit_rows};
pub use prefill::{PrefillMode, prefill_inputs, prefill_mode, prompt, prompt_steps};
